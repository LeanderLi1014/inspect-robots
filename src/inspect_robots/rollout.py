"""rollout 引擎: Inspect Robots 核心的闭环控制回路。

一次 [`rollout`][inspect_robots.rollout.rollout] 运行单个 trial(一个场景、一个 epoch):
它通过 [`ActionManager`][inspect_robots.action_manager.ActionManager](开环 chunk 执行)
和 [`Guard`][inspect_robots.guard.Guard] 安全门驱动 policy↔embodiment 回路,
把每一步记录到各个 sink,
并返回一个不可变的 [`Record`][inspect_robots.rollout.Record] 供 scorer 消费。
"""

from __future__ import annotations

import json
import time
import uuid
import warnings
import zlib
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt

from inspect_robots.action_manager import (
    _APPROVALS_KEY,
    _EXECUTED_ACTION_KEY,
    _INFER_KEY,
    _REPLAN_KEY,
    ActionManager,
)
from inspect_robots.embodiment import Embodiment
from inspect_robots.errors import (
    EmbodimentFault,
    InspectRobotsError,
    PolicyError,
    SafetyAbort,
    _CancelledTrial,
)
from inspect_robots.frames import FrameRef, FrameStore
from inspect_robots.guard import _GUARD_TRACE_KEY, Guard, _values, guard_name
from inspect_robots.policy import Policy
from inspect_robots.scene import Scene
from inspect_robots.transcript import (
    Event,
    approval_event,
    error_event,
    inference_event,
    operator_event,
    operator_message_event,
    replan_event,
    reset_event,
    step_event,
    terminal_event,
)
from inspect_robots.types import (
    OPERATOR_END,
    Action,
    ActionChunk,
    Observation,
    StepResult,
    Termination,
)

if TYPE_CHECKING:
    from inspect_robots.console import OperatorInput
    from inspect_robots.logging.sink import LogSink

_TRANSCRIPT_BYTE_LIMIT = 2 * 1024 * 1024
_OPERATOR_MSGS_KEY = "_rollout_operator_messages"


def derive_seed(eval_seed: int | None, scene_seed: int | None, epoch: int) -> int:
    """确定性地组合 eval/scene 种子与 epoch 序号(R2)。

    同一场景的不同 epoch 得到不同的种子, 使重复运行对随机性 policy 真正产生变化;
    而固定的 ``(eval_seed, scene_seed, epoch)`` 可以逐位复现。``None`` 与 ``0``
    的哈希不同, 因此未设种子的输入不会静默地混同为 ``seed=0``。
    """
    payload = f"{eval_seed}:{scene_seed}:{epoch}".encode()
    return zlib.crc32(payload) & 0xFFFFFFFF


@dataclass(frozen=True, eq=False)
class StepRecord:
    """已录制轨迹中的一步。

    当使用 [`FrameStore`][inspect_robots.frames.FrameStore] 时,
    ``observation`` 和 ``result.observation`` 中的图像都会被剥离,
    对应的磁盘句柄改由 ``image_refs`` 和 ``result_image_refs`` 保存(R5)。
    """

    t: int
    observation: Observation
    action: Action
    result: StepResult
    image_refs: Mapping[str, FrameRef] | None = None
    result_image_refs: Mapping[str, FrameRef] | None = None


@dataclass(frozen=True, eq=False)
class ChunkRecord:
    """policy 原样产出的一个动作 chunk, 未经任何 action manager 或 guard 处理。

    ``t`` 是调用 policy 的控制步。``actions`` 为 chunk 中每个动作保存一个
    展平后的数组, 未做校验, 因此导致 trial 失败的畸形动作也按产出原样记录
    (对不含动作的终止 chunk 则为空)。``latency_s`` 是 policy 自己上报的
    推理延迟(如有); ``wall_s`` 是 rollout 测得的 ``act()`` 耗时,
    包含网络往返时间。
    """

    t: int
    actions: tuple[npt.NDArray[Any], ...]
    terminal: Termination | None
    latency_s: float | None
    wall_s: float


class _ChunkTap:
    """在 action manager 内部充当 policy 的替身, 记录它返回的每个 chunk。

    在 policy 边界(而非 action manager 内部)记录, 可以保证对任何
    action manager 都有完整记录, 包括按自己节奏调用 ``act()`` 的第三方实现。
    其余属性全部转发给 policy 本身。
    """

    def __init__(self, policy: Policy, chunks: list[ChunkRecord]) -> None:
        self._policy = policy
        self._chunks = chunks
        self.t = -1

    def __getattr__(self, name: str) -> Any:
        return getattr(self._policy, name)

    def act(self, observation: Observation) -> ActionChunk:
        started = time.perf_counter()
        chunk = self._policy.act(observation)
        wall_s = time.perf_counter() - started
        self._chunks.append(
            ChunkRecord(
                t=self.t,
                # 复制: policy 可能在多次调用间复用输出缓冲区,
                # 下游环节也可能修改它; 记录要保留当时产出的内容。
                actions=tuple(np.array(action.data, copy=True).ravel() for action in chunk.actions),
                terminal=chunk.terminal,
                latency_s=chunk.inference_latency_s,
                wall_s=wall_s,
            )
        )
        return chunk


@dataclass
class Record:
    """一次 trial 的完整记录, 即 scorer 消费的基本单元。

    ``record_id`` 在日志、标注与分析中标识该 trial; 每个 trial 唯一,
    跨多次运行也唯一。``chunks`` 按顺序保存 policy 产出的每个动作 chunk;
    ``steps`` 保存经过 action manager 和 guard 之后实际执行的动作。
    """

    scene_id: str
    epoch: int
    seed: int | None
    record_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    steps: list[StepRecord] = field(default_factory=list)
    chunks: list[ChunkRecord] = field(default_factory=list)
    # 仅存在于内存: EvalLog 只内嵌 SceneResult 聚合结果, 从不内嵌 Record,
    # 因此没有任何 asdict 路径会触及 numpy 图像, 日志 schema 不受影响。
    parked_observation: Observation | None = None
    # 同样仅存在于内存: trial 在第一步之前就结束时停下的那个观测
    # (即立即拒绝的情况), 让 grader 仍有图像帧可用。
    unstepped_observation: Observation | None = None
    terminated: bool = False
    truncated: bool = False
    termination_reason: str | None = None
    # 终止动作结束 trial 时, policy 给出的原因说明。
    termination_detail: str | None = None
    status: str = "success"  # "success"(完整跑完)| "error" | "cancelled"
    error: str | None = None
    inference_latencies: list[float] = field(default_factory=list)
    # 人类操作员的成功判定, 在 rollout 期间采集一次(R6)。由 OperatorScorer
    # 读取; 无人值守/CI 运行时保持为 None。
    operator_judgement: str | None = None
    # 来自操作员的定性补充说明; 不参与任何评分。
    operator_note: str | None = None
    # 带类型的 transcript, 记录 trial 期间发生的事件。
    events: list[Event] = field(default_factory=list)
    # 可扩展的 trial 元数据(例如由 policy 填充)。
    metadata: dict[str, Any] = field(default_factory=dict)
    # policy 可选的逐 trial 审计记录(例如一段 LLM 对话),
    # 通过鸭子类型的 transcript() 钩子收集, 并由 _collect_transcript
    # 归一化为纯 JSON 类型。policy 没有该钩子时为 None。
    policy_transcript: Any = None


def _declared_terminal(
    policy: Policy, terminal: Termination, record: Record, t: int
) -> Termination:
    """若 policy 声明了该终止类别则返回 ``terminal``, 否则判 trial 失败。"""
    raw = getattr(policy.info, "terminal_actions", None)
    # 畸形的声明(None、不可迭代对象)视为未声明任何类别,
    # 于是 trial 在下方以 PolicyError 失败, 而不会逸出 rollout。
    try:
        declared = frozenset(raw) if raw is not None and not isinstance(raw, str) else frozenset()
    except TypeError:
        declared = frozenset()
    if terminal.kind not in declared:
        raise _record_failure(
            record,
            PolicyError(
                f"policy {policy.info.name!r} ended the trial with terminal action "
                f"{terminal.kind!r}, which it does not declare; "
                f"declared: {sorted(map(str, declared))}.\n"
                "fix: list it in PolicyInfo.terminal_actions; a policy that wraps another "
                "must forward the inner policy's terminal_actions"
            ),
            t,
        )
    return terminal


def _legacy_stop(action: Action) -> Termination | None:
    """从 ``action.meta`` 读取 Termination 出现之前的旧式停止请求(如有)。"""
    if not action.meta.get("request_stop"):
        return None
    detail = action.meta.get("stop_detail")
    # Termination 需要非空的 kind; 旧式通道从不校验 stop_reason,
    # 因此空白的或非字符串的值都回退到默认值。
    reason = action.meta.get("stop_reason")
    return Termination(
        kind=reason.strip() if isinstance(reason, str) and reason.strip() else "policy_stop",
        reason=detail if isinstance(detail, str) else "",
    )


def _end_by_policy(record: Record, terminal: Termination, t: int) -> None:
    """记录 policy 的终止动作在第 ``t`` 步结束了本次 trial。"""
    record.truncated = True
    record.termination_reason = terminal.kind
    record.termination_detail = terminal.reason or None
    record.events.append(terminal_event(t, terminal.kind, terminal.reason))


def _collect_transcript(policy: object) -> Any:
    """归一化 policy 可选的审计钩子, 不影响 trial 结果。"""
    try:
        transcript = getattr(policy, "transcript", None)
        if not callable(transcript):
            return None
        raw = transcript()
        if raw is None:
            return None
        dumped = json.dumps(raw, default=str)
        normalized = json.loads(dumped)
        size = len(dumped.encode())
        if size > _TRANSCRIPT_BYTE_LIMIT:
            return {
                "transcript_dropped": True,
                "bytes": size,
                "note": "exceeds inline limit; policies must not embed binary data",
            }
        return normalized
    except Exception as exc:
        try:
            detail = f"{type(exc).__name__}: {exc}"
        except Exception:
            detail = type(exc).__name__
        return {"transcript_error": detail}


def _record_failure(record: Record, exc: InspectRobotsError, t: int) -> InspectRobotsError:
    """将 ``record`` 标记为失败并挂到 ``exc`` 上(见 ``InspectRobotsError.record``)。

    这份不完整记录(截至失败时已走过的步数和 transcript 事件)是取证数据,
    由 orchestrator 保存在 eval 日志中。
    """
    message = str(exc)
    record.events.append(error_event(t, type(exc).__name__, message))
    record.status = "error"
    record.error = f"{type(exc).__name__}: {message}"
    exc.record = record
    return exc


def _connection_failure(exc: Exception) -> bool:
    """判断异常链中是否包含连接失败。"""
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, ConnectionError) or type(current).__name__ in {
            "ConnectionError",
            "NewConnectionError",
            "ConnectError",
        }:
            return True
        if current.__cause__ is not None:
            current = current.__cause__
        elif not current.__suppress_context__:
            current = current.__context__
        else:
            current = None
    return False


def _policy_error(policy: Policy, exc: Exception) -> PolicyError:
    """包装通用的 policy 异常, 对连接失败追加提示信息。"""
    message = str(exc)
    if _connection_failure(exc):
        try:
            url = getattr(policy, "server_url", None)
            remedy = getattr(policy, "remedy", None)
            name = policy.info.name
            if url:
                # 用 "up and healthy" 而非 "running": 内建 ConnectionError 的
                # 匹配也覆盖 reset/断管(broken-pipe)的情形,
                # 即服务器应答过、随后又断开了连接。
                message += (
                    f"\nhint: policy {name!r} could not hold a connection to its "
                    f"action server at {url} — is the server up and healthy? "
                    "Start (or restart) it, then rerun."
                )
            else:
                message += (
                    f"\nhint: policy {name!r} hit a connection failure — "
                    "a backend it depends on may be down or unreachable."
                )
            if remedy:
                message += f"\nhint: {remedy}"
        except Exception:
            pass  # server_url/remedy 属性即使抛异常, 也不得掩盖 trial 本身的错误
    return PolicyError(message)


def _non_finite_detail(data: object) -> str | None:
    """描述动作数据为何不是有限值; 若是有限值则返回 ``None``。"""
    try:
        array = np.asarray(data, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        return f"is not numeric: {exc}"
    if np.isfinite(array).all():
        return None
    if np.isnan(array).any():
        return "contains nan"
    return "contains inf"


def _meta_truthy(value: object) -> bool | None:
    """返回元数据值的真值性; 无法确定时返回 ``None``。

    ``Action.meta`` 接受任意值, 其中一些(例如多元素 NumPy 数组)没有
    标量真值: 调用 ``bool()`` 会抛异常。审批上报既不能因这类值崩溃,
    也不能把它们当作 guard 的理由, 因此无法确定的值一律上报为 ``None``。
    """
    try:
        return bool(value)
    except Exception:
        return None


def _store_frames(
    frame_store: FrameStore | None, trial_id: str, t: int, obs: Observation
) -> tuple[Observation, Mapping[str, FrameRef] | None]:
    """若配置了 frame store, 则将图像写入磁盘并从观测中剥离。"""
    if frame_store is None or not obs.images:
        return obs, None
    refs = {cam: frame_store.put(trial_id, t, cam, image) for cam, image in obs.images.items()}
    return replace(obs, images={}), refs


def _end_operator_trial(operator_input: OperatorInput | None) -> None:
    """尽力调用可选的 operator-input trial 收尾钩子。"""
    if operator_input is not None:
        try:
            end_trial = getattr(operator_input, "end_trial", None)
            if callable(end_trial):
                end_trial()
        except Exception as exc:
            # stacklevel=3 跳过本辅助函数, 让警告指向 rollout 的调用方,
            # 与 rollout() 内部直接发出的禁用警告保持一致。
            warnings.warn(
                f"Operator console disabled for this trial after {type(exc).__name__}: {exc}",
                RuntimeWarning,
                stacklevel=3,
            )


def rollout(
    policy: Policy,
    embodiment: Embodiment,
    scene: Scene,
    *,
    max_steps: int,
    seed: int | None,
    epoch: int,
    action_manager: ActionManager,
    guard: Guard,
    sink: LogSink,
    frame_store: FrameStore | None = None,
    operator_input: OperatorInput | None = None,
    horizon_reason: str = "max_steps",
) -> Record:
    """运行单个 trial 并返回其记录。

    policy 抛出的通用异常或非有限值动作, 记为
    [`PolicyError`][inspect_robots.errors.PolicyError]; embodiment 抛出的通用
    异常记为 [`EmbodimentFault`][inspect_robots.errors.EmbodimentFault];
    guard 抛出的记为 [`SafetyAbort`][inspect_robots.errors.SafetyAbort]
    (崩溃的 guard 无法为安全背书), guard 引入的非有限值动作同样如此。
    已是 Inspect Robots 类型的错误(包括
    [`SafetyAbort`][inspect_robots.errors.SafetyAbort])原样向上传播,
    以便 eval orchestrator 应用正确的"继续还是中止"策略。trial 内部抛出的
    每个错误都在 ``exc.record`` 上携带不完整的 ``Record``, 供 orchestrator
    保存。

    本循环不做任何墙钟节拍控制: ``embodiment.step()`` 以
    policy/action_manager/guard 产出动作的最快速度被调用。需要实时节拍的
    embodiment 在 ``step()`` 内部自行定速, 并声明 ``"self_paced"`` 能力以
    表明这一点(见 [`Embodiment`][inspect_robots.embodiment.Embodiment])。

    ``horizon_reason`` 是步数预算耗尽时记录的终止原因: ``"max_steps"``;
    若任务的预算以秒声明、并按 embodiment 的速率折算为 ``max_steps``,
    则为 ``"max_seconds"``。
    """
    if not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps < 1:
        raise ValueError(f"max_steps must be an integer >= 1, got {max_steps!r}")
    trial_id = f"{scene.id}-e{epoch}"
    record = Record(scene_id=scene.id, epoch=epoch, seed=seed)
    record.events.append(reset_event(seed))
    store: dict[str, Any] = {}
    tap = _ChunkTap(policy, record.chunks)
    expected_dim = embodiment.info.action_space.dim
    policy_reset_ok = False
    delta_hook: Any = getattr(policy, "transcript_delta", None)
    messages_hook: Any = getattr(sink, "log_policy_messages", None)
    stream_ok = callable(delta_hook) and callable(messages_hook)
    console_ok = operator_input is not None

    try:
        t = -1
        try:
            policy.reset(scene)
            policy_reset_ok = True
        except InspectRobotsError as exc:
            _record_failure(record, exc, -1)
            raise
        except Exception as exc:
            raise _record_failure(record, _policy_error(policy, exc), -1) from exc
        try:
            obs = embodiment.reset(scene, seed=seed)
        except InspectRobotsError as exc:
            _record_failure(record, exc, -1)
            raise
        except Exception as exc:
            raise _record_failure(record, EmbodimentFault(str(exc)), -1) from exc

        if operator_input is not None:
            try:
                operator_input.begin_trial()
            except Exception as exc:
                console_ok = False
                _end_operator_trial(operator_input)
                warnings.warn(
                    f"Operator console disabled for this trial after {type(exc).__name__}: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )

        obs_rec, refs = _store_frames(frame_store, trial_id, 0, obs)
        t = 0
        while t < max_steps:
            poll = None
            if operator_input is not None and console_ok:
                try:
                    poll = operator_input.poll()
                except Exception as exc:
                    console_ok = False
                    _end_operator_trial(operator_input)
                    warnings.warn(
                        "Operator console disabled for this trial after "
                        f"{type(exc).__name__}: {exc}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
            if poll is not None:
                for i, text in enumerate(poll.messages):
                    source = poll.sources[i] if i < len(poll.sources) else "console"
                    store.setdefault(_OPERATOR_MSGS_KEY, []).append(
                        {"t": t, "text": text, "source": source}
                    )
                    record.events.append(operator_message_event(t, text, source))

            prev_inferences = len(store.get(_INFER_KEY, []))
            all_approvals = store.get(_APPROVALS_KEY, [])
            last_approvals_idx = store.get("_rollout_last_approvals_idx", 0)
            tail_approvals = [dict(a) for a in all_approvals[last_approvals_idx:]]
            all_operator_msgs = store.get(_OPERATOR_MSGS_KEY, [])
            last_operator_msgs_idx = store.get("_rollout_last_operator_msgs_idx", 0)
            tail_operator_msgs = [
                dict(message) for message in all_operator_msgs[last_operator_msgs_idx:]
            ]

            if poll is not None and poll.end is not None:
                record.terminated = True
                record.termination_reason = OPERATOR_END
                if poll.end.verdict is not None:
                    record.operator_judgement = poll.end.verdict
                    record.operator_note = poll.end.note
                    record.events.append(
                        operator_event(
                            t=t,
                            verdict=poll.end.verdict,
                            source="console",
                            note=poll.end.note,
                        )
                    )
                break

            try:
                policy_extra = {**obs.extra, "env_step": t, "approvals": tail_approvals}
                if operator_input is not None:
                    policy_extra["operator_messages"] = tail_operator_msgs
                obs_with_extra = replace(
                    obs,
                    extra=policy_extra,
                )
                tap.t = t
                action = action_manager.next_action(cast("Policy", tap), obs_with_extra, t, store)
            except InspectRobotsError as exc:
                _record_failure(record, exc, t)
                raise
            except Exception as exc:
                raise _record_failure(record, _policy_error(policy, exc), t) from exc

            replans = store.get(_REPLAN_KEY, [])
            for replan in replans[store.get("_rollout_replans_seen", 0) :]:
                record.events.append(replan_event(replan["t"], replan["trigger"], replan["reason"]))
            store["_rollout_replans_seen"] = len(replans)

            inferences = store.get(_INFER_KEY, [])
            if len(inferences) > prev_inferences:
                store["_rollout_last_approvals_idx"] = len(all_approvals)
                if operator_input is not None:
                    store["_rollout_last_operator_msgs_idx"] = len(all_operator_msgs)
                latency, chunk_len = inferences[-1]
                record.events.append(inference_event(t, latency, chunk_len))
                if stream_ok:
                    try:
                        delta = delta_hook()
                        entries = list(delta) if delta is not None else []
                        if entries:
                            messages_hook(t, entries)
                    except Exception as exc:
                        stream_ok = False
                        warnings.warn(
                            "Live policy transcript streaming disabled for this "
                            f"trial after {type(exc).__name__}: {exc}",
                            RuntimeWarning,
                            stacklevel=2,
                        )

            if isinstance(action, Termination):
                # 不含动作的终止 chunk: 直接结束, 不再执行一步。
                _end_by_policy(record, _declared_terminal(policy, action, record, t), t)
                if not record.steps:
                    record.unstepped_observation = obs
                break

            # 畸形动作是 policy 的责任; 在这里捕获, 避免它进入 guard/embodiment
            # 内部并以中止性故障的形式冒出。
            emitted_dim = int(np.asarray(action.data).size)
            if emitted_dim != expected_dim:
                raise _record_failure(
                    record,
                    PolicyError(
                        f"policy emitted a {emitted_dim}-D action but embodiment "
                        f"{embodiment.info.name!r} expects {expected_dim}-D"
                    ),
                    t,
                )
            non_finite_detail = _non_finite_detail(action.data)
            if non_finite_detail is not None:
                raise _record_failure(
                    record,
                    PolicyError(
                        "policy emitted a non-finite action "
                        f"({non_finite_detail}) for embodiment {embodiment.info.name!r}"
                    ),
                    t,
                )

            # policy 的终止动作, 从 guard 审查之前(PRE-review)的动作中捕获,
            # 使 guard 改写无法抹去该意图。旧式通道 meta["request_stop"]
            # (plan 0008 §3d)仍以同样方式结束 trial;
            # 它不与已声明的终止动作核对。
            terminal = (
                _declared_terminal(policy, action.terminal, record, t)
                if action.terminal is not None
                else _legacy_stop(action)
            )

            store.pop(_GUARD_TRACE_KEY, None)
            try:
                reviewed = guard.review(action, store)  # 可能抛出 SafetyAbort
            except InspectRobotsError as exc:
                _record_failure(record, exc, t)
                raise
            except Exception as exc:
                raise _record_failure(record, SafetyAbort(str(exc)), t) from exc
            trace = store.pop(_GUARD_TRACE_KEY, None)
            if reviewed is not action:
                flags = [k for k in ("clamped", "delta_clamped") if reviewed.meta.get(k)]
                # 第三方 guard 可能把理由记录在其他 meta 键下(例如碰撞 guard 的
                # ``collision_detail``)。这里上报的是相对于被审查动作*新增*为
                # 真值的那些键。guard 会原样转发 policy 写入的 meta,
                # 因此 policy 写的键不会进入 detail。
                # 元数据值是任意的, 所以只在真值性明确时才使用它:
                # 没有标量真值的值(例如多元素 NumPy 数组)既不被当作理由,
                # 也不会让 rollout 崩溃。
                flags += [
                    f"{k}={v}" if isinstance(v, str) else k
                    for k, v in reviewed.meta.items()
                    if _meta_truthy(v) is True
                    and k not in ("clamped", "delta_clamped")
                    and (k not in action.meta or _meta_truthy(action.meta[k]) is False)
                ]
                detail = ", ".join(flags) or None
                changes = trace or [
                    {
                        "guard": guard_name(guard),
                        "before": _values(action),
                        "after": _values(reviewed),
                    }
                ]
                record.events.append(
                    approval_event(t, modified=True, detail=detail, guards=changes)
                )
                store.setdefault(_APPROVALS_KEY, []).append({"t": t, "detail": detail})
            action = reviewed

            # 重新检查, 因为 guard 可能原地修改数组或返回一个新动作。
            reviewed_dim = int(np.asarray(action.data).size)
            if reviewed_dim != expected_dim:
                raise _record_failure(
                    record,
                    SafetyAbort(
                        f"guard {type(guard).__name__} returned a {reviewed_dim}-D "
                        f"action but embodiment {embodiment.info.name!r} expects {expected_dim}-D"
                    ),
                    t,
                )
            non_finite_detail = _non_finite_detail(action.data)
            if non_finite_detail is not None:
                raise _record_failure(
                    record,
                    SafetyAbort(
                        f"guard {type(guard).__name__} returned a non-finite "
                        f"action ({non_finite_detail})"
                    ),
                    t,
                )

            store[_EXECUTED_ACTION_KEY] = action
            try:
                result: StepResult = embodiment.step(action)
            except InspectRobotsError as exc:
                _record_failure(record, exc, t)
                raise
            except Exception as exc:
                raise _record_failure(record, EmbodimentFault(str(exc)), t) from exc

            sink.log_step(t, obs, action, result)
            result_obs_rec, result_refs = _store_frames(
                frame_store, trial_id, t + 1, result.observation
            )
            result_rec = (
                result
                if result_obs_rec is result.observation
                else replace(result, observation=result_obs_rec)
            )
            record.steps.append(
                StepRecord(
                    t=t,
                    observation=obs_rec,
                    action=action,
                    result=result_rec,
                    image_refs=refs,
                    result_image_refs=result_refs,
                )
            )
            record.events.append(
                step_event(t, result.terminated, result.truncated, result.termination_reason)
            )
            t += 1

            if result.terminated:
                record.terminated = True
                record.termination_reason = result.termination_reason
                break
            if result.truncated:
                record.truncated = True
                record.termination_reason = result.termination_reason or "truncated"
                break
            if terminal is not None:
                # 上方 embodiment 上报的终止优先(它是 ground truth);
                # 否则 policy 的终止动作以截断(truncation)方式结束 trial:
                # 评分始终是 scorer 的职责, 结束不等于成功。
                # ``t`` 已包含刚执行的那一步; 事件以该步编号命名。
                _end_by_policy(record, terminal, t - 1)
                break
            obs = result.observation
            obs_rec = result_obs_rec
            refs = result_refs
        else:
            record.truncated = True
            record.termination_reason = horizon_reason
    except KeyboardInterrupt as exc:
        record.status = "cancelled"
        record.error = "cancelled by user (KeyboardInterrupt)"
        record.events.append(error_event(t, "KeyboardInterrupt", "cancelled by user"))
        raise _CancelledTrial(record.error, record) from exc
    finally:
        _end_operator_trial(operator_input)
        # 即使 trial 以错误结束, 也保留已测得的延迟数据。
        record.inference_latencies = [
            lat for lat, _ in store.get(_INFER_KEY, []) if lat is not None
        ]
        if policy_reset_ok:  # pragma: no branch - 仅在异常展开过程中才为 false
            record.policy_transcript = _collect_transcript(policy)
    return record
