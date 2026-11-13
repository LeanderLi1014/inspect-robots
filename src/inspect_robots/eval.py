"""``eval()`` 入口:把 Scene x Epoch 编排成一份 EvalLog。

对标 Inspect AI 的 ``eval()``:运行 task 的各个 Scene(按 Epoch 重复),
为每条记录的轨迹打分,归约 Epoch,聚合指标,并返回不可变的
[`EvalLog`][inspect_robots.log.EvalLog] 列表(每个 task 一份)。tracer
层接受已构造好的对象;注册表字符串解析
(``policy="openvla/7b"``) 随注册表里程碑叠加于此之上。
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import subprocess
import time
import uuid
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from inspect_robots import __version__
from inspect_robots.action_manager import ActionManager, DefaultActionManager
from inspect_robots.compat import assert_compatible
from inspect_robots.embodiment import Embodiment, HealthReport, Readiness
from inspect_robots.errors import (
    ConfigError,
    EmbodimentFault,
    PolicyError,
    SafetyAbort,
    _CancelledTrial,
)
from inspect_robots.frames import FrameStore, _safe
from inspect_robots.grader import Grader
from inspect_robots.guard import Guard, PassThroughGuard, build_guard
from inspect_robots.log import (
    EvalLog,
    EvalResults,
    EvalSpec,
    EvalStats,
    SceneResult,
    _json_safe_scene_metadata,
)
from inspect_robots.policy import Policy
from inspect_robots.rollout import Record, derive_seed, rollout
from inspect_robots.scene import Scene
from inspect_robots.scorer import (
    Score,
    get_reducer,
    reduce_scores,
    reducer_min_epochs,
    value_to_float,
)
from inspect_robots.task import Task
from inspect_robots.transcript import judgement_source

if TYPE_CHECKING:
    from inspect_robots.benchmark import Benchmark
    from inspect_robots.console import OperatorInput
    from inspect_robots.logging.sink import LogSink
    from inspect_robots.spaces import Box, ObservationSpace
    from inspect_robots.types import Action, Observation, StepResult


def _grading_hook(
    grader: Grader | str | None,
    before_scoring: Callable[[Record, Scene], None] | None,
) -> tuple[Callable[[Record, Scene], None] | None, Grader | None]:
    """把 ``grader``/``before_scoring`` 解析为打分前的 hook 及其 grader。

    这两个参数写入同一个接缝,同时传入必然是调用方错误,抛出
    ``ConfigError``。字符串经注册表解析,且结果必须满足 ``Grader``
    协议:坏掉的 entry point 会在配置阶段于此失败,而非深入打分内部。

    解析出的 grader 随 hook 一并返回,便于调用方记录本次运行由谁
    打分;裸的 ``before_scoring`` 可调用对象没有可记录的身份,
    返回 ``None``。
    """
    if grader is None:
        return before_scoring, None
    if before_scoring is not None:
        raise ConfigError("pass either grader or before_scoring, not both")
    if isinstance(grader, str):
        from inspect_robots.registry import resolve

        grader = cast(Grader, resolve("grader", grader))
    if not isinstance(grader, Grader):
        raise ConfigError(
            f"grader must implement the Grader protocol (a name and a "
            f"grade(record, scene) method); got {type(grader).__name__}"
        )
    return grader.grade, grader


def _preflight_grader(grader: Grader | None) -> None:
    """在任何 rollout 之前运行 grader 的可选 ``preflight()`` hook。

    与 ``config()`` 一样采用鸭子类型,因此未实现它的 grader 仍满足
    协议。当所有 trial 都会被拒绝时,该 hook 抛出 ``ConfigError``;
    它是幂等的,因此 CLI、``eval_set`` 和 ``eval`` 都可以调用它。
    """
    hook = getattr(grader, "preflight", None)
    if callable(hook):
        hook()


def _grader_identity(grader: Grader | None) -> tuple[str | None, dict[str, Any]]:
    """返回 grader 的注册表名称和写入 eval spec 的生效配置。

    ``config()`` 是可选的鸭子类型 hook,与 embodiment 的 ``bind_task``
    一样,刻意不纳入 ``Grader`` 协议:纳入会让所有既有的树外 grader
    无法通过协议的 ``isinstance`` 检查。没有它的 grader 仍会在日志中
    记录名称,只是不记录任何配置。
    """
    if grader is None:
        return None, {}
    hook = getattr(grader, "config", None)
    if not callable(hook):
        return grader.name, {}
    return grader.name, cast("dict[str, Any]", dict(hook()))


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _write_action_log(
    record: Record,
    log_dir: str,
    run_stamp: str,
    action_space: Box,
) -> str | None:
    """原子化地持久化一个 trial 实际执行的动作;写入失败时降级处理。"""
    trial_id = f"{_safe(record.scene_id)}-e{record.epoch}"
    relative_path = Path("actions") / run_stamp / f"{trial_id}.jsonl"
    path = Path(log_dir) / relative_path
    semantics = action_space.semantics
    labels = semantics.dim_labels if semantics is not None else None
    try:
        lines = [
            json.dumps(
                {
                    "kind": "header",
                    "run_id": run_stamp,
                    "scene_id": record.scene_id,
                    "epoch": record.epoch,
                    "action_dim": action_space.dim,
                    "labels": labels,
                },
                allow_nan=False,
            )
        ]
        lines.extend(
            json.dumps(
                {
                    "t": step.t,
                    "action": [float(value) for value in np.asarray(step.action.data).ravel()],
                },
                allow_nan=False,
            )
            for step in record.steps
        )
        payload = "\n".join(lines) + "\n"

        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except (OSError, ValueError) as exc:
        warnings.warn(
            f"Action log disabled for this trial after {type(exc).__name__}: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    return relative_path.as_posix()


# 匹配凭据类 key 的正则,按其最后一个下划线分隔的部分判断:
# "api_key"、"hf_token"、"password" 会命中;"max_tokens" 与 "api_key_env"
# (命名的是环境变量本身而非其值) 不命中。
_SECRET_KEY = re.compile(
    r"(?i)(^|_)(api_?key|secret|token|password|passwd|credentials?|authorization"
    r"|access_?key|private_?key)$"
)
_REDACTED = "<redacted>"


def _describe(value: Any, depth: int = 0) -> Any:
    """生成 ``value`` 的 JSON 安全描述以写入记录,凭据类的 key 会被遮蔽。

    对象变成 ``{"type": "module.Class", ...public attributes}``,因此
    action manager 或 guard 链会连同其参数一并被记录。超过 64 个值的
    数组按形状概述。递归在深度 4 处停止。
    """
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, np.generic):
        return _describe(value.item(), depth)
    if isinstance(value, np.ndarray):
        if value.size > 64:
            return {"type": "ndarray", "shape": list(value.shape), "dtype": str(value.dtype)}
        return _describe(value.tolist(), depth)
    if depth >= 4:
        return f"<{type(value).__name__}>"
    if isinstance(value, Mapping):
        return {
            str(key): _REDACTED
            if _SECRET_KEY.search(str(key)) and item is not None
            else _describe(item, depth + 1)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set, frozenset)):
        items = sorted(value, key=repr) if isinstance(value, (set, frozenset)) else value
        return [_describe(item, depth + 1) for item in items]
    attributes = getattr(value, "__dict__", None)
    described: dict[str, Any] = {"type": f"{type(value).__module__}.{type(value).__qualname__}"}
    if isinstance(attributes, dict):
        public = {key: item for key, item in attributes.items() if not key.startswith("_")}
        described.update(_describe(public, depth))
    # 可选的 config() 上报其私有持有的设置(如 guard 解析出的限制),
    # 因此不同设置的运行记录在日志中仍可区分。
    config = getattr(value, "config", None)
    if callable(config) and not isinstance(value, type):
        try:
            reported = config()
        except Exception as exc:
            described["config_error"] = f"{type(exc).__name__}: {exc}"
        else:
            if isinstance(reported, Mapping):
                # 重新计算深度预算:hook 自身的(少量)设置即使在该对象
                # 位于 guard 链深处时也必须被保留下来。
                described["config"] = _describe(reported)
    return described


def _write_atomic(path: Path, payload: str) -> None:
    """经由一个 fsync 过的临时文件把 ``payload`` 写入 ``path``。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _finite(value: Any) -> Any:
    """把 ``value`` 任意深度处的非有限浮点数替换为字符串(``"nan"``、``"inf"``)。"""
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, Mapping):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    return value


def _record_json(value: Any, indent: int | None = None) -> str:
    """面向记录文件的严格 JSON;json 无法编码的值会被描述而非抛错。

    任意位置的(Scene 或 rubric 元数据、grader 配置中的)非有限浮点数
    都写成字符串,与非有限动作值的处理一致,这样一个 NaN 永远不会
    让 trial 丢失它的记录。
    """
    return json.dumps(_finite(value), indent=indent, allow_nan=False, default=_describe)


def _write_record(
    record: Record,
    records_dir: Path,
    log_dir: Path,
    events: tuple[dict[str, Any], ...],
    configuration: dict[str, Any],
    action_space: Box,
) -> str | None:
    """持久化一个 trial 的记录目录;返回其相对 ``log_dir`` 的路径,或 None。

    ``record.json`` 保存身份、配置、终止信息与事件;
    ``chunks.jsonl`` 先写一行 header,之后每个产出的 chunk 占一行。
    非有限动作值写成字符串(``"nan"``、``"inf"``),因此导致 trial
    失败的 chunk 仍按 policy 实际产出的样子被记录。
    """
    directory = records_dir / f"{_safe(record.scene_id)}-e{record.epoch}"
    semantics = action_space.semantics
    document = {
        "record_id": record.record_id,
        "run_id": records_dir.name,
        "scene_id": record.scene_id,
        "epoch": record.epoch,
        "seed": record.seed,
        "status": record.status,
        "error": record.error,
        "termination": {
            "reason": record.termination_reason,
            "detail": record.termination_detail,
            "terminated": record.terminated,
            "truncated": record.truncated,
        },
        "steps": len(record.steps),
        "chunks": len(record.chunks),
        "actions": record.metadata.get("actions"),
        "configuration": configuration,
        "events": list(events),
    }
    header = {
        "kind": "header",
        "record_id": record.record_id,
        "action_dim": action_space.dim,
        "labels": semantics.dim_labels if semantics is not None else None,
    }
    try:
        # policy、scorer 或 rubric 提供的值(numpy 标量、NaN 延迟、
        # 任意元数据)都经过 _describe,因此存储会以警告降级,
        # 而不会逃出 eval() 并丢失这次运行。
        lines = [_record_json(header)]
        lines.extend(
            _record_json(
                {
                    "t": chunk.t,
                    "actions": [_describe(action.tolist()) for action in chunk.actions],
                    "terminal": None
                    if chunk.terminal is None
                    else {"kind": chunk.terminal.kind, "reason": chunk.terminal.reason},
                    "latency_s": _describe(chunk.latency_s),
                    "wall_s": _describe(chunk.wall_s),
                }
            )
            for chunk in record.chunks
        )
        record_json = _record_json(document, indent=2) + "\n"
        # 两份负载都先编码再写任何文件,因此编码失败绝不会
        # 留下残缺的记录目录。
        _write_atomic(directory / "chunks.jsonl", "\n".join(lines) + "\n")
        _write_atomic(directory / "record.json", record_json)
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        warnings.warn(
            f"Record storage disabled for this trial after {type(exc).__name__}: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    return directory.relative_to(log_dir).as_posix()


def _git_commit() -> str | None:
    """*当前工作目录*所属仓库的 HEAD commit(若存在)。

    这里刻意取调用方的仓库(驱动评测的代码),而非 Inspect Robots
    自身的安装。当工作树有未提交的改动时追加 ``-dirty`` 后缀,
    因此日志绝不会悄无声息地声称一个干净的 commit。
    """

    def _git(*args: str) -> subprocess.CompletedProcess[str] | None:
        try:
            return subprocess.run(
                ["git", *args],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None

    head = _git("rev-parse", "HEAD")
    if head is None or head.returncode != 0 or not head.stdout.strip():
        return None
    commit = head.stdout.strip()
    tree = _git("status", "--porcelain")
    if tree is None or tree.returncode != 0:
        return None
    if tree.stdout.strip():
        commit += "-dirty"
    return commit


class _CriticalSinkError(Exception):
    """把 critical sink 的失败携带过其余 sink 的扇出过程。"""

    def __init__(self, original: Exception) -> None:
        super().__init__(str(original))
        self.original = original


class _Broadcast:
    """把 sink 生命周期扇出到多个 sink,并保持 hook 顺序。"""

    def __init__(self, sinks: list[LogSink]):
        self._sinks = sinks
        # critical sink(权威日志)优先被服务,因此最终写入失败会在
        # 任何 sink 丢弃自己的记录之前被察觉。
        self._ordered = sorted(sinks, key=lambda s: not getattr(s, "critical", False))
        policy_message_hooks: list[Callable[[int, Sequence[Any]], None]] = []
        for sink in sinks:
            hook = getattr(sink, "log_policy_messages", None)
            if callable(hook):
                policy_message_hooks.append(hook)
        self._policy_message_hooks = policy_message_hooks
        # 本 trial 中抛出过异常的 transcript hook:在下一次 on_trial_start
        # 之前跳过,保持 plan 0020 的按 trial 失败锁存语义。
        self._failed_message_hooks: set[int] = set()
        if policy_message_hooks:
            self.log_policy_messages = self._fan_policy_messages

    @staticmethod
    def _safe_call(
        sink: Any,
        method_name: str,
        fn: Callable[..., Any],
        *args: Any,
        may_be_critical: bool = True,
    ) -> bool:
        """调用一个 sink hook 并隔离其失败;返回是否成功。

        失败的 sink 只发出警告,而不中止评测或饿死其余 sink (#511),
        除非它声明了 ``critical = True``(权威 ``JsonLogSink``):此时
        错误会在每个 sink 都被提供过该 hook 之后重新抛出,
        因此丢失的评测日志绝不会被报告为成功。
        """
        try:
            fn(*args)
        except (SafetyAbort, EmbodimentFault):
            raise
        except Exception as exc:
            if may_be_critical and getattr(sink, "critical", False):
                raise _CriticalSinkError(exc) from exc
            sink_name = type(sink).__name__ if sink is not None else "LogSink"
            warnings.warn(
                f"LogSink {sink_name}.{method_name}() failed with {type(exc).__name__}: {exc}",
                RuntimeWarning,
                stacklevel=3,
            )
            return False
        return True

    def _fan_out(self, method_name: str, *args: Any, optional: bool = False) -> None:
        """把一个 hook 提供给每个 sink,然后浮现 critical sink 的失败。

        ``optional`` hook 是鸭子类型的:没有同名可调用属性的 sink 会被
        跳过。critical sink 先运行;若其中一个失败,标记了
        ``discards_on_eval_end`` 的 sink (会删除自身的实时快照) 被跳过,
        从而保住这次运行唯一幸存的记录。
        """
        failure: Exception | None = None
        for s in self._ordered:
            hook: Any = getattr(s, method_name, None)
            if optional and not callable(hook):
                continue
            if (
                failure is not None
                and method_name == "on_eval_end"
                and getattr(s, "discards_on_eval_end", False)
            ):
                # 保留这份记录;并告知该 sink,使后续运行也不会删除它
                # (eval_set 会跨 task 复用 sink)。
                retain = getattr(s, "retain_snapshot", None)
                if callable(retain):
                    retain()
                continue
            try:
                self._safe_call(s, method_name, hook, *args)
            except _CriticalSinkError as exc:
                if failure is None:
                    failure = exc.original
                else:
                    warnings.warn(
                        f"LogSink {type(s).__name__}.{method_name}() also failed with "
                        f"{type(exc.original).__name__}: {exc.original}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
        if failure is not None:
            raise failure

    def _fan_policy_messages(self, t: int, messages: Sequence[Any]) -> None:
        for index, hook in enumerate(self._policy_message_hooks):
            if index in self._failed_message_hooks:
                continue
            sink = getattr(hook, "__self__", None)
            # 永远不算 critical:反正 rollout 会把 transcript 错误降级为
            # "流式关闭",因此失败的 hook 只发出警告并在本 trial 内锁存。
            ok = self._safe_call(
                sink, "log_policy_messages", hook, t, messages, may_be_critical=False
            )
            if not ok:
                self._failed_message_hooks.add(index)

    def bind_spaces(self, action_space: Box, observation_space: ObservationSpace) -> None:
        """把解析出的空间提供给声明了 bind_spaces hook 的 sink。

        与 ``log_policy_messages`` 一样是鸭子类型:没有该属性的 sink
        不受影响,因此 sink 协议保持不变。
        """
        self._fan_out("bind_spaces", action_space, observation_space, optional=True)

    def bind_frames_dir(self, frames_dir: str | None) -> None:
        """把本次运行的帧目录提供给声明了该可选 hook 的 sink。"""
        self._fan_out("bind_frames_dir", frames_dir, optional=True)

    def bind_scenes(self, scenes: Sequence[Scene]) -> None:
        """把本次运行的 Scene 提供给声明了该可选 hook 的 sink。"""
        self._fan_out("bind_scenes", scenes, optional=True)

    def on_eval_start(self, spec: EvalSpec) -> None:
        self._fan_out("on_eval_start", spec)

    def on_trial_start(self, scene_id: str, epoch: int) -> None:
        self._failed_message_hooks.clear()
        self._fan_out("on_trial_start", scene_id, epoch)

    def log_step(
        self, t: int, observation: Observation, action: Action, result: StepResult
    ) -> None:
        self._fan_out("log_step", t, observation, action, result)

    def on_trial_end(self, record: Record) -> None:
        self._fan_out("on_trial_end", record)

    def on_eval_end(self, log: EvalLog) -> None:
        self._fan_out("on_eval_end", log)


def _survivor_warning(log: EvalLog) -> str | None:
    """描述那些没有任何干净 Scene 支撑其指标的 "success",否则返回 ``None``。

    ``fail_on_error`` 决定出错的 trial 是否让运行失败。当它容忍了出错
    而每个 Scene 又都出错时,指标只能建立在幸存的 trial 之上,却可能
    看起来完全正常 (issue #440),因此向调用方和读者发出警告,
    而不是直接改写状态。
    """
    if log.status != "success" or not log.samples:
        return None
    if any(scene.status != "error" for scene in log.samples):
        return None
    errored, total = log.results.errored_trials, log.results.total_trials
    return (
        f"no scene completed cleanly ({errored} of {total} trial(s) errored); "
        "metrics may rest on a surviving minority of trials"
    )


def eval(
    task: Task | str,
    policy: Policy | str,
    embodiment: Embodiment | str,
    *,
    log_dir: str = "logs",
    sinks: list[LogSink] | None = None,
    seed: int | None = 0,
    fail_on_error: bool | float = False,
    action_manager: ActionManager | None = None,
    guard: Guard | Sequence[str | Guard] | None = None,
    remap: dict[str, str] | None = None,
    store_frames: bool = False,
    store_actions: bool = True,
    store_records: bool = True,
    operator_input: OperatorInput | None = None,
    before_scoring: Callable[[Record, Scene], None] | None = None,
    grader: Grader | str | None = None,
    environment_id: str | None = None,
    environment_revision: str | None = None,
    policy_checkpoint: str | None = None,
    benchmark: Benchmark | None = None,
) -> list[EvalLog]:
    """在 ``embodiment`` 上用 ``policy`` 运行 ``task``;返回 ``[EvalLog]``。

    ``task``/``policy``/``embodiment`` 可以是对象,也可以是**注册表名称**
    (如 ``policy="scripted"``),经注册表解析。这是 Inspect 风格的易用性
    设计,让日志和 CLI 保持可复现。由注册表名称解析出的 embodiment 归
    ``eval()`` 所有,会在运行结束时被关闭(即使中途停止);调用方构造的
    embodiment 对象保持打开,其生命周期归调用方负责。

    ``seed=None`` 会从操作系统抽取一个新种子并记入日志,因此一次
    "未设种子"的运行事后仍可复现(且与 ``seed=0`` 相区分)。

    ``fail_on_error`` 对 ``PolicyError`` 遵循 Inspect 语义(``True`` =
    首次出错即失败,``False`` = 永不,``0<x<1`` = 比例,``x>1`` = 次数),
    在每个 trial 之后检查。``EmbodimentFault``/``SafetyAbort`` 无论如何
    都会中止。出错的 trial 会被记录(其部分轨迹会送达 sink),但永不
    参与打分,因此失败的 trial 无法伪装成指标中的数据;它通过
    ``SceneResult.status`` 和 ``SceneResult.epochs`` 中的空条目保持可见。

    一次**所有** trial 都出错的运行(没有任何东西被打分)总是以
    ``status == "error"`` 结束,与 ``fail_on_error`` 无关。一次没有
    Scene 干净完成的运行保留 ``fail_on_error`` 赋予它的状态,但会发出
    ``UserWarning`` (issue #440):其指标可能建立在少数幸存的 trial 之上。

    rollout 期间按下 Ctrl-C 会记录这个不完整的 trial 并写出一份
    ``status == "cancelled"`` 的日志,然后在 ``on_eval_end`` 完成后
    重新抛出该中断(作为链接原中断的 ``KeyboardInterrupt`` 子类)。
    在 rollout 调用之外(打分、reducer 或日志组装期间)发生的中断,
    或取消处理过程中的第二次中断,仍可能阻止日志被写出。

    设置 ``store_frames`` 时,相机帧以二进制 side-car (R5) 的形式流式
    写入 ``<log_dir>/frames``,而不是留在内存中。

    ``store_actions`` 默认为 ``True``,把每个 trial 完整执行的动作序列
    以原子 JSONL side-car 的形式写入 ``<log_dir>/actions``。
    ``actions`` 这个 trial 元数据 key 由框架保留。将 ``store_actions``
    设为 ``False`` 可禁用这些文件。

    ``store_records`` 默认为 ``True``,在 ``<log_dir>/records/<run>/`` 下
    为每个 trial 写一个目录:``record.json``(记录 id、解析出的该 trial
    配置(凭据类的值已被遮蔽)、终止信息和全部事件)以及
    ``chunks.jsonl``(policy 实际产出的每个动作 chunk 及其推理延迟)。
    日志在 ``SceneResult.record_dirs`` 中列出每个 trial 的目录。
    写入失败会降级为 ``RuntimeWarning``。

    ``benchmark`` 把这个 task 所属的
    [`Benchmark`][inspect_robots.benchmark.Benchmark](其名称与版本)
    记录为 ``EvalSpec.benchmark``;
    由 [`eval_benchmark`][inspect_robots.benchmark.eval_benchmark] 设置。

    ``guard`` 是一个 guard 对象,或一个由已注册的 guard 规格
    (``"clamp"``、``"delta-limit:max_delta=0.02"``)与 guard 对象组成的
    列表,按顺序应用;``None`` 表示放行所有动作。

    ``operator_input`` 提供有人值守控制台的输入;``None`` 禁用该通道。

    在 grader 运行之前,embodiment 可选的鸭子类型 ``observe_parked()``
    hook 可把机器人移动到停放/休息位姿,使相机无遮挡地看到场景,
    并返回一条新鲜的 ``Observation``。返回 ``None`` 表示拒绝。其他失败
    会降级为 ``RuntimeWarning`` 并改用最后一步的帧进行打分,但
    ``SafetyAbort`` 和 ``EmbodimentFault`` 除外,它们会中止评测。

    对每个将要被打分的 trial,``before_scoring`` 恰好被调用一次
    (出错或取消的 trial 会被记录但不参与打分,不会触发它),时机在
    rollout 返回之后、scorer 运行之前。它可以改写记录,例如捕获
    ``Record.operator_judgement`` (R6) 供 ``operator`` scorer 读取,
    以及一并捕获 ``Record.operator_note``(会被记录但永不参与打分)。
    它抛出的异常会传播给调用方。注意它与 ``LogSink.on_trial_end``
    分别位于打分的*两侧*。

    ``grader`` 是同一接缝的组件形式:一个
    [`Grader`][inspect_robots.grader.Grader] 对象或注册表名称,其
    ``grade`` 方法成为打分前的 hook。``grader`` 与 ``before_scoring``
    二选一,不可都传 (``ConfigError``);用 ``grader=None`` 关闭打分
    (注册表名 ``"none"`` 是 CLI 词汇,不是 API 取值)。

    若 policy 与 embodiment 不兼容,抛出
    [`CompatibilityError`][inspect_robots.errors.CompatibilityError]
    (在任何 rollout 之前快速失败);若 epoch reducer 无效(包括
    ``pass_at_<k>`` 的计划 Epoch 数少于 ``k`` 的情形),或 grader 的
    ``preflight()`` 请求被拒绝(在任何字符串组件被解析之前检查),
    抛出 [`ConfigError`][inspect_robots.errors.ConfigError]。grader 尝试
    打分但失败的 trial 会被 ``operator`` scorer 记为弃权,运行随后以
    ``status == "error"`` 和一条 "N of M trial(s) ungraded" 消息结束。
    """
    if not isinstance(fail_on_error, bool) and not (
        isinstance(fail_on_error, (int, float))
        and math.isfinite(fail_on_error)
        and fail_on_error >= 0
    ):
        raise ConfigError(
            f"fail_on_error must be a boolean or finite float >= 0, got {fail_on_error!r}"
        )

    from inspect_robots.registry import resolve

    before_scoring, resolved_grader = _grading_hook(grader, before_scoring)
    # 在解析字符串组件之前:会拒绝所有 trial 的 grader 必须在打开
    # 任何机器人连接之前就失败 (plan 0085)。
    _preflight_grader(resolved_grader)
    owns_embodiment = isinstance(embodiment, str)
    task = cast(Task, resolve("task", task)) if isinstance(task, str) else task
    policy = cast(Policy, resolve("policy", policy)) if isinstance(policy, str) else policy
    embodiment = (
        cast(Embodiment, resolve("embodiment", embodiment))
        if isinstance(embodiment, str)
        else embodiment
    )
    try:
        return _run_eval(
            task,
            policy,
            embodiment,
            log_dir=log_dir,
            sinks=sinks,
            seed=seed,
            fail_on_error=fail_on_error,
            action_manager=action_manager,
            guard=guard,
            remap=remap,
            store_frames=store_frames,
            store_actions=store_actions,
            store_records=store_records,
            operator_input=operator_input,
            before_scoring=before_scoring,
            grader_identity=_grader_identity(resolved_grader),
            environment_id=environment_id,
            environment_revision=environment_revision,
            policy_checkpoint=policy_checkpoint,
            benchmark=benchmark,
        )
    finally:
        # 关闭我们打开的东西:注册表解析出的 embodiment 即使在运行
        # 中止时也会被释放,因此真实机器人绝不会泄漏连接。
        if owns_embodiment:
            embodiment.close()


def _run_eval(
    task: Task,
    policy: Policy,
    embodiment: Embodiment,
    *,
    log_dir: str,
    sinks: list[LogSink] | None,
    seed: int | None,
    fail_on_error: bool | float,
    action_manager: ActionManager | None,
    guard: Guard | Sequence[str | Guard] | None,
    remap: dict[str, str] | None,
    store_frames: bool,
    store_actions: bool,
    store_records: bool,
    operator_input: OperatorInput | None,
    before_scoring: Callable[[Record, Scene], None] | None,
    grader_identity: tuple[str | None, dict[str, Any]],
    environment_id: str | None = None,
    environment_revision: str | None = None,
    policy_checkpoint: str | None = None,
    benchmark: Benchmark | None = None,
) -> list[EvalLog]:
    """[`eval`][inspect_robots.eval.eval] 的主体,在解析与所有权确定之后。"""
    from inspect_robots.logging.json_log import JsonLogSink
    from inspect_robots.session import adopts_embodiment_verdict
    from inspect_robots.types import Observation

    # 适应 embodiment 的 policy (plan 0008 §3c):可选的 bind() hook 在
    # 兼容性检查之前运行,让 policy 可以采用 embodiment 的空间。
    # 鸭子类型:bind 不属于 Policy 协议,因此既有 policy 不受影响。
    bind = getattr(policy, "bind", None)
    if callable(bind):
        bind(embodiment.info)
    _bind_contributed_tools(policy, embodiment)

    # 在接触任何硬件/仿真之前,对不兼容的配对快速失败。
    # 这还会在解析出的 horizon 暴露给适配器之前,校验按秒计时的
    # task 所需的 embodiment 频率 (plan 0026)。
    report = assert_compatible(policy, embodiment, task, remap=remap)
    # 软性不匹配(如动作坐标系差异)允许以降低的保证进行 rollout,
    # 但调用方必须看到它们:把每个警告项浮现为 Python UserWarning,
    # 而不是悄悄丢弃这份报告 (issue #593)。
    for issue in report.warnings:
        warnings.warn(
            f"compatibility warning [{issue.code}]: {issue.message}",
            UserWarning,
            stacklevel=3,  # 指向调用方的 eval(...) 调用,与幸存者警告一致
        )
    task_envelope = task.resolve_envelope(embodiment.info.control_hz)

    # 感知 horizon 的 embodiment (plan 0013):可选的 bind_task() hook 在
    # 兼容性检查之后运行,使适配器在接触任何硬件之前收到解析出的
    # rollout 包络(例如用于操作员倒计时)。鸭子类型:bind_task 不属于
    # Embodiment 协议。
    bind_task = getattr(embodiment, "bind_task", None)
    if callable(bind_task):
        bind_task(task_envelope)

    # 感知 horizon 的 policy (plan 0013 已预见到这一点):可选的 bind_task() hook
    policy_bind_task = getattr(policy, "bind_task", None)
    if callable(policy_bind_task):
        policy_bind_task(task_envelope)

    epoch_spec = task.epoch_spec
    # 在任何 rollout 之前解析出每个 Scene 的 rubric scorer,使错误的
    # 注册表名称或重复项快速失败,而不是在耗费了机器人时间之后。
    scene_rubrics = {scene.id: task.rubrics_for(scene) for scene in task.scenes}
    scene_scorers = {
        scene_id: [(rubric.name, rubric.resolve_scorer()) for rubric in rubrics]
        for scene_id, rubrics in scene_rubrics.items()
    }
    rubric_names = list(
        dict.fromkeys(name for pairs in scene_scorers.values() for name, _ in pairs)
    )
    # 在任何 rollout 运行之前,对未知/无效的 epoch reducer 快速失败。
    try:
        get_reducer(epoch_spec.reducer)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    # 需要比计划更多 Epoch 的 reducer 绝不可能成功;在耗费机器人时间
    # 之前言明。弃权仍在打分阶段检查。
    min_epochs = reducer_min_epochs(epoch_spec.reducer)
    if epoch_spec.count < min_epochs:
        raise ConfigError(
            f"epoch reducer {epoch_spec.reducer!r} needs at least {min_epochs} epochs, "
            f"but the task plans {epoch_spec.count}; raise Epochs.count or lower k"
        )

    if seed is None:
        # 抽取并记录一个真实种子,使运行事后仍可复现;None 绝不能悄悄
        # 等同于 seed=0 (见 derive_seed)。
        seed = int.from_bytes(os.urandom(4), "little")

    sink_list: list[LogSink] = sinks if sinks is not None else [JsonLogSink(log_dir)]
    bus = _Broadcast(sink_list)
    action_manager = action_manager or DefaultActionManager(policy.config.replan_interval)
    if isinstance(guard, (list, tuple)):
        guard = build_guard(guard, embodiment.info.action_space)
    guard = cast(Guard | None, guard) or PassThroughGuard()

    # 每次运行一个子目录:trial id 会跨运行重复 (scene-epoch),
    # 共享目录会悄悄覆盖上一次运行的帧或 transcript。
    run_stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S") + f"_{uuid.uuid4().hex[:8]}"

    frame_store: FrameStore | None = None
    if store_frames:
        frame_store = FrameStore(str(Path(log_dir) / "frames" / run_stamp))

    grader_name, grader_config = grader_identity
    spec = EvalSpec(
        task=task.name,
        policy=policy.info.name,
        embodiment=embodiment.info.name,
        created=_now_iso(),
        inspect_robots_version=__version__,
        git_commit=_git_commit(),
        policy_config=_describe(asdict(policy.config)),
        embodiment_info={
            "control_hz": embodiment.info.control_hz,
            "is_simulated": embodiment.info.is_simulated,
            "capabilities": sorted(embodiment.info.capabilities),
            "morphology": getattr(embodiment.info, "morphology", None),
            "evaluation_interface": _evaluation_interface(embodiment),
        },
        grader=grader_name,
        grader_config=grader_config,
        seed=seed,
        max_steps=task_envelope.max_steps,
        max_seconds=task.max_seconds,
        rubrics=[rubric.describe() for rubric in task.task_rubrics],
        reducer=epoch_spec.reducer,
        benchmark=benchmark.describe() if benchmark is not None else None,
        environment_id=environment_id or getattr(embodiment.info, "environment_id", None),
        environment_revision=environment_revision
        or getattr(embodiment.info, "environment_revision", None),
        policy_checkpoint=policy_checkpoint or getattr(policy.info, "checkpoint", None),
    )
    records_dir: Path | None = Path(log_dir) / "records" / run_stamp if store_records else None
    run_configuration = {
        "task": task.name,
        "inspect_robots_version": spec.inspect_robots_version,
        "git_commit": spec.git_commit,
        "seed": seed,
        "max_steps": task_envelope.max_steps,
        "max_seconds": task.max_seconds,
        "policy": {
            "name": spec.policy,
            "checkpoint": spec.policy_checkpoint,
            "config": spec.policy_config,
        },
        "embodiment": {"name": spec.embodiment, **spec.embodiment_info},
        "action_manager": _describe(action_manager),
        "guard": _describe(guard),
        "grader": {"name": spec.grader, "config": spec.grader_config},
    }
    bus.bind_spaces(embodiment.info.action_space, embodiment.info.observation_space)
    bus.bind_frames_dir(str(frame_store.root) if frame_store is not None else None)
    bus.bind_scenes(task.scenes)
    bus.on_eval_start(spec)

    started = time.perf_counter()
    started_iso = _now_iso()

    scene_results: list[SceneResult] = []
    all_latencies: list[float] = []
    total_steps = 0
    total_trials = 0
    status = "success"
    error: str | None = None
    error_count = 0
    errored_trials = 0
    graded_attempts = 0
    ungraded_trials = 0
    first_grading_error: str | None = None
    abstentions: dict[str, int] = {}

    halted = False
    stopped = False
    cancelled_exc: _CancelledTrial | None = None
    # 由评测接口 hook(在任何 trial 之外)抛出的 SafetyAbort/
    # EmbodimentFault 会在日志写出后重新抛出,因此 eval_set() 会停止
    # 向刚刚故障的平台继续派发 task。
    halt_exc: BaseException | None = None
    # 比例阈值是占整个评测的份额,因此分母是本次运行打算尝试的全部
    # trial。若用"迄今完成数"作分母,首个错误就是 1/1 = 100%,
    # 会触发任何低于 1 的阈值。
    planned_trials = len(task.scenes) * epoch_spec.count
    for scene in task.scenes:
        rubrics = scene_rubrics[scene.id]
        # grader 读取该 Scene 的生效 rubric,即 task 的 rubric 与其自身合并后的结果。
        graded_scene = replace(scene, rubrics=rubrics)
        per_scorer_scores: dict[str, list[Score]] = {
            name: [] for name, _ in scene_scorers[scene.id]
        }
        epoch_dicts: list[dict[str, float | None]] = []
        judgements: list[str | None] = []
        judgement_sources: list[str | None] = []
        notes: list[str | None] = []
        trial_metadatas: list[dict[str, Any]] = []
        termination_reasons: list[str | None] = []
        termination_details: list[str | None] = []
        operator_messages: list[tuple[dict[str, Any], ...]] = []
        policy_transcripts: list[Any] = []
        record_ids: list[str | None] = []
        record_dirs: list[str | None] = []
        trial_events: list[tuple[dict[str, Any], ...]] = []
        scene_metadata = _json_safe_scene_metadata(scene.metadata)
        scene_status = "success"
        scene_error: str | None = None

        for epoch in range(epoch_spec.count):
            trial_seed = derive_seed(seed, scene.init_seed, epoch)
            # 评测接口在 trial 存在之前运行:失败的检查会停止运行且不
            # 记录任何 trial(失败的 home() 会先执行 park,因为它可能
            # 已经移动了平台)。
            not_ready, pre_trial_halt = _before_trial(embodiment, scene, epoch)
            if not_ready is not None:
                halt_exc = halt_exc or pre_trial_halt
                status = "error"
                error = not_ready
                scene_status = "error"
                scene_error = not_ready
                stopped = True
                break
            try:
                bus.on_trial_start(scene.id, epoch)
            except Exception:
                # home() 已移动平台之后 critical sink 失败的情形:
                # 在失败逃出 eval() 之前先 park。
                _park_before_escape(embodiment)
                raise
            record: Record | None = None
            policy_start_failed = False
            on_trial_start = getattr(policy, "on_trial_start", None)
            if callable(on_trial_start):
                try:
                    on_trial_start(scene.id, epoch, log_dir, run_stamp)
                except Exception as exc:
                    policy_start_failed = True
                    error_count += 1
                    scene_status = "error"
                    scene_error = f"policy.on_trial_start failed: {exc}"
                    record = Record(
                        scene_id=scene.id,
                        epoch=epoch,
                        seed=trial_seed,
                        status="error",
                        error=scene_error,
                    )
            if not policy_start_failed:
                try:
                    record = rollout(
                        policy,
                        embodiment,
                        scene,
                        max_steps=task_envelope.max_steps,
                        horizon_reason=(
                            "max_seconds" if task.max_seconds is not None else "max_steps"
                        ),
                        seed=trial_seed,
                        epoch=epoch,
                        action_manager=action_manager,
                        guard=guard,
                        sink=bus,
                        frame_store=frame_store,
                        operator_input=operator_input,
                    )
                except _CancelledTrial as exc:
                    status = "cancelled"
                    error = str(exc)
                    scene_status = "cancelled"
                    scene_error = error
                    halted = True
                    cancelled_exc = exc
                    record = exc.record
                except (EmbodimentFault, SafetyAbort) as exc:
                    # 硬件/安全失败总是中止整个评测;不完整的 trial
                    # 记录(若有)会在下方保留。
                    status = "error"
                    error = f"{type(exc).__name__}: {exc}"
                    scene_status = "error"
                    scene_error = error
                    halted = True
                    record = exc.record
                except PolicyError as exc:
                    error_count += 1
                    scene_status = "error"
                    scene_error = f"{type(exc).__name__}: {exc}"
                    record = exc.record or Record(
                        scene_id=scene.id,
                        epoch=epoch,
                        seed=trial_seed,
                        status="error",
                        error=scene_error,
                    )
                except Exception:
                    # rollout() 透传的其他任何异常(帧存储或 critical sink
                    # 在 trial 中途失败、来自 policy 的配置错误)都仍留下
                    # 一个已移动的平台:先 park。
                    _park_before_escape(embodiment)
                    raise

            if record is not None:
                total_trials += 1
                total_steps += len(record.steps)
                all_latencies.extend(record.inference_latencies)
                if record.status != "success":
                    # 未成功的 trial 不参与打分:不完整的 trial 绝不能
                    # 伪装成数据(例如一个 inf 最小距离会污染指标均值)。
                    # 它通过 status 保持可见。
                    epoch_dicts.append({})
                    if record.status == "error":
                        errored_trials += 1
                    judgements.append(None)
                    judgement_sources.append(None)
                    notes.append(None)
                else:
                    if before_scoring is not None:
                        # hook 只会看到 scorer 将要读取的那些 trial;
                        # 对崩溃的 trial 给出的操作员判定是无效数据
                        # (出错的 trial 永不参与打分)。
                        if record.operator_judgement is None and not adopts_embodiment_verdict(
                            record, graded_scene
                        ):
                            observe_parked = getattr(embodiment, "observe_parked", None)
                            if callable(observe_parked):
                                try:
                                    parked_observation = observe_parked()
                                except (SafetyAbort, EmbodimentFault):
                                    _park_before_escape(embodiment)
                                    raise
                                except Exception as exc:
                                    warnings.warn(
                                        "embodiment.observe_parked() failed with "
                                        f"{type(exc).__name__}: {exc}; grading from "
                                        "last-step frames",
                                        RuntimeWarning,
                                        stacklevel=2,
                                    )
                                else:
                                    if isinstance(parked_observation, Observation):
                                        record.parked_observation = parked_observation
                                    elif parked_observation is not None:
                                        warnings.warn(
                                            "embodiment.observe_parked() returned "
                                            f"{type(parked_observation).__name__}; expected "
                                            "Observation or None; grading from last-step frames",
                                            RuntimeWarning,
                                            stacklevel=2,
                                        )
                        try:
                            before_scoring(record, graded_scene)
                        except Exception:
                            # 不捕获 BaseException:在判定提示处按下
                            # Ctrl-C 属于取消,而取消的运行绝不执行 park。
                            _park_before_escape(embodiment)
                            raise
                        graded_attempts += 1
                        grading_error = record.metadata.get("grading_error")
                        if grading_error and record.operator_judgement is None:
                            ungraded_trials += 1
                            if first_grading_error is None:
                                first_grading_error = str(grading_error)
                    epoch_values: dict[str, float | None] = {}
                    judged = _judged_rubric(record, scene_scorers[scene.id])
                    for rubric_name, scorer in scene_scorers[scene.id]:
                        try:
                            if (
                                judged is not None
                                and rubric_name != judged
                                and _reads_judgement(scorer)
                            ):
                                # 每个 trial 只有一份判定:它计入它被给出的
                                # 那个 rubric;其余 rubric 在被判定之前弃权。
                                score = Score(value=None, explanation="not judged in the run")
                            else:
                                score = scorer(record, scene.target)
                            value = value_to_float(score.value)
                        except (SafetyAbort, EmbodimentFault):
                            # 中止信号不是打分错误:若在这里吞掉它们,
                            # 明确的安全中止或硬件故障之后仍会开始
                            # 下一次 rollout。
                            _park_before_escape(embodiment)
                            raise
                        except Exception as exc:
                            # scorer 失败降级为一条错误日志:它绝不能使评测
                            # 崩溃并丢失已运行的 trial。简写 rubric 的名字
                            # 就是其 scorer 的名字:只说一次。
                            subject = (
                                f"scorer {scorer.name!r}"
                                if rubric_name == scorer.name
                                else f"rubric {rubric_name!r} (scorer {scorer.name!r})"
                            )
                            detail = f"{subject} failed: {exc}"
                            scene_status = "error"
                            scene_error = (
                                detail if scene_error is None else f"{scene_error}; {detail}"
                            )
                            if status == "success":
                                status = "error"
                                error = detail
                            continue
                        per_scorer_scores[rubric_name].append(score)
                        epoch_values[rubric_name] = value
                        if value is None:
                            abstentions[rubric_name] = abstentions.get(rubric_name, 0) + 1
                    epoch_dicts.append(epoch_values)
                    # 刻意与判定在同一时刻捕获:这些字段被规定为严格平行,
                    # 因此之后的修改(如来自 policy.on_trial_end)绝不能
                    # 只改到其中一个而漏掉其余。
                    judgements.append(record.operator_judgement)
                    judgement_sources.append(judgement_source(record))
                    notes.append(record.operator_note)

                # 从未复位的 trial 绝不能把上一个 trial 的 policy 状态
                # 挂在本 trial 的身份之下。
                if not policy_start_failed:
                    on_trial_end = getattr(policy, "on_trial_end", None)
                    if callable(on_trial_end):
                        try:
                            on_trial_end(record, log_dir, run_stamp)
                        except Exception as exc:
                            # 命名为 `detail` 而非 `note`:grader 的 note 是
                            # 完全不同的东西,已在上方收集。
                            detail = f"policy.on_trial_end failed: {exc}"
                            scene_status = "error"
                            scene_error = (
                                detail if scene_error is None else f"{scene_error}; {detail}"
                            )
                            if status == "success":
                                status = "error"
                                error = detail

                if store_actions:
                    actions_path = _write_action_log(
                        record,
                        log_dir,
                        run_stamp,
                        embodiment.info.action_space,
                    )
                    if actions_path is not None:
                        record.metadata["actions"] = actions_path

                events = tuple(
                    {"kind": event.kind, "t": event.t, "data": _describe(event.data)}
                    for event in record.events
                )
                record_dir: str | None = None
                if records_dir is not None:
                    record_dir = _write_record(
                        record,
                        records_dir,
                        Path(log_dir),
                        events,
                        {
                            **run_configuration,
                            "trial_seed": trial_seed,
                            "scene": {
                                "id": scene.id,
                                "instruction": scene.instruction,
                                "init_seed": scene.init_seed,
                                "setup": scene.setup,
                                "metadata": scene_metadata,
                            },
                            "rubrics": [rubric.describe() for rubric in rubrics],
                        },
                        embodiment.info.action_space,
                    )
                record_ids.append(record.record_id)
                record_dirs.append(record_dir)
                trial_events.append(events)
                trial_metadatas.append(record.metadata)
                termination_reasons.append(record.termination_reason)
                termination_details.append(record.termination_detail)
                operator_messages.append(
                    tuple(
                        {
                            "t": event.t,
                            "text": event.data["text"],
                            "source": event.data.get("source", "console"),
                        }
                        for event in record.events
                        if event.kind == "operator_message"
                    )
                )
                policy_transcripts.append(record.policy_transcript)
                try:
                    bus.on_trial_end(record)
                except Exception:
                    if cancelled_exc is None:
                        _park_before_escape(embodiment)
                    raise

            # 在每个已运行的 trial 之后 park,使场景可以被手工复位;在
            # 启动失败的 policy 之后也要 park:home() 已经移动了平台。
            # 取消的运行交给 close() 处理:操作员要求它停止。
            if cancelled_exc is None:
                park_failure, park_halt = _park(embodiment)
                if park_failure is not None and halted:
                    warnings.warn(park_failure, RuntimeWarning, stacklevel=2)
                    # trial 自身的中止只结束这个 task,但 park 故障意味着
                    # 平台本身绝不能再运行下一个。
                    halt_exc = halt_exc or park_halt
                elif park_failure is not None:
                    status = "error"
                    error = park_failure
                    scene_status = "error"
                    scene_error = (
                        park_failure if scene_error is None else f"{scene_error}; {park_failure}"
                    )
                    halt_exc = halt_exc or park_halt
                    halted = True

            if halted:
                stopped = True
                break
            if _should_fail(fail_on_error, error_count, planned_trials):
                # 在每个 trial 之后检查,因此 fail_on_error=True 会在首个
                # PolicyError 处停止,而不是跑完该 Scene 的全部 Epoch。
                status = "error"
                error = f"fail_on_error threshold exceeded ({error_count} errors)"
                stopped = True
                break

        reduced: dict[str, float | None] = {}
        for name, scene_scores in per_scorer_scores.items():
            if not scene_scores:
                continue
            try:
                reduced[name] = value_to_float(
                    reduce_scores(epoch_spec.reducer, scene_scores).value
                )
            except Exception as exc:
                # reducer 失败(例如中止后可用 Epoch 数少于 k 时仍用
                # pass_at_k,或对类别分数求均值)降级为一条错误日志:
                # 它绝不能使评测崩溃并丢失这份日志。
                detail = f"reducer {epoch_spec.reducer!r} failed for rubric {name!r}: {exc}"
                scene_status = "error"
                scene_error = detail if scene_error is None else f"{scene_error}; {detail}"
                if status == "success":
                    status = "error"
                    error = detail

        scene_results.append(
            SceneResult(
                scene_id=scene.id,
                status=scene_status,
                reduced=reduced,
                epochs=tuple(epoch_dicts),
                error=scene_error,
                instruction=scene.instruction,
                scene_metadata=scene_metadata,
                operator_judgements=tuple(judgements),
                judgement_sources=tuple(judgement_sources),
                operator_notes=tuple(notes),
                trial_metadata=tuple(trial_metadatas),
                termination_reasons=tuple(termination_reasons),
                termination_details=tuple(termination_details),
                rubrics=tuple(rubric.describe() for rubric in rubrics),
                operator_messages=tuple(operator_messages),
                policy_transcripts=tuple(policy_transcripts),
                record_ids=tuple(record_ids),
                record_dirs=tuple(record_dirs),
                events=tuple(trial_events),
            )
        )
        if stopped:
            break

    if status == "success" and total_trials > 0 and errored_trials == total_trials:
        # 每个 trial 都出错了:没有幸存数据可供 fail_on_error 的偶发
        # 容错机制保护,而一份 "success" 日志会掩盖一次彻底的失败
        # (issue #73)。
        status = "error"
        error = f"all {total_trials} trial(s) errored; nothing was scored"

    if ungraded_trials:
        # grader 在这些 trial 上尝试打分但失败了 (plan 0085)。它们记为
        # 弃权而非判负,但含未打分 trial 的运行绝不能读作干净的成功。
        # 更具体的错误保留其消息并附上数量。
        count = f"{ungraded_trials} of {graded_attempts} trial(s) ungraded"
        if status == "success":
            status = "error"
            error = f"{count}: grader failed ({first_grading_error})"
        else:
            error = "; ".join(part for part in (error, count) if part)

    metrics: dict[str, float | None] = {}
    for name in rubric_names:
        vals = [sr.reduced[name] for sr in scene_results if name in sr.reduced]
        if vals:
            # 弃权不携带判定,因此不计入均值;若某 rubric 的 scorer 在
            # 每个 Scene 上都弃权,则报告 None 而非 0.0。
            voted = [v for v in vals if v is not None]
            metrics[name] = mean(voted) if voted else None

    stats = EvalStats(
        started_at=started_iso,
        completed_at=_now_iso(),
        duration_s=time.perf_counter() - started,
        total_steps=total_steps,
        mean_inference_latency_s=(mean(all_latencies) if all_latencies else None),
        frames_dir=str(frame_store.root) if frame_store is not None else None,
        records_dir=str(records_dir) if records_dir is not None else None,
    )
    log = EvalLog(
        version=EvalLog.SCHEMA_VERSION,
        status=status,
        eval=spec,
        results=EvalResults(
            total_scenes=len(scene_results),
            total_trials=total_trials,
            metrics=metrics,
            errored_trials=errored_trials,
            abstentions=abstentions,
        ),
        stats=stats,
        samples=tuple(scene_results),
        error=error,
    )
    try:
        bus.on_eval_end(log)
    except Exception as exc:
        # 失败的最终写入绝不能吞掉用户的 Ctrl-C 或 hook 中止:否则
        # eval_set 会把 OSError 当作 task 错误,并在一个已要求停止的
        # 平台上继续运行。
        if cancelled_exc is not None:
            raise cancelled_exc from exc
        if halt_exc is not None:
            raise halt_exc from exc
        raise
    survivor_warning = _survivor_warning(log)
    if survivor_warning is not None:
        warnings.warn(survivor_warning, UserWarning, stacklevel=3)
    if cancelled_exc is not None:
        raise cancelled_exc
    if halt_exc is not None:
        # 日志已写出;调用方仍可通过这个中止异常拿到它。
        with contextlib.suppress(AttributeError):
            halt_exc.log = log  # type: ignore[attr-defined]
        raise halt_exc
    return [log]


def _bind_contributed_tools(policy: Policy, embodiment: Embodiment) -> None:
    """把 embodiment 可选的 ``contribute_tools`` 工具库交给接受工具的 policy。

    两个 hook 都是鸭子类型:embodiment 可提供
    ``contribute_tools(action_space) -> ToolLibrary``,使用工具的 policy
    可提供 ``bind_tools(library)``。两者缺一就什么都不发生。
    """
    from inspect_robots.tools import ToolLibrary

    contribute = getattr(embodiment, "contribute_tools", None)
    bind_tools = getattr(policy, "bind_tools", None)
    if not callable(contribute) or not callable(bind_tools):
        return
    tools = contribute(embodiment.info.action_space)
    if not isinstance(tools, ToolLibrary):
        raise ConfigError(
            f"embodiment {embodiment.info.name!r}: contribute_tools returned "
            f"{type(tools).__name__}; expected ToolLibrary"
        )
    bind_tools(tools)


_EVALUATION_HOOKS = ("health", "prepare_trial", "home", "park")


def _evaluation_interface(embodiment: Embodiment) -> list[str]:
    """该 embodiment 提供的评测接口 hook,按调用顺序排列。"""
    return [name for name in _EVALUATION_HOOKS if callable(getattr(embodiment, name, None))]


def _before_trial(
    embodiment: Embodiment, scene: Scene, epoch: int
) -> tuple[str | None, BaseException | None]:
    """运行 ``health``、``prepare_trial`` 和 ``home``(若提供);返回不应启动的原因。

    任何异常、失败的 ``HealthReport`` 或未就绪的 ``Readiness`` 都会停止
    本次运行:在一个刚说了"不"的平台上启动 trial 绝不安全。
    第二个返回值是被抛出的 ``SafetyAbort``/``EmbodimentFault``,
    ``eval()`` 会在写出日志后重新抛出它,使 ``eval_set()`` 也停下来。
    """
    failure = _before_trial_message(embodiment, scene, epoch)
    return (None, None) if failure is None else failure


def _halt_of(exc: BaseException) -> BaseException | None:
    """当 ``exc`` 是中止信号(``SafetyAbort``/``EmbodimentFault``)时返回它,否则返回 None。"""
    return exc if isinstance(exc, (SafetyAbort, EmbodimentFault)) else None


def _before_trial_message(
    embodiment: Embodiment, scene: Scene, epoch: int
) -> tuple[str, BaseException | None] | None:
    trial = f"scene {scene.id!r} epoch {epoch}"
    health = getattr(embodiment, "health", None)
    if callable(health):
        try:
            report = health()
        except Exception as exc:
            return (
                f"embodiment.health() failed before {trial}: {type(exc).__name__}: {exc}",
                _halt_of(exc),
            )
        if not isinstance(report, HealthReport):
            return (
                f"embodiment.health() returned {type(report).__name__}; expected HealthReport",
                None,
            )
        if not report.ok:
            return f"embodiment health check failed before {trial}: {report.summary()}", None
    prepare_trial = getattr(embodiment, "prepare_trial", None)
    if callable(prepare_trial):
        try:
            readiness = prepare_trial(scene)
        except Exception as exc:
            return (
                f"embodiment.prepare_trial() failed before {trial}: {type(exc).__name__}: {exc}",
                _halt_of(exc),
            )
        if not isinstance(readiness, Readiness):
            return (
                f"embodiment.prepare_trial() returned {type(readiness).__name__}; "
                "expected Readiness",
                None,
            )
        if not readiness.ready:
            return (
                f"embodiment not ready for {trial}: {readiness.reason or 'no reason given'}",
                None,
            )
    home = getattr(embodiment, "home", None)
    if callable(home):
        try:
            home()
        except Exception as exc:
            message = f"embodiment.home() failed before {trial}: {type(exc).__name__}: {exc}"
            # home() 在失败之前可能已经移动了平台,因此像任何已运行的
            # trial 一样执行 park;park 被规定为故障后依然安全。
            park_failure, park_halt = _park(embodiment)
            text = message if park_failure is None else f"{message}; {park_failure}"
            return text, _halt_of(exc) or park_halt
    return None


def _reads_judgement(scorer: object) -> bool:
    """``scorer`` 是否依据该 trial 记录的判定打分(operator 家族)。"""
    return callable(getattr(scorer, "score_annotations", None))


def _judged_rubric(record: Record, scorers: Sequence[tuple[str, object]]) -> str | None:
    """当存在多个判定类 rubric 时,该 trial 的唯一判定归属哪一个。

    至多一个判定类 rubric 或没有判定时返回 ``None``:判定照旧生效。
    否则取 grader 的 ``metadata["judged_rubric"]`` 中指名的一个,
    未指名则取第一个;该选择被记录在元数据中,使依据标注重新
    打分时以同样方式限定判定的归属。
    """
    names = [name for name, scorer in scorers if _reads_judgement(scorer)]
    if len(names) < 2 or record.operator_judgement is None:
        # 判定不加限定地生效;丢弃任何 grader 提示,使从日志中提取的
        # 标注严格按本次评测的打分方式来限定判定。
        record.metadata.pop("judged_rubric", None)
        return None
    chosen = record.metadata.get("judged_rubric")
    judged = chosen if chosen in names else names[0]
    record.metadata["judged_rubric"] = judged
    return str(judged)


def _park_before_escape(embodiment: Embodiment) -> None:
    """在打分或评分即将抛出异常逃出 ``eval()`` 的 trial 之后执行 park。

    机器人在 trial 期间移动过,因此像正常完成的 trial 一样执行 park;
    park 失败只发出警告,绝不允许取代正在逃出的那个异常。
    """
    failure, halt = _park(embodiment)
    if halt is not None:
        # 故障的 park 优先级高于正在逃出的错误:在另一个 task 触碰
        # 平台之前,eval_set() 必须停止。
        raise halt
    if failure is not None:
        warnings.warn(failure, RuntimeWarning, stacklevel=3)


def _park(embodiment: Embodiment) -> tuple[str | None, BaseException | None]:
    """调用 ``park``(若提供);把失败作为消息返回,并返回它抛出的中止信号。"""
    park = getattr(embodiment, "park", None)
    if not callable(park):
        return None, None
    try:
        park()
    except Exception as exc:
        return f"embodiment.park() failed: {type(exc).__name__}: {exc}", _halt_of(exc)
    return None, None


def _should_fail(fail_on_error: bool | float, errors: int, trials: int) -> bool:
    """对 PolicyError 类失败做 Inspect 风格的 ``fail_on_error`` 判定。

    ``trials`` 是本次评测计划运行的 trial 数,而非迄今完成的数量:
    比例阈值是占整个评测的份额。
    """
    if not fail_on_error or errors == 0:  # 涵盖 False、0、0.0
        return False
    if fail_on_error is True:
        return True
    if 0 < fail_on_error < 1:
        return trials > 0 and (errors / trials) >= fail_on_error
    return errors >= fail_on_error


def _component_name(component: Policy | Embodiment) -> str:
    """返回组件声明的名称,且不掩盖更早发生的失败。"""
    try:
        return component.info.name
    except Exception:
        return type(component).__name__


def _safe_info_attr(component: object, attr: str) -> str | None:
    try:
        info = getattr(component, "info", None)
        value = getattr(info, attr, None)
        return str(value) if value is not None else None
    except Exception:
        return None


def _error_log_for(
    task: Task | str,
    policy: Policy | str,
    embodiment: Embodiment | str,
    *,
    seed: int | None,
    exc: Exception,
    environment_id: str | None = None,
    environment_revision: str | None = None,
    policy_checkpoint: str | None = None,
    benchmark: Benchmark | None = None,
) -> EvalLog:
    """描述发生在日志产出之前或之外的一次 task 失败。"""
    now = _now_iso()
    return EvalLog(
        version=EvalLog.SCHEMA_VERSION,
        status="error",
        eval=EvalSpec(
            task=task if isinstance(task, str) else task.name,
            policy=policy if isinstance(policy, str) else _component_name(policy),
            embodiment=(embodiment if isinstance(embodiment, str) else _component_name(embodiment)),
            created=now,
            inspect_robots_version=__version__,
            git_commit=_git_commit(),
            seed=seed,
            max_steps=None if isinstance(task, str) else task.max_steps,
            max_seconds=None if isinstance(task, str) else task.max_seconds,
            environment_id=environment_id
            or (
                _safe_info_attr(embodiment, "environment_id")
                if not isinstance(embodiment, str)
                else None
            ),
            environment_revision=environment_revision
            or (
                _safe_info_attr(embodiment, "environment_revision")
                if not isinstance(embodiment, str)
                else None
            ),
            policy_checkpoint=policy_checkpoint
            or (_safe_info_attr(policy, "checkpoint") if not isinstance(policy, str) else None),
            benchmark=benchmark.describe() if benchmark is not None else None,
        ),
        results=EvalResults(total_scenes=0, total_trials=0),
        stats=EvalStats(
            started_at=now,
            completed_at=now,
            duration_s=0.0,
            total_steps=0,
        ),
        samples=(),
        error=f"{type(exc).__name__}: {exc}",
    )


def eval_set(
    tasks: Task | str | Sequence[Task | str],
    policy: Policy | str,
    embodiment: Embodiment | str,
    *,
    log_dir: str = "logs",
    sinks: list[LogSink] | None = None,
    seed: int | None = 0,
    fail_on_error: bool | float = False,
    action_manager: ActionManager | None = None,
    guard: Guard | Sequence[str | Guard] | None = None,
    remap: dict[str, str] | None = None,
    store_frames: bool = False,
    store_actions: bool = True,
    store_records: bool = True,
    operator_input: OperatorInput | None = None,
    before_scoring: Callable[[Record, Scene], None] | None = None,
    grader: Grader | str | None = None,
    retry_attempts: int = 0,
    max_workers: int = 1,
    environment_id: str | None = None,
    environment_revision: str | None = None,
    policy_checkpoint: str | None = None,
    benchmark: Benchmark | None = None,
) -> tuple[bool, list[EvalLog]]:
    """运行一组 task 并返回 ``(success, logs)``(对标 Inspect AI)。

    当且仅当每份返回的日志都是 ``status == "success"`` 时 ``success``
    为 ``True``。在产出日志之前或未能产出日志就抛错的 task 会贡献
    一份携带异常文本的 ``status="error"`` 日志,其余 task 照常运行。
    从 ``eval()`` 逃出的 ``SafetyAbort`` 或 ``EmbodimentFault``(在 trial
    之外抛出,包括来自 embodiment 的
    ``health``/``prepare_trial``/``home``/``park`` hook)以及
    ``KeyboardInterrupt`` 仍会传播并停止整个集合。trial 内部的中止
    以一份错误日志结束该 task,集合继续下一个 task。因此
    ``CompatibilityError``、未知的 policy 或 embodiment 注册表名称、
    以及 task 工厂的 ``ConfigError`` 都按受影响的 task 各报告一次。
    只有在 task 循环之前抛出的打分配置错误才会传播。

    使用字符串 embodiment 时,即使该 task 的完整 JSON 日志已经落盘,
    ``close()`` 抛出的非安全类异常仍可能产生一行错误记录。

    ``store_actions`` 和 ``store_records`` 遵循 ``eval()`` 默认开启的 side-car 约定。

    ``grader``/``before_scoring`` 遵循 ``eval()`` 的约定(一个打分前
    hook,不可都传)。顺序运行只解析一次 grader 并共享它;其可选的
    ``preflight()`` 在首个 task 之前运行,拒绝会传播,而不会变成
    某个 task 的错误日志。并行运行为每个 task 构造并预检一个 grader,
    在打开其组件之前完成;打分配置错误同样会传播并停止派发 task。

    调用方提供的 ``sinks`` 会在集合的顺序运行之间复用。每个 sink 必须
    在 ``on_eval_start`` 中重置其按运行保存的状态,并容忍每个 task
    各经历一次完整生命周期。

    ``max_workers > 1`` 在线程中运行相互独立的仿真 task。task、
    policy、embodiment 和可选的 grader 必须是已注册的名称,其工厂
    返回可安全并发运行的全新实例。调用方持有的 sink、action_manager、
    guard 和 hook 会被拒绝。每个 task 拥有自己的资源与日志;返回的
    日志保持输入顺序。逃出的中止或中断会停止派发,并等待活跃的
    task 完成并关闭。线程不能加速 CPU 密集型的 Python 代码,也不能
    中断阻塞中的调用。

    断点续跑(通过稳定的 run id 跳过已完成的 Scene)保留给后续版本:
    现在接受 ``retry_attempts`` 是为了让调用方免于日后改造,但它
    尚未生效。
    """
    from inspect_robots._parallel import (
        HaltPreservingExitStack,
        run_parallel,
        validate_max_workers,
    )

    validate_max_workers(max_workers)
    task_list = [tasks] if isinstance(tasks, Task | str) else list(tasks)
    if max_workers > 1:
        if not (
            all(isinstance(task, str) for task in task_list)
            and isinstance(policy, str)
            and isinstance(embodiment, str)
            and (grader is None or isinstance(grader, str))
        ):
            raise ConfigError(
                "parallel eval_set requires registered task, policy, embodiment "
                "and grader names; live objects cannot be shared"
            )
        # guard 规格是名称,因此每个 worker 用它们各自构建自己的 guard。
        guard_specs_only = isinstance(guard, (list, tuple)) and all(
            isinstance(spec, str) for spec in guard
        )
        shared_guard = None if guard_specs_only else guard
        if any(
            value is not None
            for value in (sinks, action_manager, shared_guard, operator_input, before_scoring)
        ):
            raise ConfigError(
                "parallel eval_set does not accept shared sinks, action_manager, "
                "guard objects, operator_input or before_scoring"
            )
        from inspect_robots.registry import registered, resolve

        registered("task")  # 在 worker 访问注册表之前完成插件发现。

        def run_task(task: Task | str) -> list[EvalLog]:
            # 配置拒绝必须逃出按 task 的错误处理器,并发生在打开组件
            # 之前,与顺序版 eval_set 一致。
            _, task_grader = _grading_hook(grader, None)
            _preflight_grader(task_grader)
            try:
                with HaltPreservingExitStack() as resources:
                    task_policy = cast(Policy, resolve("policy", policy))
                    close_policy = getattr(task_policy, "close", None)
                    if callable(close_policy):
                        resources.callback(close_policy)
                    task_embodiment = cast(Embodiment, resolve("embodiment", embodiment))
                    resources.callback(task_embodiment.close)
                    if not task_embodiment.info.is_simulated:
                        raise ConfigError("parallel eval_set requires a simulated embodiment")
                    return eval(
                        task,
                        task_policy,
                        task_embodiment,
                        log_dir=log_dir,
                        seed=seed,
                        fail_on_error=fail_on_error,
                        remap=remap,
                        store_frames=store_frames,
                        store_actions=store_actions,
                        store_records=store_records,
                        guard=guard,
                        grader=task_grader,
                        environment_id=environment_id,
                        environment_revision=environment_revision,
                        policy_checkpoint=policy_checkpoint,
                        benchmark=benchmark,
                    )
            except (SafetyAbort, EmbodimentFault):
                raise
            except Exception as exc:
                return [
                    _error_log_for(
                        task,
                        policy,
                        embodiment,
                        seed=seed,
                        exc=exc,
                        environment_id=environment_id,
                        environment_revision=environment_revision,
                        policy_checkpoint=policy_checkpoint,
                        benchmark=benchmark,
                    )
                ]

        if not task_list:
            raise ConfigError("eval_set() requires at least one task; got an empty sequence")
        parallel_logs = [
            log for result in run_parallel(task_list, run_task, max_workers) for log in result
        ]
        return all(log.status == "success" for log in parallel_logs), parallel_logs

    before_scoring, resolved_grader = _grading_hook(grader, before_scoring)
    if not task_list:
        raise ConfigError("eval_set() requires at least one task; got an empty sequence")
    # 放在下方按 task 的 try 之外:被拒绝的 preflight 必须停止整个
    # 集合,而不是变成首个 task 的错误日志、让后续 task 继续运行。
    _preflight_grader(resolved_grader)
    logs: list[EvalLog] = []
    for task in task_list:
        try:
            logs.extend(
                eval(
                    task,
                    policy,
                    embodiment,
                    log_dir=log_dir,
                    sinks=sinks,
                    seed=seed,
                    fail_on_error=fail_on_error,
                    action_manager=action_manager,
                    guard=guard,
                    remap=remap,
                    store_frames=store_frames,
                    store_actions=store_actions,
                    store_records=store_records,
                    operator_input=operator_input,
                    # 传递 grader 本身而不只是它的绑定方法:每个 task 都会
                    # 构建自己的 EvalSpec,裸可调用对象会让每份 eval_set
                    # 日志都记录不到 grader。
                    grader=resolved_grader,
                    before_scoring=None if resolved_grader is not None else before_scoring,
                    environment_id=environment_id,
                    environment_revision=environment_revision,
                    policy_checkpoint=policy_checkpoint,
                    benchmark=benchmark,
                )
            )
        except (SafetyAbort, EmbodimentFault):
            raise
        except Exception as exc:
            logs.append(
                _error_log_for(
                    task,
                    policy,
                    embodiment,
                    seed=seed,
                    exc=exc,
                    environment_id=environment_id,
                    environment_revision=environment_revision,
                    policy_checkpoint=policy_checkpoint,
                    benchmark=benchmark,
                )
            )
    success = all(log.status == "success" for log in logs)
    return success, logs
