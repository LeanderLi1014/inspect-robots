"""Embodiment 接口: Inspect Robots 的第二个可替换输入。

[`Embodiment`][inspect_robots.embodiment.Embodiment] 是"身体 + 世界": 真实机器人或
仿真器。它
产生观测、执行动作, 并拥有自己的动作/观测空间、
原生控制频率以及 reset/安全机制。

设计面向真实机器人的现实: ``reset`` 可能会先移动到 home 位姿并阻塞等待
人工确认; 不存在有保证的特权成功判据。
仿真器是更严格的一种特例, 可以选择声明额外的 ``capabilities``。

按照 R1 (见设计文档) : ``rollout()`` 自身不做任何墙钟节奏控制——
``step()`` 会以 policy/action_manager/guard 产出动作的速度被调用。
需要实时节奏的 embodiment (例如匹配真实机器人的控制周期) 应在
``step()`` 内部自行控制节奏, 并声明 ``"self_paced"`` capability 来
说明这一点。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from inspect_robots.guard import GuardContribution
from inspect_robots.scene import Scene
from inspect_robots.spaces import Box, ObservationSpace
from inspect_robots.types import Action, Observation, StepResult

if TYPE_CHECKING:
    from inspect_robots.task import TaskEnvelope

# embodiment 可声明的可选 capability 标志。
Capability = str
SEEDABLE: Capability = "seedable"
RESETTABLE: Capability = "resettable"
AUTO_RESET: Capability = "auto_reset"
PRIVILEGED_SUCCESS: Capability = "privileged_success"
RENDERABLE: Capability = "renderable"
SELF_PACED: Capability = "self_paced"
# RGB-D 抓取任务所需的感知、反馈、控制和工具能力。
RGB: Capability = "rgb"
METRIC_DEPTH: Capability = "metric_depth"
CAMERA_CALIBRATION: Capability = "camera_calibration"
EEF_POSE_FEEDBACK: Capability = "eef_pose_feedback"
CARTESIAN_CONTROL: Capability = "cartesian_control"
GRASP_TOOLS: Capability = "grasp_tools"


@dataclass(frozen=True)
class EmbodimentInfo:
    """embodiment 的静态描述, 用于兼容性检查与日志记录。

    ``docs`` 包含自由格式的 markdown 操作说明, 供能阅读文本的 policy
    使用, 例如关节布局与正方向、零位姿几何、夹爪极性、坐标系约定
    以及工作空间提示。应保持简洁, 因为消费方会将其原样注入
    system prompt。``None`` 表示不提供说明; 消费方必须把空字符串和
    纯空白字符串视为与缺失相同。

    ``morphology`` 指认物理平台及其控制栈 (例如
    ``"yam-bimanual"``) 。共享同一 morphology 的两个 embodiment 必须
    提供不同的 policy 接口, 例如在同一双臂上分别提供关节目标与
    末端执行器目标; 符合性工具包通过
    [`check_policy_interfaces`][inspect_robots.conformance.check_policy_interfaces]
    检查这一点。
    """

    name: str
    action_space: Box
    observation_space: ObservationSpace
    control_hz: float | None = None
    is_simulated: bool = False
    capabilities: frozenset[Capability] = field(default_factory=frozenset)
    # 该 embodiment 可实现的 setup hook 名称与目标种类 (用于 R7
    # 场景可实现性检查) 。为空表示对 tracer 而言"不受约束"。
    supported_setups: frozenset[str] = field(default_factory=frozenset)
    supported_target_kinds: frozenset[str] = field(default_factory=frozenset)
    docs: str | None = None
    # 环境来源信息 (例如仿真器构建 ID、硬件平台 ID) 。
    environment_id: str | None = None
    # 场景/资产的修订哈希或标签。
    environment_revision: str | None = None
    # 物理平台与控制栈; 凡是通过不同 policy 接口驱动同一硬件的
    # embodiment 都共享同一个 morphology。
    morphology: str | None = None


@dataclass(frozen=True)
class HealthCheck:
    """[`HealthReport`][inspect_robots.embodiment.HealthReport] 中的一条命名结果。

    ``detail`` 用操作者可以采取行动的措辞说明测量到了什么或出了什么
    问题 (例如 ``"no frame for 2.0 s"``) 。
    """

    name: str
    ok: bool
    detail: str = ""


@dataclass(frozen=True)
class HealthReport:
    """embodiment 的 ``health()`` hook 所发现的结果。所有检查都通过即为健康。

    空报告视为健康: 还没有任何东西可检查的 embodiment (例如首次
    trial 之前硬件尚未连接) 不报告任何检查项。
    """

    checks: tuple[HealthCheck, ...] = ()

    @property
    def ok(self) -> bool:
        """当没有任何检查失败时为 True。"""
        return all(check.ok for check in self.checks)

    @property
    def failures(self) -> tuple[HealthCheck, ...]:
        """失败的检查项, 按报告顺序排列。"""
        return tuple(check for check in self.checks if not check.ok)

    def summary(self) -> str:
        """将失败的检查汇总为一行: ``name: detail; ...``, 或 ``"ok"``。"""
        if self.ok:
            return "ok"
        return "; ".join(
            f"{check.name}: {check.detail}" if check.detail else check.name
            for check in self.failures
        )


@dataclass(frozen=True)
class Readiness:
    """embodiment 对 ``prepare_trial(scene)`` 的回答。

    ``ready=False`` 会在 trial 开始前终止本次运行; ``reason`` 会被
    记录为该次运行的错误, 因此请说明需要改变什么。
    """

    ready: bool
    reason: str = ""


@runtime_checkable
class Embodiment(Protocol):
    """机器人/仿真器契约。

    embodiment 还可以额外定义一个**可选的** ``bind_task(envelope)``
    hook (不属于本 Protocol, 因此既有 embodiment 仍保持合规) :
    兼容性检查之后, ``eval()`` 会在首次 reset 之前用该任务已解析的
    [`TaskEnvelope`][inspect_robots.task.TaskEnvelope] 调用它,
    让适配器得知 rollout 的步数范围——例如显示 已用/总计 的操作员
    倒计时。基于秒的任务在该 hook 触发前会用 ``info.control_hz``
    换算成整数步数。该 hook 是可选的*输入*而非保证: 直接调用
    ``rollout()`` 或在旧版本核心上它绝不会触发, 因此适配器必须保留
    优雅降级路径。它在每次 ``eval()`` 中触发一次, 而在 embodiment 的
    生命周期内可能有多次; 每次调用都会替换上一次的 envelope。
    ``EmbodimentBase`` 提供了一个空操作 (no-op) 默认实现。

    embodiment 还可以额外提供一个可选的
    ``connect_operator_session(session)`` hook。接受该 session 即是对
    本次运行作出的"让位"承诺: 调用之后 embodiment 绝不能再读取
    stdin, 也不能再打印自己的状态输出。session 提供 ``status(line)``
    用于原地刷新状态行, ``write_line(text)`` 用于输出滚动日志并安全
    重绘该状态行, 以及 ``gate(prompt, hint=...)`` 用于阻塞式的就绪
    确认。gate 会先冲刷陈旧的 fd 输入, 并在 stdin 不可用时抛出
    [`EmbodimentFault`][inspect_robots.errors.EmbodimentFault], 附带
    补救建议以及 embodiment 可选的提示信息。该 hook 是可选输入而非
    保证: 在 ``--no-prompt`` 下、无 TTY 时、Windows 上、直接调用
    ``rollout()`` 或 ``eval()`` 时、或在旧版本核心上, 它绝不会触发。
    每当 hook 不触发时, embodiment 都必须保留优雅降级路径和可用的
    episode 结束路径。该 hook 留在本 Protocol 之外, 以便旧版
    embodiment 仍保持合规。

    embodiment 还可以额外提供一个可选的 ``observe_parked()`` hook:
    当一个计入成绩的 trial 即将被打分时, ``eval()`` 会调用它, 让
    embodiment 把自己移动到停放/休息位姿, 并返回一条新鲜的
    [`Observation`][inspect_robots.types.Observation], 其相机能无遮挡地
    看到场景; 之后 vlm 评分器将依据这些最终帧而非最后一步的帧来
    评判。返回 ``None`` 表示拒绝 (当停放会改变正被打分的状态时这是
    正确的做法, 例如正持有物体时) 。抛出
    [`SafetyAbort`][inspect_robots.errors.SafetyAbort] 或
    [`EmbodimentFault`][inspect_robots.errors.EmbodimentFault] 会中止
    评测; 其他任何失败都会降级为使用最后一步的帧并发出
    ``RuntimeWarning``。该 hook 是可选输入而非保证: 直接调用
    ``rollout()`` 时、没有评分 hook 时、或在旧版本核心上它绝不会
    触发; 它留在本 Protocol 之外, 以便旧版 embodiment 仍保持合规。

    可选的 ``defer_operator_end()`` hook 已被
    ``connect_operator_session`` 取代, 但仍受支持。轮询 stdin 等待
    episode 结束按键的 embodiment 在被调用后必须停止这样做; 本次
    运行中 stdin 由框架控制台接管。提供这个旧式 hook 同时也是真机
    embodiment 向尚未采用 session hook 的核心与适配器声明自己
    "控制台安全"的方式。

    embodiment 还可以定义一个**可选的**
    ``contribute_guards(self, action_space: Box) -> GuardContribution``
    hook, 同样刻意排除在本 Protocol 之外, 以便既有实现保持运行时
    合规。CLI 会用已解析的动作空间调用它, 并把它的贡献附加在通用
    clamp 与 delta 限制器之后。直接调用 ``rollout()`` 以及编程式
    ``eval()`` 的调用方会自行组合各自的 guard, 因此该 hook 是给 CLI
    的输入, 而非通用回调。``EmbodimentBase`` 默认返回空贡献。

    **评测接口。** 论文为 embodiment 定义了 policy 接口 (其空间、
    ``reset`` 和 ``step``) 以及由 harness 在各次 trial 之间驱动的
    评测接口。评测接口是四个可选 hook, 位于本 Protocol 之外, 以便
    既有 embodiment 保持合规。``eval()`` 会调用其中存在的 hook,
    在每次 trial 前后按如下顺序进行:

    1. ``health() -> HealthReport``: 平台是否适合运行? 报告失败或
       抛出异常都会在 trial 开始前终止运行, 并以报告的摘要作为错误。
       此时尚未发生任何运动。
    2. ``prepare_trial(scene) -> Readiness``: 这个场景现在能运行吗?
       未就绪会以同样方式终止运行, 并记录所给出的原因。
    3. ``home()``: 移动到起始位姿。``reset()`` 本身已经会回位的
       embodiment 无需提供它。抛出异常会终止运行。
    4. trial 本体: 先 ``reset()``, 然后反复 ``step()`` 直到结束。
    5. ``park()``: 移动到安全的休息位姿并保持, 以便人工重置场景。
       无论 trial 结果如何 (评分之后调用, 这样评分器看到的是最终
       状态) , 只要不是被取消的 trial, 每次结束后都会调用。干净
       结束的 trial 之后抛出的异常会终止运行; 若 trial 本已中止了
       运行, 则该异常作为 ``RuntimeWarning`` 上报。请求停放必须在
       发生故障后也是安全的; embodiment 也可以通过直接返回而不移动
       来拒绝。

    ``park()`` 不得释放硬件; 释放硬件仍由 ``close()`` 负责。
    直接调用 ``rollout()`` 时绝不使用这些 hook。
    """

    info: EmbodimentInfo

    def reset(self, scene: Scene, *, seed: int | None = None) -> Observation:
        """准备一个场景并返回其初始观测; 若支持则使用 ``seed``。"""
        ...

    def step(self, action: Action) -> StepResult:
        """下发一个动作。rollout 不会在两次调用之间等待控制周期;
        若该 embodiment 自行按实时节奏运行, 请声明 ``"self_paced"``。
        """
        ...

    def close(self) -> None:
        """释放适配器持有的硬件、仿真器或传输层资源。"""
        ...


class EmbodimentBase(ABC):
    """可选的基类, 提供空操作的 ``close``; 仅为方便而继承。"""

    info: EmbodimentInfo

    @abstractmethod
    def reset(self, scene: Scene, *, seed: int | None = None) -> Observation:
        """准备一个场景并返回其初始观测; 若支持则使用 ``seed``。"""
        ...

    @abstractmethod
    def step(self, action: Action) -> StepResult:
        """下发一个动作。rollout 不会在两次调用之间等待控制周期;
        若该 embodiment 自行按实时节奏运行, 请声明 ``"self_paced"``。
        """
        ...

    def bind_task(self, envelope: TaskEnvelope) -> None:  # noqa: B027 - 空操作默认实现
        """默认: 没有内容要显示或预分配的 embodiment 会忽略它。"""

    def contribute_guards(self, action_space: Box) -> GuardContribution:
        """默认: 没有专门安全门控的 embodiment 不贡献任何内容。"""
        return GuardContribution()

    def close(self) -> None:  # noqa: B027 - 刻意的空操作默认实现
        """默认: 没有任何资源需要释放。"""
