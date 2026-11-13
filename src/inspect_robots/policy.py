"""Policy(VLA)接口: Inspect Robots 两个可替换输入之一.

[`Policy`][inspect_robots.policy.Policy] 是"大脑": 给定一个
[`Observation`][inspect_robots.types.Observation]
(外加场景的 instruction), 它返回一个将被开环执行的
[`ActionChunk`][inspect_robots.types.ActionChunk].

公开契约是一个可在运行时检查的
[`Policy`][inspect_robots.policy.Policy] ``Protocol``, 因此调用方无需继承
即可包装现有模型.[`PolicyBase`][inspect_robots.policy.PolicyBase] 是一个
可选的便捷 ABC, 提供了合理的默认值.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from inspect_robots.scene import Scene
from inspect_robots.spaces import Box, ObservationSpace
from inspect_robots.types import ActionChunk, Observation

if TYPE_CHECKING:
    from inspect_robots.embodiment import EmbodimentInfo
    from inspect_robots.rollout import Record
    from inspect_robots.task import TaskEnvelope


@dataclass(frozen=True)
class PolicyConfig:
    """推理时的配置, 会被记录到 eval log 中.

    相当于 Inspect 的 ``GenerateConfig`` 在 VLA 侧的对应物: 动作块的处理方式
    以及影响可复现性的采样参数.
    """

    action_horizon: int = 1
    replan_interval: int | None = None
    temperature: float | None = None


@dataclass(frozen=True)
class PolicyInfo:
    """policy 的静态描述, 用于兼容性检查和日志记录."""

    name: str
    action_space: Box
    observation_space: ObservationSpace = field(default_factory=ObservationSpace)
    # 期望的控制频率(Hz), 如果该 policy 是针对特定频率训练的.
    control_hz: float | None = None
    # policy 检查点的哈希、版本号或标识符.
    checkpoint: str | None = None
    # 该 policy 可发出的终止动作(``ActionChunk.terminal.kind``): 其动作空间中
    # 用于结束一次 trial 的部分, 例如 "done" 或 "give_up".
    terminal_actions: frozenset[str] = frozenset()


@runtime_checkable
class Policy(Protocol):
    """VLA 契约.

    policy 还可以额外定义六个可选 hook, 它们都不属于本 Protocol, 因此既有
    policy 仍然保持合规.``bind(embodiment_info)`` 让能感知 embodiment 的
    policy 采用该 embodiment 的空间; ``eval()`` 在解析出两个组件之后、兼容性
    检查之前调用它.``bind_task(envelope)`` 让能感知 horizon 的 policy 在
    rollout 开始前获知任务身份和步数预算; ``eval()`` 在第一次 rollout 之前
    调用它, 但直接调用 ``rollout()`` 时它绝不会触发, 因此 policy 必须保留
    一个后备方案.
    ``on_trial_start(scene_id, epoch, log_dir, run_id)`` 在每次 trial 的
    rollout 即将开始前运行.它是 policy 生命周期 hook, 与同名的 sink 总线
    hook 不同: 后者先运行, 且只接收 scene id 和 epoch.
    ``on_trial_end(record, log_dir, run_id)`` 在 trial 结束时运行(包括出错
    和被取消的 trial, 但 ``on_trial_start`` 抛异常、从未到达 ``reset()`` 的
    trial 除外), 且在 sink 看到该 record 之前运行.对 ``record.metadata``
    的修改会写入日志, 抛出的异常会把本次运行降级为 status="error", 而不会
    让整个评测崩溃.
    ``transcript()`` 返回当前 trial 的一个小型、可 JSON 序列化的审计记录,
    例如一段 LLM 对话.框架在每次 trial 结束时、``reset()`` 成功之后调用它
    一次, 出错的 trial 也包括在内.它必须是幂等的, 且在两次 reset 之间是
    安全的; 不得修改 policy 状态; 其返回值不得引用仍存活的状态.不得内嵌
    相机图像, 因为帧 sidecar 已经保存了它们.收集工作在 rollout 线程上进行,
    且是尽力而为的: 框架会对结果做归一化和限界, 一个抛异常或行为异常的
    hook 无法改变 trial 的结果.
    ``transcript_delta()`` 返回自上次调用以来(首次调用时则自 ``reset()``
    以来)追加的纯 JSON 类型消息; 没有新消息时返回 ``None`` 或空列表.实现
    必须只对新增切片做净化, 复杂度为 O(新增消息数), 包括在结果到达可视化
    sink 之前剔除图像字节; ``reset()`` 必须回绕游标.
    ``PolicyBase`` 为 ``bind()``、``bind_task()`` 和 ``transcript()`` 提供了
    默认实现, 但刻意没有为 ``transcript_delta()`` 提供默认实现: policy 必须
    显式选择启用, 这样每次推理就不必为一次空转 hook 调用付出开销.
    """

    info: PolicyInfo
    config: PolicyConfig

    def reset(self, scene: Scene) -> None:
        """开始一个场景, 清除或初始化 policy 内部的局部状态."""
        ...

    def act(self, observation: Observation) -> ActionChunk:
        """根据最新的观测, 推理出一个非空的开环动作块."""
        ...


class PolicyBase(ABC):
    """可选的基类, 提供默认实现; 仅在需要这些辅助方法时才继承."""

    info: PolicyInfo
    config: PolicyConfig = PolicyConfig()

    def bind(self, embodiment_info: EmbodimentInfo) -> None:  # noqa: B027 - 空操作默认实现
        """默认行为: 空间固定的 policy 忽略其所运行的 embodiment."""

    def bind_task(self, envelope: TaskEnvelope) -> None:  # noqa: B027 - 空操作默认实现
        """默认行为: 不感知 horizon 的 policy 忽略任务信封."""

    def on_trial_start(self, scene_id: str, epoch: int, log_dir: str, run_id: str) -> None:  # noqa: B027
        """可选: 由 eval() 在每次 trial 的 rollout 即将开始前调用的 hook.

        这个 policy hook 会收到日志上下文; 它与同名的 sink 总线 hook 不同:
        后者先运行, 且只接收 scene id 和 epoch.
        """

    def on_trial_end(self, record: Record, log_dir: str, run_id: str) -> None:  # noqa: B027
        """可选: 由 eval() 在 trial 完成时调用的 hook.

        出错和被取消的 trial 也会调用, 但 ``on_trial_start`` 抛异常、从未到达
        ``reset()`` 的 trial 除外; 调用发生在 sink 看到该 record 之前.对
        record.metadata 的修改会写入日志, 抛出的异常会把本次运行降级为
        status="error", 而不会让整个评测崩溃.
        """

    def reset(self, scene: Scene) -> None:  # noqa: B027 - 有意的空操作默认实现
        """默认行为: 无状态的 policy 无需按场景重置."""

    def transcript(self) -> Any | None:
        """返回当前 trial 的可 JSON 序列化的审计记录, 或 None."""
        return None

    @abstractmethod
    def act(self, observation: Observation) -> ActionChunk:
        """根据最新的观测, 推理出一个非空的开环动作块."""
        ...
