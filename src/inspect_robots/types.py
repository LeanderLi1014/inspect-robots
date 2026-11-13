"""policy 与 embodiment 之间交换的核心观测/动作数据类型。

它们是 rollout 的线上传输格式: 刻意保持小巧、不可变、原生 NumPy。
数组是原始的(模型特有的预处理由 policy 负责); 图像为 ``(H, W, C)``
``uint8``。

这些 dataclass 设置 ``eq=False``, 因为它们携带 NumPy 数组, 而数组的逐元素
``==`` 并不会得到单个 bool —— 调用方真正需要的是同一性/往返语义。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

ImageArray = npt.NDArray[np.uint8]
StateArray = npt.NDArray[np.floating[Any]]


@dataclass(frozen=True, eq=False)
class Observation:
    """embodiment 产生的一条多模态观测。

    ``images`` 按相机名作为键; ``state`` 存放本体感受信息, 键取自受控词表
    (如 ``"eef_pos"``、``"gripper"``)。``instruction`` 是本步的语言目标
    (通常在一个 episode 内保持不变, 但长程任务中可能会变)。rollout 会向
    面向 policy 的观测中注入 ``extra["env_step"]``(int)、
    ``extra["approvals"]``(自上一次 ``act()`` 调用以来安全干预的记录列表,
    形如 ``{"t": int, "detail": str | None}``), 以及
    ``extra["operator_messages"]``(自上一次 ``act()`` 调用以来实时反馈的记录
    列表, 形如 ``{"t": int, "text": str, "source": str}``), 并保留这些键;
    embodiment 不应自行设置它们。
    """

    images: Mapping[str, ImageArray] = field(default_factory=dict)
    state: Mapping[str, StateArray] = field(default_factory=dict)
    instruction: str | None = None
    image_times: Mapping[str, float] = field(default_factory=dict)
    state_time: float = 0.0
    extra: Mapping[str, Any] = field(default_factory=dict)


# 标准的终止动作种类。policy 也可以定义其他种类; 它需要在
# ``PolicyInfo.terminal_actions`` 中声明自己能发出的种类。
DONE = "done"
GIVE_UP = "give_up"


@dataclass(frozen=True)
class Termination:
    """policy 决定结束本次 trial: 其动作空间中的终止部分。

    ``kind`` 是终止动作的名字(``"done"``、``"give_up"``, 或 policy 在
    ``PolicyInfo.terminal_actions`` 中声明的任何其他种类), 并会成为该记录的
    终止原因; ``reason`` 是 policy 给出的解释, 将原样记录为终止详情。结束
    trial 并不等于宣称成功: 评分仍由任务的 scorer 负责。
    """

    kind: str
    reason: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or not self.kind.strip():
            raise ValueError("Termination.kind must be a non-empty string")
        if not isinstance(self.reason, str):
            raise ValueError("Termination.reason must be a string")


@dataclass(frozen=True, eq=False)
class Action:
    """施加到 embodiment 上的单个动作。

    语义(控制模式、旋转表示、夹爪类型、坐标系)位于动作*空间*上, 而不是每个
    动作实例上 —— 见 [`inspect_robots.spaces`][inspect_robots.spaces]。
    ``terminal`` 由 action manager 在终止 chunk 中执行的最后一个动作上设置:
    该动作执行后 trial 即结束, 除非 embodiment 先结束了它。
    """

    data: StateArray
    meta: Mapping[str, Any] = field(default_factory=dict)
    terminal: Termination | None = None

    def __post_init__(self) -> None:
        _check_terminal(self.terminal, "Action")


def _check_terminal(terminal: object, owner: str) -> None:
    """在 policy 构造 ``terminal`` 处, 拒绝不是 ``Termination`` 的取值。"""
    if terminal is not None and not isinstance(terminal, Termination):
        raise TypeError(
            f"{owner}.terminal must be a Termination or None, got {type(terminal).__name__}"
        )


@dataclass(frozen=True, eq=False)
class ActionChunk:
    """一次 policy 推理所预测的动作时域(horizon)。

    现代 VLA(π0、ACT、diffusion policy)会预测未来 ``H`` 个动作, 并以开环
    方式执行, 因为推理速度慢于控制频率。``H == 1`` 是退化的“反应式 policy”
    情形。``control_hz`` 是该 chunk 预期播放的频率 —— 属于建议性元数据, 消费
    方可以遵循(rollout 不强制任何频率; ``None`` 表示未指定)。
    ``inference_latency_s`` 若被测量, 则会被记录。

    ``terminal`` 会在该 chunk 的动作执行完后结束 trial: 表示 policy 选择了
    某个终止动作(``done``、``give_up`` 等)。终止 chunk 可以没有任何动作,
    此时 trial 结束而 embodiment 不发生移动; 除此之外的 chunk 至少要包含一个
    动作。
    """

    actions: Sequence[Action]
    control_hz: float | None = None
    inference_latency_s: float | None = None
    meta: Mapping[str, Any] = field(default_factory=dict)
    terminal: Termination | None = None

    def __post_init__(self) -> None:
        _check_terminal(self.terminal, "ActionChunk")
        if len(self.actions) == 0 and self.terminal is None:
            raise ValueError("ActionChunk must contain at least one action unless it is terminal")

    def __len__(self) -> int:
        return len(self.actions)


# “人类操作员通过按键结束本 episode, 但未给出判定”的标准终止原因。
# 故意不作定论: 判定(y/n/partial/skip + 可选的 grader 备注)由 CLI 的
# 操作员提示收集, 该提示会在以此原因结束的有人值守 trial 上触发(#194)。
OPERATOR_END = "operator_end"

# trial 耗尽预算时的终止原因: ``max_steps`` 表示步数预算,
# ``max_seconds`` 表示以秒声明的预算。
HORIZON_REASONS = frozenset({"max_steps", "max_seconds"})


@dataclass(frozen=True, eq=False)
class StepResult:
    """将一个动作施加到 embodiment 后得到的结果。

    ``terminated`` 表示任务已结束(成功或硬失败); ``termination_reason``
    用于区分具体情形(如 ``"success"``、``"collision"``、``"fault"``、
    ``"out_of_bounds"``、``"operator_end"`` —— 后者是操作员结束 episode、
    等待判定时的标准原因)。``truncated`` 表示因时间/时域上限而截断。仿真器
    可以通过 ``info`` 暴露特权成功信息。
    """

    observation: Observation
    reward: float | None = None
    terminated: bool = False
    termination_reason: str | None = None
    truncated: bool = False
    info: Mapping[str, Any] = field(default_factory=dict)
