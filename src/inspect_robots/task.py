"""Task —— 与 embodiment 无关的基准定义。

对应 Inspect AI 的 ``Task = dataset + scorer + epochs/reducer``, 并为机器人
场景做了适配: 数据集是一系列 [`Scene`][inspect_robots.scene.Scene] 初始条件,
rollout 时域(``max_steps``)也在这里定义。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

from inspect_robots.errors import ConfigError
from inspect_robots.rubric import Rubric, check_unique, merge
from inspect_robots.scene import Scene
from inspect_robots.scorer import Scorer

# 以 ULP 为单位衡量: seconds 乘以 hz 的乘积允许偏离整数多远, 在解析步数预算时
# 仍可被算作该整数。
_STEP_ROUNDING_ULPS = 16


@dataclass(frozen=True)
class Epochs:
    """重复次数, 外加用于合并各 epoch 分数的 reducer。

    对应 Inspect 的 ``Epochs(count, reducer)``; reducer 是一个已注册的名称
    (默认 ``"mean"``)。
    """

    count: int = 1
    reducer: str = "mean"

    def __post_init__(self) -> None:
        if not isinstance(self.count, int) or isinstance(self.count, bool) or self.count < 1:
            raise ConfigError(f"Epochs count must be an integer >= 1, got {self.count!r}")


@dataclass(frozen=True)
class TaskEnvelope:
    """任务的标识与 rollout 限制, 可安全地交给适配器。

    这就是 ``eval()`` 传给 embodiment 的可选 ``bind_task(envelope)`` 钩子的
    内容: 足够适配器为本次运行做展示或预分配(例如基于 ``max_steps`` 的
    操作员倒计时), 又不包含任何能让它揣测评分或数据集的信息。刻意不携带
    控制频率: rollout 自身不强制任何墙钟速率(R1, 修订版); 自定步调的
    embodiment 拥有自己的节奏。
    """

    name: str
    max_steps: int

    def __post_init__(self) -> None:
        if (
            not isinstance(self.max_steps, int)
            or isinstance(self.max_steps, bool)
            or self.max_steps < 1
        ):
            raise ConfigError(
                f"TaskEnvelope max_steps must be an integer >= 1, got {self.max_steps!r}"
            )


@dataclass
class Task:
    """一个任务: 场景、rubric、时间预算和试验次数, 与任何 embodiment 无关。

    用 ``rubrics`` 声明每次试验按什么来衡量(参见
    [`Rubric`][inspect_robots.rubric.Rubric]), 或者用 ``scorer`` 作为简写,
    表示每个 scorer 对应一个以其命名的 rubric。``scorer`` 接受 scorer 对象
    或**注册名**(如 ``scorer="success_at_end"``), 或两者混合的序列。
    两者必须且只能声明其一。

    rollout 时域也必须且只能声明一个。``max_steps`` 是已经解析好的;
    ``max_seconds`` 仅限关键字传参, 由 ``eval()`` 依据所配对 embodiment
    的正的有限 ``control_hz`` 来解析。
    """

    name: str
    scenes: Sequence[Scene]
    scorer: Scorer | str | Sequence[Scorer | str] | None = None
    max_steps: int | None = None
    epochs: int | Epochs = 1
    metadata: Mapping[str, Any] = field(default_factory=dict)
    max_seconds: float | None = field(default=None, kw_only=True)
    rubrics: Sequence[Rubric] = field(default=(), kw_only=True)
    # embodiment 必须在 reset 前显式声明的能力; 空集保持旧任务兼容。
    required_capabilities: frozenset[str] = field(default_factory=frozenset, kw_only=True)

    def __post_init__(self) -> None:
        if (self.scorer is None) == (not self.rubrics):
            raise ConfigError(
                f"Task {self.name!r}: declare exactly one of rubrics or scorer.\n"
                "fix: pass rubrics=[Rubric(...)], or scorer=... as shorthand "
                "for one rubric per scorer"
            )
        check_unique(self.rubrics, f"Task {self.name!r}")
        if not isinstance(self.required_capabilities, frozenset) or any(
            not isinstance(capability, str) or not capability
            for capability in self.required_capabilities
        ):
            raise ConfigError(
                f"Task {self.name!r}: required_capabilities must be a frozenset of "
                "non-empty capability names"
            )
        if (self.max_steps is None) == (self.max_seconds is None):
            raise ConfigError(
                f"Task {self.name!r}: declare exactly one of max_steps or max_seconds"
            )
        if self.max_steps is not None and (
            not isinstance(self.max_steps, int)
            or isinstance(self.max_steps, bool)
            or self.max_steps < 1
        ):
            raise ConfigError(f"Task {self.name!r}: max_steps must be >= 1, got {self.max_steps!r}")
        if self.max_seconds is not None and (
            isinstance(self.max_seconds, bool)
            or not math.isfinite(self.max_seconds)
            or self.max_seconds <= 0
        ):
            raise ConfigError(
                f"Task {self.name!r}: max_seconds must be finite and > 0, got {self.max_seconds!r}"
            )
        # Scene id 在下游会成为每次试验的标识(rollout 会构造
        # "{scene.id}-e{epoch}", FrameStore 再把它变成文件名), 所以重复 id
        # 会悄无声息地覆盖另一次试验的帧。
        seen: set[str] = set()
        for scene in self.scenes:
            if scene.id in seen:
                raise ConfigError(f"Task {self.name!r}: duplicate scene id {scene.id!r}")
            seen.add(scene.id)
        _ = self.epoch_spec  # 通过 Epochs 校验整数形式的 epochs 数量
        _ = self.scorers

    @property
    def task_rubrics(self) -> tuple[Rubric, ...]:
        """适用于每个场景的 rubric, 按声明顺序排列。

        使用 ``scorer`` 简写时, 每个 scorer 对应一个以其命名的 rubric, 因此
        结果仍以 scorer 的名字作为键。
        """
        if self.rubrics:
            return tuple(self.rubrics)
        return tuple(Rubric(name=s.name, scorer=s) for s in self._shorthand_scorers())

    def rubrics_for(self, scene: Scene) -> tuple[Rubric, ...]:
        """某个场景实际生效的 rubric: 任务的 rubric, 再加上场景自身的替换或新增。"""
        return merge(self.task_rubrics, scene.rubrics)

    @property
    def scorers(self) -> list[Scorer]:
        """任务级 rubric 的 scorer, 已解析, 按声明顺序排列。"""
        return [rubric.resolve_scorer() for rubric in self.task_rubrics]

    def _shorthand_scorers(self) -> list[Scorer]:
        """解析 ``scorer`` 简写中的注册名, 保持原有顺序。"""
        assert self.scorer is not None  # 仅在未声明 rubrics 时才会被调用
        # str 本身也是 Sequence: 要把它当作单个注册名处理, 绝不能当作一串
        # 单字符 "scorer"。
        if isinstance(self.scorer, str) or not isinstance(self.scorer, Sequence):
            raw: list[Scorer | str] = [self.scorer]
        else:
            raw = list(self.scorer)
        out: list[Scorer] = []
        for entry in raw:
            if isinstance(entry, str):
                from inspect_robots.registry import resolve

                out.append(cast(Scorer, resolve("scorer", entry)))
            else:
                out.append(entry)
        seen_names: set[str] = set()
        for s in out:
            if s.name in seen_names:
                raise ConfigError(f"Task {self.name!r}: duplicate scorer name {s.name!r}")
            seen_names.add(s.name)
        return out

    @property
    def epoch_spec(self) -> Epochs:
        """把整数形式的 epoch 数量规范化为一个 ``Epochs`` 规格。"""
        return self.epochs if isinstance(self.epochs, Epochs) else Epochs(count=self.epochs)

    @property
    def envelope(self) -> TaskEnvelope:
        """返回基于步数的任务在适配器侧的已解析视图。

        基于秒数的任务需要 embodiment 的频率, 必须使用
        [`resolve_envelope`][inspect_robots.task.Task.resolve_envelope]。
        """
        return self.resolve_envelope(None)

    def resolve_envelope(self, control_hz: float | None) -> TaskEnvelope:
        """依据 embodiment 的频率, 解析出适配器可安全使用的任务视图。

        兼容性检查通常会在调用本方法之前就拒绝非法频率。这里的校验是一道
        防御性的公共 API 护栏, 面向直接解析 envelope 的调用方。
        """
        if self.max_steps is not None:
            return TaskEnvelope(name=self.name, max_steps=self.max_steps)

        if (
            control_hz is None
            or isinstance(control_hz, bool)
            or not math.isfinite(control_hz)
            or control_hz <= 0
        ):
            raise ConfigError(
                f"Task {self.name!r}: max_seconds requires an embodiment control_hz "
                f"that is finite and > 0, got {control_hz!r}"
            )

        assert self.max_seconds is not None  # __post_init__ 保证的二选一不变量
        raw_steps = self.max_seconds * control_hz
        if not math.isfinite(raw_steps):
            raise ConfigError(
                f"Task {self.name!r}: max_seconds={self.max_seconds!r} at "
                f"control_hz={control_hz!r} does not yield a finite step budget"
            )
        # 与整数相差几个 ULP 以内的乘积就视为该整数: 1.1 * 50.0 得到
        # 55.00000000000001, 裸用 ceil() 会把它变成第 56 步。
        # 容差以乘积的 ULP 计, 因此能吸收字面量或计算输入(1.1 + 2.2、
        # 1 / 0.06)带来的舍入残差, 却绝不会吞掉一个浮点数真正能表示的
        # 小数步。
        nearest = round(raw_steps)
        if abs(raw_steps - nearest) <= _STEP_ROUNDING_ULPS * math.ulp(nearest):
            steps = nearest
        else:
            steps = math.ceil(raw_steps)
        # 两个因子都是正数, 所以即便它们的二进制浮点乘积会下溢到 0.0,
        # 向上取整后也至少有一步。
        return TaskEnvelope(name=self.name, max_steps=max(1, steps))
