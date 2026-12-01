"""Object-agnostic Cartesian visual servoing for shared grasp skills.

The control law operates on ``[x, y, z, yaw, pitch]`` in metres/radians and
leaves a trailing gripper value untouched. It knows nothing about simulators or
robot vendors; backend-specific safety limits remain the embodiment's job.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

_DEFAULT_STEP_LIMITS: tuple[float, float, float, float, float] = (
    0.003,
    0.003,
    0.002,
    0.05,
    0.05,
)
Pose = npt.NDArray[np.float64]


def wrap_angle(err: float) -> float:
    """Wrap an angle error to the shortest signed turn in ``[-pi, pi]``."""
    return math.atan2(math.sin(err), math.cos(err))


@dataclass(frozen=True)
class ServoConfig:
    """Tuning for the proportional Cartesian servo."""

    gain: float = 0.5
    step_limits: tuple[float, float, float, float, float] = _DEFAULT_STEP_LIMITS
    position_tol: float = 0.002
    yaw_tol: float = 0.03
    max_steps: int = 200


@dataclass(frozen=True)
class ServoResult:
    """Outcome of one closed-loop alignment run."""

    converged: bool
    steps: int
    position_error: float
    lost_target: bool = False


class CartesianServo:
    """A stateless proportional servo on ``[x, y, z, yaw, pitch]``."""

    def __init__(self, config: ServoConfig | None = None) -> None:
        """Store the config and pre-build the per-step clamp vector."""
        self.config = config or ServoConfig()
        self._limits = np.asarray(self.config.step_limits, dtype=np.float64)

    def error(self, current: Pose, target_pose: Pose) -> Pose:
        """Signed pose error with yaw/pitch wrapped; legacy targets omit pitch."""
        current = np.asarray(current, dtype=np.float64)
        target = np.asarray(target_pose, dtype=np.float64)
        controlled = min(target.size, 5)
        e = np.zeros_like(current)
        e[:controlled] = target[:controlled] - current[:controlled]
        e[3] = wrap_angle(float(e[3]))
        if controlled > 4:
            e[4] = wrap_angle(float(e[4]))
        return e

    def converged(self, current: Pose, target_pose: Pose) -> bool:
        """True when the requested position, yaw and pitch are within tolerance."""
        e = self.error(current, target_pose)
        controlled = min(np.asarray(target_pose).size, 5)
        return bool(
            np.all(np.abs(e[:3]) <= self.config.position_tol)
            and abs(float(e[3])) <= self.config.yaw_tol
            and (controlled <= 4 or abs(float(e[4])) <= self.config.yaw_tol)
        )

    def step(self, current: Pose, target_pose: Pose) -> Pose:
        """One clamped proportional nudge, preserving the gripper value."""
        current = np.asarray(current, dtype=np.float64)
        e = self.error(current, target_pose)
        controlled = min(e.size, self._limits.size, 5)
        correction = np.zeros_like(e)
        correction[:controlled] = np.clip(
            self.config.gain * e[:controlled], -self._limits[:controlled], self._limits[:controlled]
        )
        return current + correction


def servo_align(
    read_target: Callable[[], Pose | None],
    read_eef: Callable[[], Pose],
    send_target: Callable[[Pose], None],
    config: ServoConfig | None = None,
) -> ServoResult:
    """Re-read the target each step until aligned, lost, or out of budget."""
    cfg = config or ServoConfig()
    servo = CartesianServo(cfg)
    last_error = math.inf
    for step in range(cfg.max_steps):
        target = read_target()
        if target is None:
            return ServoResult(False, step, last_error, lost_target=True)
        current = read_eef()
        last_error = float(np.linalg.norm(servo.error(current, target)[:3]))
        if servo.converged(current, target):
            return ServoResult(True, step, last_error)
        send_target(servo.step(current, target))
    return ServoResult(False, cfg.max_steps, last_error)
