"""Object-agnostic Cartesian visual servoing for the grasp runs.

Why this exists
---------------
``move_to`` interpolates open-loop to a FIXED target: once the LLM commits to a
pose the arm flies there even if the object moved or the estimate was off. This
module closes the loop on the OBJECT: every control step it re-reads the target
from perception and nudges the end-effector toward it, so residual perception
error and object motion are corrected continuously instead of costing another
LLM call. The control law is a plain proportional Cartesian servo (PBVS) that
knows nothing about cubes, cups or any shape, so the same aligner works for any
object once a grasp pose has been chosen.

Scope (honest)
--------------
This generalises ALIGNMENT, not grasp planning. Deciding WHERE on an irregular
object to grasp (antipodal surfaces, force closure) still needs a grasp-pose
source - the VLM's affordance reasoning or a grasp network. The servo only
converges the jaws to whatever target pose it is handed.

Conventions
-----------
* Operates on the eef_abs pose layout ``[x, y, z, yaw]`` (metres / rad); the
  gripper dim is passed through untouched (it is commanded separately).
* Yaw error is wrapped to the shortest turn so the wrist never spins the long way.
* Each correction is clamped to the per-step caps the differential IK can track
  (the same values as ``embodiment._EEF_MAX_STEP``), so a servo step is always
  IK-feasible.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

#: Per-step caps for [x, y, z, yaw], matching embodiment._EEF_MAX_STEP so a servo
#: nudge is always within what the differential IK converges on in one step.
_DEFAULT_STEP_LIMITS: tuple[float, float, float, float] = (0.003, 0.003, 0.002, 0.05)

Pose = npt.NDArray[np.float64]


def wrap_angle(err: float) -> float:
    """Wrap an angle error to the shortest signed turn in ``[-pi, pi]``."""
    return math.atan2(math.sin(err), math.cos(err))


@dataclass(frozen=True)
class ServoConfig:
    """Tuning for the proportional Cartesian servo.

    ``gain`` in ``(0, 1]`` sets convergence smoothness: 1 is deadbeat (one step
    to the cap), below 1 gives exponential approach without overshoot.
    ``position_tol`` / ``yaw_tol`` define "aligned". ``max_steps`` bounds one run.
    """

    gain: float = 0.5
    step_limits: tuple[float, float, float, float] = _DEFAULT_STEP_LIMITS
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
    """A proportional position-based visual servo on ``[x, y, z, yaw]``.

    Stateless apart from its config: each :meth:`step` maps the current readback
    and a perceived target pose to a clamped, IK-feasible absolute target. The
    closed-loop behaviour (re-reading the target every step) lives in
    :func:`servo_align`, which keeps this class trivially unit-testable.
    """

    def __init__(self, config: ServoConfig | None = None) -> None:
        """Store the config and pre-build the per-step clamp vector."""
        self.config = config or ServoConfig()
        self._limits = np.asarray(self.config.step_limits, dtype=np.float64)

    def error(self, current: Pose, target_pose: Pose) -> Pose:
        """Signed pose error ``target - current`` with yaw wrapped short-way."""
        e = np.asarray(target_pose, dtype=np.float64) - np.asarray(current, dtype=np.float64)[:4]
        e[3] = wrap_angle(float(e[3]))
        return e

    def converged(self, current: Pose, target_pose: Pose) -> bool:
        """True when x/y/z and yaw are both inside their tolerances."""
        e = self.error(current, target_pose)
        return bool(
            np.all(np.abs(e[:3]) <= self.config.position_tol)
            and abs(float(e[3])) <= self.config.yaw_tol
        )

    def step(self, current: Pose, target_pose: Pose) -> Pose:
        """One servo correction: a clamped proportional nudge, gripper held.

        ``current`` is the 5-D eef readback ``[x, y, z, yaw, grip]``; the returned
        5-D absolute target corrects only the pose and leaves the gripper as-is.
        """
        current = np.asarray(current, dtype=np.float64)
        e = self.error(current, target_pose)
        correction = np.clip(self.config.gain * e, -self._limits, self._limits)
        out = current.copy()
        out[:4] = current[:4] + correction
        return out


def servo_align(
    read_target: Callable[[], Pose | None],
    read_eef: Callable[[], Pose],
    send_target: Callable[[Pose], None],
    config: ServoConfig | None = None,
) -> ServoResult:
    """Closed-loop alignment: re-read the target every step until converged.

    This is the visual-servo skill body, decoupled from any embodiment via three
    callbacks so it can be driven by Isaac OR unit-tested with a simulated plant:

    * ``read_target()`` -> the perceived ``[x, y, z, yaw]`` grasp pose, or ``None``
      when perception lost the object (the run aborts with ``lost_target``).
    * ``read_eef()`` -> the current 5-D eef readback.
    * ``send_target(pose5)`` -> command one control step toward that absolute pose.

    Returns when aligned, when the target is lost, or when ``max_steps`` is spent.
    """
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
