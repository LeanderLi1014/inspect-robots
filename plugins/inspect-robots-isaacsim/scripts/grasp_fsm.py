"""Programmatic grasp state machine for the vision-LLM Franka lift run.

Why this exists
---------------
The 2026-11-13 run (``log.md``) showed the failure class that natural-language
rules cannot fix on their own: the LLM knew the procedure, still flew a 5.7 cm
raise in one move, then opened the jaws again after the cube had escaped and
burned the rest of the budget on a compressed retry. ``success_at_end`` was
0.0 too, and always will be: the stock ``Isaac-Stack-Cube-Franka-IK-Abs-v0``
termination is ``mdp.cubes_stacked`` (cube_2 on cube_1 *and* cube_3 on cube_2),
so a lift-only goal can never satisfy it.

The procedure therefore moved into Python, in two layers that share one state
machine:

* :meth:`GraspGovernor.pre_check` - the ``LLMAgentPolicy`` motion pre-check
  hook. It vets a *whole planned move* before the tool plays a single env step
  and returns the refusal reason as the tool error the LLM reads, so a rejected
  move costs nothing and explains itself.
* :class:`GovernedEmbodiment` - the hard layer. Even a move that slips past the
  pre-check (or a setpoint the controller keeps replaying) cannot open the jaws
  while the cube is held above the table.

Perception stays with the LLM: nothing in *this* module hands it a coordinate.
The only privileged reads are (a) a tactile-style HELD / SLIPPING / ESCAPED flag
derived from the target cube's pose - what a real gripper's force sensors would
report - and (b) the cube height that :func:`cube_lifted` needs to score a
lift independently of the stock stacking termination.

The metric cube coordinates the policy reads come from a different place: the
embodiment's RGB-D perception (``rgbd_perception.py``), which derives them from
the camera's own images and calibration. Those are sensor measurements, not
simulator state, and they arrive on the same ``motion_report`` channel this
module appends to.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from inspect_robots.scorer import Score, Scorer
from inspect_robots.types import Action, Observation, StepResult
from inspect_robots_isaacsim import IsaacSimEmbodiment

if TYPE_CHECKING:
    from inspect_robots.rollout import Record
    from inspect_robots.scene import Scene, Target

# The eef_abs command/readback layout: [x, y, z, yaw, pitch, gripper] (the
# legacy 5-D layout without pitch still plays; pitch then stays 0).
_X, _Y, _Z, _YAW, _PITCH, _GRIP = 0, 1, 2, 3, 4, 5


def _grip_col(width: int) -> int:
    """Gripper column for a 5-D (pre-pitch) or 6-D eef_abs vector."""
    return _GRIP if width >= 6 else 4


#: Stock stack scene entity -> block colour. Single source of truth for the
#: perception segmentation and the prompt wording: switching the grasp target
#: is just picking another key (the run script's TARGET_CUBE knob).
CUBE_COLORS = {"cube_1": "blue", "cube_2": "red", "cube_3": "green"}

# --------------------------------------------------------------------------- #
# Thresholds. Every one is a procedure rule, not a perception estimate: they
# only use the arm's own readback plus the tactile hold flag.
# --------------------------------------------------------------------------- #
GRIP_OPEN_FRACTION = 0.5  # the embodiment closes at <= 0.5 and opens above it
#: The two gripper-height gates, and the height a grasp can actually be taken at.
#: These are NOT physics constants: they are where this arm's readback can settle,
#: which changes with the wrist. At yaw=0 over a cube the wrist reaches z~0.02; with
#: the wrist turned a quarter circle for a round grasp it stops near 0.06 even in
#: empty air 16 cm from any object (run 15), and a gate below that floor is a
#: deadlock - the agent closes at the floor, the latch arms (it cannot tell a pinch
#: from air), and OPEN is then refused for the rest of the trial because nothing can
#: get to 0.035. Both gates are therefore per-task tunables; the defaults are the
#: heights the cube task has always closed and released at.
RELEASE_MAX_Z = 0.035  # the jaws may only open with the cube back down on the table
CLOSE_MAX_Z = 0.030  # a close is only allowed at grasp height (else the pads shove)
#: ... unless the descent has already STALLED: demanding a commanded z under
#: CLOSE_MAX_Z anyway only taught agents to order z=0.0 - which the solver answers by
#: dragging the readback 1-3 cm along x (five live runs), the one error that lands a
#: pad on the cup's wall instead of straddling the body. A close taken purely in
#: place at the floor is accepted up to this measured height instead.
CLOSE_IN_PLACE_MAX_Z = 0.050
#: Travel a "close in place" move may add, and the rise that still disqualifies it.
CLOSE_IN_PLACE_TRAVEL = 0.005
CLOSE_IN_PLACE_RISE = 0.005
HOVER_MIN_Z = 0.10  # yaw may only be changed at hover height, jaws open
MAX_RAISE_PER_MOVE = 0.045  # staged raise while the cube is held (~4 cm per move)
#: Yaw the governor accepts. A square is mod-90 symmetric, so 0.79 rad already covers
#: every useful cube approach, and the arm's own yaw bound is a quarter turn, which a
#: round grasp needs to get out of the way of a handle or an asymmetric body.
#: Which line the jaws END UP on is a separate question, and the prompt used to get it
#: backwards: the finger prisms travel along the HAND's own y (pxr on the stock
#: panda_instanceable.usd: finger_joint1's axis resolves to hand +y, joint2's to -y),
#: and the base quat (1,0,0,0) maps hand y onto world y - the tilt axis. So an
#: UPRIGHT wrist already presses the two sides the pitch swings about, while turning a
#: quarter circle puts the jaw line IN the tilt plane, where one pad is levered up the
#: barrel and the other down (a grip taken there also inherits the depth readout's
#: ~15 mm error ALONG the jaw line, which the barrel's 15 mm of clearance cannot pay).
YAW_LIMIT = math.pi / 2  # the embodiment's own yaw bound
YAW_MOVE_TOLERANCE = 0.05  # readback lag makes a re-issued yaw differ slightly
TILT_MIN_Z = 0.20  # a held object may only tilt this high: the rim sweeps down as it pours
TILT_MOVE_TOLERANCE = 0.05  # same readback-lag grace as yaw

# Finger-joint readings (each finger spans [0, 0.04] m; the gap is their sum).
FINGER_EMPTY = 0.006  # closed on nothing
FINGER_CLEAR = 0.036  # at/above this the pads are clear of the cube

# Tactile windows: how far the cube may sit from the jaw centre and still count
# as "between the pads", and how far it may sag/drift before that is a slip.
JAW_WINDOW = 0.030
GRIP_WINDOW = 0.060
SLIP_SAG = 0.012
SLIP_DRIFT = 0.012

#: Reads the target cube's world pose as ``(x, y, z, yaw)``, or ``None``.
CubeProbe = Callable[[], tuple[float, float, float, float] | None]


@dataclass
class GraspState:
    """One trial's grasp state: what the arm reads and what the jaws hold."""

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    fingers: tuple[float, float] = (0.04, -0.04)
    holding: bool = False
    slipping: bool = False
    #: cube height minus hand height, captured when the latch armed.
    grip_dz: float | None = None
    #: cube-minus-hand lateral offset, captured when the latch armed.
    grip_dxy: tuple[float, float] | None = None
    blocked_opens: int = 0


class GraspGovernor:
    """The grasp rules the prompt could not enforce, in one state machine.

    ``sync`` folds each observation in, ``pre_check`` vets a planned move for
    the agent policy, ``enforce`` is the step-level latch, and ``status_lines``
    renders the tactile feedback the LLM sees (via the embodiment-agnostic
    ``extra["motion_report"]`` channel).
    """

    def __init__(
        self,
        *,
        target_cube: str = "cube_2",
        echo: bool = True,
        jaw_window: float = JAW_WINDOW,
        finger_empty: float = FINGER_EMPTY,
        grip_window: float = GRIP_WINDOW,
        slip_sag: float = SLIP_SAG,
        slip_drift: float = SLIP_DRIFT,
        close_max_z: float = CLOSE_MAX_Z,
        close_in_place_max_z: float = CLOSE_IN_PLACE_MAX_Z,
        release_max_z: float = RELEASE_MAX_Z,
    ) -> None:
        self.target_cube = target_cube
        self._echo = echo
        # Tactile windows are tunable per embodiment: a handle grasp sits the
        # object centre farther from the jaw centre (wider jaw_window) and pinches
        # a thinner bar (lower finger_empty) than a face-to-face cube grip. A mug
        # lifted by its handle hangs free and swings/tilts, so its root pose drifts
        # relative to the jaws: grip_window / slip_sag / slip_drift are widened to
        # tolerate that swing (the stable finger gap is the real hold signal).
        self._jaw_window = jaw_window
        self._finger_empty = finger_empty
        self._grip_window = grip_window
        self._slip_sag = slip_sag
        self._slip_drift = slip_drift
        # The heights a close/release may be taken at travel with the wrist: a
        # quarter-turned wrist cannot reach the z a yaw=0 wrist reaches, and gates
        # below the arm's floor strand the trial (see CLOSE_MAX_Z).
        self._close_max_z = close_max_z
        self._close_in_place_max_z = close_in_place_max_z
        self._release_max_z = release_max_z
        self._probe: CubeProbe | None = None
        self._state = GraspState()
        self._cube: tuple[float, float, float, float] | None = None
        self._cube_width_mm: float | None = None
        self._last_said: str | None = None

    # ------------------------------------------------------------------ #
    # Wiring
    # ------------------------------------------------------------------ #
    def bind(self, probe: CubeProbe | None) -> None:
        """Attach the privileged cube read (``None`` degrades to fingers only)."""
        self._probe = probe

    def reset(self) -> None:
        """Clear the latch and the calibration for a fresh trial."""
        self._state = GraspState()
        self._cube = None
        self._cube_width_mm = None
        self._last_said = None

    @property
    def state(self) -> GraspState:
        """The current state (read-only use by callers)."""
        return self._state

    # ------------------------------------------------------------------ #
    # Observation -> state
    # ------------------------------------------------------------------ #
    def sync(self, observation: Observation) -> None:
        """Fold one observation's proprioception (and cube read) into the state."""
        self._cube = self._probe() if self._probe is not None else None
        eef = observation.state.get("eef")
        if eef is not None:
            vec = np.asarray(eef, dtype=np.float64).reshape(-1)
            if vec.size >= 5:
                state = self._state
                state.x, state.y, state.z = float(vec[_X]), float(vec[_Y]), float(vec[_Z])
                state.yaw = float(vec[_YAW])
                if vec.size >= 6:
                    state.pitch = float(vec[_PITCH])
        fingers = observation.state.get("gripper")
        if fingers is not None:
            vec = np.asarray(fingers, dtype=np.float64).reshape(-1)
            if vec.size >= 2:
                self._state.fingers = (float(vec[0]), float(vec[1]))
        if self._cube_width_mm is None and self._cube is not None:
            # Coarse fallback until a measured span arrives: a cube resting flat
            # has its centre about one half-width up. The physics root can sit
            # a few mm off the geometric centre, so this guess is approximate.
            self._cube_width_mm = 2000.0 * float(self._cube[2])
        self._update_hold()

    def _finger_abs(self) -> tuple[float, float]:
        """The two finger readings as (smaller, larger) magnitudes."""
        a, b = (abs(float(v)) for v in self._state.fingers)
        return (a, b) if a <= b else (b, a)

    def gap_mm(self) -> float:
        """The pad gap in millimetres (the two finger joints, summed)."""
        low, high = self._finger_abs()
        return 1000.0 * (low + high)

    def set_cube_width_mm(self, width_mm: float) -> None:
        """Override the cube width with a direct measurement (the RGB-D span).

        The reset-height guess (``2000 * z``) assumes the physics root sits at
        the cube's geometric centre; on this rig it sits ~2 mm low, which made
        a face-to-face grip read ~4 mm "too wide" and report edges/corners.
        A measured span wins whenever it is physically plausible.
        """
        if 5.0 <= width_mm <= 100.0:
            self._cube_width_mm = width_mm

    def set_jaw_window(self, jaw_window: float) -> None:
        """Retune how far the held object may sit off the jaw centre.

        A handle grasp aims the jaws at a perceived bar whose centre is a
        sensed reach away from the object centroid, so the run script can set
        the window online from the RGB-D affordance instead of an offline
        constant. Outside [0.02, 0.20] m the request is refused (echoed) - a
        window that small cannot cover any real grip, one that large stops
        being a tactile check at all.
        """
        if 0.02 <= jaw_window <= 0.20:
            self._jaw_window = float(jaw_window)
        else:
            self._say(
                f"jaw window {jaw_window:.3f} m is outside [0.02, 0.20]; keeping "
                f"{self._jaw_window:.3f} m"
            )

    def _pads_on_something(self) -> bool:
        """True when the fingers stopped short of both extremes."""
        low, high = self._finger_abs()
        return high > self._finger_empty and low < FINGER_CLEAR

    def _cube_in_jaw(self) -> bool:
        """True when the cube is between the pads (privileged tactile read)."""
        offsets = self._grip_offsets()
        if offsets is None:
            return True  # no read available: trust the fingers alone
        lateral, down = offsets
        return abs(lateral) <= self._jaw_window and abs(down) <= self._grip_window

    def _grip_offsets(self) -> tuple[float, float] | None:
        """Where the object sits relative to a grip of THIS tilt: ``(lateral, down)``.

        A held object hangs from the pads along the hand's own approach axis, so a
        wrist tilted by ``p`` swings its physics root out by ``drop*sin p``
        horizontally and pulls it up by ``drop*(1 - cos p)``. Measuring the offset
        against the straight-down rest therefore calls a legitimate pour a lost
        grip: run 18's 135 mm cup, tilted 0.75 rad on a 98 mm drop, read 80 mm
        "off the jaw centre", the latch released mid-pour, and the empty-jaws rules
        then refused every move the shut gripper was part of. Subtracting the
        swing the tilt was always going to produce leaves only what actually moved
        - the object sliding down the barrel, or a shove off the axis. The
        baselines are captured when the latch arms, at an upright wrist, so before
        then (and for the arming test itself) the correction is not applied.
        """
        cube, state = self._cube, self._state
        if cube is None:
            return None
        lateral = math.hypot(cube[0] - state.x, cube[1] - state.y)
        down = state.z - cube[2]
        if state.grip_dz is not None:
            drop = abs(state.grip_dz)
            lateral -= drop * abs(math.sin(state.pitch))
            down -= drop * abs(math.cos(state.pitch))
        return lateral, down

    def _update_hold(self) -> None:
        """Arm/release the latch and track slip while it is armed."""
        state = self._state
        on_object = self._pads_on_something() and self._cube_in_jaw()
        if on_object:
            if not state.holding:
                state.holding = True
                cube = self._cube
                state.grip_dz = None if cube is None else cube[2] - state.z
                state.grip_dxy = None if cube is None else (cube[0] - state.x, cube[1] - state.y)
                self._say(
                    f"latch ARMED at z={state.z:.3f} (finger gap {self.gap_mm():.1f} mm): "
                    "the jaws will not open again above the table"
                )
            state.slipping = self._slipping()
        elif state.holding:
            state.holding = False
            state.slipping = False
            state.grip_dz = None
            state.grip_dxy = None
            self._say(
                f"latch RELEASED at z={state.z:.3f}: nothing is between the pads any more "
                "(the cube escaped or was set down)"
            )

    def _slipping(self) -> bool:
        """True when the cube is sagging or drifting out of a latched grip."""
        if self._cube is None or self._state.grip_dz is None:
            return False
        offsets = self._grip_offsets()
        if offsets is None:  # pragma: no cover - guarded above by the cube read
            return False
        lateral, down = offsets
        return down > self._slip_sag or abs(lateral) > self._slip_drift

    # ------------------------------------------------------------------ #
    # Layer 1: refuse a planned move before it costs a step
    # ------------------------------------------------------------------ #
    def pre_check(self, waypoints: npt.NDArray[np.float64]) -> str | None:
        """Vet a whole planned ``move_to``; return the refusal reason, else ``None``.

        ``waypoints`` is the (steps x dims) absolute path the tool is about to
        play, in the same ``[x, y, z, yaw, (pitch,) gripper]`` layout as the command.
        """
        path = np.asarray(waypoints, dtype=np.float64)
        if path.ndim != 2 or path.shape[0] == 0 or path.shape[1] < 5:
            return None  # not an eef_abs path this governor understands
        state = self._state
        z_path, yaw_path = path[:, _Z], path[:, _YAW]
        if path.shape[1] >= 6:
            pitch_path, grip_path = path[:, _PITCH], path[:, _GRIP]
        else:  # legacy 5-D chunk: no tilt dim
            pitch_path, grip_path = np.zeros(len(path)), path[:, 4]
        z_end = float(z_path[-1])
        yaw_end, grip_end = float(yaw_path[-1]), float(grip_path[-1])
        pitch_end = float(pitch_path[-1])
        # Rotation rules judge the INTENT of this path, not the tracking error.
        # The tool interpolates from its remembered setpoint, so comparing the
        # endpoint against the MEASUREd angle would refuse any plain translation
        # once the wrist slipped (a tilted grip measured 0.19 rad off its commanded
        # yaw and then every raise/lift was blocked as "rotating in mid-grip").
        yaw_start, pitch_start = float(yaw_path[0]), float(pitch_path[0])
        grip_start = float(grip_path[0])
        opening = grip_end > GRIP_OPEN_FRACTION
        # ``closing`` has to mean THIS PATH SHUTS THE JAWS, not "the command is
        # shut". A gripper-only move interpolates from the remembered setpoint, so
        # an arm that is already closed stays "closing" on every subsequent move -
        # and once its latch is lost (see ``_grip_offsets``) the whole trial locks:
        # run 18 tilted to 0.75 rad, the grip escaped the tactile test, and then a
        # plain pitch, a plain lower and a plain hold were each refused with "the
        # jaws are shut at z=0.215 ... a close is only allowed at z <= 0.115".
        closing = not opening and grip_start > GRIP_OPEN_FRACTION

        if abs(yaw_end) > YAW_LIMIT + 1e-6:
            wrapped = _wrap_yaw(yaw_end)
            return (
                f"yaw {yaw_end:+.3f} rad is outside [{-YAW_LIMIT:.2f}, {YAW_LIMIT:.2f}]; a "
                f"square is mod-90 symmetric, so use the equivalent {wrapped:+.3f} rad instead "
                "(a round grasp never needs more than a quarter turn either)"
            )
        if abs(yaw_end - yaw_start) > YAW_MOVE_TOLERANCE:
            if state.holding:
                return (
                    "the jaws hold the cube, so yaw is frozen: rotating in mid-grip levers it "
                    "out. Lower it to the table (z <= 0.03), open, then re-align"
                )
            if float(z_path.min()) < HOVER_MIN_Z:
                return (
                    f"yaw may only change at hover height (z >= {HOVER_MIN_Z}) with the jaws "
                    f"open; this path rotates down at z={float(z_path.min()):.3f}, where the "
                    "open pads shove the cube. Align yaw first, then descend with yaw frozen"
                )
            if float(grip_path.min()) <= GRIP_OPEN_FRACTION:
                return "yaw may only change with the jaws open along the whole path"
        if abs(pitch_end - pitch_start) > TILT_MOVE_TOLERANCE:
            if float(z_path.min()) < TILT_MIN_Z:
                if state.holding:
                    return (
                        f"tilting a held object needs clearance: a tilt of "
                        f"{abs(pitch_end):.2f} rad sweeps its rim down by roughly its "
                        f"height, and this path dips to z={float(z_path.min()):.3f} < "
                        f"{TILT_MIN_Z}. Lift higher first, then tilt"
                    )
                return (
                    f"pitch may only change above z={TILT_MIN_Z} when the jaws are empty: this "
                    f"path dips to z={float(z_path.min()):.3f}, where tilted fingers sweep "
                    "through the table (and whatever sits on it). Lift first, or keep pitch "
                    "fixed"
                )
            if not state.holding:
                # Free-space wrist re-orientation: the only way to undo a tilt left
                # over by a dropped object. Banning it outright stranded a run with
                # the wrist pinned at 1.55 rad and nothing but refusals to try.
                pass
            elif float(state.z) < TILT_MIN_Z:
                # The commanded path is honest; the arm is not. A loaded tilt stage
                # sags the READBACK by up to 15 cm (the live run went z 0.228 ->
                # 0.138 while taking pitch 1.91 -> 1.59), and the next stage from
                # there drove the held cup through the table and out of the jaws.
                # So the gate uses the measured height, not the requested one.
                return (
                    f"pitch may only change from z >= {TILT_MIN_Z}, and the wrist is actually "
                    f"at z={float(state.z):.3f} - a previous tilt stage sagged it there. Lift "
                    "back to ~0.25, let the readback settle, then take the next stage"
                )
        if closing and not state.holding:
            # Path-based, not just the endpoint: a move that shuts the jaws on
            # the way down closes on the cube's top face (or on air) somewhere
            # above grasp height, which is exactly how it gets shoved.
            shut = z_path[grip_path <= GRIP_OPEN_FRACTION]
            travel = float(
                math.hypot(
                    float(path[:, _X].max()) - float(path[:, _X].min()),
                    float(path[:, _Y].max()) - float(path[:, _Y].min()),
                )
            )
            in_place = (
                float(state.z) <= self._close_in_place_max_z
                and float(z_path.max()) <= float(state.z) + CLOSE_IN_PLACE_RISE
                and travel <= CLOSE_IN_PLACE_TRAVEL
            )
            if shut.size and float(shut.max()) > self._close_max_z and not in_place:
                return (
                    f"the jaws are shut at z={float(shut.max()):.3f} along this path, but a "
                    f"close is only allowed at z <= {self._close_max_z}: shut pads travelling "
                    "above the cube catch its top face and shove it (or close on air and waste "
                    "~80 steps). Descend with the jaws OPEN, then close at grasp height in its "
                    "own move"
                )
        if opening and state.holding and float(z_path.max()) > self._release_max_z + 0.01:
            state.blocked_opens += 1
            return (
                "GRIPPER LATCH: the cube is held, so the jaws stay closed above "
                f"z={self._release_max_z}; this path opens while z reaches "
                f"{float(z_path.max()):.3f} and would drop it. Lower to z <= {self._release_max_z} "
                "in its own move first, then open"
            )
        if state.slipping and z_end > state.z + 0.005:
            return (
                "the grasp sensor reports SLIPPING: raising now finishes the drop. Lower "
                "straight to z ~0.02 so the cube re-seats in the jaws, then re-check"
            )
        if state.holding and z_end - state.z > MAX_RAISE_PER_MOVE:
            return (
                "staged raise: with the cube held one move may raise at most "
                f"{MAX_RAISE_PER_MOVE * 100:.1f} cm, and z {state.z:.3f} -> {z_end:.3f} is "
                f"{(z_end - state.z) * 100:.1f} cm. Raise to z <= "
                f"{state.z + MAX_RAISE_PER_MOVE:.3f}, read the grasp sensor, then continue"
            )
        return None

    # ------------------------------------------------------------------ #
    # Layer 2: the hard latch, at the physics boundary
    # ------------------------------------------------------------------ #
    def enforce(self, action: Action) -> tuple[Action, list[str]]:
        """Rewrite an action that would open the jaws on a held cube in mid-air."""
        data = np.asarray(action.data, dtype=np.float64).reshape(-1)
        state = self._state
        if data.size < 5 or not state.holding or data[_grip_col(data.size)] <= GRIP_OPEN_FRACTION:
            return action, []
        if state.z <= self._release_max_z:
            # A deliberate release with the cube back down: allowed, latch off.
            state.holding = False
            state.slipping = False
            self._say(f"latch released on purpose at z={state.z:.3f} (cube down on the table)")
            return action, []
        blocked = data.copy()
        blocked[_grip_col(data.size)] = 0.0
        state.blocked_opens += 1
        note = (
            f"GRIPPER LATCH: OPEN refused at z={state.z:.3f} while the cube is held - the "
            f"jaws stayed closed. Lower to z <= {self._release_max_z} to release it"
        )
        self._say(note)
        return replace(action, data=blocked.astype(np.float32)), [note]

    # ------------------------------------------------------------------ #
    # Reporting
    # ------------------------------------------------------------------ #
    def status_lines(self) -> list[str]:
        """The tactile line rendered with every observation (no coordinates)."""
        state = self._state
        gap = self.gap_mm()
        if not state.holding:
            if gap <= 2000.0 * self._finger_empty:
                # The pads met nothing: an empty close, or the cube escaped.
                return [
                    f"grasp sensor: NOTHING HELD (jaws shut on nothing, gap {gap:.1f} mm) - "
                    "no cube between the pads; open and reposition"
                ]
            return [f"grasp sensor: NOTHING HELD (finger gap {gap:.1f} mm)"]
        contact = ""
        if self._cube_width_mm is not None:
            excess = gap - self._cube_width_mm
            if excess > 1.5:
                contact = (
                    f" - {excess:.1f} mm wider than the cube, so the pads are on edges/corners"
                )
            elif excess < -8.0:
                # The latch arms on proximity, not on contact, so it can arm with the
                # object beside the pads: run 15 lifted on a "HELD" whose gap was 45 mm
                # narrower than the cup and spent the rest of the trial chasing a cup
                # that was never between the fingers. Say so in the same line.
                contact = (
                    f" - but this gap is {-excess:.0f} mm NARROWER than the "
                    f"{self._cube_width_mm:.0f} mm object, so the pads are not on it: "
                    "that is air, not a hold"
                )
            else:
                contact = " - face-to-face contact"
        if state.slipping:
            return [
                f"grasp sensor: SLIPPING (finger gap {gap:.1f} mm{contact}) - stop raising, "
                "lower to z ~0.02 so the cube re-seats"
            ]
        width = "" if self._cube_width_mm is None else f" for a {self._cube_width_mm:.1f} mm cube"
        return [
            f"grasp sensor: HELD (finger gap {gap:.1f} mm{width}{contact}); the gripper latch "
            f"is armed, so an OPEN is refused above z {self._release_max_z}"
        ]

    @property
    def telemetry(self) -> dict[str, Any]:
        """Privileged per-step facts for the record and the lift scorer.

        ``StepResult.info`` is log-only: the prompt renders ``Observation``
        state/extra, so these values never reach the policy.
        """
        cube, state = self._cube, self._state
        return {
            "cube_x": None if cube is None else round(float(cube[0]), 5),
            "cube_y": None if cube is None else round(float(cube[1]), 5),
            "cube_z": None if cube is None else round(float(cube[2]), 5),
            "cube_yaw": None if cube is None else round(float(cube[3]), 4),
            "grasp_held": bool(state.holding),
            "grasp_slipping": bool(state.slipping),
            "finger_gap_mm": round(self.gap_mm(), 2),
            "blocked_opens": int(state.blocked_opens),
        }

    def _say(self, text: str) -> None:
        """Echo a state-machine event once (the human log, never the prompt)."""
        if text == self._last_said:
            return
        self._last_said = text
        if self._echo:
            print(f"[governor] {text}", flush=True)


def _wrap_yaw(yaw: float) -> float:
    """Wrap a yaw into ``[-pi/4, pi/4]`` using the square's 90 deg symmetry."""
    wrapped = math.fmod(yaw, math.pi / 2)
    if wrapped > math.pi / 4:
        wrapped -= math.pi / 2
    elif wrapped < -math.pi / 4:
        wrapped += math.pi / 2
    return wrapped


class GovernedEmbodiment(IsaacSimEmbodiment):
    """``IsaacSimEmbodiment`` with the grasp state machine wired into the loop.

    ``governor.pre_check`` is meant to be handed to ``LLMAgentPolicy``; the
    step-level latch, the tactile status line and the privileged telemetry are
    applied here.
    """

    def __init__(
        self,
        *args: Any,
        target_cube: str = "cube_2",
        governor_echo: bool = True,
        jaw_window: float = JAW_WINDOW,
        finger_empty: float = FINGER_EMPTY,
        grip_window: float = GRIP_WINDOW,
        slip_sag: float = SLIP_SAG,
        slip_drift: float = SLIP_DRIFT,
        close_max_z: float = CLOSE_MAX_Z,
        close_in_place_max_z: float = CLOSE_IN_PLACE_MAX_Z,
        release_max_z: float = RELEASE_MAX_Z,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.governor = GraspGovernor(
            target_cube=target_cube,
            echo=governor_echo,
            jaw_window=jaw_window,
            finger_empty=finger_empty,
            grip_window=grip_window,
            slip_sag=slip_sag,
            slip_drift=slip_drift,
            close_max_z=close_max_z,
            close_in_place_max_z=close_in_place_max_z,
            release_max_z=release_max_z,
        )
        self.governor.bind(self.read_target_cube)
        # The RGB-D readout follows the same target: segment and name the
        # block the latch and the scorer are bound to.
        self.cube_color = CUBE_COLORS.get(target_cube, "red")

    def read_target_cube(self) -> tuple[float, float, float, float] | None:
        """The target cube's world pose, or ``None`` when the sim cannot be read."""
        env = getattr(self, "_env", None)
        if env is None:
            return None
        try:
            cube = env.unwrapped.scene[self.governor.target_cube]
            pos = cube.data.root_pos_w[0]
            quat = cube.data.root_quat_w[0]
            # Isaac Lab 3.0 stores quaternions as (x, y, z, w) - see
            # ``mdp.observations.root_quat_w``. Unpacking w-first silently
            # reported a yaw ~pi off, which made the governor's yaw gate reject
            # well-aligned grasps.
            x, y, z, w = (float(v) for v in quat[:4])
            yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
            return float(pos[0]), float(pos[1]), float(pos[2]), yaw
        except Exception as exc:  # a missing entity must never kill a run
            if not getattr(self, "_warned_cube_probe", False):
                self._warned_cube_probe = True
                print(f"[governor] cube probe unavailable ({exc!r}); fingers only", flush=True)
            return None

    def reset(self, scene: Scene, *, seed: int | None = None) -> Observation:
        """Reset the sim, then the latch, and log the seeded spawn (human log only)."""
        observation = super().reset(scene, seed=seed)
        self.governor.reset()
        self.governor.sync(observation)
        self._sync_measured_width()
        cube = self.governor._cube
        if cube is not None:
            print(
                f"[governor] seed={seed} {self.governor.target_cube} spawn "
                f"x={cube[0]:.4f} y={cube[1]:.4f} z={cube[2]:.4f} yaw={cube[3]:+.3f} rad",
                flush=True,
            )
        return self._annotate(observation)

    def step(self, action: Action) -> StepResult:
        """Enforce the latch, step, then fold the new state back into the governor."""
        action, notes = self.governor.enforce(action)
        result = super().step(action)
        self.governor.sync(result.observation)
        self._sync_measured_width()
        return replace(
            result,
            observation=self._annotate(result.observation, notes),
            info={**dict(result.info), **self.governor.telemetry},
        )

    def _sync_measured_width(self) -> None:
        """Feed the RGB-D measured cube span into the governor's width gauge.

        Only a top-face fix carries a span (``height_m > 0``); the silhouette
        fallback leaves the previous width in place.
        """
        estimate = self.last_cube_estimate
        if estimate is not None and estimate.height_m > 0.0:
            self.governor.set_cube_width_mm(1000.0 * float(estimate.height_m))

    def _annotate(self, observation: Observation, notes: Sequence[str] = ()) -> Observation:
        """Append the tactile status lines to the ``motion_report`` channel.

        The embodiment may already have written lines there (the RGB-D metric
        cube readout), so merge rather than replace: overwriting the channel
        would silently drop the depth report the policy needs for alignment.
        """
        report = observation.extra.get("motion_report")
        existing = report.get("lines", []) if isinstance(report, Mapping) else []
        upstream = [line for line in existing if isinstance(line, str)]
        lines = [*upstream, *notes, *self.governor.status_lines()]
        if not lines:
            return observation
        return replace(
            observation,
            extra={**dict(observation.extra), "motion_report": {"lines": list(lines)}},
        )


@dataclass(frozen=True)
class _CubeLifted:
    """Score a lift from the embodiment's privileged cube telemetry."""

    min_z: float = 0.10
    hold_steps: int = 10
    name: str = "cube_lifted"

    def __call__(self, record: Record, target: Target | None = None) -> Score:
        """1.0 when the cube ends up high on a grip that never let go."""
        pairs: list[tuple[float, bool]] = []
        for step in getattr(record, "steps", ()):
            info = getattr(step.result, "info", None) or {}
            height = info.get("cube_z")
            if height is not None:
                pairs.append((float(height), bool(info.get("grasp_held"))))
        if not pairs:
            return Score(value=None, explanation="no cube telemetry in this record")
        heights = [pair[0] for pair in pairs]
        held = [pair[1] for pair in pairs]
        peak, final_z = max(heights), heights[-1]
        # The last raise is a ramp, so the height bar applies to the peak and to
        # where the cube ended, while the continuity bar - grip closed and the
        # cube following for several frames - applies from the first step that
        # reached height all the way to the end (a brief re-grip after a slip
        # must not pass). The tail window keeps a lift that ends right at the
        # top of the ramp from scoring zero.
        reached = self.min_z - 0.01
        start = next((i for i, z in enumerate(heights) if z >= reached), len(heights))
        carried_phase, tail = held[start:], held[-self.hold_steps :]
        lifted = peak >= self.min_z and final_z >= reached
        continuous = all(carried_phase) and bool(tail) and all(tail)
        if lifted and continuous:
            explanation = (
                f"cube carried to z={final_z:.3f} (peak {peak:.3f} >= {self.min_z}) with an "
                f"unbroken grip over the last {len(tail)} steps"
            )
            return Score(
                value=1.0,
                explanation=explanation,
                metadata={"peak_cube_z": peak, "final_cube_z": final_z},
            )
        if not lifted:
            reason = (
                f"never got high enough (peak {peak:.3f} < {self.min_z})"
                if peak < self.min_z
                else f"reached {peak:.3f} but the cube is back down at {final_z:.3f}"
            )
        else:
            broke = next((i for i, was_held in enumerate(held[start:], start) if not was_held), -1)
            reason = f"the grip was not continuous (it broke at step {broke})"
        return Score(
            value=0.0,
            explanation=(
                f"{reason}: final cube z {final_z:.3f}, peak {peak:.3f}, held over the last "
                f"{len(tail)} steps: {tail}"
            ),
            metadata={"peak_cube_z": peak, "final_cube_z": final_z},
        )


def cube_lifted(
    *,
    min_z: float = 0.10,
    hold_steps: int = 10,
    name: str = "cube_lifted",
) -> Scorer:
    """Score 1.0 iff the target cube is carried above ``min_z`` on an unbroken grip.

    Independent of the stock ``cubes_stacked`` termination, which needs all
    three cubes stacked and can therefore never credit a lift-only goal.
    Colour-agnostic: it reads whichever cube the governor is bound to.
    """
    return _CubeLifted(min_z=min_z, hold_steps=hold_steps, name=name)


#: Back-compatible alias from when the target was always the red block.
red_cube_lifted = cube_lifted


__all__ = [
    "CUBE_COLORS",
    "GovernedEmbodiment",
    "GraspGovernor",
    "GraspState",
    "cube_lifted",
    "red_cube_lifted",
]
