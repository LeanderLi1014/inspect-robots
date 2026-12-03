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
from dataclasses import dataclass, field, replace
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


def _rotation_min_z(angle_path: npt.NDArray[np.float64], z_path: npt.NDArray[np.float64]) -> float:
    """只取姿态实际变化的路段高度。排除后续固定姿态的下降。"""
    changing = np.abs(np.diff(angle_path)) > 1e-9
    if not changing.any():
        return float(z_path.min())
    rotating = np.r_[changing, False] | np.r_[False, changing]
    return float(z_path[rotating].min())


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
#: How far the wrist may still be ROLLED from the posture the object was grasped in
#: when the jaws open. Height alone does not describe "the base is down": run13
#: (2026-12-02) descended to z=0.090 and opened with 0.66 rad of residual roll, so
#: the cup was still ~33 deg over and came down on its RIM - it rolled 74 mm across
#: the table and finished on its side, after a pour that put 7 of 13 parcels in the
#: bowl. 0.25 rad is ~14 deg, inside the ~22 deg this 50 mm x 125 mm cup needs to
#: topple, so a release taken here still settles onto its base.
RELEASE_MAX_TILT = 0.25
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
HORIZONTAL_PITCH = 1.0  # |pitch| above this: the wrist works sideways, not top-down
FOOTPRINT_PAD_MARGIN = 0.020  # pad sweep added to the vessel's half width
DESCEND_DZ = 1e-3  # a path segment below -this dz counts as descending
MAX_RAISE_PER_MOVE = 0.045  # staged raise while the cube is held (~4 cm per move)
#: Yaw the governor accepts. This is a POLICY number, not a joint stop: the wrist it
#: is checked against (j7) has +-2.897 rad of travel, and the quarter turn it used to
#: be was the reach a SQUARE grasp needs, since a square is mod-90 symmetric.
#: A round body has no yaw preference, so the bound only has to stay inside the joint.
#: It was raised from pi/2 to 1.65 on 2026-12-01 because the pour is a ROLL on this
#: dim: with the loaded pitch walled at -0.45 rad, the roll is the only way to lay the
#: cup over, and at 1.5 rad the window ended 0.07 rad from a stop that a 0.25 rad
#: step cannot approach. 1.65 rad is ~94 deg of roll: past level, still short of j7.
#: Which line the jaws END UP on is a separate question, and the prompt used to get it
#: backwards: the finger prisms travel along the HAND's own y (pxr on the stock
#: panda_instanceable.usd: finger_joint1's axis resolves to hand +y, joint2's to -y),
#: and the base quat (1,0,0,0) maps hand y onto world y - the tilt axis. So an
#: UPRIGHT wrist already presses the two sides the pitch swings about, while turning a
#: quarter circle puts the jaw line IN the tilt plane, where one pad is levered up the
#: barrel and the other down (a grip taken there also inherits the depth readout's
#: ~15 mm error ALONG the jaw line, which the barrel's 15 mm of clearance cannot pay).
YAW_LIMIT = 1.65  # policy bound on the roll, inside j7's +-2.897
YAW_MOVE_TOLERANCE = 0.05  # readback lag makes a re-issued yaw differ slightly
TILT_MIN_Z = 0.20  # a held object may only tilt this high: the rim sweeps down as it pours
TILT_MOVE_TOLERANCE = 0.05  # same readback-lag grace as yaw
HELD_TILT_STEP = 0.5  # max |pitch| per move while holding: a long sweep sags the wrist
#: A commanded pitch the arm refused to deliver. A loaded wrist trails its setpoint by
#: ~0.08 rad (compliance), so only a gap this big is a WALL rather than lag: run11
#: (2026-12-01) held the cup at a measured -0.51 rad through five commands asked for
#: -0.20 / -0.15 / -0.45 / -0.04 / -0.35, i.e. 0.16 to 0.47 rad of missing travel, with
#: j5 pinned on its +2.897 limit and the cup stuck at ~40 deg of tilt. Pushing that
#: axis again is how a whole pour window gets spent, so the governor names it once.
PITCH_WALL_LAG = 0.12
#: Yaw a HELD grasp may be corrected by, per move. Freezing it outright was wrong:
#: the wrist rolls under the object's weight (j5/j6/j7 carry 12 Nm against 87 at the
#: shoulder, and run8's pads drifted 0.42 rad of jaw yaw while the arm held a FIXED
#: setpoint for three seconds - the drift needs no command). A rule that forbids
#: turning while holding therefore forbids correcting the one error that grows on its
#: own, and run8's first lift was refused for asking to undo 0.096 rad. A bounded
#: step keeps the old protection (one long twist levers a grip out) while leaving the
#: pads aimable.
HELD_YAW_STEP = 0.25
SAG_SETTLE_DZ = 0.04  # readback this far under the setpoint: lift before travelling
PROTECTED_MIN_Z = 0.15  # the wrist stays above this inside a protected footprint

# Finger-joint readings (each finger spans [0, 0.04] m; the gap is their sum).
FINGER_EMPTY = 0.006  # closed on nothing
FINGER_CLEAR = 0.036  # at/above this the pads are clear of the cube

# Tactile windows: how far the cube may sit from the jaw centre and still count
# as "between the pads", and how far it may sag/drift before that is a slip.
JAW_WINDOW = 0.030
GRIP_WINDOW = 0.060
#: How much wider than the measured body the pad gap may be and still be a GRIP.
#: This is the gate that run14 (2026-12-02) needed and did not have. The latch
#: called a 59.2 mm gap on a 50 mm cup "held" - 4.6 mm of air on each side, the pads
#: still a step and a half short of the wall, one step after the close - because
#: ``_pads_on_something`` only asks "is the gap somewhere between shut and open",
#: which is true for the whole of the closing sweep. The model read HELD, lifted,
#: the pads reached the cup WHILE RISING, cammed it over toward +y and spilled 28 of
#: 34 parcels. A real body grip reads 43-49 mm on a 50 mm cup (narrower than the
#: body, never wider), so anything a few millimetres WIDE is the pads travelling or
#: resting on the object's top edge, and it must not arm. The tolerance scales with
#: the object because the RGB-D span carries a couple of millimetres of its own
#: error: 12 % of a 50 mm cup is 6 mm, still half of run14's 9.2 mm of air.
GRIP_SLACK_MM = 4.0
GRIP_SLACK_FRAC = 0.12
#: The softer hint the sensor line has always used: past this the pads are on the
#: object's edges/corners rather than its faces. It only colours the report - the
#: gate above decides whether anything is held.
CONTACT_SLACK_MM = 1.5
#: Arming needs a gap that has STOPPED, not one that happens to be the right size.
#: run15's close read 42.6 mm against a 50 mm cup and armed on it, then the pads went
#: on to 35.6, 13.5 and 6.5 mm over the next two moves while the wrist climbed: the cup
#: had been caught on a CHORD, not across its diameter (pads 13 mm arm-side of its axis,
#: and the chord there is 2*sqrt(25^2-13^2) = 42.3 mm - the reading to 0.3 mm), so the
#: closing pads squeezed it out. Every value on the way in passes through "looks like a
#: body grip", so the single number can never tell a seated grip from one still
#: travelling; the stillness can.
#:
#: Stillness is judged over a WINDOW, not per step. On its way in run15's fingers covered
#: 0.62 mm per step, and a per-step tolerance wide enough to ignore sensor noise would
#: have called each of those steps "still". A seated grip spans under 0.2 mm across four
#: observations; a sliding one spans 1.8 mm or more.
LATCH_STILL_WINDOW = 4
LATCH_STILL_TOL_MM = 0.6
LATCH_STILL_STEPS = 2
SLIP_SAG = 0.012
SLIP_DRIFT = 0.012
#: A slip is MOTION inside the grip, not a displacement from where the object was
#: caught. The offsets are wrist-relative, so a displacement can never be undone by
#: moving the arm - yet run8's sensor latched at 3 cm and then reported SLIPPING for
#: ~600 steps while the finger gap held steady at 46 mm, and the only cure offered was
#: to set the cup down, which toppled it and ended the trial. Displacement still
#: matters for "is it between the pads" (``_cube_in_jaw``); for "is it falling" the
#: question is whether it is still moving, so the reference below re-arms whenever the
#: object comes to rest in the grip. Per-observation stillness, not a rate: a settle
#: under load is sub-0.1 mm per step, while a real slide is millimetres per step.
SLIP_STILL_TOL = 0.0004  # m per observation below which the object is not moving
SLIP_STILL_STEPS = 12  # consecutive still observations before the reference re-arms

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
    #: wrist pitch at latch arming, used to undo rigid-body rotation.
    grip_pitch: float = 0.0
    #: wrist roll at the grasp, i.e. the only "cup is upright" this rig has: the
    #: loaded side grasp reads yaw ~0.1 with the cup vertical, so zero is not
    #: vertical and the release gate has to compare against where it was taken.
    grip_yaw: float | None = None
    #: (lateral, down) the held object last came to rest at, on a still grip.
    slip_ref: tuple[float, float] | None = None
    #: (lateral, down) at the previous observation, for "is it still moving".
    slip_prev: tuple[float, float] | None = None
    #: Consecutive observations the object has not moved in the grip.
    slip_still: int = 0
    #: Pad gap at the previous observation, and the last few gaps - a close that is
    #: still travelling never arms the latch.
    gap_prev: float | None = None
    gap_hist: list[float] = field(default_factory=list)
    gap_still: int = 0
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
        floor_z: float = 0.0,
        object_pose: bool = False,
    ) -> None:
        self.target_cube = target_cube
        self._echo = echo
        # Whether this rig can report the OBJECT'S OWN POSE, as opposed to what is
        # between the pads. Default False, because that is the honest default: a
        # camera-and-encoder cell can measure a gap and a wrist, and nothing else.
        # A simulator can read the body's pose straight out of the physics scene,
        # and doing so makes the latch quietly stronger than any real one - it
        # catches a cup sliding out of the jaws that the finger gap would still
        # describe as a grip. That is a capability of the SIMULATOR, not of the
        # policy, so a task that wants its numbers to transfer turns it off and
        # finds out here whether the fingers were enough.
        self._object_pose = bool(object_pose)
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
        # The surface every height gate is measured from. ``HOVER_MIN_Z``,
        # ``TILT_MIN_Z``, ``PROTECTED_MIN_Z`` and the close/release gates are
        # CLEARANCES ABOVE THE TABLE, not world z: on this rig the table sits at
        # z=0 so the two are identical, but the same code has to run on a bench
        # bolted at any height. A rig-specific world z is invisible from inside one
        # simulation - it looks like a working rule right up to the moment the robot
        # stands somewhere else - so the floor is a parameter and every gate is
        # ``floor + clearance``.
        self._floor_z = float(floor_z)
        # Stored already offset, so the comparisons, the refusal text and the latch
        # all speak world z - what the readback reports - without repeating it.
        self._close_max_z = close_max_z + self._floor_z
        self._close_in_place_max_z = close_in_place_max_z + self._floor_z
        self._release_max_z = release_max_z + self._floor_z
        self._probe: CubeProbe | None = None
        self._state = GraspState()
        self._cube: tuple[float, float, float, float] | None = None
        self._cube_width_mm: float | None = None
        #: Whether the width above is a MEASUREMENT. ``sync`` seeds a coarse guess
        #: (``2000 * root z``, a cube resting on its face) that is meaningless for a
        #: vessel standing on its base - it reads 4.6 mm for this task's cup - so the
        #: gap gate may only ever be trusted with a real span.
        self._width_measured = False
        self._last_said: str | None = None
        self._protected: list[tuple[float, float, float]] = []
        #: Perceived obstacles as axis-aligned horizontal boxes ``(x, y, hx, hy)``
        #: from the depth foreground, refreshed every frame. This is what the
        #: footprint gates below judge against once a rig can supply it - it is the
        #: same information a pose read would give (where the body stands and how
        #: wide it is) obtained from a sensor the cell actually has. A box rather
        #: than a disc on purpose: a single view only sees the near half of a body,
        #: so its centroid sits a few mm off the true axis, while its bounding box
        #: still spans the whole silhouette. A radius built on that centroid would
        #: be short by exactly the part of the body the camera cannot see.
        self._footprints: list[tuple[float, float, float, float]] = []

    # ------------------------------------------------------------------ #
    # Wiring
    # ------------------------------------------------------------------ #
    def bind(self, probe: CubeProbe | None) -> None:
        """Attach the privileged cube read (``None`` degrades to fingers only)."""
        self._probe = probe

    def observe_footprints(self, footprints: Sequence[tuple[float, float, float, float]]) -> None:
        """Hand in the perceived obstacle boxes for this frame.

        Each entry is ``(x, y, half_x, half_y)`` in the base frame: the horizontal
        bounding box of one foreground blob. Callers that can segment their scene
        pass every blob, not just the target - the point of the footprint gates is
        to stop the pads from raking through the body they mean to grip, and a gate
        that has to be told which body that is needs the answer handed to it.

        Passing an empty sequence is a real answer too ("nothing seen") and is kept
        distinct from never having called this at all: the latter falls back to the
        pose read, the former does not invent an obstacle.
        """
        self._footprints = [
            (float(x), float(y), abs(float(hx)), abs(float(hy))) for x, y, hx, hy in footprints
        ]

    def protect_footprint(self, x: float, y: float, radius_m: float) -> None:
        """Keep the wrist out of a fixed obstacle's column (the receiving bowl).

        The obstacle never moves on its own, so unlike the target cube its pose
        is handed in once by the runner instead of being probed per step.
        """
        self._protected.append((float(x), float(y), float(radius_m)))

    def reset(self) -> None:
        """Clear the latch and the calibration for a fresh trial.

        The protected footprints SURVIVE: they are scene geometry, registered once
        by the runner before the episode starts, while this method runs on every
        ``reset``. Clearing them here made the bowl gate dead for the whole of
        run11 - the runner calls ``protect_footprint`` once, ``eval`` then resets,
        and the empty list meant the wrist was free to descend to z=0.115 inside
        the bowl's column (it did, at step 985) even though the task notes promise
        a refusal below z=0.15 there.
        """
        self._state = GraspState()
        self._cube = None
        self._cube_width_mm = None
        self._width_measured = False
        self._footprints = []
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
        # The probe is the object's POSITION, and ``pre_check`` needs it to keep the
        # pads from descending onto the vessel it means to grip. That is a safety
        # rule, not a grip claim, so it keeps reading the pose even when the latch
        # is told not to: see ``object_pose`` for which of the two is allowed to
        # depend on it. The footprint gates PREFER ``observe_footprints`` - boxes
        # from the depth foreground, which a cell can produce and a simulator
        # cannot honestly claim to lack - and fall back to this pose read only while
        # that foreground is empty. On hardware the probe is ``None``, so the
        # fallback is dead by construction rather than by discipline.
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
        # No width fallback from the object's height. The old ``2000 * root_z``
        # guess ("a cube resting on its face is half a width up") reads 4.6 mm for
        # a cup standing on its base - the code said so itself and used it anyway,
        # so the gap gate compared a 47 mm grip against a 4.6 mm "body" and called
        # it 42 mm of air. A wrong number that is present beats no number at all
        # only when it is roughly right; this one is off by a factor of ten, and it
        # arrives exactly when the real measurement has not.
        #
        # Until a measured span lands, ``_width_measured`` stays False and the
        # latch falls back to the fingers alone (see ``gap_is_a_body_grip``) - the
        # same information a cell without a depth camera has, so nothing was lost
        # here that a real rig ever had.
        #
        # The footprint gates get the same honesty treatment. With no pose read and
        # no perceived boxes there is nothing to keep the pads off a body, which is
        # a different statement from "the coast is clear" - so it goes to the human
        # log once rather than being inferred from the absence of a refusal.
        if not self._object_pose and not self._footprints:
            self._say(
                "footprint gate: no depth boxes and no pose read yet - the two gates that "
                "keep the pads off a body are not armed"
            )
        self._update_hold()

    def _finger_abs(self) -> tuple[float, float]:
        """The two finger readings as (smaller, larger) magnitudes."""
        a, b = (abs(float(v)) for v in self._state.fingers)
        return (a, b) if a <= b else (b, a)

    def gap_mm(self) -> float:
        """The pad gap in millimetres (the two finger joints, summed)."""
        low, high = self._finger_abs()
        return 1000.0 * (low + high)

    @property
    def floor_z(self) -> float:
        """World z of the surface every clearance gate is measured from."""
        return self._floor_z

    def set_cube_width_mm(self, width_mm: float) -> None:
        """Override the cube width with a direct measurement (the RGB-D span).

        The reset-height guess (``2000 * z``) assumes the physics root sits at
        the cube's geometric centre; on this rig it sits ~2 mm low, which made
        a face-to-face grip read ~4 mm "too wide" and report edges/corners.
        A measured span wins whenever it is physically plausible.
        """
        if 5.0 <= width_mm <= 100.0:
            self._cube_width_mm = width_mm
            self._width_measured = True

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

    def body_slack_mm(self) -> float:
        """How much wider than the measured body a gap may be and still be a grip."""
        width = self._cube_width_mm
        if width is None:
            return GRIP_SLACK_MM
        return max(GRIP_SLACK_MM, GRIP_SLACK_FRAC * float(width))

    def gap_is_a_body_grip(self) -> bool:
        """True when the pad gap could be this object's body between the pads.

        With no MEASURED span there is nothing to compare against, so the fingers
        are the only judge - which is exactly the old behaviour, and the reason this
        check is an addition rather than a replacement.
        """
        if not self._width_measured or self._cube_width_mm is None:
            return True
        return self.gap_mm() <= self._cube_width_mm + self.body_slack_mm()

    def jaw_air_mm(self) -> float | None:
        """How much wider the gap is than the measured body, or ``None`` if unmeasured."""
        if not self._width_measured or self._cube_width_mm is None:
            return None
        return self.gap_mm() - float(self._cube_width_mm)

    def _cube_in_jaw(self) -> bool:
        """True when the cube is between the pads (privileged tactile read).

        With no object pose available there is nothing to compare against, and the
        answer is ``True``: "no evidence it left" is not "evidence it is gone", and
        a latch that disarms on a missing measurement drops a cup that is still in
        the jaws. The fingers and the image carry the decision instead.
        """
        if not self._object_pose:
            return True
        offsets = self._grip_offsets()
        if offsets is None:
            return True  # no read available: trust the fingers alone
        lateral, down = offsets
        return abs(lateral) <= self._jaw_window and abs(down) <= self._grip_window

    def _grip_offsets(self) -> tuple[float, float] | None:
        """Object-root motion relative to the grip, corrected for wrist rotation.

        The latch stores the complete root-to-wrist vector when it arms. A later
        wrist pitch rotates that vector rigidly; subtracting the expected rotation
        leaves only real sliding. This works for both a hanging top-down cup and a
        side grasp whose root sits laterally as well as below the wrist.
        """
        cube, state = self._cube, self._state
        if cube is None:
            return None
        dx, dy, dz = cube[0] - state.x, cube[1] - state.y, cube[2] - state.z
        if state.grip_dz is not None and state.grip_dxy is not None:
            angle = state.pitch - state.grip_pitch
            cosine, sine = math.cos(angle), math.sin(angle)
            base_x, base_z = state.grip_dxy[0], state.grip_dz
            expected_x = cosine * base_x + sine * base_z
            expected_z = -sine * base_x + cosine * base_z
            dx -= expected_x
            dz -= expected_z
        return math.hypot(dx, dy), -dz

    def release_drift(self) -> float | None:
        """Residual roll from the grasp posture, or ``None`` if no grasp was seen.

        This is the only measurement that answers "would letting go here put the
        BASE down": on this rig the cup is vertical at yaw ~0.1, not at yaw 0, so
        the reference has to be the posture the object was actually taken in.
        """
        state = self._state
        if state.grip_yaw is None:
            return None
        return float(state.yaw) - float(state.grip_yaw)

    def gap_is_seated(self) -> bool:
        """True when the pad gap has held still long enough to be resting on a body.

        The complement of ``gap_is_a_body_grip``: that one asks whether the NUMBER could
        be this object's body, this one asks whether the pads have stopped moving. A
        close that is still travelling reads every width between fully open and shut, so
        run15 armed at 42.6 mm while the fingers were on their way to 6.5 mm.
        """
        return self._state.gap_still >= LATCH_STILL_STEPS

    def _track_gap(self) -> None:
        """Record the pad gap and whether it has stopped moving over the window."""
        state = self._state
        gap = self.gap_mm()
        if state.gap_prev is not None:
            state.gap_hist.append(gap)
            del state.gap_hist[:-LATCH_STILL_WINDOW]
            if (
                len(state.gap_hist) >= LATCH_STILL_WINDOW
                and max(state.gap_hist) - min(state.gap_hist) <= LATCH_STILL_TOL_MM
            ):
                state.gap_still += 1
            else:
                state.gap_still = 0
        state.gap_prev = gap

    def gap_is_moving(self) -> bool:
        """True when the last observation changed the gap by more than the noise floor."""
        history = self._state.gap_hist
        if len(history) < 2:
            return False
        return abs(history[-1] - history[-2]) > LATCH_STILL_TOL_MM

    def _update_hold(self) -> None:
        """Arm/release the latch and track slip while it is armed."""
        state = self._state
        self._track_gap()
        on_object = self._pads_on_something() and self._cube_in_jaw()
        # Arming is a claim that the BODY is between the pads. Two things have to be
        # true, and run14 and run15 each failed one of them:
        #   * the gap must be no wider than the measured body - otherwise the pads are
        #     on their way in, or perched on the top edge (run14: 59.2 mm on a 50 mm
        #     cup, one step after the close, read as HELD and lifted);
        #   * the gap must have STOPPED - otherwise the pads are still travelling and
        #     merely passing through a plausible width (run15: 42.6 -> 35.6 -> 13.5 mm,
        #     a chord grip squeezed out as they went).
        # Checked only on the way IN: once a grip is real, a late or noisy width
        # measurement must never be able to disarm it mid-air - that is how a held cup
        # turns into a "dropped" one and the whole latch chain (release gate, set-down
        # gate) falls over.
        if (
            on_object
            and not state.holding
            and not (self.gap_is_a_body_grip() and self.gap_is_seated())
        ):
            on_object = False
        if on_object:
            if not state.holding:
                state.holding = True
                cube = self._cube
                state.grip_dz = None if cube is None else cube[2] - state.z
                state.grip_dxy = None if cube is None else (cube[0] - state.x, cube[1] - state.y)
                state.grip_pitch = state.pitch
                # Anchor the roll only at the grasp, or at a genuine re-grasp near
                # the close height. The latch also re-arms HIGH UP whenever
                # perception blinks the object out of the pads (run13 did it at
                # z=0.213, mid-pour): re-anchoring there would call a laid-over cup
                # upright and let the tilted release straight back in.
                if state.grip_yaw is None or state.z <= self._close_max_z + 0.02:
                    state.grip_yaw = state.yaw
                state.slip_ref = None
                state.slip_prev = None
                state.slip_still = 0
                self._say(
                    f"latch ARMED at z={state.z:.3f} (finger gap {self.gap_mm():.1f} mm): "
                    "the jaws will not open again above the table"
                )
            self._track_slip()
        elif state.holding:
            state.holding = False
            state.slipping = False
            state.grip_dz = None
            state.grip_dxy = None
            state.grip_pitch = state.pitch
            state.slip_ref = None
            state.slip_prev = None
            state.slip_still = 0
            self._say(
                f"latch RELEASED at z={state.z:.3f}: nothing is between the pads any more "
                "(the cube escaped or was set down)"
            )

    def _track_slip(self) -> None:
        """Flag a held object that is still MOVING inside the grip.

        The reference is the offset the object last settled at, not the offset it had
        when the latch armed. Arming happens while the pads are still closing (run8
        armed at a 59.2 mm gap for a 46 mm cup), and a firm squeeze seats the object a
        few millimetres off that first read; a one-shot reference turns that one-off
        seat - and any single slide that then settles - into a permanent SLIPPING that
        no arm motion can clear, since the offsets are wrist-relative.
        """
        state = self._state
        if not self._object_pose:
            # Slip is defined as "the body moved relative to the grip", which needs
            # a second, independent measurement of the body. Measuring it off the
            # same wrist that is moving is not a check, it is arithmetic on a
            # constant. Without an object pose this governor stays quiet and the
            # policy judges "is it still in there" from the gap and the image.
            state.slipping = False
            return
        offsets = self._grip_offsets()
        if offsets is None:  # pragma: no cover - guarded by the latch condition
            state.slipping = False
            return
        lateral, down = offsets
        previous = state.slip_prev
        if (
            previous is not None
            and max(abs(lateral - previous[0]), abs(down - previous[1])) <= SLIP_STILL_TOL
        ):
            state.slip_still += 1
        else:
            state.slip_still = 0
        if state.slip_ref is None or state.slip_still >= SLIP_STILL_STEPS:
            state.slip_ref = (lateral, down)
            state.slip_still = 0
        state.slip_prev = (lateral, down)
        reference = state.slip_ref if state.slip_ref is not None else (lateral, down)
        state.slipping = bool(
            down - reference[1] > self._slip_sag or abs(lateral - reference[0]) > self._slip_drift
        )
        if state.slipping:
            self._say(
                f"slip: the object moved {1000 * (down - reference[1]):+.1f} mm down / "
                f"{1000 * (lateral - reference[0]):+.1f} mm across in the grip since it "
                f"last settled (gap {self.gap_mm():.1f} mm)"
            )

    # ------------------------------------------------------------------ #
    # Layer 1: refuse a planned move before it costs a step
    # ------------------------------------------------------------------ #
    def has_obstacles(self) -> bool:
        """Whether the footprint gates have anything to judge against.

        Two sources, in this order: the perceived boxes (a depth foreground the
        caller segmented), then the pose read (a simulator). A cell that reports
        neither has no footprint gate - not a permissive one, and ``status_lines``
        says so rather than letting silence read as clearance.
        """
        return bool(self._footprints) or self._cube is not None

    def _footprint_at(self, x: float, y: float) -> tuple[float, float] | None:
        """The centre of the obstacle whose footprint covers ``(x, y)``, or ``None``.

        Perceived boxes are tried first: they say the same thing a pose read does
        (where the body stands, how wide it is) using a sensor the cell has, so the
        gates below run identically in a lab and in a simulator. The pose read is
        the fallback for a rig whose depth foreground is empty - and on a cell that
        is ``None``, which means no gate rather than a gate that always passes.
        """
        for bx, by, hx, hy in self._footprints:
            if (
                abs(float(x) - bx) < hx + FOOTPRINT_PAD_MARGIN
                and abs(float(y) - by) < hy + FOOTPRINT_PAD_MARGIN
            ):
                return bx, by
        cube = self._cube
        if cube is None:
            return None
        radius = (self._cube_width_mm or 0.0) / 2000.0 + FOOTPRINT_PAD_MARGIN
        if math.hypot(float(x) - float(cube[0]), float(y) - float(cube[1])) < radius:
            return float(cube[0]), float(cube[1])
        return None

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

        # A loaded wrist that reads far below its setpoint is not where the path
        # starts: something sagged, and the readback is where the held object
        # actually is. Travelling or tilting from there drags it through whatever
        # sits underneath. A pure z raise stays legal - that is the recovery.
        sag = float(path[0, _Z]) - float(state.z)
        travels = bool(
            np.ptp(path[:, _X]) > 1e-9
            or np.ptp(path[:, _Y]) > 1e-9
            or np.ptp(yaw_path) > 1e-9
            or np.ptp(pitch_path) > 1e-9
        )
        if state.holding and sag > SAG_SETTLE_DZ and travels:
            return (
                f"the wrist reads z={float(state.z):.3f}, {sag:.3f} m below this path's "
                f"setpoint z={float(path[0, _Z]):.3f}: a previous move sagged it, and the "
                "readback is where the held object actually is. Lift straight up (z only, in "
                "the usual staged raises) until the readback catches up, then travel or tilt"
            )

        if abs(yaw_end) > YAW_LIMIT + 1e-6:
            wrapped = _wrap_yaw(yaw_end)
            return (
                f"yaw {yaw_end:+.3f} rad is outside [{-YAW_LIMIT:.2f}, {YAW_LIMIT:.2f}]; "
                f"this is the roll's own stop, not a joint limit. A square is mod-90 "
                f"symmetric - use the equivalent {wrapped:+.3f} rad; a round body has no "
                "yaw preference, so roll the other way instead of pushing past the stop"
            )
        if abs(yaw_end - yaw_start) > YAW_MOVE_TOLERANCE:
            if state.holding:
                turn = abs(yaw_end - yaw_start)
                if turn > HELD_YAW_STEP:
                    return (
                        f"this move turns the jaws {turn:.2f} rad in mid-grip: take at "
                        f"most {HELD_YAW_STEP:.2f} rad per move, with a settle between. A "
                        "bounded turn is how the pads are kept on the axis - the wrist "
                        "rolls under the load on its own - but one long twist levers the "
                        "object out"
                    )
            else:
                rotation_z = _rotation_min_z(yaw_path, z_path)
                if rotation_z < self._floor_z + HOVER_MIN_Z:
                    return (
                        f"yaw may only change at hover height "
                        f"(z >= {self._floor_z + HOVER_MIN_Z:g}) with the "
                        f"jaws open; this path rotates down at z={rotation_z:.3f}, where "
                        "the open pads shove the cube. Align yaw first, then descend with "
                        "yaw frozen"
                    )
                if float(grip_path.min()) <= GRIP_OPEN_FRACTION:
                    return "yaw may only change with the jaws open along the whole path"
        if abs(pitch_end - pitch_start) > TILT_MOVE_TOLERANCE:
            if state.holding and abs(pitch_end - pitch_start) > HELD_TILT_STEP:
                return (
                    f"this move tilts a held object by {abs(pitch_end - pitch_start):.2f} rad: "
                    f"take at most {HELD_TILT_STEP} rad per move, with a settle between. One "
                    "long sweep outruns the loaded wrist - the 2026-11-26 pour swept 2.85 rad "
                    "in a single move and sagged z 0.21 -> 0.06 into the bowl, losing the cup"
                )
            rotation_z = _rotation_min_z(pitch_path, z_path)
            if rotation_z < self._floor_z + TILT_MIN_Z:
                if state.holding:
                    return (
                        f"tilting a held object needs clearance: a tilt of "
                        f"{abs(pitch_end):.2f} rad sweeps its rim down by roughly its "
                        f"height, and this path rotates at z={rotation_z:.3f} < "
                        f"{self._floor_z + TILT_MIN_Z:g}. Lift higher first, then tilt"
                    )
                return (
                    f"pitch may only change above z={self._floor_z + TILT_MIN_Z:g} when "
                    f"the jaws are empty: this "
                    f"path rotates at z={rotation_z:.3f}, where tilted fingers sweep "
                    "through the table (and whatever sits on it). Lift first, or keep pitch "
                    "fixed"
                )
            if not state.holding:
                # Free-space wrist re-orientation: the only way to undo a tilt left
                # over by a dropped object. Banning it outright stranded a run with
                # the wrist pinned at 1.55 rad and nothing but refusals to try.
                pass
            elif float(state.z) < self._floor_z + TILT_MIN_Z:
                # The commanded path is honest; the arm is not. A loaded tilt stage
                # sags the READBACK by up to 15 cm (the live run went z 0.228 ->
                # 0.138 while taking pitch 1.91 -> 1.59), and the next stage from
                # there drove the held cup through the table and out of the jaws.
                # So the gate uses the measured height, not the requested one.
                return (
                    f"pitch may only change from z >= "
                    f"{self._floor_z + TILT_MIN_Z:g}, and the wrist is actually "
                    f"at z={float(state.z):.3f} - a previous tilt stage sagged it there. "
                    f"Lift back to z={self._floor_z + TILT_MIN_Z + 0.05:.3f} (the cell's "
                    "own clearance, not a fixed height), let the readback settle, then "
                    "take the next stage"
                )
        if (
            not state.holding
            and self.has_obstacles()
            and abs(state.pitch) > HORIZONTAL_PITCH
            and abs(pitch_end) > HORIZONTAL_PITCH
        ):
            # Open horizontal pads lowered onto an upright vessel strike its rim
            # and lever it over: the 2026-11-25 pour lost its cup at step 654 to
            # exactly that hand-piloted vertical descent. A sideways wrist grips
            # by travelling in HORIZONTALLY at grip height, so only the descending
            # segments INSIDE the perceived footprint are the offence - dropping
            # beside the vessel and moving in level stays legal. The servo skill's
            # staged approach is legal by the same rule and not merely exempt from
            # it: since the 2026-11-26 run it too lowers beside the body and slides
            # in level (pre_check never vets a contributed chunk, so the skill has
            # to keep itself inside the rule this gate enforces).
            open_along = float(grip_path.min()) > GRIP_OPEN_FRACTION
            if open_along:
                over = [
                    i
                    for i in np.flatnonzero(np.diff(z_path) < -DESCEND_DZ)
                    if self._footprint_at(path[i, _X], path[i, _Y]) is not None
                ]
                if over:
                    i = int(over[0])
                    hit = self._footprint_at(path[i, _X], path[i, _Y])
                    dx = float(path[i, _X]) - hit[0]
                    dy = float(path[i, _Y]) - hit[1]
                    return (
                        f"the jaws are open and the wrist is horizontal "
                        f"(pitch {state.pitch:.2f}), and this path lowers them at "
                        f"x={float(path[i, _X]):.3f}, y={float(path[i, _Y]):.3f}, "
                        f"{math.hypot(dx, dy):.3f} m from the body at x={hit[0]:.3f}, "
                        f"y={hit[1]:.3f} "
                        "- inside its footprint. Open horizontal pads descending onto an "
                        "upright vessel strike its rim and lever it over. Grip it by moving in "
                        "HORIZONTALLY at grip height: call servo_grasp, or drop beside the "
                        "vessel first and travel in at constant z"
                    )
            # The mirror image of that offence, and the one that actually ended the
            # 2026-11-26 run: pads that are already INSIDE the footprint at grip
            # height are straddling the vessel's body. Raising them from there drags
            # the inner faces up the wall and tips it over (video t=34 s, step ~1020:
            # a plain z raise from z=0.081 to 0.25 with yaw 0.73 left the cup on its
            # side, mouth along +y). Leaving the footprint is a horizontal move; only
            # then may the hand rise.
            #
            # It applies to a SHUT hand too, and that is what run14 (2026-12-02) did:
            # one step after the close the gap was still 59.2 mm on a 50 mm cup, the
            # sensor read "HELD" (the latch only asked "not empty"), and a 4 cm raise
            # from z=0.071 dragged the closing pads up the wall - the cup went over,
            # 28 of 34 parcels hit the table and the jaws finished on air. Open or
            # shut, a hand that has not taken the body must not climb through it.
            rise = [
                i
                for i in np.flatnonzero(np.diff(z_path) > DESCEND_DZ)
                if self._footprint_at(path[i, _X], path[i, _Y]) is not None
            ]
            if rise:
                i = int(rise[0])
                hit = self._footprint_at(path[i, _X], path[i, _Y])
                dx = float(path[i, _X]) - hit[0]
                dy = float(path[i, _Y]) - hit[1]
                where = (
                    f"x={float(path[i, _X]):.3f}, y={float(path[i, _Y]):.3f}, "
                    f"{math.hypot(dx, dy):.3f} m from the body at x={hit[0]:.3f}, y={hit[1]:.3f}"
                )
                if not open_along:
                    air = self.jaw_air_mm()
                    gap = self.gap_mm()
                    width = (
                        "object"
                        if self._cube_width_mm is None
                        else f"{self._cube_width_mm:.1f} mm object"
                    )
                    air_note = (
                        f" ({air:.1f} mm of air per side of the body)" if air is not None else ""
                    )
                    return (
                        f"the jaws are shut at a {gap:.1f} mm gap against the {width} and this "
                        f"path RAISES them at {where}, inside the vessel's footprint - but "
                        f"nothing is between the pads yet{air_note}. A close is not a grip: the "
                        "pads need a beat to seat, and lifting before they do draws them up the "
                        "wall and tips the object over (run14 lost its cup exactly this way, one "
                        "step after the close). Hold this pose and re-read the sensor: lift once "
                        "it says HELD. If the gap settles wide, open, come in ~5 mm deeper or "
                        "~2 cm lower, and close again - or open and travel out HORIZONTALLY "
                        "before raising"
                    )
                return (
                    f"the jaws are open and the wrist is horizontal (pitch {state.pitch:.2f}), "
                    f"and this path RAISES them at {where} - inside its footprint. Open pads "
                    "standing beside its body scrape the rim on the way up and tip it over. "
                    "Travel out HORIZONTALLY at constant z until the pads are clear, then raise "
                    "- or close on the body at grip height and lift once it is held"
                )
        for cx, cy, radius in self._protected:
            low = [
                i
                for i in np.flatnonzero(path[:, _Z] < self._floor_z + PROTECTED_MIN_Z)
                if math.hypot(float(path[i, _X]) - cx, float(path[i, _Y]) - cy) < radius
            ]
            if low:
                i = int(low[0])
                return (
                    f"waypoint {i} sits at z={float(path[i, _Z]):.3f} inside the protected bowl "
                    f"footprint (x={cx:.3f}, y={cy:.3f}, r={radius:.3f} m): the wrist, and the "
                    f"object it holds, belongs above "
                    f"z={self._floor_z + PROTECTED_MIN_Z:g} there or beside it. "
                    "Pour from above the bowl and set down next to it - dragging anything "
                    "through its rim shoves it across the table"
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
        drift = self.release_drift()
        if opening and state.holding and drift is not None and abs(drift) > RELEASE_MAX_TILT:
            state.blocked_opens += 1
            return (
                f"the cup is still rolled {drift:+.2f} rad from the posture it was grasped "
                f"in (yaw {state.yaw:+.2f}, grasped at {state.grip_yaw:+.2f}), so opening "
                "here lays it down on its rim and it ends on its side - run13 lost the cup "
                "exactly this way. Roll back toward the grasp yaw in <= "
                f"{HELD_YAW_STEP:.2f} rad steps at this height and open within "
                f"{RELEASE_MAX_TILT:.2f} rad of it. Aim ~0.1 rad UNDER the number you want: "
                "at this pitch every roll lands above its ask"
            )
        if state.slipping and z_end > state.z + 0.005:
            return (
                "the grasp sensor reports the object MOVING in the grip: raising now "
                "finishes the drop. Hold still (sleep ~1 s) - the flag clears by itself "
                "once it settles - then raise in the usual staged steps. If it keeps "
                "sliding, set it back on the table and re-grasp"
            )
        if state.holding and z_end - state.z > MAX_RAISE_PER_MOVE:
            return (
                "staged raise: with the cube held one move may raise at most "
                f"{MAX_RAISE_PER_MOVE * 100:.1f} cm, and z {state.z:.3f} -> {z_end:.3f} is "
                f"{(z_end - state.z) * 100:.1f} cm. Raise to z <= "
                f"{state.z + MAX_RAISE_PER_MOVE:.3f}, read the grasp sensor, then continue"
            )
        # The one dead end that ate a whole pour window: a pitch the arm cannot give.
        # ``pitch_start`` is the endpoint of the LAST command (the tool interpolates
        # from its remembered setpoint), so the gap to the readback is exactly how
        # much of that command the wrist refused. As long as this path pushes the
        # same way, no amount of re-commanding will move it - so say what will.
        lag = float(state.pitch) - pitch_start  # how much of the last pitch never arrived
        step = pitch_end - pitch_start
        # ``lag < 0`` means the readback sits BELOW the pitch it was given, so the
        # direction that came up short is the positive one; pushing the same way is
        # therefore a step with the OPPOSITE sign to the lag.
        pushing = abs(step) > TILT_MOVE_TOLERANCE and step * lag < 0.0
        if state.holding and pushing and abs(lag) > PITCH_WALL_LAG:
            return (
                f"the wrist is {abs(lag):.2f} rad short of the pitch it was last given "
                f"(asked {pitch_start:+.3f}, reads {float(state.pitch):+.3f}) and this move "
                "pushes pitch further the same way. In a loaded side grasp this arm's pitch "
                "axis runs out of joint travel here - j5 sits on its limit - so pressing it "
                "again only burns steps (the 2026-12-01 run spent 600 of 1018 there and left "
                "9 of 13 parcels in the cup). KEEP THIS PITCH and pour with the ROLL: sweep "
                "yaw positively to 1.2-1.5 rad in <=0.25 rad steps, which lays the cup over "
                "60-68 deg with the mouth toward +y. If it is only a sag rather than the "
                "wall, raise ~4 cm first and re-read"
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
        drift = self.release_drift()
        tilted = drift is not None and abs(drift) > RELEASE_MAX_TILT
        if state.z <= self._release_max_z and not tilted:
            # A deliberate release with the cube back down: allowed, latch off.
            state.holding = False
            state.slipping = False
            self._say(f"latch released on purpose at z={state.z:.3f} (cube down on the table)")
            return action, []
        blocked = data.copy()
        blocked[_grip_col(data.size)] = 0.0
        state.blocked_opens += 1
        if tilted:
            note = (
                f"GRIPPER LATCH: OPEN refused - the cup is still rolled {drift:+.2f} rad from "
                "its grasp posture, so it would land on its rim. Roll back toward the grasp "
                f"yaw (within {RELEASE_MAX_TILT:.2f} rad) at z={state.z:.3f}, then open"
            )
        else:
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
            air = self.jaw_air_mm()
            slack = self.body_slack_mm()
            if air is not None and air > slack:
                # The one state run14 needed to see. It is not "nothing held" and it
                # is emphatically not "held": the pads are on their way in (or perched
                # on the rim), and lifting from here drags them up the wall.
                return [
                    f"grasp sensor: SEATING - gap {gap:.1f} mm against a "
                    f"{self._cube_width_mm:.1f} mm body is {air:.1f} mm of air, so the pads are "
                    "still closing or sitting on its top edge; NOTHING is grasped yet. Hold "
                    "this pose and re-read (the close needs a beat to seat): a body grip reads "
                    f"{self._cube_width_mm - 7:.0f}-{self._cube_width_mm:.0f} mm. Do NOT lift - "
                    "raising now drags the pads up the wall and tips the object over. If the "
                    "gap settles this wide, open, come in 5 mm deeper or 2 cm lower, close again"
                ]
            if self.gap_is_moving():
                # The state between "close sent" and "close seated", and the one that cost
                # run15 the cup: 42.6 mm looked like a 50 mm body between the pads, but the
                # pads were still travelling and the number was a chord. Nothing is
                # between them that can be lifted yet.
                return [
                    f"grasp sensor: CLOSING - the gap is still travelling "
                    f"({state.gap_prev:.1f} -> {gap:.1f} mm in one read), so the pads have "
                    "not stopped on the body. NOTHING is grasped yet: hold this pose and "
                    "re-read for a few steps, and do NOT lift - a raise from here drags "
                    "the pads up the wall and squeezes the object out sideways. If the gap "
                    "settles NARROWER than the body, the pads were never across its "
                    "diameter (they closed on a chord): open, back off arm-side, and come "
                    "in again aimed at its centre, not at where the hand happened to stop"
                ]
            return [f"grasp sensor: NOTHING HELD (finger gap {gap:.1f} mm)"]
        contact = ""
        if self._cube_width_mm is not None:
            excess = gap - self._cube_width_mm
            if excess > CONTACT_SLACK_MM:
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
                f"grasp sensor: SLIPPING (finger gap {gap:.1f} mm{contact}) - the object "
                "is moving in the grip: stop raising and hold still, it clears when it "
                "settles; if it keeps sliding, set it down and re-grasp"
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
        floor_z: float | None = None,
        object_pose: bool = True,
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
            # This class IS the simulator adapter, so it can see the scene and says
            # so - explicitly, per task. ``object_pose=False`` is how a task opts
            # out of the privileged read and asks its policy to work from the gap
            # and the camera alone. The pour does exactly that: the numbers it
            # produces have to survive a cell that cannot read the cup's pose.
            object_pose=object_pose,
            # The cell's table height is already a value the embodiment carries (it
            # is what the foreground segmentation is cut against), so the gates read
            # it instead of a constant. Sim's table is at 0 and the behaviour is
            # bit-identical; a real cell only has to report where its bench is.
            floor_z=self._servo_table_z if floor_z is None else floor_z,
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
        self._sync_footprints()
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
        self._sync_footprints()
        self.governor.sync(result.observation)
        self._sync_measured_width()
        return replace(
            result,
            observation=self._annotate(result.observation, notes),
            info={**dict(result.info), **self.governor.telemetry},
        )

    def _sync_footprints(self) -> None:
        """Hand this frame's perceived obstacles to the footprint gates.

        A no-op here: this embodiment reasons about one target it is told about, and
        the pose read already covers the gates for it. A subclass whose depth stream
        enumerates the scene overrides this to call ``governor.observe_footprints``
        with every blob - then the gates stop depending on a pose read the hardware
        does not have, and the same code runs in both places.
        """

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
