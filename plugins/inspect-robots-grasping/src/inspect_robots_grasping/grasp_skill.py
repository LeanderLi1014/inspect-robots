"""LLM-callable visual-servo grasp alignment shared by all backends."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from inspect_robots.tools import CONTROL, Tool, ToolResult, ToolRun
from inspect_robots.types import Action, ActionChunk
from inspect_robots_grasping.object_perception import ObjectEstimate, ObjectPerception
from inspect_robots_grasping.visual_servo import CartesianServo, ServoConfig, wrap_angle

Pose = npt.NDArray[np.float64]

# How far to the side a horizontal wrist turns before it moves in, toward -y. Measured
# on a Franka: that side converges to the commanded pitch and holds the cup, while
# turning in the grasp column itself stalls near one radian. The side is fixed rather
# than picked from where the arm happens to be -- a 0.4 mm centroid noise flipped a
# 30 cm detour to +y, where the arm stalls with 0.31 rad of yaw wound up instead.
_SIDE_TURN_CLEAR_Y = 0.30
#: A stalled attempt can leave the open pads down at grip height, straddling the
#: object's body. Rising from there scrapes the rim and tips it over (the
#: 2026-11-26 pour lost its cup to exactly that lift after a servo stall), so a
#: retry that starts this far below hover leaves along the approach axis first -
#: at CONSTANT z - and only then climbs.
_SIDE_LOW_EXIT_DZ = 0.05
#: How far arm-side (-x) that exit travels: past the object's half width plus the
#: open pads, so the fingers are clear of the body before the hand rises.
_SIDE_EXIT_X = 0.12
#: How far arm-side of the aim the last stage drops to grip height. Open horizontal
#: pads must not descend inside the vessel's footprint - the governor refuses a
#: hand-planned move for exactly that, and a servo that did it anyway is how the
#: 2026-11-26 run lost its cup (the burst dropped 17 cm down the column, stalled
#: 6.5 cm short with the pads at y=+0.07, and the hand then had to slide in blind).
#: So the burst lowers BESIDE the body and travels in level along the approach axis.
_SIDE_APPROACH_BACKOFF = 0.07
#: The height a side grasp hovers at. FIXED, not ``max(..., current_z)``: run7
#: (2026-11-27) had the model raise the arm to finish a stalled turn, so the same
#: call hovered at 0.442 instead of 0.25 and descended 36.5 cm instead of 17 - and
#: the last 20 cm is where j6 ran out of its 3.753 stop, the wrist lost 0.51 rad of
#: tilt, and the open pads swept the cup. Inheriting the posture also makes the
#: motion unreproducible, which is why a probe that reproduces 6 of 6 grasps off one
#: fixed start says nothing about the loop. The climb still goes UP from wherever the
#: arm is (raising is always clear); what changed is that the descent to this height
#: now happens thirty centimetres to the side, in the empty column, before the hand
#: ever comes over the object.
#: How far ABOVE THE GRASP HEIGHT the turn is staged - a rise, not a world height.
#: On this task's cup (grip 0.077 m) it lands on the old 0.25 m to the millimetre, so
#: nothing about the simulated grasp changes; on a taller vessel, or a bench bolted at
#: another height, the same rule clears the rim because it is derived from the grip
#: point the perception handed us. A fixed 0.25 would stage the turn BELOW the rim of
#: any taller cup - exactly the sweep that knocked run7's cups over.
_SIDE_HOVER_RISE = 0.173
#: Where the wrist gets unwound before the turn: in toward the base, a hand's length
#: above the hover height. Not a grasp geometry - a property of where this arm can hold
#: a level hand without spending its wrist range. At the clear column the same levelling
#: leaves j6 at its stop; here it lands with j5 as the tight joint and 0.96 rad to spare
#: (probe v12, 2026-11-27, run7's two failed entry postures, both then lifted the cup).
#: The one thing this must NOT be is "wherever the arm already is" - that is exactly the
#: inherited posture the unwind exists to undo.
_SIDE_UNWIND_X = 0.25
_SIDE_UNWIND_DZ = 0.10
#: Ignore a height difference this small when deciding whether the climb needs a
#: separate drop back down to the hover height.
_SIDE_DROP_EPS = 0.005
#: A commanded pitch this far from level is a side grasp and gets the staged burst
#: above. This is a REGIME split, not a "close enough to -pi/2" tolerance: a 0.25 rad
#: tolerance around -pi/2 quietly sent -1.25 (0.32 off) down the straight-line burst,
#: which is the one path the side burst exists to avoid. run6 (2026-11-27) asked for
#: -1.25, got 148 straight diagonal steps, stalled the wrist 0.43 rad short at
#: z=0.093 and walked x 9 cm PAST the cup, so the episode ended at its 500-step cap
#: with the jaws never closed. Anything more than 45 deg off vertical is mostly
#: horizontal, so it folds the wrist the same way and needs the same staging.
_SIDE_BURST_PITCH_MIN = np.pi / 4
#: The tilt a side grasp uses. The SKILL owns this value, not the model: it is a
#: property of where this arm can hold a nearly horizontal wrist at grip height, and
#: sweeping it is how it was found (see ``SIDE_GRIP_PITCH``'s history in
#: ``scripts/pour_scene.py``). Handing an angle to a model is what run7 (2026-11-27)
#: did - the model asserted -1.25, the arm could not hold it from that posture, and
#: it spent five hundred steps chasing a number it had no way to evaluate. A model
#: says "grip it from the side"; the numbers stay here, where the robot's own
#: kinematics live.
SIDE_GRIP_PITCH = -1.25
#: How far up the object a side grasp takes it, as a fraction of its height: high
#: enough that the open pads clear the table, low enough that the upper pad stays off
#: the rim. Derived per object from the RGB-D extent, so no height is ever dictated.
_SIDE_GRIP_HEIGHT_FRAC = 2.0 / 3.0
#: Half a pad's thickness: the grip point keeps this much body below the rim and above
#: the base, which is what stops the pads from levering the rim over.
_PAD_HALF_Z = 0.010
#: The side grasp runs in phases, each one tool call and one chunk, chained by
#: ``ToolResult.auto_continue``: a tool sees exactly one observation, at call time,
#: so it cannot measure the pose its own chunk produced. Each boundary sits where
#: the pads are still clear of the object, so a measured miss can be refused for
#: free: hover is 25 cm up, ``lower`` ends half way down, ``descend`` ends 7 cm
#: arm-side at grip height, ``insert`` ends in the grasp column, and ``close`` is one
#: step. On a real arm this is the only honest structure - the residual a model reads
#: a turn later is stale.
#:
#: The descent is split in two because the wrist loses its tilt *progressively* on the
#: way down - it is not a step change that a single end-of-descent check can localise.
#: run7 (2026-11-27) measured 0.51 rad gone by grip height with the hover gate clean,
#: and the probe reproduces 0.675 from a posture whose j6 starts 0.14 rad off its
#: stop. Half way down the pads are still five centimetres above the rim and a
#: backoff arm-side, so the same miss is readable while it is still harmless.
SIDE_PHASE_HOVER = "hover"
SIDE_PHASE_LOWER = "lower"
SIDE_PHASE_DESCEND = "descend"
SIDE_PHASE_INSERT = "insert"
SIDE_PHASE_CLOSE = "close"
#: Which stage ends each phase. The stage table is the single source; these are
#: only how the split points are named.
_SIDE_PHASE_CUTS = (
    ("over", SIDE_PHASE_HOVER),
    ("mid", SIDE_PHASE_LOWER),
    ("lower", SIDE_PHASE_DESCEND),
)
#: The stage that the last phase runs, and the label used to slice up to it.
_SIDE_INSERT_STAGE = "insert"
#: Held waypoints closing each phase. The wrist lags its last setpoint by one or
#: two control ticks, and the next phase measures exactly that pose: without the
#: hold it would measure the arm still arriving, and part of the "drift" would be
#: the servo's own lag rather than the miss the next gate is meant to catch. The
#: first plan-B probe round measured a 30 cm lateral stage without this hold and
#: read -11 mm of in-flight lag as a posture bias, i.e. corrected the wrong way.
_SIDE_HOVER_HOLD_STEPS = 4
_SIDE_GRIP_HOLD_STEPS = 2
#: How long the jaws are held shut after the close, before anything is measured.
#: The close used to be ONE step, and the note that came with it said "the jaws are
#: closing now on this step. Lifting is your next move" - so the very next
#: observation, and the very next lift, happened while the pads were still on their
#: way in. run14 (2026-12-02) read the gap 0.05 s after the close at 59.2 mm on a
#: 50 mm cup: fingers 0.0296 of 0.040, i.e. 4.6 mm of air on each side, the pads
#: still a step and a half short of the wall. The model saw "HELD", lifted at once,
#: the pads arrived at the cup WHILE RISING, cammed it over toward +y and spilled 28
#: of 34 parcels; the jaws then finished on air (0.2 mm) and the trial was over. The
#: fingers travel their 40 mm at the joint's 0.2 m/s limit, so contact is ~2 steps
#: away and the squeeze settles a few steps after that; the probe has always closed
#: and held 40 steps before lifting, which is why a probe grasp lifts and this one
#: did not. 12 steps (0.6 s) is that settle with a margin and 1 % of the budget.
_SIDE_CLOSE_SETTLE_STEPS = 12
#: Refuse the next phase when the wrist missed the setpoint it was given by more
#: than these. A flipped IK branch shows up here first: the sample that tipped a cup
#: over at x 0.545 had already missed hover by +48 mm in x and 0.12 rad in pitch,
#: thirty centimetres above the table where refusing costs nothing (scripts/
#: probe_reach.py, 2026-11-27). The second plan-B round added the check at grip
#: height too: a start pose with yaw +0.42 ran the 30 cm ``lower`` with the wrist
#: 0.10 rad short of -1.25 while hover had been clean, and the open pads swept the
#: cup over on the way in. That miss is visible 7 cm before the pads reach the cup.
_SIDE_HOVER_X_TOL = 0.015
_SIDE_PITCH_TOL = 0.06
#: A larger y offset than this is not posture bias; it means the aim itself is
#: wrong (a moved object, a mis-bound blob). Refuse rather than swing the hand that
#: far sideways.
_SIDE_MAX_Y_CORRECTION = 0.030
#: Close only when the pads sit this close to the aim in x and y. This is the jaw's
#: own capacity, not the arm's accuracy: the pads have 15 mm of clearance per side
#: against a cup this size, and the fingers are the real judge of where they
#: stopped. Measured (probe, 2026-11-27) at a 10.5 mm y offset the pad pair still
#: closed symmetrically - (0.0255, 0.0270) - and lifted the cup 45 mm, so a
#: centimetre of residual is absorbed by the jaws. Demanding 3 mm refused five of
#: six grasps that the fingers went on to complete.
_SIDE_GRIP_TOL = 0.012
#: How far the pads may sit from the object's AXIS along the approach axis and still
#: close. Much tighter than ``_SIDE_GRIP_TOL``, because the two axes are not alike:
#: the fingers close symmetrically along y and therefore CENTRE the object (a 10.5 mm
#: y offset still closed (0.0255, 0.0270) and lifted), but nothing centres it along x.
#: An x shortfall means the pad pair closes on a CHORD of the body: run15 stopped
#: 7.8 mm arm-side of the cup's axis and the 50 mm cup read 42.6 mm between the pads -
#: 2*sqrt(25^2-13^2) = 42.3 mm, the chord - then the closing pads squeezed the cup out
#: (42.6 -> 6.5 mm) instead of holding it. 4 mm on a 25 mm radius is a 3 % cosine error.
_SIDE_INSERT_X_TOL = 0.004
#: Re-aims along x per grasp. The insert is measured, so one push that carries the whole
#: miss should land; run16 needed two because this arm also lands SHORT of an x setpoint
#: at grip height (7.8 mm short of the axis, then 6.0 mm short of a setpoint 8 mm further
#: in), the same standing bias the y axis has. A third failure is the aim or the object.
_SIDE_INSERT_RETRIES = 2


def side_grasp_height(est: ObjectEstimate) -> float:
    """Where on the object's body a side grasp takes it, from the RGB-D extent alone.

    Two thirds up the body, kept a pad's half thickness clear of both ends. Nothing
    outside the object's own measurements goes in, so the same rule reads a taller
    vessel as a taller grasp without anyone quoting a height.
    """
    wanted = _SIDE_GRIP_HEIGHT_FRAC * float(est.height_m)
    return float(np.clip(wanted, float(est.bottom_z) + _PAD_HALF_Z, float(est.top_z) - _PAD_HALF_Z))


def grasp_target(
    est: ObjectEstimate,
    grasp_height: float | None = None,
    *,
    default_yaw: float = 0.0,
    offset: tuple[float, float] = (0.0, 0.0),
    yaw_override: float | None = None,
    pitch_override: float | None = None,
) -> Pose:
    """Build a four- or five-dimensional target from perceived object metrics."""
    z = est.z if grasp_height is None else float(grasp_height)
    if yaw_override is not None:
        yaw = float(yaw_override)
    else:
        yaw = default_yaw if est.roundish else est.yaw
    pose = [est.x + offset[0], est.y + offset[1], z, yaw]
    if pitch_override is not None:
        pose.append(float(pitch_override))
    return np.array(pose, dtype=np.float64)


def servo_burst(
    current_eef: Pose,
    target_pose: Pose,
    config: ServoConfig | None = None,
) -> list[Pose]:
    """Generate ideal-tracking absolute waypoints, including a hold when aligned."""
    cfg = config or ServoConfig()
    servo = CartesianServo(cfg)
    cur = np.asarray(current_eef, dtype=np.float64).copy()
    waypoints: list[Pose] = []
    for _ in range(cfg.max_steps):
        if servo.converged(cur, target_pose):
            break
        cur = servo.step(cur, target_pose)
        waypoints.append(cur.copy())
    if not waypoints:
        waypoints.append(np.asarray(current_eef, dtype=np.float64).copy())
    return waypoints


def side_burst_stages(current_eef: Pose, target_pose: Pose) -> list[tuple[str, Pose]]:
    """Named setpoints of the side grasp, in order, without the waypoints between.

    Exported because the probe and the tests replay this path stage by stage to
    attribute a stall or a knocked-over cup to one move, and because the phases in
    ``side_phase_stages`` are slices of this one table. It used to be copied into
    ``scripts/probe_reach.py`` and silently drifted out of step (a whole probe round
    measured a descent lead the skill no longer sent), so nothing keeps its own copy.

    ``lower`` and ``insert`` both command the aim's own y. They used to carry a
    constant -10 mm, then a correction measured at hover; both are gone. The offset
    the arm settles at this reach (+7 mm at cup x=0.44, +10..+12 mm at x=0.545) is a
    projection onto its reachable set: it grows as the arm extends, so it is nearly
    zero thirty centimetres up and full size at grip height, and no hover measurement
    can predict it (probe, 2026-11-27: hover -4..+9.5 mm, grip height +6..+19 mm).
    It is also not worth predicting - the jaws centre the cup from a centimetre off.
    """
    current = np.asarray(current_eef, dtype=np.float64)
    target = np.asarray(target_pose, dtype=np.float64)
    # Up from wherever the arm is (climbing is always clear), then down to the fixed
    # hover height - and that descent happens out in the lateral column, never over
    # the object. See ``_SIDE_HOVER_RISE``.
    hover_z = float(target[2]) + _SIDE_HOVER_RISE
    climb_z = max(hover_z, float(current[2]))
    clear_y = float(target[1]) - _SIDE_TURN_CLEAR_Y
    backoff_x = float(target[0]) - _SIDE_APPROACH_BACKOFF
    # Half way between hover and grip height: the checkpoint on the descent. It is
    # derived, not a second height constant, so it follows both ends.
    mid_z = float(target[2]) + 0.5 * (hover_z - float(target[2]))
    stages: list[tuple[str, Pose]] = []
    if float(current[2]) < hover_z - _SIDE_LOW_EXIT_DZ:
        stages.append(
            (
                "exit",
                np.array(
                    [
                        float(target[0]) - _SIDE_EXIT_X,
                        float(current[1]),
                        float(current[2]),
                        float(current[3]),
                        float(current[4]),
                    ]
                ),
            )
        )
    # The wrist is UNWOUND first, close in to the body - and the turn must not start
    # from the tilt the caller left, because that tilt is an inherited posture exactly
    # like an inherited height (see ``_SIDE_HOVER_RISE``): it picks which IK branch the
    # approach runs on, and only one of those branches can hold a horizontal wrist at
    # grip height. run7 lost two grasps to this and neither refused - the wrist was
    # inherited at -1.23, the turn from there ran j6 into its 3.753 stop on the way
    # over, and the pads arrived flat, spread over the cup's mouth.
    #
    # Where the unwinding happens is the whole point. Levelling out in the clear column
    # recovers the ATTITUDE (1.06 of 1.23 rad) and frees no joint: j6 sat 0.565 clear
    # after the turn and the lateral move spent it, refused at hover (probe v11). The
    # winding lives in the joint configuration, and near the body the same attitude
    # costs far less of it (j6 1.79 from the ready pose against 3.61 inherited). Moving
    # in and levelling there turned both of run7's failed entries into grasps that
    # lifted the cup - the tightest joint became j5 with 0.96 rad to spare (probe v12).
    # Turning in the grasp column instead, with no detour at all, ends with j6 at its
    # stop, x 9 cm past the aim and the cup pushed over (same round).
    #
    # So the order is: near the body, level (the arm has room here); out to the clear
    # column, still level; turn there; then come down. A wrist already within the stall
    # tolerance needs no unwind - it would be a move that changes nothing.
    if abs(wrap_angle(float(current[4]))) > _SIDE_PITCH_TOL:
        stages.append(
            (
                "unwind",
                np.array(
                    [
                        _SIDE_UNWIND_X,
                        0.0,
                        hover_z + _SIDE_UNWIND_DZ,
                        target[3],
                        0.0,
                    ]
                ),
            )
        )
    stages.append(("aside", np.array([backoff_x, clear_y, climb_z, target[3], 0.0])))
    stages.append(("rotate", np.array([backoff_x, clear_y, climb_z, target[3], target[4]])))
    if climb_z > hover_z + _SIDE_DROP_EPS:
        stages.append(("drop", np.array([backoff_x, clear_y, hover_z, target[3], target[4]])))
    stages.extend(
        [
            ("over", np.array([backoff_x, target[1], hover_z, target[3], target[4]])),
            ("mid", np.array([backoff_x, target[1], mid_z, target[3], target[4]])),
            ("lower", np.array([backoff_x, target[1], target[2], target[3], target[4]])),
            ("insert", np.array([target[0], target[1], target[2], target[3], target[4]])),
        ]
    )
    return stages


def side_phase_stages(phase: str, current_eef: Pose, target_pose: Pose) -> list[tuple[str, Pose]]:
    """The stages of one phase of the side grasp, sliced out of the one table.

    The phases end at ``over``, ``lower`` and ``insert``, so every boundary is a
    place the pads have not reached the object yet and a refusal costs nothing.
    """
    stages = side_burst_stages(current_eef, target_pose)
    cuts = [label for label, _phase in _SIDE_PHASE_CUTS]
    if phase == SIDE_PHASE_INSERT:
        end = next(i for i, (label, _pose) in enumerate(stages) if label == _SIDE_INSERT_STAGE)
        start = max(i for i, (label, _pose) in enumerate(stages) if label == cuts[-1])
        return stages[start + 1 : end + 1]
    for index, (label, name) in enumerate(_SIDE_PHASE_CUTS):
        if name != phase:
            continue
        end = max(i for i, (got, _pose) in enumerate(stages) if got == label)
        begin = 0
        if index:
            previous = cuts[index - 1]
            begin = max(i for i, (got, _pose) in enumerate(stages) if got == previous) + 1
        return stages[begin : end + 1]
    raise ValueError(
        f"unknown side-grasp phase {phase!r}; expected one of "
        + ", ".join(repr(name) for _label, name in _SIDE_PHASE_CUTS)
        + f", {SIDE_PHASE_INSERT!r}"
    )


@dataclass(frozen=True)
class SideCheck:
    """How far the measured wrist sits from the setpoint a phase commanded."""

    ok: bool
    #: Why it is not ok, phrased for the model that reads the refusal. Empty if ok.
    why: str
    dx: float
    dy: float
    dpitch: float


def side_check(reference: Pose, eef: Pose, *, x_tol: float, y_tol: float) -> SideCheck:
    """Compare the measured wrist with a commanded setpoint, exempting z.

    z is exempt on purpose: the hover setpoint is not where the object is, and at
    grip height the pads themselves report where they stopped. Pitch is checked
    first because a flipped IK branch moves it most and matters most - an
    under-rotated open hand is what sweeps a cup over.
    """
    ref = np.asarray(reference, dtype=np.float64)
    now = np.asarray(eef, dtype=np.float64)
    dx = float(now[0] - ref[0])
    dy = float(now[1] - ref[1])
    dpitch = wrap_angle(float(now[4] - ref[4]))
    if abs(dpitch) > _SIDE_PITCH_TOL:
        return SideCheck(
            False,
            f"the wrist pitch is {dpitch:+.3f} rad off the commanded {ref[4]:+.3f} "
            f"(limit {_SIDE_PITCH_TOL:g}); the turn stalled - do not go further",
            dx,
            dy,
            dpitch,
        )
    if abs(dx) > x_tol:
        return SideCheck(
            False,
            f"x is {dx * 1000:+.0f} mm off the commanded {ref[0]:.3f} "
            f"(limit {x_tol * 1000:.0f} mm); the arm did not track its setpoint",
            dx,
            dy,
            dpitch,
        )
    if abs(dy) > y_tol:
        return SideCheck(
            False,
            f"y is {dy * 1000:+.0f} mm off the commanded {ref[1]:+.3f} "
            f"(limit {y_tol * 1000:.0f} mm)",
            dx,
            dy,
            dpitch,
        )
    return SideCheck(True, "", dx, dy, dpitch)


def side_insert_aim(aim: Pose, measured_dy: float) -> Pose:
    """The insert's setpoint, aimed off the y miss measured at grip height.

    This arm cannot put its wrist on the aim's y at a body grasp this far out: it lands a
    constant 10-14 mm to one side while holding x and z to under a millimetre (probe
    2026-11-27, cup at 0.545: dx -0.4 mm, dz -1.0 mm, dy +13 mm). Commanding the aim's y
    again reproduces the miss and the insert pushes the object over by 0.28 rad; aiming
    the same distance the other way put the pads on y=+0.000, left the insert touching
    nothing and held the lift 49 mm (same round, aim -12 mm against a +12 mm bias).

    The miss cannot be predicted from hover - it is nearly zero thirty centimetres up and
    full size at grip height - so it is not predicted, it is measured one phase earlier.
    Bounded by ``_SIDE_MAX_Y_CORRECTION``: past that the aim itself is suspect and the
    caller refuses instead (see ``side_check``).

    Exported because the probe replays this same rule (it must not keep its own copy of
    the path and drift, which is how it once measured a descent the skill no longer sent).

    What it assumes: the miss is the arm, not the aim. A stale blob centred 15 mm off
    would be corrected as if it were bias, and 15 mm is inside the band that looks like
    bias. A miss that large from a bad aim is bounded from above (30 mm is refused at
    hover, before any descent) but not told apart here - the honest fix for that is a
    fresher read of the object, not another constant.
    """
    shift = float(np.clip(-measured_dy, -_SIDE_MAX_Y_CORRECTION, _SIDE_MAX_Y_CORRECTION))
    aimed = np.asarray(aim, dtype=np.float64)
    if not shift:
        return aimed
    aimed = aimed.copy()
    aimed[1] = float(aimed[1]) + shift
    return aimed


def _walk_stages(
    current_eef: Pose, stages: list[tuple[str, Pose]], config: ServoConfig | None = None
) -> list[Pose]:
    """Waypoints from ``current_eef`` through every setpoint, feeding each the last."""
    current = np.asarray(current_eef, dtype=np.float64).copy()
    waypoints: list[Pose] = []
    for _label, stage in stages:
        burst = servo_burst(current, stage, config)
        waypoints.extend(burst)
        current = burst[-1]
    return waypoints


def _side_servo_burst(current_eef: Pose, target_pose: Pose, config: ServoConfig) -> list[Pose]:
    """Hover aside, rotate the open hand, then bring it beside the object and slide in.

    This is the WHOLE path as one chunk, for callers that cannot chain phases (a
    direct ``servo_burst`` replay in the probe or a test). The skill itself runs it
    as two chunks with a measurement between them - see ``SIDE_PHASE_HOVER`` - so
    that an under-rotated or mistracked wrist is caught thirty centimetres up
    instead of at the rim.

    Why the detour: the fold to a horizontal wrist does not fit in the column the
    hand has to grasp in. Turning there stalls the arm's inverse kinematics around
    one radian and walks the reach out to the workspace boundary; turning thirty
    centimetres to the side converges, so the lateral move brackets the rotation
    instead of following it. The stages are not padded with holds: once the turn is
    out of the column the arm is already sitting on each setpoint when the next one
    starts, and 24 extra waypoints per stage left the achieved pose unchanged while
    growing the chunk by 30%.

    A path that starts LOW (a previous attempt stalled in the grasp column) gets one
    extra stage first: slide arm-side at constant z, clear of the body, before
    climbing. Lifting out of the column with the pads still straddling the object
    drags its rim up and tips it over.

    The last stage is a LEVEL slide in along the approach axis, not a drop down the
    column. Open horizontal pads descending inside the vessel's footprint strike its
    rim and lever it over - the governor refuses a hand-planned move for precisely
    that, so the skill must not do it either. Dropping ``_SIDE_APPROACH_BACKOFF``
    arm-side of the aim keeps the pads outside the body for the whole descent, and
    only the short final slide is close enough to touch it.

    Measured with ``scripts/probe_reach.py``: at the old cup (x 0.44) this backoff
    left an upright cup alone in 8 of 8 samples (worst tilt 0.06 rad, from the final
    slide). At x 0.54 the longer reach costs a +10 mm y offset; 2 of 6 samples were
    pushed 0.24-0.27 rad while the burst merely HELD at the aim, which is what the
    descent's measured correction now cancels. The one sample that tipped a cup
    outright (a branch flip, 1.59 rad inside a single stage) had already missed the
    hover point by +4.8 cm in x before the descent started - the descent goes where
    the arm actually is, not where the waypoint says, so the 7 cm of x clearance here
    is only worth anything while the wrist still tracks, and that is what the hover
    gate checks.
    """
    return _walk_stages(current_eef, side_burst_stages(current_eef, target_pose), config)


class ServoGraspSkill:
    """Compose object perception and Cartesian servo into one alignment skill."""

    def __init__(self, perception: ObjectPerception, config: ServoConfig | None = None) -> None:
        """Store the perception front-end and servo tuning."""
        self.perception = perception
        self.config = config or ServoConfig()
        # A side grasp spans four tool calls, so the skill carries the aim between
        # them. Both are None outside a side grasp.
        self._side_aim: Pose | None = None
        #: The setpoint the previous phase was asked to reach - what the next phase
        #: measures the wrist against. Moved forward phase by phase, because the
        #: miss that matters is the one measured at the height it happens at.
        self._side_reference: Pose | None = None
        #: What the measured y miss at grip height was, carried into the insert. The arm
        #: cannot put its wrist on the aim's y at this reach and tilt - it arrives a
        #: constant 10-14 mm to one side, growing as it descends, and a measurement at
        #: hover does not predict a millimetre of it (probe, 2026-11-27). Asking for the
        #: aim's y again just reproduces the miss; asking for the aim's y minus the miss
        #: lands on the object (same round: aim -12 mm with a +12 mm bias put the pads at
        #: y=+0.000, the insert never touched the cup, and the lift held).
        self._side_y_shift: float = 0.0
        #: How many times the insert has been re-aimed along x since this grasp began.
        self._side_insert_retries: int = 0

    def align_burst(
        self,
        metric_depth: npt.NDArray[np.float64],
        eef: Pose,
        grasp_height: float | None = None,
        rgb: npt.NDArray[np.uint8] | None = None,
        color: str | None = None,
        grasp_offset: tuple[float, float] = (0.0, 0.0),
        grasp_yaw: float | None = None,
        blob: int = 0,
        grasp_pitch: float | None = None,
        phase: str = SIDE_PHASE_HOVER,
        approach: str | None = None,
    ) -> ToolResult:
        """Perceive an enumerated object and return a servo action chunk.

        ``phase`` continues a side grasp: the hover chunk carries
        ``auto_continue={"phase": "lower"}``, so the next phase runs on the
        observation that chunk produced - 50 ms after the wrist stopped, with no
        model turn in between - and the later phases follow the same way. A vertical
        grasp stays one chunk: there is nothing to measure between approach and
        descent, and it is the cube-stacking path.

        ``approach="side"`` is how a caller asks for a body grasp without dictating
        an angle or a height: both are derived here (``SIDE_GRIP_PITCH``,
        ``side_grasp_height``) from the object's own extent and this arm's reach, and
        the note reports what was used. ``grasp_pitch``/``grasp_height`` remain for
        the probe and the tests, which need to replay one exact pose.
        """
        if phase != SIDE_PHASE_HOVER:
            return self._continue_side_grasp(eef, phase)
        est = self.perception.estimate(metric_depth, rgb, color)
        if est is None:
            return ToolResult(
                error="servo_grasp: no object detected in the RGB-D foreground; "
                "re-check with an image and retry"
            )
        if blob:
            blobs = self.perception.last_blobs or []
            if blob >= len(blobs):
                return ToolResult(
                    error=f"servo_grasp: blob[{blob}] is not in this frame "
                    f"({len(blobs)} enumerated); re-read the object lines"
                )
            est = blobs[blob].object
        if approach not in (None, "", "side", "top"):
            return ToolResult(
                error=f"servo_grasp: approach must be 'side' or 'top', got {approach!r}"
            )
        pitch_given = grasp_pitch is not None
        if not pitch_given and approach == "side":
            # A strategy, not a number: the tilt is this arm's business and the height
            # is the object's own extent (see the constants).
            grasp_pitch = SIDE_GRIP_PITCH
            if grasp_height is None:
                grasp_height = side_grasp_height(est)
        if grasp_pitch is not None and np.asarray(eef).size < 6:
            return ToolResult(error="servo_grasp: grasp_pitch requires a 6-D eef readback")
        target = grasp_target(
            est,
            grasp_height,
            offset=grasp_offset,
            yaw_override=grasp_yaw,
            pitch_override=grasp_pitch,
        )
        if grasp_yaw is not None:
            yaw_note = f", yaw={target[3]:+.3f} rad (commanded override)"
        else:
            yaw_note = (
                " (round footprint: yaw held)" if est.roundish else f", yaw={target[3]:+.3f} rad"
            )
        off_note = (
            f", offset ({grasp_offset[0]:+.3f}, {grasp_offset[1]:+.3f})"
            if grasp_offset != (0.0, 0.0)
            else ""
        )
        if pitch_given:
            pitch_note = f", pitch={target[4]:+.3f} rad (commanded override)"
        elif approach == "side":
            pitch_note = (
                f", pitch={target[4]:+.3f} rad and grip z={target[2]:.3f} m - the tool "
                f"chose both from this arm's reach and a {est.height_m:.3f} m body"
            )
        else:
            pitch_note = ""
        detail = (
            f"object[{blob}] centroid ({est.x:.3f}, {est.y:.3f}){off_note}{yaw_note}{pitch_note}"
        )
        if grasp_pitch is not None and abs(float(grasp_pitch)) >= _SIDE_BURST_PITCH_MIN:
            return self._side_hover(eef, target, detail)
        waypoints = servo_burst(eef, target, self.config)
        chunk = ActionChunk(actions=[Action(data=w) for w in waypoints])
        note = (
            f"servo_grasp: aligning to {detail} "
            f"at grasp z={target[2]:.3f} m, {len(waypoints)} servo steps"
        )
        return ToolResult(chunk=chunk, note=note, target=waypoints[-1])

    def _side_hover(self, eef: Pose, target: Pose, detail: str) -> ToolResult:
        """Phase one: get the open hand above and beside the aim, turned, then stop.

        Stopping is the point. The hand halts thirty centimetres up and seven
        centimetres arm-side, where a stalled wrist or a flipped IK branch can be
        refused for free, and where the pose can be measured off the very
        observation this chunk produced.
        """
        stages = side_phase_stages(SIDE_PHASE_HOVER, eef, target)
        waypoints = _walk_stages(eef, stages, self.config)
        hover = np.asarray(waypoints[-1], dtype=np.float64)
        waypoints.extend([hover.copy() for _ in range(_SIDE_HOVER_HOLD_STEPS)])
        self._side_aim = np.asarray(target, dtype=np.float64).copy()
        self._side_reference = np.asarray(stages[-1][1], dtype=np.float64).copy()
        self._side_y_shift = 0.0
        self._side_insert_retries = 0
        note = (
            f"servo_grasp: commanding the side grasp to hover at ({hover[0]:.3f}, "
            f"{hover[1]:+.3f}, {hover[2]:.3f}), pitch={hover[4]:+.3f} rad, "
            f"{len(waypoints)} servo steps - {detail}. The hand brings the wrist back to "
            "level near the body first, then comes out to the side still level and turns "
            "there - the turn does not inherit the posture it found. The approach goes on: "
            "it measures the wrist against this hover setpoint, lowers to a checkpoint "
            "half way down, measures again, finishes the descent beside the object, "
            "measures once more, and only then inserts the open pads."
        )
        return ToolResult(
            chunk=ActionChunk(actions=[Action(data=w) for w in waypoints]),
            note=note,
            target=hover,
            auto_continue={"phase": SIDE_PHASE_LOWER},
        )

    def _continue_side_grasp(self, eef: Pose, phase: str) -> ToolResult:
        """The following phases: measure, then move - or refuse and stay put."""
        aim = self._side_aim
        reference = self._side_reference
        if aim is None or reference is None:
            return ToolResult(
                error="servo_grasp: no side grasp is in progress; call it with a "
                "grasp_pitch to start one"
            )
        if phase in (SIDE_PHASE_LOWER, SIDE_PHASE_DESCEND, SIDE_PHASE_INSERT):
            if phase == SIDE_PHASE_LOWER:
                where, then, holding = "hover", "lower", "holding at hover"
                refusal = (
                    "The hand is still well above and arm-side of the object, so this "
                    "refusal cost nothing physically - but it got here by moving, so do "
                    "not assume the object sits where you last saw it: re-read the "
                    "objects before re-aiming. There are two ways to land here. Either "
                    "the aim is wrong (the object moved, or that blob is not the object), "
                    "or the wrist never came back to level on the way up - it climbed "
                    "wound up, and a turn that starts wound up runs into a joint stop "
                    "instead of reaching the tilt. The report above says which: a large "
                    "pitch miss with x and y near their marks is the wrist, not the aim. "
                    "If it is the wrist, do not re-aim - take the arm out and up first so "
                    "it can unwind, then come in again."
                )
            elif phase == SIDE_PHASE_DESCEND:
                where, then, holding = (
                    "the half-way point",
                    "keep descending",
                    "holding half way down",
                )
                refusal = (
                    "The hand is half way down, still above the rim and a backoff "
                    "arm-side of the object, so it touched nothing. It did not follow its "
                    "setpoint on the way here, though, and the rest of the descent is the "
                    "part that would put the open pads at the wrong height beside the "
                    "body: refusing now is free, going on is not. Take the arm back out "
                    "at this height and come in again from a posture it can hold - "
                    "repeating this same descent from the same pose lands in the same "
                    "place."
                )
            else:
                where, then, holding = "the beside point", "insert", "holding beside the object"
                refusal = (
                    "The hand reached grip height beside the object, but not in the pose "
                    "it was sent in - and it got there by descending, so a wrist that lost "
                    "its tilt on the way down swept its open pads past the object's rim. "
                    "Whether it touched cannot be told from here: re-read the object "
                    "before assuming it is where it was. Do not repeat this descent from "
                    "this posture either - the hand fell behind its setpoint on the way "
                    "down, and the same approach from the same posture reproduces it. "
                    "Take the arm out and up first, then come in again."
                )
            check = side_check(
                reference, eef, x_tol=_SIDE_HOVER_X_TOL, y_tol=_SIDE_MAX_Y_CORRECTION
            )
            if not check.ok:
                self._clear_side()
                return ToolResult(
                    error=(f"servo_grasp: {holding}, refusing to {then} - {check.why}. {refusal}")
                )
            # At grip height the y miss is measured where it is real, and the insert is
            # commanded that far the other way instead of repeating it: this arm lands a
            # constant 10-14 mm to one side of its y setpoint at this reach while holding
            # x and z to under a millimetre (probe v13). Repeating the aim's y reproduces
            # the miss; asking for the aim's y minus the miss put the pads at y=+0.000,
            # left the insert touching nothing and held the lift (v14: aim -12 mm against
            # a +12 mm bias). The hover cannot predict it - the bias is nearly zero thirty
            # centimetres up and full size at grip height - so it is not predicted.
            # Bounded by ``_SIDE_MAX_Y_CORRECTION`` for the same reason the gate is: past
            # that the thing to fix is the aim, not the offset.
            aimed = aim
            if phase == SIDE_PHASE_INSERT:
                aimed = side_insert_aim(aim, check.dy)
                self._side_y_shift = float(aimed[1]) - float(aim[1])
            stages = side_phase_stages(phase, eef, aimed)
            waypoints = _walk_stages(eef, stages, self.config)
            end = np.asarray(waypoints[-1], dtype=np.float64)
            # Every phase now ends in a short move that the next one measures, so the
            # hold only has to settle the servo - the 4-step hold belongs to hover,
            # whose last stage travels half a metre.
            holds = _SIDE_GRIP_HOLD_STEPS
            waypoints.extend([end.copy() for _ in range(holds)])
            self._side_reference = np.asarray(stages[-1][1], dtype=np.float64).copy()
            measured = (
                f"measured dx={check.dx * 1000:+.1f} mm, dy={check.dy * 1000:+.1f} mm "
                f"and dpitch={check.dpitch:+.3f} rad at {where}"
            )
            if phase == SIDE_PHASE_LOWER:
                note = (
                    f"servo_grasp: {measured}; commanding the open hand down to the "
                    f"half-way point at ({end[0]:.3f}, {end[1]:+.3f}, {end[2]:.3f}) - the "
                    f"commanded point, not a measurement - {len(waypoints)} servo steps. "
                    "The rest of the descent follows automatically, and it measures the "
                    "hand there before the pads come near the rim."
                )
                following = SIDE_PHASE_DESCEND
            elif phase == SIDE_PHASE_DESCEND:
                note = (
                    f"servo_grasp: {measured}; commanding the open hand down to grip "
                    f"height at ({end[0]:.3f}, {end[1]:+.3f}, {end[2]:.3f}) - commanded, "
                    f"not measured - {len(waypoints)} servo steps, one backoff arm-side of "
                    "the object. The insert follows automatically and measures where the "
                    "hand actually is before it enters."
                )
                following = SIDE_PHASE_INSERT
            else:
                shift_note = (
                    f" offset {self._side_y_shift * 1000:+.1f} mm in y, because that is how "
                    "far the hand stopped from its setpoint at grip height (measured, not "
                    "predicted)"
                    if self._side_y_shift
                    else ""
                )
                note = (
                    f"servo_grasp: {measured}; commanding the open pads in to "
                    f"({end[0]:.3f}, {end[1]:+.3f}, {end[2]:.3f}) - commanded, not "
                    f"measured - {len(waypoints)} servo steps{shift_note}. The jaws close "
                    "automatically if the hand arrives within "
                    f"{_SIDE_GRIP_TOL * 1000:.0f} mm of the object."
                )
                following = SIDE_PHASE_CLOSE
            return ToolResult(
                chunk=ActionChunk(actions=[Action(data=w) for w in waypoints]),
                note=note,
                target=end,
                auto_continue={"phase": following},
            )
        if phase == SIDE_PHASE_CLOSE:
            check = side_check(aim, eef, x_tol=_SIDE_INSERT_X_TOL, y_tol=_SIDE_GRIP_TOL)
            # The insert is the one axis the jaws cannot recover for themselves. A miss
            # in y closes symmetrically and centres the object; a miss in x puts the pad
            # pair on a chord of it, and closing there squeezes the object out sideways
            # (run15: 7.8 mm short of the cup's axis, 42.6 mm read between the pads, then
            # 6.5 mm - the cup gone). So when x is the ONLY thing wrong, push in and
            # measure again instead of closing or refusing.
            if (
                not check.ok
                and abs(check.dx) > _SIDE_INSERT_X_TOL
                and abs(check.dy) <= _SIDE_GRIP_TOL
                and abs(check.dpitch) <= _SIDE_PITCH_TOL
                and self._side_insert_retries < _SIDE_INSERT_RETRIES
            ):
                deeper = np.array(
                    [
                        float(eef[0])
                        + float(
                            np.clip(
                                2.0 * (float(aim[0]) - float(eef[0])),
                                -_SIDE_MAX_Y_CORRECTION,
                                _SIDE_MAX_Y_CORRECTION,
                            )
                        ),
                        float(eef[1]),
                        float(eef[2]),
                        float(eef[3]),
                        float(eef[4]),
                    ]
                )
                waypoints = servo_burst(eef, deeper, self.config)
                self._side_insert_retries += 1
                return ToolResult(
                    chunk=ActionChunk(actions=[Action(data=w) for w in waypoints]),
                    note=(
                        f"servo_grasp: holding the jaws OPEN - the pads stopped "
                        f"{abs(check.dx) * 1000:.1f} mm "
                        f"{'short of' if check.dx < 0 else 'past'} the object's axis, and "
                        "closing there catches it across a CHORD, not its diameter: the "
                        "pads then squeeze it out sideways and the gap ends up narrower "
                        "than the body. y and pitch are fine, so this is only depth. "
                        f"Pushing in to x={deeper[0]:.3f} at constant height and re-measuring "
                        "before the jaws come in."
                    ),
                    target=deeper,
                    auto_continue={"phase": SIDE_PHASE_CLOSE},
                )
            self._clear_side()
            if not check.ok:
                retreat = np.array(
                    [
                        float(aim[0]) - _SIDE_APPROACH_BACKOFF,
                        float(aim[1]),
                        float(eef[2]),
                        float(aim[3]),
                        float(aim[4]),
                    ]
                )
                waypoints = servo_burst(eef, retreat, self.config)
                return ToolResult(
                    chunk=ActionChunk(actions=[Action(data=w) for w in waypoints]),
                    note=(
                        f"servo_grasp: refusing to close - {check.why}. The hand "
                        f"withdrew to x={retreat[0]:.3f} with the jaws still open, so "
                        "nothing was grasped - but the pads were already at the object, "
                        "so re-read it rather than assuming it is untouched."
                    ),
                    target=waypoints[-1],
                )
            pose = np.array([aim[0], aim[1], aim[2], aim[3], aim[4], 0.0], dtype=np.float64)
            # Hold the shut command long enough for the pads to reach the body and
            # seat - see ``_SIDE_CLOSE_SETTLE_STEPS``. The report is written for the
            # state this chunk ENDS in, so it may only promise a grip the fingers can
            # actually have closed on by then.
            return ToolResult(
                chunk=ActionChunk(
                    actions=[Action(data=pose) for _ in range(_SIDE_CLOSE_SETTLE_STEPS)]
                ),
                note=(
                    f"servo_grasp: pads on the object (dx={check.dx * 1000:+.1f} mm, "
                    f"dy={check.dy * 1000:+.1f} mm) at grip height, so the jaws are closing "
                    f"and were held shut for {_SIDE_CLOSE_SETTLE_STEPS} steps so the pads "
                    "can seat on the body. The gap in the sensor line is the grip: lift once "
                    "it reads HELD and sits within a few millimetres of the object's own "
                    "width - a gap still several millimetres wide means the pads have not "
                    "arrived, and lifting then drags them up the wall."
                ),
                target=pose,
            )
        raise ValueError(f"unknown side-grasp phase {phase!r}")

    def _clear_side(self) -> None:
        """Forget an in-flight side grasp so a later call starts from perception again."""
        self._side_aim = None
        self._side_reference = None
        self._side_y_shift = 0.0
        self._side_insert_retries = 0


def servo_grasp_tool(run: ToolRun, *, name: str = "servo_grasp") -> Tool:
    """Wrap a backend closure as the shared ``servo_grasp`` control tool."""
    schema = {
        "type": "function",
        "function": {
            "name": name,
            "description": (
                "Close the visual-servo loop on the perceived object: align the open "
                "hand to its body and, for a side approach, take it. 'approach' picks "
                "the strategy, never the numbers: 'side' grips a tall object by its "
                "body from the arm side and keeps it upright, and the tool derives the "
                "tilt and the grip height from this arm's reach and the object's own "
                "extent, reporting both; 'top' comes down on it from above (default), "
                "which is the move for something low and flat. A side grasp continues "
                "on its own: it stops at hover, measures the wrist, lowers to a "
                "checkpoint half way down, measures again, finishes the descent beside "
                "the object, measures once more, inserts and closes the jaws, "
                "reporting every phase - so do NOT send a separate close after it; "
                "lift once the sensor line reads HELD with a gap at the object's own "
                "width (the close is held shut for a beat so the pads can seat - a gap "
                "still several millimetres wide means they have not arrived yet). A top "
                "grasp closes "
                "only when you tell it to. If a phase refuses it says why, and the "
                "object may have been touched on the way: re-read it before retrying."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "approach": {
                        "type": "string",
                        "enum": ["side", "top"],
                        "description": "How to come at the object: 'side' for a body "
                        "grasp on something tall (the tool chooses the tilt and the "
                        "height), 'top' to descend onto it. Default 'top'.",
                    },
                    "blob": {
                        "type": "integer",
                        "description": "Which enumerated object[i] blob to align to "
                        "(0 = largest, default). Use the index your BINDING chose.",
                    },
                    "note": {
                        "type": "string",
                        "description": "Why you are calling this now.",
                    },
                },
                "required": ["note"],
            },
        },
    }
    return Tool(name=name, schema=schema, run=run, kind=CONTROL, order=50)


def set_roi_tool(run: ToolRun, *, name: str = "set_roi") -> Tool:
    """Wrap a backend search-window update as the shared ``set_roi`` tool."""
    schema = {
        "type": "function",
        "function": {
            "name": name,
            "description": (
                "Retune the RGB-D foreground search window (a base-frame rectangle) "
                "when the target is clipped by the current view or lives elsewhere in "
                "the workspace. The window is clamped to the arm's reachable area; the "
                "reply echoes the window actually applied. Re-read the object lines "
                "afterwards to confirm the target is now framed."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "x_min": {"type": "number", "description": "Near x edge (m)."},
                    "x_max": {"type": "number", "description": "Far x edge (m)."},
                    "y_min": {"type": "number", "description": "Left y edge (m)."},
                    "y_max": {"type": "number", "description": "Right y edge (m)."},
                    "note": {
                        "type": "string",
                        "description": "Why you are re-framing now.",
                    },
                },
                "required": ["x_min", "x_max", "y_min", "y_max", "note"],
            },
        },
    }
    return Tool(name=name, schema=schema, run=run, kind=CONTROL, order=50)
