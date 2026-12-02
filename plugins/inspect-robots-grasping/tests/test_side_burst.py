"""The side grasp must never drop open pads in the column, and must measure before it does.

The 2026-11-26 pour lost its cup because the burst ended with a 17 cm vertical
descent directly over the cup: open horizontal pads went down the column, stalled
6.5 cm short with the pads at y=+0.07, and the hand then had to slide in blind.
The governor refuses that exact shape for a hand-planned move, so the skill must
not emit it either.

The 2026-11-27 run lost it another way: the wrist stalled 0.29 rad short at the
hover point, and a chunk that never looks back carried that under-rotated open
hand all the way down. So the grasp is four phases with a measurement between
them - hover, lower, insert, close - chained by ``auto_continue``, and every
phase can refuse instead of moving.

The second probe round (2026-11-27) showed why the split is at ``lower`` and not
at ``over``: a start pose with yaw +0.42 held the hover perfectly, then fell 0.10
rad short of -1.25 during the 30 cm drop and swept the cup over on the way in.
Seven centimetres arm-side at grip height the pads are still clear, so that miss
is refusable for free - but only if something measures there.
"""

from __future__ import annotations

import numpy as np
import pytest

from inspect_robots_grasping.grasp_skill import (
    _SIDE_APPROACH_BACKOFF,
    _SIDE_CLOSE_SETTLE_STEPS,
    _SIDE_GRIP_TOL,
    _SIDE_MAX_Y_CORRECTION,
    _SIDE_PITCH_TOL,
    _SIDE_TURN_CLEAR_Y,
    _SIDE_UNWIND_DZ,
    _SIDE_UNWIND_X,
    SIDE_GRIP_PITCH,
    SIDE_PHASE_CLOSE,
    SIDE_PHASE_DESCEND,
    SIDE_PHASE_HOVER,
    SIDE_PHASE_INSERT,
    SIDE_PHASE_LOWER,
    ServoGraspSkill,
    _side_servo_burst,
    side_burst_stages,
    side_phase_stages,
)
from inspect_robots_grasping.object_perception import ObjectEstimate
from inspect_robots_grasping.visual_servo import ServoConfig

# run5's readback at step 0 and the aim its first servo_grasp was given.
_START = np.array([0.4644, -0.0164, 0.3735, -0.0239, -0.7726])
_AIM = np.array([0.445, 0.0, 0.077, 0.0, -1.25])
#: The cup's half width plus a pad of margin: inside this circle a vertical drop
#: with open horizontal pads is the offence.
_FOOTPRINT_R = 0.025
#: One servo step lowers z by at most 2 mm, so five in a row is a real descent.
_DROP_STEP = 0.01
#: run6 asked ``servo_grasp`` for pitch -1.25 over a cup perceived at x=0.554.
_CUP_X = 0.554
_GRASP_OFFSET_X = -0.010
_AIM_X = _CUP_X + _GRASP_OFFSET_X
# The hover height is a property of the task now, not of where the arm happens to be
# (run7 inherited 0.442 from a raised retry and the extra descent cost the cup).
_HOVER_Z = 0.25


def _burst() -> np.ndarray:
    return np.asarray(_side_servo_burst(_START, _AIM, ServoConfig()), dtype=np.float64)


def test_the_burst_never_drops_open_pads_inside_the_vessel_footprint() -> None:
    path = _burst()
    cx, cy = float(_AIM[0]), float(_AIM[1])
    for i in range(len(path) - 1):
        dz = float(path[i + 1, 2] - path[i, 2])
        if dz > -_DROP_STEP:
            continue
        inside = np.hypot(path[i, 0] - cx, path[i, 1] - cy) < _FOOTPRINT_R
        assert not inside, (
            f"waypoint {i} drops {dz * 1000:.0f} mm at "
            f"({path[i, 0]:.3f}, {path[i, 1]:.3f}), inside the footprint"
        )


def test_the_burst_ends_with_a_level_slide_in_along_the_approach_axis() -> None:
    path = _burst()
    # Walk back over the final segment: every waypoint at grip height, moving +x.
    z_aim = float(_AIM[2])
    low = np.flatnonzero(path[:, 2] <= z_aim + 1e-3)
    assert low.size >= 2, "no waypoints at grip height"
    slide = path[low[0] :]
    # The servo eases into the last millimetre of z, so "level" is sub-millimetre
    # rather than exact: over a 70 mm slide that is under 1% of a drop.
    assert np.ptp(slide[:, 2]) < 1e-3, "the slide in must hold z constant"
    assert slide[-1, 0] - slide[0, 0] > 0.0, "the slide in must travel +x"
    # It starts within a centimetre of the backoff (z settles a step or two into
    # the slide) and ends on the aim.
    assert abs(slide[0, 0] - (_AIM[0] - _SIDE_APPROACH_BACKOFF)) < 0.01
    # The burst stops on the servo's position tolerance, so "on the aim" is 2 mm.
    assert abs(slide[-1, 0] - _AIM[0]) < 0.003
    # The grip-height stages command the aim's own y: the residual offset is left
    # to the jaws, which centre the cup from a centimetre off (see the constant).
    assert abs(slide[-1, 1] - float(_AIM[1])) < 0.003


def test_the_burst_still_turns_the_wrist_away_from_the_column() -> None:
    """The reason for the detour: the fold to a horizontal wrist needs open space."""
    path = _burst()
    turning = path[:, 4]
    # The burst leaves the column before pitch reaches the aim.
    first_aim_pitch = int(np.flatnonzero(np.abs(turning - float(_AIM[4])) < 1e-9)[0])
    assert abs(float(path[first_aim_pitch, 1]) - float(_AIM[1])) > _SIDE_TURN_CLEAR_Y / 2


def test_the_phases_cover_the_whole_path_once() -> None:
    """The phase split is a slice of the one table - nothing is dropped or repeated."""
    full = side_burst_stages(_START, _AIM)
    phases = [
        side_phase_stages(phase, _START, _AIM)
        for phase in (
            SIDE_PHASE_HOVER,
            SIDE_PHASE_LOWER,
            SIDE_PHASE_DESCEND,
            SIDE_PHASE_INSERT,
        )
    ]
    labels = [[label for label, _ in stages] for stages in phases]
    assert labels == [
        ["unwind", "aside", "rotate", "drop", "over"],
        ["mid"],
        ["lower"],
        ["insert"],
    ]
    assert [label for stages in phases for label, _ in stages] == [label for label, _ in full]
    # Hover ends at the fixed hover height, where a refusal costs nothing.
    assert abs(float(phases[0][-1][1][2]) - _HOVER_Z) < 1e-9
    # Lower ends at the checkpoint, between the two heights and a backoff arm-side.
    assert abs(float(phases[1][-1][1][0]) - (_AIM[0] - _SIDE_APPROACH_BACKOFF)) < 1e-9
    assert float(_AIM[2]) < float(phases[1][-1][1][2]) < _HOVER_Z
    # Descend ends at grip height, still one backoff arm-side of the aim.
    assert abs(float(phases[2][-1][1][2]) - float(_AIM[2])) < 1e-9
    assert abs(float(phases[2][-1][1][0]) - (_AIM[0] - _SIDE_APPROACH_BACKOFF)) < 1e-9
    # Insert ends on the aim itself.
    assert np.allclose(phases[3][-1][1], _AIM)


def test_the_hover_height_does_not_follow_the_caller() -> None:
    """A high arm still hovers at the task height, descending out in the side column.

    run7 (2026-11-27): the model raised the arm to 0.45 to finish a stalled turn, and
    the same servo_grasp then hovered at 0.442 and descended 36.5 cm instead of 17.
    The last 20 cm is where j6 ran out of its stop, the wrist lost 0.51 rad and the
    open pads swept the cup - so the descent back to the task height has to happen
    where there is nothing to sweep.
    """
    high = np.array([0.474, 0.0, 0.442, 0.0, -1.23, 1.0])
    stages = dict(side_burst_stages(high, _AIM))
    assert list(stages) == [
        "unwind",
        "aside",
        "rotate",
        "drop",
        "over",
        "mid",
        "lower",
        "insert",
    ]
    # The drop back to hover is 30 cm away in y, in the empty column.
    assert abs(float(stages["drop"][2]) - _HOVER_Z) < 1e-9
    assert abs(float(stages["drop"][1]) - (float(_AIM[1]) - _SIDE_TURN_CLEAR_Y)) < 1e-9
    assert abs(float(stages["over"][2]) - _HOVER_Z) < 1e-9
    # Starting at the task height there is nothing to drop, and the split points do
    # not move: the hover phase still ends at ``over``.
    level = dict(side_burst_stages(np.array([0.45, 0.0, _HOVER_Z, 0.0, -1.25, 1.0]), _AIM))
    assert list(level) == ["unwind", "aside", "rotate", "over", "mid", "lower", "insert"]


def test_the_wrist_is_unwound_near_the_body_before_the_turn() -> None:
    """An inherited tilt picks the IK branch - and only one branch can hold the wrist.

    Probe v10 (2026-11-27) swept one aim over five tilts from two entry postures: reach
    is not the constraint, the same -1.25 lands within 1.6 mm from a level start and
    0.26 rad short from a wound one, with j6 against its 3.753 stop.

    Levelling out in the clear column fixes the attitude and frees no joint (v11: 1.06
    of 1.23 rad recovered, j6 still spent by the lateral move, refused at hover). Near
    the body it does: j6 1.79 against 3.61 inherited, and run7's two failed entries
    both lifted the cup with j5 the tight joint and 0.96 rad to spare (v12).
    """
    tilted = dict(side_burst_stages(np.array([0.474, 0.0, 0.442, 0.0, -1.23, 1.0]), _AIM))
    unwind = tilted["unwind"]
    assert abs(float(unwind[4])) < 1e-9, "the unwind must command a level hand"
    assert abs(float(unwind[0]) - _SIDE_UNWIND_X) < 1e-9
    assert abs(float(unwind[2]) - (_HOVER_Z + _SIDE_UNWIND_DZ)) < 1e-9
    # Near the body, not out at the grasp column: that is where the wrist has room.
    assert abs(float(unwind[0]) - (float(_AIM[0]) - _SIDE_APPROACH_BACKOFF)) > 0.1
    assert list(tilted).index("unwind") < list(tilted).index("aside")
    # Everything after the unwind stays level until the turn, so the turn is the only
    # place the tilt is ever commanded.
    assert abs(float(tilted["aside"][4])) < 1e-9
    # A wrist that is already level needs no unwind - tolerance, not a ritual.
    upright = dict(side_burst_stages(np.array([0.45, 0.0, 0.30, 0.0, 0.0, 1.0]), _AIM))
    assert "unwind" not in upright
    # ... and one within the stall tolerance is left alone too.
    almost = dict(
        side_burst_stages(np.array([0.45, 0.0, 0.30, 0.0, _SIDE_PITCH_TOL / 2, 1.0]), _AIM)
    )
    assert "unwind" not in almost


class _OneCup:
    """Minimal ``ObjectPerception``: one estimate, nothing to enumerate."""

    def __init__(self, est: ObjectEstimate) -> None:
        self._est = est
        self.last_blobs = None

    def estimate(
        self,
        depth: np.ndarray,
        rgb: np.ndarray | None = None,
        color: str | None = None,
    ) -> ObjectEstimate:
        return self._est


def _skill() -> ServoGraspSkill:
    est = ObjectEstimate(
        x=_CUP_X,
        y=0.0,
        z=0.079,
        size_x=0.050,
        size_y=0.050,
        size_z=0.127,
        top_z=0.127,
        bottom_z=0.0,
        height_m=0.127,
        yaw=0.0,
        fill_ratio=0.6,
        area_px=1200,
        n_points=800,
    )
    return ServoGraspSkill(_OneCup(est))


def _start(skill: ServoGraspSkill) -> object:
    """Run phase one from run6's readback; the live readback carries grip as a 6th dim."""
    eef = np.concatenate([_START, [1.0]])
    return skill.align_burst(
        np.zeros((4, 4)),
        eef,
        grasp_height=float(_AIM[2]),
        grasp_offset=(_GRASP_OFFSET_X, 0.0),
        grasp_yaw=0.0,
        blob=0,
        grasp_pitch=float(_AIM[4]),
    )


def _hover_eef(dx: float = 0.0, dy: float = 0.0, dpitch: float = 0.0) -> np.ndarray:
    """The wrist read back at the hover setpoint, with the measured copy's errors."""
    return np.array(
        [
            _AIM_X - _SIDE_APPROACH_BACKOFF + dx,
            float(_AIM[1]) + dy,
            _HOVER_Z,
            float(_AIM[3]),
            float(_AIM[4]) + dpitch,
            1.0,
        ]
    )


def _mid_eef(dx: float = 0.0, dy: float = 0.0, dpitch: float = 0.0) -> np.ndarray:
    """The wrist read back at the half-way checkpoint, with the measured errors."""
    mid_z = float(_AIM[2]) + 0.5 * (_HOVER_Z - float(_AIM[2]))
    return np.array(
        [
            _AIM_X - _SIDE_APPROACH_BACKOFF + dx,
            float(_AIM[1]) + dy,
            mid_z,
            float(_AIM[3]),
            float(_AIM[4]) + dpitch,
            1.0,
        ]
    )


def _beside_eef(dx: float = 0.0, dy: float = 0.0, dpitch: float = 0.0) -> np.ndarray:
    """The wrist read back at the beside point: grip height, one backoff arm-side."""
    return np.array(
        [
            _AIM_X - _SIDE_APPROACH_BACKOFF + dx,
            float(_AIM[1]) + dy,
            float(_AIM[2]),
            float(_AIM[3]),
            float(_AIM[4]) + dpitch,
            1.0,
        ]
    )


def _grip_eef(dx: float = 0.0, dy: float = 0.0, dpitch: float = 0.0) -> np.ndarray:
    """The wrist read back where the insert should have left it: in the grasp column."""
    return np.array(
        [
            _AIM_X + dx,
            float(_AIM[1]) + dy,
            float(_AIM[2]),
            float(_AIM[3]),
            float(_AIM[4]) + dpitch,
            1.0,
        ]
    )


def _waypoints(result: object) -> np.ndarray:
    chunk = result.chunk  # type: ignore[attr-defined]
    return np.asarray([a.data for a in chunk.actions], dtype=np.float64)


def test_the_hover_phase_stops_above_the_table_and_arms_the_lower() -> None:
    """Phase one ends 30 cm up, where refusing is free - that is the whole point."""
    result = _start(_skill())
    assert result.error is None, result.error
    path = _waypoints(result)
    assert float(path[:, 2].min()) >= _HOVER_Z - 1e-9, (
        "the hover chunk must not descend below the hover height"
    )
    assert abs(float(path[-1, 2]) - _HOVER_Z) < 0.005
    assert result.auto_continue == {"phase": SIDE_PHASE_LOWER}


def test_the_descent_is_split_where_a_miss_is_still_free() -> None:
    """Drop to the half-way point, measure there, then finish the descent.

    run7 lost the wrist on a single 36 cm descent: hover was clean (dpitch 0.021)
    and the hand arrived 0.51 rad under-turned, from where the open pads swept the
    rim. Half way down the same miss reads clearly with the pads still five
    centimetres above the rim and a backoff clear, so the check goes there.
    """
    skill = _skill()
    _start(skill)
    half = skill.align_burst(np.zeros((4, 4)), _hover_eef(dy=0.010), phase=SIDE_PHASE_LOWER)
    assert half.error is None, half.error
    path = _waypoints(half)
    assert float(_AIM[2]) < float(path[-1, 2]) < _HOVER_Z, (
        "lower must stop between the hover and the grip height"
    )
    assert float(path[-1, 0]) < _AIM_X - _SIDE_APPROACH_BACKOFF / 2, (
        f"lower ended at x={path[-1, 0]:.3f}, inside the grasp column"
    )
    # It commands the aim's own y: the arm's offset is left to the jaws.
    assert abs(float(path[-1, 1]) - float(_AIM[1])) < 0.003
    assert half.auto_continue == {"phase": SIDE_PHASE_DESCEND}
    # The rest of the descent lands at grip height, still one backoff arm-side.
    rest = skill.align_burst(np.zeros((4, 4)), _mid_eef(), phase=SIDE_PHASE_DESCEND)
    assert rest.error is None, rest.error
    low = _waypoints(rest)
    assert abs(float(low[-1, 2]) - float(_AIM[2])) < 0.005, "descend must reach grip height"
    assert float(low[-1, 0]) < _AIM_X - _SIDE_APPROACH_BACKOFF / 2
    assert rest.auto_continue == {"phase": SIDE_PHASE_INSERT}


def test_the_side_approach_derives_its_own_tilt_and_height() -> None:
    """The model picks a strategy; the arm's reach and the body pick the numbers.

    run7 (2026-11-27) had the model assert pitch -1.25 and grip z 0.077 on every
    call. Neither is knowable from an image on hardware, and when the arm could not
    hold them the model spent five hundred steps tuning a constant it had no way to
    evaluate. It now says "grip it from the side" and the values come from here.
    """
    skill = _skill()
    result = skill.align_burst(
        np.zeros((4, 4)), np.concatenate([_START, [1.0]]), blob=0, approach="side"
    )
    assert result.error is None, result.error
    assert skill._side_aim is not None
    # Two thirds up the perceived body, kept a pad clear of the rim.
    assert float(skill._side_aim[2]) == pytest.approx(2 / 3 * 0.127, abs=0.002)
    assert float(skill._side_aim[4]) == pytest.approx(SIDE_GRIP_PITCH)
    # And it still stops at hover, where the measurement happens.
    assert result.auto_continue == {"phase": SIDE_PHASE_LOWER}
    assert "chose both" in result.note


def test_an_unknown_approach_is_a_structured_error() -> None:
    """A typo must not silently become a top-down grasp onto a cup's rim."""
    result = _skill().align_burst(
        np.zeros((4, 4)), np.concatenate([_START, [1.0]]), blob=0, approach="sideways"
    )
    assert result.chunk is None
    assert result.error is not None and "'side' or 'top'" in result.error


def test_a_wrist_that_falls_behind_half_way_down_is_refused_there() -> None:
    """The checkpoint's whole job: stop the descent before the pads reach the rim."""
    skill = _skill()
    _start(skill)
    skill.align_burst(np.zeros((4, 4)), _hover_eef(), phase=SIDE_PHASE_LOWER)
    result = skill.align_burst(np.zeros((4, 4)), _mid_eef(dpitch=-0.10), phase=SIDE_PHASE_DESCEND)
    assert result.chunk is None, "an under-rotated hand must not finish the descent"
    assert result.error is not None
    assert "refusing to keep descending" in result.error
    assert "touched nothing" in result.error
    assert skill._side_aim is None


def test_a_stalled_wrist_is_refused_thirty_centimetres_up() -> None:
    """run6: pitch came back 0.29 rad short and the chunk descended anyway.

    That under-rotated open hand is what swept the cup over. The hover gate turns
    it into a refusal twenty-five centimetres up, before anything can be touched.
    """
    skill = _skill()
    _start(skill)
    result = skill.align_burst(
        np.zeros((4, 4)), _hover_eef(dpitch=_SIDE_PITCH_TOL + 0.20), phase=SIDE_PHASE_LOWER
    )
    assert result.chunk is None
    assert result.error is not None and "refusing to lower" in result.error
    assert "pitch" in result.error
    # The refusal clears the grasp, so a later call starts from perception again.
    assert skill._side_aim is None


def test_a_stalled_wrist_at_grip_height_is_refused_before_the_insert() -> None:
    """The probe sample that tipped a cup over: a clean hover, a 0.10 rad drop.

    ``lower`` runs 30 cm down and the wrist can fall behind on the way without
    anything measuring it. The beside point is where that shows up. The pads are
    still a backoff clear *if the hand tracked*, which is exactly what cannot be
    assumed here - so the refusal says the object may have been nudged instead of
    claiming it was not (run7: it had, by 3.4 cm).
    """
    skill = _skill()
    _start(skill)
    lowered = skill.align_burst(np.zeros((4, 4)), _hover_eef(), phase=SIDE_PHASE_LOWER)
    assert lowered.error is None, lowered.error
    skill.align_burst(np.zeros((4, 4)), _mid_eef(), phase=SIDE_PHASE_DESCEND)
    result = skill.align_burst(
        np.zeros((4, 4)),
        _beside_eef(dpitch=-0.10),
        phase=SIDE_PHASE_INSERT,
    )
    assert result.chunk is None, "an under-rotated hand must not enter the column"
    assert result.error is not None
    assert "refusing to insert" in result.error
    # It must not hand the model an angle to tune: on hardware there is no such knob,
    # and the number only ever fit this one reach (run7 spent 500 steps chasing it).
    assert "grasp_pitch" not in result.error
    assert "re-read the object" in result.error, "the pads may have swept the rim"
    assert "Do not repeat this descent" in result.error
    assert skill._side_aim is None


def test_an_offset_too_large_to_be_bias_is_refused() -> None:
    """50 mm of y at hover is not posture bias, so the aim itself is suspect."""
    skill = _skill()
    _start(skill)
    result = skill.align_burst(
        np.zeros((4, 4)),
        _hover_eef(dy=_SIDE_MAX_Y_CORRECTION + 0.02),
        phase=SIDE_PHASE_LOWER,
    )
    assert result.chunk is None
    assert result.error is not None and "refusing to lower" in result.error
    assert "y is" in result.error and "the aim is wrong" in result.error


def test_the_insert_lands_in_the_grasp_column_and_arms_the_close() -> None:
    skill = _skill()
    _start(skill)
    skill.align_burst(np.zeros((4, 4)), _hover_eef(), phase=SIDE_PHASE_LOWER)
    skill.align_burst(np.zeros((4, 4)), _mid_eef(), phase=SIDE_PHASE_DESCEND)
    result = skill.align_burst(np.zeros((4, 4)), _beside_eef(), phase=SIDE_PHASE_INSERT)
    assert result.error is None, result.error
    path = _waypoints(result)
    assert abs(float(path[-1, 0]) - _AIM_X) < 0.003, "the insert must reach the aim in x"
    assert abs(float(path[-1, 1]) - float(_AIM[1])) < 0.003
    # The slide in holds grip height: it travels +x at constant z.
    assert np.ptp(path[:, 2]) < 1e-3
    assert result.auto_continue == {"phase": SIDE_PHASE_CLOSE}


def test_the_insert_aims_off_the_measured_miss_instead_of_repeating_it() -> None:
    """The arm lands 10-14 mm to one side at this reach; that is measured, not predicted.

    Probe (2026-11-27): beside the object at grip height the wrist read +14 mm in y while
    x and z were within a millimetre, the insert pushed the cup over by 0.28 rad, and the
    close withdrew. Aiming the same 12 mm the other way put the pads on y=+0.000, the
    insert touched nothing, and the lift held 49 mm. A hover measurement predicts none of
    it - the bias is nearly zero thirty centimetres up - so it is taken at grip height.
    """
    skill = _skill()
    _start(skill)
    skill.align_burst(np.zeros((4, 4)), _hover_eef(), phase=SIDE_PHASE_LOWER)
    skill.align_burst(np.zeros((4, 4)), _mid_eef(), phase=SIDE_PHASE_DESCEND)
    result = skill.align_burst(np.zeros((4, 4)), _beside_eef(dy=0.013), phase=SIDE_PHASE_INSERT)
    assert result.error is None, result.error
    path = _waypoints(result)
    # 13 mm the other way, and it says so rather than looking like a quiet success.
    assert float(path[-1, 1]) == pytest.approx(float(_AIM[1]) - 0.013, abs=1e-6)
    assert abs(float(path[-1, 0]) - _AIM_X) < 0.003
    assert "offset -13.0 mm in y" in result.note
    # The shift is bounded: past the bias band the aim itself is what is wrong.
    assert abs(skill._side_y_shift) <= _SIDE_MAX_Y_CORRECTION + 1e-12
    # With the shift the hand arrives on the object, so the close accepts it.
    closed = skill.align_burst(np.zeros((4, 4)), _grip_eef(dy=0.001), phase=SIDE_PHASE_CLOSE)
    assert closed.error is None, closed.error
    assert float(_waypoints(closed)[0, 5]) == 0.0


def test_the_close_phase_closes_only_when_the_pads_are_on_the_object() -> None:
    skill = _skill()
    _start(skill)
    skill.align_burst(np.zeros((4, 4)), _hover_eef(), phase=SIDE_PHASE_LOWER)
    skill.align_burst(np.zeros((4, 4)), _mid_eef(), phase=SIDE_PHASE_DESCEND)
    skill.align_burst(np.zeros((4, 4)), _beside_eef(), phase=SIDE_PHASE_INSERT)
    # 10 mm of residual y is what the arm actually delivers at this reach, and the
    # jaws centre the cup from there (measured: fingers 0.0255/0.0270, lifted 45 mm).
    result = skill.align_burst(np.zeros((4, 4)), _grip_eef(dy=0.010), phase=SIDE_PHASE_CLOSE)
    assert result.error is None, result.error
    path = _waypoints(result)
    assert np.all(path[:, 5] == 0.0), "the command must close the jaws"
    assert result.auto_continue is None, "the grasp is over; nothing may follow it"


def test_the_insert_pushes_in_instead_of_closing_on_a_chord() -> None:
    """run15's x shortfall: 7.8 mm arm-side of the axis is a chord, not a diameter.

    The pads read **42.6 mm** on a 50 mm cup and the latch armed on it, then the gap
    went 35.6, 13.5 and 6.5 mm over the next two moves while the wrist climbed: the cup
    had been caught across a chord and the closing pads squeezed it out. The chord at a
    13 mm offset is ``2*sqrt(25^2-13^2) = 42.3 mm``, and the insert had stopped 7.8 mm
    short of the axis (with the pads' own thickness making up the rest).

    y is not the same problem and must not be treated as one: the fingers close
    symmetrically along y and therefore centre the body (a 10.5 mm offset still closed
    (0.0255, 0.0270) and lifted). x is; nothing centres the object along the approach.
    So the insert has to be a closed loop - measure, push in, measure again, and only
    then close.
    """
    skill = _skill()
    _start(skill)
    skill.align_burst(np.zeros((4, 4)), _hover_eef(), phase=SIDE_PHASE_LOWER)
    skill.align_burst(np.zeros((4, 4)), _mid_eef(), phase=SIDE_PHASE_DESCEND)
    skill.align_burst(np.zeros((4, 4)), _beside_eef(), phase=SIDE_PHASE_INSERT)
    short = _grip_eef(dx=-0.0078)
    result = skill.align_burst(np.zeros((4, 4)), short, phase=SIDE_PHASE_CLOSE)
    assert result.error is None, result.error
    path = _waypoints(result)
    assert np.all(path[:, 5] == 1.0), "closing 7.8 mm short catches the cup on a chord"
    assert result.auto_continue == {"phase": SIDE_PHASE_CLOSE}, "it has to measure again"
    assert float(path[-1, 0]) > float(short[0]) + 0.005, "it must push in, not back off"
    assert "CHORD" in result.note


def test_a_second_short_insert_refuses_rather_than_closing() -> None:
    """One correction is the arm; two means the aim or the object moved.

    Re-aiming is only honest while the miss is the thing being corrected - the insert is
    measured, so a single push lands. A second shortfall is not a depth problem any more,
    and closing on it would repeat run15 (a chord grip that squeezes the cup out), so the
    skill withdraws and says so instead.
    """
    skill = _skill()
    _start(skill)
    skill.align_burst(np.zeros((4, 4)), _hover_eef(), phase=SIDE_PHASE_LOWER)
    skill.align_burst(np.zeros((4, 4)), _mid_eef(), phase=SIDE_PHASE_DESCEND)
    skill.align_burst(np.zeros((4, 4)), _beside_eef(), phase=SIDE_PHASE_INSERT)
    short = _grip_eef(dx=-0.0078)
    # The arm also lands short of an x setpoint at grip height (run16: 7.8 mm, then 6.0
    # mm short of a setpoint 8 mm further in), so the loop is allowed two pushes. A miss
    # that survives both is no longer a depth problem.
    reaims = 0
    result = skill.align_burst(np.zeros((4, 4)), short, phase=SIDE_PHASE_CLOSE)
    while result.auto_continue is not None:
        assert np.all(_waypoints(result)[:, 5] == 1.0), "it closed on a short insert"
        reaims += 1
        assert reaims <= 3, "the insert loop did not give up"
        result = skill.align_burst(np.zeros((4, 4)), short, phase=SIDE_PHASE_CLOSE)
    assert reaims == 2, f"expected two re-aims, got {reaims}"
    assert "refusing to close" in result.note
    assert "withdrew" in result.note


def test_the_close_is_held_long_enough_for_the_pads_to_seat() -> None:
    """A one-step close hands the agent an open jaw and calls it a grip.

    run14 (2026-12-02) closed on the cup and the very next observation read a 59.2 mm
    gap on a 50 mm body - fingers 0.0296 of their 0.040 span, i.e. 4.6 mm of air per
    side, still a step and a half short of the wall. The chunk was ONE action and its
    note said "lifting is your next move", so the model lifted: the pads reached the
    cup while rising, cammed it over toward +y, and 28 of 34 parcels ended on the
    table. The fingers travel the 40 mm at the joint's 0.2 m/s limit (contact ~2
    steps at the 0.05 s control rate, the squeeze a few more), and the probe has
    always closed and held 40 steps before lifting - which is why a probe grasp lifts
    and this one did not. So the close must be a HELD pose, long enough to seat.
    """
    skill = _skill()
    _start(skill)
    skill.align_burst(np.zeros((4, 4)), _hover_eef(), phase=SIDE_PHASE_LOWER)
    skill.align_burst(np.zeros((4, 4)), _mid_eef(), phase=SIDE_PHASE_DESCEND)
    skill.align_burst(np.zeros((4, 4)), _beside_eef(), phase=SIDE_PHASE_INSERT)
    result = skill.align_burst(np.zeros((4, 4)), _grip_eef(dy=0.001), phase=SIDE_PHASE_CLOSE)
    path = _waypoints(result)
    assert path.shape[0] == _SIDE_CLOSE_SETTLE_STEPS
    # 0.2 m/s over the 40 mm of finger travel is 4 control steps at 0.05 s; a seat
    # needs contact plus a settle, so anything under 8 steps is the run14 failure.
    assert path.shape[0] >= 8, "the pads cannot reach a 50 mm body and seat in one step"
    # A seat, not a move: every held step is the same pose with the jaws shut.
    assert np.ptp(path[:, :5], axis=0).max() < 1e-9


def test_a_grip_that_arrived_off_centre_withdraws_instead_of_closing() -> None:
    """Closing past the jaw's capacity pushes the cup instead of gripping it.

    So the refusal is a retreat, jaws still open - the pads never close on it.
    """
    skill = _skill()
    _start(skill)
    skill.align_burst(np.zeros((4, 4)), _hover_eef(), phase=SIDE_PHASE_LOWER)
    skill.align_burst(np.zeros((4, 4)), _beside_eef(), phase=SIDE_PHASE_INSERT)
    off = _grip_eef(dy=_SIDE_GRIP_TOL + 0.018)
    result = skill.align_burst(np.zeros((4, 4)), off, phase=SIDE_PHASE_CLOSE)
    path = _waypoints(result)
    assert float(path[-1, 5]) == 1.0, "a refused close must leave the jaws open"
    assert float(path[-1, 0]) < _AIM_X - _SIDE_APPROACH_BACKOFF / 2, (
        "a refused close must withdraw arm-side, not stay inside the footprint"
    )
    assert abs(float(path[-1, 1]) - float(_AIM[1])) < 0.004
    assert "refusing to close" in result.note


def test_a_phase_without_a_grasp_in_progress_starts_nothing() -> None:
    """``phase`` is meant to come from ``auto_continue``, so a stray one must not move."""
    result = _skill().align_burst(np.zeros((4, 4)), _grip_eef(), phase=SIDE_PHASE_CLOSE)
    assert result.chunk is None
    assert result.error is not None and "no side grasp is in progress" in result.error


def test_a_vertical_grasp_stays_one_chunk() -> None:
    """The cube-stacking path: no pitch means no phase, no measurement, no chain."""
    result = _skill().align_burst(
        np.zeros((4, 4)),
        np.concatenate([_START, [1.0]]),
        grasp_height=float(_AIM[2]),
        blob=0,
    )
    assert result.error is None, result.error
    assert result.auto_continue is None
    assert float(_waypoints(result)[:, 2].min()) < 0.15, "a vertical grasp does descend"


def test_align_burst_shows_a_side_grasp_the_staged_hover_not_a_diagonal() -> None:
    """-1.25 is 0.32 rad off horizontal and still has to get the staged burst.

    run6 (2026-11-27) hit the gap: the *tool* only used the staged burst within
    0.25 rad of -pi/2, so a -1.25 request fell through to a straight diagonal and
    folded the wrist inside the grasp column - 148 steps, pitch 0.43 rad short,
    x 9 cm past the cup, jaws never closed. The regime split is now "off vertical
    by more than 45 deg", so the hover must sit arm-side of the aim, not on it.
    """
    path = _waypoints(_start(_skill()))
    hover = path[-1]
    assert float(hover[0]) < _AIM_X - 0.05, (
        f"hover at x={hover[0]:.3f}, only {(_AIM_X - hover[0]) * 1000:.0f} mm arm-side of "
        f"the aim {_AIM_X:.3f}: this is not the staged hover"
    )
    assert abs(float(hover[4]) - float(_AIM[4])) < 1e-6, "the hover must complete the turn"
