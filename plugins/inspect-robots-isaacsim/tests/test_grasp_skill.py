"""Tests for the LLM-callable visual-servo grasp skill (no Isaac Sim needed)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from inspect_robots.tools import ToolLibrary
from inspect_robots.types import Observation
from inspect_robots_isaacsim.grasp_skill import (
    SIDE_GRIP_PITCH,
    SIDE_PHASE_CLOSE,
    SIDE_PHASE_DESCEND,
    SIDE_PHASE_INSERT,
    SIDE_PHASE_LOWER,
    ServoGraspSkill,
    grasp_target,
    servo_burst,
    servo_grasp_tool,
    set_roi_tool,
)
from inspect_robots_isaacsim.object_perception import ObjectPerception, object_metrics
from inspect_robots_isaacsim.rgbd_perception import CameraCalibration
from inspect_robots_isaacsim.visual_servo import ServoConfig


def _box_cloud() -> np.ndarray:
    xs = np.arange(0.47, 0.5301, 0.005)
    ys = np.arange(-0.02, 0.0201, 0.005)
    zs = np.arange(0.0, 0.1001, 0.005)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    return np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])


def _cylinder_cloud() -> np.ndarray:
    theta = np.linspace(0, 2 * math.pi, 48, endpoint=False)
    rr, tt = np.meshgrid(np.linspace(0.0, 0.03, 8), theta, indexing="ij")
    return np.column_stack(
        [0.5 + (rr * np.cos(tt)).ravel(), (rr * np.sin(tt)).ravel(), np.full(rr.size, 0.10)]
    )


def _calibration() -> CameraCalibration:
    return CameraCalibration(
        fx=500.0,
        fy=500.0,
        cx=64.0,
        cy=64.0,
        rotation=np.diag([1.0, -1.0, -1.0]),
        translation=np.array([0.5, 0.0, 1.0]),
    )


def _depth_with_object() -> np.ndarray:
    depth = np.full((128, 128), 1.0)
    depth[44:84, 44:84] = 0.9
    return depth


def _skill() -> ServoGraspSkill:
    return ServoGraspSkill(ObjectPerception(_calibration(), table_z=0.0))


def test_grasp_target_tracks_centroid_and_yaw() -> None:
    est = object_metrics(_box_cloud(), area_px=1000)
    target = grasp_target(est, grasp_height=0.05)
    assert abs(target[0] - 0.5) < 1e-6
    assert abs(target[2] - 0.05) < 1e-6
    assert abs(target[3] - est.yaw) < 1e-6


def test_grasp_target_holds_yaw_for_round_footprint() -> None:
    est = object_metrics(_cylinder_cloud(), area_px=1000)
    assert est.roundish
    assert grasp_target(est, default_yaw=0.0)[3] == 0.0


def test_grasp_target_yaw_override_beats_footprint_logic() -> None:
    # A box has a meaningful footprint yaw; an override must win over it,
    # and over the roundish default too.
    box = object_metrics(_box_cloud(), area_px=1000)
    assert grasp_target(box, 0.05, yaw_override=1.57)[3] == pytest.approx(1.57)
    cyl = object_metrics(_cylinder_cloud(), area_px=1000)
    assert grasp_target(cyl, default_yaw=0.0, yaw_override=-1.57)[3] == pytest.approx(-1.57)


def test_grasp_target_can_request_a_horizontal_pitch() -> None:
    est = object_metrics(_cylinder_cloud(), area_px=1000)
    assert grasp_target(est, grasp_height=0.06).shape == (4,)
    target = grasp_target(est, grasp_height=0.06, pitch_override=math.pi / 2)
    assert target.shape == (5,)
    assert target[4] == pytest.approx(math.pi / 2)


def test_align_burst_applies_grasp_yaw_override() -> None:
    eef = np.array([0.45, 0.0, 0.12, 0.0, 1.0])
    result = _skill().align_burst(_depth_with_object(), eef, grasp_height=0.05, grasp_yaw=1.57)
    assert result.error is None
    assert result.target is not None
    # the burst stops inside the servo convergence tolerance, not exactly on it
    assert float(result.target[3]) == pytest.approx(1.57, abs=0.01)
    assert "commanded override" in result.note


def test_align_burst_servos_to_explicit_pitch() -> None:
    eef = np.array([0.45, 0.0, 0.12, 0.0, 0.0, 1.0])
    result = _skill().align_burst(
        _depth_with_object(), eef, grasp_height=0.06, grasp_pitch=math.pi / 2
    )
    assert result.error is None
    assert result.target is not None
    assert float(result.target[4]) == pytest.approx(math.pi / 2, abs=0.03)
    assert result.target[5] == 1.0
    assert "pitch=+1.571 rad" in result.note
    # A side grasp rotates only after reaching hover height. Lowering the upright
    # hand onto the rim is the collision this staged path avoids.
    chunk = result.chunk
    assert chunk is not None
    tilt_start = next(i for i, action in enumerate(chunk.actions) if abs(action.data[4]) > 0.03)
    tilt_end = next(i for i, action in enumerate(chunk.actions) if action.data[4] > 1.54)
    assert all(float(action.data[4]) <= 0.03 for action in chunk.actions[:tilt_start])
    assert min(float(action.data[2]) for action in chunk.actions[tilt_start:tilt_end]) >= 0.231
    assert all(float(action.data[5]) == 1.0 for action in chunk.actions)


def test_align_burst_servos_to_negative_horizontal_pitch() -> None:
    eef = np.array([0.62, 0.0, 0.12, 0.0, 0.0, 1.0])
    result = _skill().align_burst(
        _depth_with_object(), eef, grasp_height=0.06, grasp_pitch=-math.pi / 2
    )
    assert result.error is None
    assert result.target is not None
    assert float(result.target[4]) == pytest.approx(-math.pi / 2, abs=0.03)
    assert "pitch=-1.571 rad" in result.note
    chunk = result.chunk
    assert chunk is not None
    tilt_start = next(i for i, action in enumerate(chunk.actions) if abs(action.data[4]) > 0.03)
    tilt_end = next(i for i, action in enumerate(chunk.actions) if action.data[4] < -1.54)
    assert all(abs(float(action.data[4])) <= 0.03 for action in chunk.actions[:tilt_start])
    assert min(float(action.data[2]) for action in chunk.actions[tilt_start:tilt_end]) >= 0.231
    assert all(float(action.data[5]) == 1.0 for action in chunk.actions)


def test_side_burst_turns_in_a_clear_lateral_column() -> None:
    """The horizontal wrist has to rotate off the props' column, on the -y side.

    Turning to pitch=-pi/2 straight above the cup stalls the differential IK near
    -1.00 rad and drags the readback out past the workspace edge: the real servo
    burst ended at ``eef=[0.7665, -0.0031, 0.1145, ..., -1.0492]`` for a commanded
    ``x=0.6436``, closing on empty air 90 mm from the cup (``v4_prod_servo.log``).
    Adding the probe's inter-stage settles to that same geometry fails identically
    (``w1_prod_geom_settle.log``) and raising the hover instead of stepping aside
    only gets to -1.31 (``w2_high_only.log``), so the fix is the column: 0.30 m
    aside converges to -1.5706 and the grasp holds (``w3_side_only.log``, and
    ``v9_servo_nodwell.log`` on the tool path at a 48.8 mm gap, cup up to 0.164 m).
    """
    eef = np.array([0.62, 0.0, 0.12, 0.0, 0.0, 1.0])
    skill = _skill()
    result = skill.align_burst(
        _depth_with_object(), eef, grasp_height=0.06, grasp_pitch=-math.pi / 2
    )
    assert result.error is None
    assert result.target is not None
    chunk = result.chunk
    assert chunk is not None
    target_y = float(result.target[1])
    turning = [a for a in chunk.actions if 0.03 < abs(float(a.data[4])) < 1.54]
    assert turning, "the burst never ramped the pitch"
    assert min(abs(float(a.data[1]) - target_y) for a in turning) >= 0.2, (
        "the wrist is asked to fold inside the column it has to grasp in"
    )
    # The clear side is fixed, not read off the centroid: 0.4 mm of depth noise put
    # the whole detour on +y, where the arm parks 36 mm long with 0.31 rad of yaw
    # and no amount of dwell helps (``v6_prod_servo_dwell.log``).
    assert all(float(a.data[1]) < target_y for a in turning)
    # This chunk is the HOVER phase and stops at hover height: the rest of the
    # approach is chained, each phase measured at the pose the previous one left.
    # Hover is a RISE above the grasp height, not a world z: 0.06 + 0.173 here, and
    # 0.077 + 0.173 = 0.250 on the task's cup, so the production path is unchanged.
    # A fixed 0.25 would stage the turn below the rim of any taller vessel.
    assert float(chunk.actions[-1].data[2]) == pytest.approx(0.233, abs=0.002)
    assert result.auto_continue == {"phase": SIDE_PHASE_LOWER}
    # Phase two drops to the half-way checkpoint, phase three finishes the descent
    # to grip height - both one backoff arm-side, so still clear of the cup. Only
    # phase four enters the column.
    half = skill.align_burst(
        _depth_with_object(),
        np.asarray(result.target, dtype=np.float64),
        phase=SIDE_PHASE_LOWER,
    )
    assert half.error is None, half.error
    checkpoint = half.chunk.actions[-1].data
    assert float(checkpoint[2]) == pytest.approx(0.147, abs=0.005)
    assert float(checkpoint[1]) == pytest.approx(target_y, abs=0.003)
    assert float(checkpoint[0]) == pytest.approx(float(result.target[0]), abs=0.003)
    assert half.auto_continue == {"phase": SIDE_PHASE_DESCEND}
    lowered = skill.align_burst(
        _depth_with_object(),
        np.asarray(checkpoint, dtype=np.float64),
        phase=SIDE_PHASE_DESCEND,
    )
    assert lowered.error is None, lowered.error
    beside = lowered.chunk.actions[-1].data
    assert float(beside[2]) == pytest.approx(0.06, abs=0.003)
    assert float(beside[1]) == pytest.approx(target_y, abs=0.003)
    # Directly below hover: same backoff x, grip height, so the pads are still
    # arm-side of the cup and the turn is done before it enters the column.
    assert float(beside[0]) == pytest.approx(float(result.target[0]), abs=0.003)
    assert lowered.auto_continue == {"phase": SIDE_PHASE_INSERT}
    inserted = skill.align_burst(
        _depth_with_object(),
        np.asarray(beside, dtype=np.float64),
        phase=SIDE_PHASE_INSERT,
    )
    assert inserted.error is None, inserted.error
    landed = inserted.chunk.actions[-1].data
    assert float(landed[0]) > float(beside[0]) + 0.05, "the insert is the move into the column"
    assert float(landed[1]) == pytest.approx(target_y, abs=0.003)
    assert float(landed[2]) == pytest.approx(0.06, abs=0.003)
    assert abs(float(landed[4])) > 1.54
    assert inserted.auto_continue == {"phase": SIDE_PHASE_CLOSE}


def test_servo_burst_converges_and_is_nonempty() -> None:
    eef = np.array([0.45, 0.0, 0.12, 0.0, 1.0])
    target = np.array([0.5, 0.0, 0.05, 0.0])
    waypoints = servo_burst(eef, target, ServoConfig(max_steps=300))
    assert len(waypoints) >= 1
    assert np.max(np.abs(waypoints[-1][:3] - target[:3])) <= 0.002 + 1e-9


def test_servo_burst_holds_when_already_aligned() -> None:
    eef = np.array([0.5, 0.0, 0.05, 0.0, 1.0])
    waypoints = servo_burst(eef, np.array([0.5, 0.0, 0.05, 0.0]))
    assert len(waypoints) == 1


def test_align_burst_returns_a_chunk() -> None:
    eef = np.array([0.45, 0.0, 0.12, 0.0, 1.0])
    result = _skill().align_burst(_depth_with_object(), eef, grasp_height=0.05)
    assert result.error is None
    assert result.chunk is not None
    assert len(result.chunk) >= 1
    assert "servo_grasp" in result.note


def test_align_burst_errors_when_no_object() -> None:
    eef = np.array([0.45, 0.0, 0.12, 0.0, 1.0])
    result = _skill().align_burst(np.full((128, 128), 1.0), eef)
    assert result.error is not None
    assert result.chunk is None


def test_tool_schema_and_library_execute() -> None:
    skill = _skill()
    depth = _depth_with_object()

    def run(args: dict[str, Any], obs: Observation) -> Any:
        return skill.align_burst(
            depth,
            np.asarray(obs.state["eef"], dtype=np.float64),
            blob=int(args.get("blob") or 0),
            approach=args.get("approach"),
        )

    library = ToolLibrary([servo_grasp_tool(run)])
    assert "servo_grasp" in library
    # The model picks a strategy; it never hands over a wrist angle or a height.
    assert set(library.schemas()[0]["function"]["parameters"]["properties"]) == {
        "approach",
        "blob",
        "note",
    }
    obs = Observation(state={"eef": np.array([0.45, 0.0, 0.12, 0.0, 0.0, 1.0])})
    result = library.execute(
        "servo_grasp",
        '{"note":"side grasp","approach":"side","blob":0}',
        obs,
    )
    assert result.error is None
    assert result.target is not None and result.target.shape == (6,)
    assert float(result.target[4]) == pytest.approx(SIDE_GRIP_PITCH)


def test_set_roi_tool_shape_and_execute() -> None:
    seen: list[tuple[float, float, float, float]] = []

    def fake(window: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        seen.append(window)
        return window

    tool = set_roi_tool(lambda args, obs: _roi_result(args, obs, fake))
    schema = tool.schema["function"]
    assert schema["name"] == "set_roi"
    assert set(schema["parameters"]["properties"]) == {"x_min", "x_max", "y_min", "y_max", "note"}
    library = ToolLibrary([tool])
    result = library.execute(
        "set_roi",
        '{"x_min":0.4,"x_max":0.7,"y_min":-0.1,"y_max":0.1,"note":"frame"}',
        Observation(),
    )
    assert result.error is None
    assert "0.400" in result.note
    assert seen == [(0.4, 0.7, -0.1, 0.1)]


def _roi_result(args: dict[str, Any], obs: Observation, fake: Any) -> Any:
    from inspect_robots.tools import ToolResult

    try:
        window = (
            float(args["x_min"]),
            float(args["x_max"]),
            float(args["y_min"]),
            float(args["y_max"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        return ToolResult(error=f"set_roi: bad args ({exc!r})")
    applied = fake(window)
    return ToolResult(note=f"set_roi: search window -> x {applied[0]:.3f}-{applied[1]:.3f}")


def _two_blob_depth() -> np.ndarray:
    """Near-zero (table-relative) depth patches: a big blob left, a small one right."""
    depth = np.full((128, 128), 1.0)
    depth[44:84, 44:74] = 0.9  # blob 0 (largest area)
    depth[40:50, 90:100] = 0.9  # blob 1 (smaller, image-right -> larger y)
    return depth


def test_align_burst_selects_the_numbered_blob() -> None:
    eef = np.array([0.45, 0.0, 0.12, 0.0, 1.0])
    skill = _skill()
    depth = _two_blob_depth()
    r0 = skill.align_burst(depth, eef, grasp_height=0.05)
    r1 = skill.align_burst(depth, eef, grasp_height=0.05, blob=1)
    assert r0.error is None and r1.error is None
    assert r0.target is not None and r1.target is not None
    # The two calls align to different centroids; blob 1 sits at larger y
    # (the burst lags short of full convergence, so test the direction only).
    assert float(r1.target[1]) > float(r0.target[1]) + 0.02
    assert "object[1]" in r1.note and "object[0]" in r0.note
    # An index past this frame's enumeration is refused with a readable error.
    r_bad = skill.align_burst(depth, eef, grasp_height=0.05, blob=5)
    assert r_bad.error is not None and "blob[5]" in r_bad.error
