"""Tests for the r1 description: the numbers, not the simulator.

These run without Isaac. They pin the three things that would otherwise be
rediscovered the slow way - that every joint is accounted for, that the gripper
mapping is the dataset's convention, and that the calibrated camera mounts come
out as a sensible camera pose rather than a mirrored one.
"""

from __future__ import annotations

import numpy as np
import pytest

from inspect_robots_isaacsim.robots import r1


def test_the_start_pose_covers_every_joint() -> None:
    """A joint missing here is a joint that silently stays at zero."""
    expected = {
        *r1.RIGHT_ARM_JOINTS,
        *r1.LEFT_ARM_JOINTS,
        *r1.WAIST_JOINTS,
        *r1.FINGER_JOINTS,
    }
    assert set(r1.START_POSE) == expected
    assert len(r1.START_POSE) == 18  # 7 + 7 + 2 waist + 2 fingers


def test_the_right_arm_is_all_seven_joints() -> None:
    """j12 included: the demonstration data leaves it fixed, the robot does not."""
    assert tuple(f"j{i}" for i in range(8, 15)) == r1.RIGHT_ARM_JOINTS
    assert "j12" in r1.RIGHT_ARM_JOINTS


def test_the_arms_do_not_share_a_joint() -> None:
    """An overlap would have one actuator fighting the other."""
    assert not set(r1.RIGHT_ARM_JOINTS) & set(r1.LEFT_ARM_JOINTS)


def test_closure_endpoints_and_symmetry() -> None:
    """0 is wide open, 1 is closed, and the jaw closes on its own centreline."""
    left, right = r1.closure_to_fingers(r1.CLOSURE_OPEN)
    assert left == pytest.approx(-r1.FINGER_TRAVEL)
    assert right == pytest.approx(r1.FINGER_TRAVEL)

    left, right = r1.closure_to_fingers(r1.CLOSURE_CLOSED)
    assert left == pytest.approx(0.0)
    assert right == pytest.approx(0.0)

    for c in np.linspace(0.0, 1.0, 11):
        left, right = r1.closure_to_fingers(c)
        assert left == pytest.approx(-right), "equal and opposite keeps the grasp centred"


def test_closure_round_trips() -> None:
    for c in np.linspace(0.0, 1.0, 11):
        left, right = r1.closure_to_fingers(c)
        assert r1.fingers_to_closure(left, right) == pytest.approx(c)


def test_closure_is_clamped_not_extrapolated() -> None:
    assert r1.closure_to_fingers(-1.0) == r1.closure_to_fingers(0.0)
    assert r1.closure_to_fingers(2.0) == r1.closure_to_fingers(1.0)


def test_the_pad_gap_matches_what_was_measured() -> None:
    """The 17.5 mm fingertip section, not the whole 43 mm pad.

    The pads used to be 43 mm boxes, which ate 51.7 mm of the stroke and left
    35 mm of opening; the real fingertip is 17.5 mm wide, so the vendor's own
    20 mm travel now opens the jaw to 36.3 mm. If someone edits FINGER_TRAVEL
    or PAD_OVERLAP the curve moves with it and this goes red.
    """
    measured = {0.0: 0.0363, 0.25: 0.0263, 0.5: 0.0163, 0.75: 0.0063}
    for closure, gap in measured.items():
        assert r1.pad_gap(closure) == pytest.approx(gap, abs=1e-4)
    assert r1.pad_gap(r1.CLOSURE_OPEN) > 0.020, "the 20 mm block has to fit between the pads"


def test_the_jaw_reproduces_the_bench_test_of_the_real_gripper() -> None:
    """30 mm cube in, 40 mm cube out: the operator's own test of the jaw.

    This is the cheapest sim2real check there is, and the one that catches a
    jaw that has drifted wider than the hardware. It is exactly what the fat
    collision box broke: with 43 mm pads the 35 mm opening came from
    ``PAD_OVERLAP`` rather than from the pads, so narrowing the box without
    re-deriving the travel opened the jaw to 83 mm and the simulation started
    out-grasping the real robot (handoff.md section 68).
    """
    opening = r1.pad_gap(r1.CLOSURE_OPEN)
    assert 0.030 < opening < 0.040, (
        f"opening {opening * 1000:.1f} mm: the real jaw takes a 30 mm cube and "
        "refuses a 40 mm one, so the simulation has to sit in the same band"
    )


def test_the_camera_mounts_are_the_three_streams() -> None:
    assert set(r1.CAMERA_MOUNTS) == set(r1.CAMERAS)


def test_every_camera_hangs_off_a_body_that_exists() -> None:
    """The calibration names links; a typo would spawn the camera at the origin."""
    usd = r1.USD_PATH.parent / "payloads/base.usda"
    if not usd.is_file():
        pytest.skip(f"r1 asset not present at {usd}")
    text = usd.read_text(encoding="utf-8")
    for name, (parent, _, _) in r1.CAMERA_MOUNTS.items():
        assert f'"{parent}"' in text, f"{name} is mounted on {parent}, which is not in the asset"


@pytest.mark.parametrize("name", sorted(r1.CAMERA_MOUNTS))
def test_camera_pose_is_a_proper_rotation_looking_forward(name: str) -> None:
    """The mount is a ROS optical frame; the camera must come out aiming right.

    Optical frames are x-right / y-down / z-forward, while a USD camera looks
    along -Z with +Y up - so the view axis maps to +z and "up" maps to -y.
    Composing with the wrong convention still yields a valid quaternion and a
    perfectly plausible picture 90 degrees off, which is exactly what happened:
    the wrist cameras looked sideways at the robot's own arm.
    """
    _, _, mount_quat = r1.CAMERA_MOUNTS[name]
    _, quat = r1.camera_pose(name)
    rot = r1.quat_to_matrix(np.asarray(quat))
    assert np.linalg.det(rot) == pytest.approx(1.0), "proper rotation, not a reflection"

    mount_rot = r1.quat_to_matrix(np.asarray(mount_quat))
    view = -rot[:, 2]  # a USD camera looks down its own -Z
    assert np.allclose(view, mount_rot @ np.array([0.0, 0.0, 1.0])), "view along optical +z"
    up = rot[:, 1]
    assert np.allclose(up, mount_rot @ np.array([0.0, -1.0, 0.0])), "optical -y is up"


def test_quaternion_helpers_round_trip() -> None:
    """The camera composition leans on these two, so they get their own check."""
    for quat in (
        (0.0, 0.0, 0.0, 1.0),
        (0.0, 0.0, 1.0, 0.0),
        (0.5, 0.5, 0.5, 0.5),
        tuple(np.asarray(r1.CAMERA_MOUNTS["left_rgb"][2])),
    ):
        q = np.asarray(quat, dtype=np.float64)
        assert np.allclose(r1.matrix_to_quat(r1.quat_to_matrix(q)), q, atol=1e-9) or np.allclose(
            r1.matrix_to_quat(r1.quat_to_matrix(q)), -q, atol=1e-9
        )


def test_quat_mul_agrees_with_matrices() -> None:
    a = np.asarray(r1.CAMERA_MOUNTS["right_rgb"][2])
    b = np.asarray(r1.CAMERA_MOUNTS["breast_rgb"][2])
    assert np.allclose(
        r1.quat_to_matrix(r1.quat_mul(a, b)),
        r1.quat_to_matrix(a) @ r1.quat_to_matrix(b),
        atol=1e-9,
    )


# --------------------------------------------------------------------------- #
# The workspace the demonstrations were recorded on
# --------------------------------------------------------------------------- #


def test_the_block_starts_off_the_card() -> None:
    """The task is to flip it *onto* the card, so it cannot start on top of it."""
    from inspect_robots_isaacsim.robots.workspace import Workspace

    ws = Workspace()
    cx, cy = ws.paper_xy
    hx, hy = ws.paper_size[0] / 2, ws.paper_size[1] / 2
    bx, by = ws.block_xy
    outside = abs(bx - cx) > hx or abs(by - cy) > hy
    assert outside, (
        f"block at {(bx, by)} is inside the card "
        f"({cx - hx:.3f}..{cx + hx:.3f} x {cy - hy:.3f}..{cy + hy:.3f})"
    )


def test_the_card_is_the_size_the_recordings_show() -> None:
    """A6, measured against the 20 mm block in the same view.

    The reference implementation's 300 x 210 mm sheet is 4x this area and fills
    the chest view; the recordings leave the block sitting on bare table more
    than a block-height away from the card's edge.
    """
    from inspect_robots_isaacsim.robots.workspace import Workspace

    ws = Workspace()
    longest, shortest = max(ws.paper_size), min(ws.paper_size)
    assert longest == pytest.approx(0.148, abs=0.01)
    assert shortest == pytest.approx(0.105, abs=0.01)
    dx = abs(ws.block_xy[0] - ws.paper_xy[0]) - ws.paper_size[0] / 2
    dy = abs(ws.block_xy[1] - ws.paper_xy[1]) - ws.paper_size[1] / 2
    gap = float(np.hypot(max(dx, 0.0), max(dy, 0.0)))
    # The recorded chest view leaves ~0.12 m centre-to-centre, i.e. ~35 mm of
    # bare table between the card edge and the 20 mm block. The old -0.184
    # block y was 0.195 m away and contradicted the video.
    assert gap > 0.03, f"the card's edge is only {gap * 1000:.0f} mm from the block"


def test_the_table_is_where_the_recorded_joints_put_it() -> None:
    """Median reach of 40 recorded grasps: jaw centre 0.877, block 10 mm tall."""
    from inspect_robots_isaacsim.robots.workspace import Workspace

    ws = Workspace()
    assert ws.table_top_z == pytest.approx(0.867, abs=0.005)
    assert ws.block_rest_z() == pytest.approx(0.877, abs=0.005)
