"""The frozen asset: every number a grasp depends on, pinned in one place.

The rest of the r1 tests check *relationships* - that the closure mapping is
monotonic, that the mounts point forwards, that the block starts off the card.
This file checks the *values*, because the expensive failures in this project
have all been a value drifting rather than a relation breaking:

* the left wrist mount was, for several sessions, a verbatim copy of the right
  one (it rendered a close-up of white plastic and nobody noticed, because the
  only test asked whether the quaternion was a proper rotation);
* the camera intrinsics were written out in three scripts, so a camera fitted
  at one focal length could be replayed at another and the image would still
  "look fine" - an image only ever sees f/d;
* the left gripper's two fingers were authored at the same offset, so the jaw
  rendered as one blob and a month of mount fitting had a flat cost surface.

So: pin the numbers, and pin that there is only one copy of them. Changing a
value here is a deliberate act that has to be recorded in ``handoff.md`` and,
if it moves a camera, re-verified with ``scripts/scene_r1_cube.py``.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from inspect_robots_isaacsim.robots import r1
from inspect_robots_isaacsim.robots.workspace import BLOCK_EDGE, Workspace

#: ``name -> (parent body, mount translation in metres, mount rotation xyzw)``.
#: The translation is the fitted/placed value; the rotation is in the ROS
#: optical convention (+z along the view axis), which is what
#: :func:`r1.camera_pose` consumes before applying ``LINK_TO_USD_CAMERA``.
FROZEN_MOUNTS = {
    "left_rgb": (
        "l_gripper_base_link",
        (-0.010000, -0.038000, 0.100000),
        (0.179941, 0.398581, 0.819651, 0.370036),
    ),
    "right_rgb": (
        "r_gripper_base_link",
        (-0.053003, -0.072353, 0.098280),
        (-0.518408, 0.126153, -0.227682, 0.814555),
    ),
    "breast_rgb": (
        "waist_tilt_link",
        (-0.239503, -0.120782, -0.000633),
        (0.463008, 0.561126, -0.420494, 0.542168),
    ),
}


def test_the_camera_mounts_are_the_frozen_values() -> None:
    """Six decimals, per component: this is a snapshot, not a tolerance."""
    assert set(r1.CAMERA_MOUNTS) == set(FROZEN_MOUNTS)
    for name, (body, pos, quat) in FROZEN_MOUNTS.items():
        got_body, got_pos, got_quat = r1.CAMERA_MOUNTS[name]
        assert got_body == body, name
        assert np.allclose(got_pos, pos, atol=5e-7), (name, got_pos)
        assert np.allclose(got_quat, quat, atol=5e-7), (name, got_quat)


def test_every_mount_sits_inside_the_gripper_envelope() -> None:
    """A mount further out than this is a typo, not a design.

    The gripper is ~150 mm from the flange to the pad tips, so a camera more
    than 300 mm from its parent link origin cannot be bolted to it. The chest
    mount is the loosest (268 mm off ``waist_tilt_link``, because that link's
    origin is at the tilt axis rather than at the camera).
    """
    for name, (_, pos, _) in r1.CAMERA_MOUNTS.items():
        d = float(np.linalg.norm(np.asarray(pos)))
        assert 0.02 < d < 0.30, (name, d)


def test_the_cameras_share_one_intrinsic_pair() -> None:
    """f and the aperture only matter as a ratio; both must be the pinned pair."""
    assert (r1.CAMERA_WIDTH, r1.CAMERA_HEIGHT) == (640, 480)
    assert r1.CAMERA_FOCAL_LENGTH == 2.02
    assert r1.CAMERA_HORIZONTAL_APERTURE == 3.84


def test_the_horizontal_field_of_view_is_the_urdf_figure() -> None:
    """87 degrees, i.e. the URDF's ``horizontal_fov = 1.518 rad``.

    The recordings measure out at 63 degrees (f = 505 px, see r1.py), which is
    an open question recorded in handoff.md sections 53 and 56. Whichever way
    that resolves, the scene has to render *one* number - and while the mounts
    are the ones fitted at 337 px, this is that number.
    """
    fov = 2.0 * np.arctan(r1.CAMERA_HORIZONTAL_APERTURE / (2.0 * r1.CAMERA_FOCAL_LENGTH))
    assert np.degrees(fov) == pytest.approx(87.0, abs=0.5)


def test_the_intrinsics_are_not_copied_into_scripts() -> None:
    """Every scene has to build through :func:`r1.camera_spawn_cfg`.

    Three copies of ``2.02 / 3.84`` is how a mount fitted in one script gets
    replayed in another at a different scale: the picture looks plausible and
    the geometry is 1.5x off. ``r1.py`` is the only file allowed to name them.
    """
    root = Path(__file__).resolve().parents[1]
    offenders = []
    for folder in ("src", "scripts"):
        for path in sorted((root / folder).rglob("*.py")):
            if path.name == "r1.py":
                continue
            text = path.read_text(encoding="utf-8")
            if "2.02" in text and "3.84" in text:
                offenders.append(str(path.relative_to(root)))
    assert offenders == []


def test_the_workspace_numbers_are_the_measured_ones() -> None:
    """Table, card and block, in one dataclass.

    Repeating the contract from ``test_r1_robot.py`` on purpose: those tests
    describe *why* the numbers are what they are, this one is the snapshot that
    fails loudly the moment somebody nudges one.
    """
    ws = Workspace()
    assert ws.table_top_z == pytest.approx(0.867)
    assert ws.paper_size == pytest.approx((0.105, 0.148))  # A6, long side across
    assert ws.paper_xy == pytest.approx((0.610, 0.010))
    assert ws.block_xy == pytest.approx((0.587, -0.184))
    assert BLOCK_EDGE == 0.020


def test_the_block_starts_clear_of_the_card() -> None:
    """The task is to put it *onto* the card, so the start must be off it.

    Edge-to-edge in the ground plane: the card's nearest corner to the block.
    A regression here means the grasp script would be asked to flip something
    that is already placed.
    """
    ws = Workspace()
    dx = abs(ws.block_xy[0] - ws.paper_xy[0]) - ws.paper_size[0] / 2.0 - BLOCK_EDGE / 2.0
    dy = abs(ws.block_xy[1] - ws.paper_xy[1]) - ws.paper_size[1] / 2.0 - BLOCK_EDGE / 2.0
    gap = max(dx, dy)  # separated along at least one axis
    assert gap > 0.005, gap


def test_the_fingertip_collision_boxes_stay_out_of_the_render() -> None:
    """Collision prims at the default purpose get drawn, in default grey.

    The fingertip cubes are the only geometry this repo authors itself, and the
    first version left them at the default purpose: every wrist-view frame then
    showed a dark grey block beside each finger, which read as an unknown part
    rather than as collision geometry (handoff.md section 60). ``guide`` is also
    what the vendor asset does with its own collision prims, and it does not
    touch physics - collision comes from ``PhysicsCollisionAPI``.

    Both arms carry one now, so each name must appear exactly twice: a single
    hit means the left jaw silently fell back to the vendor's convex hull, which
    is the 49 mm-against-39 mm asymmetry this file also guards.
    """
    root = Path(__file__).resolve().parents[1]
    text = (root / "assets/robots/r1/usd/r1_sim/payloads/base.usda").read_text(encoding="utf-8")
    for name in ("left_finger_link_1", "right_finger_link_1"):
        hits = [m.start() for m in re.finditer(f'def Cube "{name}"', text)]
        assert len(hits) == 2, f"{name} appears {len(hits)}x, expected one per arm"
        for start in hits:
            block = text[start : text.index("}", start)]
            assert 'purpose = "guide"' in block, f"{name} would be rendered"
            assert "PhysicsCollisionAPI" in block, f"{name} would not collide"


def test_the_fingertip_box_is_the_measured_tip_not_the_whole_pad() -> None:
    """43 mm is the pad root's width, and using it here faked every grasp.

    The collision box used to be 43 x 30 mm because that is the pad's overall
    footprint - but the footprint belongs to the root at z 0..8. At the
    fingertip the pad measures 17.5 x 21.6 mm, so the fat box stood 24 mm
    inside each pad: the jaws closed on the block through an invisible wall
    while the real pads were still in the air, which is the gap in the wrist
    views (handoff.md sections 67-68).

    The box and ``FINGER_TRAVEL`` have to move together - the fat box was also
    what limited the jaw to the real 30-40 mm opening, so narrowing it alone
    let the simulation open to 83 mm.
    """
    root = Path(__file__).resolve().parents[1]
    text = (root / "assets/robots/r1/usd/r1_sim/payloads/base.usda").read_text(encoding="utf-8")
    expected = {
        "left_finger_link_1": (-0.016985, 0.0005),
        "right_finger_link_1": (-0.0005, 0.016985),
    }
    for name, (lo, hi) in expected.items():
        hits = [m.start() for m in re.finditer(f'def Cube "{name}"', text)]
        assert hits, f"{name} is missing"
        for start in hits:
            block = text[start : text.index("}", start)]
            scale = re.search(r"double3 xformOp:scale = \(([-0-9.e]+),", block)
            move = re.search(r"double3 xformOp:translate = \(([-0-9.e]+),", block)
            assert scale and move, f"{name} has no authored scale/translate"
            half = float(scale.group(1)) / 2.0
            centre = float(move.group(1))
            assert centre - half == pytest.approx(lo, abs=1e-6), f"{name} x span moved"
            assert centre + half == pytest.approx(hi, abs=1e-6), f"{name} x span moved"


def test_both_jaws_open_to_the_same_width() -> None:
    """The right jaw is the reference; the left one has to match it.

    The right jaw is the only one measured against the real gripper (a 30 mm
    cube goes in, a 40 mm one does not), so its open pose - each finger at
    ``+-FINGER_TRAVEL`` - is the truth the left jaw is copied from. The left
    fingers used to be pinned at the vendor's ``+-0.05`` stop, which left that
    jaw 39 mm wider than the right one and showed up in the chest view.

    Pinning is only half of it: the left pads also still used the vendor's
    43 mm convex hull, whose inner face sits 24 mm from the link origin. Pinned
    at ``+-0.02`` those hulls would interpenetrate by 9 mm, so the fingertip
    box has to be there too - which is why both jaws now author one.
    """
    root = Path(__file__).resolve().parents[1]
    r1_src = (root / "src/inspect_robots_isaacsim/robots/r1.py").read_text(encoding="utf-8")
    travel = float(re.search(r"^FINGER_TRAVEL = ([-0-9.e]+)", r1_src, re.M).group(1))
    assert travel == pytest.approx(0.020), "the open pose below is written for 20 mm"

    base = (root / "assets/robots/r1/usd/r1_sim/payloads/base.usda").read_text(encoding="utf-8")
    for link, want in (("l_left_finger_link", -travel), ("l_right_finger_link", travel)):
        start = base.index(f'def Xform "{link}"')
        block = base[start : start + 1600]
        move = re.search(r"double3 xformOp:translate = \(([-0-9.e]+), 0, 0\.0895\)", block)
        assert move, f"{link} has no authored open pose"
        assert float(move.group(1)) == pytest.approx(want, abs=1e-9), (
            f"{link} sits at {move.group(1)} but the right jaw opens at {want:+}"
        )

    phys = (root / "assets/robots/r1/usd/r1_sim/payloads/Physics/physics.usda").read_text(
        encoding="utf-8"
    )
    for joint, want in (("l_left_finger_joint", -travel), ("l_right_finger_joint", travel)):
        start = phys.index(f'def PhysicsFixedJoint "{joint}"')
        block = phys[start : start + 2600]
        anchor = re.search(r"point3f physics:localPos0 = \(([-0-9.e]+), 0, 0\.0895\)", block)
        assert anchor, f"{joint} has no anchor"
        assert float(anchor.group(1)) == pytest.approx(want, abs=1e-9), (
            f"{joint} anchors at {anchor.group(1)} but base.usda puts the link at {want:+}"
        )
