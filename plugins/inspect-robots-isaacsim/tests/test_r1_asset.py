"""Guards on the vendored r1 asset that text alone can answer.

The r1 tree is copied from lerobot and then hand-patched, which is exactly the
kind of thing a re-copy silently undoes. These tests read the files and check
three properties, so a bad copy shows up in `pytest` instead of in a simulator
run twenty minutes later:

  * the copy is intact - every file still hashes to what `MANIFEST.md5` says,
    and nothing has been added or dropped;
  * the jaw opens wide enough to fit the task's block between the pads;
  * the two fingers are mirror images about the gripper's centreline, otherwise
    the jaw would walk sideways while closing and the TCP would move with it.

The jaw numbers come from `scripts/probe_r1.py` (2026-12-03, headless, PhysX):
the right jaw's pad gap grows 1:1 with the commanded stroke and sits at
`stroke - PAD_OVERLAP`. The overlap was 51.7 mm while the collision body was the
whole 43 mm pad; it is now the measured 17.5 mm fingertip section, so the
constant dropped to 3.7 mm. That 3.7 is derived rather than swept - re-run the
probe before trusting the absolute opening (handoff.md section 68).
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest

ASSET = Path(__file__).resolve().parents[1] / "assets/robots/r1"
PAYLOAD = ASSET / "usd/r1_sim/payloads/Physics/physics.usda"
MANIFEST = ASSET / "MANIFEST.md5"
LEFT = "r_left_finger_joint"
RIGHT = "r_right_finger_joint"

#: Files that live beside the manifest rather than being part of the copy.
NOT_COPIED = {"MANIFEST.md5", "PROVENANCE.md"}

#: Block edge the jaw has to clear, in metres: the real block is a 20 mm cube
#: (`data_square_white_action_from_state`, 2 cm white square). The reference
#: simulation placed a 45 mm cube instead; the current 36.3 mm gap clears the
#: 20 mm block, but 20 mm is the bar that matters - it is what the robot
#: actually grasps.
BLOCK = 0.020


def md5(path: Path) -> str:
    """Whole-file md5, in the same form `md5sum` prints."""
    return hashlib.md5(path.read_bytes()).hexdigest()


def joint_limits(text: str, joint: str) -> tuple[float, float]:
    """Lower/upper travel of one prismatic joint, read from its prim block."""
    start = text.index(f'def PhysicsPrismaticJoint "{joint}"')
    block = text[start : start + 2000]
    lower = re.search(r"float physics:lowerLimit = ([-+0-9.eE]+)", block)
    upper = re.search(r"float physics:upperLimit = ([-+0-9.eE]+)", block)
    assert lower and upper, f"{joint} has no authored limits"
    return float(lower.group(1)), float(upper.group(1))


@pytest.fixture(scope="module")
def limits() -> tuple[tuple[float, float], tuple[float, float]]:
    """Both finger joints' travel, or a skip if the asset is not checked out."""
    if not PAYLOAD.is_file():
        pytest.skip(f"r1 asset not present at {PAYLOAD}")
    text = PAYLOAD.read_text(encoding="utf-8")
    return joint_limits(text, LEFT), joint_limits(text, RIGHT)


def test_the_copy_is_intact() -> None:
    """A re-copy from lerobot, or a stray edit, has to be a visible decision."""
    if not MANIFEST.is_file():
        pytest.skip(f"r1 asset not present at {ASSET}")
    listed: dict[str, str] = {}
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split(maxsplit=1)
        listed[rel.strip().removeprefix("./")] = digest
    assert listed, "MANIFEST.md5 is empty"

    for rel, digest in listed.items():
        path = ASSET / rel
        assert path.is_file(), f"{rel} is listed but missing"
        assert md5(path) == digest, (
            f"{rel} no longer matches the manifest — if the change was intended, "
            "regenerate MANIFEST.md5 and say why in PROVENANCE.md"
        )

    on_disk = {
        str(p.relative_to(ASSET))
        for p in ASSET.rglob("*")
        if p.is_file() and p.name not in NOT_COPIED
    }
    assert on_disk == set(listed), (
        f"unlisted files: {sorted(on_disk - set(listed))}; "
        f"missing files: {sorted(set(listed) - on_disk)}"
    )


def test_the_tree_holds_no_symlinks() -> None:
    """A link into the recording machine cannot be committed, only broken.

    The vendor tree ships ``r1_robot_description/meshes`` not as a directory but
    as a symlink into the ros2 workspace it was authored in - 130 MB of STL/DAE
    that a checkout of this repo would never see. ``rglob`` plus ``is_file``
    skips a link to a *directory*, so ``test_the_copy_is_intact`` could not
    notice it, and the first commit would have stored a dead absolute path.

    Assets are data, not build products: a link in this tree is always a
    mistake. Copy the bytes, or leave the directory out and say so in
    ``PROVENANCE.md``.
    """
    if not ASSET.is_dir():
        pytest.skip(f"r1 asset not present at {ASSET}")
    links = [str(p.relative_to(ASSET)) for p in ASSET.rglob("*") if p.is_symlink()]
    assert not links, f"symlinks in the asset tree, which cannot be committed: {links}"


def test_the_jaw_opens_wider_than_the_block(
    limits: tuple[tuple[float, float], tuple[float, float]],
) -> None:
    """A stroke that stops short of the block is a jaw that cannot close on it."""
    (left_lo, _), (_, right_hi) = limits
    stroke = right_hi - left_lo
    gap = stroke - 0.0037
    assert gap > BLOCK, (
        f"pad gap {gap * 1000:.1f} mm cannot take a {BLOCK * 1000:.0f} mm block "
        f"(stroke {stroke * 1000:.1f} mm); the joint limits in physics.usda were "
        "probably re-copied from lerobot - see the comment on r_left_finger_joint"
    )


def test_the_fingers_move_symmetrically(
    limits: tuple[tuple[float, float], tuple[float, float]],
) -> None:
    """Equal and opposite travel keeps the grasp point on the gripper centreline."""
    (left_lo, left_hi), (right_lo, right_hi) = limits
    assert left_hi == pytest.approx(0.0, abs=1e-9)
    assert right_lo == pytest.approx(0.0, abs=1e-9)
    assert left_lo == pytest.approx(-right_hi, abs=1e-6)


ARM_MOUNT = Path(__file__).resolve().parents[1] / "assets/robots/r1/usd/r1_sim/payloads/base.usda"

#: The vendor xacro mounts both arms at l_diff = r_diff = 0.785 rad. The URDF
#: that was converted to USD has 0 baked in, which throws the gripper half a
#: metre off the block at every recorded grasp. Both the visual xform and the
#: fixed joint's local rotation have to carry it or the render and the physics
#: disagree; the values below are Rz(45) and Rz(45)*Rx(180).
LEFT_QUAT = "(0.92388, 0, 0, 0.382681)"
RIGHT_QUAT = "(0, 0.92388, 0.382681, 0)"


def test_the_arm_mounts_keep_their_45_degrees() -> None:
    """A re-copy from lerobot would silently undo the mount fix and lose reach."""
    if not ARM_MOUNT.is_file():
        pytest.skip(f"r1 asset not present at {ARM_MOUNT}")
    text = ARM_MOUNT.read_text(encoding="utf-8")
    for link, quat in (("l_base_link", LEFT_QUAT), ("r_base_link", RIGHT_QUAT)):
        at = text.index(f'def Xform "{link}" (')
        block = text[at : at + 600]
        assert f"quatf xformOp:orient = {quat}" in block, (
            f"{link} lost its 45 degree mount yaw — see PROVENANCE.md; without it "
            "the recorded joints miss the block by 0.5 m"
        )
    phys = PAYLOAD.read_text(encoding="utf-8")
    for joint, quat in (("left_arm_joint", LEFT_QUAT), ("right_arm_joint", RIGHT_QUAT)):
        at = phys.index(f'def PhysicsFixedJoint "{joint}"')
        block = phys[at : at + 900]
        assert f"quatf physics:localRot0 = {quat}" in block, (
            f"{joint}'s local rotation disagrees with {joint.replace('_arm_joint', '_base_link')}"
            " in base.usda: the physics would put the arm somewhere the renderer does not"
        )
