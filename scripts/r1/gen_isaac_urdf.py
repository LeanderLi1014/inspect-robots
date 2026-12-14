"""Generate a kinematics-only URDF that matches the Isaac Sim R1 asset exactly.

The USD asset under ``plugins/inspect-robots-isaacsim/assets/robots/r1`` was
converted from a *different* r1_sim URDF on 2024, so its physics joint tree
(body0/body1 rel paths, ``physics:localPos0``/``physics:localRot0`` and
``physics:axis``) does not match the baseline cuff URDF used by
``r1_motion``'s MoveIt config: orientations agree, translations do not
(centimetre-level, configuration dependent). Feed that mismatched model to
``/compute_ik`` and the EE lands centimetres away from where Isaac actually
drives it.

This script rebuilds the joint tree from the USD physics payload so MoveIt's
FK/IK and the simulator share one kinematic model. Verified against the
Isaac world pose of ``r_gripper_base_link``: 0.00 mm / 0.0008 deg.

Details:

* ``localPos1``/``localRot1`` are identity in this asset, so the URDF joint
  origin is ``localPos0``/``localRot0`` directly (quat is (w, x, y, z)).
* Revolute limit values in the USD are stored in *degrees*.
* ``waist_gyration_joint``/``waist_tilt_joint`` are renamed to ``j16``/
  ``j15`` because that is what ``/joint_states_combined`` publishes.
* The USD asset welds the left fingers, but ``/joint_states_combined`` still
  lists ``l_left_finger_joint``/``l_right_finger_joint``. Fixed URDF joints
  are not MoveIt variables, and seeding IK/FK with an unknown variable makes
  move_group abort, so the left fingers become prismatic with a harmless
  range (the simulator ignores commands to them).
* ``world_base_joint`` (identity to the stage root) is dropped: URDF root is
  ``robot_base_link`` itself.
* Links carry no geometry: MoveIt only needs the kinematic chain for
  ``/compute_ik`` in this backend, and RViz is not used.

Usage::

    python3 scripts/r1/gen_isaac_urdf.py
    python3 scripts/r1/gen_isaac_urdf.py --out /tmp/r1_isaac.urdf
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PHYSICS_USDA = (
    REPO_ROOT
    / "plugins/inspect-robots-isaacsim/assets/robots/r1/usd/r1_sim/payloads/Physics/physics.usda"
)
DEFAULT_OUT = REPO_ROOT / "logs/r1_isaac_ros/r1_isaac_kinematic.urdf"

#: USD joint name -> URDF joint name expected by /joint_states_combined.
JOINT_RENAMES = {"waist_gyration_joint": "j16", "waist_tilt_joint": "j15"}

#: World anchor: ``robot_base_link`` is the URDF root, child of this joint.
ROOT_JOINT = "world_base_joint"

#: Fixed in the USD asset but listed in /joint_states_combined; emitted as
#: prismatic so MoveIt accepts them as variables when seeding IK/FK.
FORCED_PRISMATIC = {"l_left_finger_joint", "l_right_finger_joint"}

AXIS_VECTORS = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}


def _fmt(values: tuple[float, ...]) -> str:
    """Format floats compactly without exponent surprises."""
    return " ".join(f"{0.0 if abs(v) < 1e-12 else v:.9g}" for v in values)


def _rpy_from_quat_wxyz(quat: tuple[float, float, float, float]) -> tuple[float, float, float]:
    """Return URDF fixed-axis RPY for a rotation given as a (w, x, y, z) quaternion."""
    w, x, y, z = quat
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    r00 = 1 - 2 * (y * y + z * z)
    r10 = 2 * (x * y + w * z)
    r11 = 1 - 2 * (x * x + z * z)
    r12 = 2 * (y * z - w * x)
    r20 = 2 * (x * z - w * y)
    r21 = 2 * (y * z + w * x)
    r22 = 1 - 2 * (x * x + y * y)
    cy = math.hypot(r00, r10)
    if cy > 1e-6:
        return math.atan2(r21, r22), math.atan2(-r20, cy), math.atan2(r10, r00)
    # Gimbal lock: pitch +-90 deg, fold the rotation into roll.
    return 0.0, math.atan2(-r20, cy), math.atan2(-r12, r11)


def parse_physics_joints(text: str) -> list[dict]:
    """Extract joint records from the USD physics payload in file order."""
    joints = []
    parts = re.split(r'def Physics(Revolute|Prismatic|Fixed)Joint\s+"([^"]+)"', text)
    for i in range(1, len(parts), 3):
        kind, name, body = parts[i], parts[i + 1], parts[i + 2]
        body = body.split("}", 1)[0]

        def rel(tag: str) -> str | None:
            match = re.search(rf"physics:{tag}\s*=\s*<([^>]+)>", body)
            return match.group(1).rstrip("/").split("/")[-1] if match else None

        def vec(tag: str) -> tuple[float, ...] | None:
            match = re.search(rf"physics:{tag}\s*=\s*\(([^)]+)\)", body)
            return tuple(float(v) for v in match.group(1).split(",")) if match else None

        def scalar(pattern: str) -> float | None:
            match = re.search(pattern + r"\s*=\s*([-+0-9.eE]+)", body)
            return float(match.group(1)) if match else None

        parent, child = rel("body0"), rel("body1")
        if parent is None or child is None:
            continue
        axis = re.search(r'physics:axis\s*=\s*"(\w+)"', body)
        # Guard the verified assumption: nonzero localPos1/localRot1 would
        # make the URDF origin a composition instead of localPos0 directly.
        pos1 = vec("localPos1")
        rot1 = vec("localRot1")
        if (pos1 and any(abs(v) > 1e-9 for v in pos1)) or (
            rot1 and any(abs(v - e) > 1e-9 for v, e in zip(rot1, (1, 0, 0, 0)))
        ):
            raise SystemExit(f"joint {name}: non-identity localPos1/localRot1 unsupported")
        joints.append(
            {
                "kind": kind,
                "name": name,
                "parent": parent,
                "child": child,
                "pos0": vec("localPos0") or (0.0, 0.0, 0.0),
                "rot0": vec("localRot0") or (1.0, 0.0, 0.0, 0.0),
                "axis": axis.group(1) if axis else None,
                "lower": scalar(r"physics:lowerLimit"),
                "upper": scalar(r"physics:upperLimit"),
                "effort": scalar(r"urdf:limit:effort"),
                "velocity": scalar(r"urdf:limit:velocity"),
            }
        )
    return joints


def build_urdf(joints: list[dict]) -> str:
    """Render the joint records as a mesh-less URDF string."""
    lines = [
        '<?xml version="1.0"?>',
        "<!-- Generated by scripts/r1/gen_isaac_urdf.py from the Isaac USD physics",
        "     payload; mirrors the simulated asset, not the cuff URDF. -->",
        '<robot name="r1_isaac">',
    ]
    links = []
    for joint in joints:
        for link in (joint["parent"], joint["child"]):
            if link != "r1_robot_description" and link not in links:
                links.append(link)
    for link in links:
        lines.append(f'  <link name="{link}"/>')

    for joint in joints:
        if joint["name"] == ROOT_JOINT:
            continue
        urdf_name = JOINT_RENAMES.get(joint["name"], joint["name"])
        forced = joint["name"] in FORCED_PRISMATIC
        if joint["kind"] == "Fixed" and not forced:
            lines.append(f'  <joint name="{urdf_name}" type="fixed">')
            lines.append(f'    <parent link="{joint["parent"]}"/>')
            lines.append(f'    <child link="{joint["child"]}"/>')
            lines.append(
                f'    <origin xyz="{_fmt(joint["pos0"])}" '
                f'rpy="{_fmt(_rpy_from_quat_wxyz(joint["rot0"]))}"/>'
            )
            lines.append("  </joint>")
            continue
        joint_type = "revolute" if joint["kind"] == "Revolute" else "prismatic"
        lines.append(f'  <joint name="{urdf_name}" type="{joint_type}">')
        lines.append(f'    <parent link="{joint["parent"]}"/>')
        lines.append(f'    <child link="{joint["child"]}"/>')
        lines.append(
            f'    <origin xyz="{_fmt(joint["pos0"])}" '
            f'rpy="{_fmt(_rpy_from_quat_wxyz(joint["rot0"]))}"/>'
        )
        axis = joint["axis"] if joint["axis"] else "X"
        lines.append(f'    <axis xyz="{_fmt(AXIS_VECTORS[axis])}"/>')
        lower, upper = joint["lower"], joint["upper"]
        if forced:
            lower, upper = -0.05, 0.05
        elif joint_type == "revolute":
            # USD stores revolute limits in degrees.
            lower, upper = math.radians(lower), math.radians(upper)
        lines.append(
            f'    <limit lower="{_fmt((lower,))}" upper="{_fmt((upper,))}" '
            f'effort="{_fmt((joint["effort"] or 100.0,))}" '
            f'velocity="{_fmt((joint["velocity"] or 10.0,))}"/>'
        )
        lines.append("  </joint>")

    lines.append("</robot>")
    return "\n".join(lines) + "\n"


def main() -> None:
    """Write the URDF and print a short summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physics-usda", type=Path, default=PHYSICS_USDA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    joints = parse_physics_joints(args.physics_usda.read_text())
    urdf = build_urdf(joints)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(urdf)
    moved = [j for j in joints if j["kind"] != "Fixed"]
    print(f"wrote {args.out} ({len(joints)} joints, {len(moved)} movable)")


if __name__ == "__main__":
    main()
