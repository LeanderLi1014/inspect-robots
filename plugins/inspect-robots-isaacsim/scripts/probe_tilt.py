"""Tilt the cup by a set angle and count how much water is left in it.

Why this exists: the pour is a claim about the ASSET ("past 56 deg the rim becomes
the lowest point of the cavity, so the parcels roll out"), and that claim can only
be checked against the cup itself. ``probe_reach.py`` cannot answer it, because it
has to grasp first - and a grasp that fails (its staged approach is a single burst,
not the skill's measured phases) leaves the cup on its side with the water already
gone, which looks identical to "the pour does not work".

So this rig skips the arm: it spawns the real scene, then holds the cup rigidly at
a commanded tilt with the parcels transformed into it, steps the physics, and
reports how many parcels are still inside. The cup is re-posed every step (pose +
zero velocity, the same pair ``probe_reach._restore_prop`` uses), so it acts as a
fixed fixture while the parcels move under gravity.

The number that comes out is the one the asset is sized against:

    tilt_needed = 90 deg - atan((r_rim - r_floor) / depth)

measured on 2026-12-01 for the cone in ``make_cup`` (13 parcels, 150 steps each):

    cup tilt   20   30   35   40   45   50   55   60   70   85  (deg)
    poured      0    1    3    6    6    9   11   13   13   13  (of 13)

Run it after any change to ``make_cup``'s bore, and before spending a full episode
on the question.
"""

from __future__ import annotations

import argparse
import math
from datetime import datetime

import numpy as np
import torch
from pour_scene import (
    CUP_FOOT_Z,
    TASKS,
    WaterSpec,
    _asset_kinds,
    _ensure_assets_offline,
    _make_scene_hook,
    _water_entities,
)
from probe_reach import _eef, _prop_pose, _restore_prop

from inspect_robots.scene import Scene
from inspect_robots.types import Action
from inspect_robots_isaacsim.embodiment import IsaacSimEmbodiment

CUP_SLOT = "cube_2"
#: Where the fixture holds the cup: off to the +y side of the bowl and the arm's
#: reset posture, and high enough that pouring parcels fall clear to the table
#: instead of landing in the receiver and being counted twice.
RIG_POS = (0.55, 0.25, 0.30)


def _rot_y(angle: float) -> np.ndarray:
    """Rotation about +y: it tips the cup's own +z axis toward world +x (the bowl)."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _inside(cup_root: np.ndarray, rot: np.ndarray, p: np.ndarray) -> bool:
    """Is a parcel still in the cup? Judged in the cup's own frame, not world z."""
    local = rot.T @ (p - cup_root)
    return bool(local[2] > 0.095 and math.hypot(local[0], local[1]) < 0.030)


def main() -> None:
    """Run the tilt sweep and print one line per commanded angle."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--angles",
        default="20,35,45,50,56,62,70",
        help="comma separated cup tilts from upright, in degrees",
    )
    parser.add_argument("--steps", type=int, default=200, help="physics steps per angle")
    parser.add_argument("--hold", type=int, default=6, help="steps to let the spawn settle")
    parser.add_argument(
        "--debug", action="store_true", help="print the poses the writes actually produced"
    )
    args = parser.parse_args()

    spec = TASKS["pour"]
    water: WaterSpec = spec.water
    assets = _ensure_assets_offline(_asset_kinds(spec))
    scene_hook = _make_scene_hook(spec, assets)

    def hook(env_cfg: object) -> None:
        scene_hook(env_cfg)
        terminations = getattr(env_cfg, "terminations", None)
        for name in ("cube_1_dropping", "cube_2_dropping", "cube_3_dropping", "success"):
            if terminations is not None and hasattr(terminations, name):
                setattr(terminations, name, None)

    cup_home = (0.54, 0.0, CUP_FOOT_Z)
    parcels = [name for name, _path, _pos in _water_entities(spec)]
    spawn = {name: np.array(pos, dtype=np.float64) for name, _path, pos in _water_entities(spec)}

    depth = water.bore_r_rim - water.bore_r_floor
    alpha = math.degrees(math.atan(depth / (0.125 + CUP_FOOT_Z - water.bore_floor_z)))
    print(
        f"# tilt rig: {len(parcels)} parcels, bore alpha {alpha:.1f} deg -> "
        f"predicted pour at {90.0 - alpha:.1f} deg",
        flush=True,
    )

    emb = IsaacSimEmbodiment(
        task_id="Isaac-Stack-Cube-Franka-IK-Abs-v0",
        num_arm_joints=7,
        action_mode="eef_abs",
        cameras=(),
        headless=True,
        state_keys={"gripper": "gripper_pos"},
        record_video=False,
        record_camera=False,
        episode_length_s=900.0,
        perception_mode="object",
        scene_hook=hook,
    )

    with emb:
        for angle in [float(v) for v in args.angles.split(",")]:
            obs = emb.reset(Scene(id="tilt", instruction="tilt rig"))
            # Park the arm where the reset left it, jaws open, and keep it there.
            park = _eef(obs)[:5].copy()
            cmd = np.array([park[0], park[1], park[2], park[3], park[4], 1.0], dtype=np.float32)
            for _ in range(args.hold):
                obs = emb.step(Action(cmd)).observation

            rot = _rot_y(math.radians(angle))
            root = np.array(RIG_POS, dtype=np.float64)
            pose = np.array(
                [
                    *root,
                    0.0,
                    math.sin(math.radians(angle) / 2.0),
                    0.0,
                    math.cos(math.radians(angle) / 2.0),
                ],
                dtype=np.float64,
            )
            for name in parcels:
                target = root + rot @ (spawn[name] - np.array(cup_home, dtype=np.float64))
                _restore_prop(
                    emb,
                    name,
                    np.array([*target, 0.0, 0.0, 0.0, 1.0], dtype=np.float64),
                )

            left_at = None
            # HOLD THE CUP WITHOUT GRAVITY, not by teleporting it every step.
            #
            # A pose write is a teleport: the cup falls for the whole action step
            # (this env's action dt is ~55 ms, so ~15 mm) and then snaps back, while
            # the parcels inside keep falling - they sink through the floor at 15 mm
            # a step and the cup reads empty at EVERY angle, including 25 deg. That
            # is how the first version of this rig "poured" everywhere.
            #
            # So cancel the cup's weight with an external force instead. It then
            # hovers, the pose write is a no-op that only kills contact drift, and
            # the parcels fall under real gravity inside a cup that is really static.
            fixture = emb._env.unwrapped.scene[CUP_SLOT]
            device = emb._env.unwrapped.device
            try:
                mass = float(fixture.data.body_mass.reshape(-1)[0])
                print(f"    holding {mass:.3f} kg against gravity", flush=True)
                lift = torch.tensor([[[0.0, 0.0, mass * 9.81]]], dtype=torch.float32, device=device)
                composer = fixture.permanent_wrench_composer
                composer.reset(env_ids=None)
                composer.add_forces_and_torques_index(
                    forces=lift, torques=torch.zeros_like(lift), is_global=True
                )
                print("    fixture held", flush=True)
            except Exception as exc:  # a broken hold must say so, not pour everything
                print(f"    !! fixture hold unavailable: {exc!r}", flush=True)
            for step in range(args.steps):
                # Pin the fixture at every step: the write also zeroes its velocity,
                # so gravity never gets to move the cup out from under the parcels.
                _restore_prop(emb, CUP_SLOT, pose)
                obs = emb.step(Action(cmd)).observation
                scene = emb._env.unwrapped.scene
                inside = sum(
                    1
                    for name in parcels
                    if _inside(
                        root,
                        rot,
                        np.asarray(scene[name].data.root_pos_w[0].cpu(), dtype=np.float64),
                    )
                )
                if args.debug and step < 3:
                    got = _prop_pose(emb, CUP_SLOT)
                    p0 = np.asarray(scene[parcels[0]].data.root_pos_w[0].cpu(), dtype=np.float64)
                    print(
                        f"    debug step {step}: cup {np.round(got[:3], 3)} "
                        f"q {np.round(got[3:], 3)} parcel0 {np.round(p0, 3)} "
                        f"inside {inside}",
                        flush=True,
                    )
                if left_at is None and inside < len(parcels):
                    left_at = step
            scene = emb._env.unwrapped.scene
            zs = [float(np.asarray(scene[name].data.root_pos_w[0].cpu())[2]) for name in parcels]
            print(
                f"  tilt {angle:5.1f} deg  left-cup {len(parcels) - inside:2d}/{len(parcels)}"
                f"  first-left-at step {left_at if left_at is not None else '-'}"
                f"  parcel z {min(zs):+.3f}..{max(zs):+.3f}"
                f"  {datetime.now().strftime('%H:%M:%S')}",
                flush=True,
            )


if __name__ == "__main__":
    main()
