"""Pour REAL liquid out of a straight-bore cup and report how much stays inside.

Why this exists
---------------
Runs 10-12 modelled the water as 13 rigid 5 mm parcels, and that proxy carries a
criterion of its own: a rigid body only leaves a bore once the rim's lowest point
drops below the point it rests on, i.e. ``90 deg - alpha`` - for a straight wall,
90 deg, which no wrist posture on this arm produces. That single number is what
drove the asset surgery (a 33.7 deg cone bore, a 21 mm-deep cavity, 10.6 ml of
"water" in a 137 ml cup) and what put the pour window at 68 deg.

Liquid does not work that way. A liquid surface stays horizontal, so it reaches
the lip as soon as the rim dips under the free surface:

    spill when  f = cos(t) - (R/H) sin(t)

with ``f`` the fill fraction, ``R`` the bore radius and ``H`` the rim height above
the floor. For this cup (R 19 mm, H 121 mm) that is 18 deg at 90% fill, 33 deg at
75%, 51 deg at half, 70 deg at 20%. The arm's roll covers that range; the pitch
wall (~40-50 deg) covers a full cup. So "the cup must be rebuilt because the arm
cannot tilt 87 deg" was an artefact of the parcel proxy, not a property of the arm.

This rig measures the claim instead of asserting it. Isaac 6 ships PhysX PBD
particles with a water material (``particleUtils.AddPBDMaterialWater``), so the
model can be the real thing: thousands of particles, fluid coupling, surface
tension. No arm motion - the cup is held at a commanded tilt by cancelling its
weight with an external wrench (a pose write alone teleports it), then the
particles still inside are counted in the cup's OWN frame.

THREE THINGS THIS RIG HAD TO LEARN, all of which produced convincing fake data:

* The particle set must exist BEFORE physics loads. Creating it after the app is
  up leaves it frozen in world space: the particles never move at all, and a
  "pour" measured by rotating the counting frame around them reproduces a
  convincing curve out of pure geometry (1390 -> 1264 -> 953 -> 655 -> 400 -> 262
  at 10/20/30/45/60 deg, which is exactly what a static cloud looks like from a
  turning frame). The particles are therefore created in the scene hook, and each
  run measures ONE angle so nothing has to be teleported back.
* The bore must not be a 4-6 mm shell. That is two particle contact offsets deep,
  and PhysX resolves a particle squeezed against it by popping it out the far
  side. The probe therefore uses the same 19 mm bore inside a thick-walled cup:
  the pour angle depends only on ``R`` and the rim's height, never on the outside.
* The USD ``points`` attribute kept the spawn values (mean z 0.3400, biggest move
  0.0 mm over 30 steps) because IsaacLab's ``env_cfg.sim.use_fabric`` defaults to
  True, and its own docstring says what that does: "This flag allows disabling the
  synchronization and reading the data directly from the physics buffers." The
  particles were always being simulated - they were simply never written back to
  the USD stage this rig reads. Turning fabric off for this one probe restores the
  sync (``/physics/updateParticlesToUsd`` is on by default). If a future run ever
  prints "biggest move 0.0 mm" again, suspect that setting, not the physics.
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from pour_scene import _ASSET_DIR, TASKS, _ensure_assets_offline, _make_scene_hook
from probe_reach import _eef, _restore_prop
from probe_tilt import CUP_SLOT, RIG_POS, _rot_y

from inspect_robots.scene import Scene
from inspect_robots.types import Action
from inspect_robots_isaacsim.embodiment import IsaacSimEmbodiment

#: An honest bore: 19 mm radius, floor 2 mm above the foot, rim at the asset's own
#: 125 mm. Unlike ``make_cup``'s default this is a CYLINDER, which is what a real
#: tumbler is - the cone existed only to let rigid parcels out at a tilt this arm
#: can produce.
BORE_R = 0.019
BORE_FLOOR_Z = 0.004
BORE_RIM_Z = 0.127
#: Thick-walled on purpose: see the second bullet in the module docstring. The bore
#: is unchanged, so the pour angle this rig measures is the one a real cup of the
#: same bore would have.
CUP_OUT_R = 0.030
CUP_WALL = 0.010
STRAIGHT_CUP = _ASSET_DIR / "cup_straight_thick.usd"

WIDTH = 0.0035  # particle diameter
SPACING = 0.0035  # grid spacing at spawn

WATER_PATH = "/World/Liquid/water"
SYSTEM_PATH = "/World/Liquid/particleSystem"
MATERIAL_PATH = "/World/Liquid/waterMaterial"


def _ensure_straight_cup() -> Path:
    """Build the straight-bore cup in a pxr-safe subprocess (as the assets are)."""
    if STRAIGHT_CUP.is_file():
        return STRAIGHT_CUP
    code = (
        f"import sys; sys.path.insert(0, {str(Path(__file__).resolve().parent)!r});"
        "from pathlib import Path; from general_assets import make_cup;"
        f"make_cup(Path({str(STRAIGHT_CUP)!r}), r_out={CUP_OUT_R!r}, wall={CUP_WALL!r}, "
        f"bore_floor_z={BORE_FLOOR_Z!r}, bore_r_floor={BORE_R!r})"
    )
    print(f"building {STRAIGHT_CUP.name} (straight bore)", flush=True)
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if proc.returncode != 0 or not STRAIGHT_CUP.is_file():
        raise RuntimeError(f"straight cup build failed:\n{proc.stderr[-2000:]}")
    return STRAIGHT_CUP


def _spawn_positions(fill: float) -> np.ndarray:
    """A square grid of particle centres inside the upright bore, ``fill`` deep."""
    usable = BORE_R - WIDTH / 2.0 - 0.001
    top = BORE_FLOOR_Z + fill * (BORE_RIM_Z - 0.002 - BORE_FLOOR_Z)
    pts = []
    z = BORE_FLOOR_Z + WIDTH / 2.0 + 0.001
    layer = 0
    while z < top:
        n = math.floor(2.0 * usable / SPACING)
        for i in range(-n, n + 1):
            for j in range(-n, n + 1):
                x = (i + 0.5 * (layer % 2)) * SPACING
                y = j * SPACING
                if math.hypot(x, y) <= usable:
                    pts.append((RIG_POS[0] + x, RIG_POS[1] + y, RIG_POS[2] + z))
        z += SPACING
        layer += 1
    return np.array(pts, dtype=np.float64)


def _inside(local: np.ndarray) -> np.ndarray:
    """Mask of particles still in the cup, judged in the cup's own frame."""
    r = np.hypot(local[:, 0], local[:, 1])
    return (
        (local[:, 2] > BORE_FLOOR_Z - 0.002)
        & (local[:, 2] < BORE_RIM_Z + 0.004)
        & (r < BORE_R + 0.002)
    )


def _analytic(fill: float) -> float:
    """Where a liquid at this fill starts to run over the lip, in degrees."""
    h = BORE_RIM_Z - 0.002 - BORE_FLOOR_Z
    lo, hi = 0.0, math.pi / 2
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if math.cos(mid) - (BORE_R / h) * math.sin(mid) > fill:
            lo = mid
        else:
            hi = mid
    return math.degrees(lo)


def _enable_particle_writeback() -> dict[str, object]:
    """Turn every physics->USD write-back switch on and report what they were.

    ``updateParticlesToUsd`` ships False in this app configuration, and PhysX only
    writes the simulated points back while the particle authoring path is enabled -
    neither is on by default here. IsaacLab sets the first two from ``use_fabric``;
    the third is nobody's business but ours.
    """
    import carb

    settings = carb.settings.get_settings()
    keys = (
        "/physics/updateToUsd",
        "/physics/updateParticlesToUsd",
        "/physics/enableParticleAuthoring",
    )
    before = {key: settings.get(key) for key in keys}
    for key in keys:
        settings.set(key, True)
    return before


def _snapshot(stage: object) -> dict[str, str]:
    """Every attribute on the particle prim, first element, as a string."""
    prim = stage.GetPrimAtPath(WATER_PATH)
    out: dict[str, str] = {}
    for attr in prim.GetAttributes():
        val = attr.Get()
        try:
            first = tuple(round(float(c), 5) for c in val[0]) if len(val) else None
            out[attr.GetName()] = f"n={len(val)} first={first}"
        except TypeError:
            out[attr.GetName()] = f"{val}"
    return out


def _add_liquid(stage: object, spawn: np.ndarray) -> None:
    """Create the particle system, the water material and the particles.

    Must run BEFORE physics loads the scene, or the particles stay frozen in world
    space and every reading is fiction.
    """
    from omni.physx.scripts import particleUtils
    from pxr import UsdGeom, UsdShade

    particleUtils.add_physx_particle_system(
        stage,
        SYSTEM_PATH,
        simulation_owner="/physicsScene",
        contact_offset=0.003,
        rest_offset=0.0015,
        particle_contact_offset=0.003,
        solid_rest_offset=0.0,
        fluid_rest_offset=0.0015,
        enable_ccd=True,
        solver_position_iterations=12,
        max_depenetration_velocity=0.2,
        global_self_collision_enabled=True,
        non_particle_collision_enabled=True,
    )
    material = UsdShade.Material.Define(stage, MATERIAL_PATH)
    particleUtils.AddPBDMaterialWater(material.GetPrim())
    particleUtils.add_physx_particleset_points(
        stage,
        WATER_PATH,
        [tuple(p) for p in spawn],
        [(0.0, 0.0, 0.0)] * len(spawn),
        [WIDTH] * len(spawn),
        SYSTEM_PATH,
        self_collision=True,
        fluid=True,
        particle_group=0,
        particle_mass=0.0,
        density=1000.0,
    )
    UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(WATER_PATH)).Bind(
        UsdShade.Material(stage.GetPrimAtPath(MATERIAL_PATH))
    )
    UsdGeom.Points(stage.GetPrimAtPath(WATER_PATH))


def main() -> None:
    """Hold a liquid-filled cup at one tilt and print what is left in it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--angle", type=float, default=30.0, help="commanded tilt, degrees")
    parser.add_argument("--fill", type=float, default=0.6, help="fill fraction of the bore")
    parser.add_argument("--ramp", type=float, default=1.0, help="degrees of tilt per step")
    parser.add_argument("--hold", type=int, default=90, help="steps held at the angle")
    args = parser.parse_args()

    cup_path = _ensure_straight_cup()
    assets = {**_ensure_assets_offline({"cup", "bowl"}), "cup": cup_path}
    spec = replace(TASKS["pour"], water=None)  # the liquid replaces the parcel proxy
    scene_hook = _make_scene_hook(spec, assets)

    spawn = _spawn_positions(args.fill)
    bore_h = BORE_RIM_Z - 0.002 - BORE_FLOOR_Z
    volume_ml = math.pi * BORE_R**2 * args.fill * bore_h * 1e6
    print(
        f"# liquid rig: {len(spawn)} particles of {WIDTH * 1000:.1f} mm, "
        f"fill {args.fill * 100:.0f}% = {volume_ml:.0f} ml, "
        f"analytic onset {_analytic(args.fill):.1f} deg, target {args.angle:.1f} deg",
        flush=True,
    )

    def hook(env_cfg: object) -> None:
        import omni.usd
        from isaaclab.assets import RigidObjectCfg

        scene_hook(env_cfg)
        # Readback needs the physics->USD sync that fabric replaces. See the third
        # bullet in the module docstring: without this the points attribute keeps
        # the spawn cloud no matter how long the sim runs.
        sim_cfg = getattr(env_cfg, "sim", None)
        if sim_cfg is None or not hasattr(sim_cfg, "use_fabric"):
            print("# WARNING: no env_cfg.sim.use_fabric - particle readback may be stale")
        else:
            sim_cfg.use_fabric = False
            print("# fabric off: physics state is synced to USD, so points is live")
        terminations = getattr(env_cfg, "terminations", None)
        for name in ("cube_1_dropping", "cube_2_dropping", "cube_3_dropping", "success"):
            if terminations is not None and hasattr(terminations, name):
                setattr(terminations, name, None)
        # The fixture hangs in mid air, so its spawn pose is where the rig holds it.
        cup = getattr(env_cfg.scene, CUP_SLOT)
        cup.init_state = RigidObjectCfg.InitialStateCfg(pos=list(RIG_POS), rot=[0, 0, 0, 1])
        _add_liquid(omni.usd.get_context().get_stage(), spawn)
        before = _enable_particle_writeback()
        print(
            f"# liquid created at {WATER_PATH}; write-back switches were {before}",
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
        obs = emb.reset(Scene(id="liquid", instruction="liquid rig"))

        import torch
        from pxr import UsdGeom

        fixture = emb._env.unwrapped.scene[CUP_SLOT]
        device = emb._env.unwrapped.device
        mass = float(fixture.data.body_mass.reshape(-1)[0])
        lift = torch.tensor([[[0.0, 0.0, mass * 9.81]]], dtype=torch.float32, device=device)
        composer = fixture.permanent_wrench_composer
        composer.reset(env_ids=None)
        composer.add_forces_and_torques_index(
            forces=lift, torques=torch.zeros_like(lift), is_global=True
        )
        print(f"# holding {mass:.3f} kg against gravity", flush=True)

        park = _eef(obs)[:5].copy()
        cmd = np.array([park[0], park[1], park[2], park[3], park[4], 1.0], dtype=np.float32)
        for _ in range(6):
            obs = emb.step(Action(cmd)).observation

        import omni.usd

        stage = omni.usd.get_context().get_stage()
        points = UsdGeom.Points(stage.GetPrimAtPath(WATER_PATH))

        def read_world() -> np.ndarray:
            arr = points.GetPointsAttr().Get()
            return np.array([list(p) for p in arr], dtype=np.float64)

        def pose_at(angle_deg: float) -> np.ndarray:
            half = math.radians(angle_deg) / 2.0
            return np.array([*RIG_POS, 0.0, math.sin(half), 0.0, math.cos(half)], dtype=np.float64)

        start = read_world()
        snap0 = _snapshot(stage)
        for _ in range(30):  # let the column settle inside the held cup
            _restore_prop(emb, CUP_SLOT, pose_at(0.0))
            emb.step(Action(cmd))
        settled = read_world()
        snap1 = _snapshot(stage)
        changed = {k: (snap0.get(k), snap1.get(k)) for k in snap1 if snap0.get(k) != snap1.get(k)}
        print(f"# attributes that moved in 30 steps: {changed or 'none'}", flush=True)
        moved = float(np.abs(settled - start).max())
        state_label = (
            "moved"
            if moved > 1e-4
            else "UNREADABLE - no particle readback, readings below are geometric"
        )
        print(
            f"# settled: {len(settled)} particles, mean z {settled[:, 2].mean():.4f}, "
            f"biggest move {moved * 1000:.1f} mm "
            f"({state_label})",
            flush=True,
        )

        ramp = max(1, round(args.angle / args.ramp))
        for i in range(1, ramp + 1):
            _restore_prop(emb, CUP_SLOT, pose_at(args.angle * i / ramp))
            emb.step(Action(cmd))
        for _ in range(args.hold):
            _restore_prop(emb, CUP_SLOT, pose_at(args.angle))
            emb.step(Action(cmd))

        rot = _rot_y(math.radians(args.angle))
        world = read_world()
        local = (world - np.array(RIG_POS)) @ rot
        keep = _inside(local)
        out = local[~keep]
        over = int((out[:, 2] >= BORE_RIM_Z).sum()) if len(out) else 0
        side = int((np.hypot(out[:, 0], out[:, 1]) >= BORE_R + 0.002).sum()) if len(out) else 0
        print(
            f"  angle {args.angle:5.1f} deg  inside {int(keep.sum()):5d}/{len(world)}"
            f"  poured {len(world) - int(keep.sum()):5d}"
            f"  (over the rim {over}, outside the wall {side})"
            f"  analytic {_analytic(args.fill):5.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
