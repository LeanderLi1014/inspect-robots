"""Load the local Franka stack scene into a visible Isaac Sim window.

Run on the host terminal (not in a container):

    /media/li/1/isaac6_env/bin/python scripts/view_assets.py

This reproduces the static layout of Isaac Lab's ``Isaac-Stack-Cube-Franka``
task with the assets mirrored under ``~/isaac_assets``: ground plane at
z=-1.05, Seattle lab table at (0.5, 0, 0) with its top surface at z=0, three
cubes resting on that surface, and the Franka mounted at the origin in the
task's initial joint pose. Physics runs so the arm holds that pose instead of
falling back to the USD rest pose. Close the window when done.
"""

from __future__ import annotations

from isaaclab.app import AppLauncher

_ASSET_ROOT = "/home/li/isaac_assets/Assets/Isaac/6.0"

# Same starting pose as Isaac-Stack-Cube-Franka (stack_joint_pos_env_cfg.py).
_INIT_JOINT_POS: dict[str, float] = {
    "panda_joint1": 0.0444,
    "panda_joint2": -0.1894,
    "panda_joint3": -0.1107,
    "panda_joint4": -2.5148,
    "panda_joint5": 0.0044,
    "panda_joint6": 2.3775,
    "panda_joint7": 0.6952,
    "panda_finger_joint.*": 0.0400,
}

# (prim_path, usd_path, translation, orientation=(x, y, z, w))
_AssetSpec = tuple[str, str, tuple[float, float, float], tuple[float, float, float, float] | None]
_STATIC_ASSETS: tuple[_AssetSpec, ...] = (
    (
        "/World/Table",
        f"{_ASSET_ROOT}/Isaac/Props/Mounts/SeattleLabTable/table_instanceable.usd",
        (0.5, 0.0, 0.0),
        # Yaw the table 90 degrees about Z, exactly like the task's init_state.
        (0.0, 0.0, 0.7071068, 0.7071068),
    ),
    (
        "/World/Cube_Blue",
        f"{_ASSET_ROOT}/Isaac/Props/Blocks/blue_block.usd",
        (0.4, 0.0, 0.0203),
        None,
    ),
    (
        "/World/Cube_Red",
        f"{_ASSET_ROOT}/Isaac/Props/Blocks/red_block.usd",
        (0.55, 0.05, 0.0203),
        None,
    ),
    (
        "/World/Cube_Green",
        f"{_ASSET_ROOT}/Isaac/Props/Blocks/green_block.usd",
        (0.60, -0.1, 0.0203),
        None,
    ),
)


def _set_viewport_camera(stage) -> None:
    """Create a camera aimed at the table and make the viewport look through it."""
    from pxr import Gf, UsdGeom

    eye = Gf.Vec3d(2.65, 2.45, 1.75)
    target = Gf.Vec3d(0.45, 0.0, 0.5)
    # SetLookAt builds world-to-camera, so invert it for the camera transform.
    camera_to_world = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0.0, 0.0, 1.0)).GetInverse()

    cam = UsdGeom.Camera.Define(stage, "/World/ViewCam")
    cam.CreateFocalLengthAttr(20.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1000.0))
    xform = UsdGeom.Xformable(cam)
    xform.ClearXformOpOrder()
    xform.AddTransformOp().Set(camera_to_world)

    import omni.kit.viewport.utility as viewport_utils

    viewport = viewport_utils.get_active_viewport()
    if viewport is not None:
        viewport.camera_path = "/World/ViewCam"
        print("  viewport camera -> /World/ViewCam", flush=True)


def main() -> None:
    """Spawn the stack scene with an articulated Franka and keep the window open."""
    print("[1/4] launching Isaac Sim GUI (~30-60s, window may say 'not responding')...", flush=True)
    app = AppLauncher(headless=False, visualizer="kit").app

    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation, ArticulationCfg
    from isaaclab.sim import SimulationContext
    from isaaclab_assets.robots.franka import FRANKA_PANDA_CFG

    # SimulationContext creates the stage, attaches it to Kit's USD context and
    # owns the physics scene; spawning into it also gives the robot its drives.
    print("[2/4] creating simulation stage...", flush=True)
    sim = SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 60.0))

    ground_cfg = sim_utils.GroundPlaneCfg()
    ground_cfg.func("/World/GroundPlane", ground_cfg, translation=(0.0, 0.0, -1.05))

    light_cfg = sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    light_cfg.func("/World/Light", light_cfg)

    print(f"[3/4] spawning {len(_STATIC_ASSETS)} static assets...", flush=True)
    for prim_path, usd_path, translation, orientation in _STATIC_ASSETS:
        sim_utils.spawn_from_usd(
            prim_path=prim_path,
            cfg=sim_utils.UsdFileCfg(usd_path=usd_path),
            translation=translation,
            orientation=orientation,
        )
        print("  LOADED", prim_path, flush=True)

    print("[4/4] spawning Franka with the task's initial joint pose...", flush=True)
    robot_cfg = FRANKA_PANDA_CFG.replace(
        prim_path="/World/Franka",
        init_state=ArticulationCfg.InitialStateCfg(joint_pos=_INIT_JOINT_POS),
    )
    robot = Articulation(robot_cfg)

    sim.reset()
    # One physics tick fills the articulation buffers so the joint state below
    # reflects the pose actually being simulated.
    sim.step(render=False)
    print("  robot joint pos:", [round(float(v), 4) for v in robot.data.joint_pos[0]], flush=True)

    _set_viewport_camera(sim.stage)

    # Keep pumping Kit's event loop and physics. Blocking on input() would
    # freeze the UI thread and trigger the "Kit appears to be hanging" dialog.
    print("Scene ready. Close the window when done.", flush=True)
    while app.is_running():
        sim.step(render=True)


if __name__ == "__main__":
    main()
