"""Render the workspace the demonstrations were recorded in.

Three views - left wrist, right wrist, chest - from the start pose, plus the
twenty-millimetre block and the brown card it is flipped onto. The purpose is to
compare against the recordings *before* any control code exists: a camera
mounted at a plausible but wrong pose produces a perfectly plausible image, and
looking at it is the cheapest way to find out.

Two sources, both measurements rather than choices:

* ``SceneParams`` in the reference implementation - table height, card size and
  placement, block placement. Those are the numbers the demonstrations were
  recorded against.
* :data:`inspect_robots_isaacsim.robots.r1.CAMERA_MOUNTS` - the robot's own
  hand-eye calibration, straight from its TF publishers.

Cameras are spawned in the world and re-posed from body poses every step, the
same way the reference implementation does it, because the robot USD is an
instance and cannot take new child prims.

    /media/li/1/isaac6_env/bin/python scripts/scene_r1_cube.py --headless
"""

from __future__ import annotations

import argparse
import faulthandler
from pathlib import Path

faulthandler.enable()

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", default="logs/r1_scene", help="where to write the PNGs")
parser.add_argument("--block", type=float, default=0.020, help="block edge, metres")
parser.add_argument("--settle", type=int, default=90, help="steps to let the block land")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

# The body-mounted cameras get their pose written after reset, which leaves the
# temporal anti-aliasing history holding a different frame; the result is
# coloured speckle over anything far away. Turning AA off is the cheap fix and
# costs nothing for a still.
import carb  # noqa: E402

carb.settings.get_settings().set("/rtx/post/aa/op", 0)

import isaaclab.sim as sim_utils  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.assets import Articulation, RigidObject  # noqa: E402
from isaaclab.sensors import Camera, CameraCfg  # noqa: E402
from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402
from PIL import Image  # noqa: E402

from inspect_robots_isaacsim.robots import r1  # noqa: E402
from inspect_robots_isaacsim.robots.workspace import (  # noqa: E402
    Workspace,
    spawn_block,
    spawn_lights,
    spawn_room,
)

DEVICE = "cuda:0"
DT = 1.0 / 120.0


def _camera_cfg(prim: str) -> CameraCfg:
    """A 640x480 RGB camera with the shared D405 intrinsics.

    Delegates to :func:`r1.camera_spawn_cfg` so this scene and the grasp script
    cannot drift to different fields of view - an image only ever sees f/d, so
    a camera fitted at one ratio and rendered at another is silently wrong.
    """
    return r1.camera_spawn_cfg(prim, update_period=1.0 / 30.0)


def _look_at(eye, target) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Pose for a USD camera at ``eye`` looking at ``target`` (+Y up)."""
    e = np.asarray(eye, dtype=np.float64)
    back = e - np.asarray(target, dtype=np.float64)
    back /= np.linalg.norm(back)
    right = np.cross(np.array([0.0, 0.0, 1.0]), back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    rot = np.stack([right, up, back], axis=1)
    q = r1.matrix_to_quat(rot)
    return tuple(float(v) for v in e), tuple(float(v) for v in q)


def _overhead_cfg() -> CameraCfg:
    """A fixed wide view of the whole workspace, to sanity-check the layout.

    Its pose is a plain ``OffsetCfg`` rather than something derived from a body,
    so if this one renders correctly and the wrist cameras do not, the problem
    is in how their poses are being applied, not in the camera setup.
    """
    pos, rot = _look_at((1.02, -0.92, 1.75), (0.62, -0.05, 0.82))
    cfg = _camera_cfg("/World/cam_overhead")
    cfg.offset = CameraCfg.OffsetCfg(pos=pos, rot=rot, convention="opengl")
    return cfg


def _build(
    sim: SimulationContext, ws: Workspace, block: float
) -> tuple[Articulation, RigidObject, dict]:
    """Spawn robot, furniture, block, lights and cameras. Reset the sim."""
    robot = Articulation(cfg=r1.articulation_cfg(prim_path="/World/R1"))

    spawn_room(sim_utils, ws, prim_root="/World")
    box = RigidObject(cfg=spawn_block(sim_utils, ws, edge=block))

    # Lighting follows the recordings, which are dark: the table is black cloth
    # and anything much brighter than this blows the white block out to flat
    # white. The dome is a little stronger than the reference scene used (90)
    # because the room behind the table has to stay readable rather than noisy.
    spawn_lights(sim_utils, prim_root="/World", dome=260.0, sun=450.0)

    cameras = {name: Camera(cfg=_camera_cfg(f"/World/cam_{name}")) for name in r1.CAMERAS}
    cameras["overhead"] = Camera(cfg=_overhead_cfg())
    sim.reset()
    return robot, box, cameras


def _set_usd_pose(prim_path: str, p, q_xyzw) -> None:
    """Write a world pose straight onto a prim's xform.

    ``Camera.set_world_poses`` goes through a prim view that, in this build,
    leaves the prim at the origin - the overhead camera (posed at spawn time
    through ``OffsetCfg``) is right, the three body-mounted ones were not. The
    USD write is unambiguous, and the renderer reads the same stage.
    """
    import omni.usd
    from pxr import Gf, UsdGeom

    prim = omni.usd.get_context().get_stage().GetPrimAtPath(prim_path)
    xf = UsdGeom.Xformable(prim)
    # Reuse the ops the camera was spawned with. Rebuilding the chain resets the
    # prim's transform stack, and the renderer then reads stale transforms for
    # that camera: the picture is right but speckled with uninitialised pixels.
    ops = xf.GetOrderedXformOps()
    by_type = {op.GetOpType(): op for op in ops}
    translate = by_type.get(UsdGeom.XformOp.TypeTranslate)
    orient = by_type.get(UsdGeom.XformOp.TypeOrient)
    if translate is None or orient is None:
        xf.ClearXformOpOrder()
        translate = xf.AddTranslateOp()
        orient = xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    translate.Set(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])))
    orient.Set(Gf.Quatd(float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])))


def _place(cam: Camera, p, q_xyzw) -> None:
    """Move a camera, keeping the sensor and the stage in agreement.

    ``set_world_poses`` alone leaves the prim at the origin in this build, and
    writing the USD alone leaves the sensor's own view matrix stale - which
    renders the right picture with the wrong history buffer, i.e. coloured
    speckle over everything far away. Do both, in that order.
    """
    import torch

    cam.set_world_poses(
        torch.tensor(np.asarray(p), dtype=torch.float32, device=DEVICE).unsqueeze(0),
        torch.tensor(np.asarray(q_xyzw), dtype=torch.float32, device=DEVICE).unsqueeze(0),
        convention="opengl",
    )
    _set_usd_pose(cam.cfg.prim_path, p, q_xyzw)


def _sync_cameras(robot: Articulation, cameras: dict) -> None:
    """Put every camera at its calibrated mount, in world coordinates.

    The mounts are body-relative, so the chain is body pose -> mount -> USD
    camera convention. Doing it in explicit matrices avoids the two places a
    sign can hide: IsaacLab's ``"ros"`` means the optical frame (+Z forward,
    -Y up), while the calibration is expressed in the robot's ``camera_link``
    (x forward, z up), and a USD camera looks along -Z with +Y up.
    """
    for name, cam in cameras.items():
        if name not in r1.CAMERA_MOUNTS:
            continue  # fixed cameras keep the pose they were spawned with
        body, _, _ = r1.CAMERA_MOUNTS[name]
        idx = robot.data.body_names.index(body)
        p = robot.data.body_pos_w[0, idx].detach().cpu().numpy()
        # IsaacLab 3.0 quaternions are (x, y, z, w) everywhere - ``body_quat_w``
        # included - so this is fed straight to ``quat_to_matrix``. Reordering a
        # quaternion that is already xyzw as if it were wxyz puts the camera at a
        # random orientation, which is exactly what the first renders showed.
        q = robot.data.body_quat_w[0, idx].detach().cpu().numpy()
        rot_body = r1.quat_to_matrix(q)

        pos_rel, rot_rel = r1.camera_pose(name)
        p_cam = p + rot_body @ np.asarray(pos_rel)
        q_cam = r1.matrix_to_quat(rot_body @ r1.quat_to_matrix(np.asarray(rot_rel)))
        _place(cam, p_cam, q_cam)


def _look(
    sim: SimulationContext,
    robot: Articulation,
    box: RigidObject,
    cameras: dict,
    out: Path,
    tag: str,
) -> None:
    """Render every view once and report where each camera actually ended up."""
    _sync_cameras(robot, cameras)
    # The stage write has to reach the renderer before the picture is taken.
    sim.step(render=False)
    robot.update(DT)
    box.update(DT)
    block_pos = box.data.root_pos_w[0].detach().cpu().numpy()
    print(f"\nblock at {np.round(block_pos, 4)}", flush=True)

    # What the stage says, as opposed to what the sensor object thinks: if these
    # disagree, set_world_poses did not reach the prim.
    import omni.usd
    from pxr import Usd, UsdGeom

    stage = omni.usd.get_context().get_stage()
    for name in r1.CAMERA_MOUNTS:
        prim = stage.GetPrimAtPath(f"/World/cam_{name}")
        mat = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        t = np.array(mat.ExtractTranslation())
        view = -np.array(mat)[:3, 2]  # a USD camera looks along its own -Z
        view = view / np.linalg.norm(view)
        to_block = (block_pos - t) / np.linalg.norm(block_pos - t)
        off = float(np.degrees(np.arccos(np.clip(view @ to_block, -1.0, 1.0))))
        print(
            f"    usd {name:10s} at {np.round(t, 4)}  view {np.round(view, 2)}"
            f"  off-axis {off:5.1f} deg",
            flush=True,
        )

    for name, cam in cameras.items():
        cam.update(1.0 / 30.0, force_recompute=True)
        pos = cam.data.pos_w[0].detach().cpu().numpy()
        d = float(np.linalg.norm(pos - block_pos))
        print(f"  {name:10s} at {np.round(pos, 4)}   distance to block {d:.3f} m", flush=True)
        rgb = cam.data.output["rgb"][0, ..., :3].detach().cpu().numpy().astype(np.uint8)
        path = out / f"{tag}_{name}.png"
        Image.fromarray(rgb).convert("RGB").save(path)
        print(f"  {name:10s} -> {path}", flush=True)


def _report_bodies(robot: Articulation) -> None:
    """Print the start pose and where the torso and both wrists ended up.

    The chest camera's mount is defined off ``waist_tilt_link``, so if that link
    is not where the calibration assumes, the picture is taken from somewhere
    else entirely - and a wrong-but-plausible camera is the failure mode this
    whole script exists to catch.
    """
    print("\nstart pose, deviations from r1.START_POSE greater than 0.02 rad:")
    names = list(robot.data.joint_names)
    deviated = 0
    for name, want in r1.START_POSE.items():
        got = float(robot.data.joint_pos[0, names.index(name)])
        if abs(got - want) > 0.02:
            print(f"  {name:24s} want {want:+.3f} got {got:+.3f}")
            deviated += 1
    print(f"  {deviated} deviating")

    print("\nbodies (world):")
    for body in (
        "base_link",
        "waist_gyration_link",
        "waist_tilt_link",
        "r_gripper_base_link",
        "l_gripper_base_link",
    ):
        if body in robot.data.body_names:
            i = robot.data.body_names.index(body)
            p = robot.data.body_pos_w[0, i].detach().cpu().numpy()
            q = robot.data.body_quat_w[0, i].detach().cpu().numpy()
            rot = r1.quat_to_matrix(q)
            print(f"  {body:24s} pos {np.round(p, 4)}")
            for axis, col in (("x", 0), ("y", 1), ("z", 2)):
                print(f"    {axis}_axis-> {np.round(rot[:, col], 3)}")


def main() -> None:
    """Build the workspace at the start pose and save the three views."""
    ws = Workspace()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    sim = SimulationContext(SimulationCfg(dt=DT, device=DEVICE))
    robot, box, cameras = _build(sim, ws, args.block)
    robot.update(DT)
    box.update(DT)
    print(f"spawned: {len(robot.data.joint_names)} joints, block {args.block * 1000:.0f} mm")

    target = robot.data.default_joint_pos.clone()
    names = list(robot.data.joint_names)
    target[0] = torch.tensor(
        [r1.START_POSE[name] for name in names], dtype=target.dtype, device=target.device
    )
    zero = torch.zeros_like(target)
    for _ in range(args.settle):
        # Hold the pose outright rather than tracking it with a PD target: under
        # gravity the position drive settles 38 mrad off at j7 (and 8 joints off
        # by more than 20 mrad in all), which showed the wrist camera a picture
        # of the robot's own arm instead of the workspace. This script exists to
        # show what the cameras see *from the start pose*, so the pose is exact.
        robot.write_joint_state_to_sim(target, zero)
        # The drive has to be told the same pose. Writing only the state leaves
        # the position target at whatever ``reset`` left it (zero), so PD pulls
        # every joint back towards zero during the step and the "held" pose
        # drifts by 50-150 mrad - which is enough to aim the wrist camera at the
        # robot's own forearm.
        robot.set_joint_position_target(target)
        robot.write_data_to_sim()
        sim.step(render=False)
        robot.update(DT)
        box.update(DT)

    _look(sim, robot, box, cameras, out, "start")
    _report_bodies(robot)
    print("\ndone", flush=True)


if __name__ == "__main__":
    main()
    simulation_app.close()
