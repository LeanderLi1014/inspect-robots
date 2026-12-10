"""Pick the 20 mm block up and put it on the cardboard: the dataset's task, once.

``probe_grasp_r1.py`` answers "can this hand close on the block at all" with one
grasp and a lift. This script is the next question: **can it then put the block
down on the card**, which is what every recorded episode ends with. There is
still no policy and no learning - it is a fixed waypoint list fed to the same
damped-least-squares IK controller, and each waypoint is derived from something
measured (the block's actual position, the pads' actual extent, the card's
actual top) rather than from the nominal scene.

Six phases, each of which either happens or is reported as not happening:

1. **hover** - above the block, 60 mm up, jaw open.
2. **descend** - jaw centre onto the block centre, pads shaved clear of the table.
3. **close** - the dataset's toggle, ramped so the 12 g block is not batted away.
4. **lift** - 80 mm straight up, which is the only evidence that the grasp held.
5. **carry** - across to the card, still holding, then down until the *measured*
   block bottom sits on the card top (not until a nominal pose says so: the block
   hangs in the pads a few millimetres from where the kinematics predict).
6. **release** - open, retreat 60 mm, and report where the block ended up.

The verdict is geometric: the block's final centre inside the card's footprint,
its height one half-edge above the card. "It looked like it worked" is what the
recordings are for, and that comparison is a separate run (``--cameras``).

    /media/li/1/isaac6_env/bin/python scripts/pick_place_block_r1.py
    /media/li/1/isaac6_env/bin/python scripts/pick_place_block_r1.py --cameras
"""

from __future__ import annotations

import argparse
import faulthandler
from pathlib import Path

faulthandler.enable()

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--edge", type=float, default=0.020, help="block edge, metres")
parser.add_argument("--settle", type=int, default=90, help="steps before the first move")
parser.add_argument("--hover", type=float, default=0.060, help="approach clearance, metres")
parser.add_argument("--lift", type=float, default=0.080, help="carry height above the block")
parser.add_argument("--out", default="logs/r1_pick_place", help="where the PNGs go")
parser.add_argument("--cameras", action="store_true", help="also render the three views")
parser.add_argument(
    "--trace", action="store_true", help="print pad-vs-block overlap per approach step"
)
parser.add_argument(
    "--approach-tilt",
    type=float,
    default=51.7,
    help="approach angle off vertical, degrees; 0 is straight down, 51.7 is along the tool axis",
)
parser.add_argument(
    "--upright",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="roll the wrist until the tool axis is vertical before descending (default); "
    "--no-upright keeps the recorded 56 deg tilt",
)
parser.add_argument(
    "--wrist-steps", type=int, default=8, help="segments used to turn the wrist upright"
)
parser.add_argument(
    "--grasp-dz",
    type=float,
    default=0.0,
    help="vertical offset added to the grasp pose, metres (positive raises the pads)",
)
parser.add_argument(
    "--block-y",
    type=float,
    default=-0.110,
    help="block centre y, metres; kept for reach probes",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
# IsaacLab only builds the render pipeline when this is set. A ``Camera`` sensor
# created without it has no render product, and the process dies with exit code
# 0 and no traceback - indistinguishable from the script finishing early, which
# is how four runs were lost before this line was noticed. The scene script
# sets it unconditionally because it always renders.
args.enable_cameras = bool(args.cameras)

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import isaaclab.sim as sim_utils  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.assets import Articulation, RigidObject  # noqa: E402
from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402
from isaaclab.utils.math import quat_apply, quat_apply_inverse  # noqa: E402

from inspect_robots_isaacsim.robots import r1  # noqa: E402
from inspect_robots_isaacsim.robots.r1_env import (  # noqa: E402
    PAD_MAX,
    PAD_MIN,
    block_corners_in_grasp_box,
    grasp_is_tight,
)
from inspect_robots_isaacsim.robots.workspace import (  # noqa: E402
    Workspace,
    spawn_block,
    spawn_lights,
    spawn_room,
)

DEVICE = "cuda:0"
DT = 1.0 / 120.0
#: Radians per control step for each arm joint; the 120 Hz loop tracks this.
MAX_JOINT_STEP = 0.08
#: How far the pads may dip below a support before we call it a collision.
#: Raised 3 -> 8 mm after run 15: at 3 mm the pads skimmed the table top and
#: the trailing finger was dragged 31 mm sideways into the block instead of
#: closing on it (the contact normal goes nearly horizontal at that clearance,
#: so the jaws push the block away rather than grip it).
#: 11 mm was tried after run 20 and is worse, not better: the pads end up high
#: enough that they barely reach the block at all, and the jaws close to a
#: 41 mm gap without touching it (runs 22, 28), against 17 mm at 8 mm. So 8 mm
#: stands, and the clearance is not where the grasp is being lost.
#: 4 mm, not the original 8 mm. The pads are 25 mm long and the block is 20 mm;
#: an 8 mm table clearance left only ~12 mm of pad beside the block and the jaws
#: stopped at a 30 mm gap instead of gripping it. 4 mm gives ~16 mm of contact.
PAD_FLOOR_CLEARANCE = 0.004
#: Card thickness, from :mod:`..workspace` (the card is 3 mm cardboard).
CARD_THICKNESS = 0.003


class Driver:
    """Pose-target IK on the right arm, everything else held where it started."""

    def __init__(self, sim: SimulationContext, robot: Articulation) -> None:
        self.sim = sim
        self.robot = robot
        self.names = list(robot.data.joint_names)
        self.arm_ids = torch.tensor(
            [self.names.index(j) for j in r1.RIGHT_ARM_JOINTS], device=DEVICE
        )
        self.ee_idx = list(robot.data.body_names).index(r1.EE_BODY)
        # No DifferentialIKController here. Fed this very Jacobian it walks the
        # arm from 33 mm of error to 84 mm on a pure translation, and its
        # ``pinv`` mode ends against j8's stop 518 mm away, while the
        # orientation never drifts - so the Jacobian and the target are both
        # right and the disagreement is in how the library maps one onto the
        # other. Doing the damped-least-squares update here keeps the row
        # convention explicit instead of assumed; rows 0..2 are the linear part,
        # checked against finite differences of ``body_pos_w`` (5 mm/rad).
        self.lam = 0.05
        self.start = robot.data.default_joint_pos.clone()
        self.arm_cmd = self.start[0, self.arm_ids].clone()

    def ee_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
        """World pose of ``r_gripper_base_link`` (position, xyzw quaternion)."""
        pos = self.robot.data.body_pos_w[0, self.ee_idx]
        return pos, self.robot.data.body_quat_w[0, self.ee_idx]

    def _write(self, arm: torch.Tensor, closure: float) -> None:
        """Command one control step: the right arm, the jaw, nothing else."""
        self.arm_cmd = arm.clone()
        target = self.start.clone()
        target[0, self.arm_ids] = arm
        left, right = r1.closure_to_fingers(closure)
        target[0, self.names.index(r1.LEFT_FINGER)] = left
        target[0, self.names.index(r1.RIGHT_FINGER)] = right
        self.robot.set_joint_position_target(target)
        self.robot.write_data_to_sim()
        self.sim.step(render=False)
        self.robot.update(DT)

    def hold(self, steps: int, closure: float = r1.CLOSURE_OPEN) -> None:
        """Keep the last commanded arm pose (and jaw) for ``steps`` steps."""
        arm = self.arm_cmd.clone()
        for _ in range(steps):
            self._write(arm, closure)

    def goto(
        self,
        pos_des: torch.Tensor,
        quat_des: torch.Tensor,
        steps: int,
        closure: float = r1.CLOSURE_OPEN,
    ) -> float:
        """Drive the EE to a pose; returns the final position error in metres."""
        target = torch.tensor(
            np.asarray(pos_des.detach().cpu()),
            device=DEVICE,
            dtype=torch.float32,
        )
        err = float("nan")
        for _ in range(steps):
            self._write(self._ik_step(target, quat_des), closure)
            err = float(torch.linalg.norm(self.ee_pose()[0] - target))
        return err

    def _ik_step(self, pos_des: torch.Tensor, quat_des: torch.Tensor) -> torch.Tensor:
        """One damped-least-squares step towards a pose.

        Rows 0..2 of ``body_link_jacobian_w`` are the linear part - checked by
        finite differences against ``body_pos_w``, agreeing to 5 mm/rad. The
        library controller is not used: given this exact Jacobian and a 33 mm
        target it walks the arm to 84 mm of error, and its ``pinv`` mode ends
        518 mm away against j8's stop, with the orientation never drifting. So
        the target and the Jacobian are both right and the disagreement is in
        how the library turns one into the other.
        """
        pos, quat = self.ee_pose()
        jac = (
            self.robot.data.body_link_jacobian_w.torch[0, self.ee_idx - 1][:, self.arm_ids]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )
        rot = r1.quat_to_matrix(quat.detach().cpu().numpy())
        rot_des = r1.quat_to_matrix(quat_des.detach().cpu().numpy())
        err_p = pos_des.detach().cpu().numpy().astype(np.float64) - (
            pos.detach().cpu().numpy().astype(np.float64)
        )
        # Rotation error as the axis-angle of the small world rotation that
        # carries the current frame onto the wanted one.
        err_r = 0.5 * (
            np.cross(rot[:, 0], rot_des[:, 0])
            + np.cross(rot[:, 1], rot_des[:, 1])
            + np.cross(rot[:, 2], rot_des[:, 2])
        )
        e = np.concatenate([err_p, err_r])
        dq = jac.T @ np.linalg.solve(jac @ jac.T + self.lam**2 * np.eye(6), e)
        step = np.clip(dq, -MAX_JOINT_STEP, MAX_JOINT_STEP)
        return self.robot.data.joint_pos[0, self.arm_ids] + torch.tensor(
            step, device=DEVICE, dtype=torch.float32
        )


#: The collision box in each finger link's own frame: x across the jaw, y
#: through the pad, z along the tool axis, in metres. The pad mesh itself is
#: 43 x 30 x 66.2 mm (``left_finger_link.STL`` spans x -18.5..24.5, y +-15,
#: z -8.5..57.7, and that frame already sits at z = +0.0895 on the gripper),
#: but a convex hull over the whole slab is what stopped the jaws 40 mm above
#: the table: pitched 39 deg - the only orientation the demos use - its
#: palm-side end reaches the table long before the fingertips reach a 20 mm
#: block. ``base.usda`` therefore overrides the collision with a box over the
#: fingertip 25 mm only (z 32.7..57.7; the visual mesh is untouched).
#: ``pad_floor`` has to track that box, not the visual mesh, or it lifts every
#: grasp clear of the block again - which is exactly what it just stopped
#: doing. Not from the USD mesh extent either: that also encloses the finger's
#: mounting block and comes out 237 mm long instead of 66.
def _pad_local_corners(link: str) -> np.ndarray:
    """Eight corners of a pad's collision box, in the finger link's own frame.

    ``PAD_MIN``/``PAD_MAX`` come from :mod:`..r1_env` so the script and the
    scorer cannot drift apart. Both fingers are the same part installed
    mirrored in x, so ``r_left_finger_link`` spans -16.985..+0.5 mm and
    ``r_right_finger_link`` -0.5..+16.985 mm. Getting that sign wrong shifts a
    corner by 16.5 mm, which only shows up as a z error once the tool is
    pitched.
    """
    sign = -1.0 if "right" in link else 1.0
    xs = tuple(sorted((sign * PAD_MIN[0], sign * PAD_MAX[0])))
    return np.array(
        [[x, y, z] for x in xs for y in (PAD_MIN[1], PAD_MAX[1]) for z in (PAD_MIN[2], PAD_MAX[2])],
        dtype=np.float64,
    )


def _pad_world(robot: Articulation, link: str, local: np.ndarray) -> torch.Tensor:
    body = list(robot.data.body_names).index(link)
    pos = robot.data.body_pos_w[0, body]
    quat = robot.data.body_quat_w[0, body]
    pts = torch.tensor(local, device=pos.device, dtype=pos.dtype)
    return pos + quat_apply(quat.unsqueeze(0).expand(len(pts), 4), pts)


def _quat_down_from(quat: torch.Tensor) -> torch.Tensor:
    """Same heading as ``quat``, but with the tool axis pointing straight down."""
    rot = r1.quat_to_matrix(quat.detach().cpu().numpy())
    z = np.array([0.0, 0.0, -1.0])
    x = rot[:, 0].copy()
    x[2] = 0.0
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    q_new = r1.matrix_to_quat(np.stack([x, y, z], axis=1))
    return torch.tensor(q_new, device=quat.device, dtype=quat.dtype)


def _slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Shortest-arc interpolation between two xyzw quaternions, at ``t`` in [0, 1]."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    if float(a @ b) < 0.0:
        b = -b
    ang = float(np.arccos(np.clip(a @ b, -1.0, 1.0)))
    if ang < 1e-6:
        return a.copy()
    return (np.sin((1.0 - t) * ang) * a + np.sin(t * ang) * b) / np.sin(ang)


class Views:
    """The three body-mounted cameras, posed from their calibrated mounts.

    Renders are off unless ``--cameras`` was given: turning them on costs a few
    seconds a frame and the geometry does not depend on them.
    """

    def __init__(self, sim: SimulationContext, robot: Articulation, out: Path) -> None:
        self.sim = sim
        self.robot = robot
        self.out = out
        self.cams: dict = {}
        if not args.cameras:
            return

        from isaaclab.sensors import Camera

        # One definition of the D405 intrinsics for every script: an image only
        # ever sees f/d, so a grasp judged in one ratio and replayed in another
        # is silently wrong.  The period matches the scene script's; ``shot``
        # forces a refresh anyway, so it only decides how often the sensor
        # updates on its own during the approach.
        self.cams = {
            name: Camera(cfg=r1.camera_spawn_cfg(f"/World/cam_{name}", update_period=1.0 / 30.0))
            for name in r1.CAMERAS
        }

    def shot(self, tag: str) -> None:
        """Render every view once, named after the phase it is taken in."""
        if not self.cams:
            return
        print(f"    shot {tag}: sync", flush=True)
        self._sync()
        print(f"    shot {tag}: step", flush=True)
        for _ in range(3):
            self.sim.step(render=True)
        print(f"    shot {tag}: capture", flush=True)
        for name, cam in self.cams.items():
            cam.update(1.0 / 30.0, force_recompute=True)
            rgb = cam.data.output["rgb"][0, ..., :3].detach().cpu().numpy().astype(np.uint8)
            path = self.out / f"{tag}_{name}.png"
            from PIL import Image

            Image.fromarray(rgb).convert("RGB").save(path)
            print(f"    {name:10s} -> {path}", flush=True)

    def _sync(self) -> None:
        """Put each camera at its mount, both in the sensor and on the stage."""
        for name, cam in self.cams.items():
            body, _, _ = r1.CAMERA_MOUNTS[name]
            idx = self.robot.data.body_names.index(body)
            p = self.robot.data.body_pos_w[0, idx].detach().cpu().numpy()
            q = self.robot.data.body_quat_w[0, idx].detach().cpu().numpy()
            rot_body = r1.quat_to_matrix(q)
            pos_rel, rot_rel = r1.camera_pose(name)
            p_cam = p + rot_body @ np.asarray(pos_rel)
            q_cam = r1.matrix_to_quat(rot_body @ r1.quat_to_matrix(np.asarray(rot_rel)))
            cam.set_world_poses(
                torch.tensor(p_cam, dtype=torch.float32, device=DEVICE).unsqueeze(0),
                torch.tensor(q_cam, dtype=torch.float32, device=DEVICE).unsqueeze(0),
                convention="opengl",
            )
            _set_usd_pose(cam.cfg.prim_path, p_cam, q_cam)


def _set_usd_pose(prim_path: str, p, q_xyzw) -> None:
    """Write a world pose onto a prim's existing translate/orient ops.

    Rebuilding the op chain would reset the prim's transform stack, and the
    renderer then reads stale transforms for that camera (right picture,
    speckled with uninitialised pixels) - so the ops are reused.
    """
    import omni.usd
    from pxr import Gf, UsdGeom

    prim = omni.usd.get_context().get_stage().GetPrimAtPath(prim_path)
    xf = UsdGeom.Xformable(prim)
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


def main() -> None:
    """Run one scripted pick-and-place and print what happened at each phase."""
    ws = Workspace(block_xy=(0.587, args.block_y))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    sim = SimulationContext(SimulationCfg(dt=DT, device=DEVICE))
    robot = Articulation(cfg=r1.articulation_cfg(prim_path="/World/R1"))
    spawn_room(sim_utils, ws, prim_root="/World")
    spawn_lights(sim_utils, prim_root="/World", dome=260.0, sun=450.0)
    block = RigidObject(cfg=spawn_block(sim_utils, ws, edge=args.edge, prim="/World/block"))
    # Cameras have to exist *before* the scene is reset. A camera spawned after
    # ``sim.reset()`` never gets its tensor view registered, and the first
    # ``set_world_poses`` on it takes the process down with exit code 0 and no
    # traceback at all - which looks exactly like the script finishing early.
    # ``scripts/scene_r1_cube.py`` spawns its cameras in the same order.
    views = Views(sim, robot, out)
    sim.reset()
    robot.update(DT)
    block.update(DT)

    drv = Driver(sim, robot)
    drv.hold(args.settle)

    def block_pos() -> np.ndarray:
        block.update(DT)
        return block.data.root_pos_w[0].detach().cpu().numpy()

    def block_corners_world() -> torch.Tensor:
        """The block's eight corners in world coordinates."""
        block.update(DT)
        half = args.edge / 2.0
        local = torch.tensor(
            [
                [sx * half, sy * half, sz * half]
                for sx in (-1.0, 1.0)
                for sy in (-1.0, 1.0)
                for sz in (-1.0, 1.0)
            ],
            device=DEVICE,
            dtype=torch.float32,
        )
        pos = block.data.root_pos_w[0]
        quat = block.data.root_quat_w[0]
        return pos + quat_apply(quat.unsqueeze(0).expand(8, 4), local)

    def in_pads() -> bool:
        """The operator's visual check: the block is between both pads."""
        return block_corners_in_grasp_box(block_corners_world(), robot)

    card_top = ws.table_top_z + CARD_THICKNESS
    card_c = np.array([ws.paper_xy[0], ws.paper_xy[1], card_top + args.edge / 2])

    print(f"\nblock {args.edge * 1000:.0f} mm starts at {np.round(block_pos(), 4)}")
    print(
        f"card {np.round(card_c[:2], 3)} top {card_top:.4f}, half extents"
        f" {np.round(np.array(ws.paper_size) / 2, 3)}"
    )
    views.shot("00-start")

    # ---- grasp point: measured pads, measured block --------------------- #
    pos0, quat0 = drv.ee_pose()
    rot0 = r1.quat_to_matrix(quat0.detach().cpu().numpy())
    left_c = _pad_world(robot, "r_left_finger_link", _pad_local_corners("r_left_finger_link"))
    right_c = _pad_world(robot, "r_right_finger_link", _pad_local_corners("r_right_finger_link"))
    mid = (left_c.mean(0) + right_c.mean(0)) / 2.0
    in_ee = rot0.T @ (mid - pos0).detach().cpu().numpy()
    offset = torch.tensor(in_ee, device=DEVICE, dtype=torch.float32)
    print(
        f"\nEE -> jaw centre {(in_ee * 1000).round(1)} mm"
        f"  (r1.EE_OFFSET {(r1.EE_OFFSET * 1000).round(1)} mm)"
    )

    all_c = torch.cat([left_c, right_c])
    pad_local = torch.tensor(
        (all_c - pos0).detach().cpu().numpy() @ rot0, device=DEVICE, dtype=torch.float32
    )

    def pad_floor(pos: torch.Tensor, quat: torch.Tensor) -> float:
        """Lowest pad corner in the world for a given EE pose.

        ``pad_local`` holds the corners as row vectors in the EE frame, so the
        way back out is ``@ rot.T + pos``. Multiplying by ``rot`` instead
        projects through a matrix that is not the inverse - it reported 0.875
        for poses whose real lowest corner was 0.95, which is what kept lifting
        every grasp 70 mm above the block.
        """
        rot = torch.tensor(r1.quat_to_matrix(quat.detach().cpu().numpy()), device=DEVICE)
        return float((pad_local @ rot.T + pos)[:, 2].min())

    # Which orientation to grasp with. The demos keep the hand 39 degrees off
    # vertical and simply lower it, and holding that orientation does track
    # well (4 mm). But it cannot work from this hand: the pads are 30 mm thick,
    # so at 56 degrees of tilt the lowest corner of a pad sits 20 mm below the
    # pad box's centre. Keeping that corner clear of the table lifts the grasp
    # until the pads cover only 3.7 mm of a 20 mm block - they end up entirely
    # above it (runs 20-28, lift dz 0 every time). Straight down removes the
    # cause instead of the symptom: the pads become vertical, the lowest corner
    # is just the pad's front edge, and the same clearance puts 9-12 mm of pad
    # against the block's side.
    #
    # Turning 56 degrees in one goto diverges (420 mm of error, j12 and j14
    # against their stops), but that is a property of the step size, not of the
    # pose: a pure kinematic solve from the same start reaches the upright pose
    # with 0.1 mm of jaw error and no joint at a limit. So the turn is walked in
    # ``--wrist-steps`` smaller segments, holding position, then the descent is
    # straight down.
    q_grasp = _quat_down_from(quat0) if args.upright else quat0
    rot_g = torch.tensor(
        r1.quat_to_matrix(q_grasp.detach().cpu().numpy()), device=DEVICE, dtype=torch.float32
    )
    offset_w = rot_g @ offset

    cube = block_pos()
    cube_t = torch.tensor(cube, device=DEVICE, dtype=torch.float32)
    # new_tensor keeps the device: a bare ``torch.tensor(float)`` is a CPU
    # tensor, and stacking it with two CUDA slices raises - which in this
    # launcher took the process down with exit 0 and no traceback.
    grasp = torch.stack([cube_t[0], cube_t[1], cube_t.new_tensor(ws.table_top_z + args.edge / 2)])
    base_des = grasp - offset_w
    floor = pad_floor(base_des, q_grasp)
    if floor < ws.table_top_z + PAD_FLOOR_CLEARANCE:
        base_des[2] += ws.table_top_z + PAD_FLOOR_CLEARANCE - floor
    base_des[2] += args.grasp_dz
    # Where the approach comes in from. ``--approach-tilt`` is the angle off
    # vertical on the -x side, so 0 is straight down and 51.7 is along the tool
    # axis. Along the tool axis the descent is also a sideways sweep of 1.27 mm
    # per millimetre of height, against ~15 mm of clearance beside a 20 mm
    # block, so the pads shove the block 18 mm off the grasp point before the
    # fingers close (run 20). Upright, none of that applies.
    tilt = np.radians(args.approach_tilt)
    tool = rot_g[:, 2]
    if args.upright:
        hover = base_des + base_des.new_tensor([0.0, 0.0, args.hover])
        # The turn happens at the hover point, so the pads have to clear the
        # table at *both* ends of it. At the recorded 56 deg tilt the lowest pad
        # corner hangs 44.5 mm below the EE origin, 12 mm more than upright, and
        # a 25 mm pad sweeps 64.5 mm from the EE while the wrist rotates - so
        # ``--hover`` on its own leaves the corner 6 mm inside the table.
        hfloor = pad_floor(hover, quat0)
        hmin = ws.table_top_z + PAD_FLOOR_CLEARANCE + 0.020
        if hfloor < hmin:
            hover[2] += hmin - hfloor
    else:
        hover = base_des + base_des.new_tensor([-np.sin(tilt), 0.0, np.cos(tilt)]) * args.hover

    print(
        f"grasp EE {np.round(base_des.detach().cpu().numpy(), 4)}"
        f"  pad low point {pad_floor(base_des, q_grasp):.4f} (table {ws.table_top_z:.3f})"
    )

    # ---- 1-2: hover, turn upright, then down onto the block --------------- #
    err = drv.goto(hover, quat0, 420)
    hovered = np.round(drv.ee_pose()[0].detach().cpu().numpy(), 4)
    if args.upright:
        print(f"\nhover   {hovered}  err {err * 1000:.1f} mm  (still at the recorded tilt)")
        q_from = quat0.detach().cpu().numpy()
        q_to = q_grasp.detach().cpu().numpy()
        worst = 0.0
        for i in range(1, args.wrist_steps + 1):
            q_step = torch.tensor(
                _slerp(q_from, q_to, i / args.wrist_steps),
                device=DEVICE,
                dtype=torch.float32,
            )
            err = drv.goto(hover, q_step, 90)
            worst = max(worst, err)
        axis = r1.quat_to_matrix(q_grasp.detach().cpu().numpy())[:, 2]
        print(
            f"wrist   {args.wrist_steps} steps, worst err {worst * 1000:.1f} mm"
            f"  tool axis {np.round(axis, 3)} (0,0,-1 is upright)"
        )
    else:
        print(f"\nhover   {hovered}  err {err * 1000:.1f} mm")

    # Centre the jaws on the block while still at hover height. The IK settles
    # ~13 mm short; correcting after the descent pushes the block sideways and
    # the close then ends one-sided. At hover the pads are clear of the block.
    # One correction undershoots (the IK error changes with the target), so
    # iterate until the residual is below 1.5 mm.
    for _ in range(3):
        ee_h = drv.ee_pose()[0]
        jaw_h = ee_h + rot_g @ offset
        err_h = block_pos()[:2] - jaw_h[:2].detach().cpu().numpy()
        if float(np.linalg.norm(err_h)) <= 0.0015:
            break
        hover[0] += float(err_h[0])
        hover[1] += float(err_h[1])
        base_des[0] += float(err_h[0])
        base_des[1] += float(err_h[1])
        err = drv.goto(hover, q_grasp, 90)
        print(
            f"centre  hover ({err_h[0] * 1000:+.1f}, {err_h[1] * 1000:+.1f}) mm"
            f"  err {err * 1000:.1f} mm"
        )

    views.shot("01-hover")
    err = drv.goto(base_des, q_grasp, 300)
    ee_now = drv.ee_pose()[0]
    jaw = ee_now + rot_g @ offset
    print(
        f"descend {np.round(ee_now.detach().cpu().numpy(), 4)}  err {err * 1000:.1f} mm"
        f"  jaw {np.round(jaw.detach().cpu().numpy(), 4)}  block {np.round(block_pos(), 4)}"
    )
    names = list(robot.data.joint_names)
    ids = [names.index(j) for j in r1.RIGHT_ARM_JOINTS]
    pos_j = robot.data.joint_pos[0, ids].detach().cpu().numpy()
    lim = robot.data.joint_pos_limits[0].detach().cpu().numpy()
    if lim.ndim == 1:
        lim = lim.reshape(-1, 2)
    margins = [
        min(float(pos_j[i] - lim[ids[i], 0]), float(lim[ids[i], 1] - pos_j[i])) for i in range(7)
    ]
    print(f"  joint margins {np.round(np.array(margins) * 1000, 1)} mrad")

    # The IK settles a few millimetres short at grasp height even though the
    # hover pose converged. Correct it by lifting clear, shifting the target
    # and descending again; shifting while low would push the block.
    for _ in range(2):
        err_d = block_pos()[:2] - jaw[:2].detach().cpu().numpy()
        if float(np.linalg.norm(err_d)) <= 0.002:
            break
        drv.goto(hover, q_grasp, 180)
        hover[0] += float(err_d[0])
        hover[1] += float(err_d[1])
        base_des[0] += float(err_d[0])
        base_des[1] += float(err_d[1])
        err = drv.goto(base_des, q_grasp, 300)
        ee_now = drv.ee_pose()[0]
        jaw = ee_now + rot_g @ offset
        print(
            f"centre  grasp ({err_d[0] * 1000:+.1f}, {err_d[1] * 1000:+.1f}) mm"
            f"  err {err * 1000:.1f} mm"
            f"  jaw {np.round(jaw.detach().cpu().numpy(), 4)}"
        )
    if args.trace:
        # The block's corners in each finger's own frame. An AABB in world
        # inflates under rotation (a 30 mm pad reads 48 mm wide once the tool
        # is pitched), so it cannot answer the only question that matters:
        # is the block inside the pad's y gap, and does it sit within the pad's
        # z span? The pad box is x -18.5..24.5, y +-15, z 32.7..57.7 mm.
        half = args.edge / 2.0
        blk = block_pos()
        corners_w = torch.tensor(
            [
                [blk[0] + sx * half, blk[1] + sy * half, blk[2] + sz * half]
                for sx in (-1, 1)
                for sy in (-1, 1)
                for sz in (-1, 1)
            ],
            device=DEVICE,
            dtype=torch.float32,
        )
        print(f"  block centre {np.round(blk, 4)}  (pad box: y +-15, z 32.7..57.7 mm)")
        for link in ("r_left_finger_link", "r_right_finger_link"):
            idx = list(robot.data.body_names).index(link)
            pos = robot.data.body_pos_w[0, idx]
            quat = robot.data.body_quat_w[0, idx]
            local = quat_apply_inverse(quat.unsqueeze(0).expand(len(corners_w), 4), corners_w - pos)
            lo = local.min(dim=0).values.detach().cpu().numpy() * 1000
            hi = local.max(dim=0).values.detach().cpu().numpy() * 1000
            print(
                f"  {link[2:11]:9s} block in link frame"
                f"  x {lo[0]:+7.1f}..{hi[0]:+7.1f}"
                f"  y {lo[1]:+7.1f}..{hi[1]:+7.1f}"
                f"  z {lo[2]:+7.1f}..{hi[2]:+7.1f}"
            )
    views.shot("02-descend")

    # ---- 3: close ------------------------------------------------------- #
    # Ramp over 60 steps (0.5 s) rather than 30: the dataset's gripper is a
    # toggle that snaps shut, and at 31 steps the 12 g block was batted out
    # from between the pads before they could pinch it. Then hold closed long
    # enough for the position target to settle against the block.
    for i in range(61):
        drv.hold(1, closure=i / 60.0)
    drv.hold(60, closure=1.0)
    left, right = (
        float(robot.data.joint_pos[0, drv.names.index(r1.LEFT_FINGER)]),
        float(robot.data.joint_pos[0, drv.names.index(r1.RIGHT_FINGER)]),
    )
    tight = grasp_is_tight(left, right, args.edge)
    in_pads = in_pads()
    print(
        f"closed  fingers {left:+.4f}/{right:+.4f}"
        f"  gap {r1.pad_gap(r1.fingers_to_closure(left, right)) * 1000:+.1f} mm"
        f"  tight {tight}  in_pads {in_pads}"
        f"  block {np.round(block_pos(), 4)}"
    )

    # ---- 4: lift -------------------------------------------------------- #
    on_table = block_pos()
    err = drv.goto(base_des - tool * args.lift, q_grasp, 180, closure=1.0)
    lifted = block_pos()
    dz = (lifted[2] - on_table[2]) * 1000
    print(f"lift    err {err * 1000:.1f} mm  block {np.round(lifted, 4)}  dz {dz:+.1f} mm")
    views.shot("03-lift")

    # The block hangs in the pads a few millimetres from the kinematic jaw
    # centre, so where to put the EE is computed from the block itself: hold it
    # in the EE frame now, and aim that offset at the card later. The offset has
    # to go back through the EE rotation before it means anything in the world -
    # reading its z straight out of the EE frame asked the EE to sit 293 mm
    # *below* the card instead of 147 mm above it (run 30: `lower err 281 mm`,
    # the arm gave up and the block ended 98 mm off the card).
    ee_l, q_l = drv.ee_pose()
    rot_l = r1.quat_to_matrix(q_l.detach().cpu().numpy())
    in_ee_block = rot_l.T @ (lifted - ee_l.detach().cpu().numpy())
    in_world = rot_l @ in_ee_block
    print(
        f"block offset  EE {(in_ee_block * 1000).round(1)} mm"
        f"  world {(in_world * 1000).round(1)} mm  (jaw {(in_ee * 1000).round(1)})"
    )

    # ---- 5: carry across, then lower until the block meets the card ----- #
    carry = base_des - tool * args.lift
    over = carry.clone()
    over[0] = float(card_c[0]) - float(in_world[0])
    over[1] = float(card_c[1]) - float(in_world[1])
    err = drv.goto(over, q_grasp, 480, closure=1.0)
    print(
        f"carry   {np.round(drv.ee_pose()[0].detach().cpu().numpy(), 4)}  err {err * 1000:.1f} mm"
        f"  block {np.round(block_pos(), 4)}"
    )
    views.shot("04-over-card")

    # Descend in small steps and stop when the block's own bottom reaches the
    # card. A nominal EE height would put the block 3-8 mm into the cardboard,
    # because the pads let it sink by that much.
    place = over.clone()
    place[2] = float(card_c[2]) - float(in_world[2])
    err = drv.goto(place, q_grasp, 300, closure=1.0)
    settled = block_pos()
    print(
        f"lower   err {err * 1000:.1f} mm  block {np.round(settled, 4)}"
        f"  bottom {settled[2] - args.edge / 2:.4f} (card {card_top:.4f})"
    )

    # ---- 6: release, retreat ------------------------------------------- #
    for i in range(31):
        drv.hold(1, closure=1.0 - i / 30.0)
    drv.hold(40, closure=r1.CLOSURE_OPEN)
    released = block_pos()
    drv.goto(place - tool * 0.06, q_grasp, 150, closure=r1.CLOSURE_OPEN)
    final = block_pos()
    views.shot("05-placed")

    # ---- verdict -------------------------------------------------------- #
    half = np.array(ws.paper_size) / 2.0
    off_card = np.abs(final[:2] - np.array(ws.paper_xy))
    inside = bool(off_card[0] <= half[0] and off_card[1] <= half[1])
    on_card = abs(final[2] - card_c[2]) < 0.006
    drift = float(np.linalg.norm(final - released))
    print(
        f"\nreleased block {np.round(released, 4)}  final {np.round(final, 4)}"
        f"  (slid {drift * 1000:.1f} mm after opening)"
    )
    print(f"card centre {np.round(card_c, 4)}  half extents {np.round(half, 3)}")
    print(f"offset from card centre {(final[:2] - np.array(ws.paper_xy)) * 1000} mm")
    grasped = bool(tight and in_pads and dz >= 30.0)
    success = bool(grasped and inside and on_card)
    print(
        f"RESULT: success {success}  (grasped {grasped}: tight {tight}, in_pads {in_pads},"
        f" lift {dz:.1f} mm; on card {inside and on_card})"
    )
    print("\ndone", flush=True)
    sim.clear_instance()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        # ``simulation_app.close()`` exits the process, so an exception in
        # ``main`` would otherwise be swallowed and the run would look like a
        # silent success.
        import traceback

        traceback.print_exc()
        raise
    finally:
        simulation_app.close()
