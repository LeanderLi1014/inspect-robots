"""Can the r1 actually pick up the 20 mm block? One grasp, no policy.

The stroke measurement (``probe_r1.py``) says the jaw opens to 48.3 mm, which is
28 mm wider than the block, so the arithmetic says yes. Arithmetic is not a
grasp: this script closes the loop once and reports what happened.

It is deliberately not a task environment. There is no observation, no reward,
no policy - an EEF pose target is fed to a damped-least-squares IK controller
and the arm is asked to go there, the jaw is closed by the same
:func:`..r1.closure_to_fingers` mapping the dataset uses, and the block either
leaves the table or it does not.

Three things get measured on the way, because each one can veto a grasp on its
own and none of them is visible in the USD text:

  1. where the pads really are relative to ``r_gripper_base_link`` (the grasp
     point, i.e. whether ``r1.EE_OFFSET`` is telling the truth)
  2. how far the pad bodies extend below the grasp point - a 20 mm block means
     the pads have to come down to it without digging into the table
  3. whether the start pose can even reach down to the block with the wrist
     vertical, or only at the angle the demonstrations use

    /media/li/1/isaac6_env/bin/python scripts/probe_grasp_r1.py
"""

from __future__ import annotations

import argparse
import faulthandler

faulthandler.enable()

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--edge", type=float, default=0.020, help="block edge, metres")
parser.add_argument("--settle", type=int, default=90, help="steps before the first grasp")
parser.add_argument("--hover", type=float, default=0.06, help="approach clearance, metres")
parser.add_argument("--lift", type=float, default=0.08, help="lift height, metres")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = False

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import isaaclab.sim as sim_utils  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.assets import Articulation, RigidObject  # noqa: E402
from isaaclab.controllers import (  # noqa: E402
    DifferentialIKController,
    DifferentialIKControllerCfg,
)
from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402
from isaaclab.utils.math import quat_apply  # noqa: E402

from inspect_robots_isaacsim.robots import r1  # noqa: E402
from inspect_robots_isaacsim.robots.workspace import (  # noqa: E402
    Workspace,
    spawn_block,
    spawn_room,
)

DEVICE = "cuda:0"
DT = 1.0 / 120.0
#: Radians per control step for each arm joint. Small enough that the 120 Hz
#: position loop can track it; large enough to cross the workspace in ~2 s.
MAX_JOINT_STEP = 0.05
#: How far the pads may dip below the table top before we call it a collision.
PAD_FLOOR_CLEARANCE = 0.003


class Driver:
    """Position-target driver for the r1: IK on the right arm, everything else held."""

    def __init__(self, sim: SimulationContext, robot: Articulation) -> None:
        self.sim = sim
        self.robot = robot
        self.names = list(robot.data.joint_names)
        self.arm_ids = torch.tensor(
            [self.names.index(j) for j in r1.RIGHT_ARM_JOINTS], device=DEVICE
        )
        self.ee_idx = list(robot.data.body_names).index(r1.EE_BODY)
        self.ik = DifferentialIKController(
            DifferentialIKControllerCfg(
                command_type="pose", use_relative_mode=False, ik_method="dls"
            ),
            num_envs=1,
            device=DEVICE,
        )
        self.start = robot.data.default_joint_pos.clone()
        #: The arm's commanded pose. Read from the config, not from the
        #: measurement: at t=0 the articulation's state buffer can still read
        #: zero, and "hold whatever is measured" then holds the wrong pose
        #: instead of the start pose (measured 2026-12-03: the whole right arm
        #: sat at 0 rad, a metre from the table).
        self.arm_cmd = self.start[0, self.arm_ids].clone()

    # -- state ------------------------------------------------------------- #
    def ee_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
        """World pose of ``r_gripper_base_link`` (position, xyzw quat)."""
        return self.robot.data.body_pos_w[0, self.ee_idx], self.robot.data.body_quat_w[
            0, self.ee_idx
        ]

    def fingers(self) -> tuple[float, float]:
        """Both finger joint positions, in metres of stroke."""
        return (
            float(self.robot.data.joint_pos[0, self.names.index(r1.LEFT_FINGER)]),
            float(self.robot.data.joint_pos[0, self.names.index(r1.RIGHT_FINGER)]),
        )

    # -- stepping ---------------------------------------------------------- #
    def _write(self, arm: torch.Tensor, closure: float) -> None:
        """Command one control step: the arm, the jaw, and nothing else."""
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
        """Keep the last commanded arm pose (and jaw) for a while."""
        arm = self.arm_cmd.clone()
        for _ in range(steps):
            self._write(arm, closure)

    def home(self, steps: int = 120) -> None:
        """Go back to the dataset's start pose, jaws open."""
        self.arm_cmd = self.start[0, self.arm_ids].clone()
        self.hold(steps)

    def goto(
        self,
        pos_des: torch.Tensor,
        quat_des: torch.Tensor,
        steps: int,
        closure: float = r1.CLOSURE_OPEN,
    ) -> float:
        """Drive the EE to a pose. Returns the final position error, in metres."""
        cmd = torch.cat([pos_des, quat_des]).unsqueeze(0)
        err = float("nan")
        for _ in range(steps):
            pos, quat = self.ee_pose()
            jac = self.robot.data.body_link_jacobian_w.torch[
                0, self.ee_idx - 1
            ]  # (6, num_dofs); the fixed root's row is not in this array
            arm = self.robot.data.joint_pos[0, self.arm_ids].clone()
            self.ik.set_command(cmd)
            want = self.ik.compute(
                pos.unsqueeze(0),
                quat.unsqueeze(0),
                jac[:, self.arm_ids].unsqueeze(0),
                arm.unsqueeze(0),
            )[0]
            step = torch.clamp(want - arm, -MAX_JOINT_STEP, MAX_JOINT_STEP)
            self._write(arm + step, closure)
            err = float(torch.linalg.norm(self.ee_pose()[0] - pos_des))
        return err


def _pad_local_corners(link: str) -> np.ndarray:
    """Eight corners of a pad's bounding box, in the pad link's own frame.

    The extent of the mesh is not in the link frame: the finger geometry is an
    instance whose transform places it on the link, and skipping that transform
    puts the pads about a metre away from the robot (measured 2026-12-03). So
    the mesh extent is composed with the mesh's authored transform relative to
    the link, which is static and correct, and only the *body* pose is taken
    from PhysX - a USD BBoxCache would not follow PhysX at all.
    """
    import omni.usd
    from pxr import Gf, Usd, UsdGeom

    stage = omni.usd.get_context().get_stage()
    root = stage.GetPrimAtPath("/World/R1")
    link_prim, mesh_prim = None, None
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if link_prim is None and prim.GetName() == link:
            link_prim = prim
        elif (
            link_prim is not None
            and prim.GetTypeName() == "Mesh"
            and str(prim.GetPath()).startswith(link_prim.GetPath().pathString + "/")
        ):
            mesh_prim = prim
            break
    if link_prim is None or mesh_prim is None:
        raise RuntimeError(f"no geometry under {link}")

    ext = UsdGeom.Mesh(mesh_prim).GetExtentAttr().Get()
    t_link = UsdGeom.Xformable(link_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    t_mesh = UsdGeom.Xformable(mesh_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    t_rel = t_link.GetInverse() * t_mesh

    corners = [
        t_rel.Transform(Gf.Vec3d(x, y, z))
        for x in (ext[0][0], ext[1][0])
        for y in (ext[0][1], ext[1][1])
        for z in (ext[0][2], ext[1][2])
    ]
    return np.array([[c[0], c[1], c[2]] for c in corners], dtype=np.float64)


def _pad_world(robot: Articulation, link: str, local: np.ndarray) -> torch.Tensor:
    """Pad box corners in world, at the pad's current (PhysX) pose."""
    body = list(robot.data.body_names).index(link)
    pos = robot.data.body_pos_w[0, body]
    quat = robot.data.body_quat_w[0, body]
    pts = torch.tensor(local, device=pos.device, dtype=pos.dtype)
    return pos + quat_apply(quat.unsqueeze(0).expand(len(pts), 4), pts)


def _quat_down_from(quat: torch.Tensor) -> torch.Tensor:
    """Same heading as ``quat``, but with the tool axis pointing straight down.

    The gripper's +z points down its own fingers (that is what ``EE_OFFSET``
    encodes), so "vertical grasp" means R @ [0, 0, 1] = [0, 0, -1]. The heading
    (base +x projected onto the table) is kept, which keeps the same approach
    side of the block.
    """
    q = quat.detach().cpu().numpy()
    rot = r1.quat_to_matrix(q)
    z = np.array([0.0, 0.0, -1.0])
    x = rot[:, 0].copy()
    x[2] = 0.0
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    tgt = np.stack([x, y, z], axis=1)
    q_new = r1.matrix_to_quat(tgt)
    return torch.tensor(q_new, device=quat.device, dtype=quat.dtype)


def main() -> None:
    """Measure the pads, sanity-check the controller, then try two grasps."""
    ws = Workspace()
    sim = SimulationContext(SimulationCfg(dt=DT, device=DEVICE))
    robot = Articulation(cfg=r1.articulation_cfg(prim_path="/World/R1"))
    spawn_room(sim_utils, ws, prim_root="/World")
    block = RigidObject(cfg=spawn_block(sim_utils, ws, edge=args.edge, prim="/World/block"))
    sim.reset()
    robot.update(DT)
    block.update(DT)

    drv = Driver(sim, robot)
    drv.hold(args.settle)

    off = [
        (n, r1.START_POSE[n], float(robot.data.joint_pos[0, drv.names.index(n)]))
        for n in r1.START_POSE
    ]
    bad = [(n, w, g) for n, w, g in off if abs(g - w) > 0.02]
    print(f"\nstart pose: {len(bad)} of {len(off)} joints deviate more than 0.02 rad")
    for n, w, g in bad:
        print(f"  {n:24s} want {w:+.3f} got {g:+.3f}")

    def block_pos() -> np.ndarray:
        block.update(DT)
        return block.data.root_pos_w[0].detach().cpu().numpy()

    print(f"\nblock {args.edge * 1000:.0f} mm at {np.round(block_pos(), 4)}")
    print(f"table top {ws.table_top_z:.3f}")

    # ---- geometry the USD text cannot give us ---------------------------- #
    print(f"EE ({r1.EE_BODY}) at {np.round(drv.ee_pose()[0].cpu().numpy(), 4)}")
    pads = {}
    for link in ("r_left_finger_link", "r_right_finger_link"):
        c = _pad_world(robot, link, _pad_local_corners(link))
        lo, hi = c.min(0).values, c.max(0).values
        pads[link] = c
        size = (hi - lo).detach().cpu().numpy()
        print(
            f"{link:20s} world box [{lo[0].item():+.3f},{lo[1].item():+.3f},{lo[2].item():+.3f}]"
            f" .. [{hi[0].item():+.3f},{hi[1].item():+.3f},{hi[2].item():+.3f}]"
            f"  size {(size * 1000).round(1)} mm"
        )

    left_c, right_c = pads["r_left_finger_link"], pads["r_right_finger_link"]
    pos0, quat0 = drv.ee_pose()
    rot_ee = r1.quat_to_matrix(quat0.cpu().numpy())
    mid = (left_c.mean(0) + right_c.mean(0)) / 2.0
    delta = (mid - pos0).cpu().numpy()
    in_ee = rot_ee.T @ delta
    print(f"\njaw centre in world {np.round(mid.cpu().numpy(), 4)}")
    print(
        f"  EE -> jaw: {(delta * 1000).round(1)} mm  |{(np.linalg.norm(delta) * 1000):.1f}| mm,"
        f" R orthonormal: {np.allclose(rot_ee.T @ rot_ee, np.eye(3), atol=1e-5)}"
    )
    print(
        f"jaw centre in EE frame {(in_ee * 1000).round(1)} mm"
        f"  (EE_OFFSET {(r1.EE_OFFSET * 1000).round(1)} mm)"
    )

    # Pad boxes relative to the EE frame: lets us predict, for any pose we are
    # about to command, how far below the table the pads would go.
    all_c = torch.cat([left_c, right_c])
    pad_local = torch.tensor(
        (all_c - pos0).cpu().numpy() @ rot_ee, device=DEVICE, dtype=torch.float32
    )  # (16, 3), row-vector convention: v_local = v_world @ R
    # The offset IK has to use is the measured one, not the authored one: the
    # pad bodies reach 114 mm down the tool axis while ``r1.EE_OFFSET`` says
    # 89.5 mm, which would leave the block 25 mm behind the middle of the pads.
    offset_meas = torch.tensor(in_ee, device=DEVICE, dtype=torch.float32)
    print(
        f"pad low point is {-pad_local[:, 2].min().item() * 1000:.1f} mm below the EE origin,"
        f" {-pad_local[:, 2].min().item() * 1000 + in_ee[2] * 1000:.1f} mm below the jaw centre"
    )
    print(
        f"grasp offset: measured {(in_ee * 1000).round(1)} mm vs r1.EE_OFFSET"
        f" {(r1.EE_OFFSET * 1000).round(1)} mm -> using the measurement"
    )

    # ---- sanity check the controller before trusting it with a verdict -- #
    print("\ncontroller sanity, 100 mm moves from the start pose:")
    for label, vec in (
        ("world +x", torch.tensor([1.0, 0.0, 0.0], device=DEVICE)),
        ("world -z", torch.tensor([0.0, 0.0, -1.0], device=DEVICE)),
        (
            "down tool",
            torch.tensor(
                r1.quat_to_matrix(quat0.cpu().numpy())[:, 2], device=DEVICE, dtype=torch.float32
            ),
        ),
    ):
        drv.home(60)
        p_start, q_start = drv.ee_pose()
        err = drv.goto(p_start + vec * 0.10, q_start, 240)
        p_end, _ = drv.ee_pose()
        print(
            f"  {label:10s}: asked 100 mm, moved"
            f" {float(torch.linalg.norm(p_end - p_start)) * 1000:6.1f} mm,"
            f" residual {err * 1000:6.1f} mm"
        )

    lim = robot.data.joint_pos_limits[0].cpu().numpy()

    def pad_floor(pos: torch.Tensor, quat: torch.Tensor) -> float:
        rot = torch.tensor(r1.quat_to_matrix(quat.cpu().numpy()), device=DEVICE)
        return float((pad_local @ rot + pos)[:, 2].min())  # row vectors: world = local @ R

    # ---- two candidates: the demo's own wrist angle, and vertical -------- #
    for label, q_tgt in (
        ("demo pose", quat0.clone()),
        ("vertical", _quat_down_from(quat0)),
    ):
        drv.home(120)  # back to the start pose, block left where it is
        cube = block_pos()
        cube_t = torch.tensor(cube, device=DEVICE, dtype=torch.float32)
        rot = torch.tensor(r1.quat_to_matrix(q_tgt.cpu().numpy()), device=DEVICE)
        offset_w = rot @ offset_meas

        # Put the jaw centre on the block's centre line, then raise it until the
        # pad boxes clear the table. The pads are 20-50 mm deep: aiming at the
        # block's mid-height would bury them in the tabletop.
        grasp_z = torch.tensor(ws.table_top_z + args.edge / 2, device=DEVICE)
        grasp = torch.stack([cube_t[0], cube_t[1], grasp_z])
        base_des = grasp - offset_w
        floor = pad_floor(base_des, q_tgt)
        if floor < ws.table_top_z + PAD_FLOOR_CLEARANCE:
            base_des[2] += ws.table_top_z + PAD_FLOOR_CLEARANCE - floor
        tool = rot[:, 2]
        hover = base_des - tool * args.hover

        print(f"\n=== {label} ===")
        print(
            f"  target EE {np.round(base_des.cpu().numpy(), 4)}"
            f"  tool axis {np.round(tool.cpu().numpy(), 3)}"
        )
        print(
            f"  predicted pad low point {pad_floor(base_des, q_tgt):.4f}"
            f" (table {ws.table_top_z:.3f})"
        )

        err = drv.goto(hover, q_tgt, 420)
        print(
            f"  hover: {np.round(drv.ee_pose()[0].cpu().numpy(), 4)} residual {err * 1000:.1f} mm"
        )
        print(f"  hover: pos error {err * 1000:5.1f} mm  block {np.round(block_pos(), 4)}")
        err = drv.goto(base_des, q_tgt, 240)
        arms = robot.data.joint_pos[0, drv.arm_ids].cpu().numpy()
        marks = []
        for n, v in zip(r1.RIGHT_ARM_JOINTS, arms, strict=True):
            lo, hi = lim[drv.names.index(n)]
            marks.append(f"{n}={v:+.2f}{'*' if min(abs(v - lo), abs(v - hi)) < 0.02 else ''}")
        print("  arm joints: " + " ".join(marks) + "   (* = at a limit)")
        print(f"  down : pos error {err * 1000:5.1f} mm  block {np.round(block_pos(), 4)}")
        ee_now, q_now = drv.ee_pose()
        jaw_now = ee_now + torch.tensor(
            r1.quat_to_matrix(q_now.cpu().numpy()) @ in_ee, device=DEVICE, dtype=torch.float32
        )
        print(
            f"  jaw centre now {np.round(jaw_now.cpu().numpy(), 4)}"
            f"  (block {np.round(block_pos(), 4)})"
        )
        block_t = torch.tensor(block_pos(), device=DEVICE, dtype=torch.float32)
        along_tool = float((block_t - ee_now) @ rot[:, 2])
        block_up = float(block_t[2]) - pad_floor(ee_now, q_now)
        print(
            f"  block is {along_tool * 1000:.1f} mm down the tool axis,"
            f" {block_up:.4f} m above the pad low point, fingers {drv.fingers()}"
        )

        # Close on the block: the dataset's gripper is a toggle, so the block has
        # to stop the fingers. Ramp it so the 12 g block is not batted away by a
        # step change in the target.
        for i in range(31):
            drv.hold(1, closure=i / 30.0)
        drv.hold(60, closure=1.0)
        left, right = drv.fingers()
        print(
            f"  closed: fingers {left:+.4f} / {right:+.4f}"
            f"  gap {r1.pad_gap(r1.fingers_to_closure(left, right)) * 1000:+.1f} mm"
            f"  block {np.round(block_pos(), 4)}"
        )

        held_at = block_pos()
        drv.goto(base_des - tool * args.lift, q_tgt, 120, closure=1.0)
        lifted = block_pos()
        print(f"  lift : block {np.round(lifted, 4)}  (was {np.round(held_at, 4)})")
        print(
            f"  RESULT: {'PICKED UP' if lifted[2] - held_at[2] > 0.03 else 'NOT LIFTED'}"
            f"  dz = {(lifted[2] - held_at[2]) * 1000:+.1f} mm,"
            f" drift {(np.linalg.norm(lifted[:2] - held_at[:2])) * 1000:.1f} mm"
        )
        drv.hold(60)

    print("\ndone", flush=True)
    sim.clear_instance()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
