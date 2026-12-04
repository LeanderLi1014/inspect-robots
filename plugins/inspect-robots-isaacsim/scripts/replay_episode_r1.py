"""Replay a recorded episode in the simulator: do the demo joints find the block?

This is the cheapest possible answer to "can the robot grasp the block at all".
No IK, no policy, no vision - the joint targets are the ones a human teleoperator
produced on the real robot, and the only question is whether this scene puts the
jaw around the block when the recording says it did.

Two things make the question non-trivial, and both are the reason a rollout can
fail while every individual number looks right:

* the scene's block placement and table height come from the recording's own
  joints (:mod:`inspect_robots_isaacsim.robots.workspace`), which is only true
  once the arms' 45 degree mount yaw is in the asset - the vendor's URDF-to-USD
  conversion baked it out, and without it the recorded joints miss the block by
  half a metre;
* the wrist camera mount comes from the robot's TF tree, which does not
  reproduce the recordings' view (no orange pads in frame).

So this prints the jaw centre relative to the block over the episode. If the two
converge at the frame where the recording closes the gripper, the scene and the
kinematics agree with the hardware; if they stay tens of centimetres apart,
something in the mapping is wrong and no controller will fix it.

    python scripts/replay_episode_r1.py --npz /tmp/ep3.npz

Last run (2026-12-03, ep3): closest approach 23.9 mm at frame 254, with the
block at the 40-episode median placement. Before the mount fix it was 535 mm.
"""

from __future__ import annotations

import argparse
import faulthandler

faulthandler.enable()

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--npz", default="/tmp/ep3.npz", help="episode dump: action (N,8), state (N,18)"
)
parser.add_argument("--edge", type=float, default=0.020, help="block edge, metres")
parser.add_argument("--report", type=int, default=25, help="frames between report lines")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = False

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import isaaclab.sim as sim_utils  # noqa: E402
import numpy as np  # noqa: E402
from isaaclab.assets import Articulation, RigidObject  # noqa: E402
from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402

from inspect_robots_isaacsim.robots import r1  # noqa: E402
from inspect_robots_isaacsim.robots.workspace import (  # noqa: E402
    Workspace,
    spawn_block,
    spawn_room,
)

DEVICE = "cuda:0"
DT = 1.0 / 120.0
STEPS_PER_FRAME = 4  # the recordings are 30 Hz, the sim runs at 120 Hz


def main() -> None:
    """Drive the recorded joint targets and watch where the jaw ends up."""
    ep = np.load(args.npz)
    action, state = ep["action"], ep["state"]
    print(f"episode: {len(action)} frames, gripper closes at {int(np.argmax(action[:, -1] > 0.5))}")

    ws = Workspace()
    sim = SimulationContext(SimulationCfg(dt=DT, device=DEVICE))
    robot = Articulation(cfg=r1.articulation_cfg(prim_path="/World/R1"))
    spawn_room(sim_utils, ws, prim_root="/World")
    block = RigidObject(cfg=spawn_block(sim_utils, ws, edge=args.edge, prim="/World/block"))
    sim.reset()
    robot.update(DT)
    block.update(DT)

    names = list(robot.data.joint_names)
    idx = {n: names.index(n) for n in names}
    ee_idx = list(robot.data.body_names).index(r1.EE_BODY)

    target = robot.data.default_joint_pos.clone()
    start_poses = r1.START_POSE
    for n, v in start_poses.items():
        target[0, idx[n]] = v
    for _ in range(60):
        robot.set_joint_position_target(target)
        robot.write_data_to_sim()
        sim.step(render=False)
        robot.update(DT)

    #: Jaw centre in the EE frame, measured from the pad geometry in this scene.
    jaw_off = np.array([-0.0002, 0.0, 0.1141])
    block0 = block.data.root_pos_w[0].detach().cpu().numpy().copy()
    print(f"block start {np.round(block0, 4)}  table {ws.table_top_z:.2f}")

    closest = (1e9, -1)
    for i in range(len(action)):
        t = robot.data.default_joint_pos.clone()
        for n, v in start_poses.items():
            t[0, idx[n]] = v
        for k, n in enumerate(r1.RIGHT_ARM_JOINTS):
            t[0, idx[n]] = float(action[i, k])
        for k, n in enumerate(r1.LEFT_ARM_JOINTS):
            t[0, idx[n]] = float(state[i, k])
        t[0, idx[r1.WAIST_JOINTS[0]]] = float(state[i, 15])  # yaw
        t[0, idx[r1.WAIST_JOINTS[1]]] = float(state[i, 14])  # pitch
        left, right = r1.closure_to_fingers(float(action[i, -1]))
        t[0, idx[r1.LEFT_FINGER]] = left
        t[0, idx[r1.RIGHT_FINGER]] = right

        for _ in range(STEPS_PER_FRAME):
            robot.set_joint_position_target(t)
            robot.write_data_to_sim()
            sim.step(render=False)
            robot.update(DT)

        ee = robot.data.body_pos_w[0, ee_idx].detach().cpu().numpy()
        quat = robot.data.body_quat_w[0, ee_idx].detach().cpu().numpy()
        jaw = ee + r1.quat_to_matrix(quat) @ jaw_off
        b = block.data.root_pos_w[0].detach().cpu().numpy()
        d = float(np.linalg.norm(jaw - b))
        if d < closest[0]:
            closest = (d, i)
        if i % args.report == 0 or i == len(action) - 1:
            print(
                f"  f{i:4d} jaw {np.round(jaw, 3)}  block {np.round(b, 3)}"
                f"  |jaw-block| {d * 1000:6.1f} mm  grip {float(action[i, -1]):.0f}"
            )

    final = block.data.root_pos_w[0].detach().cpu().numpy()
    print(f"\nclosest jaw-block approach: {closest[0] * 1000:.1f} mm at frame {closest[1]}")
    print(
        f"block moved {(np.linalg.norm(final - block0)) * 1000:.1f} mm,"
        f" lifted {(final[2] - block0[2]) * 1000:+.1f} mm"
    )
    print("done", flush=True)
    sim.clear_instance()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
