"""Replay a recorded episode in the simulator and record it to MP4s.

The joint-target replay of ``replay_episode_r1.py`` (no IK, no policy, no
vision) built on :class:`R1Env`, so the three calibrated cameras plus the
overhead view are rendered and streamed to one H.264 file each, at the
recordings' own 30 Hz. The right arm follows the recorded ``action``; the left
arm and waist follow the recorded ``state``; the jaw follows the action's
closure fraction.

    /media/li/1/isaac6_env/bin/python scripts/replay_episode_video_r1.py --npz /tmp/ep0.npz

The block defaults to the workspace's median placement, not this episode's
own; pass ``--block-xy X Y`` (the jaw centre at the recorded close is a good
estimate of it) to replay against the episode's own block, per handoff §48.
"""

from __future__ import annotations

import argparse
import faulthandler
from pathlib import Path

faulthandler.enable()

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--npz", default="/tmp/ep0.npz", help="episode dump: action (N,8), state (N,18)"
)
parser.add_argument("--out", default="logs/r1_replay_ep0", help="directory for the four MP4s")
parser.add_argument("--edge", type=float, default=0.020, help="block edge, metres")
parser.add_argument(
    "--block-xy",
    type=float,
    nargs=2,
    default=None,
    metavar=("X", "Y"),
    help="this episode's own block placement, metres (default: workspace median)",
)
parser.add_argument("--report", type=int, default=25, help="frames between report lines")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
# A Camera sensor without the render pipeline dies with exit code 0 and no
# traceback, so recording requires this even though the run is headless.
args.enable_cameras = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import numpy as np  # noqa: E402

from inspect_robots_isaacsim.robots import r1  # noqa: E402
from inspect_robots_isaacsim.robots.r1_env import DT, R1Env  # noqa: E402
from inspect_robots_isaacsim.robots.workspace import Workspace  # noqa: E402

STEPS_PER_FRAME = 4  # the recordings are 30 Hz, the sim runs at 120 Hz


def main() -> None:
    """Drive the recorded joint targets and record every view at 30 fps."""
    ep = np.load(args.npz)
    action, state = ep["action"], ep["state"]
    print(f"episode: {len(action)} frames, gripper closes at {int(np.argmax(action[:, -1] > 0.5))}")

    ws = Workspace() if args.block_xy is None else Workspace(block_xy=tuple(args.block_xy))
    env = R1Env(
        workspace=ws,
        edge=args.edge,
        render_cameras=True,
        record_dir=Path(args.out),
        record_fps=30.0,
        terminate_on_success=False,
    )
    try:
        env.reset()
        robot, sim = env.robot, env.sim
        names = list(robot.data.joint_names)
        idx = {n: names.index(n) for n in names}
        ee_idx = list(robot.data.body_names).index(r1.EE_BODY)

        #: Jaw centre in the EE frame, measured from the pad geometry (ep3 replay).
        jaw_off = np.array([-0.0002, 0.0, 0.1141])
        block0 = env.block_position().copy()
        print(f"block start {np.round(block0, 4)}  table {env.ws.table_top_z:.2f}")

        closest = (1e9, -1)
        for i in range(len(action)):
            # default_joint_pos is START_POSE, the recordings' own frame 0.
            t = robot.data.default_joint_pos.clone()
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
            env.record_frame()

            ee = robot.data.body_pos_w[0, ee_idx].detach().cpu().numpy()
            quat = robot.data.body_quat_w[0, ee_idx].detach().cpu().numpy()
            jaw = ee + r1.quat_to_matrix(quat) @ jaw_off
            b = env.block_position()
            d = float(np.linalg.norm(jaw - b))
            if d < closest[0]:
                closest = (d, i)
            if i % args.report == 0 or i == len(action) - 1:
                print(
                    f"  f{i:4d} jaw {np.round(jaw, 3)}  block {np.round(b, 3)}"
                    f"  |jaw-block| {d * 1000:6.1f} mm  grip {float(action[i, -1]):.0f}",
                    flush=True,
                )

        final = env.block_position()
        print(f"\nclosest jaw-block approach: {closest[0] * 1000:.1f} mm at frame {closest[1]}")
        print(
            f"block moved {(np.linalg.norm(final - block0)) * 1000:.1f} mm,"
            f" lifted {(final[2] - block0[2]) * 1000:+.1f} mm"
        )
        print(f"videos -> {args.out}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
