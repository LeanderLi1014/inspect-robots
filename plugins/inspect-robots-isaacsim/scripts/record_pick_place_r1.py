"""Record the scripted r1 pick-and-place to four MP4s, with no policy or LLM.

The left arm stays at its recorded start pose; only the right arm runs the
fixed waypoints. Recorded views are the left wrist, right wrist, chest and the
overhead third-person view, at the environment's 12 Hz control rate.
"""

from __future__ import annotations

import argparse
import faulthandler
import traceback
from pathlib import Path

faulthandler.enable()

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--out",
    default="logs/r1_pick_place/fourview",
    help="directory for left_rgb/right_rgb/breast_rgb/overhead_rgb MP4s",
)
parser.add_argument("--fps", type=float, default=12.0, help="video frame rate")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
# A Camera sensor without the render pipeline dies with exit code 0 and no
# traceback, so recording requires this even though the run is headless.
args.enable_cameras = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

from inspect_robots_isaacsim.robots.r1_env import R1Env, run_scripted_pick_place  # noqa: E402


def main() -> None:
    """Run the fixed waypoints once and leave four videos in ``--out``."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = R1Env(
        render_cameras=True,
        record_dir=out,
        record_fps=args.fps,
        terminate_on_success=False,
    )
    try:
        env.reset()
        # The policy path records through ``_observation`` once per env step.
        # The scripted path drives the driver directly, so install the same
        # camera render/record hook at the control decimation rate.
        env.driver.on_step = env.record_frame
        env.driver.step_interval = env.control_decimation
        result = run_scripted_pick_place(env)
        print(
            f"RESULT: success {result['success']}  "
            f"(grasped {result['grasped']}: tight {result['grasp_tight']}, "
            f"in_pads {result['block_in_pads']}, lift {result['lift_dz_mm']:.1f} mm; "
            f"on card {result['on_card']})",
            flush=True,
        )
        print(f"videos -> {out}", flush=True)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
