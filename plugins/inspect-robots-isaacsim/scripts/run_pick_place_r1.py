"""Run one LLM-driven r1 pick-and-place episode through the Inspect Robots stack.

This is the M4 runner: the r1 scene is exposed through :class:`R1Env`, the
shared :class:`IsaacSimEmbodiment` speaks the framework's ``eef_abs`` interface,
and :class:`LLMAgentPolicy` drives it with the standard ``move_to`` / ``sleep`` /
``done`` tools. The task, instruction and success rubric live in the neutral
``pick_place`` task, not here.

The DEEPSEEK_API_KEY is read from the environment; source the repo-root .env
first (the CLI does this automatically, a direct script does not):

    set -a; . ./.env; set +a
    /media/li/1/isaac6_env/bin/python \
      plugins/inspect-robots-isaacsim/scripts/run_pick_place_r1.py --headless
"""

from __future__ import annotations

import argparse
import faulthandler
from datetime import datetime
from pathlib import Path

faulthandler.enable()

from inspect_robots_agent import LLMAgentPolicy  # noqa: E402
from inspect_robots_tasks import pick_place_task  # noqa: E402

from inspect_robots import eval  # noqa: E402
from inspect_robots_isaacsim import IsaacSimEmbodiment  # noqa: E402
from inspect_robots_isaacsim.robots.r1_env import R1Env, R1JawReport  # noqa: E402

_EVAL_NOTES = """
R1 PICK-AND-PLACE BRIEF
You drive the right arm of a two-arm r1; the left arm and waist are fixed.
move_to takes absolute [x, y, z, yaw, pitch] in metres and radians in the robot
base frame. yaw = pitch = 0 is a vertical top-down grasp. Omitted dimensions
keep their previous command.

PERCEPTION: use the images. `breast_rgb` is a chest-mounted context view (the
left arm may be out of frame); `right_rgb` looks down the tool axis and is the
close alignment view. If the observation carries an `object:` line, it is the
block's metric centroid, size and yaw from the right wrist RGB-D; if it carries
a `jaw:` line, it is the physical pad centre. Do not assume a fixed block or
card position: re-read the observation at the start of every episode and move to
what you see. If `object:` is missing or NOT DETECTED, use the wrist image and
the last measured position; never invent coordinates.

GRASP: binary gripper, <= 0.5 closes, > 0.5 opens. The jaw ramps over several
steps, so wait after a close before lifting and after an open before judging the
place. The controller settles a few millimetres short of a commanded pose; read
`state[eef]` after each move instead of assuming it was reached.

SUCCESS: the episode scores only if the block is lifted with the jaws closed
(>= 30 mm rise after the close), the pad gap is no wider than the block plus a
small slack, the block is between the pads, and it ends on the card with the
jaws open. A pushed or scooped block does not count.

SAFETY: the controller rejects targets outside the safe workspace and a closed
jaw below the table clearance. Never command a closed jaw into the table; keep
moves small and re-read the state. Do not reuse a position remembered from
another episode: the block and card may have moved.

PROCEDURE (generic, no fixed coordinates): turn the tool vertical in small
steps; hover above the block; descend with the jaws open; centre the jaw on the
block using the `object:`/`jaw:` feedback and the images; close and wait; lift
and verify the block rose; carry it over the card using the images; lower until
the block rests on the card; open and retreat; then call done. If the block did
not rise, open, retreat and retry from the hover once; do not carry an empty
grip.
"""


def _build_embodiment(env: R1Env, *, headless: bool, videos: Path) -> IsaacSimEmbodiment:
    """Wrap the r1 environment in the shared embodiment adapter."""
    videos.mkdir(parents=True, exist_ok=True)
    return IsaacSimEmbodiment(
        num_arm_joints=7,
        action_mode="eef_abs",
        cameras=(
            ("breast_rgb", 640, 480, 3),
            ("right_rgb", 640, 480, 3),
            ("right_depth", 640, 480, 1),
        ),
        # The right wrist camera sees the block close up and keeps the block in
        # view through the grasp; the wide chest view is context only.
        depth_streams={"right_depth": ("right_rgb", 0.05, 3.0)},
        perception_mode="object",
        servo_table_z=0.867,
        servo_z_max=1.0,
        # The block and card live in this base-frame box; it excludes the arm
        # column and the pads at the start pose.
        servo_roi=(0.50, 0.75, -0.30, 0.15),
        # The r1 table is at z=0.867, not the Franka's z=0. Without this the
        # move_to tool clamps every grasp target to the default z <= 0.6.
        eef_workspace_limits=(
            (0.15, 0.75),
            (-0.45, 0.45),
            (0.85, 1.40),
            (-1.75, 1.75),
            (-2.2, 2.2),
        ),
        env_factory=lambda: env,
        headless=headless,
        control_hz=12.0,
        episode_length_s=120.0,
        name="r1-pick-place",
        supported_setups=("r1", "tabletop_pick_place"),
        supported_target_kinds=("block_on_card",),
        # The four per-camera MP4s come from R1Env's recorder; the adapter's
        # single-stream camera video would duplicate the right view.
        record_camera=False,
    )


def main() -> None:
    """Run one episode and print the metrics; success is not required for M4."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-steps", type=int, default=1200, help="environment step budget")
    parser.add_argument("--max-llm-calls", type=int, default=50, help="model call budget")
    parser.add_argument("--model", default="deepseek/deepseek-flash", help="LLM model id")
    parser.add_argument("--headless", action="store_true", help="run without a GUI window")
    parser.add_argument("--log-dir", default="logs", help="eval log directory")
    parser.add_argument("--videos", default="logs/r1_pick_place", help="video output directory")
    parser.add_argument(
        "--record-dir",
        default="logs/r1_pick_place/fourview",
        help="root directory for the four per-camera MP4s",
    )
    args = parser.parse_args()

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    record_dir = Path(args.record_dir) / run_id
    print(f"recording left/right/chest/overhead -> {record_dir}", flush=True)
    env = R1Env(
        render_cameras=True,
        terminate_on_success=True,
        record_dir=record_dir,
        record_cameras=("left_rgb", "right_rgb", "breast_rgb", "overhead_rgb"),
    )
    videos = Path(args.videos)
    emb = _build_embodiment(env, headless=args.headless, videos=videos)
    emb.add_sensing_extension(R1JawReport(env))
    task = pick_place_task(max_steps=args.max_steps)
    policy = LLMAgentPolicy(
        model=args.model,
        max_llm_calls=args.max_llm_calls,
        transcript_echo=True,
        depth="off",
        max_speed_frac=0.8,
        pre_check=env.governor.pre_check,
        eval_notes=_EVAL_NOTES,
        # deepseek-flash defaults to effort=high, which reasoned past the
        # 120 s client timeout on the first image+tool call and retried for
        # the whole episode. Low effort answers in seconds.
        effort="low",
        timeout_s=180.0,
    )

    with emb:
        (log,) = eval(task, policy, emb, log_dir=args.log_dir, seed=0)
        print("STATUS", log.status, flush=True)
        for name, value in sorted(log.results.metrics.items()):
            print("METRIC", name, round(float(value), 4), flush=True)
        print("SAFETY", env.safety_report(), "violations", env._violations, flush=True)


if __name__ == "__main__":
    main()
