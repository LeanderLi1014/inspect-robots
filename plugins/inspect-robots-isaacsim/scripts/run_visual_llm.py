"""Run a vision LLM driving a Franka arm inside a visible Isaac Sim window.

Run on the host terminal (not in a container; the host has a GPU and display):

    export DEEPSEEK_API_KEY=sk-...   # or source the repo-root .env first
    /media/li/1/isaac6_env/bin/python scripts/run_visual_llm.py

``headless=False`` pops up an Isaac Sim 3D window. After the episode the script
pauses on an ``input()`` prompt so the window stays open for inspection; press
Enter to close it.

The episode is recorded to ``--video-out`` (default ``logs/llm_run.mp4``) by
capturing the Kit viewport pixels directly from inside the sim, so the MP4 is
the rendered 3D scene at the viewport's native resolution with no window
chrome. Flip the module-level ``RECORD_VIDEO`` switch (or pass ``--no-record``)
to skip recording.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from grasp_fsm import CUBE_COLORS, GovernedEmbodiment, cube_lifted
from inspect_robots_agent import LLMAgentPolicy

from inspect_robots import eval
from inspect_robots.scene import Scene
from inspect_robots.scorer import episode_length, success_at_end
from inspect_robots.task import Epochs, Task

# Recording switch: edit this to change the default for every run.
# The --record / --no-record command line flags override it.
RECORD_VIDEO = True

# === Grasp target: the ONE knob to switch cubes ============================
# Stock stack scene: cube_1 = blue (x~0.40), cube_2 = red (x~0.55),
# cube_3 = green (x~0.60). Everything downstream follows this choice: the
# instruction, eval_notes wording, RGB-D colour segmentation, gripper latch
# and lift scorer. Caveat: lifting from x > 0.58 stalls, so cube_3 may need
# a reachability check first.
TARGET_CUBE = "cube_1"

# Probe-verified grasp knowledge kept out of eval_notes (8 KiB limit); the
# agent policy appends this file to every trial's system prompt.
_PRIOR_LEARNINGS = Path(__file__).with_name("grasp_prior_learnings.md")


def main() -> None:
    """Run one visual LLM episode against the Franka stack task in a visible window."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--record",
        action=argparse.BooleanOptionalAction,
        default=RECORD_VIDEO,
        help="record the Isaac Sim window to an MP4 during the episode",
    )
    parser.add_argument("--video-out", default="logs/llm_run.mp4", help="viewport MP4 path")
    parser.add_argument(
        "--camera-video-out",
        default="logs/cam_run.mp4",
        help="camera-view MP4 path (records the policy camera at full frame)",
    )
    parser.add_argument("--video-fps", type=int, default=10, help="recording frame rate")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="run without a GUI window (no viewport recording; camera video only)",
    )
    args = parser.parse_args()

    # Prompt wording derives from the target knob - no colour is hard-coded
    # in the instruction or eval_notes below.
    target_color = CUBE_COLORS[TARGET_CUBE]
    ignore_colors = " and ".join(
        color for cube, color in CUBE_COLORS.items() if cube != TARGET_CUBE
    )

    task = Task(
        name="llm-vision-franka-gui",
        scenes=[
            Scene(
                id="s1",
                instruction=(
                    f"Grasp the {target_color} cube on the table and lift it. "
                    f"Ignore the {ignore_colors} cubes. The gripper command is "
                    "BINARY: 0.0 closes (full close), 1.0 opens. Grasp and hold "
                    "with 0.0; the close force is ample - what decides "
                    "hold-vs-drop is the contact geometry at close time."
                ),
                init_seed=0,
            )
        ],
        # success_at_end reads the stock termination, which is mdp.cubes_stacked
        # (cube_2 on cube_1 AND cube_3 on cube_2): a lift-only goal can never
        # earn it, so it stays 0.0 by construction and is kept only as a
        # reference. cube_lifted scores the goal we actually set - the target
        # cube still carried above min_z at the end, with a continuous grip -
        # from the embodiment's privileged telemetry.
        scorer=[cube_lifted(min_z=0.10, hold_steps=10), success_at_end(), episode_length()],
        # One move_joints call plays up to 120 environment steps, so the budget
        # has to cover a full move plus the corrections after it.
        max_steps=600,
        epochs=Epochs(count=1),
    )

    record_viewport = args.record and not args.headless
    if record_viewport:
        Path(args.video_out).parent.mkdir(parents=True, exist_ok=True)
        print(f"recording the Isaac viewport to {args.video_out}", flush=True)
    Path(args.camera_video_out).parent.mkdir(parents=True, exist_ok=True)
    print(f"recording the policy camera to {args.camera_video_out}", flush=True)

    # headless=True skips the GUI window entirely, which sidesteps the
    # "Isaac window not responding" problem and records only the camera view.
    # GovernedEmbodiment is the plain adapter plus the grasp state machine: a
    # hard gripper latch at the physics boundary, a tactile HELD/SLIPPING line
    # in every observation, and the privileged cube telemetry the lift scorer
    # reads (grasp_fsm.py).
    emb = GovernedEmbodiment(
        task_id="Isaac-Stack-Cube-Franka-IK-Abs-v0",
        num_arm_joints=7,
        action_mode="eef_abs",
        cameras=(("base_rgb", 512, 512, 3), ("base_depth", 512, 512, 1), ("near_rgb", 512, 512, 3)),
        headless=args.headless,
        state_keys={"gripper": "gripper_pos"},
        success_info_key="Episode_Termination/success",
        record_video=record_viewport,
        video_out=args.video_out,
        video_fps=args.video_fps,
        record_camera=True,
        camera_video_out=args.camera_video_out,
        # Record the close-range view: it is the one that shows jaw/cube
        # alignment at grasp height, which is what a failed grasp needs reviewed.
        camera_record_name="near_rgb",
        # The latch, the RGB-D segmentation and the lift scorer all follow
        # this one entity (see TARGET_CUBE above).
        target_cube=TARGET_CUBE,
    )

    # deepseek-flash accepts image input (deepseek-v4-pro is text-only).
    # eef_abs mode gives the LLM a move_to tool: absolute Cartesian targets in
    # the same frame as the state[eef] readback - no joint offsets, no Jacobian
    # probing, no unnamed-joint lurches (the failure modes of the joint_pos
    # runs on 2026-11-12).
    # pre_check gives the state machine a veto over every planned move: it
    # refuses a whole move_to before it costs a single env step and returns the
    # reason as the tool error, so the grasp procedure is enforced in Python
    # instead of merely advised in prose.
    policy = LLMAgentPolicy(
        model="deepseek/deepseek-flash",
        prior_learnings=str(_PRIOR_LEARNINGS),
        pre_check=emb.governor.pre_check,
        max_llm_calls=30,
        transcript_echo=True,
        depth="off",
        max_speed_frac=0.8,
        eval_notes=(
            f"EEF CONTROL: move_to takes absolute [x, y, z] in metres (robot "
            f"base frame), a grasp yaw in radians about +z, and a gripper "
            f"switch; state[eef] reads back the same [x, y, z, yaw, pitch, grip] "
            f"(pitch stays 0 unless you command a tilt). The "
            f"controller holds a vertical top-down pose; your yaw rotates the "
            f"jaws.\n"
            f"NAME ONLY THE DIMS YOU CHANGE: an omitted dim holds its previous "
            f"command; a named dim costs env steps proportional to |command - "
            f"readback| / its per-step cap. The gripper readback follows the "
            f"FINGERS (~0.55 after a close on the cube), so re-naming gripper "
            f"0.0 buys nothing and burns ~44 steps.\n"
            f"GRIPPER (binary): <= 0.5 CLOSE (pads push until the cube stops "
            f"them), > 0.5 OPEN, no partial hold. state[gripper]: open "
            f"~+/-0.04, closed on nothing ~0.0, closed on the cube "
            f"~+/-0.020..0.024.\n"
            f"GRASP SENSOR: every observation carries a `grasp sensor:` line - "
            f"HELD / SLIPPING / NOTHING HELD, with the finger gap in mm next "
            f"to the cube's measured width. Trust it over the image: a gap "
            f"clearly wider than the cube is an edge grip that slips on lift.\n"
            f"GOVERNOR (enforced in code; a rejected move costs nothing and "
            f"returns the reason): yaw changes only at hover (z >= 0.10, jaws "
            f"open) and is frozen while held; a close only at z <= 0.03; a "
            f"raise while held is capped at ~4 cm per move; OPEN is refused "
            f"above z 0.035 while HELD - lower to the table first. Adjust the "
            f"target; never repeat a rejected move.\n"
            f"MOTION & LAG: IK converges ~4 cm/s; a move plays as many env "
            f"steps as its largest delta needs. After any move > ~2 cm: "
            f"sleep(1.0), judge only the settled readback, never re-issue the "
            f"same target. Still > 1 cm short: ONE correction = desired + "
            f"(desired - settled), sleep, judge again.\n"
            f"CAMERAS: 'base_rgb' is the wide table view - find the "
            f"{target_color} cube and plan travel there. 'near_rgb' is a "
            f"close-up of the grasp area (~1.6x the pixel span) for the "
            f"jaw/cube alignment check. Both: image right = +y, down = +x. "
            f"'base_depth' is the wide view's depth as grayscale, BRIGHT = "
            f"NEAR over 0.1-2.0 m. Ignore the {ignore_colors} cubes in every "
            f"view.\n"
            f"DEPTH READOUT: every observation carries a `depth:` line with "
            f"the {target_color} cube's x/y/z in metres (base frame, same as "
            f"move_to) and yaw in radians, from RGB-D + calibration. x/y = "
            f"top-face centre, z = mid-height. Use those numbers as your "
            f"target, but verify against the hover image before descending. "
            f"'[silhouette fallback]' means +/-1 cm on x/y; NOT DETECTED -> "
            f"image estimate, re-check at hover. Never chase a reading that "
            f"disagrees with both images.\n"
            f"YAW: wrap into [-0.79, 0.79] (a square is mod-90 symmetric) and "
            f"set it at hover. Take the `depth:` yaw as your target; when NOT "
            f"DETECTED, classify the top-face shape per PRIOR LEARNINGS 'YAW "
            f"ALIGNMENT'. Read those rules before your first yaw command.\n"
            f"BUDGET: 600 env steps; reaching hover costs ~112 and a close "
            f"~80. Aim to close with >= 200 steps left; spend steps on cheap "
            f"verification (sleep + look), never on blind descends or closes.\n"
            f"GRASP PROCEDURE (one phase per move; after every move re-check "
            f"state[eef], the grasp sensor and the image):\n"
            f"1. HOVER & VERIFY: one move to z ~0.15 above the cube carrying "
            f"your yaw, sleep(1.0). Take x/y/yaw from `depth:`, cross-check "
            f"the hover image; disagreement > ~2 cm -> correct at hover and "
            f"look again. All yaw work happens here.\n"
            f"2. DESCEND: one move to z ~0.012 (the controller settles ~7 mm "
            f"high) with x/y/yaw FROZEN; never stop at 0.05-0.06 - that closes "
            f"above the cube and shoves it. On 'near_rgb': jaw line parallel "
            f"to a pair of cube faces within ~10 deg AND cube centred between "
            f"the pads in BOTH image directions; at most ONE small correction, "
            f"then re-check.\n"
            f"3. CLOSE: name only gripper 0.0, sleep(1.0), read the sensor. "
            f"HELD with the gap within ~1.5 mm of the cube width = full-face "
            f"grip -> phase 4. Gap clearly wider = edge grip: open, re-align "
            f"yaw and centre, close again. NOTHING HELD: open, reposition, "
            f"restart at phase 1.\n"
            f"4. TEST LIFT: raise to z ~0.05 (do not re-name the gripper), "
            f"sleep(1.0), read the sensor. HELD -> proceed. SLIPPING -> lower "
            f"to z ~0.02 so the cube re-seats, sleep, re-read. NOTHING HELD -> "
            f"lower, reposition, re-grasp. Never full-raise on an unverified "
            f"grip.\n"
            f"5. STAGED RAISE: moves of <= 4 cm (0.05 -> 0.09 -> 0.107), "
            f"sleep(1.0) and a sensor read after each. At z ~0.107 HELD the "
            f"lift is done - hold there. Carrying higher is optional and costs "
            f"steps; lifting from x > 0.58 stalls.\n"
            f"Never close unless the phase-2 image check passed; never descend "
            f"with the jaws closed on nothing."
        ),
    )

    with emb:
        (log,) = eval(task, policy, emb, log_dir="logs", seed=0)
        print("STATUS", log.status)
        for name, value in sorted(log.results.metrics.items()):
            print("METRIC", name, round(float(value), 4))
        # The episode is done; keep the window open until the user presses
        # Enter. spin_until_enter() pumps the Kit event loop so the window
        # stays responsive (a plain input() would freeze it). The viewport
        # video is encoded when the embodiment closes (right after this
        # returns), so the MP4 appears at --video-out once the window is
        # dismissed.
        if not args.headless:
            emb.spin_until_enter("Episode finished. Press Enter to close the Isaac Sim window...")


if __name__ == "__main__":
    main()
