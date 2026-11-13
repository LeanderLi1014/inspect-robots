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

from grasp_fsm import GovernedEmbodiment, red_cube_lifted
from inspect_robots_agent import LLMAgentPolicy

from inspect_robots import eval
from inspect_robots.scene import Scene
from inspect_robots.scorer import episode_length, success_at_end
from inspect_robots.task import Epochs, Task

# Recording switch: edit this to change the default for every run.
# The --record / --no-record command line flags override it.
RECORD_VIDEO = True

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

    task = Task(
        name="llm-vision-franka-gui",
        scenes=[
            Scene(
                id="s1",
                instruction=(
                    "Grasp the red cube on the table and lift it. Ignore the blue "
                    "and green cubes. The gripper command is BINARY: 0.0 closes "
                    "(full close), 1.0 opens. Grasp and hold with 0.0; the close "
                    "force is ample - what decides hold-vs-drop is the contact "
                    "geometry at close time."
                ),
                init_seed=0,
            )
        ],
        # success_at_end reads the stock termination, which is mdp.cubes_stacked
        # (cube_2 on cube_1 AND cube_3 on cube_2): a lift-only goal can never
        # earn it, so it stays 0.0 by construction and is kept only as a
        # reference. red_cube_lifted scores the goal we actually set - the red
        # cube still carried above min_z at the end, with a continuous grip -
        # from the embodiment's privileged telemetry.
        scorer=[red_cube_lifted(min_z=0.10, hold_steps=10), success_at_end(), episode_length()],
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
        # cube_2 is the red block in the stock stack scene (cube_1 is blue,
        # cube_3 green); the latch and the lift scorer follow that one.
        target_cube="cube_2",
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
            "EEF CONTROL: move_to commands absolute targets [x, y, z] in "
            "metres (robot base frame), a grasp yaw in radians about world "
            "+z, and a gripper switch; state[eef] reads back the same five "
            "values [x, y, z, yaw, grip] in the same frame - no offsets to "
            "model. The controller holds a vertical top-down pose; your yaw "
            "rotates the jaws.\n"
            "NAME ONLY THE DIMS YOU CHANGE: an omitted dim holds its previous "
            "command, while a named dim costs env steps in proportion to "
            "|command - readback| / its per-step cap. The gripper readback "
            "follows the FINGERS, not the command - after a close on the cube "
            "it reads ~0.55 - so re-naming gripper 0.0 buys nothing and burns "
            "~44 steps. Name the gripper only when you mean to change it.\n"
            "GRIPPER (binary): 0.0 = CLOSE (the pads push until the cube "
            "stops them), 1.0 = OPEN; <= 0.5 closes, > 0.5 opens, no partial "
            "hold. state[gripper] reads the two finger joints: open "
            "~+/-0.04, closed on nothing ~+/-0.0, closed on the cube "
            "~+/-0.020..0.024.\n"
            "GRASP SENSOR: every observation carries a `grasp sensor:` line - "
            "HELD, SLIPPING or NOTHING HELD, with the finger gap in mm next "
            "to the cube's measured width. Trust it over your reading of the "
            "image: a gap clearly wider than the cube is an edge/corner grip "
            "that slips on lift.\n"
            "GOVERNOR (enforced in code, not advice): a motion pre-check vets "
            "every move before it costs a step and rejects it with the reason. "
            "The rules: yaw may change only at hover (z >= 0.10) with the jaws "
            "open, and is frozen while the cube is held; a close happens only "
            "at z <= 0.03, so descend with the jaws open and close in its own "
            "move; a raise with the cube held is capped at ~4 cm per move; and "
            "while the cube is HELD an OPEN is refused above z 0.035 - lower it "
            "to the table in its own move, then release. "
            "Adjust the target; never repeat a rejected move.\n"
            "MOTION & LAG: differential IK converges ~4 cm/s; a move plays as "
            "many env steps as its largest delta needs (~33 per 10 cm of x/y, "
            "~50 per 10 cm of z, ~80 for a full gripper sweep, sleep(1.0) "
            "~30). After any move > ~2 cm the readback lags: sleep(1.0), judge "
            "only from the settled readback, and never re-issue the same "
            "target. If settled is still >1 cm short, issue ONE correction = "
            "desired + (desired - settled), sleep, judge again.\n"
            "CAMERAS: 'base_rgb' is the wide table view (image right = +y, image "
            "down = +x, toward the camera) - use it to find the red cube and to "
            "plan travel. 'near_rgb' is a fixed close-range view of the grasp "
            "area with the SAME orientation (image right = +y, image down = +x), "
            "parked so all three cubes stay framed; the cube spans ~1.6x the "
            "wide view's pixels - use it for the phase-2 jaw/cube alignment "
            "check. 'base_depth' is the wide view's depth map as grayscale: "
            "BRIGHT = NEAR, DARK = FAR, over 0.1-2.0 m. Ignore the blue and "
            "green cubes in every view.\n"
            "DEPTH READOUT (your metric source - trust it over pixel guessing): "
            "every observation carries a `depth:` line with the red cube's "
            "x/y/z in metres (robot base frame, the same frame as move_to and "
            "state[eef]) and its yaw in radians, derived from the RGB-D view and "
            "the camera calibration. x/y are the cube's vertical axis (its top "
            "face centre), z is mid-height between the top face and whatever "
            "the cube rests on, yaw is the top face's edge direction about +z. "
            "Use those numbers as your target instead of estimating from the "
            "cube's pixel width. A trailing '[silhouette fallback: ~1 cm bias]' "
            "means the hand hid the top face: treat x/y as +/-1 cm then. If the "
            "line says NOT DETECTED, fall back to the image estimate and "
            "re-check at hover. The readout is a sensor measurement with noise: "
            "verify it against the hover image before descending, and never "
            "chase a single reading that disagrees with both images.\n"
            "YAW: a diagonal close slips on lift. Wrap yaw into [-0.79, 0.79] "
            "(a square is mod-90 symmetric) and set it at hover. The `depth:` "
            "yaw is a MEASUREMENT - take it as your yaw target; the shape "
            "classification in PRIOR LEARNINGS 'YAW ALIGNMENT' is the fallback "
            "for when the readout says NOT DETECTED. Read those rules before "
            "your first yaw command either way.\n"
            "BUDGET: 600 env steps. The reset pose sits at z~0.37, so reaching "
            "hover costs ~112 steps and a close ~80: one verified attempt "
            "fits only if you omit unchanged dims. Aim to close with >= 200 "
            "steps left, and spend steps on cheap verification (sleep + look), "
            "never on blind descends or closes.\n"
            "GRASP PROCEDURE (one phase per move; after every move re-check "
            "state[eef], the grasp sensor and the image):\n"
            "1. HOVER & VERIFY: one move to z ~0.15 above the cube, carrying the "
            "yaw you want, then sleep(1.0). Take x/y/yaw from the `depth:` "
            "readout, then re-check them against the hover image; if the readout "
            "and the image disagree by > ~2 cm, correct at hover and look again. "
            "All yaw work happens here.\n"
            "2. DESCEND: one move to z ~0.012 (the controller settles ~7 mm "
            "high) with x/y/yaw FROZEN. Do NOT stop at 0.05-0.06 - that closes "
            "above the cube and shoves it. Then the alignment check on "
            "'near_rgb': the jaw line parallel to a pair of cube faces within "
            "~10 deg AND the cube centred between the pads in BOTH image "
            "directions; at most ONE small correction, then re-check.\n"
            "3. CLOSE: name only gripper 0.0, sleep(1.0), then read the grasp "
            "sensor. HELD with the gap within ~1.5 mm of the cube width = "
            "full-face grip, go to 4. A gap clearly wider than the cube = "
            "edge/corner grip that will not survive the lift; the latch still "
            "lets you open at this height, so open, re-align yaw and centre, "
            "close again. NOTHING HELD = you missed it: open, reposition, "
            "restart from phase 1.\n"
            "4. TEST LIFT: raise to z ~0.05 (do not re-name the gripper), "
            "sleep(1.0), read the sensor. HELD = proceed. SLIPPING = lower "
            "straight back to z ~0.02 so the cube re-seats, sleep, re-read. "
            "NOTHING HELD = it is already gone: lower, reposition, re-grasp. "
            "Never full-raise on an unverified grip.\n"
            "5. STAGED RAISE: raise in moves of <= 4 cm (0.05 -> 0.09 -> "
            "0.107), sleep(1.0) and a sensor read after each. Once z ~0.107 "
            "reads HELD the lift is done - hold there. Carrying higher or "
            "pulling x back toward 0.45-0.50 is optional and costs steps; "
            "lifting from x > 0.58 stalls.\n"
            "Never close unless the phase-2 image check passed; never descend "
            "with the jaws closed on nothing."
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
