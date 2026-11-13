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

from inspect_robots_agent import LLMAgentPolicy

from inspect_robots import eval
from inspect_robots.scene import Scene
from inspect_robots.scorer import episode_length, success_at_end
from inspect_robots.task import Epochs, Task
from inspect_robots_isaacsim import IsaacSimEmbodiment

# Recording switch: edit this to change the default for every run.
# The --record / --no-record command line flags override it.
RECORD_VIDEO = True

# Probe-verified grasp knowledge kept out of eval_notes (8 KiB limit); the
# agent policy appends this file to every trial's system prompt.
_PRIOR_LEARNINGS = Path(__file__).with_name("grasp_prior_learnings_revised.md")


def main() -> None:
    """Run one visual LLM episode against the Franka stack task in a visible window."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--record",
        action=argparse.BooleanOptionalAction,
        default=RECORD_VIDEO,
        help="record the Isaac Sim window to an MP4 during the episode",
    )
    parser.add_argument("--video-out", default="logs/llm_run_fixed.mp4", help="viewport MP4 path")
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
        scorer=[success_at_end(), episode_length()],
        # A complete grasp plus one deliberate (not compressed) re-grasp may be
        # needed. 600 steps was insufficient in the 2026-11-13 run: the first
        # grasp consumed 439 steps and left too little room to re-open, re-align,
        # descend, close, verify, and lift. Keep the retry budget explicit.
        max_steps=800,
        epochs=Epochs(count=1),
    )

    # deepseek-flash accepts image input (deepseek-v4-pro is text-only).
    # eef_abs mode gives the LLM a move_to tool: absolute Cartesian targets in
    # the same frame as the state[eef] readback - no joint offsets, no Jacobian
    # probing, no unnamed-joint lurches (the failure modes of the joint_pos
    # runs on 2026-11-12).
    policy = LLMAgentPolicy(
        model="deepseek/deepseek-flash",
        prior_learnings=str(_PRIOR_LEARNINGS),
        max_llm_calls=30,
        transcript_echo=True,
        depth="off",
        max_speed_frac=0.8,
        eval_notes=(
            "EEF CONTROL: move_to commands absolute targets [x, y, z] in "
            "metres (robot base frame), yaw in radians about world +z, and "
            "the binary gripper switch. state[eef] reads [x, y, z, yaw, grip] "
            "in the same frame. The controller holds a vertical top-down pose. "
            "ALWAYS name all five dimensions in every move_to; omitted values "
            "hold their previous targets.\n"
            "GRIPPER: 0.0 = FULL CLOSE, 1.0 = FULL OPEN; there is no partial "
            "holding force. state[gripper] gives the two actual finger joint "
            "positions: open about [+0.04, -0.04], empty close about [0, 0], "
            "cube contact commonly about [+/-0.019..0.024]. During a lift, "
            "fingers shrinking toward zero while command remains 0.0 means the "
            "cube is slipping/has escaped; it does NOT mean the gripper opened.\n"
            "MOTION & LAG: differential IK converges about 4 cm/s; allow the "
            "move to finish and judge the settled state[eef], not the target. "
            "After moves over 2 cm, wait for settling before judging. Never "
            "repeat the same target blindly. If the settled readback is still "
            "more than 1 cm short, make at most one calculated correction and "
            "verify again.\n"
            "CAMERA: for base_rgb, image right is +y and image down is +x. The "
            "red cube is about 4 cm wide and spans roughly 75-80 px. At table "
            "height, image columns are roughly 1,800-2,000 px/m for y; image "
            "rows are more foreshortened, roughly 1,000 px/m for x. A 1 cm "
            "change in EEF z can shift the projected row by about 8 px. Treat "
            "these as approximate calibration only. Do not infer precise x "
            "from a hover image without accounting for height. Ignore blue "
            "and green cubes.\n"
            "YAW IS A HARD GATE: read PRIOR LEARNINGS 'YAW ALIGNMENT'. Estimate "
            "yaw from the OVERALL top-face shape, not one edge. Every yaw move "
            "must be at hover z >= 0.10 with the gripper fully open. After each "
            "yaw move, STOP and inspect a fresh settled image: verify that the "
            "jaw line is parallel to a pair of cube face edges (full-face "
            "alignment), rather than merely assuming the commanded yaw was "
            "correct. If the face still appears diamond-like relative to the "
            "jaws, correct yaw according to PRIOR LEARNINGS and inspect again. "
            "Do not descend until this visual check passes. Once descending, "
            "freeze yaw. Never rotate yaw with open fingers near the cube.\n"
            "BUDGET: max_steps is 1000. A full grasp attempt and a deliberate "
            "re-grasp must have enough room. Do not start a close unless at "
            "least 400 steps remain. After a failed grasp, only attempt a "
            "complete retry if at least 400 steps remain for reopen, hover, "
            "re-localize, descend, close, verify, and lift. Otherwise stop "
            "safely and report failure. NEVER compress a retry by opening "
            "while descending or closing without a fresh image check.\n"
            "GRASP PROCEDURE — follow in order; do not skip gates:\n"
            "1. HOVER & YAW VERIFY: move above the red cube to z about 0.15, "
            "gripper 1.0. Estimate cube centre x/y and yaw from the image. "
            "Perform yaw alignment here only. After every yaw change, take a "
            "fresh settled image and verify the jaw line is parallel to the "
            "cube faces. Correct at hover if needed. Also centre the jaw "
            "midpoint over the cube in both image directions. Do not use the "
            "rough spawn range as a substitute for visual localization.\n"
            "2. DESCEND: only after yaw and centring pass, descend in one "
            "vertical move to grasp height z about 0.02, with x/y/yaw frozen "
            "and gripper still 1.0. Do not stop to close at z 0.05-0.06. At "
            "grasp height inspect the image: cube must be centred between the "
            "inner pad faces AND straddled in the front/back direction; the "
            "pad planes must be parallel to opposing cube faces. 'Cube is "
            "somewhere between the fingers' is NOT sufficient. If alignment "
            "fails, lift back to hover before making x/y/yaw corrections; do "
            "not sweep open fingers sideways against the cube.\n"
            "3. CLOSE GATE: close to 0.0 only if settled z <= 0.025, the "
            "grasp-height image passes both-axis centring and face-parallel "
            "checks, and the settled pose matches the estimated cube centre "
            "within a few mm. Then wait for the close to finish and read both "
            "finger joints. A symmetric +/-0.019..0.024 reading with <=1 mm "
            "asymmetry is only a CANDIDATE full-face grasp, not proof of a "
            "secure grasp. The 2026-11-13 run had 0.7 mm asymmetry, passed a "
            "3 cm test lift, then slipped at about 8 cm. Asymmetry >1 mm is "
            "marginal: do not lift; reopen and realign. Symmetric +/-0.026.." 
            "0.031 suggests diagonal contact: reopen and correct yaw by the "
            "0.79 rad rule in PRIOR LEARNINGS. One finger near zero while the "
            "other is >0.02 suggests side contact. Both near zero means empty "
            "close. Do not try to tighten: 0.0 is already full close.\n"
            "4. TEST LIFT: keep gripper at 0.0. Lift first to z about 0.04, "
            "wait, and inspect the image plus both finger readings. If the cube "
            "is still riding with the gripper and readings are stable, continue "
            "to z about 0.05 and inspect again. A short test lift alone does "
            "not prove the grasp will survive the full raise.\n"
            "5. STAGED RAISE — MANDATORY, NEVER SKIP A STAGE: from z about "
            "0.05 move successively to 0.065, 0.08, 0.095, then 0.107, one "
            "move at a time. After EVERY stage, wait, inspect whether the cube "
            "is still off the table and attached, and re-read both fingers. "
            "Never jump directly from 0.05 to 0.107. If finger magnitudes are "
            "shrinking toward zero but min(abs(f1), abs(f2)) is still >0.005, "
            "keep the gripper closed and lower vertically to z about 0.02 to "
            "try to re-seat; then inspect and re-judge. If both fingers are "
            "near zero, the cube has escaped: do not claim success. Re-grasp "
            "only if the full retry budget remains. Once z=0.107 is verified, "
            "pull x toward 0.45-0.50 and then raise toward z=0.18 in similarly "
            "small verified stages. Never raise more than about 2 cm per "
            "stage during this critical verification.\n"
            "NEVER close unless the close gate passes. NEVER descend with the "
            "gripper closed. NEVER skip a visual check or an intermediate lift "
            "stage just to save steps."
        ),
    )

    record_viewport = args.record and not args.headless
    if record_viewport:
        Path(args.video_out).parent.mkdir(parents=True, exist_ok=True)
        print(f"recording the Isaac viewport to {args.video_out}", flush=True)
    Path(args.camera_video_out).parent.mkdir(parents=True, exist_ok=True)
    print(f"recording the policy camera to {args.camera_video_out}", flush=True)

    # headless=True skips the GUI window entirely, which sidesteps the
    # "Isaac window not responding" problem and records only the camera view.
    with IsaacSimEmbodiment(
        task_id="Isaac-Stack-Cube-Franka-IK-Abs-v0",
        num_arm_joints=7,
        action_mode="eef_abs",
        cameras=(("base_rgb", 512, 512, 3),),
        headless=args.headless,
        state_keys={"gripper": "gripper_pos"},
        success_info_key="Episode_Termination/success",
        record_video=record_viewport,
        video_out=args.video_out,
        video_fps=args.video_fps,
        record_camera=True,
        camera_video_out=args.camera_video_out,
    ) as emb:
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
