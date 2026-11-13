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
        scorer=[success_at_end(), episode_length()],
        # One move_joints call plays up to 120 environment steps, so the budget
        # has to cover a full move plus the corrections after it.
        max_steps=600,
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
            "metres (robot base frame), a grasp yaw in radians about world "
            "+z, and a gripper switch; state[eef] reads back the same five "
            "values [x, y, z, yaw, grip] in the same frame - no offsets to "
            "model. The controller holds a vertical top-down pose; your yaw "
            "rotates the jaws. ALWAYS name all five dims in every move_to; an "
            "omitted dim holds its previous value.\n"
            "GRIPPER (binary): 0.0 = CLOSE (pads push until the cube stops "
            "them), 1.0 = OPEN; <= 0.5 closes, > 0.5 opens, no partial hold. "
            "state[gripper] reads the two finger joints: open ~+/-0.04, "
            "closed on nothing ~+/-0.0, cube held full-face "
            "~+/-0.019..0.024. Hold-vs-drop is decided ONLY by the contact "
            "geometry at close time (centering + yaw) - obey the gates "
            "below.\n"
            "MOTION & LAG: differential IK converges ~4 cm/s; each move plays "
            "as many env steps as its largest delta needs (~33 steps per "
            "10 cm x/y, ~50 per 10 cm z, ~80 per full gripper sweep, "
            "sleep(1.0) ~30 steps). After any move > ~2 cm the readback lags: "
            "sleep(1.0), judge only from the settled readback, and never "
            "re-issue the same target. If settled is still >1 cm short, issue "
            "ONE correction = desired + (desired - settled), sleep, judge "
            "again.\n"
            "CAMERA 'base_rgb': image right = +y, image down = +x (toward the "
            "camera). The red cube (~4 cm) spans ~75-80 px - your only scale. "
            "No ground-truth coordinates: estimate x/y AND yaw from the image "
            "(spawn x 0.4-0.6, y -0.10..+0.10, random yaw; ignore "
            "blue/green).\n"
            "YAW: diagonal closes slip on lift. The full classification rules "
            "are in PRIOR LEARNINGS 'YAW ALIGNMENT' - read them before your "
            "first yaw command. Two hard rules: (i) EVERY yaw move happens at "
            "hover z >= 0.10 with the gripper open, never at grasp height "
            "(the open pads shove the cube); (ii) descend with yaw "
            "frozen.\n"
            "BUDGET: 600 env steps = exactly ONE well-verified grasp attempt. "
            "Close+verify+full lift costs ~250-300 steps, so start a close "
            "attempt only with >=300 steps left. Spend steps on cheap "
            "verification (sleep + look), never on blind descends or "
            "closes.\n"
            "GRASP PROCEDURE (one phase per move; re-check state[eef] and the "
            "image after every move):\n"
            "1. HOVER & VERIFY: move to z ~0.15 above your image estimate, "
            "sleep(1.0). From the hover image: is the cube centred under the "
            "jaw? Re-estimate x/y and yaw (yaw per PRIOR LEARNINGS); if off "
            "> ~2 cm, correct at hover and look again. Do ALL yaw alignment "
            "here.\n"
            "2. DESCEND: one move to z ~0.02 (fingertips below the cube top "
            "~0.04) with x/y/yaw FROZEN; do NOT stop at 0.05-0.06 (that closes "
            "above the cube and shoves it). After settling, image check: jaw "
            "line parallel to a pair of cube faces within ~10 deg AND the "
            "cube centred between the pads in BOTH image directions; at most "
            "ONE small correction, then re-check.\n"
            "3. CLOSE GATE - close (gripper 0.0) only when ALL hold: settled "
            "z <= 0.025; settled x/y within 3 mm of your cube-centre "
            "estimate; the phase-2 image check passed. Then sleep(1.0) and "
            "read the fingers:\n"
            "   - symmetric +/-0.019..0.024 with |abs(f1)-abs(f2)| <= 0.001 = "
            "good FULL-FACE grasp.\n"
            "   - same band but asymmetry > 1 mm = MARGINAL (passes a test "
            "lift, slips on the full raise): do NOT lift, do NOT 'tighten' "
            "(already max close); reopen, re-align yaw/centre, close "
            "again.\n"
            "   - symmetric +/-0.026..0.031 = DIAGONAL: reopen, yaw += 0.79 "
            "(wrap into [-0.79, 0.79]), re-center, close again.\n"
            "   - one finger ~0 and the other >0.02 = pad pressed on a SIDE: "
            "lift, reopen, re-center, retry.\n"
            "   - both ~0 = empty close: reopen, reposition from phase 1.\n"
            "4. TEST LIFT: raise 2-3 cm (gripper 0.0), sleep(1.0), read "
            "fingers. Good full-face = held, proceed; ~+/-0.0 = slipped: "
            "reopen, re-align, retry the close. Never full-raise on an "
            "unverified grip.\n"
            "5. STAGED RAISE: z 0.05 -> 0.08 -> 0.107, one move each, "
            "sleep(1.0) + finger read after EVERY stage. Fingers shrinking "
            "toward 0 but min |f| > 0.005 = slip in progress: do NOT open - "
            "stay closed and lower to z 0.02 to re-seat the cube, sleep, "
            "re-read, re-judge. Fingers ~0 = escaped: lower, reposition, "
            "re-grasp. Once 0.107 verifies: pull x to 0.45-0.50, then raise "
            "to z ~0.18 staged the same way. Never raise >6 cm in one move; "
            "lifting from x > 0.58 stalls.\n"
            "Never close unless the gate passes; never descend with the "
            "gripper closed."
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
