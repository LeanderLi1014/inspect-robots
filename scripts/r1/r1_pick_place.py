"""Run pick_place on the R1 robot through the ROS embodiment.

Connects to rosbridge (started by ``r1_bringup.sh``) and runs the
``pick_place_joint`` task with the configured policy. The embodiment wraps the
R1 right arm (j8-j14); success is captured by an operator (or VLM) grader.

``--policy agent`` builds the LLM agent here with the R1 brief below: the
real/mock cell has no metric perception, so it names the fixed block and card
coordinates and the 134.7 mm EE-to-jaw offset. The Isaac-ROS backend
(``r1_bringup.sh --sim-backend isaac-ros``) grades the run with the
simulator's privileged oracle via ``--grader isaac-status``.

``--action-mode joint_pos`` (default) publishes joint targets straight to the
``joint_trajectory`` controller. ``--action-mode eef_abs`` exposes the same
``move_to`` interface as the Isaac R1 runner: ``[x, y, z, yaw, pitch, gripper]``
in ``robot_base_link``, resolved to joints by MoveIt ``/compute_ik``.

The arm command channel is independent: ``--arm-command topic`` (sim) publishes
``JointTrajectory`` directly to ``/right_arm_controller/joint_trajectory``;
``--arm-command action`` (real) publishes to ``/inspect/arm_trajectory`` and
``arm_action_bridge.py`` calls the controller's ``FollowJointTrajectory``
action. ``auto`` picks action for real and topic for sim.

Usage (usually called by r1_bringup.sh, but can run standalone)::

    python scripts/r1/r1_pick_place.py --mode real
    python scripts/r1/r1_pick_place.py --mode sim --policy agent
    python scripts/r1/r1_pick_place.py --mode sim --action-mode eef_abs
    python scripts/r1/r1_pick_place.py --mode sim --action-mode eef_abs \\
        --shm-cameras left_rgb:left:640x480,right_rgb:right:640x480
    python scripts/r1/r1_pick_place.py --mode real --arm-command action
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

# Importing the tasks plugin registers its @task factories (pick_place_joint)
# so run_eval can resolve the task by name.
import inspect_robots_tasks  # noqa: F401
from inspect_robots_ros.embodiment import RosEmbodiment

from inspect_robots import eval as run_eval

#: R1 right arm joints the inspect-robots embodiment controls.
#: Matches the dataset's action order and the Isaac ``r1.RIGHT_ARM_JOINTS``.
R1_RIGHT_ARM_JOINTS = "j8,j9,j10,j11,j12,j13,j14"

#: The joint_trajectory_controller command topic for the right arm (mock JTC).
R1_RIGHT_ARM_COMMAND_TOPIC = "/right_arm_controller/joint_trajectory"

#: Bridge input used when the arm is driven through the FollowJointTrajectory
#: action (real cabinet): arm_action_bridge.py forwards it to
#: /right_arm_controller/follow_joint_trajectory.
R1_RIGHT_ARM_ACTION_TOPIC = "/inspect/arm_trajectory"

#: Merged joint states (arm j8-j14 + synthetic "gripper"), republished by
#: gripper_bridge.py from /joint_states and /gripper_joint_states so that the
#: embodiment sees arm and gripper state in a single JointState message.
JOINT_STATES_TOPIC = "/inspect/joint_states"

#: Joint limits from the URDF / controller config (radians).
#: Verified against r1_motion/config/ros2_controllers_mock.yaml and the
#: actual collision-free range observed in the dataset.
R1_RIGHT_ARM_LOW = (-3.00, -2.20, -2.90, -3.05, -2.90, -3.05, -2.90)
R1_RIGHT_ARM_HIGH = (3.00, 2.20, 2.90, 3.05, 2.90, 3.05, 2.90)

# --- eef_abs (Cartesian move_to) configuration -------------------------------
#
# Matches the Isaac R1 runner: the action is the pose of
# ``r_gripper_base_link`` (Isaac's ``r1.EE_BODY``) in the robot-base frame,
# solved by MoveIt's IK group ``right_arm``. The action layout is
# [x, y, z, yaw, pitch, gripper], yaw about +z and pitch about +y over a
# fixed top-down grasp pose.
IK_GROUP = "right_arm"
IK_LINK = "r_gripper_base_link"
IK_FRAME = "robot_base_link"
#: Whole-robot joint state (arm + waist + fingers) seeded into IK/FK.
IK_SEED_TOPIC = "/joint_states_combined"
#: Workspace box in IK_FRAME. Defaults come from the Isaac scene (table top
#: 0.867 m); recalibrate these for the real cell before running eef_abs there.
R1_EEF_LOW = "0.15,-0.45,0.85,-1.75,-2.2"
R1_EEF_HIGH = "0.75,0.45,1.40,1.75,2.2"

# --- Gripper (夹爪) configuration -------------------------------------------
#
# The R1 uses two prismatic finger joints driven in opposite directions.
# r1_baseline controls the gripper through ROS 2 *actions*
# (/gripper_driver/dual_gripper_command).
#
# inspect-robots' RosEmbodiment publishes a single normalized float (0=open,
# 1=closed) to a *topic* (/inspect/gripper).  ``gripper_bridge.py`` (started
# by ``r1_bringup.sh``) subscribes to that topic and calls the dual-gripper
# action, mapping 0.0 → position_pct=0 % and 1.0 → position_pct=100 %.
#
# The bridge deduplicates (DEADBAND = 2 percentage points) so that the
# 10 Hz RosEmbodiment publish rate does not flood the action server.
# ---------------------------------------------------------------------------
GRIPPER_TOPIC = "/inspect/gripper"
GRIPPER_JOINT = "gripper"  # label in action dim_labels; not a physical joint
GRIPPER_LOW = 0.0  # mapped by bridge to 0 % (fully open)
GRIPPER_HIGH = 1.0  # mapped by bridge to 100 % (fully closed)

#: Model brief for ``--policy agent`` on this cell. There is no metric
#: perception over ROS, so the fixed scene coordinates and the measured
#: EE-to-jaw offset carry the targeting the Isaac runner gets from ``object:``.
#: Numbers are the Isaac scene's: table 0.867, 20 mm block at (0.587, -0.110),
#: 3 mm card at (0.610, 0.010).
R1_ROS_EVAL_NOTES = """
R1 PICK-AND-PLACE BRIEF (ROS / Isaac backend)
You drive the right arm of an r1 through ROS. move_to takes absolute
[x, y, z, yaw, pitch] in metres and radians in robot_base_link, plus gripper
(0 = open, 1 = closed; the state readback is the measured closure). yaw = pitch
= 0 is the vertical top-down grasp.

FIXED CELL: the scene never moves. Table top z = 0.867.
- Block: 20 mm white cube, centre (0.587, -0.110), so it rests with its centre
  at z = 0.877.
- Card: 105 x 148 mm, centre (0.610, 0.010), 3 mm thick, top z = 0.870. The
  card centre sits at the arm's reach edge: a vertical tool at (0.610, 0.010)
  hits the j9 (shoulder) limit and IK refuses it. Place at the reachable part
  of the card instead, e.g. (0.600, -0.045); block y between about -0.084 and
  +0.084 and x between 0.558 and 0.663 is on the card.
- state[eef] is the r_gripper_base_link control point; the physical jaw centre
  is 0.1347 m below it when the tool is vertical. To put the pads at the
  block's mid-height command z = 0.877 + 0.135 = 1.012. Hover 60 mm above
  that: z = 1.072.

PERCEPTION: right_rgb looks down the tool from the wrist; breast_rgb is the
chest context view. Use them to confirm alignment; there is no object: line in
this mode.

PROCEDURE: move_to x=0.587 y=-0.110 z=1.072 yaw=0 pitch=0 gripper=0 (hover
above the block); descend to z=1.012 at the same x/y; let it settle, then
gripper=1 and hold about 1.5 s; lift back to z=1.072, still commanding
gripper=1, and confirm state[eef] z rose; carry at z~1.09 to x=0.600
y=-0.045; lower to z=1.015 (pads at 0.880, block bottom on the card);
gripper=0; sleep 0.5 s; retreat to z=1.08 while pulling back toward x=0.56;
call done. The controller settles a few millimetres short of each target -
read state[eef] after each move instead of assuming it arrived. If move_to
reports IK failed / unreachable, do not repeat the same target: change x/y
toward the robot first, then adjust z.

GRASP FACTS (measured on this rig):
- Close only after the descent has stopped; never close the gripper while it
  is still moving down.
- Keep the gripper command at 1 through lift, carry and lower. Never set the
  gripper command to the measured readback value.
- While the pads touch the block the closure readback can sit near 0.48; that
  is NOT proof of a grip (a closed empty jaw reads 1.0). The decisive check is
  the lift: the block must rise with the jaw.
- If the block does not rise, reopen, raise ~30 mm, correct x/y by 5-10 mm
  from the state[eef]-versus-block-position difference (the wrist image does
  not track axes reliably), descend, settle and close again.

AIM CORRIDOR: keep every commanded x/y inside x 0.54-0.61, y -0.18 to -0.04
(the block (0.587, -0.110) and the place point (0.600, -0.045) are inside).
Never command x > 0.615 or y > -0.035: past that line the j9 shoulder limit
refuses IK, and an IK refusal during execution aborts the whole trial - it
is not a recoverable tool error. Do not probe or calibrate with exploratory
moves; every move must be toward a pose inside the corridor.

SUCCESS: the block is lifted at least 30 mm with the jaws closed, ends between
the pads on the card, and the jaws are open at the end. Do not push or scoop
the block. SAFETY: never command a closed gripper below z = 1.02; keep moves
small.
"""


class _IsaacStatusGrader:
    """Grade from the Isaac backend's privileged success telemetry.

    ``isaac_sim_bridge.py`` rewrites the status JSON every 0.5 s; this grader
    reads the newest verdict once per trial and records it the same way the
    operator grader would, so the eval log and the ``operator`` scorer report
    the simulator's verdict.
    """

    name = "isaac_status"

    def __init__(self, status_file: Path) -> None:
        self._path = status_file

    def grade(self, record: Any, scene: Any) -> None:
        """Record success/failure, or a grading error when telemetry is unusable."""
        del scene
        try:
            status = json.loads(self._path.read_text())
            age = float(status["age_s"])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            record.metadata["grading_error"] = f"isaac status unavailable: {exc}"
            return
        if age > 10.0:
            record.metadata["grading_error"] = f"isaac status is {age:g}s old"
            return
        record.operator_judgement = "success" if status.get("success") else "failure"
        record.operator_note = (
            f"isaac oracle: on_card={status.get('on_card')} grasped={status.get('grasped')} "
            f"block={status.get('block')} closure={status.get('closure')}"
        )


def _ros_embodiment(
    port: int,
    simulated: bool,
    action_mode: str = "joint_pos",
    shm_cameras: str = "",
    arm_command: str = "topic",
) -> RosEmbodiment:
    """Build RosEmbodiment configured for R1 right arm pick_place."""
    command_topic = (
        R1_RIGHT_ARM_ACTION_TOPIC if arm_command == "action" else R1_RIGHT_ARM_COMMAND_TOPIC
    )
    kwargs: dict[str, object] = {
        "url": f"ws://localhost:{port}",
        "ros_version": 2,
        "joints": R1_RIGHT_ARM_JOINTS,
        "joint_states_topic": JOINT_STATES_TOPIC,
        "command_topic": command_topic,
        "command_type": "joint_trajectory",
        "action_low": ",".join(str(v) for v in R1_RIGHT_ARM_LOW),
        "action_high": ",".join(str(v) for v in R1_RIGHT_ARM_HIGH),
        # Gripper: RosEmbodiment publishes 0-1 to /inspect/gripper;
        # gripper_bridge.py calls the dual_gripper_command action.
        "gripper_topic": GRIPPER_TOPIC,
        # The ROS 2 default is Float64MultiArray, but gripper_bridge.py
        # subscribes to a plain Float64 on this topic.
        "gripper_command_type": "float64",
        "gripper_joint": GRIPPER_JOINT,
        "gripper_low": GRIPPER_LOW,
        "gripper_high": GRIPPER_HIGH,
        "control_hz": 10.0,
        "simulated": simulated,
        "name": "r1_ros",
    }
    if action_mode == "eef_abs":
        kwargs.update(
            action_mode="eef_abs",
            ik_group=IK_GROUP,
            ik_link=IK_LINK,
            ik_frame=IK_FRAME,
            ik_seed_topic=IK_SEED_TOPIC,
            eef_low=R1_EEF_LOW,
            eef_high=R1_EEF_HIGH,
        )
    if shm_cameras:
        kwargs["shm_cameras"] = shm_cameras
    return RosEmbodiment(**kwargs)  # type: ignore[arg-type]


def main() -> None:
    """Parse CLI arguments, run one eval, and print the per-scene results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        default="sim",
        choices=["sim", "real"],
        help="real robot or simulation (default: sim)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=9090,
        help="rosbridge websocket port (default: 9090)",
    )
    parser.add_argument(
        "--policy",
        default="agent",
        help=(
            "inspect-robots policy registry name, or 'agent' for the R1 LLM agent "
            "(default: agent)"
        ),
    )
    parser.add_argument(
        "--model",
        default="deepseek/deepseek-flash",
        help="LLM model for --policy agent (default: deepseek/deepseek-flash)",
    )
    parser.add_argument(
        "--effort",
        default="low",
        help="LLM reasoning effort for --policy agent (default: low)",
    )
    parser.add_argument(
        "--max-llm-calls",
        type=int,
        default=50,
        help="model call budget for --policy agent (default: 50)",
    )
    parser.add_argument(
        "--llm-timeout-s",
        type=float,
        default=180.0,
        help="per-call LLM timeout for --policy agent (default: 180)",
    )
    parser.add_argument(
        "--action-mode",
        default="joint_pos",
        choices=["joint_pos", "eef_abs"],
        help=(
            "joint_pos publishes joint targets directly; eef_abs exposes the "
            "Isaac-style [x, y, z, yaw, pitch, gripper] move_to solved by MoveIt IK "
            "(default: joint_pos)"
        ),
    )
    parser.add_argument(
        "--arm-command",
        default="auto",
        choices=["auto", "topic", "action"],
        help=(
            "arm command channel: topic publishes JointTrajectory straight to "
            "/right_arm_controller/joint_trajectory (mock JTC); action publishes to "
            "/inspect/arm_trajectory and arm_action_bridge.py calls the "
            "FollowJointTrajectory action (real cabinet). auto = action for real, "
            "topic for sim (default: auto)"
        ),
    )
    parser.add_argument(
        "--shm-cameras",
        default="",
        help=(
            "R1 shared-memory cameras as name:camera_id:WxH[, ...] read from "
            "/dev/shm/aitu_camera_<camera_id>, for example "
            "'left_rgb:left:640x480,right_rgb:right:640x480' (default: off)"
        ),
    )
    parser.add_argument(
        "--log-dir",
        default="logs/r1_pick_place",
        help="where to write EvalLogs and recordings",
    )
    parser.add_argument(
        "--task",
        default="pick_place_joint",
        help="inspect-robots task registry name (default: pick_place_joint)",
    )
    parser.add_argument(
        "--grader",
        default="operator",
        help=(
            "grader registry name for the success judgement, 'none', or "
            "'isaac-status' to read the Isaac backend's oracle "
            "(default: operator). The joint-space task has no privileged "
            "success signal, so a grader must capture the verdict."
        ),
    )
    parser.add_argument(
        "--isaac-status-file",
        default="logs/r1_isaac_ros/isaac_status.json",
        help="telemetry file for --grader isaac-status (written by isaac_sim_bridge.py)",
    )
    parser.add_argument(
        "--extra",
        default=os.environ.get("INSPECT_EXTRA", ""),
        help="extra args forwarded to eval (or set INSPECT_EXTRA env var)",
    )
    args = parser.parse_args()
    arm_command = args.arm_command
    if arm_command == "auto":
        arm_command = "action" if args.mode == "real" else "topic"

    embodiment = _ros_embodiment(
        port=args.port,
        simulated=(args.mode == "sim"),
        action_mode=args.action_mode,
        shm_cameras=args.shm_cameras,
        arm_command=arm_command,
    )

    policy: Any = args.policy
    if args.policy == "agent":
        from inspect_robots_agent import LLMAgentPolicy

        policy = LLMAgentPolicy(
            model=args.model,
            effort=args.effort,
            max_llm_calls=args.max_llm_calls,
            transcript_echo=True,
            depth="off",
            max_speed_frac=0.8,
            eval_notes=R1_ROS_EVAL_NOTES,
            timeout_s=args.llm_timeout_s,
        )
    grader: Any
    if args.grader == "none":
        grader = None
    elif args.grader == "isaac-status":
        grader = _IsaacStatusGrader(Path(args.isaac_status_file))
    else:
        grader = args.grader

    print(f"[r1_pick_place] mode={args.mode}, policy={args.policy}")
    print(f"[r1_pick_place] rosbridge: ws://localhost:{args.port}")
    print(f"[r1_pick_place] action mode: {args.action_mode}")
    print(f"[r1_pick_place] arm command: {arm_command} → {embodiment.command_topic}")
    if args.shm_cameras:
        print(f"[r1_pick_place] shm cameras: {args.shm_cameras}")
    print(f"[r1_pick_place] arm joints: {R1_RIGHT_ARM_JOINTS}")
    print(f"[r1_pick_place] command topic: {R1_RIGHT_ARM_COMMAND_TOPIC}")
    print(f"[r1_pick_place] log dir: {args.log_dir}")
    print(f"[r1_pick_place] task: {args.task}")
    print(f"[r1_pick_place] grader: {args.grader}")
    if args.policy == "agent":
        print(f"[r1_pick_place] model: {args.model} (effort={args.effort})")
    print()

    try:
        logs = run_eval(
            task=args.task,
            policy=policy,
            embodiment=embodiment,
            log_dir=args.log_dir,
            grader=grader,
        )
    except KeyboardInterrupt:
        print("\n[r1_pick_place] interrupted by user", file=sys.stderr)
        sys.exit(130)

    for log in logs:
        status_icon = "OK" if log.status == "success" else "FAIL"
        print(f"\n[r1_pick_place] {status_icon}  {log}")
        for scene_result in log.samples:
            scores = {
                k: f"{v:.3f}" if isinstance(v, float) else str(v)
                for k, v in scene_result.reduced.items()
            }
            print(f"  scene {scene_result.scene_id}: {scores}")


if __name__ == "__main__":
    main()
