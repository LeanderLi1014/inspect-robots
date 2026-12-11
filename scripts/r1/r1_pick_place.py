"""Run pick_place on the R1 robot through the ROS embodiment.

Connects to rosbridge (started by ``r1_bringup.sh``) and runs the
joint-space ``pick_place_joint`` task with the configured policy. The
embodiment wraps the R1 right arm (j8–j14) through a joint_trajectory
controller; success is captured by an operator (or VLM) grader.

Usage (usually called by r1_bringup.sh, but can run standalone)::

    python scripts/r1/r1_pick_place.py --mode real
    python scripts/r1/r1_pick_place.py --mode sim --policy agent
"""

from __future__ import annotations

import argparse
import os
import sys

from inspect_robots import eval as run_eval
from inspect_robots_ros.embodiment import RosEmbodiment

# Importing the tasks plugin registers its @task factories (pick_place_joint)
# so run_eval can resolve the task by name.
import inspect_robots_tasks  # noqa: F401

#: R1 right arm joints the inspect-robots embodiment controls.
#: Matches the dataset's action order and the Isaac ``r1.RIGHT_ARM_JOINTS``.
R1_RIGHT_ARM_JOINTS = "j8,j9,j10,j11,j12,j13,j14"

#: The joint_trajectory_controller command topic for the right arm.
R1_RIGHT_ARM_COMMAND_TOPIC = "/right_arm_controller/joint_trajectory"

#: Merged joint states (arm j8–j14 + synthetic "gripper"), republished by
#: gripper_bridge.py from /joint_states and /gripper_joint_states so that the
#: embodiment sees arm and gripper state in a single JointState message.
JOINT_STATES_TOPIC = "/inspect/joint_states"

#: Joint limits from the URDF / controller config (radians).
#: Verified against r1_motion/config/ros2_controllers_mock.yaml and the
#: actual collision-free range observed in the dataset.
R1_RIGHT_ARM_LOW = (-3.00, -2.20, -2.90, -3.05, -2.90, -3.05, -2.90)
R1_RIGHT_ARM_HIGH = (3.00, 2.20, 2.90, 3.05, 2.90, 3.05, 2.90)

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
GRIPPER_LOW = 0.0   # mapped by bridge to 0 % (fully open)
GRIPPER_HIGH = 1.0  # mapped by bridge to 100 % (fully closed)


def _ros_embodiment(port: int, simulated: bool) -> RosEmbodiment:
    """Build RosEmbodiment configured for R1 right arm pick_place."""
    return RosEmbodiment(
        url=f"ws://localhost:{port}",
        ros_version=2,
        joints=R1_RIGHT_ARM_JOINTS,
        joint_states_topic=JOINT_STATES_TOPIC,
        command_topic=R1_RIGHT_ARM_COMMAND_TOPIC,
        command_type="joint_trajectory",
        action_low=",".join(str(v) for v in R1_RIGHT_ARM_LOW),
        action_high=",".join(str(v) for v in R1_RIGHT_ARM_HIGH),
        # Gripper: RosEmbodiment publishes 0–1 to /inspect/gripper;
        # gripper_bridge.py calls the dual_gripper_command action.
        gripper_topic=GRIPPER_TOPIC,
        gripper_joint=GRIPPER_JOINT,
        gripper_low=GRIPPER_LOW,
        gripper_high=GRIPPER_HIGH,
        control_hz=10.0,
        simulated=simulated,
        name="r1_ros",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", default="sim", choices=["sim", "real"],
        help="real robot or simulation (default: sim)",
    )
    parser.add_argument(
        "--port", type=int, default=9090,
        help="rosbridge websocket port (default: 9090)",
    )
    parser.add_argument(
        "--policy", default="agent",
        help="inspect-robots policy registry name (default: agent)",
    )
    parser.add_argument(
        "--log-dir", default="logs/r1_pick_place",
        help="where to write EvalLogs and recordings",
    )
    parser.add_argument(
        "--task", default="pick_place_joint",
        help="inspect-robots task registry name (default: pick_place_joint)",
    )
    parser.add_argument(
        "--grader", default="operator",
        help=(
            "grader registry name for the success judgement, or 'none' "
            "(default: operator). The joint-space task has no privileged "
            "success signal, so a grader must capture the verdict."
        ),
    )
    parser.add_argument(
        "--extra", default=os.environ.get("INSPECT_EXTRA", ""),
        help="extra args forwarded to eval (or set INSPECT_EXTRA env var)",
    )
    args = parser.parse_args()

    embodiment = _ros_embodiment(
        port=args.port,
        simulated=(args.mode == "sim"),
    )

    print(f"[r1_pick_place] mode={args.mode}, policy={args.policy}")
    print(f"[r1_pick_place] rosbridge: ws://localhost:{args.port}")
    print(f"[r1_pick_place] arm joints: {R1_RIGHT_ARM_JOINTS}")
    print(f"[r1_pick_place] command topic: {R1_RIGHT_ARM_COMMAND_TOPIC}")
    print(f"[r1_pick_place] log dir: {args.log_dir}")
    print(f"[r1_pick_place] task: {args.task}")
    print(f"[r1_pick_place] grader: {args.grader}")
    print()

    grader = None if args.grader == "none" else args.grader
    try:
        logs = run_eval(
            task=args.task,
            policy=args.policy,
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
        if log.results:
            for scene_result in log.results:
                scores = {
                    k: f"{v:.3f}" if isinstance(v, float) else str(v)
                    for k, v in scene_result.scores.items()
                }
                print(f"  scene {scene_result.scene_id}: {scores}")


if __name__ == "__main__":
    main()