"""Bridge between inspect-robots and the R1 gripper / joint states.

Two jobs:

1. **Gripper command** — the RosEmbodiment publishes a normalized gripper
   command (0.0 = open, 1.0 = closed) to ``/inspect/gripper``.  This node
   forwards it to the R1's native ``DualGripperCommand`` action on
   ``/gripper_driver/dual_gripper_command`` (mapping 0-1 to 0-100 %).

2. **Joint-state merge** — the arm's ``/joint_states`` and the gripper's
   ``/gripper_joint_states`` are published by *different* nodes, and
   RosEmbodiment requires every configured joint (j8-j14 **and** a gripper
   entry) in a *single* JointState message.  This node republishes a merged
   ``/inspect/joint_states`` that adds a joint named ``gripper`` holding the
   normalized closed fraction derived from the finger feedback.

Run as a standalone ROS 2 node (requires a sourced ROS workspace with
``r1_interfaces``)::

    python scripts/r1/gripper_bridge.py

Or let ``r1_bringup.sh`` start it automatically (the default).
"""

from __future__ import annotations

import sys

import rclpy
from r1_interfaces.action import DualGripperCommand
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64

#: Topic that the RosEmbodiment publishes gripper commands to.
GRIPPER_TOPIC = "/inspect/gripper"

#: Action server that drives both R1 fingers.
GRIPPER_ACTION = "/gripper_driver/dual_gripper_command"

#: Arm joint states (from joint_state_broadcaster) and finger states (driver).
ARM_JOINT_STATES_TOPIC = "/joint_states"
FINGER_JOINT_STATES_TOPIC = "/gripper_joint_states"

#: Merged output consumed by RosEmbodiment (arm joints + synthetic "gripper").
MERGED_JOINT_STATES_TOPIC = "/inspect/joint_states"
GRIPPER_JOINT_NAME = "gripper"

#: gripper_driver maps percentage → finger position as
#:   pos = -0.02 * (100 - pct) / 100   ∈ [-0.02 (open), 0.0 (closed)].
#: So closed_fraction = 1 + pos / FINGER_TRAVEL.
FINGER_TRAVEL = 0.02

#: Only call the action when the value changes by more than this fraction.
#: RosEmbodiment publishes at control_hz (10 Hz); without this threshold a
#: single close/open would fire dozens of redundant actions.
DEADBAND = 0.02

#: Action parameters that stay the same for every call.
SPEED_PCT = 50.0
FORCE_PCT = 50.0
TIMEOUT_SEC = 5.0


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


class GripperBridge(Node):
    """Forward gripper commands and republish a merged JointState."""

    def __init__(self) -> None:
        super().__init__("gripper_bridge")
        self._last_pct: float = -1.0  # sentinel guarantees first send
        self._last_cmd_closed: float = 0.0
        self._finger_closed: float = 0.0
        self._have_finger = False
        self._goal_handle = None

        self._action_client = ActionClient(self, DualGripperCommand, GRIPPER_ACTION)
        self._sub = self.create_subscription(Float64, GRIPPER_TOPIC, self._on_gripper, 10)

        # Joint-state merge: input arm + fingers, output merged.
        self._merged_pub = self.create_publisher(JointState, MERGED_JOINT_STATES_TOPIC, 10)
        # gripper_driver publishes finger states with SensorDataQoS (BEST_EFFORT);
        # a default RELIABLE subscription would silently receive nothing.
        finger_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(
            JointState, FINGER_JOINT_STATES_TOPIC, self._on_finger_state, finger_qos,
        )
        self._arm_sub = self.create_subscription(
            JointState, ARM_JOINT_STATES_TOPIC, self._on_arm_state, 10,
        )

        self.get_logger().info(
            f"Gripper bridge ready: {GRIPPER_TOPIC} → {GRIPPER_ACTION}; "
            f"{ARM_JOINT_STATES_TOPIC}+{FINGER_JOINT_STATES_TOPIC} → {MERGED_JOINT_STATES_TOPIC}"
        )

    # -- gripper command path -------------------------------------------------
    def _on_gripper(self, msg: Float64) -> None:
        """Map 0.0-1.0 to 0 %-100 % position and call the action."""
        closed = _clamp01(float(msg.data))
        self._last_cmd_closed = closed
        pct = closed * 100.0
        if abs(pct - self._last_pct) < DEADBAND:
            return
        self._last_pct = pct

        goal = DualGripperCommand.Goal()
        goal.left_position_pct = pct
        goal.right_position_pct = pct
        goal.speed_pct = SPEED_PCT
        goal.force_pct = FORCE_PCT
        goal.timeout_sec = TIMEOUT_SEC

        self.get_logger().debug(f"Gripper → {pct:.0f} %")
        self._action_client.send_goal_async(goal)

    # -- joint-state merge ----------------------------------------------------
    def _on_finger_state(self, msg: JointState) -> None:
        """Derive normalized closed fraction (0 open, 1 closed) from a finger."""
        if not msg.position:
            return
        pos = float(msg.position[0])
        self._finger_closed = _clamp01(1.0 + pos / FINGER_TRAVEL)
        self._have_finger = True

    def _on_arm_state(self, msg: JointState) -> None:
        """Republish arm joints plus a synthetic ``gripper`` entry."""
        if len(msg.name) != len(msg.position):
            return
        # Prefer real finger feedback; fall back to the last commanded value
        # before the first finger sample arrives.
        closed = self._finger_closed if self._have_finger else self._last_cmd_closed

        names = [n for n in msg.name if n != GRIPPER_JOINT_NAME]
        positions = [
            float(p) for n, p in zip(msg.name, msg.position, strict=True) if n != GRIPPER_JOINT_NAME
        ]
        names.append(GRIPPER_JOINT_NAME)
        positions.append(closed)

        merged = JointState()
        merged.header = msg.header
        merged.name = names
        merged.position = positions
        self._merged_pub.publish(merged)


def main() -> None:
    """Run the gripper bridge node until interrupted."""
    rclpy.init(args=sys.argv)
    try:
        rclpy.spin(GripperBridge())
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.shutdown()


if __name__ == "__main__":
    main()
