"""Bridge between inspect-robots and the R1 arm action interface.

``RosEmbodiment`` keeps publishing a single-point ``JointTrajectory`` at
``control_hz``, but rosbridge cannot call ROS 2 actions.  This node subscribes
to that topic and forwards every trajectory as a goal to the controller's
``control_msgs/action/FollowJointTrajectory`` server.  Both the mock
ros2_control JTC and the real control cabinet expose the same action, so one
bridge covers both.

Run as a standalone ROS 2 node (requires a sourced ROS workspace)::

    python scripts/r1/arm_action_bridge.py

Or let ``r1_bringup.sh`` start it automatically (``--arm-command action``).
"""

from __future__ import annotations

import argparse
import sys

import rclpy
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.action.client import ClientGoalHandle
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory

#: Topic the RosEmbodiment publishes single-point arm trajectories to.
ARM_TOPIC = "/inspect/arm_trajectory"

#: Controller action, identical on the mock stack and the real cabinet.
ARM_ACTION = "/right_arm_controller/follow_joint_trajectory"


class ArmActionBridge(Node):
    """Forward ``JointTrajectory`` messages from rosbridge to the arm action."""

    def __init__(self, topic: str = ARM_TOPIC, action_name: str = ARM_ACTION) -> None:
        super().__init__("inspect_arm_action_bridge")
        self._action_name = action_name
        self._client = ActionClient(self, FollowJointTrajectory, action_name)
        self._goal_in_flight = False
        self._warned_not_ready = False
        self.create_subscription(JointTrajectory, topic, self._on_trajectory, 10)
        self.get_logger().info(f"Arm action bridge ready: {topic} → {action_name}")

    def wait_for_server(self, timeout_s: float = 10.0) -> bool:
        """Block until the controller action is discovered."""
        return self._client.wait_for_server(timeout_sec=timeout_s)

    def _on_trajectory(self, msg: JointTrajectory) -> None:
        if not msg.points:
            return
        if not self._client.server_is_ready():
            if not self._warned_not_ready:
                self.get_logger().warn(f"action {self._action_name} not available yet; dropping")
                self._warned_not_ready = True
            return
        self._warned_not_ready = False
        # A newer goal preempts the previous one; only skip while the current
        # goal has not been accepted yet, to avoid piling up send_goal futures.
        if self._goal_in_flight:
            return
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = msg
        self._goal_in_flight = True
        future = self._client.send_goal_async(goal)
        future.add_done_callback(self._on_goal_response)

    def _on_goal_response(self, future: object) -> None:
        self._goal_in_flight = False
        try:
            handle = future.result()  # type: ignore[attr-defined]
        except Exception as exc:
            self.get_logger().error(f"send_goal_async failed: {exc}")
            return
        if isinstance(handle, ClientGoalHandle) and not handle.accepted:
            self.get_logger().warn("arm trajectory goal rejected by the controller")


def main() -> None:
    """Run the arm action bridge until interrupted."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic", default=ARM_TOPIC, help=f"input topic (default: {ARM_TOPIC})")
    parser.add_argument(
        "--action", default=ARM_ACTION, help=f"controller action (default: {ARM_ACTION})"
    )
    args = parser.parse_args()

    rclpy.init(args=sys.argv)
    bridge = ArmActionBridge(topic=args.topic, action_name=args.action)
    if not bridge.wait_for_server():
        bridge.get_logger().warn(
            f"action {args.action} was not discovered within 10s; will retry on each command"
        )
    try:
        rclpy.spin(bridge)
    except KeyboardInterrupt:
        pass
    finally:
        bridge.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
