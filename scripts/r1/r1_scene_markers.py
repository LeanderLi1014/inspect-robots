#!/usr/bin/env python3
"""Publish the R1 block-onto-card scene as RViz markers.

The table, cardboard and 20 mm block are defined in
``plugins/inspect-robots-isaacsim/src/inspect_robots_isaacsim/robots/workspace.py``
(``Workspace``). That module lives in the project venv, while this node runs
under the system ``python3`` that has ``rclpy``, so the numbers are mirrored
here. Keep them in sync with ``Workspace``.

The markers are visual only: r1_baseline's mock backend has no physics, so the
block never moves. They show where the scene sits relative to the robot.

Started automatically by ``r1_bringup.sh --rviz``; add a Marker display on
``/r1_scene_markers`` in RViz to see it.
"""

from __future__ import annotations

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from visualization_msgs.msg import Marker, MarkerArray

# Mirrors Workspace (metres, robot base frame at the origin, +X forward).
TABLE_TOP_Z = 0.867
TABLE_SIZE = (0.90, 0.80)
TABLE_CENTER_XY = (0.68, 0.00)
PAPER_SIZE = (0.105, 0.148)
PAPER_XY = (0.610, 0.010)
PAPER_THICKNESS = 0.003
BLOCK_EDGE = 0.020
BLOCK_XY = (0.587, -0.110)

FRAME_ID = "robot_base_link"
TOPIC = "/r1_scene_markers"


def _cube(marker_id: int, position: tuple[float, float, float],
          size: tuple[float, float, float],
          rgba: tuple[float, float, float, float]) -> Marker:
    marker = Marker()
    marker.header.frame_id = FRAME_ID
    marker.ns = "r1_scene"
    marker.id = marker_id
    marker.type = Marker.CUBE
    marker.action = Marker.ADD
    marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = position
    marker.pose.orientation.w = 1.0
    marker.scale.x, marker.scale.y, marker.scale.z = size
    marker.color.r, marker.color.g, marker.color.b, marker.color.a = rgba
    return marker


class SceneMarkers(Node):
    """Latched MarkerArray publisher for the pick-place workspace."""

    def __init__(self) -> None:
        super().__init__("r1_scene_markers")
        qos = QoSProfile(depth=1)
        qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        qos.reliability = ReliabilityPolicy.RELIABLE
        self._publisher = self.create_publisher(MarkerArray, TOPIC, qos)
        self._markers = self._build()
        self.create_timer(1.0, self._publish)
        self._publish()

    def _build(self) -> MarkerArray:
        array = MarkerArray()
        array.markers.append(
            _cube(
                0,
                (TABLE_CENTER_XY[0], TABLE_CENTER_XY[1], TABLE_TOP_Z - 0.02),
                (TABLE_SIZE[0], TABLE_SIZE[1], 0.04),
                (0.25, 0.25, 0.28, 1.0),
            )
        )
        array.markers.append(
            _cube(
                1,
                (PAPER_XY[0], PAPER_XY[1], TABLE_TOP_Z + PAPER_THICKNESS / 2.0),
                (PAPER_SIZE[0], PAPER_SIZE[1], PAPER_THICKNESS),
                (0.55, 0.36, 0.17, 1.0),
            )
        )
        array.markers.append(
            _cube(
                2,
                (BLOCK_XY[0], BLOCK_XY[1], TABLE_TOP_Z + BLOCK_EDGE / 2.0),
                (BLOCK_EDGE, BLOCK_EDGE, BLOCK_EDGE),
                (0.95, 0.95, 0.95, 1.0),
            )
        )
        return array

    def _publish(self) -> None:
        stamp = self.get_clock().now().to_msg()
        for marker in self._markers.markers:
            marker.header.stamp = stamp
        self._publisher.publish(self._markers)


def main() -> None:
    """Spin the marker publisher until interrupted."""
    rclpy.init()
    node = SceneMarkers()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
