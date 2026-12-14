"""ROS 2 side of the Isaac Sim r1 backend.

Isaac (``run_r1_ros_bridge.py``) owns the physics and cameras; this node makes
it look like the r1 controller stack to everything else:

* publishes ``/joint_states_combined`` (all 20 URDF joints, the state MoveIt
  seeds ``/compute_ik`` from) and ``/inspect/joint_states`` (j8-j14 plus the
  synthetic ``gripper`` closure RosEmbodiment reads);
* forwards ``/right_arm_controller/joint_trajectory`` and ``/inspect/gripper``
  to the simulator over the TCP JSON-line protocol;
* writes the simulator's privileged success telemetry to a JSON status file
  that the eval's ``isaac-status`` grader reads.

Run after the Isaac bridge is listening (requires a sourced ROS workspace)::

    python scripts/r1/isaac_sim_bridge.py --isaac-port 9550
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64
from trajectory_msgs.msg import JointTrajectory

#: All 20 movable URDF joints, in URDF order (j15 waist tilt, j16 waist
#: gyration; the four finger joints).
URDF_JOINTS = (
    *(f"j{i}" for i in range(1, 17)),
    "l_left_finger_joint",
    "l_right_finger_joint",
    "r_left_finger_joint",
    "r_right_finger_joint",
)

#: Right-arm joints the RosEmbodiment commands (same order as its action).
RIGHT_ARM_JOINTS = ("j8", "j9", "j10", "j11", "j12", "j13", "j14")

#: URDF joints whose names differ from the Isaac asset (j15 waist tilt,
#: j16 waist gyration). Look up with the URDF name when publishing.
URDF_TO_ISAAC = {"j15": "waist_tilt_joint", "j16": "waist_gyration_joint"}

#: One finger's travel, for the measured closure (0 open, 1 closed).
FINGER_TRAVEL = 0.02

#: Topics shared with the rest of the stack.
ARM_COMMAND_TOPIC = "/right_arm_controller/joint_trajectory"
GRIPPER_TOPIC = "/inspect/gripper"
MERGED_JOINT_STATES_TOPIC = "/inspect/joint_states"
COMBINED_JOINT_STATES_TOPIC = "/joint_states_combined"

#: A telemetry sample older than this is not worth republishing.
STALE_AFTER_S = 1.0


class IsaacClient(threading.Thread):
    """Reconnecting JSON-line client for the Isaac bridge."""

    def __init__(self, host: str, port: int) -> None:
        super().__init__(daemon=True)
        self._host = host
        self._port = port
        self._socket: socket.socket | None = None
        self._lock = threading.Lock()
        self._stop = False
        self.joint_names: list[str] = []
        self.latest: dict[str, Any] | None = None
        self.latest_time = 0.0

    def run(self) -> None:
        """Reconnect and consume telemetry until ``stop()``."""
        while not self._stop:
            try:
                conn = socket.create_connection((self._host, self._port), timeout=2.0)
            except OSError:
                time.sleep(1.0)
                continue
            conn.settimeout(0.5)
            with self._lock:
                self._socket = conn
            buffer = b""
            try:
                while not self._stop:
                    try:
                        chunk = conn.recv(65536)
                    except TimeoutError:
                        continue
                    if not chunk:
                        break
                    buffer += chunk
                    while b"\n" in buffer:
                        line, buffer = buffer.split(b"\n", 1)
                        self._handle(line)
            except OSError:
                pass
            with self._lock:
                if self._socket is conn:
                    self._socket = None
            with contextlib.suppress(OSError):
                conn.close()
            time.sleep(0.5)

    def _handle(self, line: bytes) -> None:
        try:
            message = json.loads(line)
        except ValueError:
            return
        if not isinstance(message, dict):
            return
        if message.get("type") == "hello":
            names = message.get("jnames")
            if isinstance(names, list):
                self.joint_names = [str(name) for name in names]
        elif message.get("type") == "state":
            self.latest = message
            self.latest_time = time.monotonic()

    def send(self, payload: dict[str, Any]) -> None:
        """Send one command line; drop it while disconnected."""
        line = (json.dumps(payload) + "\n").encode()
        with self._lock:
            conn = self._socket
        if conn is None:
            return
        with contextlib.suppress(OSError):
            conn.sendall(line)

    def stop(self) -> None:
        """Stop reconnecting and close the connection."""
        self._stop = True
        with self._lock:
            if self._socket is not None:
                with contextlib.suppress(OSError):
                    self._socket.close()


class IsaacSimBridge(Node):
    """Publish Isaac state as ROS joint states and forward ROS commands."""

    def __init__(
        self,
        *,
        host: str,
        port: int,
        status_file: Path | None,
        publish_hz: float = 30.0,
    ) -> None:
        super().__init__("isaac_sim_bridge")
        self._client = IsaacClient(host, port)
        self._status_file = status_file
        self._status_tmp = (
            status_file.with_suffix(status_file.suffix + ".tmp") if status_file else None
        )
        self._last_warn = 0.0
        self._announced_success = False

        self._combined_pub = self.create_publisher(JointState, COMBINED_JOINT_STATES_TOPIC, 10)
        self._merged_pub = self.create_publisher(JointState, MERGED_JOINT_STATES_TOPIC, 10)
        self._arm_sub = self.create_subscription(
            JointTrajectory, ARM_COMMAND_TOPIC, self._on_trajectory, 10
        )
        self._gripper_sub = self.create_subscription(Float64, GRIPPER_TOPIC, self._on_gripper, 10)
        self.create_timer(1.0 / publish_hz, self._publish_state)
        if status_file is not None:
            self.create_timer(0.5, self._write_status)
        self._client.start()
        self.get_logger().info(
            f"Isaac sim bridge ready: {COMBINED_JOINT_STATES_TOPIC}+{MERGED_JOINT_STATES_TOPIC} "
            f"<- isaac://{host}:{port}; {ARM_COMMAND_TOPIC}+{GRIPPER_TOPIC} -> isaac"
        )

    # -- commands ---------------------------------------------------------
    def _on_trajectory(self, msg: JointTrajectory) -> None:
        if not msg.points or not msg.joint_names:
            return
        last = msg.points[-1]
        if len(last.positions) != len(msg.joint_names):
            return
        positions = dict(zip(msg.joint_names, last.positions, strict=True))
        if any(name not in positions for name in RIGHT_ARM_JOINTS):
            now = time.monotonic()
            if now - self._last_warn > 5.0:
                self.get_logger().warn(
                    f"arm trajectory without {RIGHT_ARM_JOINTS}; got {msg.joint_names}"
                )
                self._last_warn = now
            return
        self._client.send(
            {
                "type": "joints",
                "positions": [float(positions[name]) for name in RIGHT_ARM_JOINTS],
            }
        )

    def _on_gripper(self, msg: Float64) -> None:
        self._client.send(
            {"type": "gripper", "closure": max(0.0, min(1.0, float(msg.data)))}
        )

    # -- state ------------------------------------------------------------
    def _publish_state(self) -> None:
        telemetry = self._client.latest
        if telemetry is None or time.monotonic() - self._client.latest_time > STALE_AFTER_S:
            return
        values = telemetry.get("j")
        if not isinstance(values, list) or len(values) != len(self._client.joint_names):
            return
        by_name = dict(zip(self._client.joint_names, values, strict=True))
        stamp = self.get_clock().now().to_msg()

        combined = JointState()
        combined.header.stamp = stamp
        combined.name = list(URDF_JOINTS)
        combined.position = [
            float(by_name.get(URDF_TO_ISAAC.get(name, name), 0.0)) for name in URDF_JOINTS
        ]

        merged = JointState()
        merged.header.stamp = stamp
        merged.name = [*RIGHT_ARM_JOINTS, "gripper"]
        merged.position = [float(by_name.get(name, 0.0)) for name in RIGHT_ARM_JOINTS]
        merged.position.append(_measured_closure(by_name))

        self._combined_pub.publish(combined)
        self._merged_pub.publish(merged)

    def _write_status(self) -> None:
        telemetry = self._client.latest
        if telemetry is None or self._status_file is None or self._status_tmp is None:
            return
        status = {
            key: telemetry.get(key)
            for key in (
                "success",
                "on_card",
                "grasped",
                "tight",
                "in_pads",
                "block",
                "closure",
                "eef",
                "eef_quat",
            )
        }
        status["age_s"] = round(time.monotonic() - self._client.latest_time, 2)
        try:
            self._status_file.parent.mkdir(parents=True, exist_ok=True)
            self._status_tmp.write_text(json.dumps(status))
            os.replace(self._status_tmp, self._status_file)
        except OSError as exc:
            self.get_logger().warn(f"could not write status file: {exc}")
        if status["success"] and not self._announced_success:
            self._announced_success = True
            self.get_logger().info(
                f"ISAAC SUCCESS: block={status['block']} closure={status['closure']}"
            )

    def stop(self) -> None:
        """Stop the telemetry client (call before shutting rclpy down)."""
        self._client.stop()


def _measured_closure(by_name: dict[str, float]) -> float:
    """Normalized closure (0 open, 1 closed) from the two finger strokes."""
    left = float(by_name.get("r_left_finger_joint", 0.0))
    right = float(by_name.get("r_right_finger_joint", 0.0))
    span = abs(right - left) / 2.0
    return max(0.0, min(1.0, 1.0 - span / FINGER_TRAVEL))


def main() -> None:
    """Run the bridge until interrupted."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isaac-host", default="127.0.0.1", help="Isaac bridge host")
    parser.add_argument("--isaac-port", type=int, default=9550, help="Isaac bridge port")
    parser.add_argument(
        "--status-file",
        default="logs/r1_isaac_ros/isaac_status.json",
        help="success telemetry file for the isaac-status grader (default: logs/...json)",
    )
    parser.add_argument("--no-status-file", action="store_true", help="do not write telemetry")
    args = parser.parse_args()

    rclpy.init(args=sys.argv)
    status_file = None if args.no_status_file else Path(args.status_file)
    bridge = IsaacSimBridge(host=args.isaac_host, port=args.isaac_port, status_file=status_file)
    try:
        rclpy.spin(bridge)
    except KeyboardInterrupt:
        pass
    finally:
        bridge.stop()
        bridge.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
