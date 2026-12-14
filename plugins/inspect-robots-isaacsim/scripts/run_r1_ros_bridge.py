"""Run the r1 Isaac scene as a ROS-facing simulation backend.

This process owns the physics and the calibrated cameras; the ROS 2 stack
(``scripts/r1/isaac_sim_bridge.py``) makes it look like the r1 controller:

* Arm joint targets and the gripper closure arrive as JSON lines over TCP and
  are played by the same position control the scripted reference uses.
* Joint telemetry and the privileged success verdict (``on_card``, ``grasped``,
  jaws open) go back the same way.
* Camera frames are written as ``AITUIMG2`` shared-memory buffers - the
  transport ``r1_hardware``'s ``camera_driver`` uses - so RosEmbodiment's
  ``--shm-cameras`` reader consumes them unchanged.

Run headless from the Isaac python::

    /media/li/1/isaac6_env/bin/python \
      plugins/inspect-robots-isaacsim/scripts/run_r1_ros_bridge.py --headless
"""

from __future__ import annotations

import argparse
import contextlib
import json
import mmap
import os
import socket
import struct
import threading
import time
from typing import Any

import numpy as np

from inspect_robots_isaacsim.robots import r1
from inspect_robots_isaacsim.robots.r1_env import (
    DT,
    R1Env,
    block_on_card,
    grasp_held,
    grasp_is_tight,
)

#: AITUIMG2 shared-image layout (mirror of ``_shm_image.py`` / shared_image.hpp).
_HEADER_SIZE = 56
_SLOT_SIZE = 32
_MAGIC = b"AITUIMG2"
_VERSION = 2
_ENCODING_RGB8 = 1
_PATH_PREFIX = "aitu_camera_"

#: Highest right-arm joint speed the bridge will chase, rad/s. The ROS-side
#: move_to caps are millimetres per 10 Hz step; this is pure smoothing.
MAX_JOINT_RATE = 2.5

#: Physics substeps per telemetry line (120 Hz / 4 = 30 Hz).
_STATE_EVERY = 4
#: Physics substeps per camera update (120 Hz / 8 = 15 Hz).
_CAMERA_EVERY = 8
#: Physics substeps per safety read (120 Hz / 16 = 7.5 Hz).
_SAFETY_EVERY = 16


def _safe_camera_id(camera_id: str) -> str:
    return "".join(c if (c.isalnum() or c in "_-") else "_" for c in camera_id)


class SharedImageWriter:
    """Publish RGB frames through the ``AITUIMG2`` transport.

    The reader accepts a slot only when its entry carries the header's
    generation, so the writer invalidates the entry (generation 0) while the
    pixels are being copied and re-stamps it after. A reader can therefore
    never copy a half-written frame.
    """

    def __init__(
        self,
        camera_id: str,
        width: int,
        height: int,
        *,
        directory: str = "/dev/shm",
        slots: int = 3,
    ) -> None:
        self.path = os.path.join(directory, _PATH_PREFIX + _safe_camera_id(camera_id))
        self.width = int(width)
        self.height = int(height)
        self.slots = max(2, int(slots))
        self._stride = self.width * 3
        self._frame_bytes = self._stride * self.height
        self._slot_bytes = _SLOT_SIZE + self._frame_bytes
        self._generation = int(time.time_ns() & 0xFFFFFFFF) | 1
        size = _HEADER_SIZE + self._slot_bytes * self.slots
        self._file = open(self.path, "w+b")  # noqa: SIM115 - kept for the mapping lifetime
        self._file.truncate(size)
        self._map = mmap.mmap(self._file.fileno(), size)
        header = struct.pack("<8sII", _MAGIC, _VERSION, _ENCODING_RGB8)
        header += camera_id.encode()[:16].ljust(16, b"\0")
        header += struct.pack("<IIII", self.width, self.height, self._stride, self.slots)
        header += struct.pack("<Q", self._generation)
        self._map[0:_HEADER_SIZE] = header
        self._seq = 0
        self._slot = 0

    def write(self, frame: np.ndarray) -> None:
        """Copy one RGB frame into the next slot and commit it."""
        pixels = np.ascontiguousarray(frame, dtype=np.uint8).reshape(-1)
        if pixels.size != self._frame_bytes:
            raise ValueError(
                f"frame has {pixels.size} bytes, expected {self._frame_bytes} "
                f"({self.width}x{self.height} RGB)"
            )
        seq = self._seq + 1
        capture_ns = time.time_ns()
        offset = _HEADER_SIZE + self._slot * self._slot_bytes
        self._map[offset : offset + _SLOT_SIZE] = struct.pack("<QqqQ", seq, capture_ns, 0, 0)
        self._map[offset + _SLOT_SIZE : offset + self._slot_bytes] = pixels.tobytes()
        self._map[offset : offset + _SLOT_SIZE] = struct.pack(
            "<QqqQ", seq, capture_ns, time.time_ns(), self._generation
        )
        self._seq = seq
        self._slot = (self._slot + 1) % self.slots

    def close(self) -> None:
        """Unmap and remove the shared buffer."""
        self._map.close()
        self._file.close()
        with contextlib.suppress(FileNotFoundError):
            os.unlink(self.path)


class _ControlState:
    """Latest commands from the ROS side, guarded against the TCP thread."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.arm_target: np.ndarray | None = None
        self.closure_target = 0.0
        self.stop = False


class BridgeServer:
    """JSON-line TCP server: commands in, telemetry out."""

    def __init__(self, state: _ControlState, joint_names: list[str], host: str, port: int) -> None:
        self._state = state
        self._hello = json.dumps({"type": "hello", "jnames": joint_names}) + "\n"
        self._clients: set[socket.socket] = set()
        self._lock = threading.Lock()
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._socket.bind((host, port))
        self._socket.listen(4)
        self._socket.settimeout(0.2)
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self.port = self._socket.getsockname()[1]

    def start(self) -> None:
        """Begin accepting clients on the background thread."""
        self._thread.start()

    def _accept_loop(self) -> None:
        while not self._state.stop:
            try:
                conn, _ = self._socket.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with self._lock:
                self._clients.add(conn)
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn: socket.socket) -> None:
        conn.settimeout(0.5)
        try:
            conn.sendall(self._hello.encode())
            buffer = b""
            while not self._state.stop:
                try:
                    chunk = conn.recv(4096)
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
        finally:
            with self._lock:
                self._clients.discard(conn)
            with contextlib.suppress(OSError):
                conn.close()

    def _handle(self, line: bytes) -> None:
        try:
            message = json.loads(line)
        except ValueError:
            return
        if not isinstance(message, dict):
            return
        kind = message.get("type")
        if kind == "joints":
            positions = message.get("positions")
            if isinstance(positions, list) and len(positions) == len(r1.RIGHT_ARM_JOINTS):
                try:
                    target = np.asarray(positions, dtype=np.float64)
                except (TypeError, ValueError):
                    return
                if np.all(np.isfinite(target)):
                    with self._state.lock:
                        self._state.arm_target = target
        elif kind == "gripper":
            try:
                closure = float(message.get("closure", 0.0))
            except (TypeError, ValueError):
                return
            with self._state.lock:
                self._state.closure_target = float(np.clip(closure, 0.0, 1.0))

    def broadcast(self, payload: dict[str, Any]) -> None:
        """Send one JSON line to every connected client, dropping dead ones."""
        line = (json.dumps(payload) + "\n").encode()
        with self._lock:
            clients = list(self._clients)
        for conn in clients:
            try:
                conn.sendall(line)
            except OSError:
                with self._lock:
                    self._clients.discard(conn)
                with contextlib.suppress(OSError):
                    conn.close()

    def close(self) -> None:
        """Stop accepting and close every client connection."""
        self._state.stop = True
        with contextlib.suppress(OSError):
            self._socket.close()
        with self._lock:
            for conn in self._clients:
                with contextlib.suppress(OSError):
                    conn.close()
            self._clients.clear()


def _parse_cameras(spec: str) -> dict[str, str]:
    """``env_camera=shm_id`` pairs, e.g. ``right_rgb=isaac_right``."""
    mapping: dict[str, str] = {}
    for item in spec.split(","):
        name, _, camera_id = item.strip().partition("=")
        if name and camera_id:
            mapping[name] = camera_id
    return mapping


def _build_app(headless: bool, device: str) -> Any:
    """Launch the Isaac Sim app (a hard process singleton)."""
    from isaaclab.app import AppLauncher

    if headless:
        return AppLauncher(headless=True, device=device, enable_cameras=True).app
    return AppLauncher(
        headless=False, device=device, enable_cameras=True, visualizer="kit"
    ).app


def main() -> None:
    """Serve commands and telemetry until interrupted."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="run without a GUI window")
    parser.add_argument("--device", default="cuda:0", help="Isaac device (default: cuda:0)")
    parser.add_argument("--host", default="127.0.0.1", help="TCP bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=9550, help="TCP port (default: 9550)")
    parser.add_argument("--shm-dir", default="/dev/shm", help="AITUIMG2 directory")
    parser.add_argument(
        "--cameras",
        default="right_rgb=isaac_right,breast_rgb=isaac_breast",
        help="env camera=shared-memory id pairs (default: the two R1 views)",
    )
    args = parser.parse_args()

    cameras = _parse_cameras(args.cameras)
    if not cameras:
        parser.error("--cameras must name at least one env_camera=shm_id pair")

    import torch

    _build_app(args.headless, args.device)

    env = R1Env(
        device=args.device,
        cam_names=tuple(cameras),
        render_cameras=True,
        depth_streams={},
        add_overhead=False,
        terminate_on_success=False,
    )
    env.reset()

    writers = {
        name: SharedImageWriter(
            camera_id, r1.CAMERA_WIDTH, r1.CAMERA_HEIGHT, directory=args.shm_dir
        )
        for name, camera_id in cameras.items()
    }

    state = _ControlState()
    server = BridgeServer(state, list(env.robot.data.joint_names), args.host, args.port)
    server.start()

    device = args.device
    arm = np.asarray(_to_numpy(env.driver.arm_cmd), dtype=np.float64)
    max_step = MAX_JOINT_RATE * DT
    substep = 0
    started = time.monotonic()
    next_t = started
    print(
        f"[r1_ros_bridge] listening on {args.host}:{server.port}; "
        f"cameras {cameras} -> {args.shm_dir}",
        flush=True,
    )
    try:
        while not state.stop:
            with state.lock:
                target = (
                    state.arm_target.copy() if state.arm_target is not None else arm
                )
                closure_target = state.closure_target
            arm = arm + np.clip(target - arm, -max_step, max_step)
            env._closure_target = closure_target
            env._advance_closure()
            env.driver.write(
                torch.tensor(arm, device=device, dtype=torch.float32), env._closure
            )
            substep += 1

            if substep % _STATE_EVERY == 0:
                server.broadcast(_telemetry(env, substep % _SAFETY_EVERY == 0))
            if substep % _CAMERA_EVERY == 0:
                _stream_cameras(env, writers)
            if substep % 120 == 0:
                info = _telemetry(env, safety=True)
                print(
                    f"[r1_ros_bridge] t={time.monotonic() - started:.0f}s "
                    f"closure={info['closure']:.2f} on_card={info['on_card']} "
                    f"grasped={info['grasped']} block={np.round(info['block'], 3)}",
                    flush=True,
                )

            next_t += DT
            delay = next_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.monotonic()
    except KeyboardInterrupt:
        print("\n[r1_ros_bridge] interrupted", flush=True)
    finally:
        state.stop = True
        server.close()
        for writer in writers.values():
            writer.close()
        env.close()


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


def _telemetry(env: R1Env, safety: bool) -> dict[str, Any]:
    """One JSON-ready state line, including the privileged success verdict."""
    block = env.block_position()
    on_card = block_on_card(block, workspace=env.ws, edge=env.edge)
    if env._closure >= 0.5:
        if env._grasp_reference_z is None:
            env._grasp_reference_z = float(block[2])
        names = list(env.robot.data.joint_names)
        left = float(env.robot.data.joint_pos[0, names.index(r1.LEFT_FINGER)])
        right = float(env.robot.data.joint_pos[0, names.index(r1.RIGHT_FINGER)])
        env._grasp_tight = grasp_is_tight(left, right, env.edge)
        env._block_in_pads = env.block_in_pads()
    if (
        env._grasp_tight
        and env._block_in_pads
        and grasp_held(env._grasp_reference_z, float(block[2]), env._closure)
    ):
        env._grasped = True
    payload: dict[str, Any] = {
        "type": "state",
        "wall_time": time.time(),
        "j": [round(float(v), 5) for v in _to_numpy(env.robot.data.joint_pos[0])],
        "closure": round(float(env._closure), 4),
        "success": bool(on_card and env._grasped and env._closure <= 0.5),
        "on_card": bool(on_card),
        "grasped": bool(env._grasped),
        "tight": bool(env._grasp_tight),
        "in_pads": bool(env._block_in_pads),
        "block": [round(float(v), 5) for v in block],
        "eef": [round(float(v), 5) for v in _to_numpy(env.driver.ee_pose()[0])],
        "eef_quat": [round(float(v), 5) for v in _to_numpy(env.driver.ee_pose()[1])],
    }
    if safety:
        report = env.safety_report()
        payload["pad_floor"] = round(float(report.get("pad_floor", 0.0)), 5)
        payload["joint_margin"] = round(float(report.get("joint_margin", 0.0)), 5)
    return payload


def _stream_cameras(env: R1Env, writers: dict[str, SharedImageWriter]) -> None:
    """Render each streamed view once and copy it into its shared buffer."""
    env._sync_cameras()
    env.sim.step(render=False)
    env.robot.update(DT)
    env.block.update(DT)
    for name, writer in writers.items():
        camera = env.cameras[name]
        camera.update(1.0 / 30.0, force_recompute=True)
        rgb = camera.data.output["rgb"][0, ..., :3].detach().cpu().numpy()
        writer.write(rgb.astype(np.uint8))


if __name__ == "__main__":
    main()
