"""Record the r1 shm cameras (AITUIMG2) to H.264 mp4 during an eval run.

The Isaac-ROS stack writes camera frames into /dev/shm only for policy
consumers; this recorder mmaps the same buffers, samples the newest frame at
a fixed rate and pipes raw RGB into one ffmpeg per camera, so a full LLM
trial leaves shareable videos behind.

Runs until SIGINT/SIGTERM (r1_isaac_ros.sh stops it in cleanup); ffmpeg then
finalizes the mp4 moov atom, so the files stay playable.
"""

from __future__ import annotations

import argparse
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "plugins/inspect-robots-ros/src"))

from inspect_robots_ros._shm_image import SharedImageReader  # noqa: E402


def parse_cameras(spec: str) -> list[tuple[str, str]]:
    cameras: list[tuple[str, str]] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) != 3:
            raise SystemExit(f"bad camera spec {item!r}; expected name:id:WxH")
        cameras.append((parts[0], parts[1]))
    if not cameras:
        raise SystemExit("no cameras in --cameras")
    return cameras


class FfmpegSink:
    def __init__(self, path: Path, width: int, height: int, fps: float, ffmpeg: str, crf: int) -> None:
        self.path = path
        self.frames = 0
        self._proc = subprocess.Popen(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{width}x{height}", "-r", f"{fps:g}", "-i", "-",
                "-an", "-c:v", "libx264", "-preset", "veryfast",
                "-crf", str(crf), "-pix_fmt", "yuv420p", str(path),
            ],
            stdin=subprocess.PIPE,
        )

    def write(self, image_bytes: bytes) -> None:
        assert self._proc.stdin is not None
        self._proc.stdin.write(image_bytes)
        self.frames += 1

    def close(self) -> None:
        if self._proc.stdin is not None:
            try:
                self._proc.stdin.close()
            except BrokenPipeError:
                pass
        try:
            self._proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cameras", required=True, help="name:id:WxH,... (same spec as --shm-cameras)")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--crf", type=int, default=23)
    parser.add_argument("--ffmpeg", default="/usr/bin/ffmpeg")
    parser.add_argument("--duration", type=float, default=None, help="seconds; default run until terminated")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    readers: dict[str, SharedImageReader] = {}
    sinks: dict[str, FfmpegSink] = {}
    sizes: dict[str, tuple[int, int]] = {}

    class _Stop:
        flag = False

    def _on_signal(_signum: int, _frame: object) -> None:
        _Stop.flag = True

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    try:
        for name, camera_id in parse_cameras(args.cameras):
            readers[name] = SharedImageReader(camera_id)
        deadline = time.monotonic() + 15.0
        while True:
            missing = []
            for name, reader in readers.items():
                if name in sinks:
                    continue
                try:
                    frame = reader.read_latest()
                except RuntimeError as exc:
                    print(f"ERROR {name}: {exc}", flush=True)
                    return 2
                if frame is None:
                    missing.append(name)
                    continue
                height, width = frame.image.shape[:2]
                sizes[name] = (width, height)
                sinks[name] = FfmpegSink(
                    out_dir / f"{name}.mp4", width, height, args.fps, args.ffmpeg, args.crf
                )
                print(f"recording {name}: {width}x{height} -> {sinks[name].path}", flush=True)
            if len(sinks) == len(readers) or time.monotonic() > deadline:
                break
            time.sleep(0.2)
        if not sinks:
            print("ERROR: no frames appeared in any shared camera", flush=True)
            return 2

        period = 1.0 / args.fps
        started = time.monotonic()
        next_tick = started
        while not _Stop.flag:
            if args.duration is not None and time.monotonic() - started >= args.duration:
                break
            for name, reader in readers.items():
                sink = sinks.get(name)
                if sink is None:
                    continue
                try:
                    frame = reader.read_latest()
                except RuntimeError:
                    continue
                if frame is not None:
                    try:
                        sink.write(frame.image.tobytes())
                    except BrokenPipeError:
                        print(f"WARN {name}: ffmpeg pipe closed; stopping this camera", flush=True)
                        sinks.pop(name)
                        sink.close()
            next_tick += period
            delay = next_tick - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.monotonic()
            if not sinks:
                print("ERROR: all encoder pipes closed", flush=True)
                return 1
    finally:
        for name, sink in sinks.items():
            sink.close()
            print(f"saved {sink.path} ({sink.frames} frames)", flush=True)
        for reader in readers.values():
            reader.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
