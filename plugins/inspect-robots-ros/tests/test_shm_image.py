"""Tests for the R1 AITUIMG2 shared-image reader."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from inspect_robots_ros._shm_image import SharedImageReader, shared_image_path

_GENERATION = 0xDEADBEEF


def _write_shm_image(
    directory: Path,
    camera_id: str,
    width: int,
    height: int,
    *,
    sequence: int = 1,
    capture_time_ns: int = 1_000,
    slots: int = 3,
    magic: bytes = b"AITUIMG2",
    header_camera_id: str | None = None,
) -> np.ndarray:
    """Create a writer-shaped buffer and return the frame that was stored."""
    stride = width * 3
    frame = np.empty((height, width, 3), dtype=np.uint8)
    frame[..., 0] = sequence % 256
    frame[..., 1] = np.arange(height, dtype=np.uint8)[:, None]
    frame[..., 2] = np.arange(width, dtype=np.uint8)[None, :]
    path = Path(shared_image_path(camera_id, str(directory)))
    with path.open("wb") as handle:
        handle.write(
            struct.pack(
                "<8sII16sIIIIQ",
                magic,
                2,
                1,
                (header_camera_id or camera_id).encode(),
                width,
                height,
                stride,
                slots,
                _GENERATION,
            )
        )
        for _slot in range(slots):
            handle.write(struct.pack("<QqqQ", 0, 0, 0, _GENERATION))
            handle.write(b"\0" * (stride * height))
        assert handle.tell() == 56 + slots * (32 + stride * height)
    # Write the newest frame into slot (sequence % slots) the way the writer does.
    with path.open("r+b") as handle:
        slot_offset = 56 + (sequence % slots) * (32 + stride * height)
        handle.seek(slot_offset)
        handle.write(struct.pack("<QqqQ", sequence, capture_time_ns, 0, _GENERATION))
        handle.write(frame.tobytes())
    return frame


def test_reader_returns_the_newest_complete_frame(tmp_path: Path) -> None:
    first = _write_shm_image(tmp_path, "right", 4, 2, sequence=1, capture_time_ns=10)
    newest = _write_shm_image(tmp_path, "right", 4, 2, sequence=2, capture_time_ns=20)
    reader = SharedImageReader("right", directory=str(tmp_path))
    try:
        frame = reader.read_latest()
    finally:
        reader.close()
    assert frame is not None
    assert frame.capture_time_ns == 20
    assert (reader.width, reader.height) == (4, 2)
    np.testing.assert_array_equal(frame.image, newest)
    assert not np.array_equal(first, newest)


def test_reader_reports_missing_buffer_with_path(tmp_path: Path) -> None:
    reader = SharedImageReader("right", directory=str(tmp_path))
    with pytest.raises(RuntimeError, match=r"aitu_camera_right.*camera_driver"):
        reader.read_latest()


def test_reader_rejects_foreign_magic(tmp_path: Path) -> None:
    _write_shm_image(tmp_path, "right", 4, 2, magic=b"BADMAGIC")
    reader = SharedImageReader("right", directory=str(tmp_path))
    with pytest.raises(ValueError, match="unsupported shared image header"):
        reader.read_latest()


def test_reader_rejects_camera_id_mismatch(tmp_path: Path) -> None:
    _write_shm_image(tmp_path, "right", 4, 2, header_camera_id="left")
    reader = SharedImageReader("right", directory=str(tmp_path))
    with pytest.raises(ValueError, match=r"holds camera 'left'.*expected 'right'"):
        reader.read_latest()


def test_shared_image_path_sanitizes_ids() -> None:
    assert shared_image_path("plc/cam") == "/dev/shm/aitu_camera_plc_cam"
    assert shared_image_path("out-1") == "/dev/shm/aitu_camera_out-1"
