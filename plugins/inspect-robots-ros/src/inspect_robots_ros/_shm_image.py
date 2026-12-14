"""Reader for the R1 camera shared-image transport (``AITUIMG2``).

``r1_hardware``'s ``camera_driver`` does not publish ``sensor_msgs/Image``;
it publishes ``ImageFrameMeta`` on ``/camera_frames`` and writes raw RGB
frames into ``/dev/shm/aitu_camera_<id>``.  This module mirrors that
C++ reader (``shared_image.hpp``): a 56-byte header followed by ``slots``
frame slots, each a 32-byte seqlock entry plus ``stride * height`` bytes.

The transport is local to the robot machine, so the embodiment reads the
shared memory directly instead of routing pixels through rosbridge.
"""

from __future__ import annotations

import mmap
import os
import struct
from dataclasses import dataclass

import numpy as np

_HEADER_SIZE = 56
_SLOT_SIZE = 32
_MAGIC = b"AITUIMG2"
_VERSION = 2
_ENCODING_RGB8 = 1
_READ_ATTEMPTS = 3
_PATH_PREFIX = "aitu_camera_"


@dataclass(frozen=True)
class CameraFrame:
    """One decoded RGB frame plus its capture timestamp in nanoseconds."""

    image: np.ndarray
    capture_time_ns: int


def shared_image_path(camera_id: str, directory: str = "/dev/shm") -> str:
    """Return the shared-memory path r1_hardware uses for ``camera_id``."""
    safe = "".join(char if (char.isalnum() or char in "_-") else "_" for char in camera_id)
    return os.path.join(directory, _PATH_PREFIX + safe)


class SharedImageReader:
    """Read the newest complete frame from one ``AITUIMG2`` buffer."""

    def __init__(self, camera_id: str, *, directory: str = "/dev/shm") -> None:
        if not camera_id:
            raise ValueError("camera_id must be a non-empty string")
        self.camera_id = camera_id
        self.path = shared_image_path(camera_id, directory)
        self.width = 0
        self.height = 0
        self._file: object | None = None
        self._mmap: mmap.mmap | None = None
        self._inode: int | None = None
        self._stride = 0
        self._slots = 0
        self._generation = 0
        self._frame_bytes = 0
        self._slot_bytes = 0

    def read_latest(self) -> CameraFrame | None:
        """Return the newest consistent frame, or None while the writer is mid-update."""
        mapping = self._mapping()
        best_sequence = -1
        best_offset = 0
        for index in range(self._slots):
            offset = _HEADER_SIZE + index * self._slot_bytes
            sequence, _, _, generation = struct.unpack_from("<QqqQ", mapping, offset)
            if generation == self._generation and sequence > best_sequence:
                best_sequence = sequence
                best_offset = offset
        if best_sequence < 0:
            return None
        before = struct.unpack_from("<QqqQ", mapping, best_offset)
        for _ in range(_READ_ATTEMPTS):
            frame = np.frombuffer(
                mapping,
                dtype=np.uint8,
                count=self._frame_bytes,
                offset=best_offset + _SLOT_SIZE,
            ).copy()
            after = struct.unpack_from("<QqqQ", mapping, best_offset)
            if after == before:
                break
            before = after
        else:
            return None
        sequence, capture_time_ns, _, generation = before
        if generation != self._generation or sequence != best_sequence:
            return None
        image = frame.reshape(self.height, self._stride)[:, : self.width * 3]
        return CameraFrame(
            image=image.reshape(self.height, self.width, 3), capture_time_ns=capture_time_ns
        )

    def close(self) -> None:
        """Release the mapping and file handle."""
        if self._mmap is not None:
            self._mmap.close()
            self._mmap = None
        if self._file is not None:
            self._file.close()  # type: ignore[attr-defined]
            self._file = None
        self._inode = None

    def _mapping(self) -> mmap.mmap:
        try:
            inode = os.stat(self.path).st_ino
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"shared image {self.path!r} for camera {self.camera_id!r} not found; "
                "is the r1 camera_driver running?"
            ) from exc
        if self._mmap is None or inode != self._inode:
            self.close()
            self._open()
        assert self._mmap is not None
        return self._mmap

    def _open(self) -> None:
        handle = open(self.path, "rb")  # noqa: SIM115 - kept open for the mapping lifetime
        try:
            stat = os.fstat(handle.fileno())
            mapping = mmap.mmap(handle.fileno(), 0, prot=mmap.PROT_READ)
        except Exception:
            handle.close()
            raise
        try:
            magic, version, encoding = struct.unpack_from("<8sII", mapping, 0)
            if magic != _MAGIC or version != _VERSION or encoding != _ENCODING_RGB8:
                raise ValueError(
                    f"unsupported shared image header in {self.path!r}: "
                    f"magic={magic!r} version={version} encoding={encoding}"
                )
            camera_id = mapping[16:32].split(b"\0")[0].decode(errors="replace")
            if camera_id and camera_id != self.camera_id:
                raise ValueError(
                    f"shared image {self.path!r} holds camera {camera_id!r}, "
                    f"expected {self.camera_id!r}"
                )
            width, height, stride, slots = struct.unpack_from("<IIII", mapping, 32)
            (generation,) = struct.unpack_from("<Q", mapping, 48)
            frame_bytes = stride * height
            slot_bytes = _SLOT_SIZE + frame_bytes
            if slots < 2 or not width or not height or stride < width * 3:
                raise ValueError(
                    f"invalid shared image layout in {self.path!r}: "
                    f"{width}x{height} stride={stride} slots={slots}"
                )
            expected = _HEADER_SIZE + slot_bytes * slots
            if stat.st_size != expected:
                raise ValueError(
                    f"shared image {self.path!r} has size {stat.st_size}, expected {expected}"
                )
        except Exception:
            mapping.close()
            handle.close()
            raise
        self._file = handle
        self._mmap = mapping
        self._inode = stat.st_ino
        self.width = width
        self.height = height
        self._stride = stride
        self._slots = slots
        self._generation = generation
        self._frame_bytes = frame_bytes
        self._slot_bytes = slot_bytes
