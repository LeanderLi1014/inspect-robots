"""Metric RGB-D geometry and colour-segmented cube perception.

Depth is image-plane distance in metres along camera +z. Calibration maps
camera-ROS axes into the robot base frame. No simulator object state is read.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

_MIN_CHANNEL = 50.0
_MARGIN = 25.0
_COLOR_CHANNEL = {"red": 0, "green": 1, "blue": 2}
_MIN_AREA_FRAC = 2e-4
_MAX_AREA_FRAC = 0.25
_YAW_SEARCH_DEG = 1.0
_TOP_NORMAL_MIN = 0.7
_SIDE_NORMAL_MAX = 0.3
_TOP_HEIGHT_TOL = 0.008
_MIN_TOP_PIXELS = 40
_CROP_PAD = 3


def quat_xyzw_to_matrix(quat: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Normalize a quaternion and return its 3x3 rotation matrix."""
    x, y, z, w = (float(v) for v in np.asarray(quat, dtype=np.float64).reshape(4))
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm <= 0.0:
        raise ValueError("quaternion must be non-zero")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class CameraCalibration:
    """Pinhole intrinsics plus the rigid camera-ROS to base transform."""

    fx: float
    fy: float
    cx: float
    cy: float
    rotation: npt.NDArray[np.float64]
    translation: npt.NDArray[np.float64]

    @classmethod
    def from_pose(
        cls,
        pos: npt.NDArray[np.float64],
        quat_xyzw: npt.NDArray[np.float64],
        *,
        focal_length: float,
        horizontal_aperture: float,
        width: int,
        height: int,
    ) -> CameraCalibration:
        """Build square-pixel pinhole calibration from a sensor pose."""
        if horizontal_aperture <= 0.0 or focal_length <= 0.0:
            raise ValueError("focal_length and horizontal_aperture must be > 0")
        fx = float(focal_length) * float(width) / float(horizontal_aperture)
        return cls(
            fx=fx,
            fy=fx,
            cx=float(width) / 2.0,
            cy=float(height) / 2.0,
            rotation=quat_xyzw_to_matrix(quat_xyzw),
            translation=np.asarray(pos, dtype=np.float64).reshape(3),
        )

    @classmethod
    def from_camera_info(
        cls,
        intrinsics: npt.NDArray[np.float64],
        rotation: npt.NDArray[np.float64],
        translation: npt.NDArray[np.float64],
    ) -> CameraCalibration:
        """Build calibration from ROS CameraInfo K and camera-to-base extrinsics."""
        k = np.asarray(intrinsics, dtype=np.float64).reshape(9)
        return cls(
            fx=float(k[0]),
            fy=float(k[4]),
            cx=float(k[2]),
            cy=float(k[5]),
            rotation=np.asarray(rotation, dtype=np.float64).reshape(3, 3),
            translation=np.asarray(translation, dtype=np.float64).reshape(3),
        )

    def back_project(self, u: float, v: float, depth: float) -> npt.NDArray[np.float64]:
        """Map one pixel and image-plane depth to base-frame metres."""
        ray = np.array([(u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0], dtype=np.float64)
        return self.rotation @ (ray * float(depth)) + self.translation

    def back_project_crop(
        self, depth: npt.NDArray[np.float64], v0: int, u0: int
    ) -> npt.NDArray[np.float64]:
        """Back-project a depth crop while retaining full-frame pixel coordinates."""
        height, width = depth.shape
        vv, uu = np.mgrid[v0 : v0 + height, u0 : u0 + width]
        ray = np.stack(
            [(uu - self.cx) / self.fx, (vv - self.cy) / self.fy, np.ones_like(uu)], axis=-1
        )
        return (ray * depth[..., np.newaxis]) @ self.rotation.T + self.translation


def cube_mask(rgb: npt.NDArray[np.uint8], color: str = "red") -> npt.NDArray[np.bool_]:
    """Segment the largest bright, colour-dominant blob in an RGB frame."""
    if color not in _COLOR_CHANNEL:
        raise ValueError(f"unsupported cube colour {color!r}; pick from {sorted(_COLOR_CHANNEL)}")
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[-1] < 3:
        raise ValueError(f"expected an (H, W, 3) RGB frame, got {arr.shape}")
    channels = [arr[..., i].astype(np.float64) for i in range(3)]
    dominant = channels[_COLOR_CHANNEL[color]]
    mask = dominant > _MIN_CHANNEL
    for other in (c for i, c in enumerate(channels) if i != _COLOR_CHANNEL[color]):
        mask &= (dominant - other) > _MARGIN
    return _largest_component(_open_mask(mask))


def red_cube_mask(rgb: npt.NDArray[np.uint8]) -> npt.NDArray[np.bool_]:
    """Return the red cube mask."""
    return cube_mask(rgb, "red")


def _open_mask(mask: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
    """Apply a 3x3 morphological opening without a SciPy dependency."""
    height, width = mask.shape
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    eroded = np.ones_like(mask)
    for dy in range(3):
        for dx in range(3):
            eroded &= padded[dy : dy + height, dx : dx + width]
    padded = np.pad(eroded, 1, mode="constant", constant_values=False)
    dilated = np.zeros_like(mask)
    for dy in range(3):
        for dx in range(3):
            dilated |= padded[dy : dy + height, dx : dx + width]
    return dilated


def _components(mask: npt.NDArray[np.bool_]) -> list[npt.NDArray[np.bool_]]:
    """Split a mask into 8-connected run-length components, largest first."""
    height, width = mask.shape
    runs: list[tuple[int, int, int]] = []
    row_runs: list[list[int]] = [[] for _ in range(height)]
    for y in range(height):
        row = mask[y]
        if not row.any():
            continue
        edges = np.diff(row.astype(np.int8))
        starts = (np.flatnonzero(edges == 1) + 1).tolist()
        ends = (np.flatnonzero(edges == -1) + 1).tolist()
        if row[0]:
            starts.insert(0, 0)
        if row[-1]:
            ends.append(width)
        for start, end in zip(starts, ends, strict=True):
            row_runs[y].append(len(runs))
            runs.append((y, start, end))
    if not runs:
        return [mask] if mask.any() else []
    parent = list(range(len(runs)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for y in range(1, height):
        prev, cur = row_runs[y - 1], row_runs[y]
        i = j = 0
        while i < len(prev) and j < len(cur):
            _, s1, e1 = runs[prev[i]]
            _, s2, e2 = runs[cur[j]]
            if s1 - 1 < e2 and s2 - 1 < e1:
                root_a, root_b = find(prev[i]), find(cur[j])
                if root_a != root_b:
                    parent[root_b] = root_a
            if e1 < e2:
                i += 1
            else:
                j += 1
    sizes: dict[int, int] = {}
    for index, (_, start, end) in enumerate(runs):
        root = find(index)
        sizes[root] = sizes.get(root, 0) + (end - start)
    members: dict[int, list[int]] = {}
    for index in range(len(runs)):
        members.setdefault(find(index), []).append(index)
    out: list[npt.NDArray[np.bool_]] = []
    for root in sorted(sizes, key=lambda r: -sizes[r]):
        comp = np.zeros_like(mask)
        for index in members[root]:
            y, start, end = runs[index]
            comp[y, start:end] = True
        out.append(comp)
    return out


def _largest_component(mask: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
    """Keep only the largest 8-connected blob."""
    components = _components(mask)
    return components[0] if components else mask


def _mask_points(mask: npt.NDArray[np.bool_]) -> npt.NDArray[np.float64]:
    """Return mask pixel coordinates in ``(u, v)`` order."""
    vs, us = np.nonzero(mask)
    return np.column_stack((us.astype(np.float64), vs.astype(np.float64)))


def _surface_normals(
    points: npt.NDArray[np.float64], camera_pos: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Estimate unit normals from a back-projected grid, facing the camera."""
    du = np.gradient(points, axis=1)
    dv = np.gradient(points, axis=0)
    normal = np.cross(dv, du)
    length = np.linalg.norm(normal, axis=-1, keepdims=True)
    length[length == 0.0] = 1.0
    normal = normal / length
    facing = (normal * (camera_pos - points)).sum(axis=-1, keepdims=True)
    flipped: npt.NDArray[np.float64] = np.where(facing < 0.0, -normal, normal)
    return flipped


def min_area_rect_angle(points: npt.NDArray[np.float64]) -> float:
    """Find a square footprint's image-plane orientation over one quadrant."""
    if len(points) < 4:
        return 0.0
    centred = points - points.mean(axis=0)
    best_angle = 0.0
    best_area = math.inf
    steps = round(90.0 / _YAW_SEARCH_DEG)
    for i in range(steps):
        theta = math.radians(i * _YAW_SEARCH_DEG) - math.pi / 4.0
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        ru = centred[:, 0] * cos_t + centred[:, 1] * sin_t
        rv = -centred[:, 0] * sin_t + centred[:, 1] * cos_t
        area = float((ru.max() - ru.min()) * (rv.max() - rv.min()))
        if area < best_area:
            best_area = area
            best_angle = theta
    return best_angle


def wrap_yaw(yaw: float) -> float:
    """Wrap yaw into ``[-pi/4, pi/4]`` using square symmetry."""
    wrapped = math.fmod(yaw, math.pi / 2.0)
    if wrapped > math.pi / 4.0:
        wrapped -= math.pi / 2.0
    elif wrapped < -math.pi / 4.0:
        wrapped += math.pi / 2.0
    return wrapped


@dataclass(frozen=True)
class CubeEstimate:
    """One RGB-D derived cube fix in base-frame metres/radians."""

    x: float
    y: float
    z: float
    yaw: float
    range_m: float
    area_px: int
    source: str = "top_face"
    height_m: float = 0.0


class RgbdPerception:
    """Turn an RGB frame and aligned metric depth into a cube estimate."""

    def __init__(self, calibration: CameraCalibration, color: str = "red") -> None:
        """Store calibration, target colour, and the latest estimate."""
        if color not in _COLOR_CHANNEL:
            raise ValueError(
                f"unsupported cube colour {color!r}; pick from {sorted(_COLOR_CHANNEL)}"
            )
        self.calibration = calibration
        self.color = color
        self.last_estimate: CubeEstimate | None = None

    def estimate(
        self, rgb: npt.NDArray[np.uint8], depth: npt.NDArray[np.float64]
    ) -> CubeEstimate | None:
        """Return a metric cube fix, or ``None`` for unusable input."""
        mask = cube_mask(rgb, self.color)
        area = int(mask.sum())
        total = int(mask.size)
        if total == 0 or not (_MIN_AREA_FRAC * total <= area <= _MAX_AREA_FRAC * total):
            self.last_estimate = None
            return None
        depth_arr = np.asarray(depth, dtype=np.float64)
        if depth_arr.ndim == 3 and depth_arr.shape[-1] == 1:
            depth_arr = depth_arr[..., 0]
        if depth_arr.shape != mask.shape:
            self.last_estimate = None
            return None
        fix = self._top_face_fix(mask, depth_arr, area) or self._silhouette_fix(
            mask, depth_arr, area
        )
        self.last_estimate = fix
        return fix

    def _top_face_fix(
        self, mask: npt.NDArray[np.bool_], depth: npt.NDArray[np.float64], area: int
    ) -> CubeEstimate | None:
        """Use the up-facing top face for an unbiased centroid and yaw."""
        vs, us = np.nonzero(mask)
        v0 = max(int(vs.min()) - _CROP_PAD, 0)
        u0 = max(int(us.min()) - _CROP_PAD, 0)
        v1 = min(int(vs.max()) + _CROP_PAD + 1, mask.shape[0])
        u1 = min(int(us.max()) + _CROP_PAD + 1, mask.shape[1])
        crop_mask = mask[v0:v1, u0:u1]
        crop_depth = depth[v0:v1, u0:u1]
        finite = np.isfinite(crop_depth)
        points = self.calibration.back_project_crop(np.where(finite, crop_depth, 0.0), v0, u0)
        normal = _surface_normals(points, self.calibration.translation)
        height = points[..., 2]
        up = crop_mask & (normal[..., 2] > _TOP_NORMAL_MIN) & finite
        top = _largest_component(up)
        if int(top.sum()) < _MIN_TOP_PIXELS:
            return None
        top_z = float(np.percentile(height[top], 95))
        top &= height > top_z - _TOP_HEIGHT_TOL
        if int(top.sum()) < _MIN_TOP_PIXELS:
            return None
        face = points[top]
        side = crop_mask & (normal[..., 2] < _SIDE_NORMAL_MAX) & finite
        bottom_z = float(np.percentile(height[side], 2)) if side.any() else float(face[:, 2].min())
        samples = crop_depth[top]
        return CubeEstimate(
            x=float(face[:, 0].mean()),
            y=float(face[:, 1].mean()),
            z=(top_z + bottom_z) / 2.0,
            yaw=wrap_yaw(min_area_rect_angle(face[:, :2])),
            range_m=float(np.median(samples[np.isfinite(samples)])),
            area_px=area,
            source="top_face",
            height_m=top_z - bottom_z,
        )

    def _silhouette_fix(
        self, mask: npt.NDArray[np.bool_], depth: npt.NDArray[np.float64], area: int
    ) -> CubeEstimate | None:
        """Fall back to silhouette centroid and median depth when occluded."""
        samples = depth[mask]
        finite = samples[np.isfinite(samples) & (samples > 0.0)]
        if finite.size < max(8, area // 20):
            return None
        cube_depth = float(np.median(finite))
        points = _mask_points(mask)
        centroid = points.mean(axis=0)
        u, v = float(centroid[0]), float(centroid[1])
        position = self.calibration.back_project(u, v, cube_depth)
        angle = min_area_rect_angle(points)
        step = 10.0
        p1 = self.calibration.back_project(
            u + step * math.cos(angle), v + step * math.sin(angle), cube_depth
        )
        direction = p1 - position
        return CubeEstimate(
            x=float(position[0]),
            y=float(position[1]),
            z=float(position[2]),
            yaw=wrap_yaw(math.atan2(float(direction[1]), float(direction[0]))),
            range_m=cube_depth,
            area_px=area,
            source="silhouette",
        )

    def lines(self, rgb: npt.NDArray[np.uint8], depth: npt.NDArray[np.float64]) -> list[str]:
        """Return policy-readable metric perception lines."""
        try:
            estimate = self.estimate(rgb, depth)
        except Exception:
            estimate = None
        if estimate is None:
            return [
                f"depth: {self.color} cube NOT DETECTED in the RGB-D view (colour mask or "
                "depth unusable); fall back to your image estimate and re-check at hover"
            ]
        return [
            f"depth: {self.color} cube x={estimate.x:.3f} y={estimate.y:.3f} z={estimate.z:.3f} "
            f"yaw={estimate.yaw:+.3f} rad (RGB-D derived, base frame), "
            f"camera range {estimate.range_m:.3f} m, mask {estimate.area_px} px"
            + ("" if estimate.source == "top_face" else " [silhouette fallback: ~1 cm bias]")
        ]
