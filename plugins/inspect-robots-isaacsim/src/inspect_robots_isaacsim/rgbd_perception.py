"""RGB-D perception for the vision-LLM grasp runs.

Why this exists
---------------
The 2026-11-13 runs burned the whole 600-step budget on empty grasps: the policy
had a single monocular 512x512 RGB frame from a camera one metre away, and its
only metric scale was "the red cube spans ~75-80 px". Estimating x/y/yaw from
that guess put the jaws a couple of centimetres off, and one missed close costs
hundreds of steps.

This module turns the camera's own RGB + depth images into metric facts. Every
input is something a real RGB-D camera publishes - an image, a depth map, the
pinhole intrinsics and the camera-to-base extrinsics - so the policy stays
vision-driven. **Nothing here reads the simulator's object state.** The privileged
cube pose is used only by the offline calibration check, never by this module.

Conventions
-----------
* Depth is ``distance_to_image_plane``: metres along the camera's +z (ROS
  convention: x right, y down, z forward), NOT radial distance to the optical
  centre. Back-projection therefore uses ``Z = d`` directly.
* ``CameraCalibration.rotation`` maps camera-ROS axes into the robot base frame.
  It is read from the sensor's own ``quat_w_ros``, so no hand-rolled convention
  conversion can silently flip an axis.
* Yaw is reported about world +z in radians, wrapped into ``[-pi/4, pi/4]``
  because a square is mod-90 symmetric (same convention as the grasp governor).
* The fix is taken from the cube's TOP FACE, not from its silhouette: the
  silhouette's median depth lands on the near surface, half a cube in front of
  the centre, which biased x by >1 cm. Surface normals from the depth map pick
  out the up-facing top face; its 3D centroid is the cube's vertical axis, and
  its footprint (a true square in the horizontal plane) gives the yaw without
  any perspective skew.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

# Target-cube segmentation thresholds. The stock stack scene holds one red,
# one blue and one green cube, so dominance of the target's own channel alone
# separates it; the margins reject shadowed table pixels and the arm's
# grey/white links.
_MIN_CHANNEL = 50.0
_MARGIN = 25.0
#: Segmentation colour -> the RGB channel that must dominate.
_COLOR_CHANNEL = {"red": 0, "green": 1, "blue": 2}
# A cube spans ~75-80 px at 512x512 from the table camera (~6000 px). Reject a
# mask that is a stray speck or has swallowed a large part of the frame.
_MIN_AREA_FRAC = 2e-4
_MAX_AREA_FRAC = 0.25
# Minimum-area-rectangle search: a square is mod-90 symmetric, so sweep one
# quadrant. 1 deg resolution is well inside the governor's 0.05 rad tolerance.
_YAW_SEARCH_DEG = 1.0
# Top-face selection. The table and the cube's mirror image on it are also
# up-facing, so the top face is the largest up-facing blob, further gated to a
# narrow height band around its own 95th-percentile height.
_TOP_NORMAL_MIN = 0.7
_SIDE_NORMAL_MAX = 0.3
_TOP_HEIGHT_TOL = 0.008
_MIN_TOP_PIXELS = 40
_CROP_PAD = 3


def quat_xyzw_to_matrix(quat: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Unit quaternion ``(x, y, z, w)`` -> 3x3 rotation matrix."""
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
    """Pinhole intrinsics plus the rigid camera-ROS -> base transform."""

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
        """Build calibration from the sensor pose and the pinhole config.

        ``fx = focal_length * width / horizontal_aperture``; the vertical
        aperture follows the aspect ratio, so square pixels give ``fy = fx``.
        """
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

    def back_project(self, u: float, v: float, depth: float) -> npt.NDArray[np.float64]:
        """Pixel + image-plane depth -> base-frame ``(x, y, z)`` in metres."""
        ray = np.array([(u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0], dtype=np.float64)
        return self.rotation @ (ray * float(depth)) + self.translation

    def back_project_crop(
        self, depth: npt.NDArray[np.float64], v0: int, u0: int
    ) -> npt.NDArray[np.float64]:
        """Back-project a whole ``(h, w)`` depth crop into base-frame points.

        ``v0`` / ``u0`` are the crop's origin in the full frame, so the pixel
        grid keeps the camera's principal point. Vectorised: one matmul for the
        whole crop instead of a per-pixel Python loop.
        """
        height, width = depth.shape
        vv, uu = np.mgrid[v0 : v0 + height, u0 : u0 + width]
        ray = np.stack(
            [(uu - self.cx) / self.fx, (vv - self.cy) / self.fy, np.ones_like(uu)], axis=-1
        )
        return (ray * depth[..., np.newaxis]) @ self.rotation.T + self.translation


def cube_mask(rgb: npt.NDArray[np.uint8], color: str = "red") -> npt.NDArray[np.bool_]:
    """Boolean mask of the ``color`` cube in an ``(H, W, 3)`` uint8 frame.

    Dominance of the target's own channel with an absolute floor: the cube
    must be bright enough to not be a shadow, and clearly stronger in that
    channel than in both others. Vectorised so it can run on every control
    step without a per-pixel Python loop. The threshold alone also catches
    the cube's mirror image on the glossy table, so the result is opened and
    reduced to its largest connected blob.
    """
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
    """Back-compatible alias: the red cube's mask (see :func:`cube_mask`)."""
    return cube_mask(rgb, "red")


def _open_mask(mask: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
    """3x3 morphological opening: erode then dilate, dropping isolated speckle."""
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
    """Split ``mask`` into its 8-connected blobs, largest pixel count first.

    Run-length union-find: each row's mask runs become nodes and runs in
    adjacent rows are unioned when they overlap. That is O(rows) work instead
    of a per-pixel flood fill, so it stays cheap enough for every control step.
    Callers keep the top few components (multi-object scenes) or just the first
    (the historic single-target behaviour).
    """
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
            if s1 - 1 < e2 and s2 - 1 < e1:  # 8-connectivity overlap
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
    """Keep only the largest 8-connected blob of ``mask``."""
    components = _components(mask)
    return components[0] if components else mask


def _mask_points(mask: npt.NDArray[np.bool_]) -> npt.NDArray[np.float64]:
    """Mask pixel coordinates as ``(N, 2)`` in ``(u, v)`` order."""
    vs, us = np.nonzero(mask)
    return np.column_stack((us.astype(np.float64), vs.astype(np.float64)))


def _surface_normals(
    points: npt.NDArray[np.float64], camera_pos: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Unit surface normals of a back-projected crop, flipped toward the camera.

    Central differences of the 3D point grid give two tangent vectors; their
    cross product is the normal. Depth discontinuities (cube edges) produce
    garbage normals there, which is exactly what the face-selection thresholds
    are meant to reject.
    """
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
    """Image-plane orientation (rad) of a square blob's edges.

    A square's area covariance is isotropic, so PCA cannot recover its yaw.
    Instead sweep candidate rotations over one quadrant and keep the angle that
    minimises the axis-aligned bounding-box area - that aligns the box with the
    cube's edges. Returns radians in ``[-pi/4, pi/4]``.
    """
    if len(points) < 4:
        return 0.0
    centred = points - points.mean(axis=0)
    best_angle = 0.0
    best_area = math.inf
    steps = round(90.0 / _YAW_SEARCH_DEG)
    for i in range(steps):
        theta = math.radians(i * _YAW_SEARCH_DEG) - math.pi / 4.0
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        # Rotate by -theta so the candidate edge direction lands on the u axis.
        ru = centred[:, 0] * cos_t + centred[:, 1] * sin_t
        rv = -centred[:, 0] * sin_t + centred[:, 1] * cos_t
        area = float((ru.max() - ru.min()) * (rv.max() - rv.min()))
        if area < best_area:
            best_area = area
            best_angle = theta
    return best_angle


def wrap_yaw(yaw: float) -> float:
    """Wrap a yaw into ``[-pi/4, pi/4]`` using the square's 90 deg symmetry."""
    wrapped = math.fmod(yaw, math.pi / 2.0)
    if wrapped > math.pi / 4.0:
        wrapped -= math.pi / 2.0
    elif wrapped < -math.pi / 4.0:
        wrapped += math.pi / 2.0
    return wrapped


@dataclass(frozen=True)
class CubeEstimate:
    """One RGB-D derived fix on the target cube.

    ``x`` / ``y`` are the cube's vertical axis, ``z`` its mid-height and ``yaw``
    the face orientation about world +z. ``source`` says which fix was used:
    ``top_face`` (accurate) or ``silhouette`` (occluded top face, ~1 cm bias).
    """

    x: float
    y: float
    z: float
    yaw: float
    range_m: float
    area_px: int
    source: str = "top_face"
    #: top-face to bottom-rim span in metres; 0 when the fix could not see both.
    height_m: float = 0.0


class RgbdPerception:
    """Turn an RGB frame plus its metric depth into a metric cube estimate.

    ``calibration`` belongs to the camera that produced both arrays. The depth
    array must still be in metres (the embodiment keeps the raw values before
    normalising them for display). ``color`` is the target cube's colour; it
    selects the segmentation channel and names the cube in the readout lines.
    """

    def __init__(self, calibration: CameraCalibration, color: str = "red") -> None:
        if color not in _COLOR_CHANNEL:
            raise ValueError(
                f"unsupported cube colour {color!r}; pick from {sorted(_COLOR_CHANNEL)}"
            )
        self.calibration = calibration
        self.color = color
        #: Result of the most recent :meth:`estimate` call (``None`` on failure).
        #: The grasp governor reads the measured cube height from it.
        self.last_estimate: CubeEstimate | None = None

    def estimate(
        self, rgb: npt.NDArray[np.uint8], depth: npt.NDArray[np.float64]
    ) -> CubeEstimate | None:
        """The cube fix, or ``None`` when segmentation or depth is unusable."""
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
        """Fix from the up-facing top face: its centroid is the cube's axis.

        Working on a padded crop of the mask keeps the per-step cost to a few
        thousand pixels instead of the whole frame.
        """
        vs, us = np.nonzero(mask)
        v0 = max(int(vs.min()) - _CROP_PAD, 0)
        u0 = max(int(us.min()) - _CROP_PAD, 0)
        v1 = min(int(vs.max()) + _CROP_PAD + 1, mask.shape[0])
        u1 = min(int(us.max()) + _CROP_PAD + 1, mask.shape[1])
        crop_mask = mask[v0:v1, u0:u1]
        crop_depth = depth[v0:v1, u0:u1]
        finite = np.isfinite(crop_depth)
        # Rays that hit nothing carry inf; zero them before the matmul so the
        # back-projection never multiplies inf into a NaN (they are excluded by
        # `finite` anyway).
        points = self.calibration.back_project_crop(np.where(finite, crop_depth, 0.0), v0, u0)
        normal = _surface_normals(points, self.calibration.translation)
        height = points[..., 2]

        up = crop_mask & (normal[..., 2] > _TOP_NORMAL_MIN) & finite
        top = _largest_component(up)
        if int(top.sum()) < _MIN_TOP_PIXELS:
            return None
        top_z = float(np.percentile(height[top], 95))
        # The glossy table mirrors the cube in red; that reflection is up-facing
        # too but sits at table height, so gate on the top face's own height.
        top &= height > top_z - _TOP_HEIGHT_TOL
        if int(top.sum()) < _MIN_TOP_PIXELS:
            return None
        face = points[top]

        # The vertical faces span top rim to bottom rim; their lowest points sit
        # on whatever the cube rests on (table, or the gripper's lift height).
        side = crop_mask & (normal[..., 2] < _SIDE_NORMAL_MAX) & finite
        bottom_z = float(np.percentile(height[side], 2)) if side.any() else float(face[:, 2].min())
        samples = crop_depth[top]
        return CubeEstimate(
            x=float(face[:, 0].mean()),
            y=float(face[:, 1].mean()),
            z=(top_z + bottom_z) / 2.0,
            # The top face is a horizontal square, so its (x, y) footprint is
            # the cube's true outline: no perspective skew to undo.
            yaw=wrap_yaw(min_area_rect_angle(face[:, :2])),
            range_m=float(np.median(samples[np.isfinite(samples)])),
            area_px=area,
            source="top_face",
            height_m=top_z - bottom_z,
        )

    def _silhouette_fix(
        self, mask: npt.NDArray[np.bool_], depth: npt.NDArray[np.float64], area: int
    ) -> CubeEstimate | None:
        """Fallback when the top face is occluded: silhouette centroid + depth.

        Less accurate (the median depth lands on the near surface, ~1 cm in
        front of the centre), so it is only used when the top face is gone -
        typically once the hand closes over the cube.
        """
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
        """The observation text lines the policy reads (``motion_report`` channel)."""
        try:
            estimate = self.estimate(rgb, depth)
        except Exception:
            # A malformed frame must never kill a run; fall back to the image.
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
