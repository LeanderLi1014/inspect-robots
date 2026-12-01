"""Object-agnostic metric RGB-D perception and protrusion affordances.

Foreground blobs are enumerated, never selected. A policy binds its instruction
to an ``object[i]`` line; all measurements are derived from RGB-D in base frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

from inspect_robots_grasping.rgbd_perception import (
    CameraCalibration,
    _components,
    _largest_component,
    cube_mask,
    min_area_rect_angle,
    wrap_yaw,
)

_DEFAULT_MARGIN = 0.005
_TOP_BAND = 0.008
_FILL_BIN = 0.005
_ROUND_FILL = 0.85
_MIN_PIXELS = 40
_BODY_PERCENTILE = 60
_RANSAC_TRIALS = 32
_SHELL_BAND = 0.004
_PROTRUSION_MARGIN = 0.008
_OUTER_PERCENTILE = 60
_MAX_BLOBS = 3
_ROI_EDGE_TOL = 0.006


class SensingExtension(Protocol):
    """A producer of additional descriptive sensing lines."""

    def contribute_sensing(
        self,
        depth: npt.NDArray[np.float64],
        rgb: npt.NDArray[np.uint8] | None,
        context: object,
    ) -> list[str]:
        """Return contract-conforming metric lines for the current frame."""
        ...


@dataclass(frozen=True)
class ObjectEstimate:
    """Generic metric facts about one segmented object."""

    x: float
    y: float
    z: float
    size_x: float
    size_y: float
    size_z: float
    top_z: float
    bottom_z: float
    height_m: float
    yaw: float
    fill_ratio: float
    area_px: int
    n_points: int
    roi_edge: bool = False

    @property
    def roundish(self) -> bool:
        """Whether the disk-like footprint makes yaw meaningless."""
        return self.fill_ratio < _ROUND_FILL


@dataclass(frozen=True)
class HandleEstimate:
    """The dominant protrusion of an object point cloud."""

    x: float
    y: float
    dir_x: float
    dir_y: float
    z_low: float
    z_high: float
    pinch_m: float
    area_px: int
    n_points: int

    @property
    def direction_label(self) -> str:
        """Return the coarse base-frame direction label."""
        if abs(self.dir_x) >= abs(self.dir_y):
            return "+x" if self.dir_x >= 0.0 else "-x"
        return "+y" if self.dir_y >= 0.0 else "-y"


@dataclass(frozen=True)
class BlobEstimate:
    """One enumerated object and its optional protrusion."""

    object: ObjectEstimate
    handle: HandleEstimate | None


def _fit_body_circle(xy: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.float64], float, int]:
    """Fit the dominant circular body shell with deterministic RANSAC."""
    n = len(xy)
    rng = np.random.default_rng(0)
    c_mean = xy.mean(axis=0)
    best_center = c_mean
    best_r = float(np.percentile(np.linalg.norm(xy - c_mean, axis=1), _BODY_PERCENTILE))
    best_inliers = 0
    for _ in range(_RANSAC_TRIALS):
        i, j, k = (int(v) for v in rng.integers(0, n, size=3))
        if len({i, j, k}) < 3:
            continue
        ax, ay = xy[i]
        bx, by = xy[j]
        cx, cy = xy[k]
        d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
        if abs(d) < 1e-9:
            continue
        a2 = ax * ax + ay * ay
        b2 = bx * bx + by * by
        c2 = cx * cx + cy * cy
        ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
        uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
        r = math.hypot(ax - ux, ay - uy)
        band = np.abs(np.linalg.norm(xy - np.array([ux, uy]), axis=1) - r) <= _SHELL_BAND
        count = int(band.sum())
        if count > best_inliers:
            best_inliers = count
            inl = xy[band]
            shift = inl.mean(axis=0)
            lx, ly = inl[:, 0] - shift[0], inl[:, 1] - shift[1]
            A = np.column_stack([lx, ly, np.ones(len(lx))])
            sol = np.linalg.lstsq(A, lx * lx + ly * ly, rcond=None)[0]
            best_center = np.array([sol[0] + shift[0], sol[1] + shift[1]])
            best_r = float(math.sqrt(max(sol[2] + sol[0] * sol[0] + sol[1] * sol[1], 1e-12)))
    return best_center, best_r, best_inliers


def handle_affordance(points: npt.NDArray[np.float64]) -> HandleEstimate | None:
    """Locate the largest protrusion beyond the fitted body shell."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) < 4 * _MIN_PIXELS:
        return None
    xy = pts[:, :2]
    center, r_body, shell_inliers = _fit_body_circle(xy)
    if shell_inliers < _MIN_PIXELS:
        return None
    r = np.linalg.norm(xy - center, axis=1)
    candidate = np.flatnonzero(r > r_body + _PROTRUSION_MARGIN)
    if candidate.size < _MIN_PIXELS:
        return None
    pxy = xy[candidate]
    lo = pxy.min(axis=0)
    span = pxy.max(axis=0) - lo
    nx = max(int(span[0] / _FILL_BIN) + 1, 1)
    ny = max(int(span[1] / _FILL_BIN) + 1, 1)
    ix = np.clip(((pxy[:, 0] - lo[0]) / _FILL_BIN).astype(int), 0, nx - 1)
    iy = np.clip(((pxy[:, 1] - lo[1]) / _FILL_BIN).astype(int), 0, ny - 1)
    grid = np.zeros((nx, ny), dtype=np.bool_)
    grid[ix, iy] = True
    blob = _largest_component(grid)
    handle = pts[candidate[blob[ix, iy]]]
    if len(handle) < _MIN_PIXELS:
        return None
    direction = handle[:, :2].mean(axis=0) - center
    norm = float(np.linalg.norm(direction))
    if norm - r_body < 2.0 * _PROTRUSION_MARGIN:
        return None
    direction /= norm
    u = handle[:, :2] @ direction
    v = handle[:, :2] @ np.array([-direction[1], direction[0]])
    pinch = min(float(u.max() - u.min()), float(v.max() - v.min()))
    outer = handle[u >= float(np.percentile(u, _OUTER_PERCENTILE))]
    bar_xy = outer[:, :2].mean(axis=0)
    zs = outer[:, 2]
    return HandleEstimate(
        x=float(bar_xy[0]),
        y=float(bar_xy[1]),
        dir_x=float(direction[0]),
        dir_y=float(direction[1]),
        z_low=float(np.percentile(zs, 5)),
        z_high=float(np.percentile(zs, 95)),
        pinch_m=pinch,
        area_px=int(blob.sum()),
        n_points=len(outer),
    )


def object_metrics(
    points: npt.NDArray[np.float64],
    area_px: int,
    roi: tuple[float, float, float, float] | None = None,
) -> ObjectEstimate:
    """Reduce an object cloud to centroid, dimensions, yaw, and roundness."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    centroid = pts.mean(axis=0)
    top_z = float(np.percentile(pts[:, 2], 95))
    bottom_z = float(np.percentile(pts[:, 2], 5))
    top = pts[pts[:, 2] > top_z - _TOP_BAND]
    if len(top) < 4:
        top = pts
    yaw = wrap_yaw(min_area_rect_angle(top[:, :2]))
    fill = _footprint_fill(top[:, :2])
    cut = False
    if roi is not None:
        x_min, x_max, y_min, y_max = roi
        cut = bool(
            lo[0] <= x_min + _ROI_EDGE_TOL
            or hi[0] >= x_max - _ROI_EDGE_TOL
            or lo[1] <= y_min + _ROI_EDGE_TOL
            or hi[1] >= y_max - _ROI_EDGE_TOL
        )
    return ObjectEstimate(
        x=float(centroid[0]),
        y=float(centroid[1]),
        z=float(centroid[2]),
        size_x=float(hi[0] - lo[0]),
        size_y=float(hi[1] - lo[1]),
        size_z=float(hi[2] - lo[2]),
        top_z=top_z,
        bottom_z=bottom_z,
        height_m=top_z - bottom_z,
        yaw=yaw,
        fill_ratio=fill,
        area_px=int(area_px),
        n_points=len(pts),
        roi_edge=cut,
    )


def _footprint_fill(xy: npt.NDArray[np.float64]) -> float:
    """Measure occupied cells in the footprint's bounding-box raster."""
    if len(xy) < 4:
        return 1.0
    lo = xy.min(axis=0)
    span = xy.max(axis=0) - lo
    nx = max(int(span[0] / _FILL_BIN) + 1, 1)
    ny = max(int(span[1] / _FILL_BIN) + 1, 1)
    ix = np.clip(((xy[:, 0] - lo[0]) / _FILL_BIN).astype(int), 0, nx - 1)
    iy = np.clip(((xy[:, 1] - lo[1]) / _FILL_BIN).astype(int), 0, ny - 1)
    occupied = len(np.unique(ix * ny + iy))
    return float(occupied / (nx * ny))


class ObjectPerception:
    """Enumerate depth-foreground objects and their metric affordances."""

    def __init__(
        self,
        calibration: CameraCalibration,
        *,
        table_z: float = 0.0,
        margin: float = _DEFAULT_MARGIN,
        roi: tuple[float, float, float, float] | None = None,
        max_blobs: int = _MAX_BLOBS,
        z_max: float | None = None,
    ) -> None:
        """Store calibration and foreground-selection parameters."""
        self.calibration = calibration
        self.table_z = table_z
        self.margin = margin
        self.roi = roi
        self.z_max = z_max
        self.max_blobs = max_blobs
        self.last_blobs: list[BlobEstimate] = []
        self.last_estimate: ObjectEstimate | None = None
        self.last_handle: HandleEstimate | None = None

    def _foreground(
        self,
        depth: npt.NDArray[np.float64],
        rgb: npt.NDArray[np.uint8] | None,
        color: str | None,
    ) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.float64]] | None:
        """Return the filtered foreground mask and back-projected cloud."""
        depth_arr = np.asarray(depth, dtype=np.float64)
        if depth_arr.ndim == 3 and depth_arr.shape[-1] == 1:
            depth_arr = depth_arr[..., 0]
        if depth_arr.ndim != 2:
            return None
        finite = np.isfinite(depth_arr) & (depth_arr > 0.0)
        points = self.calibration.back_project_crop(np.where(finite, depth_arr, 0.0), 0, 0)
        z = points[..., 2]
        fg = finite & (z > self.table_z + self.margin)
        if self.z_max is not None:
            fg &= z < self.z_max
        if self.roi is not None:
            x_min, x_max, y_min, y_max = self.roi
            fg &= (points[..., 0] >= x_min) & (points[..., 0] <= x_max)
            fg &= (points[..., 1] >= y_min) & (points[..., 1] <= y_max)
        if rgb is not None and color is not None:
            fg &= cube_mask(rgb, color)
        return fg, points

    def estimate(
        self,
        depth: npt.NDArray[np.float64],
        rgb: npt.NDArray[np.uint8] | None = None,
        color: str | None = None,
    ) -> ObjectEstimate | None:
        """Return the largest blob, preserving the single-target API."""
        blobs = self.scene(depth, rgb, color)
        return blobs[0].object if blobs else None

    def scene(
        self,
        depth: npt.NDArray[np.float64],
        rgb: npt.NDArray[np.uint8] | None = None,
        color: str | None = None,
    ) -> list[BlobEstimate]:
        """Enumerate plausible foreground blobs, largest first."""
        found = self._foreground(depth, rgb, color)
        if found is None:
            self.last_blobs, self.last_estimate, self.last_handle = [], None, None
            return []
        fg, points = found
        blobs: list[BlobEstimate] = []
        for comp in _components(fg):
            if len(blobs) >= self.max_blobs:
                break
            area = int(comp.sum())
            if area < _MIN_PIXELS:
                break
            cloud = points[comp]
            fix = object_metrics(cloud, area, roi=self.roi)
            blobs.append(BlobEstimate(object=fix, handle=handle_affordance(cloud)))
        self.last_blobs = blobs
        self.last_estimate = blobs[0].object if blobs else None
        self.last_handle = blobs[0].handle if blobs else None
        return blobs

    def lines(
        self,
        depth: npt.NDArray[np.float64],
        rgb: npt.NDArray[np.uint8] | None = None,
        color: str | None = None,
    ) -> list[str]:
        """Render one descriptive object/handle channel per enumerated blob."""
        try:
            blobs = self.scene(depth, rgb, color)
        except Exception:
            blobs = []
        if not blobs:
            return [
                "object: NOT DETECTED in the RGB-D foreground (no blob above the "
                "support surface); fall back to your image estimate and re-check"
            ]
        labelled = len(blobs) > 1
        lines: list[str] = []
        for index, blob in enumerate(blobs):
            estimate = blob.object
            tag = f"[{index}]" if labelled else ""
            yaw_note = " (round footprint: yaw not meaningful)" if estimate.roundish else ""
            lines.append(
                f"object{tag}: centroid x={estimate.x:.3f} y={estimate.y:.3f} "
                f"z={estimate.z:.3f} "
                f"| size {estimate.size_x:.3f} x {estimate.size_y:.3f} "
                f"x {estimate.size_z:.3f} m "
                f"| height {estimate.height_m:.3f} m | yaw={estimate.yaw:+.3f} rad{yaw_note} "
                f"| fill {estimate.fill_ratio:.2f} | mask {estimate.area_px} px (RGB-D derived)"
            )
            if estimate.roi_edge:
                lines.append(
                    f"cut{tag}: this blob reaches the search-window edge, so its "
                    "centroid is pulled toward the window's interior and its size is "
                    "under-read; widen the window past the whole object before you "
                    "aim at these numbers"
                )
            handle = blob.handle
            if handle is not None:
                lines.append(
                    f"handle{tag}: dir {handle.direction_label}, "
                    f"bar ({handle.x:.3f}, {handle.y:.3f}), "
                    f"z {handle.z_low:.3f}-{handle.z_high:.3f} m, "
                    f"pinch {1000.0 * handle.pinch_m:.1f} mm "
                    f"| aim offset = bar - object{tag} centroid (RGB-D derived)"
                )
            else:
                lines.append(f"handle{tag}: no protrusion detected (grasp the main body centroid)")
        return lines
