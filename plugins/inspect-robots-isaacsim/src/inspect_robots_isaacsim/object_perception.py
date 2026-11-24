"""Object-agnostic RGB-D perception for general grasping.

Why this exists
---------------
``rgbd_perception`` is deliberately cube-specialised: it segments by red-channel
dominance and reads yaw off a square top face (mod-90 symmetry). That precision
is what made the cube grasp work, but it locks the target to a red cube. This
module is the shape-agnostic counterpart for the general-grasp direction: it
segments the FOREGROUND by depth (anything standing above the support surface),
not by colour, and reports generic metrics - centroid, bounding-box size, height,
footprint orientation and a roundness diagnostic - for ANY object. On top of
that it extracts a generic PROTRUSION AFFORDANCE (:func:`handle_affordance`):
the largest cluster sticking out of the body, with its direction, bar centre, z
band and pinch thickness - how a mug HANDLE reveals itself from the camera alone.
The LLM (or a grasp-pose source) decides where to grasp from these facts;
nothing here assumes a cube, a cup, or a colour.

Perception enumerates, it does not choose
------------------------------------------
The foreground is segmented into its top-K connected blobs and EVERY plausibly
sized blob is reported (``object[0..K-1]:`` lines, each with its own
``handle[i]:`` sub-line): "which one is the target" is a semantic decision that
belongs to the LLM and its instruction, never to an area rule in the perception
code. Single-blob scenes keep the historic unlabelled ``object:`` line, so one
object in view reads exactly as before. :class:`SensingExtension` is the frozen
contract through which future plugins (grasp networks, VLA experts) append their
own descriptive lines to the same readout without touching this module.

Scope (honest)
--------------
* Depth foreground also catches the robot arm. A workspace ROI and/or an optional
  colour hint narrow it to the object; fully general arm rejection needs semantic
  segmentation, which is out of scope here.
* The protrusion affordance assumes one dominant body with a single largest
  protrusion (a handle, a spout). Blobby excesses barely past the body edge
  (cube corners) are rejected; multi-pronged or heavily occluded objects fall
  back to "no protrusion" and the centroid grasp.
* This generalises PERCEPTION, not grasp planning. It hands the LLM metric facts;
  choosing a force-closure grasp on an irregular object is still the LLM's (or a
  grasp network's) job.
* Height needs a tilted view that sees the object's sides; a straight top-down
  view only sees the top face and reports a near-zero span.

Conventions
-----------
* Reuses the pinhole :class:`CameraCalibration` and the general geometry helpers
  (largest connected component, minimum-area rectangle, yaw wrap) from
  ``rgbd_perception`` - those are shape-agnostic; only the cube-specific colour
  mask and square-top-face logic stay behind there.
* ``table_z`` is the support-surface height in the base frame; foreground is
  anything more than ``margin`` above it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

from inspect_robots_isaacsim.rgbd_perception import (
    CameraCalibration,
    _components,
    _largest_component,
    cube_mask,
    min_area_rect_angle,
    wrap_yaw,
)

#: Foreground must stand at least this far above the support surface (metres).
_DEFAULT_MARGIN = 0.005
#: Height of the top-face band used for the footprint orientation (metres).
_TOP_BAND = 0.008
#: 2-D bin size for the footprint fill-ratio (roundness) diagnostic (metres). Kept
#: at object scale (coarser than a depth pixel) so a filled face reads ~1 whether
#: the cloud is dense (real depth) or sparsely sampled.
_FILL_BIN = 0.005
#: A footprint filling less than this fraction of its bounding box reads as round
#: (a disk fills pi/4 ~ 0.785; a square ~ 1.0), so its yaw is not meaningful.
_ROUND_FILL = 0.85
#: Minimum foreground pixels to trust a fix.
_MIN_PIXELS = 40
#: Distance percentile of the body used as its radius fallback (RANSAC found no
#: dominant shell): the bulk of the distances then belongs to the body.
_BODY_PERCENTILE = 60
#: Trials and band half-width of the RANSAC body-circle fit (metres). The camera
#: sees a mug/cylinder body as a thin circular SHELL in top view, so the circle
#: that captures the most points within +/- band IS the body.
_RANSAC_TRIALS = 32
_SHELL_BAND = 0.004
#: A protrusion candidate must stand this far beyond the body radius (metres).
_PROTRUSION_MARGIN = 0.008
#: Percentile of the cluster's radial extent treated as the outer (pinched) bar.
_OUTER_PERCENTILE = 60
#: How many foreground blobs one frame reports at most (perception enumerates;
#: the LLM binds the instruction to one of them). 3 covers a target, a
#: distractor and one stray piece of the arm without flooding the readout.
_MAX_BLOBS = 3
#: A blob whose extent reaches this close to a search-window edge is CUT: the
#: window deleted part of its surface, so its centroid sits inside the window
#: rather than on the object. Flagged for the model, never silently corrected.
_ROI_EDGE_TOL = 0.006


class SensingExtension(Protocol):
    """A plugin-side producer of extra descriptive sensing lines.

    The sensing-line contract, frozen so ``servo_grasp``-style tool schemas and
    readout lines grow independently: every line must be
    ``name: field=value ... | provenance`` - metric units (m / rad / mm), robot
    base frame, purely DESCRIPTIVE (facts about the world, never imperatives:
    choosing stays the policy's job). Implement this, hand the object to the
    embodiment (``add_sensing_extension`` or a ``contribute_sensing`` hook), and
    the LLM reads the new channel with no decision-flow rewrite. ``context`` is
    the producing perception's data namespace (e.g. ``last_blobs``).
    """

    def contribute_sensing(
        self,
        depth: npt.NDArray[np.float64],
        rgb: npt.NDArray[np.uint8] | None,
        context: object,
    ) -> list[str]:
        """Return zero or more contract-conforming lines for this frame."""
        ...


@dataclass(frozen=True)
class ObjectEstimate:
    """Generic metric facts about one segmented object (base frame, metres)."""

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
    #: True when the blob runs into the search-window edge, so the centroid is
    #: biased toward the window interior and must not be aimed at directly.
    roi_edge: bool = False

    @property
    def roundish(self) -> bool:
        """True when the footprint is disk-like, so ``yaw`` is not meaningful."""
        return self.fill_ratio < _ROUND_FILL


@dataclass(frozen=True)
class HandleEstimate:
    """Generic protrusion affordance: the part sticking out of the body.

    Everything is camera-derived (base frame, metres): ``(x, y)`` is the outer
    bar centroid to aim at, ``dir_*`` the unit vector from the body centre to
    that bar, ``z_low/z_high`` the bar's vertical band, and ``pinch_m`` the thin
    horizontal span the pads squeeze across.
    """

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
        """Coarse axis label for the readout: ``+x``, ``-y``, ..."""
        if abs(self.dir_x) >= abs(self.dir_y):
            return "+x" if self.dir_x >= 0.0 else "-x"
        return "+y" if self.dir_y >= 0.0 else "-y"


@dataclass(frozen=True)
class BlobEstimate:
    """One foreground blob: its generic metrics plus a protrusion, if any.

    The unit of the enumerated scene - ``ObjectPerception.scene`` returns one
    per plausibly sized connected component, and the LLM decides which (if any)
    is the grasp target.
    """

    object: ObjectEstimate
    handle: HandleEstimate | None


def _fit_body_circle(xy: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.float64], float, int]:
    """RANSAC the body circle: ``(centre, radius, inlier_count)``.

    Circumscribe a circle over random point triples and count points within
    ``_SHELL_BAND`` of it; the most-supported circle is the body shell. A dense
    handle drags means and percentiles toward the protrusion - the shell fit
    resists both. The winner is re-fit least-squares over its inliers (in local
    coordinates, so the algebra stays well-conditioned far from the origin).
    Deterministic: a private fixed-seed RNG.
    """
    n = len(xy)
    rng = np.random.default_rng(0)
    c_mean = xy.mean(axis=0)
    best_center = c_mean
    best_r = float(np.percentile(np.linalg.norm(xy - c_mean, axis=1), _BODY_PERCENTILE))
    best_inliers = 0
    for _ in range(_RANSAC_TRIALS):
        i, j, k = (int(v) for v in rng.integers(0, n, size=3))
        if len({i, j, k}) < 3:  # a repeated point defines no circle
            continue
        ax, ay = xy[i]
        bx, by = xy[j]
        cx, cy = xy[k]
        d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
        if abs(d) < 1e-9:
            continue  # collinear triple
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
    """Locate the single largest protrusion of a foreground point cloud.

    Pure function of the ``(N, 3)`` cloud (base frame, metres), unit-testable
    without a camera. The body circle comes from :func:`_fit_body_circle` (a
    RANSAC shell fit, robust against the handle dragging the statistics toward
    it); candidates stand more than ``_PROTRUSION_MARGIN`` beyond that radius
    and are clustered on a coarse 8-connected raster, so stray noise cells
    lose the largest-component contest against the dense handle silhouette. The
    aim is the cluster's outer band; a blob barely past the body edge (a cube
    corner) is not a protrusion and yields ``None``.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) < 4 * _MIN_PIXELS:
        return None
    xy = pts[:, :2]
    center, r_body, shell_inliers = _fit_body_circle(xy)
    if shell_inliers < _MIN_PIXELS:
        return None  # no dominant body shell to measure a protrusion against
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
        return None  # corner-like excess, not a pinchable bar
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
        pinch_m=float(pinch),
        area_px=int(blob.sum()),
        n_points=len(outer),
    )


def object_metrics(
    points: npt.NDArray[np.float64],
    area_px: int,
    roi: tuple[float, float, float, float] | None = None,
) -> ObjectEstimate:
    """Reduce an ``(N, 3)`` object point cloud to generic metrics.

    Centroid is the mean of all points; size is the axis-aligned bounding box;
    height spans the 5th-95th percentile of z (robust to stray points). Yaw is the
    minimum-area-rectangle orientation of the TOP band's (x, y) footprint, and
    ``fill_ratio`` says how much of that footprint's bounding box is occupied
    (low => round => yaw unreliable). ``roi``, when given, only decides the
    ``roi_edge`` flag: the window clip is what makes a centroid lie, and the
    caller is told rather than the numbers quietly skewed. Pure function of the
    inputs: unit-testable without a camera.
    """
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
    """Fraction of the footprint's bounding-box grid that the points occupy."""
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
    """Segment the depth foreground and report generic object metrics.

    ``calibration`` belongs to the camera that produced the depth array (still in
    metres). ``table_z`` / ``margin`` define the support surface; ``roi`` is an
    optional ``(x_min, x_max, y_min, y_max)`` base-frame window that keeps the
    search on the object area and away from the arm - it is a plain attribute, so
    a model-facing ``set_roi`` tool can retune the search window per frame (the
    reachability bounds stay the caller's guardrail). ``z_max`` additionally
    throws away foreground ABOVE a height: on a table task that drops the wrist
    and arm column, which otherwise weld every object in their shadow into one
    oversized blob. ``max_blobs`` caps how many connected components one frame
    enumerates.
    """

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
        """Store the calibration and the foreground-selection parameters."""
        self.calibration = calibration
        self.table_z = table_z
        self.margin = margin
        self.roi = roi
        self.z_max = z_max
        self.max_blobs = max_blobs
        #: Every blob of the most recent fix, largest mask first (``[]`` on failure).
        self.last_blobs: list[BlobEstimate] = []
        #: Result of the most recent :meth:`estimate` call (``None`` on failure).
        self.last_estimate: ObjectEstimate | None = None
        #: Protrusion (handle) affordance of the same cloud (``None`` if absent).
        self.last_handle: HandleEstimate | None = None

    def _foreground(
        self,
        depth: npt.NDArray[np.float64],
        rgb: npt.NDArray[np.uint8] | None,
        color: str | None,
    ) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.float64]] | None:
        """The raw (ROI/colour-filtered) foreground mask and the back-projected cloud."""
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
        """The LARGEST blob's fix (or ``None``), via the full :meth:`scene` pass.

        Callers that want the whole enumerated scene use :meth:`scene` (or
        :meth:`lines`); this stays for the single-target servo/tool path and for
        test compatibility. ``rgb`` / ``color`` are an OPTIONAL hint: when given,
        the depth foreground is intersected with that colour's mask to reject the
        arm.
        """
        blobs = self.scene(depth, rgb, color)
        return blobs[0].object if blobs else None

    def scene(
        self,
        depth: npt.NDArray[np.float64],
        rgb: npt.NDArray[np.uint8] | None = None,
        color: str | None = None,
    ) -> list[BlobEstimate]:
        """Enumerate the foreground: one :class:`BlobEstimate` per visible object.

        Perception enumerates, it does not choose: each plausibly sized 8-
        connected blob (up to ``max_blobs``, largest first) gets its own metrics
        and protrusion scan. ``last_estimate`` / ``last_handle`` mirror blob 0 so
        single-blob consumers are unchanged.
        """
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
                break  # components arrive largest first: the rest only shrink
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
        """The observation text lines the policy reads (one channel per blob).

        One blob keeps the historic unlabelled ``object:`` / ``handle:`` lines;
        several are numbered ``object[i]:`` / ``handle[i]:`` so the policy can
        bind the instruction to a blob by image position + centroid.
        """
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
