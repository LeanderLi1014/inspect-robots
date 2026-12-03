"""Tests for the RGB-D perception layer and the depth display normalisation.

These run on any machine — Isaac Sim is NOT required. They cover the pieces that
decide whether the metric readout the policy trusts is actually correct: the
depth-to-grayscale window, red-cube segmentation, the back-projection maths, and
that the grasp governor merges (rather than overwrites) the depth report.
"""

from __future__ import annotations

import ast
import importlib.util
import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from inspect_robots.types import Observation
from inspect_robots_isaacsim.embodiment import _EEF_MAX_STEP, _metric_depth, _to_depth_image
from inspect_robots_isaacsim.rgbd_perception import (
    CameraCalibration,
    CubeEstimate,
    RgbdPerception,
    _components,
    _largest_component,
    _open_mask,
    cube_mask,
    min_area_rect_angle,
    quat_xyzw_to_matrix,
    red_cube_mask,
    wrap_yaw,
)

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load_grasp_fsm() -> Any:
    """Load scripts/grasp_fsm.py, which is not part of the installed package."""
    spec = importlib.util.spec_from_file_location("grasp_fsm", _SCRIPTS / "grasp_fsm.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["grasp_fsm"] = module
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- #
# Depth display normalisation
# --------------------------------------------------------------------------- #
def test_metric_depth_keeps_metres_and_drops_env_axis() -> None:
    raw = np.array([[[0.5, 1.25], [2.0, 0.1]]], dtype=np.float32)  # (1, H, W)
    out = _metric_depth(raw)
    assert out.shape == (2, 2)
    assert out.dtype == np.float64
    assert np.allclose(out, [[0.5, 1.25], [2.0, 0.1]])


def test_metric_depth_squeezes_trailing_channel() -> None:
    raw = np.ones((1, 4, 4, 1), dtype=np.float32) * 0.75
    out = _metric_depth(raw)
    assert out.shape == (4, 4)
    assert np.allclose(out, 0.75)


def test_depth_image_near_is_bright_far_is_dark() -> None:
    raw = np.array([[0.1, 1.05, 2.0], [2.0, 0.1, 1.05]], dtype=np.float32)
    out = _to_depth_image(raw, 0.1, 2.0)
    assert out.dtype == np.uint8
    assert out.shape == (2, 3, 1)
    assert out[0, 0, 0] == 255  # near -> bright
    assert out[0, 2, 0] == 0  # far -> dark
    assert 120 <= out[0, 1, 0] <= 135  # midpoint -> ~half scale


def test_depth_image_maps_non_finite_to_far() -> None:
    raw = np.array([[np.inf, np.nan, -np.inf, 0.1], [0.1, 0.1, 0.1, 0.1]], dtype=np.float32)
    out = _to_depth_image(raw, 0.1, 2.0)
    # Rays that hit nothing must not become bright "very near" pixels.
    assert out[0, 0, 0] == 0
    assert out[0, 1, 0] == 0
    assert out[0, 2, 0] == 0
    assert out[0, 3, 0] == 255


def test_depth_image_clips_outside_window() -> None:
    raw = np.array([[-5.0, 0.05, 9.0], [0.1, 2.0, 1.0]], dtype=np.float32)
    out = _to_depth_image(raw, 0.1, 2.0)
    assert out[0, 0, 0] == 255  # below near clamps to near
    assert out[0, 1, 0] == 255
    assert out[0, 2, 0] == 0  # above far clamps to far


def test_depth_image_handles_chw_and_empty() -> None:
    # 8x6, not a square: a 4x4 frame is ambiguous between CHW and HWC.
    chw = np.ones((1, 1, 8, 6), dtype=np.float32) * 0.1
    assert _to_depth_image(chw, 0.1, 2.0).shape == (8, 6, 1)
    hwc = np.ones((1, 8, 6, 1), dtype=np.float32) * 2.0
    assert _to_depth_image(hwc, 0.1, 2.0).shape == (8, 6, 1)
    assert not _to_depth_image(hwc, 0.1, 2.0).any()  # far -> dark
    empty = np.zeros((0,), dtype=np.float32)
    assert _to_depth_image(empty, 0.1, 2.0).size == 0


# --------------------------------------------------------------------------- #
# Segmentation
# --------------------------------------------------------------------------- #
def _three_cube_frame() -> np.ndarray:
    """A 128x128 frame with a red, a blue and a green block on a grey table."""
    frame = np.full((128, 128, 3), 90, dtype=np.uint8)
    frame[20:50, 20:50] = (200, 40, 40)  # red
    frame[20:50, 70:100] = (40, 40, 200)  # blue
    frame[70:100, 20:50] = (40, 180, 40)  # green
    return frame


def test_red_cube_mask_selects_only_the_red_block() -> None:
    mask = red_cube_mask(_three_cube_frame())
    assert mask.shape == (128, 128)
    assert mask.dtype == np.bool_
    assert mask[20:50, 20:50].all()
    assert not mask[20:50, 70:100].any()  # blue rejected
    assert not mask[70:100, 20:50].any()  # green rejected
    assert int(mask.sum()) == 30 * 30


def test_red_cube_mask_rejects_dark_and_ambiguous_pixels() -> None:
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    frame[2:6, 2:6] = (40, 5, 5)  # below the absolute floor: a shadow, not the cube
    frame[8:12, 8:12] = (120, 110, 110)  # barely red: the grey arm / table
    assert not red_cube_mask(frame).any()


def test_red_cube_mask_rejects_non_rgb_input() -> None:
    with np.testing.assert_raises(ValueError):
        red_cube_mask(np.zeros((8, 8), dtype=np.uint8))


def test_red_cube_mask_drops_isolated_speckle() -> None:
    frame = _three_cube_frame()
    # Sensor speckle and the odd reddish table pixel: each on its own, far from
    # the cube. They must not drag the centroid off the target.
    for v, u in ((5, 100), (60, 10), (120, 120), (10, 10)):
        frame[v, u] = (220, 30, 30)
    mask = red_cube_mask(frame)
    assert int(mask.sum()) == 30 * 30
    assert mask[20:50, 20:50].all()


def test_red_cube_mask_keeps_only_the_largest_red_blob() -> None:
    frame = np.full((128, 128, 3), 90, dtype=np.uint8)
    frame[10:50, 10:50] = (200, 40, 40)  # 40x40: the cube
    frame[80:95, 80:95] = (200, 40, 40)  # 15x15: its mirror image on the table
    mask = red_cube_mask(frame)
    assert mask[10:50, 10:50].all()
    assert not mask[80:95, 80:95].any()
    assert int(mask.sum()) == 40 * 40


def test_cube_mask_selects_the_blue_block() -> None:
    mask = cube_mask(_three_cube_frame(), "blue")
    assert mask[20:50, 70:100].all()
    assert not mask[20:50, 20:50].any()  # red rejected
    assert not mask[70:100, 20:50].any()  # green rejected
    assert int(mask.sum()) == 30 * 30


def test_cube_mask_selects_the_green_block() -> None:
    mask = cube_mask(_three_cube_frame(), "green")
    assert mask[70:100, 20:50].all()
    assert not mask[20:50, 20:50].any()  # red rejected
    assert not mask[20:50, 70:100].any()  # blue rejected
    assert int(mask.sum()) == 30 * 30


def test_cube_mask_defaults_to_red_and_rejects_unknown_colours() -> None:
    frame = _three_cube_frame()
    assert np.array_equal(cube_mask(frame), red_cube_mask(frame))
    with np.testing.assert_raises(ValueError):
        cube_mask(frame, "yellow")


def test_open_mask_removes_a_one_pixel_line() -> None:
    mask = np.zeros((16, 16), dtype=bool)
    mask[8, 2:14] = True  # a thin scratch, not a face
    assert not _open_mask(mask).any()
    mask[4:12, 4:12] = True
    assert _open_mask(mask)[5:11, 5:11].all()


def test_largest_component_links_diagonally() -> None:
    mask = np.zeros((8, 8), dtype=bool)
    mask[1, 1] = mask[2, 2] = mask[3, 3] = True  # 8-connected chain
    mask[6, 6] = True  # a separate speck
    out = _largest_component(mask)
    assert out[1, 1] and out[2, 2] and out[3, 3]
    assert not out[6, 6]


def test_largest_component_handles_empty_and_full_masks() -> None:
    empty = np.zeros((6, 9), dtype=bool)
    assert not _largest_component(empty).any()
    full = np.ones((6, 9), dtype=bool)
    assert _largest_component(full).all()
    # A mask touching every edge: the run scanner must close the runs itself.
    edge = np.zeros((5, 5), dtype=bool)
    edge[:, 0] = True
    edge[0, :] = True
    assert _largest_component(edge).sum() == 9


# --------------------------------------------------------------------------- #
# Calibration / back-projection
# --------------------------------------------------------------------------- #
def _identity_calibration() -> CameraCalibration:
    """Camera axes aligned with the base axes, at the origin: x right, y down, z forward."""
    return CameraCalibration(
        fx=500.0,
        fy=500.0,
        cx=256.0,
        cy=256.0,
        rotation=np.eye(3),
        translation=np.zeros(3),
    )


def test_quat_xyzw_to_matrix_matches_known_rotations() -> None:
    # Identity quaternion.
    assert np.allclose(quat_xyzw_to_matrix(np.array([0.0, 0.0, 0.0, 1.0])), np.eye(3))
    # 90 deg about z: x -> y.
    s = math.sqrt(0.5)
    rot = quat_xyzw_to_matrix(np.array([0.0, 0.0, s, s]))
    assert np.allclose(rot @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-9)


def test_quat_rejects_zero_quaternion() -> None:
    with np.testing.assert_raises(ValueError):
        quat_xyzw_to_matrix(np.zeros(4))


def test_from_pose_derives_square_pixel_intrinsics() -> None:
    calib = CameraCalibration.from_pose(
        np.array([1.0, 0.0, 0.4]),
        np.array([0.0, 0.0, 0.0, 1.0]),
        focal_length=24.0,
        horizontal_aperture=20.955,
        width=512,
        height=512,
    )
    expected = 24.0 * 512 / 20.955
    assert np.isclose(calib.fx, expected)
    assert np.isclose(calib.fy, calib.fx)
    assert (calib.cx, calib.cy) == (256.0, 256.0)
    assert np.allclose(calib.translation, [1.0, 0.0, 0.4])


def test_back_project_round_trips_a_world_point() -> None:
    # Two poses: the real table camera (looks back along -x and down), and a
    # plain forward-looking one. Points must sit in front of the camera, so the
    # quaternion and the points are chosen together rather than independently.
    cases = (
        (
            np.array([1.0, 0.0, 0.4]),
            np.array([-0.61237, -0.61237, 0.35355, 0.35355]),
            (
                np.array([0.5, 0.0, 0.02]),
                np.array([0.42, -0.13, 0.18]),
                np.array([0.61, 0.22, 0.05]),
            ),
        ),
        (
            np.array([0.6, -0.2, 0.5]),
            np.array([0.0, 0.0, 0.0, 1.0]),
            (
                np.array([0.5, 0.0, 0.9]),
                np.array([0.42, -0.13, 1.2]),
                np.array([0.61, 0.22, 0.8]),
            ),
        ),
    )
    for pos, quat, points in cases:
        calib = CameraCalibration.from_pose(
            pos,
            quat,
            focal_length=24.0,
            horizontal_aperture=20.955,
            width=512,
            height=512,
        )
        for point in points:
            cam = calib.rotation.T @ (point - calib.translation)
            assert cam[2] > 0.0, "test point must sit in front of the camera"
            u = calib.fx * cam[0] / cam[2] + calib.cx
            v = calib.fy * cam[1] / cam[2] + calib.cy
            recovered = calib.back_project(u, v, float(cam[2]))
            assert np.allclose(recovered, point, atol=1e-6)


# --------------------------------------------------------------------------- #
# Yaw from the blob outline
# --------------------------------------------------------------------------- #
def _rotated_square_points(theta: float, half: float = 20.0) -> np.ndarray:
    """Pixel coords of a square rotated by theta (u right, v down).

    Rotate the coordinates of a filled square rather than masking a grid: a grid
    only spanning the square's own extent clips the rotated corners away and
    leaves an octagon whose minimum-area rectangle is axis-aligned.
    """
    axis = np.arange(-half, half + 1.0)
    uu, vv = np.meshgrid(axis, axis)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    ru = uu * cos_t - vv * sin_t
    rv = uu * sin_t + vv * cos_t
    return np.column_stack((ru.ravel() + 256.0, rv.ravel() + 256.0))


def test_min_area_rect_angle_recovers_a_rotated_square() -> None:
    # A square's area covariance is isotropic, so PCA cannot do this; the
    # minimum-area rectangle sweep must.
    for theta in (0.0, 0.2, 0.5, -0.35):
        points = _rotated_square_points(theta)
        assert abs(min_area_rect_angle(points) - wrap_yaw(theta)) < math.radians(1.5)


def test_min_area_rect_angle_is_mod_90_symmetric() -> None:
    base = min_area_rect_angle(_rotated_square_points(0.3))
    rotated = min_area_rect_angle(_rotated_square_points(0.3 + math.pi / 2))
    assert abs(base - rotated) < math.radians(1.5)


def test_wrap_yaw_folds_into_the_square_quadrant() -> None:
    for angle in (-3.0, -1.6, 0.0, 0.7, 1.5, 3.1, 10.0):
        wrapped = wrap_yaw(angle)
        assert -math.pi / 4 <= wrapped <= math.pi / 4
        # Wrapping must preserve the square's orientation mod 90 deg.
        assert np.isclose(math.fmod(angle - wrapped, math.pi / 2), 0.0, atol=1e-9)


# --------------------------------------------------------------------------- #
# End-to-end estimate on a synthetic RGB-D pair
# --------------------------------------------------------------------------- #
def _synthetic_rgbd(
    calib: CameraCalibration, world: np.ndarray, theta: float, size: int = 512
) -> tuple[np.ndarray, np.ndarray]:
    """Render a red square at a known world point, with matching metric depth."""
    cam = calib.rotation.T @ (world - calib.translation)
    depth_value = float(cam[2])
    u = calib.fx * cam[0] / depth_value + calib.cx
    v = calib.fy * cam[1] / depth_value + calib.cy
    uu, vv = np.meshgrid(np.arange(size, dtype=np.float64), np.arange(size, dtype=np.float64))
    du, dv = uu - u, vv - v
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    ru = du * cos_t + dv * sin_t
    rv = -du * sin_t + dv * cos_t
    half = 20.0
    mask = (np.abs(ru) <= half) & (np.abs(rv) <= half)
    rgb = np.full((size, size, 3), 90, dtype=np.uint8)
    rgb[mask] = (200, 40, 40)
    depth = np.full((size, size), 1.5, dtype=np.float64)
    depth[mask] = depth_value
    return rgb, depth


def test_estimate_recovers_a_known_cube_pose() -> None:
    calib = _identity_calibration()
    world = np.array([0.10, 0.05, 0.80])
    rgb, depth = _synthetic_rgbd(calib, world, theta=0.0)
    estimate = RgbdPerception(calib).estimate(rgb, depth)
    assert estimate is not None
    assert np.allclose([estimate.x, estimate.y, estimate.z], world, atol=2e-3)
    assert abs(estimate.yaw) < math.radians(2.0)
    assert np.isclose(estimate.range_m, 0.80, atol=1e-6)


def test_estimate_recovers_a_yawed_cube() -> None:
    calib = _identity_calibration()
    theta = 0.3
    rgb, depth = _synthetic_rgbd(calib, np.array([0.0, 0.0, 0.80]), theta=theta)
    estimate = RgbdPerception(calib).estimate(rgb, depth)
    assert estimate is not None
    assert abs(estimate.yaw - theta) < math.radians(2.0)


def test_estimate_rejects_an_empty_frame() -> None:
    calib = _identity_calibration()
    rgb = np.full((512, 512, 3), 90, dtype=np.uint8)
    depth = np.full((512, 512), 1.0)
    assert RgbdPerception(calib).estimate(rgb, depth) is None


def test_estimate_rejects_a_frame_flooded_with_red() -> None:
    calib = _identity_calibration()
    rgb = np.full((512, 512, 3), (200, 40, 40), dtype=np.uint8)
    depth = np.full((512, 512), 1.0)
    # A mask covering the whole frame is not a cube; reporting a fix would be a
    # confidently wrong coordinate, which is worse than reporting nothing.
    assert RgbdPerception(calib).estimate(rgb, depth) is None


def test_estimate_rejects_unusable_depth() -> None:
    calib = _identity_calibration()
    rgb, _ = _synthetic_rgbd(calib, np.array([0.1, 0.05, 0.8]), theta=0.0)
    depth = np.full((512, 512), np.inf)
    assert RgbdPerception(calib).estimate(rgb, depth) is None


def test_estimate_rejects_mismatched_depth_shape() -> None:
    calib = _identity_calibration()
    rgb, _ = _synthetic_rgbd(calib, np.array([0.1, 0.05, 0.8]), theta=0.0)
    assert RgbdPerception(calib).estimate(rgb, np.full((256, 256), 0.8)) is None


def test_lines_report_a_fix_and_a_fallback() -> None:
    calib = _identity_calibration()
    perception = RgbdPerception(calib)
    rgb, depth = _synthetic_rgbd(calib, np.array([0.10, 0.05, 0.80]), theta=0.0)
    lines = perception.lines(rgb, depth)
    assert len(lines) == 1
    assert lines[0].startswith("depth: red cube x=")
    assert "RGB-D derived" in lines[0]

    blank = np.full((512, 512, 3), 90, dtype=np.uint8)
    fallback = perception.lines(blank, np.full((512, 512), 1.0))
    assert len(fallback) == 1
    assert "NOT DETECTED" in fallback[0]


def test_lines_never_raise_on_a_malformed_frame() -> None:
    perception = RgbdPerception(_identity_calibration())
    # A bad frame must degrade to the fallback line, not kill the run.
    lines = perception.lines(np.zeros((4, 4), dtype=np.uint8), np.zeros((4, 4)))
    assert len(lines) == 1 and "NOT DETECTED" in lines[0]


def test_lines_name_the_configured_target_colour() -> None:
    perception = RgbdPerception(_identity_calibration(), color="blue")
    blank = np.full((64, 64, 3), 90, dtype=np.uint8)
    lines = perception.lines(blank, np.full((64, 64), 1.0))
    assert lines[0].startswith("depth: blue cube NOT DETECTED")
    with np.testing.assert_raises(ValueError):
        RgbdPerception(_identity_calibration(), color="yellow")


# --------------------------------------------------------------------------- #
# Top-face fix on a ray-cast cube (real side faces, real height spread)
# --------------------------------------------------------------------------- #
def _table_camera() -> CameraCalibration:
    """The real wide-view rig at 256x256, so the synthetic view is oblique."""
    return CameraCalibration.from_pose(
        np.array([1.0, 0.0, 0.4]),
        np.array([-0.61237, -0.61237, 0.35355, 0.35355]),
        focal_length=24.0,
        horizontal_aperture=20.955,
        width=256,
        height=256,
    )


def _render_cube_rgbd(
    calib: CameraCalibration,
    centre: np.ndarray,
    yaw: float,
    half: float = 0.024,
    size: int = 256,
    reflection: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Ray-cast a red cube on a grey table, with matching metric depth.

    A flat synthetic square cannot exercise the top-face selection (no side
    faces, no height spread), so this casts real rays against an oriented box
    plus the table plane. ``reflection`` adds a detached red patch lying on the
    table - the glossy-table mirror image the height gate has to reject.
    """
    uu, vv = np.meshgrid(np.arange(size, dtype=np.float64), np.arange(size, dtype=np.float64))
    ray = np.stack([(uu - calib.cx) / calib.fx, (vv - calib.cy) / calib.fy, np.ones_like(uu)], -1)
    dirs = ray @ calib.rotation.T
    origin = calib.translation
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    rot = np.array([[cos_y, -sin_y, 0.0], [sin_y, cos_y, 0.0], [0.0, 0.0, 1.0]])
    o = (origin - centre) @ rot
    d = dirs @ rot
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (-half - o) / d
        t2 = (half - o) / d
    tmin, tmax = np.minimum(t1, t2), np.maximum(t1, t2)
    outside = (np.abs(d) < 1e-12) & (np.abs(o) > half)
    tmin = np.where(outside, np.inf, tmin)
    tmax = np.where(outside, -np.inf, tmax)
    enter, exit_ = tmin.max(axis=-1), tmax.min(axis=-1)
    hit = (exit_ >= enter) & (enter > 0.0)
    depth = np.where(hit, enter, np.inf)
    t_table = np.where(np.abs(dirs[..., 2]) > 1e-12, -origin[2] / dirs[..., 2], np.inf)
    table = (t_table > 0.0) & (~hit | (t_table < enter))
    depth = np.where(table, t_table, depth)
    rgb = np.full((size, size, 3), 90, dtype=np.uint8)
    rgb[hit] = (200, 40, 40)
    if reflection is not None:
        px = origin[0] + t_table * dirs[..., 0]
        py = origin[1] + t_table * dirs[..., 1]
        patch = table & (np.abs(px - reflection[0]) < 0.02) & (np.abs(py - reflection[1]) < 0.012)
        rgb[patch] = (150, 30, 25)
    return rgb, depth


def test_top_face_fix_recovers_centre_and_yaw_on_a_ray_cast_cube() -> None:
    calib = _table_camera()
    centre = np.array([0.50, 0.05, 0.024])
    for yaw in (0.0, 0.3, -0.6, 0.95):
        rgb, depth = _render_cube_rgbd(calib, centre, yaw)
        estimate = RgbdPerception(calib).estimate(rgb, depth)
        assert estimate is not None and estimate.source == "top_face"
        assert np.allclose([estimate.x, estimate.y], centre[:2], atol=3e-3)
        assert abs(estimate.z - centre[2]) < 3e-3
        assert abs(wrap_yaw(estimate.yaw - yaw)) < math.radians(2.0)


def test_top_face_fix_ignores_the_table_reflection() -> None:
    calib = _table_camera()
    centre = np.array([0.50, 0.05, 0.024])
    rgb, depth = _render_cube_rgbd(calib, centre, 0.3, reflection=(0.44, 0.05))
    estimate = RgbdPerception(calib).estimate(rgb, depth)
    assert estimate is not None and estimate.source == "top_face"
    assert np.allclose([estimate.x, estimate.y], centre[:2], atol=3e-3)
    assert abs(wrap_yaw(estimate.yaw - 0.3)) < math.radians(2.0)


def test_occluded_top_face_falls_back_to_the_silhouette() -> None:
    calib = _table_camera()
    centre = np.array([0.50, 0.05, 0.024])
    rgb, depth = _render_cube_rgbd(calib, centre, 0.3)
    # A hand closing over the cube hides the top face: grey it out and drop its
    # depth, leaving only the vertical faces.
    points = calib.back_project_crop(np.where(np.isfinite(depth), depth, 0.0), 0, 0)
    top = np.abs(points[..., 2] - (centre[2] + 0.024)) < 1e-9
    rgb[top] = (90, 90, 90)
    depth[top] = np.inf
    estimate = RgbdPerception(calib).estimate(rgb, depth)
    assert estimate is not None and estimate.source == "silhouette"
    lines = RgbdPerception(calib).lines(rgb, depth)
    assert "silhouette fallback" in lines[0]


def test_estimate_remembers_the_last_fix_and_clears_on_failure() -> None:
    calib = _table_camera()
    perception = RgbdPerception(calib)
    assert perception.last_estimate is None
    rgb, depth = _render_cube_rgbd(calib, np.array([0.50, 0.05, 0.024]), 0.3)
    fix = perception.estimate(rgb, depth)
    assert fix is not None and perception.last_estimate is fix
    # The measured span is the cube's edge (2 * half), not a spawn-height guess.
    assert abs(fix.height_m - 0.048) < 3e-3
    blank = np.full((256, 256, 3), 90, dtype=np.uint8)
    assert perception.estimate(blank, np.full((256, 256), 1.0)) is None
    assert perception.last_estimate is None


# --------------------------------------------------------------------------- #
# The motion_report channel must merge, not overwrite
# --------------------------------------------------------------------------- #
def test_annotate_merges_depth_lines_with_the_grasp_report() -> None:
    grasp_fsm = _load_grasp_fsm()
    emb = grasp_fsm.GovernedEmbodiment(action_mode="eef_abs", governor_echo=False)
    emb.governor.reset()
    depth_line = "depth: red cube x=0.500 y=0.000 z=0.020 yaw=+0.000 rad (RGB-D derived)"
    observation = Observation(extra={"motion_report": {"lines": [depth_line]}})

    annotated = emb._annotate(observation, ["governor: note"])
    lines = annotated.extra["motion_report"]["lines"]
    # Upstream depth first, then the governor's own notes and tactile line.
    assert lines[0] == depth_line
    assert "governor: note" in lines
    assert any(line.startswith("grasp sensor:") for line in lines)
    assert len(lines) == 3


def test_annotate_without_upstream_report_still_works() -> None:
    grasp_fsm = _load_grasp_fsm()
    emb = grasp_fsm.GovernedEmbodiment(action_mode="eef_abs", governor_echo=False)
    emb.governor.reset()
    annotated = emb._annotate(Observation())
    lines = annotated.extra["motion_report"]["lines"]
    assert len(lines) == 1
    assert lines[0].startswith("grasp sensor:")


def test_annotate_tolerates_a_malformed_upstream_report() -> None:
    grasp_fsm = _load_grasp_fsm()
    emb = grasp_fsm.GovernedEmbodiment(action_mode="eef_abs", governor_echo=False)
    emb.governor.reset()
    for bad in ({"lines": "not-a-list"}, {"lines": [1, 2]}, "not-a-mapping", None):
        annotated = emb._annotate(Observation(extra={"motion_report": bad}))
        lines = annotated.extra["motion_report"]["lines"]
        assert all(isinstance(line, str) for line in lines)
        assert any(line.startswith("grasp sensor:") for line in lines)


# --------------------------------------------------------------------------- #
# The governor's cube width must come from the RGB-D span, not the spawn guess
# --------------------------------------------------------------------------- #
def _seat(gov: Any, steps: int = 8) -> None:
    """Let the fingers hold their reading until the gap stops counting as travelling.

    Arming needs ``LATCH_STILL_STEPS`` observations of a gap that has stopped, not one
    observation of a gap that happens to be the right size - a close sweeps through
    every plausible width on its way in (run15: 42.6 -> 35.6 -> 13.5 mm).
    """
    for _ in range(steps):
        gov._update_hold()


def _held_governor(grasp_fsm: Any) -> Any:
    """A governor latched on a face-to-face grip: 44.6 mm gap, cube in the jaw."""
    governor = grasp_fsm.GraspGovernor(echo=False)
    # The physics root rests ~2 mm below the geometric centre on this rig.
    governor.bind(lambda: (0.50, 0.0, 0.0203, 0.0))
    # One observation only sets the reference; the window needs a few more.
    for _ in range(8):
        governor.sync(
            Observation(state={"eef": [0.50, 0.0, 0.020, 0.0, 0.0], "gripper": [0.0223, -0.0223]})
        )
    assert governor.state.holding
    return governor


def test_no_width_is_invented_before_a_span_is_measured() -> None:
    """A grip is not compared against a width nobody measured.

    The old code seeded the width from the object's height in the scene
    (``2000 * root_z``, i.e. 40.6 mm for this 44.6 mm cube). For a cup standing on
    its base the same guess is 4.6 mm - off by a factor of ten - and it arrives
    exactly when the depth span has not, so the gap gate compared a real grip
    against a number that meant nothing.

    What replaces it is not a better guess: the governor simply keeps reporting
    that it does not know, and the latch falls back to the fingers alone until a
    measured span lands.
    """
    grasp_fsm = _load_grasp_fsm()
    governor = _held_governor(grasp_fsm)
    assert governor._cube_width_mm is None, "a width was invented from the scene"
    assert governor.jaw_air_mm() is None, "air was computed against a made-up width"
    assert "edges/corners" not in governor.status_lines()[0]
    governor.set_cube_width_mm(44.6)
    assert "face-to-face contact" in governor.status_lines()[0]


def test_measured_width_rejects_implausible_spans() -> None:
    grasp_fsm = _load_grasp_fsm()
    governor = _held_governor(grasp_fsm)
    governor.set_cube_width_mm(44.6)
    # the lower bound is 5.0 mm (a thin handle bar counts): implausible means
    # below that, or wider than any grip the pads can close on.
    for bad in (0.0, 4.9, 500.0):
        governor.set_cube_width_mm(bad)
        assert governor._cube_width_mm == 44.6
    governor.set_cube_width_mm(14.5)
    assert governor._cube_width_mm == 14.5


def test_sync_measured_width_feeds_the_governor() -> None:
    grasp_fsm = _load_grasp_fsm()
    emb = grasp_fsm.GovernedEmbodiment(action_mode="eef_abs", governor_echo=False)
    emb.governor.reset()
    assert emb.last_cube_estimate is None
    emb._sync_measured_width()  # no fix yet: nothing to feed
    assert emb.governor._cube_width_mm is None
    fix = CubeEstimate(x=0.5, y=0.0, z=0.022, yaw=0.0, range_m=0.6, area_px=900, height_m=0.0446)
    emb._rgbd = SimpleNamespace(last_estimate=fix)
    assert emb.last_cube_estimate is fix
    emb._sync_measured_width()
    assert abs(emb.governor._cube_width_mm - 44.6) < 1e-6
    # A silhouette fallback carries no span: the previous width must survive.
    emb._rgbd = SimpleNamespace(
        last_estimate=CubeEstimate(
            x=0.5, y=0.0, z=0.02, yaw=0.0, range_m=0.6, area_px=900, source="silhouette"
        )
    )
    emb._sync_measured_width()
    assert abs(emb.governor._cube_width_mm - 44.6) < 1e-6


def test_set_jaw_window_clamps_online() -> None:
    grasp_fsm = _load_grasp_fsm()
    governor = grasp_fsm.GraspGovernor(echo=False, jaw_window=0.12)
    governor.set_jaw_window(0.07)  # a sensed reach retunes the window
    assert governor._jaw_window == 0.07
    for bad in (0.01, 0.25):  # implausible requests keep the current value
        governor.set_jaw_window(bad)
        assert governor._jaw_window == 0.07


def test_last_handle_estimate_reads_the_affordance() -> None:
    grasp_fsm = _load_grasp_fsm()
    emb = grasp_fsm.GovernedEmbodiment(action_mode="eef_abs", governor_echo=False)
    assert emb.last_handle_estimate is None  # no perception yet
    handle = SimpleNamespace(x=0.575, y=0.0, pinch_m=0.0145)
    fix = CubeEstimate(x=0.5, y=0.0, z=0.03, yaw=0.0, range_m=0.6, area_px=900, height_m=0.07)
    emb._rgbd = SimpleNamespace(last_estimate=fix, last_handle=handle)
    assert emb.last_handle_estimate is handle
    # the colour-segmentation path carries no affordance: None, not a crash
    emb._rgbd = SimpleNamespace(last_estimate=fix)
    assert emb.last_handle_estimate is None


# --------------------------------------------------------------------------- #
# Multi-blob enumeration and the model-facing search window
# --------------------------------------------------------------------------- #
def test_components_splits_and_orders_by_size() -> None:
    mask = np.zeros((40, 40), dtype=bool)
    mask[2:22, 2:22] = True  # 400 px
    mask[2:6, 30:36] = True  # 24 px
    mask[35:38, 35:38] = True  # 9 px
    comps = _components(mask)
    assert len(comps) == 3
    sizes = [int(c.sum()) for c in comps]
    assert sizes == sorted(sizes, reverse=True)
    assert sum(sizes) == int(mask.sum())
    # the top component IS the historic largest-component behaviour
    assert np.array_equal(comps[0], _largest_component(mask))
    assert _components(np.zeros((8, 8), dtype=bool)) == []
    # diagonal links join one component (8-connectivity)
    diag = np.zeros((5, 5), dtype=bool)
    diag[[0, 1, 2, 3], [0, 1, 2, 3]] = True
    assert len(_components(diag)) == 1


def test_last_blobs_exposes_the_enumerated_scene() -> None:
    grasp_fsm = _load_grasp_fsm()
    emb = grasp_fsm.GovernedEmbodiment(action_mode="eef_abs", governor_echo=False)
    assert emb.last_blobs == []  # no perception yet
    blobs = [SimpleNamespace(), SimpleNamespace()]
    emb._rgbd = SimpleNamespace(last_blobs=blobs)
    assert emb.last_blobs == blobs
    emb._rgbd = SimpleNamespace()  # cube path: no scene attribute, no crash
    assert emb.last_blobs == []


def test_set_search_roi_clamps_to_the_workspace() -> None:
    grasp_fsm = _load_grasp_fsm()
    emb = grasp_fsm.GovernedEmbodiment(action_mode="eef_abs", governor_echo=False)
    emb._servo_workspace = (0.42, 0.75, -0.35, 0.35)
    fake_rgbd = SimpleNamespace(roi=None)
    emb._rgbd = fake_rgbd
    # a request reaching past the workspace is clipped, not refused
    applied = emb.set_search_roi((0.5, 1.9, -0.5, 0.5))
    assert applied == (0.5, 0.75, -0.35, 0.35)
    assert fake_rgbd.roi == applied  # pushed onto the live perception
    assert emb._servo_roi == applied  # inherited by a later lazy build
    # reversed edges are normalised
    assert emb.set_search_roi((0.6, 0.5, 0.1, -0.1)) == (0.5, 0.6, -0.1, 0.1)
    # a window entirely beyond reach collapses -> None, previous window stands
    assert emb.set_search_roi((0.9, 1.2, 0.4, 0.6)) is None
    assert emb._servo_roi == (0.5, 0.6, -0.1, 0.1)


def test_sensing_extensions_append_and_fail_isolated() -> None:
    grasp_fsm = _load_grasp_fsm()
    emb = grasp_fsm.GovernedEmbodiment(action_mode="eef_abs", governor_echo=False)
    assert emb._extension_lines(np.zeros((4, 4)), None) == []

    class _Good:
        def __init__(self) -> None:
            self.contexts: list[Any] = []

        def contribute_sensing(self, depth, rgb, context):
            self.contexts.append(context)
            return ["grasp_points: k=2 | from the grasp network"]

    class _Bad:
        def contribute_sensing(self, depth, rgb, context):
            raise RuntimeError("plugin boom")

    good = _Good()
    emb.add_sensing_extension(good)
    emb.add_sensing_extension(_Bad())
    lines = emb._extension_lines(np.zeros((4, 4)), None)
    assert lines == ["grasp_points: k=2 | from the grasp network"]  # bad one dropped
    assert good.contexts[0] is emb._rgbd


def test_governor_tilt_rules() -> None:
    """A tilt is a HEIGHT question, not a holding question.

    Refusing every empty-hand pitch change stranded the third live run: the cup
    slipped mid-pour and the wrist stayed pinned at its pour tilt, which the tool
    could not command its way out of. So the rule is now "stay clear of the
    table", which still blocks sweeping tilted jaws through the surface but lets
    the arm right itself in free space.
    """
    import numpy as np

    grasp_fsm = _load_grasp_fsm()
    gov = grasp_fsm.GraspGovernor(echo=False)
    st = gov._state

    def tilt_path(pitch_end: float, z: float, steps: int = 4, grip: float = 0.0) -> Any:
        p = np.tile([0.5, 0.0, z, 0.0, 0.0, grip], (steps, 1))
        p[:, 4] = np.linspace(0.0, pitch_end, steps)
        return p

    st.pitch, st.z, st.holding = 0.0, 0.30, False
    # Empty jaws ride OPEN here: a shut-pad path would trip the close-height rule
    # before the tilt rule gets a say, which is a different guard.
    assert gov.pre_check(tilt_path(1.5, 0.30, grip=1.0)) is None  # free-space righting

    msg = gov.pre_check(tilt_path(1.5, 0.10, grip=1.0))
    assert msg is not None and "when the jaws are empty" in msg

    st.holding = True
    msg = gov.pre_check(tilt_path(0.4, 0.10))
    assert msg is not None and "clearance" in msg

    assert gov.pre_check(tilt_path(0.4, 0.30)) is None
    # A held tilt bigger than one stage is capped, however high the wrist is.
    msg = gov.pre_check(tilt_path(1.5, 0.30))
    assert msg is not None and "per move" in msg
    # Sub-tolerance pitch jitter (readback lag) rides through like yaw's does.
    assert gov.pre_check(tilt_path(0.02, 0.30)) is None
    # A legacy 5-D chunk (no pitch column) still vets cleanly.
    legacy = np.tile([0.5, 0.0, 0.30, 0.0, 0.0], (3, 1))
    assert gov.pre_check(legacy) is None


def test_governor_allows_side_grasp_descent_after_high_rotation() -> None:
    """侧抓路径在高处旋转。旋转结束后才降到杯身高度。"""
    grasp_fsm = _load_grasp_fsm()
    gov = grasp_fsm.GraspGovernor(echo=False)
    gov._state.z = 0.25

    hover = np.tile([0.36, 0.0, 0.25, 0.0, 0.0, 1.0], (4, 1))
    rotate = np.tile([0.36, 0.0, 0.25, 0.0, 0.0, 1.0], (5, 1))
    rotate[:, 4] = np.linspace(0.0, math.pi / 2, len(rotate))
    descend = np.tile([0.36, 0.0, 0.25, 0.0, math.pi / 2, 1.0], (6, 1))
    descend[:, 2] = np.linspace(0.25, 0.077, len(descend))

    assert gov.pre_check(np.vstack([hover, rotate, descend])) is None

    # 同样低位旋转仍危险。不能借“分阶段路径”绕过净空检查。
    unsafe = np.linspace(
        [0.36, 0.0, 0.25, 0.0, 0.0, 1.0],
        [0.36, 0.0, 0.077, 0.0, math.pi / 2, 1.0],
        12,
    )
    msg = gov.pre_check(unsafe)
    assert msg is not None and "when the jaws are empty" in msg


def test_governor_refuses_an_open_descent_onto_the_vessel_footprint() -> None:
    """A horizontal wrist must never be lowered onto the vessel it means to grip.

    The 2026-11-25 pour run ended exactly this way (video t=21.8 s, step 654):
    ``servo_grasp`` had aimed 9 cm short (the set_roi ordering bug), and the model
    then hand-piloted a VERTICAL descent with the jaws open and the wrist at
    pitch -1.54, straight down onto the upright cup's centroid - the open pads
    struck the rim and levered the cup over, spilling the water. A horizontal
    wrist grips by travelling HORIZONTALLY into the body at grip height;
    descending onto it can only push it. The rule reads the perceived target's
    footprint, so dropping BESIDE the vessel and moving in at constant z (and the
    servo skill's own staged approach, which ``pre_check`` never vets) rides.
    """
    import numpy as np

    grasp_fsm = _load_grasp_fsm()
    gov = grasp_fsm.GraspGovernor(echo=False)
    gov.bind(lambda: (0.654, -0.001, 0.062, 0.035))
    gov.sync(
        Observation(
            state={"eef": [0.649, -0.009, 0.206, 0.284, -1.544, 1.0], "gripper": [0.04, -0.04]}
        )
    )
    gov.set_cube_width_mm(50.0)
    row = [0.284, -1.544, 1.0]

    # The run's killing move: straight down onto the cup's centroid, jaws open.
    descent = np.linspace([0.649, -0.009, 0.206, *row], [0.649, -0.009, 0.077, *row], 10)
    msg = gov.pre_check(descent)
    assert msg is not None and "lever" in msg

    # The correct shape: step aside at height, drop beside it, move in level.
    aside = np.linspace([0.649, -0.009, 0.206, *row], [0.500, -0.009, 0.206, *row], 5)
    drop = np.linspace([0.500, -0.009, 0.206, *row], [0.500, -0.009, 0.077, *row], 5)
    move_in = np.linspace([0.500, -0.009, 0.077, *row], [0.644, -0.009, 0.077, *row], 5)
    assert gov.pre_check(np.vstack([aside, drop, move_in])) is None

    # A top-down wrist over the same spot is an ordinary grasp, not a lever.
    gov.sync(
        Observation(state={"eef": [0.649, -0.009, 0.206, 0.0, 0.0, 1.0], "gripper": [0.04, -0.04]})
    )
    top = np.linspace(
        [0.649, -0.009, 0.206, 0.0, 0.0, 1.0], [0.649, -0.009, 0.077, 0.0, 0.0, 1.0], 10
    )
    assert gov.pre_check(top) is None


def test_governor_refuses_an_open_lift_out_of_the_vessel_footprint() -> None:
    """Open horizontal pads standing beside the body scrape the rim on the way up.

    Descending onto the vessel was already refused; this is the same offence
    upwards, and it is the one that actually ended the 2026-11-26 run
    (logs/pour_yaw_pitch_run3.mp4, t=34 s, step ~1020). The side-grasp servo had
    stalled 3.8 cm high and 0.53 rad of roll short, so the pads were still open
    and straddling the cup's body when a plain z raise to 0.25 pulled them out.
    The cup went over, its mouth ended up along +y, and from there no pitch
    sweep can pour into the +x bowl. Leaving the footprint is a horizontal move;
    the raise has to wait until the pads are clear.
    """
    import numpy as np

    grasp_fsm = _load_grasp_fsm()
    gov = grasp_fsm.GraspGovernor(echo=False)
    gov.bind(lambda: (0.440, 0.000, 0.050, 0.035))
    gov.sync(
        Observation(
            state={"eef": [0.435, 0.029, 0.081, 0.735, -1.297, 1.0], "gripper": [0.04, -0.04]}
        )
    )
    gov.set_cube_width_mm(48.0)
    row = [0.735, -1.297, 1.0]

    # The run's killing move: raise out of the cup's footprint, jaws still open.
    lift = np.linspace([0.435, 0.029, 0.081, *row], [0.400, 0.000, 0.250, *row], 8)
    msg = gov.pre_check(lift)
    assert msg is not None and "RAISES" in msg

    # The correct shape: travel out at constant z, then raise in clear air.
    out = np.linspace([0.435, 0.029, 0.081, *row], [0.330, 0.029, 0.081, *row], 5)
    rise = np.linspace([0.330, 0.029, 0.081, *row], [0.330, 0.029, 0.250, *row], 6)
    assert gov.pre_check(np.vstack([out, rise])) is None


def test_a_held_tilt_is_capped_per_move() -> None:
    """One long loaded sweep sags the wrist into whatever sits below.

    The 2026-11-26 pour took pitch -1.0 -> +1.85 in a single 57-step move: the
    readback sagged z 0.21 -> 0.056, the held cup snagged the bowl rim and the
    grasp was lost. Small stages (0.2-0.3 rad) tracked fine in the same run, so
    the cap is per move, not on the total tilt.
    """
    import numpy as np

    grasp_fsm = _load_grasp_fsm()
    gov = grasp_fsm.GraspGovernor(echo=False)
    st = gov._state
    st.holding, st.z, st.pitch = True, 0.21, -1.0

    sweep = np.linspace([0.44, 0.0, 0.213, 0.0, -1.0, 0.0], [0.44, 0.0, 0.213, 0.0, 1.85, 0.0], 57)
    msg = gov.pre_check(sweep)
    assert msg is not None and "0.5" in msg

    stage = np.linspace([0.44, 0.0, 0.213, 0.0, -1.0, 0.0], [0.44, 0.0, 0.213, 0.0, -0.6, 0.0], 12)
    assert gov.pre_check(stage) is None


def test_a_sagging_held_wrist_must_lift_before_travelling() -> None:
    """A wrist reading far below its setpoint may only raise, in stages.

    After any sag the readback, not the setpoint, is where the cup actually is;
    a lateral or tilt move from there drags it through whatever is underneath.
    A staged z move (the raise cap still applies, measured from the readback)
    and a gripper-only hold stay legal so the run can recover.
    """
    import numpy as np

    grasp_fsm = _load_grasp_fsm()
    gov = grasp_fsm.GraspGovernor(echo=False)
    st = gov._state
    st.holding, st.z, st.pitch = True, 0.072, 0.0

    travel = np.linspace([0.44, 0.0, 0.213, 0.0, 0.0, 0.0], [0.50, 0.0, 0.213, 0.0, 0.0, 0.0], 23)
    msg = gov.pre_check(travel)
    assert msg is not None and "setpoint" in msg

    # Commanding readback + one raise stage: a descent on paper, a rise in physics.
    raise_up = np.linspace([0.44, 0.0, 0.213, 0.0, 0.0, 0.0], [0.44, 0.0, 0.115, 0.0, 0.0, 0.0], 20)
    assert gov.pre_check(raise_up) is None

    # A wrist that IS where it says it is travels freely, and may hold in place.
    st.z = 0.20
    assert gov.pre_check(travel) is None
    hold = np.linspace([0.44, 0.0, 0.213, 0.0, 0.0, 0.0], [0.44, 0.0, 0.213, 0.0, 0.0, 0.0], 24)
    assert gov.pre_check(hold) is None


def test_the_bowl_footprint_stays_clear_of_the_wrist() -> None:
    """The receiving bowl is a fixed obstacle: no low waypoints inside it.

    The 2026-11-26 pour ended with the cup dragged through the rim and the empty
    hand parking inside the bowl at z 0.026-0.030; the census shows the bowl
    shoved from x=0.460 to x=0.531. Pouring hovers above the footprint and sets
    down beside it, so everything below the gate inside the circle is a strike.
    """
    import numpy as np

    grasp_fsm = _load_grasp_fsm()
    gov = grasp_fsm.GraspGovernor(echo=False)
    gov.protect_footprint(0.46, 0.0, 0.095)
    st = gov._state
    st.holding, st.z, st.pitch = True, 0.20, 1.9

    dip = np.linspace([0.50, 0.0, 0.20, 0.0, 1.9, 0.0], [0.50, 0.0, 0.10, 0.0, 1.9, 0.0], 10)
    msg = gov.pre_check(dip)
    assert msg is not None and "bowl" in msg

    # Over it at pour height, and beside it at table height, both stay legal.
    over = np.linspace([0.40, 0.0, 0.21, 0.0, 1.9, 0.0], [0.60, 0.0, 0.21, 0.0, 1.9, 0.0], 10)
    assert gov.pre_check(over) is None
    beside = np.linspace([0.62, 0.0, 0.20, 0.0, -1.57, 0.0], [0.62, 0.0, 0.08, 0.0, -1.57, 0.0], 10)
    assert gov.pre_check(beside) is None

    # An empty hand is refused too: that is how the bowl got shoved.
    st.holding = False
    msg = gov.pre_check(dip)
    assert msg is not None and "bowl" in msg

    gov.reset()
    # A reset clears the latch, NOT the scene: the runner registers the bowl once,
    # before the episode, and ``eval`` resets before the first step - so clearing
    # the list here is how run11's wrist reached z=0.115 inside the bowl's column
    # while the task notes promised a refusal below 0.15 there.
    msg = gov.pre_check(dip)
    assert msg is not None and "bowl" in msg


def test_governor_tilt_gate_uses_the_measured_height() -> None:
    """A requested height the arm does not have is not a clearance.

    The live pour lost its cup this way: the wrist sagged from z 0.228 to 0.138
    during one tilt stage, the next stage asked for z 0.25 again (so the
    path-based rule passed) and the arm actually swept the held cup through the
    table, popping it out of the jaws. The gate therefore also reads the
    MEASURED height, which is the only height the physics obeys.
    """
    import numpy as np

    grasp_fsm = _load_grasp_fsm()
    gov = grasp_fsm.GraspGovernor(echo=False)
    st = gov._state
    st.holding, st.pitch, st.z = True, 1.91, 0.138

    def stage(pitch_end: float, z: float, steps: int = 4) -> Any:
        p = np.tile([0.5, 0.0, z, 0.0, 0.0, 0.0], (steps, 1))
        p[:, 4] = np.linspace(1.91, pitch_end, steps)
        return p

    msg = gov.pre_check(stage(1.75, 0.25))
    assert msg is not None and "sagged" in msg

    # Lifted back to the height it asks for, the same stage goes through.
    st.z = 0.25
    assert gov.pre_check(stage(1.75, 0.25)) is None


def test_every_height_gate_moves_with_the_cell_floor() -> None:
    """一样的高度规则, 桌面换到 0.70 m 时仍然成立。

    The gates are clearances above the table, not world z. On this rig the table is
    at z=0, so ``floor_z=0`` reproduces the old absolute behaviour to the bit - that
    is what the rest of this file (and the 27 grasping tests) passes unchanged. A
    real cell's table is wherever it was bolted, and nothing inside a simulation can
    notice: the same z that is a valid pour height over a 0 m table is UNDER a 0.70 m
    one. So the floor is a parameter and every gate is ``floor + clearance``.
    """
    import numpy as np

    grasp_fsm = _load_grasp_fsm()
    floor = 0.70
    gov = grasp_fsm.GraspGovernor(echo=False, floor_z=floor)

    def stage(pitch_end: float, z: float, steps: int = 4) -> Any:
        p = np.tile([0.5, 0.0, z, 0.0, 0.0, 0.0], (steps, 1))
        p[:, 4] = np.linspace(1.91, pitch_end, steps)
        return p

    st = gov._state
    st.holding, st.pitch, st.z = True, 1.91, floor + 0.25
    # 0.25 m above THIS table is the same clearance the simulated pour uses.
    assert gov.pre_check(stage(1.75, floor + 0.25)) is None
    # 0.15 m above it is not enough, and the refusal quotes a world z that belongs
    # to this cell (0.90), not to the one the rule was written on.
    msg = gov.pre_check(stage(1.75, floor + 0.15))
    assert msg is not None and "clearance" in msg
    assert f"{floor + grasp_fsm.TILT_MIN_Z:g}" in msg

    # The decisive comparison: one world z, two tables. 0.25 is a legal tilt height
    # over the simulated table and a hole in the floor over a 0.70 m one.
    grounded = grasp_fsm.GraspGovernor(echo=False)
    grounded._state.holding, grounded._state.pitch, grounded._state.z = True, 1.91, 0.25
    assert grounded.pre_check(stage(1.75, 0.25)) is None
    st.z = 0.25
    assert gov.pre_check(stage(1.75, 0.25)) is not None

    # Close and release follow the same offset, so a gate never lands underground.
    for name in ("_close_max_z", "_close_in_place_max_z", "_release_max_z"):
        clearance = getattr(grasp_fsm, name.upper().lstrip("_"))
        assert abs(getattr(gov, name) - (clearance + floor)) < 1e-12


def test_a_z_carrying_tilt_sweep_passes_every_stage() -> None:
    """倒水的四段倾斜, 每段自己带 z, 四道门全程放行。

    run8 never reached this: it died on the lift, so the pour has no transcript. But
    the gate that would have stopped it is arithmetic, and it is testable without a
    GPU. ``TILT_MIN_Z`` is a MEASURED-height gate, and a stage that only names pitch
    sags the readback ~11 mm; two of those and the third is refused. A stage that
    names z as well restores the height it started from, so nothing accumulates -
    which is what the prompt now tells the model to do (and what the refusal text,
    which quotes a computed ``floor + TILT_MIN_Z + 0.05``, spells out when it does
    not).

    These four steps are the real sweep: grip tilt -1.25 to a +0.35 pour, 0.5 rad
    cap per move, wrist parked at the pour stand-off.
    """
    import numpy as np

    grasp_fsm = _load_grasp_fsm()
    gov = grasp_fsm.GraspGovernor(echo=False)
    st = gov._state
    st.holding, st.pitch, st.z = True, -1.25, 0.250

    def tilt_stage(pitch_from: float, pitch_to: float, z: float, steps: int = 6) -> Any:
        p = np.tile([0.690, 0.0, z, 0.0, 0.0, 0.0], (steps, 1))
        p[:, 4] = np.linspace(pitch_from, pitch_to, steps)
        return p

    pitch = -1.25
    for target in (-0.85, -0.45, -0.05, 0.35):
        assert abs(target - pitch) <= grasp_fsm.HELD_TILT_STEP + 1e-9
        assert gov.pre_check(tilt_stage(pitch, target, 0.250)) is None, target
        st.pitch, st.z = target, 0.250
        pitch = target
    assert st.pitch == 0.35, "the sweep reached the pour tilt without one refusal"

    # The contrast that makes the rule: the same stage after a sag, with no z named,
    # is refused on the MEASURED height even though its commanded path is level.
    # The setpoint sits at 0.21 (above the path gate) while the wrist reads 0.19, so
    # the refusal is the tilt gate's own and not the earlier "readback below
    # setpoint" one - that one fires at a 4 cm gap and would mask this.
    st.pitch, st.z = -0.45, 0.190
    msg = gov.pre_check(tilt_stage(-0.45, -0.05, 0.210))
    assert msg is not None and "sagged" in msg
    assert "Lift back to z=" in msg


def test_governor_rotation_rules_ignore_tracking_drift() -> None:
    """A plain translation must pass even when the measured angle lags the path.

    The first live pour run died here: holding the cup tilted left the measured
    yaw 0.19 rad off the tool's setpoint, and because the rotation rules compared
    the path against the MEASUREMENT, every raise and every lower-back was
    refused as "rotating in mid-grip" until the LLM budget ran out.
    """
    import numpy as np

    grasp_fsm = _load_grasp_fsm()
    gov = grasp_fsm.GraspGovernor(echo=False)
    st = gov._state
    st.holding, st.z = True, 0.20

    def path(z0: float, z1: float, steps: int = 5) -> Any:
        p = np.tile([0.5, 0.0, z0, 0.0, 0.0, 0.0], (steps, 1))
        p[:, 2] = np.linspace(z0, z1, steps)
        return p

    # Angles measured far from the commanded ones, but this path rotates nothing.
    st.yaw, st.pitch = -0.19, 1.60
    assert gov.pre_check(path(0.22, 0.06)) is None

    # A path that DOES intend a mid-grip yaw change is refused when it is a twist;
    # a bounded correction is not. The wrist rolls under the cup's weight on its own
    # (run8: pads drifted 0.42 rad of jaw yaw while the arm held a FIXED setpoint for
    # three seconds), so a rule that froze yaw outright forbade correcting the one
    # error that grows by itself - run8's first lift was refused for asking to undo
    # 0.096 rad and the trial ended with the cup set down and toppled.
    correction = path(0.22, 0.22)
    correction[:, 3] = np.linspace(0.0, -0.19, len(correction))
    assert gov.pre_check(correction) is None

    twist = path(0.22, 0.22)
    twist[:, 3] = np.linspace(0.0, 0.6, len(twist))
    msg = gov.pre_check(twist)
    assert msg is not None and "turns the jaws" in msg
    assert f"{grasp_fsm.HELD_YAW_STEP:.2f}" in msg

    # ...and so is an intended tilt that would sweep the held cup through the table.
    dipped = path(0.10, 0.10)
    dipped[:, 4] = np.linspace(0.0, 0.4, len(dipped))
    msg = gov.pre_check(dipped)
    assert msg is not None and "clearance" in msg


def test_governor_opens_the_jaw_line_and_a_close_in_place() -> None:
    """Two live-run failures, both about the JAWS rather than the arm's route.

    (1) ``YAW_LIMIT = 0.79`` was written for a square, whose grasp is mod-90
    symmetric. A round pour needs the full quarter turn: the pads separate along
    the wrist's OWN x axis, so at yaw=0 the tilt axis (world y) is perpendicular to
    the line joining the two contacts and pouring means the cup sliding along the
    pad faces - it walked out in every run, at gaps of 41-50 mm on a 58 mm cup.
    With yaw=1.57 the tilt rotates about the contact line itself.
    (2) ``CLOSE_MAX_Z`` judges the COMMANDED path, but the descent has a physical
    floor (~0.035 measured), so the only way to satisfy it was to order z=0.0 - and
    a target the solver cannot reach drags the readback 1-3 cm along x, which is how
    a pinch ends with one pad inside the cup's mouth. A close taken purely in place
    at the floor is now accepted.
    """
    import numpy as np

    grasp_fsm = _load_grasp_fsm()
    gov = grasp_fsm.GraspGovernor(echo=False)
    st = gov._state
    st.holding, st.z, st.yaw = False, 0.25, 0.0

    def move(start: tuple[float, ...], end: tuple[float, ...], steps: int = 5) -> Any:
        return np.linspace(np.array(start, dtype=float), np.array(end, dtype=float), steps)

    open_jaws = (0.45, -0.10, 0.25, 0.0, 0.0, 1.0)
    for jaw_line in (1.57, -1.57):
        turn = move(open_jaws, (*open_jaws[:3], jaw_line, 0.0, 1.0))
        assert gov.pre_check(turn) is None, jaw_line
    # Beyond the wrist's own range there is nothing to gain by turning further.
    msg = gov.pre_check(move(open_jaws, (*open_jaws[:3], 2.4, 0.0, 1.0)))
    assert msg is not None and "outside" in msg
    # Turning on the way down still shoves the prop with the open pads.
    msg = gov.pre_check(move(open_jaws, (0.45, -0.10, 0.04, 1.57, 0.0, 1.0)))
    assert msg is not None and "hover height" in msg

    st.z = 0.035  # the descent has stalled on the table
    shut = move((0.44, 0.0, 0.035, 1.57, 0.0, 1.0), (0.44, 0.0, 0.035, 1.57, 0.0, 0.0))
    assert gov.pre_check(shut) is None
    # Shutting on the way DOWN from hover is the shove this rule exists for...
    msg = gov.pre_check(move((0.44, 0.0, 0.25, 1.57, 0.0, 1.0), (0.44, 0.0, 0.02, 1.57, 0.0, 0.0)))
    assert msg is not None and "close is only allowed" in msg
    # ...and so is closing while sliding sideways, the drift the old z=0.0 order ate.
    msg = gov.pre_check(
        move((0.44, 0.0, 0.035, 1.57, 0.0, 1.0), (0.46, 0.0, 0.035, 1.57, 0.0, 0.0))
    )
    assert msg is not None and "close is only allowed" in msg


def test_a_task_can_lift_the_gripper_gates_to_its_own_reach() -> None:
    """A height gate nobody can reach is a deadlock, so it must be tunable.

    Run 15 died exactly here. Turning the wrist a quarter circle for a round grasp
    costs the arm its low reach: the readback stopped at z=0.060 over the cup and at
    0.066 in EMPTY AIR 16 cm away, so it is a kinematic floor, not the pads touching.
    The close gate (0.03) then forced another attempt, the jaws shut on nothing 13 mm
    apart, the latch armed on proximity anyway, and the release gate (0.035) refused
    to let them open again for the remaining 500 steps - "once the jaws close, even on
    air, they latch shut for the remainder of the trial", in the agent's own words.
    """
    import numpy as np

    grasp_fsm = _load_grasp_fsm()

    def move(start: tuple[float, ...], end: tuple[float, ...], steps: int = 5) -> Any:
        return np.linspace(np.array(start, dtype=float), np.array(end, dtype=float), steps)

    shut_in_place = move((0.46, 0.0, 0.061, 1.57, 0.0, 1.0), (0.46, 0.0, 0.061, 1.57, 0.0, 0.0))
    open_in_place = move((0.46, 0.0, 0.066, 1.57, 0.0, 0.0), (0.46, 0.0, 0.066, 1.57, 0.0, 1.0))

    cube = grasp_fsm.GraspGovernor(echo=False)
    cube._state.holding, cube._state.z = False, 0.061
    msg = cube.pre_check(shut_in_place)
    assert msg is not None and "close is only allowed" in msg
    cube._state.holding, cube._state.z = True, 0.066
    msg = cube.pre_check(open_in_place)
    assert msg is not None and "GRIPPER LATCH" in msg

    pour = grasp_fsm.GraspGovernor(
        echo=False, close_max_z=0.07, close_in_place_max_z=0.075, release_max_z=0.075
    )
    pour._state.holding, pour._state.z = False, 0.061
    assert pour.pre_check(shut_in_place) is None
    # Hover height is still not grasp height: closing on the way down must stay out.
    pour._state.z = 0.25
    msg = pour.pre_check(move((0.46, 0.0, 0.25, 1.57, 0.0, 1.0), (0.46, 0.0, 0.02, 1.57, 0.0, 0.0)))
    assert msg is not None and "close is only allowed" in msg
    pour._state.holding, pour._state.z = True, 0.066
    assert pour.pre_check(open_in_place) is None, "the arm must always be able to let go"

    # And the tactile line must not call a 13 mm gap on a 50 mm cup a hold.
    pour._state.holding = True
    pour._state.fingers = (0.007, -0.006)
    pour._cube_width_mm = 50.0
    line = pour.status_lines()[0]
    assert "NARROWER" in line and "face-to-face" not in line, line


def _module_scope_imports(path: Path) -> set[str]:
    """Top-level import roots of a file (function-level imports are not boot risk)."""
    tree = ast.parse(path.read_text())
    roots: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            roots |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            roots.add(node.module.split(".")[0])
    return roots


def test_runner_boots_isaac_without_importing_pxr() -> None:
    """The Isaac process must never load a second USD runtime into its interpreter.

    Kit starts its own libusd (``omni.usd.libs``). If the standalone ``pxr``
    package is already imported when ``SimulationApp`` boots, the two USD
    assemblies collide and Isaac dies within seconds - "free(): invalid
    pointer" right after the "pxr ... were loaded before SimulationApp was
    started" warning. The runner therefore generates its props in a child
    interpreter, so a top-level ``general_assets``/``pxr`` import is a crash
    regression, not a style nit.
    """
    roots = _module_scope_imports(_SCRIPTS / "run_general_task.py")
    assert "pxr" not in roots
    assert "general_assets" not in roots


def test_runner_asset_table_matches_the_generator() -> None:
    """The runner mirrors generator filenames; the two tables must not drift.

    Because the runner cannot import the generator (pxr, see above), the
    ``kind -> file`` map is duplicated as data. Compare the .usd literals each
    file carries (docstrings excluded - they mention prose paths like the
    mirror's ``mug.usd``) so renaming an asset in one place fails loudly here.
    """

    def usd_literals(path: Path) -> set[str]:
        tree = ast.parse(path.read_text())
        docstrings = {
            id(node.value)
            for node in ast.walk(tree)
            if isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        }
        return {
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value.endswith(".usd")
            and id(node) not in docstrings
        }

    expected = {"cup_small.usd", "bowl.usd", "water_ball.usd"}
    assert usd_literals(_SCRIPTS / "general_assets.py") == expected
    assert usd_literals(_SCRIPTS / "pour_scene.py") == expected


def test_water_spec_radius_matches_the_authored_ball() -> None:
    """The runner's water grid must describe the balls the generator wrote.

    ``make_ball`` authors the sphere radius in the child interpreter, while
    ``WaterSpec`` re-declares it to lay out the spawn grid and to tell the LLM
    what to look for. The two cannot import each other (pxr), so a drift means
    the prompt lies about the scene and the grid pitch no longer fits the balls
    - exactly the mismatch that made a run hunt for 14 mm balls the cup never
    held.
    """
    tree = ast.parse((_SCRIPTS / "general_assets.py").read_text())
    make_ball = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "make_ball"
    )
    authored = None
    a = make_ball.args
    # ``make_ball`` is keyword-only after ``path``, so its defaults live in
    # kw_defaults (aligned to kwonlyargs) rather than defaults.
    pairs = list(zip(a.args, a.defaults, strict=False)) + list(
        zip(a.kwonlyargs, a.kw_defaults, strict=False)
    )
    for arg, default in pairs:
        if arg.arg == "radius" and isinstance(default, ast.Constant):
            authored = float(default.value)
    assert authored is not None

    geo = _exec_runner_geometry()
    assert geo.WaterSpec().radius == authored
    # The grid must stay loose enough that parcels never interpenetrate at spawn.
    assert geo.WaterSpec().spacing > 2.0 * authored


def test_water_ball_authors_its_collider_off_the_rigid_body() -> None:
    """A water parcel needs collision geometry on a DIFFERENT prim than its body.

    USD Physics forbids ``PhysicsCollisionAPI`` on the same prim as
    ``PhysicsRigidBodyAPI`` and PhysX enforces that quietly: it builds a
    colliderless point mass. Every parcel then fell straight through the cup, the
    table and the floor - the end-of-episode census of one run read ``z =
    -28875 m`` for all 24 of them - so four pour attempts were being tuned for
    tilt geometry while the cup had actually never held anything. The cup and the
    bowl were already written the right way (colliders on child prims); an edit
    that folds the ball back into one prim re-creates the empty-cup bug.
    """
    tree = ast.parse((_SCRIPTS / "general_assets.py").read_text())
    make_ball = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "make_ball"
    )

    # Which prim path each local variable refers to, so an Apply() call can be
    # traced back to the /water_ball/... path it touches.
    path_of: dict[str, str] = {}
    for stmt in ast.walk(make_ball):
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            paths = [
                node.value
                for node in ast.walk(stmt.value)
                if isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and node.value.startswith("/")
            ]
            if paths:
                path_of[stmt.targets[0].id] = paths[0]

    def prim_of(expr: str) -> str:
        return path_of.get(expr.split(".")[0], expr)

    bodies: set[str] = set()
    colliders: set[str] = set()
    for node in ast.walk(make_ball):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        func = ast.unparse(node.func)
        target = prim_of(ast.unparse(node.args[0]))
        if func.endswith("CollisionAPI.Apply") or func == "_static_collider":
            colliders.add(target)
        elif func.endswith("RigidBodyAPI.Apply") or func == "_rigid_body":
            bodies.add(target)

    assert bodies and colliders, f"{bodies=}{colliders=}"
    assert not (bodies & colliders), (
        f"a rigid body cannot carry its own collider: {bodies & colliders}"
    )
    # And the collider must live INSIDE the body's subtree, or PhysX would
    # assemble it as a separate static prop instead of the parcel's shape.
    assert any(c == b + "/" or c.startswith(b + "/") for b in bodies for c in colliders), (
        f"{bodies=} {colliders=}"
    )


def test_water_parcels_are_lubricated_against_the_cup() -> None:
    """The cup needs TWO opposite surfaces, and a spawn grid clear of both.

    Sliding starts once the axis passes ``atan(mu)`` below horizontal and PhysX
    averages the two sides of a contact. Parcels on the bare 0.5 wall therefore
    need a readback past 2.03 rad - and past ~1.6-1.9 rad the pinch gives up and
    the cup levers out of the jaws (three runs lost it that way, the gap
    collapsing from ~35 mm to ~16 mm). ``make_cup`` therefore splits the
    surfaces: the structural wall stays at PhysX's stock 0.5 for the finger pads
    - measured: a rubbery 1.0 wall stops the pads sliding down the barrel into
    the settled pinch, and the cup then walked out at the FIRST 0.2 rad stage -
    while a thin inner liner ring, walls AND floor, stays near frictionless for
    the water, so the parcels ooze at ~1.7 rad instead of 2.03.

    The liner also sets the spawn limit: its face sits at ``liner_r - 0.0025`` =
    19 mm, so a parcel reaching past that spawns INSIDE a collider and gets thrown
    out of the cup by the depenetration solver before step 0.
    """
    tree = ast.parse((_SCRIPTS / "general_assets.py").read_text())

    def fn(name: str) -> ast.FunctionDef:
        return next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)

    def defaults(node: ast.FunctionDef) -> dict[str, float]:
        a = node.args
        pairs = list(zip(a.args, a.defaults, strict=False)) + list(
            zip(a.kwonlyargs, a.kw_defaults, strict=False)
        )
        return {
            arg.arg: float(d.value)
            for arg, d in pairs
            if isinstance(d, ast.Constant) and isinstance(d.value, (int, float))
        }

    cup, ball = fn("make_cup"), fn("make_ball")
    cup_d, ball_d = defaults(cup), defaults(ball)
    # The two surfaces must pull in opposite directions, and the cup must be light.
    assert 0.4 <= cup_d["grip_friction"] <= 0.6, cup_d["grip_friction"]
    assert 0.0 < cup_d["liner_friction"] <= 0.05, cup_d["liner_friction"]
    assert cup_d["mass"] <= 0.10, cup_d["mass"]
    # The parcel side is a DIFFERENT number since 2026-12-02, and both directions
    # of the trade-off are real. Run13's parcels (friction 0.1, restitution 0.02,
    # no damping) landed on target and then rolled: the final spread was
    # 223 x 583 mm with two parcels 30 cm away. So it has to be high enough to
    # bite on the TABLE. But PhysX averages it against the cup's 0.02 liner on the
    # way out, so it cannot go near the bowl's 0.8 either - that would put 0.41 on
    # the inner wall and turn the pour back into an angle problem.
    assert 0.25 <= ball_d["friction"] <= 0.45, ball_d["friction"]
    assert (ball_d["friction"] + cup_d["liner_friction"]) / 2 <= 0.25, (
        "the liner contact is what the pour slides on - see this test's docstring"
    )
    # A water parcel does not bounce.
    assert ball_d["restitution"] == 0.0, ball_d["restitution"]
    # ...and rolling is the motion friction does not touch at all: USD Physics has
    # no rolling-friction coefficient, so angular damping IS the rolling
    # resistance. Without it a 5 mm sphere crosses the table.
    assert ball_d["angular_damping"] >= 0.8, ball_d["angular_damping"]
    assert ball_d["linear_damping"] > 0.0, ball_d["linear_damping"]

    def keyword(call: ast.Call, name: str) -> ast.expr | None:
        return next((k.value for k in call.keywords if k.arg == name), None)

    rings = [
        n
        for n in ast.walk(cup)
        if isinstance(n, ast.Call)
        and ast.unparse(n.func) in ("_collider_ring", "_collider_cone")
        and keyword(n, "material") is not None
    ]
    # Which rings are built ALWAYS, as opposed to the ones parked behind a guard:
    # a plain ``ast.walk`` cannot tell them apart, and the difference is the point.
    parent_of: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(cup):
        for child in ast.iter_child_nodes(node):
            parent_of[child] = node

    def flare_guarded(call: ast.Call) -> bool:
        node: ast.AST | None = call
        while node is not None and node is not cup:
            if isinstance(node, ast.If) and "flare_r" in ast.unparse(node.test):
                return True
            node = parent_of.get(node)
        return False

    unconditional = [r for r in rings if not flare_guarded(r)]
    assert len(unconditional) == 2, "make_cup must build a wall shell and a liner shell"
    # Anything else must be the opt-in collar, and ONLY reachable through the guard.
    guarded = [r for r in rings if flare_guarded(r)]
    assert all(r.args[7].value == "lip" for r in guarded), [r.args[7].value for r in guarded]
    by_prefix = {r.args[7].value: r for r in unconditional}
    assert set(by_prefix) == {"hit", "lin"}, by_prefix
    # The grip side is a straight barrel the pads can slide down; the water side is a
    # CONE. Folding the liner back into a ring re-creates the run-10 zero: a parcel
    # in a straight bore can only leave once the mouth is turned past horizontal.
    assert ast.unparse(by_prefix["hit"].func) == "_collider_ring"
    assert ast.unparse(by_prefix["lin"].func) == "_collider_cone", (
        "the water side must be a cone - a straight bore needs a ~90 deg tilt"
    )
    assert ast.unparse(keyword(by_prefix["hit"], "material")).startswith("grip")
    assert ast.unparse(keyword(by_prefix["lin"], "material")).startswith("liner")
    # The water must never have to cross the grippy surface: the liner brings its
    # own floor, the structural ring is a wall only.
    assert keyword(by_prefix["hit"], "add_floor").value is False
    assert keyword(by_prefix["lin"], "add_floor") is None

    # ONE diameter, all the way up, and small enough to descend past.
    # The pads separate along the wrist's own y (see the constants block in
    # run_general_task.py), so an UPRIGHT wrist presents them across world y with
    # 40 mm of half-span. Run 15 measured that the settled readback lands 10-15 mm
    # off target along the depth axis, and run 18 caught the depth readout being
    # 16 mm wrong in x - so a barrel wider than ~52 mm means a pad arrives ON the
    # wall whatever the yaw, the descent "stalls" there and every further
    # millimetre walks the cup across the table.
    assert cup_d["h"] >= 0.12, cup_d["h"]
    assert 0.044 <= 2 * cup_d["r_out"] <= 0.054, cup_d["r_out"]
    assert 0.040 - cup_d["r_out"] >= 0.014, "the pads need more clearance than the aim error"
    geo = _exec_runner_geometry()
    # THE PALM SEATS ON THE RIM, AND THAT SEAT IS THE GRIP HEIGHT (runs 16-17).
    # Read out of the stock hand USD, not inferred from a run: the pads hang from
    # 8.8 mm BELOW to 44.9 mm ABOVE the reported z, and the hand BODY's underside -
    # a 63 x 20 mm pad whose long axis reaches 31.6 mm out from the jaw axis, past
    # this cup's 20 mm bore - sits 37.4 mm ABOVE it. A descent onto an upright cup
    # therefore stops when the palm lands on the rim, and run 17 measured precisely
    # that (stall at 0.104 under a 0.137 rim, 33 mm vs the 37 mm the colliders say).
    # Height cannot dodge the seat, only move it, so every gate is written against
    # the seat instead.
    assert geo.PALM_ALONG_PAD / 2.0 > geo.CUP_R_OUT - geo.CUP_WALL, (
        "the whole premise: if the palm's underside could fall entirely inside the "
        "bore it would never meet the rim and this block is stale"
    )
    assert geo.PALM_ACROSS_JAW < 2 * geo.CUP_R_OUT, "the palm would be a second jaw"
    assert abs(geo.GRIP_SEAT_Z - (geo.CUP_RIM_Z - geo.PALM_ABOVE_TIP)) < 1e-4
    assert abs(geo.HELD_ROOT_DROP - (geo.CUP_HEIGHT - geo.PALM_ABOVE_TIP)) < 1e-4
    assert abs(geo.HELD_ROOT_DROP - (geo.GRIP_SEAT_Z - geo.CUP_FOOT_Z)) < 1e-4
    # At the seat, what the pads actually pinch is barrel from the rim down to the
    # fingertips - that collar is the grasp, and it has to be long enough to hold a
    # tilted, water-loaded cup with (not the 7 mm of pad that pokes above the rim).
    assert geo.PALM_ABOVE_TIP + geo.PAD_BELOW_TIP >= 0.035, "too little barrel in the jaws"
    assert geo.PALM_ABOVE_TIP + geo.PAD_BELOW_TIP < geo.CUP_HEIGHT, "past the cup's base"
    # ...and the seat must still be a grip in the air: neither the fingertips nor
    # the palm may be resting on the table when the hand has stopped on the rim.
    assert geo.GRIP_SEAT_Z - geo.PAD_BELOW_TIP > geo.CUP_FOOT_Z
    # The runner's constants and the authored asset are one fact in two files.
    assert abs(geo.CUP_R_OUT - cup_d["r_out"]) < 1e-9, "mirror drifted"
    assert abs(geo.CUP_HEIGHT - cup_d["h"]) < 1e-9, "mirror drifted"
    assert abs(geo.CUP_WALL - cup_d["wall"]) < 1e-9, "mirror drifted"
    assert abs(geo.CUP_FOOT_Z - 0.002) < 1e-9
    assert abs(geo.JAW_SPAN_OPEN - 0.080) < 1e-9, "the finger travel is the aim budget"
    # ...and no flared collar: a lip wider than the barrel is a second, tighter
    # obstacle placed exactly at the height the pads end up at.
    flare_default = next(
        d
        for arg, d in zip(cup.args.kwonlyargs, cup.args.kw_defaults, strict=True)
        if arg.arg == "flare_r"
    )
    assert ast.unparse(flare_default) == "None", ast.unparse(flare_default)

    # THE BORE IS THE POUR, and it is one shape property: a parcel leaves when the
    # rim's lowest point drops below the floor it rests on, which for a wall leaning
    # away from the axis by ``alpha`` happens at ``90 deg - alpha`` with
    # ``tan(alpha) = (r_rim - r_floor) / depth``. Computed here from the authored
    # defaults rather than quoted, because this number is the whole point of the asset.
    bore_floor_z = cup_d["bore_floor_z"]
    bore_r_floor = cup_d["bore_r_floor"]
    bore_r_rim = cup_d["r_out"] - cup_d["wall"] - cup_d["liner_gap"]
    depth = cup_d["h"] - bore_floor_z
    alpha = math.degrees(math.atan((bore_r_rim - bore_r_floor) / depth))
    tilt_needed = 90.0 - alpha
    # Run 10 measured the most this wrist gives under a 95 g cup: pitch readback
    # saturated at -0.46 rad from a dozen postures and heights, i.e. a 64.5 deg cup
    # tilt. A threshold above that is a zero on the score board however good the
    # grasp is - which is exactly what the 23 deg bore (67 deg) produced.
    measured_cap = 64.5
    assert tilt_needed <= 57.0, f"a {tilt_needed:.1f} deg pour is outside the measured reach"
    assert measured_cap - tilt_needed >= 6.0, (
        f"only {measured_cap - tilt_needed:.1f} deg of margin under the {measured_cap} deg cap"
    )
    # ...and the bore still has to be an opening, not a pinhole.
    assert bore_r_rim >= 0.017 and depth >= 0.016, (bore_r_rim, depth)

    water = geo.WaterSpec()
    # The cup and the water are one fact in two files: the parcels are stacked inside
    # the bore the cup was built with, in WORLD z (the cup stands on its 2 mm foot).
    assert abs(water.bore_floor_z - (bore_floor_z + geo.CUP_FOOT_Z)) < 1e-9, "mirror drifted"
    assert abs(water.bore_r_floor - bore_r_floor) < 1e-9, "mirror drifted"
    assert abs(water.bore_r_rim - bore_r_rim) < 1e-9, "mirror drifted"
    # Every parcel must spawn inside the cone AT ITS OWN HEIGHT - the bore narrows
    # going down, so one nominal radius either buries the bottom parcels in the wall
    # or crowds them out of the top.
    parcels = geo._water_positions((0.0, 0.0, geo.CUP_FOOT_Z), water)
    for x, y, z in parcels:
        radius_here = math.hypot(x, y) + water.radius
        assert radius_here <= geo._bore_radius(water, z) + 1e-9, (radius_here, z)
    # And never inside each other.
    assert water.spacing > 2.0 * water.radius
    # A stack that reaches the lip bounces parcels out during the staged lift, long
    # before the pour starts; one that reaches the floor has nothing left to pour.
    # The margin is one parcel RADIUS and not 5 mm (2026-12-02): "put more water in"
    # means a third layer, and with only 19 mm of bore depth the top layer's crown
    # lands ~4.5 mm under the rim however the grid is packed. One radius is still
    # the right test - every parcel is WHOLLY inside the mouth, and the lift holds
    # the cup vertical (grasp yaw 0.096 rad), so nothing can roll out over the lip.
    top = max(z for _x, _y, z in parcels) + water.radius
    assert geo.CUP_RIM_Z - top >= water.radius, "the stack sits at the lip"
    bottom = min(z for _x, _y, z in parcels) - water.radius
    assert bottom >= water.bore_floor_z - 1e-9, "parcels spawn inside the bore floor"


def test_pour_gates_are_reachable_at_the_side_grasp() -> None:
    """The configured gates must bracket the measured horizontal grasp floor."""
    geo = _exec_runner_geometry()
    spec = geo.TASKS["pour"]
    gov = spec.governor
    grip_z = geo.SIDE_GRIP_Z
    cup = next(e for e in spec.entities if e.kind == "cup")
    bowl = next(e for e in spec.entities if e.kind == "bowl")

    # A side grasp, but deliberately NOT exactly -pi/2: the pinning angle sits on
    # the Panda's joint-range boundary (j5 on its +2.897 stop), where the DLS IK
    # has an unreachable twin branch that reads 0.3-0.5 rad of roll short -
    # measured with scripts/probe_reach.py. At -1.40 j6 reads back ON its 3.753
    # stop and the first burst lands in that branch (run4/run5 read back
    # identically with the aside stage reversed in y), so the angle moved out to
    # -1.25: a 2-pass sweep of -1.40/-1.35/-1.30/-1.25/-1.20 converges on every
    # pitch except -1.40, whose first pass misses by 13 mm and 0.27 rad.
    # 18 deg of slack keeps the pads on world y and the grip on the body.
    assert abs(spec.grasp_pitch + 1.25) < 1e-9
    assert abs(abs(spec.grasp_pitch) - math.pi / 2) <= 0.35, "no longer a side grasp"
    # The commanded point is the pad-tip plane itself, so the aim is the cup
    # centre; the small negative is the measured RGB-D centroid bias.
    assert abs(geo.SIDE_GRIP_OFFSET_X + 0.010) < 1e-9
    assert spec.grasp_offset == (geo.SIDE_GRIP_OFFSET_X, 0.0)
    # Both props moved 100 mm farther from the base on 2026-11-27; the pair's
    # separation is what the pour geometry is built on, so it must not drift.
    assert abs(cup.pos[0] - 0.540) < 1e-9 and cup.pos[1:] == (0.0, geo.CUP_FOOT_Z)
    assert abs(bowl.pos[0] - 0.720) < 1e-9 and bowl.pos[1:] == (0.0, 0.002)
    assert abs((bowl.pos[0] - cup.pos[0]) - 0.180) < 1e-9
    # The grip's approach direction is unchanged (from the arm side, along +x), so
    # what the mirror buys is the POUR: between level and vertical the mouth points
    # +x and down, which is where the receiver now sits. A literal 0.46/0.64 swap
    # would push the derived window's far edge onto the workspace limit exactly.
    assert cup.pos[0] < bowl.pos[0], "the mouth pours toward +x until it passes vertical"
    assert abs(spec.grasp_height - grip_z) < 1e-4
    for key in ("close_max_z", "close_in_place_max_z", "release_max_z"):
        assert gov[key] >= grip_z, f"{key}={gov[key]} is a gate nobody can reach"
    assert gov["close_max_z"] <= grip_z + 0.03
    assert gov["close_in_place_max_z"] <= grip_z + 0.03
    assert gov["release_max_z"] <= grip_z + 0.05
    assert gov["grip_window"] >= geo.SIDE_HELD_ROOT_DROP, "a real grip never latches"
    assert gov["jaw_window"] >= geo.CUP_HEIGHT / 2.0
    assert grip_z - geo.SIDE_HELD_ROOT_DROP < spec.lift_z < geo.POUR_Z - geo.SIDE_HELD_ROOT_DROP
    assert geo.POUR_Z >= _load_grasp_fsm().TILT_MIN_Z
    assert spec.object_z_max is not None and geo.CUP_RIM_Z < spec.object_z_max < 0.3


def test_the_pour_rolls_the_cup_over_the_rim_from_one_wrist_spot() -> None:
    """The pour is a ROLL: pitch is walled, yaw is not, and the mouth barely moves.

    run11 (2026-12-01) spent 600 of its 1018 steps sweeping pitch. The readback sat
    at -0.51 rad through five commands asked for -0.20 / -0.15 / -0.45 / -0.04 /
    -0.35 (j5 pinned on its +2.897 limit), so the cup never passed ~50 deg of tilt
    and 9 of 13 parcels stayed inside - while the cone needs 60 deg to empty. With
    the grasp pitch held, yaw lays the cup over one-for-one, so the notes send the
    model to 1.35..1.5 rad, which is inside the governor's roll bound. Over that
    window the mouth moves only ``reach (sin 1.5 - sin 1.35)`` along +y, so one wrist
    spot covers the whole pour and the wrist belongs that far -y of the bowl.
    """
    geo = _exec_runner_geometry()
    fsm = _load_grasp_fsm()
    reach = geo.MOUTH_REACH
    assert abs(reach - (geo.CUP_RIM_Z - geo.SIDE_GRIP_Z)) < 1e-6
    span = reach * (math.sin(geo.POUR_YAW_END) - math.sin(geo.POUR_YAW_START))
    band = 2 * geo.BOWL_R_RIM - span
    assert band >= 0.05, f"only {band * 1e3:.0f} mm of wrist placement covers the band"
    # The window has to sit inside the governor's own yaw bound, in steps it allows,
    # or the prompt would ask for a move its own pre-check refuses.
    assert geo.POUR_YAW_END <= fsm.YAW_LIMIT - 0.05
    # ...and the bound itself is a policy number, not a joint stop: j7 has +-2.897,
    # and pi/2 (the square-grasp quarter turn) left the window's end 0.07 rad from a
    # stop that a 0.25 rad step cannot approach.
    assert 1.6 < fsm.YAW_LIMIT < 2.897, "the roll bound has to be the policy value"
    assert fsm.YAW_LIMIT - geo.POUR_YAW_END >= 0.10, "the last step has nowhere to land"
    # The FIRST step must clear the emptying angle, not land on it: readback lag alone
    # is 0.01 rad (~0.6 deg) and the tilt model is only good to a few degrees (handoff
    # 29 - the bench empties 9 parcels at 50 deg, run11 emptied 4 at a reconstructed
    # 50.6 deg), so a start sitting 0.2 deg over the threshold is a step that can do
    # nothing visible, after which the model abandons the roll exactly as it did in
    # run11. Keep 3 deg of slack, and say so in the notes the model reads.
    assert geo.POUR_START_TILT >= geo.POUR_MIN_TILT + 3
    # ...but the margin now lives in the CONSTANTS, not in the prompt. Quoting
    # "64 deg" handed the model a target to hit instead of a result to look for, so
    # the prompt asks it to judge the pour by what leaves the mouth.
    assert f"{geo.POUR_START_TILT} deg" not in geo.POUR_NOTES
    assert abs(geo.POUR_ROLL_STEP - fsm.HELD_YAW_STEP) < 1e-9
    assert geo.POUR_PITCH_MAX_TILT < geo.POUR_MIN_TILT, (
        "the prompt says pitch cannot reach the pour angle, so it must stay under it"
    )
    # The pour height the notes quote is the governor's own footprint floor: a
    # number that drifted above it would be a refusal, one below it a bowl strike.
    assert f"z {fsm.PROTECTED_MIN_Z:.2f} is the footprint floor" in geo.POUR_NOTES
    # Shortening the cup must not put the lip inside the jaws: the pads reach
    # 44.9 mm above the reported z and the palm's underside 37.4 mm, so the rim
    # has to clear both, or a tilt levers on the lip and pushes the cup out.
    pad_clear = geo.CUP_RIM_Z - (geo.SIDE_GRIP_Z + geo.PAD_ABOVE_TIP)
    palm_clear = geo.CUP_RIM_Z - (geo.SIDE_GRIP_Z + geo.PALM_ABOVE_TIP)
    assert pad_clear >= 0.004, f"the pads bite the lip ({pad_clear * 1e3:.1f} mm above them)"
    assert palm_clear >= 0.005, f"the palm strikes the rim ({palm_clear * 1e3:.1f} mm)"


def test_the_prompt_puts_the_jaw_line_on_the_tilt_axis() -> None:
    """The +x side grasp keeps the jaw line on world y and asks for a STRATEGY.

    run7 (2026-11-27) handed the model ``grasp_pitch=-1.25`` and
    ``grasp_height=0.077``; it asserted both on every call, and when the arm could
    not hold them it spent five hundred steps tuning a constant it had no way to
    evaluate. Neither is knowable from an image on hardware, so the prompt names
    neither: it says how to come at the cup, and the tool derives the numbers.
    """
    geo = _exec_runner_geometry()
    notes = geo.POUR_NOTES
    spec = geo.TASKS["pour"]
    assert "SIDE GRASP" in notes
    assert 'approach="side"' in notes
    for leaked in (
        f"grasp_pitch={spec.grasp_pitch:.2f}",
        f"grasp_height={spec.grasp_height:.3f}",
        "grasp_offset_x",
        "grasp_yaw",
        "pitch=+1.57",
    ):
        assert leaked not in notes, f"a control value leaked back into the prompt: {leaked!r}"
    assert "world +x" in notes
    assert "far-side (+x)" in spec.instruction
    assert "ROLLING the wrist" in spec.instruction
    assert "tilting it with the pitch dim" not in spec.instruction
    assert "THE SEAT" not in notes
    assert "hover aside, rotate" in notes
    # The pour section names the roll and the side the mouth swings to, and says how
    # to tell that the pour is working. It quotes neither the grip window nor the
    # stand-off distance: both were constants measured from THIS cup, and a policy
    # that is handed the answer cannot show you it could find one.
    assert "POUR GEOMETRY (ROLL, NOT PITCH)" in notes
    assert "OVER the bowl" in notes
    for quoted in ("43-49", "59 mm", f"{1000 * geo.MOUTH_REACH:.0f} mm to -y"):
        assert quoted not in notes, f"a measured constant is back in the prompt: {quoted!r}"
    # The window is quoted in radians AND degrees, and both numbers have to track the
    # constants: the start was 1.2 rad (~60 deg) until 2026-12-01, which is the angle
    # the cone starts emptying at, i.e. a first step with no margin at all.
    for quoted in (f"{geo.POUR_YAW_START:.2f} ~", f"{geo.POUR_YAW_END:.2f} ~", "68 deg"):
        assert quoted not in notes, f"the roll target is back in the prompt: {quoted!r}"
    assert "1.2 ~ 60" not in notes
    assert "not drift" in notes
    # The stop condition is graded, not stylistic: the rubric wants MOST of the water
    # in the bowl, so "stop as soon as parcels leave" hands the model a reason to quit
    # one step into the roll with two parcels out - run11's exact failure shape. The
    # prompt now names what to LOOK at and what to do when a settle produces nothing,
    # because a pour that never started and a pour that finished are the same still
    # image from the wrist.
    assert "parcels leaving the mouth into the bowl" in notes
    assert "roll on another 0.15 rad and look again" in notes
    assert "stopping as soon as" not in notes
    for stale in (
        "grasp_pitch=+1.57",
        "wrist comes from the cup's +x side",
        "bowl's arm-ward (-x) side",
        "bowl's NEAR (-x) rim",
        "sits arm-side (-x) of the cup",
        "only past +1.6 down-and--x into the bowl",
        "not 98 mm",
        "own x",
        "yaw=+/-1.57",
        "yaw +/-1.57",
        "UPRIGHT (yaw ~0)",
        "mouth direction is (-sin(pitch)",
        "mouth direction is (sin(pitch), 0, cos(pitch))",
        "bowl must sit at smaller x",
        # The pitch pour came back once already (run11): it must not creep back in.
        "tilting it with the pitch dim",
        "Sweep the pitch POSITIVE",
        "(cos p, 0, -sin p)",
        "bowl's centre",
    ):
        assert stale not in notes, f"the reverted side-grasp claim is back: {stale!r}"
        assert stale not in spec.instruction, stale
    fsm = (_SCRIPTS / "grasp_fsm.py").read_text()
    assert "travel along the HAND's own y" in fsm
    assert "separate along the hand's own x" not in fsm


def test_pour_census_reports_the_configured_grasp_root_drop(capsys: Any) -> None:
    """The side-grasp diagnostic must not reuse the old upright root drop."""
    geo = _exec_runner_geometry()
    spec = geo.TASKS["pour"]
    scene = {
        "cube_2": SimpleNamespace(data=SimpleNamespace(root_pos_w=[[0.64, 0.0, 0.15]])),
        "cube_3": SimpleNamespace(data=SimpleNamespace(root_pos_w=[[0.46, 0.0, 0.002]])),
    }
    for name, _, _ in geo._water_entities(spec):
        scene[name] = SimpleNamespace(data=SimpleNamespace(root_pos_w=[[0.64, 0.0, 0.10]]))
    emb = SimpleNamespace(_env=SimpleNamespace(unwrapped=SimpleNamespace(scene=scene)))

    geo._pour_report(emb, spec)
    side = capsys.readouterr().out
    assert f"in the jaws ~{geo.POUR_Z - geo.SIDE_HELD_ROOT_DROP:.2f}" in side

    legacy = SimpleNamespace(**vars(spec))
    legacy.grasp_pitch = None
    geo._pour_report(emb, legacy)
    upright = capsys.readouterr().out
    assert f"in the jaws ~{geo.POUR_Z - geo.HELD_ROOT_DROP:.2f}" in upright
    # The two grips predict different jaw heights, so a census that reused one
    # drop for both could not satisfy both lines above.
    assert abs(geo.SIDE_HELD_ROOT_DROP - geo.HELD_ROOT_DROP) > 0.01, "the drops converged"


def test_the_census_does_not_count_a_held_cup_as_poured(capsys: Any) -> None:
    """A parcel over the bowl but up at jaw height is in the cup, not in the bowl.

    The 2026-11-27 probe read 14/14 poured while every parcel sat at z~0.16 inside
    the jaws of a cup held above the mouth: the census only ever looked at xy, and a
    pour that never happens would have graded as a clean one.
    """
    geo = _exec_runner_geometry()
    spec = geo.TASKS["pour"]
    parcels = [name for name, _, _ in geo._water_entities(spec)]
    scene = {
        "cube_2": SimpleNamespace(data=SimpleNamespace(root_pos_w=[[0.66, 0.0, 0.14]])),
        "cube_3": SimpleNamespace(data=SimpleNamespace(root_pos_w=[[0.72, 0.0, 0.002]])),
    }
    emb = SimpleNamespace(_env=SimpleNamespace(unwrapped=SimpleNamespace(scene=scene)))

    for name in parcels:  # over the bowl's centre, but still held at jaw height
        scene[name] = SimpleNamespace(data=SimpleNamespace(root_pos_w=[[0.72, 0.0, 0.160]]))
    geo._pour_report(emb, spec)
    held = capsys.readouterr().out
    assert "0 in the bowl" in held
    assert "still above its rim" in held

    for name in parcels:  # the same parcels resting on the bowl's floor
        scene[name] = SimpleNamespace(
            data=SimpleNamespace(
                root_pos_w=[[0.72, 0.0, geo.BOWL_FLOOR_Z + geo.WaterSpec().radius]]
            )
        )
    geo._pour_report(emb, spec)
    poured = capsys.readouterr().out
    assert f"{len(parcels)} in the bowl" in poured
    assert "still above its rim" not in poured


def test_the_bowl_is_a_funnel_and_the_census_reads_that_cavity() -> None:
    """The receiver is a bowl, not a walled plate - and one fact in two files.

    run12 (2026-12-02) poured 13 parcels out of the cup and the census read 0 in
    the bowl. The asset was a 150 mm cylinder with a 32 mm VERTICAL wall, a flat
    4 mm rim and a floor collider 9 mm below the visual base: parcels that came in
    low rolled under the rim, parcels that landed on the rim ledge balanced on it,
    and the ones that made it in bounced off a wall that gives nothing back.

    What makes a bowl a receiver is a shape property, not a size: its inner
    surface must only ever descend toward the axis, so that "landed on the wall"
    and "landed in the bowl" are the same event. That also means the census cannot
    be a disc any more - the radius a parcel can rest at depends on its height.
    """
    tree = ast.parse((_SCRIPTS / "general_assets.py").read_text())
    bowl_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "make_bowl")
    bowl_d = {
        arg.arg: float(d.value)
        for arg, d in zip(bowl_fn.args.kwonlyargs, bowl_fn.args.kw_defaults, strict=True)
        if isinstance(d, ast.Constant) and isinstance(d.value, (int, float))
    }
    r_out, wall = bowl_d["r_out"], bowl_d["wall"]
    r_floor, r_rim = bowl_d["r_base"] - wall, r_out - wall
    # Deep enough to be a bowl rather than a plate (44.5 mm of cavity).
    cavity = bowl_d["depth"] - bowl_d["rim_drop"] - bowl_d["floor"]
    assert cavity >= 0.040, f"a {cavity * 1e3:.0f} mm well is not a bowl"
    # ...and narrow enough at the floor that the wall really is a funnel.
    assert r_floor <= 0.6 * r_rim, (r_floor, r_rim)
    # The lip must slope INWARD: a flat annulus is a 4 mm balance beam over a
    # 150 mm drop, which is where the old bowl's arrivals went.
    assert bowl_d["rim_drop"] > 0.0, "a flat rim is the old failure in disguise"

    # The curve is steepest at the floor and vertical at the rim, by construction.
    def slope(t: float) -> float:
        return (r_rim - r_floor) * 0.5 * math.pi * math.cos(0.5 * math.pi * t)

    assert slope(0.0) >= 5.0 * max(slope(1.0), 1e-12), "the wall has to turn vertical"

    # The visual profile and the collider are built from ONE cavity polyline: a
    # vertical ring (what this replaced) cannot be handed to ``_collider_shell``,
    # so an edit back to a cylinder would have to delete this call.
    profile_calls = [
        n
        for n in ast.walk(bowl_fn)
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "_profile_bowl"
    ]
    assert len(profile_calls) == 1
    shell = next(
        n
        for n in ast.walk(bowl_fn)
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "_collider_shell"
    )
    assert "cavity" in ast.unparse(shell.args[2]), "the collider must follow the cavity"
    floor_side = next(k.value for k in shell.keywords if k.arg == "floor_side")
    assert "cavity[0][0]" in ast.unparse(floor_side), (
        "the floor slab has to cover the cavity's floor circle - 1.35*r leaves "
        "crescent gaps a 5 mm parcel falls straight through"
    )

    # The runner's mirror of that cavity (both files author the same bowl).
    geo = _exec_runner_geometry()
    for name, expected in (
        ("BOWL_R_OUT", r_out),
        ("BOWL_DEPTH", bowl_d["depth"]),
        ("BOWL_WALL", wall),
        ("BOWL_R_BASE", bowl_d["r_base"]),
        ("BOWL_FLOOR_Z", bowl_d["floor"]),
        ("BOWL_RIM_DROP", bowl_d["rim_drop"]),
        ("BOWL_RIM_Z", bowl_d["depth"]),
    ):
        assert abs(getattr(geo, name) - expected) < 1e-9, f"{name} mirror drifted"
    assert abs(geo.BOWL_R_RIM - r_rim) < 1e-9, "mirror drifted"
    assert abs(geo.BOWL_R_FLOOR - r_floor) < 1e-9, "mirror drifted"
    # The runner's radius function has to reproduce the authored curve exactly, or
    # the census draws a cavity the parcels are not standing in.
    assert abs(geo._bowl_inner_radius(geo.BOWL_FLOOR_Z) - r_floor) < 1e-9
    assert abs(geo._bowl_inner_radius(geo.BOWL_RIM_Z - geo.BOWL_RIM_DROP) - r_rim) < 1e-9
    assert abs(geo._bowl_inner_radius(geo.BOWL_RIM_Z) - r_rim) < 1e-9
    for t in (0.2, 0.5, 0.8):
        z = geo.BOWL_FLOOR_Z + t * (geo.BOWL_RIM_Z - geo.BOWL_RIM_DROP - geo.BOWL_FLOOR_Z)
        authored = r_floor + (r_rim - r_floor) * math.sin(0.5 * math.pi * t)
        assert abs(geo._bowl_inner_radius(z) - authored) < 1e-9, (z, t)
    # ...and a wall-resting parcel is inside the bowl, which is the whole reason a
    # single disc had to go.
    assert geo._bowl_inner_radius(0.035) > 0.055


def test_the_bowl_was_widened_and_still_clears_the_cup() -> None:
    """180 mm across, not 150: the landing spread was wider than the old rim.

    run13 sent every parcel out of the cup and the census found 7 in the bowl, 4
    on the table 87-109 mm off centre and 2 further out. A 75 mm rim was never in
    that distribution, so the receiver grew. This test pins the two numbers that
    keep the widening honest: the rim has to reach past the 87 mm mode, and the
    bare table between the two props has to stay wide enough that the wrist's
    pour stand-off never puts a pad on the cup.
    """
    geo = _exec_runner_geometry()
    spec = geo.TASKS["pour"]
    cup_x = next(e for e in spec.entities if e.kind == "cup").pos[0]
    bowl_x = next(e for e in spec.entities if e.kind == "bowl").pos[0]
    assert geo.BOWL_R_RIM >= 0.085, "the rim has to cover the measured landing mode"
    gap = (bowl_x - geo.BOWL_R_OUT) - (cup_x + geo.CUP_R_OUT)
    assert gap >= 0.045, f"only {gap * 1e3:.0f} mm of bare table between the props"
    # A 90 mm rim still does not reach the 109 mm tail on its own - the parcels'
    # damping in ``make_ball`` is what shortens the spread. Widening the bowl alone
    # was never going to be enough, and that is why both changed together.
    assert geo.BOWL_R_RIM < 0.109


def test_the_cup_carries_more_than_one_layer_of_water() -> None:
    """ "Add more water" means a third layer, and the prompt has to say how many.

    The bore is 19 mm deep, so a parcel stack cannot grow indefinitely: two layers
    was 13 parcels (0.85 ml, an eighth of the cavity) and it read as a handful of
    beads on camera. Three layers at the tightest packing that still leaves a
    0.2 mm air gap is 34 parcels / 2.2 ml. The count in the prompt is bound here
    because it is the model's only way to know what it is looking at.
    """
    geo = _exec_runner_geometry()
    water = geo.WaterSpec()
    parcels = geo._water_positions((0.0, 0.0, geo.CUP_FOOT_Z), water)
    assert water.layers == 3
    assert len(parcels) >= 30, len(parcels)
    volume = 4.0 / 3.0 * math.pi * water.radius**3 * len(parcels)
    assert volume >= 2.0e-6, f"only {volume * 1e6:.2f} ml of water"
    # The prompt quotes the count; a drift makes the model hunt for balls that are
    # not there (or ignore ones that are).
    quoted = re.search(r"~(\d+) loose", geo._base_notes(geo.TASKS["pour"]))
    assert quoted, "the prompt no longer states a parcel count"
    assert int(quoted.group(1)) == len(parcels), (quoted.group(1), len(parcels))


def test_the_parcels_carry_their_damping_into_the_spawn() -> None:
    """Damping authored in the USD is not enough - the spawner overwrites it.

    ``RigidBodyPropertiesCfg``'s defaults are 0.0/0.0 and IsaacLab writes them
    onto the rigid body it builds, so a parcel damped only in ``make_ball``
    arrives in the scene undamped and rolls exactly as it did in run13. USD
    Physics has no rolling-friction coefficient at all, so angular damping is the
    only rolling resistance there is; both sides have to carry the number, and
    they have to carry the SAME number.
    """
    tree = ast.parse((_SCRIPTS / "pour_scene.py").read_text())
    hook = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_make_scene_hook"
    )
    assign = next(
        n
        for n in ast.walk(hook)
        if isinstance(n, ast.Assign)
        and any(getattr(t, "id", None) == "parcel_props" for t in n.targets)
    )
    call = assign.value
    assert isinstance(call, ast.Call) and ast.unparse(call.func) == "RigidBodyPropertiesCfg"
    kw = {k.arg: ast.literal_eval(k.value) for k in call.keywords if k.arg}
    assert kw["angular_damping"] >= 0.8, kw
    assert kw["linear_damping"] > 0.0, kw
    # A 5 mm parcel at 30 rad/s rolls 75 mm/s; the cap should stop the runaways,
    # not the pour.
    assert kw["max_angular_velocity"] <= 20.0, kw

    ball = next(
        n
        for n in ast.parse((_SCRIPTS / "general_assets.py").read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "make_ball"
    )
    a = ball.args
    authored = {
        arg.arg: float(d.value)
        for arg, d in zip(a.kwonlyargs, a.kw_defaults, strict=False)
        if isinstance(d, ast.Constant) and isinstance(d.value, (int, float))
    }
    assert kw["angular_damping"] == authored["angular_damping"], "the two sides drifted"
    assert kw["linear_damping"] == authored["linear_damping"], "the two sides drifted"


def test_the_census_reads_the_bowl_cavity_not_a_disc(capsys: Any) -> None:
    """A parcel on the bowl's WALL is poured; one that missed the rim is not."""
    geo = _exec_runner_geometry()
    spec = geo.TASKS["pour"]
    bowl_x = next(e for e in spec.entities if e.kind == "bowl").pos[0]
    parcels = [name for name, _, _ in geo._water_entities(spec)]
    scene = {
        "cube_2": SimpleNamespace(data=SimpleNamespace(root_pos_w=[[0.66, 0.0, 0.14]])),
        "cube_3": SimpleNamespace(data=SimpleNamespace(root_pos_w=[[bowl_x, 0.0, 0.0]])),
    }
    emb = SimpleNamespace(_env=SimpleNamespace(unwrapped=SimpleNamespace(scene=scene)))
    on_wall = [bowl_x + 0.060, 0.0, 0.035]
    # 60 mm out at 35 mm up: past the old 55 mm scoring disc, and well inside the
    # cavity the funnel actually presents there (62 mm).
    assert on_wall[0] - bowl_x > 0.055
    assert (on_wall[0] - bowl_x) < geo._bowl_inner_radius(on_wall[2])

    def put(index: int, pos: list[float]) -> None:
        scene[parcels[index]] = SimpleNamespace(data=SimpleNamespace(root_pos_w=[pos]))

    for i in range(len(parcels)):
        put(i, [0.30, 0.20, 0.0025])  # parked on the table, out of both footprints
    put(0, on_wall)
    geo._pour_report(emb, spec)
    out = capsys.readouterr().out
    assert "1 in the bowl" in out, out
    assert f"{len(parcels) - 1} on the table" in out, out

    # A parcel just past the rim is a spill, however close it looks: the outside
    # of the wall is not the inside of the bowl.
    put(0, [bowl_x + 0.074, 0.0, 0.030])
    geo._pour_report(emb, spec)
    out = capsys.readouterr().out
    assert "0 in the bowl" in out, out
    assert f"{len(parcels)} on the table" in out, out


def test_the_census_measures_heights_in_the_bowls_own_frame(capsys: Any) -> None:
    """run13's seven parcels were reported as "under the bowl" while sitting in it.

    The bowl is a dynamic body: it settles onto the bench with its root at z~-0.004
    (the bench's collision surface is below the world origin), so its cavity comes
    down with it and a parcel resting on its floor reads z=0.007 in WORLD z. The
    census compared that against the authored floor (0.008) and called all seven
    lost - the run looked like a total miss while more than half the water was in
    the bowl. The cavity is authored about the asset's own base, so score there, and
    allow one parcel radius for how deep a 5 mm sphere settles into the slab.
    """
    geo = _exec_runner_geometry()
    spec = geo.TASKS["pour"]
    bowl_x = next(e for e in spec.entities if e.kind == "bowl").pos[0]
    cup_x = next(e for e in spec.entities if e.slot == spec.target_slot).pos[0]
    parcels = [name for name, _, _ in geo._water_entities(spec)]
    radius = spec.water.radius if spec.water is not None else 0.0025
    work = -0.0035  # where a dynamic prop's root settles on this bench
    scene = {
        spec.target_slot: SimpleNamespace(data=SimpleNamespace(root_pos_w=[[cup_x, 0.0, 0.0]])),
        "cube_3": SimpleNamespace(data=SimpleNamespace(root_pos_w=[[bowl_x, 0.0, work]])),
    }
    emb = SimpleNamespace(_env=SimpleNamespace(unwrapped=SimpleNamespace(scene=scene)))

    def put(index: int, pos: list[float]) -> None:
        scene[parcels[index]] = SimpleNamespace(data=SimpleNamespace(root_pos_w=[pos]))

    for i in range(len(parcels)):
        put(i, [0.30, 0.20, 0.0025])

    # Resting on that floor: one radius above the floor PLANE, which is itself
    # lowered with the bowl - the case the world-z test used to throw away.
    put(0, [bowl_x, 0.0, work + geo.BOWL_FLOOR_Z + radius])
    geo._pour_report(emb, spec)
    out = capsys.readouterr().out
    assert "1 in the bowl" in out, out

    # Genuinely underneath it: on the bench, in the bowl's shadow. That is the one
    # case the branch exists for, and a floor thickness (8 mm) still separates it.
    put(0, [bowl_x, 0.0, work + radius])
    geo._pour_report(emb, spec)
    out = capsys.readouterr().out
    assert "0 in the bowl" in out, out
    assert "under the bowl" in out, out


def test_a_pitch_the_wrist_refused_is_named_before_it_is_pressed_again() -> None:
    """run11's 600 wasted steps: the wall must say so, once, in words to act on.

    The readback trailed the last pitch command by 0.32 rad (asked -0.20, reads
    -0.52) with j5 on its limit, and every later command in that direction was
    refused by the JOINTS, not by speed. So the governor refuses the NEXT push and
    names the axis that still has travel.
    """
    import numpy as np

    grasp_fsm = _load_grasp_fsm()
    gov = grasp_fsm.GraspGovernor(
        echo=False, close_max_z=0.115, close_in_place_max_z=0.12, release_max_z=0.13
    )

    def move(start: tuple[float, ...], end: tuple[float, ...], steps: int = 6) -> Any:
        return np.linspace(np.array(start, dtype=float), np.array(end, dtype=float), steps)

    gov._state.holding = True
    gov._state.x, gov._state.y, gov._state.z = 0.66, -0.02, 0.21
    gov._state.pitch = -0.52  # what the wrist actually delivered
    base = (0.66, -0.02, 0.21, 0.71, -0.20, 0.0)  # the last command ended at pitch -0.20

    msg = gov.pre_check(move(base, (0.66, -0.02, 0.21, 0.71, -0.04, 0.0)))
    assert msg is not None, "pressing a walled pitch again must be refused, not played"
    assert "short of the pitch" in msg
    assert "ROLL" in msg and "1.2-1.5" in msg

    # Same posture, rolling instead of pressing: legal.
    assert gov.pre_check(move(base, (0.66, -0.02, 0.21, 0.95, -0.20, 0.0))) is None
    # And so is righting the cup, which moves pitch AWAY from the wall.
    assert gov.pre_check(move(base, (0.66, -0.02, 0.21, 0.71, -0.60, 0.0))) is None


def test_a_release_is_refused_while_the_cup_is_still_rolled() -> None:
    """Height was not the whole story: run13 opened with the cup still 33 deg over.

    The release gate only asked "is the wrist down?", and at step 873 it was: z=0.095,
    under the 0.107 gate. What it never asked was whether the CUP was down - the
    roll had only come back from 1.34 to 0.66 rad, so the rim met the table first,
    the cup rolled 74 mm across it and finished on its side, after a pour that put 7
    of 13 parcels in the bowl. The reference cannot be "yaw 0" either: this grip
    reads yaw ~0.1 with the cup vertical, so the governor has to compare against the
    roll the object was actually GRASPED at.
    """
    import numpy as np

    grasp_fsm = _load_grasp_fsm()
    gov = grasp_fsm.GraspGovernor(
        echo=False, close_max_z=0.092, close_in_place_max_z=0.097, release_max_z=0.107
    )
    state = gov._state
    state.holding = True
    state.x, state.y, state.z = 0.586, -0.021, 0.090
    state.pitch = -1.02
    state.grip_yaw = 0.096  # read with the cup upright, when the jaws closed
    state.yaw = 0.658  # what run13 actually opened at

    def move(start: tuple[float, ...], end: tuple[float, ...], steps: int = 5) -> Any:
        return np.linspace(np.array(start, dtype=float), np.array(end, dtype=float), steps)

    shut = (0.586, -0.021, 0.090, 0.658, -1.02, 0.0)
    opened = (0.586, -0.021, 0.090, 0.658, -1.02, 1.0)
    msg = gov.pre_check(move(shut, opened))
    assert msg is not None, "opening a 0.56 rad rolled cup must be refused"
    assert "rolled" in msg and "posture it was grasped in" in msg
    assert "UNDER" in msg, "the refusal has to say how to hit the target on this rig"

    # ...and the physics-boundary latch rewrites the same action to SHUT, so no
    # command path can slip it through.
    kept, notes = gov.enforce(grasp_fsm.Action(data=np.array(opened, dtype=np.float32)))
    assert notes and "rolled" in notes[0]
    assert float(kept.data[5]) == 0.0, kept.data
    assert gov._state.holding, "a refused open must not disarm the latch"

    # Righted to within the gate: allowed, and the latch disarms on purpose.
    state.yaw = 0.25
    righted = (*shut[:3], 0.25, *shut[4:])
    let_go = (*shut[:3], 0.25, *opened[4:])
    assert gov.pre_check(move(righted, let_go)) is None
    _, notes = gov.enforce(grasp_fsm.Action(data=np.array(let_go, dtype=np.float32)))
    assert not notes and not gov._state.holding


def test_a_gripper_that_stays_shut_is_not_read_as_a_close() -> None:
    """An arm already holding a shut gripper must not be frozen out of the play.

    ``closing`` used to mean "this path ends with the gripper shut", but a
    ``move_to`` interpolates from the remembered setpoint - so once the jaws are
    shut, EVERY later move (a pure tilt, a pure lower, a pure hold) looks like a
    close, and the close-height gate refuses it whenever the latch is not armed.
    Run 18 tilted to 0.75 rad, the tactile test lost the cup (see
    ``test_a_tilted_grip_keeps_the_latch``), and the remaining 375 steps were spent
    being refused three different ways:

        the jaws are shut at z=0.215 ... a close is only allowed at z <= 0.115

    A close has to be a TRANSITION. The rule that stops a descent from shutting on
    the cube's top face still fires on the path that actually closes.
    """
    import numpy as np

    grasp_fsm = _load_grasp_fsm()
    gov = grasp_fsm.GraspGovernor(
        echo=False, close_max_z=0.115, close_in_place_max_z=0.12, release_max_z=0.13
    )

    def move(start: tuple[float, ...], end: tuple[float, ...], steps: int = 5) -> Any:
        return np.linspace(np.array(start, dtype=float), np.array(end, dtype=float), steps)

    shut = (0.48, 0.0, 0.213, 0.0, 0.75, 0.0)
    # The refusals that stranded run 18: already shut, still shut, high in the air.
    assert gov.pre_check(move(shut, (*shut[:4], 1.05, 0.0))) is None, "a tilt was refused"
    assert gov.pre_check(move(shut, (0.48, 0.0, 0.1, 0.0, 0.75, 0.0))) is None, "a lower was"
    # A genuine close in mid-air is still a close.
    msg = gov.pre_check(move((*shut[:5], 1.0), shut))
    assert msg is not None and "close is only allowed" in msg


def test_a_tilted_grip_keeps_the_latch() -> None:
    """A pour is a tilt, and a tilt swings the hanging root out from under the hand.

    The tactile test compared the object's physics root to the readback as if the
    grip were always upright. It is not: the root hangs ``grip_dz`` below the hand
    ALONG THE HAND'S OWN AXIS, so at pitch p it sits ``drop*sin p`` off to the side
    and only ``drop*cos p`` below. For run 18's cup (a 98 mm drop) that is 81 mm of
    "lateral error" at 0.75 rad - past any sane jaw window - so the latch called it
    escaped, dropped the hold flag and handed control to
    ``test_a_gripper_that_stays_shut_is_not_read_as_a_close``'s deadlock, all while
    the cup was demonstrably still in the claws (the gap never moved off 22.8 mm).
    The same fixed baseline mis-reported SLIPPING for any tilt past ~0.4 rad.

    Subtracting the swing the tilt was always going to cause leaves the thing that
    actually matters: the object sliding DOWN the barrel, or a shove off the axis.
    """
    import math

    grasp_fsm = _load_grasp_fsm()
    gov = grasp_fsm.GraspGovernor(
        echo=False,
        jaw_window=0.075,
        grip_window=0.128,
        slip_sag=0.03,
        slip_drift=0.035,
        # These cases are about what the latch does when the body's pose IS
        # available; the default is the rig that has only a gap sensor.
        object_pose=True,
    )
    st = gov._state
    st.x, st.y, st.z, st.pitch = 0.5, 0.0, 0.22, 0.0
    st.fingers = (0.0233, -0.024)  # a real 47 mm body grip
    drop = 0.0976
    gov._cube = (0.5, 0.0, st.z - drop, 0.0)
    _seat(gov)
    assert st.holding and st.grip_dz is not None

    # Pitch to 0.9 rad: the root rides the hand's own axis out and up. Nothing else
    # changes - the grip is perfect - so the latch must stay armed and quiet.
    st.pitch = 0.9
    gov._cube = (
        st.x - drop * math.sin(0.9),
        0.0,
        st.z - drop * math.cos(0.9),
        0.0,
    )
    gov._update_hold()
    assert st.holding, "the tilt swung the latch off a grip that had not changed"
    assert not st.slipping, "the tilt itself read as a slip"

    # Now let it genuinely slide 5 cm down the barrel at the same tilt: caught.
    gov._cube = (gov._cube[0], gov._cube[1], gov._cube[2] - 0.05, 0.0)
    gov._update_hold()
    assert st.slipping, "a 5 cm slide at a held tilt has to be a slip"


def test_a_side_grip_keeps_the_latch_without_false_slip() -> None:
    """A horizontal grasp has a lateral root offset, not a hanging vertical drop."""
    grasp_fsm = _load_grasp_fsm()
    gov = grasp_fsm.GraspGovernor(
        echo=False,
        jaw_window=0.075,
        grip_window=0.128,
        slip_sag=0.03,
        slip_drift=0.035,
        # These cases are about what the latch does when the body's pose IS
        # available; the default is the rig that has only a gap sensor.
        object_pose=True,
    )
    st = gov._state
    st.x, st.y, st.z, st.pitch = 0.36, 0.0, 0.077, math.pi / 2
    st.fingers = (0.0228, -0.0228)
    gov._cube = (0.372, 0.0, 0.005, 0.0)
    _seat(gov)
    assert st.holding and not st.slipping

    # The rigid cup follows the hand upward without changing its relative pose.
    st.z = 0.219
    gov._cube = (0.372, 0.0, 0.147, 0.0)
    gov._update_hold()
    assert st.holding and not st.slipping

    gov._cube = (gov._cube[0], gov._cube[1], gov._cube[2] - 0.05, 0.0)
    gov._update_hold()
    assert st.slipping


def test_the_latch_ignores_an_object_pose_it_was_not_granted() -> None:
    """A gap sensor and a camera are not a motion-capture rig.

    The latch used to compare the object's physics root against the wrist every
    step, which is a strength a simulator has and a cell does not: it catches a cup
    sliding out of the jaws that the gap would still describe as a grip. A policy
    tuned against that signal needs one set of reflexes in here and another in the
    lab, and nothing in the transcript would say so.

    So the pose is opt-in. Without it, "no evidence it left" is not "evidence it is
    gone" - the latch keeps the fingers' verdict, and the image carries the rest.
    """
    fsm = _load_grasp_fsm()

    def held(**kw: Any) -> bool:
        gov = fsm.GraspGovernor(echo=False, **kw)
        gov.set_cube_width_mm(50.0)
        st = gov._state
        st.x, st.y, st.z = 0.50, 0.0, 0.30
        st.fingers = (0.0225, -0.0225)  # 45 mm on a 50 mm cup: a plausible body grip
        gov._cube = (0.62, 0.0, 0.10, 0.0)  # 12 cm across and 20 cm down: nowhere near
        for _ in range(8):
            gov._update_hold()
        return st.holding

    assert fsm.GraspGovernor(echo=False)._object_pose is False, (
        "the default rig cannot read the object's pose, so the default must be off"
    )
    assert held() is True, "a gap-only rig dropped a grip over a pose it cannot see"
    assert held(object_pose=True) is False, "with the pose granted, 12 cm off is not a grip"
    # The pour is the task that has to survive the move to hardware, so it is the one
    # that gives the signal up.
    geo = _exec_runner_geometry()
    assert geo.TASKS["pour"].governor["object_pose"] is False


def _side_grasp_governor(grasp_fsm: Any, width_mm: float = 50.0) -> Any:
    """A governor on the pour cup, mid-close at run14's exact pose."""
    gov = grasp_fsm.GraspGovernor(
        echo=False, jaw_window=0.075, grip_window=0.102, slip_sag=0.03, slip_drift=0.035
    )
    gov.bind(lambda: (0.555, 0.0, 0.0023, 0.0))
    gov.set_cube_width_mm(width_mm)
    return gov


def test_a_close_is_not_a_grip_until_the_pads_reach_the_body() -> None:
    """59.2 mm on a 50 mm cup is 4.6 mm of air per side, and the latch must say so.

    run14 (2026-12-02) closed the side grasp and, ONE step later, read
    ``[0.0296, -0.0296]`` - 26 % of the fingers' 40 mm travel, the pads still a step
    and a half short of the wall. ``_pads_on_something`` only asks "is the gap
    somewhere between shut and open", which is true for the whole closing sweep, so
    the latch armed and the sensor line said HELD. The model lifted on it; the pads
    arrived at the cup while rising, cammed it over toward +y, and 28 of the 34
    parcels ended on the table.

    A seated body grip is NARROWER than the cup (43-49 mm measured), never wider, so
    a gap wider than the measured span by more than a few millimetres cannot arm.
    """
    grasp_fsm = _load_grasp_fsm()
    gov = _side_grasp_governor(grasp_fsm)
    pose = {"eef": [0.5485, -0.001, 0.0708, 0.095, -1.2316, 0.0]}

    gov.sync(Observation(state={**pose, "gripper": [0.0296, -0.0296]}))
    assert gov.state.holding is False, "a gap 9.2 mm wider than the cup armed the latch"
    line = gov.status_lines()[0]
    assert line.startswith("grasp sensor: SEATING"), line
    assert "Do NOT lift" in line and "59.2" in line
    assert "nothing is grasped yet" in line.lower()

    # The pads reach the cup's own 50 mm surface and stay there: now it is a grip, and
    # it stays one even if a noisier width estimate arrives afterwards (arming is the
    # only gate). Seating needs the gap to STOP, not merely to pass through 50 mm.
    for _ in range(8):
        gov.sync(Observation(state={**pose, "gripper": [0.0250, -0.0250]}))
    assert gov.state.holding, "a seated 50 mm grip did not arm"
    gov.set_cube_width_mm(44.0)
    gov.sync(Observation(state={**pose, "gripper": [0.0248, -0.0248]}))
    assert gov.state.holding, "a late width estimate disarmed a real grip"


def test_a_close_that_squeezes_the_cup_out_never_arms() -> None:
    """run15 verbatim: 42.6 -> 35.6 -> 13.5 -> 6.5 mm, all on a 50 mm cup.

    42.6 mm is not a gap a 50 mm body can be sitting in. It is the CHORD at a 13 mm
    offset - ``2*sqrt(25^2-13^2) = 42.3 mm`` - so the pads had closed 7.8 mm arm-side of
    the cup's axis (measured: dx -7.8 mm at the close), and the travelling pads then
    squeezed the cup out sideways while the wrist climbed. Every reading on the way is
    narrower than the body, so no width test can reject them: the width test that
    catches run14 (wider than the body) is blind here. What they do share is that they do
    not STOP - and a seated grip does.
    """
    grasp_fsm = _load_grasp_fsm()
    gov = _side_grasp_governor(grasp_fsm)
    pose = {"eef": [0.5485, -0.001, 0.0708, 0.095, -1.2316, 0.0]}
    lines = []
    for gap in (42.6, 35.6, 13.5, 6.5):
        gov.sync(Observation(state={**pose, "gripper": [gap / 2000.0, -gap / 2000.0]}))
        assert gov.state.holding is False, f"a {gap} mm gap armed the latch"
        lines.append(gov.status_lines()[0])
    assert any("CLOSING" in line for line in lines), "a travelling close read as seated"
    assert any("chord" in line.lower() for line in lines)


def test_a_shut_hand_cannot_rise_inside_the_vessel_footprint() -> None:
    """run14's lift, verbatim - and the recovery it must offer instead.

    Step 604 held (0.5485, -0.001, 0.0708) with the jaws shut at 59.2 mm and the cup
    directly in front of them; the next move was ``z 0.113``. The pre-check only
    refused RISES with the jaws OPEN, so a shut hand with nothing between the pads was
    free to climb the wall - which is what tipped the cup over.
    """
    import numpy as np

    grasp_fsm = _load_grasp_fsm()
    gov = _side_grasp_governor(grasp_fsm)
    gov.sync(
        Observation(
            state={
                "eef": [0.5485, -0.001, 0.0708, 0.095, -1.2316, 0.0],
                "gripper": [0.0296, -0.0296],
            }
        )
    )
    assert not gov.state.holding

    def path_to(target: tuple[float, ...]) -> Any:
        start = np.array([0.5485, -0.001, 0.0708, 0.095, -1.2316, 0.0])
        return np.linspace(start, np.array(target), 6)

    rise = path_to((0.5485, -0.001, 0.113, 0.095, -1.2316, 0.0))
    msg = gov.pre_check(rise)
    assert msg is not None, "a 4 cm rise on an unseated close was allowed"
    assert "RAISES" in msg and "nothing is between the pads yet" in msg
    assert "59.2" in msg and "50.0 mm object" in msg

    # Opening alone does not buy the raise either - an open hand still scrapes the rim.
    opened = rise.copy()
    opened[:, 5] = 1.0
    msg_open = gov.pre_check(opened)
    assert msg_open is not None and "scrape the rim" in msg_open

    # Travelling OUT level at grip height is the way out, and it stays legal.
    out = path_to((0.42, -0.001, 0.0708, 0.095, -1.2316, 0.0))
    assert gov.pre_check(out) is None, "the retreat out of the footprint was refused"


def test_a_slip_that_settles_stops_being_a_slip() -> None:
    """A still object is not a falling one, and the flag has to say so.

    run8 armed the latch with the pads still closing (59.2 mm gap for a 46 mm cup),
    the squeeze seated the cup a few millimetres off that first read, and the sensor
    then reported SLIPPING for ~600 steps while the finger gap held steady at 46 mm.
    The offsets are wrist-relative, so the cure the brief offered - lower the arm to
    re-seat it - could never change them, and the only escape left was to set the cup
    down, which toppled it and ended the trial. Displacement still decides "is it
    between the pads"; only MOTION decides "is it falling".
    """
    import numpy as np

    grasp_fsm = _load_grasp_fsm()
    gov = grasp_fsm.GraspGovernor(
        echo=False,
        jaw_window=0.075,
        grip_window=0.128,
        slip_sag=0.03,
        slip_drift=0.035,
        # These cases are about what the latch does when the body's pose IS
        # available; the default is the rig that has only a gap sensor.
        object_pose=True,
    )
    st = gov._state
    st.x, st.y, st.z, st.pitch = 0.36, 0.0, 0.077, math.pi / 2
    st.fingers = (0.0231, -0.0231)
    gov._cube = (0.372, 0.0, 0.005, 0.0)
    _seat(gov)
    assert st.holding and not st.slipping

    # The cup seats 3 cm lower in the pads and stops there.
    seated = (0.372, 0.0, 0.005 - 0.032, 0.0)
    gov._cube = seated
    gov._update_hold()
    assert st.slipping, "a slide past the threshold in one observation is a slip"

    # It has stopped. Raising is refused while it still reads as moving...
    raise_path = np.tile([0.372, 0.0, 0.077, 0.0, math.pi / 2, 0.0], (5, 1))
    raise_path[:, 2] = np.linspace(0.077, 0.117, 5)
    msg = gov.pre_check(raise_path)
    assert msg is not None and "MOVING in the grip" in msg

    # ...and the same still reading clears it, with no arm motion at all.
    for _ in range(grasp_fsm.SLIP_STILL_STEPS):
        gov._cube = seated
        gov._update_hold()
    assert st.holding and not st.slipping, "a cup that stopped sliding still reads as sliding"
    assert gov.pre_check(raise_path) is None, "the raise stayed refused after the slip settled"

    # A grip that never moves is never a slip, however long it is held.
    for _ in range(4 * grasp_fsm.SLIP_STILL_STEPS):
        gov._cube = seated
        gov._update_hold()
        assert not st.slipping

    """No ``RigidObjectCfg(...)`` in the runner may skip ``prim_path``.

    The water parcels are the only entities the runner constructs from scratch
    (the props reuse the stock cube slots), and IsaacLab's cfg validator
    aborts the whole run when one lacks the required ``prim_path``.
    """
    tree = ast.parse((_SCRIPTS / "pour_scene.py").read_text())
    built = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "RigidObjectCfg"
    ]
    assert built, "expected the runner to build its water entity cfgs"
    for call in built:
        keywords = {kw.arg for kw in call.keywords}
        assert "prim_path" in keywords, ast.unparse(call)[:80]
        assert "spawn" in keywords and "init_state" in keywords


def _exec_runner_geometry() -> SimpleNamespace:
    """Run the data/config slice of run_general_task.py, dependency-free.

    The full runner imports the agent plugin and the governed embodiment, which
    are not installed in this test environment. The parcel naming/positions and
    the prompt text are pure data, so those top-level definitions are sliced out
    by name and exec'd.
    """
    path = _SCRIPTS / "pour_scene.py"
    wanted = {
        # The measured hand geometry block (every gate in TASKS is derived from it).
        "EE_FRAME_TO_HAND",
        "PAD_BELOW_TIP",
        "PAD_ABOVE_TIP",
        "PALM_ABOVE_TIP",
        "PALM_ALONG_PAD",
        "PALM_ACROSS_JAW",
        "JAW_SPAN_OPEN",
        "CUP_R_OUT",
        "CUP_WALL",
        "CUP_FOOT_Z",
        "CUP_HEIGHT",
        "CUP_RIM_Z",
        "GRIP_SEAT_Z",
        "HELD_ROOT_DROP",
        "SIDE_GRIP_Z",
        "SIDE_GRIP_PITCH",
        "SIDE_GRIP_OFFSET_X",
        "SIDE_HELD_ROOT_DROP",
        "MOUTH_REACH",
        "POUR_Z",
        "BOWL_R_OUT",
        "BOWL_DEPTH",
        "BOWL_WALL",
        "BOWL_R_BASE",
        "BOWL_FLOOR_Z",
        "BOWL_RIM_DROP",
        "BOWL_RIM_Z",
        "BOWL_R_FLOOR",
        "BOWL_R_RIM",
        "_bowl_inner_radius",
        "POUR_YAW_START",
        "POUR_YAW_END",
        "POUR_ROLL_STEP",
        "POUR_PITCH_MAX_TILT",
        "POUR_MIN_TILT",
        "POUR_START_TILT",
        "_ROI_MARGIN",
        "EntitySpec",
        "WaterSpec",
        "TaskSpec",
        "_water_positions",
        "_water_entities",
        "_footprint",
        "_bore_radius",
        "_layout",
        "_look_at_ros",
        "_near_camera_rig",
        "_blob_clashes",
        "POUR_NOTES",
        "TASKS",
        "_base_notes",
        "_pour_report",
    }
    allowed_imports = {"__future__", "dataclasses", "math", "pathlib", "typing"}
    tree = ast.parse(path.read_text())

    def import_roots(node: ast.stmt) -> set[str]:
        if isinstance(node, ast.Import):
            return {alias.name.split(".")[0] for alias in node.names}
        if isinstance(node, ast.ImportFrom) and node.module and not node.level:
            return {node.module.split(".")[0]}
        return set()

    def assigned_names(node: ast.stmt) -> set[str]:
        if isinstance(node, ast.Assign):
            return {t.id for t in node.targets if isinstance(t, ast.Name)}
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            return {node.target.id}
        return set()

    body = [
        node
        for node in tree.body
        if (
            isinstance(node, (ast.Import, ast.ImportFrom)) and import_roots(node) <= allowed_imports
        )
        or (isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in wanted)
        or bool(assigned_names(node) & wanted)
    ]
    ns: dict[str, Any] = {}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), ns)
    return SimpleNamespace(**ns)


def test_the_brief_quotes_no_simulated_lag() -> None:
    """A servo constant is not a fact about the world.

    The brief used to tell the model that IK converges at ~4 cm/s, that the readback
    lags ~1 cm so it should ask for 4.2 instead of 4.5, and to aim ~0.1 rad under the
    grasp yaw because "asks land high". Every one of those numbers is a property of
    THIS controller at THIS speed. On a rig that tracks its setpoint they are not
    neutral - they are a bias, applied on purpose, in the wrong direction.

    The closed loops do the compensating: the raise cap is enforced against the
    readback, so a move that lands short simply starts the next one from there, and
    a roll that lands short is re-asked from a fresh readback like any other target.
    """
    geo = _exec_runner_geometry()
    notes = geo._base_notes(geo.TASKS["pour"])
    for stale in ("~4.2", "4 cm/s", "lags ~1 cm", "0.1 UNDER", "aim ~0.1", "ask ~4.2"):
        assert stale not in notes, f"a simulated lag is back in the brief: {stale!r}"


def test_combined_notes_fit_the_agent_character_limit() -> None:
    """An oversized brief kills the run before Isaac even starts.

    ``LLMAgentPolicy`` raises ``ConfigError`` when ``eval_notes`` exceeds 8 KiB,
    which is the FIRST thing the runner does - so a prompt that grows past the
    limit loses the several minutes of GPU boot, not just the config edit. The
    base brief and the task sections are written by hand and concatenated, so
    the only safe guard is to measure the result for every registered task.
    """
    geo = _exec_runner_geometry()
    assert geo.TASKS, "expected at least one registered task"
    for name, spec in geo.TASKS.items():
        n = len(geo._base_notes(spec))
        assert n <= 8 * 1024, f"task {name}: eval_notes is {n} characters (limit 8192)"


_BRIEF_CEILING = 6800


def test_the_brief_keeps_room_to_grow() -> None:
    """The 8 KiB cap is a cliff, not a budget - stay well under it.

    Before 2026-12-03 the pour brief measured 8185 of the 8192 characters the API
    allows: seven characters of slack. Every later edit - one clause, one number -
    turned into a ``ConfigError`` raised before Isaac had booted, i.e. minutes of
    GPU startup lost to a text change. Nothing "protected" the headroom because
    the only test in place asserted the API limit itself.

    The brief was condensed to ~6.6k by deleting what the runtime already says
    (tool descriptions, the governor's refusal texts, the sensor line's own
    wording) rather than any rule. This ceiling pins that result with ~200
    characters of room, so the next edit either fits or has to argue with a test.
    """
    geo = _exec_runner_geometry()
    for name, spec in geo.TASKS.items():
        n = len(geo._base_notes(spec))
        assert n <= _BRIEF_CEILING, (
            f"task {name}: eval_notes is {n} characters (ceiling {_BRIEF_CEILING}); "
            "cut a duplicate instead of raising the ceiling"
        )


def test_pour_budget_phases_fit_the_step_cap() -> None:
    """The phase allowances the brief quotes have to fit the cap it also quotes.

    ``_base_notes`` spells the cap out of ``spec.max_steps`` and lists the per-phase
    costs next to it, but nothing checked one against the other, so they disagreed by
    more than 2x on :main: - a 1300-step plan inside a 600-step episode. The side
    grasp's bill then grew again when the align burst stopped turning inside the
    target column: a real :side_grasp_probe: run spent 318 steps on align and 81 on
    close before the cup was held (v9_servo_nodwell.log, HELD at 0.164 m), and the
    staged lift that follows takes ~130 more - so a 600-step cap ended the episode
    before the tilt ever started.
    """
    geo = _exec_runner_geometry()
    spec = geo.TASKS["pour"]
    budget = next(line for line in geo._base_notes(spec).splitlines() if line.startswith("BUDGET:"))
    allowances = [int(n) for n in re.findall(r"~(\d+)", budget)]
    assert len(allowances) == 4, f"expected four phase allowances in: {budget}"
    assert allowances[0] >= 400, "align+close does not cover a measured side grasp (318 + 81)"
    assert sum(allowances) <= spec.max_steps, f"over-commits the cap: {budget}"


def test_the_yaw_step_budget_matches_what_the_wrist_actually_tracks() -> None:
    """A 0.25 rad roll must be sized at the ~20 steps the wrist needs, not at 5.

    ``move_to`` sizes one chunk as ``max over named dims of (delta / max_step)``, so
    the yaw entry in ``_EEF_MAX_STEP`` IS the claimed per-step yaw speed. At the old
    0.05 rad/step a 0.25 rad turn was played in 5 steps, while the 2026-12-02 probe
    (bare hand, pitch -1.25, x=0.62, z=0.225) needed the full 40-step settle before
    the measured yaw stopped moving - a controller eating ~14% of the remaining yaw
    error per step, which leaves ~48% of a 5-step turn on the table. run17 is that
    arithmetic happening for real: every "readback + 0.25" command advanced the wrist
    0.12 (48%), so the model re-issued from the fresh readback six times and only
    reached 1.15 of the 1.35 rad it had asked for.

    The dim is also the one where the wrist runs out of joint travel before it runs
    out of torque - j5 sits on its +2.897 limit throughout this reach - so a yaw
    target is approached asymptotically and never snapped to. That is a floor on the
    step count, not something more steps can fix.
    """
    cap = float(_EEF_MAX_STEP[3])
    assert cap <= 0.015, f"the yaw cap {cap} rad/step re-introduces the 5-step roll"
    steps = math.ceil(0.25 / cap)
    assert steps >= 15, f"a 0.25 rad roll still gets only {steps} steps"
    # 20 steps of a 0.86/step geometric approach leave ~5% of the turn, which is where
    # a settle reads as "arrived" rather than "still creeping".
    assert 0.86**steps <= 0.10, f"{steps} steps leaves {0.86**steps:.1%} of the turn"


def test_look_at_ros_matches_the_known_camera_convention() -> None:
    """The side-camera helper must agree with Isaac's established ROS rig."""
    geo = _exec_runner_geometry()
    # The shared rig's optical axis is (-sqrt(3)/2, 0, -1/2).
    target = (1.0 - 2.0 * math.sqrt(3) / 2.0, 0.0, 0.4 - 1.0)
    actual = geo._look_at_ros((1.0, 0.0, 0.4), target)
    expected = (-0.61237, -0.61237, 0.35355, 0.35355)
    dot = abs(sum(a * b for a, b in zip(actual, expected, strict=True)))
    assert abs(dot - 1.0) < 1e-5  # the published rig constants are rounded
    assert abs(sum(q * q for q in actual) - 1.0) < 1e-12
    for position, look_at in (
        ((0.0, 0.0, 1.0), (0.0, 0.0, 0.0)),
        ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ):
        try:
            geo._look_at_ros(position, look_at)
        except ValueError:
            pass
        else:
            raise AssertionError("a degenerate look-at must be rejected")


def test_near_camera_is_oblique_and_frames_the_work() -> None:
    """The low close-up avoids the arm's sight line and keeps props/grasp in frame."""
    geo = _exec_runner_geometry()
    spec = geo.TASKS["pour"]
    _roi, centre = geo._layout(spec)
    rig = geo._near_camera_rig(centre)
    eye = np.asarray(rig["pos"])
    assert eye[0] > centre[0] + 0.10 and eye[1] > centre[1] + 0.30
    assert eye[2] < centre[2] + 0.20  # stay below the palm instead of looking onto it
    rotation = quat_xyzw_to_matrix(np.asarray(rig["rot"]))
    forward = rotation[:, 2]
    target = np.asarray((centre[0], centre[1], centre[2] + 0.035))
    expected = target - eye
    assert np.dot(forward, expected / np.linalg.norm(expected)) > 1.0 - 1e-12

    focal = rig["focal_length"] / rig["horizontal_aperture"] * 512.0
    points = [np.asarray(e.pos) for e in spec.entities]
    points += [
        np.asarray((e.pos[0], e.pos[1], e.pos[2] + geo.CUP_HEIGHT))
        for e in spec.entities
        if e.kind == "cup"
    ]
    # The carried cup's travel between the two props, at the heights the lift and the
    # pour use. Derived from the spawns instead of literals: the props moved 100 mm
    # outward on 2026-11-27 and a hand-written list keeps "passing" while framing a
    # region neither prop occupies any more.
    cup_x = next(e for e in spec.entities if e.kind == "cup").pos[0]
    bowl_x = next(e for e in spec.entities if e.kind == "bowl").pos[0]
    points += [
        np.asarray((cup_x + frac * (bowl_x - cup_x), 0.0, z))
        for frac in (0.0, 0.5, 1.0)
        for z in (0.10, 0.16, 0.22, 0.32)
    ]
    for point in points:
        camera = rotation.T @ (point - eye)
        assert camera[2] > rig["clipping_range"][0]
        u = 256.0 + focal * camera[0] / camera[2]
        v = 256.0 + focal * camera[1] / camera[2]
        assert 0.0 < u < 512.0 and 0.0 < v < 512.0, (point, u, v)

    notes = geo._base_notes(spec)
    assert "not base-frame directions" in notes
    assert "watching near_rgb for the held cup" in notes


def test_water_parcels_carry_a_prim_path_per_entity() -> None:
    """IsaacLab rejects a scene entity whose cfg has no ``prim_path``.

    The pour task adds its fake water at run time by setting ``water_NN``
    attributes on ``env_cfg.scene``. ``AssetBaseCfg.prim_path`` is a required
    field, so an entity built without it fails the whole run up front with
    "Missing values detected ... scene.water_00.prim_path" - and the path stem
    has to match the attribute name for the env namespace to resolve it.
    """
    geo = _exec_runner_geometry()
    spec = geo.TaskSpec(
        name="t",
        instruction="i",
        entities=(
            geo.EntitySpec("cube_2", "cup", (0.55, 0.0, 0.002), "cup"),
            geo.EntitySpec("cube_3", "bowl", (0.44, 0.0, 0.002), "bowl"),
        ),
        water=geo.WaterSpec(),
        target_slot="cube_2",
        workspace=(0.42, 0.75, -0.35, 0.35),
        max_steps=1400,
        episode_len_s=75.0,
        lift_z=0.15,
        notes_extra="",
    )
    entities = geo._water_entities(spec)
    # One scene entity per parcel of the default water spec (the count is a tuned
    # knob, so derive it from the geometry instead of pinning a magic number).
    assert len(entities) == len(geo._water_positions((0.55, 0.0, 0.002), spec.water)) > 1
    names = [name for name, _, _ in entities]
    assert len(set(names)) == len(names)
    for name, prim_path, (x, y, z) in entities:
        assert prim_path == f"{{ENV_REGEX_NS}}/{name}"
        # Still stacked where the spec says, above its inner floor and inside the
        # vessel (the cup-height fit is checked against make_cup in the liner test).
        # The bore is a cone, so "inside" is judged at each parcel's own height.
        assert math.hypot(x - 0.55, y) + spec.water.radius <= (
            geo._bore_radius(spec.water, z) + 1e-9
        )
        assert spec.water.z0 - 1e-9 <= z < spec.water.z0 + spec.water.layers * spec.water.spacing


def test_the_pour_task_frames_the_viewport_on_the_action() -> None:
    """The recorded global view used to be Isaac's own - 10 m away.

    Every ``pour_run.mp4`` and every live window opened with the table, the arm
    and both props inside a tenth of the frame, so judging a pour meant first
    scrolling to zoom. The runner now derives a centre for the viewport camera from
    the spawns and dollies it in along its existing sight line. Two things are worth
    a regression line rather than a constant:

    (1) the centre has to be where THIS task's props are - inside the workspace
        the perception windows already agree on, between the cup and the bowl -
        or the closer view is a close-up of scenery;
    (2) it has to reach the embodiment, which is a constructor keyword, not a
        local. A rename there restores the far view and nothing fails.
    """
    geo = _exec_runner_geometry()
    spec = geo.TASKS["pour"]
    _roi, (x, y, z) = geo._layout(spec)
    x0, x1, y0, y1 = spec.workspace
    assert x0 < x < x1 and y0 < y < y1, "framing outside the workspace shows scenery"
    props = {e.pos for e in spec.entities if e.kind in ("cup", "bowl")}
    assert len(props) == 2, props
    assert min(p[0] for p in props) < x < max(p[0] for p in props), (
        "the centre must sit between the vessel and the receiver"
    )
    # At the height the hand works, and never so high that the props leave frame.
    assert 0.0 < z < geo.POUR_Z + 0.05
    # IN, and not so far in that the arm leaves the frame with the table.
    assert 0.05 <= spec.view_zoom < 1.0, spec.view_zoom

    src = (_SCRIPTS / "run_general_task.py").read_text()
    assert "viewport_view=view" in src and "viewport_zoom=view_zoom" in src
    assert "--view-zoom" in src, "the escape hatch is part of the feature"


def test_the_runner_ends_without_waiting_on_the_terminal() -> None:
    """A trial must finish on its own: no verdict prompt, no "press Enter".

    Both were stdin reads at the END of a trial, so an unattended run hung there
    instead of closing - and the MP4s are only encoded by ``close()``, after the
    wait. The verdict prompt is also the wrong place to judge this task: the
    video is the evidence, and Isaac's own success term belongs to the
    stack-cube task. ``--verdict`` keeps a grade recordable without stdin, via
    the Grader protocol, which is exactly what the operator scorer reads; without
    it the run stays ungraded and scores as failure.
    """
    src = (_SCRIPTS / "run_general_task.py").read_text()
    assert 'grader="operator"' not in src
    assert "spin_until_enter" not in src
    assert "--verdict" in src, "the non-interactive grade is part of the feature"


def test_the_layout_is_derived_from_the_spawns() -> None:
    """Moving a prop is ONE edit, and the derived window still obeys the two laws.

    The search window and the viewport centre used to be hand-written beside the
    spawns, so moving the cup meant remembering them: change the spawn alone and
    nothing fails, the run just enumerates the blob through a window edge. A cut
    surface slides the reported centroid toward the window's interior and the servo
    closes on air (run 14, 4 cm off in y). The derivation now owns both, so THIS is
    the test that keeps them honest:

    * every prop keeps its own outer radius plus slack inside the window, on all
      four sides - the cup's footprint counts its water, which sits off the axis;
    * the window still fits the hard clamp ``set_roi`` applies;
    * the centre tracks the props, so an override cannot leave the camera framing
      the table edge;
    * and the bowl's radius really is the authored one, since both laws are written
      in millimetres of that asset.
    """
    import dataclasses

    geo = _exec_runner_geometry()

    tree = ast.parse((_SCRIPTS / "general_assets.py").read_text())
    bowl_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "make_bowl")
    bowl_d = {
        arg.arg: float(d.value)
        for arg, d in zip(bowl_fn.args.kwonlyargs, bowl_fn.args.kw_defaults, strict=True)
        if isinstance(d, ast.Constant) and isinstance(d.value, (int, float))
    }
    assert abs(geo.BOWL_R_OUT - bowl_d["r_out"]) < 1e-9, "mirror drifted"

    spec = geo.TASKS["pour"]
    roi, centre = geo._layout(spec)
    x0, x1, y0, y1 = roi
    for ent in spec.entities:
        reach = geo._footprint(ent.kind, spec.water)
        for edge, distance in (
            (x0, ent.pos[0] - reach),
            (y0, ent.pos[1] - reach),
            (ent.pos[0] + reach, x1),
            (ent.pos[1] + reach, y1),
        ):
            assert edge <= distance - geo._ROI_MARGIN + 1e-9, (
                f"the window clips the {ent.semantic}: edge {edge} against its reach "
                f"{distance} - that blob's centroid slides and the servo aims off it"
            )
    # The footprint is whichever of the barrel and the water spread reaches further.
    # Measured off the parcels that are actually spawned, not off a nominal radius:
    # the bore is a cone now, so "the water's radius" depends on each layer's height
    # and a single number would be a guess dressed as a bound.
    cup = next(e for e in spec.entities if e.kind == "cup")
    water_reach = max(
        math.hypot(x - cup.pos[0], y - cup.pos[1]) + spec.water.radius
        for x, y, _z in geo._water_positions(cup.pos, spec.water)
    )
    footprint = geo._footprint(cup.kind, spec.water)
    assert footprint >= geo.CUP_R_OUT - 1e-9 and footprint >= water_reach - 1e-9
    # A task with no water must not pay for a grid it does not have.
    assert abs(geo._footprint("cup", None) - geo.CUP_R_OUT) < 1e-9
    # ``set_roi`` clamps to the workspace, so the derived window has to live inside it
    # on every side - else the printed layout is not the layout that runs.
    wx0, wx1, wy0, wy1 = spec.workspace
    assert wx0 < x0 and x1 < wx1 and wy0 < y0 and y1 < wy1, (roi, spec.workspace)
    # The shipped layout does not merge the two blobs, in either projection.
    assert not geo._blob_clashes(spec), geo._blob_clashes(spec)
    assert abs(geo._footprint("bowl", None) - geo.BOWL_R_OUT) < 1e-9
    # The slack on top of a prop's own radius is not free to shrink: a 5 mm buffer
    # around a 75 mm bowl is an edge that grazes the surface, and a grazed blob
    # reports a slid centroid. The floor is the buffer the window the runs were
    # actually tuned against left outside the receiver (25 mm) - bound the derivation
    # to that history, not to an aspiration, which would only make the derived window
    # wider than anything the depth camera was ever validated with.
    for ent in spec.entities:
        past = geo._footprint(ent.kind, spec.water)
        assert min(ent.pos[0] - past - x0, x1 - (ent.pos[0] + past)) >= 0.025 - 1e-9, (
            ent.semantic,
            roi,
        )
        assert min(ent.pos[1] - past - y0, y1 - (ent.pos[1] + past)) >= 0.025 - 1e-9, (
            ent.semantic,
            roi,
        )
    assert geo._ROI_MARGIN >= 0.03, geo._ROI_MARGIN

    moved = dataclasses.replace(
        spec,
        entities=tuple(
            dataclasses.replace(e, pos=(0.36, 0.0, e.pos[2])) if e.slot == spec.target_slot else e
            for e in spec.entities
        ),
    )
    roi2, centre2 = geo._layout(moved)
    assert centre2[0] < centre[0], "the framing must follow the props, not the author"
    # The near edge chases the moved cup; the far edge belongs to the receiver and
    # must NOT move just because the vessel did - the window is a union, not a shifted copy.
    assert abs(roi2[1] - x1) < 1e-9, (roi, roi2)
    assert roi2[0] < x0, (roi, roi2)
    assert 0.36 - roi2[0] > footprint - 1e-9, "the moved cup must stay whole"
    # Squeezed back onto the receiver, the derivation says so out loud instead of
    # letting the run find out. Derived off the receiver's own x, not a literal: the
    # props moved 100 mm outward on 2026-11-27 and a hardcoded spot silently stopped
    # overlapping - the test passed for the wrong reason.
    receiver = next(e for e in spec.entities if e.slot != spec.target_slot)
    tight_x = receiver.pos[0] - 0.045
    tight = dataclasses.replace(
        moved,
        entities=tuple(
            dataclasses.replace(e, pos=(tight_x, 0.0, e.pos[2]))
            if e.slot == spec.target_slot
            else e
            for e in moved.entities
        ),
    )
    assert geo._blob_clashes(tight), "an overlapping layout must be reported, not trusted"


# --------------------------------------------------------------------------- #
# The footprint gates must work on a cell, not only on a simulator
# --------------------------------------------------------------------------- #
def _pour_eef_pose() -> Observation:
    """One observation at run14's mid-close pose, jaws part way shut."""
    return Observation(
        state={"eef": [0.5485, -0.001, 0.0708, 0.095, -1.2316, 0.0], "gripper": [0.0296, -0.0296]}
    )


def _path_from_eef_to(target: tuple[float, ...]) -> Any:
    start = np.array([0.5485, -0.001, 0.0708, 0.095, -1.2316, 0.0])
    return np.linspace(start, np.array(target), 6)


def test_the_footprint_gate_runs_without_any_pose_read() -> None:
    """A depth camera and encoders are enough to keep the pads off the body.

    The gate exists because open horizontal pads that descend onto an upright
    vessel strike its rim and lever it over, and because pads inside the footprint
    drag the wall up when they rise. Both questions are geometry: where the body
    stands and how wide it is. A pose read answers them, but it is not the only
    thing that can - a segmented depth image answers them too, and that is what a
    cell has.

    So this is the same test as the run14 one, with the pose read switched OFF and
    the boxes handed in from perception. If it passes, the rule ports; if the gate
    silently disappears when the probe is ``None``, then the cell is being protected
    by a sensor it does not own.
    """
    grasp_fsm = _load_grasp_fsm()
    gov = grasp_fsm.GraspGovernor(
        echo=False, jaw_window=0.075, grip_window=0.102, slip_sag=0.03, slip_drift=0.035
    )
    gov.bind(None)  # a cell: nothing can read the cup's pose
    gov.sync(_pour_eef_pose())
    assert not gov.has_obstacles(), "a rig with no pose read and no blobs has no gate"

    # One blob: the cup, 50 mm across, centred 6.5 mm ahead of the pads.
    gov.observe_footprints([(0.555, 0.0, 0.025, 0.025)])
    assert gov.has_obstacles()

    rise = _path_from_eef_to((0.5485, -0.001, 0.113, 0.095, -1.2316, 0.0))
    msg = gov.pre_check(rise)
    assert msg is not None, "a 4 cm rise through the body was allowed without a pose read"
    assert "RAISES" in msg and "nothing is between the pads yet" in msg

    opened = rise.copy()
    opened[:, 5] = 1.0
    msg_open = gov.pre_check(opened)
    assert msg_open is not None and "scrape the rim" in msg_open

    # And the way out stays legal: level, outward, at grip height.
    out = _path_from_eef_to((0.42, -0.001, 0.0708, 0.095, -1.2316, 0.0))
    assert gov.pre_check(out) is None, "the retreat out of the footprint was refused"


def test_perceived_boxes_beat_a_stale_pose_read() -> None:
    """When both sources exist, the boxes decide - they are the one a cell has.

    A governor that consulted the pose first would pass every cell test on the
    strength of a simulator's answer, and the two paths would then diverge exactly
    where it matters: at the point where the arm has moved and the pose read has
    not been re-derived. Here the pose read says the body is a metre away and the
    boxes say it is under the pads; the box is right.
    """
    grasp_fsm = _load_grasp_fsm()
    gov = grasp_fsm.GraspGovernor(
        echo=False, jaw_window=0.075, grip_window=0.102, slip_sag=0.03, slip_drift=0.035
    )
    gov.bind(lambda: (0.10, 0.90, 0.02, 0.0))  # nowhere near the hand
    gov.set_cube_width_mm(50.0)
    gov.sync(_pour_eef_pose())

    # Without boxes this pose read does not cover the pads, so nothing is refused.
    rise = _path_from_eef_to((0.5485, -0.001, 0.113, 0.095, -1.2316, 0.0))
    assert gov.pre_check(rise) is None

    gov.observe_footprints([(0.555, 0.0, 0.025, 0.025)])
    assert gov.pre_check(rise) is not None, "the perceived body was ignored in favour of a pose"


def test_a_footprint_box_covers_what_one_view_cannot_see() -> None:
    """The box is axis-aligned on purpose, and this is why.

    A single depth view sees the near half of a round body, so its centroid sits
    toward the camera and a radius built on that centroid would be short on the far
    side by exactly the hidden half. The bounding box spans the silhouette, so the
    gate is symmetric about the body even when the centroid is not.

    The pads sit 8 mm off-axis here - inside the box, and outside a disc drawn on
    the visible-surface centroid.
    """
    grasp_fsm = _load_grasp_fsm()
    gov = grasp_fsm.GraspGovernor(
        echo=False, jaw_window=0.075, grip_window=0.102, slip_sag=0.03, slip_drift=0.035
    )
    gov.bind(None)
    # Centroid pulled 4 mm toward -x (the camera side); the body spans 50 mm in x.
    gov.observe_footprints([(0.547, 0.0, 0.025, 0.025)])
    gov.sync(_pour_eef_pose())
    assert gov._footprint_at(0.5595, 0.0) is not None, "the far side of the body lost its gate"
    assert gov._footprint_at(0.60, 0.0) is None, "the gate grew past the body's own box"


def _exec_general_embodiment() -> Any:
    """Exec the runner's ``GeneralEmbodiment`` against a stub base.

    The real module imports the agent plugin and the Isaac scene, neither of which
    is installed here, so the class body is lifted out by name and given a base
    that records what it was asked for.
    """
    tree = ast.parse((_SCRIPTS / "run_general_task.py").read_text())
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "GeneralEmbodiment"
    )

    class _Governor:
        floor_z = 0.0
        state = SimpleNamespace(x=0.5485, y=-0.001)

        def __init__(self) -> None:
            self.width_mm: float | None = None
            self.footprints: list[Any] = []

        def set_cube_width_mm(self, width_mm: float) -> None:
            self.width_mm = float(width_mm)

        def observe_footprints(self, boxes: Any) -> None:
            self.footprints = list(boxes)

        def gap_mm(self) -> float:
            return 50.0

    class _Base:
        def __init__(self) -> None:
            self.governor = _Governor()
            self.last_blobs: list[Any] = []
            self.last_cube_estimate: Any = None
            self.fallback_calls = 0

        def _sync_measured_width(self) -> None:
            self.fallback_calls += 1

    namespace: dict[str, Any] = {"GovernedEmbodiment": _Base, "math": math, "float": float}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), "<runner>", "exec"), namespace)
    return namespace["GeneralEmbodiment"]


def _blob(x: float, y: float, *, size: float = 0.050, bottom_z: float = 0.0) -> Any:
    return SimpleNamespace(
        object=SimpleNamespace(x=x, y=y, size_x=size, size_y=size, size_z=0.120, bottom_z=bottom_z)
    )


def test_the_width_gauge_reads_the_blob_in_the_jaws_not_the_target_label() -> None:
    """Selecting WHICH blob is the last privileged thing this measurement needed.

    The span itself always came from depth, which a cell can do. The selection came
    from the target's true pose, which it cannot - so the one number the latch uses
    to tell a body grip from air was, on hardware, whichever blob happened to lie
    nearest a pose nobody could read.

    Nearest-to-the-wrist is the same question answered with a quantity the cell
    reports. Here the receiver sits nearer the cup's true pose and the cup sits in
    the pads: the gauge must follow the pads.
    """
    cls = _exec_general_embodiment()
    emb = cls()
    emb.last_blobs = [
        _blob(0.60, 0.0, size=0.180),  # the bowl, nearer the old label position
        _blob(0.549, -0.001, size=0.050),  # the cup, between the pads
    ]
    emb._sync_measured_width()
    assert emb.governor.width_mm == 50.0
    assert emb.fallback_calls == 0, "the pose-based fallback was used while a blob was in the jaws"


def test_the_hand_does_not_become_the_width() -> None:
    """The arm is in frame, floating - it must not be measured as the body.

    Depth foreground has no idea what a hand is. The pads hang above the table and
    the table's props sit on it, so a body-height cut separates them without a
    classifier: everything the pads can rake through is resting on the bench.
    """
    cls = _exec_general_embodiment()
    emb = cls()
    emb.last_blobs = [
        _blob(0.5485, -0.001, size=0.090, bottom_z=0.075),  # the hand, in the jaws' own spot
        _blob(0.549, -0.001, size=0.050),  # the cup on the table
    ]
    emb._sync_measured_width()
    assert emb.governor.width_mm == 50.0, "the hand's own silhouette was measured as the body"


def test_the_footprint_boxes_are_grounded_bodies_only() -> None:
    """Same cut for the safety boxes, plus a size floor for the parcels.

    A 5 mm parcel is scenery: the pads cannot rake it over, and a footprint that
    fired on all 34 of them would refuse a legal descent anywhere near the bowl.
    """
    cls = _exec_general_embodiment()
    emb = cls()
    emb.last_blobs = [
        _blob(0.555, 0.0, size=0.050),  # the cup
        _blob(0.700, 0.0, size=0.005),  # a parcel
        _blob(0.5485, -0.001, size=0.090, bottom_z=0.080),  # the hand
    ]
    emb._sync_footprints()
    assert len(emb.governor.footprints) == 1
    _x, _y, hx, _hy = emb.governor.footprints[0]
    assert abs(_x - 0.555) < 1e-9 and abs(hx - 0.025) < 1e-9
