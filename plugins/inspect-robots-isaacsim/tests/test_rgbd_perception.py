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
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from inspect_robots.types import Observation
from inspect_robots_isaacsim.embodiment import _metric_depth, _to_depth_image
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
def _held_governor(grasp_fsm: Any) -> Any:
    """A governor latched on a face-to-face grip: 44.6 mm gap, cube in the jaw."""
    governor = grasp_fsm.GraspGovernor(echo=False)
    # The physics root rests ~2 mm below the geometric centre on this rig.
    governor.bind(lambda: (0.50, 0.0, 0.0203, 0.0))
    governor.sync(
        Observation(state={"eef": [0.50, 0.0, 0.020, 0.0, 0.0], "gripper": [0.0223, -0.0223]})
    )
    assert governor.state.holding
    return governor


def test_spawn_height_guess_misreads_a_face_grip_until_measured() -> None:
    grasp_fsm = _load_grasp_fsm()
    governor = _held_governor(grasp_fsm)
    # 2000 * z(root) = 40.6 mm, but the pads span the true 44.6 mm faces.
    assert abs(governor._cube_width_mm - 40.6) < 1e-6
    assert "edges/corners" in governor.status_lines()[0]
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
    msg = gov.pre_check(tilt_path(1.5, 0.10))
    assert msg is not None and "clearance" in msg

    assert gov.pre_check(tilt_path(1.5, 0.30)) is None
    # Sub-tolerance pitch jitter (readback lag) rides through like yaw's does.
    assert gov.pre_check(tilt_path(0.02, 0.30)) is None
    # A legacy 5-D chunk (no pitch column) still vets cleanly.
    legacy = np.tile([0.5, 0.0, 0.30, 0.0, 0.0], (3, 1))
    assert gov.pre_check(legacy) is None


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

    # A path that DOES intend a mid-grip yaw change is still refused.
    rotated = path(0.22, 0.22)
    rotated[:, 3] = np.linspace(0.0, 0.6, len(rotated))
    msg = gov.pre_check(rotated)
    assert msg is not None and "yaw is frozen" in msg

    # ...and so is an intended tilt that would sweep the held cup through the table.
    dipped = path(0.10, 0.10)
    dipped[:, 4] = np.linspace(0.0, 1.2, len(dipped))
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
    assert usd_literals(_SCRIPTS / "run_general_task.py") == expected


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
    assert 0.0 < ball_d["friction"] <= 0.15, ball_d["friction"]

    def keyword(call: ast.Call, name: str) -> ast.expr | None:
        return next((k.value for k in call.keywords if k.arg == name), None)

    rings = [
        n
        for n in ast.walk(cup)
        if isinstance(n, ast.Call)
        and ast.unparse(n.func) == "_collider_ring"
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
    assert len(unconditional) == 2, "make_cup must build a wall ring and a liner ring"
    # Anything else must be the opt-in collar, and ONLY reachable through the guard.
    guarded = [r for r in rings if flare_guarded(r)]
    assert all(r.args[7].value == "lip" for r in guarded), [r.args[7].value for r in guarded]
    by_prefix = {r.args[7].value: r for r in unconditional}
    assert set(by_prefix) == {"hit", "lin"}, by_prefix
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

    liner_r_mid = cup_d["liner_r"]
    liner_face = liner_r_mid - (0.003 + 0.002) / 2.0
    assert abs(liner_face - 0.019) < 1e-9, liner_face
    # The liner keeps its own radius so shrinking the barrel cannot shrink the bore
    # the water is stacked in (that is how the parcel grid survives a slimmer cup).
    assert liner_r_mid < cup_d["r_out"], "the liner would poke out of the wall"

    water = geo.WaterSpec()
    assert water.fill_radius + water.radius <= liner_face, (
        f"parcels spawn inside the liner: {water.fill_radius + water.radius} > {liner_face}"
    )
    # And never inside each other.
    assert water.spacing > 2.0 * water.radius
    # ...and stacked near the RIM, not on the floor: the pour threshold is the
    # climb to the lip, and in a 95 mm beaker the floor stack would need a tilt no
    # pinch survives.
    top_layer = water.z0 + (water.layers - 1) * water.spacing
    assert top_layer < cup_d["h"] - water.radius
    assert water.z0 >= cup_d["h"] / 2.0, f"parcels start at {water.z0} of a {cup_d['h']} m cup"


def test_pour_gates_are_reachable_at_the_palm_seat() -> None:
    """Run 17 held the cup and still lost the run, because the gates were stale.

    Fix Q moved the grip onto a taller barrel; the height gates and the tactile
    windows were written against the OLD 95 mm cup and were never moved with it.
    Two independent dead ends followed, and neither shows up as a bad grasp:

    (1) ``close_max_z = 0.07`` sat BELOW the ~0.10 the palm reaches on a 137 mm
        rim, so the only way the agent could obey it was to keep driving down -
        which is how a cup gets tipped over with y centred to 0.6 mm.
    (2) The 135 mm cup's physics root hangs 98 mm under the reported z when it is
        seated, more than the 80 mm ``grip_window`` allowed, so ``_cube_in_jaw``
        said False, the latch never armed, and ``pre_check`` judged the raise from
        a WORKING 47 mm grip a close on nothing: "the jaws are shut at z=0.100 "
        "along this path, but a close is only allowed at z <= 0.07".

    So every gate is derived from the measured geometry now, and this test is the
    regression line: no gate above the seat may ever be set below it again, and no
    tactile window may be set below the offset it has to cover.
    """
    geo = _exec_runner_geometry()
    spec = geo.TASKS["pour"]
    gov = spec.governor
    seat = geo.GRIP_SEAT_Z

    # The prompt's aim point IS the seat: telling the agent to aim lower is what
    # buys the 1-3 cm of lateral drift that lands a pad on the wall.
    assert abs(spec.grasp_height - seat) < 1e-4
    for key in ("close_max_z", "close_in_place_max_z", "release_max_z"):
        assert gov[key] >= seat, f"{key}={gov[key]} is a gate nobody can reach"
    # ...but each gate is the seat plus a DELIBERATE small margin, not a return to
    # the numbers written for the 95 mm cup (which sat below the new seat).
    assert gov["close_max_z"] <= seat + 0.03 and gov["close_in_place_max_z"] <= seat + 0.03
    assert gov["release_max_z"] <= seat + 0.05

    # Tactile: the windows must cover where the ROOT actually is, not where the
    # blob the cameras report is.
    assert gov["grip_window"] >= geo.HELD_ROOT_DROP, "a real grip never latches"
    # A lying cup is the recovery grip: the root is the BASE, half a cup-length
    # from the axis centre the servo aims at.
    assert gov["jaw_window"] >= geo.CUP_HEIGHT / 2.0
    # And the seated cup still has to read as lifted, while a cup merely seated in
    # the jaws on the table must not.
    assert geo.GRIP_SEAT_Z - geo.HELD_ROOT_DROP < spec.lift_z < geo.POUR_Z - geo.HELD_ROOT_DROP
    # The pour height must clear the tilt gate the notes quote, or the notes tell
    # the agent to do something the governor will refuse.
    assert geo.POUR_Z >= _load_grasp_fsm().TILT_MIN_Z
    # The depth enumeration has to keep a 137 mm cup as a foreground object while
    # still rejecting the wrist column (which starts around 370 mm up).
    assert spec.object_z_max is not None and geo.CUP_RIM_Z < spec.object_z_max < 0.3


def test_the_prompt_puts_the_jaw_line_on_the_tilt_axis() -> None:
    """Seventeen runs were aimed by a sentence that had the wrist's axes swapped.

    The prompt (and the governor comment behind it) claimed the pads separate along
    the hand's OWN x, and told the agent to swing yaw to +/-1.57 so the tilt would
    "rotate about the line joining the contacts". The USD says the opposite: both
    finger joints are declared ``axis=X`` under a ``localRot0`` of +/-90 deg about x,
    which resolves to hand **+y** / **-y**, and their colliders grow outward from an
    inner face at the joint along y. The base quat (1,0,0,0) maps hand y onto world y
    - the axis pitch turns about - so yaw=0 was already the tilt-safe line and the
    quarter turn moved the grip INTO the tilt plane, onto the axis this rig's depth
    readout gets 16 mm wrong (run 18: a pad closed on the rim wall at 10-22 mm).

    The claim lives in prose, so the guard is on the prose: the axis sentence may not
    come back, and the notes must still tell the wrist to stay upright.
    """
    geo = _exec_runner_geometry()
    notes = geo.POUR_NOTES
    spec = geo.TASKS["pour"]
    assert "KEEP YAW AT 0" in notes
    assert "WRIST's own y" in notes
    assert "UPRIGHT (yaw ~0)" in spec.instruction
    for stale in ("own x", "yaw=+/-1.57", "yaw +/-1.57"):
        assert stale not in notes, f"the reverted jaw-line claim is back: {stale!r}"
        assert stale not in spec.instruction, stale
    # The governor's own comment carries the same fact for whoever tunes it next.
    fsm = (_SCRIPTS / "grasp_fsm.py").read_text()
    assert "travel along the HAND's own y" in fsm
    assert "separate along the hand's own x" not in fsm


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
        echo=False, jaw_window=0.075, grip_window=0.128, slip_sag=0.03, slip_drift=0.035
    )
    st = gov._state
    st.x, st.y, st.z, st.pitch = 0.5, 0.0, 0.22, 0.0
    st.fingers = (0.0233, -0.024)  # a real 47 mm body grip
    drop = 0.0976
    gov._cube = (0.5, 0.0, st.z - drop, 0.0)
    gov._update_hold()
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


def test_every_entity_cfg_built_by_the_runner_sets_prim_path() -> None:
    """No ``RigidObjectCfg(...)`` in the runner may skip ``prim_path``.

    The water parcels are the only entities the runner constructs from scratch
    (the props reuse the stock cube slots), and IsaacLab's cfg validator
    aborts the whole run when one lacks the required ``prim_path``.
    """
    tree = ast.parse((_SCRIPTS / "run_general_task.py").read_text())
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
    path = _SCRIPTS / "run_general_task.py"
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
        "POUR_Z",
        "BOWL_R_OUT",
        "_ROI_MARGIN",
        "EntitySpec",
        "WaterSpec",
        "TaskSpec",
        "_water_positions",
        "_water_entities",
        "_footprint",
        "_layout",
        "_blob_clashes",
        "POUR_NOTES",
        "TASKS",
        "_base_notes",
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
        assert math.hypot(x - 0.55, y) <= spec.water.fill_radius + spec.water.radius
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
    # The footprint is whichever of the barrel and the water spread reaches further:
    # today the parcels sit 18 mm off the axis inside a 25 mm barrel, so the cup wins
    # - but the window is authored against the asset's widest claimant, so re-tuning
    # the water grid cannot silently cut the blob it spawns inside.
    cup = next(e for e in spec.entities if e.kind == "cup")
    water_reach = spec.water.fill_radius + spec.water.radius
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
            dataclasses.replace(e, pos=(0.47, 0.0, e.pos[2])) if e.slot == spec.target_slot else e
            for e in spec.entities
        ),
    )
    roi2, centre2 = geo._layout(moved)
    assert centre2[0] > centre[0], "the framing must follow the props, not the author"
    # The near edge chases the cup; the far edge belongs to the receiver and must NOT
    # move just because the vessel did - the window is a union, not a shifted copy.
    assert roi2[0] > x0, (roi, roi2)
    assert abs(roi2[1] - x1) < 1e-9, (roi, roi2)
    assert roi2[0] - 0.47 < -(footprint - 1e-9), "the moved cup must stay whole"
    # Squeezed onto the receiver, the derivation says so out loud instead of letting
    # the run find out: 0.52 leaves 40 mm of overlap between the two footprints.
    tight = dataclasses.replace(
        moved,
        entities=tuple(
            dataclasses.replace(e, pos=(0.52, 0.0, e.pos[2])) if e.slot == spec.target_slot else e
            for e in moved.entities
        ),
    )
    assert geo._blob_clashes(tight), "an overlapping layout must be reported, not trusted"
