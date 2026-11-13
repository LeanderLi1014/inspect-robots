"""Tests for the RGB-D perception layer and the depth display normalisation.

These run on any machine — Isaac Sim is NOT required. They cover the pieces that
decide whether the metric readout the policy trusts is actually correct: the
depth-to-grayscale window, red-cube segmentation, the back-projection maths, and
that the grasp governor merges (rather than overwrites) the depth report.
"""

from __future__ import annotations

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
    _largest_component,
    _open_mask,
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
    for bad in (0.0, 5.0, 500.0):
        governor.set_cube_width_mm(bad)
        assert governor._cube_width_mm == 44.6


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
