"""Tests for the object-agnostic RGB-D perception (no Isaac Sim needed)."""

from __future__ import annotations

import math

import numpy as np

from inspect_robots_isaacsim.object_perception import (
    ObjectPerception,
    _footprint_fill,
    handle_affordance,
    object_metrics,
)
from inspect_robots_isaacsim.rgbd_perception import CameraCalibration


def _box_cloud() -> np.ndarray:
    """A solid 60 x 40 x 100 mm box centred at (0.5, 0, 0.05)."""
    xs = np.arange(0.47, 0.5301, 0.005)
    ys = np.arange(-0.02, 0.0201, 0.005)
    zs = np.arange(0.0, 0.1001, 0.005)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    return np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])


def _cylinder_cloud() -> np.ndarray:
    """A disk-topped cylinder, radius 30 mm, axis at (0.5, 0), height 100 mm."""
    theta = np.linspace(0, 2 * math.pi, 48, endpoint=False)
    radii = np.linspace(0.0, 0.03, 8)
    rr, tt = np.meshgrid(radii, theta, indexing="ij")
    top = np.column_stack(
        [0.5 + (rr * np.cos(tt)).ravel(), (rr * np.sin(tt)).ravel(), np.full(rr.size, 0.10)]
    )
    zs = np.linspace(0.0, 0.10, 10)
    zz, ts = np.meshgrid(zs, theta, indexing="ij")
    side = np.column_stack(
        [0.5 + (0.03 * np.cos(ts)).ravel(), (0.03 * np.sin(ts)).ravel(), zz.ravel()]
    )
    return np.vstack([top, side])


def _top_down_calibration() -> CameraCalibration:
    """Camera at (0.5, 0, 1) looking straight down: depth d -> table z = 1 - d."""
    return CameraCalibration(
        fx=500.0,
        fy=500.0,
        cx=64.0,
        cy=64.0,
        rotation=np.diag([1.0, -1.0, -1.0]),
        translation=np.array([0.5, 0.0, 1.0]),
    )


def _mug_cloud() -> np.ndarray:
    """A mug-like cloud: 45 mm ring wall at (0.5, 0), h 72 mm, + a +x handle bar.

    Mirrors the MuJoCo mug's grasp-relevant geometry: the outer vertical bar
    spans x 0.063-0.0785 (15.5 mm), y +/-7.25 mm (14.5 mm pinch thickness) and
    z 0.0175-0.061 - what the pads should squeeze across.
    """
    theta = np.linspace(0, 2 * math.pi, 60, endpoint=False)
    zs = np.linspace(0.0, 0.072, 12)
    zz, tt = np.meshgrid(zs, theta, indexing="ij")
    side = np.column_stack(
        [0.5 + (0.045 * np.cos(tt)).ravel(), (0.045 * np.sin(tt)).ravel(), zz.ravel()]
    )
    bx = np.linspace(0.063, 0.0785, 4)
    by = np.linspace(-0.00725, 0.00725, 3)
    bz = np.linspace(0.0175, 0.061, 10)
    gx, gy, gz = np.meshgrid(bx, by, bz, indexing="ij")
    bar = np.column_stack([0.5 + gx.ravel(), gy.ravel(), gz.ravel()])
    return np.vstack([side, bar])


def test_object_metrics_reads_a_box() -> None:
    est = object_metrics(_box_cloud(), area_px=1000)
    assert abs(est.x - 0.5) < 1e-6
    assert abs(est.y) < 1e-6
    assert abs(est.z - 0.05) < 1e-6
    assert abs(est.size_x - 0.06) < 1e-6
    assert abs(est.size_y - 0.04) < 1e-6
    assert abs(est.size_z - 0.10) < 1e-6
    assert est.height_m > 0.08
    assert abs(est.yaw) < 0.05
    assert not est.roundish


def test_object_metrics_flags_a_cylinder_as_round() -> None:
    est = object_metrics(_cylinder_cloud(), area_px=1000)
    assert abs(est.x - 0.5) < 0.005
    assert abs(est.y) < 0.005
    assert est.roundish  # disk footprint -> yaw not meaningful
    assert est.height_m > 0.08


def test_footprint_fill_separates_square_from_disk() -> None:
    g = np.arange(0.0, 0.0401, 0.001)
    gx, gy = np.meshgrid(g, g, indexing="ij")
    square = np.column_stack([gx.ravel(), gy.ravel()])
    assert _footprint_fill(square) > 0.95
    disk = square[(square[:, 0] - 0.02) ** 2 + (square[:, 1] - 0.02) ** 2 <= 0.02**2]
    assert 0.7 < _footprint_fill(disk) < 0.85


def test_estimate_segments_depth_foreground() -> None:
    depth = np.full((128, 128), 1.0)  # table at z = 0
    depth[44:84, 44:84] = 0.9  # a protrusion whose top sits at z = 0.1
    est = ObjectPerception(_top_down_calibration(), table_z=0.0).estimate(depth)
    assert est is not None
    assert abs(est.x - 0.5) < 0.01
    assert abs(est.y) < 0.01
    assert abs(est.z - 0.1) < 0.01
    assert est.area_px >= 1000


def test_estimate_returns_none_on_table_only() -> None:
    depth = np.full((128, 128), 1.0)
    assert ObjectPerception(_top_down_calibration()).estimate(depth) is None


def test_roi_excludes_objects_outside_the_window() -> None:
    depth = np.full((128, 128), 1.0)
    depth[44:84, 44:84] = 0.9  # object at x ~ 0.5
    perception = ObjectPerception(_top_down_calibration(), roi=(0.6, 0.7, -0.1, 0.1))
    assert perception.estimate(depth) is None


def test_window_edge_marks_a_cut_centroid() -> None:
    """A search window that slices an object makes its centroid lie.

    The pour run lost the cup this way: narrowing the window to split the cup
    from the bowl moved the reported cup centroid 21 mm, the pads closed on the
    rim instead of the body, and the cup was shoved off the table. Perception
    cannot know the missing pixels, so it flags the reading as untrustworthy.
    """
    depth = np.full((128, 128), 1.0)
    depth[44:84, 44:84] = 0.9  # a blob spanning x 0.464-0.536, y +/-0.036

    whole = ObjectPerception(_top_down_calibration(), roi=(0.40, 0.75, -0.35, 0.35))
    est = whole.estimate(depth)
    assert est is not None and not est.roi_edge

    sliced = ObjectPerception(_top_down_calibration(), roi=(0.48, 0.75, -0.35, 0.35))
    est = sliced.estimate(depth)
    assert est is not None and est.roi_edge
    # The centroid really is dragged toward the window interior, which is the
    # whole point of the flag: the number looks precise and is wrong.
    assert est.x > 0.505
    lines = sliced.lines(depth)
    assert any(line.startswith("cut:") for line in lines)
    assert sum("search-window edge" in line for line in lines) == 1


def test_z_max_drops_the_arm_column_from_the_scene() -> None:
    """A height ceiling separates props from the tall foreground of the arm.

    Top-down, the wrist sits between the props and welds them into one blob -
    which is what pushed the pour run into clipping the cup with a narrower
    window. Table props are short, so ignoring tall foreground removes the arm
    without touching anything graspable.
    """
    depth = np.full((128, 128), 1.0)
    depth[44:84, 44:84] = 0.9  # prop: top z = 0.1, x ~0.464-0.536
    depth[44:84, 90:110] = 0.5  # arm column: z = 0.5, overlapping in y

    both = ObjectPerception(_top_down_calibration(), table_z=0.0)
    assert len(both.scene(depth)) == 2

    props = ObjectPerception(_top_down_calibration(), table_z=0.0, z_max=0.12)
    blobs = props.scene(depth)
    assert len(blobs) == 1
    assert abs(blobs[0].object.x - 0.5) < 0.01
    assert blobs[0].object.height_m < 0.12


def test_colour_hint_can_reject_a_non_matching_blob() -> None:
    depth = np.full((128, 128), 1.0)
    depth[44:84, 44:84] = 0.9
    grey = np.full((128, 128, 3), 90, dtype=np.uint8)  # no red anywhere
    perception = ObjectPerception(_top_down_calibration())
    assert perception.estimate(depth, grey, color="red") is None


def test_lines_readout_and_not_detected() -> None:
    depth = np.full((128, 128), 1.0)
    depth[44:84, 44:84] = 0.9
    perception = ObjectPerception(_top_down_calibration())
    lines = perception.lines(depth)
    assert len(lines) == 2
    assert lines[0].startswith("object: centroid x=")
    assert "RGB-D derived" in lines[0]
    # A solid square blob has no pinchable protrusion (corner guard rejects it).
    assert lines[1].startswith("handle: no protrusion")
    blank = perception.lines(np.full((128, 128), 1.0))
    assert "NOT DETECTED" in blank[0]
    assert len(blank) == 1


def _two_blob_depth() -> np.ndarray:
    """Two disconnected foreground blobs: a big one (~cols 44-73) and a small one.

    The camera looks down from (0.5, 0, 1): the large blob straddles x 0.5 at
    table z 0.1, the small one sits nearer the far edge (larger x) at the same
    height - perception must enumerate BOTH, choose neither.
    """
    depth = np.full((128, 128), 1.0)
    depth[44:84, 44:74] = 0.9
    depth[40:50, 90:100] = 0.9
    return depth


def test_scene_enumerates_every_blob_not_just_the_largest() -> None:
    perception = ObjectPerception(_top_down_calibration(), table_z=0.0)
    blobs = perception.scene(_two_blob_depth())
    assert len(blobs) == 2
    # largest first, and each blob carries its own metrics
    assert blobs[0].object.area_px > blobs[1].object.area_px
    assert abs(blobs[0].object.x - 0.5) < 0.01
    assert blobs[1].object.x > blobs[0].object.x + 0.05
    # blob 0 mirrors onto the single-target attributes for old consumers
    assert perception.last_estimate is blobs[0].object
    assert perception.last_blobs == blobs


def test_scene_stops_at_max_blobs() -> None:
    perception = ObjectPerception(_top_down_calibration(), table_z=0.0, max_blobs=1)
    assert len(perception.scene(_two_blob_depth())) == 1


def test_multi_blob_lines_are_numbered_and_paired() -> None:
    perception = ObjectPerception(_top_down_calibration(), table_z=0.0)
    lines = perception.lines(_two_blob_depth())
    assert len(lines) == 4  # object[0], handle[0], object[1], handle[1]
    assert lines[0].startswith("object[0]:")
    assert lines[1].startswith("handle[0]:")
    assert lines[2].startswith("object[1]:")
    assert lines[3].startswith("handle[1]:")


def test_single_blob_lines_keep_the_historic_labels() -> None:
    depth = np.full((128, 128), 1.0)
    depth[44:84, 44:84] = 0.9
    lines = ObjectPerception(_top_down_calibration(), table_z=0.0).lines(depth)
    assert lines[0].startswith("object: centroid")
    assert lines[1].startswith("handle: ")


def test_mug_blob_pairs_its_handle_subline() -> None:
    # Rasterise the synthetic mug through the top-down camera (u centres on
    # x - 0.5, the camera translation): a solid silhouette in which the bar is
    # welded to the ring wall, so it reads as ONE blob's protrusion - not a
    # rival object - exactly like a real handle in a real depth frame.
    depth = np.full((128, 128), 1.0)
    cloud = _densify(_mug_cloud())
    # densify the bar to ~1 px along the image axes and weld its inner end into
    # the ring wall (bar inner face 0.563 -> body edge ~0.539)
    bx = np.linspace(0.540, 0.5785, 20)
    by = np.linspace(-0.00725, 0.00725, 9)
    bz = np.linspace(0.0175, 0.061, 22)
    gx, gy, gz = np.meshgrid(bx, by, bz, indexing="ij")
    cloud = np.vstack([cloud, np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])])
    # clip z away from the table plane: d -> 0 there would blow the projection up
    d = np.clip(1.0 - cloud[:, 2], 0.05, 0.996)
    u = np.rint(64.0 + (cloud[:, 0] - 0.5) * 500.0 / d).astype(int)
    v = np.rint(64.0 - cloud[:, 1] * 500.0 / d).astype(int)
    for du, dv in ((0, 0), (0, 1), (1, 0), (1, 1)):
        uu, vv = u + du, v + dv
        ok = (uu >= 0) & (uu < 128) & (vv >= 0) & (vv < 128)
        np.minimum.at(depth, (vv[ok], uu[ok]), d[ok])
    perception = ObjectPerception(_top_down_calibration(), table_z=0.0)
    lines = perception.lines(depth)
    assert len(lines) == 2  # one blob: the bar is its protrusion, not a rival object
    assert lines[0].startswith("object: ")
    assert lines[1].startswith("handle: dir +x, bar (")


def _densify(cloud: np.ndarray) -> np.ndarray:
    """Insert midpoints between each point and its two nearest neighbours."""
    offsets = []
    for i in range(len(cloud)):
        d = np.linalg.norm(cloud - cloud[i], axis=1)
        for j in np.argsort(d)[1:3]:
            offsets.append((cloud[i] + cloud[j]) / 2.0)
    return np.vstack([cloud, np.array(offsets)])


def test_handle_affordance_finds_the_bar() -> None:
    h = handle_affordance(_mug_cloud())
    assert h is not None
    assert h.direction_label == "+x"
    assert abs(h.dir_x - 1.0) < 1e-6
    assert abs(h.dir_y) < 1e-6
    assert 0.571 <= h.x <= 0.579  # the outer bar, not the whole handle silhouette
    assert abs(h.y) < 0.002
    assert abs(h.z_low - 0.0175) < 0.005
    assert abs(h.z_high - 0.061) < 0.005
    assert abs(1000.0 * h.pinch_m - 14.5) < 1.5


def test_handle_affordance_none_on_plain_shapes() -> None:
    # A cylinder (no protrusion) and a solid box (corners only) must read None.
    assert handle_affordance(_cylinder_cloud()) is None
    assert handle_affordance(_box_cloud()) is None


def test_handle_affordance_survives_stray_outliers() -> None:
    rng = np.random.default_rng(0)
    cloud = _mug_cloud()
    noise = np.column_stack(
        [
            rng.uniform(0.2, 0.8, 42),
            rng.uniform(-0.15, 0.15, 42),
            rng.uniform(0.0, 0.072, 42),
        ]
    )
    h = handle_affordance(np.vstack([cloud, noise]))  # ~5% scattered stray points
    assert h is not None
    assert h.direction_label == "+x"
    assert abs(h.x - 0.575) < 0.012
    assert h.pinch_m < 0.02
