"""Compatibility imports for RGB-D perception now owned by the grasping plugin."""

from inspect_robots_grasping.rgbd_perception import (
    CameraCalibration,
    CubeEstimate,
    RgbdPerception,
    cube_mask,
    min_area_rect_angle,
    quat_xyzw_to_matrix,
    red_cube_mask,
    wrap_yaw,
)
from inspect_robots_grasping.rgbd_perception import (
    _components as _components,
)
from inspect_robots_grasping.rgbd_perception import (
    _largest_component as _largest_component,
)
from inspect_robots_grasping.rgbd_perception import (
    _mask_points as _mask_points,
)
from inspect_robots_grasping.rgbd_perception import (
    _open_mask as _open_mask,
)
from inspect_robots_grasping.rgbd_perception import (
    _surface_normals as _surface_normals,
)

__all__ = [
    "CameraCalibration",
    "CubeEstimate",
    "RgbdPerception",
    "cube_mask",
    "min_area_rect_angle",
    "quat_xyzw_to_matrix",
    "red_cube_mask",
    "wrap_yaw",
]
