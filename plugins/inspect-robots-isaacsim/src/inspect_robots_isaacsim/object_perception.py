"""Compatibility imports for object perception now owned by the grasping plugin."""

from inspect_robots_grasping.object_perception import (
    BlobEstimate,
    HandleEstimate,
    ObjectEstimate,
    ObjectPerception,
    SensingExtension,
    handle_affordance,
    object_metrics,
)
from inspect_robots_grasping.object_perception import (
    _fit_body_circle as _fit_body_circle,
)
from inspect_robots_grasping.object_perception import (
    _footprint_fill as _footprint_fill,
)

__all__ = [
    "BlobEstimate",
    "HandleEstimate",
    "ObjectEstimate",
    "ObjectPerception",
    "SensingExtension",
    "handle_affordance",
    "object_metrics",
]
