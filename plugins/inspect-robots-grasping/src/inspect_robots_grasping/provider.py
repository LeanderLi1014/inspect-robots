"""Minimal embodiment provider contract for shared RGB-D grasp tools."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import numpy.typing as npt

from inspect_robots_grasping.rgbd_perception import CameraCalibration

if TYPE_CHECKING:
    from inspect_robots.tools import ToolLibrary


class GraspProvider(Protocol):
    """Backend operations required by the simulator-independent grasp skill."""

    def metric_depth(self, camera_name: str) -> npt.NDArray[np.float64] | None:
        """Return the latest raw metric depth for a declared depth camera."""
        ...

    def camera_calibration(
        self, camera_name: str, width: int, height: int
    ) -> CameraCalibration | None:
        """Return aligned camera intrinsics and camera-to-base extrinsics."""
        ...

    def set_search_roi(
        self, window: tuple[float, float, float, float]
    ) -> tuple[float, float, float, float] | None:
        """Clamp and apply a base-frame search window, or reject it."""
        ...


def build_grasp_tools(
    provider: GraspProvider,
    *,
    camera_name: str,
    width: int,
    height: int,
    table_z: float = 0.0,
    roi: tuple[float, float, float, float] | None = None,
    z_max: float | None = None,
) -> ToolLibrary:
    """Build ``servo_grasp`` and ``set_roi`` over one backend depth stream."""
    from inspect_robots.tools import ToolLibrary, ToolResult
    from inspect_robots_grasping.grasp_skill import (
        SIDE_PHASE_HOVER,
        ServoGraspSkill,
        servo_grasp_tool,
        set_roi_tool,
    )
    from inspect_robots_grasping.object_perception import ObjectPerception

    # ``roi`` is held here rather than read from the bound argument: the perception is
    # built on the first servo_grasp, and a set_roi that comes before it must still win.
    state: dict[str, Any] = {"perception": None, "skill": None, "roi": roi}

    def run(args: dict[str, Any], observation: Any) -> Any:
        depth = provider.metric_depth(camera_name)
        if depth is None:
            return ToolResult(error="servo_grasp: no metric depth available yet")
        if state["skill"] is None:
            calibration = provider.camera_calibration(camera_name, width, height)
            if calibration is None:
                return ToolResult(error="servo_grasp: camera calibration unavailable")
            state["perception"] = ObjectPerception(
                calibration, table_z=table_z, roi=state["roi"], z_max=z_max
            )
            state["skill"] = ServoGraspSkill(state["perception"])
        eef = observation.state.get("eef")
        if eef is None:
            return ToolResult(error="servo_grasp: no eef state in the observation")
        grasp_yaw = args.get("grasp_yaw")
        grasp_pitch = args.get("grasp_pitch")
        return state["skill"].align_burst(
            depth,
            np.asarray(eef, dtype=np.float64),
            args.get("grasp_height"),
            grasp_offset=(
                float(args.get("grasp_offset_x") or 0.0),
                float(args.get("grasp_offset_y") or 0.0),
            ),
            grasp_yaw=None if grasp_yaw is None else float(grasp_yaw),
            grasp_pitch=None if grasp_pitch is None else float(grasp_pitch),
            blob=int(args.get("blob") or 0),
            # The strategy the model may pick; the tilt and height behind it are the
            # skill's (see ``SIDE_GRIP_PITCH``), so nothing numeric crosses this line.
            approach=str(args.get("approach") or "") or None,
            # Set by the skill's own ``auto_continue``, never by the model: the
            # descent and close phases run on the observation their predecessor
            # produced, with no turn in between. Absent means "start a grasp".
            phase=str(args.get("phase") or SIDE_PHASE_HOVER),
        )

    def set_roi_run(args: dict[str, Any], observation: Any) -> Any:
        del observation
        try:
            window = (
                float(args["x_min"]),
                float(args["x_max"]),
                float(args["y_min"]),
                float(args["y_max"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            return ToolResult(error=f"set_roi: need numeric x_min/x_max/y_min/y_max ({exc!r})")
        applied = provider.set_search_roi(window)
        if applied is None:
            return ToolResult(
                error=f"set_roi: {window} collapses outside the reachable workspace; "
                "widen or re-centre it"
            )
        state["roi"] = applied
        if state["perception"] is not None:
            state["perception"].roi = applied
        return ToolResult(
            note=(
                f"set_roi: search window -> x {applied[0]:.3f}-{applied[1]:.3f}, "
                f"y {applied[2]:.3f}-{applied[3]:.3f} m; re-read the object lines"
            )
        )

    return ToolLibrary([servo_grasp_tool(run), set_roi_tool(set_roi_run)])
