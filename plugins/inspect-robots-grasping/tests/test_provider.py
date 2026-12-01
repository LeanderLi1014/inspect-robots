from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np

from inspect_robots.tools import ToolLibrary
from inspect_robots.types import Observation
from inspect_robots_grasping.provider import build_grasp_tools
from inspect_robots_grasping.rgbd_perception import CameraCalibration


class _Provider:
    def __init__(self) -> None:
        self.depth: np.ndarray | None = np.full((128, 128), 1.0)
        self.depth[44:84, 44:84] = 0.9
        self.calibration: CameraCalibration | None = CameraCalibration(
            fx=500.0,
            fy=500.0,
            cx=64.0,
            cy=64.0,
            rotation=np.diag([1.0, -1.0, -1.0]),
            translation=np.array([0.0, 0.0, 1.0]),
        )
        self.window = (-0.5, 0.5, -0.5, 0.5)

    def metric_depth(self, camera_name: str) -> np.ndarray | None:
        assert camera_name == "wrist"
        return self.depth

    def camera_calibration(
        self, camera_name: str, width: int, height: int
    ) -> CameraCalibration | None:
        assert (camera_name, width, height) == ("wrist", 128, 128)
        return self.calibration

    def set_search_roi(
        self, window: tuple[float, float, float, float]
    ) -> tuple[float, float, float, float] | None:
        x_min, x_max, y_min, y_max = window
        if x_min >= x_max or y_min >= y_max:
            return None
        clamped = (
            max(-0.4, x_min),
            min(0.4, x_max),
            max(-0.4, y_min),
            min(0.4, y_max),
        )
        if clamped[0] >= clamped[1] or clamped[2] >= clamped[3]:
            return None
        self.window = clamped
        return self.window


def _tools(provider: _Provider) -> ToolLibrary:
    return build_grasp_tools(
        provider,
        camera_name="wrist",
        width=128,
        height=128,
        roi=provider.window,
    )


def test_shared_provider_reports_unavailable_depth_without_motion() -> None:
    provider = _Provider()
    provider.depth = None
    result = _tools(provider).execute("servo_grasp", '{"note":"retry"}', Observation())
    assert result.error == "servo_grasp: no metric depth available yet"
    assert result.chunk is None


def test_shared_provider_reports_missing_calibration_and_eef() -> None:
    provider = _Provider()
    tools = _tools(provider)
    observation = Observation()
    result = tools.execute("servo_grasp", '{"note":"grasp"}', observation)
    assert result.error == "servo_grasp: no eef state in the observation"
    assert result.chunk is None

    provider = _Provider()
    provider.calibration = None
    observation = Observation(state={"eef": np.array([0.4, 0.0, 0.2, 0.0, 0.0, 1.0])})
    result = _tools(provider).execute("servo_grasp", '{"note":"grasp"}', observation)
    assert result.error == "servo_grasp: camera calibration unavailable"
    assert result.chunk is None


def test_shared_provider_aligns_without_simulator_and_preserves_gripper() -> None:
    provider = _Provider()
    tools = _tools(provider)
    observation = Observation(state={"eef": np.array([0.4, 0.0, 0.2, 0.0, 0.0, 1.0])})
    arguments = json.dumps({"note": "side grasp", "grasp_pitch": np.pi / 2})
    result = tools.execute("servo_grasp", arguments, observation)
    assert result.error is None
    assert result.chunk is not None
    assert result.target is not None
    assert result.target.shape == (6,)
    assert result.target[4] == np.pi / 2
    assert all(action.data.shape == (6,) for action in result.chunk.actions)
    assert all(action.data[5] == 1.0 for action in result.chunk.actions)


def test_shared_roi_tool_validates_and_updates_existing_perception() -> None:
    provider = _Provider()
    tools = _tools(provider)
    observation = Observation(state={"eef": np.array([0.4, 0.0, 0.2, 0.0, 0.0, 1.0])})
    tools.execute("servo_grasp", '{"note":"grasp"}', observation)

    invalid = tools.execute("set_roi", '{"note":"retry"}', observation)
    assert invalid.error is not None
    assert "need numeric" in invalid.error

    outside = tools.execute(
        "set_roi",
        json.dumps({"x_min": 2.0, "x_max": 3.0, "y_min": 0.0, "y_max": 1.0, "note": "retry"}),
        observation,
    )
    assert outside.error is not None
    assert "collapses outside" in outside.error

    applied = tools.execute(
        "set_roi",
        json.dumps({"x_min": -1.0, "x_max": 1.0, "y_min": -0.2, "y_max": 0.2, "note": "retry"}),
        observation,
    )
    assert applied.error is None
    assert provider.window == (-0.4, 0.4, -0.2, 0.2)
    assert "x -0.400-0.400" in applied.note


def test_shared_roi_before_the_first_grasp_still_narrows_it() -> None:
    """``set_roi`` then ``servo_grasp`` must aim inside the narrowed window.

    The perception is built lazily, on the first ``servo_grasp``, from the roi captured
    when the tools were bound; ``set_roi`` only patched an already-built one, so this
    order silently kept the old window. A real pour run showed it: the model narrowed
    the window to x 0.54-0.74 and the object lines then read the cup at 0.654, but
    ``servo_grasp`` aimed at the merged cup+bowl centroid 0.561 - nine cm short - and
    spent 359 steps hovering beside the cup, after which the model hand-piloted the
    descent and knocked the cup over.
    """
    provider = _Provider()
    provider.depth = np.full((128, 128), 1.0)
    provider.depth[30:50, 20:40] = 0.9  # left object: outside the narrowed window
    provider.depth[30:50, 90:110] = 0.9  # right object: the only one left inside it
    tools = _tools(provider)
    observation = Observation(state={"eef": np.array([0.4, 0.0, 0.2, 0.0, 0.0, 1.0])})

    narrowed = tools.execute(
        "set_roi",
        json.dumps({"x_min": 0.05, "x_max": 0.4, "y_min": -0.4, "y_max": 0.4, "note": "right one"}),
        observation,
    )
    assert narrowed.error is None
    result = tools.execute("servo_grasp", '{"note":"grasp"}', observation)

    assert result.error is None
    assert result.target is not None
    # 0.0668 is the right object alone; the un-narrowed window reads -0.0606 instead.
    assert abs(float(result.target[0]) - 0.0668) < 0.005


def test_grasping_package_has_no_simulator_or_ros_imports() -> None:
    root = Path(__file__).parents[1] / "src"
    forbidden = {"inspect_robots_isaacsim", "pxr", "omni", "rclpy", "rosbridge"}
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            assert not any(name.split(".")[0] in forbidden for name in names)
