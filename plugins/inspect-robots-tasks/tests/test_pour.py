from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from inspect_robots import Action, Observation, StepResult
from inspect_robots.compat import assert_compatible, check_compatibility
from inspect_robots.embodiment import EmbodimentInfo
from inspect_robots.errors import CompatibilityError
from inspect_robots.registry import resolve
from inspect_robots.scene import Scene
from inspect_robots.spaces import ActionSemantics, Box, ObservationSpace
from inspect_robots_tasks.pour import REQUIRED_CAPABILITIES, pour_task


class _FakeEmbodiment:
    def __init__(self, capabilities: frozenset[str] = frozenset(REQUIRED_CAPABILITIES)) -> None:
        self.info = EmbodimentInfo(
            name="fake",
            action_space=Box(
                shape=(6,),
                low=np.full(6, -1.0),
                high=np.full(6, 1.0),
                semantics=ActionSemantics(
                    control_mode="eef_abs_pose",
                    rotation_repr="yaw_pitch",
                    gripper="binary",
                    dim_labels=("x", "y", "z", "yaw", "pitch", "gripper"),
                ),
            ),
            observation_space=ObservationSpace(),
            control_hz=10.0,
            capabilities=frozenset(capabilities),
        )
        self.reset_called = False

    def reset(self, scene: Scene, *, seed: int | None = None) -> Observation:
        del scene, seed
        self.reset_called = True
        return Observation()

    def step(self, action: Action) -> StepResult:
        del action
        raise AssertionError("compatibility checks must not move the embodiment")

    def close(self) -> None:
        pass


def test_pour_is_neutral_and_operator_graded() -> None:
    task = pour_task()
    assert task.name == "pour"
    # A side grasp costs ~320 align steps plus ~80 close and ~130 staged lift, so a
    # shorter horizon truncates the episode before the tilt; see pour_scene's BUDGET.
    assert task.max_steps == 1000
    assert task.required_capabilities == REQUIRED_CAPABILITIES
    assert task.metadata["required_tools"][:2] == ("servo_grasp", "set_roi")
    assert task.scenes[0].target is not None
    assert task.scenes[0].target.kind == "pour_into_container"
    assert tuple(r.name for r in task.task_rubrics) == ("pour_into_container",)
    embodiment = _FakeEmbodiment()
    policy = SimpleNamespace(
        info=SimpleNamespace(
            action_space=embodiment.info.action_space,
            observation_space=embodiment.info.observation_space,
            control_hz=10.0,
        )
    )
    assert not check_compatibility(policy, embodiment, task).issues


def test_registry_and_instruction_override() -> None:
    task = resolve("task", "pour", instruction="custom pour")
    assert task.scenes[0].instruction == "custom pour"


def test_missing_capabilities_rejected_before_reset() -> None:
    embodiment = _FakeEmbodiment(frozenset({"rgb"}))
    with pytest.raises(CompatibilityError, match="metric_depth"):
        policy = SimpleNamespace(
            info=SimpleNamespace(
                action_space=embodiment.info.action_space,
                observation_space=embodiment.info.observation_space,
                control_hz=10.0,
            )
        )
        assert_compatible(policy, embodiment, pour_task())
    assert not embodiment.reset_called


def test_task_package_has_no_simulator_dependencies() -> None:
    root = Path(__file__).parents[1] / "src"
    forbidden = {"inspect_robots_isaacsim", "pxr", "rclpy", "rosbridge"}
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            assert not any(name.split(".")[0] in forbidden for name in names)
