"""Tests for the embodiment-neutral pick_place task and its rubric."""

from __future__ import annotations

import numpy as np

from inspect_robots import Action, Observation, StepResult
from inspect_robots.registry import resolve
from inspect_robots.rollout import Record, StepRecord
from inspect_robots_tasks.pick_place import (
    JOINT_REQUIRED_CAPABILITIES,
    REQUIRED_CAPABILITIES,
    REQUIRED_TOOLS,
    pick_place_joint_task,
    pick_place_task,
)


def _record(*, success: bool) -> Record:
    reason = "success" if success else None
    result = StepResult(
        observation=Observation(),
        reward=0.0,
        terminated=True,
        termination_reason=reason,
    )
    step = StepRecord(
        t=0,
        observation=Observation(),
        action=Action(data=np.zeros(6, dtype=np.float32)),
        result=result,
    )
    return Record(
        scene_id="block-on-card",
        epoch=0,
        seed=0,
        steps=[step],
        terminated=True,
        termination_reason=reason,
    )


def test_pick_place_is_neutral_and_automatic() -> None:
    task = pick_place_task()
    assert task.name == "pick_place"
    assert task.max_steps == 900
    assert task.required_capabilities == REQUIRED_CAPABILITIES
    assert task.metadata["required_tools"] == REQUIRED_TOOLS
    assert task.scenes[0].target is not None
    assert task.scenes[0].target.kind == "block_on_card"
    assert tuple(r.name for r in task.task_rubrics) == ("block_on_card",)


def test_rubric_scores_a_success_termination_and_rejects_a_non_success_end() -> None:
    rubric = pick_place_task().task_rubrics[0]
    scorer = rubric.resolve_scorer()
    assert scorer(_record(success=True), None).value is True
    assert scorer(_record(success=False), None).value is False


def test_registry_and_instruction_override() -> None:
    task = resolve("task", "pick_place", instruction="custom pick")
    assert task.scenes[0].instruction == "custom pick"


def test_pick_place_joint_drops_perception_capabilities() -> None:
    task = pick_place_joint_task()
    assert task.name == "pick_place_joint"
    assert task.max_steps == 900
    assert task.required_capabilities == JOINT_REQUIRED_CAPABILITIES == frozenset()
    assert task.metadata["grading"] == "operator"
    assert task.metadata["required_tools"] == REQUIRED_TOOLS
    assert tuple(r.name for r in task.task_rubrics) == ("block_on_card",)
    # A joint-space variant keeps pick_place's scene/target.
    assert task.scenes[0].target is not None
    assert task.scenes[0].target.kind == "block_on_card"


def test_pick_place_joint_scores_from_operator_judgement() -> None:
    scorer = pick_place_joint_task().task_rubrics[0].resolve_scorer()
    assert scorer.name == "operator"

    def judged(verdict: str | None) -> Record:
        return Record(scene_id="block-on-card", epoch=0, seed=0, operator_judgement=verdict)

    assert scorer(judged("y"), None).value is True
    assert scorer(judged("success"), None).value is True
    assert scorer(judged("n"), None).value is False
    assert scorer(judged(None), None).value is False
