"""The neutral pouring task: goals and requirements, never simulator setup."""

from __future__ import annotations

from collections.abc import Sequence

from inspect_robots.embodiment import (
    CAMERA_CALIBRATION,
    CARTESIAN_CONTROL,
    EEF_POSE_FEEDBACK,
    GRASP_TOOLS,
    METRIC_DEPTH,
    RGB,
)
from inspect_robots.registry import task
from inspect_robots.rubric import Rubric
from inspect_robots.scene import Scene, Target
from inspect_robots.scorer import operator_scorer
from inspect_robots.task import Task

INSTRUCTION = (
    "Grasp the small white cup by its body and pour its water into the blue bowl. "
    "Use the shared RGB-D grasp tools to locate and align with the cup. Confirm a "
    "stable body grip before lifting. Move over the receiver, tilt the cup until "
    "water leaves its mouth, then right the cup, set it down safely, and open the "
    "jaws. Keep the water in the intended containers and avoid the arm or gripper."
)

REQUIRED_CAPABILITIES = frozenset(
    {
        RGB,
        METRIC_DEPTH,
        CAMERA_CALIBRATION,
        EEF_POSE_FEEDBACK,
        CARTESIAN_CONTROL,
        GRASP_TOOLS,
    }
)
REQUIRED_TOOLS = ("servo_grasp", "set_roi", "move_to", "sleep", "done", "give_up")


@task("pour")
def pour_task(
    *,
    instruction: str = INSTRUCTION,
    scenes: Sequence[Scene] | None = None,
    max_steps: int = 1000,
) -> Task:
    """Build ``pour`` for any backend that explicitly declares the required capabilities.

    The caller supplies initial conditions when it has them. Backends own object
    placement, camera rigs, calibration, reset, and all privileged telemetry.
    """
    trial_scenes = (
        tuple(scenes)
        if scenes is not None
        else (
            Scene(
                id="s1",
                instruction=instruction,
                init_seed=0,
                target=Target("pour_into_container"),
                metadata={"objects": ("cup", "bowl", "water")},
            ),
        )
    )
    return Task(
        name="pour",
        scenes=trial_scenes,
        rubrics=(
            Rubric(
                name="pour_into_container",
                text=(
                    "Success requires the cup to remain intact, most visible water to "
                    "reach the bowl without spills outside the vessels, and the cup to "
                    "be set down safely with the gripper opened."
                ),
                scorer=operator_scorer(name="pour_into_container"),
            ),
        ),
        max_steps=max_steps,
        metadata={
            "required_tools": REQUIRED_TOOLS,
            "objects": ("cup", "bowl", "water"),
            "grading": "operator",
        },
        required_capabilities=REQUIRED_CAPABILITIES,
    )
