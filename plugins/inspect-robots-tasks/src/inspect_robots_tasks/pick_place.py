"""The r1 block-onto-card task: goals and capabilities, never simulator setup."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from inspect_robots.embodiment import (
    CAMERA_CALIBRATION,
    CARTESIAN_CONTROL,
    EEF_POSE_FEEDBACK,
    METRIC_DEPTH,
    RGB,
)
from inspect_robots.registry import task
from inspect_robots.rubric import Rubric
from inspect_robots.scene import Scene, Target
from inspect_robots.scorer import operator_scorer, success_at_end
from inspect_robots.task import Task

INSTRUCTION = (
    "Pick up the small white block beside the brown cardboard and place it on the "
    "cardboard. The block must end up resting on the card, not on the table, and "
    "the jaws must be open when the episode ends. Approach from above, close the "
    "jaws on the block, lift it clear of the table, carry it over the card, lower "
    "it until it touches, and release it without dragging it off the card."
)

REQUIRED_CAPABILITIES = frozenset(
    {
        RGB,
        METRIC_DEPTH,
        CAMERA_CALIBRATION,
        EEF_POSE_FEEDBACK,
        CARTESIAN_CONTROL,
    }
)
REQUIRED_TOOLS = ("move_to", "sleep", "done", "give_up")

#: The joint-space variant needs no perception/cartesian capabilities beyond the
#: base action/observation contract, so a pure joint-position embodiment (e.g.
#: the ROS R1 arm) is compatible.
JOINT_REQUIRED_CAPABILITIES: frozenset[str] = frozenset()


@task("pick_place")
def pick_place_task(
    *,
    instruction: str = INSTRUCTION,
    scenes: Sequence[Scene] | None = None,
    max_steps: int = 900,
) -> Task:
    """Build ``pick_place`` for any backend declaring the required capabilities.

    The block, card and robot geometry belong to the embodiment; this task only
    states the goal and the success rubric. The scorer reads the embodiment's
    privileged success termination, which the r1 environment raises when the
    measured block centre sits inside the card footprint at card height after
    the jaws have opened.
    """
    trial_scenes = (
        tuple(scenes)
        if scenes is not None
        else (
            Scene(
                id="block-on-card",
                instruction=instruction,
                init_seed=0,
                target=Target("block_on_card"),
                metadata={"objects": ("block", "card"), "block_edge_m": 0.020},
            ),
        )
    )
    return Task(
        name="pick_place",
        scenes=trial_scenes,
        rubrics=(
            Rubric(
                name="block_on_card",
                text=(
                    "Success requires the block to end the episode resting on the "
                    "cardboard: its centre inside the card footprint, its height one "
                    "half-edge above the card top within tolerance, and the jaws open."
                ),
                scorer=success_at_end(),
            ),
        ),
        max_steps=max_steps,
        metadata={
            "required_tools": REQUIRED_TOOLS,
            "objects": ("block", "card"),
            "grading": "automatic",
        },
        required_capabilities=REQUIRED_CAPABILITIES,
    )


@task("pick_place_joint")
def pick_place_joint_task(
    *,
    instruction: str = INSTRUCTION,
    scenes: Sequence[Scene] | None = None,
    max_steps: int = 900,
) -> Task:
    """Joint-space ``pick_place`` for embodiments that cannot perceive.

    Same goal, scene and horizon as :func:`pick_place_task`, but it drops the
    RGB/depth/calibration/end-effector-pose/cartesian capability requirements so
    a pure joint-position embodiment (e.g. the ROS R1 arm) is compatible.

    Such an embodiment cannot raise the privileged ``success`` termination that
    :func:`pick_place_task`'s scorer reads, so this variant is scored from a
    recorded judgement instead (``operator`` scorer). Run it with a grader,
    e.g. ``eval(..., grader="operator")``, to capture that verdict; without one
    the trial scores as a failure.
    """
    base = pick_place_task(instruction=instruction, scenes=scenes, max_steps=max_steps)
    goal = base.task_rubrics[0]
    return replace(
        base,
        name="pick_place_joint",
        rubrics=(replace(goal, scorer=operator_scorer()),),
        metadata={**base.metadata, "grading": "operator"},
        required_capabilities=JOINT_REQUIRED_CAPABILITIES,
    )
