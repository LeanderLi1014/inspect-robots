"""The r1 block-onto-card task: goals and capabilities, never simulator setup."""

from __future__ import annotations

from collections.abc import Sequence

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
from inspect_robots.scorer import success_at_end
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
