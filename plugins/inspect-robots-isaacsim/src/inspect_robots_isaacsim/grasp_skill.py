"""An LLM-callable visual-servo grasp skill (general, object-agnostic).

This is the glue between the "LLM as brain" and the "servo as muscle" layers. It
composes the shape-agnostic :class:`ObjectPerception` (where is the object?) with
the :mod:`visual_servo` engine (converge the jaws to it) into one control tool the
language model can call. The LLM reasons about the task and decides WHEN to align
and at what height; this skill does the fast geometric alignment without further
LLM calls inside a burst.

How it closes the loop
----------------------
A tool call reads the CURRENT metric depth, segments the object, and returns a
burst of absolute servo waypoints toward the perceived grasp pose. The framework
plays the burst; the next observation carries fresh perception, so the LLM calling
the tool again corrects any residual error or object motion. One call = one servo
burst; repeated calls = the closed loop. (The metric depth lives in the embodiment,
not in the display-normalised observation image, so the tool's ``run`` is a closure
the embodiment builds over its own metric-depth buffer.)

Scope (honest)
--------------
The skill aligns to the object CENTROID at a chosen height - a sensible default
grasp for a cup body or a block. Picking a force-closure grasp on a genuinely
irregular object is still the LLM's (or a grasp network's) job; this skill executes
whatever pose that reasoning settles on.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from inspect_robots.tools import CONTROL, Tool, ToolResult, ToolRun
from inspect_robots.types import Action, ActionChunk
from inspect_robots_isaacsim.object_perception import ObjectEstimate, ObjectPerception
from inspect_robots_isaacsim.visual_servo import CartesianServo, ServoConfig

Pose = npt.NDArray[np.float64]


def grasp_target(
    est: ObjectEstimate,
    grasp_height: float | None = None,
    *,
    default_yaw: float = 0.0,
    offset: tuple[float, float] = (0.0, 0.0),
    yaw_override: float | None = None,
) -> Pose:
    """A top-down grasp pose ``[x, y, z, yaw]`` from a generic object estimate.

    x/y track the centroid plus an optional ``offset`` (metres, base frame) so the
    LLM can aim at an affordance away from the centroid - e.g. a mug HANDLE that
    sticks out in +x. z is the requested grasp height (default: the centroid
    height). Yaw follows the footprint orientation, but is held at ``default_yaw``
    for a round footprint where orientation is meaningless (a cup, a cylinder).
    An explicit ``yaw_override`` (radians) wins over both: the LLM uses it when a
    perceived affordance fixes the wrist angle itself (pinch a bar across its
    thin axis, whatever direction it points in).
    """
    z = est.z if grasp_height is None else float(grasp_height)
    if yaw_override is not None:
        yaw = float(yaw_override)
    else:
        yaw = default_yaw if est.roundish else est.yaw
    return np.array([est.x + offset[0], est.y + offset[1], z, yaw], dtype=np.float64)


def servo_burst(
    current_eef: Pose,
    target_pose: Pose,
    config: ServoConfig | None = None,
) -> list[Pose]:
    """Absolute servo waypoints from ``current_eef`` toward ``target_pose``.

    Generated under an ideal-tracking model (the arm reaches each commanded
    waypoint), which holds because every nudge is clamped to the per-step caps the
    differential IK converges on. Always returns at least one waypoint (a hold, if
    already aligned) so the resulting :class:`ActionChunk` is non-empty.
    """
    cfg = config or ServoConfig()
    servo = CartesianServo(cfg)
    cur = np.asarray(current_eef, dtype=np.float64).copy()
    waypoints: list[Pose] = []
    for _ in range(cfg.max_steps):
        if servo.converged(cur, target_pose):
            break
        cur = servo.step(cur, target_pose)
        waypoints.append(cur.copy())
    if not waypoints:
        waypoints.append(np.asarray(current_eef, dtype=np.float64).copy())
    return waypoints


class ServoGraspSkill:
    """Compose general perception + visual servo into one alignment tool body."""

    def __init__(self, perception: ObjectPerception, config: ServoConfig | None = None) -> None:
        """Store the perception front-end and the servo tuning."""
        self.perception = perception
        self.config = config or ServoConfig()

    def align_burst(
        self,
        metric_depth: npt.NDArray[np.float64],
        eef: Pose,
        grasp_height: float | None = None,
        rgb: npt.NDArray[np.uint8] | None = None,
        color: str | None = None,
        grasp_offset: tuple[float, float] = (0.0, 0.0),
        grasp_yaw: float | None = None,
        blob: int = 0,
    ) -> ToolResult:
        """Perceive the object and return a servo burst toward its grasp pose.

        ``metric_depth`` is the raw metres depth map (NOT the display image);
        ``eef`` is the current readback. ``blob`` selects WHICH enumerated
        foreground blob to align to (0 = largest, the historical default): the
        LLM binds the instruction to an ``object[i]`` line and passes that ``i``,
        so in a cup-plus-bowl scene it can servo onto either one. ``grasp_offset``
        shifts the aim from the centroid (e.g. +x onto a mug handle) and
        ``grasp_yaw`` overrides the wrist angle (e.g. pinch a perceived bar across
        its thin axis). Returns a ``ToolResult`` error when no object is found, so
        the LLM can re-check with an image and retry.
        """
        est = self.perception.estimate(metric_depth, rgb, color)
        if est is None:
            return ToolResult(
                error="servo_grasp: no object detected in the RGB-D foreground; "
                "re-check with an image and retry"
            )
        if blob:
            blobs = self.perception.last_blobs or []
            if blob >= len(blobs):
                return ToolResult(
                    error=f"servo_grasp: blob[{blob}] is not in this frame "
                    f"({len(blobs)} enumerated); re-read the object lines"
                )
            est = blobs[blob].object
        target = grasp_target(est, grasp_height, offset=grasp_offset, yaw_override=grasp_yaw)
        waypoints = servo_burst(eef, target, self.config)
        chunk = ActionChunk(actions=[Action(data=w) for w in waypoints])
        if grasp_yaw is not None:
            yaw_note = f", yaw={target[3]:+.3f} rad (commanded override)"
        else:
            yaw_note = (
                " (round footprint: yaw held)" if est.roundish else f", yaw={target[3]:+.3f} rad"
            )
        off_note = (
            f", offset ({grasp_offset[0]:+.3f}, {grasp_offset[1]:+.3f})"
            if grasp_offset != (0.0, 0.0)
            else ""
        )
        note = (
            f"servo_grasp: aligning to object[{blob}] centroid "
            f"({est.x:.3f}, {est.y:.3f}){off_note} "
            f"at grasp z={target[2]:.3f} m, {len(waypoints)} servo steps{yaw_note}"
        )
        return ToolResult(chunk=chunk, note=note, target=waypoints[-1])


def servo_grasp_tool(run: ToolRun, *, name: str = "servo_grasp") -> Tool:
    """Wrap a servo skill ``run`` as a contributed control tool (OpenAI schema).

    ``run`` is the embodiment-built closure ``(args, observation) -> ToolResult``
    that feeds the skill its metric depth and eef readback. The tool is listed
    before the built-in motion tools (``order=50``) so the model sees it early.
    """
    schema = {
        "type": "function",
        "function": {
            "name": name,
            "description": (
                "Close the visual-servo loop on the perceived object: align the gripper "
                "to the object's centroid (plus an optional x/y offset, e.g. onto a mug "
                "handle) at a chosen grasp height. Call repeatedly to track perception "
                "updates, then close the gripper and lift."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "grasp_height": {
                        "type": "number",
                        "description": "Grasp z (m, base frame); default: centroid height.",
                    },
                    "grasp_offset_x": {
                        "type": "number",
                        "description": "Shift the aim from the centroid in +x (m), e.g. "
                        "~+0.07 onto a mug handle that sticks out in +x. Default 0.",
                    },
                    "grasp_offset_y": {
                        "type": "number",
                        "description": "Shift the aim from the centroid in +y (m). Default 0.",
                    },
                    "grasp_yaw": {
                        "type": "number",
                        "description": "Wrist yaw (rad, overrides the footprint logic) for a "
                        "pinch across a perceived bar: jaws perpendicular to the bar axis, "
                        "e.g. a bar facing +x pinches at 0.0, facing +/-y at +/-1.57. "
                        "Omit to use the object footprint yaw.",
                    },
                    "blob": {
                        "type": "integer",
                        "description": "Which enumerated object[i] blob to align to "
                        "(0 = largest, default). Use the index your BINDING chose.",
                    },
                    "note": {
                        "type": "string",
                        "description": "Why you are calling this now.",
                    },
                },
                "required": ["note"],
            },
        },
    }
    return Tool(name=name, schema=schema, run=run, kind=CONTROL, order=50)


def set_roi_tool(run: ToolRun, *, name: str = "set_roi") -> Tool:
    """Wrap a search-window retune ``run`` as a contributed control tool.

    The counterpart to ``servo_grasp`` for the SAME "LLM decides, servo executes"
    contract on the PERCEPTION side: when the image shows the target near (or
    outside) the frame edge, or a second object has entered view, the model
    re-frames its depth search by calling this. ``run`` is the embodiment-built
    closure that clamps the request into the arm's reachable workspace (the hard
    physical bound stays a code guardrail, never a model decision) and pushes it
    onto the live perception objects, so the next observation reflects the new
    window.
    """
    schema = {
        "type": "function",
        "function": {
            "name": name,
            "description": (
                "Retune the RGB-D foreground search window (a base-frame rectangle) "
                "when the target is clipped by the current view or lives elsewhere in "
                "the workspace. The window is clamped to the arm's reachable area; the "
                "reply echoes the window actually applied. Re-read the object lines "
                "afterwards to confirm the target is now framed."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "x_min": {"type": "number", "description": "Near x edge (m)."},
                    "x_max": {"type": "number", "description": "Far x edge (m)."},
                    "y_min": {"type": "number", "description": "Left y edge (m)."},
                    "y_max": {"type": "number", "description": "Right y edge (m)."},
                    "note": {
                        "type": "string",
                        "description": "Why you are re-framing now.",
                    },
                },
                "required": ["x_min", "x_max", "y_min", "y_max", "note"],
            },
        },
    }
    return Tool(name=name, schema=schema, run=run, kind=CONTROL, order=50)
