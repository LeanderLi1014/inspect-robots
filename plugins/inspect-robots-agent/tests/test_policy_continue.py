"""A skill that splits itself into phases must not need a model turn between them.

``ToolResult.auto_continue`` lets a contributed tool arm one more call to itself,
executed the moment its chunk finishes playing. That is how a side grasp measures
the wrist at hover, then at grip height beside the object, and only then inserts:
the alternative is a model turn, which turns a 50 ms-old readback into a
several-second-old one.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from inspect_robots.tools import ToolResult
from inspect_robots.types import Action, ActionChunk, Observation
from inspect_robots_agent.policy import _AUTO_CONTINUE_LIMIT, LLMAgentPolicy


class _Adapter:
    """Stands in for the tool adapter: records each call, answers with one step."""

    def __init__(self, *, error: str | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self._error = error
        self.tools = self

    def execute(self, name: str, arguments: str, observation: Observation) -> ToolResult:
        parsed = json.loads(arguments)
        self.calls.append(parsed)
        if self._error is not None:
            return ToolResult(error=self._error)
        return ToolResult(
            chunk=ActionChunk(actions=[Action(data=np.zeros(6))]),
            note=f"phase {parsed['phase']}",
            auto_continue={"phase": "next"},
        )


def _policy(adapter: _Adapter) -> LLMAgentPolicy:
    policy = LLMAgentPolicy(model="test/model", base_url="http://llm.test/v1", env={})
    policy._adapter = adapter
    policy._auto_continue = ("servo_grasp", {"phase": "lower"}, 1)
    return policy


def _observation(step: int) -> Observation:
    return Observation(images={}, state={}, extra={"env_step": step})


def test_an_armed_phase_runs_before_any_model_turn() -> None:
    """act() answers with the phase chunk itself, and never builds a model call."""
    adapter = _Adapter()
    policy = _policy(adapter)
    chunk = policy.act(_observation(100))
    assert len(chunk.actions) == 1
    assert adapter.calls == [{"phase": "lower"}]
    # A successful phase is not a conversation: nothing is appended for the model.
    assert policy._messages == []


def test_each_phase_is_narrated_for_the_next_turn() -> None:
    """The model must be able to tell why the robot moved between its two calls."""
    adapter = _Adapter()
    policy = _policy(adapter)
    policy.act(_observation(100))
    assert policy._pending_motion is not None
    assert "Automatic phase 1 of servo_grasp" in policy._pending_motion.note
    assert "phase lower" in policy._pending_motion.note


def test_the_chain_stops_at_the_cap() -> None:
    """A skill that always arms another phase must not loop without the model."""
    adapter = _Adapter()  # answers every call with another phase armed
    policy = _policy(adapter)
    for step in range(6):
        if policy._auto_continue is None:
            break
        policy.act(_observation(step * 100))
    assert len(adapter.calls) == _AUTO_CONTINUE_LIMIT
    assert policy._auto_continue is None


def test_a_refused_phase_disarms_and_leaves_a_message() -> None:
    """A refusal is not a silent stop: the next turn reads why, and decides."""
    adapter = _Adapter(error="holding at hover, refusing the descent - the wrist stalled")
    policy = _policy(adapter)
    assert policy._resume_tool_call(_observation(50)) is None
    assert policy._auto_continue is None
    assert "refusing the descent" in policy._messages[-1]["content"]
    assert "Automatic phase 1 of servo_grasp" in policy._messages[-1]["content"]
