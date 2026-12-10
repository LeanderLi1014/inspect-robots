"""CPU tests for the r1 environment's geometry and gym shape.

The simulator is not imported here: ``R1Env`` only imports Isaac inside
``_build``. The block-on-card predicate is the acceptance criterion for both
the scripted M2 run and the LLM episodes, so it is pinned to the measured run32
terminal state and to the "block left on the table" failure.
"""

from __future__ import annotations

import numpy as np
import pytest

from inspect_robots_isaacsim.robots import r1
from inspect_robots_isaacsim.robots.r1_env import (
    PAD_MAX,
    PAD_MIN,
    R1Env,
    R1Governor,
    block_on_card,
    grasp_box_ok,
    grasp_held,
    grasp_is_tight,
)
from inspect_robots_isaacsim.robots.workspace import Workspace


def test_block_on_card_accepts_the_run32_terminal_state() -> None:
    ws = Workspace()
    # run32: block bottom 0.8702, card top 0.8700, centre (-5.9, -15.9) mm from
    # the card centre. The block centre is one half-edge above the bottom.
    block = np.array([ws.paper_xy[0] - 0.0059, ws.paper_xy[1] - 0.0159, 0.8702 + 0.010])
    assert block_on_card(block, workspace=ws)


def test_block_on_card_rejects_a_block_still_on_the_table() -> None:
    ws = Workspace()
    block = np.array([ws.block_xy[0], ws.block_xy[1], ws.table_top_z + 0.010])
    assert not block_on_card(block, workspace=ws)


def test_block_on_card_rejects_the_right_xy_at_the_wrong_height() -> None:
    ws = Workspace()
    block = np.array([ws.paper_xy[0], ws.paper_xy[1], ws.table_top_z + 0.05])
    assert not block_on_card(block, workspace=ws)


def test_r1_env_is_gym_shaped_before_isaac_is_imported() -> None:
    env = R1Env()
    assert env.unwrapped is env
    assert env.scene == {}  # nothing exists until reset()/build
    assert env.control_decimation == 10
    assert env.depth_streams == {"right_depth": "right_rgb"}
    assert env.closure == r1.CLOSURE_OPEN


def test_r1_env_rejects_a_zero_control_decimation() -> None:
    with pytest.raises(ValueError):
        R1Env(control_decimation=0)


def test_governor_allows_the_measured_grasp_and_place_targets() -> None:
    governor = R1Governor()
    grasp = np.array([[0.585, -0.184, 1.030, 0.0, 0.0, 0.0]])
    place = np.array([[0.605, 0.010, 1.040, 0.0, 0.0, 0.0]])
    assert governor.pre_check(grasp) is None
    assert governor.pre_check(place) is None


def test_governor_allows_a_lift_out_of_a_sagged_low_pose() -> None:
    governor = R1Governor()
    # The first waypoint is where the arm actually is (it sagged below the
    # floor); only the target is judged, so the rescue lift must pass.
    waypoints = np.array(
        [
            [0.585, -0.184, 1.000, 0.0, 0.0, 1.0],
            [0.585, -0.184, 1.130, 0.0, 0.0, 1.0],
        ]
    )
    assert governor.pre_check(waypoints) is None


def test_governor_rejects_a_table_penetrating_height() -> None:
    governor = R1Governor()
    waypoint = np.array([[0.585, -0.184, 1.000, 0.0, 0.0, 1.0]])
    assert "safe floor" in (governor.pre_check(waypoint) or "")


def test_governor_rejects_closed_jaws_low_over_the_table() -> None:
    governor = R1Governor()
    waypoint = np.array([[0.585, -0.184, 1.016, 0.0, 0.0, 0.0]])
    assert "drag the block" in (governor.pre_check(waypoint) or "")


def test_governor_rejects_a_target_outside_the_workspace() -> None:
    governor = R1Governor()
    waypoint = np.array([[0.95, -0.184, 1.10, 0.0, 0.0, 1.0]])
    assert "outside the safe workspace" in (governor.pre_check(waypoint) or "")


def test_safety_report_is_empty_before_the_scene_exists() -> None:
    assert R1Env().safety_report() == {}


def test_grasp_requires_the_block_to_rise_with_closed_jaws() -> None:
    assert grasp_held(0.877, 0.910, 1.0)  # +33 mm while closed
    assert not grasp_held(0.877, 0.890, 1.0)  # only +13 mm
    assert not grasp_held(0.877, 0.910, 0.0)  # jaws open
    assert not grasp_held(None, 0.910, 1.0)  # no close yet


def test_tight_grasp_needs_the_pad_gap_no_wider_than_the_block() -> None:
    # Symmetric 20 mm block: strokes sum to 23.7 mm, gap 20.0 mm.
    assert grasp_is_tight(-0.0119, 0.0118, 0.020)
    # Off-centre block: one finger stops early, but the gap is still 20 mm.
    assert grasp_is_tight(-0.0180, 0.0057, 0.020)
    assert not grasp_is_tight(-0.0200, 0.0200, 0.020)  # closed on air (36.3 mm gap)
    assert not grasp_is_tight(-0.0169, 0.0169, 0.020)  # 30 mm gap


def test_grasp_box_accepts_a_block_between_the_pads() -> None:
    # Block open in the jaws, 20 mm beyond the left pad's inner face and
    # overlapping the pad's 21.6 x 24.8 mm face: y -10..+10 mm, z 39..59 mm.
    lo = np.array([0.045, -0.010, 0.039])
    hi = np.array([0.065, 0.010, 0.059])
    assert grasp_box_ok(lo, hi, PAD_MIN, PAD_MAX, side="left")


def test_grasp_box_rejects_the_tip_one_side_and_the_pad_body() -> None:
    # Block past the pad's tool-axis end: no z overlap.
    tip_lo = np.array([0.045, -0.010, 0.060])
    tip_hi = np.array([0.065, 0.010, 0.080])
    assert not grasp_box_ok(tip_lo, tip_hi, PAD_MIN, PAD_MAX, side="left")
    # Block beside the pad in the through-pad direction: no y overlap.
    one_side_lo = np.array([0.045, -0.040, 0.039])
    one_side_hi = np.array([0.065, -0.020, 0.059])
    assert not grasp_box_ok(one_side_lo, one_side_hi, PAD_MIN, PAD_MAX, side="left")
    # Block inside the pad body instead of between the pads: the fingertip box
    # only reaches x = +0.5 mm, so anything left of that is inside the pad.
    in_body_lo = np.array([-0.010, -0.010, 0.039])
    in_body_hi = np.array([0.000, 0.010, 0.059])
    assert not grasp_box_ok(in_body_lo, in_body_hi, PAD_MIN, PAD_MAX, side="left")


def test_closure_ramp_converges_and_stops_at_the_target() -> None:
    env = R1Env(close_ramp_steps=4, open_ramp_steps=2)
    env._closure_target = 1.0
    env._closure = 0.0
    for _ in range(4):
        env._advance_closure()
    assert env.closure == 1.0
    env._closure_target = 0.0
    env._advance_closure()
    assert env.closure == pytest.approx(0.5)
    env._advance_closure()
    assert env.closure == 0.0
