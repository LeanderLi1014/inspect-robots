"""Tests for the object-agnostic Cartesian visual servo (no Isaac Sim needed)."""

from __future__ import annotations

import math

import numpy as np

from inspect_robots_isaacsim.visual_servo import (
    CartesianServo,
    ServoConfig,
    servo_align,
    wrap_angle,
)


def test_wrap_angle_takes_the_short_way() -> None:
    assert abs(wrap_angle(0.1) - 0.1) < 1e-12
    assert abs(wrap_angle(2 * math.pi - 0.1) - (-0.1)) < 1e-9
    assert abs(wrap_angle(math.pi + 0.2) - (-math.pi + 0.2)) < 1e-9


def test_step_clamps_to_per_step_limits() -> None:
    servo = CartesianServo(ServoConfig(gain=1.0))
    current = np.array([0.5, 0.0, 0.1, 0.0, 1.0])
    out = servo.step(current, np.array([0.9, 0.0, 0.1, 0.0]))
    assert abs(out[0] - (0.5 + 0.003)) < 1e-12
    assert out[4] == 1.0


def test_step_clamps_pitch_and_preserves_gripper() -> None:
    servo = CartesianServo(ServoConfig(gain=1.0))
    current = np.array([0.5, 0.0, 0.1, 0.0, 0.0, 1.0])
    out = servo.step(current, np.array([0.5, 0.0, 0.1, 0.0, math.pi / 2]))
    assert abs(out[4] - 0.05) < 1e-12
    assert out[5] == 1.0


def test_pitch_error_wraps_and_convergence_checks_it() -> None:
    servo = CartesianServo(ServoConfig(gain=1.0))
    current = np.array([0.5, 0.0, 0.1, 0.0, -3.1, 0.0])
    target = np.array([0.5, 0.0, 0.1, 0.0, 3.3])
    assert not servo.converged(current, target)
    assert servo.step(current, target)[4] > current[4]
    current[4] = 3.29
    assert servo.converged(current, target)


def test_step_is_proportional_below_the_cap() -> None:
    servo = CartesianServo(ServoConfig(gain=0.5))
    current = np.array([0.5, 0.0, 0.1, 0.0, 1.0])
    out = servo.step(current, np.array([0.502, 0.0, 0.1, 0.0]))
    assert abs(out[0] - 0.501) < 1e-12


def test_yaw_error_wraps_short_way() -> None:
    servo = CartesianServo(ServoConfig(gain=1.0))
    current = np.array([0.5, 0.0, 0.1, 3.0, 1.0])
    out = servo.step(current, np.array([0.5, 0.0, 0.1, -3.0]))
    assert out[3] > current[3]


def test_converged_within_tolerance() -> None:
    servo = CartesianServo(ServoConfig(position_tol=0.002, yaw_tol=0.03))
    current = np.array([0.5, 0.0, 0.1, 0.0, 1.0])
    assert servo.converged(current, np.array([0.501, 0.0, 0.1, 0.02]))
    assert not servo.converged(current, np.array([0.51, 0.0, 0.1, 0.0]))


def test_servo_align_converges_on_a_static_target() -> None:
    target = np.array([0.52, 0.03, 0.05, 0.4])
    eef = np.array([0.45, 0.0, 0.12, 0.0, 1.0])

    def read_target() -> np.ndarray:
        return target.copy()

    def read_eef() -> np.ndarray:
        return eef.copy()

    def send_target(cmd: np.ndarray) -> None:
        nonlocal eef
        eef = eef + 0.8 * (cmd - eef)  # plant tracks 80% of the command (IK lag)

    result = servo_align(read_target, read_eef, send_target, ServoConfig(max_steps=300))
    assert result.converged
    assert result.steps < 300
    assert result.position_error <= 0.002


def test_servo_align_tracks_a_moving_target() -> None:
    # The target drifts +x each step; a closed-loop servo must keep up where an
    # open-loop move_to (fixed target) would lag behind.
    eef = np.array([0.45, 0.0, 0.1, 0.0, 1.0])
    state = {"x": 0.50}

    def read_target() -> np.ndarray:
        state["x"] += 0.001
        return np.array([state["x"], 0.0, 0.1, 0.0])

    def read_eef() -> np.ndarray:
        return eef.copy()

    def send_target(cmd: np.ndarray) -> None:
        nonlocal eef
        eef = eef + 0.9 * (cmd - eef)

    result = servo_align(read_target, read_eef, send_target, ServoConfig(max_steps=60))
    # Never fully "converged" against a moving target, but it must stay close.
    assert result.position_error < 0.01


def test_servo_align_reports_lost_target() -> None:
    eef = np.array([0.45, 0.0, 0.12, 0.0, 1.0])
    calls = {"n": 0}

    def read_target() -> np.ndarray | None:
        calls["n"] += 1
        return None if calls["n"] > 3 else np.array([0.5, 0.0, 0.1, 0.0])

    def read_eef() -> np.ndarray:
        return eef.copy()

    def send_target(cmd: np.ndarray) -> None:
        pass

    result = servo_align(read_target, read_eef, send_target)
    assert result.lost_target
    assert not result.converged


def test_servo_align_respects_budget() -> None:
    target = np.array([0.9, 0.0, 0.1, 0.0])
    eef = np.array([0.45, 0.0, 0.1, 0.0, 1.0])

    def read_target() -> np.ndarray:
        return target.copy()

    def read_eef() -> np.ndarray:
        return eef.copy()

    def send_target(cmd: np.ndarray) -> None:
        pass  # plant never moves: alignment cannot converge

    result = servo_align(read_target, read_eef, send_target, ServoConfig(max_steps=10))
    assert not result.converged
    assert result.steps == 10
