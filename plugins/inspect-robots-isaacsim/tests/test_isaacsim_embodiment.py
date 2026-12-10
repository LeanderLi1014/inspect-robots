"""Tests for the Isaac Lab embodiment adapter.

These run on any machine — Isaac Sim is NOT required. They verify the parts that
matter before a simulator ever boots: the declared spaces/semantics, protocol
conformance, registry resolution, Inspect Robots compatibility checking, and that
calling reset() without Isaac fails with a clear, actionable error.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from inspect_robots import (
    ActionSemantics,
    Box,
    Embodiment,
    ObservationSpace,
    PolicyConfig,
    PolicyInfo,
    Scene,
)
from inspect_robots.compat import check_compatibility
from inspect_robots.errors import CompatibilityError
from inspect_robots.types import ActionChunk, Observation
from inspect_robots_isaacsim import IsaacSimEmbodiment, isaacsim_embodiment

_FRANKA_SEM = ActionSemantics(
    control_mode="joint_pos", rotation_repr="none", gripper="binary", frame="base"
)


class _FrankaPolicy:
    """A minimal policy whose spaces match the default Franka profile (dim 8)."""

    def __init__(self) -> None:
        self.info = PolicyInfo(
            name="franka-stub",
            action_space=Box(shape=(8,), semantics=_FRANKA_SEM),
            observation_space=ObservationSpace(state_keys=frozenset({"joint_pos"})),
        )
        self.config = PolicyConfig(action_horizon=1)

    def reset(self, scene: Scene) -> None: ...

    def act(self, observation: Observation) -> ActionChunk:  # pragma: no cover - unused
        from inspect_robots import Action

        return ActionChunk(actions=[Action(data=np.zeros(8))])


def test_info_describes_franka_joint_pos() -> None:
    emb = IsaacSimEmbodiment()
    assert emb.info.name == "isaacsim"
    assert emb.info.is_simulated is True
    # 7 arm joints + 1 binary gripper command.
    assert emb.info.action_space.dim == 8
    sem = emb.info.action_space.semantics
    assert sem is not None
    assert sem.control_mode == "joint_pos"
    assert sem.gripper == "binary"
    assert "privileged_success" in emb.info.capabilities
    assert "self_paced" not in emb.info.capabilities  # sim runs unthrottled, as fast as it steps


def test_action_dim_tracks_arm_joints() -> None:
    assert IsaacSimEmbodiment(num_arm_joints=6).info.action_space.dim == 7


def test_rejects_bad_joint_count() -> None:
    with pytest.raises(ValueError):
        IsaacSimEmbodiment(num_arm_joints=0)


def test_observation_space_has_state_and_cameras() -> None:
    emb = IsaacSimEmbodiment()
    obs_space = emb.info.observation_space
    assert "base_rgb" in obs_space.camera_names
    assert {"joint_pos", "joint_vel", "eef_pos", "eef_quat", "gripper"} <= obs_space.state_keys


def test_satisfies_embodiment_protocol() -> None:
    assert isinstance(IsaacSimEmbodiment(), Embodiment)


def test_factory_and_kwargs() -> None:
    emb = isaacsim_embodiment(task_id="Isaac-Open-Drawer-Franka-v0", control_hz=20.0)
    assert isinstance(emb, IsaacSimEmbodiment)
    assert emb.task_id == "Isaac-Open-Drawer-Franka-v0"
    assert emb.info.control_hz == 20.0


def test_compatible_with_matching_franka_policy() -> None:
    report = check_compatibility(_FrankaPolicy(), IsaacSimEmbodiment())
    assert report.ok, report.errors


def test_incompatible_with_2d_policy_fails_fast() -> None:
    class _2DPolicy(_FrankaPolicy):
        def __init__(self) -> None:
            self.info = PolicyInfo(
                name="cube2d",
                action_space=Box(
                    shape=(2,),
                    semantics=ActionSemantics(control_mode="eef_delta_pos", frame="world"),
                ),
            )
            self.config = PolicyConfig()

    report = check_compatibility(_2DPolicy(), IsaacSimEmbodiment())
    assert not report.ok
    codes = {i.code for i in report.errors}
    assert "action_dim" in codes
    with pytest.raises(CompatibilityError):
        report.raise_for_errors()


def test_reset_without_isaac_raises_clear_error() -> None:
    emb = IsaacSimEmbodiment()
    with pytest.raises(RuntimeError, match="Isaac Sim / Isaac Lab is not importable"):
        emb.reset(Scene(id="s0", instruction="lift the cube"))


def test_close_is_safe_before_launch_and_idempotent() -> None:
    emb = IsaacSimEmbodiment()
    emb.close()  # no env/app yet -> no-op, must not raise
    emb.close()  # second call must also be safe


def test_context_manager_calls_close() -> None:
    closed = {"n": 0}

    class _Emb(IsaacSimEmbodiment):
        def close(self) -> None:
            closed["n"] += 1

    with _Emb() as emb:
        assert isinstance(emb, IsaacSimEmbodiment)
    assert closed["n"] == 1


# --------------------------------------------------------------------------- #
# Memory-safety: drive reset()/step() many times against a fake Isaac env and
# assert the adapter accumulates no state and leaks no RAM. Runs without Isaac.
# --------------------------------------------------------------------------- #
class _FakeIsaacEnv:
    """A stand-in for the Isaac Lab gym env: dict obs batched over num_envs=1."""

    def __init__(self, action_dim: int) -> None:
        self.action_dim = action_dim
        self.reset_calls = 0
        self.step_calls = 0

    def _obs(self) -> dict[str, dict[str, np.ndarray]]:
        # Fresh arrays each call, exactly like Isaac handing back buffer reads.
        return {
            "policy": {
                "base_rgb": np.zeros((1, 224, 224, 3), dtype=np.uint8),
                "joint_pos": np.zeros((1, 7), dtype=np.float32),
                "joint_vel": np.zeros((1, 7), dtype=np.float32),
                "eef_pos": np.zeros((1, 3), dtype=np.float32),
                "eef_quat": np.zeros((1, 4), dtype=np.float32),
                "gripper": np.zeros((1, 1), dtype=np.float32),
                "cube_positions": np.zeros((1, 9), dtype=np.float32),
            }
        }

    def reset(self, seed: int | None = None) -> tuple[Any, dict[str, Any]]:
        self.reset_calls += 1
        return self._obs(), {}

    def step(self, action: Any) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
        self.step_calls += 1
        return (
            self._obs(),
            np.array([0.0]),
            np.array([False]),
            np.array([False]),
            {"success": False},
        )

    def close(self) -> None: ...


class _FakeTorch:
    @staticmethod
    def as_tensor(value: Any, device: str | None = None) -> np.ndarray:
        return np.asarray(value)


def _inject_fake(emb: IsaacSimEmbodiment) -> _FakeIsaacEnv:
    fake = _FakeIsaacEnv(emb.info.action_space.dim)
    emb._env = fake
    emb._torch = _FakeTorch()
    return fake


def test_step_translation_against_fake_env() -> None:
    from inspect_robots import Action

    emb = IsaacSimEmbodiment()
    _inject_fake(emb)
    emb.reset(Scene(id="s", instruction="lift"))
    result = emb.step(Action(data=np.zeros(8)))
    assert set(result.observation.images) == {"base_rgb"}
    assert result.observation.images["base_rgb"].dtype == np.uint8
    assert {"joint_pos", "eef_pos", "gripper"} <= set(result.observation.state)
    # joint_pos carries the gripper as its final dim: 7 arm + 1 gripper = 8.
    assert result.observation.state["joint_pos"].shape == (8,)
    assert result.terminated is False
    assert result.info["success"] is False


def test_no_ram_leak_over_many_steps() -> None:
    """RAM must stay flat over thousands of steps (caller drops each result)."""
    import gc
    import tracemalloc

    from inspect_robots import Action

    emb = IsaacSimEmbodiment()
    fake = _inject_fake(emb)
    act = Action(data=np.zeros(8, dtype=np.float32))

    # Warm up so one-time allocations (interned strings, caches) settle.
    emb.reset(Scene(id="s", instruction="lift"))
    for _ in range(200):
        emb.step(act)

    gc.collect()
    tracemalloc.start()
    before = tracemalloc.take_snapshot()
    for _ in range(3000):
        emb.step(act)  # result intentionally dropped each iteration
    gc.collect()
    after = tracemalloc.take_snapshot()
    tracemalloc.stop()

    grew = sum(s.size_diff for s in after.compare_to(before, "filename") if s.size_diff > 0)
    # 3000 steps each allocating a 150KB image would be ~450MB if retained; a
    # leak-free loop holds nothing, so allow only a small slack for allocator noise.
    assert grew < 5_000_000, f"RAM grew {grew} bytes over 3000 steps; suspect a leak"
    # The adapter itself must hold no per-step accumulation.
    assert fake.step_calls == 3200
    for value in vars(emb).values():
        assert not isinstance(value, (list, dict)) or len(value) <= 1


def test_disable_debug_vis_walks_nested_configs() -> None:
    from inspect_robots_isaacsim.embodiment import _disable_debug_vis

    class _Term:
        def __init__(self, debug_vis: bool) -> None:
            self.debug_vis = debug_vis

    class _Commands:
        def __init__(self) -> None:
            self.object_pose = _Term(True)
            self.extra = [_Term(True), {"nested": _Term(True)}]

    class _EnvCfg:
        def __init__(self) -> None:
            self.commands = _Commands()
            self.scene = _Term(False)  # already off: stays off
            self.not_a_flag = _Term(True)
            self.debug_vis = "keep"  # non-bool sentinel: must not be touched

    cfg = _EnvCfg()
    cfg.commands.object_pose.debug_vis = True
    # A reference cycle must not hang the walk.
    cfg.commands.parent = cfg  # type: ignore[attr-defined]

    _disable_debug_vis(cfg)

    assert cfg.commands.object_pose.debug_vis is False
    assert cfg.commands.extra[0].debug_vis is False  # type: ignore[attr-defined]
    assert cfg.commands.extra[1]["nested"].debug_vis is False  # type: ignore[index]
    assert cfg.not_a_flag.debug_vis is False
    assert cfg.scene.debug_vis is False
    assert cfg.debug_vis == "keep"


def test_request_named_obs_terms_flips_concatenate_flag(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    from inspect_robots_isaacsim.embodiment import _request_named_obs_terms

    class _Group:
        concatenate_terms = True

    class _Obs:
        policy = _Group()

    class _Cfg:
        observations = _Obs()

    cfg = _Cfg()
    with caplog.at_level(logging.WARNING, logger="inspect_robots_isaacsim.embodiment"):
        _request_named_obs_terms(cfg, "policy")
        assert cfg.observations.policy.concatenate_terms is False
        assert not caplog.records  # success path stays quiet

        # Unknown group / missing attrs: a warned no-op, never raises — a
        # silently-flat group would mean an empty Observation.state.
        _request_named_obs_terms(cfg, "nonexistent")
        _request_named_obs_terms(object(), "policy")
    assert len(caplog.records) == 2
    assert all("named observation terms" in r.message for r in caplog.records)


def test_ensure_env_wrapped_import_error() -> None:
    emb = IsaacSimEmbodiment()
    # Mock self._ensure_app to do nothing (as if app launcher is already booted/mocked)
    emb._ensure_app = lambda: None  # type: ignore

    # Force a failure during the imports inside _ensure_env by mocking sys.modules or similar.
    # Alternatively, we can mock `importlib.import_module` or `builtins.__import__`
    # to raise ImportError when gymnasium or isaaclab_tasks is imported.
    import builtins

    original_import = builtins.__import__

    def mock_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in ("gymnasium", "isaaclab_tasks"):
            raise ImportError(f"Mocked import failure for {name}")
        return original_import(name, *args, **kwargs)

    builtins.__import__ = mock_import
    try:
        with pytest.raises(RuntimeError, match="Isaac Sim / Isaac Lab is not importable"):
            emb._ensure_env()
    finally:
        builtins.__import__ = original_import


def test_read_success_and_warnings(caplog: pytest.LogCaptureFixture) -> None:
    import logging

    # Test case 1: success key present in info
    emb = IsaacSimEmbodiment(success_info_key="success")
    assert emb._read_success({"success": True}, False) is True
    assert emb._read_success({"success": False}, True) is False

    # Test case 2: success key missing, terminated_implies_success = False (default)
    # This should warn and return False
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="inspect_robots_isaacsim.embodiment"):
        assert emb._read_success({}, True) is False
        assert len(caplog.records) == 1
        assert "missing the success key" in caplog.records[0].message
        assert "Scoring as not successful" in caplog.records[0].message

        # Subsequent calls should not warn again
        caplog.clear()
        assert emb._read_success({}, True) is False
        assert not caplog.records

    # Test case 3: success key missing, terminated_implies_success = True
    # This should warn once and return terminated status (True or False)
    emb_opt = IsaacSimEmbodiment(terminated_implies_success=True)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="inspect_robots_isaacsim.embodiment"):
        assert emb_opt._read_success({}, True) is True
        assert len(caplog.records) == 1
        assert "missing the success key" in caplog.records[0].message
        assert "Falling back to treating 'terminated' as success" in caplog.records[0].message

        assert emb_opt._read_success({}, False) is False
        assert len(caplog.records) == 1  # No new warning


def test_read_success_from_nested_log() -> None:
    """Isaac Lab nests episode stats under info["log"]; the adapter must find them there."""
    emb = IsaacSimEmbodiment(success_info_key="Episode_Termination/success")
    assert emb._read_success({"log": {"Episode_Termination/success": 1.0}}, False) is True
    assert emb._read_success({"log": {"Episode_Termination/success": 0.0}}, False) is False
    # A top-level key still wins over a log entry.
    assert emb._read_success({"Episode_Termination/success": 1.0, "log": {}}, False) is True


def test_gripper_fraction_normalizes_finger_reading() -> None:
    from inspect_robots_isaacsim.embodiment import _gripper_fraction

    # A single value is treated as already normalized and passed through.
    np.testing.assert_array_equal(_gripper_fraction(np.array([0.5], dtype=np.float32)), [0.5])
    # Two fingers [finger1, -finger2] at the open width (0.04) -> fraction 1.0.
    np.testing.assert_allclose(_gripper_fraction(np.array([0.04, -0.04], dtype=np.float32)), [1.0])
    # Closed -> fraction 0.0.
    np.testing.assert_allclose(_gripper_fraction(np.array([0.0, 0.0], dtype=np.float32)), [0.0])
    # A batched (1, 2) reading drops the num_envs axis.
    batched = np.array([[0.04, -0.04]], dtype=np.float32)
    np.testing.assert_allclose(_gripper_fraction(batched), [1.0])


def test_to_image_logic() -> None:
    from inspect_robots_isaacsim.embodiment import _to_image

    # Empty array
    empty = np.array([], dtype=np.float32)
    assert _to_image(empty).size == 0
    assert _to_image(empty).dtype == np.uint8

    # 0-1 float array with fractional values (normalized float)
    float_01 = np.array([0.0, 0.5, 1.0], dtype=np.float32)
    res_01 = _to_image(float_01)
    np.testing.assert_array_equal(res_01, [0, 127, 255])

    # 0-255 float array with values > 1.0 (should clip to [0, 255, 255])
    float_255 = np.array([0.0, 128.0, 255.0], dtype=np.float32)
    res_255 = _to_image(float_255)
    np.testing.assert_array_equal(res_255, [0, 255, 255])


# --------------------------------------------------------------------------- #
# _ensure_env: the cfg-wiring contract, exercised without Isaac (#25).
#
# CI injects a fake env directly (_inject_fake) for step()/reset() translation
# tests, so _ensure_env's own body — parse_env_cfg args, gym.make(cfg=...),
# the headless->_disable_debug_vis gate, and the named-obs-terms request —
# never actually ran in CI. A regression here (e.g. dropping cfg=, as #15
# fixed) would only have failed live. Stub gymnasium/isaaclab_tasks via
# sys.modules and assert the exact contract issue #25 specifies.
# --------------------------------------------------------------------------- #
class _FakeGroupCfg:
    def __init__(self) -> None:
        self.concatenate_terms = True


class _FakeObservationsCfg:
    def __init__(self) -> None:
        self.policy = _FakeGroupCfg()


class _FakeEnvCfg:
    def __init__(self) -> None:
        self.debug_vis = True
        self.observations = _FakeObservationsCfg()
        self.actions: Any = SimpleNamespace()


def _install_fake_isaac_lab_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[dict[str, Any], _FakeEnvCfg]:
    """Register fake gymnasium/isaaclab_tasks(.utils) modules that record calls."""
    import sys
    import types

    calls: dict[str, Any] = {}
    fake_cfg = _FakeEnvCfg()

    def fake_parse_env_cfg(task_id: str, *, device: str, num_envs: int) -> _FakeEnvCfg:
        calls["parse_env_cfg"] = (task_id, device, num_envs)
        return fake_cfg

    def fake_make(task_id: str, *, cfg: Any, render_mode: str) -> object:
        calls["gym_make"] = (task_id, cfg, render_mode)
        calls["gym_make_count"] = calls.get("gym_make_count", 0) + 1
        # Snapshot cfg state at make-time: Isaac consumes the cfg during
        # gym.make, so wiring applied after make would be a silent live no-op.
        calls["debug_vis_at_make"] = cfg.debug_vis
        calls["concatenate_terms_at_make"] = cfg.observations.policy.concatenate_terms
        env = object()  # fresh per call: identity distinguishes a re-make from the cache
        calls["env"] = env
        return env

    fake_gym = types.ModuleType("gymnasium")
    fake_gym.make = fake_make  # type: ignore[attr-defined]

    fake_utils = types.ModuleType("isaaclab_tasks.utils")
    fake_utils.parse_env_cfg = fake_parse_env_cfg  # type: ignore[attr-defined]
    fake_tasks = types.ModuleType("isaaclab_tasks")
    fake_tasks.utils = fake_utils  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "gymnasium", fake_gym)
    monkeypatch.setitem(sys.modules, "isaaclab_tasks", fake_tasks)
    monkeypatch.setitem(sys.modules, "isaaclab_tasks.utils", fake_utils)
    return calls, fake_cfg


def test_ensure_env_wires_cfg_correctly_when_headless(monkeypatch: pytest.MonkeyPatch) -> None:
    calls, fake_cfg = _install_fake_isaac_lab_modules(monkeypatch)
    emb = IsaacSimEmbodiment(
        task_id="Isaac-Lift-Cube-Franka-v0",
        device="cuda:0",
        headless=True,
        obs_group="policy",
        cameras=(),  # no cameras: keep this test focused on cfg wiring, not camera injection
    )
    monkeypatch.setattr(emb, "_ensure_app", lambda: None)

    env = emb._ensure_env()

    assert env is calls["env"]
    assert calls["parse_env_cfg"] == ("Isaac-Lift-Cube-Franka-v0", "cuda:0", 1)
    assert calls["gym_make"] == ("Isaac-Lift-Cube-Franka-v0", fake_cfg, "rgb_array")
    assert calls["debug_vis_at_make"] is False  # headless=True -> _disable_debug_vis ran
    assert calls["concatenate_terms_at_make"] is False  # named terms requested before make
    assert emb._ensure_env() is env  # cached: second call doesn't re-wire
    assert calls["gym_make_count"] == 1


def test_ensure_env_skips_debug_vis_disable_when_not_headless(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls, _fake_cfg = _install_fake_isaac_lab_modules(monkeypatch)
    emb = IsaacSimEmbodiment(headless=False, cameras=())
    monkeypatch.setattr(emb, "_ensure_app", lambda: None)

    emb._ensure_env()

    assert calls["debug_vis_at_make"] is True  # untouched: headless=False skips the disable
    assert calls["concatenate_terms_at_make"] is False  # still requested either way


def test_inject_camera_skips_when_task_has_cameras() -> None:
    emb = IsaacSimEmbodiment()

    class _Cfg:
        image_obs_list = ("table_cam",)

    emb._inject_camera(_Cfg())  # no-op: task already renders cameras


def test_inject_camera_skips_when_no_cameras_declared() -> None:
    emb = IsaacSimEmbodiment(cameras=())

    class _Cfg:
        pass

    emb._inject_camera(_Cfg())  # no-op: adapter declares no camera streams


def test_inject_camera_wires_camera_into_cfg(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    recorded: dict[str, Any] = {"camera_cfgs": []}

    def fake_camera_cfg(**kwargs: Any) -> object:
        recorded["camera_cfg"] = kwargs
        recorded["camera_cfgs"].append(kwargs)
        return object()

    def fake_offset_cfg(**kwargs: Any) -> object:
        recorded["offset"] = kwargs
        return kwargs

    fake_camera_cfg.OffsetCfg = fake_offset_cfg  # type: ignore[attr-defined]

    def fake_pinhole(**kwargs: Any) -> object:
        recorded["pinhole"] = kwargs
        return kwargs

    def fake_obs_term(**kwargs: Any) -> object:
        recorded["obs_term"] = kwargs
        return object()

    def fake_scene_entity_cfg(name: str) -> object:
        return ("scene_entity", name)

    def fake_image_fn(*args: Any, **kwargs: Any) -> object:
        return ("image_fn", args, kwargs)

    sim = types.ModuleType("isaaclab.sim")
    sim.PinholeCameraCfg = fake_pinhole  # type: ignore[attr-defined]
    sensors = types.ModuleType("isaaclab.sensors")
    sensors.CameraCfg = fake_camera_cfg  # type: ignore[attr-defined]
    managers = types.ModuleType("isaaclab.managers")
    managers.ObservationTermCfg = fake_obs_term  # type: ignore[attr-defined]
    managers.SceneEntityCfg = fake_scene_entity_cfg  # type: ignore[attr-defined]
    obs = types.ModuleType("isaaclab.envs.mdp.observations")
    obs.image = fake_image_fn  # type: ignore[attr-defined]
    mdp = types.ModuleType("isaaclab.envs.mdp")
    mdp.observations = obs  # type: ignore[attr-defined]
    envs = types.ModuleType("isaaclab.envs")
    envs.mdp = mdp  # type: ignore[attr-defined]
    isaaclab = types.ModuleType("isaaclab")
    isaaclab.envs = envs  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "isaaclab", isaaclab)
    monkeypatch.setitem(sys.modules, "isaaclab.sim", sim)
    monkeypatch.setitem(sys.modules, "isaaclab.sensors", sensors)
    monkeypatch.setitem(sys.modules, "isaaclab.managers", managers)
    monkeypatch.setitem(sys.modules, "isaaclab.envs", envs)
    monkeypatch.setitem(sys.modules, "isaaclab.envs.mdp", mdp)
    monkeypatch.setitem(sys.modules, "isaaclab.envs.mdp.observations", obs)

    emb = IsaacSimEmbodiment()
    cfg = types.SimpleNamespace()
    cfg.scene = types.SimpleNamespace()
    cfg.observations = types.SimpleNamespace(policy=types.SimpleNamespace())
    cfg.num_rerenders_on_reset = 0

    emb._inject_camera(cfg)

    assert "base_rgb" in vars(cfg.scene)
    assert "base_rgb" in vars(cfg.observations.policy)
    assert cfg.num_rerenders_on_reset == 3
    assert recorded["camera_cfg"]["height"] == 224
    assert recorded["camera_cfg"]["width"] == 224
    assert recorded["obs_term"]["func"] is fake_image_fn

    from inspect_robots_isaacsim.embodiment import _CAMERA_RIG

    overrides = {"near_rgb": {"pos": (0.66, 0.42, 0.30), "rot": (0.5, 0.5, 0.5, 0.5)}}
    scoped = IsaacSimEmbodiment(
        cameras=(("base_rgb", 512, 512, 3), ("near_rgb", 512, 512, 3)),
        camera_rig_overrides=overrides,
    )
    overrides["near_rgb"]["pos"] = (9.0, 9.0, 9.0)
    recorded["camera_cfgs"].clear()
    scoped._inject_camera(cfg)
    base_cfg, near_cfg = recorded["camera_cfgs"]
    assert base_cfg["offset"]["pos"] == _CAMERA_RIG["base_rgb"]["pos"]
    assert base_cfg["offset"]["rot"] == _CAMERA_RIG["base_rgb"]["rot"]
    assert near_cfg["offset"]["pos"] == (0.66, 0.42, 0.30)
    assert near_cfg["offset"]["rot"] == (0.5, 0.5, 0.5, 0.5)
    # Partial overrides inherit the lens, and never mutate the shared default.
    assert near_cfg["spawn"]["focal_length"] == _CAMERA_RIG["near_rgb"]["focal_length"]
    assert _CAMERA_RIG["near_rgb"]["pos"] == (0.86, 0.0, 0.225)
    assert IsaacSimEmbodiment()._camera_rig_overrides == {}


# --------------------------------------------------------------------------- #
# eef_abs mode: absolute Cartesian control via Isaac's differential-IK tasks
# --------------------------------------------------------------------------- #
_EEF_SEM = ActionSemantics(
    control_mode="eef_abs_pose",
    rotation_repr="yaw_pitch",
    gripper="binary",
    frame="base",
    dim_labels=("x", "y", "z", "yaw", "pitch", "gripper"),
    max_step=(0.003, 0.003, 0.002, 0.05, 0.05, 0.0125),
)


def test_info_describes_franka_eef_abs() -> None:
    emb = IsaacSimEmbodiment(action_mode="eef_abs")
    space = emb.info.action_space
    assert space.dim == 6  # x, y, z + grasp yaw + grasp pitch + binary gripper
    sem = space.semantics
    assert sem is not None
    assert sem.control_mode == "eef_abs_pose"
    assert sem.rotation_repr == "yaw_pitch"
    assert sem.gripper == "binary"
    assert sem.dim_labels == ("x", "y", "z", "yaw", "pitch", "gripper")
    low = space.low
    high = space.high
    assert low is not None and high is not None
    # The yaw ceiling is the POUR ROLL, not a quarter turn: run11 (2026-12-01) found the
    # loaded pitch walled at -0.45 rad, leaving the roll as the only dim that lays the cup
    # over, and the pour itself asks for 1.5 rad. 1.75 keeps this bound looser than the
    # governor's 1.65 (grasp_fsm.YAW_LIMIT) so a yaw the governor accepts is never
    # silently truncated here.
    yaw_hi = np.pi / 2 + 0.18
    assert np.allclose(low, [0.15, -0.45, 0.0, -yaw_hi, -2.2, 0.0])
    assert np.allclose(high, [0.75, 0.45, 0.6, yaw_hi, 2.2, 1.0])
    # One shape-matching reference field for the move_to tool plus the raw
    # finger pair; no eef_quat (a second (4,) field would be ambiguous) and no
    # privileged cube positions (a vision policy must not see ground truth).
    state = emb.info.observation_space.state
    assert state is not None
    fields = {field.key: field.shape for field in state.fields}
    assert fields == {"eef": (6,), "gripper": (1,)}


def test_rejects_unknown_action_mode() -> None:
    with pytest.raises(ValueError, match="action_mode"):
        IsaacSimEmbodiment(action_mode="joint_vel")


def _install_fake_ik_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[type[Any], type[Any]]:
    """Install the Isaac configuration classes used by Cartesian action wiring."""
    import sys
    import types

    class _OffsetCfg:
        def __init__(self, pos: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> None:
            self.pos = pos
            self.rot = (0.0, 0.0, 0.0, 1.0)

    class _ControllerCfg:
        def __init__(
            self,
            *,
            command_type: str = "position",
            use_relative_mode: bool = False,
            ik_method: str = "dls",
            ik_params: dict[str, float] | None = None,
        ) -> None:
            self.command_type = command_type
            self.use_relative_mode = use_relative_mode
            self.ik_method = ik_method
            self.ik_params = ik_params

    class _IKActionCfg:
        OffsetCfg = _OffsetCfg

        def __init__(
            self,
            *,
            asset_name: str = "robot",
            joint_names: list[str] | None = None,
            body_name: str = "wrong_body",
            body_offset: Any = None,
            controller: Any = None,
            scale: float = 1.0,
        ) -> None:
            self.asset_name = asset_name
            self.joint_names = joint_names or []
            self.body_name = body_name
            self.body_offset = body_offset
            self.controller = controller
            self.scale = scale

    modules = {
        "isaaclab": types.ModuleType("isaaclab"),
        "isaaclab.controllers": types.ModuleType("isaaclab.controllers"),
        "isaaclab.envs": types.ModuleType("isaaclab.envs"),
        "isaaclab.envs.mdp": types.ModuleType("isaaclab.envs.mdp"),
        "isaaclab.envs.mdp.actions": types.ModuleType("isaaclab.envs.mdp.actions"),
    }
    controller_module = types.ModuleType("isaaclab.controllers.differential_ik_cfg")
    controller_module.DifferentialIKControllerCfg = _ControllerCfg  # type: ignore[attr-defined]
    action_module = types.ModuleType("isaaclab.envs.mdp.actions.actions_cfg")
    action_module.DifferentialInverseKinematicsActionCfg = _IKActionCfg  # type: ignore[attr-defined]
    modules[controller_module.__name__] = controller_module
    modules[action_module.__name__] = action_module
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return _IKActionCfg, _ControllerCfg


def test_eef_abs_aligns_existing_ik_action(monkeypatch: pytest.MonkeyPatch) -> None:
    ik_type, controller_type = _install_fake_ik_modules(monkeypatch)
    controller = controller_type(
        command_type="position",
        use_relative_mode=True,
        ik_method="pinv",
        ik_params={"k_val": 0.8},
    )
    existing = ik_type(controller=controller, scale=0.5)
    cfg = SimpleNamespace(actions=SimpleNamespace(arm_action=existing))

    IsaacSimEmbodiment(action_mode="eef_abs")._configure_eef_action(cfg)

    assert cfg.actions.arm_action is existing
    assert existing.body_name == "panda_hand"
    assert existing.body_offset.pos == (0.0, 0.0, 0.1034)
    assert existing.body_offset.rot == (0.0, 0.0, 0.0, 1.0)
    assert existing.scale == 1.0
    assert controller.command_type == "pose"
    assert controller.use_relative_mode is False
    assert controller.ik_method == "dls"
    assert controller.ik_params == {"k_val": 0.8, "lambda_val": 0.05}


def test_eef_abs_replaces_joint_action_using_explicit_or_task_joint_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ik_type, _ = _install_fake_ik_modules(monkeypatch)
    joint_action = SimpleNamespace(asset_name="franka", joint_names=["panda_joint.*"])
    cfg: dict[str, Any] = {"actions": {"arm_action": joint_action}}

    IsaacSimEmbodiment(action_mode="eef_abs")._configure_eef_action(cfg)

    configured = cfg["actions"]["arm_action"]
    assert isinstance(configured, ik_type)
    assert configured.asset_name == "franka"
    assert configured.joint_names == ["panda_joint.*"]
    assert configured.body_name == "panda_hand"
    assert configured.body_offset.pos == (0.0, 0.0, 0.1034)
    assert configured.controller.command_type == "pose"
    assert configured.controller.use_relative_mode is False
    assert configured.controller.ik_method == "dls"
    assert configured.controller.ik_params == {"lambda_val": 0.05}

    wildcard_action = SimpleNamespace(asset_name="franka", joint_names=[".*"])
    explicit_cfg = SimpleNamespace(actions=SimpleNamespace(arm_action=wildcard_action))
    IsaacSimEmbodiment(
        action_mode="eef_abs", eef_joint_names=("panda_joint1", "panda_joint2")
    )._configure_eef_action(explicit_cfg)
    assert explicit_cfg.actions.arm_action.joint_names == ["panda_joint1", "panda_joint2"]


@pytest.mark.parametrize("joint_names", [None, [".*"]])
def test_eef_abs_rejects_ambiguous_arm_joints(
    monkeypatch: pytest.MonkeyPatch, joint_names: list[str] | None
) -> None:
    _install_fake_ik_modules(monkeypatch)
    cfg = SimpleNamespace(
        actions=SimpleNamespace(arm_action=SimpleNamespace(joint_names=joint_names))
    )
    with pytest.raises(ValueError, match="eef_joint_names"):
        IsaacSimEmbodiment(action_mode="eef_abs")._configure_eef_action(cfg)


def test_eef_abs_requires_an_arm_action(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_ik_modules(monkeypatch)
    with pytest.raises(ValueError, match="no actions config"):
        IsaacSimEmbodiment(action_mode="eef_abs")._configure_eef_action(SimpleNamespace())


def test_ensure_env_installs_ik_before_making_joint_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ik_type, _ = _install_fake_ik_modules(monkeypatch)
    calls, fake_cfg = _install_fake_isaac_lab_modules(monkeypatch)
    fake_cfg.actions = SimpleNamespace(
        arm_action=SimpleNamespace(asset_name="franka", joint_names=["panda_joint.*"])
    )
    emb = IsaacSimEmbodiment(task_id="Isaac-Lift-Cube-Franka-v0", action_mode="eef_abs", cameras=())
    monkeypatch.setattr(emb, "_ensure_app", lambda: None)

    emb._ensure_env()

    assert isinstance(calls["gym_make"][1].actions.arm_action, ik_type)
    assert calls["gym_make"][1].actions.arm_action.controller.ik_params == {"lambda_val": 0.05}


def test_compatible_with_eef_policy() -> None:
    class _EefPolicy:
        def __init__(self) -> None:
            self.info = PolicyInfo(
                name="eef-stub",
                action_space=Box(shape=(6,), semantics=_EEF_SEM),
                observation_space=ObservationSpace(state_keys=frozenset({"eef"})),
            )
            self.config = PolicyConfig(action_horizon=1)

        def reset(self, scene: Scene) -> None: ...

        def act(self, observation: Observation) -> ActionChunk:  # pragma: no cover
            from inspect_robots import Action

            return ActionChunk(actions=[Action(data=np.zeros(6))])

    report = check_compatibility(_EefPolicy(), IsaacSimEmbodiment(action_mode="eef_abs"))
    assert report.ok, report.errors


class _RecordingFakeIsaacEnv(_FakeIsaacEnv):
    """Fake env that records the action vectors the adapter hands to Isaac."""

    def __init__(self, action_dim: int) -> None:
        super().__init__(action_dim)
        self.seen: list[np.ndarray] = []

    def step(self, action: Any) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
        self.seen.append(np.asarray(action).reshape(-1))
        return super().step(action)


def _inject_recording_fake(emb: IsaacSimEmbodiment) -> _RecordingFakeIsaacEnv:
    fake = _RecordingFakeIsaacEnv(emb.info.action_space.dim)
    emb._env = fake
    emb._torch = _FakeTorch()
    return fake


def test_step_expands_eef_action_and_maps_gripper() -> None:
    from inspect_robots import Action

    emb = IsaacSimEmbodiment(action_mode="eef_abs")
    fake = _inject_recording_fake(emb)
    emb.reset(Scene(id="s", instruction="grasp"))
    result = emb.step(Action(data=np.array([0.4, 0.05, 0.15, 0.0, 0.3], dtype=np.float32)))
    assert len(fake.seen) == 1
    sent = fake.seen[0]
    assert sent.shape == (8,)
    # Reset fixes the top-down grasp quat (1,0,0,0) (x,y,z,w). The IK term carries
    # body_offset=(0,0,0.1034), so the action's xyz is already expressed in the
    # ee_frame the task observes: the commanded point goes out unchanged.
    # A legacy 5-D command (no pitch dim) plays upright.
    assert np.allclose(sent[:3], [0.4, 0.05, 0.15], atol=1e-6)
    assert np.allclose(sent[3:7], [1.0, 0.0, 0.0, 0.0])  # top-down (x,y,z,w)
    assert sent[7] == -1.0  # fraction 0.3 <= close threshold: binary close
    assert result.observation.state["eef"].shape == (6,)
    assert {"eef", "gripper"} <= set(result.observation.state)
    # Privileged cube centroids must not leak into the policy observation.
    assert "cube_positions" not in result.observation.state


def test_expand_eef_action_passes_commanded_point_through() -> None:
    from inspect_robots_isaacsim.embodiment import (
        _EEF_TOP_DOWN_QUAT_XYZW,
        _quat_mul_xyzw,
        _quat_yaw_xyzw,
        _yaw_quat_xyzw,
    )

    emb = IsaacSimEmbodiment(action_mode="eef_abs")
    # The IK term's body_offset already moves the action into the observed
    # ee_frame, so no command-side offset may be applied: subtracting the hand
    # offset here delivered every move 103.4 mm short along the grasp axis.
    expanded = emb._expand_eef_action(np.array([0.5, 0.0, 0.2, 0.0, 0.9]))
    assert np.allclose(expanded[:3], [0.5, 0.0, 0.2], atol=1e-6)
    assert np.allclose(expanded[3:7], [1.0, 0.0, 0.0, 0.0])
    # The gripper fraction passes through here; step() maps it to the binary
    # close/open command.
    assert np.isclose(float(expanded[7]), 0.9)
    # A commanded yaw rotates the jaws about world +z on top of the top-down
    # pose; it must not shift the commanded point either.
    yaw = np.pi / 2
    expanded = emb._expand_eef_action(np.array([0.5, 0.0, 0.2, yaw, 0.9]))
    assert np.allclose(expanded[:3], [0.5, 0.0, 0.2], atol=1e-6)
    # Rz(90)@R_topdown is a 180 deg rotation about (1,1,0)/sqrt2 -> quat (s,s,0,0).
    s = np.sqrt(0.5)
    assert np.allclose(expanded[3:7], [s, s, 0.0, 0.0], atol=1e-6)
    # The readback yaw convention round-trips the commanded yaw.
    for angle in (-1.0, 0.0, 0.7):
        quat = _quat_mul_xyzw(_yaw_quat_xyzw(angle), _EEF_TOP_DOWN_QUAT_XYZW)
        assert np.isclose(_quat_yaw_xyzw(quat), angle, atol=1e-9)


def test_capture_fixed_orientation_is_top_down() -> None:
    emb = IsaacSimEmbodiment(action_mode="eef_abs")
    # The grasp orientation is a canonical top-down pose, independent of the
    # (tilted) reset orientation, so low reaches stay well-conditioned.
    emb._capture_fixed_orientation(object())
    quat = emb._fixed_quat
    assert quat is not None and np.allclose(quat, [1.0, 0.0, 0.0, 0.0])
    emb._capture_fixed_orientation({"eef_quat": np.array([[0.0, 2.0, 0.0, 0.0]])})
    quat = emb._fixed_quat
    assert quat is not None and np.allclose(quat, [1.0, 0.0, 0.0, 0.0])


def test_expand_eef_action_pitch_tilts_toward_arm() -> None:
    from inspect_robots_isaacsim.embodiment import _quat_rotate_xyzw

    emb = IsaacSimEmbodiment(action_mode="eef_abs")
    # 90 deg pitch about world +y points the hand's grasp axis (its +z, which
    # is straight down at pitch 0) at world -x (the arm side).
    expanded = emb._expand_eef_action(np.array([0.5, 0.0, 0.3, 0.0, np.pi / 2, 1.0]))
    down = _quat_rotate_xyzw(expanded[3:7].astype(np.float64), np.array([0.0, 0.0, 1.0]))
    assert np.allclose(down, [-1.0, 0.0, 0.0], atol=1e-6)
    # The commanded point is the ee_frame itself, whatever the tilt: no offset
    # may be rotated in or subtracted, or the grasp lands a hand-length off.
    assert np.allclose(expanded[:3], [0.5, 0.0, 0.3], atol=1e-6)


def test_expand_eef_action_negative_pitch_approaches_along_plus_x() -> None:
    from inspect_robots_isaacsim.embodiment import _quat_rotate_xyzw

    emb = IsaacSimEmbodiment(action_mode="eef_abs")
    # The pour's mirror pose: -90 deg points the grasp axis toward world +x, so
    # the open hand approaches the cup from the arm side. A cup held UPRIGHT in
    # this grip pours toward +x between level and vertical, which is where the
    # receiver sits.
    expanded = emb._expand_eef_action(np.array([0.5, 0.0, 0.3, 0.0, -np.pi / 2, 1.0]))
    grasp_axis = _quat_rotate_xyzw(expanded[3:7].astype(np.float64), np.array([0.0, 0.0, 1.0]))
    assert np.allclose(grasp_axis, [1.0, 0.0, 0.0], atol=1e-6)
    assert np.allclose(expanded[:3], [0.5, 0.0, 0.3], atol=1e-6)


def test_camera_calibration_resolves_a_depth_stream_to_its_sensor() -> None:
    """``base_depth`` is a view of the ``base_rgb`` sensor, not a scene entity.

    ``contribute_tools`` hands the servo tool the declared stream name, so a
    calibration request under that name must find the shared physical camera.
    Looking the stream name up in the scene raised KeyError, which made
    ``servo_grasp`` refuse every call with "camera calibration unavailable".
    """
    emb = IsaacSimEmbodiment(action_mode="eef_abs")
    camera = SimpleNamespace(
        data=SimpleNamespace(
            pos_w=SimpleNamespace(torch=np.array([[1.0, 0.0, 0.4]])),
            quat_w_ros=SimpleNamespace(torch=np.array([[-0.61237, -0.61237, 0.35355, 0.35355]])),
            intrinsic_matrices=SimpleNamespace(torch=np.zeros((1, 3, 3))),
        )
    )
    emb._env = SimpleNamespace(unwrapped=SimpleNamespace(scene={"base_rgb": camera}))

    for name in ("base_rgb", "base_depth"):
        calibration = emb._camera_calibration(name, 512, 512)
        assert calibration is not None, name
        assert calibration.fx > 0.0


def test_pitch_yaw_readback_round_trip() -> None:
    from inspect_robots_isaacsim.embodiment import (
        _EEF_TOP_DOWN_QUAT_XYZW,
        _pitch_quat_xyzw,
        _quat_mul_xyzw,
        _quat_yaw_pitch_xyzw,
        _yaw_quat_xyzw,
    )

    # Command -> measured quat -> readback must recover both angles in the
    # action's [yaw, pitch] slot order, and the extractor must agree with the
    # legacy yaw-only one at pitch zero.
    for pitch, yaw in ((0.0, 0.0), (0.0, 0.6), (1.4, -0.3), (2.0, 0.7), (0.8, 0.0)):
        quat = _quat_mul_xyzw(
            _pitch_quat_xyzw(pitch), _quat_mul_xyzw(_yaw_quat_xyzw(yaw), _EEF_TOP_DOWN_QUAT_XYZW)
        )
        got = _quat_yaw_pitch_xyzw(quat)
        assert np.allclose(got, [yaw, pitch], atol=1e-9), (pitch, yaw, got)


def test_eef_state_keeps_yaw_before_pitch() -> None:
    """The 6-D readback must fill the action's ``[.., yaw, pitch, grip]`` slots.

    A transposed pair is invisible in isolation and wrecked the first live pour
    run: commanding ``pitch`` tilted the hand correctly, but the tilt came back in
    the ``yaw`` slot, so the next ``move_to`` inherited that number as a yaw
    change and the governor rightly refused to rotate a grasped object. The agent
    concluded its tilt axis was broken and burned the episode on misdiagnosis.
    """
    from inspect_robots_isaacsim.embodiment import (
        _EEF_TOP_DOWN_QUAT_XYZW,
        _pitch_quat_xyzw,
        _quat_mul_xyzw,
        _yaw_quat_xyzw,
    )

    emb = IsaacSimEmbodiment(action_mode="eef_abs")
    yaw, pitch = 0.3, 1.1
    quat = _quat_mul_xyzw(
        _pitch_quat_xyzw(pitch),
        _quat_mul_xyzw(_yaw_quat_xyzw(yaw), _EEF_TOP_DOWN_QUAT_XYZW),
    )
    group = {
        "eef_pos": np.array([[0.5, 0.0, 0.25]], dtype=np.float32),
        "eef_quat": np.asarray([quat], dtype=np.float32),
        "gripper": np.array([[0.04, -0.04]], dtype=np.float32),
    }
    state = emb._eef_state(group)
    assert state.shape == (6,)
    assert np.allclose(state[:3], [0.5, 0.0, 0.25], atol=1e-6)
    assert np.isclose(state[3], yaw, atol=1e-5), state
    assert np.isclose(state[4], pitch, atol=1e-5), state


def test_eef_state_gripper_slot_is_the_command_not_the_pads() -> None:
    """Holding a cup must not turn every later move into a refused 'open'.

    Isaac's gripper action is binary, so with a 56 mm cup in a 80 mm jaw the
    pads are stuck at 70 % travel for the rest of the lift while the command
    says 'closed'. Reporting the measurement made move_to interpolate down from
    it, and the governor's anti-drop latch (rightly) rejected any path that
    looked like an open - which blocked lifting the cup at all.
    """
    from inspect_robots import Action

    emb = IsaacSimEmbodiment(action_mode="eef_abs")
    _inject_recording_fake(emb)
    emb.reset(Scene(id="s", instruction="pour"))
    emb.step(Action(data=np.array([0.55, 0.0, 0.03, 0.0, 0.0, 0.0], dtype=np.float32)))
    group = {
        "eef_pos": np.array([[0.55, 0.0, 0.036]], dtype=np.float32),
        "eef_quat": np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        "gripper": np.array([[0.0278, -0.0286]], dtype=np.float32),  # pads on the cup
    }
    assert np.isclose(emb._eef_state(group)[5], 0.0)  # the setpoint, not ~0.70
    # Before any command the slot has nothing to echo and falls back to the pads.
    emb._grip_setpoint = None
    assert emb._eef_state(group)[5] > 0.5


def test_viewport_framing_is_opt_in_and_reaches_only_the_gui_camera() -> None:
    """Pulling the global view closer must never be able to move a policy sensor.

    Isaac opens its Kit viewport ~10 m up the world diagonal, so the recorded
    MP4 and the live window both start with the table in a tenth of the frame and
    the first thing a human does is scroll to zoom. The adapter can now dolly that
    camera in. Two properties make that safe enough to be a default:

    (1) it happens only when a caller asks (every other task, and every headless
        eval, keeps Isaac's framing), and a nonsense zoom becomes the nearest
        legal value instead of a ConfigError - a viewing nicety must not be able
        to stop a run;
    (2) it goes through ``omni.kit.viewport``, the GUI camera, and never through
        ``_CAMERA_RIG``, which is what the task's observation cameras are built
        from. Reframing the human's view must not re-aim the robot's.
    """
    assert IsaacSimEmbodiment()._viewport_view is None, "framing must be opt-in"

    emb = IsaacSimEmbodiment(viewport_view=(0.45, 0.0, 0.12), viewport_zoom=0.3)
    assert emb._viewport_view == (0.45, 0.0, 0.12)
    assert emb._viewport_zoom == 0.3
    assert emb._view_applied is False  # nothing is touched until a viewport exists

    assert IsaacSimEmbodiment(viewport_zoom=0.0)._viewport_zoom == 0.02
    assert IsaacSimEmbodiment(viewport_zoom=5.0)._viewport_zoom == 1.0
    # A tuple of ints is a tuple of floats: the arithmetic below is pxr's.
    assert all(
        isinstance(v, float) for v in IsaacSimEmbodiment(viewport_view=(1, 2, 3))._viewport_view
    )

    import ast
    import inspect
    from pathlib import Path

    from inspect_robots_isaacsim import embodiment as embodiment_module

    tree = ast.parse(Path(inspect.getsourcefile(embodiment_module) or "").read_text())
    apply_fn = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_apply_viewport_view"
    )
    body = ast.unparse(apply_fn)
    assert "omni.kit.viewport" in body, body[:200]
    assert "_CAMERA_RIG" not in body, "the framing must not read the policy rig"


# --------------------------------------------------------------------------- #
# M1: environment-factory injection and per-embodiment depth streams.
#
# The r1 cannot be expressed as an Isaac Lab task (16 joints, two arms, its own
# link names), so it supplies a gym-shaped environment through ``env_factory``.
# The factory path must never touch ``parse_env_cfg``/``gym.make`` - otherwise
# the r1 would still need a registered stock task id - and the default path must
# stay byte-for-byte the old one.
# --------------------------------------------------------------------------- #
class _FactoryEnv:
    """Minimal gym-shaped environment: only what the adapter actually calls."""

    def __init__(self) -> None:
        self.reset_calls = 0
        self.step_calls = 0
        self.close_calls = 0
        self.unwrapped = SimpleNamespace(scene={})

    def _obs(self) -> dict[str, dict[str, np.ndarray]]:
        return {
            "policy": {
                "eef_pos": np.array([[0.55, -0.18, 1.0]], dtype=np.float32),
                "eef_quat": np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
                "gripper": np.array([[0.0]], dtype=np.float32),
            }
        }

    def reset(self, seed: int | None = None) -> tuple[Any, dict[str, Any]]:
        self.reset_calls += 1
        return self._obs(), {}

    def step(self, action: Any) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
        self.step_calls += 1
        return (
            self._obs(),
            np.array([0.0]),
            np.array([False]),
            np.array([False]),
            {"success": False},
        )

    def close(self) -> None:
        self.close_calls += 1


def test_env_factory_builds_the_env_without_the_gym_task_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from inspect_robots import Action

    built: list[_FactoryEnv] = []

    def factory() -> _FactoryEnv:
        env = _FactoryEnv()
        built.append(env)
        return env

    emb = IsaacSimEmbodiment(
        task_id="Isaac-Lift-Cube-Franka-v0",
        action_mode="eef_abs",
        cameras=(),
        env_factory=factory,
    )
    monkeypatch.setattr(emb, "_ensure_app", lambda: None)

    env = emb._ensure_env()
    assert env is built[0]
    assert emb._ensure_env() is env
    assert len(built) == 1  # cached: reset/step reuse the same environment

    emb._torch = _FakeTorch()  # _ensure_app normally sets this; the test mocks it out
    result = emb.step(Action(data=np.array([0.55, -0.18, 1.0, 0.0, 0.0, 1.0])))
    assert built[0].reset_calls == 0
    assert built[0].step_calls == 1
    assert result.info["success"] is False
    # eef_abs state is assembled from the factory environment's own keys.
    assert set(result.observation.state) == {"eef", "gripper"}

    emb.close()
    assert built[0].close_calls == 1
    assert emb._env is None


def test_env_factory_is_not_called_before_the_app_boots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def factory() -> _FactoryEnv:
        calls.append("factory")
        return _FactoryEnv()

    emb = IsaacSimEmbodiment(cameras=(), env_factory=factory)
    monkeypatch.setattr(emb, "_ensure_app", lambda: calls.append("app"))
    emb._ensure_env()
    assert calls == ["app", "factory"]


def test_depth_streams_are_per_embodiment_and_default_to_the_stock_one() -> None:
    from inspect_robots.embodiment import CAMERA_CALIBRATION, METRIC_DEPTH

    stock = IsaacSimEmbodiment()
    assert stock._depth_streams == {"base_depth": ("base_rgb", 0.1, 2.0)}
    # The default camera list declares only base_rgb, so depth is opt-in: the
    # stock joint_pos profile must not advertise a stream it never renders.
    assert METRIC_DEPTH not in stock.info.capabilities
    with_depth = IsaacSimEmbodiment(
        cameras=(("base_rgb", 224, 224, 3), ("base_depth", 224, 224, 1))
    )
    assert METRIC_DEPTH in with_depth.info.capabilities

    streams = {"right_depth": ("right_rgb", 0.05, 3.0)}
    emb = IsaacSimEmbodiment(
        cameras=(("right_rgb", 640, 480, 3), ("right_depth", 640, 480, 1)),
        depth_streams=streams,
    )
    assert emb._depth_streams == streams
    assert streams is not emb._depth_streams  # copied: caller mutation cannot leak
    assert {METRIC_DEPTH, CAMERA_CALIBRATION} <= emb.info.capabilities
    # Declaring only the depth stream is enough: camera injection pulls its
    # source sensor in even when that sensor's own RGB stream is not declared.
    lonely = IsaacSimEmbodiment(
        cameras=(("right_depth", 640, 480, 1),),
        depth_streams=streams,
    )
    assert METRIC_DEPTH in lonely.info.capabilities


def test_eef_workspace_limits_are_configurable() -> None:
    # The stock z ceiling is 0.6, which is below the r1 table at 0.867; the
    # first r1 LLM run clamped every grasp target there and dove the arm.
    assert IsaacSimEmbodiment(action_mode="eef_abs").info.action_space.high[2] == 0.6
    emb = IsaacSimEmbodiment(
        action_mode="eef_abs",
        cameras=(),
        eef_workspace_limits=(
            (0.15, 0.75),
            (-0.45, 0.45),
            (0.85, 1.40),
            (-1.75, 1.75),
            (-2.2, 2.2),
        ),
    )
    assert emb.info.action_space.dim == 6
    assert emb.info.action_space.low[2] == 0.85
    assert emb.info.action_space.high[2] == 1.40
    with pytest.raises(ValueError):
        IsaacSimEmbodiment(action_mode="eef_abs", eef_workspace_limits=((0.0, 1.0),))
