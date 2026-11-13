"""Tests for the Isaac Lab embodiment adapter.

These run on any machine — Isaac Sim is NOT required. They verify the parts that
matter before a simulator ever boots: the declared spaces/semantics, protocol
conformance, registry resolution, Inspect Robots compatibility checking, and that
calling reset() without Isaac fails with a clear, actionable error.
"""

from __future__ import annotations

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

    recorded: dict[str, Any] = {}

    def fake_camera_cfg(**kwargs: Any) -> object:
        recorded["camera_cfg"] = kwargs
        return object()

    def fake_offset_cfg(**kwargs: Any) -> object:
        recorded["offset"] = kwargs
        return object()

    fake_camera_cfg.OffsetCfg = fake_offset_cfg  # type: ignore[attr-defined]

    def fake_pinhole(**kwargs: Any) -> object:
        recorded["pinhole"] = kwargs
        return object()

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


# --------------------------------------------------------------------------- #
# eef_abs mode: absolute Cartesian control via Isaac's differential-IK tasks
# --------------------------------------------------------------------------- #
_EEF_SEM = ActionSemantics(
    control_mode="eef_abs_pose",
    rotation_repr="none",
    gripper="binary",
    frame="base",
    dim_labels=("x", "y", "z", "yaw", "gripper"),
    max_step=(0.003, 0.003, 0.002, 0.05, 0.0125),
)


def test_info_describes_franka_eef_abs() -> None:
    emb = IsaacSimEmbodiment(action_mode="eef_abs")
    space = emb.info.action_space
    assert space.dim == 5  # x, y, z + grasp yaw + binary gripper
    sem = space.semantics
    assert sem is not None
    assert sem.control_mode == "eef_abs_pose"
    assert sem.rotation_repr == "none"
    assert sem.gripper == "binary"
    assert sem.dim_labels == ("x", "y", "z", "yaw", "gripper")
    low = space.low
    high = space.high
    assert low is not None and high is not None
    assert np.allclose(low, [0.15, -0.45, 0.0, -np.pi / 2, 0.0])
    assert np.allclose(high, [0.75, 0.45, 0.6, np.pi / 2, 1.0])
    # One shape-matching reference field for the move_to tool plus the raw
    # finger pair; no eef_quat (a second (4,) field would be ambiguous) and no
    # privileged cube positions (a vision policy must not see ground truth).
    state = emb.info.observation_space.state
    assert state is not None
    fields = {field.key: field.shape for field in state.fields}
    assert fields == {"eef": (5,), "gripper": (1,)}


def test_rejects_unknown_action_mode() -> None:
    with pytest.raises(ValueError, match="action_mode"):
        IsaacSimEmbodiment(action_mode="joint_vel")


def test_compatible_with_eef_policy() -> None:
    class _EefPolicy:
        def __init__(self) -> None:
            self.info = PolicyInfo(
                name="eef-stub",
                action_space=Box(shape=(5,), semantics=_EEF_SEM),
                observation_space=ObservationSpace(state_keys=frozenset({"eef"})),
            )
            self.config = PolicyConfig(action_horizon=1)

        def reset(self, scene: Scene) -> None: ...

        def act(self, observation: Observation) -> ActionChunk:  # pragma: no cover
            from inspect_robots import Action

            return ActionChunk(actions=[Action(data=np.zeros(5))])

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
    # Reset fixes the top-down grasp quat (1,0,0,0) (x,y,z,w): 180 deg about x
    # maps hand +z -> world -z, so the hand-offset compensation ADDS 0.1034 to
    # the commanded z (hand sits above the observed ee point). yaw=0 keeps it.
    assert np.allclose(sent[:3], [0.4, 0.05, 0.15 + 0.1034], atol=1e-6)
    assert np.allclose(sent[3:7], [1.0, 0.0, 0.0, 0.0])  # top-down (x,y,z,w)
    assert sent[7] == -1.0  # fraction 0.3 <= close threshold: binary close
    assert result.observation.state["eef"].shape == (5,)
    assert {"eef", "gripper"} <= set(result.observation.state)
    # Privileged cube centroids must not leak into the policy observation.
    assert "cube_positions" not in result.observation.state


def test_expand_eef_action_rotates_hand_offset() -> None:
    from inspect_robots_isaacsim.embodiment import (
        _EEF_TOP_DOWN_QUAT_XYZW,
        _quat_mul_xyzw,
        _quat_yaw_xyzw,
        _yaw_quat_xyzw,
    )

    emb = IsaacSimEmbodiment(action_mode="eef_abs")
    # No reset: the base orientation falls back to the canonical top-down pose,
    # whose 180 deg about x maps z -> -z, so the compensation ADDS 0.1034.
    expanded = emb._expand_eef_action(np.array([0.5, 0.0, 0.2, 0.0, 0.9]))
    assert np.allclose(expanded[:3], [0.5, 0.0, 0.2 + 0.1034], atol=1e-6)
    assert np.allclose(expanded[3:7], [1.0, 0.0, 0.0, 0.0])
    # The gripper fraction passes through here; step() maps it to the binary
    # close/open command.
    assert np.isclose(float(expanded[7]), 0.9)
    # A commanded yaw rotates the jaws about world +z on top of the top-down
    # pose; Rz leaves the z offset unchanged, so the compensation stays +0.1034.
    yaw = np.pi / 2
    expanded = emb._expand_eef_action(np.array([0.5, 0.0, 0.2, yaw, 0.9]))
    assert np.allclose(expanded[:3], [0.5, 0.0, 0.2 + 0.1034], atol=1e-6)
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
