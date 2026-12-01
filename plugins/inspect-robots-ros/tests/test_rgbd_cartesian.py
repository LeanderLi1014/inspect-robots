from __future__ import annotations

import base64
from typing import Any

import numpy as np
import pytest
from _stub_server import StubRosbridgeServer
from inspect_robots_tasks import pour_task
from test_ros_embodiment import (
    _compressed_image_message,
    _joint_message,
    _pose_message,
    _ready_embodiment,
    _topic_streams,
)

from inspect_robots import Action
from inspect_robots.compat import assert_compatible
from inspect_robots.errors import CompatibilityError
from inspect_robots.scene import Scene
from inspect_robots_ros._msgs import (
    build_pose_stamped,
    message_type,
    parse_camera_info,
    parse_metric_depth,
    parse_pose_stamped,
)
from inspect_robots_ros.embodiment import RosEmbodiment


def _depth_message(value: float = 1.0) -> dict[str, Any]:
    padded = np.full((2, 4), np.nan, dtype=">f4")
    padded[:, :3] = value
    padded[0, 0] = np.nan
    return {
        "encoding": "32FC1",
        "height": 2,
        "width": 3,
        "step": 16,
        "data": base64.b64encode(padded.tobytes()).decode("ascii"),
    }


def _info_message() -> dict[str, Any]:
    return {"height": 2, "width": 3, "k": [100.0, 0.0, 1.5, 0.0, 100.0, 1.0, 0.0, 0.0, 1.0]}


def _cartesian_kwargs() -> dict[str, Any]:
    return {
        "joints": ("joint_1", "joint_2"),
        "action_low": (0.1, -0.5, 0.0, -3.14, -3.14, 0.0),
        "action_high": (0.9, 0.5, 0.5, 3.14, 3.14, 1.0),
        "gripper_topic": "/gripper/command",
        "gripper_joint": "finger",
        "gripper_low": 0.0,
        "gripper_high": 0.08,
        "eef_pose_topic": "/eef_pose",
        "cartesian_command_topic": "/cartesian/command",
        "cartesian_frame": "base_link",
        "cameras": {"wrist": ("/camera/compressed", 2, 3)},
        "depth_topics": {"wrist": "/camera/depth"},
        "camera_info_topics": {"wrist": "/camera/info"},
        # Camera optical frame -> base: translate one metre up, no rotation.
        "camera_to_base": {"wrist": (0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0)},
        "servo_workspace": (0.2, 0.8, -0.3, 0.3),
        "servo_roi": (0.25, 0.75, -0.2, 0.2),
        "reset_service": "/reset",
        "simulated": True,
    }


def test_metric_depth_decodes_big_endian_padding_and_invalid_samples() -> None:
    parsed = parse_metric_depth(_depth_message(0.75))
    assert parsed.shape == (2, 3)
    assert parsed.dtype == np.float64
    assert np.isnan(parsed[0, 0])
    np.testing.assert_array_equal(parsed[0, 1:], [0.75, 0.75])
    np.testing.assert_array_equal(parsed[1], [0.75, 0.75, 0.75])
    with pytest.raises(ValueError, match="32FC1"):
        parse_metric_depth({**_depth_message(), "encoding": "16UC1"})
    with pytest.raises(ValueError, match="base64"):
        parse_metric_depth({**_depth_message(), "data": "!"})
    with pytest.raises(ValueError, match="row padding"):
        parse_metric_depth({**_depth_message(), "step": 17})


def test_camera_info_and_cartesian_pose_are_versioned() -> None:
    k, width, height = parse_camera_info(_info_message())
    assert (width, height) == (3, 2)
    assert k[0] == k[4] == 100.0
    message = build_pose_stamped([0.4, 0.0, 0.08, 0.0, np.pi / 2], frame_id="base_link")
    pose = parse_pose_stamped(message)
    np.testing.assert_allclose(pose[:3], [0.4, 0.0, 0.08], atol=1e-12)
    np.testing.assert_allclose(pose[3:], [2**-0.5, 0.0, 2**-0.5, 0.0], atol=1e-12)
    assert message_type("image", 2) == "sensor_msgs/msg/Image"
    assert message_type("camera_info", 1) == "sensor_msgs/CameraInfo"


def test_yaw_pitch_pose_round_trips_with_nonzero_angles() -> None:
    for pitch in (0.9, 2.0):
        message = build_pose_stamped([0.4, 0.1, 0.2, 0.6, pitch], frame_id="base_link")
        action = RosEmbodiment._eef_action(parse_pose_stamped(message), 0.7)
        np.testing.assert_allclose(action, [0.4, 0.1, 0.2, 0.6, pitch, 0.7], atol=1e-12)


def test_non_unit_extrinsics_normalize_rotation_without_scaling_translation() -> None:
    embodiment = RosEmbodiment(
        **{
            **_cartesian_kwargs(),
            "camera_to_base": {"wrist": (1.0, 2.0, 3.0, 2.0, 0.0, 0.0, 0.0)},
        }
    )
    transform = embodiment.camera_to_base["wrist"]
    np.testing.assert_array_equal(transform[:3], [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(transform[3:], [1.0, 0.0, 0.0, 0.0])
    embodiment.close()


def test_cartesian_info_declares_only_configured_capabilities() -> None:
    embodiment = RosEmbodiment(**_cartesian_kwargs())
    assert embodiment.info.action_space.shape == (6,)
    semantics = embodiment.info.action_space.semantics
    assert semantics is not None
    assert semantics.control_mode == "eef_abs_pose"
    assert semantics.rotation_repr == "yaw_pitch"
    assert embodiment.info.observation_space.state_keys >= {"eef", "gripper", "joint_pos"}
    assert {
        "rgb",
        "metric_depth",
        "camera_calibration",
        "eef_pose_feedback",
        "cartesian_control",
        "grasp_tools",
    } <= embodiment.info.capabilities
    assert "privileged_success" not in embodiment.info.capabilities
    embodiment.close()


def test_neutral_pour_binds_to_cartesian_ros_and_rejects_depthless_ros() -> None:
    embodiment = RosEmbodiment(**_cartesian_kwargs())
    policy = type(
        "Policy",
        (),
        {
            "info": type(
                "Info",
                (),
                {
                    "action_space": embodiment.info.action_space,
                    "observation_space": embodiment.info.observation_space,
                    "control_hz": embodiment.info.control_hz,
                },
            )()
        },
    )()
    assert_compatible(policy, embodiment, pour_task())
    kwargs = _cartesian_kwargs()
    kwargs.pop("depth_topics")
    kwargs.pop("camera_info_topics")
    kwargs.pop("camera_to_base")
    depthless = RosEmbodiment(**kwargs)
    with pytest.raises(CompatibilityError, match="metric_depth"):
        assert_compatible(policy, depthless, pour_task())
    embodiment.close()
    depthless.close()


def test_cartesian_step_publishes_pose_gripper_and_shared_provider() -> None:
    embodiment, client, _clock = _ready_embodiment(**_cartesian_kwargs())
    client.put("/camera/depth", _depth_message())
    client.put("/camera/info", _info_message())

    def fresh(topic: str, _msg: Any) -> None:
        if topic in ("/cartesian/command", "/gripper/command"):
            current = client.samples[embodiment.joint_states_topic]
            client.put(embodiment.joint_states_topic, current.msg)

    client.on_publish = fresh
    result = embodiment.step(Action(data=np.array([0.4, 0.0, 0.08, 0.0, np.pi / 2, 1.0])))
    publishes = [op for op in client.operations if op[0] == "publish"]
    assert [op[1] for op in publishes] == ["/cartesian/command", "/gripper/command"]
    assert publishes[0][2]["header"]["frame_id"] == "base_link"
    np.testing.assert_allclose(
        [publishes[0][2]["pose"]["orientation"][key] for key in ("x", "y", "z", "w")],
        [0.0, 2**-0.5, 0.0, 2**-0.5],
        atol=1e-12,
    )
    assert publishes[1][2] == {"data": [0.08]}
    assert result.observation.state["eef"].shape == (6,)
    depth = embodiment.metric_depth("wrist")
    assert depth is not None
    assert depth.shape == (2, 3)
    calibration = embodiment.camera_calibration("wrist", 3, 2)
    assert calibration is not None
    assert calibration.fx == 100.0
    np.testing.assert_array_equal(calibration.translation, [0.0, 0.0, 1.0])
    tools = embodiment.contribute_tools(embodiment.info.action_space)
    assert {tool.name for tool in tools} == {"servo_grasp", "set_roi"}
    assert embodiment.set_search_roi((-1.0, 2.0, -2.0, 2.0)) == (0.2, 0.8, -0.3, 0.3)
    assert embodiment.set_search_roi((2.0, 3.0, 0.0, 1.0)) is None
    assert embodiment.health().ok
    embodiment.close()


def test_real_prepare_requires_physical_or_operator_reset_without_motion() -> None:
    embodiment = RosEmbodiment(**{**_cartesian_kwargs(), "simulated": False, "reset_service": None})
    readiness = embodiment.prepare_trial(Scene(id="s", instruction="pour"))
    assert not readiness.ready
    assert "reset_service" in readiness.reason
    embodiment.home()
    embodiment.park()
    embodiment.close()


def test_rosbridge_stub_runs_aligned_rgbd_cartesian_episode(
    stub_server: StubRosbridgeServer,
) -> None:
    image = np.zeros((2, 3, 3), dtype=np.uint8)
    messages = {
        "/joint_states": _joint_message(),
        "/eef_pose": _pose_message(),
        "/camera/compressed": _compressed_image_message(image, "PNG", "png"),
        "/camera/depth": _depth_message(),
        "/camera/info": _info_message(),
    }
    embodiment = RosEmbodiment(url=stub_server.url, **_cartesian_kwargs())
    try:
        with _topic_streams(stub_server, messages, interval_s=0.005):
            observation = embodiment.reset(Scene(id="s", instruction="pour"))
            assert observation.state["eef"].shape == (6,)
            result = embodiment.step(Action(data=np.array([0.4, 0.0, 0.08, 0.0, np.pi / 2, 0.0])))
            assert result.observation.images["wrist"].shape == (2, 3, 3)
        stub_server.wait_for(
            lambda ops: any(
                op.get("op") == "publish" and op.get("topic") == "/cartesian/command" for op in ops
            )
        )
        assert embodiment.health().ok
    finally:
        embodiment.close()
