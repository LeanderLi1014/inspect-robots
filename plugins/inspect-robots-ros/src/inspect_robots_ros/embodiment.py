"""Expose ROS robots and rosbridge streams through the embodiment contract.

The adapter is configuration-driven and ROS-free on the evaluation machine.
Construction builds only static spaces; the websocket connects lazily on the
first reset. Commands are sleep-gated before the arm publish, then paired with
a sequence-newer joint-state message before an observation is returned.
"""

from __future__ import annotations

import math
import sys
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np

from inspect_robots import (
    Action,
    ActionSemantics,
    Box,
    CameraSpec,
    EmbodimentBase,
    EmbodimentInfo,
    Observation,
    ObservationSpace,
    Scene,
    StateField,
    StateSpec,
    StepResult,
)
from inspect_robots.embodiment import (
    CAMERA_CALIBRATION,
    CARTESIAN_CONTROL,
    EEF_POSE_FEEDBACK,
    GRASP_TOOLS,
    METRIC_DEPTH,
    RESETTABLE,
    RGB,
    SELF_PACED,
    HealthCheck,
    HealthReport,
    Readiness,
)
from inspect_robots.spaces import CANONICAL_STATE_UNITS
from inspect_robots_ros._client import RosbridgeClient, TopicSample
from inspect_robots_ros._msgs import (
    MessageKind,
    build_float64_multi_array,
    build_gripper_command,
    build_joint_trajectory,
    build_pose_stamped,
    message_type,
    parse_camera_info,
    parse_compressed_image,
    parse_joint_state,
    parse_metric_depth,
    parse_pose_stamped,
)

_PREFLIGHT_SUBSCRIPTION_ID = "inspect-robots-preflight-joint-states"
_JOINT_SUBSCRIPTION_ID = "inspect-robots-joint-states"
_EEF_SUBSCRIPTION_ID = "inspect-robots-eef-pose"


@dataclass(frozen=True)
class _CameraConfig:
    topic: str
    height: int
    width: int
    depth_topic: str | None = None
    info_topic: str | None = None


NumericList = str | int | float | Sequence[float]
JointList = str | Sequence[str]
CameraMap = Mapping[str, tuple[str, int, int]]
TopicMap = Mapping[str, str]
ExtrinsicsMap = Mapping[str, Sequence[float]]


def _parse_joints(value: JointList | None) -> tuple[str, ...]:
    if value is None:
        raise ValueError("joints is required; pass -E joints=joint1,joint2,...")
    if isinstance(value, str):
        joints = tuple(item.strip() for item in value.split(",") if item.strip())
    else:
        joints = tuple(str(item).strip() for item in value if str(item).strip())
    if not joints:
        raise ValueError("joints must contain at least one joint name")
    duplicates = sorted({name for name in joints if joints.count(name) > 1})
    if duplicates:
        raise ValueError(
            f"joints contains duplicate names {duplicates}; each arm joint must be unique"
        )
    return joints


def _parse_numeric_list(value: NumericList | None, arg: str) -> tuple[float, ...]:
    if value is None:
        raise ValueError(f"{arg} is required; pass one numeric bound per configured arm joint")
    raw: Sequence[Any]
    if isinstance(value, str):
        raw = tuple(item.strip() for item in value.split(",") if item.strip())
    elif isinstance(value, (int, float)):
        raw = (value,)
    else:
        raw = value
    try:
        parsed = tuple(float(item) for item in raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{arg} must be a comma-separated list of numbers") from exc
    if not parsed:
        raise ValueError(f"{arg} must contain at least one numeric bound")
    return parsed


def _parse_cameras(value: CameraMap | str | None) -> dict[str, _CameraConfig]:
    if value is None:
        return {}
    if isinstance(value, str):
        cameras: dict[str, _CameraConfig] = {}
        for raw_entry in value.split(","):
            entry = raw_entry.strip()
            if not entry:
                continue
            parts = entry.split(":")
            if len(parts) != 3:
                raise ValueError(
                    f"cameras entry {entry!r} must be name:topic:WxH, "
                    "for example wrist:/camera/image_raw/compressed:640x480"
                )
            name, topic, resolution = (part.strip() for part in parts)
            if name in cameras:
                raise ValueError(
                    f"cameras contains duplicate name {name!r}; camera names must be unique"
                )
            width_text, separator, height_text = resolution.lower().partition("x")
            if not separator:
                raise ValueError(
                    f"camera {name!r} resolution {resolution!r} must be WxH, for example 640x480"
                )
            try:
                width, height = int(width_text), int(height_text)
            except ValueError as exc:
                raise ValueError(
                    f"camera {name!r} resolution {resolution!r} must contain "
                    "integer width and height"
                ) from exc
            cameras[name] = _validate_camera(name, topic, height, width)
        if value.strip() and not cameras:
            raise ValueError(f"cameras string form parsed to no cameras: {value!r}")
        return cameras

    cameras = {}
    for name, config in value.items():
        if not isinstance(config, Sequence) or isinstance(config, str) or len(config) != 3:
            raise ValueError(f"camera {name!r} must map to (topic, height, width), got {config!r}")
        topic, height, width = config
        cameras[name] = _validate_camera(name, topic, height, width)
    return cameras


def _validate_camera(name: str, topic: Any, height: Any, width: Any) -> _CameraConfig:
    if not name.isidentifier():
        raise ValueError(f"camera name {name!r} must be a valid identifier")
    if not isinstance(topic, str) or not topic:
        raise ValueError(f"camera {name!r} topic must be a non-empty string")
    if not isinstance(height, int) or not isinstance(width, int) or height < 1 or width < 1:
        raise ValueError(
            f"camera {name!r} height and width must be positive integers, "
            f"got height={height!r}, width={width!r}"
        )
    return _CameraConfig(topic=topic, height=height, width=width)


def _parse_topics(
    value: TopicMap | None, arg: str, cameras: Mapping[str, _CameraConfig]
) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{arg} must map RGB camera names to topic strings")
    unknown = set(value) - set(cameras)
    if unknown:
        raise ValueError(f"{arg} names unknown cameras {sorted(unknown)}")
    parsed: dict[str, str] = {}
    for name, topic in value.items():
        if not isinstance(topic, str) or not topic.strip():
            raise ValueError(f"{arg}[{name!r}] must be a non-empty topic string")
        parsed[name] = topic.strip()
    return parsed


def _parse_extrinsics(
    value: ExtrinsicsMap | None, cameras: Mapping[str, _CameraConfig]
) -> dict[str, np.ndarray]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError("camera_to_base must map camera names to [x,y,z,qw,qx,qy,qz]")
    unknown = set(value) - set(cameras)
    if unknown:
        raise ValueError(f"camera_to_base names unknown cameras {sorted(unknown)}")
    parsed: dict[str, np.ndarray] = {}
    for name, raw in value.items():
        try:
            transform = np.asarray(raw, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"camera_to_base[{name!r}] must contain seven numbers") from exc
        if transform.size != 7 or not np.all(np.isfinite(transform)):
            raise ValueError(f"camera_to_base[{name!r}] must contain seven finite numbers")
        if np.linalg.norm(transform[3:]) <= 1e-12:
            raise ValueError(f"camera_to_base[{name!r}] quaternion must be non-zero")
        normalized = transform.copy()
        normalized[3:] /= np.linalg.norm(transform[3:])
        parsed[name] = normalized
    return parsed


class RosEmbodiment(EmbodimentBase):
    """Drive a joint-position ROS arm through a rosbridge websocket connection."""

    def __init__(
        self,
        *,
        url: str = "ws://localhost:9090",
        ros_version: int = 2,
        joints: JointList | None = None,
        joint_states_topic: str = "/joint_states",
        command_topic: str | None = None,
        command_type: str = "joint_trajectory",
        action_low: NumericList | None = None,
        action_high: NumericList | None = None,
        gripper_topic: str | None = None,
        gripper_command_type: str | None = None,
        gripper_joint: str | None = None,
        gripper_low: float | None = None,
        gripper_high: float | None = None,
        gripper_closed_at: str = "low",
        eef_pose_topic: str | None = None,
        cartesian_command_topic: str | None = None,
        cartesian_frame: str = "base",
        cameras: CameraMap | str | None = None,
        depth_topics: TopicMap | None = None,
        camera_info_topics: TopicMap | None = None,
        camera_to_base: ExtrinsicsMap | None = None,
        grasp_camera: str | None = None,
        servo_roi: tuple[float, float, float, float] | None = None,
        servo_workspace: tuple[float, float, float, float] | None = None,
        servo_table_z: float = 0.0,
        servo_z_max: float | None = None,
        home_service: str | None = None,
        park_service: str | None = None,
        control_hz: float = 10.0,
        fresh_obs_timeout_s: float | None = None,
        camera_throttle_ms: int | float | None = None,
        reset_service: str | None = None,
        operator_reset_confirm: bool = False,
        obs_timeout_s: float = 5.0,
        staleness_s: float = 2.0,
        simulated: bool = False,
        name: str = "ros",
        connect_timeout_s: float = 10.0,
        request_timeout_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if ros_version not in (1, 2):
            raise ValueError(f"ros_version must be 1 or 2, got {ros_version!r}")
        if command_type not in ("joint_trajectory", "float64_multi_array"):
            raise ValueError(
                "command_type must be 'joint_trajectory' or 'float64_multi_array', "
                f"got {command_type!r}"
            )
        if gripper_closed_at not in ("low", "high"):
            raise ValueError(
                f"gripper_closed_at must be 'low' or 'high', got {gripper_closed_at!r}"
            )
        if not math.isfinite(control_hz) or control_hz <= 0:
            raise ValueError(f"control_hz must be positive and finite, got {control_hz!r}")
        if cartesian_command_topic is None and (command_topic is None or not command_topic):
            raise ValueError(
                "command_topic is required for joint control; pass the arm controller topic "
                "with -E command_topic=/controller/command"
            )

        parsed_joints = _parse_joints(joints)
        cartesian_mode = cartesian_command_topic is not None
        parsed_low = _parse_numeric_list(action_low, "action_low")
        parsed_high = _parse_numeric_list(action_high, "action_high")
        expected_bounds = 6 if cartesian_mode else len(parsed_joints)
        for arg, bounds in (("action_low", parsed_low), ("action_high", parsed_high)):
            if len(bounds) != expected_bounds:
                if cartesian_mode:
                    raise ValueError(
                        f"{arg} has {len(bounds)} bounds; Cartesian mode needs six action "
                        "bounds: x,y,z,yaw,pitch,gripper"
                    )
                raise ValueError(
                    f"{arg} has {len(bounds)} bounds for {len(parsed_joints)} joints; "
                    "provide exactly one bound per configured joint"
                )
            if not all(math.isfinite(bound) for bound in bounds):
                raise ValueError(f"{arg} bounds must all be finite, got {bounds!r}")
        if any(low > high for low, high in zip(parsed_low, parsed_high, strict=True)):
            raise ValueError("action_low must be elementwise <= action_high")

        gripper_values = (gripper_joint, gripper_low, gripper_high)
        if gripper_topic is not None:
            if any(value is None for value in gripper_values):
                raise ValueError(
                    "gripper_joint, gripper_low, and gripper_high are required when "
                    "gripper_topic is configured"
                )
            assert gripper_joint is not None
            assert gripper_low is not None
            assert gripper_high is not None
            if "gripper" in parsed_joints:
                raise ValueError(
                    "an arm joint named 'gripper' conflicts with the appended gripper action "
                    "label; rename or omit that arm joint"
                )
            if not math.isfinite(gripper_low) or not math.isfinite(gripper_high):
                raise ValueError("gripper_low and gripper_high must be finite")
            if gripper_low >= gripper_high:
                raise ValueError(
                    f"gripper_low must be less than gripper_high for 0..1 normalization; "
                    f"got {gripper_low!r} >= {gripper_high!r}"
                )
        elif any(value is not None for value in gripper_values):
            raise ValueError(
                "gripper_joint, gripper_low, and gripper_high may be set only when "
                "gripper_topic is configured"
            )

        default_gripper_type = "float64" if ros_version == 1 else "float64_multi_array"
        resolved_gripper_type = gripper_command_type or default_gripper_type
        if resolved_gripper_type not in ("float64", "float64_multi_array"):
            raise ValueError(
                "gripper_command_type must be 'float64' or 'float64_multi_array', "
                f"got {resolved_gripper_type!r}"
            )

        parsed_cameras = _parse_cameras(cameras)
        if cartesian_mode:
            if eef_pose_topic is None or gripper_topic is None:
                raise ValueError(
                    "cartesian_command_topic requires eef_pose_topic and gripper_topic"
                )
            if not cartesian_frame.strip():
                raise ValueError("cartesian_frame must be a non-empty ROS frame name")
        action_dim = (
            6 if cartesian_mode else len(parsed_joints) + (1 if gripper_topic is not None else 0)
        )
        if action_dim == 7 and eef_pose_topic is not None and not cartesian_mode:
            raise ValueError(
                "omit eef_pose_topic on a 7-dim action space until core supports "
                "key-priority reference matching"
            )
        depth_topics = _parse_topics(depth_topics, "depth_topics", parsed_cameras)
        info_topics = _parse_topics(camera_info_topics, "camera_info_topics", parsed_cameras)
        extrinsics = _parse_extrinsics(camera_to_base, parsed_cameras)
        calibrated_depth = set(depth_topics) & set(info_topics) & set(extrinsics)
        if depth_topics and set(depth_topics) != calibrated_depth:
            missing = sorted(set(depth_topics) - calibrated_depth)
            raise ValueError(
                f"metric depth cameras {missing} also need camera_info_topics and camera_to_base"
            )
        resolved_grasp_camera = grasp_camera or next(iter(depth_topics), None)
        if resolved_grasp_camera is not None and resolved_grasp_camera not in depth_topics:
            raise ValueError("grasp_camera must name a camera configured in depth_topics")
        for window_name, window in (("servo_roi", servo_roi), ("servo_workspace", servo_workspace)):
            if window is not None:
                if len(window) != 4 or not all(math.isfinite(v) for v in window):
                    raise ValueError(f"{window_name} must contain four finite numbers")
                if window[0] >= window[1] or window[2] >= window[3]:
                    raise ValueError(f"{window_name} must have x_min < x_max and y_min < y_max")
        if servo_z_max is not None and not math.isfinite(servo_z_max):
            raise ValueError("servo_z_max must be finite")

        resolved_fresh_timeout = (
            2.0 / control_hz if fresh_obs_timeout_s is None else float(fresh_obs_timeout_s)
        )
        if camera_throttle_ms is None:
            resolved_camera_throttle = max(1, round(1000.0 / control_hz))
        else:
            if camera_throttle_ms != int(camera_throttle_ms):
                raise ValueError(
                    f"camera_throttle_ms must be integer milliseconds, got {camera_throttle_ms!r}"
                )
            resolved_camera_throttle = int(camera_throttle_ms)
        if resolved_fresh_timeout <= 0 or not math.isfinite(resolved_fresh_timeout):
            raise ValueError(
                f"fresh_obs_timeout_s must be positive and finite, got {resolved_fresh_timeout!r}"
            )
        if resolved_camera_throttle < 0:
            raise ValueError(f"camera_throttle_ms must be >= 0, got {resolved_camera_throttle!r}")
        for arg, timeout in (
            ("obs_timeout_s", obs_timeout_s),
            ("connect_timeout_s", connect_timeout_s),
            ("request_timeout_s", request_timeout_s),
        ):
            if timeout <= 0 or not math.isfinite(timeout):
                raise ValueError(f"{arg} must be positive and finite, got {timeout!r}")
        if staleness_s < 0 or not math.isfinite(staleness_s):
            raise ValueError(f"staleness_s must be finite and >= 0, got {staleness_s!r}")

        low_array = np.asarray(parsed_low, dtype=np.float64)
        high_array = np.asarray(parsed_high, dtype=np.float64)
        labels = parsed_joints
        state_fields = [
            StateField(
                key="joint_pos",
                shape=(len(parsed_joints) + (1 if gripper_topic is not None else 0),),
                unit=CANONICAL_STATE_UNITS["joint_pos"],
            )
        ]
        if cartesian_mode:
            labels = ("x", "y", "z", "yaw", "pitch", "gripper")
        elif gripper_topic is not None:
            assert gripper_low is not None and gripper_high is not None
            low_array = np.concatenate((low_array, np.asarray([gripper_low])))
            high_array = np.concatenate((high_array, np.asarray([gripper_high])))
            labels = (*parsed_joints, "gripper")
        if gripper_topic is not None:
            state_fields.append(StateField("gripper", (1,), CANONICAL_STATE_UNITS["gripper"]))
        if eef_pose_topic is not None:
            state_fields.append(StateField("eef_pose", (7,), CANONICAL_STATE_UNITS["eef_pose"]))
        if cartesian_mode:
            state_fields.append(StateField("eef", (6,), CANONICAL_STATE_UNITS["eef_pos"]))

        capabilities = {SELF_PACED}
        if parsed_cameras:
            capabilities.add(RGB)
        if calibrated_depth:
            capabilities.update((METRIC_DEPTH, CAMERA_CALIBRATION))
        if eef_pose_topic is not None:
            capabilities.add(EEF_POSE_FEEDBACK)
        if cartesian_mode:
            capabilities.add(CARTESIAN_CONTROL)
            if calibrated_depth:
                capabilities.add(GRASP_TOOLS)
        if reset_service is not None:
            capabilities.add(RESETTABLE)
        self.info = EmbodimentInfo(
            name=name,
            action_space=Box(
                shape=(action_dim,),
                low=low_array,
                high=high_array,
                semantics=ActionSemantics(
                    control_mode="eef_abs_pose" if cartesian_mode else "joint_pos",
                    rotation_repr="yaw_pitch" if cartesian_mode else "none",
                    gripper=(
                        "binary"
                        if cartesian_mode
                        else "continuous"
                        if gripper_topic is not None
                        else "none"
                    ),
                    frame="base",
                    dim_labels=labels,
                ),
            ),
            observation_space=ObservationSpace(
                cameras=tuple(
                    CameraSpec(camera_name, config.height, config.width)
                    for camera_name, config in parsed_cameras.items()
                ),
                state=StateSpec(fields=tuple(state_fields)),
            ),
            control_hz=control_hz,
            is_simulated=simulated,
            capabilities=frozenset(capabilities),
            supported_setups=frozenset(),
            supported_target_kinds=frozenset(),
        )

        self.url = url
        self.ros_version = ros_version
        self.joints = parsed_joints
        self.joint_states_topic = joint_states_topic
        self.command_topic = command_topic
        self.command_type = command_type
        self._simulated = simulated
        self.gripper_topic = gripper_topic
        self.gripper_command_type = resolved_gripper_type
        self.gripper_joint = gripper_joint
        self.gripper_low = gripper_low
        self.gripper_high = gripper_high
        self.gripper_closed_at = gripper_closed_at
        self.eef_pose_topic = eef_pose_topic
        self.cartesian_command_topic = cartesian_command_topic
        self.cartesian_frame = cartesian_frame
        self._cartesian_mode = cartesian_mode
        self.depth_topics = depth_topics
        self.camera_info_topics = info_topics
        self.camera_to_base = extrinsics
        self.grasp_camera = resolved_grasp_camera
        self.servo_roi = servo_roi
        self.servo_workspace = servo_workspace
        self.servo_table_z = servo_table_z
        self.servo_z_max = servo_z_max
        self.home_service = home_service
        self.park_service = park_service
        self.cameras = parsed_cameras
        self.control_hz = control_hz
        self.fresh_obs_timeout_s = resolved_fresh_timeout
        self.camera_throttle_ms = resolved_camera_throttle
        self.reset_service = reset_service
        self.operator_reset_confirm = operator_reset_confirm
        self.obs_timeout_s = obs_timeout_s
        self.staleness_s = staleness_s
        self._clock = clock
        self._sleep = sleep
        self._client = RosbridgeClient(
            url,
            connect_timeout_s=connect_timeout_s,
            request_timeout_s=request_timeout_s,
            clock=clock,
            sleep=sleep,
        )
        self._initialized = False
        self._instruction: str | None = None
        self._last_publish_time: float | None = None
        self._reset_count = 0
        self._warned_no_physical_reset = False
        self._validated_cameras: set[str] = set()
        self._last_depth: dict[str, np.ndarray] = {}
        self._perceptions: dict[str, Any] = {}
        self._grasp_tools: Any = None

    def reset(self, scene: Scene, *, seed: int | None = None) -> Observation:
        """Connect lazily, perform the configured reset path, and return fresh state."""
        del seed
        self._instruction = scene.instruction
        self._ensure_initialized()

        if self.reset_service is not None:
            self._client.call_service(self.reset_service)
        if self.operator_reset_confirm:
            print(f"Operator reset required for instruction: {scene.instruction}")
            input("Arrange the scene, then press Enter to continue: ")
        if (
            self._reset_count >= 1
            and self.reset_service is None
            and not self.operator_reset_confirm
            and not self._warned_no_physical_reset
        ):
            print(
                "warning: ROS embodiment has no reset_service or operator_reset_confirm; "
                "between-trial reset does not change the physical world",
                file=sys.stderr,
            )
            self._warned_no_physical_reset = True

        sequences = self._capture_sequences(self._all_topics())
        self._wait_for_sequences(sequences, self.obs_timeout_s, "obs_timeout_s")
        observation = self._assemble_observation()
        self._last_publish_time = None
        self._reset_count += 1
        return observation

    def step(self, action: Action) -> StepResult:
        """Sleep-gate the arm publish, require fresher joint state, and assemble a step."""
        data = np.asarray(action.data, dtype=np.float64)
        if data.shape != self.info.action_space.shape:
            raise ValueError(
                f"action has shape {data.shape}, expected {self.info.action_space.shape}"
            )
        now = self._clock()
        if self._last_publish_time is not None:
            remaining = self._last_publish_time + (1.0 / self.control_hz) - now
            if remaining > 0:
                self._sleep(remaining)

        seq_at_publish = self._client.sequence(self.joint_states_topic)
        publish_time = self._clock()
        if self._cartesian_mode:
            assert self.cartesian_command_topic is not None
            self._client.publish(
                self.cartesian_command_topic,
                build_pose_stamped(data[:5], frame_id=self.cartesian_frame),
            )
        else:
            arm = data[: len(self.joints)]
            if self.command_type == "joint_trajectory":
                arm_message = build_joint_trajectory(
                    self.joints,
                    arm,
                    period_s=1.0 / self.control_hz,
                    ros_version=self.ros_version,
                )
            else:
                arm_message = build_float64_multi_array(arm)
            assert self.command_topic is not None
            self._client.publish(self.command_topic, arm_message)
        self._last_publish_time = publish_time

        if self.gripper_topic is not None:
            gripper_command = float(data[-1])
            if self._cartesian_mode:
                assert self.gripper_low is not None and self.gripper_high is not None
                gripper_command = self.gripper_low + gripper_command * (
                    self.gripper_high - self.gripper_low
                )
                if self.gripper_closed_at == "high":
                    gripper_command = self.gripper_high - (gripper_command - self.gripper_low)
            self._client.publish(
                self.gripper_topic,
                build_gripper_command(gripper_command, self.gripper_command_type),
            )
        try:
            self._client.wait_for_sample(
                self.joint_states_topic,
                after_seq=seq_at_publish,
                timeout_s=self.fresh_obs_timeout_s,
            )
        except TimeoutError as exc:
            raise TimeoutError(
                f"no post-publish joint state within fresh_obs_timeout_s="
                f"{self.fresh_obs_timeout_s:g}s at control_hz={self.control_hz:g}; "
                "lower control_hz or raise fresh_obs_timeout_s"
            ) from exc
        return StepResult(
            observation=self._assemble_observation(),
            reward=None,
            terminated=False,
            truncated=False,
        )

    def close(self) -> None:
        """Release rosbridge subscriptions, advertisements, socket, and receiver thread."""
        self._client.close()

    def __enter__(self) -> RosEmbodiment:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _ensure_initialized(self) -> None:
        if self._initialized:
            return
        try:
            self._client.connect()
        except Exception as exc:
            raise ConnectionError(
                f"could not connect to rosbridge at {self.url}. Start it on the robot with "
                "ROS 1: roslaunch rosbridge_server rosbridge_websocket.launch; "
                "ROS 2: ros2 launch rosbridge_server rosbridge_websocket_launch.xml"
            ) from exc

        if self._cartesian_mode:
            assert self.cartesian_command_topic is not None
            self._client.advertise(
                self.cartesian_command_topic,
                message_type=message_type("pose_stamped", self.ros_version),
            )
        else:
            assert self.command_topic is not None
            self._client.advertise(
                self.command_topic,
                message_type=message_type(
                    "joint_trajectory"
                    if self.command_type == "joint_trajectory"
                    else "float64_multi_array",
                    self.ros_version,
                ),
            )
        if self.gripper_topic is not None:
            self._client.advertise(
                self.gripper_topic,
                message_type=message_type(
                    cast(MessageKind, self.gripper_command_type), self.ros_version
                ),
            )
        if self.eef_pose_topic is not None:
            self._client.subscribe(
                self.eef_pose_topic,
                subscription_id=_EEF_SUBSCRIPTION_ID,
                message_type=message_type("pose_stamped", self.ros_version),
                throttle_rate=self._state_throttle_ms,
                queue_length=1,
            )
        for camera_name, camera in self.cameras.items():
            self._client.subscribe(
                camera.topic,
                subscription_id=f"inspect-robots-camera-{camera_name}",
                message_type=message_type("compressed_image", self.ros_version),
                throttle_rate=self.camera_throttle_ms,
                queue_length=1,
            )
        for camera_name, topic in self.depth_topics.items():
            self._client.subscribe(
                topic,
                subscription_id=f"inspect-robots-depth-{camera_name}",
                message_type=message_type("image", self.ros_version),
                throttle_rate=self.camera_throttle_ms,
                queue_length=1,
            )
            self._client.subscribe(
                self.camera_info_topics[camera_name],
                subscription_id=f"inspect-robots-camera-info-{camera_name}",
                message_type=message_type("camera_info", self.ros_version),
                throttle_rate=0,
                queue_length=1,
            )
        self._joint_state_preflight()
        self._wait_for_sequences(
            dict.fromkeys(self._all_topics(), 0), self.obs_timeout_s, "obs_timeout_s"
        )
        self._validate_camera_resolutions()
        self._initialized = True

    @property
    def _state_throttle_ms(self) -> int:
        return max(1, round(500.0 / self.control_hz))

    def _joint_state_preflight(self) -> None:
        self._client.subscribe(
            self.joint_states_topic,
            subscription_id=_PREFLIGHT_SUBSCRIPTION_ID,
            message_type=message_type("joint_state", self.ros_version),
            throttle_rate=0,
            queue_length=1,
        )
        samples: list[TopicSample] = []
        sequence = self._client.sequence(self.joint_states_topic)
        start = self._clock()
        try:
            while len(samples) < 5:
                remaining = 1.0 - (self._clock() - start)
                if remaining <= 0:
                    break
                try:
                    sample = self._client.wait_for_sample(
                        self.joint_states_topic,
                        after_seq=sequence,
                        timeout_s=remaining,
                    )
                except TimeoutError:
                    break
                samples.append(sample)
                sequence = sample.seq
        finally:
            self._client.unsubscribe(
                self.joint_states_topic,
                subscription_id=_PREFLIGHT_SUBSCRIPTION_ID,
            )
        self._client.subscribe(
            self.joint_states_topic,
            subscription_id=_JOINT_SUBSCRIPTION_ID,
            message_type=message_type("joint_state", self.ros_version),
            throttle_rate=self._state_throttle_ms,
            queue_length=1,
        )

        if len(samples) == 1:
            warnings.warn(
                "joint_states preflight received exactly one message in 1s, too few to "
                "measure native rate; lower control_hz or raise fresh_obs_timeout_s",
                RuntimeWarning,
                stacklevel=2,
            )
        elif len(samples) >= 2:
            # Count messages by sequence delta, not by collected samples: the
            # client's poll loop coalesces fast publishers into its latest-value
            # slot, so sample count alone caps the measurable rate at the poll
            # frequency and would falsely warn on healthy high-rate rigs.
            elapsed = samples[-1].stamp - samples[0].stamp
            message_count = samples[-1].seq - samples[0].seq
            native_hz = math.inf if elapsed <= 0 else message_count / elapsed
            if native_hz < 2.0 * self.control_hz:
                warnings.warn(
                    f"joint_states native rate is about {native_hz:g} Hz, below 2x "
                    f"control_hz={self.control_hz:g}; lower control_hz or raise "
                    "fresh_obs_timeout_s",
                    RuntimeWarning,
                    stacklevel=2,
                )

    def _all_topics(self) -> tuple[str, ...]:
        topics = [self.joint_states_topic]
        if self.eef_pose_topic is not None:
            topics.append(self.eef_pose_topic)
        topics.extend(camera.topic for camera in self.cameras.values())
        topics.extend(self.depth_topics.values())
        topics.extend(self.camera_info_topics[name] for name in self.depth_topics)
        return tuple(dict.fromkeys(topics))

    def _capture_sequences(self, topics: Sequence[str]) -> dict[str, int]:
        return {topic: self._client.sequence(topic) for topic in topics}

    def _wait_for_sequences(
        self, sequences: Mapping[str, int], timeout_s: float, timeout_name: str
    ) -> None:
        deadline = self._clock() + timeout_s
        for topic, sequence in sequences.items():
            remaining = deadline - self._clock()
            if remaining <= 0:
                raise TimeoutError(f"missing topic {topic!r} within {timeout_name}={timeout_s:g}s")
            try:
                self._client.wait_for_sample(topic, after_seq=sequence, timeout_s=remaining)
            except TimeoutError as exc:
                raise TimeoutError(
                    f"missing topic {topic!r} within {timeout_name}={timeout_s:g}s"
                ) from exc

    def _validate_camera_resolutions(self) -> None:
        for camera_name, camera in self.cameras.items():
            if camera_name in self._validated_cameras:
                continue
            sample = self._required_sample(camera.topic)
            image = parse_compressed_image(sample.msg)
            actual = image.shape[:2]
            declared = (camera.height, camera.width)
            if actual != declared:
                raise ValueError(
                    f"camera {camera_name!r} declared resolution "
                    f"{camera.width}x{camera.height} but first frame is "
                    f"{actual[1]}x{actual[0]}"
                )
            self._validated_cameras.add(camera_name)

    def _assemble_observation(self) -> Observation:
        now = self._clock()
        joint_sample = self._required_sample(self.joint_states_topic)
        self._check_staleness(self.joint_states_topic, joint_sample, now)
        requested_joints = self.joints
        if self.gripper_joint is not None:
            requested_joints = (*requested_joints, self.gripper_joint)
        joint_position = parse_joint_state(joint_sample.msg, requested_joints)
        state: dict[str, np.ndarray[Any, np.dtype[np.float64]]] = {"joint_pos": joint_position}
        state_stamps = [joint_sample.stamp]
        if self.gripper_topic is not None:
            assert self.gripper_low is not None and self.gripper_high is not None
            normalized = (joint_position[-1] - self.gripper_low) / (
                self.gripper_high - self.gripper_low
            )
            if self.gripper_closed_at == "high":
                normalized = 1.0 - normalized
            state["gripper"] = np.asarray([normalized], dtype=np.float64)
        if self.eef_pose_topic is not None:
            eef_sample = self._required_sample(self.eef_pose_topic)
            self._check_staleness(self.eef_pose_topic, eef_sample, now)
            state["eef_pose"] = parse_pose_stamped(eef_sample.msg)
            if self._cartesian_mode:
                state["eef"] = self._eef_action(state["eef_pose"], float(state["gripper"][0]))
            state_stamps.append(eef_sample.stamp)

        images: dict[str, np.ndarray[Any, np.dtype[np.uint8]]] = {}
        image_times: dict[str, float] = {}
        for camera_name, camera in self.cameras.items():
            sample = self._required_sample(camera.topic)
            self._check_staleness(camera.topic, sample, now)
            images[camera_name] = parse_compressed_image(sample.msg)
            image_times[camera_name] = sample.stamp
        self._last_depth = {}
        for camera_name, topic in self.depth_topics.items():
            depth_sample = self._required_sample(topic)
            self._check_staleness(topic, depth_sample, now)
            depth = parse_metric_depth(depth_sample.msg)
            camera = self.cameras[camera_name]
            if depth.shape != (camera.height, camera.width):
                raise ValueError(
                    f"depth camera {camera_name!r} resolution {depth.shape[::-1]} does not "
                    f"match RGB {camera.width}x{camera.height}"
                )
            self._last_depth[camera_name] = depth
        extra: dict[str, Any] = {}
        lines = self._rgbd_lines(images)
        if lines:
            extra["motion_report"] = {"lines": lines}
        return Observation(
            images=images,
            state=state,
            instruction=self._instruction,
            image_times=image_times,
            state_time=min(state_stamps),
            extra=extra,
        )

    @staticmethod
    def _eef_action(pose: np.ndarray, gripper: float) -> np.ndarray:
        """Project a ROS base-frame pose onto the shared yaw/pitch Cartesian action."""
        from inspect_robots_grasping.rgbd_perception import quat_xyzw_to_matrix

        rotation = quat_xyzw_to_matrix(pose[[4, 5, 6, 3]])
        pitch = math.atan2(float(rotation[0, 2]), float(rotation[2, 2]))
        yaw = math.atan2(float(rotation[1, 0]), float(rotation[1, 1]))
        return np.asarray([pose[0], pose[1], pose[2], yaw, pitch, gripper], dtype=np.float64)

    def metric_depth(self, camera_name: str) -> np.ndarray | None:
        """Return the latest aligned 32FC1 metric depth for a configured camera."""
        return self._last_depth.get(camera_name)

    def camera_calibration(self, camera_name: str, width: int, height: int) -> Any | None:
        """Combine CameraInfo intrinsics with the offline camera-to-base transform."""
        if camera_name not in self.depth_topics or not self._initialized:
            return None
        camera = self.cameras[camera_name]
        if (width, height) != (camera.width, camera.height):
            raise ValueError(
                f"calibration requested at {width}x{height}, stream is "
                f"{camera.width}x{camera.height}"
            )
        sample = self._required_sample(self.camera_info_topics[camera_name])
        k, info_width, info_height = parse_camera_info(sample.msg)
        if (info_width, info_height) != (width, height):
            raise ValueError("CameraInfo dimensions do not match the configured RGB-D stream")
        if not np.all(np.isfinite(k)) or k[0] <= 0.0 or k[4] <= 0.0:
            raise ValueError("CameraInfo focal lengths must be finite and positive")
        from inspect_robots_grasping.rgbd_perception import (
            CameraCalibration,
            quat_xyzw_to_matrix,
        )

        transform = self.camera_to_base[camera_name]
        return CameraCalibration.from_camera_info(
            k,
            quat_xyzw_to_matrix(transform[[4, 5, 6, 3]]),
            transform[:3],
        )

    def _rgbd_lines(self, images: Mapping[str, np.ndarray]) -> list[str]:
        """Render the shared object enumeration from aligned ROS RGB-D streams."""
        lines: list[str] = []
        for camera_name, depth in self._last_depth.items():
            calibration = self.camera_calibration(camera_name, depth.shape[1], depth.shape[0])
            if calibration is None:
                continue
            if camera_name not in self._perceptions:
                from inspect_robots_grasping.object_perception import ObjectPerception

                self._perceptions[camera_name] = ObjectPerception(
                    calibration,
                    table_z=self.servo_table_z,
                    roi=self.servo_roi,
                    z_max=self.servo_z_max,
                )
            lines.extend(self._perceptions[camera_name].lines(depth, images.get(camera_name)))
        return lines

    def set_search_roi(
        self, window: tuple[float, float, float, float]
    ) -> tuple[float, float, float, float] | None:
        """Clamp the shared search window to the configured reachable workspace."""
        if not all(math.isfinite(value) for value in window):
            return None
        x0, x1, y0, y1 = window
        if self.servo_workspace is not None:
            wx0, wx1, wy0, wy1 = self.servo_workspace
            x0, x1 = max(x0, wx0), min(x1, wx1)
            y0, y1 = max(y0, wy0), min(y1, wy1)
        if x0 >= x1 or y0 >= y1:
            return None
        applied = (x0, x1, y0, y1)
        self.servo_roi = applied
        for perception in self._perceptions.values():
            perception.roi = applied
        return applied

    def contribute_tools(self, action_space: Any) -> Any:
        """Contribute the shared grasp tools only when every provider is configured."""
        from inspect_robots.tools import ToolLibrary

        if GRASP_TOOLS not in self.info.capabilities or self.grasp_camera is None:
            return ToolLibrary()
        if self._grasp_tools is None:
            from inspect_robots_grasping import build_grasp_tools

            camera = self.cameras[self.grasp_camera]
            self._grasp_tools = build_grasp_tools(
                self,
                camera_name=self.grasp_camera,
                width=camera.width,
                height=camera.height,
                table_z=self.servo_table_z,
                roi=self.servo_roi,
                z_max=self.servo_z_max,
            )
        return self._grasp_tools

    def health(self) -> HealthReport:
        """Check connectivity and configured stream freshness without moving the robot."""
        try:
            self._ensure_initialized()
            observation = self._assemble_observation()
            if self._cartesian_mode and observation.state.get("eef") is None:
                raise RuntimeError("end-effector feedback is unavailable")
            if self.depth_topics and self.metric_depth(self.grasp_camera or "") is None:
                raise RuntimeError("metric depth is unavailable")
            for camera_name in self.depth_topics:
                self.camera_calibration(
                    camera_name,
                    self.cameras[camera_name].width,
                    self.cameras[camera_name].height,
                )
            return HealthReport((HealthCheck("ros_streams", True, "fresh"),))
        except Exception as exc:
            return HealthReport((HealthCheck("ros_streams", False, str(exc)),))

    def prepare_trial(self, scene: Scene) -> Readiness:
        """Require configured calibration and safe physical/operator reset before motion."""
        del scene
        if not self._simulated and self.reset_service is None and not self.operator_reset_confirm:
            return Readiness(
                False, "real ROS trials require reset_service or operator_reset_confirm"
            )
        report = self.health()
        return Readiness(report.ok, report.summary())

    def home(self) -> None:
        """Invoke an explicitly configured home service; never synthesize robot motion."""
        if self.home_service is None:
            return
        self._ensure_initialized()
        self._client.call_service(self.home_service)

    def park(self) -> None:
        """Invoke an explicitly configured safe park service, if one exists."""
        if self.park_service is None:
            return
        self._ensure_initialized()
        self._client.call_service(self.park_service)

    def _required_sample(self, topic: str) -> TopicSample:
        sample = self._client.latest(topic)
        if sample is None:
            raise RuntimeError(f"no cached message for subscribed topic {topic!r}")
        return sample

    def _check_staleness(self, topic: str, sample: TopicSample, now: float) -> None:
        age = now - sample.stamp
        if age > self.staleness_s:
            raise TimeoutError(
                f"cached message on {topic!r} is stale by {age:g}s, exceeding "
                f"staleness_s={self.staleness_s:g}"
            )


def ros_embodiment(**kwargs: Any) -> RosEmbodiment:
    """Construct the registry-facing ROS embodiment from CLI or programmatic arguments."""
    return RosEmbodiment(**kwargs)
