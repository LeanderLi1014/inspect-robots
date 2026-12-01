# Inspect Robots Grasping

Shared, simulator-independent RGB-D perception and Cartesian visual-servo tools.
Embodiment backends provide metric depth, camera calibration, and end-effector
feedback; this package supplies object enumeration, grasp alignment, `servo_grasp`,
and `set_roi`.

## Backend contract

Implement `GraspProvider` from `inspect_robots_grasping.provider` and call
`build_grasp_tools()` with the configured RGB camera name and resolution. The
provider supplies:

- `metric_depth(camera_name)`: the latest aligned depth image in metres.
- `camera_calibration(camera_name, width, height)`: intrinsics plus camera-to-base extrinsics.
- `set_search_roi(window)`: a clamped base-frame search window, or `None` when the request is outside the reachable workspace.

Each tool receives the current core `Observation`; `state["eef"]` provides the
six-dimensional end-effector readback. Missing depth, calibration, or end-effector
feedback returns a tool error rather than issuing an action. The returned actions
use the core `ActionChunk` contract and preserve the gripper command.

The package does not import Isaac Sim, `pxr`, ROS, or a robot SDK. Backends own
camera acquisition, calibration, control, reset, and safety enforcement.
