**Core:** tasks can declare required embodiment capabilities, and compatibility
checks reject missing capabilities before reset or robot motion.

**Grasping plugin (0.1.0):** shared simulator-independent RGB-D perception,
Cartesian visual-servo skills, and `servo_grasp` / `set_roi` tools.

**Tasks plugin (0.1.0):** an embodiment-neutral `pour` task with operator grading
and explicit capability requirements.

**Isaac Sim plugin:** consumes the shared grasp tools and keeps the pour scene,
assets, camera rig, reset, and diagnostic telemetry in an Isaac-specific adapter.

**ROS plugin:** adds aligned metric depth, CameraInfo calibration, absolute
six-dimensional Cartesian commands, gripper feedback, and explicit health,
prepare, home, and park hooks. The real-hardware path still requires separate
safety validation.
