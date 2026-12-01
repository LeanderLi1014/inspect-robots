**Core:** absolute Cartesian actions can declare `rotation_repr="yaw_pitch"`, with shortest-path yaw limiting and interpolation instead of rejecting the interface as unsupported `euler_xyz`.

**Isaac Sim plugin:** Cartesian mode now declares its six-dimensional yaw/pitch action and automatically installs or aligns differential IK before creating the environment.

**ROS plugin:** Cartesian commands and feedback now share the Isaac `Ry(pitch) @ Rz(yaw)` rotation order and correctly round-trip nonzero yaw and pitch.
