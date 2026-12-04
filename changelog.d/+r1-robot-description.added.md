### Added: the r1 as code - right arm only, three calibrated cameras

`inspect_robots_isaacsim.robots.r1` is now the one place that says what this
project drives: `j8..j14` (all seven, j12 included - the demonstration data
holds it at 1.491 rad, but that is a property of the recording, not a frozen
joint), `j1..j7` held at the start pose, the waist bolted, and one prismatic
joint per finger. The start pose is frame 0 of the demonstration dataset, which
is also the pose the hardware was calibrated at; the vendor's
`initial_positions.yaml` is a different, unused pose.

Nothing in the module imports Isaac at module scope, so the numbers are unit
tested: every joint accounted for, the gripper closure mapping round-trips and
stays symmetric about the jaw centreline, and `pad_gap()` matches the four
points `probe_r1.py` measured to within a millimetre.

The three camera mounts are the robot's **own calibration**, copied from
`publish_cameras_tf.launch.py` rather than guessed - right wrist, left wrist,
chest. They are expressed in ROS `camera_link` frames, which look along +x with
+z up, while a USD camera looks along -Z with +Y up; `camera_pose()` composes
that change of convention, and a test asserts the result is a proper rotation
aimed along the calibrated view axis. A mirrored image is otherwise
indistinguishable from a bad calibration.

`probe_r1.py` now drives this config instead of keeping a second copy of the
joint names, and it verifies the two things the USD text cannot: that j12
actually moves (asked +0.200 rad, got +0.203) and that the jaw's pad gap follows
the measured curve (48.3 mm open to -39.6 mm closed).
