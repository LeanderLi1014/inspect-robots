### Added: the workspace the demonstrations were recorded on, in one module

`inspect_robots_isaacsim.robots.workspace` now owns the table, the brown card,
the block and the light rig, so the render script and the grasp probe cannot
disagree about where the block is. Every number is the reference
implementation's `SceneParams` (table 0.80 m, 0.90 x 0.80 m, card 0.30 x 0.21 m
at (0.62, 0.02), block at (0.72, -0.12)), and the block's edge is a parameter
because the scene has carried three different ones.

The spawn helpers import `sim_utils` inside the call, like `r1.articulation_cfg`
does, so the module stays importable without a simulator.

Two probes came with it. `scripts/probe_grasp_r1.py` measures the pads from the
scene (72 x 48 x 40 mm, jaw centre 114 mm from `r_gripper_base_link`, not the
89.5 mm `EE_OFFSET` claims) and then closes the loop on one grasp.
`scripts/replay_episode_r1.py` drives a recorded episode's joint targets with no
IK and no policy, which is the cheapest way to ask whether the scene puts the
jaw where the recording says it was.

It does not, yet: replaying episode 3 leaves the jaw 535 mm above the block at
the frame where the recording closes the gripper. The gap is dominated by the
right arm's mount - the vendor's xacro has `r_diff = 0.785` on
`right_arm_joint` while the URDF the USD was converted from has 0.0. See
`handoff.md`, 48th entry.
