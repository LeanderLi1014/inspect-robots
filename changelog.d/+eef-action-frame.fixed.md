**Isaac Sim / Isaac Lab plugin:** `eef_abs` commands now land where they say. The
IK action term is installed with a `body_offset` equal to the task's `ee_frame`
offset, which already expresses the action's `x/y/z` in the frame the
observations report — but `_expand_eef_action` also subtracted that 103.4 mm
hand offset, so Isaac applied it twice and every move ended one hand-length short
along the current grasp axis: top-down grasps read back 103 mm *above* the
commanded `grasp_height`, and a horizontal side grasp stopped 111 mm before the
aim. The command-side compensation is gone; the reported end-effector pose now
equals the commanded point at any yaw/pitch, so `grasp_height` means what the
tool documentation always claimed (the pad-contact plane). Calibrated constants
that were tuned against the error were re-measured on real Isaac.
