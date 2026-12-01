**Isaac Sim / Isaac Lab plugin:** camera configurations can now be overridden per
embodiment without mutating the shared RGB-D rig. The general pour runner uses this
to place `near_rgb` at a low `+x/+y` oblique angle, keeping the cup body and jaw contact
visible through lift and tilt while `base_rgb`/`base_depth` retain their original
calibration. Tasks that do not pass an override keep the existing camera poses.
