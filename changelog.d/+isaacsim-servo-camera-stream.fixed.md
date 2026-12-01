**Isaac Sim / Isaac Lab plugin:** `servo_grasp` is usable again with the shared-sensor
depth stream. The tool is registered under the declared *stream* name (`base_depth`),
but the calibration lookup asked the scene for an entity of that name — the depth
output is a second data type of the `base_rgb` sensor and has no entity of its own —
so every call was refused with "camera calibration unavailable". A stream name now
resolves to its source sensor before the scene lookup, the way the RGB-D readout
already did it.
