**Isaac Sim / Isaac Lab plugin:** the plugin now ships a general LLM task runner,
`plugins/inspect-robots-isaacsim/scripts/run_general_task.py`, driven by a `TASKS`
registry instead of a per-demo script. The first registered task is a pour: the
agent grasps a small cup by its body and tilts it to empty its water into a bowl,
graded by a human watching the recorded viewport rather than by a scorer.

To carry it the action and state contract gained a sixth dimension, a `pitch` tilt
about world `+y`, and the hand geometry was read out of the stock Panda USD rather
than inferred from runs — which is what puts the jaw line on the wrist's own `y` and
makes an upright wrist (`yaw = 0`) the safe tilt posture. Props are authored offline
with `pxr` (`scripts/general_assets.py`) in a **subprocess**, because loading
standalone `pxr` into the same interpreter as Kit aborts Isaac at boot. The scene
window and the recorded framing are now *derived* from the props' spawns
(`_layout`), so moving an object is a single edit or `--cup-pos X Y`, and the Kit
viewport is dollied in along its own sight line instead of opening 10 m away.

A Python grasp governor (`scripts/grasp_fsm.py`) enforces the measured physical
limits — a close only at the palm's seat on the rim, tilt gates against the
*readback* height, a tactile hold window — and falls back automatically when a
constraint is violated, so the prompt carries laws rather than millimetres.
