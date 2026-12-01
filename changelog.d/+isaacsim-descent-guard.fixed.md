**Isaac Sim / Isaac Lab plugin:** the grasp governor now refuses a planned `move_to`
that lowers OPEN jaws onto the target vessel's footprint while the wrist is horizontal
(`|pitch| > 1`): open horizontal pads descending onto an upright cup strike its rim and
lever it over, which is exactly how the 2026-11-25 LLM pour run lost its cup at step 654
(`servo_grasp` had mis-aimed at the merged blob, and the model then hand-piloted a
vertical descent onto the cup's centroid). The rule reads the perceived footprint - the
measured span plus a 20 mm pad margin - and trips only on the DESCENDING path segments
inside it, so dropping beside the vessel and moving in at constant z, a top-down
descent, and any move while holding all stay legal; the servo skill's own staged
approach never passes `pre_check`, so it is untouched. The refusal names the offending
waypoint and points at `servo_grasp` or a level move-in instead.
