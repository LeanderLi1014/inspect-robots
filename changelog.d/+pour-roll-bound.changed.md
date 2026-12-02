**Isaac Sim / Isaac Lab plugin:** the pour now starts its roll at 1.35 rad instead of
1.2 and the governor's yaw bound moved from `pi/2` to 1.65. run11's readback shows
why the old window could not work: the loaded pitch walled at `-0.45` rad (four
consecutive commands at `-0.4504` all read `-0.5307`, and each further push reported
STALLED), so the roll is the only dim that still lays the cup over, and 1.2 rad sits
within 0.2 deg of the 60 deg the cone needs to empty - a first step the policy can
watch do nothing, after which it unrolled the roll back to 0.17 exactly as it did in
run11. 1.35 rad is ~64 deg, four degrees of slack for a readback lag of 0.01 rad and
a tilt model that disagrees with its own bench by five parcels at 50 deg.

`YAW_LIMIT` is a policy number, not a joint stop (j7 travels to `+-2.897`; the
quarter turn was the reach a square grasp needs, and a round body has no yaw
preference), so the window no longer ends 0.07 rad from a stop a 0.25 rad step cannot
approach. The action bound follows to `+-1.75` so the space stays looser than the
governor instead of silently truncating a yaw the pre-check accepts, and the refusal
message no longer claims a round grasp needs a quarter turn. The task notes now also
say to hold the roll once the cup is empty rather than unwinding it, quote both
window ends in radians and degrees from the constants, and the prompt budget is
8186/8192.

The stop condition was graded, not stylistic, and it was wrong: the notes said to
stop "as soon as parcels leave", while the rubric asks for "most visible water to
reach the bowl ... without spills outside the vessels". Those two sentences hand a
policy different success criteria, and the cheap one wins - quitting one step into
the roll with two of thirteen parcels out is exactly run11's failure shape. The
sweep now runs until a settle produces nothing, and a test pins both halves of that
(the new sentence present, the old one stale) so a later edit cannot soften it back.

`probe_reach.py --close-lift` gains `--grip-here` (off by default). Worth recording
why it exists: the probe deliberately re-commands the raw aim before closing, as a
control for what a stale pose costs, so it closes on air (`fingers 0.0001/0.0001`)
and every pour number after it describes an empty hand. `--grip-here` closes where
the corrected descent left the hand instead - the pose the skill's own path uses -
and that still closes on air too, because the grasp posture pins j5 at `+2.897` and
leaves no y authority; the servo drifts 12.8 mm off a commanded y. So the probe
cannot measure a pour without also porting the skill's force-closed grip, which is
not worth it: the census in a real run already counts the parcels, and the video does
the rest.
