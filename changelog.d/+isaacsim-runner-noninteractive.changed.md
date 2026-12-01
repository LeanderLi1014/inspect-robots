**Isaac Sim / Isaac Lab plugin:** `scripts/run_general_task.py` no longer waits on the
terminal at the end of a trial. It dropped `grader="operator"`, so the
`did the robot succeed? [y/n/partial/skip]` prompt is gone, and it dropped the
`spin_until_enter` "Press Enter to close the Isaac Sim window" wait, so an unattended
run now finishes and encodes its MP4s by itself — `close()` writes both videos before
Kit's `app.close()`, which the wait used to sit in front of. A verdict can still be
recorded without stdin via the new `--verdict y|n`, which is written through the
`Grader` protocol (the same `operator_judgement` plus operator event the scorer reads).
Omitting it leaves the trial ungraded, and the `operator` scorer reports failure with
`no operator judgement recorded`, so `success_at_end` is not an outcome on that path:
judge the run from the recorded video and the end-of-episode census.
