# inspect-robots-tasks

Embodiment-neutral benchmark tasks. The `pick_place` task describes the goal,
success rubric, step budget, and required backend capabilities/tools. It
contains no simulator IDs, asset paths, object coordinates, camera rigs, or
reset logic.

Use the `operator` grader with this task. Simulation-specific telemetry may be
attached by the backend but is not part of the neutral success definition.

```python
from inspect_robots import eval
from inspect_robots_tasks import pick_place_task

log, = eval(pick_place_task(), policy, embodiment, grader="operator")
```

The task requires `rgb`, `metric_depth`, `camera_calibration`,
`eef_pose_feedback`, and `cartesian_control`.
