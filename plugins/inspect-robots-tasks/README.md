# inspect-robots-tasks

Embodiment-neutral benchmark tasks. The `pour` task describes the goal, success
rubric, step budget, and required backend capabilities/tools. It contains no
simulator IDs, asset paths, object coordinates, camera rigs, or reset logic.

Use the `operator` grader with this task. Simulation-specific telemetry may be
attached by the backend but is not part of the neutral success definition.

```python
from inspect_robots import eval
from inspect_robots_tasks import pour_task

log, = eval(pour_task(), policy, embodiment, grader="operator")
```

The task requires `rgb`, `metric_depth`, `camera_calibration`,
`eef_pose_feedback`, `cartesian_control`, and `grasp_tools`. Compatibility is
checked before `reset()`; missing capabilities stop the run before robot motion.
