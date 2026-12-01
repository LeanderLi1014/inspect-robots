The `pour` task's step budget rose from 600 to 1000, in the Isaac scene spec and in
the backend-neutral `pour_task()` default alike. A side grasp no longer fits the old
cap: the align burst turns the wrist in a clear lateral column, which costs ~320
steps, and a measured run reached a held cup only after 318 align + 81 close + ~130
staged lift steps. Under 600 the episode ended before the tilt.

The `BUDGET:` line in the task notes now quotes those measured numbers instead of a
phase plan (1300 steps) that exceeded the cap it was printed next to, and a test pins
the two together so they cannot drift apart again.
