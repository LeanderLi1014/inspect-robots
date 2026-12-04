"""Robot descriptions this project drives.

Nothing here imports Isaac at module scope, so the numbers (start poses, joint
groups, gripper mappings, camera calibrations) stay unit-testable.
"""

from __future__ import annotations

from . import r1

__all__ = ["r1"]
