"""Hook for controlling MaxWell recording/saving.

Not implemented yet: the plan is to coordinate saving over SSH to the MaxWell PC on the
local network. The experiment runner already calls these methods at the right points,
so an SSH implementation only needs to subclass RecordingControl and be passed to
ExperimentRunner (see experiment.py).
"""
from __future__ import annotations


class RecordingControl:
    """Default: no recording control. Every method is a no-op."""

    name = "none"

    def check_ready(self) -> tuple[bool, str]:
        """Called before a run. Return (ok, message); if not ok the user is asked."""
        return True, "MaxWell recording control not configured"

    def start_run(self, run_id: str, conditions) -> None:
        pass

    def start_condition(self, index: int, condition) -> None:
        pass

    def end_condition(self, index: int, condition) -> None:
        pass

    def end_run(self, completed: bool) -> None:
        pass
