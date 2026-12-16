"""TaskContext: mutable per-task state carried through the main loop."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from ..models import Plan


@dataclass
class TaskContext:
    task: str
    plan: Plan
    step_no: int = 1
    retry: int = 0
    fallback_used: int = 0
    history: list[dict] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)

    def can_fallback(self, max_fallback: int) -> bool:
        return self.fallback_used < max_fallback
