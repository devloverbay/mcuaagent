"""Mock 2B client for offline wiring tests & `--mock` demos. NOT a model replacement."""
from __future__ import annotations

import random
from typing import Any, Optional

from ..candidates.builder import build_criteria
from ..candidates.rank import text_match_score
from ..models import Candidate, Decision


class MockDecisionClient:
    """Deterministic-ish fake: picks the candidate whose text best matches the instruction.

    `script` can be a list of dicts like {"choice": "ax_2", "confidence": 0.92, "done": 0.0, "p_none": 0.02};
    each decide() call pops the next item (last one repeats). `noul_script` similar for noul scores.
    """

    def __init__(self, script: Optional[list[dict]] = None, noul_script: Optional[list[float]] = None, noul_default: float = 0.9):
        self.script = list(script or [])
        self.noul_script = list(noul_script or [])
        self.noul_default = float(noul_default)
        self._i = 0
        self._j = 0
        self.calls: list[dict] = []

    def decide(
        self,
        image_data_url: str,
        candidates: list[Candidate],
        instruction: str,
        state: dict,
        done_instruction: str,
        rng: Optional[random.Random] = None,
    ) -> Decision:
        self.calls.append({"instruction": instruction, "candidates": [c.id for c in candidates], "state": dict(state or {})})
        if self.script:
            spec = dict(self.script[min(self._i, len(self.script) - 1)])
            self._i += 1
            choice = str(spec.get("choice") or "none")
            valid = {c.id for c in candidates} | {"none"}
            if choice not in valid:
                choice = "none"
            return Decision(
                choice=choice,
                p_none=float(spec.get("p_none", 1.0 if choice == "none" else 0.02)),
                confidence=float(spec.get("confidence", 0.95)),
                done=float(spec.get("done", 0.0)),
                latency_ms=1,
                raw_excerpt="(mock)",
            )
        if not candidates:
            return Decision(choice="none", p_none=1.0, confidence=0.9, done=0.0, latency_ms=1, raw_excerpt="(mock)")
        best = max(candidates, key=lambda c: (text_match_score(c.text, instruction), -c.rank))
        return Decision(choice=best.id, p_none=0.02, confidence=0.92, done=0.0, latency_ms=1, raw_excerpt="(mock)")

    def noul(self, image_data_url: str, instruction: str, state: dict) -> tuple[Optional[float], int, str]:
        if self.noul_script:
            val = float(self.noul_script[min(self._j, len(self.noul_script) - 1)])
            self._j += 1
            return val, 1, ""
        return self.noul_default, 1, ""

    def decide_merged(self, image_data_url, candidates, next_instruction, state, done_instruction, verify_question=None, rng=None):
        """Mock merged reply: verify passes, next decision reuses the mock pick logic with done=0."""
        from .merged import MergedReply

        nd = self.decide(image_data_url, candidates, next_instruction or "", state or {}, done_instruction or "", rng=rng)
        nd.done = 0.0
        return MergedReply(verify_score=0.95, verify_present=bool(verify_question), next_decision=nd,
                           next_present=bool(next_instruction and candidates), done=0.0, latency_ms=1)

    def grid_request(self, payload: dict) -> tuple[Any, int, str]:
        """Deterministic fake grid answers so `--mock` demos can exercise the grid path without a server."""
        answers: dict = {}
        for qid, q in ((payload or {}).get("questions") or {}).items():
            if not isinstance(q, dict):
                continue
            qtype = str(q.get("type") or "")
            if qtype == "choice":
                keys = [k for k in (q.get("criteria") or {}).keys() if k != "none"]
                pick = "none"
                if keys:
                    n = len(keys)
                    side = int(round(n ** 0.5))
                    if side >= 2 and side * side == n and not keys[0].startswith(("x", "y")) and "_" in keys[0]:
                        # square grid: pick the cell at (rows//2, cols//2) so mock clicks the visual centre-ish cell
                        pick = keys[(side // 2) * side + (side // 2)]
                    else:
                        pick = keys[n // 2]  # 1D list (x / y columns or rows)
                answers[qid] = {"type": "choice", "choice": pick, "confidence": 0.8,
                                "probabilities": {pick: 0.8, "none": 0.02}}
            elif qtype == "noul":
                answers[qid] = {"type": "noul", "noul": 0.0 if qid == "done" else 0.9}
        return {"model": "mock-grid", "answers": answers}, 1, ""

    def tcp_reachable(self) -> tuple[bool, str]:
        return True, "mock 模式（不访问网络）"

    def close(self) -> None:
        pass
