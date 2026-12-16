"""Lightweight per-run timing book (P0-4): sections with calls / ms / summed counters, written to timings.json."""
from __future__ import annotations

from typing import Any, Optional


DEFAULT_SECTIONS = (
    "plan", "decide_choice", "decide_merged", "decide_noul", "decide_grid",
    "obs", "settle", "action", "verify", "checkpoint", "llm_pick", "llm_replan", "llm_write_text",
)


class TimingBook:
    """Collects per-run timings. `add(section, ms, ...)` increments calls and accumulates numeric extras."""

    def __init__(self):
        self.data: dict[str, dict] = {name: {"calls": 0, "ms": 0} for name in DEFAULT_SECTIONS}
        self.extra: dict[str, Any] = {}

    def add(self, section: str, ms: float = 0.0, *, calls: int = 1, cache_hit: bool = False, **sums: Any) -> None:
        sec = self.data.setdefault(section, {"calls": 0, "ms": 0})
        sec["calls"] = int(sec.get("calls", 0)) + int(calls)
        sec["ms"] = int(sec.get("ms", 0)) + int(round(float(ms or 0.0)))
        if cache_hit:
            sec["cache_hits"] = int(sec.get("cache_hits", 0)) + 1
        for k, v in sums.items():
            if isinstance(v, bool):
                sec[k] = int(sec.get(k, 0)) + (1 if v else 0)
            elif isinstance(v, (int, float)):
                sec[k] = sec.get(k, 0) + v

    def add_obs(self, obs: Optional[Any]) -> None:
        """Accumulate one observation's capture / AX / OCR timing (avoid double counting carried observations!)."""
        if obs is None:
            return
        t = getattr(obs, "timing_ms", {}) or {}

        def _i(k: str) -> int:
            try:
                return int(t.get(k, 0) or 0)
            except (TypeError, ValueError):
                return 0

        # after-observations include settle/stable wait inside observe_total_ms; those are tracked in their own
        # `settle` bucket, so subtract them here to avoid double counting in the breakdown.
        settle_total = _i("settle_ms") + _i("stable_ms")
        total = max(0, _i("observe_total_ms") - settle_total)
        self.add("obs", total, calls=1,
                 capture_ms=_i("capture_ms"), ax_ms=_i("ax_ms"), ocr_ms=_i("ocr_ms"))

    def add_settle(self, obs: Optional[Any]) -> None:
        if obs is None:
            return
        t = getattr(obs, "timing_ms", {}) or {}
        try:
            settle_ms = int(t.get("settle_ms", 0) or 0)
            stable_ms = int(t.get("stable_ms", 0) or 0)
        except (TypeError, ValueError):
            settle_ms = stable_ms = 0
        self.add("settle", settle_ms + stable_ms, calls=1, settle_ms=settle_ms, stable_ms=stable_ms)

    @staticmethod
    def _fmt_sec(name: str, sec: dict, extra: str = "") -> str:
        return f"{name}={sec.get('ms', 0)}ms×{sec.get('calls', 0)}{extra}"

    def breakdown(self) -> str:
        """One-line human-readable breakdown for the `[finish]` log."""
        d = self.data
        def s(name: str) -> dict:
            return d.get(name, {"calls": 0, "ms": 0})
        obs = s("obs")
        obs_extra = f"(capture={obs.get('capture_ms', 0)}ms,ax={obs.get('ax_ms', 0)}ms,ocr={obs.get('ocr_ms', 0)}ms)"
        parts = [
            self._fmt_sec("plan", s("plan")),
            self._fmt_sec("decide_choice", s("decide_choice"), (f"(cache={s('decide_choice').get('cache_hits', 0)})" if s("decide_choice").get("cache_hits") else "")),
        ]
        if s("decide_merged").get("calls"):
            parts.append(self._fmt_sec("decide_merged", s("decide_merged")))
        parts.append(self._fmt_sec("decide_noul", s("decide_noul")))
        if s("decide_grid").get("calls"):
            parts.append(self._fmt_sec("decide_grid", s("decide_grid")))
        parts.append(f"obs={obs.get('ms', 0)}ms×{obs.get('calls', 0)}{obs_extra}")
        parts.append(self._fmt_sec("action", s("action")))
        settle = s("settle")
        parts.append(f"settle={settle.get('ms', 0)}ms(settle={settle.get('settle_ms', 0)}ms,stable={settle.get('stable_ms', 0)}ms)")
        ver = s("verify")
        if ver.get("calls"):
            parts.append(self._fmt_sec("verify", ver, f"(noul_ms={ver.get('noul_ms', 0)}ms,skipped={ver.get('noul_skipped', 0)})"))
        cp = s("checkpoint")
        parts.append(f"checkpoint={cp.get('calls', 0)}×{cp.get('ms', 0)}ms")
        pf = s("prefetch")
        if pf.get("calls") or pf.get("hit") or pf.get("miss"):
            parts.append(f"prefetch(hit={pf.get('hit', 0)},miss={pf.get('miss', 0)},wait={pf.get('waited_ms', 0)}ms)")
        return "  breakdown: " + " ".join(parts)

    def to_dict(self, *, elapsed_ms: Optional[int] = None, status: str = "", steps_used: int = 0, fallback_used: int = 0) -> dict:
        out: dict = {}
        if elapsed_ms is not None:
            out["elapsed_ms"] = int(elapsed_ms)
        if status:
            out["status"] = status
        out["steps_used"] = int(steps_used)
        out["fallback_used"] = int(fallback_used)
        out.update(self.data)
        out["breakdown"] = self.breakdown().strip()
        if self.extra:
            out["extra"] = dict(self.extra)
        return out
