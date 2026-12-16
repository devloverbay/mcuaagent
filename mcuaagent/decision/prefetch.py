"""Async speculative LLM prefetch: overlap DeepSeek fallback work with VLX observation / decision / execution.

While the current subtask is running on the main thread (observe → VLX choice / grid → action → verify),
a small background thread pool pre-computes the DeepSeek outputs that would otherwise block the main loop
only when they are needed:

- pick       — fallback candidate choice if VLX abstains / is low-confidence / grid grounding fails;
- replan     — a contingency plan in case this subtask fails verification (retries exhausted) or LLM.pick
               itself decides that replanning is needed;
- write_text — the literal text for a `need_text` subtask (so typing can start right after the click).

Results are only used when the plan version / candidate list still match and the result validates
(pick choice still in candidates; replan is a valid, different plan); otherwise the caller falls back to the
normal synchronous LLM call. Every consume records a `prefetch` trace event + log line.
"""
from __future__ import annotations

import copy
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass, field
from typing import Any, Optional

from ..models import Plan, PlanStep
from .planner_llm import LLMPlanner, PickResult


def _as_bool(v: Any, default: bool = True) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("1", "true", "yes", "on"):
            return True
        if s in ("0", "false", "no", "off", ""):
            return False
    if v is None:
        return default
    return bool(v)


def plan_signature(plan: Optional[Plan]) -> tuple:
    """Comparable signature of a plan (steps + done_rule) used to reject a prefetched 'replan' identical to current."""
    if plan is None:
        return ()
    steps = tuple(
        (str(s.action_hint), " ".join((s.instruction or "").split()), s.app_target or "", bool(s.need_text), s.text_intent or "")
        for s in (plan.steps or [])
    )
    return (steps, repr(plan.done_rule))


def format_prefetch_event(ev: dict) -> str:
    kind = str(ev.get("kind") or "")
    step = ev.get("step", "?")
    if kind == "start":
        kinds = ev.get("note") or ""
        return f"  [prefetch] step={step} 已启动后台 LLM 预取（{kinds}），与 VLX 决策/执行并行"
    label = {
        "pick": "pick（VLX 兜底选候选）",
        "replan": "失败替代方案（replan）",
        "write_text": "待输入文本（write_text）",
    }.get(kind, kind)
    extra = f"：{ev.get('note')}" if ev.get("note") else ""
    if ev.get("hit"):
        return (f"  [prefetch] step={step} ✓ 预取 {label} 命中"
                f"（后台已运行 {ev.get('elapsed_ms', 0)}ms，等待 {ev.get('waited_ms', 0)}ms{extra}）")
    return (f"  [prefetch] step={step} 预取 {label} 未命中"
            f"（等待 {ev.get('waited_ms', 0)}ms：{ev.get('note') or '不可用'}）→ 改为同步 LLM 调用")


class StepPrefetch:
    """Per-step handle: background tickets (pick / replan / write_text) + consume/discard API."""

    def __init__(
        self,
        *,
        step_no: int,
        retry: int,
        plan_version: int,
        step_id: int,
        tickets: dict,
        candidate_ids: set,
        wait_s: float,
        kinds: list,
    ):
        self.step_no = int(step_no)
        self.retry = int(retry)
        self.plan_version = int(plan_version)
        self.step_id = int(step_id)
        self.tickets: dict = dict(tickets)
        self.candidate_ids = set(candidate_ids)
        self.wait_s = float(wait_s)
        self.kinds = list(kinds)
        self.events: list[dict] = []
        self._consumed: set = set()
        self._dismissed = False
        self._lock = threading.Lock()
        self._event("start", True, note=" / ".join(self.kinds))

    # ------------------------------------------------------------------ events
    def _event(self, kind: str, hit: bool, waited_ms: int = 0, elapsed_ms: int = 0, note: str = "") -> None:
        ev = {"kind": kind, "hit": bool(hit), "waited_ms": int(waited_ms), "elapsed_ms": int(elapsed_ms),
              "note": (note or "")[:200], "step": self.step_no, "retry": self.retry}
        with self._lock:
            self.events.append(ev)

    def pop_events(self) -> list[dict]:
        with self._lock:
            out = list(self.events)
            self.events = []
            return out

    # ------------------------------------------------------------------ internals
    @property
    def dismissed(self) -> bool:
        return self._dismissed

    def _await(self, key: str) -> tuple[Any, int, int, str]:
        """Wait (bounded by wait_s) for one ticket. Returns (value, waited_ms, elapsed_ms, error_note)."""
        ticket = self.tickets.get(key)
        if ticket is None:
            return None, 0, 0, "未提交该预取"
        if key in self._consumed:
            return None, 0, 0, "预取结果已被消费"
        self._consumed.add(key)
        fut: Future = ticket["future"]
        t0 = time.perf_counter()
        try:
            val = fut.result(timeout=max(0.0, self.wait_s))
            waited = int((time.perf_counter() - t0) * 1000)
            elapsed = int((time.perf_counter() - ticket["started"]) * 1000)
            return val, waited, elapsed, ""
        except FutureTimeoutError:
            waited = int((time.perf_counter() - t0) * 1000)
            elapsed = int((time.perf_counter() - ticket["started"]) * 1000)
            return None, waited, elapsed, f"等待超时（{self.wait_s:.1f}s）"
        except Exception as e:  # worker raised (should be rare: LLMPlanner catches LLMError itself)
            waited = int((time.perf_counter() - t0) * 1000)
            elapsed = int((time.perf_counter() - ticket["started"]) * 1000)
            return None, waited, elapsed, f"{type(e).__name__}: {e}"

    def _valid_pick(self, val: Any) -> Optional[PickResult]:
        if not isinstance(val, PickResult):
            return None
        if val.action == "pick" and (not val.choice or val.choice not in self.candidate_ids):
            return None
        return val

    def _valid_replan(self, val: Any, current_plan: Optional[Plan]) -> Optional[Plan]:
        if not isinstance(val, Plan) or not val.steps or current_plan is None:
            return None
        if plan_signature(val) == plan_signature(current_plan):
            return None  # same plan again: not a useful contingency, let the caller replan synchronously
        try:
            val.version = int(getattr(current_plan, "version", 0)) + 1
            val.cursor = 0
        except Exception:
            return None
        return val

    # ------------------------------------------------------------------ consume API (called from main thread)
    def consume_pick(self) -> Optional[PickResult]:
        if self._dismissed:
            return None
        val, waited, elapsed, err = self._await("pick")
        pr = self._valid_pick(val)
        if pr is not None:
            self._event("pick", True, waited, elapsed,
                        f"LLM.pick={pr.action}" + (f" {pr.choice}" if pr.choice else ""))
            return pr
        note = err
        if not note:
            if val is None:
                note = "LLM.pick 返回空（调用失败/不可用）"
            elif not isinstance(val, PickResult):
                note = f"无效结果类型 {type(val).__name__}"
            else:
                note = f"LLM.pick 返回的候选 {val.choice or '-'} 不在当前候选中"
        self._event("pick", False, waited, elapsed, note)
        return None

    def consume_replan(self, current_plan: Optional[Plan]) -> Optional[Plan]:
        if self._dismissed:
            return None
        if current_plan is None:
            return None
        if int(getattr(current_plan, "version", 0)) != self.plan_version:
            # plan was already replaced by another fallback within this step: stale, do not wait for it
            if "replan" not in self._consumed:
                self._consumed.add("replan")
                self._event("replan", False, 0, 0, f"计划版本已变化（预取基于 v{self.plan_version}，当前 v{getattr(current_plan, 'version', 0)}）")
            return None
        val, waited, elapsed, err = self._await("replan")
        plan = self._valid_replan(val, current_plan)
        if plan is not None:
            self._event("replan", True, waited, elapsed, f"v{plan.version} steps={len(plan.steps)}")
            return plan
        note = err
        if not note:
            if val is None:
                note = "LLM.replan 返回空（调用失败/不可用）"
            elif isinstance(val, Plan) and val.steps:
                note = "预取替代方案与当前计划相同，已丢弃"
            else:
                note = f"无效结果类型 {type(val).__name__}"
        self._event("replan", False, waited, elapsed, note)
        return None

    def consume_write_text(self) -> Optional[str]:
        if self._dismissed or "write_text" not in self.tickets:
            return None
        val, waited, elapsed, err = self._await("write_text")
        if isinstance(val, str) and val.strip():
            self._event("write_text", True, waited, elapsed, f"{len(val)} 字")
            return val
        self._event("write_text", False, waited, elapsed, err or "返回空文本")
        return None

    def discard(self) -> None:
        """Drop remaining tickets (step succeeded / plan replaced / task finishing); pending ones are cancelled."""
        self._dismissed = True
        for key, ticket in self.tickets.items():
            if key not in self._consumed:
                try:
                    ticket["future"].cancel()
                except Exception:
                    pass
                self._consumed.add(key)


class PlanPrefetcher:
    """Owns the background thread pool and creates StepPrefetch handles."""

    def __init__(self, cfg, planner, *, planner_factory=None):
        get = cfg.get if hasattr(cfg, "get") else (lambda k, d=None: d)
        self.cfg = cfg
        self.planner = planner
        self.enabled = _as_bool(get("llm.async_prefetch.enabled", True), True)
        self.pick_enabled = _as_bool(get("llm.async_prefetch.pick", True), True)
        self.replan_enabled = _as_bool(get("llm.async_prefetch.replan", True), True)
        self.write_text_enabled = _as_bool(get("llm.async_prefetch.write_text", True), True)
        self.wait_s = float(get("llm.async_prefetch.wait_s", 15.0))
        self.max_workers = max(1, int(get("llm.async_prefetch.max_workers", 3)))
        self._planner_is_real = isinstance(planner, LLMPlanner)
        self._planner_factory = planner_factory  # optional override (tests)
        self._executor: Optional[ThreadPoolExecutor] = None
        self._lock = threading.Lock()
        self._closed = False

    def available(self) -> bool:
        if not self.enabled or self._closed:
            return False
        if not getattr(self.planner, "available", False):
            return False
        if self._planner_factory is not None or self._planner_is_real:
            return True
        # non-LLMPlanner fakes must opt in explicitly (keeps legacy unit-test fakes synchronous)
        return bool(getattr(self.planner, "supports_prefetch", False))

    def _worker_planner(self):
        if self._planner_factory is not None:
            return self._planner_factory()
        if self._planner_is_real:
            return LLMPlanner(self.cfg)
        return self.planner

    def _submit(self, fn) -> Future:
        with self._lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="mcuaagent-prefetch")
            ex = self._executor

        def run():
            pl = self._worker_planner()
            try:
                return fn(pl)
            finally:
                if pl is not self.planner:
                    try:
                        pl.close()
                    except Exception:
                        pass

        return ex.submit(run)

    def begin_step(
        self,
        *,
        task: str,
        plan: Plan,
        step: Optional[PlanStep],
        summary: dict,
        candidates: list,
        history: list[dict],
        step_no: int = 0,
        retry: int = 0,
        reason_hint: str = "",
    ) -> Optional[StepPrefetch]:
        if not self.available() or plan is None or step is None:
            return None
        # snapshots so the worker thread never sees the main loop's plan / history / summary mutate mid-flight
        plan_snap = Plan.from_dict(plan.to_dict())
        step_snap = next((s for s in plan_snap.steps if s.id == step.id), None) or PlanStep.from_dict(step.to_dict())
        step_snap.instruction = step.instruction
        summary_snap = copy.deepcopy(summary or {})
        hist_snap = copy.deepcopy(list(history or []))
        cand_snap = list(candidates or [])

        tickets: dict = {}
        kinds: list[str] = []
        try:
            if self.pick_enabled and cand_snap:
                hint = reason_hint or "主决策模型（VLX）弃权/低置信/网格未命中（这是后台预取）"
                fut = self._submit(lambda pl: pl.pick(task, plan_snap, step_snap, summary_snap, cand_snap, hist_snap, reason=hint))
                tickets["pick"] = {"future": fut, "started": time.perf_counter()}
                kinds.append("pick")
            if self.replan_enabled:
                replan_hint = (
                    f"预取：当前子目标「{step.instruction}」可能校验失败或目标控件不在当前画面。"
                    "请提前给出替代方案（不要重复已证明无效的动作，可换一种操作路径或调整子目标粒度；假设原动作未生效）。"
                )
                fut = self._submit(lambda pl: pl.replan(plan_snap, task, summary_snap, hist_snap, failure_reason=replan_hint))
                tickets["replan"] = {"future": fut, "started": time.perf_counter()}
                kinds.append("replan")
            if self.write_text_enabled and step.need_text:
                intent = step.text_intent or step.instruction
                fut = self._submit(lambda pl: pl.write_text(intent, task, context_summary=step.instruction))
                tickets["write_text"] = {"future": fut, "started": time.perf_counter()}
                kinds.append("write_text")
        except Exception:
            for t in tickets.values():
                try:
                    t["future"].cancel()
                except Exception:
                    pass
            return None
        if not tickets:
            return None
        return StepPrefetch(
            step_no=step_no, retry=retry, plan_version=int(getattr(plan, "version", 0)), step_id=int(getattr(step, "id", 0)),
            tickets=tickets, candidate_ids={c.id for c in cand_snap}, wait_s=self.wait_s, kinds=kinds,
        )

    def close(self) -> None:
        with self._lock:
            ex = self._executor
            self._executor = None
            self._closed = True
        if ex is not None:
            try:
                ex.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
