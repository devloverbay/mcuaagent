"""DecisionRouter: 2B choice + done -> abstain / gray-zone dual question -> LLM fallback.

Matches docs/03-流程图.md F2. All thresholds are read from config (placeholder values until M3).
"""
from __future__ import annotations

import random
import time
from collections import deque
from typing import Any, Optional

from ..candidates.builder import shift_candidates
from ..candidates.marks import render_marks
from ..mac.capture import data_url_from_pil
from ..models import Candidate, Decision, Observation, Plan, PlanStep, RouteResult
from ..obs.summary import summarize_obs
from .grid import GridGrounder


class DecisionRouter:
    def __init__(self, cfg, client, planner, grid=None):
        self.cfg = cfg
        self.client = client
        self.planner = planner
        # Coarse-to-fine grid visual grounding (enabled by grid.enabled in config; disabled by default in code
        # so unit tests / configs without a `grid:` section keep the pure candidate-choice behaviour).
        self.grid = grid if grid is not None else GridGrounder(cfg, client)
        get = cfg.get if hasattr(cfg, "get") else (lambda k, d=None: d)
        self.t = cfg.thresholds if hasattr(cfg, "thresholds") else {"done": 0.7, "abstain": 0.5, "conf": 0.5, "gray": 0.15, "verify": 0.6}
        self.max_fallback = int(get("runtime.max_fallback", 3))
        self.failure_threshold = int(get("decision.circuit.failure_threshold", 3))
        self.failure_window_s = float(get("decision.circuit.window_s", 30.0))
        self.image_max_side = int(get("decision.image_max_side", 0))
        # P0-2: gray-zone consistency dual question sends a 2nd Decide call for the same step. The merged post-action
        # pipeline targets <=1 Decide call per step, so configs/default.yaml sets this false (true = old behaviour).
        self.gray_dual = bool(get("decision.gray_dual_question", True))
        self.timings = None  # optional TimingBook attached by Orchestrator
        self._done_note = ""
        self._failures: deque[float] = deque()

    # ------------------------------------------------------------ circuit breaker
    def _prune_failures(self) -> None:
        now = time.time()
        while self._failures and now - self._failures[0] > self.failure_window_s:
            self._failures.popleft()

    def _record_failure(self) -> None:
        self._failures.append(time.time())
        self._prune_failures()

    def _record_success(self) -> None:
        """Circuit breaker counts *consecutive* failures: any successful 2B response resets the streak."""
        self._failures.clear()

    def circuit_open(self) -> bool:
        self._prune_failures()
        return len(self._failures) >= self.failure_threshold

    # ------------------------------------------------------------------- helpers
    def _state(self, obs: Observation, step_no: int) -> dict:
        return {
            "app": obs.app_bundle or obs.app_name,
            "window": obs.window.title if obs.window else "",
            "step": step_no,
        }

    @staticmethod
    def _noul_done_allowed(plan: Plan) -> bool:
        """Accept a 2B/网格 `done` noul as task completion only once every planned subgoal was executed
        (`plan.is_finished()`, i.e. the completion-check phase). Mid-plan done signals are hallucination-prone
        (especially on small local models) and used to cause false SUCCESS with many steps left."""
        try:
            return bool(plan.is_finished())
        except Exception:
            return False

    def _note_ignored_done(self, plan: Plan, decision: Optional[Decision], source: str = "2B") -> None:
        try:
            d = float(getattr(decision, "done", 0.0) or 0.0)
            cursor = int(getattr(plan, "cursor", 0) or 0)
            total = len(getattr(plan, "steps", None) or [])
        except Exception:
            d, cursor, total = 0.0, 0, 0
        note = f"忽略{source} done={d:.2f}（计划尚未完成 {cursor}/{total}，先执行当前子目标）"
        self._done_note = note
        try:
            self._last_ignored_done = {"done": d, "cursor": cursor, "steps": total, "source": source}
        except Exception:
            pass

    def _urgency_reason(self, d: Decision) -> str:
        if d.choice == "none":
            return "2B 选择了 none（以上都不是）"
        if d.p_none > self.t["abstain"]:
            return f"p_none={d.p_none:.2f} > θ_abstain={self.t['abstain']:.2f}"
        if d.confidence < self.t["conf"]:
            return f"confidence={d.confidence:.2f} < τ_conf={self.t['conf']:.2f}"
        return "2B 低置信 / 弃权"

    def _fallback(
        self,
        *,
        reason: str,
        task: str,
        obs: Observation,
        plan: Plan,
        candidates: list[Candidate],
        fallback_used: int,
        history: list[dict],
        d: Optional[Decision],
        prefetch: Optional[Any] = None,
    ) -> RouteResult:
        if fallback_used >= self.max_fallback:
            return RouteResult(kind="failed", source="fallback_exhausted", reason=f"{reason}；兜底预算耗尽（{fallback_used}/{self.max_fallback}）", decision=d)
        if not getattr(self.planner, "available", False):
            return RouteResult(kind="failed", source="no_planner", reason=f"{reason}；LLM 未配置，无法兜底", decision=d)
        step = plan.current()
        if step is None:
            return RouteResult(kind="failed", source="no_step", reason=f"{reason}；计划为空", decision=d)
        summary = summarize_obs(obs)
        tb = getattr(self, "timings", None)
        # Async prefetch: the background LLM.pick (started when this step began, in parallel with VLX) is usually
        # already done by now -> no waiting. It is validated against the current candidate list; a miss/timeout
        # falls back to the normal synchronous LLM.pick.
        pr = prefetch.consume_pick() if prefetch is not None else None
        if pr is None:
            t0 = time.perf_counter()
            pr = self.planner.pick(task, plan, step, summary, candidates, history, reason=reason)
            if tb is not None:
                tb.add("llm_pick", int((time.perf_counter() - t0) * 1000))
        if pr is None:
            return RouteResult(kind="failed", source="llm_error", reason=f"{reason}；LLM.pick 调用失败: {self.planner.last_error}", decision=d)
        if pr.action == "pick" and pr.choice:
            return RouteResult(kind="choice", source="llm_pick", choice=pr.choice, reason=pr.reason or reason, decision=d, consumed_fallback=True)
        if pr.action == "replan":
            # Prefer the prefetched contingency plan (if still valid for this plan version and different); otherwise
            # replan synchronously with the real fallback reason.
            newplan = prefetch.consume_replan(plan) if prefetch is not None else None
            if newplan is None:
                t0 = time.perf_counter()
                newplan = self.planner.replan(plan, task, summary, history, failure_reason=reason)
                if tb is not None:
                    tb.add("llm_replan", int((time.perf_counter() - t0) * 1000))
            if newplan is not None:
                return RouteResult(kind="replan", source="llm_replan", plan=newplan, reason=pr.reason or reason, decision=d, consumed_fallback=True)
            return RouteResult(kind="failed", source="llm_replan_failed", reason=f"{reason}；LLM.replan 失败: {self.planner.last_error}", decision=d)
        return RouteResult(kind="failed", source="llm_abort", reason=f"{reason}；LLM 判断无法继续: {pr.reason}", decision=d)

    # ------------------------------------------------------------------- decide
    def decide(
        self,
        *,
        task: str,
        obs: Observation,
        plan: Plan,
        candidates: list[Candidate],
        marks_image,
        step_no: int,
        fallback_used: int,
        history: list[dict],
        rule_done: bool = False,
        high_risk: bool = False,
        rng: Optional[random.Random] = None,
        prefetch: Optional[Any] = None,
        precomputed_decision: Optional[Decision] = None,
    ) -> RouteResult:
        """Choose the action for the current step.

        `precomputed_decision` (P0-2) is the `next_choice` answer already obtained from the previous step's merged
        post-action Decide request: no extra Decide call is made here; the decision goes through the same done /
        abstain / grid-fallback / LLM-fallback logic (gray-zone dual question is skipped because the answer came
        from the merged request; high-risk steps are never precomputed by the orchestrator).
        """
        if rule_done:
            return RouteResult(kind="success", source="rule")
        if self.circuit_open():
            return RouteResult(kind="paused", source="circuit_open", reason="2B 熔断中（30s 内连续失败达到阈值）")
        step = plan.current()
        if step is None:
            return RouteResult(kind="failed", source="no_step", reason="计划没有任何子目标")
        self._done_note = ""
        if obs.screenshot is None:
            return RouteResult(kind="paused", source="no_screenshot", reason="缺少当前窗口截图")

        state = self._state(obs, step_no)
        # grid prompts are stateless too: carry the full task / plan goal so L2/L3 know what they are locating
        grid_state = {**state, "task": task, "goal": str(getattr(plan, "goal", "") or "")}
        instruction = step.instruction
        done_q = plan.done_question()
        tb = getattr(self, "timings", None)

        if precomputed_decision is not None:
            return self._resolve_decision(
                d=precomputed_decision, task=task, obs=obs, plan=plan, candidates=candidates, step_no=step_no,
                fallback_used=fallback_used, history=history, high_risk=high_risk, rng=rng, prefetch=prefetch,
                allow_dual=False, precomputed=True,
            )

        # 0) Grid-first: grid.only_clicks (只用矩阵定位点击) OR AX/OCR/控件候选太少（不含 key_* 快捷键）
        #    → skip the control tree / shortcut candidates and locate the click with coarse-to-fine grid grounding.
        #    Completion-check iterations (plan finished) never grid-click the last target again.
        if (not plan.is_finished()) and self.grid.should_go_first(candidates, step):
            t_g = time.perf_counter()
            gr = self.grid.ground(obs=obs, instruction=instruction, done_question=done_q, state=grid_state)
            if tb is not None:
                tb.add("decide_grid", int((time.perf_counter() - t_g) * 1000))
            if gr.ok and gr.candidate is None:
                # grid noul judged the task done mid-plan: always ignore here (plan is not finished in this branch)
                # and fall through to the normal candidate decision instead of reporting a false SUCCESS.
                self._note_ignored_done(plan, gr.decision, "网格")
            elif gr.ok and gr.candidate is not None:
                self._record_success()
                return RouteResult(kind="choice", source="grid_first", choice=gr.candidate.id, candidate=gr.candidate,
                                   decision=gr.decision, reason=gr.reason, grid=gr)
            elif gr.failure_kind == "api_error":
                # grid request itself failed (e.g. transient API error): count it, then still try the normal
                # candidate-choice call below so a successful normal decision can proceed.
                self._record_failure()
                if self.circuit_open():
                    return RouteResult(kind="paused", source="circuit_open",
                                       reason=f"网格定位失败并触发熔断: {gr.last_error or gr.reason}", decision=gr.decision, grid=gr)
            else:
                only = bool(getattr(self.grid, "only_clicks", False))
                if only:
                    reason = f"grid.only_clicks=true（只用矩阵定位点击）→ 网格定位失败：{gr.reason}"
                else:
                    reason = f"AX/OCR 候选过少（<{self.grid.trigger_min_candidates} 个，直接走网格）→ 网格定位失败：{gr.reason}"
                # grid-only click mode: never fall back to clicking an AX/OCR/shortcut candidate; give LLM.pick an
                # empty candidate list (so it can only ask for replan / abort) and skip the prefetched candidate pick.
                route = self._fallback(reason=reason, task=task, obs=obs, plan=plan,
                                       candidates=([] if only else candidates),
                                       fallback_used=fallback_used, history=history, d=gr.decision,
                                       prefetch=(None if only else prefetch))
                route.grid = gr
                return route

        url = data_url_from_pil(marks_image, max_side=self.image_max_side)
        t0 = time.perf_counter()
        d = self.client.decide(url, candidates, instruction, state, done_q, rng=rng)
        if tb is not None:
            tb.add("decide_choice", int((time.perf_counter() - t0) * 1000), cache_hit=bool(getattr(d, "cache_hit", False)))
        return self._resolve_decision(
            d=d, task=task, obs=obs, plan=plan, candidates=candidates, step_no=step_no,
            fallback_used=fallback_used, history=history, high_risk=high_risk, rng=rng, prefetch=prefetch,
            allow_dual=True, precomputed=False,
        )

    def _resolve_decision(
        self,
        *,
        d: Decision,
        task: str,
        obs: Observation,
        plan: Plan,
        candidates: list[Candidate],
        step_no: int,
        fallback_used: int,
        history: list[dict],
        high_risk: bool,
        rng: Optional[random.Random],
        prefetch: Optional[Any],
        allow_dual: bool,
        precomputed: bool = False,
    ) -> RouteResult:
        step = plan.current()
        if d.error:
            self._record_failure()
            return RouteResult(kind="paused", source="2b_error", reason=f"2B 调用失败: {d.error}", decision=d)
        self._record_success()

        # 1) done? Only trust the noul done signal during the explicit completion-check phase (plan finished);
        # otherwise an over-eager done mid-plan would report SUCCESS with subgoals still unexecuted.
        if d.done > self.t["done"]:
            if self._noul_done_allowed(plan):
                return RouteResult(kind="success", source="noul", reason=f"done={d.done:.2f} > θ_done={self.t['done']:.2f}", decision=d)
            self._note_ignored_done(plan, d, "2B")

        tb = getattr(self, "timings", None)
        instruction = step.instruction if step is not None else ""
        done_q = plan.done_question()
        state = self._state(obs, step_no)
        grid_state = {**state, "task": task, "goal": str(getattr(plan, "goal", "") or "")}
        valid_ids = {c.id for c in candidates}
        # 2) abstain / low confidence? -> try grid visual grounding first, then LLM fallback
        if d.choice == "none" or d.choice not in valid_ids or d.p_none > self.t["abstain"] or d.confidence < self.t["conf"]:
            low_reason = self._urgency_reason(d) if d.choice in valid_ids or d.choice == "none" else f"2B 返回了无效候选 {d.choice}"
            gr = None
            # Grid fallback on low confidence sends another VLX request; configs/default.yaml disables it for rich
            # candidate lists (`grid.on_low_confidence: false`) so low-confidence steps go straight to LLM fallback
            # (<=1 Decide call per step). Sparse-candidate grid-first above is unaffected.
            if self.grid.available() and bool(getattr(self.grid, "on_low_confidence", True)):
                t_g = time.perf_counter()
                gr = self.grid.ground(obs=obs, instruction=instruction, done_question=done_q, state=grid_state)
                if tb is not None:
                    tb.add("decide_grid", int((time.perf_counter() - t_g) * 1000))
                if gr.ok and gr.candidate is None:
                    if self._noul_done_allowed(plan):
                        self._record_success()
                        return RouteResult(kind="success", source="noul_grid", decision=gr.decision, grid=gr,
                                           reason=f"{low_reason} → 网格判定已完成：{gr.reason}")
                    self._note_ignored_done(plan, gr.decision, "网格")
                if gr.ok and gr.candidate is not None:
                    self._record_success()
                    return RouteResult(kind="choice", source="grid_fallback", choice=gr.candidate.id, candidate=gr.candidate,
                                       decision=gr.decision, grid=gr, reason=f"{low_reason} → 网格视觉定位：{gr.reason}")
                if gr.failure_kind == "api_error":
                    self._record_failure()
                    if self.circuit_open():
                        return RouteResult(kind="paused", source="circuit_open", decision=d, grid=gr,
                                           reason=f"网格定位失败并触发熔断: {gr.last_error or gr.reason}")
                low_reason = f"{low_reason}；网格视觉定位未命中：{gr.reason}"
            route = self._fallback(reason=low_reason, task=task, obs=obs, plan=plan, candidates=candidates,
                                   fallback_used=fallback_used, history=history, d=d, prefetch=prefetch)
            if gr is not None:
                route.grid = gr
            return route

        # 3) gray zone / high-risk step -> consistency dual question (main choice only; precomputed merged answers skip it)
        if allow_dual and self.gray_dual and (d.confidence < self.t["conf"] + self.t["gray"] or high_risk):
            shifted, mapping = shift_candidates(candidates, rng=rng)
            shifted_img = render_marks(obs.screenshot, shifted)
            url2 = data_url_from_pil(shifted_img, max_side=self.image_max_side)
            t_d = time.perf_counter()
            d2 = self.client.decide(url2, shifted, instruction, state, done_q, rng=rng)
            if tb is not None:
                tb.add("decide_choice", int((time.perf_counter() - t_d) * 1000), cache_hit=bool(getattr(d2, "cache_hit", False)))
            if d2.error:
                self._record_failure()
                if self.circuit_open():
                    return RouteResult(kind="paused", source="circuit_open", reason=f"一致性双问时 2B 调用失败并触发熔断: {d2.error}", decision=d)
                return self._fallback(reason=f"一致性双问调用失败: {d2.error}", task=task, obs=obs, plan=plan, candidates=candidates,
                                      fallback_used=fallback_used, history=history, d=d, prefetch=prefetch)
            self._record_success()
            if d2.done > self.t["done"] and d2.choice not in mapping and self._noul_done_allowed(plan):
                return RouteResult(kind="success", source="noul_dual", reason=f"双问 done={d2.done:.2f}", decision=d)
            fp2 = mapping.get(d2.choice or "")
            first = next((c for c in candidates if c.id == d.choice), None)
            fp1 = first.fingerprint if first else None
            if fp2 is not None and fp1 is not None and fp2 == fp1:
                return RouteResult(kind="choice", source="2b_dual", choice=d.choice, decision=d,
                                   reason=f"灰区/高风险步骤双问一致（conf={d.confidence:.2f}）")
            return self._fallback(
                reason=f"一致性双问不一致（第一次 {d.choice}，第二次 {d2.choice}）",
                task=task, obs=obs, plan=plan, candidates=candidates, fallback_used=fallback_used, history=history,
                d=d, prefetch=prefetch,
            )

        # 4) normal
        return RouteResult(kind="choice", source=("2b_merged" if precomputed else "2b"), choice=d.choice, decision=d,
                           reason=getattr(self, "_done_note", "") or "")
