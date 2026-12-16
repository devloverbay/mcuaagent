"""Speculative-runner: all-DeepSeek agent loop with a rolling 2–3 request look-ahead pipeline.

This runner is enabled when `speculation.enabled: true` (normally together with
`decision.api: deepseek`). It keeps the same safety/execution/verification guarantees as the main
Orchestrator, but replaces the blocking per-step decision with the `SpeculativeEngine` window:

    request 0 (real screen + candidates) ─┐
    request 1 ("assume step 0 succeeded") ─┼─ stream events + parsed predictions
    request 2 ("assume steps 0-1 done")  ─┘

When the real executor reaches a step, the already-running prediction is reconciled against the
actual screen's candidates. Hit -> execute without waiting for a fresh model call; miss -> cancel
and restart the window from the real observation.
"""
from __future__ import annotations

import copy
import json
import random
import time
from typing import Any, Callable, Optional

from ..candidates.builder import CandidateBuilder
from ..candidates.marks import render_marks
from ..decision.planner_llm import LLMPlanner
from ..exec.executor import ActionExecutor
from ..mac import apps as mac_apps
from ..mac.capture import data_url_from_pil
from ..models import ActionResult, Candidate, Decision, Observation, ObservationError, Plan, PlanStep, TaskResult
from ..obs.summary import summarize_obs
from ..safety.guard import SafetyGuard
from ..verify.rules import RuleEngine
from ..verify.verifier import Verifier
from .speculation import SpecPrediction, SpeculativeEngine, reconcile_prediction
from .trace import TraceWriter


def _hist(step: PlanStep, *, action: str, choice: str = "", passed: bool = False, rule: str = "",
          reason: str = "", source: str = "", attribution: str = "") -> dict:
    return {
        "step": step.id if step else 0,
        "instruction": (step.instruction if step else "")[:80],
        "action": action, "choice": choice, "rule": rule, "passed": bool(passed),
        "reason": (reason or "")[:180], "source": source, "attribution": attribution,
    }


class SpeculativeRunner:
    def __init__(
        self,
        cfg,
        *,
        observer,
        planner: LLMPlanner,
        executor: ActionExecutor,
        verifier: Verifier,
        rule_engine: RuleEngine,
        safety: SafetyGuard,
        builder: CandidateBuilder,
        client,
        on_event: Optional[Callable[[str, dict], None]] = None,
        runs_dir: Optional[str] = None,
        should_stop: Optional[Callable[[], bool]] = None,
    ):
        self.cfg = cfg
        get = cfg.get if hasattr(cfg, "get") else (lambda k, d=None: d)
        self.observer = observer
        self.planner = planner
        self.executor = executor
        self.verifier = verifier
        self.rule_engine = rule_engine
        self.safety = safety
        self.builder = builder
        self.client = client
        self.on_event = on_event
        self.runs_dir = runs_dir or str(get("logging.runs_dir", "runs"))
        self.should_stop = should_stop or (lambda: False)
        self.max_steps = int(get("runtime.max_steps", 15))
        self.max_retry = int(get("runtime.max_retry", 2))
        self.open_app_wait_s = float(get("verify.open_app_wait_s", 5.0))
        self.image_max_side = int(get("decision.image_max_side", 0) or 0)
        self.fast_strong_pass = bool(get("verify.fast_strong_pass", True))
        self.spec_enabled = bool(get("speculation.enabled", False))
        self.match_threshold = float(get("speculation.match_threshold", 0.5) or 0.5)
        self.require_spec_noul_agree = bool(get("speculation.require_noul_agree", True))
        self.history_for_llm = int(get("runtime.history_for_llm", 4))
        self.done_threshold = float(get("thresholds.done", 0.7))
        self.verify_threshold = float(cfg.thresholds.get("verify", 0.6)) if hasattr(cfg, "thresholds") else float(get("thresholds.verify", 0.6))
        self.trace: Optional[TraceWriter] = None
        self.engine: Optional[SpeculativeEngine] = None
        self._last_spec_emit = 0.0
        self.timings = {"plan_ms": 0, "decide_ms": 0, "spec_wait_ms": 0, "obs_ms": 0, "verify_ms": 0, "action_ms": 0, "steps": 0}
        self.spec_log: list[dict] = []

    # ------------------------------------------------------------------ events / trace
    def _emit(self, kind: str, **data: Any) -> None:
        if self.on_event:
            try:
                self.on_event(kind, data)
            except Exception:
                pass

    def _note(self, text: str) -> None:
        self._emit("note", text=text)

    def _rollback_speculation(self, from_step_index: int, reason: str) -> None:
        """Immediately invalidate in-flight / queued look-ahead predictions after a failed verification.

        Running HTTP streams cannot be killed mid-read, but their tickets are removed from the active set:
        late deltas / results are ignored and can never be consumed for a later step.
        """
        if self.engine is None:
            return
        self.engine.cancel_from(max(0, int(from_step_index)))
        self._note(f"  [spec] 回退：取消 step#{int(from_step_index) + 1} 起的超前预测（{reason}），将从真实画面重新观测并重启")
        if self.trace is not None:
            self.trace.event("spec_rollback", from_step_index=int(from_step_index), reason=reason[:200])

    def _on_spec_event(self, ev: dict) -> None:
        kind = ev.get("kind")
        idx = ev.get("step_index")
        if kind == "start":
            self._note(f"  [spec] step#{idx + 1} 超前推理请求已发出（窗口宽度 {ev.get('width')}）")
        elif kind == "ready":
            p = ev.get("prediction") or {}
            self._note(
                f"  [spec] step#{idx + 1} 预测就绪 {p.get('latency_ms', '?')}ms "
                f"action={p.get('action_type')} target={str(p.get('target_text') or p.get('candidate_id') or p.get('shortcut') or '')[:32]} "
                f"conf={p.get('confidence', 0):.2f}"
            )
        elif kind == "error":
            self._note(f"  [spec] step#{idx + 1} 预测失败：{str((ev.get('prediction') or {}).get('error') or '')[:100]}")
        elif kind == "reconciled":
            self._note(f"  [spec] step#{idx + 1} {'✓ 命中' if ev.get('hit') else '✗ 未命中'}（{ev.get('how', '')}）")
        # delta events are accumulated in engine.events(); only non-delta events go to trace (avoid huge traces)
        if kind != "delta" and self.trace is not None:
            self.trace.event("spec", **ev)

    # ------------------------------------------------------------------ helpers
    def _stop(self) -> bool:
        try:
            return bool(self.should_stop())
        except Exception:
            return False

    def _finish(self, result: TaskResult, status: str, *, detail: str = "", reason: str = "",
                attribution: str = "", steps_used: int = 0, done_source: str = "") -> TaskResult:
        result.status = status
        result.detail = detail
        result.reason = reason
        result.attribution = attribution
        result.steps_used = steps_used
        result.done_source = done_source
        result.finished_at = time.time()
        result.elapsed_ms = int((result.finished_at - result.started_at) * 1000)
        if self.trace is not None:
            self.trace.save_json("timings.json", {**self.timings, "elapsed_ms": result.elapsed_ms,
                                                  "spec_stats": self.engine.stats if self.engine else {}})
            self.trace.finish(result)
        self._emit("note", text=(
            f"\n  [finish] {status} · steps={steps_used} elapsed={result.elapsed_ms}ms"
            + (f" · 归因 {attribution}" if attribution else "")
            + (f"\n          原因：{reason}" if reason else "")
            + (f"\n          breakdown: plan={self.timings['plan_ms']}ms decide={self.timings['decide_ms']}ms "
               f"spec_wait={self.timings['spec_wait_ms']}ms obs={self.timings['obs_ms']}ms "
               f"action={self.timings['action_ms']}ms verify={self.timings['verify_ms']}ms "
               f"spec={json.dumps(self.engine.stats if self.engine else {}, ensure_ascii=False)}")
            + f"\n          trace：{result.trace_dir}"
        ))
        return result

    def _observe(self, phase: str, step_no: int, trace_prefix: str, *, fast: bool = False, app_hint: Optional[str] = None) -> Optional[Observation]:
        t0 = time.perf_counter()
        try:
            obs = self.observer.observe_after(phase, fast=fast, app_hint=app_hint) if phase == "after" else self.observer.observe(phase)
        except ObservationError as e:
            self.timings["obs_ms"] += int((time.perf_counter() - t0) * 1000)
            self._emit("note", text=f"  [obs] 失败：{e}")
            return None
        self.timings["obs_ms"] += int((time.perf_counter() - t0) * 1000)
        self._emit("obs", obs=obs, step=step_no, phase=phase)
        if self.trace is not None:
            self.trace.save_obs(f"{trace_prefix}_obs.json", obs, image_name=f"{trace_prefix}.png")
            if obs.screenshot is not None:
                self.trace.save_image(f"{trace_prefix}.png", obs.screenshot)
        return obs

    def _judge_rule_done(self, plan: Plan, obs: Optional[Observation], step_no: int) -> bool:
        if obs is None or not plan.done_rule:
            return False
        try:
            return bool(self.rule_engine.rule_done(plan, obs))
        except Exception:
            return False

    def _replan(self, plan: Plan, task: str, obs: Optional[Observation], history: list[dict], reason: str) -> Optional[Plan]:
        try:
            new_plan = self.planner.replan(plan, task, summarize_obs(obs), history[-self.history_for_llm:], failure_reason=reason)
        except Exception:
            new_plan = None
        if new_plan is None:
            return None
        # keep the original objective completion rule
        if plan.done_rule:
            new_plan.done_rule = plan.done_rule
        # Avoid burning the whole step budget on an identical replan loop when the model gives no new approach.
        def _sig(p: Plan) -> str:
            return json.dumps({"steps": [s.to_dict() for s in (p.steps or [])], "done_rule": p.done_rule or {}},
                              ensure_ascii=False, sort_keys=True)
        if _sig(new_plan) == _sig(plan):
            self._note("  [spec] 重规划结果与当前计划相同，判定无法继续推进")
            return None
        new_plan.version = int(getattr(plan, "version", 0) or 0) + 1
        new_plan.cursor = 0
        self.trace.save_json(f"plan_v{new_plan.version}.json", new_plan.to_dict())
        self._emit("plan", plan=new_plan, ms=None)
        return new_plan

    def _sync_decide(self, obs: Observation, candidates: list[Candidate], marks, step: PlanStep, state: dict,
                     plan: Plan, step_no: int, trace_prefix: str, *, task: str = "",
                     history: Optional[list[dict]] = None) -> Decision:
        marks = marks if marks is not None else obs.screenshot
        url = data_url_from_pil(marks, max_side=self.image_max_side)
        # every single sync fallback request still carries task + plan steps + recent real history + screenshot
        ctx = {
            "task": task,
            "goal": getattr(plan, "goal", ""),
            "steps": [f"{s.id}. [{s.action_hint}{', need_text' if s.need_text else ''}] {s.instruction}" for s in (plan.steps or [])],
            "history": list(history or [])[-4:],
        }
        t0 = time.perf_counter()
        try:
            d = self.client.decide(url, candidates, step.instruction, state, plan.done_question(),
                                   rng=random.Random(step_no), context=ctx)
        except TypeError:
            d = self.client.decide(url, candidates, step.instruction, state, plan.done_question(), rng=random.Random(step_no))
        self.timings["decide_ms"] += int((time.perf_counter() - t0) * 1000)
        if self.trace is not None:
            self.trace.save_json(f"{trace_prefix}_decision.json", d.to_dict())
        return d

    def _choose_candidate(
        self, *, task: str, plan: Plan, step: PlanStep, step_no: int, cursor: int, obs: Observation,
        candidates: list[Candidate], marks, marks_url: str, history: list[dict], trace_prefix: str,
        force_restart: bool,
    ) -> tuple[Optional[Candidate], Optional[Decision], str, bool]:
        """Return (candidate, decision, source, need_restart_for_next).

        Policy (per user requirement): if the look-ahead prediction fails to reconcile with the real
        candidates (or times out / errors), do NOT launch another speculative window. Cancel the whole
        window immediately and solve THIS problematic step with ONE synchronous grounded DeepSeek
        request; only after this step verifies successfully do we start a fresh look-ahead window for
        the next step(s).
        """
        state = {"app": obs.app_bundle or obs.app_name, "window": obs.window.title if obs.window else "", "step": step_no}
        need_restart_next = False
        if self.spec_enabled and self.engine is not None:
            self.engine.ensure(
                task=task, plan=plan, history=history[-self.history_for_llm:], obs_summary=summarize_obs(obs),
                cursor=cursor, candidates=candidates, image_data_url=marks_url, force_restart=force_restart,
            )
            t_wait = time.perf_counter()
            pred = self.engine.wait(cursor, timeout=float(self.cfg.get("speculation.wait_s", 20.0) or 20.0))
            self.timings["spec_wait_ms"] += int((time.perf_counter() - t_wait) * 1000)
            if pred is not None:
                self.trace.save_json(f"{trace_prefix}_spec.json", pred.to_dict())
                c, how = reconcile_prediction(pred, candidates, threshold=self.match_threshold)
                if c is not None:
                    self.engine.record_hit(cursor, how)
                    d = Decision(choice=c.id, p_none=0.0, confidence=max(0.5, pred.confidence), done=0.0,
                                 latency_ms=0, raw_excerpt=f"(speculation hit {how}: {pred.reason})", raw=pred.raw)
                    return c, d, "speculative", False
                self.engine.record_miss(cursor, f"{how}; {pred.error or pred.target_text[:30]}")
                miss_how = how
            else:
                self.engine.record_miss(cursor, "timeout_or_missing")
                miss_how = "timeout_or_missing"
            # prediction failed -> cancel the whole look-ahead window, solve this step with ONE synchronous call
            self.engine.cancel_from(cursor)
            need_restart_next = True
            self._note(f"  [spec] step#{cursor + 1} 预测失败（{miss_how}）→ 取消超前窗口，改用单次同步 DeepSeek 请求解决当前步骤；解决后再恢复下一步预测")
            if self.trace is not None:
                self.trace.event("spec_sync_fallback", step_index=cursor, reason=str(miss_how)[:120])
        d = self._sync_decide(obs, candidates, marks, step, state, plan, step_no, trace_prefix, task=task, history=history)
        valid = {c.id: c for c in candidates}
        if d.error or d.choice not in valid:
            return None, d, "deepseek", need_restart_next
        return valid[d.choice], d, "deepseek", need_restart_next

    def _sync_choose(self, *, obs: Observation, candidates: list[Candidate], marks, step: PlanStep, step_no: int,
                     plan: Plan, trace_prefix: str, cursor: int, task: str = "",
                     history: Optional[list[dict]] = None) -> tuple[Optional[Candidate], Optional[Decision]]:
        """Solve the current (problematic / retrying) step with a single synchronous DeepSeek request."""
        if self.engine is not None:
            self.engine.cancel_from(cursor)
        self._note(f"  [spec] step#{cursor + 1} 使用单 API 同步请求解决当前步骤（暂停下一步超前预测）")
        state = {"app": obs.app_bundle or obs.app_name, "window": obs.window.title if obs.window else "", "step": step_no}
        d = self._sync_decide(obs, candidates, marks, step, state, plan, step_no, trace_prefix, task=task, history=history)
        valid = {c.id: c for c in candidates}
        if d.error or d.choice not in valid:
            return None, d
        return valid[d.choice], d

    # ------------------------------------------------------------------ run
    def run(self, task: str) -> TaskResult:
        self.trace = TraceWriter(self.runs_dir, task, self.cfg)
        result = TaskResult(task=task, trace_dir=str(self.trace.dir))
        self.engine = SpeculativeEngine(self.cfg, chat_fn=self.client.complete_json, on_event=self._on_spec_event) \
            if self.spec_enabled and hasattr(self.client, "complete_json") else None
        try:
            obs = self._observe("initial", 0, "initial")
            if obs is None or getattr(obs, "screenshot", None) is None:
                return self._finish(result, "FAILED", detail="观测失败", reason="初始观测失败", attribution="OBS_ERROR")
            obs0 = obs  # direct open_app step 1 can reuse this as its "before" observation (saves one full obs)
            t_plan = time.perf_counter()
            plan = self.planner.plan(task, summarize_obs(obs))
            self.timings["plan_ms"] = int((time.perf_counter() - t_plan) * 1000)
            self.trace.save_json("plan_v0.json", plan.to_dict())
            self._emit("plan", plan=plan, ms=self.timings["plan_ms"])

            steps_used = 0
            cursor = 0
            retry = 0
            history: list[dict] = []
            next_obs: Optional[Observation] = None   # verified post-action observation reused as next before-obs
            force_restart = True
            # True = current step is in "problem recovery" mode: no look-ahead window, one synchronous DeepSeek
            # call per attempt until this step verifies; cleared after success so next-step prediction resumes.
            force_sync_step = False
            while steps_used <= self.max_steps:
                if self._stop():
                    return self._finish(result, "ABORTED", detail="用户停止", reason="stopped by user", attribution="ABORTED", steps_used=steps_used)
                if plan.is_finished():
                    # completion-check phase: objective rule first, otherwise DeepSeek noul done
                    obs = next_obs or self._observe("before", steps_used + 1, f"step_{steps_used + 1:03d}_check")
                    if obs is None:
                        return self._finish(result, "FAILED", detail="观测失败", reason="完成检查观测失败", attribution="OBS_ERROR", steps_used=steps_used)
                    if plan.done_rule and self._judge_rule_done(plan, obs, steps_used + 1):
                        return self._finish(result, "SUCCESS", detail="任务完成（done_rule 满足）", reason="rule_done satisfied",
                                            steps_used=steps_used, done_source="rule")
                    img = obs.screenshot
                    url = data_url_from_pil(img, max_side=self.image_max_side) if img is not None else ""
                    score, lat, err = self.client.noul(url, plan.done_question(), {"app": obs.app_bundle or obs.app_name, "window": obs.window.title if obs.window else ""}) \
                        if hasattr(self.client, "noul") else (None, 0, "no noul")
                    if score is not None and not err and score > self.done_threshold:
                        return self._finish(result, "SUCCESS", detail="任务完成（DeepSeek noul done）",
                                            reason=f"noul done={score:.2f} > {self.done_threshold:.2f} ({lat}ms)",
                                            steps_used=steps_used, done_source="noul")
                    return self._finish(result, "FAILED", detail="完成条件未满足", reason="计划已执行完但完成检查未通过",
                                        attribution="VERIFY_WRONG", steps_used=steps_used)

                step = plan.current()
                if step is None:
                    return self._finish(result, "FAILED", detail="计划为空", reason="当前计划没有子目标", attribution="PLAN_WRONG", steps_used=steps_used)
                cursor = int(plan.cursor)
                steps_used += 1
                prefix = f"step_{steps_used:03d}_try{retry}"

                # ---- direct scroll/swipe step: no decision model needed; duration/speed from step or config `scroll.*`
                if str(step.action_hint or "").lower() == "scroll":
                    obs_before = next_obs or (obs0 if steps_used == 1 else None) or self._observe("before", steps_used, prefix + "_before")
                    next_obs = None
                    dy = step.scroll_dy if step.scroll_dy is not None else -10.0
                    dx = step.scroll_dx if step.scroll_dx is not None else 0.0
                    action = self.executor.scroll(dy, obs_before, dx=dx, duration_s=step.scroll_duration_s,
                                                  speed=step.scroll_speed, unit=step.scroll_unit)
                    self.timings["action_ms"] += int(action.latency_ms or 0)
                    self._emit("action", step=steps_used, retry=retry, action=action, actions=[action])
                    self.trace.save_json(prefix + "_action.json", action.to_dict())
                    after = self._observe("after", steps_used, prefix + "_after") if action.result == "ok" else None
                    verification = self.verifier.verify(step=step, plan=plan, before=obs_before, after=after, action=action,
                                                        candidate=None, typed_text="", sent=False)
                    self._emit("verify", step=steps_used, retry=retry, verification=verification)
                    self.trace.save_json(prefix + "_verification.json", verification.to_dict())
                    if not verification.passed:
                        retry += 1
                        force_restart = True
                        self._rollback_speculation(cursor + 1, f"滚动校验失败: {verification.reason[:80]}")
                        if retry > self.max_retry:
                            new_plan = self._replan(plan, task, after or obs_before, history,
                                                    f"步骤「{step.instruction}」滚动校验失败：{verification.reason}")
                            if new_plan is None:
                                return self._finish(result, "FAILED", detail="滚动校验未通过", reason=verification.reason,
                                                    attribution="EXEC_FAIL", steps_used=steps_used)
                            plan, retry, next_obs, force_restart = new_plan, 0, None, True
                        else:
                            next_obs = None
                        continue
                    history.append(_hist(step, action="scroll", choice=str(action.text or ""), passed=True,
                                         rule=verification.rule.status, reason=verification.reason, source="plan_scroll"))
                    retry = 0
                    if cursor >= len(plan.steps) - 1 and plan.done_rule and after is not None and self._judge_rule_done(plan, after, steps_used):
                        return self._finish(result, "SUCCESS", detail="任务完成（动作后规则校验满足 done_rule）",
                                            reason="rule_done satisfied after action", steps_used=steps_used, done_source="rule")
                    plan.advance()
                    next_obs = after
                    # scrolling changes the visible viewport: old future predictions are stale -> fresh window from real obs
                    if self.engine is not None:
                        self.engine.cancel_from(int(plan.cursor))
                        ncursor = int(plan.cursor)
                        if ncursor < len(plan.steps):
                            ns = plan.steps[ncursor]
                            ncan = self.builder.build(after, ns.instruction) if after is not None and after.screenshot is not None else []
                            nm = render_marks(after.screenshot, ncan) if after is not None and after.screenshot is not None else None
                            nurl = data_url_from_pil(nm, max_side=self.image_max_side) if nm is not None else ""
                            self.engine.ensure(task=task, plan=plan, history=history[-self.history_for_llm:], obs_summary=summarize_obs(after),
                                               cursor=ncursor, candidates=ncan, image_data_url=nurl, force_restart=True)
                            force_restart = False
                    continue

                # ---- direct open_app: no decision model needed; look-ahead window is still kept warm
                if step.action_hint == "open_app" and step.app_target:
                    obs_before = next_obs or (obs0 if steps_used == 1 else None) or self._observe("before", steps_used, prefix + "_before")
                    next_obs = None
                    action = self.executor.open_app(step.app_target, step, plan, obs_before)
                    self.timings["action_ms"] += int(action.latency_ms or 0)
                    self._emit("action", step=steps_used, retry=retry, action=action, actions=[action])
                    self.trace.save_json(prefix + "_action.json", action.to_dict())
                    matched = False
                    if action.result == "ok":
                        matched = mac_apps.wait_until_frontmost(self.cfg, action.text or step.app_target or "", timeout_s=self.open_app_wait_s)
                    after = self._observe("after", steps_used, prefix + "_after", fast=bool(self.fast_strong_pass and matched),
                                          app_hint=step.app_target if action.type == "open_app" else None)
                    verification = self.verifier.verify(step=step, plan=plan, before=obs_before, after=after, action=action,
                                                        candidate=None, typed_text="", sent=False)
                    self._emit("verify", step=steps_used, retry=retry, verification=verification)
                    self.trace.save_json(prefix + "_verification.json", verification.to_dict())
                    if not verification.passed:
                        retry += 1
                        force_restart = True
                        self._rollback_speculation(cursor + 1, f"open_app 校验失败: {verification.reason[:80]}")
                        if retry > self.max_retry:
                            new_plan = self._replan(plan, task, after, history, f"打开应用 {step.app_target} 校验失败：{verification.reason}")
                            if new_plan is None:
                                return self._finish(result, "FAILED", detail="打开应用失败", reason=verification.reason,
                                                    attribution="EXEC_FAIL", steps_used=steps_used)
                            plan, retry, next_obs, force_restart, force_sync_step = new_plan, 0, None, True, True
                        else:
                            next_obs = None
                        continue
                    history.append(_hist(step, action="open_app", choice=step.app_target or "", passed=True,
                                         rule=verification.rule.status, reason=verification.reason, source="plan_direct"))
                    retry = 0
                    if cursor >= len(plan.steps) - 1 and plan.done_rule and after is not None and self._judge_rule_done(plan, after, steps_used):
                        return self._finish(result, "SUCCESS", detail="任务完成（动作后规则校验满足 done_rule）",
                                            reason="rule_done satisfied after action", steps_used=steps_used, done_source="rule")
                    plan.advance()
                    next_obs = after
                    # direct step resolved: resume fresh look-ahead predictions for the next step
                    if force_sync_step:
                        force_restart = True
                        force_sync_step = False
                    if self.engine is not None:
                        ncursor = int(plan.cursor)
                        if ncursor < len(plan.steps):
                            ns = plan.steps[ncursor]
                            ncan = self.builder.build(after, ns.instruction) if after is not None and after.screenshot is not None else []
                            nm = render_marks(after.screenshot, ncan) if after is not None and after.screenshot is not None else None
                            nurl = data_url_from_pil(nm, max_side=self.image_max_side) if nm is not None else ""
                            self.engine.ensure(task=task, plan=plan, history=history[-self.history_for_llm:], obs_summary=summarize_obs(after),
                                               cursor=ncursor, candidates=ncan, image_data_url=nurl, force_restart=force_restart)
                            force_restart = False
                    continue

                # ---- non-direct step needs a real observation + candidates
                obs = next_obs or self._observe("before", steps_used, prefix + "_before")
                next_obs = None
                if obs is None or getattr(obs, "screenshot", None) is None:
                    return self._finish(result, "FAILED", detail="观测失败", reason="无法获取当前屏幕", attribution="OBS_ERROR", steps_used=steps_used - 1)
                candidates = self.builder.build(obs, step.instruction)
                marks = render_marks(obs.screenshot, candidates)
                self.trace.save_image(prefix + "_marks.png", marks)
                self.trace.save_json(prefix + "_candidates.json", [c.to_dict() for c in candidates])
                self._emit("preview", image=marks, step=steps_used, caption=f"step {steps_used} · 候选 {len(candidates)} 个 · {step.instruction[:36]}")
                marks_url = data_url_from_pil(marks, max_side=self.image_max_side)

                if force_sync_step and self.engine is not None:
                    # previous prediction failed / verification failed: solve THIS step with one synchronous call,
                    # no speculative window launched until this step is verified successfully.
                    cand, dec = self._sync_choose(
                        obs=obs, candidates=candidates, marks=marks, step=step, step_no=steps_used,
                        plan=plan, trace_prefix=prefix, cursor=cursor, task=task, history=history,
                    )
                    source, need_restart_next = "deepseek_sync", True
                else:
                    cand, dec, source, need_restart_next = self._choose_candidate(
                        task=task, plan=plan, step=step, step_no=steps_used, cursor=cursor, obs=obs, candidates=candidates,
                        marks=marks, marks_url=marks_url, history=history, trace_prefix=prefix, force_restart=force_restart,
                    )
                used_sync = source.startswith("deepseek")
                force_restart = bool(need_restart_next or used_sync)
                if used_sync:
                    force_sync_step = True  # stays in sync mode until this step passes verification
                if cand is None:
                    # DeepSeek could not pick a valid candidate: replan from the real screen
                    why = dec.error if dec is not None and dec.error else f"DeepSeek 决策无效：{getattr(dec, 'choice', '?')}"
                    if self.engine is not None:
                        self.engine.cancel_from(cursor)
                    new_plan = self._replan(plan, task, obs, history, why)
                    if new_plan is None:
                        return self._finish(result, "FAILED", detail="决策失败", reason=why, attribution="DECISION_WRONG", steps_used=steps_used)
                    plan, retry, next_obs, force_restart, force_sync_step = new_plan, 0, None, True, True
                    continue
                route = type("R", (), {"kind": "choice", "source": source, "choice": cand.id, "decision": dec,
                                       "reason": f"超前推理命中（{source}）" if source.startswith("speculative") else "全 DeepSeek 同步决策",
                                       "candidate": cand})()
                self._emit("route", step=steps_used, route=route, candidates=candidates)
                self.trace.save_json(prefix + "_route.json", {**route.__dict__, "spec_stats": self.engine.stats if self.engine else {}})

                # ---- execute the chosen candidate (+ optional text / send)
                action = self.executor.click_candidate(cand, obs, step, plan)
                self.timings["action_ms"] += int(action.latency_ms or 0)
                before_for_verify = obs
                typed_text = ""
                sent = False
                final_action = action
                if action.result == "ok" and step.need_text and action.type in ("click", "press_key"):
                    try:
                        text = self.planner.write_text(step.text_intent or step.instruction, task, context_summary=step.instruction)
                    except Exception:
                        text = ""
                    if text:
                        typed_text = text
                        self._emit("text", text=text)
                        t_action = self.executor.type_text(text, step, plan, before_for_verify)
                        self.timings["action_ms"] += int(t_action.latency_ms or 0)
                        final_action = t_action
                        if t_action.result == "ok" and step.action_hint in ("type_and_enter", "type_and_send", "send"):
                            time.sleep(max(0.0, float(self.cfg.get("verify.text_send_pause_s", 0.2) or 0.2)))
                            s_action = self.executor.press_key("return", step, plan, before_for_verify)
                            self.timings["action_ms"] += int(s_action.latency_ms or 0)
                            final_action = s_action
                            sent = s_action.result == "ok"
                shown_actions = [action] + ([final_action] if final_action is not action else [])
                self._emit("action", step=steps_used, retry=retry, action=final_action, actions=shown_actions)
                self.trace.save_json(prefix + "_action.json", action.to_dict())
                if final_action is not action:
                    self.trace.save_json(prefix + "_action_final.json", final_action.to_dict())
                if action.result == "blocked":
                    why = f"{action.safety_rule}: {action.error}" if action.safety_rule else (action.error or "blocked")
                    history.append(_hist(step, action=action.type, choice=cand.id, passed=False, rule="blocked", reason=why, source=source))
                    return self._finish(result, "FAILED", detail="动作被安全策略拦截", reason=why, attribution="SAFETY_BLOCKED", steps_used=steps_used)

                fast_after = bool(self.fast_strong_pass and final_action.type == "type_text")
                after = self._observe("after", steps_used, prefix + "_after", fast=fast_after) if action.result == "ok" else None
                t_ver = time.perf_counter()
                verification = self.verifier.verify(
                    step=step, plan=plan, before=before_for_verify, after=after, action=final_action,
                    candidate=cand, typed_text=typed_text, sent=sent,
                )
                # Speculative / predicted clicks: if noul was asked and strongly disagrees (e.g. rule says
                # state_changed PASS while the model sees the same wrong screen), do not trust rule_first alone.
                if (
                    verification.passed and self.require_spec_noul_agree and str(source).startswith("speculative")
                    and cand.source != "key" and not sent and not typed_text
                    and verification.noul_score is not None
                    and float(verification.noul_score) < self.verify_threshold
                ):
                    verification = copy.copy(verification)
                    verification.passed = False
                    verification.noul_dissent = True
                    verification.reason = (
                        f"{verification.reason}；超前推理点击 noul={float(verification.noul_score):.2f} "
                        f"< θ_verify={self.verify_threshold:.2f}，判失败"
                    )
                self.timings["verify_ms"] += int((time.perf_counter() - t_ver) * 1000)
                self._emit("verify", step=steps_used, retry=retry, verification=verification)
                self.trace.save_json(prefix + "_verification.json", verification.to_dict())

                if verification.passed:
                    history.append(_hist(step, action=final_action.type, choice=cand.id, passed=True, rule=verification.rule.status,
                                         reason=verification.reason, source=source))
                    retry = 0
                    if cursor >= len(plan.steps) - 1 and plan.done_rule and after is not None and self._judge_rule_done(plan, after, steps_used):
                        return self._finish(result, "SUCCESS", detail="任务完成（动作后规则校验满足 done_rule）",
                                            reason="rule_done satisfied after action", steps_used=steps_used, done_source="rule")
                    plan.advance()
                    next_obs = after
                    # Step solved (speculative hit or sync recovery): resume look-ahead predictions for next step.
                    force_sync_step = False
                    if self.engine is not None:
                        ncursor = int(plan.cursor)
                        if ncursor < len(plan.steps):
                            ns = plan.steps[ncursor]
                            ncan = self.builder.build(after, ns.instruction) if after is not None and after.screenshot is not None else []
                            nm = render_marks(after.screenshot, ncan) if after is not None and after.screenshot is not None else None
                            nurl = data_url_from_pil(nm, max_side=self.image_max_side) if nm is not None else ""
                            if used_sync:
                                force_restart = True  # cancelled during sync recovery -> start fresh window from real obs
                            self.engine.ensure(task=task, plan=plan, history=history[-self.history_for_llm:], obs_summary=summarize_obs(after),
                                               cursor=ncursor, candidates=ncan, image_data_url=nurl, force_restart=force_restart)
                            force_restart = False  # fresh window was already started from the real post-action observation
                    continue

                # verification failed -> retry same step or replan; invalidate speculative future steps right now
                retry += 1
                force_restart = True
                force_sync_step = True  # next attempt uses a single synchronous DeepSeek request, not predictions
                self._rollback_speculation(cursor + 1, f"步骤校验失败: {(verification.reason or '')[:80]}")
                if retry > self.max_retry:
                    new_plan = self._replan(plan, task, after or obs, history, f"步骤「{step.instruction}」校验失败：{verification.reason}")
                    if new_plan is None:
                        attribution = "VERIFY_WRONG" if verification.rule.status == "FAIL" else "EXEC_FAIL"
                        return self._finish(result, "FAILED", detail="子目标校验未通过", reason=verification.reason,
                                            attribution=attribution, steps_used=steps_used)
                    plan, retry, next_obs, force_restart, force_sync_step = new_plan, 0, None, True, True
                else:
                    next_obs = None
            return self._finish(result, "FAILED", detail="超过最大步数", reason=f"steps_used > max_steps={self.max_steps}",
                                attribution="TIMEOUT", steps_used=steps_used)
        finally:
            if self.engine is not None:
                if self.trace is not None:
                    self.trace.save_json("spec_events.json", self.engine.events())
                self.engine.shutdown()
