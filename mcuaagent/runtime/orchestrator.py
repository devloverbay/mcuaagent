"""Orchestrator: the macOS main loop (docs/03-流程图.md F1)."""
from __future__ import annotations

import copy
import random
import time
from typing import Callable, Optional

from ..candidates.builder import CandidateBuilder
from ..candidates.marks import render_marks
from ..decision.prefetch import PlanPrefetcher, format_prefetch_event
from ..mac import apps as mac_apps
from ..mac.capture import data_url_from_pil
from ..models import (
    ActionResult, Candidate, Decision, Observation, ObservationError, Plan, PlanStep, RouteResult, TaskResult, VerificationResult,
)
from ..obs.summary import summarize_obs
from ..safety.guard import SafetyGuard
from ..shortcuts import extract_combo_from_text, shortcut_symbols
from ..verify.attributor import FailureAttributor
from ..verify.verifier import Verifier
from .context import TaskContext
from .failure_explain import explain_failure, format_clarification
from .timing import TimingBook
from .trace import TraceWriter


class Orchestrator:
    def __init__(
        self,
        cfg,
        *,
        observer,
        router,
        planner,
        executor,
        verifier: Verifier,
        rule_engine,
        safety: SafetyGuard,
        builder: Optional[CandidateBuilder] = None,
        on_event: Optional[Callable[[str, dict], None]] = None,
        runs_dir: Optional[str] = None,
        should_stop: Optional[Callable[[], bool]] = None,
        prefetcher=None,
    ):
        self.cfg = cfg
        self.observer = observer
        self.router = router
        self.planner = planner
        # Async speculative LLM prefetch (pick / failure replan / write_text) overlapped with VLX + screen work.
        self.prefetcher = prefetcher if prefetcher is not None else PlanPrefetcher(cfg, planner)
        self._prefetch_closed = False
        self.executor = executor
        self.verifier = verifier
        self.rule_engine = rule_engine
        self.safety = safety
        self.builder = builder or CandidateBuilder(cfg)
        self.on_event = on_event
        self.should_stop = should_stop  # optional cancellation hook (menu bar GUI "停止 / 急停")
        self.attributor = FailureAttributor()
        get = cfg.get if hasattr(cfg, "get") else (lambda k, d=None: d)
        self.max_steps = int(get("runtime.max_steps", 15))
        self.max_retry = int(get("runtime.max_retry", 2))
        self.max_fallback = int(get("runtime.max_fallback", 3))
        self.history_for_llm = int(get("runtime.history_for_llm", 4))
        self.open_app_wait_s = float(get("verify.open_app_wait_s", 5.0))
        self.text_send_pause_s = float(get("verify.text_send_pause_s", 0.2))
        self.image_max_side = int(get("decision.image_max_side", 0))
        self.runs_dir = runs_dir or str(get("logging.runs_dir", "runs"))
        self.trace: Optional[TraceWriter] = None
        # P0 performance switches (all default on; can be rolled back via config)
        self.merged_enabled = bool(get("decision.merged_post_action", True)) and str(get("decision.api", "decide") or "decide").lower() in ("decide", "legacy")
        self.fast_strong_pass = bool(get("verify.fast_strong_pass", True))
        # Blindly re-pressing the same shortcut (⌘W/⌘Q/↩ ...) after a failed verification can close extra windows /
        # send duplicate messages; default: do not retry key_* shortcuts, go straight to failure replanning.
        self.retry_key_shortcuts = bool(get("runtime.retry_key_shortcuts", False))
        self.plan_shortcut_steps = bool(get("runtime.plan_shortcut_steps", True))
        self.plan_direct_typing = bool(get("runtime.plan_direct_typing", True))
        self.preserve_done_rule = bool(get("llm.preserve_done_rule_on_replan", True))
        self._initial_done_rule: dict = {}
        self.timings = TimingBook()
        self._attach_timings()

    # ------------------------------------------------------------------ utils
    def _attach_timings(self) -> None:
        """Share the per-run TimingBook with router / verifier / noul verifier / observer (duck-typed attribute)."""
        for obj in (self.router, self.verifier, getattr(self.verifier, "noul_verifier", None), getattr(self, "observer", None)):
            if obj is None:
                continue
            try:
                obj.timings = self.timings
            except Exception:
                pass

    def _stop_requested(self) -> bool:
        if self.should_stop is None:
            return False
        try:
            return bool(self.should_stop())
        except Exception:
            return False

    def _abort(self, result: TaskResult, ctx: TaskContext) -> TaskResult:
        """User-requested stop (checked between steps / before any action): no further actions are executed."""
        return self._finish(result, "ABORTED", detail="用户停止", reason="stopped by user", attribution="ABORTED",
                            steps_used=max(0, ctx.step_no - 1), fallback_used=ctx.fallback_used)

    def _emit(self, kind: str, **data) -> None:
        if self.on_event is not None:
            try:
                self.on_event(kind, data)
            except Exception:
                pass

    def _flush_prefetch(self, prefetch) -> None:
        """Emit/log prefetch events collected so far (also written to the trace + timing book)."""
        if prefetch is None:
            return
        try:
            events = prefetch.pop_events()
        except Exception:
            events = []
        tb = getattr(self, "timings", None)
        for ev in events:
            if self.trace is not None:
                try:
                    self.trace.event("prefetch", **ev)
                except Exception:
                    pass
            if tb is not None and ev.get("kind") != "start":
                hit = bool(ev.get("hit"))
                waited = int(ev.get("waited_ms", 0) or 0)
                tb.add("prefetch", waited, calls=0, hit=1 if hit else 0, miss=0 if hit else 1, waited_ms=waited)
            txt = format_prefetch_event(ev)
            if txt:
                self._emit("note", text=txt)

    @staticmethod
    def _is_prefocused_type_step(step: Optional[PlanStep]) -> bool:
        """A type_and_send/send step whose instruction says the input is already focused (e.g. after Cmd+L):
        skip the click and type directly."""
        if step is None or not getattr(step, "need_text", False):
            return False
        if str(getattr(step, "action_hint", "") or "").lower() not in ("type_and_enter", "type_and_send", "send"):
            return False
        instr = str(getattr(step, "instruction", "") or "")
        return any(k in instr for k in ("已聚焦", "已经聚焦", "已获得焦点", "直接输入", "无需点击", "聚焦后", "已选中"))

    @staticmethod
    def _rule_done_tail_ok(plan: Optional[Plan]) -> bool:
        """Only accept rule_done as completion at the last subgoal (or when the plan is finished): an initial
        done_rule that is already satisfied by the current window (e.g. window_title_contains "DeepSeek") must not
        end a non-empty plan with 0 actions."""
        if plan is None:
            return False
        steps = list(getattr(plan, "steps", None) or [])
        if not steps:
            return True
        cursor = int(getattr(plan, "cursor", 0) or 0)
        return bool(plan.is_finished() or cursor >= len(steps) - 1)

    def _rule_done_after_action(self, ctx: TaskContext, after: Optional[Observation]) -> bool:
        if after is None:
            return False
        raw = self._rule_done(ctx.plan, after, allow_lazy_ocr=self._rule_done_ocr_allowed(ctx.plan))
        eff = bool(raw and self._rule_done_tail_ok(ctx.plan))
        if raw and not eff:
            try:
                self.trace.event("rule_done_ignored_early", step=ctx.step_no, cursor=int(getattr(ctx.plan, "cursor", 0) or 0),
                                 steps=len(ctx.plan.steps))
            except Exception:
                pass
            self._emit("note", text=f"  [done] 完成条件已满足，但仍有未执行子目标（{int(getattr(ctx.plan, 'cursor', 0) or 0) + 1}/"
                                    f"{len(ctx.plan.steps)}），先继续完成剩余子目标")
        return eff

    def _guard_replan_done_rule(self, newplan: Optional[Plan], emit) -> Optional[Plan]:
        """Preserve the initial plan's done_rule across replans (models sometimes weaken it, causing false SUCCESS)."""
        if newplan is None or not self.preserve_done_rule:
            return newplan
        orig = getattr(self, "_initial_done_rule", None)
        if not orig:
            return newplan
        try:
            same = (newplan.done_rule or {}) == orig
        except Exception:
            same = False
        if not same:
            newplan.done_rule = copy.deepcopy(orig)
            try:
                self.trace.event("done_rule_guard", plan_version=int(getattr(newplan, "version", 0) or 0), done_rule=orig)
            except Exception:
                pass
            import json as _json
            emit("note", text=f"  [plan] 重规划试图修改完成条件 done_rule，已保留初始完成条件：{_json.dumps(orig, ensure_ascii=False)[:160]}")
        return newplan

    @staticmethod
    def _discard_prefetch(pf) -> None:
        if pf is None:
            return
        try:
            pf.discard()
        except Exception:
            pass

    @staticmethod
    def _rule_done_ocr_allowed(plan: Optional[Plan]) -> bool:
        """Lazy OCR inside rule_done is expensive (~0.6-1.9 s per screenshot); only allow it near the end of the
        plan (last 2 subgoals / completion check), where early completion is actually likely. AX/OCR nodes already
        collected in the observation are always used."""
        try:
            steps = list(getattr(plan, "steps", None) or [])
            cursor = int(getattr(plan, "cursor", 0) or 0)
            return cursor >= max(0, len(steps) - 2)
        except Exception:
            return True

    def _rule_done(self, plan: Plan, obs: Optional[Observation], allow_lazy_ocr: bool = True) -> bool:
        """rule_done evaluation timed under the `checkpoint` bucket."""
        t0 = time.perf_counter()
        ok = False
        if obs is not None:
            try:
                ok = bool(self.rule_engine.rule_done(plan, obs, allow_lazy_ocr=allow_lazy_ocr))
            except TypeError:
                ok = bool(self.rule_engine.rule_done(plan, obs))
        try:
            self.timings.add("checkpoint", int((time.perf_counter() - t0) * 1000))
        except Exception:
            pass
        return ok

    def _trace_obs(self, prefix: str, obs: Observation, image_name: Optional[str] = None) -> None:
        if self.trace is None or obs is None:
            return
        if image_name and obs.screenshot is not None:
            self.trace.save_image(image_name, obs.screenshot)
        self.trace.save_obs(prefix + "_obs.json", obs, image_name=image_name)

    def _finish(self, result: TaskResult, status: str, *, detail: str = "", reason: str = "", attribution: str = "",
                steps_used: int = 0, fallback_used: int = 0, done_source: str = "") -> TaskResult:
        result.status = status
        result.detail = detail
        result.reason = reason
        result.attribution = attribution
        result.steps_used = steps_used
        result.fallback_used = fallback_used
        result.done_source = done_source
        result.finished_at = time.time()
        result.elapsed_ms = int((result.finished_at - result.started_at) * 1000)
        if status in ("FAILED", "PAUSED", "ABORTED", "ERROR"):
            try:
                result.failure_explanation = explain_failure(
                    status=status, detail=detail, reason=reason, attribution=attribution,
                    steps_used=steps_used, context=getattr(self, "_last_failure_context", None),
                )
            except Exception:
                result.failure_explanation = ""
        if not self._prefetch_closed and self.prefetcher is not None:
            self._prefetch_closed = True
            try:
                self.prefetcher.close()
            except Exception:
                pass
        timings_dict = None
        if getattr(self, "timings", None) is not None:
            try:
                timings_dict = self.timings.to_dict(elapsed_ms=result.elapsed_ms, status=status,
                                                    steps_used=steps_used, fallback_used=fallback_used)
                if self.trace is not None:
                    self.trace.save_json("timings.json", timings_dict)
            except Exception:
                timings_dict = None
        if self.trace is not None:
            self.trace.finish(result)
        self._emit("finish", status=status, reason=reason, attribution=attribution, steps=steps_used,
                   fallback_used=fallback_used, elapsed_ms=result.elapsed_ms, trace_dir=result.trace_dir,
                   timings=timings_dict, explanation=result.failure_explanation)
        if status in ("FAILED", "PAUSED") and bool(self.cfg.get("reflection.enabled", False)):
            try:
                from .reflection import reflect_failure_async
                reflect_failure_async(self.cfg, result.trace_dir,
                                      on_event=lambda text: self._emit("note", text=text))
            except Exception:
                pass
        return result

    @staticmethod
    def _relocate_candidate(old: Optional[Candidate], fresh: list[Candidate]) -> Candidate:
        """After a failed attempt, find the same element again in a freshly built candidate list."""
        if old is None or not fresh:
            return old
        from ..candidates import coords

        for c in fresh:
            if c.fingerprint == old.fingerprint:
                return c
        pool = [c for c in fresh if c.text == old.text and c.source == old.source] or [c for c in fresh if c.text == old.text]
        if len(pool) == 1:
            return pool[0]
        if pool:
            best = min(pool, key=lambda c: coords.center_distance_norm(c.point_norm, old.point_norm))
            if coords.center_distance_norm(best.point_norm, old.point_norm) <= 150.0:
                return best
        return old

    @staticmethod
    def _hist(step: PlanStep, *, action: str, choice: str = "", passed: bool = False, rule: str = "",
              reason: str = "", source: str = "", attribution: str = "") -> dict:
        return {
            "step": step.id if step else 0,
            "instruction": (step.instruction if step else "")[:80],
            "action": action,
            "choice": choice,
            "rule": rule,
            "passed": bool(passed),
            "reason": (reason or "")[:180],
            "source": source,
            "attribution": attribution,
        }

    # ------------------------------------------------------------------ post-action verify / merged Decide (P0-2)
    def _post_action_verify_or_merge(
        self,
        *,
        ctx: TaskContext,
        step: PlanStep,
        before: Optional[Observation],
        after: Optional[Observation],
        action: ActionResult,
        candidate: Optional[Candidate],
        typed_text: str,
        sent: bool,
        next_prefetch_reuse=None,
    ) -> tuple[VerificationResult, Optional[dict], Optional[bool], object]:
        """Verify the action; when enabled, merge verification noul + next step's choice into ONE Decide request.

        Returns (verification, next_meta | None, rule_done_after | None, next_prefetch_handle).
        next_meta carries the next step's observation / candidates / marks / merged Decision / prefetched LLM handle.
        next_prefetch_handle is returned even on verification failure so retries can reuse the same background LLM
        prefetch instead of launching duplicate DeepSeek calls on every retry.
        """
        client = getattr(self.router, "client", None)
        can_merge = (
            self.merged_enabled and after is not None and getattr(after, "screenshot", None) is not None
            and callable(getattr(self.verifier, "prepare", None)) and callable(getattr(self.verifier, "finish", None))
            and callable(getattr(client, "decide_merged", None))
        )
        if not can_merge:
            verification = self.verifier.verify(
                step=step, plan=ctx.plan, before=before, after=after, action=action,
                candidate=candidate, typed_text=typed_text, sent=sent,
            )
            return verification, None, None, None

        prep = self.verifier.prepare(step=step, plan=ctx.plan, before=before, after=after, action=action,
                                     candidate=candidate, typed_text=typed_text, sent=sent)
        rr = prep["rule"]
        needs_noul = bool(prep["need_noul"])
        rule_done_after = self._rule_done_after_action(ctx, after)

        next_step: Optional[PlanStep] = None
        cands_next: Optional[list[Candidate]] = None
        marks_next = None
        prefetch_next = None
        next_prefetch_handle = next_prefetch_reuse
        can_next = (
            (not rule_done_after) and rr.status in ("PASS", "UNKNOWN") and (rr.status == "PASS" or needs_noul)
            and ctx.plan.cursor + 1 < len(ctx.plan.steps)
        )
        if can_next:
            ns = ctx.plan.steps[ctx.plan.cursor + 1]
            ns_direct = bool(ns.action_hint == "open_app" and ns.app_target)
            if not ns_direct and not self.safety.is_high_risk_step(ns):
                cands = self.builder.build(after, ns.instruction)
                try:
                    grid_first = bool(self.router.grid.should_go_first(cands, ns))
                except Exception:
                    grid_first = False
                if cands and not grid_first:
                    next_step, cands_next = ns, cands
                    marks_next = render_marks(after.screenshot, cands_next)
                    reuse = None
                    if (next_prefetch_reuse is not None and not getattr(next_prefetch_reuse, "dismissed", True)
                            and int(getattr(next_prefetch_reuse, "plan_version", -1)) == int(getattr(ctx.plan, "version", 0))
                            and int(getattr(next_prefetch_reuse, "step_id", -1)) == int(getattr(ns, "id", 0))):
                        reuse = next_prefetch_reuse
                    if reuse is not None:
                        # retry of the same step: reuse the background LLM prefetch started on the previous attempt
                        prefetch_next = reuse
                    elif self.prefetcher is not None and self.prefetcher.available():
                        # Start next-step background LLM prefetch NOW so it overlaps this merged Decide request.
                        try:
                            prefetch_next = self.prefetcher.begin_step(
                                task=ctx.task, plan=ctx.plan, step=ns, summary=summarize_obs(after), candidates=cands_next,
                                history=ctx.history[-self.history_for_llm:], step_no=ctx.step_no + 1, retry=0,
                            )
                            self._flush_prefetch(prefetch_next)
                        except Exception:
                            prefetch_next = None
                    next_prefetch_handle = prefetch_next

        # No Decide call needed at all: strong rule PASS (rule_first), rule FAIL, rule_only, or neither noul nor next choice
        if not needs_noul and next_step is None:
            verification = self.verifier.finish(
                step=step, plan=ctx.plan, before=before, after=after, action=action, candidate=candidate,
                typed_text=typed_text, sent=sent, prepared=prep,
            )
            return verification, None, rule_done_after, next_prefetch_handle

        state_after = {
            "app": after.app_bundle or after.app_name,
            "window": after.window.title if after.window else "",
            "step": ctx.step_no + 1,
        }
        img_src = marks_next if next_step is not None else after.screenshot
        img_url = data_url_from_pil(img_src, max_side=self.image_max_side)
        # deterministic criteria shuffle for the same (step, instruction, candidates)
        rng = random.Random(f"{getattr(step, 'id', 0)}|{ctx.step_no}|{step.instruction}|{','.join(c.id for c in (cands_next or []))}")
        t_d = time.perf_counter()
        try:
            reply = client.decide_merged(
                img_url, cands_next or [], (next_step.instruction if next_step is not None else ""), state_after,
                ctx.plan.done_question(), verify_question=(prep["question"] if needs_noul else None), rng=rng,
            )
        except Exception as e:
            from ..decision.merged import MergedReply

            reply = MergedReply(error=f"{type(e).__name__}: {e}")
        decide_ms = int((time.perf_counter() - t_d) * 1000)
        self.timings.add("decide_merged", decide_ms, cache_hit=bool(getattr(reply, "cache_hit", False)))

        if getattr(reply, "error", ""):
            try:
                self.router._record_failure()
            except Exception:
                pass
            self.trace.event("merged_decide_error", step=ctx.step_no, error=str(reply.error)[:300])
            # No second Decide call: treat noul as unavailable (rule PASS still passes, rule UNKNOWN fails -> retry/replan)
            verification = self.verifier.finish(
                step=step, plan=ctx.plan, before=before, after=after, action=action, candidate=candidate,
                typed_text=typed_text, sent=sent, prepared=prep, noul_score=None,
                noul_err=f"合并 Decide 请求失败: {reply.error}", noul_provided=needs_noul,
                noul_ms=decide_ms, noul_source=("merged" if needs_noul else ""),
            )
            return verification, None, rule_done_after, next_prefetch_handle

        try:
            self.router._record_success()
        except Exception:
            pass
        verification = self.verifier.finish(
            step=step, plan=ctx.plan, before=before, after=after, action=action, candidate=candidate,
            typed_text=typed_text, sent=sent, prepared=prep,
            noul_score=(reply.verify_score if needs_noul else None),
            noul_err=(reply.verify_err if needs_noul else ""),
            noul_provided=needs_noul, noul_ms=decide_ms, noul_source=("merged" if needs_noul else ""),
        )
        next_meta = None
        nd = getattr(reply, "next_decision", None)
        if next_step is not None and verification.passed and isinstance(nd, Decision) and not nd.error:
            next_meta = {
                "obs": after, "candidates": cands_next, "marks": marks_next, "decision": nd,
                "prefetch": prefetch_next, "rule_done_after": bool(rule_done_after),
            }
        elif verification.passed and prefetch_next is not None:
            # verified fine but no usable next_choice -> this next-step prefetch is no longer needed
            self._discard_prefetch(prefetch_next)
        # on verification failure keep prefetch_next alive: the caller either retries this step (reusing it) or
        # discards it when giving up / replanning.
        return verification, next_meta, rule_done_after, next_prefetch_handle

    # ------------------------------------------------------------------ run
    def run(self, task: str) -> TaskResult:
        self.trace = TraceWriter(self.runs_dir, task, self.cfg)
        result = TaskResult(task=task, trace_dir=str(self.trace.dir))
        emit = self._emit
        # fresh per-run timing book (also attached to router / verifier / observer)
        self.timings = TimingBook()
        self._attach_timings()

        # ---- initial observation & plan
        try:
            obs0 = self.observer.observe("initial")
        except ObservationError as e:
            lab = "OBS_PERMISSION" if any(k in str(e) for k in ("权限", "permission")) else "OBS_ERROR"
            return self._finish(result, "FAILED", detail="初始观测失败", reason=str(e), attribution=lab, steps_used=0)
        except Exception as e:  # unexpected
            return self._finish(result, "FAILED", detail="初始观测异常", reason=f"{type(e).__name__}: {e}", attribution="OBS_ERROR", steps_used=0)
        self.timings.add_obs(obs0)
        self.trace.save_image("initial.png", obs0.screenshot)
        self._trace_obs("initial", obs0, "initial.png")
        emit("obs", phase="initial", obs=obs0, step=0)
        emit("preview", image=obs0.screenshot, step=0,
             caption=f"初始观测 · {obs0.app_name or obs0.app_bundle}「{((obs0.window.title if obs0.window else '') or '')[:30]}」")

        t_plan = time.perf_counter()
        try:
            plan = self.planner.plan(task, summarize_obs(obs0))
        except Exception as e:
            return self._finish(result, "FAILED", detail="任务规划失败", reason=f"{type(e).__name__}: {e}", attribution="PLAN_WRONG", steps_used=0)
        plan_ms = int((time.perf_counter() - t_plan) * 1000)
        self._initial_done_rule = copy.deepcopy(plan.done_rule or {})
        self.timings.add("plan", plan_ms)
        self.trace.save_json("plan_v0.json", plan.to_dict())
        if str(getattr(plan, "source", "")) == "heuristic_plan_fallback":
            err = str(getattr(self.planner, "last_error", "") or "未知错误")
            self.trace.event("plan_fallback", error=err[:300])
            emit("note", text=f"  [warn] LLM 规划失败，已回退为启发式单步计划：{err[:200]}")
        emit("plan", plan=plan, ms=plan_ms)
        direct_answer = str(getattr(plan, "direct_answer", "") or "").strip()
        if direct_answer:
            emit("note", text=f"  [answer] 无需执行 GUI 动作，直接回答：{direct_answer[:160]}")
            return self._finish(result, "SUCCESS", detail="直接回答（未执行动作）", reason=direct_answer,
                                steps_used=0, done_source="direct_answer")
        cq = str(getattr(plan, "clarification_question", "") or "").strip()
        if cq:
            opts = list(getattr(plan, "clarification_options", []) or [])
            msg = format_clarification(cq, opts)
            result.clarification_question = cq
            result.clarification_options = opts
            emit("note", text=f"  [question] 需要向用户补充信息：{msg}")
            return self._finish(result, "NEEDS_INPUT", detail="需要用户补充信息", reason=msg,
                                steps_used=0, done_source="clarification_question")
        ctx = TaskContext(task=task, plan=plan)
        pending: Optional[dict] = None  # carried next-step observation/candidates/choice from merged post-action Decide

        # ---- main loop
        while ctx.step_no <= self.max_steps:
            if self._stop_requested():
                return self._abort(result, ctx)
            step = ctx.plan.current()
            if step is None:
                return self._finish(result, "FAILED", detail="计划为空", reason="当前计划没有子目标", attribution="PLAN_WRONG",
                                    steps_used=ctx.step_no - 1, fallback_used=ctx.fallback_used)
            finished = ctx.plan.is_finished()
            # Direct open_app only for a not-yet-completed subgoal; once the plan is finished the
            # iteration is a completion check (rule_done / 2B done) and never repeats a direct step.
            is_direct = (not finished) and bool(step.action_hint == "open_app" and step.app_target)
            is_scroll = (not finished) and str(getattr(step, "action_hint", "") or "").lower() == "scroll"

            # ---- consume carried next-step state (must match plan version / step / non-direct step)
            pend: Optional[dict] = None
            if pending is not None:
                valid_pend = (
                    (not is_direct) and (not is_scroll) and pending.get("plan_version") == ctx.plan.version
                    and pending.get("step_no") == ctx.step_no and pending.get("step_id") == getattr(step, "id", None)
                    and isinstance(pending.get("decision"), Decision) and pending.get("obs") is not None
                )
                if valid_pend:
                    pend = pending
                else:
                    pf_old = pending.get("prefetch")
                    if pf_old is not None:
                        pf_old.discard()
                pending = None

            obs: Optional[Observation] = None
            obs_error: Optional[ObservationError] = None
            if pend is not None:
                obs = copy.copy(pend["obs"])
                obs.phase = "before"
                obs_error = None
            else:
                # A direct open_app step does not depend on the current window (the target app may not be open
                # and the frontmost app may have no normal window), so a failed "before" observation is tolerated
                # there. Other steps retry briefly because focus / window transitions are often transient.
                for attempt in range(1 if is_direct else 3):
                    try:
                        obs = self.observer.observe("before")
                        obs_error = None
                        break
                    except ObservationError as e:
                        obs_error = e
                        if not is_direct and attempt < 2:
                            time.sleep(0.25)
            if obs is None:
                if is_direct:
                    self.trace.event("observe_before_skipped", step=ctx.step_no, reason=str(obs_error))
                else:
                    lab = "OBS_PERMISSION" if any(k in str(obs_error) for k in ("权限", "permission")) else "OBS_ERROR"
                    return self._finish(result, "FAILED", detail="观测失败", reason=str(obs_error), attribution=lab,
                                        steps_used=ctx.step_no - 1, fallback_used=ctx.fallback_used)

            prefix = f"step_{ctx.step_no:03d}_try{ctx.retry}"
            if obs is not None:
                self._trace_obs(prefix + "_before", obs, prefix + "_before.png")
                emit("obs", phase="before", obs=obs, step=ctx.step_no, retry=ctx.retry, subgoal=step.instruction,
                     carried=(pend is not None))
                if pend is None:
                    self.timings.add_obs(obs)

            candidates: list[Candidate] = []
            route: RouteResult
            prefetch = None

            if is_direct:
                route = RouteResult(kind="choice", source="plan_direct", reason=f"计划子目标要求直接打开应用：{step.app_target}")
                self.trace.save_json(prefix + "_route.json", {**route.to_dict(), "rule_done": False})
                emit("route", step=ctx.step_no, route=route)
                if obs is not None and obs.screenshot is not None:
                    emit("preview", image=obs.screenshot, step=ctx.step_no, caption=f"step {ctx.step_no} · 直接执行：{step.instruction[:36]}")
            elif is_scroll:
                route = RouteResult(kind="choice", source="plan_scroll", choice="scroll",
                                    reason=f"计划子步骤要求滚动/滑动（{step.instruction[:40]}）")
                self.trace.save_json(prefix + "_route.json", {**route.to_dict(), "rule_done": False, "high_risk": False})
                emit("route", step=ctx.step_no, route=route, candidates=[])
                if obs is not None and obs.screenshot is not None:
                    emit("preview", image=obs.screenshot, step=ctx.step_no, caption=f"step {ctx.step_no} · 滑动：{step.instruction[:36]}")
            else:
                if obs is None or obs.screenshot is None:  # defensive: non-direct steps always require an observation
                    return self._finish(result, "FAILED", detail="观测失败", reason=str(obs_error), attribution="OBS_ERROR",
                                        steps_used=ctx.step_no - 1, fallback_used=ctx.fallback_used)
                is_direct_type = False
                plan_combo = None
                if self.plan_shortcut_steps and str(getattr(step, "action_hint", "") or "").lower() in ("click", "send"):
                    plan_combo = extract_combo_from_text(step.instruction)
                if plan_combo:
                    # explicit shortcut in the plan instruction (e.g. "按 Cmd+L 快捷键聚焦地址栏" / "按快捷键 Cmd+W 关闭"):
                    # execute as a key action (SafetyGuard.check_shortcut + focus activation), never grid-click a "key".
                    key_cand = Candidate(
                        id="key_1", source="key", text=f"快捷键 {shortcut_symbols(plan_combo)}", role="AXShortcut",
                        actions=[f"KEY:{plan_combo}"], enabled=True, score=1.0, rank=1,
                        fingerprint=f"key|0|AXShortcut|{plan_combo}|0,0,0,0",
                    )
                    candidates = [key_cand]
                    marks = obs.screenshot.copy() if obs.screenshot is not None else None
                    if marks is not None:
                        self.trace.save_image(prefix + "_marks.png", marks)
                    self.trace.save_json(prefix + "_candidates.json", [key_cand.to_dict()])
                    if marks is not None:
                        emit("preview", image=marks, step=ctx.step_no, caption=f"step {ctx.step_no} · 计划快捷键 {plan_combo} · {step.instruction[:30]}")
                    route = RouteResult(
                        kind="choice", source="plan_shortcut", choice=key_cand.id, candidate=key_cand,
                        reason=f"计划指令明确要求快捷键 {shortcut_symbols(plan_combo)}（{plan_combo}），直接按键（经 SafetyGuard 检查）",
                    )
                    self.trace.save_json(prefix + "_route.json", {**route.to_dict(), "rule_done": False, "high_risk": False})
                    emit("route", step=ctx.step_no, route=route, candidates=candidates)
                elif self.plan_direct_typing and self._is_prefocused_type_step(step):
                    # the previous step already focused the input (e.g. Cmd+L): do NOT grid-click again; type directly.
                    is_direct_type = True
                    candidates = []
                    marks = obs.screenshot.copy() if obs.screenshot is not None else None
                    if self.prefetcher is not None and self.prefetcher.available():
                        prefetch = self.prefetcher.begin_step(
                            task=ctx.task, plan=ctx.plan, step=step, summary=summarize_obs(obs), candidates=[],
                            history=ctx.history[-self.history_for_llm:], step_no=ctx.step_no, retry=ctx.retry,
                        )
                        self._flush_prefetch(prefetch)
                    if marks is not None:
                        self.trace.save_image(prefix + "_marks.png", marks)
                    self.trace.save_json(prefix + "_candidates.json", [])
                    cand = Candidate(id="direct_type", source="plan_type", text="直接输入文字", role="AXDirectType",
                                     fingerprint="plan_type|direct_type", rank=1)
                    route = RouteResult(kind="choice", source="plan_type_direct", choice="direct_type", candidate=cand,
                                        reason="子目标说明输入框已聚焦，跳过点击直接输入文字并按回车")
                    self.trace.save_json(prefix + "_route.json", {**route.to_dict(), "rule_done": False, "high_risk": False})
                    emit("route", step=ctx.step_no, route=route, candidates=[])
                else:
                    if pend is not None:
                        # P0-2: reuse the previous step's settled observation + merged next_choice decision (no re-observe,
                        # no second Decide call). The carried prefetch keeps running for LLM fallback / write_text.
                        prefetch = pend.get("prefetch")
                        self._flush_prefetch(prefetch)
                        candidates = [copy.copy(c) for c in pend["candidates"]]
                        marks = pend["marks"]
                        self.trace.save_image(prefix + "_marks.png", marks)
                        self.trace.save_json(prefix + "_candidates.json", [c.to_dict() for c in candidates])
                        emit("preview", image=marks, step=ctx.step_no,
                             caption=f"step {ctx.step_no} · 候选 {len(candidates)} 个（沿用上一步合并决策）· {step.instruction[:36]}")
                    else:
                        candidates = self.builder.build(obs, step.instruction)
                        # Start background DeepSeek prefetch NOW (in parallel with marks rendering / VLX decision / action /
                        # verification): a fallback pick, a contingency replan for this subtask, and text for need_text steps.
                        if self.prefetcher is not None and self.prefetcher.available():
                            prefetch = self.prefetcher.begin_step(
                                task=ctx.task, plan=ctx.plan, step=step, summary=summarize_obs(obs), candidates=candidates,
                                history=ctx.history[-self.history_for_llm:], step_no=ctx.step_no, retry=ctx.retry,
                            )
                            self._flush_prefetch(prefetch)
                        marks = None
                        if obs.screenshot is not None:
                            marks = render_marks(obs.screenshot, candidates)
                            self.trace.save_image(prefix + "_marks.png", marks)
                        self.trace.save_json(prefix + "_candidates.json", [c.to_dict() for c in candidates])
                        if marks is None:
                            return self._finish(result, "FAILED", detail="缺少窗口截图", reason="无法生成 marks 截图", attribution="OBS_ERROR",
                                                steps_used=ctx.step_no - 1, fallback_used=ctx.fallback_used)
                        emit("preview", image=marks, step=ctx.step_no,
                             caption=f"step {ctx.step_no} · 候选 {len(candidates)} 个 · {step.instruction[:36]}")
                    # Router `rule_done` short-circuit is only for the completion-check phase (plan cursor past the
                    # last step). At the start of a normal subgoal we always execute it; early completion is
                    # evaluated on the post-action observation instead (see _rule_done_after_action).
                    rule_done = bool(self._rule_done(ctx.plan, obs, allow_lazy_ocr=self._rule_done_ocr_allowed(ctx.plan)) and ctx.plan.is_finished())
                    high_risk = self.safety.is_high_risk_step(step)
                    route_kwargs = dict(
                        task=ctx.task, obs=obs, plan=ctx.plan, candidates=candidates, marks_image=marks,
                        step_no=ctx.step_no, fallback_used=ctx.fallback_used, history=ctx.history[-self.history_for_llm:],
                        rule_done=rule_done, high_risk=high_risk, prefetch=prefetch,
                    )
                    if pend is not None:
                        route_kwargs["precomputed_decision"] = pend["decision"]
                    route = self.router.decide(**route_kwargs)
                    self._flush_prefetch(prefetch)
                    self.trace.save_json(prefix + "_route.json", {**route.to_dict(), "rule_done": rule_done, "high_risk": high_risk})
                    emit("route", step=ctx.step_no, route=route, candidates=candidates)
                    gr = getattr(route, "grid", None)
                    if gr is not None:
                        self.trace.save_json(prefix + "_grid.json", gr.to_dict())
                        g_imgs = getattr(gr, "images", {}) or {}
                        for nm, im in g_imgs.items():
                            try:
                                self.trace.save_image(prefix + f"_grid_{nm}.png", im)
                            except Exception:
                                pass
                        emit("grid", step=ctx.step_no, retry=ctx.retry, result=gr)
                        if route.kind == "choice" and g_imgs:
                            last_im = list(g_imgs.values())[-1]
                            emit("preview", image=last_im, step=ctx.step_no,
                                 caption=f"step {ctx.step_no} · 网格定位 {gr.chain[:42]}")

            if route.kind == "success":
                return self._finish(result, "SUCCESS", detail=f"任务完成（{route.source}）", reason=route.reason,
                                    steps_used=ctx.step_no, fallback_used=ctx.fallback_used, done_source=route.source)
            if route.kind == "paused":
                return self._finish(result, "PAUSED", detail="任务暂停", reason=route.reason, attribution="ENV",
                                    steps_used=ctx.step_no, fallback_used=ctx.fallback_used)
            if route.kind == "failed":
                lab = "PLAN_WRONG" if route.source == "llm_replan_failed" else "DECISION_WRONG"
                return self._finish(result, "FAILED", detail="决策失败", reason=route.reason, attribution=lab,
                                    steps_used=ctx.step_no, fallback_used=ctx.fallback_used)
            if route.kind == "replan":
                if route.consumed_fallback:
                    ctx.fallback_used += 1
                if route.plan is None:
                    return self._finish(result, "FAILED", detail="重规划失败", reason="LLM.replan 未返回新计划", attribution="PLAN_WRONG",
                                        steps_used=ctx.step_no, fallback_used=ctx.fallback_used)
                ctx.plan = self._guard_replan_done_rule(route.plan, emit)
                ctx.plan.cursor = 0
                self.trace.save_json(f"plan_v{ctx.plan.version}.json", ctx.plan.to_dict())
                ctx.history.append(self._hist(step, action="replan", source=route.source, reason=route.reason))
                emit("plan", plan=ctx.plan)
                if prefetch is not None:
                    prefetch.discard()
                ctx.retry = 0
                ctx.step_no += 1
                continue
            if route.kind != "choice":
                return self._finish(result, "FAILED", detail="未知路由结果", reason=str(route.kind), attribution="DECISION_WRONG",
                                    steps_used=ctx.step_no, fallback_used=ctx.fallback_used)

            # route.kind == "choice"
            if route.consumed_fallback:
                ctx.fallback_used += 1
            candidate: Optional[Candidate] = None
            if not is_direct and not is_scroll:
                # grid visual grounding returns a synthetic click candidate that is not part of the AX/OCR list
                candidate = getattr(route, "candidate", None) or next((c for c in candidates if c.id == route.choice), None)
                if candidate is None:
                    return self._finish(result, "FAILED", detail="决策结果无效", reason=f"决策返回了不存在的候选 {route.choice}", attribution="DECISION_WRONG",
                                        steps_used=ctx.step_no, fallback_used=ctx.fallback_used)

            # User pressed stop while observing / deciding: do not execute the chosen action.
            if self._stop_requested():
                return self._abort(result, ctx)

            # ---- execute + verify with retry loop (retry does not consume step budget); actions stay strictly serial
            last_after: Optional[Observation] = None
            kept_next_prefetch = None  # next-step background prefetch kept across retries (avoid duplicate LLM calls)
            while True:
                if self._stop_requested():
                    return self._abort(result, ctx)
                prefix = f"step_{ctx.step_no:03d}_try{ctx.retry}"
                if last_after is not None:
                    try:
                        before = self.observer.observe("before_retry")
                        self.timings.add_obs(before)
                    except ObservationError:
                        before = last_after
                    self._trace_obs(prefix + "_before", before, prefix + "_before.png")
                    if (not is_direct and candidate is not None and getattr(candidate, "source", "") == "grid"
                            and getattr(getattr(self.router, "grid", None), "available", lambda: False)()):
                        # Retry after a failed grid click: re-run coarse-to-fine grounding on the fresh screenshot
                        # instead of clicking the same (possibly wrong) point again.
                        try:
                            gr2 = self.router.grid.ground(
                                obs=before, instruction=step.instruction, done_question=ctx.plan.done_question(),
                                state={"app": before.app_bundle or before.app_name,
                                       "window": before.window.title if before.window else "", "step": ctx.step_no},
                            )
                            self.trace.save_json(prefix + "_grid.json", gr2.to_dict())
                            for nm, im in (getattr(gr2, "images", {}) or {}).items():
                                try:
                                    self.trace.save_image(prefix + f"_grid_{nm}.png", im)
                                except Exception:
                                    pass
                            emit("grid", step=ctx.step_no, retry=ctx.retry, result=gr2)
                            if gr2.ok and gr2.candidate is not None:
                                old_id = candidate.id
                                candidate = gr2.candidate
                                emit("relocate", step=ctx.step_no, retry=ctx.retry, old_id=old_id, new_id=candidate.id, text=gr2.chain)
                        except Exception:
                            pass
                    elif not is_direct and not is_direct_type and candidate is not None:
                        # Re-locate the target element in the fresh AX/OCR tree so retries use an up-to-date
                        # element reference and geometry (F1: 刷新 AX 树 / 重读 bounds / 重新定位元素).
                        fresh_cands = self.builder.build(before, step.instruction)
                        self.trace.save_json(prefix + "_candidates_retry.json", [c.to_dict() for c in fresh_cands])
                        old_id, old_fp = candidate.id, candidate.fingerprint
                        located = self._relocate_candidate(candidate, fresh_cands)
                        if located is not candidate:
                            candidate = located
                            self.trace.event("relocate", step=ctx.step_no, retry=ctx.retry, old_id=old_id, new_id=located.id,
                                             old_fp=old_fp, new_fp=located.fingerprint)
                            emit("relocate", step=ctx.step_no, retry=ctx.retry, old_id=old_id, new_id=located.id, text=located.text)
                else:
                    before = obs

                typed_text = ""
                sent = False
                step_actions: list[ActionResult] = []
                t_act = time.perf_counter()
                if is_direct:
                    action = self.executor.open_app(step.app_target or "", step, ctx.plan, before)
                    step_actions.append(action)
                elif is_scroll:
                    dy = step.scroll_dy if step.scroll_dy is not None else -10.0
                    dx = step.scroll_dx if step.scroll_dx is not None else 0.0
                    action = self.executor.scroll(dy, before, dx=dx, duration_s=step.scroll_duration_s,
                                                  speed=step.scroll_speed, unit=step.scroll_unit)
                    step_actions.append(action)
                else:
                    if is_direct_type:
                        action = ActionResult(type="click", result="ok", candidate_id="direct_type", fingerprint="plan_type|direct_type")
                    else:
                        click_type = str(getattr(step, "action_hint", "click") or "click").lower()
                        if click_type not in ("right_click", "double_click"):
                            click_type = "click"
                        action = self.executor.click_candidate(candidate, before, step, ctx.plan, action_type=click_type)
                        step_actions.append(action)
                    if action.result == "ok" and step.need_text and (is_direct_type or action.type == "click"):
                        text = None
                        if prefetch is not None:
                            text = prefetch.consume_write_text()
                            self._flush_prefetch(prefetch)
                        if text is None:
                            t_w = time.perf_counter()
                            text = self.planner.write_text(step.text_intent or step.instruction, ctx.task, context_summary=step.instruction)
                            self.timings.add("llm_write_text", int((time.perf_counter() - t_w) * 1000))
                        emit("text", step=ctx.step_no, text=text)
                        if not text:
                            action = ActionResult(type="type_text", result="blocked", safety_decision="block",
                                                  safety_rule="empty_text", error="LLM 未生成要输入的文字")
                            step_actions.append(action)
                        else:
                            typed_text = text
                            t_action = self.executor.type_text(text, step, ctx.plan, before)
                            step_actions.append(t_action)
                            # `action` tracks the most recent sub-action: verification and trace
                            # `primary` refer to the last executed step of this iteration.
                            action = t_action
                            if step.action_hint in ("type_and_enter", "type_and_send", "send") and t_action.result == "ok":
                                time.sleep(max(0.0, self.text_send_pause_s))
                                s_action = self.executor.press_key("return", step, ctx.plan, before)
                                step_actions.append(s_action)
                                action = s_action
                                sent = s_action.result == "ok" and step.action_hint in ("type_and_send", "send")
                self.timings.add("action", int((time.perf_counter() - t_act) * 1000), calls=max(1, len(step_actions)))

                self.trace.save_json(prefix + "_action.json", {"primary": action.to_dict(), "actions": [a.to_dict() for a in step_actions]})
                emit("action", step=ctx.step_no, retry=ctx.retry, action=action, actions=step_actions)
                self._last_failure_context = {
                    "last_hint": {"action": getattr(step, "action_hint", "") or action.type,
                                  "target": getattr(step, "instruction", "") or ""},
                    "last_action": action.type,
                    "last_error": action.error or "",
                    "last_safety": (f"{action.safety_decision}:{action.safety_rule}"
                                    if action.safety_decision != "allow" else ""),
                }

                if action.result == "blocked":
                    blocked_reason = f"{action.safety_rule}: {action.error}" if action.safety_rule and action.safety_rule not in (action.error or "") else (action.error or action.safety_rule)
                    ctx.history.append(self._hist(step, action=action.type, choice=candidate.id if candidate else (action.text or ""),
                                                  passed=False, rule="blocked", reason=blocked_reason, source=route.source, attribution="SAFETY_BLOCKED"))
                    return self._finish(result, "FAILED", detail="动作被安全策略拦截", reason=blocked_reason, attribution="SAFETY_BLOCKED",
                                        steps_used=ctx.step_no, fallback_used=ctx.fallback_used)

                after: Optional[Observation] = None
                verification: VerificationResult
                next_meta: Optional[dict] = None
                rule_done_after: Optional[bool] = None
                if action.result == "ok":
                    matched = False
                    if action.type == "open_app":
                        target = action.text or step.app_target or ""
                        matched = mac_apps.wait_until_frontmost(self.cfg, target, timeout_s=self.open_app_wait_s, poll_s=0.25)
                        emit("frontmost_wait", target=target, matched=matched)
                    # P0-6: strong-evidence actions (type_text / matched open_app) use the shorter settle + no stable polling
                    fast_after = bool(self.fast_strong_pass and (action.type == "type_text" or (action.type == "open_app" and matched)))
                    try:
                        after = self.observer.observe_after("after", app_hint=(step.app_target if action.type == "open_app" else None), fast=fast_after)
                    except ObservationError as e:
                        after = None
                        self.trace.event("observe_after_failed", step=ctx.step_no, retry=ctx.retry, error=str(e))
                    if after is not None:
                        self._trace_obs(prefix + "_after", after, prefix + "_after.png")
                        self.timings.add_obs(after)
                        self.timings.add_settle(after)
                    v_typed = typed_text if (sent or action.type == "type_text") else ""
                    verification, next_meta, rule_done_after, next_prefetch_handle = self._post_action_verify_or_merge(
                        ctx=ctx, step=step, before=before, after=after, action=action, candidate=candidate,
                        typed_text=v_typed, sent=sent, next_prefetch_reuse=kept_next_prefetch,
                    )
                else:
                    verification = VerificationResult(passed=False, reason=f"动作未成功执行: {action.error}")

                self.trace.save_json(prefix + "_verification.json", verification.to_dict())
                emit("verify", step=ctx.step_no, retry=ctx.retry, verification=verification)
                if after is not None and after.screenshot is not None:
                    emit("preview", image=after.screenshot, step=ctx.step_no,
                         caption=f"step {ctx.step_no} · 执行后（{'通过' if verification.passed else '未通过'}）· {step.instruction[:30]}")

                if verification.passed:
                    kept_next_prefetch = None
                    if prefetch is not None:
                        prefetch.discard()
                    ctx.history.append(self._hist(step, action=action.type, choice=candidate.id if candidate else (action.text or ""),
                                                  passed=True, rule=verification.rule.status, reason=verification.reason, source=route.source))
                    rd_after = rule_done_after if rule_done_after is not None else self._rule_done_after_action(ctx, after)
                    if after is not None and rd_after:
                        # done_rule is already satisfied by the verified post-action observation: finish now
                        # instead of looping (focus may bounce away, or the next step is only a confirmation).
                        if next_meta is not None and next_meta.get("prefetch") is not None:
                            self._discard_prefetch(next_meta["prefetch"])
                        self._discard_prefetch(next_prefetch_handle)
                        emit("progress", step=ctx.step_no, next_subgoal="done_rule 已满足 → 任务完成")
                        return self._finish(result, "SUCCESS", detail="任务完成（动作后规则校验满足 done_rule）",
                                            reason="rule_done satisfied after action", steps_used=ctx.step_no,
                                            fallback_used=ctx.fallback_used, done_source="rule")
                    ctx.plan.advance()
                    ctx.retry = 0
                    ctx.step_no += 1
                    if next_meta is not None and not next_meta.get("rule_done_after", False) and not ctx.plan.is_finished():
                        # P0-2: carry the merged next_choice into the next iteration (no re-observe / no new Decide call)
                        pending = {
                            "plan_version": ctx.plan.version, "step_no": ctx.step_no,
                            "step_id": getattr(ctx.plan.current(), "id", None),
                            "obs": next_meta["obs"], "candidates": next_meta["candidates"], "marks": next_meta["marks"],
                            "decision": next_meta["decision"], "prefetch": next_meta.get("prefetch"),
                        }
                    else:
                        if next_meta is not None and next_meta.get("prefetch") is not None:
                            self._discard_prefetch(next_meta["prefetch"])
                        self._discard_prefetch(next_prefetch_handle)
                    nxt = "完成检查（rule_done / 2B done）" if ctx.plan.is_finished() else (ctx.plan.current().instruction if ctx.plan.current() else "")
                    emit("progress", step=ctx.step_no - 1, next_subgoal=nxt)
                    break  # back to outer loop

                # verification failed: next_choice (if any) is discarded; the next-step prefetch handle is kept only
                # for a retry of this same step (reused, not re-issued), otherwise dropped.
                if next_meta is not None and next_meta.get("prefetch") is not None:
                    self._discard_prefetch(next_meta["prefetch"])
                    next_prefetch_handle = None

                label = self.attributor.attribute(action=action, rule_result=verification.rule, verification=verification,
                                                  route_source=route.source)
                self._last_failure_context["last_verify"] = {
                    "status": "UNCHANGED" if verification.rule.status == "FAIL" else "UNKNOWN",
                    "reason": verification.reason or "",
                    "rule": verification.rule.status,
                }
                ctx.retry += 1
                key_no_retry = bool(candidate is not None and getattr(candidate, "source", "") == "key"
                                    and not self.retry_key_shortcuts)
                if ctx.retry <= self.max_retry and not key_no_retry:
                    kept_next_prefetch = next_prefetch_handle
                    last_after = after if after is not None else before
                    self.trace.event("retry", step=ctx.step_no, retry=ctx.retry, reason=verification.reason, attribution=label)
                    emit("retry", step=ctx.step_no, retry=ctx.retry, reason=verification.reason)
                    continue
                if key_no_retry and ctx.retry <= self.max_retry:
                    label_txt = action.text or (candidate.id if candidate is not None else "快捷键")
                    self.trace.event("retry_skipped_key", step=ctx.step_no, retry=ctx.retry, key=label_txt, reason=verification.reason)
                    emit("note", text=f"  [retry] step={ctx.step_no} 快捷键 {label_txt} 校验未通过：不重复按同一快捷键（避免重复关窗/发送），直接走失败重规划")
                kept_next_prefetch = None
                self._discard_prefetch(next_prefetch_handle)

                # retries exhausted -> failure attribution -> LLM.replan if budget allows
                ctx.history.append(self._hist(step, action=action.type, choice=candidate.id if candidate else (action.text or ""),
                                              passed=False, rule=verification.rule.status, reason=verification.reason,
                                              source=route.source, attribution=label))
                emit("failed", step=ctx.step_no, retry=ctx.retry, reason=verification.reason, attribution=label)
                if self.planner.available and ctx.can_fallback(self.max_fallback):
                    src_obs = after or before or obs
                    if src_obs is None:
                        try:
                            src_obs = self.observer.observe("after_failure")
                        except ObservationError:
                            src_obs = None
                    # Prefer the contingency plan prefetched in the background for this subtask; fall back to a
                    # synchronous replan with the real failure reason when the prefetched one is missing/stale/same.
                    newplan = None
                    if prefetch is not None:
                        newplan = prefetch.consume_replan(ctx.plan)
                        self._flush_prefetch(prefetch)
                    if newplan is None:
                        t_r = time.perf_counter()
                        newplan = self.planner.replan(
                            ctx.plan, ctx.task, summarize_obs(src_obs), ctx.history[-self.history_for_llm:],
                            failure_reason=f"子目标「{step.instruction}」校验失败: {verification.reason}（归因 {label}）",
                        )
                        self.timings.add("llm_replan", int((time.perf_counter() - t_r) * 1000))
                    if newplan is not None:
                        newplan = self._guard_replan_done_rule(newplan, emit)
                        cq = str(getattr(newplan, "clarification_question", "") or "").strip()
                        if cq:
                            opts = list(getattr(newplan, "clarification_options", []) or [])
                            msg = format_clarification(cq, opts)
                            result.clarification_question = cq
                            result.clarification_options = opts
                            if prefetch is not None:
                                prefetch.discard()
                            emit("note", text=f"  [question] 需要向用户补充信息：{msg}")
                            return self._finish(result, "NEEDS_INPUT", detail="需要用户补充信息", reason=msg,
                                                steps_used=ctx.step_no, fallback_used=ctx.fallback_used,
                                                done_source="clarification_question")
                        ctx.fallback_used += 1
                        ctx.plan = newplan
                        ctx.plan.cursor = 0
                        self.trace.save_json(f"plan_v{ctx.plan.version}.json", ctx.plan.to_dict())
                        emit("plan", plan=ctx.plan)
                        if prefetch is not None:
                            prefetch.discard()
                        ctx.retry = 0
                        ctx.step_no += 1
                        break  # back to outer loop with new plan
                return self._finish(result, "FAILED", detail=f"子目标失败：{step.instruction}", reason=verification.reason,
                                    attribution=label, steps_used=ctx.step_no, fallback_used=ctx.fallback_used)

        return self._finish(result, "FAILED", detail=f"步数耗尽（{self.max_steps}）", reason="步数预算耗尽", attribution="TIMEOUT",
                            steps_used=ctx.step_no - 1, fallback_used=ctx.fallback_used)
