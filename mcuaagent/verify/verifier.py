"""Noul-based step verification (second 2B call on obs_after) and rule-first combiner.

`verify.noul_policy` (default `rule_first`) controls whether the noul second opinion is requested:
- `rule_first`: rule + strong evidence PASS (type_text_axvalue / open_app / send_text_visible / explicit
  expect checks like app / window_title_contains / text_visible / ax_value_contains / element_exists) -> pass
  WITHOUT calling noul; weak rule PASS (state_changed) or rule UNKNOWN -> noul is asked as the second opinion.
- `always`: old behaviour (noul is always called when a rule PASSes / is UNKNOWN).
- `rule_only`: never call noul; accept rule PASS, fail on FAIL / UNKNOWN.
Rule FAIL never calls noul (same as before).
"""
from __future__ import annotations

import time
from typing import Any, Optional

from ..mac.capture import data_url_from_pil
from ..models import ActionResult, Candidate, Observation, Plan, PlanStep, RuleResult, VerificationResult
from .rules import RuleEngine

STRONG_EXPECT_TYPES = {"app", "window_title_contains", "text_visible", "ax_value_contains", "element_exists"}
STRONG_RULE_NAMES = {"type_text_axvalue", "open_app", "send_text_visible"}
NOUL_POLICIES = ("rule_first", "always", "rule_only")


def is_strong_rule_pass(rr: Optional[RuleResult]) -> bool:
    """True when a rule PASS is objective/strong enough that the noul second opinion can be skipped."""
    if rr is None or rr.status != "PASS":
        return False
    rule = str(rr.rule or "").lower()
    if rule in STRONG_RULE_NAMES:
        return True
    if rule == "expect":
        ev = rr.evidence or []

        def strong_item(e: Any) -> bool:
            if not isinstance(e, dict):
                return False
            t = str(e.get("type", ""))
            if t == "all":
                subs = [c for c in (e.get("checks") or []) if isinstance(c, dict)]
                return bool(subs) and all(strong_item(c) for c in subs)
            if t == "any":
                subs = [c for c in (e.get("checks") or []) if isinstance(c, dict)]
                return bool(subs) and any(strong_item(c) for c in subs)
            return t in STRONG_EXPECT_TYPES and e.get("status", "PASS") == "PASS"

        return bool(ev) and all(strong_item(e) for e in ev)
    return False


class NoulVerifier:
    def __init__(self, client, cfg=None):
        self.client = client
        get = cfg.get if (cfg is not None and hasattr(cfg, "get")) else (lambda k, d=None: d)
        self.image_max_side = int(get("decision.image_max_side", 0))
        self.timings = None  # optional TimingBook attached by Orchestrator

    def check(self, obs: Observation, question: str, state: Optional[dict] = None) -> tuple[Optional[float], str]:
        if obs is None or obs.screenshot is None:
            return None, "缺少执行后截图"
        t0 = time.perf_counter()
        try:
            url = data_url_from_pil(obs.screenshot, max_side=self.image_max_side)
            score, _lat, err = self.client.noul(url, question, state or {})
            ms = int((time.perf_counter() - t0) * 1000)
            tb = getattr(self, "timings", None)
            if tb is not None:
                tb.add("decide_noul", ms, cache_hit=bool(getattr(self.client, "last_cache_hit", False)))
            return score, err
        except Exception as e:
            return None, f"noul 调用异常: {e}"


class Verifier:
    def __init__(self, cfg, rule_engine: RuleEngine, noul_verifier: Optional[NoulVerifier]):
        self.cfg = cfg
        self.rules = rule_engine
        self.noul_verifier = noul_verifier
        get = cfg.get if hasattr(cfg, "get") else (lambda k, d=None: d)
        self.mode = str(get("verify.mode", "rule_first"))
        self.noul_policy = str(get("verify.noul_policy", "rule_first") or "rule_first").strip().lower()
        if self.noul_policy not in NOUL_POLICIES:
            self.noul_policy = "rule_first"
        self.theta = float(cfg.thresholds["verify"]) if hasattr(cfg, "thresholds") else float(get("thresholds.verify", 0.6))
        # grid-only clicks: a rule PASS (even state_changed) must NOT be accepted when noul was asked and disagrees
        self.grid_click_requires_noul_agree = bool(get("verify.grid_click_requires_noul_agree", True))

    @staticmethod
    def _question(step: Optional[PlanStep], action: ActionResult, typed_text: str, sent: bool) -> str:
        subgoal = step.instruction if step is not None else ""
        if sent:
            extra = f"，文字是「{typed_text[:60]}」" if typed_text else ""
            return f"上一步动作是按回车/点击发送，子目标是「{subgoal}」{extra}。当前界面是否显示消息/内容已成功发送并出现在目标位置？"
        if action.type == "type_text":
            return f"上一步动作是把文字输入到输入框中，子目标是「{subgoal}」。当前界面是否显示输入成功？"
        if action.type == "open_app":
            return f"上一步动作是打开应用「{action.text}」，子目标是「{subgoal}」。当前前台是否已经是该应用？"
        if action.type == "scroll":
            return f"上一步动作是滚动页面，子目标是「{subgoal}」。当前界面是否已经发生预期的滚动变化？"
        parts = (action.fingerprint or "").split("|")
        label = parts[2] if len(parts) > 2 else (parts[0] if parts else "")
        return f"上一步动作是点击控件「{label}」，子目标是「{subgoal}」。当前界面是否显示该操作成功并推进了子目标？"

    # ------------------------------------------------------------------ two-phase helpers (used by merged Decide)
    def _skip_reason(self, rr: RuleResult) -> str:
        if rr.status == "FAIL":
            return "rule_fail"
        if self.noul_policy == "rule_only":
            return "rule_only"
        if rr.status == "PASS" and self.mode != "strict_and" and self.noul_policy == "rule_first" and is_strong_rule_pass(rr):
            return "rule_strong_pass"
        if self.noul_verifier is None:
            return "no_noul_verifier"
        return ""

    def prepare(
        self,
        *,
        step: Optional[PlanStep],
        plan: Optional[Plan],
        before: Optional[Observation],
        after: Optional[Observation],
        action: ActionResult,
        candidate: Optional[Candidate] = None,
        typed_text: str = "",
        sent: bool = False,
    ) -> dict:
        """Run rules once and decide whether noul is needed. No network I/O."""
        rr = self.rules.verify_action(step, plan, before, after, action, candidate, typed_text=typed_text, sent=sent)
        skip_reason = self._skip_reason(rr)
        need_noul = (not skip_reason) and after is not None and (rr.status == "PASS" or rr.status == "UNKNOWN")
        question = self._question(step, action, typed_text, sent) if need_noul else ""
        state = {"app": (after.app_bundle or after.app_name) if after is not None else "",
                 "window": (after.window.title if after is not None and after.window else "")}
        return {"rule": rr, "need_noul": bool(need_noul), "question": question, "state": state, "skip_reason": skip_reason}

    def finish(
        self,
        *,
        step: Optional[PlanStep],
        plan: Optional[Plan],
        before: Optional[Observation],
        after: Optional[Observation],
        action: ActionResult,
        candidate: Optional[Candidate] = None,
        typed_text: str = "",
        sent: bool = False,
        prepared: Optional[dict] = None,
        noul_score: Optional[float] = None,
        noul_err: str = "",
        noul_provided: bool = False,
        noul_ms: int = 0,
        noul_source: str = "",
    ) -> VerificationResult:
        """Combine rules with the noul score (either provided from a merged Decide call or fetched here)."""
        t0 = time.perf_counter()

        def _res(rule, score, passed, **kw):
            kw.setdefault("verify_mode", self.mode)
            kw.setdefault("noul_policy", self.noul_policy)
            kw.setdefault("skip_reason", "")
            kw.setdefault("noul_skipped", False)
            kw.setdefault("noul_ms", 0)
            kw.setdefault("noul_source", "")
            res = VerificationResult(rule=rule, noul_score=score, passed=passed, **kw)
            res.verify_ms = max(res.verify_ms, int((time.perf_counter() - t0) * 1000))
            tb = getattr(self, "timings", None)
            if tb is not None:
                try:
                    tb.add("verify", res.verify_ms, calls=1,
                           noul_calls=1 if res.noul_source in ("separate", "merged") else 0,
                           noul_merged=1 if res.noul_source == "merged" else 0,
                           noul_skipped=1 if res.noul_skipped else 0,
                           noul_ms=int(res.noul_ms or 0))
                except Exception:
                    pass
            return res

        prep = prepared or self.prepare(step=step, plan=plan, before=before, after=after, action=action,
                                         candidate=candidate, typed_text=typed_text, sent=sent)
        rr: RuleResult = prep["rule"]
        skip_reason = prep.get("skip_reason", "")

        # 1) rule FAIL: never ask noul (same as old behaviour)
        if rr.status == "FAIL":
            return _res(rr, None, False, reason=rr.reason or "规则校验 FAIL", noul_skipped=True, skip_reason="rule_fail")

        # 2) rule_only: never call noul; PASS passes, UNKNOWN fails
        if self.noul_policy == "rule_only":
            if rr.status == "PASS":
                return _res(rr, None, True, reason=f"规则 PASS（noul_policy=rule_only，跳过 noul）", noul_skipped=True, skip_reason="rule_only")
            return _res(rr, None, False, reason=(rr.reason or "规则 UNKNOWN") + "（noul_policy=rule_only，未调用 noul）",
                        noul_skipped=True, skip_reason="rule_only")

        # 3) rule_first + strong PASS: skip noul entirely
        if skip_reason == "rule_strong_pass":
            return _res(rr, None, True, reason=f"规则强 PASS（{rr.rule}），跳过 noul", noul_skipped=True, skip_reason="rule_strong_pass")

        # 4) rule UNKNOWN with no noul verifier -> fail (same as before)
        if rr.status == "UNKNOWN" and not prep.get("need_noul"):
            if self.noul_verifier is None:
                return _res(rr, None, False, reason="规则 UNKNOWN 且 noul 不可用（未配置 noul 验证器）", noul_skipped=True, skip_reason=skip_reason or "no_noul_verifier")
            return _res(rr, None, False, reason="规则 UNKNOWN 且 noul 不可用（缺少执行后观测）", noul_skipped=True, skip_reason=skip_reason or "no_noul_verifier")

        # 5) PASS with noul verifier missing / after missing -> pass by rule (old behaviour)
        if not prep.get("need_noul"):
            return _res(rr, None, True, reason=f"规则 PASS；noul 不可用（未配置 noul 验证器），按规则通过",
                        noul_skipped=True, skip_reason=skip_reason or "no_noul_verifier")

        # 6) noul needed: use the provided score (merged Decide request) or call noul now
        score, err = noul_score, noul_err
        if not noul_provided:
            t_n = time.perf_counter()
            score, err = self.noul_verifier.check(after, prep["question"], prep["state"])
            noul_ms = int((time.perf_counter() - t_n) * 1000)
            noul_source = "separate"
        else:
            noul_source = noul_source or "merged"

        if rr.status == "PASS":
            if score is None:
                return _res(rr, None, True, reason=f"规则 PASS；noul 不可用（{err or '未返回'}），按规则通过",
                            noul_skipped=True, skip_reason="noul_unavailable", noul_ms=noul_ms)
            if score > self.theta:
                return _res(rr, score, True, reason="规则 PASS + noul 认可", noul_ms=noul_ms, noul_source=noul_source)
            if (candidate is not None and getattr(candidate, "source", "") == "grid"
                    and self.grid_click_requires_noul_agree):
                return _res(rr, score, False, noul_dissent=True,
                            reason=f"规则 PASS 但 noul={score:.2f} ≤ θ_verify（网格定位点击需 noul 认可，判失败）",
                            noul_ms=noul_ms, noul_source=noul_source)
            if self.mode == "strict_and":
                return _res(rr, score, False, noul_dissent=True,
                            reason=f"规则 PASS 但 noul={score:.2f} ≤ θ_verify（strict_and）", noul_ms=noul_ms, noul_source=noul_source)
            return _res(rr, score, True, noul_dissent=True,
                        reason=f"规则 PASS，noul={score:.2f} 不认可，按规则优先通过并标记 noul_dissent", noul_ms=noul_ms, noul_source=noul_source)

        # rule UNKNOWN
        if score is None:
            return _res(rr, None, False, reason=f"规则 UNKNOWN 且 noul 不可用（{err or '未返回'}）", noul_ms=noul_ms, noul_source=noul_source)
        if score > self.theta:
            return _res(rr, score, True, weak=True, reason=f"规则 UNKNOWN；noul={score:.2f} > θ_verify，weak pass", noul_ms=noul_ms, noul_source=noul_source)
        return _res(rr, score, False, reason=f"规则 UNKNOWN；noul={score:.2f} ≤ θ_verify", noul_ms=noul_ms, noul_source=noul_source)

    # ------------------------------------------------------------------ backward-compatible one-shot API
    def verify(
        self,
        *,
        step: Optional[PlanStep],
        plan: Optional[Plan],
        before: Optional[Observation],
        after: Optional[Observation],
        action: ActionResult,
        candidate: Optional[Candidate] = None,
        typed_text: str = "",
        sent: bool = False,
        noul_score: Optional[float] = None,
        noul_err: str = "",
        noul_provided: bool = False,
        noul_ms: int = 0,
        noul_source: str = "",
    ) -> VerificationResult:
        t0 = time.perf_counter()
        prep = self.prepare(step=step, plan=plan, before=before, after=after, action=action, candidate=candidate,
                            typed_text=typed_text, sent=sent)
        if prep["need_noul"] and not noul_provided:
            t_n = time.perf_counter()
            noul_score, noul_err = self.noul_verifier.check(after, prep["question"], prep["state"])
            noul_ms = int((time.perf_counter() - t_n) * 1000)
            noul_provided = True
            noul_source = "separate"
        res = self.finish(step=step, plan=plan, before=before, after=after, action=action, candidate=candidate,
                          typed_text=typed_text, sent=sent, prepared=prep, noul_score=noul_score, noul_err=noul_err,
                          noul_provided=noul_provided, noul_ms=noul_ms, noul_source=noul_source)
        res.verify_ms = max(res.verify_ms, int((time.perf_counter() - t0) * 1000))
        return res
