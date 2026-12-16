"""Failure attribution labels (online approximation of 流程图 F6)."""
from __future__ import annotations

from typing import Optional

from ..models import ActionResult, RuleResult, VerificationResult

LABELS = (
    "OBS_PERMISSION", "OBS_ERROR", "CAND_MISS", "DECISION_WRONG", "EXEC_FAIL",
    "VERIFY_WRONG", "PLAN_WRONG", "SAFETY_BLOCKED", "ENV", "TIMEOUT",
)


class FailureAttributor:
    def attribute(
        self,
        *,
        action: Optional[ActionResult] = None,
        rule_result: Optional[RuleResult] = None,
        verification: Optional[VerificationResult] = None,
        route_source: str = "",
        error: str = "",
    ) -> str:
        if action is None:
            return "PLAN_WRONG"
        if action.result == "blocked":
            return "SAFETY_BLOCKED"
        if action.result == "failed":
            e = (action.error or error or "").lower()
            if any(k in e for k in ("permission", "权限", "window_not_found", "无窗口", "no_window", "屏幕")):
                return "OBS_PERMISSION"
            if any(k in e for k in ("occluded", "window_bounds_changed", "no_geometry", "timeout", "超时")):
                return "EXEC_FAIL"
            return "EXEC_FAIL"
        # action executed but verification failed
        if verification is not None and verification.rule is not None and verification.rule.status == "FAIL":
            return "EXEC_FAIL"
        if verification is not None and verification.rule is not None and verification.rule.status == "UNKNOWN":
            return "EXEC_FAIL"
        if rule_result is not None and rule_result.status == "PASS":
            # rules passed yet overall failed can only be strict_and noul dissent
            return "VERIFY_WRONG"
        if route_source in ("llm_pick",):
            return "DECISION_WRONG"
        if route_source in ("llm_replan",):
            return "PLAN_WRONG"
        return "EXEC_FAIL"
