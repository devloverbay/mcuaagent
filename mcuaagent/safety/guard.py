"""Deterministic safety guard sitting between decision and execution.

Three outcomes: allow / confirm / block.
- `confirm` is resolved by `confirm_callback` when confirm_mode == "ask" (CLI --confirm);
  otherwise the executor treats it as blocked (evaluation / unattended mode).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

from ..candidates.rank import normalize_text
from ..models import Candidate, Observation, Plan, PlanStep
from ..shortcuts import normalize_combo


@dataclass
class SafetyDecision:
    decision: str = "allow"  # allow | confirm | block
    rule: str = ""
    reason: str = ""

    @property
    def ok(self) -> bool:
        return self.decision == "allow"

    def to_dict(self) -> dict:
        return {"decision": self.decision, "rule": self.rule, "reason": self.reason}


class SafetyGuard:
    def __init__(self, cfg, confirm_callback: Optional[Callable[[SafetyDecision], bool]] = None):
        self.cfg = cfg
        s = cfg.section("safety") if hasattr(cfg, "section") else (cfg.get("safety", {}) if isinstance(cfg, dict) else {})
        self.confirm_mode = str(s.get("confirm_mode", "block"))
        self.confirm_callback = confirm_callback if self.confirm_mode == "ask" else None
        self.dangerous_keywords = [str(k) for k in (s.get("dangerous_keywords") or [])]
        self.send_keywords = [str(k) for k in (s.get("send_keywords") or ["发送", "Send", "send"])]
        self.sensitive_patterns = [str(k).lower() for k in (s.get("sensitive_text_patterns") or ["密码", "password", "验证码", "信用卡"])]
        self.allowed_contacts = [str(x).strip() for x in (s.get("allowed_contacts") or []) if str(x).strip()]
        self.blocked_apps = [str(x).strip() for x in (s.get("blocked_apps") or []) if str(x).strip()]
        self.dangerous_shortcuts = [normalize_combo(str(x)) for x in (s.get("dangerous_shortcuts") or []) if str(x).strip()]
        self.max_text_len = int(s.get("max_text_len", 2000))
        self.send_rate_limit_s = float(s.get("send_rate_limit_s", 10.0))
        self._last_send: dict[str, float] = {}

    # ------------------------------------------------------------- helpers
    def _is_send_label(self, text: str) -> bool:
        norm = normalize_text(text)
        if not norm:
            return False
        for k in self.send_keywords:
            nk = normalize_text(k)
            if nk and (norm == nk or norm.startswith(nk + "消息") or norm.startswith(nk)):
                return True
        return False

    def _context_text(self, plan: Optional[Plan], step: Optional[PlanStep], obs: Optional[Observation]) -> str:
        parts = []
        if plan is not None:
            parts.append(plan.goal or "")
        if step is not None:
            parts.append(step.instruction or "")
            parts.append(step.text_intent or "")
        if obs is not None and obs.window is not None:
            parts.append(obs.window.title or "")
        return " ".join(parts)

    def _contact_for(self, context: str) -> Optional[str]:
        for c in self.allowed_contacts:
            if c and c in context:
                return c
        return None

    def _send_contact(self, plan: Optional[Plan], step: Optional[PlanStep], obs: Optional[Observation]) -> Optional[str]:
        """Recipient check: when the current window has a title, the whitelisted contact MUST be in it.

        This prevents the "task says 张三 but the open chat window is 李四" mistake; only if the window
        title is empty do we fall back to the plan/step text.
        """
        title = ""
        if obs is not None and obs.window is not None:
            title = obs.window.title or ""
        if title.strip():
            return self._contact_for(title)
        return self._contact_for(self._context_text(plan, step, obs))

    # ------------------------------------------------------------- checks
    def check_send(self, plan: Optional[Plan], step: Optional[PlanStep], obs: Optional[Observation]) -> SafetyDecision:
        if not self.allowed_contacts:
            return SafetyDecision("block", "send_no_whitelist", "未配置允许发送的联系人（safety.allowed_contacts / MCUAAGENT_ALLOWED_CONTACTS）")
        contact = self._send_contact(plan, step, obs)
        if contact is None:
            return SafetyDecision("block", "send_recipient_not_whitelisted", f"当前聊天窗口标题不包含白名单联系人 {self.allowed_contacts}")
        last = self._last_send.get(contact)
        if last is not None and (time.time() - last) < self.send_rate_limit_s:
            return SafetyDecision("block", "send_rate_limit", f"对「{contact}」的发送过于频繁（{self.send_rate_limit_s:.0f}s 内不重复发送）")
        return SafetyDecision("allow", f"send_whitelisted:{contact}", f"白名单联系人：{contact}")

    def note_sent(self, plan: Optional[Plan], step: Optional[PlanStep], obs: Optional[Observation]) -> None:
        contact = self._send_contact(plan, step, obs)
        if contact:
            self._last_send[contact] = time.time()

    def check_text(self, text: str, step: Optional[PlanStep] = None, plan: Optional[Plan] = None, obs: Optional[Observation] = None) -> SafetyDecision:
        t = text or ""
        if not t.strip():
            return SafetyDecision("block", "empty_text", "要输入的文字为空")
        if len(t) > self.max_text_len:
            return SafetyDecision("block", "text_too_long", f"要输入的文字过长（{len(t)} > {self.max_text_len}）")
        low = t.lower()
        for p in self.sensitive_patterns:
            if p and p in low:
                return SafetyDecision("confirm", "sensitive_text", f"要输入的文字疑似包含敏感内容（{p}）")
        return SafetyDecision("allow", "", "")

    def check_choice(self, candidate: Candidate, step: Optional[PlanStep], plan: Optional[Plan], obs: Optional[Observation]) -> SafetyDecision:
        text = (candidate.text or "").strip()
        norm = normalize_text(text)
        if getattr(candidate, "source", "") in ("grid", "vision", "draw"):
            # A grid/vision point has no label (it is a pixel coordinate found on the screenshot), so its text is
            # neutral. Judge the risk from the subgoal instead: send-type steps go through the whitelist,
            # dangerous keywords in the instruction require confirmation — otherwise a point click bypasses safety.
            instr = (getattr(step, "instruction", "") or "") if step is not None else ""
            hint = (getattr(step, "action_hint", "") or "") if step is not None else ""
            ninstr = normalize_text(instr)
            if hint in ("send", "type_and_send"):
                return self.check_send(plan, step, obs)
            for kw in self.send_keywords:
                nk = normalize_text(kw)
                if nk and nk in ninstr:
                    return self.check_send(plan, step, obs)
            for kw in self.dangerous_keywords:
                nk = normalize_text(kw)
                if nk and nk in ninstr:
                    return SafetyDecision("confirm", f"danger_keyword:{kw}",
                                          f"子目标「{instr[:30]}」命中危险动作关键词「{kw}」，视觉定位点击需要确认")
            return SafetyDecision("allow", "", "")
        for kw in self.dangerous_keywords:
            nk = normalize_text(kw)
            if nk and nk in norm:
                return SafetyDecision("confirm", f"danger_keyword:{kw}", f"候选「{text[:30]}」命中危险动作关键词「{kw}」，需要确认")
        if self._is_send_label(text):
            return self.check_send(plan, step, obs)
        return SafetyDecision("allow", "", "")

    def check_open_app(self, target: str) -> SafetyDecision:
        t = (target or "").strip().lower()
        for b in self.blocked_apps:
            if b.lower() and (b.lower() == t or b.lower() in t):
                return SafetyDecision("block", "blocked_app", f"应用「{target}」在禁止列表中")
        return SafetyDecision("allow", "", "")

    def check_shortcut(self, combo: str, step: Optional[PlanStep] = None, plan: Optional[Plan] = None,
                       obs: Optional[Observation] = None) -> SafetyDecision:
        """Safety check for a keyboard-shortcut candidate (key_*): dangerous shortcuts need confirmation,
        Return on a send step goes through the send whitelist/rate-limit check."""
        norm = normalize_combo(combo)
        if norm in self.dangerous_shortcuts:
            return SafetyDecision("confirm", f"danger_shortcut:{norm}", f"快捷键 {norm} 可能退出应用 / 删除内容，需要确认")
        return self.check_key(norm, step, plan, obs)

    def check_key(self, combo: str, step: Optional[PlanStep], plan: Optional[Plan], obs: Optional[Observation]) -> SafetyDecision:
        key = (combo or "").strip().lower()
        if key in ("return", "enter") and step is not None and step.action_hint in ("type_and_send", "send"):
            return self.check_send(plan, step, obs)
        return SafetyDecision("allow", "", "")

    def is_high_risk_step(self, step: Optional[PlanStep]) -> bool:
        if step is None:
            return False
        if step.action_hint in ("type_and_send", "send"):
            return True
        instr = step.instruction or ""
        for kw in self.dangerous_keywords + self.send_keywords:
            if kw and kw.lower() in instr.lower():
                return True
        return False
