"""Deterministic user-facing feedback helpers: clarification questions and failure explanations.

No extra LLM call is made here: both are concise, latency-free explanations built from the planner question
fields or from a task's existing failure attribution/reason/last-action context. Technical details remain in
logs/trace; these strings are intended for the HUD AI bubble and CLI summary.
"""
from __future__ import annotations

import re
from typing import Any, Optional


def format_clarification(question: Any, options: Any = None) -> str:
    """Format a planner clarification question (+ optional choices) for the AI bubble/CLI."""
    q = " ".join(str(question or "").split()).strip()
    if not q:
        q = "请补充更具体的任务信息（例如目标应用、操作对象或期望结果）。"
    opts: list[str] = []
    if isinstance(options, (list, tuple)):
        for x in options:
            if isinstance(x, dict):
                t = str(x.get("label") or x.get("text") or x.get("value") or "").strip()
            else:
                t = str(x or "").strip()
            if t and t not in opts:
                opts.append(t[:60])
    if opts and not any(o in q for o in opts):
        q = f"{q}（可选：{'；'.join(opts[:4])}）"
    return q[:320]


def _short(text: Any, limit: int = 90) -> str:
    s = " ".join(str(text or "").split()).strip()
    s = s.replace("task_complete:", "").strip()
    s = re.sub(r"[{}]+", " ", s)
    s = " ".join(s.split())
    if len(s) > limit:
        s = s[: max(1, limit - 1)].rstrip("，,。.;；:：") + "…"
    return s


def _clip(text: str, limit: int = 260) -> str:
    s = " ".join(str(text or "").split()).strip()
    if len(s) > limit:
        s = s[: max(1, limit - 1)].rstrip("，,。.;；:：") + "…"
    return s


def _action_phrase(action: str, target: str) -> str:
    act = str(action or "").strip().lower()
    noun = {
        "click": "点击", "right_click": "右键点击", "double_click": "双击",
        "type": "输入", "type_and_enter": "输入并回车", "type_and_send": "输入并发送",
        "key": "按键", "open_app": "打开应用", "scroll": "滚动", "draw": "绘制", "wait": "等待",
    }.get(act, act or "操作")
    return f"{noun}「{target}」" if target else noun


def _humanize_error(text: Any) -> str:
    s = str(text or "").strip()
    low = s.lower()
    if not s:
        return "目标操作没有生效"
    if "no_window_at_point" in low:
        return "点击位置当前没有可用窗口"
    if "occluded_by:" in low:
        m = re.search(r"occluded_by[:：]\s*([^（(,，\s]+)", s)
        return f"目标位置被其他窗口遮挡（{_short(m.group(1) if m else '', 24)}）"
    if "window_not_found" in low:
        return "目标窗口已关闭或不存在"
    if "no_window" in low:
        return "找不到目标窗口"
    if "no_geometry" in low:
        return "目标控件缺少位置信息"
    if "screen_frame_changed" in low:
        return "屏幕分辨率或显示器排列发生变化"
    if "window_bounds_changed" in low:
        return "目标窗口位置/大小发生变化"
    if "no_screen" in low:
        return "无法获取受控显示器"
    if "屏幕录制" in s or "capture" in low or "permission" in low:
        return "缺少屏幕录制权限或无法截图"
    if "绘图失败" in s or "画布" in s:
        return _short(s, 60)
    if "cgevent" in low or "点击失败" in s:
        return "系统未能发送鼠标事件"
    return _short(s, 70) or "未知执行错误"


def explain_failure(*, status: str = "FAILED", detail: str = "", reason: str = "", attribution: str = "",
                    steps_used: int = 0, context: Optional[dict] = None) -> str:
    """Return a concise, user-friendly Chinese explanation for a failed/paused/aborted task.

    Keeps the raw technical reason untouched on TaskResult.reason/logs; this string only explains what went
    wrong and what the user can do next. Always returns <= ~260 chars and never throws.
    """
    try:
        st = str(status or "").strip().upper()
        if st in ("SUCCESS", "NEEDS_INPUT", "DRY_DONE"):
            return ""
        ctx = context if isinstance(context, dict) else {}
        attr = str(attribution or "").strip().upper()
        det = str(detail or "").strip()
        rsn = str(reason or "").strip()
        hint = ctx.get("last_hint") if isinstance(ctx.get("last_hint"), dict) else {}
        act = str(hint.get("action") or ctx.get("last_action") or "").strip().lower()
        target = _short(hint.get("target") or hint.get("text") or "", 36)
        last_err = str(ctx.get("last_error") or ctx.get("last_exec_reason") or "").strip()
        last_verify = ctx.get("last_verify") if isinstance(ctx.get("last_verify"), dict) else {}
        blocked = str(ctx.get("last_safety") or "").strip()
        low = " ".join([det, rsn, last_err, blocked]).lower()

        if st == "ABORTED":
            return "任务已按你的操作停止，后续动作没有继续执行。"
        if st == "PAUSED":
            core = ""
            if any(k in low for k in ("402", "insufficient", "余额", "额度")):
                core = "模型服务余额不足/额度受限"
            elif any(k in low for k in ("timeout", "timed out", "超时", "connection", "connect", "网络")):
                core = "模型服务请求超时或网络不可用"
            elif any(k in low for k in ("permission", "权限", "屏幕录制", "辅助功能")):
                core = "缺少屏幕录制/辅助功能权限"
            else:
                core = _short(rsn or det, 70) or "模型服务或所需权限暂时不可用"
            return _clip(f"任务已暂停：{core}。恢复网络/额度或完成授权后可以重新发起。")

        # ---- safety guard blocks
        if attr == "SAFETY_BLOCKED" or "safety_blocked" in low or "danger_keyword" in low or "安全策略" in det + rsn:
            m = re.search(r"danger_keyword[:：]\s*([^\s（(),，]+)", rsn + " " + last_err)
            if m:
                return _clip(
                    f"动作被安全策略拦截：涉及高风险关键词「{_short(m.group(1), 12)}」，没有执行。"
                    "确认安全后可调整安全规则（或使用确认模式）后重试。"
                )
            if any(k in low for k in ("白名单", "allowed_contacts", "send_rate", "发送白名单")):
                return _clip(
                    "发送类动作被安全白名单拦截，消息没有发出。请先在 .env（MCUAAGENT_ALLOWED_CONTACTS）"
                    "或 safety.allowed_contacts 添加允许的联系人后重试。"
                )
            if any(k in low for k in ("blocked_app", "禁止列表", "blocked")):
                return _clip("动作被安全规则拦截，没有执行；目标应用或动作类型当前被禁止。")
            return _clip(f"动作被安全策略拦截，没有执行。{_short(rsn or det, 80)}")

        # ---- model / network / permissions
        if any(k in low for k in ("402", "insufficient_balance", "insufficient balance", "余额不足", "额度受限")):
            return _clip("模型服务返回余额不足/额度受限（HTTP 402），任务无法继续。请检查 API 账户余额或更换密钥后重试。")
        if any(k in low for k in ("401", "403", "unauthorized", "invalid api", "api key", "鉴权")):
            return _clip("模型服务鉴权失败（API Key 无效或权限不足），任务未能继续。请检查模型密钥与服务地址后重试。")
        if any(k in low for k in ("permission", "tcc", "屏幕录制", "辅助功能", "屏幕捕获", "无法截图", "截屏失败")):
            return _clip("缺少必要的系统权限（屏幕录制/辅助功能）或无法截图，无法观测和操作界面。请到系统设置授权并重启应用后重试。")
        if any(k in low for k in ("timeout", "timed out", "超时", "connection", "connect", "网络", "empty reply",
                                  "http 5", "service unavailable", "服务不可用")):
            return _clip("模型服务请求超时或无法连接，任务未能继续。请检查网络/服务状态后重试（避免连续重复提交）。")

        # ---- window / occlusion
        if any(k in low for k in ("no_window_at_point", "occluded_by", "occluded", "遮挡")):
            last = f"最后尝试：{_action_phrase(act, target)}。" if target else ""
            return _clip(f"点击位置当前没有可用窗口或被其他窗口遮挡，目标无法操作。{last}请先关闭遮挡窗口或把目标应用切到前台后重试。")
        if any(k in low for k in ("window_not_found", "window_bounds_changed", "screen_frame_changed", "no_screen", "window_frame")):
            return _clip("目标窗口已关闭、移动或缩放（或显示器发生变化），之前定位的位置失效。请保持目标窗口稳定后重试。")

        # ---- step/hint budget/timeout and last action context
        if (attr == "TIMEOUT" or "max_hints" in low or "hints_used" in low or "步数" in det + rsn
                or "超过最大" in det + rsn or "步数预算" in det + rsn):
            m = re.search(r"max_hints=(\d+)", low)
            limit = f"（上限 {m.group(1)} 步）" if m else ""
            prefix = f"任务在 {max(1, int(steps_used or 0))} 步内{limit}没有完成："
            core = ""
            if act == "draw":
                core = f"最后尝试{_action_phrase('draw', target)}，但画布上没有出现预期笔迹（可能已退出绘图模式或画布区域不可用）。"
            elif act:
                core = f"最后尝试「{_action_phrase(act, target)}」，但界面没有出现预期变化。"
            if last_verify.get("reason"):
                core += f"校验结果：{_short(last_verify.get('reason'), 40)}。"
            elif last_err:
                core += f"执行报错：{_humanize_error(last_err)}。"
            return _clip(prefix + core + "建议把任务拆成更小的步骤、提供更明确的窗口/目标描述，或关闭干扰窗口后重试。")

        # ---- verification failure
        if attr == "VERIFY_WRONG" or any(k in low for k in ("校验", "verify", "规则", "未满足", "计划已执行完", "未完成")):
            if last_verify.get("status") == "UNCHANGED" and act:
                core = f"最后尝试「{_action_phrase(act, target)}」后画面没有明显变化。"
            else:
                core = f"{_short(rsn or det, 100) or '界面与预期不一致'}。"
            return _clip(f"动作已执行，但未能确认达到预期结果：{core}可能目标控件不在当前窗口、被遮挡或需要先进入对应页面，请检查后重试。")

        # ---- planner/replan
        if attr == "PLAN_WRONG" or any(k in low for k in ("规划失败", "重规划", "计划为空", "没有子目标")):
            core = _short(rsn or det, 95)
            return _clip(f"任务规划/重规划失败：{core or '当前画面无法拆出可执行步骤'}。可能是描述不够明确或目标界面尚未打开，可以补充信息后重试。")
        if attr == "DECISION_WRONG":
            return _clip(f"决策结果无效：{_short(rsn or det, 95)}。已停止执行以避免误操作，可以重试或把任务拆得更具体。")

        # ---- action execution failure
        if attr == "EXEC_FAIL" or last_err:
            human = _humanize_error(last_err or rsn or det)
            attempt = f"最后尝试「{_action_phrase(act, target)}」没有成功。" if target else ""
            return _clip(f"动作执行失败：{human}。{attempt}请检查目标窗口状态后重试，或把任务拆成更小的步骤。")

        core = _short(rsn or det, 110)
        return _clip(f"任务未完成：{core or '执行过程中出现异常'}。可以重试、补充更明确的说明，或把任务拆成更小的步骤。")
    except Exception:
        try:
            return _short(reason or detail, 160) or "任务未完成，请查看日志或重试。"
        except Exception:
            return "任务未完成，请查看日志或重试。"
