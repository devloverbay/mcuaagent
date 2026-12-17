"""Async API clients for the Hint Pipeline architecture.

Three separated roles:
  - Planner API (existing LLMPlanner; start / replan only)
  - Predictor API (`PredictorAPIClient`): goal + plan + executed + screenshot -> structured hint TEXT only
    (never coordinates) + step_index/task_complete/needs_replan/prev_step_ok
  - 执行 API (`ExecutionAPIClient`): only hint + one screenshot (+ brief previous attempts) -> action + norm1000 point
    (no task/plan/history; used for pure coordinate clicks; separate endpoint/model & async HTTP client)

Both clients are async (`httpx.AsyncClient`) with independent endpoints/models/keys (`hint_pipeline.predictor.*`,
`hint_pipeline.execution.*`; empty falls back to `llm.*`). No control tree / OCR / candidate list is sent.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, Optional

import httpx

from .client_2b import _maybe_json

ACTION_ALIASES = {
    "left_click": "click", "mouse_click": "click", "tap": "click",
    "right": "right_click", "right_click": "right_click", "右键": "right_click",
    "double": "double_click", "double_click": "double_click", "doubleclick": "double_click", "双击": "double_click",
    "input": "type", "type_text": "type", "type": "type", "输入": "type",
    "type_enter": "type_and_enter", "enter": "type_and_enter", "type_and_enter": "type_and_enter",
    "send": "type_and_send", "type_and_send": "type_and_send", "submit": "type_and_send",
    "press": "key", "press_key": "key", "shortcut": "key", "key": "key", "hotkey": "key",
    "open": "open_app", "open_app": "open_app", "launch": "open_app", "app": "open_app",
    "scroll": "scroll", "swipe": "scroll",
    "wait": "wait", "sleep": "wait", "delay": "wait", "等待": "wait", "noop": "wait", "none": "wait",
}
ALLOWED_HINT_ACTIONS = {"click", "right_click", "double_click", "type", "type_and_enter", "type_and_send",
                        "key", "open_app", "scroll", "wait"}
NEED_POINT_ACTIONS = {"click", "right_click", "double_click", "type", "type_and_enter", "type_and_send"}
_KEY_RE = re.compile(r"^(?:[A-Za-z0-9_+\-`'\[\]\\;,./ ]|tab|return|enter|escape|esc|space|delete|backspace|up|down|left|right|home|end|pageup|pagedown|f(?:[1-9]|1[0-2]))+$", re.I)


def normalize_action(v: Any, default: str = "click") -> str:
    s = str(v or "").strip().lower().replace(" ", "_").replace("-", "_")
    if s in ACTION_ALIASES:
        return ACTION_ALIASES[s]
    return default


def _clamp(v: Any, lo: float = 0.0, hi: float = 1000.0) -> float:
    try:
        return max(lo, min(hi, float(v)))
    except (TypeError, ValueError):
        return lo


def _opt01(v: Any, default: float = 0.5) -> float:
    try:
        return max(0.0, min(1.0, float(v)))
    except (TypeError, ValueError):
        return default


class HintAPIError(Exception):
    pass


class _AsyncRoleClient:
    """Small async OpenAI-compatible chat/completions JSON client (one AsyncClient per role)."""

    def __init__(self, cfg, prefix: str, *, transport: Optional[httpx.AsyncBaseTransport] = None):
        get = cfg.get if hasattr(cfg, "get") else (lambda k, d=None: d)
        self.prefix = prefix
        self.cfg = cfg
        self.base_url = str(get(f"{prefix}.base_url", "") or get("llm.base_url", "") or "").rstrip("/")
        self.api_key = str(get(f"{prefix}.api_key", "") or get("llm.api_key", "") or "")
        self.model = str(get(f"{prefix}.model", "") or get("llm.model", "") or "")
        self.reasoning_effort = str(get(f"{prefix}.reasoning_effort", "none") or "").strip()
        self.max_tokens = int(get(f"{prefix}.max_tokens", 700) or 700)
        self.timeout_s = float(get(f"{prefix}.timeout_s", 60.0) or 60.0)
        self.temperature = 0.0
        self._transport = transport
        self._client: Optional[httpx.AsyncClient] = None

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout_s, connect=5.0), transport=self._transport,
            )
        return self._client

    async def aclose(self) -> None:
        c = self._client
        self._client = None
        if c is not None:
            try:
                await c.aclose()
            except Exception:
                pass

    def _endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return self.base_url + "/chat/completions"

    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    async def _chat_json(self, system: str, user_text: str, image_data_url: Optional[str] = None,
                         max_tokens: Optional[int] = None) -> dict:
        if not (self.base_url and self.model):
            raise HintAPIError(f"{self.prefix} 未配置（需要 llm.base_url/llm.model 或 {self.prefix}.*）")
        content: Any
        if image_data_url:
            content = [{"type": "text", "text": user_text},
                       {"type": "image_url", "image_url": {"url": image_data_url}}]
        else:
            content = user_text
        messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
        payload: dict[str, Any] = {
            "model": self.model, "messages": messages, "temperature": self.temperature,
            "max_tokens": int(max_tokens or self.max_tokens), "response_format": {"type": "json_object"},
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        fixes = 0
        last_err = ""
        for attempt in range(3):
            try:
                r = await self._http().post(self._endpoint(), json=payload, headers=self._headers())
            except httpx.TimeoutException:
                last_err = f"timeout {self.timeout_s}s"
                continue
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
                continue
            if r.status_code == 400:
                body = r.text or ""
                fixed = False
                if "response_format" in payload and "response_format" in body:
                    payload.pop("response_format", None); fixed = True
                if "reasoning_effort" in payload and "reasoning_effort" in body:
                    payload.pop("reasoning_effort", None); fixed = True
                if fixed and fixes < 2:
                    fixes += 1
                    continue
                last_err = f"HTTP 400: {body[:200]}"
                break
            if r.status_code == 429 or r.status_code >= 500:
                last_err = f"HTTP {r.status_code}: {r.text[:160]}"
                continue
            if r.status_code >= 400:
                last_err = f"HTTP {r.status_code}: {r.text[:200]}"
                break
            data = r.json()
            choices = data.get("choices") or []
            text = (choices[0].get("message") or {}).get("content", "") if choices else ""
            if isinstance(text, list):
                text = "".join(str(p.get("text", "")) for p in text if isinstance(p, dict))
            parsed = _maybe_json(str(text or ""))
            if isinstance(parsed, dict):
                return parsed
            raise HintAPIError(f"输出不是合法 JSON 对象: {str(text)[:160]}")
        raise HintAPIError(last_err or "API 请求失败")


# --------------------------------------------------------------------------- Predictor API
class PredictorAPIClient(_AsyncRoleClient):
    def __init__(self, cfg, *, transport: Optional[httpx.AsyncBaseTransport] = None):
        super().__init__(cfg, "hint_pipeline.predictor", transport=transport)

    async def predict(self, *, task: str, plan_dict: dict, cursor: int, executed: list[dict],
                      image_data_url: Optional[str], previous_failure: Optional[dict] = None,
                      max_attempts: int = 2, speculative: bool = False) -> dict:
        steps = plan_dict.get("steps") or []
        lines = [
            f"用户任务：{task}",
            f"任务目标：{plan_dict.get('goal', '')}",
            "计划步骤（step_index 从 0 开始）：",
        ]
        for i, s in enumerate(steps):
            mark = "  <-- 当前 cursor" if i == cursor else ""
            lines.append(f"{i}. [{s.get('action_hint')}{', need_text' if s.get('need_text') else ''}] {s.get('instruction')}{mark}")
        lines.append(f"当前 cursor={cursor}（0-based；cursor>=步骤数表示所有计划步骤都已执行，进入完成检查）")
        lines.append("完成条件 done_rule：" + json.dumps(plan_dict.get("done_rule") or {}, ensure_ascii=False)[:600])
        lines.append("已经执行了什么（结构化记录）：" + json.dumps(executed[-12:], ensure_ascii=False)[:5000])
        if previous_failure:
            lines.append("最近一次失败/未生效的情况：" + json.dumps(previous_failure, ensure_ascii=False)[:1200])
        lines.append(
            "只输出一个合法 JSON 对象，schema：\n"
            '{"step_index":0-based的计划步骤下标（或 len(steps) 表示计划步骤已全部完成）,'
            '"task_complete":false,"needs_replan":false,"prev_step_ok":true,"reason":"简短原因",'
            '"hint":null 或 {"action":"click|right_click|double_click|type|type_and_enter|type_and_send|key|open_app|scroll|wait",'
            '"target":"目标控件的可见文字/位置/外观描述","context":"补充上下文/消歧",'
            '"done_when":"做完这一步预期看到的界面变化","text":"输入文字（仅type类）","keys":"快捷键（仅key）",'
            '"dy":0,"dx":0,"wait_ms":500到3000,"confidence":0.0到1.0}}\n'
            "规则：\n"
            "- 你是 Predictor，只输出关键动作提示，绝对不要输出任何像素/坐标数值；\n"
            "- 如果当前截图已经满足任务目标（或所有计划步骤完成且目标达成），task_complete=true 且 hint=null，step_index=len(steps)；task_complete 前必须逐项核对用户任务与 done_rule：任务要求打开的具体网址/域名/文件名/数字/文字必须与截图中实际显示完全一致（例如 example.com ≠ example.org，页面标题/内容相似不算完成）；最近步骤执行失败、未确认生效或仍有遮挡弹窗时不要判定完成；本地还会用 done_rule 校验，未满足会被打回；\n"
            "- 如果截图与计划明显不符/当前步骤无法推进/需要改计划，needs_replan=true 且 hint=null；\n"
            "- 其余情况必须给 hint：上一步已生效但页面正在加载/动画/等待响应，或需要稍等再看结果，给 action=wait, wait_ms=500到3000, target 写「等待…加载」；不要既不完成也不重规划又不给 hint；\n"
            "- 每次只给一个下一步关键动作 hint；已成功执行过的动作不要重复；失败尝试要换目标描述或策略；\n"
            "- 需要打开/切到某应用时给 action=open_app, target=应用名（不用 hint 坐标）；纯快捷键用 action=key, keys 必须是合法组合键如 cmd+s / cmd+l / return / escape / space / tab / down（不能写「Safari 当前标签页」之类描述）；\n"
            "- 输入文字用 type/type_and_enter/type_and_send，target 描述输入框，text 给最终文字（表格数据用 \\t 分列、\\n 分行，单元格只写纯值）；"
            "type_and_send 仅用于聊天/邮件发送，地址栏/搜索/文件名用 type_and_enter 或 type；\n"
            "- 点击选项/按钮时 target 必须描述真正可点击的控件本身（例如「题目下方请选择：A 小按钮」），不要把纯展示文字当按钮；\n"
            "- prev_step_ok：结合截图判断 executed 最后一条是否真的生效；若 type_and_enter 后地址栏/窗口标题已变化、出现加载进度条，说明已生效（应给 wait 或下一步），"
            "不要因为页面还空白就判定未生效并重复输入；小字看不清时优先看地址栏变化/进度条/窗口标题。"
        )
        if speculative:
            lines.insert(0, "【超前预测模式】当前截图是上一条 hint 执行前的旧画面，executed 最后一条是“假设它刚刚成功”的虚拟记录。")
            lines.append(
                "【超前预测模式规则】\n"
                "- 不要因为截图还没显示上一步变化就否定 executed 最后一条、不要重复刚完成的动作，也不要给 prev_step_ok=false；\n"
                "- 请依据任务、计划步骤、当前画面以及刚完成 hint 的 done_when，直接预测“下一步”最关键的一个 hint（如果按计划当前步骤已全部结束，可预测进入完成检查后的下一步；若真的无事可做给 action=wait 或 hint=null）；\n"
                "- 你的 task_complete/needs_replan 在超前模式下不会被直接采纳，真实执行成功后系统会用最新截图重新判定；\n"
                "- 尽量让 target 描述在预期新画面上稳定可定位的控件/区域，便于执行 API 在新截图上找到纯坐标。"
            )
        system = "你是 MCUAAgent 的 Predictor（预测+校验大脑）。你只看目标/计划/已执行记录/当前截图，输出结构化 hint JSON，不给坐标。"
        data = await self._chat_json(system, "\n".join(lines), image_data_url, max_tokens=self.max_tokens)
        return parse_predictor_reply(data, n_steps=len(steps), fallback_cursor=cursor)


def parse_predictor_reply(data: Any, *, n_steps: int, fallback_cursor: int = 0) -> dict:
    if not isinstance(data, dict):
        return {"ok": False, "error": "Predictor 响应不是 JSON 对象", "raw": str(data)[:300]}
    raw_hint = data.get("hint")
    if isinstance(raw_hint, str) and raw_hint.strip():
        raw_hint = {"action": "click", "target": raw_hint.strip()}
    if isinstance(raw_hint, str) and not raw_hint.strip():
        raw_hint = None
    hint = None
    invalid_hint = ""
    if isinstance(raw_hint, dict):
        action = normalize_action(raw_hint.get("action") or raw_hint.get("type") or "click")
        target = str(raw_hint.get("target") or raw_hint.get("target_text") or raw_hint.get("text_target") or "").strip()
        text = str(raw_hint.get("text") or raw_hint.get("input_text") or "")
        keys = str(raw_hint.get("keys") or raw_hint.get("key") or raw_hint.get("shortcut") or "").strip()
        hint = {
            "action": action,
            "target": target[:300],
            "context": str(raw_hint.get("context") or raw_hint.get("location") or "").strip()[:240],
            "done_when": str(raw_hint.get("done_when") or raw_hint.get("expect") or "").strip()[:240],
            "text": text[:2000],
            "keys": keys[:80],
            "confidence": _opt01(raw_hint.get("confidence"), 0.7),
        }
        for k in ("dy", "dx", "duration_s", "speed", "wait_ms"):
            v = raw_hint.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                hint[k] = float(v)
        if action == "open_app" and not hint["target"]:
            hint["target"] = str(raw_hint.get("app_target") or raw_hint.get("app") or "").strip()[:120]
        if action == "wait":
            hint["wait_ms"] = max(200.0, min(5000.0, float(hint.get("wait_ms", data.get("wait_ms", 800)) or 800)))
        if action == "key":
            if not hint["keys"] and hint["target"]:
                hint["keys"] = hint["target"].strip()
            if not hint["keys"] or len(hint["keys"]) > 40 or not _KEY_RE.match(hint["keys"]):
                invalid_hint = f"key hint 的 keys 不是合法组合键: {hint['keys']!r}（应如 cmd+s / return / escape）"
                hint = None
    # normalize step_index; accept step_id-style or cursor keys
    si = data.get("step_index", data.get("step", data.get("cursor")))
    try:
        step_index = int(si)
    except (TypeError, ValueError):
        step_index = fallback_cursor
    step_index = max(0, min(max(0, n_steps), step_index))
    out = {
        "ok": True,
        "step_index": step_index,
        "task_complete": bool(data.get("task_complete", data.get("done", False))),
        "needs_replan": bool(data.get("needs_replan", data.get("replan", False))),
        "prev_step_ok": data.get("prev_step_ok"),
        "prev_step_note": str(data.get("prev_step_note") or "")[:200],
        "reason": str(data.get("reason") or "")[:240],
        "hint": hint,
        "invalid_hint": invalid_hint,
    }
    if out["task_complete"]:
        out["hint"] = None
    return out


# --------------------------------------------------------------------------- 执行 API (pure visual action locator)
class ExecutionAPIClient(_AsyncRoleClient):
    def __init__(self, cfg, *, transport: Optional[httpx.AsyncBaseTransport] = None):
        super().__init__(cfg, "hint_pipeline.execution", transport=transport)

    async def execute(self, hint: dict, image_data_url: str, previous_attempts: Optional[list[dict]] = None) -> dict:
        h = hint or {}
        lines = [
            "动作提示 hint（JSON）：" + json.dumps(h, ensure_ascii=False)[:1500],
            "上一两次尝试记录（若无则为空）：" + json.dumps((previous_attempts or [])[-2:], ensure_ascii=False)[:1200],
            "你只负责在当前截图中定位 hint 描述的可操作目标，并给出执行这个动作的最终坐标（norm1000，相对整张图："
            "x 0 最左→1000 最右，y 0 最上→1000 最下）。你不需要知道任务目标或计划。",
            "规则：\n"
            "- target 应是真正可点击的按钮/图标/输入框/选项控件；如果文字只是展示文本，找它旁边或下方实际可点的按钮/单选框；\n"
            "- action=click/right_click/double_click/type/type_and_enter/type_and_send 时 point_norm 必须给出点击/输入框中心；"
            "并尽量给 bbox_norm=[x,y,w,h]（目标区域，用于图片变化校验 ROI）；\n"
            "- action=key/open_app/scroll 不需要坐标：point_norm=null, bbox_norm=null；\n"
            "- 如果上次尝试 no_change/点偏，换更准确的点或正确控件，不要原样重复同一点；\n"
            "- 找不到目标 status=not_found；多个相似无法确定 status=ambiguous；不要瞎给坐标；\n"
            "- 只输出 JSON：{\"status\":\"action|not_found|ambiguous|failed\",\"action\":\"...\","
            "\"point_norm\":[x,y]或null,\"bbox_norm\":[x,y,w,h]或null,\"target_found\":true,"
            "\"confidence\":0.0到1.0,\"reason\":\"简短原因\"}"
        ]
        system = "你是 MCUAAgent 的执行 API（纯视觉定位/动作执行器）。只看 hint + 一张当前截图（+简短尝试记录），只输出 JSON。"
        data = await self._chat_json(system, "\n".join(lines), image_data_url, max_tokens=self.max_tokens)
        return parse_execution_reply(data, hint=h)


def parse_execution_reply(data: Any, *, hint: Optional[dict] = None) -> dict:
    hint = hint or {}
    if not isinstance(data, dict):
        return {"ok": False, "status": "failed", "error": "执行 API 响应不是 JSON 对象", "reason": str(data)[:200]}
    status = str(data.get("status") or "action").strip().lower()
    if status not in ("action", "not_found", "ambiguous", "failed"):
        status = "action" if data.get("target_found", True) else "failed"
    action = normalize_action(data.get("action") or hint.get("action") or "click")
    point = data.get("point_norm", data.get("point"))
    pt = None
    if isinstance(point, (list, tuple)) and len(point) >= 2:
        try:
            pt = [_clamp(point[0]), _clamp(point[1])]
        except Exception:
            pt = None
    bbox = data.get("bbox_norm", data.get("bbox"))
    bb = None
    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        try:
            x = _clamp(bbox[0]); y = _clamp(bbox[1])
            w = _clamp(bbox[2], 0.0, 1000.0 - x); h = _clamp(bbox[3], 0.0, 1000.0 - y)
            if w > 0 and h > 0:
                bb = [x, y, w, h]
        except Exception:
            bb = None
    out = {
        "ok": status == "action",
        "status": status, "action": action, "point_norm": pt, "bbox_norm": bb,
        "target_found": bool(data.get("target_found", status == "action")),
        "confidence": _opt01(data.get("confidence"), 0.6),
        "reason": str(data.get("reason") or "")[:240],
        "raw": data,
    }
    if status == "action" and action in NEED_POINT_ACTIONS and pt is None:
        out["ok"] = False
        out["status"] = "failed"
        out["reason"] = out["reason"] or "缺少 point_norm"
    return out
