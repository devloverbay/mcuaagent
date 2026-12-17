"""Async API clients for the Hint Pipeline architecture.

Three separated roles:
  - Planner API (existing LLMPlanner; start / replan only)
  - Predictor API (`PredictorAPIClient`): goal + plan + executed + screenshot -> structured hint TEXT only
    (never coordinates) + step_index/task_complete/needs_replan/prev_step_ok
  - 执行 API (`ExecutionAPIClient`): only hint + one screenshot (+ brief previous attempts) -> action + location;
    default mode is MATRIX/grid localization (L1 coarse grid cell -> L2 zoomed crop sub-cell, optional local point
    refinement) instead of raw full-screen coordinate guessing; falls back to norm1000 point mode when grid disabled
    (no task/plan/history; separate endpoint/model & async HTTP client)

Both clients are async (`httpx.AsyncClient`) with independent endpoints/models/keys (`hint_pipeline.predictor.*`,
`hint_pipeline.execution.*`; empty falls back to `llm.*`). No control tree / OCR / candidate list is sent.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, Optional

import httpx
from PIL import Image

from ..mac.capture import data_url_from_pil
from .client_2b import _maybe_json
from .grid import (
    cell_bbox_norm, crop_px, expand_rect_fractions, fit_long_side, grid_ids, grid_index,
    parse_grid_spec, render_choice_grid,
)

ACTION_ALIASES = {
    "click": "click",
    "left_click": "click", "mouse_click": "click", "tap": "click",
    "right": "right_click", "right_click": "right_click", "右键": "right_click",
    "double": "double_click", "double_click": "double_click", "doubleclick": "double_click", "双击": "double_click",
    "input": "type", "type_text": "type", "type": "type", "输入": "type",
    "type_enter": "type_and_enter", "enter": "type_and_enter", "type_and_enter": "type_and_enter",
    "send": "type_and_send", "type_and_send": "type_and_send", "submit": "type_and_send",
    "press": "key", "press_key": "key", "shortcut": "key", "key": "key", "hotkey": "key",
    "open": "open_app", "open_app": "open_app", "launch": "open_app", "app": "open_app",
    "scroll": "scroll", "swipe": "scroll",
    "draw": "draw", "drawing": "draw", "paint": "draw", "绘图": "draw", "画画": "draw",
    "wait": "wait", "sleep": "wait", "delay": "wait", "等待": "wait", "noop": "wait", "none": "wait",
}
ALLOWED_HINT_ACTIONS = {"click", "right_click", "double_click", "type", "type_and_enter", "type_and_send",
                        "key", "open_app", "scroll", "wait", "draw"}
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


def _as_bool(v: Any, default: bool = False) -> bool:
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
                      max_attempts: int = 2, speculative: bool = False,
                      speculative_failure: bool = False) -> dict:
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
            '"hint":null 或 {"action":"click|right_click|double_click|type|type_and_enter|type_and_send|key|open_app|scroll|wait|draw",'
            '"target":"目标控件的可见文字/位置/外观描述","context":"补充上下文/消歧",'
            '"done_when":"做完这一步预期看到的界面变化","text":"输入文字（仅type类）或要画的内容（仅draw类）","keys":"快捷键（仅key）",'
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
            "- 如果当前步骤是 [draw] / 用户要求在画布上画画/绘图/画某物：action=\"draw\"，target 描述画布/绘图区域（如「备忘录空白画布中央」），"
            "text 写要画的具体内容与风格（如「一只简笔画小熊猫」），不要拆成 click/scroll/点击画布，也不要用点击代替绘制；"
            "如果截图里还没进入绘图模式（未出现底部标记/画笔工具栏），先用 click/key hint 打开标记/绘图工具，下一步再给 draw；draw 不需要坐标/keys；\n"
            "- 绘图任务的完成标准（重要）：只要截图中已经出现可辨认、颜色/内容与要求相符的手绘图形，就应判定 task_complete=true 且 hint=null"
            "（step_index=len(steps)），不要因为线条不够完美对称、位置略偏、和已有图形/笔迹有重叠或涂鸦较多就反复要求重画同一个图形；"
            "通常成功画出目标图形后即完成，避免无休止补画；\n"
            "- 绘图失败恢复：若上一条 draw 的 verify 是 UNCHANGED/UNKNOWN 或动作失败，先看截图中底部标记/绘图工具栏是否还在、画布是否仍是绘图模式。"
            "如果工具栏消失/正文出现文本光标（已退出绘图模式），下一步先给 click hint 点击工具栏中的标记/绘图按钮（圆圈内带笔尖的图标）重新进入绘图模式，"
            "不要连续盲目给 draw；如果有弹出菜单/文件对话框/遮罩挡住画布，先给 click（取消/关闭）或 key（escape）关闭它的 hint，再继续画；"
            "不要臆造不确定的应用快捷键（例如 cmd+shift+a 并不是备忘录的标记工具快捷键）；\n"
            "- 绘图颜色/样式核对：画之前先看底部绘图工具栏当前颜色圆点是否已经是目标颜色。若要求红色但当前颜色圆点是白色/其他色，"
            "不要直接假设“已选中红色”去 draw：先给 click hint 点击颜色圆点打开调色板，下一步在调色板里点红色色块，确认颜色圆点变成目标色后再给 draw；"
            "调色板/弹出面板还开着时不要 draw（先选色或点掉面板）；画完后若发现颜色或形状不对，应给具体补救 hint（如重新打开调色板选红色、在空白处重画），"
            "不要重复完全相同的步骤；重画时不要覆盖已有笔迹（先选空白区域），同一内容最多重画 1–2 次，若截图中内容已经清晰可辨认就应 task_complete，"
            "不要在明显辨认不出目标内容时强行判定完成；\n"
            "- 点击选项/按钮时 target 必须描述真正可点击的控件本身（例如「题目下方请选择：A 小按钮」），不要把纯展示文字当按钮；\n"
            "- prev_step_ok：结合截图判断 executed 最后一条是否真的生效；若 type_and_enter 后地址栏/窗口标题已变化、出现加载进度条，说明已生效（应给 wait 或下一步），"
            "不要因为页面还空白就判定未生效并重复输入；小字看不清时优先看地址栏变化/进度条/窗口标题。"
        )
        if speculative:
            if speculative_failure:
                lines.insert(0, "【超前预测·失败分支模式】当前截图是上一条 hint 执行前的旧画面，executed 最后一条是“假设上一条 hint 最终失败（UNCHANGED/动作失败）”的虚拟记录。")
                lines.append(
                    "【超前预测·失败分支规则】\n"
                    "- 上一条 hint 假设已经失败，不要原样重复同一个动作/同一目标；请根据任务、计划、当前画面给出替代下一步 hint（换目标描述、换控件/快捷键、等待或缩小范围）；\n"
                    "- 不要因为旧截图而判定 task_complete；task_complete/needs_replan 在超前模式下不会被直接采纳，真实失败后系统会用最新截图再确认；\n"
                    "- 尽量让 target 描述在预期新画面上稳定可定位的控件/区域，便于矩阵定位在新截图上找到格子。"
                )
            else:
                lines.insert(0, "【超前预测模式】当前截图是上一条 hint 执行前的旧画面，executed 最后一条是“假设它刚刚成功”的虚拟记录。")
                lines.append(
                    "【超前预测模式规则】\n"
                    "- 不要因为截图还没显示上一步变化就否定 executed 最后一条、不要重复刚完成的动作，也不要给 prev_step_ok=false；\n"
                    "- 请依据任务、计划步骤、当前画面以及刚完成 hint 的 done_when，直接预测“下一步”最关键的一个 hint（如果按计划当前步骤已全部结束，可预测进入完成检查后的下一步；若真的无事可做给 action=wait 或 hint=null）；\n"
                    "- 你的 task_complete/needs_replan 在超前模式下不会被直接采纳，真实执行成功后系统会用最新截图重新判定；\n"
                    "- 尽量让 target 描述在预期新画面上稳定可定位的控件/区域，便于执行 API 在新截图上找到坐标。"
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
        raw_text = raw_hint.get("text")
        if action == "draw":
            raw_text = (raw_hint.get("text") or raw_hint.get("draw") or raw_hint.get("draw_text")
                        or raw_hint.get("content") or raw_hint.get("subject") or "")
        text = str(raw_text or raw_hint.get("input_text") or "")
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
        if action == "draw" and not (hint["text"].strip() or hint["target"].strip() or hint["context"].strip()):
            invalid_hint = "draw hint 缺少要画的内容（text/target/context 至少填一个）"
            hint = None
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
        get = cfg.get if hasattr(cfg, "get") else (lambda k, d=None: d)
        self.grid_enabled = _as_bool(get("hint_pipeline.grid.enabled", False), False)
        self.grid_l1_rows, self.grid_l1_cols = parse_grid_spec(get("hint_pipeline.grid.l1_grid", 8), 8, 144)
        self.grid_l2_rows, self.grid_l2_cols = parse_grid_spec(get("hint_pipeline.grid.l2_grid", 12), 12, 144)
        self.grid_l1_max_side = int(get("hint_pipeline.grid.l1_max_side", 1600) or 1600)
        self.grid_l2_max_side = int(get("hint_pipeline.grid.l2_max_side", 1400) or 1400)
        self.grid_pad_ratio = max(0.0, min(0.8, float(get("hint_pipeline.grid.l2_pad_ratio", 0.25) or 0.25)))
        self.grid_refine_point = _as_bool(get("hint_pipeline.grid.refine_point", True), True)

    async def execute(self, hint: dict, image_data_url: str, previous_attempts: Optional[list[dict]] = None,
                      *, image_pil: Optional[Image.Image] = None) -> dict:
        if self.grid_enabled and image_pil is not None:
            return await self._execute_grid(hint, image_pil, previous_attempts)
        return await self._execute_point(hint, image_data_url, previous_attempts)

    async def _execute_point(self, hint: dict, image_data_url: str,
                             previous_attempts: Optional[list[dict]] = None) -> dict:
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

    async def _execute_grid(self, hint: dict, image_pil: Image.Image,
                            previous_attempts: Optional[list[dict]] = None) -> dict:
        """Coarse-to-fine MATRIX localization: overlay labeled grid cells, let model choose cells instead of
        raw coordinates (DeepSeek is much more accurate at picking a labeled cell than estimating pixels).

        L1: full screenshot with R1×C1 labeled cells (g1_xx) -> grid_cell.
        L2: crop around chosen L1 cell (+padding), upscale, overlay R2×C2 labeled sub-cells (g2_xx) ->
            grid_cell (+ optional point_norm inside the zoomed crop). The click point defaults to the chosen
            L2 cell center; if refine_point is on and the model gives a point inside/near that cell we use it.
        """
        h = hint or {}
        orig = image_pil.convert("RGB")
        orig_w, orig_h = orig.size
        if orig_w < 2 or orig_h < 2:
            return {"ok": False, "status": "failed", "action": normalize_action(h.get("action"), "click"),
                    "error": "截图尺寸无效", "reason": "截图尺寸无效", "grid_used": True}
        try:
            attempts_txt = json.dumps((previous_attempts or [])[-2:], ensure_ascii=False)[:1200]
            base_lines = [
                "动作提示 hint（JSON）：" + json.dumps(h, ensure_ascii=False)[:1500],
                "上一两次尝试记录（若无则为空）：" + attempts_txt,
                "你只负责在当前截图中定位 hint 描述的可操作目标；只需从叠加了编号的矩阵网格中选格，不要输出像素坐标。",
            ]
            # ---------------- L1 coarse grid
            l1_base = fit_long_side(orig, self.grid_l1_max_side, allow_upscale=False)
            l1_img = render_choice_grid(l1_base, self.grid_l1_rows, self.grid_l1_cols, "g1", level="L1")
            ids1 = grid_ids(self.grid_l1_rows, self.grid_l1_cols, "g1")
            rows1, cols1 = self.grid_l1_rows, self.grid_l1_cols
            lines1 = base_lines + [
                f"图片是当前屏幕整屏截图，已叠加 {rows1} 行 {cols1} 列粗网格，每格左上角标注编号 g1_00…"
                f"（编号 = 行号×{cols1} + 列号，行号/列号从 0 开始；例如第 2 行第 3 列是 g1_{1 * cols1 + 2:02d}）。",
                "规则：\n"
                "- 选择 hint 目标真正可点击控件/输入框/图标/选项所在的格子；如果文字只是展示文本，选它旁边或下方实际控件；\n"
                "- 找不到目标 status=not_found；多个相似无法确定 status=ambiguous；不要瞎选；\n"
                "- status=action 时 grid_cell 必填（如 g1_23）；不要输出 point/坐标；\n"
                "- 只输出 JSON：{\"status\":\"action|not_found|ambiguous|failed\",\"action\":\"...\","
                "\"grid_cell\":\"g1_xx\",\"confidence\":0.0到1.0,\"reason\":\"简短原因\"}",
            ]
            system = "你是 MCUAAgent 的执行 API（矩阵网格定位器）。只看 hint + 一张标注了编号网格的截图，选包含目标的格子，只输出 JSON。"
            data1 = await self._chat_json(system, "\n".join(lines1), data_url_from_pil(l1_img), max_tokens=self.max_tokens)
            r1 = parse_grid_choice_reply(data1, hint=h, valid_ids=ids1)
            if not r1["ok"]:
                return {"ok": False, "status": r1["status"], "action": r1["action"], "confidence": r1["confidence"],
                        "reason": r1["reason"][:240], "target_found": False, "grid_used": True,
                        "grid_chain": r1["grid_cell"] or "", "raw": {"L1": data1}}
            cell1 = r1["grid_cell"]
            idx1 = grid_index(cell1)
            rr1, cc1 = divmod(idx1, cols1)
            fx0, fy0 = cc1 / cols1, rr1 / rows1
            fw, fh = 1.0 / cols1, 1.0 / rows1
            rect2 = expand_rect_fractions(fx0, fy0, fw, fh, self.grid_pad_ratio, orig_w, orig_h)
            x0, y0, x1, y1 = rect2
            crop2 = crop_px(orig, rect2)
            l2_base = fit_long_side(crop2, self.grid_l2_max_side, allow_upscale=True)
            l2_img = render_choice_grid(l2_base, self.grid_l2_rows, self.grid_l2_cols, "g2", level="L2")
            ids2 = grid_ids(self.grid_l2_rows, self.grid_l2_cols, "g2")
            rows2, cols2 = self.grid_l2_rows, self.grid_l2_cols
            lines2 = base_lines + [
                f"这是同一个任务/同一个 hint 的局部放大图（不是新任务）：它从整屏粗网格 {cell1} 区域裁出，"
                f"并向外多保留 {round(self.grid_pad_ratio * 100)}% 余量后放大到长边约 {max(l2_img.size)}px。",
                f"图上叠加了 {rows2} 行 {cols2} 列子网格，每格左上角标注编号（如 {ids2[0]}…{ids2[-1]}；"
                f"编号 = 行号×{cols2} + 列号；仅在这张放大图内有效）。",
                "请选择目标控件/点击点所在的子格；找不到目标（例如目标被裁掉/不在图内）status=not_found，不要猜。",
                "注意区分相邻的小图标（例如 macOS 备忘录工具栏里回形针=附件、圆圈内笔尖=标记/绘图、方框带笔=新建、三个点=更多）："
                "务必按 hint 描述的形状选语义匹配的那一个，不要点相邻图标；目标是小图标时，point_norm 必须指向目标图标中心而不是相邻图标或格子边缘。",
                ("可选：在给出 grid_cell 的同时，如果能在放大图上更精确判断，给出 point_norm=[x,y]（norm1000，"
                 "相对这张放大图，x 0最左→1000最右，y 0最上→1000最下）作为格内精修点；不确定就填 null，系统以 grid_cell 中心为准。\n"
                 if self.grid_refine_point else ""),
                "只输出 JSON：{\"status\":\"action|not_found|ambiguous|failed\",\"action\":\"...\","
                "\"grid_cell\":\"g2_xx\",\"point_norm\":[x,y]或null,\"confidence\":0.0到1.0,\"reason\":\"简短原因\"}",
            ]
            data2 = await self._chat_json(system, "\n".join(lines2), data_url_from_pil(l2_img), max_tokens=self.max_tokens)
            r2 = parse_grid_choice_reply(data2, hint=h, valid_ids=ids2, allow_point=True)
            if not r2["ok"]:
                return {"ok": False, "status": r2["status"], "action": r2["action"], "confidence": r2["confidence"],
                        "reason": r2["reason"][:240], "target_found": False, "grid_used": True,
                        "grid_chain": f"{cell1}→{r2['grid_cell'] or '?'}", "raw": {"L1": data1, "L2": data2}}
            cell2 = r2["grid_cell"]
            idx2 = grid_index(cell2)
            rr2, cc2 = divmod(idx2, cols2)
            cw, ch = (x1 - x0), (y1 - y0)
            cell_x = x0 + cc2 * cw / cols2
            cell_y = y0 + rr2 * ch / rows2
            cell_w = cw / cols2
            cell_h = ch / rows2
            # default: matrix cell center (guaranteed inside selected cell)
            px = cell_x + cell_w / 2.0
            py = cell_y + cell_h / 2.0
            refined = False
            if self.grid_refine_point and r2.get("point_norm") is not None:
                nx, ny = r2["point_norm"]
                qx = x0 + (nx / 1000.0) * cw
                qy = y0 + (ny / 1000.0) * ch
                # accept the zoomed-crop point only when it agrees reasonably with the matrix cell
                if (cell_x - 0.75 * cell_w <= qx <= cell_x + 1.75 * cell_w and
                        cell_y - 0.75 * cell_h <= qy <= cell_y + 1.75 * cell_h):
                    px, py = qx, qy
                    refined = True
            px = max(0.0, min(float(orig_w - 1), px))
            py = max(0.0, min(float(orig_h - 1), py))
            point_norm = [round(px / orig_w * 1000.0, 1), round(py / orig_h * 1000.0, 1)]
            bbox_norm = [round(cell_x / orig_w * 1000.0, 1), round(cell_y / orig_h * 1000.0, 1),
                         round(cell_w / orig_w * 1000.0, 1), round(cell_h / orig_h * 1000.0, 1)]
            conf = min(float(r1.get("confidence") or 0.6), float(r2.get("confidence") or 0.6))
            why = f"矩阵定位 {cell1}→{cell2}（{'格内精修点' if refined else '格子中心'}）"
            reason = (why + "：" + str(r2.get("reason") or "")[:120]).strip("：")
            return {
                "ok": True, "status": "action", "action": normalize_action(h.get("action"), r2["action"]),
                "point_norm": point_norm,
                "bbox_norm": bbox_norm, "target_found": True, "confidence": _opt01(conf, 0.6),
                "reason": reason[:240], "grid_used": True, "grid_chain": f"{cell1}→{cell2}",
                "grid_refined": refined, "grid_bbox_norm": bbox_norm,
                "raw": {"L1": data1, "L2": data2},
            }
        except HintAPIError as e:
            return {"ok": False, "status": "failed", "action": normalize_action(h.get("action"), "click"),
                    "error": str(e)[:240], "reason": f"矩阵定位 API 失败: {str(e)[:180]}", "grid_used": True}
        except Exception as e:
            return {"ok": False, "status": "failed", "action": normalize_action(h.get("action"), "click"),
                    "error": f"{type(e).__name__}: {e}", "reason": f"矩阵定位异常: {type(e).__name__}: {e}"[:200],
                    "grid_used": True}

    async def plan_drawing(self, hint: dict, image_data_url: str,
                           previous_attempts: Optional[list[dict]] = None) -> dict:
        """Execution API drawing planner: screenshot + draw hint -> real mouse strokes JSON (canvas_norm + strokes).

        The local executor then drags the mouse through those strokes with CGEvent; no control tree/OCR is used.
        """
        h = hint or {}
        get = self.cfg.get if hasattr(self.cfg, "get") else (lambda k, d=None: d)
        draw_max_tokens = int(get("draw.max_tokens", 3000) or 3000)
        default_canvas = get("draw.default_canvas_norm", [80, 160, 920, 900])
        subject = str(h.get("text") or "").strip()
        target = str(h.get("target") or "").strip()
        context = str(h.get("context") or "").strip()
        draw_desc = "；".join(x for x in [subject, context, target] if x) or "在画布上绘制简笔画"
        lines = [
            "动作提示 hint（JSON）：" + json.dumps(h, ensure_ascii=False)[:1500],
            "上一两次尝试记录（若无则为空）：" + json.dumps((previous_attempts or [])[-2:], ensure_ascii=False)[:1200],
            f"你要为 GUI Agent 生成真实的鼠标拖拽绘制路径，绘制内容/要求：{draw_desc}",
            "请根据当前截图确定可用的绘图画布区域（避开系统菜单栏、窗口标题栏、日期/标题行、工具栏、底部标记工具栏、侧边栏和桌面），"
            "给 canvas_norm=[x0,y0,x1,y1]（整屏 norm1000，x0,y0 左上角，x1,y1 右下角；必须落在应用窗口正文的可见绘图区内，不能把标题/工具栏/窗口外桌面算进画布）。",
            "重要：如果截图里已经存在手绘笔迹/图形，说明当前是在已有绘图对象内绘制——canvas_norm 必须落在该绘图对象/正文绘图区内，"
            "每条 stroke 的第一个点（mouse down 起点）必须严格位于已有笔迹包围区域/绘图对象内部（不要放在笔迹上方、左侧外侧或标题行上，"
            "否则会退出绘图模式导致后续笔画全部无效）；新图形优先落在画布内不遮挡已有图形的空白处。",
            "如果上一两次尝试记录显示 UNCHANGED/未生效：不要原样重复同一 canvas/路径；换到画布内另一块空白可见区域，"
            "并确保每条笔画起点都在现有绘图对象/绘图区内部、整条路径不越过画布边界；若底部绘图工具栏消失或出现文本光标，"
            "请保持 canvas 在正文绘图区并让起点落在现有笔迹附近，同时在 reason 中说明当前可能不在绘图模式。",
            "如果 hint 明确要求写/手写具体文字（汉字/字母/单词，通常带引号）：你只需选一块足够大、避开已有笔迹的空白 "
            "canvas_norm；strokes 仍按 schema 给一条简单占位笔画即可（系统会用系统字体轮廓生成清晰可辨认的文字笔画），"
            "不要用自由曲线勉强描汉字。",
            "在画布坐标系内（0..1000，x 向右、y 向下，左上为 0,0，右下为 1000,1000）用多条笔画绘制目标。",
            "技巧：\n"
            "- 圆/椭圆（头、眼睛、耳朵、身体、尾巴）：用 10–18 个点绕一圈，closed=true，smooth=true；\n"
            "- 曲线/轮廓：8–30 个点，smooth=true；直线/短线：2–4 个点；\n"
            "- 先画大轮廓再画内部细节；笔画连贯、坐标保持在画布 40..960 内，避免涂满整个画布；不要写文字；\n"
            "- 画动物（如小熊猫）：圆头 + 两只耳朵 + 眼圈/眼睛 + 鼻子 + 嘴 + 圆身体 + 四肢 + 尾巴，用多条 strokes 表示。",
            "只输出一个 JSON 对象，不要解释、不要 Markdown：\n"
            '{"canvas_norm":[x0,y0,x1,y1],"strokes":[{"closed":false,"smooth":true,"points":[[x,y],...]},...],'
            '"confidence":0.0到1.0,"reason":"简短原因"}',
        ]
        system = "你是 MCUAAgent 的绘图执行 API（真实鼠标笔画规划器）。只看 hint + 一张当前截图，输出 JSON strokes，不写代码块。"
        data = await self._chat_json(system, "\n".join(lines), image_data_url, max_tokens=draw_max_tokens)
        return parse_drawing_reply(data, hint=h, default_canvas=default_canvas)


def parse_drawing_reply(data: Any, *, hint: Optional[dict] = None,
                        default_canvas: Optional[list] = None) -> dict:
    """Validate/normalize Execution API drawing response: canvas_norm + strokes points (0..1000 in canvas)."""
    if not isinstance(data, dict):
        return {"ok": False, "status": "failed", "action": "draw", "error": "绘图响应不是 JSON 对象",
                "reason": "绘图响应不是 JSON 对象"}
    if data.get("ok") is False:
        return {"ok": False, "status": "failed", "action": "draw",
                "error": str(data.get("error") or data.get("reason") or "绘图失败")[:200],
                "reason": str(data.get("error") or data.get("reason") or "绘图失败")[:200]}
    raw_strokes = data.get("strokes", data.get("paths"))
    if isinstance(raw_strokes, dict):
        raw_strokes = [raw_strokes]
    if not isinstance(raw_strokes, list) or not raw_strokes:
        return {"ok": False, "status": "failed", "action": "draw", "error": "绘图响应缺少 strokes 数组",
                "reason": "绘图响应缺少 strokes 数组"}
    strokes: list[dict] = []
    for st in raw_strokes[:80]:
        if isinstance(st, (list, tuple)):
            st = {"points": st}
        if not isinstance(st, dict):
            continue
        pts = []
        for p in (st.get("points") or [])[:200]:
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                try:
                    x = max(0.0, min(1000.0, float(p[0])))
                    y = max(0.0, min(1000.0, float(p[1])))
                    pts.append([round(x, 1), round(y, 1)])
                except (TypeError, ValueError):
                    continue
        if len(pts) < 2:
            continue
        item = {"points": pts, "closed": bool(st.get("closed", False)) and len(pts) >= 3,
                "smooth": bool(st.get("smooth", True))}
        if st.get("duration_s") is not None:
            try:
                item["duration_s"] = max(0.0, float(st.get("duration_s")))
            except (TypeError, ValueError):
                pass
        strokes.append(item)
    if not strokes:
        return {"ok": False, "status": "failed", "action": "draw",
                "error": "绘图响应中没有有效笔画（每条至少 2 个点）",
                "reason": "绘图响应中没有有效笔画（每条至少 2 个点）"}
    default = default_canvas if isinstance(default_canvas, (list, tuple)) and len(default_canvas) == 4 \
        else [80, 160, 920, 900]
    raw_canvas = data.get("canvas_norm", data.get("canvas"))
    sc = None
    if isinstance(raw_canvas, (list, tuple)) and len(raw_canvas) >= 4:
        try:
            vals = [max(0.0, min(1000.0, float(v))) for v in raw_canvas[:4]]
            x0, y0, x1, y1 = vals
            if x1 < x0:
                x0, x1 = x1, x0
            if y1 < y0:
                y0, y1 = y1, y0
            if x1 - x0 >= 20 and y1 - y0 >= 20:
                sc = [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)]
        except (TypeError, ValueError):
            sc = None
    if sc is None:
        sc = [float(v) for v in default]
    return {
        "ok": True, "status": "action", "action": "draw", "canvas_norm": sc, "strokes": strokes,
        "count": len(strokes), "total_points": sum(len(s["points"]) for s in strokes),
        "confidence": _opt01(data.get("confidence"), 0.7),
        "reason": str(data.get("reason") or "")[:240],
    }


def parse_grid_choice_reply(data: Any, *, hint: Optional[dict] = None, valid_ids: Optional[set[str] | list[str]] = None,
                            allow_point: bool = False) -> dict:
    """Parse one matrix-grid locating reply (L1/L2). No raw coordinate is required."""
    hint = hint or {}
    action = normalize_action((data or {}).get("action") if isinstance(data, dict) else None, "click")
    if not isinstance(data, dict):
        return {"ok": False, "status": "failed", "action": action, "grid_cell": "", "point_norm": None,
                "confidence": 0.0, "reason": "矩阵响应不是 JSON 对象", "error": str(data)[:200]}
    status = str(data.get("status") or "action").strip().lower()
    if status not in ("action", "not_found", "ambiguous", "failed"):
        status = "action" if data.get("target_found", True) else "failed"
    raw_cell = data.get("grid_cell", data.get("cell", data.get("choice", data.get("grid"))))
    cell = str(raw_cell or "").strip().lower()
    valid = set(valid_ids or [])
    if not cell and isinstance(raw_cell, list) and raw_cell:
        cell = str(raw_cell[0]).strip().lower()
    if status == "action":
        if not cell:
            status = "failed"
            reason = f"矩阵响应缺少 grid_cell（应为 g1_xx/g2_xx）"
        elif valid and cell not in valid:
            status = "failed"
            reason = f"矩阵响应 grid_cell 无效: {cell}"
        else:
            reason = str(data.get("reason") or "")[:240]
    else:
        reason = str(data.get("reason") or "")[:240]
    pt = None
    if allow_point and status == "action":
        raw_pt = data.get("point_norm", data.get("point"))
        if isinstance(raw_pt, (list, tuple)) and len(raw_pt) >= 2:
            try:
                pt = [_clamp(raw_pt[0]), _clamp(raw_pt[1])]
            except Exception:
                pt = None
    return {
        "ok": status == "action" and (not valid or cell in valid),
        "status": status if status in ("action", "not_found", "ambiguous", "failed") else "failed",
        "action": action, "grid_cell": cell if (not valid or cell in valid) else cell,
        "point_norm": pt,
        "confidence": _opt01(data.get("confidence"), 0.6),
        "reason": reason,
        "raw": data,
    }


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
