"""Planning LLM client: plan / replan / pick / write_text (OpenAI-compatible chat completions).

If no LLM is configured the planner degrades to a deterministic heuristic:
- plan: a single-step plan using the raw task as instruction (plus simple "打开 X" detection)
- replan / pick: unavailable (returns None -> 2B abstain ends the task)
- write_text: extracts quoted literal text or uses the intent string as-is
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Optional

import httpx

from ..models import Plan, PlanStep
from .client_2b import _maybe_json

ALLOWED_DONE_CHECKS = {"app", "window_title_contains", "text_visible", "ax_value_contains", "element_exists"}
ALLOWED_ACTION_HINTS = {"click", "right_click", "double_click", "open_app", "scroll", "draw", "type_and_send", "type_and_enter", "send"}


class LLMError(Exception):
    pass


@dataclass
class PickResult:
    action: str = "abort"  # pick | replan | abort
    choice: Optional[str] = None
    reason: str = ""


_QUOTED_RE = re.compile(r"[“\"「『']([^”\"」』']{1,500})[”\"」』']")


def extract_literal(text_intent: str) -> str:
    """Heuristic text extraction for when no LLM is configured."""
    s = (text_intent or "").strip()
    m = _QUOTED_RE.search(s)
    if m:
        return m.group(1).strip()
    return s


def _history_text(history: list[dict], limit: int = 4) -> str:
    lines = []
    for h in (history or [])[-limit:]:
        lines.append(
            f"- step={h.get('step')} 子目标「{str(h.get('instruction', ''))[:40]}」动作={h.get('action', '')} "
            f"选择={h.get('choice', '')} 校验={h.get('rule', '')} 通过={h.get('passed')} 说明={str(h.get('reason', ''))[:80]}"
        )
    return "\n".join(lines) if lines else "（无）"


class LLMPlanner:
    def __init__(self, cfg, transport: Optional[httpx.BaseTransport] = None):
        get = cfg.get if hasattr(cfg, "get") else (lambda k, d=None: d)
        self.cfg = cfg
        self.base_url = str(get("llm.base_url", "") or "").rstrip("/")
        self.api_key = str(get("llm.api_key", "") or "")
        self.model = str(get("llm.model", "") or "")
        self.timeout_s = float(get("llm.timeout_s", 60.0))
        self.temperature = float(get("llm.temperature", 0.1))
        self.max_tokens = int(get("llm.max_tokens", 2000))
        self.reasoning_effort = str(get("llm.reasoning_effort", "") or "").strip()
        self.max_retries = max(0, int(get("llm.max_retries", 2)))
        self.retry_backoff_s = float(get("llm.retry_backoff_s", 0.8))
        self.available = bool(self.base_url and self.model)
        self.last_error = ""
        self._transport = transport
        self._client: Optional[httpx.Client] = None

    # ------------------------------------------------------------------ HTTP
    def _endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return self.base_url + "/chat/completions"

    def _http(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=httpx.Timeout(self.timeout_s, connect=5.0), transport=self._transport)
        return self._client

    def close(self) -> None:
        c = getattr(self, "_client", None)
        self._client = None
        if c is not None:
            try:
                c.close()
            except Exception:
                pass

    def _chat(self, messages: list[dict], json_mode: bool = True) -> str:
        if not self.available:
            raise LLMError("LLM 未配置（需要 llm.base_url 与 llm.model）")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        last_err = ""
        param_fixes = 0
        transient_retries = 0
        while True:
            retry_transient = False
            try:
                r = self._http().post(self._endpoint(), json=payload, headers=headers)
                if r.status_code == 400:
                    # Some OpenAI-compatible servers reject optional params: drop them and retry once each.
                    body = r.text or ""
                    fixed = False
                    if "response_format" in payload and "response_format" in body:
                        payload.pop("response_format", None)
                        fixed = True
                    if "reasoning_effort" in payload and "reasoning_effort" in body:
                        payload.pop("reasoning_effort", None)
                        fixed = True
                    if fixed and param_fixes < 2:
                        param_fixes += 1
                        continue
                    last_err = f"HTTP 400: {body[:200]}"
                    break
                if r.status_code >= 500 or r.status_code == 429:
                    last_err = f"HTTP {r.status_code}: {r.text[:160]}"
                    retry_transient = True
                elif r.status_code >= 400:
                    last_err = f"HTTP {r.status_code}: {r.text[:200]}"
                    break
                else:
                    data = r.json()
                    content = data["choices"][0]["message"]["content"]
                    if isinstance(content, list):
                        content = "".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
                    self.last_error = ""
                    return str(content or "")
            except httpx.TimeoutException:
                last_err = f"LLM 请求超时（{self.timeout_s}s）"
                retry_transient = True
            except Exception as e:
                last_err = f"LLM 调用异常: {e}"
                retry_transient = True
            if retry_transient and transient_retries < self.max_retries:
                transient_retries += 1
                time.sleep(max(0.0, self.retry_backoff_s) * transient_retries)
                continue
            break
        self.last_error = last_err
        raise LLMError(last_err or "LLM 调用失败")

    def _json_chat(self, messages: list[dict]) -> Any:
        content = self._chat(messages)
        parsed = _maybe_json(content)
        if parsed is None:
            raise LLMError(f"LLM 输出不是合法 JSON: {content[:160]}")
        if isinstance(parsed, list):
            for it in parsed:
                if isinstance(it, dict):
                    return it
            raise LLMError("LLM 输出 JSON 数组中没有对象")
        if not isinstance(parsed, dict):
            raise LLMError("LLM 输出 JSON 不是对象")
        return parsed

    # --------------------------------------------------------------- prompts
    def apps_hint(self) -> str:
        aliases = self.cfg.section("apps").get("aliases", {}) if hasattr(self.cfg, "section") else {}
        by_bundle: dict[str, str] = {}
        for alias, v in aliases.items():
            if not isinstance(v, dict):
                continue
            bundle = str(v.get("bundle", ""))
            name = str(v.get("name", ""))
            key = bundle or name
            if key not in by_bundle:
                by_bundle[key] = f"- {alias} → bundle={bundle} name={name}"
        return "\n".join(by_bundle.values()) or "（无）"

    def _system_plan(self) -> str:
        draw_enabled = bool(self.cfg.get("draw.enabled", False)) if hasattr(self.cfg, "get") else False
        draw_hint = ("draw（在画布/绘图区域画画：instruction 直接描述要画什么，例如「在备忘录画布上画一只简笔画小熊猫」；"
                     "需要先有画笔/标记工具步骤则单独列一步；不要把它拆成 click/scroll 步骤）、") if draw_enabled else ""
        return (
            "你是 macOS 桌面自动化助手的任务规划器。你只输出 JSON，不执行任何操作。\n"
            "【先判断是否需要操作 GUI】如果用户输入完全不需要任何 Mac 图形界面操作"
            "（例如：打招呼/闲聊、知识问答、解释概念、翻译、写作/改写、算术、给建议、讲笑话等），"
            "不要生成步骤，直接输出：{\"kind\":\"answer\",\"answer\":\"给用户的完整中文回答（自然简洁，不要 Markdown 代码块）\"}。\n"
            "【再判断是否需要先向用户提问】如果任务含糊或缺少关键信息，直接操作可能做错或无从下手"
            "（例如只说「帮我整理一下」「处理那个文件」「发给张三」「打开文档」「把它改好」等，但不知道整理什么、"
            "哪个文件/应用、哪位联系人、要发/写什么内容、目标时间或地点等），且无法从当前屏幕摘要合理推断，"
            "不要猜测、不要生成步骤，直接输出：{\"kind\":\"question\",\"question\":\"一句简洁的中文澄清问题，一次只问最关键的信息（如有 1-3 个选项可写进问题）\",\"options\":[\"选项1\",\"选项2\"]}。\n"
            "如果任务目标明确，或按常识/当前屏幕可以安全执行（例如打开备忘录、输入 hello、画一个爱心、保存当前文档），"
            "不要为了确认而确认、不要提问；只有确实无法确定关键对象或目标时才提问。\n"
            "只有需要操作 GUI（打开/切换应用、点击、输入、滚动、绘图、查看屏幕内容等）时，才按下面规则把任务拆成 1..8 个顺序子目标。"
            "每一步的 instruction 是给一个「每步只能看当前屏幕、从候选控件中选一个」的 GUI 决策模型的指令：\n"
            "1) instruction 必须简短、动作导向、与当时屏幕直接对应（如「点击搜索框」「点击联系人张三」）；每一步只做一件事。\n"
            "2) 需要在该步输入文字时 need_text=true，并在 text_intent 描述要输入什么。"
            "在 WPS/Excel/表格中粘贴多列或多行数据时，text_intent 必须直接写出最终文字：列之间用制表符 \\t 分隔、行之间用换行 \\n 分隔"
            "（例如 姓名\\t学号\\t语文\\t数学\\t英语\\t总分）；单元格里只写纯值（如 90），不要把「语文90」或解释文字写进单元格，也不要用空格代替制表符。\n"
            "3) action_hint 取值：click（默认，左键单击某个控件；若 need_text=true 表示点击输入框后输入文字，不按回车）、"
            "right_click（右键点击控件打开上下文菜单）、double_click（双击控件，如打开文件/重命名）、"
            "open_app（打开/切到某应用，必须给 app_target=应用名或 bundle id）、"
            "scroll（滚动/滑动页面或列表：给 scroll_dy 和可选 scroll_dx，负 dy=向下滚动、正 dy=向上滚动；"
            "可选 scroll_duration_s（秒）、scroll_speed（单位/秒，>0 时总距离=速度×时间）、scroll_unit=line|pixel；不填则用配置默认值）、"
            + draw_hint +
            "type_and_enter（点击输入框后输入文字并按回车提交，仅用于地址栏/搜索框/表单/日程标题等非消息场景，need_text=true）、"
            "type_and_send（点击输入框后输入文字并按回车发送聊天/邮件消息，need_text=true，会触发发送白名单安全检查）、"
            "send（只按回车或点击发送，仅用于聊天/邮件发送）。不要把地址栏、搜索框、日历标题、备忘录正文标成 type_and_send/send。"
            "保存对话框/另存为：先点击文件名输入框（click, need_text=true）输入文件名，再单独一步点击「保存」按钮；不要用 type_and_enter 代替点击保存按钮。\n"
            "4) 可选 expect 用于客观校验：{\"type\":\"app\",\"value\":\"bundle id 或应用名\"}、{\"type\":\"window_title_contains\",\"value\":\"...\"}、"
            "{\"type\":\"text_visible\",\"value\":\"...\"}、{\"type\":\"ax_value_contains\",\"value\":\"...\"}；不确定就填 null。"
            "expect 会被当作硬性校验，菜单项/按钮文案不要凭猜测填写（例如菜单实际叫「关闭」就不要写「关闭窗口」）；只有用户任务里明确给出的文字、打开应用后的 app、或非常有把握的窗口标题才填，否则填 null。\n"
            "5) done_rule 必须写，表示任务完成时界面的客观特征，格式 {\"type\":\"all\",\"checks\":[...]}，checks 可用类型同上。"
            "表格/电子表格类任务不要把整行多列拼成带空格的一整串当 text_visible（单元格是分开的，AX/OCR 通常匹配不到）；"
            "优先用 app + 窗口标题（如 app=com.kingsoft.wpsoffice.mac、window_title_contains=文件名/工作簿），必要时再用单个单元格/短文本。\n"
            "6) 不要输出坐标；不要假设屏幕上一定有某个控件；如果找不到，后续可由 replan 修正。\n"
            "只输出一个 JSON 对象：{\"goal\":\"...\",\"steps\":[{\"id\":1,\"instruction\":\"...\",\"need_text\":false,\"text_intent\":null,"
            "\"action_hint\":\"click\",\"app_target\":null,\"expect\":null}],\"done_rule\":{\"type\":\"all\",\"checks\":[]}}\n"
            "可用 app 别名：\n" + self.apps_hint()
        )

    # ------------------------------------------------------------- validation
    @staticmethod
    def _normalize_done_rule(rule: Any) -> dict:
        def clean_check(c: Any) -> Optional[dict]:
            if not isinstance(c, dict):
                return None
            t = str(c.get("type", "")).strip()
            if t not in ALLOWED_DONE_CHECKS:
                return None
            v = c.get("value")
            if v is None:
                return None
            return {"type": t, "value": str(v)}

        if isinstance(rule, list):
            checks = [x for x in (clean_check(c) for c in rule) if x]
            return {"type": "all", "checks": checks} if checks else {}
        if not isinstance(rule, dict):
            return {}
        if isinstance(rule.get("checks"), list):
            checks = [x for x in (clean_check(c) for c in rule["checks"]) if x]
            return {"type": "all", "checks": checks} if checks else {}
        one = clean_check(rule)
        return {"type": "all", "checks": [one]} if one else {}

    def normalize_plan(self, data: Any, task: str, *, version: int = 0, source: str = "llm_plan") -> Plan:
        if not isinstance(data, dict):
            raise LLMError("规划输出不是 JSON 对象")
        ans = data.get("answer")
        if ans is None:
            ans = data.get("reply", data.get("response"))
        if isinstance(ans, str) and ans.strip():
            return Plan(goal=task[:300], steps=[], done_rule={}, version=version, cursor=0, source=source,
                        direct_answer=ans.strip()[:4000])
        kind = str(data.get("kind") or data.get("type") or "").strip().lower()
        if kind in ("answer", "text", "chat"):
            msg = str(data.get("message") or data.get("content") or "").strip()
            if msg:
                return Plan(goal=task[:300], steps=[], done_rule={}, version=version, cursor=0, source=source,
                            direct_answer=msg[:4000])
        raw_q = data.get("question")
        if raw_q is None:
            raw_q = data.get("clarification_question", data.get("ask"))
        asks_clarification = (kind in ("question", "clarify", "clarification", "ask", "ask_user")
                              or (isinstance(raw_q, str) and raw_q.strip() and not data.get("steps")))
        if asks_clarification:
            q = str(raw_q or data.get("message") or data.get("content") or "").strip()
            if not q:
                q = "请补充更具体的任务信息（例如目标应用、操作对象或期望结果）。"
            raw_opts = data.get("options") or data.get("choices") or []
            opts: list[str] = []
            if isinstance(raw_opts, list):
                for x in raw_opts[:6]:
                    if isinstance(x, dict):
                        t = str(x.get("label") or x.get("text") or x.get("value") or "").strip()
                    else:
                        t = str(x or "").strip()
                    if t and t not in opts:
                        opts.append(t[:80])
            return Plan(goal=task[:300], steps=[], done_rule={}, version=version, cursor=0, source=source,
                        clarification_question=q[:500], clarification_options=opts)
        raw_steps = data.get("steps")
        steps: list[PlanStep] = []
        if isinstance(raw_steps, list):
            for i, s in enumerate(raw_steps[:10]):
                if not isinstance(s, dict):
                    continue
                instruction = str(s.get("instruction") or "").strip()
                if not instruction:
                    continue
                hint = str(s.get("action_hint") or "click").strip().lower()
                if hint not in ALLOWED_ACTION_HINTS:
                    hint = "click"
                app_target = s.get("app_target") or s.get("app")
                app_target = str(app_target).strip() if isinstance(app_target, str) and app_target.strip() else None
                if hint == "open_app" and not app_target:
                    m = re.search(r"打开\s*[「“\"]?([^」”\"，。,\s]+)", instruction)
                    app_target = m.group(1) if m else None
                expect = s.get("expect") if isinstance(s.get("expect"), dict) else None
                if expect is not None:
                    clean = self._normalize_done_rule(expect).get("checks", [])
                    expect = clean[0] if len(clean) == 1 else ({"type": "all", "checks": clean} if clean else None)
                need_text = bool(s.get("need_text", False))
                text_intent = s.get("text_intent")
                if isinstance(text_intent, str):
                    text_intent = text_intent.strip() or None
                else:
                    text_intent = None

                def _opt_f(name):
                    v = s.get(name)
                    try:
                        return float(v) if v is not None and v != "" else None
                    except (TypeError, ValueError):
                        return None

                scroll_dy = scroll_dx = scroll_dur = scroll_spd = None
                scroll_unit = None
                draw_dur = draw_spd = None
                if hint == "draw":
                    draw_dur = _opt_f("draw_duration_s")
                    draw_spd = _opt_f("draw_speed")
                    if draw_dur is not None:
                        draw_dur = max(0.0, draw_dur)
                    if draw_spd is not None:
                        draw_spd = max(0.0, draw_spd)
                if hint == "scroll":
                    scroll_dy = _opt_f("scroll_dy")
                    scroll_dx = _opt_f("scroll_dx")
                    if scroll_dy is None and scroll_dx is None:
                        scroll_dy = -10.0  # default: scroll down 10 lines
                    scroll_dur = _opt_f("scroll_duration_s")
                    scroll_spd = _opt_f("scroll_speed")
                    if scroll_dur is not None:
                        scroll_dur = max(0.0, scroll_dur)
                    if scroll_spd is not None:
                        scroll_spd = max(0.0, scroll_spd)
                    su = str(s.get("scroll_unit") or "").strip().lower()
                    scroll_unit = su if su in ("line", "pixel") else None
                steps.append(
                    PlanStep(
                        id=len(steps) + 1,
                        instruction=instruction[:200],
                        need_text=need_text,
                        text_intent=text_intent,
                        action_hint=hint,
                        app_target=app_target,
                        expect=expect,
                        scroll_dy=scroll_dy, scroll_dx=scroll_dx,
                        scroll_duration_s=scroll_dur, scroll_speed=scroll_spd,
                        scroll_unit=scroll_unit,
                        draw_duration_s=draw_dur, draw_speed=draw_spd,
                    )
                )
        if not steps:
            raise LLMError("规划输出中没有有效步骤")
        goal = str(data.get("goal") or task).strip() or task
        return Plan(goal=goal[:300], steps=steps, done_rule=self._normalize_done_rule(data.get("done_rule")), version=version, cursor=0, source=source)

    # ------------------------------------------------------------- heuristic
    def _heuristic_plan(self, task: str, *, version: int = 0, source: str = "heuristic_plan") -> Plan:
        t = (task or "").strip()
        m = re.match(r"^(?:请)?(?:打开|启动|开启|open|launch)\s*[「“\"]?([^」”\"，。,\s]+)", t, re.I)
        if m and len(t) <= len(m.group(0)) + 12:
            target = m.group(1)
            return Plan(
                goal=t,
                steps=[PlanStep(id=1, instruction=f"打开{target}", action_hint="open_app", app_target=target, expect={"type": "app", "value": target})],
                done_rule={"type": "all", "checks": [{"type": "app", "value": target}]},
                version=version,
                source=source,
            )
        return Plan(goal=t or "完成任务", steps=[PlanStep(id=1, instruction=t or "完成当前任务")], done_rule={}, version=version, source=source)

    # ---------------------------------------------------------------- public
    def plan(self, task: str, obs_summary: dict, history: Optional[list[dict]] = None) -> Plan:
        if not self.available:
            return self._heuristic_plan(task)
        try:
            messages = [
                {"role": "system", "content": self._system_plan()},
                {"role": "user", "content": "用户任务：" + task + "\n当前屏幕摘要（JSON）：\n" + json.dumps(obs_summary, ensure_ascii=False)[:3000] + "\n请输出计划 JSON。"},
            ]
            data = self._json_chat(messages)
            return self.normalize_plan(data, task, version=0, source="llm_plan")
        except LLMError as e:
            self.last_error = str(e)
            p = self._heuristic_plan(task, source="heuristic_plan_fallback")
            return p

    def replan(self, plan: Plan, task: str, obs_summary: dict, history: list[dict], failure_reason: str = "") -> Optional[Plan]:
        if not self.available:
            return None
        try:
            user = (
                "用户任务：" + task + "\n\n当前计划（JSON）：\n" + json.dumps(plan.to_dict(), ensure_ascii=False)[:2000]
                + "\n\n最近步骤记录：\n" + _history_text(history, limit=4)
                + "\n\n失败 / 重规划原因：" + (failure_reason or "未知")
                + "\n\n当前屏幕摘要（JSON）：\n" + json.dumps(obs_summary, ensure_ascii=False)[:2500]
                + "\n\n请输出修订后的计划 JSON：从当前屏幕状态开始，只列出接下来还需要执行的剩余子目标；"
                "不要重复已经完成的操作、已经打开的应用或已完成的子目标，不要重复已证明无效的动作。done_rule 必须保持任务的客观完成条件。"
            )
            messages = [{"role": "system", "content": self._system_plan()}, {"role": "user", "content": user}]
            data = self._json_chat(messages)
            return self.normalize_plan(data, task, version=plan.version + 1, source="llm_replan")
        except LLMError as e:
            self.last_error = str(e)
            return None

    def pick(self, task: str, plan: Plan, step: PlanStep, obs_summary: dict, candidates: list, history: list[dict], reason: str = "") -> Optional[PickResult]:
        if not self.available:
            return None
        cand_lines = []
        for c in candidates:
            cand_lines.append(f"{c.id} | {c.text} | {c.role or c.source} | score={c.score:.2f}")
        system = (
            "你是 GUI 操作的兜底定位器。主决策模型（2B）弃权或低置信，请你根据当前屏幕摘要和候选列表，决定下一步。\n"
            "只输出 JSON：{\"action\":\"pick|replan|abort\",\"choice\":\"候选id或null\",\"reason\":\"简短原因\"}。\n"
            "- pick：从候选中选一个最能推进当前子目标的控件（choice 必须是候选列表中的 id）；\n"
            "- replan：候选明显不对（目标控件不在列表 / 子目标或计划本身有误），需要重新规划；\n"
            "- abort：任务无法继续（如缺少权限、需要人工）。"
        )
        user = (
            "用户任务：" + task + "\n当前子目标：" + step.instruction + "\n2B 弃权原因：" + (reason or "低置信 / none")
            + "\n\n候选列表（id | 文本 | 角色 | 相关性分数）：\n" + ("\n".join(cand_lines) or "（空）")
            + "\n\n最近步骤记录：\n" + _history_text(history, limit=4)
            + "\n\n当前屏幕摘要（JSON）：\n" + json.dumps(obs_summary, ensure_ascii=False)[:2500]
            + "\n请输出 JSON。"
        )
        try:
            data = self._json_chat([{"role": "system", "content": system}, {"role": "user", "content": user}])
        except LLMError as e:
            self.last_error = str(e)
            return None
        action = str(data.get("action") or data.get("decision") or "abort").strip().lower()
        if action not in ("pick", "replan", "abort"):
            action = "abort"
        choice = data.get("choice") or data.get("id") or data.get("candidate_id")
        choice = str(choice).strip() if isinstance(choice, str) else None
        valid_ids = {c.id for c in candidates}
        if action == "pick":
            if choice not in valid_ids:
                return PickResult(action="replan", choice=None, reason="LLM.pick 给出了无效候选 id，转为 replan")
        else:
            choice = None
        return PickResult(action=action, choice=choice, reason=str(data.get("reason") or "")[:200])

    def write_text(self, text_intent: str, task: str, context_summary: str = "") -> str:
        intent = (text_intent or "").strip()
        if not intent:
            return ""
        if not self.available:
            return extract_literal(intent)
        try:
            messages = [
                {"role": "system", "content": "你负责把「文字意图」写成要输入到目标应用里的最终文字。只输出要输入的文字本身：不要解释、不要引号、不要 Markdown、不要代码块。"
                                              "如果意图要求输入表格/多列/多行数据，必须保留制表符 \\t 分列和实际换行 \\n 分行；单元格里只写纯值，不要加「语文/数学」标签或说明。"},
                {"role": "user", "content": "用户任务：" + task + "\n文字意图：" + intent + "\n当前上下文：" + (context_summary or "（无）")[:800]},
            ]
            text = self._chat(messages, json_mode=False)
        except LLMError:
            return extract_literal(intent)
        text = (text or "").strip()
        text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text).strip()
        quote_pairs = {'"': '"', "'": "'", "“": "”", "‘": "’", "「": "」", "『": "』", "`": "`"}
        for _ in range(2):
            if len(text) >= 2 and quote_pairs.get(text[0]) == text[-1]:
                text = text[1:-1].strip()
        return text[:2000] if text else extract_literal(intent)
