"""All-DeepSeek decision client (OpenAI-compatible chat completions with image input).

Used when `decision.api: deepseek`: instead of a separate VLX-Decide model, DeepSeek V4.1 Flash
does candidate choice, merged verification + next choice, and noul checks directly from the
annotated screenshot + candidate list. The same client also exposes `stream_chat()` (SSE) for
the look-ahead speculation engine (`mcuaagent/runtime/speculation.py`).
"""
from __future__ import annotations

import json
import time
from typing import Any, Callable, Optional

import httpx

from ..models import Candidate, Decision
from .client_2b import _maybe_json, _match_choice_str, _parse_noul_value


class DeepSeekError(Exception):
    pass


def _clamp01(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, f))


def _coerce_choice(v: Any, valid_ids: list[str]) -> str:
    if isinstance(v, str):
        c = _match_choice_str(v, valid_ids)
        if c:
            return c
        low = v.strip().lower()
        if low in ("", "none", "null", "以上都不是", "都不是"):
            return "none"
        for cid in valid_ids:
            if low == cid.lower():
                return cid
    return "none"


def _candidate_lines(candidates: list[Candidate]) -> str:
    if not candidates:
        return "（无候选）"
    lines = []
    for c in candidates:
        role = c.role_description or c.role or c.source
        extra = f"；{c.role_description}" if c.role_description and c.role_description != c.role else ""
        lines.append(f"- {c.id}: {c.text}（{c.role or c.source}{extra}；source={c.source}）")
    return "\n".join(lines)


class DeepSeekDecisionClient:
    """OpenAI-compatible DeepSeek client implementing the same methods the Router/Verifier expect."""

    def __init__(self, cfg, transport: Optional[httpx.BaseTransport] = None):
        get = cfg.get if hasattr(cfg, "get") else (lambda k, d=None: d)
        self.cfg = cfg
        self.base_url = str(get("decision.deepseek.base_url", "") or get("llm.base_url", "") or "").rstrip("/")
        self.api_key = str(get("decision.deepseek.api_key", "") or get("llm.api_key", "") or "")
        self.model = str(get("decision.deepseek.model", "") or get("llm.model", "") or get("decision.model", "") or "")
        self.timeout_s = float(get("decision.deepseek.timeout_s", get("llm.timeout_s", 60.0)) or 60.0)
        self.temperature = float(get("decision.deepseek.temperature", 0.0) or 0.0)
        self.max_tokens = int(get("decision.deepseek.max_tokens", 900) or 900)
        self.reasoning_effort = str(get("decision.deepseek.reasoning_effort", get("llm.reasoning_effort", "none")) or "").strip()
        self.stream = bool(get("speculation.stream", True))
        self.draw_max_tokens = int(get("draw.max_tokens", 3000) or 3000)
        self.last_error = ""
        self.last_cache_hit = False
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

    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def _payload(self, messages: list[dict], *, json_mode: bool = True, stream: bool = False,
                 max_tokens: Optional[int] = None) -> dict:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": int(max_tokens or self.max_tokens),
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        if stream:
            payload["stream"] = True
        return payload

    def _chat(self, messages: list[dict], *, json_mode: bool = True, max_tokens: Optional[int] = None) -> str:
        if not (self.base_url and self.model):
            raise DeepSeekError("DeepSeek 未配置（需要 llm.base_url / llm.model 或 decision.deepseek.*）")
        if self.stream:
            return self.stream_chat(messages, json_mode=json_mode, max_tokens=max_tokens)
        payload = self._payload(messages, json_mode=json_mode, stream=False, max_tokens=max_tokens)
        fixes = 0
        while True:
            r = self._http().post(self._endpoint(), json=payload, headers=self._headers())
            if r.status_code == 400:
                body = r.text or ""
                fixed = False
                if "response_format" in payload and "response_format" in body:
                    payload.pop("response_format", None)
                    fixed = True
                if "reasoning_effort" in payload and "reasoning_effort" in body:
                    payload.pop("reasoning_effort", None)
                    fixed = True
                if fixed and fixes < 2:
                    fixes += 1
                    continue
                raise DeepSeekError(f"HTTP 400: {body[:200]}")
            if r.status_code >= 400:
                raise DeepSeekError(f"HTTP {r.status_code}: {r.text[:200]}")
            data = r.json()
            choices = data.get("choices") or []
            content = (choices[0].get("message") or {}).get("content", "") if choices else ""
            if isinstance(content, list):
                content = "".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
            return str(content or "")

    def stream_chat(
        self,
        messages: list[dict],
        *,
        json_mode: bool = True,
        max_tokens: Optional[int] = None,
        on_event: Optional[Callable[[dict], None]] = None,
    ) -> str:
        """Call chat/completions with stream=True and emit SSE delta events (`content` / `reasoning`)."""
        if not (self.base_url and self.model):
            raise DeepSeekError("DeepSeek 未配置（需要 llm.base_url / llm.model 或 decision.deepseek.*）")
        payload = self._payload(messages, json_mode=json_mode, stream=True, max_tokens=max_tokens)
        parts: list[str] = []
        try:
            with self._http().stream("POST", self._endpoint(), json=payload, headers=self._headers()) as r:
                if r.status_code >= 400:
                    body = r.read().decode("utf-8", "replace")
                    raise DeepSeekError(f"HTTP {r.status_code}: {body[:200]}")
                for raw in r.iter_lines():
                    if not raw:
                        continue
                    line = raw.strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        obj = json.loads(data)
                    except Exception:
                        continue
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    piece = delta.get("content")
                    if piece:
                        parts.append(str(piece))
                        if on_event:
                            try:
                                on_event({"type": "content_delta", "delta": str(piece)})
                            except Exception:
                                pass
                    rpiece = delta.get("reasoning_content")
                    if rpiece and on_event:
                        try:
                            on_event({"type": "reasoning_delta", "delta": str(rpiece)})
                        except Exception:
                            pass
        except DeepSeekError:
            raise
        except Exception as e:
            raise DeepSeekError(f"DeepSeek 流式调用异常: {type(e).__name__}: {e}") from e
        return "".join(parts)

    def _json_chat(self, messages: list[dict], *,
                   on_event: Optional[Callable[[dict], None]] = None,
                   max_tokens: Optional[int] = None) -> dict:
        try:
            content = self.stream_chat(messages, json_mode=True, max_tokens=max_tokens, on_event=on_event) \
                if self.stream else self._chat(messages, json_mode=True, max_tokens=max_tokens)
            parsed = _maybe_json(content)
            if isinstance(parsed, dict):
                return parsed
            # some servers wrap JSON in an array / message object
            if isinstance(parsed, list):
                for it in parsed:
                    if isinstance(it, dict):
                        return it
            raise DeepSeekError(f"输出不是合法 JSON 对象: {content[:160]}")
        except DeepSeekError as e:
            self.last_error = str(e)
            raise
        except Exception as e:
            self.last_error = f"{type(e).__name__}: {e}"
            raise DeepSeekError(self.last_error) from e

    def complete_json(self, messages: list[dict], *, on_event: Optional[Callable[[dict], None]] = None,
                      max_tokens: Optional[int] = None) -> dict:
        """Public entry used by the speculative engine: streaming JSON completion -> dict."""
        return self._json_chat(messages, on_event=on_event, max_tokens=max_tokens)

    def _user_content(self, prompt: str, image_data_url: Optional[str]) -> Any:
        if not image_data_url:
            return prompt
        return [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": image_data_url}},
        ]

    # ------------------------------------------------------------------ decision API
    def decide(
        self,
        image_data_url: str,
        candidates: list[Candidate],
        instruction: str,
        state: dict,
        done_instruction: str,
        rng: Any = None,
        *,
        context: Optional[dict] = None,
    ) -> Decision:
        t0 = time.perf_counter()
        self.last_cache_hit = False
        valid_ids = [c.id for c in candidates]
        state = state or {}
        ctx = context or {}
        lines = [
            f"应用：{state.get('app', '未知')}；窗口：{state.get('window', '')}；第 {state.get('step', '?')} 步。",
        ]
        if ctx.get("task"):
            lines.append(f"用户任务：{ctx.get('task')}")
        if ctx.get("goal"):
            lines.append(f"任务目标：{ctx.get('goal')}")
        steps = ctx.get("steps") or []
        if steps:
            lines.append("当前计划步骤：\n" + "\n".join(str(s) for s in steps[:12]))
        history = ctx.get("history") or []
        if history:
            hlines = []
            for h in history[-4:]:
                hlines.append(
                    f"- step={h.get('step')} {str(h.get('instruction', ''))[:60]} | 动作={h.get('action', '')} | "
                    f"选择={h.get('choice', '')} | 通过={h.get('passed')} | {str(h.get('reason', ''))[:80]}"
                )
            lines.append("最近已执行步骤：\n" + "\n".join(hlines))
        lines.extend([
            f"当前子目标：{instruction}",
            f"完成条件问题：{done_instruction}",
            "",
            f"候选控件列表（choice 必须严格使用这里的 id，或 \"none\"）：\n{_candidate_lines(candidates)}",
            "",
            "请结合截图和候选列表，只输出一个 JSON 对象：",
            '{"choice":"某个候选id或none","confidence":0.0到1.0,"done":0.0到1.0,"reason":"简短原因"}',
            "done 表示当前界面是否已经满足完成条件问题；如果仍有子目标明显未完成，done 应接近 0。",
        ])
        prompt = "\n".join(lines)
        messages = [
            {"role": "system", "content": "你是 MCUAAgent 的全 DeepSeek 决策器。只输出一个合法 JSON 对象，不要 Markdown 代码块。"},
            {"role": "user", "content": self._user_content(prompt, image_data_url)},
        ]
        try:
            obj = self._json_chat(messages)
            choice = _coerce_choice(obj.get("choice"), valid_ids)
            conf = _clamp01(obj.get("confidence"), 0.8 if choice != "none" else 0.2)
            done = _clamp01(obj.get("done"), 0.0)
            lat = int((time.perf_counter() - t0) * 1000)
            return Decision(
                choice=choice, p_none=0.0 if choice != "none" else max(0.5, 1.0 - conf),
                confidence=conf, done=done, latency_ms=lat,
                raw_excerpt=json.dumps(obj, ensure_ascii=False)[:900], raw=obj,
            )
        except Exception as e:
            return Decision(choice="none", error=str(e), latency_ms=int((time.perf_counter() - t0) * 1000))

    def decide_merged(
        self,
        image_data_url: str,
        candidates: list[Candidate],
        next_instruction: str,
        state: dict,
        done_instruction: str,
        verify_question: Optional[str] = None,
        rng: Any = None,
    ) -> Any:
        from .merged import MergedReply

        t0 = time.perf_counter()
        self.last_cache_hit = False
        valid_ids = [c.id for c in candidates]
        expect_next = bool(next_instruction and candidates)
        state = state or {}
        lines = [
            f"应用：{state.get('app', '未知')}；窗口：{state.get('window', '')}；第 {state.get('step', '?')} 步（图片是执行上一步动作后的截图）。",
        ]
        if verify_question:
            lines.append(f"verify_prev 问题：上一步操作是否成功？{verify_question}")
        if expect_next:
            lines.append(f"下一步子目标：{next_instruction}")
            lines.append("候选控件（next_choice 必须严格使用这些 id 或 none）：\n" + _candidate_lines(candidates))
        lines.append(f"完成条件问题：{done_instruction}")
        keys = []
        if verify_question:
            keys.append('"verify_prev":0.0到1.0')
        if expect_next:
            keys.append('"next_choice":"候选id或none"')
            keys.append('"confidence":0.0到1.0')
        keys.append('"done":0.0到1.0')
        keys.append('"reason":"简短原因"')
        prompt = "\n".join(lines) + "\n只输出一个 JSON 对象：{" + ",".join(keys) + "}"
        messages = [
            {"role": "system", "content": "你是 MCUAAgent 的全 DeepSeek 决策器（同时做校验与下一步选择）。只输出一个合法 JSON 对象。"},
            {"role": "user", "content": self._user_content(prompt, image_data_url)},
        ]
        try:
            obj = self._json_chat(messages)
            rep = MergedReply(latency_ms=int((time.perf_counter() - t0) * 1000))
            if verify_question:
                rep.verify_present = True
                rep.verify_score = _parse_noul_value(obj.get("verify_prev", obj.get("verify")))
                if rep.verify_score is None:
                    rep.verify_err = "响应中无法解析 verify_prev"
            rep.done = _clamp01(obj.get("done"), 0.0)
            if expect_next:
                rep.next_present = True
                choice = _coerce_choice(obj.get("next_choice", obj.get("choice")), valid_ids)
                nd = Decision(
                    choice=choice, p_none=0.0 if choice != "none" else 0.5,
                    confidence=_clamp01(obj.get("confidence"), 0.8 if choice != "none" else 0.2),
                    done=rep.done, latency_ms=rep.latency_ms,
                    raw_excerpt=json.dumps(obj, ensure_ascii=False)[:900], raw=obj,
                )
                rep.next_decision = nd
            return rep
        except Exception as e:
            return MergedReply(error=str(e), latency_ms=int((time.perf_counter() - t0) * 1000))

    def ground_point(
        self,
        image_data_url: str,
        instruction: str,
        state: dict,
        *,
        context: Optional[dict] = None,
        hint: str = "",
    ) -> dict:
        """Visual point grounding fallback when the AX/OCR candidate list lacks the target control.

        Sends the clean screenshot to DeepSeek and asks for the target's center point in norm1000
        coordinates (x 0–1000 left→right, y 0–1000 top→bottom) plus confidence.
        Returns {"x": float, "y": float, "confidence": float, "reason": str, "latency_ms": int} or {"error": ...}.
        """
        t0 = time.perf_counter()
        ctx = context or {}
        state = state or {}
        lines = [
            f"应用：{state.get('app', '未知')}；窗口：{state.get('window', '')}。",
        ]
        if ctx.get("task"):
            lines.append(f"用户任务：{ctx.get('task')}")
        if hint:
            lines.append(hint)
        lines.extend([
            f"要找的目标控件/位置：{instruction}",
            "控件树（AX/OCR）里可能没有这个按钮/图标；请直接根据截图的视觉位置定位。",
            "只定位真正可点击/可操作的控件本身（按钮、单选/复选框、输入框、菜单项、图标）；"
            "如果题目/正文文字本身只是展示文本，不要点它，去找它旁边或下方实际用于选择的按钮"
            "（例如「请选择：A B」里的 A/B 小按钮、选项前的单选框）。",
            "输出坐标使用整张图片的 norm1000：x 从 0（最左）到 1000（最右），y 从 0（最上）到 1000（最下）。",
            "只输出一个 JSON 对象：",
            '{"x":0到1000的数字,"y":0到1000的数字,"confidence":0.0到1.0,"reason":"简短原因"}',
        ])
        messages = [
            {"role": "system", "content": "你是 MCUAAgent 的视觉定位器。只输出一个合法 JSON 对象，不要 Markdown 代码块。"},
            {"role": "user", "content": self._user_content("\n".join(lines), image_data_url)},
        ]
        try:
            obj = self._json_chat(messages)
            x = obj.get("x")
            y = obj.get("y")
            if (x is None or y is None) and isinstance(obj.get("point"), (list, tuple)) and len(obj["point"]) >= 2:
                x, y = obj["point"][0], obj["point"][1]
            if x is None or y is None:
                raise DeepSeekError(f"视觉定位响应缺少 x/y: {json.dumps(obj, ensure_ascii=False)[:160]}")
            xf = max(0.0, min(1000.0, float(x)))
            yf = max(0.0, min(1000.0, float(y)))
            return {
                "x": xf, "y": yf,
                "confidence": _clamp01(obj.get("confidence"), 0.5),
                "reason": str(obj.get("reason") or "")[:240],
                "raw": obj,
                "latency_ms": int((time.perf_counter() - t0) * 1000),
            }
        except Exception as e:
            return {"error": str(e), "latency_ms": int((time.perf_counter() - t0) * 1000)}

    def plan_drawing(
        self,
        image_data_url: Optional[str],
        instruction: str,
        state: dict,
        *,
        context: Optional[dict] = None,
    ) -> dict:
        """Ask DeepSeek to output a real JSON drawing plan: strokes of points in canvas coordinates.

        Output contract:
          {"canvas_norm":[x0,y0,x1,y1] (full-screen norm1000 drawing area),
           "strokes":[{"closed":bool,"smooth":bool,"duration_s":optional,"points":[[x,y],...]}...],
           "reason":"..."}
        Stroke points are 0..1000 relative to canvas_norm (top-left origin). Returns {"ok":True,...} or {"error":...}.
        """
        t0 = time.perf_counter()
        ctx = context or {}
        state = state or {}
        lines = [
            f"应用：{state.get('app', '未知')}；窗口：{state.get('window', '')}。",
        ]
        if ctx.get("task"):
            lines.append(f"用户任务：{ctx.get('task')}")
        lines.extend([
            f"你现在要为 GUI Agent 生成真实的鼠标绘制路径，绘制内容：{instruction}",
            "根据截图确定可用绘图区域（避开工具栏、标题栏、侧边栏），给出 canvas_norm=[x0,y0,x1,y1]（整屏 norm1000，"
            "x0,y0 左上角，x1,y1 右下角；一般占屏幕中部大部分区域）。",
            "在画布坐标系内（0..1000，x 向右、y 向下，左上为 0,0，右下为 1000,1000）用多条笔画绘制目标。",
            "技巧：",
            "- 圆/椭圆：用 10–18 个点绕一圈，closed=true，smooth=true（例如画头、眼睛、鼻子、身体、耳朵）。",
            "- 曲线/轮廓：用 8–30 个点，smooth=true；直线/短线用 2–4 个点，smooth=false 或 true 均可。",
            "- 先画大轮廓，再画内部细节；笔画要连贯、坐标保持在画布 40..960 内，避免涂满整个画布；不要写文字。",
            "- 如果画动物（如小熊猫）：圆头 + 两只尖耳朵 + 眼圈/眼睛 + 鼻子 + 嘴 + 圆身体 + 四肢 + 尾巴，使用多条 strokes 表示。",
            "只输出一个 JSON 对象，不要解释、不要 Markdown：",
            '{"canvas_norm":[x0,y0,x1,y1],"strokes":[{"closed":false,"smooth":true,"points":[[x,y],...]},...],"reason":"简短原因"}',
        ])
        user_content = self._user_content("\n".join(lines), image_data_url)
        messages = [
            {"role": "system", "content": "你是 MCUAAgent 的绘图规划器。只输出一个合法 JSON 对象，strokes 是真实鼠标拖动路径。"},
            {"role": "user", "content": user_content},
        ]
        try:
            obj = self._json_chat(messages, max_tokens=self.draw_max_tokens)
            raw_strokes = obj.get("strokes")
            if isinstance(raw_strokes, dict):
                raw_strokes = [raw_strokes]
            if not isinstance(raw_strokes, list) or not raw_strokes:
                raise DeepSeekError("绘图响应缺少 strokes 数组")
            strokes: list[dict] = []
            for st in raw_strokes[:60]:
                if isinstance(st, list):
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
                raise DeepSeekError("绘图响应中没有有效笔画（每条至少 2 个点）")
            canvas = obj.get("canvas_norm") or obj.get("canvas")
            cn = None
            if isinstance(canvas, (list, tuple)) and len(canvas) == 4:
                try:
                    vals = [max(0.0, min(1000.0, float(v))) for v in canvas]
                    if abs(vals[2] - vals[0]) >= 20 and abs(vals[3] - vals[1]) >= 20:
                        cn = [min(vals[0], vals[2]), min(vals[1], vals[3]),
                              max(vals[0], vals[2]), max(vals[1], vals[3])]
                except (TypeError, ValueError):
                    cn = None
            return {
                "ok": True, "canvas_norm": cn, "strokes": strokes,
                "count": len(strokes), "total_points": sum(len(s["points"]) for s in strokes),
                "reason": str(obj.get("reason") or "")[:240], "raw": obj,
                "latency_ms": int((time.perf_counter() - t0) * 1000),
            }
        except Exception as e:
            return {"ok": False, "error": str(e), "latency_ms": int((time.perf_counter() - t0) * 1000)}

    def noul(self, image_data_url: str, instruction: str, state: dict) -> tuple[Optional[float], int, str]:
        t0 = time.perf_counter()
        prompt = (
            f"应用/窗口：{(state or {}).get('app', '')} / {(state or {}).get('window', '')}\n"
            f"判断问题：{instruction}\n"
            '请结合截图只输出一个 JSON 对象：{"score":0.0到1.0,"reason":"简短原因"}，score 表示该判断为真的概率。'
        )
        messages = [
            {"role": "system", "content": "你是 MCUAAgent 的全 DeepSeek 校验器。只输出一个合法 JSON 对象。"},
            {"role": "user", "content": self._user_content(prompt, image_data_url)},
        ]
        try:
            obj = self._json_chat(messages)
            val = _parse_noul_value(obj.get("score", obj.get("p_true", obj.get("noul"))))
            lat = int((time.perf_counter() - t0) * 1000)
            if val is None:
                return None, lat, "响应中无法解析 noul score"
            return _clamp01(val), lat, ""
        except Exception as e:
            return None, int((time.perf_counter() - t0) * 1000), str(e)

    def tcp_reachable(self) -> tuple[bool, str]:
        from urllib.parse import urlparse
        import socket

        try:
            u = urlparse(self.base_url)
            host = u.hostname or "api.deepseek.com"
            port = u.port or (443 if u.scheme == "https" else 80)
            with socket.create_connection((host, port), timeout=3.0):
                return True, f"{host}:{port} 可连接"
        except Exception as e:
            return False, f"{self.base_url} 不可达: {e}"
