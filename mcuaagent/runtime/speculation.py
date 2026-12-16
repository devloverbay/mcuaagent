"""Speculative / look-ahead DeepSeek pipeline (全 DeepSeek 超前推理).

Idea
----
While the real executor is about to run step N, we keep `width` (2–3) DeepSeek chat-completion
requests in flight for steps N, N+1, N+2. Request N gets the real annotated screenshot + candidate
IDs; requests N+1 / N+2 are told "previous step(s) have already succeeded" and predict the semantic
next action (target text, shortcut, text to type, expected UI change) for the future screen.

Each request streams SSE deltas (`reasoning_delta` / `content_delta`) as `spec` events, then a
parsed `SpecPrediction` future. When the real executor reaches step N+1 after observing the actual
new screen, `reconcile()` maps the predicted semantic target onto the actual candidate list. On a
hit we execute without waiting for a fresh model call; on a miss the stale window is cancelled and
restarted from the real observation (one synchronous DeepSeek call), keeping correctness first.

The engine never executes actions itself; the executor remains strictly sequential and every
candidate is still validated against the real screen and SafetyGuard.
"""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from ..candidates.rank import normalize_text, text_match_score
from ..models import Candidate, Plan
from ..decision.client_2b import _maybe_json


def _clamp01(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, f))


@dataclass
class SpecPrediction:
    step_index: int
    action_type: str = "click"  # click | open_app | type_text | press_key | key | send | done | none
    candidate_id: Optional[str] = None
    target_text: str = ""
    shortcut: str = ""
    text: str = ""
    expect: str = ""
    confidence: float = 0.0
    done: float = 0.0
    reason: str = ""
    latency_ms: int = 0
    error: str = ""
    raw: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "step_index": self.step_index, "action_type": self.action_type,
            "candidate_id": self.candidate_id, "target_text": self.target_text,
            "shortcut": self.shortcut, "text": self.text, "expect": self.expect,
            "confidence": self.confidence, "done": self.done, "reason": self.reason,
            "latency_ms": self.latency_ms, "error": self.error,
        }


def _shortcut_combo(text: str) -> str:
    s = (text or "").strip().lower().replace(" ", "")
    s = s.replace("command", "cmd").replace("cmd+", "cmd+")
    s = s.replace("⌘", "cmd+").replace("⇧", "shift+").replace("⌥", "alt+").replace("⌃", "ctrl+")
    s = s.replace("⏎", "return").replace("↩", "return").replace("⎋", "escape").replace("␣", "space")
    s = s.replace("＋", "+").replace("+", "+")
    parts = [p for p in s.split("+") if p]
    order = {"cmd": 0, "shift": 1, "alt": 2, "ctrl": 3}
    mods = sorted([p for p in parts if p in order], key=lambda p: order[p])
    rest = [p for p in parts if p not in order]
    return "+".join(mods + rest)


def _candidate_key_combo(c: Candidate) -> str:
    for a in c.actions or []:
        if isinstance(a, str) and a.upper().startswith("KEY:"):
            return _shortcut_combo(a.split(":", 1)[1])
    return ""


def reconcile_prediction(
    pred: Optional[SpecPrediction],
    candidates: list[Candidate],
    *,
    threshold: float = 0.5,
) -> tuple[Optional[Candidate], str]:
    """Map a speculative prediction onto the real candidate list of the actual current screen."""
    if pred is None or pred.error:
        return None, "no_prediction"
    valid = {c.id: c for c in candidates}
    # 1) grounded choice from the request that saw the real candidates
    if pred.candidate_id and pred.candidate_id in valid:
        c = valid[pred.candidate_id]
        if pred.action_type in ("press_key", "key", "shortcut") and c.source != "key":
            return None, "action_type_mismatch"
        return c, "candidate_id"
    # 2) keyboard shortcut prediction
    combo = _shortcut_combo(pred.shortcut or (pred.target_text if pred.action_type in ("press_key", "key", "shortcut") else ""))
    if combo and pred.action_type in ("press_key", "key", "shortcut"):
        for c in candidates:
            if c.source == "key" and _candidate_key_combo(c) == combo:
                return c, "shortcut_combo"
    # 3) semantic target text -> actual candidate text
    target = (pred.target_text or pred.text or "").strip()
    if target:
        tn = normalize_text(target)
        best: Optional[Candidate] = None
        best_score = 0.0
        key_intent = pred.action_type in ("press_key", "key", "shortcut") or "快捷键" in target or any(
            s in target for s in ("⌘", "⇧", "⌥", "cmd", "command")
        )
        low_target = target.lower()
        dock_intent = any(k in low_target for k in ("程序坞", "dock", "底部图标", "托盘"))
        menu_intent = any(k in low_target for k in ("菜单", "menu"))
        control_roles = {"AXButton", "AXLink", "AXCheckBox", "AXRadioButton", "AXPopUpButton", "AXMenuButton", "AXTabGroup"}
        for c in candidates:
            if c.source == "key" and not key_intent:
                continue
            role = str(c.role or "")
            # Context nouns must not match the wrong UI surface:
            # e.g. target "备忘录窗口左上角的绿色全屏按钮" must NOT match the Dock's "备忘录" icon.
            if role == "AXDockItem" and not dock_intent:
                continue
            if role in ("AXMenuBarItem", "AXMenuItem") and not menu_intent:
                continue
            cn = normalize_text(c.text)
            if not cn:
                continue
            quoted = any(f"{a}{c.text.strip()}{b}" in target for a, b in (("「", "」"), ("『", "』"), ("“", "”"), ('"', '"'), ("'", "'")))
            if tn == cn:
                score = 0.95
            elif len(tn) >= 2 and tn in cn:  # candidate is more specific than the predicted phrase
                score = 0.85
            elif len(cn) >= 2 and cn in tn:  # candidate is a shorter label inside a long description
                # require quotes / high coverage / a real button-like role; otherwise a generic app/context noun would win
                coverage = len(cn) / max(1, len(tn))
                if quoted or coverage >= 0.5 or role in control_roles:
                    score = 0.85
                else:
                    score = min(0.45, text_match_score(c.text, target) * 0.6)
            else:
                score = text_match_score(c.text, target)
                if c.role_description:
                    score = max(score, text_match_score(f"{c.text} {c.role_description}", target) * 0.95)
            if score > best_score:
                best, best_score = c, score
        if best is not None and best_score >= float(threshold):
            return best, f"target_text:{best_score:.2f}"
        return None, f"target_miss:{best_score:.2f}"
    return None, "no_target"


class SpeculativeEngine:
    """Rolling window of up to `width` (2–3) in-flight DeepSeek look-ahead requests."""

    def __init__(
        self,
        cfg,
        chat_fn: Callable[..., dict],
        *,
        on_event: Optional[Callable[[dict], None]] = None,
    ):
        get = cfg.get if hasattr(cfg, "get") else (lambda k, d=None: d)
        self.width = int(get("speculation.width", 3) or 3)
        if self.width not in (2, 3):
            self.width = max(2, min(3, self.width))
        self.max_tokens = int(get("speculation.max_tokens", 700) or 700)
        self.wait_s = float(get("speculation.wait_s", 20.0) or 20.0)
        self.match_threshold = float(get("speculation.match_threshold", 0.5) or 0.5)
        self.chat_fn = chat_fn
        self.on_event = on_event
        self._pool = ThreadPoolExecutor(max_workers=max(4, self.width + 1), thread_name_prefix="mcuaagent-spec")
        self._lock = threading.RLock()
        self._tickets: dict[int, Future] = {}
        self._active: set[int] = set()
        self._plan_version: Optional[int] = None
        self._closed = False
        self._events: list[dict] = []
        self._round = 0
        self.stats = {"requests": 0, "hit": 0, "miss": 0, "cancelled": 0, "events": 0, "width": self.width}

    # ------------------------------------------------------------------ events
    def _emit(self, ev: dict) -> None:
        ev.setdefault("ts", time.time())
        self._events.append(ev)
        if len(self._events) > 500:
            del self._events[:250]
        if self.on_event:
            try:
                self.on_event(ev)
            except Exception:
                pass

    def events(self) -> list[dict]:
        with self._lock:
            return list(self._events)

    # ------------------------------------------------------------------ prompt
    def _build_messages(
        self,
        *,
        idx: int,
        cursor: int,
        task: str,
        plan: Plan,
        history: list[dict],
        obs_summary: dict,
        candidates: list[Candidate],
        image_data_url: Optional[str],
        has_image: bool,
    ) -> list[dict]:
        steps = list(plan.steps or [])
        every = []
        for i, s in enumerate(steps):
            mark = "  <-- 你负责预测这一步" if i == idx else ("  (已假设成功)" if i < idx else "")
            every.append(f"{i + 1}. [{s.action_hint}{' need_text' if s.need_text else ''}] {s.instruction}{mark}")
        lines = [
            f"用户任务：{task}",
            f"目标：{plan.goal}",
            "计划骤：\n" + "\n".join(every),
        ]
        if history:
            lines.append("已实际执行的最近步骤：")
            for h in history[-4:]:
                lines.append(
                    f"- step={h.get('step')} {str(h.get('instruction', ''))[:50]} | 动作={h.get('action', '')} | "
                    f"选择={h.get('choice', '')} | 通过={h.get('passed')} | {str(h.get('reason', ''))[:80]}"
                )
        lines.append("当前真实屏幕摘要（JSON）：" + json.dumps(obs_summary, ensure_ascii=False)[:1600])
        if idx == cursor:
            lines.append("你负责的是下一个要实际执行的子目标，下面是当前真实画面的候选控件（可填 candidate_id）：")
            for c in candidates:
                rd = f"；{c.role_description}" if c.role_description and c.role_description != c.role else ""
                lines.append(f"  - {c.id}: {c.text}（{c.role or c.source}{rd}）")
            if not candidates:
                lines.append("  （没有候选）")
        else:
            gap = idx - cursor
            lines.append(
                f"这是超前推理：假设前面的 {gap} 个步骤都已经执行成功（不用等真实结果，也不用重复它们），"
                f"请预测第 {idx + 1} 个计划步骤在当前真实画面之后的新界面上应该做什么。"
                "此时还没有新画面的真实候选 id，不要编造 candidate_id；请用 target_text 写清新界面上应操作的可见文字/控件描述。"
            )
            if candidates:
                sample = "、".join(c.text for c in candidates[:12] if c.text)
                lines.append(f"（参考：起点画面上的候选有：{sample}）")
        lines.append(
            "只输出一个 JSON 对象：\n"
            '{"action_type":"click|type_text|press_key|open_app|send|done|none",'
            '"candidate_id":"仅当给了候选列表时填候选id，否则 null",'
            '"target_text":"新界面上应点击/聚焦的可见文字或控件描述",'
            '"shortcut":"如果按快捷键则填如 cmd+n，否则空",'
            '"text":"如果需要输入文字则填要输入的内容",'
            '"expect":"执行后预期的界面变化（用于校验）",'
            '"confidence":0.0到1.0,"done":0.0到1.0,"reason":"简短原因"}'
        )
        text = "\n".join(lines)
        if image_data_url:
            user_content: Any = [
                {"type": "text", "text": text},
                {"type": "image_url", "image_url": {"url": image_data_url}},
            ]
        else:
            user_content = text
        return [
            {"role": "system", "content": "你是 MCUAAgent 的超前推理引擎。只输出一个合法 JSON 对象，不要 Markdown 代码块。"},
            {"role": "user", "content": user_content},
        ]

    # ------------------------------------------------------------------ worker
    def _parse_prediction(self, obj: Any, idx: int, latency_ms: int) -> SpecPrediction:
        if not isinstance(obj, dict):
            obj = {}
        action = str(obj.get("action_type") or obj.get("action") or "click").strip().lower()
        cid = obj.get("candidate_id", obj.get("choice"))
        if not isinstance(cid, str) or cid.strip().lower() in ("", "none", "null"):
            cid = None
        else:
            cid = cid.strip()
        return SpecPrediction(
            step_index=idx, action_type=action, candidate_id=cid,
            target_text=str(obj.get("target_text") or obj.get("target") or "").strip(),
            shortcut=str(obj.get("shortcut") or "").strip(),
            text=str(obj.get("text") or "").strip(),
            expect=str(obj.get("expect") or "").strip(),
            confidence=_clamp01(obj.get("confidence"), 0.5),
            done=_clamp01(obj.get("done"), 0.0),
            reason=str(obj.get("reason") or "")[:240],
            latency_ms=latency_ms, raw=obj if isinstance(obj, dict) else {},
        )

    def _call_chat(self, messages: list[dict], on_delta: Callable[[dict], None]) -> dict:
        try:
            res = self.chat_fn(messages, on_event=on_delta, max_tokens=self.max_tokens)
        except TypeError:
            res = self.chat_fn(messages)
        if isinstance(res, str):
            parsed = _maybe_json(res)
            if not isinstance(parsed, dict):
                raise ValueError(f"speculative output is not JSON: {res[:120]}")
            return parsed
        if isinstance(res, dict):
            return res
        raise ValueError(f"unexpected chat_fn result: {type(res).__name__}")

    def _worker(self, idx: int, messages: list[dict], active_key: int) -> SpecPrediction:
        t0 = time.perf_counter()
        self._emit({"type": "spec", "kind": "start", "step_index": idx, "round": active_key, "width": self.width})

        def on_delta(ev: dict) -> None:
            with self._lock:
                if idx not in self._active:
                    return
                self.stats["events"] += 1
            self._emit({
                "type": "spec", "kind": "delta", "step_index": idx, "round": active_key,
                "field": ev.get("type", "content_delta"), "delta": ev.get("delta", ""),
            })

        try:
            obj = self._call_chat(messages, on_delta)
            pred = self._parse_prediction(obj, idx, int((time.perf_counter() - t0) * 1000))
        except Exception as e:
            pred = SpecPrediction(step_index=idx, error=f"{type(e).__name__}: {e}",
                                  latency_ms=int((time.perf_counter() - t0) * 1000))
        with self._lock:
            still_active = idx in self._active
        if still_active:
            self._emit({"type": "spec", "kind": "error" if pred.error else "ready",
                        "step_index": idx, "round": active_key, "prediction": pred.to_dict()})
        return pred

    # ------------------------------------------------------------------ window management
    def _cancel_locked(self, from_idx: Optional[int] = None) -> None:
        for idx in list(self._tickets.keys()):
            if from_idx is not None and idx < from_idx:
                continue
            fut = self._tickets.pop(idx)
            self._active.discard(idx)
            if not fut.done():
                fut.cancel()
                self.stats["cancelled"] += 1

    def ensure(
        self,
        *,
        task: str,
        plan: Plan,
        history: list[dict],
        obs_summary: dict,
        cursor: int,
        candidates: Optional[list[Candidate]] = None,
        image_data_url: Optional[str] = None,
        force_restart: bool = False,
    ) -> None:
        """Make sure look-ahead requests for plan indices [cursor, cursor+width) are in flight/ready."""
        with self._lock:
            if self._closed:
                return
            ver = int(getattr(plan, "version", 0) or 0)
            if force_restart or self._plan_version != ver:
                self._cancel_locked()
                self._plan_version = ver
                self._round += 1
            steps = list(plan.steps or [])
            total = len(steps)
            if cursor >= total:
                self._cancel_locked(from_idx=cursor)
                return
            # Drop only tickets that are now behind the real cursor or beyond this plan; keep the
            # still-valid look-ahead tickets for indices >= cursor (rolling window, no extra requests).
            for idx in list(self._tickets.keys()):
                if idx < cursor or idx >= total:
                    fut = self._tickets.pop(idx)
                    self._active.discard(idx)
                    if not fut.done():
                        fut.cancel()
                        self.stats["cancelled"] += 1
            cand_snapshot = list(candidates or [])
            for idx in range(cursor, min(total, cursor + self.width)):
                if idx in self._tickets:
                    continue
                messages = self._build_messages(
                    idx=idx, cursor=cursor, task=task, plan=plan, history=list(history or []),
                    obs_summary=dict(obs_summary or {}), candidates=cand_snapshot,
                    image_data_url=image_data_url, has_image=bool(image_data_url),
                )
                self._active.add(idx)
                self.stats["requests"] += 1
                fut = self._pool.submit(self._worker, idx, messages, self._round)
                self._tickets[idx] = fut

    def future(self, idx: int) -> Optional[Future]:
        with self._lock:
            return self._tickets.get(idx)

    def wait(self, idx: int, timeout: Optional[float] = None) -> Optional[SpecPrediction]:
        """Wait for the prediction of `idx` (blocking at most timeout) and consume its ticket."""
        fut = self.future(idx)
        if fut is None:
            return None
        try:
            pred = fut.result(timeout=self.wait_s if timeout is None else timeout)
        except FutureTimeout:
            return None
        except Exception as e:
            pred = SpecPrediction(step_index=idx, error=f"{type(e).__name__}: {e}")
        with self._lock:
            if self._tickets.get(idx) is fut:
                self._tickets.pop(idx, None)
                self._active.discard(idx)
            # drop stale tickets for older indices
            for j in [j for j in self._tickets if j < idx]:
                old = self._tickets.pop(j)
                self._active.discard(j)
                if not old.done():
                    old.cancel()
        return pred

    def poll(self, idx: int) -> Optional[SpecPrediction]:
        """Non-blocking peek: returns a prediction only if its ticket is already done."""
        fut = self.future(idx)
        if fut is None or not fut.done():
            return None
        return self.wait(idx, timeout=0.0)

    def cancel_from(self, idx: int) -> None:
        with self._lock:
            self._cancel_locked(from_idx=idx)
            # also drop completed futures at/after idx so they cannot be consumed
            for j in list(self._tickets.keys()):
                if j >= idx:
                    self._tickets.pop(j, None)
                    self._active.discard(j)

    def restart(self, **kwargs) -> None:
        kwargs["force_restart"] = True
        self.ensure(**kwargs)

    def record_hit(self, idx: int, how: str = "") -> None:
        with self._lock:
            self.stats["hit"] += 1
        self._emit({"type": "spec", "kind": "reconciled", "step_index": idx, "hit": True, "how": how})

    def record_miss(self, idx: int, how: str = "") -> None:
        with self._lock:
            self.stats["miss"] += 1
        self._emit({"type": "spec", "kind": "reconciled", "step_index": idx, "hit": False, "how": how})

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True
            self._cancel_locked()
            self._tickets.clear()
        try:
            self._pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
