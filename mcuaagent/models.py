"""Core data models shared across layers (no macOS dependencies here)."""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field, asdict, fields, is_dataclass
from typing import Any, Optional


class MCUAAgentError(Exception):
    """Base error for the agent."""


class ObservationError(MCUAAgentError):
    """Raised when the screen / accessibility observation cannot be captured."""


class ConfigError(MCUAAgentError):
    """Raised for invalid configuration."""


def _dc_to_dict(obj: Any) -> Any:
    if is_dataclass(obj):
        out = {}
        for f in fields(obj):
            if f.name in ("ref", "screenshot", "client", "node_ref"):
                continue
            out[f.name] = _dc_to_dict(getattr(obj, f.name))
        return out
    if isinstance(obj, dict):
        return {k: _dc_to_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_dc_to_dict(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
@dataclass
class Rect:
    """Axis-aligned rectangle. Units depend on context (pt or norm1000)."""

    x: float
    y: float
    w: float
    h: float

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.w / 2.0, self.y + self.h / 2.0)

    @property
    def right(self) -> float:
        return self.x + self.w

    @property
    def bottom(self) -> float:
        return self.y + self.h

    @property
    def area(self) -> float:
        return max(0.0, self.w) * max(0.0, self.h)

    def iou(self, other: "Rect") -> float:
        x1 = max(self.x, other.x)
        y1 = max(self.y, other.y)
        x2 = min(self.right, other.right)
        y2 = min(self.bottom, other.bottom)
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    def contains_point(self, x: float, y: float) -> bool:
        return self.x <= x <= self.right and self.y <= y <= self.bottom

    def to_list(self) -> list[float]:
        return [round(self.x, 2), round(self.y, 2), round(self.w, 2), round(self.h, 2)]

    def to_dict(self) -> dict:
        return {"x": round(self.x, 2), "y": round(self.y, 2), "w": round(self.w, 2), "h": round(self.h, 2)}

    @classmethod
    def from_dict(cls, d: dict) -> "Rect":
        return cls(float(d["x"]), float(d["y"]), float(d["w"]), float(d["h"]))


# ---------------------------------------------------------------------------
# Observation
# ---------------------------------------------------------------------------
@dataclass
class WindowInfo:
    window_id: int
    pid: int
    owner_name: str = ""
    title: str = ""
    layer: int = 0
    bounds: Rect = field(default_factory=lambda: Rect(0, 0, 0, 0))  # global points, top-left origin
    is_onscreen: bool = True
    alpha: float = 1.0
    sharing_state: int = 1  # kCGWindowSharingState: 0 = 禁止屏幕捕获（截图看不到该窗口内容）

    def same_frame(self, other: "WindowInfo | None", tol: float = 1.0) -> bool:
        if other is None:
            return False
        return (
            abs(self.bounds.x - other.bounds.x) <= tol
            and abs(self.bounds.y - other.bounds.y) <= tol
            and abs(self.bounds.w - other.bounds.w) <= tol
            and abs(self.bounds.h - other.bounds.h) <= tol
        )


@dataclass
class AXNode:
    index: int
    role: str = ""
    subrole: str = ""
    title: str = ""
    description: str = ""
    role_description: str = ""
    value: str = ""
    bbox_pt: Optional[Rect] = None  # global points
    enabled: bool = True
    focused: bool = False
    actions: list[str] = field(default_factory=list)
    depth: int = 0
    source: str = "ax"  # ax | dom | ocr
    confidence: float = 1.0
    pid: int = 0  # owning process (screen mode: nodes come from several apps)
    window_id: int = 0  # owning window (0 when unknown)
    ref: Any = field(default=None, repr=False, compare=False)  # AXUIElementRef, runtime only

    @property
    def label(self) -> str:
        """Description fallback chain: Title -> Description -> RoleDescription -> Value."""
        for v in (self.title, self.description, self.value, self.role_description):
            v = (v or "").strip()
            if v:
                return v
        return ""

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "role": self.role,
            "subrole": self.subrole,
            "title": self.title,
            "description": self.description,
            "role_description": self.role_description,
            "value": self.value[:300],
            "bbox_pt": self.bbox_pt.to_dict() if self.bbox_pt else None,
            "enabled": self.enabled,
            "focused": self.focused,
            "actions": list(self.actions),
            "depth": self.depth,
            "source": self.source,
            "confidence": round(self.confidence, 3),
            "pid": self.pid,
            "window_id": self.window_id,
        }


@dataclass
class AXTree:
    nodes: list[AXNode] = field(default_factory=list)
    truncated: bool = False
    elapsed_ms: int = 0
    error: str = ""
    app_pid: int = 0
    enhanced_attempted: bool = False
    skipped_menu_bars: int = 0

    def interactive_count(self) -> int:
        from .candidates.builder import is_interactive_node  # local import to avoid cycle

        return sum(1 for n in self.nodes if is_interactive_node(n))

    def texts(self) -> list[str]:
        out = []
        for n in self.nodes:
            for v in (n.title, n.description, n.value, n.role_description):
                if v and v.strip():
                    out.append(v.strip())
        return out

    def to_dict(self, include_nodes: bool = True) -> dict:
        return {
            "node_count": len(self.nodes),
            "truncated": self.truncated,
            "elapsed_ms": self.elapsed_ms,
            "error": self.error,
            "app_pid": self.app_pid,
            "enhanced_attempted": self.enhanced_attempted,
            "nodes": [n.to_dict() for n in self.nodes] if include_nodes else [],
        }


@dataclass
class Observation:
    obs_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    phase: str = "before"
    captured_at: float = field(default_factory=time.time)
    app_pid: int = 0
    app_name: str = ""
    app_bundle: str = ""
    window: Optional[WindowInfo] = None
    mode: str = "window"  # "window"（按窗口，旧模式）| "screen"（整屏，默认）
    screen_bounds: Optional[Rect] = None  # screen-mode reference frame: main display, global points
    windows: list[WindowInfo] = field(default_factory=list)  # screen mode: visible windows, front-to-back
    capture_protected: list[str] = field(default_factory=list)  # on-screen windows with kCGWindowSharingState=0 (not in screenshots)
    screenshot: Any = field(default=None, repr=False, compare=False)  # PIL.Image, runtime only
    screenshot_path: str = ""
    screenshot_phash: str = ""
    ax: Optional[AXTree] = None
    dom_nodes: list[AXNode] = field(default_factory=list)
    ocr_nodes: list[AXNode] = field(default_factory=list)
    ocr_used: bool = False
    ocr_elapsed_ms: int = 0
    timing_ms: dict = field(default_factory=dict)

    def frame_bounds(self) -> Optional[Rect]:
        """Coordinate reference frame for norm1000: the screen (screen mode) or the window (window mode)."""
        if self.mode == "screen" and self.screen_bounds is not None:
            return self.screen_bounds
        if self.window is not None:
            return self.window.bounds
        return self.screen_bounds

    def to_dict(self, include_nodes: bool = True) -> dict:
        return {
            "obs_id": self.obs_id,
            "phase": self.phase,
            "mode": self.mode,
            "captured_at": self.captured_at,
            "app_pid": self.app_pid,
            "app_name": self.app_name,
            "app_bundle": self.app_bundle,
            "window": {
                "window_id": self.window.window_id,
                "pid": self.window.pid,
                "owner_name": self.window.owner_name,
                "title": self.window.title,
                "bounds": self.window.bounds.to_dict(),
            }
            if self.window
            else None,
            "screen_bounds": self.screen_bounds.to_dict() if self.screen_bounds else None,
            "capture_protected": list(self.capture_protected),
            "windows": [
                {"window_id": w.window_id, "pid": w.pid, "owner_name": w.owner_name, "title": w.title,
                 "layer": w.layer, "bounds": w.bounds.to_dict()}
                for w in self.windows
            ],
            "screenshot_path": self.screenshot_path,
            "screenshot_phash": self.screenshot_phash,
            "ax": self.ax.to_dict(include_nodes=include_nodes) if self.ax else None,
            "dom_nodes": [n.to_dict() for n in self.dom_nodes] if include_nodes else [],
            "ocr_used": self.ocr_used,
            "ocr_elapsed_ms": self.ocr_elapsed_ms,
            "ocr_nodes": [n.to_dict() for n in self.ocr_nodes] if include_nodes and self.ocr_used else [],
            "timing_ms": self.timing_ms,
        }


# ---------------------------------------------------------------------------
# Candidates & decisions
# ---------------------------------------------------------------------------
@dataclass
class Candidate:
    id: str
    source: str  # ax | dom | ocr
    text: str
    role: str = ""
    role_description: str = ""
    actions: list[str] = field(default_factory=list)
    bbox_pt: Optional[Rect] = None  # global points
    bbox_norm: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # x, y, w, h in 0..1000
    point_norm: tuple[float, float] = (0.0, 0.0)  # center, 0..1000
    score: float = 0.0
    enabled: bool = True
    fingerprint: str = ""
    rank: int = 0
    merged_from: list[str] = field(default_factory=list)
    pid: int = 0  # owning process (screen mode)
    window_id: int = 0  # owning window (0 = unknown, e.g. OCR)
    ax_ref: Any = field(default=None, repr=False, compare=False)  # AXUIElementRef for AX candidates

    def criteria_entry(self) -> dict:
        return {
            "text": self.text,
            "region": {"image": 0, "point": [round(self.point_norm[0], 1), round(self.point_norm[1], 1)]},
        }

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "rank": self.rank,
            "source": self.source,
            "text": self.text,
            "role": self.role,
            "role_description": self.role_description,
            "actions": list(self.actions),
            "bbox_pt": self.bbox_pt.to_dict() if self.bbox_pt else None,
            "bbox_norm": [round(v, 1) for v in self.bbox_norm],
            "point_norm": [round(self.point_norm[0], 1), round(self.point_norm[1], 1)],
            "score": round(self.score, 4),
            "fingerprint": self.fingerprint,
            "merged_from": list(self.merged_from),
            "pid": self.pid,
            "window_id": self.window_id,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Candidate":
        return cls(
            id=d["id"],
            source=d.get("source", "ax"),
            text=d.get("text", ""),
            role=d.get("role", ""),
            role_description=d.get("role_description", ""),
            actions=list(d.get("actions", [])),
            bbox_pt=Rect.from_dict(d["bbox_pt"]) if d.get("bbox_pt") else None,
            bbox_norm=tuple(d.get("bbox_norm", (0, 0, 0, 0))),
            point_norm=tuple(d.get("point_norm", (0, 0))),
            score=d.get("score", 0.0),
            enabled=d.get("enabled", True),
            fingerprint=d.get("fingerprint", ""),
            rank=d.get("rank", 0),
            merged_from=list(d.get("merged_from", [])),
            pid=int(d.get("pid", 0) or 0),
            window_id=int(d.get("window_id", 0) or 0),
        )


@dataclass
class Decision:
    choice: str = "none"
    p_none: float = 0.0
    confidence: float = 0.0
    done: float = 0.0
    latency_ms: int = 0
    error: str = ""
    raw_excerpt: str = ""
    probs: dict = field(default_factory=dict)  # normalized probability distribution over candidate ids (+ "none")
    cache_hit: bool = False  # decide LRU cache hit (P0-5)
    raw: Any = field(default=None, repr=False)

    @property
    def ok(self) -> bool:
        return not self.error

    def to_dict(self) -> dict:
        top = sorted(self.probs.items(), key=lambda kv: -kv[1])[:6] if self.probs else []
        return {
            "choice": self.choice,
            "p_none": round(self.p_none, 4),
            "confidence": round(self.confidence, 4),
            "done": round(self.done, 4),
            "latency_ms": self.latency_ms,
            "error": self.error,
            "top_probs": [[k, round(v, 4)] for k, v in top],
            "cache_hit": bool(self.cache_hit),
            "raw_excerpt": self.raw_excerpt[:2000],
        }


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------
@dataclass
class PlanStep:
    id: int
    instruction: str
    need_text: bool = False
    text_intent: Optional[str] = None
    action_hint: str = "click"  # click | open_app | scroll | type_and_enter | type_and_send | send
    app_target: Optional[str] = None  # for open_app: app name or bundle id
    expect: Optional[dict] = None  # verification expectation, e.g. {"type": "window_title_contains", "value": "张三"}
    # scroll/swipe parameters (action_hint == "scroll"); None -> use config `scroll.*` defaults
    scroll_dy: Optional[float] = None  # 负=向下滚，正=向上滚；若设置 speed>0 则仅用其符号定方向
    scroll_dx: Optional[float] = None  # 水平方向
    scroll_duration_s: Optional[float] = None  # 持续时间秒；None=配置默认
    scroll_speed: Optional[float] = None  # 速度（unit/s）；>0 时总距离 = speed × duration_s；None=配置默认
    scroll_unit: Optional[str] = None  # line | pixel；None=配置默认
    # freehand drawing (action_hint == "draw"); strokes JSON is generated by DeepSeek plan_drawing at runtime
    draw_duration_s: Optional[float] = None
    draw_speed: Optional[float] = None

    def to_dict(self) -> dict:
        out = {
            "id": self.id,
            "instruction": self.instruction,
            "need_text": self.need_text,
            "text_intent": self.text_intent,
            "action_hint": self.action_hint,
            "app_target": self.app_target,
            "expect": self.expect,
        }
        if self.action_hint == "scroll":
            out.update({
                "scroll_dy": self.scroll_dy, "scroll_dx": self.scroll_dx,
                "scroll_duration_s": self.scroll_duration_s, "scroll_speed": self.scroll_speed,
                "scroll_unit": self.scroll_unit,
            })
        if self.action_hint == "draw":
            out.update({"draw_duration_s": self.draw_duration_s, "draw_speed": self.draw_speed})
        return out

    @classmethod
    def from_dict(cls, d: dict, default_id: int = 1) -> "PlanStep":
        def _opt_f(name):
            v = d.get(name)
            try:
                return float(v) if v is not None and v != "" else None
            except (TypeError, ValueError):
                return None

        return cls(
            id=int(d.get("id", default_id)),
            instruction=str(d.get("instruction", "")).strip(),
            need_text=bool(d.get("need_text", False)),
            text_intent=d.get("text_intent"),
            action_hint=str(d.get("action_hint") or "click"),
            app_target=d.get("app_target"),
            expect=d.get("expect") if isinstance(d.get("expect"), dict) else None,
            scroll_dy=_opt_f("scroll_dy"), scroll_dx=_opt_f("scroll_dx"),
            scroll_duration_s=_opt_f("scroll_duration_s"), scroll_speed=_opt_f("scroll_speed"),
            scroll_unit=(str(d.get("scroll_unit")).lower() if d.get("scroll_unit") in ("line", "pixel") else None),
            draw_duration_s=_opt_f("draw_duration_s"), draw_speed=_opt_f("draw_speed"),
        )


@dataclass
class Plan:
    goal: str
    steps: list[PlanStep] = field(default_factory=list)
    done_rule: dict = field(default_factory=dict)
    version: int = 0
    cursor: int = 0
    source: str = "llm_plan"
    direct_answer: str = ""  # non-empty -> task is pure Q&A/chat, no GUI actions needed
    clarification_question: str = ""  # non-empty -> planner needs user clarification before acting
    clarification_options: list[str] = field(default_factory=list)

    def current(self) -> Optional[PlanStep]:
        if not self.steps:
            return None
        idx = max(0, min(self.cursor, len(self.steps) - 1))
        return self.steps[idx]

    def is_finished(self) -> bool:
        """True once every subgoal has been completed (cursor moved past the last step)."""
        return self.cursor >= len(self.steps)

    def advance(self) -> None:
        # Cursor may move to len(steps): the next loop iteration is then a pure completion check
        # (rule_done / 2B done) and must NOT re-run direct steps such as open_app.
        if self.steps:
            self.cursor = min(self.cursor + 1, len(self.steps))

    def done_question(self) -> str:
        """Human readable completion question used for the 2B `done` noul question."""
        parts = []
        rule = self.done_rule or {}
        checks = rule.get("checks") if isinstance(rule, dict) else None
        if isinstance(checks, list) and checks:
            for c in checks:
                if not isinstance(c, dict):
                    continue
                t, v = c.get("type", ""), c.get("value")
                if t == "app":
                    parts.append(f"前台应用是 {v}")
                elif t == "window_title_contains":
                    parts.append(f"窗口标题包含「{v}」")
                elif t in ("text_visible", "ax_value_contains"):
                    parts.append(f"界面上出现「{v}」")
                elif t == "element_exists":
                    parts.append(f"界面上存在「{v}」")
        if parts:
            return "当前界面是否已满足：" + "、".join(parts) + "？"
        return f"当前界面是否已经完成目标「{self.goal}」？"

    def to_dict(self) -> dict:
        return {
            "goal": self.goal,
            "steps": [s.to_dict() for s in self.steps],
            "done_rule": self.done_rule,
            "version": self.version,
            "cursor": self.cursor,
            "source": self.source,
            "direct_answer": self.direct_answer,
            "clarification_question": self.clarification_question,
            "clarification_options": list(self.clarification_options or []),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Plan":
        steps = [PlanStep.from_dict(s, i + 1) for i, s in enumerate(d.get("steps", []))]
        raw_opts = d.get("clarification_options") or []
        opts = [str(x).strip() for x in raw_opts if str(x).strip()] if isinstance(raw_opts, list) else []
        return cls(
            goal=str(d.get("goal", "")),
            steps=steps,
            done_rule=d.get("done_rule") if isinstance(d.get("done_rule"), dict) else {},
            version=int(d.get("version", 0)),
            cursor=int(d.get("cursor", 0)),
            source=str(d.get("source", "llm_plan")),
            direct_answer=str(d.get("direct_answer") or ""),
            clarification_question=str(d.get("clarification_question") or ""),
            clarification_options=opts,
        )


# ---------------------------------------------------------------------------
# Action / verification results
# ---------------------------------------------------------------------------
@dataclass
class ActionResult:
    action_id: str = field(default_factory=lambda: "act_" + uuid.uuid4().hex[:8])
    type: str = "click"  # axpress | click | double_click | right_click | scroll | press_key | type_text | open_app
    candidate_id: str = ""
    fingerprint: str = ""
    point_norm: Optional[list[float]] = None
    method: str = ""  # axpress | cgEvent | clipboard | open | dry_run
    result: str = "ok"  # ok | failed | blocked | not_executed
    latency_ms: int = 0
    error: str = ""
    safety_decision: str = "allow"  # allow | block | confirm
    safety_rule: str = ""
    text: str = ""
    steps: list[dict] = field(default_factory=list)  # optional sub-action records

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RuleResult:
    status: str = "UNKNOWN"  # PASS | FAIL | UNKNOWN
    rule: str = ""
    evidence: list[dict] = field(default_factory=list)
    reason: str = ""

    @property
    def passed(self) -> bool:
        return self.status == "PASS"

    @property
    def failed(self) -> bool:
        return self.status == "FAIL"

    def to_dict(self) -> dict:
        return {"status": self.status, "rule": self.rule, "evidence": self.evidence, "reason": self.reason}


@dataclass
class VerificationResult:
    rule: RuleResult = field(default_factory=RuleResult)
    noul_score: Optional[float] = None
    passed: bool = False
    noul_dissent: bool = False
    weak: bool = False
    verify_mode: str = "rule_first"
    reason: str = ""
    # noul policy / timing (added for P0-1/P0-4; additive, old trace readers ignore unknown keys)
    noul_policy: str = ""
    noul_skipped: bool = False
    skip_reason: str = ""
    noul_ms: int = 0
    verify_ms: int = 0
    noul_source: str = ""  # separate | merged | "" (not called)

    def to_dict(self) -> dict:
        return {
            "rule": self.rule.to_dict(),
            "noul_score": None if self.noul_score is None else round(self.noul_score, 4),
            "passed": self.passed,
            "noul_dissent": self.noul_dissent,
            "weak": self.weak,
            "verify_mode": self.verify_mode,
            "reason": self.reason,
            "noul_policy": self.noul_policy,
            "noul_skipped": self.noul_skipped,
            "skip_reason": self.skip_reason,
            "noul_ms": self.noul_ms,
            "verify_ms": self.verify_ms,
            "noul_source": self.noul_source,
        }


@dataclass
class RouteResult:
    kind: str  # success | choice | replan | failed | paused
    source: str = ""  # rule | noul | 2b | 2b_dual | llm_pick | llm_replan | plan_direct
    choice: Optional[str] = None
    plan: Optional[Plan] = None
    reason: str = ""
    decision: Optional[Decision] = None
    consumed_fallback: bool = False
    # For grid visual grounding: the synthetic click candidate (not part of the AX/OCR candidate list) and the
    # full GridResult (stages / images / trace summary).
    candidate: Any = field(default=None, repr=False, compare=False)
    grid: Any = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict:
        g = self.grid.to_dict() if self.grid is not None and hasattr(self.grid, "to_dict") else None
        return {
            "kind": self.kind,
            "source": self.source,
            "choice": self.choice,
            "reason": self.reason,
            "decision": self.decision.to_dict() if self.decision else None,
            "consumed_fallback": self.consumed_fallback,
            "candidate": self.candidate.to_dict() if self.candidate is not None and hasattr(self.candidate, "to_dict") else None,
            "grid": g,
            "plan": self.plan.to_dict() if self.plan else None,
        }


@dataclass
class TaskResult:
    task: str
    status: str = "FAILED"  # SUCCESS | FAILED | PAUSED | ABORTED | NEEDS_INPUT
    detail: str = ""
    reason: str = ""
    attribution: str = ""
    steps_used: int = 0
    fallback_used: int = 0
    done_source: str = ""
    trace_dir: str = ""
    started_at: float = field(default_factory=time.time)
    finished_at: float = 0.0
    elapsed_ms: int = 0
    failure_explanation: str = ""  # concise user-facing explanation for FAILED/PAUSED/ABORTED
    clarification_question: str = ""  # non-empty when status == NEEDS_INPUT
    clarification_options: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)
