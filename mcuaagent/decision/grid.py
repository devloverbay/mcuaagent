"""Coarse-to-fine grid visual grounding (L1 整屏粗网格 → L2 放大子网格 → L3 可选点阵 / x-y 精修).

Why: when AX / OCR candidates are sparse (< 8 visual controls) or the candidate-choice 2B decision is
low-confidence, the control tree cannot describe the screen well. This module bypasses the tree entirely and
asks the decision model to localize the target on a rendered grid instead:

  L1: whole screenshot (long side ~1600) with a rows×cols coarse grid; each cell is a bbox candidate
      (ids g1_00…) + `none`; one request also asks noul 「目标是否可见」 and `done`. Low confidence → beam of
      top-k cells.
  L2: for each L1 cell (beam) crop the ORIGINAL image around it (+20–30% padding), upscale to long side
      ~1400 and overlay a sub-grid (g2_00… in crop norm1000) → choice + noul. Best branch is chosen by
      p1 × p2 × visible.
  L3 (optional): crop the winning L2 cell, upscale, and either
        mode="xy"     — overlay 12×12 grid, ask x-column + y-row as two 1D choice questions in ONE request, or
        mode="points" — overlay 12×12 numbered point candidates (g3_000…, region.point) → one choice.
      If L3 fails / target not visible, fall back to the L2 cell center.

All geometry is computed in original screenshot pixels and mapped to global points through the observation's
norm1000 reference frame (`obs.frame_bounds()`), so it works in screen mode (incl. second display offsets) and
window mode alike.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

from PIL import Image, ImageDraw

from ..candidates import coords
from ..candidates.marks import _load_font
from ..mac.capture import data_url_from_pil
from ..models import Candidate, Decision, Observation, Rect
from .client_2b import DEFAULT_DECIDE_MODEL, _extract_scores, _normalize_probabilities, parse_decision, parse_noul_score

NONE_CRITERION = "以上都不是：画面中没有能找到的目标控件 / 位置（选择 none）"

GRID_COLORS = {
    "L1": {"line": (236, 72, 153), "chip": (190, 24, 93), "text": (255, 255, 255)},
    "L2": {"line": (14, 165, 233), "chip": (2, 132, 199), "text": (255, 255, 255)},
    "L3": {"line": (245, 158, 11), "chip": (180, 83, 9), "text": (255, 255, 255)},
}


# --------------------------------------------------------------------------- config / specs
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


def parse_grid_spec(value: Any, default: int = 8, max_cells: int = 144) -> tuple[int, int]:
    """Parse a grid spec into (rows, cols). Accepts int n, "8x6"/"8×6"/"8,6", {"rows":..,"cols":..} or [r, c]."""
    rows = cols = int(default)
    try:
        if isinstance(value, dict):
            rows = int(value.get("rows", value.get("r", default)))
            cols = int(value.get("cols", value.get("c", default)))
        elif isinstance(value, (list, tuple)) and len(value) >= 2:
            rows, cols = int(value[0]), int(value[1])
        elif isinstance(value, str) and value.strip():
            s = value.strip().lower().replace("×", "x").replace("*", "x").replace(",", "x").replace(" ", "")
            if "x" in s:
                a, b = s.split("x", 1)
                rows, cols = int(a), int(b)
            else:
                rows = cols = int(s)
        elif value is not None:
            rows = cols = int(value)
    except (TypeError, ValueError):
        rows = cols = int(default)
    rows = max(2, min(16, rows))
    cols = max(2, min(16, cols))
    if rows * cols > max(1, int(max_cells)):
        n = max(2, int(int(max_cells) ** 0.5))
        rows = min(rows, n)
        cols = min(cols, n)
    return rows, cols


def grid_ids(rows: int, cols: int, prefix: str) -> list[str]:
    """Row-major candidate ids: prefix_00 … (3 digits when there are > 99 cells, e.g. 12×12 points g3_000)."""
    n = rows * cols
    width = 3 if n > 99 else 2
    return [f"{prefix}_{i:0{width}d}" for i in range(n)]


def grid_index(cid: str) -> int:
    return int(str(cid).rsplit("_", 1)[1])


def cell_bbox_norm(rows: int, cols: int, index: int) -> tuple[float, float, float, float]:
    r, c = divmod(int(index), int(cols))
    return (c * 1000.0 / cols, r * 1000.0 / rows, 1000.0 / cols, 1000.0 / rows)


def cell_center_norm(rows: int, cols: int, index: int) -> tuple[float, float]:
    r, c = divmod(int(index), int(cols))
    return ((c + 0.5) * 1000.0 / cols, (r + 0.5) * 1000.0 / rows)


# --------------------------------------------------------------------------- image helpers
def fit_long_side(image: Image.Image, max_side: int, *, allow_upscale: bool = True) -> Image.Image:
    """Resize so the long side equals max_side (Lanczos). If allow_upscale=False, only downscales."""
    w, h = image.size
    long_side = max(w, h)
    if max_side <= 0 or long_side <= 0:
        return image
    if long_side == max_side:
        return image
    if long_side < max_side and not allow_upscale:
        return image
    scale = float(max_side) / float(long_side)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    return image.resize((nw, nh), Image.LANCZOS)


def _draw_chip(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, font, *, fill, color, pad_x: int = 4, pad_y: int = 2):
    x, y = xy
    try:
        tw = draw.textlength(text, font=font)
    except Exception:
        tw = len(text) * (font.size if hasattr(font, "size") else 10) * 0.6
    th = getattr(font, "size", 12)
    draw.rectangle([x, y, x + tw + 2 * pad_x, y + th + 2 * pad_y + 2], fill=fill)
    draw.text((x + pad_x, y + pad_y), text, fill=color, font=font)


def render_choice_grid(image: Image.Image, rows: int, cols: int, prefix: str, level: str = "L1") -> Image.Image:
    """Overlay a rows×cols grid with per-cell id chips (g1_00 …) in the top-left corner of each cell."""
    img = image.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    w, h = img.size
    colors = GRID_COLORS.get(level, GRID_COLORS["L1"])
    cw, ch = w / cols, h / rows
    font_size = max(11, min(34, int(min(cw, ch) * 0.22)))
    font = _load_font(font_size)
    ids = grid_ids(rows, cols, prefix)
    for r in range(rows):
        for c in range(cols):
            x0, y0 = c * cw, r * ch
            x1, y1 = (c + 1) * cw, (r + 1) * ch
            draw.rectangle([x0, y0, x1, y1], outline=colors["line"], width=3)
            lab = ids[r * cols + c]
            tx, ty = x0 + 4, y0 + 4
            try:
                tw = draw.textlength(lab, font=font)
            except Exception:
                tw = len(lab) * font_size * 0.6
            if tx + tw + 12 <= w and ty + font_size + 8 <= h:
                _draw_chip(draw, (tx, ty), lab, font, fill=colors["chip"], color=colors["text"])
    return img


def render_point_grid(image: Image.Image, rows: int, cols: int, prefix: str = "g3") -> Image.Image:
    """Overlay rows×cols numbered point candidates at cell centers (dots + id chips)."""
    img = image.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    w, h = img.size
    colors = GRID_COLORS["L3"]
    cw, ch = w / cols, h / rows
    radius = max(3, min(7, int(min(cw, ch) * 0.11)))
    font = _load_font(max(10, min(18, int(min(cw, ch) * 0.26))))
    ids = grid_ids(rows, cols, prefix)
    for r in range(rows):
        for c in range(cols):
            px, py = (c + 0.5) * cw, (r + 0.5) * ch
            draw.ellipse([px - radius - 2, py - radius - 2, px + radius + 2, py + radius + 2], fill=(255, 255, 255))
            draw.ellipse([px - radius, py - radius, px + radius, py + radius], fill=colors["chip"])
            lab = ids[r * cols + c]
            lx = px + radius + 3
            ly = py - getattr(font, "size", 12) * 0.65
            if lx + 56 > w:
                lx = px - radius - 3 - 56
            _draw_chip(draw, (lx, ly), lab, font, fill=(255, 255, 255), color=(120, 53, 15), pad_x=2, pad_y=1)
    return img


def render_xy_grid(image: Image.Image, rows: int, cols: int) -> Image.Image:
    """Overlay a rows×cols grid for 1D x/y questions: x1.. on top of columns, y1.. at left of rows.

    x0 (left-most column) and y0 (top row) are deliberately unlabeled (they start at the image edge) — the
    state text tells the model that x0 / y0 are the first column / row.
    """
    img = image.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    w, h = img.size
    cw, ch = w / cols, h / rows
    font = _load_font(max(10, min(22, int(min(cw, ch) * 0.24))))
    for c in range(cols):
        x = c * cw
        if c:
            draw.line([x, 0, x, h], fill=(14, 165, 233), width=2)
    for r in range(rows):
        y = r * ch
        if r:
            draw.line([0, y, w, y], fill=(16, 185, 129), width=2)
    for c in range(1, cols):
        _draw_chip(draw, (c * cw + 4, 4), f"x{c}", font, fill=(255, 255, 255), color=(2, 110, 180), pad_x=3, pad_y=1)
    for r in range(1, rows):
        _draw_chip(draw, (4, r * ch + 4), f"y{r}", font, fill=(255, 255, 255), color=(4, 120, 87), pad_x=3, pad_y=1)
    return img


def expand_rect_fractions(x0: float, y0: float, w: float, h: float, pad_ratio: float,
                          bounds_w: float, bounds_h: float) -> tuple[float, float, float, float]:
    """Expand a normalized rect (0..1 fractions of an image) by pad_ratio of its own size on every side, clamped."""
    px, py = pad_ratio * w, pad_ratio * h
    ax0 = max(0.0, x0 - px)
    ay0 = max(0.0, y0 - py)
    ax1 = min(1.0, x0 + w + px)
    ay1 = min(1.0, y0 + h + py)
    return ax0 * bounds_w, ay0 * bounds_h, ax1 * bounds_w, ay1 * bounds_h


def crop_px(image: Image.Image, rect_px: tuple[float, float, float, float]) -> Image.Image:
    x0, y0, x1, y1 = rect_px
    w, h = image.size
    ix0 = max(0, min(w - 1, int(round(x0))))
    iy0 = max(0, min(h - 1, int(round(y0))))
    ix1 = max(ix0 + 1, min(w, int(round(x1))))
    iy1 = max(iy0 + 1, min(h, int(round(y1))))
    return image.crop((ix0, iy0, ix1, iy1))


def crop_point_to_orig_px(rect_px: tuple[float, float, float, float], nx: float, ny: float) -> tuple[float, float]:
    """Map a norm1000 point inside a crop back to ORIGINAL screenshot pixel coordinates."""
    x0, y0, x1, y1 = rect_px
    return x0 + (float(nx) / 1000.0) * (x1 - x0), y0 + (float(ny) / 1000.0) * (y1 - y0)


# --------------------------------------------------------------------------- payload + parsing
@dataclass
class GridReply:
    choices: dict = field(default_factory=dict)  # qid -> Decision
    visible: Optional[float] = None
    done: Optional[float] = None
    error: str = ""


def prob_map(answer: Any, ids: list[str], temperature: float = 1.0) -> dict[str, float]:
    """Extract + normalize the probability distribution of one choice answer ({} when unavailable)."""
    if not isinstance(answer, (dict, list)):
        return {}
    dicts = [answer] if isinstance(answer, dict) else [d for d in answer if isinstance(d, dict)]
    scores = _extract_scores(dicts, ids)
    if not scores:
        return {}
    try:
        return _normalize_probabilities(scores, ids, temperature)
    except Exception:
        return {}


def parse_grid_reply(
    data: Any,
    question_ids: dict[str, list[str]],
    *,
    visible_q: str = "target_visible",
    done_q: str = "done",
    latency_ms: int = 0,
    temperature: float = 1.0,
) -> GridReply:
    """Parse a multi-question grid response (`{"answers": {qid: {...}}}` or a flat legacy-ish object)."""
    answers = data.get("answers") if isinstance(data, dict) and isinstance(data.get("answers"), dict) else None
    reply = GridReply()
    if answers is not None:
        for qid, ids in question_ids.items():
            ans = answers.get(qid)
            if isinstance(ans, (dict, list)):
                d = parse_decision(ans, list(ids), latency_ms=latency_ms, temperature=temperature)
                if not d.probs and isinstance(ans, dict):
                    d.probs = prob_map(ans, list(ids), temperature)
                reply.choices[qid] = d
            else:
                reply.choices[qid] = Decision(choice="none", confidence=0.0, latency_ms=latency_ms,
                                              error=f"响应中缺少 answers.{qid}")
        if visible_q and visible_q in answers:
            reply.visible = parse_noul_score(answers.get(visible_q))
        if done_q and done_q in answers:
            reply.done = parse_noul_score(answers.get(done_q))
        errs = [d.error for d in reply.choices.values() if d.error]
        reply.error = "; ".join(errs)
        return reply

    # flat response (legacy): only a single choice question can be parsed unambiguously
    if len(question_ids) == 1:
        (qid, ids), = question_ids.items()
        d = parse_decision(data, list(ids), latency_ms=latency_ms, temperature=temperature)
        reply.choices[qid] = d
        reply.error = d.error
        if done_q:
            reply.done = parse_noul_score(data) if isinstance(data, (dict, list, int, float, bool)) else None
        return reply
    reply.error = "响应缺少 answers 字段（多问题网格响应无法解析）"
    for qid in question_ids:
        reply.choices[qid] = Decision(choice="none", confidence=0.0, error=reply.error)
    return reply


def build_grid_payload(
    api: str,
    model: str,
    image_data_url: str,
    state_text: str,
    choice_specs: dict,
    noul_specs: dict,
) -> dict:
    """Build a multi-question grid request.

    choice_specs[qid] = {"instructions", "criteria": {id: label}, "none": optional, "regions": {id: {...}}}
    noul_specs[qid]   = {"instructions", "true": ..., "false": ...}
    """
    api = str(api or "decide").lower()

    def _criteria(spec: dict) -> dict:
        """criteria dict; when the spec carries `regions` (norm1000 of THIS stage image: bbox for cells / point
        for numbered points), each entry is {"text": ..., "region": {"image": 0, "bbox"|"point": ...}}."""
        regions = spec.get("regions") or {}
        crit: dict = {}
        if regions:
            for cid, label in spec["criteria"].items():
                reg = regions.get(cid)
                crit[cid] = {"text": label, **({"region": {"image": 0, **reg}} if reg else {})}
            crit["none"] = {"text": spec.get("none", NONE_CRITERION)}
        else:
            crit = dict(spec["criteria"])
            crit["none"] = spec.get("none", NONE_CRITERION)
        return crit

    if api == "legacy":
        questions: dict = {}
        for qid, spec in choice_specs.items():
            questions[qid] = {"type": "choice", "render": "marks", "instructions": spec["instructions"], "criteria": _criteria(spec)}
        for qid, spec in noul_specs.items():
            questions[qid] = {"type": "noul", "instructions": spec["instructions"],
                              "criteria": {"true": spec.get("true", "是"), "false": spec.get("false", "否")}}
        return {"images": [image_data_url], "coords": "norm1000", "state": {"text": state_text}, "questions": questions}

    # OmAI Decide API: only {type, instructions, criteria} are accepted per question (a `render` field is rejected
    # with HTTP 422), but criteria entries may be {"text", "region": {"image": 0, "bbox"|"point": ...}} objects;
    # marks/labels are drawn client-side on the image before sending.
    questions = {}
    for qid, spec in choice_specs.items():
        questions[qid] = {"type": "choice", "instructions": spec["instructions"], "criteria": _criteria(spec)}
    for qid, spec in noul_specs.items():
        questions[qid] = {
            "type": "noul",
            "instructions": spec["instructions"],
            "criteria": {"true": spec.get("true", "是，画面中可以看到目标 / 已满足条件。"),
                         "false": spec.get("false", "否，画面中看不到目标 / 未满足条件。")},
        }
    return {
        "model": model or DEFAULT_DECIDE_MODEL,
        "state": [state_text, {"type": "image_url", "image_url": {"url": image_data_url}}],
        "questions": questions,
    }


# --------------------------------------------------------------------------- stage / result records
@dataclass
class GridStage:
    level: str  # L1 | L2 | L3
    parent: str = ""
    prefix: str = ""
    rows: int = 0
    cols: int = 0
    choice: str = "none"
    p_none: float = 0.0
    confidence: float = 0.0
    prob: float = 0.0          # probability of the chosen cell/point (normalized probs)
    visible: Optional[float] = None
    done: float = 0.0
    latency_ms: int = 0
    error: str = ""
    note: str = ""
    beam: list = field(default_factory=list)
    probs: dict = field(default_factory=dict)
    crop_rect_px: Optional[list] = None  # original screenshot px rect of the image shown at this stage
    chosen_rect_px: Optional[list] = None  # original screenshot px rect of the selected cell/point (L2/L3)
    image_size: Optional[list] = None
    ok: bool = False
    extra: dict = field(default_factory=dict)

    def _top(self, k: int = 5) -> list:
        return [[kk, round(vv, 4)] for kk, vv in sorted(self.probs.items(), key=lambda kv: -kv[1])[:k]]

    def to_dict(self) -> dict:
        return {
            "level": self.level, "parent": self.parent, "prefix": self.prefix, "rows": self.rows, "cols": self.cols,
            "choice": self.choice, "p_none": round(self.p_none, 4), "confidence": round(self.confidence, 4),
            "prob": round(self.prob, 5), "visible": None if self.visible is None else round(self.visible, 4),
            "done": round(self.done, 4), "latency_ms": self.latency_ms, "error": self.error[:300], "note": self.note[:300],
            "beam": list(self.beam), "top_probs": self._top(5), "crop_rect_px": self.crop_rect_px,
            "chosen_rect_px": self.chosen_rect_px, "image_size": self.image_size, "ok": self.ok,
            "extra": dict(self.extra),
        }


@dataclass
class GridResult:
    ok: bool = False
    candidate: Optional[Candidate] = None
    reason: str = ""
    source: str = ""          # grid_l1 | grid_l2 | grid_l3 | grid_done
    stages: list = field(default_factory=list)
    images: dict = field(default_factory=dict)  # name -> annotated PIL image (for trace / GUI preview)
    done: float = 0.0
    decision: Optional[Decision] = None
    failure_kind: str = ""    # disabled | no_screenshot | api_error | not_visible | none_or_invalid | l2_failed
    last_error: str = ""
    final_point_px: Optional[list] = None

    @property
    def chain(self) -> str:
        return self.candidate.text.replace("网格定位点 ", "") if self.candidate is not None else ""

    def to_dict(self) -> dict:
        return {
            "ok": self.ok, "source": self.source, "reason": self.reason, "failure_kind": self.failure_kind,
            "last_error": self.last_error[:300], "done": round(self.done, 4),
            "chain": self.chain, "final_point_px": self.final_point_px,
            "candidate": self.candidate.to_dict() if self.candidate is not None else None,
            "decision": self.decision.to_dict() if self.decision is not None else None,
            "stages": [s.to_dict() for s in self.stages],
            "images": list(self.images.keys()),
        }


# --------------------------------------------------------------------------- grounder
class GridGrounder:
    def __init__(self, cfg, client):
        get = cfg.get if hasattr(cfg, "get") else (lambda k, d=None: d)
        self.client = client
        self.enabled = _as_bool(get("grid.enabled", False), False)
        self.api = str(get("decision.api", "decide") or "decide").lower()
        self.model = str(get("decision.model", DEFAULT_DECIDE_MODEL) or DEFAULT_DECIDE_MODEL)
        self.temperature = float(get("decision.probability_temperature", 1.0))
        self.image_max_side = int(get("decision.image_max_side", 0))
        self.trigger_min_candidates = int(get("grid.trigger_min_candidates", 8))
        self.on_low_confidence = _as_bool(get("grid.on_low_confidence", True), True)
        # grid-only click mode: every non-direct click step is located ONLY by the grid (L1→L2→L3), never by choosing
        # AX/OCR/shortcut candidates. Code default False (keeps legacy unit tests); configs/default.yaml enables it.
        self.only_clicks = _as_bool(get("grid.only_clicks", False), False)
        self.min_visible = float(get("grid.min_visible", 0.5))
        self.min_l1_prob = float(get("grid.min_l1_prob", 0.0) or 0.0)   # reject very low-confidence L1 guesses
        self.min_score = float(get("grid.min_score", 0.0) or 0.0)       # reject very low combined p1*p2*visible
        self.beam_below_conf = float(get("grid.beam.below_conf", 0.45))
        self.beam_width = max(1, int(get("grid.beam.width", 2)))
        self.beam_min_rel = float(get("grid.beam.min_rel_prob", 0.45))
        max_cells = int(get("grid.max_cells", 144))
        self.l1_rows, self.l1_cols = parse_grid_spec(get("grid.l1.grid", 8), 8, max_cells)
        self.l1_max_side = int(get("grid.l1.max_side", 1600))
        self.l2_enabled = _as_bool(get("grid.l2.enabled", True), True)
        self.l2_rows, self.l2_cols = parse_grid_spec(get("grid.l2.grid", 8), 8, max_cells)
        self.l2_pad_ratio = max(0.0, min(1.0, float(get("grid.l2.pad_ratio", 0.25))))
        self.l2_max_side = int(get("grid.l2.max_side", 1400))
        self.l3_enabled = _as_bool(get("grid.l3.enabled", False), False)
        self.l3_mode = str(get("grid.l3.mode", "points") or "points").strip().lower()
        if self.l3_mode not in ("xy", "points"):
            self.l3_mode = "points"
        self.l3_rows, self.l3_cols = parse_grid_spec(get("grid.l3.grid", 12), 12, max_cells)
        self.l3_pad_ratio = max(0.0, min(2.0, float(get("grid.l3.pad_ratio", 1.0))))
        self.l3_max_side = int(get("grid.l3.max_side", 1400))
        t = getattr(cfg, "thresholds", None) if hasattr(cfg, "thresholds") else None
        self.done_threshold = float(t["done"]) if isinstance(t, dict) and "done" in t else float(get("thresholds.done", 0.70))

    # ------------------------------------------------------------------ availability / trigger
    def available(self) -> bool:
        return bool(self.enabled and callable(getattr(self.client, "grid_request", None)))

    def should_go_first(self, candidates: list[Candidate], step=None) -> bool:
        """True when this step should be located by the grid: grid.only_clicks (always, except pure keyboard/send
        steps) or sparse visual candidates."""
        if not self.available():
            return False
        if self.only_clicks:
            # action_hint="send" steps are pure keyboard/Return actions (e.g. reskept plans like "按快捷键 Cmd+W
            # 关闭窗口"): they carry no click target, so they must go through normal candidate/shortcut selection.
            if step is not None and str(getattr(step, "action_hint", "") or "").lower() == "send":
                return False
            return True
        visual = [c for c in candidates if getattr(c, "source", "") != "key"]
        return len(visual) < self.trigger_min_candidates

    def _post(self, payload: dict) -> tuple[Any, int, str]:
        try:
            res = self.client.grid_request(payload)
            if isinstance(res, tuple) and len(res) == 3:
                return res
            return res, 0, ""
        except Exception as e:
            return None, 0, f"网格请求异常: {type(e).__name__}: {e}"

    # ------------------------------------------------------------------ state text / criteria
    def _base_state(self, state: dict, obs: Observation, instruction: str) -> str:
        app = str((state or {}).get("app") or obs.app_name or "未知")
        window = str((state or {}).get("window") or "")
        step = (state or {}).get("step", "?")
        lines = [f"应用：{app}；窗口：{window}；第 {step} 步。"]
        goal = str((state or {}).get("goal") or "").strip()
        task = str((state or {}).get("task") or "").strip()
        if goal:
            lines.append(f"任务目标：{goal}")
        if task and task != goal:
            lines.append(f"用户任务原文：{task}")
        lines.append(f"当前子目标：{instruction}")
        prot = list(getattr(obs, "capture_protected", []) or [])
        if prot:
            lines.append(
                "注意：以下窗口启用了屏幕捕获保护（截图中看不到其内容，那些区域显示的是其下方的桌面/其他应用）："
                + "、".join(prot) + "。如果目标位于这些窗口内，画面中并不可见，应选择 none。"
            )
        return "\n".join(lines)

    @staticmethod
    def _cell_criteria(rows: int, cols: int, prefix: str, kind_cn: str) -> dict:
        ids = grid_ids(rows, cols, prefix)
        out = {}
        for i, cid in enumerate(ids):
            r, c = divmod(i, cols)
            out[cid] = f"{cid}：第 {r + 1} 行第 {c + 1} 列{kind_cn}"
        return out

    def _noul_specs(self, target_desc: str, *, done: bool = True) -> dict:
        specs = {
            "target_visible": {
                "instructions": f"目标是否出现在这张图片中？（{target_desc}）",
                "true": "图片中可以看到当前子目标要操作的控件 / 位置。",
                "false": "图片中看不到当前子目标要操作的控件 / 位置，或它被遮挡 / 截断而完全不可见。",
            }
        }
        if done:
            specs["done"] = {
                "instructions": "当前界面是否已经满足任务的完成条件（无需再操作）？",
                "true": "当前界面已经满足完成条件。",
                "false": "当前界面尚未满足完成条件。",
            }
        return specs

    # ------------------------------------------------------------------ main entry
    def ground(self, *, obs: Observation, instruction: str, done_question: str = "", state: Optional[dict] = None) -> GridResult:
        if not self.available():
            return GridResult(ok=False, failure_kind="disabled", reason="网格定位未启用（grid.enabled=false 或客户端不支持 grid_request）")
        img = getattr(obs, "screenshot", None)
        frame = obs.frame_bounds() if obs is not None else None
        if img is None or frame is None or frame.w <= 1 or frame.h <= 1:
            return GridResult(ok=False, failure_kind="no_screenshot", reason="缺少截图或坐标参照系")
        orig = img.convert("RGB")
        orig_w, orig_h = orig.size
        if orig_w < 2 or orig_h < 2:
            return GridResult(ok=False, failure_kind="no_screenshot", reason="截图尺寸无效")
        state = dict(state or {})
        base = self._base_state(state, obs, instruction)
        stages: list[GridStage] = []
        images: dict[str, Image.Image] = {}

        # ============================================================== L1 coarse grid
        l1_base = fit_long_side(orig, self.l1_max_side, allow_upscale=False)
        l1_img = render_choice_grid(l1_base, self.l1_rows, self.l1_cols, "g1", level="L1")
        images["L1"] = l1_img
        ids1 = grid_ids(self.l1_rows, self.l1_cols, "g1")
        l1_state = "\n".join([
            base,
            f"图片是当前屏幕截图（长边约 {max(l1_img.size)} px），被划分为 {self.l1_rows} 行 {self.l1_cols} 列粗网格，覆盖整屏（所有可见窗口、Dock、菜单栏）。"
            "每格左上角标注编号 g1_00…（编号 = 行号×列数 + 列号，行号/列号从 0 开始），例如第 2 行第 3 列的编号是 g1_"
            f"{(1 * self.l1_cols + 2):02d}；每个候选格在 criteria 里带该图 norm1000（0–1000）的 region.bbox。",
            "请选出当前子目标要点击的控件 / 位置所在的格子；如果画面中没有能推进子目标的控件，选 none。",
        ])
        choice1 = {
            "grid": {
                "instructions": f"结合整屏截图与当前子目标「{instruction}」，目标控件 / 位置落在哪一个粗网格？画面中没有目标时选 none。",
                "criteria": self._cell_criteria(self.l1_rows, self.l1_cols, "g1", "网格"),
                "none": NONE_CRITERION,
                "regions": {cid: {"bbox": list(cell_bbox_norm(self.l1_rows, self.l1_cols, i))} for i, cid in enumerate(ids1)},
            }
        }
        payload1 = build_grid_payload(self.api, self.model, data_url_from_pil(l1_img, max_side=self.image_max_side), l1_state,
                                      choice1, self._noul_specs(instruction))
        data1, lat1, err1 = self._post(payload1)
        st1 = GridStage(level="L1", prefix="g1", rows=self.l1_rows, cols=self.l1_cols, latency_ms=lat1,
                        crop_rect_px=[0.0, 0.0, float(orig_w), float(orig_h)], image_size=list(l1_img.size))
        if err1:
            st1.error = err1
            stages.append(st1)
            return GridResult(ok=False, failure_kind="api_error", last_error=err1, reason=f"L1 网格请求失败: {err1}", stages=stages, images=images)
        rep1 = parse_grid_reply(data1, {"grid": ids1}, latency_ms=lat1, temperature=self.temperature)
        d1 = rep1.choices.get("grid") or Decision(choice="none", error=rep1.error or "L1 无结果")
        st1.choice, st1.p_none, st1.confidence, st1.probs = d1.choice, d1.p_none, d1.confidence, dict(d1.probs or {})
        st1.visible = rep1.visible if rep1.visible is not None else 1.0
        st1.done = rep1.done if rep1.done is not None else d1.done
        st1.prob = float((d1.probs or {}).get(d1.choice, d1.confidence))
        st1.ok = bool(not d1.error and d1.choice in ids1 and st1.visible >= self.min_visible)
        stages.append(st1)
        if d1.error:
            return GridResult(ok=False, failure_kind="api_error", last_error=d1.error, reason=f"L1 响应解析失败: {d1.error}",
                              stages=stages, images=images, decision=d1)
        if st1.done > self.done_threshold:
            return GridResult(ok=True, candidate=None, done=st1.done, source="grid_done", decision=d1, stages=stages, images=images,
                              reason=f"网格 L1 判定任务已完成（done={st1.done:.2f} > {self.done_threshold:.2f}）")
        if d1.choice not in ids1:
            st1.note = f"choice={d1.choice} p_none={d1.p_none:.2f}"
            return GridResult(ok=False, failure_kind="none_or_invalid", decision=d1, stages=stages, images=images,
                              reason=f"L1 粗网格未定位到目标（choice={d1.choice}, p_none={d1.p_none:.2f}）")
        if st1.visible < self.min_visible:
            st1.note = f"visible={st1.visible:.2f} < {self.min_visible:.2f}"
            return GridResult(ok=False, failure_kind="not_visible", decision=d1, stages=stages, images=images,
                              reason=f"L1 目标可见性不足（visible={st1.visible:.2f} < {self.min_visible:.2f}）")
        if self.min_l1_prob > 0 and st1.prob < self.min_l1_prob:
            st1.note = f"L1 p={st1.prob:.3f} < {self.min_l1_prob:.3f}（低置信，不进入 L2/不点击）"
            return GridResult(ok=False, failure_kind="low_confidence", decision=d1, stages=stages, images=images,
                              reason=f"L1 置信概率过低（p={st1.prob:.3f} < {self.min_l1_prob:.3f}），不盲目点击")

        probs1 = dict(d1.probs or {})
        top_prob = float(probs1.get(d1.choice, d1.confidence))
        seeds = [d1.choice]
        if self.l2_enabled and self.beam_width > 1 and d1.confidence < self.beam_below_conf:
            ranked = sorted(((k, v) for k, v in probs1.items() if k in ids1 and k != d1.choice), key=lambda kv: -kv[1])
            for k, v in ranked:
                if len(seeds) >= self.beam_width:
                    break
                if v > 0 and v >= top_prob * self.beam_min_rel:
                    seeds.append(k)
        st1.beam = list(seeds)

        def seed_prob(s: str) -> float:
            return float(probs1.get(s, d1.confidence if s == d1.choice else 0.0))

        # ============================================================== L2 (per beam seed) / fallback L1
        branches: list[dict] = []
        for seed in seeds:
            idx1 = grid_index(seed)
            r1, c1 = divmod(idx1, self.l1_cols)
            fx0, fy0 = c1 / self.l1_cols, r1 / self.l1_rows
            fw, fh = 1.0 / self.l1_cols, 1.0 / self.l1_rows
            branch: dict = {"seed": seed, "p1": seed_prob(seed), "ok": False, "fail": ""}
            if self.l2_enabled:
                rect2 = expand_rect_fractions(fx0, fy0, fw, fh, self.l2_pad_ratio, orig_w, orig_h)
                crop2 = crop_px(orig, rect2)
                l2_base = fit_long_side(crop2, self.l2_max_side, allow_upscale=True)
                l2_img = render_choice_grid(l2_base, self.l2_rows, self.l2_cols, "g2", level="L2")
                images[f"L2_{seed}"] = l2_img
                ids2 = grid_ids(self.l2_rows, self.l2_cols, "g2")
                l2_state = "\n".join([
                    base,
                    f"这是**同一个任务**「{instruction}」的局部放大图，不是新任务；图片是从整屏粗网格 {seed}（第 {r1 + 1} 行第 {c1 + 1} 列）对应区域裁出的："
                    f"原始选区在该格基础上向四周各外扩了 {round(self.l2_pad_ratio * 100)}% 余量，然后放大到长边约 {max(l2_img.size)} px。"
                    "请仍然按上面的任务目标 / 当前子目标定位，不要因为画面只剩局部就改变目标。",
                    f"放大图上叠加了 {self.l2_rows} 行 {self.l2_cols} 列子网格，每格左上角标注编号 g2_00…（编号 = 行号×列数 + 列号，行号/列号从 0 开始；编号只在这张放大图内有效）。"
                    "每个候选子格在 criteria 里带这张放大图 norm1000（0–1000，相对放大图左上角）的 region.bbox；候选坐标以这张放大图为准。",
                    "请选出当前子目标要点击的控件 / 位置所在的子格；如果放大图中没有目标，选 none。若目标被选区边缘截断，请选择目标主体 / 中心所在的格子。",
                ])
                choice2 = {
                    "grid": {
                        "instructions": f"结合局部放大图与当前子目标「{instruction}」，目标控件 / 位置落在哪一个子格？放大图中没有目标时选 none。",
                        "criteria": self._cell_criteria(self.l2_rows, self.l2_cols, "g2", "子格"),
                        "none": NONE_CRITERION,
                        "regions": {cid: {"bbox": list(cell_bbox_norm(self.l2_rows, self.l2_cols, i))} for i, cid in enumerate(ids2)},
                    }
                }
                payload2 = build_grid_payload(self.api, self.model, data_url_from_pil(l2_img, max_side=self.image_max_side), l2_state,
                                              choice2, self._noul_specs(instruction, done=False))
                data2, lat2, err2 = self._post(payload2)
                st2 = GridStage(level="L2", parent=seed, prefix="g2", rows=self.l2_rows, cols=self.l2_cols, latency_ms=lat2,
                                crop_rect_px=[round(v, 2) for v in rect2], image_size=list(l2_img.size))
                if err2:
                    st2.error = err2
                    st2.note = "L2 请求失败"
                    stages.append(st2)
                    branch["fail"] = f"L2 请求失败: {err2}"
                    branches.append(branch)
                    continue
                rep2 = parse_grid_reply(data2, {"grid": ids2}, latency_ms=lat2, temperature=self.temperature)
                d2 = rep2.choices.get("grid") or Decision(choice="none", error=rep2.error or "L2 无结果")
                st2.choice, st2.p_none, st2.confidence, st2.probs = d2.choice, d2.p_none, d2.confidence, dict(d2.probs or {})
                st2.visible = rep2.visible if rep2.visible is not None else 1.0
                st2.done = rep2.done or 0.0
                st2.prob = float((d2.probs or {}).get(d2.choice, d2.confidence))
                if d2.error:
                    st2.error = d2.error
                    stages.append(st2)
                    branch["fail"] = f"L2 响应解析失败: {d2.error}"
                    branches.append(branch)
                    continue
                if d2.choice not in ids2:
                    st2.note = f"choice={d2.choice} p_none={d2.p_none:.2f}"
                    stages.append(st2)
                    branch["fail"] = f"L2 选 none / 无效（{d2.choice}）"
                    branches.append(branch)
                    continue
                if st2.visible < self.min_visible:
                    st2.note = f"visible={st2.visible:.2f} < {self.min_visible:.2f}"
                    stages.append(st2)
                    branch["fail"] = f"L2 目标可见性不足（{st2.visible:.2f}）"
                    branches.append(branch)
                    continue
                idx2 = grid_index(d2.choice)
                r2, c2 = divmod(idx2, self.l2_cols)
                x0, y0, x1, y1 = rect2
                cw, ch = (x1 - x0) / self.l2_cols, (y1 - y0) / self.l2_rows
                cell_x, cell_y = x0 + c2 * cw, y0 + r2 * ch
                point_px = (cell_x + cw / 2.0, cell_y + ch / 2.0)
                st2.ok = True
                st2.chosen_rect_px = [round(cell_x, 2), round(cell_y, 2), round(cw, 2), round(ch, 2)]
                stages.append(st2)
                branch.update({
                    "ok": True, "level": "L2", "l2_choice": d2.choice, "p2": st2.prob, "visible2": float(st2.visible or 0.0),
                    "score": branch["p1"] * max(st2.prob, 1e-9) * max(float(st2.visible or 0.0), 1e-3),
                    "point_px": point_px, "chain": f"{seed} → {d2.choice}",
                    "cell_rect_px": [cell_x, cell_y, cw, ch],
                })
                branches.append(branch)
            else:
                # L1 only: click the center of the chosen coarse cell
                x0, y0 = fx0 * orig_w, fy0 * orig_h
                x1, y1 = (fx0 + fw) * orig_w, (fy0 + fh) * orig_h
                point_px = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
                score = branch["p1"] * max(float(st1.visible or 0.0), 1e-3)
                branch.update({"ok": True, "level": "L1", "score": score, "point_px": point_px, "chain": seed,
                               "l2_choice": "", "cell_rect_px": [x0, y0, x1 - x0, y1 - y0]})
                branches.append(branch)

        ok_branches = [b for b in branches if b.get("ok")]
        if not ok_branches:
            why = "；".join(f"{b['seed']}: {b.get('fail') or '未定位'}" for b in branches)
            return GridResult(ok=False, failure_kind="l2_failed" if self.l2_enabled else "none_or_invalid",
                              decision=d1, stages=stages, images=images,
                              reason=f"L2 精细网格未定位到目标（{why}）")
        best = max(ok_branches, key=lambda b: b["score"])
        if self.min_score > 0 and float(best["score"]) < self.min_score:
            why = "；".join(f"{b['seed']}: p1={b.get('p1', 0):.3f} score={b.get('score', 0):.4f}" for b in ok_branches)
            return GridResult(ok=False, failure_kind="low_confidence", decision=d1, stages=stages, images=images,
                              reason=f"网格定位综合置信度过低（score={best['score']:.4f} < {self.min_score:.4f}：{why}），不盲目点击")
        final_point = best["point_px"]
        final_level = best.get("level") or "L2"
        chain = best["chain"]
        source = "grid_l2" if final_level == "L2" else "grid_l1"
        branch_score = float(best["score"])

        # ============================================================== L3 optional pixel refinement
        if self.l3_enabled and best.get("cell_rect_px"):
            st3, l3_point, l3_label, l3_score = self._run_l3(
                orig, orig_w, orig_h, best, instruction, base, images, stages,
            )
            if l3_point is not None:
                final_point = l3_point
                final_level = "L3"
                chain = f"{chain} → {l3_label}"
                source = "grid_l3"
                branch_score = max(branch_score, min(1.0, branch_score * max(l3_score, 0.05)))

        # ============================================================== map pixels → global points
        nx = max(0.0, min(1000.0, final_point[0] / orig_w * 1000.0))
        ny = max(0.0, min(1000.0, final_point[1] / orig_h * 1000.0))
        x_pt, y_pt = coords.norm_to_pt(nx, ny, frame)
        cand = make_grid_candidate(x_pt, y_pt, frame, obs, chain, score=branch_score, level=final_level)
        st_text = " / ".join(f"{s.level}:{s.choice}" for s in stages)
        reason = (f"网格定位 {chain}（{st_text}，L1 conf={d1.confidence:.2f} prob={top_prob:.3f}，"
                  f"综合={branch_score:.3f}，点=({x_pt:.0f},{y_pt:.0f})）")
        return GridResult(ok=True, candidate=cand, source=source, reason=reason, stages=stages, images=images,
                          decision=d1, done=float(st1.done or 0.0), final_point_px=[round(final_point[0], 2), round(final_point[1], 2)])

    # ------------------------------------------------------------------ L3
    def _run_l3(self, orig: Image.Image, orig_w: int, orig_h: int, best: dict, instruction: str, base: str,
                images: dict, stages: list) -> tuple[GridStage, Optional[tuple[float, float]], str, float]:
        cell = best["cell_rect_px"]  # x, y, w, h in original px
        cx, cy, cw, ch = cell
        pad = self.l3_pad_ratio
        x0 = max(0.0, cx - pad * cw)
        y0 = max(0.0, cy - pad * ch)
        x1 = min(float(orig_w), cx + cw + pad * cw)
        y1 = min(float(orig_h), cy + ch + pad * ch)
        rect3 = (x0, y0, x1, y1)
        crop3 = crop_px(orig, rect3)
        l3_base = fit_long_side(crop3, self.l3_max_side, allow_upscale=True)
        parent = best.get("l2_choice") or best.get("seed") or ""

        if self.l3_mode == "points":
            rows, cols = self.l3_rows, self.l3_cols
            prefix = "g3"
            l3_img = render_point_grid(l3_base, rows, cols, prefix=prefix)
            images["L3"] = l3_img
            ids = grid_ids(rows, cols, prefix)
            state3 = "\n".join([
                base,
                f"这是**同一个任务**「{instruction}」的像素级放大图，不是新任务；上一级定位链：{best.get('chain') or parent} → 当前子格 {parent}。",
                f"图片是从上一级子格 {parent} 放大裁出的局部图（外扩 {round(pad * 100)}% 余量，长边约 {max(l3_img.size)} px）。",
                f"图上均匀摆放了 {rows} 行 {cols} 列带编号的点 {ids[0]}…{ids[-1]}（编号 = 行号×列数 + 列号，行号/列号从 0 开始），每个点就是一个候选点击位置；"
                "每个候选点在 criteria 里带这张放大图 norm1000（0–1000）的 region.point。",
                "请选择落在当前子目标要点击的控件 / 位置上的编号点；如果目标不在图中，选 none。",
            ])
            choice3 = {
                "grid": {
                    "instructions": f"结合局部放大图与当前子目标「{instruction}」，目标控件 / 位置落在哪一个编号点？图中没有目标时选 none。",
                    "criteria": self._cell_criteria(rows, cols, prefix, "编号点"),
                    "none": NONE_CRITERION,
                    "regions": {cid: {"point": list(cell_center_norm(rows, cols, i))} for i, cid in enumerate(ids)},
                }
            }
            payload3 = build_grid_payload(self.api, self.model, data_url_from_pil(l3_img, max_side=self.image_max_side), state3,
                                          choice3, self._noul_specs(instruction, done=False))
            data3, lat3, err3 = self._post(payload3)
            st3 = GridStage(level="L3", parent=parent, prefix=prefix, rows=rows, cols=cols, latency_ms=lat3,
                            crop_rect_px=[round(v, 2) for v in rect3], image_size=list(l3_img.size), extra={"mode": "points"})
            if err3:
                st3.error = err3
                stages.append(st3)
                return st3, None, "", 0.0
            rep3 = parse_grid_reply(data3, {"grid": ids}, latency_ms=lat3, temperature=self.temperature)
            d3 = rep3.choices.get("grid") or Decision(choice="none", error=rep3.error or "L3 无结果")
            st3.choice, st3.p_none, st3.confidence, st3.probs = d3.choice, d3.p_none, d3.confidence, dict(d3.probs or {})
            st3.visible = rep3.visible if rep3.visible is not None else 1.0
            st3.prob = float((d3.probs or {}).get(d3.choice, d3.confidence))
            if d3.error:
                st3.error = d3.error
                stages.append(st3)
                return st3, None, "", 0.0
            if d3.choice not in ids:
                st3.note = f"choice={d3.choice}（未定位，退回上一级中心）"
                stages.append(st3)
                return st3, None, "", 0.0
            if st3.visible < self.min_visible:
                st3.note = f"visible={st3.visible:.2f} < {self.min_visible:.2f}（退回上一级中心）"
                stages.append(st3)
                return st3, None, "", 0.0
            nx, ny = cell_center_norm(rows, cols, grid_index(d3.choice))
            pt = crop_point_to_orig_px(rect3, nx, ny)
            st3.ok = True
            st3.chosen_rect_px = [round(pt[0], 2), round(pt[1], 2)]
            stages.append(st3)
            return st3, pt, d3.choice, max(st3.prob, 0.0)

        # ---- xy mode: two 1D choice questions in ONE request
        rows, cols = self.l3_rows, self.l3_cols
        l3_img = render_xy_grid(l3_base, rows, cols)
        images["L3"] = l3_img
        xs = [f"x{c}" for c in range(cols)]
        ys = [f"y{r}" for r in range(rows)]
        state3 = "\n".join([
            base,
            f"这是**同一个任务**「{instruction}」的像素级放大图，不是新任务；上一级定位链：{best.get('chain') or parent} → 当前子格 {parent}。",
            f"图片是从上一级子格 {parent} 放大裁出的局部图（外扩 {round(pad * 100)}% 余量，长边约 {max(l3_img.size)} px）。",
            f"图上叠加了 {rows}×{cols} 网格：竖直方向 {cols} 列从左到右记为 x0…x{cols - 1}（x1…x{cols - 1} 标在对应列顶部，x0 是最左侧一列，无标签）；"
            f"水平方向 {rows} 行从上到下记为 y0…y{rows - 1}（y1…y{rows - 1} 标在对应行左侧，y0 是最上方一行，无标签）。",
            "请分别在 grid_x 题选出目标中心所在的列、在 grid_y 题选出目标中心所在的行；如果图中没有目标，对应题选 none。",
        ])
        crit_x = {f"x{c}": f"x{c}：从左到右第 {c + 1} 列" for c in range(cols)}
        crit_y = {f"y{r}": f"y{r}：从上到下第 {r + 1} 行" for r in range(rows)}
        choice3 = {
            "grid_x": {
                "instructions": f"结合局部放大图与当前子目标「{instruction}」，目标中心位于哪一列？图中没有目标时选 none。",
                "criteria": crit_x, "none": NONE_CRITERION,
                "regions": {f"x{c}": {"bbox": [c * 1000.0 / cols, 0.0, 1000.0 / cols, 1000.0]} for c in range(cols)},
            },
            "grid_y": {
                "instructions": f"结合局部放大图与当前子目标「{instruction}」，目标中心位于哪一行？图中没有目标时选 none。",
                "criteria": crit_y, "none": NONE_CRITERION,
                "regions": {f"y{r}": {"bbox": [0.0, r * 1000.0 / rows, 1000.0, 1000.0 / rows]} for r in range(rows)},
            },
        }
        payload3 = build_grid_payload(self.api, self.model, data_url_from_pil(l3_img, max_side=self.image_max_side), state3,
                                      choice3, self._noul_specs(instruction, done=False))
        data3, lat3, err3 = self._post(payload3)
        st3 = GridStage(level="L3", parent=parent, prefix="xy", rows=rows, cols=cols, latency_ms=lat3,
                        crop_rect_px=[round(v, 2) for v in rect3], image_size=list(l3_img.size), extra={"mode": "xy"})
        if err3:
            st3.error = err3
            stages.append(st3)
            return st3, None, "", 0.0
        rep3 = parse_grid_reply(data3, {"grid_x": xs, "grid_y": ys}, latency_ms=lat3, temperature=self.temperature)
        dx = rep3.choices.get("grid_x") or Decision(choice="none", error=rep3.error or "L3 无 x 结果")
        dy = rep3.choices.get("grid_y") or Decision(choice="none", error=rep3.error or "L3 无 y 结果")
        st3.visible = rep3.visible if rep3.visible is not None else 1.0
        st3.extra.update({"x": dx.choice, "y": dy.choice, "x_conf": round(dx.confidence, 4), "y_conf": round(dy.confidence, 4),
                          "top_x": [[k, round(v, 4)] for k, v in sorted((dx.probs or {}).items(), key=lambda kv: -kv[1])[:3]],
                          "top_y": [[k, round(v, 4)] for k, v in sorted((dy.probs or {}).items(), key=lambda kv: -kv[1])[:3]]})
        st3.probs = dict(dx.probs or {})
        st3.choice = f"{dx.choice},{dy.choice}"
        st3.confidence = min(dx.confidence, dy.confidence)
        px_prob = float((dx.probs or {}).get(dx.choice, dx.confidence))
        py_prob = float((dy.probs or {}).get(dy.choice, dy.confidence))
        st3.prob = min(px_prob, py_prob)
        if dx.error or dy.error:
            st3.error = "; ".join(e for e in (dx.error, dy.error) if e)
            stages.append(st3)
            return st3, None, "", 0.0
        if dx.choice not in xs or dy.choice not in ys:
            st3.note = f"x={dx.choice} y={dy.choice}（选 none / 未定位，退回上一级中心）"
            stages.append(st3)
            return st3, None, "", 0.0
        if st3.visible < self.min_visible:
            st3.note = f"visible={st3.visible:.2f} < {self.min_visible:.2f}（退回上一级中心）"
            stages.append(st3)
            return st3, None, "", 0.0
        c = int(dx.choice[1:])
        r = int(dy.choice[1:])
        nx = (c + 0.5) * 1000.0 / cols
        ny = (r + 0.5) * 1000.0 / rows
        pt = crop_point_to_orig_px(rect3, nx, ny)
        st3.ok = True
        st3.chosen_rect_px = [round(pt[0], 2), round(pt[1], 2)]
        stages.append(st3)
        return st3, pt, f"{dx.choice},{dy.choice}", max(st3.prob, 0.0)


# --------------------------------------------------------------------------- synthetic click candidate
def target_window_at(obs: Observation, x_pt: float, y_pt: float):
    """Top-most window of the observation's window stack covering a global point (same ordering rule as obs)."""
    best = None
    for w in (getattr(obs, "windows", None) or []):
        try:
            if w.alpha > 0.05 and w.bounds.contains_point(x_pt, y_pt):
                if best is None or w.layer > best.layer:  # strict > keeps the front-most on equal layers
                    best = w
        except Exception:
            continue
    return best


def make_grid_candidate(x_pt: float, y_pt: float, frame: Rect, obs: Observation, chain: str, *, score: float, level: str) -> Candidate:
    """Build a Candidate that the existing executor can click (CGEvent at bbox center) at a global point."""
    radius = max(2.0, min(frame.w, frame.h) * 0.004)
    x_pt = min(max(x_pt, frame.x + radius), frame.right - radius)
    y_pt = min(max(y_pt, frame.y + radius), frame.bottom - radius)
    rect = Rect(x_pt - radius, y_pt - radius, 2.0 * radius, 2.0 * radius)
    px, py = coords.pt_to_norm(x_pt, y_pt, frame)
    bn = coords.rect_to_norm(rect, frame)
    win = target_window_at(obs, x_pt, y_pt)
    pid, window_id = 0, 0
    if win is not None and win.layer == 0 and win.owner_name != "Window Server":
        pid, window_id = int(win.pid), int(win.window_id)
    text = f"网格定位点 {chain}"
    fp = f"grid|{level}|{chain}|{x_pt:.1f},{y_pt:.1f}"
    return Candidate(
        id="grid_1", source="grid", text=text, role="AXGridPoint",
        role_description=f"网格视觉定位点（{level}，L1 粗网格 → L2 放大子网格）",
        actions=["CLICK:grid"], bbox_pt=rect, bbox_norm=bn, point_norm=(px, py), score=float(score),
        enabled=True, fingerprint=fp, rank=1, pid=pid, window_id=window_id,
    )
