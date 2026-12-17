"""Deterministic text drawing strokes from system font outlines (macOS CoreText + Quartz, no extra deps).

The Execution API's VLM is good at selecting a draw canvas but poor at inventing stroke coordinates for
Chinese characters / words (it tends to emit repeated box-like glyphs). For explicit handwritten-text draw
hints we keep the API's canvas_norm and replace the model's freehand strokes with real outline contours of the
requested text rendered from PingFang/Heiti via CoreText. The local executor then mouses along these polylines
exactly as any other draw strokes (no direct drawing here, no input side effects).
"""
from __future__ import annotations

import array
import math
import re
from typing import Any, Optional

_QUOTE_RE = re.compile(r'[“"「『]([^”"」』]{1,16})[”"」』]')
_TEXT_INTENT_RE = re.compile(r'(手写|书写|写下|写上|写字|写文字|写|文字|字|文本|write|text)', re.I)
_FONT_CANDIDATES = (
    "HannotateSC-W5",        # 手札体：更接近手写笔迹
    "HanziPenSC-W5",         # 翩翩体
    "PingFangSC-Semibold",
    "PingFangSC-Medium",
    "STHeitiSC-Medium",
    "HiraginoSansGB-W6",
)


def extract_text_to_draw(hint: Any) -> str:
    """Return the quoted text content if the draw hint explicitly asks to write/draw text, else ''."""
    if not isinstance(hint, dict):
        return ""
    text = str(hint.get("text") or "").strip()
    if not text:
        return ""
    target = str(hint.get("target") or "")
    if not _TEXT_INTENT_RE.search(text + " " + target):
        return ""
    m = _QUOTE_RE.search(text)
    if not m:
        m = _QUOTE_RE.search(target)
    if not m:
        return ""
    content = " ".join(m.group(1).split()).strip()
    if not content or len(content) > 20:
        return ""
    if not re.search(r"[0-9A-Za-z\u3400-\u9fff]", content):
        return ""
    return content


def _make_font(size: float = 100.0):
    import CoreText
    for name in _FONT_CANDIDATES:
        try:
            font = CoreText.CTFontCreateWithName(name, float(size), None)
        except Exception:
            font = None
        if font is None:
            continue
        try:
            full = str(CoreText.CTFontCopyFullName(font) or "")
        except Exception:
            full = name
        if full and full.strip().lower() != "helvetica":
            return font, name
    # last resort: system UI font (may still have CJK fallback through CoreText)
    try:
        font = CoreText.CTFontCreateUIFontForLanguage(CoreText.kCTFontUIFontSystem, float(size), None)
        if font is not None:
            return font, "system"
    except Exception:
        pass
    return None, ""


def glyph_outline_contours(text: str, *, font_size: float = 100.0) -> tuple[list[tuple[list[tuple[float, float]], bool]], str]:
    """Render text glyph outlines into polylines in glyph units. Returns (contours, font_name)."""
    try:
        import AppKit
        import CoreText
        import Quartz
    except Exception:
        return [], ""
    font, used_font = _make_font(font_size)
    if font is None:
        return [], ""
    attrs = {CoreText.kCTFontAttributeName: font}
    contours: list[tuple[list[tuple[float, float]], bool]] = []
    pen_x = 0.0
    for ch in text:
        try:
            s = AppKit.NSAttributedString.alloc().initWithString_attributes_(ch, attrs)
            line = CoreText.CTLineCreateWithAttributedString(s)
            width = float(CoreText.CTLineGetTypographicBounds(line, None, None, None)[0])
            runs = CoreText.CTLineGetGlyphRuns(line)
        except Exception:
            continue
        for run in runs:
            try:
                n = int(CoreText.CTRunGetGlyphCount(run))
            except Exception:
                n = 0
            if n <= 0:
                continue
            glyphs = array.array("H", [0] * n)
            try:
                CoreText.CTRunGetGlyphs(run, (0, n), glyphs)
            except Exception:
                continue
            for gi in range(n):
                g = int(glyphs[gi])
                try:
                    path = CoreText.CTFontCreatePathForGlyph(font, g, None)
                except Exception:
                    path = None
                if path is None:
                    continue
                cur: list[tuple[float, float]] = []
                pos = (0.0, 0.0)

                def _flush():
                    nonlocal cur
                    if len(cur) >= 2:
                        contours.append(([(pen_x + x, y) for x, y in cur], True))
                    cur = []

                def _cb(info, elem):
                    nonlocal cur, pos
                    t = int(elem.type)
                    if t == 0:
                        _flush()
                        p = elem.points[0]
                        pos = (float(p.x), float(p.y))
                        cur = [pos]
                    elif t == 1:
                        p = elem.points[0]
                        pos = (float(p.x), float(p.y))
                        cur.append(pos)
                    elif t == 2:
                        c, to = elem.points[0], elem.points[1]
                        c = (float(c.x), float(c.y))
                        to = (float(to.x), float(to.y))
                        p0 = pos
                        for k in range(1, 5):
                            u = k / 4.0
                            x = (1 - u) ** 2 * p0[0] + 2 * (1 - u) * u * c[0] + u * u * to[0]
                            y = (1 - u) ** 2 * p0[1] + 2 * (1 - u) * u * c[1] + u * u * to[1]
                            cur.append((x, y))
                        pos = to
                    elif t == 3:
                        c1, c2, to = elem.points[0], elem.points[1], elem.points[2]
                        c1 = (float(c1.x), float(c1.y))
                        c2 = (float(c2.x), float(c2.y))
                        to = (float(to.x), float(to.y))
                        p0 = pos
                        for k in range(1, 7):
                            u = k / 6.0
                            x = ((1 - u) ** 3 * p0[0] + 3 * (1 - u) ** 2 * u * c1[0]
                                 + 3 * (1 - u) * u * u * c2[0] + u ** 3 * to[0])
                            y = ((1 - u) ** 3 * p0[1] + 3 * (1 - u) ** 2 * u * c1[1]
                                 + 3 * (1 - u) * u * u * c2[1] + u ** 3 * to[1])
                            cur.append((x, y))
                        pos = to
                    elif t == 4:
                        _flush()

                try:
                    Quartz.CGPathApply(path, None, _cb)
                except Exception:
                    continue
                _flush()
        pen_x += width
    return contours, used_font


def render_text_strokes(text: str, canvas_norm: Any, *, frame_aspect: float = 1.0,
                        padding_fraction: float = 0.10, font_size: float = 100.0) -> Optional[dict]:
    """Fit text glyph outline contours into canvas_norm (norm1000) as draw strokes preserving pixel aspect.

    frame_aspect = frame pixel width / height; canvas_norm units map linearly to frame pixels, so square norm
    coordinates on a non-square canvas would otherwise stretch the glyphs.
    """
    content = " ".join(str(text or "").split()).strip()
    if not content:
        return None
    try:
        x0, y0, x1, y1 = [float(v) for v in (canvas_norm or [])][:4]
    except Exception:
        return None
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    x0, x1 = max(0.0, min(1000.0, x0)), max(0.0, min(1000.0, x1))
    y0, y1 = max(0.0, min(1000.0, y0)), max(0.0, min(1000.0, y1))
    wn, hn = x1 - x0, y1 - y0
    if wn < 20 or hn < 20:
        return None
    contours, font_name = glyph_outline_contours(content, font_size=font_size)
    if not contours:
        return None
    xs = [x for pts, _ in contours for x, _ in pts]
    ys = [y for pts, _ in contours for _, y in pts]
    minx, maxx, miny, maxy = min(xs), max(xs), min(ys), max(ys)
    gw, gh = maxx - minx, maxy - miny
    if gw < 1e-6 or gh < 1e-6:
        return None
    aspect = max(0.05, float(frame_aspect or 1.0))
    pad = max(0.0, min(0.35, float(padding_fraction)))
    # exec draw strokes use coordinates 0..1000 RELATIVE TO THE CANVAS (the executor maps them into
    # canvas_norm's pixel rect). Canvas pixel aspect = (canvas_norm w/h) * frame_aspect.
    canvas_aspect = max(0.05, (wn / max(1e-6, hn)) * aspect)
    px_per_nx = canvas_aspect
    px_per_ny = 1.0
    avail_w = 1000.0 * px_per_nx * (1.0 - 2.0 * pad)
    avail_h = 1000.0 * px_per_ny * (1.0 - 2.0 * pad)
    scale = min(avail_w / gw, avail_h / gh)
    disp_w_norm = gw * scale / px_per_nx
    disp_h_norm = gh * scale / px_per_ny
    ox = (1000.0 - disp_w_norm) / 2.0
    oy = (1000.0 - disp_h_norm) / 2.0
    strokes: list[dict] = []
    total_points = 0
    for pts, closed in contours:
        out_pts: list[list[float]] = []
        for gx, gy in pts:
            nx = ox + (gx - minx) * scale / px_per_nx
            ny = oy + (maxy - gy) * scale / px_per_ny
            nx = max(0.0, min(1000.0, nx))
            ny = max(0.0, min(1000.0, ny))
            if out_pts and abs(out_pts[-1][0] - nx) < 0.2 and abs(out_pts[-1][1] - ny) < 0.2:
                continue
            out_pts.append([round(nx, 1), round(ny, 1)])
        if len(out_pts) < 2:
            continue
        strokes.append({"points": out_pts, "closed": bool(closed), "smooth": False})
        total_points += len(out_pts)
    if not strokes:
        return None
    return {
        "ok": True, "status": "action", "action": "draw", "text": content,
        "canvas_norm": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
        "strokes": strokes, "count": len(strokes), "total_points": total_points,
        "font": font_name,
        "reason": f"系统字体轮廓渲染文字“{content}”",
    }


def apply_text_strokes_override(exec_res: dict, hint: Any, obs: Any) -> str:
    """If hint asks to handwrite text, replace exec_res strokes with deterministic font outline strokes.

    Keeps exec_res['canvas_norm'] from the Execution API; returns the drawn text on success else ''.
    """
    if not isinstance(exec_res, dict) or not exec_res.get("ok"):
        return ""
    content = extract_text_to_draw(hint)
    if not content:
        return ""
    try:
        frame = obs.frame_bounds() if obs is not None and hasattr(obs, "frame_bounds") else None
        frame_aspect = (float(frame.w) / float(frame.h)) if (frame is not None and frame.h > 0) else 1.0
    except Exception:
        frame_aspect = 1.0
    rendered = render_text_strokes(content, exec_res.get("canvas_norm"), frame_aspect=frame_aspect)
    if not rendered:
        return ""
    exec_res["model_strokes_count"] = int(exec_res.get("count") or len(exec_res.get("strokes") or []))
    exec_res["model_strokes_points"] = int(exec_res.get("total_points") or 0)
    exec_res["strokes"] = rendered["strokes"]
    exec_res["count"] = rendered["count"]
    exec_res["total_points"] = rendered["total_points"]
    exec_res["text_render"] = {"engine": "coretext", "font": rendered["font"], "text": content}
    base_reason = str(exec_res.get("reason") or "").strip()
    exec_res["reason"] = (rendered["reason"] + ("；" + base_reason if base_reason else ""))[:240]
    return content
