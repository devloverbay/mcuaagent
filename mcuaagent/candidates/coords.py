"""Coordinate conversion: global points (AX) <-> window-normalized 0..1000 (norm1000).

All formulas follow 项目策划书 3.3.4:
    x_norm = (x_pt - win_x) * 1000 / win_w
    y_norm = (y_pt - win_y) * 1000 / win_h
    x_pt   = win_x + x_norm * win_w / 1000
"""
from __future__ import annotations

from ..models import Rect


def clamp(v: float, lo: float = 0.0, hi: float = 1000.0) -> float:
    return lo if v < lo else hi if v > hi else v


def pt_to_norm(x_pt: float, y_pt: float, window_bounds: Rect) -> tuple[float, float]:
    if window_bounds.w <= 0 or window_bounds.h <= 0:
        return (0.0, 0.0)
    xn = (x_pt - window_bounds.x) * 1000.0 / window_bounds.w
    yn = (y_pt - window_bounds.y) * 1000.0 / window_bounds.h
    return (clamp(xn), clamp(yn))


def norm_to_pt(x_norm: float, y_norm: float, window_bounds: Rect) -> tuple[float, float]:
    x_pt = window_bounds.x + x_norm * window_bounds.w / 1000.0
    y_pt = window_bounds.y + y_norm * window_bounds.h / 1000.0
    return (x_pt, y_pt)


def intersect(a: Rect, b: Rect) -> Rect:
    x1, y1 = max(a.x, b.x), max(a.y, b.y)
    x2, y2 = min(a.right, b.right), min(a.bottom, b.bottom)
    return Rect(x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1))


def rect_to_norm(rect: Rect, window_bounds: Rect) -> tuple[float, float, float, float]:
    """Global points rect -> (x, y, w, h) norm1000 clipped to the window."""
    if window_bounds.w <= 0 or window_bounds.h <= 0:
        return (0.0, 0.0, 0.0, 0.0)
    c = intersect(rect, window_bounds)
    x = clamp((c.x - window_bounds.x) * 1000.0 / window_bounds.w)
    y = clamp((c.y - window_bounds.y) * 1000.0 / window_bounds.h)
    w = clamp(c.w * 1000.0 / window_bounds.w, 0.0, 1000.0 - x)
    h = clamp(c.h * 1000.0 / window_bounds.h, 0.0, 1000.0 - y)
    return (x, y, w, h)


def norm_rect(x: float, y: float, w: float, h: float) -> Rect:
    return Rect(float(x), float(y), float(w), float(h))


def center_point_norm(rect: Rect, window_bounds: Rect) -> tuple[float, float]:
    """Clickable center: center of the rect clipped to the window, then normalized."""
    c = intersect(rect, window_bounds)
    if c.area > 0:
        cx, cy = c.center
    else:
        cx, cy = rect.center
    return pt_to_norm(cx, cy, window_bounds)


def norm_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ra = Rect(*a)
    rb = Rect(*b)
    return ra.iou(rb)


def center_distance_norm(a: tuple[float, float], b: tuple[float, float]) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
