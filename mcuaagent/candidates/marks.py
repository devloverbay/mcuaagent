"""Render numbered marks on the screenshot. Mark number == candidate rank == id numeric suffix.

Example: candidate id `ax_12` is drawn as a badge with number 12; `dom_3` -> 3; `ocr_7` -> 7.
Because rank is globally unique within a step, the badge number uniquely identifies the candidate
even though different sources use different id prefixes.
"""
from __future__ import annotations

import os
from typing import Iterable, Optional

from PIL import Image, ImageDraw, ImageFont

from ..models import Candidate

SOURCE_COLORS = {
    "ax": (225, 29, 72),    # rose-600
    "dom": (37, 99, 235),   # blue-600
    "ocr": (217, 119, 6),   # amber-600
}

_FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
]


def _load_font(size: int):
    for path in _FONT_CANDIDATES:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def render_marks(image: Image.Image, candidates: Iterable[Candidate], out_path: Optional[str] = None) -> Image.Image:
    """Return a copy of `image` with numbered badges drawn at candidate centers."""
    img = image.convert("RGB").copy()
    # shortcut candidates (source == "key") are not on screen: no badge for them; badge numbers keep
    # matching the id suffix of visual candidates (rank is global across all candidates).
    cands = [c for c in candidates if c.source != "key"]
    if not cands:
        if out_path:
            img.save(out_path, format="PNG")
        return img
    draw = ImageDraw.Draw(img)
    w, h = img.size
    radius = int(max(10, min(26, round(min(w, h) * 0.014))))
    font = _load_font(int(radius * 1.15))
    placed: list[tuple[float, float]] = []

    for c in cands:
        cx = c.point_norm[0] / 1000.0 * w
        cy = c.point_norm[1] / 1000.0 * h
        # Try a few positions to avoid overlapping previous badges; stay inside the image.
        best = (cx, cy)
        offsets = [(0, 0), (2.3 * radius, 0), (-2.3 * radius, 0), (0, -2.3 * radius), (0, 2.3 * radius),
                   (2.0 * radius, -2.0 * radius), (-2.0 * radius, 2.0 * radius)]
        for dx, dy in offsets:
            px, py = cx + dx, cy + dy
            if not (radius + 2 <= px <= w - radius - 2 and radius + 2 <= py <= h - radius - 2):
                continue
            if all(((px - qx) ** 2 + (py - qy) ** 2) ** 0.5 >= 2.15 * radius for qx, qy in placed):
                best = (px, py)
                break
        px, py = best
        placed.append((px, py))
        r = radius
        # white halo + colored disc + rank number
        draw.ellipse([px - r - 3, py - r - 3, px + r + 3, py + r + 3], fill=(255, 255, 255))
        draw.ellipse([px - r, py - r, px + r, py + r], fill=SOURCE_COLORS.get(c.source, (100, 100, 100)))
        draw.text((px, py), str(c.rank), font=font, fill=(255, 255, 255), anchor="mm")

    if out_path:
        img.save(out_path, format="PNG")
    return img
