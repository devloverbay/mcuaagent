"""Apple Vision OCR fallback (VNRecognizeTextRequest)."""
from __future__ import annotations

import os
import tempfile
import time
from dataclasses import dataclass
from typing import Optional

from PIL import Image

from ..models import Rect


@dataclass
class OCRItem:
    text: str
    confidence: float
    bbox_norm: tuple[float, float, float, float]  # x, y, w, h in window norm1000, top-left origin


class OCRReader:
    def __init__(
        self,
        languages: Optional[list[str]] = None,
        recognition_level: str = "accurate",
        max_side: int = 1400,
        min_confidence: float = 0.25,
        max_lines: int = 120,
    ):
        self.languages = list(languages or ["zh-Hans", "en-US"])
        self.recognition_level = recognition_level
        self.max_side = int(max_side)
        self.min_confidence = float(min_confidence)
        self.max_lines = int(max_lines)

    def recognize(self, image: Image.Image) -> list[OCRItem]:
        """Run OCR on a window screenshot. Coordinates returned are normalized 0..1000 (top-left)."""
        t0 = time.perf_counter()
        try:
            import Vision
            from Foundation import NSURL
        except Exception as e:  # pragma: no cover - only on non-macOS systems
            raise RuntimeError(f"Vision 框架不可用: {e}") from e

        img = image.convert("RGB")
        if self.max_side and max(img.size) > self.max_side:
            img = img.copy()
            img.thumbnail((self.max_side, self.max_side), Image.LANCZOS)

        fd, tmp = tempfile.mkstemp(prefix="mcuaagent_ocr_", suffix=".png")
        os.close(fd)
        try:
            img.save(tmp, format="PNG")
            req = Vision.VNRecognizeTextRequest.alloc().init()
            level = (
                Vision.VNRequestTextRecognitionLevelFast
                if str(self.recognition_level).lower() == "fast"
                else Vision.VNRequestTextRecognitionLevelAccurate
            )
            req.setRecognitionLevel_(level)
            req.setRecognitionLanguages_(self.languages)
            req.setUsesLanguageCorrection_(True)
            url = NSURL.fileURLWithPath_(tmp)
            handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(url, None)
            ok, err = handler.performRequests_error_([req], None)
            if not ok:
                raise RuntimeError(f"Vision OCR 失败: {err}")
            observations = list(req.results() or [])
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass

        items: list[OCRItem] = []
        for obs in observations:
            try:
                cands = obs.topCandidates_(1)
                if not cands:
                    continue
                text = str(cands[0].string() or "").strip()
                conf = float(obs.confidence())
            except Exception:
                continue
            if not text or conf < self.min_confidence:
                continue
            # skip pure punctuation / single symbols
            if not any(ch.isalnum() or "\u4e00" <= ch <= "\u9fff" for ch in text):
                continue
            bb = obs.boundingBox()  # normalized, origin bottom-left
            x = float(bb.origin.x) * 1000.0
            y = (1.0 - float(bb.origin.y) - float(bb.size.height)) * 1000.0
            w = float(bb.size.width) * 1000.0
            h = float(bb.size.height) * 1000.0
            x, y = max(0.0, x), max(0.0, y)
            w, h = min(1000.0 - x, max(1.0, w)), min(1000.0 - y, max(1.0, h))
            items.append(OCRItem(text=text[:64], confidence=conf, bbox_norm=(x, y, w, h)))

        # Reading order: top-to-bottom, left-to-right; drop near-duplicates; cap lines.
        items.sort(key=lambda it: (round(it.bbox_norm[1] / 12.0), it.bbox_norm[0]))
        seen: set[str] = set()
        out: list[OCRItem] = []
        for it in items:
            key = f"{it.text}|{round(it.bbox_norm[0] / 15)}|{round(it.bbox_norm[1] / 15)}"
            if key in seen:
                continue
            seen.add(key)
            out.append(it)
            if len(out) >= self.max_lines:
                break
        self.last_elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return out


def ocr_item_to_global_rect(item: OCRItem, window_bounds: Rect) -> Rect:
    """Convert a norm1000 bbox (window-relative) to a global points rect."""
    x = window_bounds.x + item.bbox_norm[0] / 1000.0 * window_bounds.w
    y = window_bounds.y + item.bbox_norm[1] / 1000.0 * window_bounds.h
    w = item.bbox_norm[2] / 1000.0 * window_bounds.w
    h = item.bbox_norm[3] / 1000.0 * window_bounds.h
    return Rect(x, y, w, h)
