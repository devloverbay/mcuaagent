"""Window screenshot capture (screencapture -l as primary; ScreenCaptureKit is a future backend)."""
from __future__ import annotations

import base64
import io
import os
import shutil
import subprocess
import tempfile
from typing import Optional

from PIL import Image

from ..models import ObservationError

SCREENCAPTURE = shutil.which("screencapture") or "/usr/sbin/screencapture"


def capture_to_file(window_id: int, out_path: str, timeout_s: float = 5.0) -> str:
    """Capture a single window (no shadow, no sound) to a PNG file. Origin = window top-left."""
    cmd = [SCREENCAPTURE, "-x", "-o", "-t", "png", "-l", str(int(window_id)), out_path]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout_s, text=True)
    except subprocess.TimeoutExpired as e:
        raise ObservationError(f"screencapture 超时（window={window_id}）") from e
    except OSError as e:
        raise ObservationError(f"无法执行 screencapture: {e}") from e
    if proc.returncode != 0 or not os.path.isfile(out_path) or os.path.getsize(out_path) == 0:
        err = (proc.stderr or proc.stdout or "").strip()[:300]
        raise ObservationError(f"窗口截图失败（window={window_id}, rc={proc.returncode}）: {err}")
    return out_path


def capture_pil(window_id: int, timeout_s: float = 5.0) -> Image.Image:
    """Capture window into a PIL RGB image (pixels; Retina is typically 2× points)."""
    fd, tmp = tempfile.mkstemp(prefix="mcuaagent_cap_", suffix=".png")
    os.close(fd)
    try:
        capture_to_file(window_id, tmp, timeout_s=timeout_s)
        with Image.open(tmp) as im:
            return im.convert("RGB")
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def capture_screen_to_file(out_path: str, timeout_s: float = 8.0, display_index: int = 1) -> str:
    """Capture one display (full screen, no sound) to a PNG file. Pixels; origin = top-left.

    display_index follows `screencapture -D` numbering: 1 = main display, 2 = second display, ...
    """
    cmd = [SCREENCAPTURE, "-x", "-o", "-t", "png", "-D", str(int(display_index)), out_path]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout_s, text=True)
    except subprocess.TimeoutExpired as e:
        raise ObservationError("全屏截图超时") from e
    except OSError as e:
        raise ObservationError(f"无法执行 screencapture: {e}") from e
    if proc.returncode != 0 or not os.path.isfile(out_path) or os.path.getsize(out_path) == 0:
        err = (proc.stderr or proc.stdout or "").strip()[:300]
        raise ObservationError(f"全屏截图失败（rc={proc.returncode}）: {err}")
    return out_path


def capture_screen_pil(timeout_s: float = 8.0, display_index: int = 1) -> Image.Image:
    """Capture one display into a PIL RGB image (full screen; Retina is typically 2× points)."""
    fd, tmp = tempfile.mkstemp(prefix="mcuaagent_screen_", suffix=".png")
    os.close(fd)
    try:
        capture_screen_to_file(tmp, timeout_s=timeout_s, display_index=display_index)
        with Image.open(tmp) as im:
            return im.convert("RGB")
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def data_url_from_pil(image: Image.Image, max_side: int = 0, fmt: str = "PNG") -> str:
    """Encode a PIL image as a data URL for the 2B service."""
    img = image
    if max_side and max(img.size) > max_side:
        img = img.copy()
        img.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        img.convert("RGB").save(buf, format="JPEG", quality=90)
        mime = "image/jpeg"
    else:
        img.save(buf, format="PNG", optimize=False, compress_level=3)
        mime = "image/png"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def data_url_from_file(path: str, max_side: int = 0) -> str:
    with Image.open(path) as im:
        return data_url_from_pil(im.convert("RGB"), max_side=max_side)


def save_pil(image: Image.Image, path: Optional[str] = None) -> str:
    if path is None:
        fd, path = tempfile.mkstemp(prefix="mcuaagent_img_", suffix=".png")
        os.close(fd)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    image.save(path, format="PNG")
    return path
