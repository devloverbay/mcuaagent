"""Optional one-step coordinate prefetch for the async Hint Pipeline.

When the success-branch Predictor prefetch has already predicted the next hint (using the pre-action
screenshot), we can ask the same pure-localization Execution API to locate that next hint's coordinates in
the background while the current action is still executing. When the next hint actually starts, the cached
result is reused only if the fresh post-action screenshot validates:

  * plan signature/version, target cursor/step_no, hint signature & action still match;
  * the background task is already done (we NEVER wait for it on the critical path);
  * result `ok`, action matches, point/bbox are sane, confidence >= `min_confidence`;
  * screenshot sizes are identical, and (optionally) app bundle / window identity / bounds are unchanged;
  * the local patch around the target point/bbox is still visually similar in old vs new screenshot.

Nothing in this module performs real input or calls ActionExecutor; it only holds cached `exec_res` data and
pure validation helpers (Pillow + stdlib).
"""
from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from PIL import Image, ImageChops, ImageStat

from ..decision.hint_clients import NEED_POINT_ACTIONS, normalize_action
from ..models import Observation
from ..verify.rules import a_hash_hex


@dataclass
class CoordPrefetchConfig:
    enabled: bool = False
    success_branch: bool = True
    min_confidence: float = 0.60
    require_same_window: bool = True
    patch_similarity_threshold: float = 0.92
    patch_radius_px: int = 48
    patch_margin_px: int = 16
    window_bounds_tolerance_pt: float = 2.0

    @classmethod
    def from_cfg(cls, cfg: Any) -> "CoordPrefetchConfig":
        get = cfg.get if hasattr(cfg, "get") else (lambda k, d=None: d)

        def _f(key: str, default: float) -> float:
            try:
                return float(get(f"hint_pipeline.coord_prefetch.{key}", default))
            except (TypeError, ValueError):
                return float(default)

        def _i(key: str, default: int) -> int:
            try:
                return int(get(f"hint_pipeline.coord_prefetch.{key}", default))
            except (TypeError, ValueError):
                return int(default)

        return cls(
            enabled=bool(get("hint_pipeline.coord_prefetch.enabled", False)),
            success_branch=bool(get("hint_pipeline.coord_prefetch.success_branch", True)),
            min_confidence=max(0.0, min(1.0, _f("min_confidence", 0.60))),
            require_same_window=bool(get("hint_pipeline.coord_prefetch.require_same_window", True)),
            patch_similarity_threshold=max(0.0, min(1.0, _f("patch_similarity_threshold", 0.92))),
            patch_radius_px=max(4, _i("patch_radius_px", 48)),
            patch_margin_px=max(0, _i("patch_margin_px", 16)),
            window_bounds_tolerance_pt=max(0.0, _f("window_bounds_tolerance_pt", 2.0)),
        )


def obs_snapshot(obs: Observation) -> dict:
    """Small immutable-ish window/app snapshot for same-window validation."""
    win = getattr(obs, "window", None)
    b = getattr(win, "bounds", None) if win is not None else None
    return {
        "app_pid": int(getattr(obs, "app_pid", 0) or 0),
        "app_bundle": str(getattr(obs, "app_bundle", "") or ""),
        "has_window": win is not None,
        "window_id": int(getattr(win, "window_id", 0) or 0) if win is not None else 0,
        "window_pid": int(getattr(win, "pid", 0) or 0) if win is not None else 0,
        "window_bounds_pt": ([float(b.x), float(b.y), float(b.w), float(b.h)] if b is not None else None),
    }


def screenshot_hash(img: Optional[Image.Image]) -> str:
    """Fast 64-bit perceptual source-screenshot hash (aHash; same as Observation.screenshot_phash)."""
    if img is None:
        return ""
    try:
        return a_hash_hex(img)
    except Exception:
        return ""


@dataclass
class CoordPrefetchState:
    plan_sig: str
    plan_version: int
    parent_cursor: int
    target_cursor: int
    target_step_no: int
    hint_sig: str
    action: str
    branch: str
    target: str
    source_snapshot: dict
    source_hash: str
    source_screenshot: Optional[Image.Image]
    launched_at: float
    launched_wall_at: float = 0.0
    hint: dict = field(default_factory=dict)
    image_data_url: str = ""
    task: Optional[asyncio.Task] = None
    result: Optional[dict] = None
    latency_ms: int = 0
    finished_at: Optional[float] = None
    error: str = ""
    consumed: bool = False
    trace_saved: bool = False
    extra: dict = field(default_factory=dict)


def result_summary(res: Optional[dict]) -> dict:
    if not isinstance(res, dict):
        return {}
    keys = ("ok", "status", "action", "point_norm", "bbox_norm", "confidence", "reason", "error",
            "grid_used", "grid_chain", "grid_refined")
    return {k: res.get(k) for k in keys if k in res}


def validate_point_result(res: Any, *, expected_action: str, min_confidence: float) -> tuple[bool, str, dict]:
    info: dict[str, Any] = {}
    if not isinstance(res, dict):
        return False, "result_missing", info
    if not res.get("ok"):
        why = str(res.get("error") or res.get("reason") or "not_ok")[:120]
        return False, f"result_not_ok:{why}", info
    status = res.get("status")
    if status is not None and str(status).strip().lower() != "action":
        return False, f"result_status:{status}", info
    got_action = normalize_action(res.get("action"), "")
    if got_action != expected_action:
        return False, f"result_action_mismatch:{got_action}!={expected_action}", info
    pt = res.get("point_norm")
    if not isinstance(pt, (list, tuple)) or len(pt) < 2:
        return False, "point_missing", info
    try:
        px, py = float(pt[0]), float(pt[1])
    except (TypeError, ValueError):
        return False, "point_not_numeric", info
    if not (math.isfinite(px) and math.isfinite(py)) or not (0.0 <= px <= 1000.0 and 0.0 <= py <= 1000.0):
        return False, f"point_out_of_range:{px},{py}", info
    info["point_norm"] = [px, py]
    bbox = res.get("bbox_norm")
    if bbox is not None:
        if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
            return False, "bbox_invalid", info
        try:
            bx, by, bw, bh = [float(v) for v in bbox[:4]]
        except (TypeError, ValueError):
            return False, "bbox_not_numeric", info
        if not all(math.isfinite(v) for v in (bx, by, bw, bh)) or bw <= 0 or bh <= 0 or \
                bx < -0.01 or by < -0.01 or bx + bw > 1000.01 or by + bh > 1000.01:
            return False, f"bbox_out_of_range:{bx},{by},{bw},{bh}", info
        info["bbox_norm"] = [bx, by, bw, bh]
    try:
        conf = float(res.get("confidence"))
    except (TypeError, ValueError):
        return False, "confidence_invalid", info
    if not math.isfinite(conf) or conf < 0.0 or conf > 1.0:
        return False, f"confidence_invalid:{conf}", info
    info["confidence"] = conf
    if conf < float(min_confidence):
        return False, f"confidence_below_threshold:{conf:.2f}<{float(min_confidence):.2f}", info
    return True, "", info


def validate_same_window(snapshot: dict, new_obs: Observation, *, tolerance_pt: float = 2.0) -> tuple[bool, str]:
    cur = obs_snapshot(new_obs)
    old_bundle = str(snapshot.get("app_bundle") or "")
    new_bundle = str(cur.get("app_bundle") or "")
    if old_bundle and new_bundle and old_bundle != new_bundle:
        return False, f"app_bundle_changed:{old_bundle}!={new_bundle}"
    if not old_bundle or not new_bundle:
        if old_bundle != new_bundle:
            return False, "app_bundle_changed"
    old_pid = int(snapshot.get("app_pid") or 0)
    new_pid = int(cur.get("app_pid") or 0)
    if old_pid > 0 and new_pid > 0 and old_pid != new_pid:
        return False, f"app_pid_changed:{old_pid}!={new_pid}"
    if bool(snapshot.get("has_window")) != bool(cur.get("has_window")):
        return False, "window_presence_changed"
    if not snapshot.get("has_window"):
        return False, "window_missing"
    if int(snapshot.get("window_id") or 0) != int(cur.get("window_id") or 0):
        return False, f"window_id_changed:{snapshot.get('window_id')}!={cur.get('window_id')}"
    if int(snapshot.get("window_pid") or 0) != int(cur.get("window_pid") or 0):
        return False, f"window_pid_changed:{snapshot.get('window_pid')}!={cur.get('window_pid')}"
    ob = snapshot.get("window_bounds_pt")
    nb = cur.get("window_bounds_pt")
    if not ob or not nb:
        return False, "window_bounds_missing"
    tol = max(0.0, float(tolerance_pt))
    if any(abs(float(a) - float(b)) > tol for a, b in zip(ob, nb)):
        return False, f"window_bounds_changed:{ob}->{nb}"
    return True, ""


def validate_local_patch(old_img: Optional[Image.Image], new_img: Optional[Image.Image],
                         point_norm: Any, bbox_norm: Any, cfg: CoordPrefetchConfig) -> dict:
    """Compare a local RGB patch around target point/bbox between old and new screenshots.

    Similarity = 1 - mean_abs_rgb_diff / 255 (1.0 = identical local UI). A patch is built as the union of
    `point ± patch_radius_px` and the bbox (if present), expanded by `patch_margin_px`, clamped to image
    bounds. This catches local UI changes (popup opened over target, scrolling, window moved/occluded) while
    ignoring unrelated changes elsewhere on the screen.
    """
    if old_img is None or new_img is None:
        return {"ok": False, "reason": "screenshot_missing", "similarity": 0.0}
    if old_img.size != new_img.size:
        return {"ok": False, "reason": f"screenshot_size_changed:{old_img.size}!={new_img.size}", "similarity": 0.0}
    w, h = old_img.size
    if w < 2 or h < 2:
        return {"ok": False, "reason": "screenshot_too_small", "similarity": 0.0}
    try:
        px = float(point_norm[0]) / 1000.0 * w
        py = float(point_norm[1]) / 1000.0 * h
    except (TypeError, ValueError, IndexError):
        return {"ok": False, "reason": "point_invalid", "similarity": 0.0}
    if not (math.isfinite(px) and math.isfinite(py)):
        return {"ok": False, "reason": "point_invalid", "similarity": 0.0}
    radius = max(1.0, float(cfg.patch_radius_px))
    x0, y0, x1, y1 = px - radius, py - radius, px + radius, py + radius
    if isinstance(bbox_norm, (list, tuple)) and len(bbox_norm) >= 4:
        try:
            bx, by, bw, bh = [float(v) for v in bbox_norm[:4]]
            if all(math.isfinite(v) for v in (bx, by, bw, bh)) and bw > 0 and bh > 0:
                bx0, by0 = bx / 1000.0 * w, by / 1000.0 * h
                bx1, by1 = (bx + bw) / 1000.0 * w, (by + bh) / 1000.0 * h
                x0, y0 = min(x0, bx0), min(y0, by0)
                x1, y1 = max(x1, bx1), max(y1, by1)
        except (TypeError, ValueError):
            pass
    margin = max(0.0, float(cfg.patch_margin_px))
    x0 -= margin; y0 -= margin; x1 += margin; y1 += margin
    ix0 = max(0, int(math.floor(x0)))
    iy0 = max(0, int(math.floor(y0)))
    ix1 = min(w, int(math.ceil(x1)))
    iy1 = min(h, int(math.ceil(y1)))
    if ix1 - ix0 < 2 or iy1 - iy0 < 2:
        return {"ok": False, "reason": "patch_empty", "similarity": 0.0}
    try:
        a = old_img.convert("RGB").crop((ix0, iy0, ix1, iy1))
        b = new_img.convert("RGB").crop((ix0, iy0, ix1, iy1))
        stat = ImageStat.Stat(ImageChops.difference(a, b))
        means = stat.mean
        mean_abs = sum(float(v) for v in means) / float(max(1, len(means)))
    except Exception as e:
        return {"ok": False, "reason": f"patch_compare_error:{type(e).__name__}", "similarity": 0.0}
    similarity = max(0.0, min(1.0, 1.0 - mean_abs / 255.0))
    ok = similarity >= float(cfg.patch_similarity_threshold)
    return {
        "ok": ok,
        "reason": "" if ok else f"patch_similarity_below_threshold:{similarity:.4f}<{cfg.patch_similarity_threshold:.4f}",
        "similarity": round(similarity, 5),
        "mean_abs_diff": round(mean_abs, 3),
        "patch_px": [ix0, iy0, ix1 - ix0, iy1 - iy0],
    }


def validate_prefetch_state(state: CoordPrefetchState, *, new_obs: Observation, hint: dict, action: str,
                            cursor: int, step_no: int, plan_sig: str, plan_version: int,
                            cfg: CoordPrefetchConfig) -> dict:
    """Validate a cached coordinate prefetch against the next step's real context + fresh screenshot.

    Returns dict with ok(bool), kind ("hit" | "context_mismatch" | "not_ready" | "validation_failure"),
    reason(str), checks(dict), and on hit result / similarity / confidence.
    Never mutates or waits on the task; caller handles cancellation on not_ready.
    """
    checks: dict[str, Any] = {
        "plan_sig": state.plan_sig == plan_sig,
        "plan_version": int(state.plan_version) == int(plan_version),
        "cursor": int(state.target_cursor) == int(cursor),
        "step_no": int(state.target_step_no) == int(step_no),
        "branch": state.branch == "success",
        "action": normalize_action(state.action, "") == normalize_action(action, ""),
        "hint_sig": state.hint_sig == _hint_sig_light(hint),
    }
    ctx_bad = [k for k, v in checks.items() if not v]
    if ctx_bad:
        return {"ok": False, "kind": "context_mismatch", "reason": "context_mismatch:" + ",".join(ctx_bad),
                "checks": checks}

    task = state.task
    if task is not None and not task.done():
        return {"ok": False, "kind": "not_ready", "reason": "task_not_done", "checks": checks}
    if task is not None and task.cancelled():
        return {"ok": False, "kind": "validation_failure", "reason": "task_cancelled", "checks": checks}

    src_now_hash = screenshot_hash(state.source_screenshot)
    checks["source_hash"] = bool(state.source_hash) and src_now_hash == state.source_hash
    if not checks["source_hash"]:
        return {"ok": False, "kind": "validation_failure", "reason": "source_hash_mismatch", "checks": checks}

    res = state.result
    ok_res, why_res, rinfo = validate_point_result(res, expected_action=normalize_action(action, ""),
                                                    min_confidence=cfg.min_confidence)
    checks["result"] = ok_res
    if not ok_res:
        reason = why_res if why_res != "result_missing" or not state.error else f"result_missing:{state.error[:100]}"
        return {"ok": False, "kind": "validation_failure", "reason": reason, "checks": checks}

    old_img, new_img = state.source_screenshot, getattr(new_obs, "screenshot", None)
    if old_img is None or new_img is None:
        return {"ok": False, "kind": "validation_failure", "reason": "screenshot_missing", "checks": checks}
    checks["screenshot_size"] = old_img.size == new_img.size
    if not checks["screenshot_size"]:
        return {"ok": False, "kind": "validation_failure",
                "reason": f"screenshot_size_changed:{old_img.size}!={new_img.size}", "checks": checks}

    if cfg.require_same_window:
        ok_win, why_win = validate_same_window(state.source_snapshot, new_obs,
                                               tolerance_pt=cfg.window_bounds_tolerance_pt)
        checks["same_window"] = ok_win
        if not ok_win:
            return {"ok": False, "kind": "validation_failure", "reason": why_win, "checks": checks}
    else:
        checks["same_window"] = None

    patch = validate_local_patch(old_img, new_img, rinfo.get("point_norm"), rinfo.get("bbox_norm"), cfg)
    checks["patch"] = patch
    if not patch.get("ok"):
        return {"ok": False, "kind": "validation_failure", "reason": str(patch.get("reason") or "patch_changed"),
                "checks": checks, "patch_similarity": patch.get("similarity")}
    return {"ok": True, "kind": "hit", "reason": "", "checks": checks, "result": res,
            "patch_similarity": patch.get("similarity"), "confidence": rinfo.get("confidence"),
            "point_norm": rinfo.get("point_norm"), "bbox_norm": rinfo.get("bbox_norm")}


def _hint_sig_light(hint: Any) -> str:
    h = hint if isinstance(hint, dict) else {}
    return (f"{normalize_action(h.get('action'))}|{str(h.get('target') or '')}|"
            f"{str(h.get('text') or '')}|{str(h.get('keys') or '')}")
