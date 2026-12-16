"""Shared test helpers: hermetic config + synthetic observations/candidates (no real macOS calls)."""
from __future__ import annotations

import copy
from PIL import Image, ImageDraw

from mcuaagent.config import Config
from mcuaagent.models import AXNode, AXTree, Candidate, Observation, Rect, WindowInfo
from mcuaagent.verify.rules import a_hash_hex

BASE_CONFIG: dict = {
    "decision": {
        "api": "decide", "url": "http://127.0.0.1:9/v1/systemone", "model": "VLX-Decide-1.0-27B", "api_key": "",
        "timeout_s": 2.0, "connect_timeout_s": 1.0,
        "retries": 0, "mock": False, "probability_temperature": 1.0, "image_max_side": 0,
        "circuit": {"failure_threshold": 3, "window_s": 30.0},
    },
    "llm": {"base_url": "", "api_key": "", "model": "", "timeout_s": 5.0, "temperature": 0.1, "max_tokens": 300, "reasoning_effort": "", "send_screenshot": False},
    "thresholds": {"done": 0.70, "abstain": 0.50, "conf": 0.50, "gray": 0.15, "verify": 0.60},
    "runtime": {
        "max_steps": 15, "max_retry": 2, "max_fallback": 3, "max_candidates": 20, "hard_candidate_cap": 30,
        "ocr_candidate_cap": 30, "n_sparse": 5, "ax_max_nodes": 2000, "ax_max_depth": 20, "ax_call_timeout_ms": 300,
        "ax_tree_timeout_ms": 800, "ax_cache_ttl_ms": 150, "history_for_llm": 4,
    },
    "candidates": {
        "min_area_pt": 64, "same_source_iou": 0.6, "cross_source_iou": 0.5, "text_max_len": 64,
        "source_prior": {"ax": 0.10, "dom": 0.10, "ocr": 0.03},
    },
    "ocr": {"enabled": False, "languages": ["zh-Hans", "en-US"], "recognition_level": "accurate", "max_side": 1400, "min_confidence": 0.25, "max_lines": 120},
    "browser": {"enabled": False, "cdp_url": "http://127.0.0.1:9222", "timeout_s": 1.0},
    "verify": {
        "mode": "rule_first", "settle_ms": 0, "stable_poll_ms": 10, "stable_max_ms": 0, "stable_hash_hamming": 2,
        "open_app_wait_s": 0.2, "text_wait_ms": 10, "pixel_diff_threshold": 0.015, "pixel_diff_margin_norm": 25,
        "image_analysis_width": 720, "text_like_min_len": 2, "text_send_pause_s": 0,
    },
    "safety": {
        "confirm_mode": "block", "max_text_len": 2000, "send_rate_limit_s": 10.0, "allowed_contacts": [], "blocked_apps": [],
        "dangerous_keywords": ["支付", "删除", "清空", "转账", "购买", "关机", "重启", "修改密码", "发送文件"],
        "send_keywords": ["发送", "Send"], "sensitive_text_patterns": ["密码", "password", "验证码", "信用卡"],
    },
    "apps": {
        "aliases": {
            "微信": {"bundle": "com.tencent.xinWeChat", "name": "WeChat"},
            "WeChat": {"bundle": "com.tencent.xinWeChat", "name": "WeChat"},
            "Finder": {"bundle": "com.apple.finder", "name": "Finder"},
            "备忘录": {"bundle": "com.apple.Notes", "name": "Notes"},
            "系统设置": {"bundle": "com.apple.systempreferences", "name": "System Settings"},
        }
    },
    "logging": {"runs_dir": "runs"},
}


def setd(cfg: Config, dotted: str, value) -> None:
    cfg.set(dotted, value)


def make_cfg(**overrides) -> Config:
    """make_cfg(decision__mock=True) -> nested override by double underscore."""
    data = copy.deepcopy(BASE_CONFIG)
    for k, v in overrides.items():
        parts = k.split("__")
        cur = data
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = v
    return Config.from_dict(data)


def make_window(window_id: int = 1, pid: int = 100, title: str = "首页", owner: str = "Finder", bounds=(0, 0, 1000, 1000)) -> WindowInfo:
    return WindowInfo(window_id=window_id, pid=pid, owner_name=owner, title=title, layer=0, bounds=Rect(*bounds))


def node_ax(index: int, role: str, title: str = "", bbox=(10, 10, 50, 30), actions=(), *, value: str = "", description: str = "", enabled: bool = True, focused: bool = False, ref=None, source: str = "ax", role_description: str = "", confidence: float = 1.0) -> AXNode:
    return AXNode(
        index=index, role=role, title=title, description=description, role_description=role_description, value=value,
        bbox_pt=Rect(*bbox) if bbox is not None else None, enabled=enabled, focused=focused, actions=list(actions), ref=ref,
        source=source, confidence=confidence,
    )


def make_image(color=(250, 250, 250), size=(400, 400), rects=()) -> Image.Image:
    img = Image.new("RGB", size, color)
    d = ImageDraw.Draw(img)
    for r in rects:
        d.rectangle(r, fill=(20, 20, 20))
    return img


def make_obs(
    *,
    title: str = "首页",
    bundle: str = "com.apple.finder",
    app: str = "Finder",
    pid: int = 100,
    window_id: int = 1,
    bounds=(0, 0, 1000, 1000),
    nodes=None,
    texts=(),
    screenshot: Image.Image | None = None,
    phash: str | None = None,
    ocr_nodes=None,
    ocr_used: bool = False,
    dom_nodes=None,
    phase: str = "before",
    obs_id: str | None = None,
    mode: str = "window",
    screen_bounds: Rect | None = None,
    window="auto",
    windows=None,
) -> Observation:
    if screenshot is None:
        screenshot = make_image()
    if nodes is None:
        nodes = [
            node_ax(0, "AXApplication", bbox=None),
            node_ax(1, "AXWindow", title=title, bbox=None),
            node_ax(2, "AXButton", "搜索", (100, 100, 80, 30), ["AXPress"]),
        ]
    for i, t in enumerate(texts or ()):
        nodes = list(nodes) + [node_ax(100 + i, "AXStaticText", t, (10, 300 + 30 * i, 200, 20))]
    win = make_window(window_id=window_id, pid=pid, title=title, bounds=bounds, owner=app) if window == "auto" else window
    if windows is None:
        windows = [win] if win is not None else []
    obs = Observation(
        obs_id=obs_id or f"obs_{phase}_{title}_{phash or ''}",
        phase=phase, app_pid=pid, app_name=app, app_bundle=bundle, window=win, mode=mode, screen_bounds=screen_bounds,
        windows=list(windows), screenshot=screenshot,
        screenshot_phash=phash or a_hash_hex(screenshot), ax=AXTree(nodes=nodes, app_pid=pid), ocr_nodes=list(ocr_nodes or []),
        ocr_used=ocr_used or bool(ocr_nodes), dom_nodes=list(dom_nodes or []),
    )
    return obs


def make_candidate(
    id_: str = "ax_1",
    text: str = "搜索",
    *,
    source: str = "ax",
    point_norm=(108, 115),
    bbox_norm=(80, 100, 40, 30),
    fingerprint: str | None = None,
    actions=("AXPress",),
    ax_ref=None,
    bbox_pt: Rect | None = None,
    rank: int | None = None,
    pid: int = 0,
    window_id: int = 0,
) -> Candidate:
    try:
        r = int(str(id_).split("_")[-1])
    except Exception:
        r = 1
    return Candidate(
        id=id_, source=source, text=text, role="AXButton" if source == "ax" else "DOMElement", actions=list(actions),
        bbox_pt=bbox_pt or Rect(108 - 20, 115 - 15, 40, 30), bbox_norm=bbox_norm, point_norm=point_norm, score=0.9,
        fingerprint=fingerprint or f"{source}|btn|{text}|{int(bbox_norm[0])},{int(bbox_norm[1])}", rank=rank or r, ax_ref=ax_ref,
        pid=pid, window_id=window_id,
    )
