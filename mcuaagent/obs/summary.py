"""Compact textual summary of an observation for the planning LLM (no screenshots by default)."""
from __future__ import annotations

from ..models import Observation


def summarize_obs(obs: Observation, max_texts: int = 14) -> dict:
    if obs is None:
        return {}
    texts: list[str] = []
    seen: set[str] = set()

    def add(t: str) -> None:
        t = " ".join((t or "").split())
        if not t or len(t) < 1 or t in seen:
            return
        seen.add(t)
        texts.append(t[:60])

    if obs.ax is not None:
        for n in obs.ax.nodes:
            if n.role in ("AXButton", "AXLink", "AXTextField", "AXTextArea", "AXSearchField", "AXCheckBox", "AXPopUpButton", "AXMenuItem", "AXStaticText", "AXTabGroup"):
                t = n.label
                if t and t != n.role:
                    add(t)
            if len(texts) >= max_texts:
                break
    if len(texts) < max_texts:
        for n in obs.dom_nodes:
            add(n.label)
            if len(texts) >= max_texts:
                break
    if obs.ocr_used and len(texts) < max_texts:
        for n in obs.ocr_nodes:
            add(n.label)
            if len(texts) >= max_texts:
                break
    win = obs.window
    vis_windows = []
    for w in getattr(obs, "windows", []) or []:
        if w.layer == 0 and (w.title or w.owner_name):
            label = f"{w.owner_name}: {w.title}".strip(": ")
            if label and label not in vis_windows:
                vis_windows.append(label)
    protected = list(getattr(obs, "capture_protected", []) or [])
    out = {
        "mode": getattr(obs, "mode", "window"),
        "app": obs.app_name,
        "bundle": obs.app_bundle,
        "window_title": win.title if win else "",
        "window_bounds_pt": win.bounds.to_dict() if win else None,
        "screen_bounds_pt": obs.screen_bounds.to_dict() if obs.screen_bounds else None,
        "visible_windows": vis_windows[:6],
        "visible_texts_sample": texts[:max_texts],
        "ax_node_count": len(obs.ax.nodes) if obs.ax else 0,
        "ocr_used": obs.ocr_used,
        "dom_node_count": len(obs.dom_nodes),
    }
    if protected:
        out["capture_protected_windows"] = protected
        out["capture_warning"] = (
            "以下屏幕上的窗口启用了屏幕捕获保护（kCGWindowSharingState=0），截图中看不到它们的内容"
            "（那些区域显示的是其下方的桌面 / 其他应用）：" + "、".join(protected) + "。"
            "不要根据截图中这些区域出现的桌面 / 小组件 / 其他应用内容判断该窗口的界面；"
            "该窗口的像素对 Agent 不可见，只能使用其 AX 控件、键盘快捷键，或判断为无法通过截图完成。"
        )
    return out
