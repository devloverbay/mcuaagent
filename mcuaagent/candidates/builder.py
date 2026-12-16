"""Candidate builder: multi-source -> filter -> dedupe -> rank -> truncate -> ids + none."""
from __future__ import annotations

import random
from typing import Any, Optional

from ..constants import CLICK_ACTIONS, CLICK_ROLES
from ..models import AXNode, Candidate, Observation
from ..shortcuts import load_shortcut_items, shortcut_match_text, shortcut_text
from . import coords
from .rank import normalize_text, score_candidate

ROLE_FALLBACK = {
    "AXTextField": "文本输入框",
    "AXTextArea": "文本区域",
    "AXSearchField": "搜索输入框",
    "AXButton": "按钮",
    "AXCheckBox": "复选框",
    "AXPopUpButton": "下拉菜单",
    "AXComboBox": "下拉输入框",
    "AXLink": "链接",
    "AXRadioButton": "单选框",
    "AXTabGroup": "标签页",
    "AXMenuItem": "菜单项",
    "AXDockItem": "程序坞图标",
    "AXSlider": "滑块",
}

SOURCE_PRIORITY = {"ax": 0, "dom": 1, "key": 2, "ocr": 3}
MENU_BAR_ROLES = ("AXMenuBarItem", "AXMenuItem")
MENU_INTENT_WORDS = ("菜单", "menu", "退出", "偏好设置", "关于本机", "全屏")


def _wants_menu(instruction: str) -> bool:
    ins = (instruction or "").lower()
    return any(w in ins for w in MENU_INTENT_WORDS)


_STRONG_CLICK_ACTIONS = {"AXPress", "AXOpen", "AXConfirm", "AXPick"}


def is_interactive_node(node: AXNode) -> bool:
    if not node.enabled or node.bbox_pt is None:
        return False
    if node.source in ("dom", "ocr"):
        return True
    if node.role in CLICK_ROLES:
        return True
    # AXStaticText / AXGroup / AXImage on web pages often expose only AXShowMenu + AXScrollToVisible;
    # they are not clickable controls. Treating them as candidates makes models click unclickable text
    # (e.g. quiz option label "A:正确" instead of the actual A/B button) and also suppresses OCR sparse trigger.
    return any(a in _STRONG_CLICK_ACTIONS for a in node.actions)


class CandidateBuilder:
    def __init__(self, cfg: Any = None):
        self.cfg = cfg
        get = cfg.get if hasattr(cfg, "get") else (lambda k, d=None: d)
        self.max_candidates = int(get("runtime.max_candidates", 20))
        self.hard_cap = int(get("runtime.hard_candidate_cap", 30))
        self.ocr_cap = int(get("runtime.ocr_candidate_cap", 30))
        self.min_area_pt = float(get("candidates.min_area_pt", 64))
        self.same_iou = float(get("candidates.same_source_iou", 0.6))
        self.cross_iou = float(get("candidates.cross_source_iou", 0.5))
        self.text_max_len = int(get("candidates.text_max_len", 64))
        self.source_prior = get("candidates.source_prior", None) or {"ax": 0.10, "dom": 0.10, "key": 0.06, "ocr": 0.03}
        # common macOS keyboard shortcuts as selectable candidates (key_<rank>, no badge on the screenshot)
        self.shortcuts_enabled = bool(get("shortcuts.enabled", False))
        self.shortcut_items = load_shortcut_items(cfg) if self.shortcuts_enabled else []
        self.shortcut_max = max(0, int(get("shortcuts.max_candidates", 10)))

    def build(
        self,
        obs: Observation,
        instruction: str = "",
        max_candidates: Optional[int] = None,
        rng: Optional[random.Random] = None,
    ) -> list[Candidate]:
        # Reference frame: screen bounds in screen mode (default), window bounds in window mode.
        wb = obs.frame_bounds() if hasattr(obs, "frame_bounds") else (obs.window.bounds if obs.window else None)
        if wb is None or wb.w <= 1 or wb.h <= 1:
            return []

        nodes: list[AXNode] = []
        if obs.ax is not None:
            nodes.extend(n for n in obs.ax.nodes if n.source == "ax")
        nodes.extend(obs.dom_nodes)
        if obs.ocr_used:
            nodes.extend(obs.ocr_nodes)

        drafts: list[Candidate] = []
        for n in nodes:
            if not is_interactive_node(n):
                continue
            raw = (n.label or "").strip()
            if not raw:
                if n.source == "ocr":
                    continue
                raw = ROLE_FALLBACK.get(n.role) or n.role.replace("AX", "") or "元素"
            if n.source == "ocr":
                label = " ".join(raw.split())[: self.text_max_len]
                if not any(ch.isalnum() or "\u4e00" <= ch <= "\u9fff" for ch in label):
                    continue
            else:
                label = " ".join(raw.split())
                if len(label) > self.text_max_len:
                    label = label[: self.text_max_len - 1] + "…"

            clipped = coords.intersect(n.bbox_pt, wb)
            if clipped.area < self.min_area_pt:
                continue
            if clipped.area < 0.30 * n.bbox_pt.area:
                continue
            bbox_norm = coords.rect_to_norm(n.bbox_pt, wb)
            if bbox_norm[2] <= 0 or bbox_norm[3] <= 0:
                continue
            pn = coords.center_point_norm(n.bbox_pt, wb)
            score = score_candidate(label, instruction, n.source, bbox_norm, source_prior=self.source_prior, role=n.role)
            # Top-level menu-bar items (Apple/日历/文件/编辑…) otherwise fill the candidate list on sparse
            # windows and small models keep picking them instead of in-window buttons/fields; demote them unless
            # the subgoal actually targets a menu.
            if n.role in MENU_BAR_ROLES and not _wants_menu(instruction):
                score = round(max(0.0, score - 0.28), 4)
            owner_pid = int(getattr(n, "pid", 0) or 0) or int(getattr(obs, "app_pid", 0) or 0)
            owner_wid = int(getattr(n, "window_id", 0) or 0)
            if not owner_wid and obs.window is not None:
                owner_wid = obs.window.window_id
            drafts.append(
                Candidate(
                    id="",
                    source=n.source,
                    text=label,
                    role=n.role,
                    role_description=n.role_description,
                    actions=list(n.actions),
                    bbox_pt=clipped,
                    bbox_norm=bbox_norm,
                    point_norm=pn,
                    score=score,
                    enabled=True,
                    ax_ref=n.ref if n.source == "ax" else None,
                    pid=owner_pid,
                    window_id=owner_wid,
                )
            )

        # ---- keyboard shortcut candidates (no on-screen geometry; ranked by relevance to the instruction)
        if self.shortcuts_enabled and self.shortcut_items and self.shortcut_max > 0:
            sc: list[Candidate] = []
            for it in self.shortcut_items:
                label = shortcut_text(it)
                desc = str(it.get("desc", "") or "")
                score = score_candidate(shortcut_match_text(it), instruction, "key", (0.0, 0.0, 0.0, 0.0),
                                        source_prior=self.source_prior, role="AXShortcut")
                sc.append(
                    Candidate(
                        id="", source="key", text=label, role="AXShortcut", role_description=desc,
                        actions=[f"KEY:{it['keys']}"], bbox_pt=None, bbox_norm=(0.0, 0.0, 0.0, 0.0),
                        point_norm=(0.0, 0.0), score=score, enabled=True, pid=0, window_id=0,
                    )
                )
            sc.sort(key=lambda c: (-c.score, c.text))
            drafts.extend(sc[: self.shortcut_max])

        # Higher-priority sources first; within a source, higher score first.
        drafts.sort(key=lambda c: (SOURCE_PRIORITY.get(c.source, 9), -c.score, c.bbox_norm[1], c.bbox_norm[0]))
        kept: list[Candidate] = []
        for d in drafts:
            matched: Optional[Candidate] = None
            dt = normalize_text(d.text)
            for k in kept:
                iou = coords.norm_iou(d.bbox_norm, k.bbox_norm)
                kt = normalize_text(k.text)
                same_text = bool(dt) and dt == kt
                dist = coords.center_distance_norm(d.point_norm, k.point_norm)
                if d.source == k.source:
                    if iou > self.same_iou or (same_text and dist < 18.0):
                        matched = k
                        break
                else:
                    if iou > self.cross_iou or (same_text and (iou > 0.05 or dist < 22.0)):
                        matched = k
                        break
            if matched is not None:
                # only cross-source merges are interesting for debugging (same-source duplicates are just dropped)
                if d.source != matched.source and d.source not in matched.merged_from:
                    matched.merged_from.append(d.source)
                continue
            kept.append(d)

        # Rank and truncate
        kept.sort(key=lambda c: (-c.score, SOURCE_PRIORITY.get(c.source, 9), c.bbox_norm[1], c.bbox_norm[0]))
        if max_candidates is not None:
            cap = int(max_candidates)
        elif obs.ocr_used:
            cap = self.ocr_cap
        else:
            cap = self.max_candidates
        cap = max(1, min(cap, self.hard_cap))
        kept = kept[:cap]

        out: list[Candidate] = []
        for i, c in enumerate(kept, start=1):
            c.rank = i
            c.id = f"{c.source}_{i}"
            # Fingerprint is independent of the (rank-based) id so dual-question comparison can use it.
            c.fingerprint = f"{c.source}|{c.pid}|{c.role}|{normalize_text(c.text)[:24]}|{int(round(c.bbox_norm[0]))},{int(round(c.bbox_norm[1]))},{int(round(c.bbox_norm[2]))},{int(round(c.bbox_norm[3]))}"
            out.append(c)
        return out


def build_criteria(candidates: list[Candidate], rng: Optional[random.Random] = None, shuffle: bool = True) -> dict:
    """Build the `criteria` dict for next_control; includes `none` at a random position."""
    r = rng or random
    items = []
    for c in candidates:
        entry = c.criteria_entry()
        if c.source == "key" and c.role_description:
            entry = {**entry, "text": f"{c.text}：{c.role_description}"}
        items.append((c.id, entry))
    if shuffle:
        r.shuffle(items)
    none_pos = r.randint(0, len(items))
    result: dict = {}
    inserted = False
    for i, (k, v) in enumerate(items):
        if i == none_pos:
            result["none"] = "以上都不是"
            inserted = True
        result[k] = v
    if not inserted:
        result["none"] = "以上都不是"
    return result


def shift_candidates(candidates: list[Candidate], rng: Optional[random.Random] = None, k: int = 1) -> tuple[list[Candidate], dict[str, str]]:
    """Reorder & re-number candidates for the consistency dual-question.

    Returns (shifted_candidates, new_id -> original fingerprint mapping).
    Candidate objects are shallow copies so original rank/id stay intact for the first request.
    """
    import copy

    r = rng or random
    base = [copy.copy(c) for c in candidates]
    cands = list(base)
    n = len(base)
    if n > 1:
        original_fps = [c.fingerprint for c in base]
        # Rotation + optional reverse; retry until the fingerprint order really differs from the
        # first request (for n=2 a rotate+reverse would otherwise cancel out and yield the same layout).
        for _ in range(4):
            kk = (max(1, k) % (n - 1)) + 1 if n > 2 else 1
            perm = base[kk % n:] + base[: kk % n]
            if r.random() < 0.5:
                perm.reverse()
            if [c.fingerprint for c in perm] != original_fps:
                cands = perm
                break
        else:
            cands = base[1:] + base[:1]
    mapping: dict[str, str] = {}
    for i, c in enumerate(cands, start=1):
        # keep source prefix, change number -> ids differ from first request
        c.rank = i
        c.id = f"{c.source}_{i}"
        mapping[c.id] = c.fingerprint
    return cands, mapping
