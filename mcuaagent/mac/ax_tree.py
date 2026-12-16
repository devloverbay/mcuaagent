"""Accessibility (AX) tree reader using pyobjc ApplicationServices.

Design constraints (策划书 3.3.2):
- node cap 2000, depth cap 20, per-call timeout 300 ms, overall tree timeout 800 ms
- try AXManualAccessibility / AXEnhancedUserInterface for Electron / custom clients
- reading AXActions only for roles that can matter (saves many cross-process calls)
"""
from __future__ import annotations

import time
from collections import deque
from typing import Any, Optional

import ApplicationServices as AS
from CoreFoundation import kCFBooleanTrue

from ..constants import ACTION_ROLES
from ..models import AXNode, AXTree, Rect


def is_trusted(prompt: bool = False) -> bool:
    try:
        if prompt:
            return bool(AS.AXIsProcessTrustedWithOptions({"AXTrustedCheckOptionPrompt": True}))
        return bool(AS.AXIsProcessTrusted())
    except Exception:
        return False


def _copy(el: Any, attr: str) -> Any:
    try:
        res = AS.AXUIElementCopyAttributeValue(el, attr, None)
    except Exception:
        return None
    if isinstance(res, tuple) and len(res) == 2:
        err, val = res
        return val if err == 0 else None
    return res


def _to_str(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return v.strip()[:500]
    if isinstance(v, bool):
        return "1" if v else "0"
    try:
        return str(v).strip()[:500]
    except Exception:
        return ""


def _ax_value(v: Any, type_id: int) -> Any:
    if v is None:
        return None
    try:
        res = AS.AXValueGetValue(v, type_id, None)
    except Exception:
        return None
    if isinstance(res, tuple) and len(res) == 2:
        ok, out = res
        return out if ok else None
    return None


def _point(v: Any) -> Optional[tuple[float, float]]:
    p = _ax_value(v, AS.kAXValueCGPointType)
    if p is None:
        return None
    try:
        return float(p.x), float(p.y)
    except Exception:
        return None


def _size(v: Any) -> Optional[tuple[float, float]]:
    s = _ax_value(v, AS.kAXValueCGSizeType)
    if s is None:
        return None
    try:
        return float(s.width), float(s.height)
    except Exception:
        return None


def _actions(el: Any) -> list[str]:
    try:
        res = AS.AXUIElementCopyActionNames(el, None)
    except Exception:
        return []
    if isinstance(res, tuple) and len(res) == 2:
        err, acts = res
        if err != 0 or not acts:
            return []
        try:
            return [str(a) for a in acts]
        except Exception:
            return []
    return []


def _set_attr(el: Any, attr: str, value: Any) -> int:
    try:
        return int(AS.AXUIElementSetAttributeValue(el, attr, value))
    except Exception:
        return -1


def _set_timeout(el: Any, seconds: float) -> None:
    try:
        AS.AXUIElementSetMessagingTimeout(el, float(seconds))
    except Exception:
        pass


class AXTreeReader:
    def __init__(
        self,
        max_nodes: int = 2000,
        max_depth: int = 20,
        call_timeout_ms: int = 300,
        tree_timeout_ms: int = 800,
        include_menu_bar: bool = False,
    ):
        self.max_nodes = int(max_nodes)
        self.max_depth = int(max_depth)
        self.call_timeout_ms = int(call_timeout_ms)
        self.tree_timeout_ms = int(tree_timeout_ms)
        # The app's AXMenuBar subtree can contain hundreds of menu items that are not part of the
        # current window (no bbox, never candidates) yet cost a lot of cross-process calls.
        # Skipped by default; menu operations can opt in with include_menu_bar=True.
        self.include_menu_bar = bool(include_menu_bar)

    def _enable_manual_accessibility(self, app_el: Any) -> bool:
        ok = False
        for attr in ("AXManualAccessibility", "AXEnhancedUserInterface"):
            if _set_attr(app_el, attr, kCFBooleanTrue) == 0:
                ok = True
        return ok

    def read(
        self,
        pid: int,
        bundle_id: str = "",
        app_name: str = "",
        *,
        max_nodes: Optional[int] = None,
        max_depth: Optional[int] = None,
        include_menu_bar: Optional[bool] = None,
        tree_timeout_ms: Optional[int] = None,
    ) -> AXTree:
        t0 = time.perf_counter()
        max_nodes = int(max_nodes or self.max_nodes)
        max_depth = int(max_depth if max_depth is not None else self.max_depth)
        include_menu_bar = self.include_menu_bar if include_menu_bar is None else bool(include_menu_bar)
        total_timeout_ms = int(tree_timeout_ms if tree_timeout_ms is not None else self.tree_timeout_ms)
        tree = AXTree(app_pid=int(pid))

        if not is_trusted():
            tree.error = "无辅助功能（Accessibility）权限"
            tree.elapsed_ms = int((time.perf_counter() - t0) * 1000)
            return tree
        if not pid:
            tree.error = "无效 pid"
            tree.elapsed_ms = int((time.perf_counter() - t0) * 1000)
            return tree

        try:
            app_el = AS.AXUIElementCreateApplication(int(pid))
        except Exception as e:
            tree.error = f"创建 AX 应用元素失败: {e}"
            tree.elapsed_ms = int((time.perf_counter() - t0) * 1000)
            return tree
        if app_el is None:
            tree.error = "创建 AX 应用元素失败"
            tree.elapsed_ms = int((time.perf_counter() - t0) * 1000)
            return tree

        call_timeout_s = max(0.05, self.call_timeout_ms / 1000.0)
        _set_timeout(app_el, call_timeout_s)
        tree.enhanced_attempted = self._enable_manual_accessibility(app_el)

        deadline = t0 + max(0.05, total_timeout_ms / 1000.0)
        nodes: list[AXNode] = []
        queue: deque[tuple[Any, int]] = deque([(app_el, 0)])
        idx = 0
        truncated = False

        while queue:
            if len(nodes) >= max_nodes:
                truncated = True
                break
            if time.perf_counter() > deadline:
                truncated = True
                tree.error = tree.error or "AX 树采集超时（返回部分树）"
                break
            el, depth = queue.popleft()
            if el is None:
                continue
            if depth > 0:
                _set_timeout(el, call_timeout_s)
            role = _to_str(_copy(el, "AXRole"))
            if not role:
                continue
            if not include_menu_bar and role == "AXMenuBar":
                # Do NOT traverse the whole menu bar subtree (hundreds of nodes, cross-process calls), but
                # expose the top-level AXMenuBarItem entries (exact title + frame -> accurate clicks on
                # 「Safari浏览器 / 文件 / 编辑 ...」) and the AXMenuItems of any currently OPEN submenu
                # (AXMenu with a real frame), which is how 「退出 Safari浏览器」-style items become pressable.
                tree.skipped_menu_bars += 1
                bar_items = _copy(el, "AXChildren")
                try:
                    bar_list = list(bar_items or [])
                except Exception:
                    bar_list = []
                for bar_el in bar_list:
                    if bar_el is None:
                        continue
                    if len(nodes) >= max_nodes:
                        truncated = True
                        break
                    _set_timeout(bar_el, call_timeout_s)
                    if _to_str(_copy(bar_el, "AXRole")) != "AXMenuBarItem":
                        continue
                    b_title = _to_str(_copy(bar_el, "AXTitle"))
                    b_pos = _point(_copy(bar_el, "AXPosition"))
                    b_size = _size(_copy(bar_el, "AXSize"))
                    b_box = Rect(b_pos[0], b_pos[1], b_size[0], b_size[1]) if (b_pos is not None and b_size is not None and b_size[0] > 0 and b_size[1] > 0) else None
                    if b_box is None and not b_title:
                        continue
                    nodes.append(AXNode(
                        index=idx, role="AXMenuBarItem", title=b_title, bbox_pt=b_box,
                        enabled=True, actions=_actions(bar_el), depth=depth + 1, source="ax", ref=bar_el,
                    ))
                    idx += 1
                    # open submenu? closed AXMenus report a 0x0 size (they are only laid out when shown)
                    submenus = _copy(bar_el, "AXChildren")
                    try:
                        sub_list = list(submenus or [])
                    except Exception:
                        sub_list = []
                    for menu_el in sub_list:
                        if menu_el is None or _to_str(_copy(menu_el, "AXRole")) != "AXMenu":
                            continue
                        m_size = _size(_copy(menu_el, "AXSize"))
                        if not (m_size is not None and m_size[0] > 1 and m_size[1] > 1):
                            continue  # closed menu
                        menu_items = _copy(menu_el, "AXChildren")
                        try:
                            mi_list = list(menu_items or [])
                        except Exception:
                            mi_list = []
                        for mi_el in mi_list:
                            if mi_el is None:
                                continue
                            if len(nodes) >= max_nodes:
                                truncated = True
                                break
                            _set_timeout(mi_el, call_timeout_s)
                            if _to_str(_copy(mi_el, "AXRole")) != "AXMenuItem":
                                continue
                            mi_title = _to_str(_copy(mi_el, "AXTitle"))
                            if not mi_title:
                                continue
                            mi_pos = _point(_copy(mi_el, "AXPosition"))
                            mi_size = _size(_copy(mi_el, "AXSize"))
                            mi_box = Rect(mi_pos[0], mi_pos[1], mi_size[0], mi_size[1]) if (mi_pos is not None and mi_size is not None and mi_size[0] > 0 and mi_size[1] > 0) else None
                            mi_enabled_v = _copy(mi_el, "AXEnabled")
                            nodes.append(AXNode(
                                index=idx, role="AXMenuItem", title=mi_title, bbox_pt=mi_box,
                                enabled=True if mi_enabled_v is None else bool(mi_enabled_v),
                                actions=_actions(mi_el), depth=depth + 2, source="ax", ref=mi_el,
                            ))
                            idx += 1
                continue

            title = _to_str(_copy(el, "AXTitle"))
            desc = _to_str(_copy(el, "AXDescription"))
            role_desc = _to_str(_copy(el, "AXRoleDescription"))
            value = _to_str(_copy(el, "AXValue"))
            subrole = _to_str(_copy(el, "AXSubrole"))

            bbox: Optional[Rect] = None
            if role not in ("AXApplication", "AXWindow", "AXMenuBar"):
                pos = _point(_copy(el, "AXPosition"))
                size = _size(_copy(el, "AXSize"))
                if pos is not None and size is not None and size[0] > 0 and size[1] > 0:
                    bbox = Rect(pos[0], pos[1], size[0], size[1])

            enabled_v = _copy(el, "AXEnabled")
            enabled = True if enabled_v is None else bool(enabled_v)
            focused = bool(_copy(el, "AXFocused") or False)
            acts = _actions(el) if role in ACTION_ROLES else []

            node = AXNode(
                index=idx,
                role=role,
                subrole=subrole,
                title=title,
                description=desc,
                role_description=role_desc,
                value=value,
                bbox_pt=bbox,
                enabled=enabled,
                focused=focused,
                actions=acts,
                depth=depth,
                source="ax",
                ref=el,
            )
            nodes.append(node)
            idx += 1

            children = _copy(el, "AXChildren")
            if children:
                try:
                    child_list = list(children)
                except Exception:
                    child_list = []
                if child_list:
                    if depth >= max_depth:
                        truncated = True
                    else:
                        for ch in child_list:
                            if ch is not None:
                                queue.append((ch, depth + 1))

        tree.nodes = nodes
        tree.truncated = truncated
        tree.elapsed_ms = int((time.perf_counter() - t0) * 1000)
        if not nodes and not tree.error:
            tree.error = "AX 树为空（应用可能未暴露辅助功能）"
        return tree


def press(ref: Any) -> tuple[bool, str]:
    """Perform AXPress on an element. Returns (ok, error_text)."""
    if ref is None:
        return False, "无 AX 元素引用"
    try:
        err = int(AS.AXUIElementPerformAction(ref, "AXPress"))
    except Exception as e:
        return False, f"AXPress 异常: {e}"
    return (True, "") if err == 0 else (False, f"AXPress 返回错误码 {err}")


def get_position_size(ref: Any) -> Optional[Rect]:
    """Refresh an element's global frame (points) right before execution."""
    if ref is None:
        return None
    pos = _point(_copy(ref, "AXPosition"))
    size = _size(_copy(ref, "AXSize"))
    if pos is None or size is None or size[0] <= 0 or size[1] <= 0:
        return None
    return Rect(pos[0], pos[1], size[0], size[1])


def element_at_position(x: float, y: float) -> Any:
    try:
        sys_el = AS.AXUIElementCreateSystemWide()
        res = AS.AXUIElementCopyElementAtPosition(sys_el, float(x), float(y), None)
    except Exception:
        return None
    if isinstance(res, tuple) and len(res) == 2:
        err, el = res
        return el if err == 0 else None
    return None
