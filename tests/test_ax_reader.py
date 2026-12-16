"""AXTreeReader unit tests using a fake AX world (no real Accessibility calls)."""
from types import SimpleNamespace

from mcuaagent.mac.ax_tree import AXTreeReader
import mcuaagent.mac.ax_tree as axmod

WORLD = {
    "root": {"AXRole": "AXApplication", "AXChildren": ["menubar", "win"]},
    "menubar": {"AXRole": "AXMenuBar", "AXChildren": ["menu"]},
    "menu": {"AXRole": "AXMenu", "AXChildren": ["item"]},
    "item": {"AXRole": "AXMenuItem", "AXTitle": "File", "AXChildren": []},
    "win": {"AXRole": "AXWindow", "AXTitle": "首页", "AXChildren": ["btn", "field"]},
    "btn": {"AXRole": "AXButton", "AXTitle": "搜索", "AXDescription": "", "AXRoleDescription": "按钮", "AXValue": None,
            "AXEnabled": True, "AXFocused": False, "AXChildren": []},
    "field": {"AXRole": "AXTextField", "AXTitle": "", "AXValue": "我到了", "AXEnabled": True, "AXChildren": []},
}


def _patch(monkeypatch, world=None):
    world = world or WORLD
    monkeypatch.setattr(axmod, "is_trusted", lambda prompt=False: True)
    monkeypatch.setattr(axmod, "AS", SimpleNamespace(AXUIElementCreateApplication=lambda pid: "root", kAXValueCGPointType=1, kAXValueCGSizeType=2))
    monkeypatch.setattr(axmod, "_copy", lambda el, attr: world.get(el, {}).get(attr))
    monkeypatch.setattr(axmod, "_actions", lambda el: ["AXPress"] if el == "btn" else [])
    monkeypatch.setattr(axmod, "_set_timeout", lambda *a, **k: None)
    monkeypatch.setattr(axmod, "_set_attr", lambda el, attr, value: -1)
    monkeypatch.setattr(axmod, "_point", lambda v: None)
    monkeypatch.setattr(axmod, "_size", lambda v: None)


def test_menu_bar_subtree_is_skipped_by_default(monkeypatch):
    _patch(monkeypatch)
    tree = AXTreeReader().read(123)
    assert [n.role for n in tree.nodes] == ["AXApplication", "AXWindow", "AXButton", "AXTextField"]
    assert tree.skipped_menu_bars == 1
    assert not tree.truncated and tree.error == ""
    btn = next(n for n in tree.nodes if n.role == "AXButton")
    assert btn.title == "搜索" and btn.actions == ["AXPress"] and btn.bbox_pt is None
    field = next(n for n in tree.nodes if n.role == "AXTextField")
    assert field.value == "我到了"


def test_menu_bar_can_be_included_on_demand(monkeypatch):
    _patch(monkeypatch)
    tree = AXTreeReader(include_menu_bar=True).read(123)
    roles = [n.role for n in tree.nodes]
    assert "AXMenuBar" in roles and "AXMenu" in roles and "AXMenuItem" in roles
    assert len(tree.nodes) == 7 and tree.skipped_menu_bars == 0
    # per-call override wins over the reader default
    tree2 = AXTreeReader(include_menu_bar=True).read(123, include_menu_bar=False)
    assert "AXMenuItem" not in [n.role for n in tree2.nodes] and tree2.skipped_menu_bars == 1


def test_node_cap_truncates_tree(monkeypatch):
    _patch(monkeypatch)
    tree = AXTreeReader(max_nodes=2).read(123)
    assert len(tree.nodes) == 2 and tree.truncated is True
    assert [n.role for n in tree.nodes] == ["AXApplication", "AXWindow"]


def test_depth_cap_truncates_and_keeps_shallow_nodes(monkeypatch):
    _patch(monkeypatch)
    tree = AXTreeReader(max_depth=1).read(123)
    # root(depth0) -> window(depth1); window's children at depth 2 are cut off
    assert [n.role for n in tree.nodes] == ["AXApplication", "AXWindow"]
    assert tree.truncated is True


def test_untrusted_or_invalid_pid_returns_error(monkeypatch):
    _patch(monkeypatch)
    monkeypatch.setattr(axmod, "is_trusted", lambda prompt=False: False)
    tree = AXTreeReader().read(123)
    assert tree.nodes == [] and "权限" in tree.error
    monkeypatch.setattr(axmod, "is_trusted", lambda prompt=False: True)
    tree2 = AXTreeReader().read(0)
    assert tree2.nodes == [] and "pid" in tree2.error


def test_menu_bar_exposes_top_level_items_and_only_open_submenu(monkeypatch):
    """Default read (include_menu_bar=False) should NOT drop the menu bar completely: top-level AXMenuBarItem
    entries with exact frames are needed so clicking 「Safari浏览器」/「文件」 hits the right menu, and the items
    of an actually open AXMenu become pressable candidates (e.g. 「退出 Safari浏览器」)."""
    world = {
        "root": {"AXRole": "AXApplication", "AXChildren": ["menubar", "win"]},
        "menubar": {"AXRole": "AXMenuBar", "AXChildren": ["app_item", "file_item"]},
        "app_item": {"AXRole": "AXMenuBarItem", "AXTitle": "Safari浏览器", "AXPosition": (43.0, 0.0), "AXSize": (99.0, 33.0), "AXChildren": ["app_menu_closed"]},
        "app_menu_closed": {"AXRole": "AXMenu", "AXPosition": (0.0, 956.0), "AXSize": (0.0, 0.0), "AXChildren": ["quit_item"]},
        "quit_item": {"AXRole": "AXMenuItem", "AXTitle": "退出 Safari浏览器", "AXPosition": (38.0, 437.0), "AXSize": (239.0, 22.0), "AXEnabled": True, "AXChildren": []},
        "file_item": {"AXRole": "AXMenuBarItem", "AXTitle": "文件", "AXPosition": (141.0, 0.0), "AXSize": (47.0, 33.0), "AXChildren": ["file_menu_open"]},
        "file_menu_open": {"AXRole": "AXMenu", "AXPosition": (182.0, 34.0), "AXSize": (221.0, 508.0), "AXChildren": ["new_win", "sep", "disabled_item"]},
        "new_win": {"AXRole": "AXMenuItem", "AXTitle": "新建窗口", "AXPosition": (194.0, 45.0), "AXSize": (180.0, 22.0), "AXEnabled": True, "AXChildren": []},
        "sep": {"AXRole": "AXMenuItem", "AXTitle": "", "AXPosition": (194.0, 70.0), "AXSize": (180.0, 1.0), "AXEnabled": False, "AXChildren": []},
        "disabled_item": {"AXRole": "AXMenuItem", "AXTitle": "关闭窗口", "AXPosition": (194.0, 75.0), "AXSize": (180.0, 22.0), "AXEnabled": False, "AXChildren": []},
        "win": {"AXRole": "AXWindow", "AXTitle": "起始页", "AXChildren": []},
    }
    _patch(monkeypatch, world)
    monkeypatch.setattr(axmod, "_point", lambda v: v)
    monkeypatch.setattr(axmod, "_size", lambda v: v)
    monkeypatch.setattr(axmod, "_actions", lambda el: ["AXPress"] if el in ("app_item", "file_item", "new_win") else [])

    tree = AXTreeReader().read(123)
    assert tree.skipped_menu_bars == 1
    bars = [n for n in tree.nodes if n.role == "AXMenuBarItem"]
    assert [(n.title, n.bbox_pt.to_dict()) for n in bars] == [
        ("Safari浏览器", {"x": 43.0, "y": 0.0, "w": 99.0, "h": 33.0}),
        ("文件", {"x": 141.0, "y": 0.0, "w": 47.0, "h": 33.0}),
    ]
    assert bars[0].actions == ["AXPress"] and bars[0].ref == "app_item"
    items = [n for n in tree.nodes if n.role == "AXMenuItem"]
    # closed app menu item is NOT exposed; open File menu items are (separator dropped, disabled flag kept)
    assert [n.title for n in items] == ["新建窗口", "关闭窗口"]
    assert items[0].bbox_pt.to_dict() == {"x": 194.0, "y": 45.0, "w": 180.0, "h": 22.0}
    assert items[0].enabled is True and items[1].enabled is False
    # full traversal remains available on demand: closed menu items appear too
    full = AXTreeReader(include_menu_bar=True).read(123)
    assert any(n.title == "退出 Safari浏览器" for n in full.nodes) and full.skipped_menu_bars == 0
