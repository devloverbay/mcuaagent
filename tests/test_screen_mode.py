"""Full-screen (screen) observation / candidate / execution mode tests."""
from types import SimpleNamespace

import pytest

from helpers import make_candidate, make_cfg, make_image, make_obs, make_window, node_ax

from mcuaagent.candidates.builder import CandidateBuilder
from mcuaagent.exec.executor import ActionExecutor
from mcuaagent.models import AXNode, AXTree, ActionResult, Candidate, Observation, Plan, PlanStep, Rect, WindowInfo, AXTree as _AXTree
from mcuaagent.obs.observer import Observer, is_own_gui_window
from mcuaagent.safety.guard import SafetyGuard

import mcuaagent.exec.executor as executor_mod


# --------------------------------------------------------------------------- builder
def test_builder_uses_screen_frame_and_keeps_owner():
    node = node_ax(1, "AXButton", "备忘录", (1500, 900, 100, 40), ["AXPress"])
    node.pid, node.window_id = 200, 22
    obs = make_obs(
        mode="screen", screen_bounds=Rect(0, 0, 2000, 1000), window=None,
        nodes=[node_ax(0, "AXApplication", bbox=None), node],
        bundle="com.apple.finder", app="Finder", pid=100,
    )
    cands = CandidateBuilder(make_cfg()).build(obs, "备忘录")
    assert len(cands) == 1
    c = cands[0]
    assert c.text == "备忘录" and c.pid == 200 and c.window_id == 22
    # (1500,900,100,40) on a 2000x1000 screen -> (750, 900, 50, 40); center (775, 920)
    assert c.bbox_norm == (750.0, 900.0, 50.0, 40.0)
    assert abs(c.point_norm[0] - 775.0) < 1e-6 and abs(c.point_norm[1] - 920.0) < 1e-6
    d = c.to_dict()
    assert d["pid"] == 200 and d["window_id"] == 22 and "pid" in d and Candidate.from_dict(d).pid == 200


def test_builder_screen_mode_clips_to_screen_and_works_without_window():
    # bbox extends beyond the screen's right edge -> clipped to the screen frame
    node = node_ax(1, "AXButton", "靠右按钮", (1900, 100, 300, 40), ["AXPress"])
    node.pid, node.window_id = 300, 7
    obs = make_obs(mode="screen", screen_bounds=Rect(0, 0, 2000, 1000), window=None, nodes=[node], pid=100, app="Finder", bundle="com.apple.finder")
    cands = CandidateBuilder(make_cfg()).build(obs, "")
    assert len(cands) == 1
    assert cands[0].bbox_norm == (950.0, 100.0, 50.0, 40.0)  # clipped at x=1000 norm
    assert obs.window is None and obs.frame_bounds() == Rect(0, 0, 2000, 1000)


def test_is_own_gui_window():
    assert is_own_gui_window(make_window(title="MCUAAgent v0.3.0 · VLX macOS GUI Agent", owner="python")) is True
    assert is_own_gui_window(make_window(title="备忘录", owner="Notes")) is False


# --------------------------------------------------------------------------- executor (screen mode)
@pytest.fixture
def screen_env(monkeypatch):
    rec = {"clicks": [], "keys": [], "press_calls": 0, "pos_calls": 0, "activated": []}
    state = {
        "screen": Rect(0, 0, 2000, 1000),
        "frontmost": {"pid": 200, "bundle_id": "com.notes", "name": "Notes"},
        "hit": WindowInfo(window_id=22, pid=200, owner_name="Notes", title="备忘录", layer=0, bounds=Rect(0, 0, 3000, 3000)),
        "press": (True, ""),
        "pos": Rect(300, 200, 100, 40),
    }
    import mcuaagent.mac.input as mac_input
    import mcuaagent.mac.ax_tree as ax_reader

    monkeypatch.setattr(executor_mod.windows, "screen_rect", lambda index=1: state["screen"])
    monkeypatch.setattr(executor_mod.windows, "frontmost_app", lambda: dict(state["frontmost"]))
    monkeypatch.setattr(executor_mod.windows, "hit_test_window_at", lambda x, y: state["hit"])
    monkeypatch.setattr(executor_mod.apps, "dock_pid", lambda: 894)
    monkeypatch.setattr(executor_mod.apps, "activate_pid", lambda pid, settle_s=0.15: (rec["activated"].append(pid), True)[1])
    monkeypatch.setattr(mac_input, "mouse_click", lambda x, y, button="left", clicks=1: rec["clicks"].append((round(x, 2), round(y, 2), button, clicks)))
    monkeypatch.setattr(mac_input, "press_key", lambda combo: rec["keys"].append(combo))

    def fake_press(ref):
        rec["press_calls"] += 1
        return state["press"]

    def fake_pos(ref):
        rec["pos_calls"] += 1
        return state["pos"]

    monkeypatch.setattr(ax_reader, "press", fake_press)
    monkeypatch.setattr(ax_reader, "get_position_size", fake_pos)
    cfg = make_cfg()
    ex = ActionExecutor(cfg, SafetyGuard(cfg))
    obs = make_obs(mode="screen", screen_bounds=Rect(0, 0, 2000, 1000), window=None, bundle="com.apple.notes", app="Notes", pid=200)
    plan = Plan(goal="g", steps=[PlanStep(1, "点击备忘录")])
    return SimpleNamespace(ex=ex, obs=obs, plan=plan, rec=rec, state=state)


def _ocr_cand(pid=200, bbox=Rect(1500, 900, 100, 40), **kw):
    defaults = dict(id_="ocr_1", text="备忘录", source="ocr", ax_ref=None, actions=(), bbox_pt=bbox, pid=pid, window_id=22)
    defaults.update(kw)
    c = make_candidate(**defaults)
    c.point_norm = (0, 0)
    return c


def test_screen_click_maps_screen_norm_to_global_points(screen_env):
    env = screen_env
    c = _ocr_cand()
    res = env.ex.click_candidate(c, env.obs, env.plan.steps[0], env.plan)
    assert res.result == "ok" and res.method == "cgEvent"
    # screen (0,0,2000,1000): center (1550, 920) -> norm (775, 920) -> back to (1550, 920)
    assert env.rec["clicks"] == [(1550.0, 920.0, "left", 1)]
    assert res.point_norm == [775.0, 920.0]
    assert env.rec["activated"] == []  # already frontmost
    assert env.rec["press_calls"] == 0


def test_screen_click_activates_background_app_but_not_dock(screen_env):
    env = screen_env
    # candidate belongs to Notes (pid 200) while Finder (pid 999) is frontmost -> activate Notes first
    env.state["frontmost"] = {"pid": 999, "bundle_id": "com.apple.finder", "name": "Finder"}
    env.state["hit"] = WindowInfo(window_id=22, pid=200, owner_name="Notes", title="备忘录", layer=0, bounds=Rect(0, 0, 3000, 3000))
    res = env.ex.click_candidate(_ocr_cand(pid=200), env.obs, env.plan.steps[0], env.plan)
    assert res.result == "ok" and env.rec["activated"] == [200]
    assert any(s.get("method") == "activate_app" for s in res.steps)

    # Dock candidate (pid 894): never activate the Dock process itself
    env.rec["activated"].clear()
    env.state["hit"] = WindowInfo(window_id=44, pid=894, owner_name="Dock", title="", layer=20, bounds=Rect(0, 0, 3000, 3000))
    dock = _ocr_cand(pid=894, id_="ax_9", text="备忘录图标", bbox=Rect(400, 950, 60, 40), window_id=44)
    res2 = env.ex.click_candidate(dock, env.obs, env.plan.steps[0], env.plan)
    assert res2.result == "ok" and env.rec["activated"] == []


def test_screen_click_occlusion_and_frame_change(screen_env):
    env = screen_env
    c = _ocr_cand()
    # another app's window is on top at the click point
    env.state["hit"] = WindowInfo(window_id=77, pid=999, owner_name="Safari", title="", layer=0, bounds=Rect(0, 0, 3000, 3000))
    res = env.ex.click_candidate(c, env.obs, env.plan.steps[0], env.plan)
    assert res.result == "failed" and "occluded_by:Safari" in res.error and env.rec["clicks"] == []

    env.state["hit"] = None
    res2 = env.ex.click_candidate(c, env.obs, env.plan.steps[0], env.plan)
    assert res2.result == "failed" and "no_window_at_point" in res2.error

    env.state["hit"] = WindowInfo(window_id=22, pid=200, owner_name="Notes", title="备忘录", layer=0, bounds=Rect(0, 0, 3000, 3000))
    env.state["screen"] = Rect(0, 0, 1000, 500)  # resolution changed after observation
    res3 = env.ex.click_candidate(c, env.obs, env.plan.steps[0], env.plan)
    assert res3.result == "failed" and "screen_frame_changed" in res3.error and env.rec["clicks"] == []


def test_screen_axpress_refreshes_geometry_after_activation(screen_env):
    env = screen_env
    env.state["frontmost"] = {"pid": 999, "bundle_id": "com.apple.finder", "name": "Finder"}
    env.state["hit"] = WindowInfo(window_id=22, pid=200, owner_name="Notes", title="备忘录", layer=0, bounds=Rect(0, 0, 3000, 3000))
    c = _ocr_cand(pid=200, id_="ax_1", ax_ref="ref-x", actions=("AXPress",), bbox=Rect(0, 0, 10, 10))
    res = env.ex.click_candidate(c, env.obs, env.plan.steps[0], env.plan)
    assert res.result == "ok" and res.method == "axpress"
    assert env.rec["activated"] == [200] and env.rec["press_calls"] == 1 and env.rec["clicks"] == []
    assert env.rec["pos_calls"] == 2  # before activation + refresh after activation
    # AX rect (300,200,100,40) center (350,220) on 2000x1000 screen -> norm (175, 220)
    assert res.point_norm == [175.0, 220.0]


# --------------------------------------------------------------------------- observer (screen mode)
class FakeAXReader:
    def __init__(self, trees):
        self.trees = trees
        self.max_nodes = 2000
        self.tree_timeout_ms = 800
        self.calls = []

    def read(self, pid, bundle_id="", app_name="", *, max_nodes=None, max_depth=None, include_menu_bar=None, tree_timeout_ms=None):
        self.calls.append({"pid": pid, "max_nodes": max_nodes, "tree_timeout_ms": tree_timeout_ms})
        nodes = self.trees.get(pid, [])
        return _AXTree(nodes=[AXNode(**{**n.__dict__}) for n in nodes], app_pid=pid, elapsed_ms=1)


def _ax(index, role, title, bbox, actions=(), **kw):
    return node_ax(index, role, title, bbox, list(actions), **kw)


def test_observer_screen_mode_merges_visible_windows_and_dock(monkeypatch):
    import mcuaagent.obs.observer as obs_mod

    scr = Rect(0, 0, 1000, 500)
    w_front = WindowInfo(window_id=1, pid=100, owner_name="Finder", title="首页", layer=0, bounds=Rect(0, 0, 600, 500))
    w_back = WindowInfo(window_id=2, pid=200, owner_name="Notes", title="备忘录", layer=0, bounds=Rect(300, 0, 700, 500))
    w_dock = WindowInfo(window_id=4, pid=894, owner_name="Dock", title="", layer=20, bounds=Rect(0, 470, 1000, 30))
    w_title = WindowInfo(window_id=3, pid=100, owner_name="Finder", title="", layer=0, bounds=Rect(0, 0, 600, 24))
    stack = [w_title, w_front, w_back, w_dock]  # front-to-back order as CGWindowList returns it
    apps_list = [
        {"pid": 100, "bundle_id": "com.apple.finder", "name": "Finder", "active": True, "hidden": False},
        {"pid": 200, "bundle_id": "com.apple.notes", "name": "Notes", "active": False, "hidden": False},
        {"pid": 894, "bundle_id": "com.apple.dock", "name": "Dock", "active": False, "hidden": False},
        {"pid": 300, "bundle_id": "com.hidden.app", "name": "Hidden", "active": False, "hidden": False},
    ]
    monkeypatch.setattr(obs_mod.windows, "screen_rect", lambda index=1: scr)
    monkeypatch.setattr(obs_mod.windows, "frontmost_app", lambda: {"pid": 100, "bundle_id": "com.apple.finder", "name": "Finder"})
    monkeypatch.setattr(obs_mod.windows, "list_windows", lambda on_screen_only=True: list(stack))
    monkeypatch.setattr(obs_mod.windows, "running_apps", lambda: list(apps_list))
    monkeypatch.setattr(obs_mod.windows, "pick_main_window", lambda pid, windows=None: w_front if pid == 100 else (w_back if pid == 200 else None))
    monkeypatch.setattr(obs_mod.capture, "capture_screen_pil", lambda timeout_s=5.0, display_index=1: make_image(size=(400, 200)))

    finder_nodes = [
        _ax(0, "AXApplication", "Finder", None),
        _ax(1, "AXButton", "搜索", (100, 100, 80, 30), ["AXPress"]),
        _ax(2, "AXButton", "被挡的Finder按钮", (650, 300, 80, 30), ["AXPress"]),  # covered by Notes window
    ]
    notes_nodes = [
        _ax(0, "AXApplication", "Notes", None),
        _ax(1, "AXButton", "被遮挡按钮", (350, 100, 80, 30), ["AXPress"]),  # covered by Finder
        _ax(2, "AXButton", "可见按钮", (700, 100, 80, 30), ["AXPress"]),
        _ax(3, "AXStaticText", "记事内容", (700, 200, 80, 20)),
    ]
    dock_nodes = [
        _ax(0, "AXApplication", "Dock", None),
        _ax(1, "AXList", "列表", (0, 470, 1000, 30)),
        _ax(2, "AXDockItem", "备忘录", (400, 475, 30, 20), ["AXPress"]),
        _ax(3, "AXDockItem", "隐藏图标", (600, 520, 30, 20), ["AXPress"]),  # outside the screen
    ]
    fake_ax = FakeAXReader({100: finder_nodes, 200: notes_nodes, 894: dock_nodes})
    cfg = make_cfg(obs__mode="screen", runtime__n_sparse=3)
    observer = Observer(cfg, ax_reader=fake_ax, ocr_reader=False)
    obs = observer.observe("test")

    assert obs.mode == "screen" and obs.screen_bounds == scr
    assert obs.window is w_front and obs.app_pid == 100 and obs.app_bundle == "com.apple.finder"
    assert [w.window_id for w in obs.windows] == [3, 1, 2, 4]
    # apps read in front-to-back order + Dock, Hidden (no window) is not read
    assert [c["pid"] for c in fake_ax.calls] == [100, 200, 894]
    roles = [(n.role, n.title) for n in obs.ax.nodes]
    titles = [n.title for n in obs.ax.nodes if n.title]
    assert "搜索" in titles and "可见按钮" in titles and "记事内容" in titles and "备忘录" in titles
    assert "被遮挡按钮" not in titles and "被挡的Finder按钮" not in titles and "隐藏图标" not in titles
    by_title = {n.title: n for n in obs.ax.nodes if n.title}
    assert by_title["搜索"].pid == 100 and by_title["搜索"].window_id == 1
    assert by_title["可见按钮"].pid == 200 and by_title["可见按钮"].window_id == 2
    assert by_title["备忘录"].pid == 894 and by_title["备忘录"].window_id == 4
    # Dock icons must not mask a sparse real app: non-Dock interactive = 搜索 + 可见按钮 = 2 < n_sparse=3
    assert obs.timing_ms["interactive_ax_dom"] == 2
    assert obs.timing_ms["ocr_triggered"] is True  # OCR disabled in this test -> no OCR nodes
    assert obs.ocr_used is False
    # observation indices are unique/sequential
    assert [n.index for n in obs.ax.nodes] == list(range(len(obs.ax.nodes)))

    # candidates in screen frame; Dock item is selectable and ranked first for "备忘录"
    cands = CandidateBuilder(cfg).build(obs, "备忘录")
    ctexts = [c.text for c in cands]
    assert "被遮挡按钮" not in ctexts and "被挡的Finder按钮" not in ctexts and "隐藏图标" not in ctexts
    dock_c = next(c for c in cands if c.text == "备忘录")
    assert dock_c.pid == 894 and dock_c.window_id == 4
    # Dock item center (415, 485) on 1000x500 screen -> norm (415, 970)
    assert abs(dock_c.point_norm[0] - 415.0) < 1e-6 and abs(dock_c.point_norm[1] - 970.0) < 1e-6
    assert cands[0].text == "备忘录"  # exact text match wins


def test_observer_screen_mode_skips_own_gui_window(monkeypatch):
    import mcuaagent.obs.observer as obs_mod

    scr = Rect(0, 0, 1000, 500)
    own = WindowInfo(window_id=9, pid=555, owner_name="python", title="MCUAAgent v0.3.0 · VLX macOS GUI Agent", layer=0, bounds=Rect(0, 0, 1000, 500))
    monkeypatch.setattr(obs_mod.windows, "screen_rect", lambda index=1: scr)
    monkeypatch.setattr(obs_mod.windows, "frontmost_app", lambda: {"pid": 555, "bundle_id": "", "name": "python"})
    monkeypatch.setattr(obs_mod.windows, "list_windows", lambda on_screen_only=True: [own])
    monkeypatch.setattr(obs_mod.windows, "running_apps", lambda: [{"pid": 555, "bundle_id": "", "name": "python", "active": True, "hidden": False}])
    monkeypatch.setattr(obs_mod.windows, "pick_main_window", lambda pid, windows=None: None)
    monkeypatch.setattr(obs_mod.capture, "capture_screen_pil", lambda timeout_s=5.0, display_index=1: make_image(size=(400, 200)))
    fake_ax = FakeAXReader({})
    cfg = make_cfg(obs__mode="screen")
    obs = Observer(cfg, ax_reader=fake_ax, ocr_reader=False).observe("test")
    assert fake_ax.calls == []  # own GUI window is not read
    assert obs.mode == "screen" and obs.window is None and obs.ax.nodes == []


# --------------------------------------------------------------------------- OCR cache regression
class FakeOCRReader:
    def __init__(self, items):
        self.items = list(items)
        self.calls = 0

    def recognize(self, image):
        self.calls += 1
        return list(self.items)


def test_ocr_cache_hit_returns_nodes_in_screen_mode(monkeypatch):
    """Regression: on an OCR cache hit the observer must unwrap (nodes, ms), not iterate the tuple."""
    import mcuaagent.obs.observer as obs_mod
    from mcuaagent.mac.ocr import OCRItem

    scr = Rect(0, 0, 1000, 500)
    w_front = WindowInfo(window_id=1, pid=100, owner_name="Finder", title="首页", layer=0, bounds=Rect(0, 0, 1000, 500))
    monkeypatch.setattr(obs_mod.windows, "screen_rect", lambda index=1: scr)
    monkeypatch.setattr(obs_mod.windows, "frontmost_app", lambda: {"pid": 100, "bundle_id": "com.apple.finder", "name": "Finder"})
    monkeypatch.setattr(obs_mod.windows, "list_windows", lambda on_screen_only=True: [w_front])
    monkeypatch.setattr(obs_mod.windows, "running_apps", lambda: [{"pid": 100, "bundle_id": "com.apple.finder", "name": "Finder", "active": True, "hidden": False}])
    monkeypatch.setattr(obs_mod.windows, "pick_main_window", lambda pid, windows=None: w_front)
    monkeypatch.setattr(obs_mod.capture, "capture_screen_pil", lambda timeout_s=5.0, display_index=1: make_image(size=(400, 200)))
    fake_ax = FakeAXReader({100: [_ax(0, "AXApplication", "Finder", None)]})
    fake_ocr = FakeOCRReader([OCRItem(text="保存", confidence=0.9, bbox_norm=(100, 100, 100, 50))])
    cfg = make_cfg(obs__mode="screen", ocr__enabled=True, runtime__n_sparse=5)
    observer = Observer(cfg, ax_reader=fake_ax, ocr_reader=fake_ocr)

    obs1 = observer.observe("before")
    assert obs1.ocr_used is True and fake_ocr.calls == 1
    assert len(obs1.ocr_nodes) == 1 and obs1.ocr_nodes[0].title == "保存"
    assert obs1.ocr_nodes[0].pid == 100 and obs1.ocr_nodes[0].window_id == 1

    obs2 = observer.observe("before")  # same screenshot/frame -> OCR cache hit
    assert fake_ocr.calls == 1 and obs2.ocr_used is True and obs2.ocr_elapsed_ms == 0
    assert len(obs2.ocr_nodes) == 1 and obs2.ocr_nodes[0].bbox_pt is not None and obs2.ocr_nodes[0].source == "ocr"
    # candidate builder must also work with cached OCR nodes
    cands = CandidateBuilder(cfg).build(obs2, "保存")
    ocr_c = next(c for c in cands if c.source == "ocr")
    assert ocr_c.text == "保存" and ocr_c.pid == 100


def test_ocr_cache_hit_returns_nodes_in_window_mode(monkeypatch):
    import mcuaagent.obs.observer as obs_mod
    from mcuaagent.mac.ocr import OCRItem

    w = WindowInfo(window_id=1, pid=100, owner_name="Finder", title="首页", layer=0, bounds=Rect(0, 0, 1000, 500))
    monkeypatch.setattr(obs_mod.windows, "frontmost_app", lambda: {"pid": 100, "bundle_id": "com.apple.finder", "name": "Finder"})
    monkeypatch.setattr(obs_mod.windows, "pick_main_window", lambda pid: w)
    monkeypatch.setattr(obs_mod.capture, "capture_pil", lambda wid, timeout_s=5.0: make_image(size=(400, 200)))
    fake_ax = FakeAXReader({100: [_ax(0, "AXApplication", "Finder", None)]})
    fake_ocr = FakeOCRReader([OCRItem(text="新建", confidence=0.9, bbox_norm=(100, 100, 100, 50))])
    cfg = make_cfg(obs__mode="window", ocr__enabled=True, runtime__n_sparse=5)
    observer = Observer(cfg, ax_reader=fake_ax, ocr_reader=fake_ocr)

    obs1 = observer.observe("before")
    assert obs1.mode == "window" and obs1.ocr_used is True and fake_ocr.calls == 1
    obs2 = observer.observe("before")  # cache hit
    assert fake_ocr.calls == 1 and len(obs2.ocr_nodes) == 1 and obs2.ocr_nodes[0].title == "新建"
    cands = CandidateBuilder(cfg).build(obs2, "新建")
    assert any(c.source == "ocr" and c.text == "新建" for c in cands)


# --------------------------------------------------------------------------- capture-protected windows
def test_parse_window_sharing_state():
    import mcuaagent.mac.windows as winmod

    d = {"kCGWindowNumber": 5, "kCGWindowOwnerPID": 54746, "kCGWindowOwnerName": "微信", "kCGWindowName": "微信",
         "kCGWindowLayer": 0, "kCGWindowBounds": {"X": 100, "Y": 50, "Width": 800, "Height": 500},
         "kCGWindowSharingState": 0, "kCGWindowAlpha": 1.0}
    assert winmod._parse_window(d).sharing_state == 0
    d2 = dict(d)
    d2.pop("kCGWindowSharingState")
    assert winmod._parse_window(d2).sharing_state == 1


def test_observer_detects_capture_protected_window_and_skips_its_ocr(monkeypatch):
    """WeChat-like window with kCGWindowSharingState=0: its pixels are not in the screenshot (the desktop
    behind is shown). OCR text over that area must NOT be attributed to the protected window."""
    import mcuaagent.obs.observer as obs_mod
    from mcuaagent.eventfmt import format_event
    from mcuaagent.mac.ocr import OCRItem
    from mcuaagent.obs.summary import summarize_obs

    scr = Rect(0, 0, 1000, 500)
    w_wechat = WindowInfo(window_id=10, pid=54746, owner_name="微信", title="微信", layer=0, bounds=Rect(100, 0, 800, 500), sharing_state=0)
    w_term = WindowInfo(window_id=11, pid=100, owner_name="Terminal", title="终端", layer=0, bounds=Rect(0, 0, 120, 500), sharing_state=1)
    stack = [w_wechat, w_term]  # front-to-back
    monkeypatch.setattr(obs_mod.windows, "screen_rect", lambda index=1: scr)
    monkeypatch.setattr(obs_mod.windows, "frontmost_app", lambda: {"pid": 54746, "bundle_id": "com.tencent.xinWeChat", "name": "微信"})
    monkeypatch.setattr(obs_mod.windows, "list_windows", lambda on_screen_only=True: list(stack))
    monkeypatch.setattr(obs_mod.windows, "running_apps", lambda: [
        {"pid": 54746, "bundle_id": "com.tencent.xinWeChat", "name": "微信", "active": True, "hidden": False},
        {"pid": 100, "bundle_id": "com.apple.Terminal", "name": "Terminal", "active": False, "hidden": False},
    ])
    monkeypatch.setattr(obs_mod.windows, "pick_main_window", lambda pid, windows=None: w_wechat if pid == 54746 else (w_term if pid == 100 else None))
    monkeypatch.setattr(obs_mod.capture, "capture_screen_pil", lambda timeout_s=5.0, display_index=1: make_image(size=(400, 200)))
    fake_ax = FakeAXReader({
        54746: [_ax(0, "AXApplication", "微信", None), _ax(1, "AXButton", "关闭按钮", (110, 10, 20, 20), ["AXPress"])],
        100: [_ax(0, "AXApplication", "Terminal", None), _ax(1, "AXButton", "打开", (20, 100, 40, 20), ["AXPress"])],
    })
    fake_ocr = FakeOCRReader([
        OCRItem(text="GITHUB TRENDING", confidence=0.9, bbox_norm=(300, 100, 100, 20)),  # lies over the protected window
        OCRItem(text="终端文本", confidence=0.9, bbox_norm=(5, 200, 50, 20)),            # lies over the Terminal window
    ])
    cfg = make_cfg(obs__mode="screen", ocr__enabled=True, runtime__n_sparse=5)
    obs = Observer(cfg, ax_reader=fake_ax, ocr_reader=fake_ocr).observe("before")

    assert obs.capture_protected == ["微信: 微信"]
    assert obs.timing_ms["protected_windows"] == ["微信: 微信"]
    assert obs.app_bundle == "com.tencent.xinWeChat" and obs.window is w_wechat
    # AX controls of the protected window are still real and kept
    assert any(n.title == "关闭按钮" and n.pid == 54746 for n in obs.ax.nodes)
    # OCR over the protected area is dropped (it is actually desktop pixels behind the window); Terminal OCR is kept
    ocr_titles = [n.title for n in obs.ocr_nodes]
    assert "GITHUB TRENDING" not in ocr_titles and "终端文本" in ocr_titles
    kept = next(n for n in obs.ocr_nodes if n.title == "终端文本")
    assert kept.pid == 100 and kept.window_id == 11

    summary = summarize_obs(obs)
    assert summary["capture_protected_windows"] == ["微信: 微信"]
    assert "屏幕捕获保护" in summary["capture_warning"] and "微信: 微信" in summary["capture_warning"]
    text = format_event("obs", {"obs": obs, "step": 1, "phase": "before"})
    assert "屏幕捕获保护" in text and "微信: 微信" in text

    cands = CandidateBuilder(cfg).build(obs, "GITHUB TRENDING")
    assert all("GITHUB" not in c.text for c in cands)
    assert any(c.text == "关闭按钮" for c in cands)


# --------------------------------------------------------------------------- Safari-like pid resolution + OCR cache
def test_app_info_for_pid_sources(monkeypatch, tmp_path):
    """NSRunningApplication lookup per pid, falling back to the executable's .app Info.plist (libproc)."""
    from types import SimpleNamespace
    import plistlib

    import mcuaagent.mac.windows as winmod

    fake_app = SimpleNamespace(
        bundleIdentifier=lambda: "com.apple.Safari", localizedName=lambda: "Safari浏览器",
        isActive=lambda: False, isHidden=lambda: False,
    )
    monkeypatch.setattr(winmod, "_running_app_for_pid", lambda pid: fake_app if pid == 62468 else None)
    info = winmod.app_info_for_pid(62468)
    assert info == {"pid": 62468, "bundle_id": "com.apple.Safari", "name": "Safari浏览器", "active": False, "hidden": False}

    # NSRunningApplication returns nothing -> read bundle id from the executable's .app Info.plist
    app = tmp_path / "Demo.app"
    (app / "Contents" / "MacOS").mkdir(parents=True)
    (app / "Contents" / "Info.plist").write_bytes(plistlib.dumps({"CFBundleIdentifier": "com.example.Demo", "CFBundleName": "Demo"}))
    exe = app / "Contents" / "MacOS" / "Demo"
    exe.write_text("")
    winmod._PATH_INFO_CACHE.clear()
    monkeypatch.setattr(winmod, "_proc_pidpath", lambda pid: str(exe) if pid == 424242 else "")
    info2 = winmod.app_info_for_pid(424242, fallback_name="Demo窗口")
    assert info2["bundle_id"] == "com.example.Demo" and info2["name"] == "Demo"
    info3 = winmod.app_info_for_pid(434343, fallback_name="无名")
    assert info3["bundle_id"] == "" and info3["name"] == "无名"
    assert winmod._bundle_from_executable_path("/nonexistent/Foo.app/Contents/MacOS/Foo") == ("", "")


def test_observer_resolves_bundle_for_pid_missing_from_running_apps(monkeypatch):
    """Safari-style: NSWorkspace lists it with pid -1, window owner pid is real -> bundle must still resolve so
    `expect app: com.apple.Safari` passes."""
    import mcuaagent.obs.observer as obs_mod
    from mcuaagent.verify.rules import RuleEngine

    scr = Rect(0, 0, 1470, 956)
    w_safari = WindowInfo(window_id=21534, pid=62468, owner_name="Safari浏览器", title="起始页", layer=0, bounds=Rect(0, 33, 1280, 838))
    monkeypatch.setattr(obs_mod.windows, "screen_rect", lambda index=1: scr)
    monkeypatch.setattr(obs_mod.windows, "frontmost_app", lambda: {"pid": 0, "bundle_id": "", "name": ""})
    monkeypatch.setattr(obs_mod.windows, "list_windows", lambda on_screen_only=True: [w_safari])
    monkeypatch.setattr(obs_mod.windows, "running_apps", lambda: [
        {"pid": 0, "bundle_id": "", "name": "", "active": False, "hidden": False},
        {"pid": -1, "bundle_id": "com.apple.Safari", "name": "Safari浏览器", "active": False, "hidden": False},
        {"pid": 894, "bundle_id": "com.apple.dock", "name": "程序坞", "active": False, "hidden": False},
    ])
    monkeypatch.setattr(obs_mod.windows, "app_info_for_pid", lambda pid, fallback_name="", fallback_bundle="": {
        "pid": pid, "bundle_id": "com.apple.Safari" if pid == 62468 else "", "name": fallback_name or "Safari浏览器",
        "active": False, "hidden": False,
    })
    monkeypatch.setattr(obs_mod.capture, "capture_screen_pil", lambda timeout_s=5.0, display_index=1: make_image(size=(400, 200)))
    cfg = make_cfg(obs__mode="screen", ocr__enabled=False)
    cfg.set("apps.aliases", {**cfg.get("apps.aliases", {}), "Safari": {"bundle": "com.apple.Safari", "name": "Safari"}})
    obs = Observer(cfg, ax_reader=FakeAXReader({}), ocr_reader=False).observe("before")

    assert obs.app_pid == 62468 and obs.app_bundle == "com.apple.Safari" and obs.app_name == "Safari浏览器"
    assert obs.window is w_safari
    res = RuleEngine(cfg).eval_checks([{"type": "app", "value": "com.apple.Safari"}], obs, rule="expect")
    assert res.status == "PASS" and not res.reason


def test_ocr_cache_does_not_collide_for_same_phash_different_screens(monkeypatch):
    """Regression: two different menus had the same 64-bit aHash, so the second observation got stale OCR text
    from the first menu (27B could not see 「退出 Safari浏览器」). Cache key must use a strong image digest."""
    import mcuaagent.obs.observer as obs_mod
    from mcuaagent.mac.ocr import OCRItem
    from mcuaagent.verify.rules import a_hash_hex
    from PIL import Image, ImageDraw

    def mk(rects):
        im = Image.new("RGB", (400, 200), (240, 240, 240))
        d = ImageDraw.Draw(im)
        for r in rects:
            d.rectangle(r, fill=(20, 20, 20))
        return im

    img_menu_a = mk([(10, 10, 120, 190)])
    img_menu_b = mk([(10, 10, 120, 190), (200, 150, 205, 155)])
    assert a_hash_hex(img_menu_a) == a_hash_hex(img_menu_b)      # same 64-bit aHash
    assert obs_mod.image_digest(img_menu_a) != obs_mod.image_digest(img_menu_b)

    scr = Rect(0, 0, 1000, 500)
    w_front = WindowInfo(window_id=1, pid=100, owner_name="Safari", title="起始页", layer=0, bounds=Rect(0, 0, 1000, 500))
    monkeypatch.setattr(obs_mod.windows, "screen_rect", lambda index=1: scr)
    monkeypatch.setattr(obs_mod.windows, "list_windows", lambda on_screen_only=True: [w_front])
    monkeypatch.setattr(obs_mod.windows, "running_apps", lambda: [{"pid": 100, "bundle_id": "com.apple.Safari", "name": "Safari", "active": True, "hidden": False}])
    monkeypatch.setattr(obs_mod.windows, "app_info_for_pid", lambda pid, fallback_name="", fallback_bundle="": {"pid": pid, "bundle_id": "com.apple.Safari", "name": "Safari", "active": True, "hidden": False})
    monkeypatch.setattr(obs_mod.capture, "capture_screen_pil", lambda timeout_s=5.0, display_index=1: make_image(size=(400, 200)))
    monkeypatch.setattr(obs_mod, "is_interactive_node", lambda n: False)

    class SequenceOCR:
        def __init__(self):
            self.calls = 0

        def recognize(self, image):
            self.calls += 1
            if self.calls == 1:
                return [OCRItem(text="撤销", confidence=0.9, bbox_norm=(200, 100, 100, 20))]
            return [OCRItem(text="退出 Safari浏览器", confidence=0.9, bbox_norm=(200, 400, 160, 20))]

    cfg = make_cfg(obs__mode="screen", ocr__enabled=True, runtime__n_sparse=99)  # force OCR
    ocr = SequenceOCR()
    # bypass is_own_gui / normal-app window filters: the synthetic window covers the full screen and is layer 0
    monkeypatch.setattr(obs_mod, "is_own_gui_window", lambda w: False)
    observer = Observer(cfg, ax_reader=FakeAXReader({}), ocr_reader=ocr)
    o1 = observer._observe_screen("before", img=img_menu_a)
    o2 = observer._observe_screen("before", img=img_menu_b)
    assert [n.title for n in o1.ocr_nodes] == ["撤销"]
    assert [n.title for n in o2.ocr_nodes] == ["退出 Safari浏览器"]
    assert ocr.calls == 2
    # exact same image -> cache hit, OCR not called again
    o3 = observer._observe_screen("before", img=img_menu_b)
    assert [n.title for n in o3.ocr_nodes] == ["退出 Safari浏览器"] and ocr.calls == 2
    assert o3.ocr_elapsed_ms == 0


def test_ocr_menu_bar_text_dropped_when_ax_menu_bar_items_exist(monkeypatch):
    """Merged OCR line 「Safari浏览器 文件 编辑显示历史记录」 has a center over 编辑; once AX exposes exact
    AXMenuBarItem entries, OCR nodes inside the menu bar strip are dropped so 27B only sees accurate items."""
    import mcuaagent.obs.observer as obs_mod
    from mcuaagent.mac.ocr import OCRItem

    scr = Rect(0, 0, 1470, 956)
    w = WindowInfo(window_id=7, pid=200, owner_name="Safari浏览器", title="起始页", layer=0, bounds=Rect(0, 33, 1280, 836))
    w_bar = WindowInfo(window_id=9, pid=649, owner_name="Window Server", title="Menubar", layer=24, bounds=Rect(0, 0, 1470, 33))
    monkeypatch.setattr(obs_mod.windows, "screen_rect", lambda index=1: scr)
    monkeypatch.setattr(obs_mod.windows, "frontmost_app", lambda: {"pid": 0, "bundle_id": "", "name": ""})
    monkeypatch.setattr(obs_mod.windows, "list_windows", lambda on_screen_only=True: [w_bar, w])
    monkeypatch.setattr(obs_mod.windows, "running_apps", lambda: [{"pid": 200, "bundle_id": "com.apple.Safari", "name": "Safari浏览器", "active": True, "hidden": False}])
    monkeypatch.setattr(obs_mod.windows, "app_info_for_pid", lambda pid, fallback_name="", fallback_bundle="": {"pid": pid, "bundle_id": "com.apple.Safari", "name": "Safari浏览器", "active": True, "hidden": False})
    monkeypatch.setattr(obs_mod.capture, "capture_screen_pil", lambda timeout_s=5.0, display_index=1: make_image(size=(400, 200)))
    monkeypatch.setattr(obs_mod, "is_interactive_node", lambda n: False)
    ax = FakeAXReader({
        200: [
            node_ax(0, "AXApplication", "Safari浏览器", None),
            node_ax(1, "AXMenuBarItem", "Safari浏览器", (43, 0, 99, 33), ["AXPress"]),
            node_ax(2, "AXMenuBarItem", "文件", (141, 0, 47, 33), ["AXPress"]),
            node_ax(3, "AXMenuItem", "退出 Safari浏览器", (50, 437, 100, 20), ["AXPress"]),
            node_ax(4, "AXWindow", "起始页", None),
        ],
    })
    ocr = FakeOCRReader([
        OCRItem(text="Safari浏览器 文件 编辑显示历史记录", confidence=0.3, bbox_norm=(36, 9, 196, 16)),  # in menu bar
        OCRItem(text="退出 Safari浏览器", confidence=0.5, bbox_norm=(36, 427, 70, 16)),               # menu item
        OCRItem(text="起始页", confidence=0.9, bbox_norm=(432, 197, 44, 25)),
    ])
    cfg = make_cfg(obs__mode="screen", ocr__enabled=True, runtime__n_sparse=99)
    obs = Observer(cfg, ax_reader=ax, ocr_reader=ocr).observe("before")
    assert obs.timing_ms["menu_bar_ax_items"] == 2
    assert [n.title for n in obs.ocr_nodes] == ["退出 Safari浏览器", "起始页"]
    cands = CandidateBuilder(cfg).build(obs, "点击 Safari 菜单，再点击退出 Safari")
    assert not any("文件 编辑" in c.text for c in cands)
    bar = [c for c in cands if c.text == "Safari浏览器" and c.role == "AXMenuBarItem"]
    assert len(bar) == 1 and bar[0].bbox_pt == Rect(43, 0, 99, 33) and "AXPress" in bar[0].actions
    assert any(c.text == "退出 Safari浏览器" and c.role == "AXMenuItem" for c in cands)
