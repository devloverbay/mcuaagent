"""Multi-display support: control one display while the MCUAAgent GUI stays on another."""
from types import SimpleNamespace

import pytest

from helpers import make_candidate, make_cfg, make_image, make_obs, node_ax

import mcuaagent.exec.executor as executor_mod
import mcuaagent.mac.windows as winmod
import mcuaagent.obs.observer as obs_mod
from mcuaagent.candidates.builder import CandidateBuilder
from mcuaagent.exec.executor import ActionExecutor
from mcuaagent.models import AXNode, AXTree, Plan, PlanStep, Rect, WindowInfo
from mcuaagent.obs.observer import Observer
from mcuaagent.safety.guard import SafetyGuard
from mcuaagent.mac import capture as capture_mod


# --------------------------------------------------------------------------- display helpers
def test_choose_gui_display():
    d1 = {"index": 1, "id": 1, "main": True}
    d2 = {"index": 2, "id": 2, "main": False}
    two = [d1, d2]
    # "other"/"auto": GUI goes to the display that is NOT controlled
    assert winmod.choose_gui_display(two, 1, "other")["index"] == 2
    assert winmod.choose_gui_display(two, 1, "auto")["index"] == 2
    assert winmod.choose_gui_display(two, 2, "other")["index"] == 1
    # single display: falls back to the same display (GUI will auto-hide while running)
    assert winmod.choose_gui_display([d1], 1, "other")["index"] == 1
    # explicit display index
    assert winmod.choose_gui_display(two, 1, "1")["index"] == 1
    assert winmod.choose_gui_display(two, 1, "2")["index"] == 2
    assert winmod.choose_gui_display(two, 1, 2)["index"] == 2
    # invalid preference -> first display
    assert winmod.choose_gui_display(two, 1, "nope")["index"] == 1
    assert winmod.choose_gui_display(two, 1, "9")["index"] == 1
    assert winmod.choose_gui_display([], 1, "other") is None


def test_active_displays_screen_rect_and_display_id(monkeypatch):
    def mk(x, y, w, h):
        return SimpleNamespace(origin=SimpleNamespace(x=x, y=y), size=SimpleNamespace(width=w, height=h))

    bounds = {1: mk(0, 0, 1470, 956), 2: mk(1470, 0, 1920, 1080)}
    pixels = {1: (2940, 1912), 2: (1920, 1080)}
    fake_q = SimpleNamespace(
        CGMainDisplayID=lambda: 1,
        CGGetActiveDisplayList=lambda maxd, ids, count: (0, [1, 2], 2),
        CGDisplayBounds=lambda did: bounds[did],
        CGDisplayPixelsWide=lambda did: pixels[did][0],
        CGDisplayPixelsHigh=lambda did: pixels[did][1],
    )
    monkeypatch.setattr(winmod, "Quartz", fake_q)
    disps = winmod.active_displays()
    assert [(d["index"], d["id"], d["main"]) for d in disps] == [(1, 1, True), (2, 2, False)]
    assert disps[1]["bounds"] == Rect(1470, 0, 1920, 1080) and disps[1]["pixel_width"] == 1920
    assert winmod.screen_rect(1) == Rect(0, 0, 1470, 956)
    assert winmod.screen_rect(2) == Rect(1470, 0, 1920, 1080)
    assert winmod.screen_rect(9) == Rect(0, 0, 1470, 956)  # missing display -> main display fallback
    assert winmod.display_id(2) == 2 and winmod.display_id(9) == 1


def test_capture_screen_uses_display_flag(monkeypatch, tmp_path):
    calls = {}

    def fake_run(cmd, capture_output=True, timeout=None, text=True):
        calls["cmd"] = cmd
        with open(cmd[-1], "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n" + b"0" * 32)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(capture_mod.subprocess, "run", fake_run)
    out = str(tmp_path / "d2.png")
    capture_mod.capture_screen_to_file(out, display_index=2)
    cmd = calls["cmd"]
    assert "-D" in cmd and cmd[cmd.index("-D") + 1] == "2"
    assert "-l" not in cmd and cmd[-1] == out


# --------------------------------------------------------------------------- observer on display 2
class FakeAX:
    def __init__(self, trees):
        self.trees = trees
        self.calls = []
        self.max_nodes = 2000
        self.tree_timeout_ms = 800

    def read(self, pid, bundle_id="", app_name="", **kw):
        self.calls.append(pid)
        nodes = self.trees.get(pid, [])
        return AXTree(nodes=[AXNode(**{**n.__dict__}) for n in nodes], app_pid=pid, elapsed_ms=1)


def test_observer_controls_display_2_while_gui_is_active_on_display_1(monkeypatch):
    scr1 = Rect(0, 0, 1470, 956)
    scr2 = Rect(1470, 0, 1920, 1080)
    # display 1: MCUAAgent GUI window (active, global frontmost = python) + another app
    gui_win = WindowInfo(window_id=50, pid=9999, owner_name="python", title="MCUAAgent v0.3.0 · VLX macOS GUI Agent", layer=0, bounds=Rect(0, 0, 1470, 956))
    term_win = WindowInfo(window_id=51, pid=100, owner_name="Terminal", title="1号屏终端", layer=0, bounds=Rect(0, 0, 1470, 956))
    # display 2 (controlled): a browser window
    browser_win = WindowInfo(window_id=60, pid=200, owner_name="Safari", title="Safari 浏览", layer=0, bounds=Rect(1470, 0, 1920, 1080))
    stack = [gui_win, term_win, browser_win]
    apps = [
        {"pid": 9999, "bundle_id": "", "name": "python", "active": True, "hidden": False},
        {"pid": 100, "bundle_id": "com.apple.Terminal", "name": "Terminal", "active": False, "hidden": False},
        {"pid": 200, "bundle_id": "com.apple.Safari", "name": "Safari", "active": False, "hidden": False},
    ]
    cap_calls = []

    def fake_capture(timeout_s=8.0, display_index=1):
        cap_calls.append(display_index)
        return make_image(size=(3840, 2160)) if display_index == 2 else make_image(size=(400, 200))

    monkeypatch.setattr(obs_mod.windows, "screen_rect", lambda index=1: scr2 if int(index) == 2 else scr1)
    monkeypatch.setattr(obs_mod.windows, "frontmost_app", lambda: {"pid": 9999, "bundle_id": "", "name": "python"})
    monkeypatch.setattr(obs_mod.windows, "list_windows", lambda on_screen_only=True: list(stack))
    monkeypatch.setattr(obs_mod.windows, "running_apps", lambda: list(apps))
    monkeypatch.setattr(obs_mod.windows, "pick_main_window", lambda pid, windows=None: gui_win)
    monkeypatch.setattr(obs_mod.capture, "capture_screen_pil", fake_capture)
    btn = node_ax(1, "AXButton", "登录", (2000, 300, 120, 40), ["AXPress"])
    fake_ax = FakeAX({200: [node_ax(0, "AXApplication", "Safari", None), btn], 100: [node_ax(0, "AXApplication", "Terminal", None)]})
    cfg = make_cfg(obs__mode="screen", obs__display=2, ocr__enabled=False)
    obs = Observer(cfg, ax_reader=fake_ax, ocr_reader=False).observe("before")

    # captured display 2 only
    assert cap_calls == [2] and obs.screen_bounds == scr2
    assert obs.timing_ms["display_index"] == 2
    assert obs.screenshot.size == (3840, 2160)
    # only display-2 windows are in the stack / read: Safari (200), NOT Terminal (display 1) / own GUI
    assert [w.window_id for w in obs.windows] == [60]
    assert fake_ax.calls == [200]
    # display-scoped "frontmost app" = Safari (top window on display 2), not the globally active python GUI
    assert obs.app_pid == 200 and obs.app_bundle == "com.apple.Safari" and obs.app_name == "Safari"
    assert obs.window is browser_win and obs.window.title == "Safari 浏览"
    # candidate normalized against display 2's own bounds (origin 1470,0 1920x1080)
    cands = CandidateBuilder(cfg).build(obs, "登录")
    c = next(x for x in cands if x.text == "登录")
    # bbox (2000,300,120,40) on display 2 (origin 1470,0; 1920x1080):
    # x=(2000-1470)*1000/1920=276.04, y=300*1000/1080=277.78, w=62.5, h=37.04; center (2060,320) -> (307.29, 296.30)
    assert c.pid == 200
    assert c.bbox_norm == pytest.approx((276.0417, 277.7778, 62.5, 37.037), abs=1e-3)
    assert c.point_norm == pytest.approx((307.2917, 296.2963), abs=1e-3)


# --------------------------------------------------------------------------- executor on display 2
def test_executor_maps_coordinates_against_controlled_display(monkeypatch):
    rec = {"clicks": [], "screen_rect_calls": []}
    import mcuaagent.mac.input as mac_input

    scr2 = Rect(1470, 0, 1920, 1080)

    def fake_screen_rect(index=1):
        rec["screen_rect_calls"].append(index)
        return scr2

    monkeypatch.setattr(executor_mod.windows, "screen_rect", fake_screen_rect)
    monkeypatch.setattr(executor_mod.windows, "frontmost_app", lambda: {"pid": 200})
    monkeypatch.setattr(executor_mod.windows, "hit_test_window_at", lambda x, y: WindowInfo(window_id=60, pid=200, owner_name="Safari", title="", layer=0, bounds=Rect(1470, 0, 1920, 1080)))
    monkeypatch.setattr(executor_mod.apps, "dock_pid", lambda: 894)
    monkeypatch.setattr(executor_mod.apps, "activate_pid", lambda pid, settle_s=0.15: True)
    monkeypatch.setattr(mac_input, "mouse_click", lambda x, y, button="left", clicks=1: rec["clicks"].append((round(x, 2), round(y, 2), button, clicks)))
    cfg = make_cfg(obs__display=2)
    ex = ActionExecutor(cfg, SafetyGuard(cfg))
    obs = make_obs(mode="screen", screen_bounds=scr2, window=None, pid=200, app="Safari", bundle="com.apple.Safari")
    c = make_candidate("ocr_1", "登录", source="ocr", ax_ref=None, actions=(), bbox_pt=Rect(2500, 540, 120, 60), pid=200, window_id=60)
    plan = Plan(goal="g", steps=[PlanStep(1, "点击登录")])
    res = ex.click_candidate(c, obs, plan.steps[0], plan)
    assert res.result == "ok" and res.method == "cgEvent"
    # rect center (2560, 570) on display 2 (origin 1470,0, 1920x1080) -> norm (567.7, 527.8) -> same global point
    assert rec["screen_rect_calls"] == [2]
    assert rec["clicks"] == [(2560.0, 570.0, "left", 1)]
    assert res.point_norm == [567.7, 527.8]
