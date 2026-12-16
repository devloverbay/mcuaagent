"""Live macOS smoke tests. Skipped by default; enable with MCUAAGENT_LIVE=1 (needs Accessibility + Screen Recording)."""
import os
import sys

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("MCUAAGENT_LIVE") != "1" or sys.platform != "darwin",
    reason="set MCUAAGENT_LIVE=1 on macOS to run live observation tests",
)


def test_live_observe_frontmost_window_and_candidates():
    from mcuaagent.candidates.builder import CandidateBuilder
    from mcuaagent.candidates.marks import render_marks
    from mcuaagent.config import load_config
    from mcuaagent.obs.observer import Observer

    cfg = load_config()
    obs = Observer(cfg).observe("live_test")
    assert obs.screenshot is not None
    if obs.mode == "screen":
        assert obs.screen_bounds is not None and obs.screen_bounds.w > 100 and obs.screen_bounds.h > 100
    else:
        assert obs.window is not None
    assert obs.screenshot.size[0] > 100 and obs.screenshot.size[1] > 100
    assert len(obs.screenshot_phash) == 16
    cands = CandidateBuilder(cfg).build(obs, "点击搜索")
    assert len(cands) <= int(cfg.get("runtime.hard_candidate_cap", 30))
    for c in cands:
        assert 0 <= c.point_norm[0] <= 1000 and 0 <= c.point_norm[1] <= 1000
    marked = render_marks(obs.screenshot, cands)
    assert marked.size == obs.screenshot.size


def test_live_permissions_and_window_listing():
    from mcuaagent.mac import windows
    from mcuaagent.permissions.manager import PermissionManager

    pm = PermissionManager()
    statuses = {s.key: s for s in pm.check_all(include_capture_test=True)}
    assert statuses["accessibility"].granted, statuses["accessibility"].detail
    assert statuses["screen_recording"].granted, statuses["screen_recording"].detail
    wins = windows.list_windows(on_screen_only=True)
    assert len(wins) >= 1
    fa = windows.frontmost_app()
    assert fa["pid"] >= 0
