"""Coarse-to-fine grid visual grounding (L1 整屏粗网格 → L2 放大子网格 → L3 xy / points) + router wiring."""
import json
import random

import pytest
from PIL import Image

from helpers import make_candidate, make_cfg, make_image, make_obs, make_window

from mcuaagent.candidates.marks import render_marks
from mcuaagent.decision.client_2b import DecisionClient, parse_decision
from mcuaagent.decision.grid import (
    NONE_CRITERION, GridGrounder, GridReply, GridResult, GridStage, build_grid_payload, cell_bbox_norm,
    cell_center_norm, crop_point_to_orig_px, expand_rect_fractions, fit_long_side, grid_ids, make_grid_candidate,
    parse_grid_reply, parse_grid_spec, prob_map, render_choice_grid, render_point_grid, render_xy_grid,
    target_window_at,
)
from mcuaagent.decision.mock import MockDecisionClient
from mcuaagent.decision.planner_llm import PickResult
from mcuaagent.decision.router import DecisionRouter
from mcuaagent.eventfmt import format_event
from mcuaagent.models import ActionResult, Candidate, Decision, Plan, PlanStep, Rect, RouteResult, RuleResult, VerificationResult, WindowInfo
from mcuaagent.safety.guard import SafetyGuard


# --------------------------------------------------------------------------- helpers
def grid_cfg(**over):
    base = dict(
        grid__enabled=True, grid__trigger_min_candidates=8, grid__min_visible=0.5, grid__beam__below_conf=0.45,
        grid__beam__width=2, grid__beam__min_rel_prob=0.45, grid__l1__grid=4, grid__l1__max_side=1600,
        grid__l2__enabled=True, grid__l2__grid=4, grid__l2__pad_ratio=0.25, grid__l2__max_side=1400,
        grid__l3__enabled=False, grid__l3__mode="xy", grid__l3__grid=4, grid__l3__pad_ratio=0.15, grid__l3__max_side=1400,
    )
    base.update(over)
    return make_cfg(**base)


def decide_answer(q, chosen: str, *, probs: dict | None = None, confidence: float | None = None):
    """Build one Decide-style choice answer for a payload question (valid probabilities over all criteria keys)."""
    keys = list(q["criteria"].keys())
    grid_keys = [k for k in keys if k != "none"]
    chosen = chosen if chosen in keys else "none"
    if probs is None:
        rest = 0.02
        p_ch = 0.70 if chosen != "none" else 0.02
        p_none = 0.01 if chosen != "none" else 0.70
        others = max(1, len(grid_keys) - (1 if chosen in grid_keys else 0))
        each = max(0.0, (1.0 - p_ch - p_none) / others)
        probs = {k: (p_ch if k == chosen else each) for k in grid_keys}
        probs["none"] = p_none
    total = sum(probs.values()) or 1.0
    probs = {k: v / total for k, v in probs.items()}
    return {"type": "choice", "choice": chosen, "confidence": (probs.get(chosen, 0.0) if confidence is None else confidence),
            "probabilities": probs}


def noul_answer(v: float):
    return {"type": "noul", "noul": float(v)}


def make_grid_response(payload, choices: dict, *, visible=0.95, done=0.0, probs_by_q=None, conf_by_q=None):
    """choices: qid -> chosen candidate id (missing qid -> its first non-none key)."""
    probs_by_q = probs_by_q or {}
    conf_by_q = conf_by_q or {}
    answers = {}
    for qid, q in payload["questions"].items():
        if q["type"] == "choice":
            keys = [k for k in q["criteria"].keys() if k != "none"]
            chosen = choices.get(qid, keys[0] if keys else "none")
            answers[qid] = decide_answer(q, chosen, probs=probs_by_q.get(qid), confidence=conf_by_q.get(qid))
        elif q["type"] == "noul":
            answers[qid] = noul_answer(done if qid == "done" else visible)
    return {"model": "fake-grid", "answers": answers}


class ScriptedGridClient:
    """Fake DecisionClient with grid_request; script items are response dicts or callables(payload) -> (data, lat, err)."""

    def __init__(self, script=None, decisions=None):
        self.script = list(script or [])
        self.payloads = []
        self.calls = []
        self.decide_calls = []
        self._decisions = list(decisions or [])

    def grid_request(self, payload):
        self.payloads.append(payload)
        if not self.script:
            return None, 5, "no scripted grid response"
        item = self.script.pop(0)
        if callable(item):
            res = item(payload)
            if isinstance(res, tuple):
                return res
            return res, 9, ""
        if isinstance(item, Exception):
            return None, 4, f"boom: {item}"
        if isinstance(item, tuple) and len(item) == 3:
            return item
        return item, 9, ""

    def decide(self, image_data_url, candidates, instruction, state, done_instruction, rng=None):
        self.decide_calls.append({"ids": [c.id for c in candidates], "instruction": instruction})
        if self._decisions:
            return self._decisions.pop(0)
        return Decision(choice="ax_1", confidence=0.95, p_none=0.01, done=0.0)

    def noul(self, *a, **k):
        return 0.9, 1, ""


class FakePlanner:
    def __init__(self, *, available=True, pick=None, replan=None):
        self.available = available
        self.last_error = ""
        self._pick = pick if pick is not None else PickResult(action="pick", choice="ax_1", reason="fallback pick")
        self._replan = replan
        self.pick_calls = []

    def pick(self, task, plan, step, obs_summary, candidates, history, reason=""):
        self.pick_calls.append({"reason": reason, "cand_ids": [c.id for c in candidates]})
        return self._pick(candidates) if callable(self._pick) else self._pick

    def replan(self, plan, task, obs_summary, history, failure_reason=""):
        return self._replan


def grid_obs(img=None, *, mode="screen", bounds=Rect(100, 50, 1000, 500), windows=None):
    img = img or make_image(size=(1600, 800))
    obs = make_obs(mode=mode, screenshot=img, phash="ph", phase="before")
    if mode == "screen":
        obs.screen_bounds = bounds
        obs.windows = list(windows or [])
    else:
        obs.window = make_window(window_id=5, pid=100, bounds=(bounds.x, bounds.y, bounds.w, bounds.h))
    return obs


# --------------------------------------------------------------------------- specs / rendering / payload
def test_parse_grid_spec_and_ids_and_cells():
    assert parse_grid_spec(8) == (8, 8)
    assert parse_grid_spec("6x10") == (6, 10)
    assert parse_grid_spec("8×6") == (8, 6)
    assert parse_grid_spec([8, 6]) == (8, 6)
    assert parse_grid_spec({"rows": 7, "cols": 9}) == (7, 9)
    assert parse_grid_spec("garbage", default=8) == (8, 8)
    assert parse_grid_spec(1) == (2, 2) and parse_grid_spec(99) == (12, 12)  # 99 -> 16x16 > 144 -> 12x12
    assert parse_grid_spec(99, max_cells=256) == (16, 16)
    assert parse_grid_spec([16, 16], max_cells=144) == (12, 12)  # 256 > 144 -> clamped to 12x12=144
    ids = grid_ids(8, 8, "g1")
    assert len(ids) == 64 and ids[0] == "g1_00" and ids[-1] == "g1_63" and ids[2 * 8 + 3] == "g1_19"
    ids12 = grid_ids(12, 12, "g3")
    assert len(ids12) == 144 and ids12[0] == "g3_000" and ids12[-1] == "g3_143"
    assert cell_bbox_norm(4, 4, 5) == (250.0, 250.0, 250.0, 250.0)  # r=1,c=1
    assert cell_center_norm(4, 4, 5) == (375.0, 375.0)
    assert cell_center_norm(8, 8, 2 * 8 + 2) == (312.5, 312.5)


def test_render_grid_images_and_resize():
    img = make_image(size=(800, 500))
    g = render_choice_grid(img, 8, 8, "g1", level="L1")
    assert g.size == img.size and g.mode == "RGB"
    assert list(g.getdata()) != list(img.getdata())          # grid + chips drawn
    assert list(img.getdata()) == list(make_image(size=(800, 500)).getdata())  # original untouched
    p = render_point_grid(img, 4, 4, "g3")
    assert p.size == img.size and list(p.getdata()) != list(img.getdata())
    xy = render_xy_grid(img, 4, 4)
    assert xy.size == img.size and list(xy.getdata()) != list(img.getdata())

    big = make_image(size=(2940, 1912))
    small = fit_long_side(big, 1600, allow_upscale=False)
    assert max(small.size) == 1600 and small.size == (1600, 1041)
    assert fit_long_side(img, 1600, allow_upscale=False) is img     # smaller image not upscaled for L1
    up = fit_long_side(make_image(size=(300, 188)), 1400, allow_upscale=True)
    assert up.size == (1400, 877)
    assert fit_long_side(img, 0, allow_upscale=True) is img


def test_expand_rect_and_crop_point_mapping():
    x0, y0, x1, y1 = expand_rect_fractions(0.25, 0.25, 0.25, 0.25, 0.25, 1600, 800)
    assert (x0, y0, x1, y1) == (300.0, 150.0, 900.0, 450.0)
    # clamped at the edges
    assert expand_rect_fractions(0.0, 0.0, 0.25, 0.25, 0.5, 1600, 800) == (0.0, 0.0, 600.0, 300.0)
    assert crop_point_to_orig_px((300.0, 150.0, 900.0, 450.0), 500.0, 1000.0) == (600.0, 450.0)


def test_build_grid_payload_decide_and_legacy():
    specs = {"grid": {"instructions": "pick a cell", "criteria": {"g1_00": "g1_00：第 1 行第 1 列网格", "g1_01": "g1_01：第 1 行第 2 列网格"},
                      "regions": {"g1_00": {"bbox": [0, 0, 500, 500]}}}}
    nouls = {"target_visible": {"instructions": "visible?", "true": "yes", "false": "no"}}
    p = build_grid_payload("decide", "VLX-Decide-1.0-27B", "data:image/png;base64,AAA", "state text", specs, nouls)
    assert p["model"] == "VLX-Decide-1.0-27B" and p["state"][0] == "state text" and p["state"][1]["type"] == "image_url"
    q = p["questions"]["grid"]
    # Decide API rejects a `render` field (HTTP 422); criteria entries carry norm1000 region.bbox for cells
    assert "render" not in q and q["type"] == "choice"
    assert q["criteria"]["g1_00"] == {"text": "g1_00：第 1 行第 1 列网格", "region": {"image": 0, "bbox": [0, 0, 500, 500]}}
    assert q["criteria"]["g1_01"] == {"text": "g1_01：第 1 行第 2 列网格"} and q["criteria"]["none"] == {"text": NONE_CRITERION}
    assert p["questions"]["target_visible"]["type"] == "noul" and p["questions"]["target_visible"]["criteria"]["true"] == "yes"
    lp = build_grid_payload("legacy", "m", "url", "state text", specs, nouls)
    assert lp["images"] == ["url"] and lp["coords"] == "norm1000" and lp["state"] == {"text": "state text"}
    lq = lp["questions"]["grid"]
    assert lq["render"] == "marks" and lq["criteria"]["g1_00"] == {"text": "g1_00：第 1 行第 1 列网格", "region": {"image": 0, "bbox": [0, 0, 500, 500]}}
    assert lq["criteria"]["none"] == {"text": NONE_CRITERION}
    # point region passes through unchanged for both APIs
    pspecs = {"grid": {"instructions": "pick a point", "criteria": {"g3_000": "g3_000：第 1 行第 1 列编号点"},
                       "regions": {"g3_000": {"point": [41.7, 41.7]}}}}
    pp = build_grid_payload("decide", "m", "url", "st", pspecs, {})
    assert pp["questions"]["grid"]["criteria"]["g3_000"] == {"text": "g3_000：第 1 行第 1 列编号点", "region": {"image": 0, "point": [41.7, 41.7]}}
    assert "render" not in pp["questions"]["grid"]


def test_parse_grid_reply_answers_flat_and_missing():
    data = {"model": "m", "answers": {
        "grid": {"type": "choice", "choice": "g1_05", "confidence": 0.42, "probabilities": {"g1_05": 0.6, "g1_06": 0.2, "none": 0.05, "g1_00": 0.15}},
        "grid_x": {"type": "choice", "choice": "x6", "confidence": 0.12, "probabilities": {"x6": 0.55, "x7": 0.43, "none": 0.02}},
        "grid_y": {"type": "choice", "choice": "y3", "confidence": 0.15, "probabilities": {"y3": 0.70, "y2": 0.28, "none": 0.02}},
        "target_visible": {"type": "noul", "noul": 0.966},
        "done": {"type": "noul", "noul": 0.05},
    }}
    ids = grid_ids(4, 4, "g1")
    rep = parse_grid_reply(data, {"grid": ids}, latency_ms=12, temperature=1.0)
    assert rep.error == "" and rep.visible == pytest.approx(0.966) and rep.done == pytest.approx(0.05)
    d = rep.choices["grid"]
    assert d.choice == "g1_05" and d.confidence == pytest.approx(0.42) and d.p_none == pytest.approx(0.05)
    assert d.probs["g1_05"] == pytest.approx(0.6) and d.done == 0.0

    rep_xy = parse_grid_reply(data, {"grid_x": [f"x{i}" for i in range(12)], "grid_y": [f"y{i}" for i in range(12)]})
    assert rep_xy.choices["grid_x"].choice == "x6" and rep_xy.choices["grid_y"].choice == "y3"
    assert rep_xy.choices["grid_x"].probs["x6"] == pytest.approx(0.55)

    missing = parse_grid_reply({"answers": {"target_visible": {"type": "noul", "noul": 0.9}}}, {"grid": ids})
    assert "缺少 answers.grid" in missing.error and missing.choices["grid"].choice == "none"

    # flat legacy-style response for one choice question
    rep_flat = parse_grid_reply({"choice": "g1_05", "probabilities": {"g1_05": 0.6, "none": 0.1, "g1_06": 0.3}}, {"grid": ["g1_05", "g1_06"]})
    assert rep_flat.error == "" and rep_flat.choices["grid"].choice == "g1_05"
    rep_multi_flat = parse_grid_reply({"choice": "x1"}, {"grid_x": ["x1"], "grid_y": ["y1"]})
    assert "缺少 answers" in rep_multi_flat.error


# --------------------------------------------------------------------------- grounder L1 → L2
def test_ground_l1_high_conf_single_l2_branch_maps_to_screen_point():
    img = make_image(size=(1600, 800))
    win = make_window(window_id=77, pid=555, owner="App", bounds=(50, 50, 1500, 750))
    obs = grid_obs(img, bounds=Rect(100, 50, 1000, 500), windows=[win])
    client = ScriptedGridClient([
        lambda p: make_grid_response(p, {"grid": "g1_10"}),   # 4x4: r=2,c=2
        lambda p: make_grid_response(p, {"grid": "g2_00"}),   # crop cell r0,c0
    ])
    g = GridGrounder(grid_cfg(), client)
    res = g.ground(obs=obs, instruction="点击确定按钮", state={"app": "App", "window": "设置", "step": 3})

    assert res.ok and res.source == "grid_l2" and res.candidate is not None
    assert len(client.payloads) == 2
    assert res.candidate.id == "grid_1" and res.candidate.source == "grid" and res.candidate.actions == ["CLICK:grid"]
    # L1 crop of g1_10 (r=2,c=2 of 4x4): fractions 0.5..0.75 +/- 25% pad (0.0625) -> orig px x 700..1300, y 350..650
    # L2 g2_00 (r0,c0) center -> (700 + 150/2, 350 + 100/2) = (775, 387.5) in the 1600x800 screenshot
    assert res.final_point_px == [775.0, 387.5]
    # orig px (775, 387.5) -> norm (484.375, 484.375) -> frame (100,50,1000,500) -> pt (584.375, 292.1875)
    assert res.candidate.point_norm == pytest.approx((484.375, 484.375), abs=0.05)
    cx, cy = res.candidate.bbox_pt.center
    assert (cx, cy) == pytest.approx((584.375, 292.1875), abs=0.1)
    assert res.candidate.pid == 555 and res.candidate.window_id == 77   # window under the target point
    assert res.candidate.rank == 1 and res.candidate.bbox_pt.w == pytest.approx(res.candidate.bbox_pt.h)
    assert "g1_10 → g2_00" in res.candidate.text and res.candidate.fingerprint.startswith("grid|L2|g1_10 → g2_00|")

    # request contents
    p1, p2 = client.payloads
    assert set(p1["questions"]) == {"grid", "target_visible", "done"}
    assert "4 行 4 列粗网格" in p1["state"][0] and "点击确定按钮" in p1["state"][0] and "g1_00" in p1["state"][0]
    assert "例如第 2 行第 3 列的编号是 g1_06" in p1["state"][0]
    assert len(p1["questions"]["grid"]["criteria"]) == 17  # 16 cells + none
    assert "g1_10（第 3 行第 3 列）" in p2["state"][0] and "外扩了 25% 余量" in p2["state"][0]
    assert set(p2["questions"]) == {"grid", "target_visible"}
    assert len(p2["questions"]["grid"]["criteria"]) == 17

    # trace records
    assert [s.level for s in res.stages] == ["L1", "L2"]
    st1, st2 = res.stages
    assert st1.choice == "g1_10" and st1.prob == pytest.approx(0.70, abs=0.01) and st1.beam == ["g1_10"] and st1.ok
    assert st1.visible == pytest.approx(0.95) and st1.rows == 4 and st1.cols == 4
    assert st2.parent == "g1_10" and st2.choice == "g2_00" and st2.crop_rect_px == [700.0, 350.0, 1300.0, 650.0]
    assert st2.chosen_rect_px == [700.0, 350.0, 150.0, 75.0] and st2.ok
    assert set(res.images) == {"L1", "L2_g1_10"}
    dd = res.to_dict()
    assert dd["ok"] and dd["chain"] == "g1_10 → g2_00" and dd["candidate"]["source"] == "grid" and len(dd["stages"]) == 2


def test_ground_low_confidence_uses_beam_and_picks_best_branch():
    img = make_image(size=(1600, 800))
    obs = grid_obs(img, bounds=Rect(0, 0, 1600, 800))

    def l1_resp(p):
        # 4x4: g1_05 (r=1,c=1) chosen with low confidence; g1_10 (r=2,c=2) and g1_15 close behind
        probs = {k: 0.01 for k in grid_ids(4, 4, "g1")}
        probs.update({"g1_05": 0.30, "g1_10": 0.27, "g1_15": 0.20, "none": 0.02})
        return make_grid_response(p, {"grid": "g1_05"}, probs_by_q={"grid": probs}, conf_by_q={"grid": 0.35})

    def l2_resp(chosen, p, conf=0.2):
        def f(payload):
            probs = {k: 0.02 for k in grid_ids(4, 4, "g2")}
            probs.update({chosen: p, "none": 0.02})
            return make_grid_response(payload, {"grid": chosen}, probs_by_q={"grid": probs}, conf_by_q={"grid": conf}, visible=0.9)
        return f

    client = ScriptedGridClient([l1_resp, l2_resp("g2_00", 0.10), l2_resp("g2_15", 0.40)])
    g = GridGrounder(grid_cfg(grid__beam__width=2), client)
    res = g.ground(obs=obs, instruction="点击按钮")

    assert res.ok and res.source == "grid_l2"
    assert len(client.payloads) == 3  # L1 + 2 beam branches (width 2; g1_15 excluded)
    st1 = res.stages[0]
    assert st1.beam == ["g1_05", "g1_10"]
    l2s = [s for s in res.stages if s.level == "L2"]
    assert [s.parent for s in l2s] == ["g1_05", "g1_10"]
    # branch 2 wins: g1_10 (r=2,c=2 -> orig x 700..1300, y 350..650) + g2_15 (r=3,c=3 of 4x4 -> cell 150x75)
    assert "g1_10 → g2_15" in res.candidate.text
    # center = (700 + 3.5*150, 350 + 3.5*75) = (1225, 612.5)
    assert res.final_point_px == [1225.0, 612.5]
    assert res.candidate.point_norm == pytest.approx((1225 / 1600 * 1000, 612.5 / 800 * 1000), abs=0.05)


def test_ground_high_confidence_does_not_beam():
    img = make_image(size=(800, 400))
    obs = grid_obs(img, bounds=Rect(0, 0, 800, 400))
    client = ScriptedGridClient([
        lambda p: make_grid_response(p, {"grid": "g1_05"}),
        lambda p: make_grid_response(p, {"grid": "g2_05"}),
    ])
    res = GridGrounder(grid_cfg(), client).ground(obs=obs, instruction="点击")
    assert res.ok and len(client.payloads) == 2 and res.stages[0].beam == ["g1_05"]
    # g1_cell r1,c1 -> orig px 300..900?? img 800 wide: 4x4 cell 200 wide: r1,c1 -> x 200..400 +/-25% => 150..450, y 100..200 +/-25% => 75..225
    # g2_05 r1,c1 -> center (150+1.5*75, 75+1.5*37.5) = (262.5, 131.25)
    assert res.final_point_px == [262.5, 131.25]


def test_ground_l1_none_not_visible_and_done():
    img = make_image(size=(800, 400))
    obs = grid_obs(img, bounds=Rect(0, 0, 800, 400))

    c1 = ScriptedGridClient([lambda p: make_grid_response(p, {"grid": "none"})])
    r1 = GridGrounder(grid_cfg(), c1).ground(obs=obs, instruction="点击导出 PDF")
    assert not r1.ok and r1.failure_kind == "none_or_invalid" and r1.candidate is None and "未定位到目标" in r1.reason

    c2 = ScriptedGridClient([lambda p: make_grid_response(p, {"grid": "g1_05"}, visible=0.2)])
    r2 = GridGrounder(grid_cfg(), c2).ground(obs=obs, instruction="点击导出 PDF")
    assert not r2.ok and r2.failure_kind == "not_visible" and r2.stages[0].visible == pytest.approx(0.2)
    assert "可见性不足" in r2.reason

    c3 = ScriptedGridClient([lambda p: make_grid_response(p, {"grid": "none"}, done=0.93)])
    r3 = GridGrounder(grid_cfg(), c3).ground(obs=obs, instruction="点击")
    assert r3.ok and r3.candidate is None and r3.source == "grid_done" and r3.done == pytest.approx(0.93)
    assert "已完成" in r3.reason and len(c3.payloads) == 1


def test_ground_l2_none_returns_failure_and_l2_errors_are_isolated():
    img = make_image(size=(800, 400))
    obs = grid_obs(img, bounds=Rect(0, 0, 800, 400))
    # high conf L1 -> single L2 branch that says none
    client = ScriptedGridClient([
        lambda p: make_grid_response(p, {"grid": "g1_05"}),
        lambda p: make_grid_response(p, {"grid": "none"}),
    ])
    res = GridGrounder(grid_cfg(), client).ground(obs=obs, instruction="点击")
    assert not res.ok and res.failure_kind == "l2_failed" and res.stages[-1].level == "L2" and res.stages[-1].ok is False
    assert "L2 精细网格未定位到目标" in res.reason and "g1_05" in res.reason

    # API error at L1 -> api_error
    c_err = ScriptedGridClient([(None, 12, "HTTP 503: busy")])
    r_err = GridGrounder(grid_cfg(), c_err).ground(obs=obs, instruction="点击")
    assert not r_err.ok and r_err.failure_kind == "api_error" and "HTTP 503" in r_err.last_error

    # L1 ok, L2 request fails -> l2_failed with that reason
    def l2_err(p):
        return None, 20, "timeout"
    c_l2err = ScriptedGridClient([lambda p: make_grid_response(p, {"grid": "g1_05"}), l2_err])
    r_l2 = GridGrounder(grid_cfg(), c_l2err).ground(obs=obs, instruction="点击")
    assert not r_l2.ok and r_l2.failure_kind == "l2_failed" and "L2 请求失败: timeout" in r_l2.reason
    assert r_l2.stages[-1].error == "timeout"


def test_ground_l1_only_when_l2_disabled():
    img = make_image(size=(800, 400))
    obs = grid_obs(img, bounds=Rect(0, 0, 800, 400))
    client = ScriptedGridClient([lambda p: make_grid_response(p, {"grid": "g1_05"})])
    res = GridGrounder(grid_cfg(grid__l2__enabled=False), client).ground(obs=obs, instruction="点击")
    assert res.ok and res.source == "grid_l1" and len(client.payloads) == 1
    # center of L1 cell r1,c1 of 4x4 on 800x400 -> (300, 150)
    assert res.final_point_px == [300.0, 150.0] and "L1" in res.candidate.role_description


# --------------------------------------------------------------------------- L3
def _l3_setup(l3_over, l3_resp_factory):
    img = make_image(size=(1600, 800))
    obs = grid_obs(img, bounds=Rect(0, 0, 1600, 800))
    client = ScriptedGridClient([
        lambda p: make_grid_response(p, {"grid": "g1_05"}),   # L1: r1,c1 -> crop 300..900 x 150..450
        lambda p: make_grid_response(p, {"grid": "g2_10"}),   # L2: r2,c2 of 4x4 -> cell 600..750 x 300..375
        l3_resp_factory,
    ])
    res = GridGrounder(grid_cfg(grid__l3__enabled=True, **l3_over), client).ground(obs=obs, instruction="点击确定")
    return res, client, obs


def test_ground_l3_xy_two_1d_questions():
    def l3(p):
        assert set(p["questions"]) == {"grid_x", "grid_y", "target_visible"}
        cx = p["questions"]["grid_x"]["criteria"]; cy = p["questions"]["grid_y"]["criteria"]
        assert "x0" in cx and "y0" in cy
        assert "第 3 列" in cx["x2"]["text"] and "第 2 行" in cy["y1"]["text"]
        # 1D candidates carry norm1000 bbox of the column / row band on the L3 crop image
        assert cx["x2"]["region"]["bbox"] == [500.0, 0.0, 250.0, 1000.0] and cy["y1"]["region"]["bbox"] == [0.0, 250.0, 1000.0, 250.0]
        return make_grid_response(p, {"grid_x": "x2", "grid_y": "y1"}, visible=0.99)

    res, client, _ = _l3_setup({"grid__l3__mode": "xy", "grid__l3__grid": 4, "grid__l3__pad_ratio": 0.15}, l3)
    assert res.ok and res.source == "grid_l3" and len(client.payloads) == 3
    assert "g1_05 → g2_10 → x2,y1" in res.candidate.text
    # L3 crop = L2 cell (600..750 x 300..375) ±15% -> (577.5, 288.75, 772.5, 386.25)
    # x2 -> col center fx=2.5/4=0.625 -> 577.5 + 0.625*195 = 699.375 ; y1 -> fy=1.5/4=0.375 -> 288.75 + 0.375*97.5 = 325.3125
    assert res.final_point_px == pytest.approx([699.375, 325.3125], abs=0.02)
    st3 = res.stages[-1]
    assert st3.level == "L3" and st3.ok and st3.extra["mode"] == "xy" and st3.extra["x"] == "x2" and st3.extra["y"] == "y1"
    assert st3.choice == "x2,y1" and st3.crop_rect_px == [577.5, 288.75, 772.5, 386.25]
    assert "L3" in res.images
    # L3 image is 1400 wide upscale of a 195x97.5 crop -> 1400x700
    assert res.images["L3"].size == (1400, 700)
    # L2 data also embedded as a grid (5th payload? no: only 3 payloads total)
    assert "grid_x" in _l3_payload_questions(client, 2)


def _l3_payload_questions(client, idx):
    return client.payloads[idx]["questions"]


def test_ground_l3_points_12x12():
    def l3(p):
        crit = p["questions"]["grid"]["criteria"]
        keys = [k for k in crit if k != "none"]
        assert len(keys) == 16 and keys[0] == "g3_00" and keys[-1] == "g3_15"
        assert crit["g3_10"]["region"] == {"image": 0, "point": [625.0, 625.0]}   # r=2,c=2 of 4x4 -> crop norm1000
        assert isinstance(crit["none"], dict) and "text" in crit["none"]
        assert "region.point" in p["state"][0] and "norm1000" in p["state"][0]
        return make_grid_response(p, {"grid": "g3_10"}, visible=0.98)   # 4x4 points: r=2,c=2 -> center (0.625, 0.625)

    res, client, _ = _l3_setup({"grid__l3__mode": "points", "grid__l3__grid": 4, "grid__l3__pad_ratio": 0.15}, l3)
    assert res.ok and res.source == "grid_l3" and "g3_10" in res.candidate.text
    # 577.5 + 0.625*195 = 699.375 ; 288.75 + 0.625*97.5 = 349.6875
    assert res.final_point_px == pytest.approx([699.375, 349.6875], abs=0.02)
    st3 = res.stages[-1]
    assert st3.extra["mode"] == "points" and st3.ok and st3.choice == "g3_10"
    assert "g3_10" in res.reason


def test_ground_l3_failure_falls_back_to_l2_cell_center():
    for l3 in (
        lambda p: make_grid_response(p, {"grid_x": "x2", "grid_y": "y1"}, visible=0.1),        # not visible
        lambda p: make_grid_response(p, {"grid_x": "none", "grid_y": "none"}, visible=0.9),    # none
        lambda p: (None, 15, "HTTP 500"),                                                       # api error
    ):
        res, _, _ = _l3_setup({"grid__l3__mode": "xy", "grid__l3__grid": 4}, l3)
        assert res.ok and res.source == "grid_l2" and res.candidate is not None
        # L2 cell center: (600+75, 300+37.5) = (675, 337.5)
        assert res.final_point_px == [675.0, 337.5]
        st3 = res.stages[-1]
        assert st3.level == "L3" and st3.ok is False
        assert "L3" in res.images


# --------------------------------------------------------------------------- candidate / safety
def test_grid_candidate_pid_target_and_safety():
    img = make_image(size=(800, 400))
    front = WindowInfo(window_id=11, pid=321, owner_name="Notes", title="备忘录", layer=0, bounds=Rect(0, 0, 800, 400))
    obs = grid_obs(img, bounds=Rect(0, 0, 800, 400), windows=[front])
    c = make_grid_candidate(200.0, 100.0, Rect(0, 0, 800, 400), obs, "g1_05 → g2_00", score=0.5, level="L2")
    assert c.pid == 321 and c.window_id == 11
    # menubar / non-layer-0 windows are not treated as activation targets
    bar = WindowInfo(window_id=12, pid=649, owner_name="Window Server", title="Menubar", layer=24, bounds=Rect(0, 0, 800, 33))
    assert target_window_at(obs, 100, 10) is front or target_window_at(obs, 100, 10) is None
    obs2 = grid_obs(img, bounds=Rect(0, 0, 800, 400), windows=[bar])
    assert target_window_at(obs2, 100, 10) is bar
    c2 = make_grid_candidate(100.0, 10.0, Rect(0, 0, 800, 400), obs2, "g1_00", score=0.5, level="L1")
    assert c2.pid == 0 and c2.window_id == 0  # Window Server menubar: no activation attempt

    cfg = make_cfg(safety__allowed_contacts=[])
    guard = SafetyGuard(cfg)
    plan = Plan(goal="给文件传输助手发消息", steps=[PlanStep(1, "点击发送按钮")])
    step_ok = PlanStep(1, "点击确定")
    assert guard.check_choice(c, step_ok, plan, obs).decision == "allow"
    # grid point on a send step must go through the send whitelist (neutral candidate text must not bypass it)
    send_step = PlanStep(1, "点击发送按钮")
    sd = guard.check_choice(c, send_step, plan, obs)
    assert sd.decision == "block" and sd.rule == "send_no_whitelist"
    cfg2 = make_cfg(safety__allowed_contacts=["文件传输助手"])
    guard2 = SafetyGuard(cfg2)
    obs_chat = grid_obs(img, bounds=Rect(0, 0, 800, 400))
    obs_chat.window = make_window(window_id=1, pid=100, title="文件传输助手 - 微信", bounds=(0, 0, 800, 400))
    assert guard2.check_choice(c, send_step, plan, obs_chat).decision == "allow"
    hint_send = PlanStep(1, "在输入框里输入文字并发送", action_hint="type_and_send")
    assert guard2.check_choice(c, hint_send, plan, obs_chat).rule.startswith("send_whitelisted")
    # dangerous keyword in the subgoal -> confirm (blocked in default confirm_mode=block)
    del_step = PlanStep(1, "点击删除按钮")
    sd_del = guard.check_choice(c, del_step, plan, obs)
    assert sd_del.decision == "confirm" and "danger_keyword:删除" == sd_del.rule
    # normal labelled candidates keep the old text-based behaviour
    normal = make_candidate("ax_1", "发送", source="ax")
    assert guard.check_choice(normal, send_step, plan, obs).rule == "send_no_whitelist"


# --------------------------------------------------------------------------- router wiring
def _router_env(grid_script=None, decisions=None, **cfg_over):
    cfg = grid_cfg(**cfg_over) if grid_script is not None else make_cfg(**cfg_over)
    client = ScriptedGridClient(grid_script or [], decisions=decisions)
    planner = FakePlanner()
    router = DecisionRouter(cfg, client, planner)
    img = make_image(size=(800, 400))
    obs = grid_obs(img, bounds=Rect(0, 0, 800, 400))
    step = PlanStep(1, "点击确定按钮")
    plan = Plan(goal="点击确定", steps=[step], done_rule={"type": "all", "checks": [{"type": "window_title_contains", "value": "完成"}]})
    return cfg, client, planner, router, obs, plan


def _cands(n_visual, n_key=10):
    out = [make_candidate(f"ax_{i + 1}", f"控件{i}", fingerprint=f"fp{i}", point_norm=(100 + 10 * i, 100), bbox_norm=(50, 50, 20, 10)) for i in range(n_visual)]
    for i in range(n_key):
        out.append(make_candidate(f"key_{n_visual + i + 1}", f"快捷键 {i}", source="key", fingerprint=f"keyfp{i}", actions=["KEY:cmd+x"]))
    return out


def _decide(router, obs, plan, cands, **kw):
    params = dict(task="点击确定", obs=obs, plan=plan, candidates=cands, marks_image=render_marks(obs.screenshot, cands),
                  step_no=1, fallback_used=0, history=[], rule_done=False, high_risk=False, rng=random.Random(0))
    params.update(kw)
    return router.decide(**params)


def test_router_grid_first_when_visual_candidates_sparse():
    grid_resp = [
        lambda p: make_grid_response(p, {"grid": "g1_05"}),
        lambda p: make_grid_response(p, {"grid": "g2_10"}),
    ]
    cfg, client, planner, router, obs, plan = _router_env(grid_script=grid_resp)
    cands = _cands(3, n_key=10)  # 3 visual (< 8) + 10 shortcut candidates
    r = _decide(router, obs, plan, cands)
    assert r.kind == "choice" and r.source == "grid_first" and r.choice == "grid_1"
    assert r.candidate is not None and r.candidate.source == "grid" and r.candidate.id == "grid_1"
    assert r.grid is not None and r.grid.ok and len(r.grid.stages) == 2
    assert client.decide_calls == [] and planner.pick_calls == []  # control-tree 2B decision skipped entirely
    assert len(client.payloads) == 2


def test_router_grid_first_done_and_failure_falls_to_llm():
    cfg, client, planner, router, obs, plan = _router_env(grid_script=[lambda p: make_grid_response(p, {"grid": "none"}, done=0.95)])
    r = _decide(router, obs, plan, _cands(2))
    # mid-plan grid done is ignored (no false SUCCESS); falls through to the normal candidate decision
    assert r.kind == "choice" and r.source == "2b" and r.choice == "ax_1"
    assert "忽略网格 done" in r.reason and planner.pick_calls == []

    planner2 = FakePlanner(pick=PickResult(action="pick", choice="ax_1", reason="再试控件"))
    client2 = ScriptedGridClient([lambda p: make_grid_response(p, {"grid": "none"}, visible=0.1)])
    router2 = DecisionRouter(grid_cfg(), client2, planner2)
    r2 = _decide(router2, obs, plan, _cands(2))
    assert r2.kind == "choice" and r2.source == "llm_pick" and r2.choice == "ax_1"
    assert r2.grid is not None and not r2.grid.ok and r2.grid.failure_kind == "none_or_invalid"
    assert "AX/OCR 候选过少" in planner2.pick_calls[0]["reason"] and "网格定位失败" in planner2.pick_calls[0]["reason"]


def test_router_low_confidence_uses_grid_before_llm():
    grid_resp = [
        lambda p: make_grid_response(p, {"grid": "g1_10"}),
        lambda p: make_grid_response(p, {"grid": "g2_05"}),
    ]
    cfg, client, planner, router, obs, plan = _router_env(
        grid_script=grid_resp,
        decisions=[Decision(choice="ax_1", confidence=0.20, p_none=0.1, done=0.0, probs={"ax_1": 0.3, "none": 0.1})],
    )
    cands = _cands(9)  # >= 8 visual -> normal control decision first
    r = _decide(router, obs, plan, cands)
    assert len(client.decide_calls) == 1
    assert r.kind == "choice" and r.source == "grid_fallback" and r.choice == "grid_1" and r.candidate.source == "grid"
    assert r.reason.startswith("confidence=") and "网格视觉定位" in r.reason
    assert r.grid is not None and r.grid.ok and planner.pick_calls == []
    assert len(client.payloads) == 2


def test_router_low_confidence_grid_failure_goes_to_llm():
    planner = FakePlanner(pick=PickResult(action="pick", choice="ax_2", reason="LLM 选 ax_2"))
    cfg, client, _, router, obs, plan = _router_env(
        grid_script=[lambda p: make_grid_response(p, {"grid": "none"})],
        decisions=[Decision(choice="none", confidence=0.05, p_none=0.9, done=0.0)],
    )
    # swap in the planner that returns a pick
    router.planner = planner
    r = _decide(router, obs, plan, _cands(9))
    assert r.kind == "choice" and r.source == "llm_pick" and r.choice == "ax_2"
    assert r.grid is not None and not r.grid.ok and r.grid.failure_kind == "none_or_invalid"
    assert "网格视觉定位未命中" in planner.pick_calls[0]["reason"]


def test_router_high_conf_with_enough_candidates_does_not_call_grid():
    cfg, client, planner, router, obs, plan = _router_env(
        grid_script=[],
        decisions=[Decision(choice="ax_2", confidence=0.95, p_none=0.01, done=0.0)],
    )
    r = _decide(router, obs, plan, _cands(9))
    assert r.kind == "choice" and r.source == "2b" and r.choice == "ax_2" and r.grid is None
    assert client.payloads == [] and len(client.decide_calls) == 1


def test_router_grid_api_error_falls_back_to_control_decision_or_pauses():
    cfg, client, planner, router, obs, plan = _router_env(
        grid_script=[(None, 10, "HTTP 503 busy")],
        decisions=[Decision(choice="ax_1", confidence=0.9, p_none=0.01, done=0.0)],
    )
    r = _decide(router, obs, plan, _cands(3))
    # grid API failed once (counted as failure), then the normal candidate choice still succeeded
    assert r.kind == "choice" and r.source == "2b" and r.choice == "ax_1"
    assert len(client.decide_calls) == 1 and len(client.payloads) == 1

    # three consecutive grid failures -> circuit opens -> paused circuit_open
    cfg2, client2, planner2, router2, obs2, plan2 = _router_env(grid_script=[(None, 10, "HTTP 503")] * 3)
    router2._record_failure(); router2._record_failure()  # 2 previous consecutive failures within window
    r2 = _decide(router2, obs2, plan2, _cands(3))
    assert r2.kind == "paused" and r2.source == "circuit_open" and "熔断" in r2.reason


def test_router_grid_disabled_by_default_in_tests():
    _, _, _, router, _, _ = _router_env(grid_script=None)
    assert router.grid.enabled is False and router.grid.available() is False


def test_default_config_grid_section():
    from pathlib import Path
    from mcuaagent.config import load_config

    root = Path(__file__).resolve().parent.parent
    cfg = load_config(str(root / "configs" / "default.yaml"))
    assert cfg.get("grid.enabled") is True
    assert cfg.get("grid.trigger_min_candidates") == 8 and cfg.get("grid.min_visible") == 0.25
    assert cfg.get("grid.min_l1_prob") == 0.08 and cfg.get("grid.min_score") == 0.003
    assert cfg.get("grid.only_clicks") is True
    assert cfg.get("grid.beam.width") == 2 and cfg.get("grid.beam.below_conf") == 0.45
    assert cfg.get("grid.l1.grid") == 8 and cfg.get("grid.l1.max_side") == 1600
    assert cfg.get("grid.l2.enabled") is True and cfg.get("grid.l2.grid") == 8
    assert cfg.get("grid.l2.pad_ratio") == 0.25 and cfg.get("grid.l2.max_side") == 1400
    assert cfg.get("grid.l3.enabled") is False and cfg.get("grid.l3.mode") == "points"
    assert cfg.get("grid.l3.grid") == 12 and cfg.get("grid.l3.pad_ratio") == 1.0


# --------------------------------------------------------------------------- mock client / event formatting
def test_mock_client_grid_request_and_grounder_flow():
    cfg = grid_cfg(grid__l1__grid=4, grid__l2__grid=4)
    client = MockDecisionClient()
    g = GridGrounder(cfg, client)
    obs = grid_obs(make_image(size=(800, 400)), bounds=Rect(0, 0, 800, 400))
    res = g.ground(obs=obs, instruction="点击确定")
    # mock picks the middle cell of 4x4 -> index 10 (r2,c2), then L2 middle of 4x4 -> g2_10
    assert res.ok and res.candidate is not None and "g1_10 → g2_10" in res.candidate.text
    # L1 g1_10 crop of 800x400 -> x 350..650, y 175..325; L2 g2_10 (r2,c2 of 4x4, cw=75, ch=37.5) center = (350+187.5, 175+93.75)
    assert res.final_point_px == [537.5, 268.75]


def test_format_event_grid_lines():
    st1 = GridStage(level="L1", prefix="g1", rows=8, cols=8, choice="g1_42", confidence=0.57, prob=0.70, visible=0.99,
                    beam=["g1_42", "g1_40"], latency_ms=2480, ok=True)
    st2 = GridStage(level="L2", parent="g1_42", prefix="g2", rows=8, cols=8, choice="g2_36", confidence=0.06, prob=0.10,
                    visible=0.97, latency_ms=2340, ok=True, note="")
    cand = Candidate(id="grid_1", source="grid", text="网格定位点 g1_42 → g2_36", point_norm=(500, 500), bbox_pt=Rect(0, 0, 4, 4))
    gr = GridResult(ok=True, candidate=cand, source="grid_l2", reason="网格定位 g1_42 → g2_36（综合=0.068）", stages=[st1, st2])
    text = format_event("grid", {"result": gr, "step": 2, "retry": 0})
    assert "[grid] step=2" in text and "grid_l2" in text
    assert "L1 8×8 → g1_42 conf=0.57 p=0.700 vis=0.99 beam=g1_42,g1_40 2480ms" in text
    assert "L2(g1_42) 8×8 → g2_36 conf=0.06 p=0.100 vis=0.97 2340ms" in text
    assert "→ 网格定位 g1_42 → g2_36" in text
    fail = GridResult(ok=False, failure_kind="not_visible", reason="L1 目标可见性不足")
    assert "[grid]" in format_event("grid", {"result": fail, "step": 1}) and "L1 目标可见性不足" in format_event("grid", {"result": fail, "step": 1})


# --------------------------------------------------------------------------- orchestrator wiring
class _FakeObserver:
    def __init__(self, obs):
        self.obs = obs

    def observe(self, phase="before", **kw):
        return self.obs

    def observe_after(self, phase="after", **kw):
        return self.obs


class _FakeRouter:
    def __init__(self, route, grid=None):
        self.route = route
        self.grid = grid
        self.calls = []

    def decide(self, **kw):
        self.calls.append(kw["step_no"])
        return self.route


class _FakePlanner:
    available = False
    last_error = ""

    def plan(self, task, obs_summary):
        return Plan(goal="点击确定", steps=[PlanStep(1, "点击确定按钮")],
                    done_rule={"type": "all", "checks": [{"type": "window_title_contains", "value": "完成"}]})

    def replan(self, *a, **k):
        return None


class _FakeExecutor:
    def __init__(self):
        self.calls = []

    def click_candidate(self, candidate, obs, step=None, plan=None, action_type="click"):
        self.calls.append({"id": candidate.id, "source": candidate.source, "text": candidate.text, "fp": candidate.fingerprint,
                           "point_norm": candidate.point_norm, "axios": "ax_ref" in candidate.__dict__})
        return ActionResult(type="click", candidate_id=candidate.id, fingerprint=candidate.fingerprint, result="ok",
                            method="cgEvent", point_norm=list(candidate.point_norm))


class _FakeVerifier:
    def verify(self, *, step, plan, before, after, action, candidate=None, typed_text="", sent=False):
        return VerificationResult(rule=RuleResult(status="PASS", rule="fake"), passed=True, reason="ok")


class _FakeRules:
    def __init__(self):
        self.n = 0

    def rule_done(self, plan, obs):
        self.n += 1
        return self.n >= 2  # before action False, after action True


def test_orchestrator_executes_grid_candidate_and_writes_grid_trace(tmp_path):
    from mcuaagent.runtime.orchestrator import Orchestrator

    img = make_image(size=(800, 400))
    obs = grid_obs(img, bounds=Rect(0, 0, 800, 400))
    cand = make_grid_candidate(400.0, 200.0, Rect(0, 0, 800, 400), obs, "g1_05 → g2_10", score=0.3, level="L2")
    gimg = render_choice_grid(fit_long_side(img, 1600, allow_upscale=False), 4, 4, "g1", level="L1")
    gr = GridResult(ok=True, candidate=cand, source="grid_l2", reason="网格定位 g1_05 → g2_10",
                    stages=[GridStage(level="L1", rows=4, cols=4, choice="g1_05", confidence=0.6, prob=0.7, visible=0.98, ok=True, latency_ms=5)],
                    images={"L1": gimg, "L2_g1_05": gimg})
    route = RouteResult(kind="choice", source="grid_first", choice=cand.id, candidate=cand, grid=gr, reason=gr.reason)
    cfg = make_cfg()
    events = []
    executor = _FakeExecutor()
    orch = Orchestrator(
        cfg, observer=_FakeObserver(obs), router=_FakeRouter(route), planner=_FakePlanner(), executor=executor,
        verifier=_FakeVerifier(), rule_engine=_FakeRules(), safety=SafetyGuard(cfg),
        on_event=lambda k, d: events.append((k, d)), runs_dir=str(tmp_path),
    )
    res = orch.run("点击确定")
    assert res.status == "SUCCESS" and res.done_source == "rule"
    assert len(executor.calls) == 1
    assert executor.calls[0]["id"] == "grid_1" and executor.calls[0]["source"] == "grid"
    assert list(executor.calls[0]["point_norm"]) == list(cand.point_norm)
    trace = tmp_path / [p.name for p in tmp_path.iterdir() if p.is_dir() and p.name.startswith("2")][0]
    names = {p.name for p in trace.iterdir()}
    assert "step_001_try0_grid.json" in names and "step_001_try0_grid_L1.png" in names and "step_001_try0_grid_L2_g1_05.png" in names
    rj = json.loads((trace / "step_001_try0_route.json").read_text())
    assert rj["kind"] == "choice" and rj["source"] == "grid_first" and rj["choice"] == "grid_1"
    assert rj["candidate"]["source"] == "grid" and rj["grid"]["ok"] is True and rj["grid"]["chain"] == "g1_05 → g2_10"
    gj = json.loads((trace / "step_001_try0_grid.json").read_text())
    assert gj["ok"] and gj["stages"][0]["choice"] == "g1_05" and gj["images"] == ["L1", "L2_g1_05"]
    kinds = [k for k, _ in events]
    assert "grid" in kinds and "preview" in kinds
    # the preview emitted after the grid event is the last grid stage image
    grid_idx = kinds.index("grid")
    assert any(k == "preview" and "网格定位" in d.get("caption", "") for k, d in events[grid_idx:])


def test_grid_l2_l3_state_text_restates_task_goal_and_parent_chain():
    """VLX has no conversation memory: L2/L3 are fresh stateless requests, so every level must restate the full task
    goal + current subgoal + where we came from (same task, parent cell / chain)."""
    img = make_image(size=(1600, 800))
    obs = grid_obs(img, bounds=Rect(0, 0, 1600, 800))
    client = ScriptedGridClient([
        lambda p: make_grid_response(p, {"grid": "g1_05"}),
        lambda p: make_grid_response(p, {"grid": "g2_10"}),
        lambda p: make_grid_response(p, {"grid_x": "x2", "grid_y": "y1"}, visible=0.99),
    ])
    g = GridGrounder(grid_cfg(grid__l3__enabled=True, grid__l3__mode="xy", grid__l3__grid=4), client)
    res = g.ground(obs=obs, instruction="点击确定按钮",
                   state={"app": "App", "window": "设置", "step": 2, "goal": "打开设置并确认", "task": "打开设置并点击确定按钮"})
    assert res.ok and len(client.payloads) == 3
    s1, s2, s3 = [p["state"][0] for p in client.payloads[:3]]
    for txt in (s1, s2, s3):
        assert "任务目标：打开设置并确认" in txt
        assert "用户任务原文：打开设置并点击确定按钮" in txt
        assert "当前子目标：点击确定按钮" in txt
    assert "这是**同一个任务**" in s2 and "g1_05（第 2 行第 2 列）" in s2
    assert "不要因为画面只剩局部就改变目标" in s2
    assert "上一级定位链：g1_05 → g2_10 → 当前子格 g2_10" in s3 and "这是**同一个任务**" in s3
    # criteria/instructions stay per-level; target_visible noul is asked on every level
    for p in client.payloads[:3]:
        assert p["questions"]["target_visible"]["type"] == "noul"


def test_router_passes_task_and_goal_to_grid_state():
    cfg = grid_cfg(grid__l1__grid=4, grid__l2__grid=4)
    captured = {}

    class CaptureGrid:
        def __init__(self):
            self.only_clicks = True
        def available(self):
            return True
        def should_go_first(self, candidates, step=None):
            return True
        def ground(self, **kw):
            captured.update(kw["state"])
            from mcuaagent.decision.grid import GridResult
            return GridResult(ok=False, failure_kind="none_or_invalid", reason="（测试）未命中")

    planner = FakePlanner()  # available=True, pick -> ax_1; but fallback on grid failure with only_clicks=True gets []
    router = DecisionRouter(cfg, ScriptedGridClient([]), planner, grid=CaptureGrid())
    cands = _cands(9)
    img = make_image(size=(800, 400))
    obs = grid_obs(img, bounds=Rect(0, 0, 800, 400))
    plan = Plan(goal="打开设置并确认", steps=[PlanStep(1, "点击确定按钮")], done_rule={"type": "all", "checks": []})
    router.decide(task="打开设置并点击确定按钮", obs=obs, plan=plan, candidates=cands, marks_image=render_marks(img, cands),
                  step_no=2, fallback_used=0, history=[], rule_done=False, high_risk=False)
    assert captured.get("task") == "打开设置并点击确定按钮" and captured.get("goal") == "打开设置并确认"
    assert captured.get("app") == "com.apple.finder" and captured.get("step") == 2
