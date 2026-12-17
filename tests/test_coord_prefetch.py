"""Tests for optional one-step coordinate prefetch (hint_pipeline.coord_prefetch; default off, hermetic fakes)."""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import pytest
from PIL import ImageDraw

from helpers import make_cfg, make_image, make_obs, make_window

from mcuaagent.models import ActionResult, Plan, PlanStep, Rect
from mcuaagent.runtime import coord_prefetch as cp
from mcuaagent.runtime.hint_runner import HintPipelineRunner, _hint_sig


def _screen_obs(img, *, phase="before", title="测试窗口", app="WPS Office",
                bundle="com.kingsoft.wpsoffice.mac", pid=100, window_id=1, bounds=(0, 0, 1000, 1000)):
    win = make_window(window_id=window_id, pid=pid, title=title, owner=app, bounds=bounds)
    return make_obs(phase=phase, title=title, app=app, bundle=bundle, pid=pid, window_id=window_id,
                    bounds=bounds, screenshot=img, mode="screen", screen_bounds=Rect(0, 0, 1000, 1000),
                    window=win, windows=[win], nodes=[])


class _Planner:
    def __init__(self, plan=None, replan_plan=None):
        self.plan_obj = plan or Plan(goal="点击两个按钮", steps=[
            PlanStep(1, "点击按钮一", action_hint="click"),
            PlanStep(2, "点击按钮二", action_hint="click"),
        ], done_rule={})
        self.replan_plan = replan_plan
        self.replan_calls = []

    def plan(self, task, obs_summary):
        return self.plan_obj

    def replan(self, plan, task, obs_summary, history, failure_reason=""):
        self.replan_calls.append(failure_reason)
        return self.replan_plan

    def write_text(self, intent, task, context_summary=""):
        return intent


class _Predictor:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    async def predict(self, **kw):
        self.calls.append(kw)
        if not self.replies:
            return {"ok": False, "error": "no reply"}
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    async def aclose(self):
        pass


class _Execution:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    async def execute(self, hint, image_data_url, previous_attempts=None, *, image_pil=None):
        idx = len(self.calls)
        self.calls.append({
            "hint": hint, "image": image_data_url, "previous_attempts": list(previous_attempts or []),
            "image_pil": image_pil, "target": hint.get("target") if isinstance(hint, dict) else None,
            "call_index": idx,
        })
        if not self.replies:
            return {"ok": False, "status": "failed", "reason": "no reply"}
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    async def aclose(self):
        pass


class _SlowCoordExecution:
    """call 0 = step1 sync; call 1 = background coord prefetch that blocks until cancelled; call 2 = step2 sync."""

    def __init__(self, step1_reply, step2_reply):
        self.step1_reply = step1_reply
        self.step2_reply = step2_reply
        self.calls = []
        self.cancelled = 0

    async def execute(self, hint, image_data_url, previous_attempts=None, *, image_pil=None):
        idx = len(self.calls)
        self.calls.append({"hint": hint, "previous_attempts": list(previous_attempts or []),
                           "image_pil": image_pil, "call_index": idx,
                           "target": hint.get("target") if isinstance(hint, dict) else None})
        if idx == 0:
            return self.step1_reply
        if idx == 1:
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                self.cancelled += 1
                raise
        return self.step2_reply

    async def aclose(self):
        pass


class _Executor:
    def __init__(self):
        self.clicks = []
        self.keys = []
        self.typed = []
        self.draw_calls = []

    def click_candidate(self, candidate, obs, step=None, plan=None, action_type="click"):
        self.clicks.append({"point": candidate.point_norm, "pid": candidate.pid, "action_type": action_type,
                            "step_hint": step.action_hint if step else None})
        return ActionResult(type=action_type, result="ok", method="cgEvent", latency_ms=1)

    def type_text(self, text, step=None, plan=None, obs=None):
        self.typed.append(text)
        return ActionResult(type="type_text", text=text, result="ok", method="clipboard", latency_ms=1)

    def press_key(self, combo, step=None, plan=None, obs=None):
        self.keys.append(combo)
        return ActionResult(type="press_key", text=combo, result="ok", method="cgEvent", latency_ms=1)

    def open_app(self, target, step=None, plan=None, obs=None):
        return ActionResult(type="open_app", text=target, result="ok", method="open", latency_ms=1)

    def scroll(self, dy, obs, dx=0, **kw):
        return ActionResult(type="scroll", result="ok", method="cgEvent", text=f"dy={dy}", latency_ms=1)

    def draw_strokes(self, strokes, obs, canvas_norm=None, *, step=None, plan=None, duration_s=None, speed=None, **kw):
        self.draw_calls.append({"strokes": strokes, "canvas_norm": canvas_norm})
        return ActionResult(type="draw", result="ok", method="cgEvent", text="draw", latency_ms=1)


class _Safety:
    pass


class _SeqCapture:
    def __init__(self, obs_list):
        self.obs_list = list(obs_list)
        self.idx = 0
        self.phases = []

    def __call__(self, cfg, phase):
        self.phases.append(phase)
        if phase == "initial":
            if self.idx == 0:
                self.idx = 1
                return self.obs_list[0]
            return self.obs_list[min(self.idx - 1, len(self.obs_list) - 1)]
        if self.idx < len(self.obs_list):
            o = self.obs_list[self.idx]
            self.idx += 1
            return o
        return self.obs_list[-1]


def _cfg(tmp_path, *, coord_enabled=None, **extra):
    ov = dict(
        hint_pipeline__enabled=True,
        hint_pipeline__direct_first_step=False,
        hint_pipeline__speculative_prefetch=True,
        hint_pipeline__speculative_prefetch_failure=False,
        hint_pipeline__prefetch_wait_ms=500,
        hint_pipeline__max_attempts=1,
        hint_pipeline__max_hints=5,
        hint_pipeline__settle_ms=0,
        hint_pipeline__recheck_delay_ms=0,
        hint_pipeline__navigation_settle_ms=0,
        hint_pipeline__navigation_recheck_delay_ms=0,
        hint_pipeline__pixel_diff_threshold=0.004,
        logging__runs_dir=str(tmp_path),
        reflection__enabled=False,
    )
    if coord_enabled is not None:
        ov["hint_pipeline__coord_prefetch__enabled"] = coord_enabled
    ov.update(extra)
    return make_cfg(**ov)


HINT1 = {"action": "click", "target": "按钮一", "confidence": 0.9}
HINT2 = {"action": "click", "target": "按钮二", "confidence": 0.9}
STEP1_REPLY = {"ok": True, "status": "action", "action": "click", "point_norm": [100.0, 100.0],
               "bbox_norm": [0.0, 0.0, 300.0, 300.0], "confidence": 0.9, "reason": "按钮一"}
COORD_REPLY = {"ok": True, "status": "action", "action": "click", "point_norm": [800.0, 800.0],
               "bbox_norm": [760.0, 760.0, 80.0, 80.0], "confidence": 0.9, "reason": "预取按钮二"}
SYNC2_REPLY = {"ok": True, "status": "action", "action": "click", "point_norm": [700.0, 700.0],
               "bbox_norm": [660.0, 660.0, 80.0, 80.0], "confidence": 0.9, "reason": "同步按钮二"}


def _predictor_replies(hint2=None, *, final_reason="真实完成"):
    h2 = dict(hint2 or HINT2)
    return [
        {"ok": True, "step_index": 0, "task_complete": False, "needs_replan": False, "prev_step_ok": None,
         "reason": "先点按钮一", "hint": HINT1},
        {"ok": True, "step_index": 1, "task_complete": False, "needs_replan": False, "prev_step_ok": True,
         "reason": "预测按钮二", "hint": h2},
        {"ok": True, "step_index": 2, "task_complete": True, "needs_replan": False, "prev_step_ok": True,
         "reason": "假设完成", "hint": None},
        {"ok": True, "step_index": 2, "task_complete": True, "needs_replan": False, "prev_step_ok": True,
         "reason": final_reason, "hint": None},
    ]


def _base_images(*, step2_after_rect=(330, 330, 470, 470)):
    img0 = make_image(color=(255, 255, 255), size=(500, 500))
    img1 = img0.copy()
    ImageDraw.Draw(img1).rectangle((20, 20, 80, 80), fill=(0, 0, 0))  # step1 change outside step2 target patch
    img2 = img1.copy()
    ImageDraw.Draw(img2).rectangle(step2_after_rect, fill=(0, 0, 0))
    return img0, img1, img2


def _standard_runner(tmp_path, *, coord_enabled=True, execution=None, executor=None, planner=None,
                     predictor=None, capture=None, cfg=None, plan=None):
    img0, img1, img2 = _base_images()
    planner = planner or _Planner(plan=plan)
    predictor = predictor or _Predictor(_predictor_replies())
    execution = execution or _Execution([dict(STEP1_REPLY), dict(COORD_REPLY)])
    executor = executor or _Executor()
    capture = capture or _SeqCapture([_screen_obs(img0, phase="initial"),
                                      _screen_obs(img1, phase="after"),
                                      _screen_obs(img2, phase="after")])
    cfg = cfg or _cfg(tmp_path, coord_enabled=coord_enabled)
    events = []
    runner = HintPipelineRunner(cfg, planner=planner, executor=executor, safety=_Safety(),
                                on_event=lambda k, d: events.append((k, d)), runs_dir=str(tmp_path),
                                predictor_client=predictor, execution_client=execution,
                                capture_fn=capture)
    return runner, events, execution, executor, predictor, planner, capture


def _notes(events):
    return "\n".join(str(d.get("text", "")) for k, d in events if k == "note")


def test_coord_prefetch_default_disabled_makes_no_extra_requests(tmp_path):
    cfg = _cfg(tmp_path, coord_enabled=None)  # no coord_prefetch override -> default false
    assert cp.CoordPrefetchConfig.from_cfg(cfg).enabled is False
    runner, events, execution, executor, predictor, planner, capture = _standard_runner(
        tmp_path, coord_enabled=None, cfg=cfg, execution=_Execution([dict(STEP1_REPLY), dict(SYNC2_REPLY)]))
    result = runner.run("点击两个按钮")
    assert result.status == "SUCCESS"
    # only the two synchronous execution calls (step1 + step2); no background coord prefetch call
    assert [c["target"] for c in execution.calls] == ["按钮一", "按钮二"]
    assert runner.timings["execution_calls"] == 2 and runner.timings["execution_ms"] >= 0
    assert runner.timings["coord_prefetch_calls"] == 0 and runner.timings["coord_prefetch_hits"] == 0
    assert runner.timings["coord_prefetch_misses"] == 0 and runner.timings["coord_prefetch_ms"] == 0
    assert len(executor.clicks) == 2
    assert "[coord-prefetch]" not in _notes(events)


def test_coord_prefetch_success_hit_reuses_coords_without_sync_execute(tmp_path):
    runner, events, execution, executor, predictor, planner, capture = _standard_runner(tmp_path, coord_enabled=True)
    result = runner.run("点击两个按钮")
    assert result.status == "SUCCESS"
    # call0 = step1 synchronous execute; call1 = background coord prefetch using the OLD pre-action screenshot
    assert [c["target"] for c in execution.calls] == ["按钮一", "按钮二"]
    assert execution.calls[1]["image_pil"] is not None
    assert execution.calls[1]["previous_attempts"] == []
    # old screenshot is img0 (step1 action black rect at 20,20 is not in the coord prefetch source screenshot)
    assert execution.calls[1]["image_pil"].getpixel((20, 20)) == (255, 255, 255)
    # step2 attempt 1 did NOT call execution.execute synchronously (only one 按钮二 call = background prefetch)
    assert [c["target"] for c in execution.calls].count("按钮二") == 1
    assert runner.timings["execution_calls"] == 1  # only step1 synchronous call waited
    assert runner.timings["coord_prefetch_calls"] == 1
    assert runner.timings["coord_prefetch_hits"] == 1
    assert runner.timings["coord_prefetch_misses"] == 0
    assert runner.timings["coord_prefetch_validation_failures"] == 0
    assert runner.timings["coord_prefetch_cancelled"] == 0
    assert runner.timings["coord_prefetch_ms"] >= 0
    # actual step2 action still went through _perform_hint -> executor/Safety path with prefetched point
    assert len(executor.clicks) == 2
    assert [float(v) for v in executor.clicks[1]["point"]] == pytest.approx([800.0, 800.0])
    notes = _notes(events)
    assert "[coord-prefetch] 已发出下一步坐标预取" in notes
    assert "[coord-prefetch] 命中：新截图校验通过" in notes
    assert "跳过本轮同步执行 API" in notes
    # trace: prefetch validation result + marked prefetched execution; finish breakdown includes stats
    run_dir = Path(result.trace_dir)
    pf = json.loads((run_dir / "step_002_coord_prefetch.json").read_text())
    assert pf["decision"] == "hit" and pf["result"]["point_norm"] == [800.0, 800.0]
    assert pf["patch_similarity"] >= 0.99 and pf["latency_ms"] >= 0
    ex = json.loads((run_dir / "step_002_try1_execution.json").read_text())
    assert ex.get("coord_prefetched") is True and ex["point_norm"] == [800.0, 800.0]
    timings = json.loads((run_dir / "timings.json").read_text())
    assert timings["coord_prefetch_hits"] == 1 and timings["coord_prefetch_calls"] == 1
    assert "coord_prefetch=" in notes and "hit=1" in notes


def test_coord_prefetch_not_ready_does_not_wait_and_cancels_background_task(tmp_path):
    img0, img1, img2 = _base_images()
    execution = _SlowCoordExecution(dict(STEP1_REPLY), dict(SYNC2_REPLY))
    runner, events, execution, executor, predictor, planner, capture = _standard_runner(
        tmp_path, coord_enabled=True, execution=execution)
    t0 = time.perf_counter()
    result = runner.run("点击两个按钮")
    elapsed = time.perf_counter() - t0
    assert result.status == "SUCCESS"
    assert elapsed < 3.0  # background task slept 10s but was never awaited on critical path
    assert execution.cancelled == 1
    assert [c["target"] for c in execution.calls] == ["按钮一", "按钮二", "按钮二"]
    # fallback synchronous call for step2 happened immediately after cancellation
    assert execution.calls[2]["previous_attempts"] == []
    assert [float(v) for v in executor.clicks[1]["point"]] == pytest.approx([700.0, 700.0])
    assert runner.timings["coord_prefetch_calls"] == 1
    assert runner.timings["coord_prefetch_hits"] == 0
    assert runner.timings["coord_prefetch_misses"] == 1
    assert runner.timings["coord_prefetch_cancelled"] == 1
    assert runner.timings["coord_prefetch_validation_failures"] == 0
    assert runner.timings["execution_calls"] == 2
    assert runner.timings["prefetch_hits"] == 1  # Predictor prefetch still completed/reused immediately
    notes = _notes(events)
    assert "[coord-prefetch] 未就绪（后台定位尚未完成）" in notes


@pytest.mark.parametrize("mode", ["confidence", "window_id", "app_bundle", "bounds", "patch"])
def test_coord_prefetch_validation_failure_falls_back_to_sync_api(tmp_path, mode):
    img0, img1, img2 = _base_images()
    coord_reply = dict(COORD_REPLY)
    obs1_kwargs = {}
    if mode == "confidence":
        coord_reply["confidence"] = 0.2
    elif mode == "window_id":
        obs1_kwargs["window_id"] = 2
    elif mode == "app_bundle":
        obs1_kwargs["bundle"] = "com.example.other"
    elif mode == "bounds":
        obs1_kwargs["bounds"] = (0, 50, 1000, 1000)
    elif mode == "patch":
        ImageDraw.Draw(img1).rectangle((330, 330, 470, 470), fill=(0, 0, 0))
        img2 = img1.copy()
        ImageDraw.Draw(img2).rectangle((335, 335, 365, 365), fill=(255, 255, 255))
    capture = _SeqCapture([
        _screen_obs(img0, phase="initial"),
        _screen_obs(img1, phase="after", **obs1_kwargs),
        _screen_obs(img2, phase="after", **obs1_kwargs),
    ])
    execution = _Execution([dict(STEP1_REPLY), coord_reply, dict(SYNC2_REPLY)])
    runner, events, execution, executor, predictor, planner, capture = _standard_runner(
        tmp_path, coord_enabled=True, execution=execution, capture=capture)
    result = runner.run("点击两个按钮")
    assert result.status == "SUCCESS"
    # background call (button2) + sync fallback (button2) both present; prefetched point 800,800 was NOT used
    assert [c["target"] for c in execution.calls] == ["按钮一", "按钮二", "按钮二"]
    assert len(executor.clicks) == 2
    assert [float(v) for v in executor.clicks[1]["point"]] == pytest.approx([700.0, 700.0])
    assert runner.timings["coord_prefetch_calls"] == 1
    assert runner.timings["coord_prefetch_hits"] == 0
    assert runner.timings["coord_prefetch_misses"] == 1
    assert runner.timings["coord_prefetch_validation_failures"] == 1
    assert runner.timings["execution_calls"] == 2
    notes = _notes(events)
    assert "[coord-prefetch] 校验失败" in notes
    run_dir = Path(result.trace_dir)
    pf = json.loads((run_dir / "step_002_coord_prefetch.json").read_text())
    assert pf["decision"] == "miss" and pf["reason"]
    ex = json.loads((run_dir / "step_002_try1_execution.json").read_text())
    assert not ex.get("coord_prefetched")


def test_coord_prefetch_failure_retry_never_reuses_stale_coords(tmp_path):
    img0, img1, img2 = _base_images(step2_after_rect=(285, 285, 315, 315))
    # attempt1 after screenshot == step1 image (no change -> UNCHANGED); attempt2 changes ROI around [600,600]
    capture = _SeqCapture([
        _screen_obs(img0, phase="initial"),
        _screen_obs(img1, phase="after"),         # step1 after
        _screen_obs(img1, phase="after"),         # step2 attempt1 after -> UNCHANGED
        _screen_obs(img2, phase="after"),         # step2 attempt2 after -> CHANGED
    ])
    retry_reply = {"ok": True, "status": "action", "action": "click", "point_norm": [600.0, 600.0],
                   "bbox_norm": [560.0, 560.0, 80.0, 80.0], "confidence": 0.9, "reason": "重试按钮二"}
    execution = _Execution([dict(STEP1_REPLY), dict(COORD_REPLY), retry_reply])
    cfg = _cfg(tmp_path, coord_enabled=True, hint_pipeline__max_attempts=2)
    runner, events, execution, executor, predictor, planner, capture = _standard_runner(
        tmp_path, coord_enabled=True, execution=execution, capture=capture, cfg=cfg)
    result = runner.run("点击两个按钮")
    assert result.status == "SUCCESS"
    # attempt1 used prefetched point 800,800; attempt2 re-queried sync Execution API with previous_attempts
    assert [float(v) for v in executor.clicks[1]["point"]] == pytest.approx([800.0, 800.0])
    assert [float(v) for v in executor.clicks[2]["point"]] == pytest.approx([600.0, 600.0])
    retry_calls = [c for c in execution.calls if c["target"] == "按钮二"]
    assert len(retry_calls) == 2  # background prefetch + retry sync (attempt1 hit skipped sync)
    assert retry_calls[0]["previous_attempts"] == []
    assert len(retry_calls[1]["previous_attempts"]) == 1
    assert retry_calls[1]["previous_attempts"][0]["attempt"] == 1
    assert retry_calls[1]["image_pil"].getpixel((20, 20)) == (0, 0, 0)  # fresh post-step1 screenshot
    assert runner.timings["coord_prefetch_hits"] == 1
    assert runner.timings["execution_calls"] == 2  # step1 sync + step2 retry sync


def test_coord_prefetch_not_launched_for_non_point_action(tmp_path):
    img0 = make_image(color=(255, 255, 255), size=(500, 500))
    img1 = img0.copy()
    ImageDraw.Draw(img1).rectangle((20, 20, 80, 80), fill=(0, 0, 0))
    img2 = img1.copy()
    ImageDraw.Draw(img2).rectangle((150, 150, 220, 220), fill=(0, 0, 0))
    plan = Plan(goal="点击后回车", steps=[
        PlanStep(1, "点击按钮一", action_hint="click"),
        PlanStep(2, "按回车确认", action_hint="key"),
    ], done_rule={})
    hint2 = {"action": "key", "target": "确认", "keys": "return", "confidence": 0.9}
    predictor = _Predictor(_predictor_replies(hint2))
    execution = _Execution([dict(STEP1_REPLY)])
    executor = _Executor()
    capture = _SeqCapture([_screen_obs(img0, phase="initial"), _screen_obs(img1, phase="after"),
                           _screen_obs(img2, phase="after")])
    cfg = _cfg(tmp_path, coord_enabled=True)
    runner = HintPipelineRunner(cfg, planner=_Planner(plan), executor=executor, safety=_Safety(),
                                runs_dir=str(tmp_path), predictor_client=predictor, execution_client=execution,
                                capture_fn=capture)
    result = runner.run("点击后回车")
    assert result.status == "SUCCESS"
    assert execution.calls == [] or all(c["target"] == "按钮一" for c in execution.calls)
    assert [c["target"] for c in execution.calls] == ["按钮一"]
    assert executor.keys == ["return"]
    assert runner.timings["coord_prefetch_calls"] == 0 and runner.timings["coord_prefetch_hits"] == 0
    assert runner.timings["coord_prefetch_ms"] == 0


def test_coord_prefetch_context_state_validation_and_local_patch():
    img0 = make_image(color=(255, 255, 255), size=(500, 500))
    img1 = img0.copy()
    ImageDraw.Draw(img1).rectangle((5, 5, 20, 20), fill=(0, 0, 0))  # unrelated distant change
    obs0 = _screen_obs(img0, phase="before")
    obs1 = _screen_obs(img1, phase="after")

    class _DoneTask:
        def done(self):
            return True

        def cancelled(self):
            return False

    cfg = cp.CoordPrefetchConfig(enabled=True, min_confidence=0.6, patch_similarity_threshold=0.92)
    hint = {"action": "click", "target": "按钮二", "confidence": 0.9}
    res = {"ok": True, "status": "action", "action": "click", "point_norm": [800.0, 800.0],
           "bbox_norm": [760.0, 760.0, 80.0, 80.0], "confidence": 0.9}
    state = cp.CoordPrefetchState(
        plan_sig="plan-1", plan_version=0, parent_cursor=0, target_cursor=1, target_step_no=2,
        hint_sig=_hint_sig(hint), action="click", branch="success", target="按钮二",
        source_snapshot=cp.obs_snapshot(obs0), source_hash=cp.screenshot_hash(img0),
        source_screenshot=img0, launched_at=time.perf_counter(), task=_DoneTask(), result=res,
    )
    kw = dict(new_obs=obs1, hint=hint, action="click", cursor=1, step_no=2,
              plan_sig="plan-1", plan_version=0, cfg=cfg)
    ok = cp.validate_prefetch_state(state, **kw)
    assert ok["ok"] and ok["kind"] == "hit" and ok["patch_similarity"] == pytest.approx(1.0, abs=1e-4)

    # context drift protections: plan/cursor/step/hint/action changes never reuse old coords
    assert cp.validate_prefetch_state(state, **{**kw, "plan_sig": "plan-2"})["kind"] == "context_mismatch"
    assert cp.validate_prefetch_state(state, **{**kw, "plan_version": 1})["kind"] == "context_mismatch"
    assert cp.validate_prefetch_state(state, **{**kw, "cursor": 0})["kind"] == "context_mismatch"
    assert cp.validate_prefetch_state(state, **{**kw, "step_no": 1})["kind"] == "context_mismatch"
    other_hint = dict(hint, target="另一个按钮")
    assert cp.validate_prefetch_state(state, **{**kw, "hint": other_hint})["kind"] == "context_mismatch"
    state.action = "type"
    assert cp.validate_prefetch_state(state, **kw)["kind"] == "context_mismatch"
    state.action = "click"

    # result validation: low confidence / bad coords / wrong action / window change / size change / local patch
    for bad_res, reason_sub in [
        ({**res, "confidence": 0.2}, "confidence_below_threshold"),
        ({**res, "point_norm": [1500.0, 10.0]}, "point_out_of_range"),
        ({**res, "action": "type"}, "result_action_mismatch"),
        ({**res, "ok": False, "reason": "nope"}, "result_not_ok"),
    ]:
        state.result = bad_res
        out = cp.validate_prefetch_state(state, **kw)
        assert not out["ok"] and out["kind"] == "validation_failure" and reason_sub in out["reason"]
    state.result = res

    obs_new_win = _screen_obs(img1, phase="after", window_id=9)
    out = cp.validate_prefetch_state(state, **{**kw, "new_obs": obs_new_win})
    assert not out["ok"] and out["kind"] == "validation_failure" and "window_id_changed" in out["reason"]
    obs_new_bundle = _screen_obs(img1, phase="after", bundle="com.example.other")
    out = cp.validate_prefetch_state(state, **{**kw, "new_obs": obs_new_bundle})
    assert not out["ok"] and "app_bundle_changed" in out["reason"]
    obs_new_bounds = _screen_obs(img1, phase="after", bounds=(0, 40, 1000, 1000))
    out = cp.validate_prefetch_state(state, **{**kw, "new_obs": obs_new_bounds})
    assert not out["ok"] and "window_bounds_changed" in out["reason"]
    obs_new_size = _screen_obs(make_image(color=(255, 255, 255), size=(400, 400)), phase="after")
    out = cp.validate_prefetch_state(state, **{**kw, "new_obs": obs_new_size})
    assert not out["ok"] and "screenshot_size_changed" in out["reason"]
    img_changed = img0.copy()
    ImageDraw.Draw(img_changed).rectangle((340, 340, 460, 460), fill=(0, 0, 0))
    out = cp.validate_prefetch_state(state, **{**kw, "new_obs": _screen_obs(img_changed, phase="after")})
    assert not out["ok"] and out["kind"] == "validation_failure" and "patch_similarity_below_threshold" in out["reason"]

    # require_same_window=false still enforces size + local patch but skips window identity check
    cfg2 = cp.CoordPrefetchConfig(enabled=True, require_same_window=False)
    out = cp.validate_prefetch_state(state, **{**kw, "new_obs": obs_new_win, "cfg": cfg2})
    assert out["ok"] and out["kind"] == "hit"


def test_coord_prefetch_background_uses_only_pure_execution_api_and_safety_still_blocks(tmp_path, monkeypatch):
    from mcuaagent.exec import executor as executor_mod
    from mcuaagent.exec.executor import ActionExecutor
    from mcuaagent.safety.guard import SafetyGuard

    img0, img1, img2 = _base_images(step2_after_rect=(330, 330, 470, 470))
    hint2 = {"action": "click", "target": "删除全部按钮", "confidence": 0.9}
    plan = Plan(goal="删除全部后完成", steps=[
        PlanStep(1, "点击按钮一", action_hint="click"),
        PlanStep(2, "点击删除全部按钮", action_hint="click"),
    ], done_rule={})
    predictor = _Predictor(_predictor_replies(hint2))
    execution = _Execution([dict(STEP1_REPLY), dict(COORD_REPLY)])  # coord prefetch uses call1
    cfg = _cfg(tmp_path, coord_enabled=True, hint_pipeline__max_hints=2)
    guard = SafetyGuard(cfg)
    real_executor = ActionExecutor(cfg, guard)

    # Capture what the real ActionExecutor does without touching OS APIs.
    mouse_clicks = []
    monkeypatch.setattr(executor_mod.windows, "screen_rect", lambda idx: Rect(0, 0, 1000, 1000))
    monkeypatch.setattr(executor_mod.windows, "frontmost_app", lambda: {"pid": 100})
    monkeypatch.setattr(executor_mod.windows, "hit_test_window_at",
                        lambda x, y: make_window(window_id=1, pid=100, title="测试窗口", owner="WPS Office",
                                                 bounds=(0, 0, 1000, 1000)))
    monkeypatch.setattr(executor_mod.apps, "raise_window", lambda pid, win: True)
    monkeypatch.setattr(executor_mod.apps, "dock_pid", lambda: 0)
    monkeypatch.setattr(executor_mod.mac_input, "mouse_click",
                        lambda x, y, button="left", clicks=1: mouse_clicks.append((x, y)))
    monkeypatch.setattr(executor_mod.time, "sleep", lambda s: None)
    wrapper = _wrap_record(real_executor.click_candidate)
    monkeypatch.setattr(real_executor, "click_candidate", wrapper)

    capture = _SeqCapture([_screen_obs(img0, phase="initial"), _screen_obs(img1, phase="after"),
                           _screen_obs(img2, phase="after")])
    events = []
    runner = HintPipelineRunner(cfg, planner=_Planner(plan), executor=real_executor, safety=guard,
                                on_event=lambda k, d: events.append((k, d)), runs_dir=str(tmp_path),
                                predictor_client=predictor, execution_client=execution, capture_fn=capture)
    runner.run("删除全部后完成")
    # Coordinate prefetch only called Execution API; the real action still went through ActionExecutor+SafetyGuard.
    assert runner.timings["coord_prefetch_calls"] == 1 and runner.timings["coord_prefetch_hits"] == 1
    assert len(wrapper.calls) == 2
    assert [float(v) for v in wrapper.calls[1]["candidate"].point_norm] == pytest.approx([800.0, 800.0])
    assert wrapper.last_result is not None and wrapper.last_result.result == "blocked"
    assert wrapper.last_result.safety_decision == "block"
    assert "删除" in (wrapper.last_result.safety_rule or "") or "danger" in (wrapper.last_result.safety_rule or "")
    # Step1 allowed click posted; step2 prefetched coordinate was blocked before any mouse event.
    assert mouse_clicks == [(100.0, 100.0)]
    assert all(x != 800.0 and y != 800.0 for x, y in mouse_clicks)
    assert runner.timings["attempts"] >= 2


def _wrap_record(fn):
    calls = []

    def wrapper(candidate, obs, step=None, plan=None, action_type="click"):
        calls.append({"candidate": candidate, "step": step})
        res = fn(candidate, obs, step, plan, action_type=action_type)
        wrapper.calls = calls
        wrapper.last_result = res
        return res

    wrapper.calls = calls
    wrapper.last_result = None
    return wrapper


def test_coord_prefetch_cancelled_when_current_action_fails(tmp_path):
    img0 = make_image(color=(255, 255, 255), size=(500, 500))
    capture = _SeqCapture([_screen_obs(img0, phase="initial"), _screen_obs(img0, phase="after")])
    predictor = _Predictor([
        {"ok": True, "step_index": 0, "task_complete": False, "needs_replan": False, "prev_step_ok": None,
         "reason": "先点按钮一", "hint": HINT1},
        {"ok": True, "step_index": 1, "task_complete": False, "needs_replan": False, "prev_step_ok": True,
         "reason": "预取按钮二", "hint": HINT2},
        {"ok": True, "step_index": 0, "task_complete": False, "needs_replan": True, "prev_step_ok": False,
         "reason": "动作未生效，需重规划", "hint": None},
    ])
    execution = _Execution([dict(STEP1_REPLY), dict(COORD_REPLY)])
    planner = _Planner(replan_plan=None)
    runner, events, execution, executor, predictor, planner, capture = _standard_runner(
        tmp_path, coord_enabled=True, execution=execution, predictor=predictor, planner=planner, capture=capture)
    result = runner.run("点击两个按钮")
    assert result.status == "FAILED" and result.attribution == "PLAN_WRONG"
    # coord prefetch was launched in background, then discarded/cancelled when step1 failed
    assert runner.timings["coord_prefetch_calls"] == 1
    assert runner.timings["coord_prefetch_cancelled"] == 1
    assert runner.timings["coord_prefetch_hits"] == 0
    assert len(executor.clicks) == 1  # only step1 attempted; no action taken from stale prefetched step2 coords
    run_dir = Path(result.trace_dir)
    pf = json.loads((run_dir / "step_002_coord_prefetch.json").read_text())
    assert pf["decision"] == "cancelled" and "prefetch_cancelled" in pf["reason"]
    timings = json.loads((run_dir / "timings.json").read_text())
    assert timings["coord_prefetch_cancelled"] == 1
