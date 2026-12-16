import json
import time

from helpers import make_cfg, make_image, make_obs

from mcuaagent.models import ActionResult, RuleResult, TaskResult, VerificationResult
from mcuaagent.runtime.trace import TraceWriter
from mcuaagent.verify.attributor import FailureAttributor


def test_attribution_labels():
    a = FailureAttributor()
    assert a.attribute(action=None) == "PLAN_WRONG"
    assert a.attribute(action=ActionResult(result="blocked")) == "SAFETY_BLOCKED"
    assert a.attribute(action=ActionResult(result="failed", error="occluded_by:Safari")) == "EXEC_FAIL"
    assert a.attribute(action=ActionResult(result="failed", error="window_not_found（窗口可能已关闭）")) == "OBS_PERMISSION"
    assert a.attribute(action=ActionResult(result="failed", error="无辅助功能权限")) == "OBS_PERMISSION"
    assert a.attribute(action=ActionResult(result="failed", error="window_bounds_changed")) == "EXEC_FAIL"
    assert a.attribute(action=ActionResult(result="failed", error="mystery")) == "EXEC_FAIL"
    ok = ActionResult(result="ok")

    def vr(rule_status, passed):
        rule = RuleResult(status=rule_status)
        return VerificationResult(rule=rule, passed=passed)

    assert a.attribute(action=ok, verification=vr("FAIL", False)) == "EXEC_FAIL"
    assert a.attribute(action=ok, verification=vr("UNKNOWN", False)) == "EXEC_FAIL"
    assert a.attribute(action=ok, verification=vr("PASS", False), rule_result=RuleResult(status="PASS")) == "VERIFY_WRONG"
    assert a.attribute(action=ok, verification=vr("FAIL", False), route_source="llm_pick") == "EXEC_FAIL"


def test_trace_writer_layout_and_secret_masking(tmp_path):
    cfg = make_cfg(decision__api_key="super-secret-key", llm__api_key="llm-secret")
    t = TraceWriter(str(tmp_path), "给张三 发消息/说我到了", cfg)
    assert t.dir.exists() and t.dir.name.endswith("给张三_发消息_说我到了")
    meta = json.loads((t.dir / "task.json").read_text(encoding="utf-8"))
    assert meta["task"] == "给张三 发消息/说我到了"
    assert meta["config"]["decision"]["api_key"] == "***" and meta["config"]["llm"]["api_key"] == "***"
    assert "super-secret-key" not in (t.dir / "task.json").read_text(encoding="utf-8")

    obs = make_obs(title="首页")
    obs.screenshot = make_image()
    t.save_image("step_001_before.png", obs.screenshot)
    t.save_obs("step_001_before_obs.json", obs, image_name="step_001_before.png")
    d = json.loads((t.dir / "step_001_before_obs.json").read_text(encoding="utf-8"))
    assert d["screenshot_path"] == "step_001_before.png" and d["window"]["title"] == "首页"
    assert d["ax"]["node_count"] == len(obs.ax.nodes)

    # non-serializable objects are stringified rather than raising
    t.save_json("weird.json", {"obj": object(), "set": {1, 2}})
    assert (t.dir / "weird.json").exists()

    res = TaskResult(task=obs.phase, status="FAILED", reason="x", attribution="EXEC_FAIL", steps_used=2)
    res.finished_at = time.time()
    t.finish(res)
    final = json.loads((t.dir / "final.json").read_text(encoding="utf-8"))
    assert final["status"] == "FAILED" and final["attribution"] == "EXEC_FAIL"
    events = [json.loads(line) for line in (t.dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert events[0]["type"] == "start" and events[-1]["type"] == "finish"

    # same task within the same second gets a unique directory
    t2 = TraceWriter(str(tmp_path), "给张三 发消息/说我到了", cfg)
    assert t2.dir != t.dir
