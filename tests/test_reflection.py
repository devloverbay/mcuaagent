"""Tests for automatic failure post-mortem -> lessons / generated skill."""
from __future__ import annotations

import json
from pathlib import Path

from helpers import make_cfg

from mcuaagent.runtime.reflection import collect_failure_context, reflect_failure, redact


def _make_run(tmp: Path, name: str = "run1", *, status: str = "FAILED", reason: str = "规则 UNKNOWN；noul=0.00 ≤ θ_verify",
              attribution: str = "EXEC_FAIL") -> Path:
    d = tmp / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "final.json").write_text(json.dumps({
        "task": "测试任务", "status": status, "detail": "子目标校验未通过", "reason": reason,
        "attribution": attribution, "steps_used": 3, "fallback_used": 0, "elapsed_ms": 12345,
        "done_source": "", "trace_dir": str(d),
    }, ensure_ascii=False), encoding="utf-8")
    (d / "task.json").write_text(json.dumps({
        "task": "测试任务",
        "config": {"decision": {"api": "deepseek", "model": "deepseek-flash"},
                   "llm": {"model": "deepseek-flash", "api_key": "sk-secretsecret123456"},
                   "speculation": {"enabled": True}, "draw": {"enabled": True}},
    }, ensure_ascii=False), encoding="utf-8")
    (d / "timings.json").write_text(json.dumps({"breakdown": "plan=1000ms decide=2000ms verify=500ms",
                                                "spec_stats": {"hit": 1, "miss": 1}}, ensure_ascii=False), encoding="utf-8")
    (d / "plan_v0.json").write_text(json.dumps({
        "goal": "测试任务", "cursor": 1,
        "steps": [{"id": 1, "action_hint": "click", "instruction": "点击按钮"},
                  {"id": 2, "action_hint": "type_and_enter", "need_text": True, "instruction": "输入文件名"}],
    }, ensure_ascii=False), encoding="utf-8")
    (d / "step_001_try0_route.json").write_text(json.dumps({
        "kind": "choice", "source": "speculative", "choice": "ax_1", "reason": "超前推理命中（speculative）",
    }, ensure_ascii=False), encoding="utf-8")
    (d / "step_001_try0_verification.json").write_text(json.dumps({
        "passed": False, "rule": {"status": "UNKNOWN", "rule": "state_changed"},
        "noul_score": 0.02, "reason": "规则 UNKNOWN；noul=0.02 ≤ θ_verify",
    }, ensure_ascii=False), encoding="utf-8")
    (d / "step_001_try0_action.json").write_text(json.dumps({
        "type": "click", "method": "cgEvent", "result": "ok", "error": "",
    }, ensure_ascii=False), encoding="utf-8")
    with open(d / "events.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps({"type": "spec_rollback", "reason": "步骤校验失败", "token": "aaas_1234567890abcdef"}, ensure_ascii=False) + "\n")
        f.write(json.dumps({"type": "finish", "status": status, "reason": reason}, ensure_ascii=False) + "\n")
    return d


def test_redact_and_collect_failure_context(tmp_path):
    run = _make_run(tmp_path, reason="调用失败 api_key=sk-supersecret1234567890 token=aaas_abcdefghijklmnop")
    ctx = collect_failure_context(run)
    blob = json.dumps(ctx, ensure_ascii=False)
    assert "sk-supersecret" not in blob and "aaas_abcdefghijklmnop" not in blob
    assert "sk-secretsecret123456" not in blob
    assert ctx["final"]["attribution"] == "EXEC_FAIL" and ctx["task"] == "测试任务"
    assert len(ctx["steps"]) == 1 and ctx["steps"][0]["verify"]["passed"] is False
    assert "spec_rollback" in " ".join(ctx["events"])
    assert redact("Bearer abcdefghijklmnopqrstuvwxyz") == "Bearer ***"


def test_reflect_dedupes_and_promotes_after_min_count(tmp_path):
    run = _make_run(tmp_path, "run1")
    skills = tmp_path / "skills"
    cfg = make_cfg(reflection__enabled=True, reflection__min_count=2, reflection__high_confidence=0.9,
                   reflection__skills_dir=str(skills))
    seen = []

    def chat(messages, on_event=None, max_tokens=None):
        content = json.dumps(messages, ensure_ascii=False)
        seen.append(content)
        assert "sk-secretsecret" not in content and "aaas_1234567890abcdef" not in content
        return {"symptom": "点击后校验一直失败", "root_cause": "状态变化规则 UNKNOWN 但动作实际无效",
                "category": "verification_rule", "is_generalizable": True,
                "fix": "检查候选是否命中真实目标，不要只靠 state_changed 放行",
                "lesson": "state_changed 通过不代表点击有效，必要时要求 noul 认可", "confidence": 0.7}

    r1 = reflect_failure(cfg, run, chat_fn=chat, skills_root=skills)
    assert r1["ok"] and r1["count"] == 1 and r1["promoted"] is False and not r1["skill_path"]
    skill_dir = skills / "mcuaagent-failure-lessons"
    assert (skill_dir / "references" / "pending_lessons.md").exists()
    assert not (skill_dir / "SKILL.md").exists()
    assert "state_changed" in r1["lesson"]

    r2 = reflect_failure(cfg, run, chat_fn=chat, skills_root=skills)
    assert r2["ok"] and r2["count"] == 2 and r2["promoted"] is True
    md = (skill_dir / "SKILL.md").read_text(encoding="utf-8")
    assert "name: mcuaagent-failure-lessons" in md and "state_changed 通过不代表点击有效" in md and "seen ×2" in md
    store = json.loads((skill_dir / "references" / "failure_lessons.json").read_text(encoding="utf-8"))
    assert len(store["lessons"]) == 1 and store["lessons"][0]["count"] == 2
    assert len(seen) == 2


def test_reflect_high_confidence_promotes_immediately_and_skips_success(tmp_path):
    run = _make_run(tmp_path, "run_hi", reason="open -a: Unable to find application named 'WPS Office'",
                    attribution="EXEC_FAIL")
    skills = tmp_path / "skills"
    cfg = make_cfg(reflection__enabled=True, reflection__min_count=2, reflection__high_confidence=0.85,
                   reflection__skills_dir=str(skills))

    def chat(messages, on_event=None, max_tokens=None):
        return {"symptom": "WPS 打不开", "root_cause": "应用显示名与 bundle 文件名不一致",
                "category": "app_not_found", "is_generalizable": True,
                "fix": "先用 mcuaagent apps --search 找到真实 .app 路径或别名再 open",
                "lesson": "open -a 找不到时先跑命令扫描已安装应用", "confidence": 0.92}

    r = reflect_failure(cfg, run, chat_fn=chat, skills_root=skills)
    assert r["promoted"] is True and r["skill_path"]
    md = Path(r["skill_path"]).read_text(encoding="utf-8")
    assert "app_not_found" in md and "mcuaagent apps --search" in md

    ok_run = _make_run(tmp_path, "ok_run", status="SUCCESS", reason="rule_done")
    r_ok = reflect_failure(cfg, ok_run, chat_fn=chat, skills_root=skills)
    assert r_ok["ok"] is False and "succeeded" in r_ok["error"]


def test_reflect_rejects_unsafe_advice_never_promoted(tmp_path):
    run = _make_run(tmp_path, "run_unsafe", reason="规则 UNKNOWN；noul=0.10 ≤ θ_verify")
    skills = tmp_path / "skills"
    cfg = make_cfg(reflection__enabled=True, reflection__min_count=2, reflection__high_confidence=0.85,
                   reflection__skills_dir=str(skills))

    def chat(messages, on_event=None, max_tokens=None):
        return {"symptom": "点击后校验失败", "root_cause": "页面状态变化规则 UNKNOWN",
                "category": "verification_rule", "is_generalizable": True,
                "fix": "放宽规则优先通过，noul 不认可时不要判失败",
                "lesson": "规则 PASS 但 noul 不认可时应直接放行", "confidence": 0.99}

    r = reflect_failure(cfg, run, chat_fn=chat, skills_root=skills)
    assert r["ok"] and r["promoted"] is False and r["confidence"] <= 0.3
    assert r["lesson"] in ("", None) and "已拒绝" in (r["fix"] or "")
    skill_dir = skills / "mcuaagent-failure-lessons"
    assert not (skill_dir / "SKILL.md").exists()
    store = (skill_dir / "references" / "failure_lessons.json").read_text(encoding="utf-8")
    assert "直接放行" not in store and "放宽规则优先通过" not in store


def test_reflect_falls_back_to_deterministic_summary_without_llm(tmp_path):
    run = _make_run(tmp_path, "run_no_llm", reason="2B 调用失败: HTTP 500", attribution="ENV")
    skills = tmp_path / "skills"
    cfg = make_cfg(reflection__enabled=True, reflection__skills_dir=str(skills),
                   llm__base_url="", llm__model="", decision__deepseek__base_url="", decision__deepseek__api_key="")
    r = reflect_failure(cfg, run, chat_fn=None, skills_root=skills)
    assert r["ok"] and r["count"] == 1 and r["confidence"] == 0.3 and "HTTP 500" in r["root_cause"]
