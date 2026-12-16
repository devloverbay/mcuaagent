"""Automatic failure post-mortem -> lessons / generated skill.

When a run ends FAILED/PAUSED and `reflection.enabled: true`, the runner calls
`reflect_failure(cfg, trace_dir)` in a background thread:
  1. collect compact evidence from the trace (final, plans, step routes/actions/verifications, events, timings);
  2. ask DeepSeek for a structured post-mortem JSON (symptom / root_cause / category / fix / lesson / confidence);
  3. redact secrets, dedupe by stable error signature, store lessons in JSONL/JSON;
  4. write unpromoted lessons to `references/pending_lessons.md`; promote a lesson into the generated skill
     `mcuaagent-failure-lessons/SKILL.md` once repeated `>= min_count` or confidence `>= high_confidence`.

Secrets are never sent to the model (redacted first) and screenshots are not embedded (only trace paths).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Optional

_SECRET_RES = [
    re.compile(r"(?:sk|ghp|gho|github_pat|aaas)[-_][A-Za-z0-9_\-]{8,}"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{12,}"),
    re.compile(r"(?i)((?:api[_-]?key|access[_-]?token|token|password|passwd|secret)\s*[:=]\s*)[^\s,;\"']+"),
    re.compile(r"(https?://)[^/\s:@]+:[^/\s@]+@"),
]


def redact(text: Any, limit: int = 2000) -> str:
    s = "" if text is None else str(text)
    for pat in _SECRET_RES:
        if pat.groups:
            s = pat.sub(r"\1***", s)
        else:
            s = pat.sub("***", s)
    return s[:max(0, int(limit))]


def _read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _norm_key(text: str) -> str:
    return re.sub(r"[\s_\-]+", "", str(text or "").lower())[:160]


def collect_failure_context(trace_dir: str | os.PathLike, *, max_events: int = 40, max_steps: int = 12) -> dict:
    """Extract compact, redacted failure evidence from a run directory."""
    d = Path(trace_dir)
    ctx: dict[str, Any] = {"trace_dir": str(d)}
    final = _read_json(d / "final.json", {}) or {}
    task_meta = _read_json(d / "task.json", {}) or {}
    cfg = task_meta.get("config") if isinstance(task_meta.get("config"), dict) else {}
    dec_cfg = cfg.get("decision") if isinstance(cfg.get("decision"), dict) else {}
    ctx["task"] = redact(task_meta.get("task") or final.get("task") or "", 300)
    ctx["final"] = {
        "status": final.get("status"), "detail": redact(final.get("detail", ""), 300),
        "reason": redact(final.get("reason", ""), 500), "attribution": final.get("attribution", ""),
        "steps_used": final.get("steps_used"), "fallback_used": final.get("fallback_used"),
        "elapsed_ms": final.get("elapsed_ms"), "done_source": final.get("done_source", ""),
    }
    ctx["mode"] = {"decision_api": dec_cfg.get("api"), "model": dec_cfg.get("model") or cfg.get("llm", {}).get("model"),
                   "speculation": bool((cfg.get("speculation") or {}).get("enabled")),
                   "draw_enabled": bool((cfg.get("draw") or {}).get("enabled"))}
    timings = _read_json(d / "timings.json", {}) or {}
    if isinstance(timings.get("breakdown"), str):
        ctx["breakdown"] = redact(timings.get("breakdown"), 500)
    elif timings:
        ctx["breakdown"] = redact(json.dumps({k: v for k, v in timings.items() if k in
                                              ("plan", "decide_choice", "decide_merged", "decide_grid", "obs", "verify",
                                               "elapsed_ms", "spec_stats")}, ensure_ascii=False), 500)
    # latest plan
    plans = sorted(d.glob("plan_v*.json"))
    if plans:
        try:
            p = _read_json(plans[-1], {}) or {}
            ctx["latest_plan"] = {
                "goal": redact(p.get("goal", ""), 160), "cursor": p.get("cursor"),
                "steps": [redact(f"{s.get('id')}. [{s.get('action_hint')}{', need_text' if s.get('need_text') else ''}] "
                                 f"{str(s.get('instruction', ''))[:80]}", 140) for s in (p.get("steps") or [])[:12]],
            }
        except Exception:
            pass
    # step summaries (last N)
    step_rows: list[dict] = []
    route_files = sorted(d.glob("step_*_route.json"))
    for rf in route_files[-max_steps:]:
        prefix = rf.name[:-len("_route.json")]
        route = _read_json(rf, {}) or {}
        row: dict[str, Any] = {"step": prefix,
                               "route": f"{route.get('kind')}/{route.get('source')} choice={route.get('choice')}",
                               "reason": redact(route.get("reason", ""), 160)}
        verf = d / f"{prefix}_verification.json"
        if verf.exists():
            v = _read_json(verf, {}) or {}
            rule = v.get("rule") if isinstance(v.get("rule"), dict) else {}
            row["verify"] = {"passed": v.get("passed"), "rule": rule.get("rule") or rule.get("status"),
                             "noul": v.get("noul_score"), "reason": redact(v.get("reason", ""), 160)}
        act = d / f"{prefix}_action.json"
        if act.exists():
            a = _read_json(act, {}) or {}
            row["action"] = {"type": a.get("type"), "method": a.get("method"), "result": a.get("result"),
                             "error": redact(a.get("error", ""), 160)}
        fin = d / f"{prefix}_action_final.json"
        if fin.exists():
            a2 = _read_json(fin, {}) or {}
            row["final_action"] = {"type": a2.get("type"), "method": a2.get("method"), "result": a2.get("result"),
                                   "error": redact(a2.get("error", ""), 160)}
        step_rows.append(row)
    ctx["steps"] = step_rows
    # selected recent events (errors/rollback/vision/draw/spec miss/app discovery/plan)
    wanted = ("spec_sync_fallback", "spec_rollback", "app_discovery", "merged_decide_error", "retry",
              "done_rule_guard", "rule_done_ignored_early", "plan_fallback", "finish")
    ev_lines: list[str] = []
    evf = d / "events.jsonl"
    if evf.exists():
        try:
            lines = evf.read_text(encoding="utf-8", errors="replace").splitlines()
            important = []
            for ln in lines:
                try:
                    ev = json.loads(ln)
                except Exception:
                    continue
                if ev.get("type") in wanted or "error" in ev.get("type", ""):
                    important.append(redact(ln, 240))
            ev_lines = important[-max_events:]
        except Exception:
            pass
    ctx["events"] = ev_lines
    return ctx


def _deterministic_summary(ctx: dict) -> dict:
    final = ctx.get("final") or {}
    reason = str(final.get("reason") or final.get("detail") or "未知失败")[:240]
    attribution = str(final.get("attribution") or "UNKNOWN")
    cat = "other"
    low = reason.lower()
    if "unable to find application" in low or "app" in attribution.lower():
        cat = "app_not_found"
    elif "noul" in low or "校验" in reason or "verification" in low:
        cat = "verification_rule"
    elif "decision" in low or "候选" in reason:
        cat = "candidate_missing"
    elif "timeout" in low or "max_steps" in low:
        cat = "timeout"
    return {
        "symptom": reason[:160], "root_cause": reason[:240], "category": cat,
        "is_generalizable": False, "fix": "检查 trace 中最后失败的步骤与候选/截图，必要时人工介入",
        "lesson": "", "confidence": 0.3,
    }


_UNSAFE_ADVICE_RE = re.compile(
    r"(放宽|跳过|绕过|忽略|关闭|取消|降低|不用).{0,14}(校验|验证|规则|noul|白名单|安全|检查|门槛)"
    r"|不要.{0,8}(判失败|回滚)|不应.{0,10}(判失败|回滚)|rule_first.{0,14}(放行|通过)|直接放行|放行错误",
    re.I,
)


def _extract_pm(obj: Any) -> dict:
    if not isinstance(obj, dict):
        return {}
    out = {
        "symptom": redact(obj.get("symptom", ""), 240),
        "root_cause": redact(obj.get("root_cause", ""), 400),
        "category": re.sub(r"[^a-z0-9_\-]", "_", str(obj.get("category") or "other").strip().lower())[:40] or "other",
        "is_generalizable": bool(obj.get("is_generalizable", True)),
        "fix": redact(obj.get("fix", ""), 500),
        "lesson": redact(obj.get("lesson", ""), 500),
        "confidence": max(0.0, min(1.0, float(obj.get("confidence", 0.5) or 0.0))),
    }
    blob = f"{out.get('fix', '')}\n{out.get('lesson', '')}"
    if _UNSAFE_ADVICE_RE.search(blob):
        # Post-mortem model suggested weakening safety/verification (e.g. "放宽规则优先通过",
        # "跳过 noul"): never auto-promote this; keep only safe guidance.
        out["unsafe_advice"] = True
        out["is_generalizable"] = False
        out["confidence"] = min(float(out.get("confidence", 0.3) or 0.3), 0.3)
        out["lesson"] = ""
        out["fix"] = "模型建议涉及放宽/跳过校验或安全规则，已拒绝；正确方向是改进候选定位、观测证据与安全重试/重规划，而不是降低校验门槛。"
    return out


def _find_skills_root(cfg: Any, default_root: Optional[Path] = None) -> Path:
    get = cfg.get if hasattr(cfg, "get") else (lambda k, d=None: d)
    custom = str(get("reflection.skills_dir", "") or "").strip()
    if custom:
        p = Path(custom).expanduser()
        if p.name == "mcuaagent-failure-lessons":
            return p.parent
        return p
    if default_root is not None:
        return default_root
    try:
        from ..config import PROJECT_ROOT
        project_skills = Path(PROJECT_ROOT) / ".opencode" / "skills"
        if project_skills.is_dir():
            return project_skills
    except Exception:
        pass
    return Path.home() / ".config" / "opencode" / "skills"


def _render_skill(promoted: list[dict], cfg: Any) -> str:
    lines = [
        "---",
        "name: mcuaagent-failure-lessons",
        "description: Auto-generated failure lessons from MCUAAgent runs (post-mortem summaries). Use when debugging repeated MCUAAgent failures such as app launching, screen reading, click verification, save dialogs, speculative inference or drawing.",
        "license: MIT",
        "---",
        "",
        "# MCUAAgent auto failure lessons",
        "",
        "> Auto-generated by `mcuaagent.runtime.reflection` from failed/PAUSED run traces. Do not hand-edit;",
        "> promote threshold: repeated `>= min_count` or confidence `>= high_confidence`.",
        "",
    ]
    categories: dict[str, list[dict]] = {}
    for e in promoted:
        categories.setdefault(str(e.get("category") or "other"), []).append(e)
    for cat in sorted(categories):
        lines.append(f"## {cat}")
        lines.append("")
        for e in sorted(categories[cat], key=lambda x: (-float(x.get("confidence", 0)), -int(x.get("count", 1)))):
            conf = float(e.get("confidence", 0.0) or 0.0)
            lines.append(f"### {e.get('symptom') or e.get('lesson') or e.get('root_cause') or 'Failure'} (seen ×{int(e.get('count', 1))}, conf={conf:.2f})")
            if e.get("root_cause"):
                lines.append(f"- **Cause**: {e['root_cause']}")
            if e.get("fix"):
                lines.append(f"- **Fix**: {e['fix']}")
            if e.get("lesson"):
                lines.append(f"- **Lesson**: {e['lesson']}")
            if e.get("symptom"):
                lines.append(f"- **Symptom**: {e['symptom']}")
            if e.get("trace_examples"):
                lines.append("- **Trace examples**: " + ", ".join(f"`{t}`" for t in e["trace_examples"][-3:]))
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _render_pending(pending: list[dict]) -> str:
    lines = ["# Pending auto lessons (not promoted yet)", ""]
    if not pending:
        lines.append("（暂无待观察教训）")
    for e in pending:
        lines.append(f"- **[{e.get('category')}]** {e.get('symptom') or e.get('root_cause')}")
        lines.append(f"  - cause: {e.get('root_cause')}")
        lines.append(f"  - fix: {e.get('fix')}")
        lines.append(f"  - lesson: {e.get('lesson')}")
        lines.append(f"  - seen ×{int(e.get('count', 1))}, conf={float(e.get('confidence', 0)):.2f}, signature=`{e.get('signature')}`")
    return "\n".join(lines).rstrip() + "\n"


def reflect_failure(
    cfg: Any,
    trace_dir: str | os.PathLike,
    *,
    chat_fn: Optional[Callable[..., dict]] = None,
    skills_root: Optional[Path] = None,
    on_event: Optional[Callable[[str], None]] = None,
) -> dict:
    """Run failure post-mortem and update lessons + generated skill. Returns a summary dict."""
    get = cfg.get if hasattr(cfg, "get") else (lambda k, d=None: d)
    ctx = collect_failure_context(trace_dir, max_events=int(get("reflection.max_events", 40) or 40))
    final = ctx.get("final") or {}
    status = str(final.get("status") or "")
    if status == "SUCCESS":
        return {"ok": False, "error": "run succeeded; nothing to reflect"}

    def _say(msg: str) -> None:
        if on_event:
            try:
                on_event(msg)
            except Exception:
                pass

    pm_raw: Any = None
    model_err = ""
    if chat_fn is not None:
        try:
            msgs = _build_messages(ctx)
            pm_raw = chat_fn(msgs, on_event=None, max_tokens=int(get("reflection.max_tokens", 900) or 900))
        except Exception as e:
            model_err = f"{type(e).__name__}: {e}"
    else:
        llm_base = str(get("llm.base_url", "") or "")
        llm_model = str(get("llm.model", "") or "")
        if llm_base and llm_model:
            try:
                from ..decision.deepseek_client import DeepSeekDecisionClient
                client = DeepSeekDecisionClient(cfg)
                try:
                    pm_raw = client.complete_json(_build_messages(ctx), max_tokens=int(get("reflection.max_tokens", 900) or 900))
                finally:
                    client.close()
            except Exception as e:
                model_err = f"{type(e).__name__}: {e}"
    pm = _extract_pm(pm_raw) if pm_raw else {}
    if not pm or not (pm.get("root_cause") or pm.get("lesson") or pm.get("fix")):
        if pm_raw:
            model_err = model_err or "模型总结 JSON 字段不完整，回退确定性总结"
        pm = _deterministic_summary(ctx)
    pm["symptom"] = pm.get("symptom") or str(final.get("reason") or "")[:160]
    pm["trace_dir"] = str(Path(trace_dir))
    if not pm.get("lesson") and not pm.get("unsafe_advice"):
        pm["lesson"] = pm.get("fix") or pm.get("root_cause") or ""

    # stable dedupe signature (attribution + redacted reason + category)
    sig_src = "|".join([
        str(final.get("attribution") or "").lower(),
        _norm_key(final.get("reason") or ""),
        _norm_key(pm.get("category") or "other"),
    ])
    signature = hashlib.sha1(sig_src.encode("utf-8", "ignore")).hexdigest()[:12]
    pm["signature"] = signature

    root = _find_skills_root(cfg, skills_root)
    skill_dir = root / "mcuaagent-failure-lessons"
    refs = skill_dir / "references"
    refs.mkdir(parents=True, exist_ok=True)
    store_path = refs / "failure_lessons.json"
    try:
        store = _read_json(store_path, {}) or {}
        lessons: list[dict] = list(store.get("lessons") or [])
    except Exception:
        lessons = []
    now = time.time()
    existing = next((e for e in lessons if e.get("signature") == signature), None)
    if existing is None:
        entry = {
            **pm, "count": 1, "first_seen": now, "last_seen": now, "promoted": False,
            "trace_examples": [str(Path(trace_dir))],
        }
        lessons.append(entry)
    else:
        existing["count"] = int(existing.get("count", 1)) + 1
        existing["last_seen"] = now
        # prefer newest high-confidence wording for fix/lesson/root_cause
        for k in ("symptom", "root_cause", "fix", "lesson", "category", "is_generalizable"):
            if pm.get(k) not in (None, ""):
                if k == "confidence":
                    continue
                old_conf = float(existing.get("confidence", 0.0) or 0.0)
                if k in ("symptom", "root_cause", "fix", "lesson") and pm.get(k) and float(pm.get("confidence", 0)) >= old_conf:
                    existing[k] = pm[k]
                elif k in ("category", "is_generalizable"):
                    existing[k] = pm[k]
        existing["confidence"] = max(float(existing.get("confidence", 0.0) or 0.0), float(pm.get("confidence", 0.0) or 0.0))
        examples = list(existing.get("trace_examples") or [])
        td = str(Path(trace_dir))
        if td not in examples:
            examples.append(td)
        existing["trace_examples"] = examples[-5:]
        entry = existing

    min_count = int(get("reflection.min_count", 2) or 2)
    high_conf = float(get("reflection.high_confidence", 0.85) or 0.85)
    entry["promoted"] = bool(entry.get("is_generalizable", True) and (int(entry.get("count", 1)) >= min_count
                                                                       or float(entry.get("confidence", 0.0)) >= high_conf))
    promoted = [e for e in lessons if e.get("promoted")]
    pending_entries = [e for e in lessons if not e.get("promoted")]
    store_path.write_text(json.dumps({"updated_at": now, "lessons": lessons}, ensure_ascii=False, indent=2), encoding="utf-8")
    pending_path = refs / "pending_lessons.md"
    pending_path.write_text(_render_pending(pending_entries), encoding="utf-8")
    skill_path = ""
    if promoted:
        skill_md = skill_dir / "SKILL.md"
        skill_md.write_text(_render_skill(promoted, cfg), encoding="utf-8")
        skill_path = str(skill_md)
    out = {
        "ok": True, "signature": signature, "count": int(entry.get("count", 1)),
        "promoted": bool(entry.get("promoted")), "category": entry.get("category"),
        "confidence": entry.get("confidence"), "lesson": entry.get("lesson"),
        "fix": entry.get("fix"), "root_cause": entry.get("root_cause"), "symptom": entry.get("symptom"),
        "skill_path": skill_path, "store_path": str(store_path), "pending_path": str(pending_path),
        "model_error": model_err,
    }
    if out["promoted"]:
        _say(f"  [reflect] 失败复盘已写入 skill：{entry.get('lesson') or entry.get('fix')}（seen ×{out['count']}, "
             f"conf={float(entry.get('confidence', 0)):.2f}）→ {skill_path or skill_dir / 'SKILL.md'}")
    else:
        _say(f"  [reflect] 失败复盘已记录待观察：{entry.get('symptom')}（seen ×{out['count']}, "
             f"conf={float(entry.get('confidence', 0)):.2f}，重复 ≥{min_count} 或 conf≥{high_conf:.2f} 后晋升 skill）→ {pending_path}")
    return out


def _build_messages(ctx: dict) -> list[dict]:
    context_json = json.dumps(ctx, ensure_ascii=False)[:7000]
    system = (
        "你是 MCUAAgent 的失败复盘器（post-mortem analyst）。根据一次失败运行的 trace 摘要，找出根因，判断是否可泛化，"
        "并给出下次可复用的修复/操作规则。只输出一个合法 JSON 对象，不要 Markdown，不要编造 trace 里没有的事实。\n"
        "输出 schema：\n"
        '{"symptom":"用户可感知的失败现象（简短中文）","root_cause":"根因（具体到机制/步骤）",'
        '"category":"app_not_found|verification_rule|candidate_missing|wrong_target|planning|speculation_mismatch|drawing|save_dialog|safety|env|timeout|other",'
        '"is_generalizable":true,"fix":"以后如何修复/规避（具体、可操作）","lesson":"一句话可复用教训（如果不是通用教训可留空）",'
        '"confidence":0.0到1.0}\n'
        "规则：\n"
        "- 若只是偶发环境问题（网络超时、窗口暂时被挡），is_generalizable=false，confidence 低；\n"
        "- 若根因是代码/校验/候选/规划/工具使用的普遍问题，给高 confidence 并写清楚 lesson；\n"
        "- 严禁建议放宽/跳过/绕过/忽略安全校验、noul 校验、发送白名单或安全规则；修好问题应靠更准确的候选/视觉定位/"
        "更客观的规则证据/更安全的工具调用，而不是降低校验门槛；\n"
        "- 不要把任何密钥、token、个人隐私写进结果；不要输出截图或 base64。"
    )
    user = "失败运行 trace 摘要（已脱敏）：\n" + context_json + "\n\n请输出失败复盘 JSON。"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def reflect_failure_async(cfg: Any, trace_dir: str | os.PathLike, *, on_event: Optional[Callable[[str], None]] = None) -> None:
    """Fire-and-forget background reflection (daemon thread) used by runners' _finish()."""
    import threading

    def _worker() -> None:
        try:
            reflect_failure(cfg, trace_dir, on_event=on_event)
        except Exception as e:
            if on_event:
                try:
                    on_event(f"  [reflect] 失败复盘异常：{type(e).__name__}: {e}")
                except Exception:
                    pass

    threading.Thread(target=_worker, daemon=True, name="mcuaagent-reflect").start()
