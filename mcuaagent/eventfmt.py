"""Human-readable formatting of orchestrator events (shared by CLI and menu bar GUI)."""
from __future__ import annotations

import json
from typing import Optional


def candidate_table(candidates) -> str:
    if not candidates:
        return "  （无候选）"
    # Compact columns so a row fits the 510 px GUI log pane (Menlo 10.5).
    lines = ["  rank id       src 文本          point        score  action"]
    for c in candidates:
        text = (c.text or "").replace("\n", " ")[:12]
        acts = ",".join(c.actions) if c.actions else c.role
        lines.append(
            f"  {c.rank:<4} {c.id:<8} {c.source:<3} {text:<12} ({c.point_norm[0]:>4.0f},{c.point_norm[1]:>4.0f}) {c.score:<5.3f}  {acts[:12]}"
        )
    return "\n".join(lines)


def format_event(kind: str, d: dict, verbose: bool = False) -> Optional[str]:
    """Return one log string for an orchestrator event, or None when the event is not logged."""
    if kind == "obs":
        obs = d.get("obs")
        if obs is None:
            return None
        win = obs.window
        ax_n = len(obs.ax.nodes) if obs.ax else 0
        title = (win.title if win else "")[:34]
        menu_note = f" menu_skipped={obs.ax.skipped_menu_bars}" if obs.ax and getattr(obs.ax, "skipped_menu_bars", 0) else ""
        line = (
            f"  [obs] step={d.get('step')} phase={d.get('phase')} app={obs.app_name or obs.app_bundle} window={win.window_id if win else '-'}「{title}」 "
            f"ax={ax_n}{' (truncated)' if obs.ax and obs.ax.truncated else ''}{menu_note} ocr={'on' if obs.ocr_used else 'off'} "
            f"capture={obs.timing_ms.get('capture_ms', '?')}ms ax_t={obs.timing_ms.get('ax_ms', '?')}ms ocr_t={obs.timing_ms.get('ocr_ms', 0)}ms total={obs.timing_ms.get('observe_total_ms', '?')}ms"
            + (f" settle={obs.timing_ms.get('settle_ms', 0)}ms stable={obs.timing_ms.get('stable_ms', 0)}ms" if obs.phase == "after" or "settle_ms" in obs.timing_ms or "stable_ms" in obs.timing_ms else "")
        )
        prot = list(getattr(obs, "capture_protected", []) or [])
        if prot:
            line += "\n  [warn] 窗口受屏幕捕获保护（kCGWindowSharingState=0，截图看不到其内容）：" + "、".join(prot)
        return line
    if kind == "plan":
        plan = d.get("plan")
        if plan is None:
            return None
        ms_note = f" · ms={d.get('ms')}" if d.get("ms") is not None else ""
        out = [f"\n  [plan v{plan.version} · {plan.source}{ms_note}] 目标：{plan.goal}"]
        cq = str(getattr(plan, "clarification_question", "") or "").strip()
        if cq:
            out.append(f"      ❓ 需要向用户提问：{cq}")
            opts = list(getattr(plan, "clarification_options", []) or [])
            if opts:
                out.append("      可选：" + " / ".join(str(x) for x in opts))
        for s in plan.steps:
            flags = s.action_hint + (", need_text" if s.need_text else "")
            out.append(f"      {s.id}. [{flags}] {s.instruction}" + (f"  → app={s.app_target}" if s.app_target else ""))
        if plan.done_rule:
            out.append(f"      done_rule: {json.dumps(plan.done_rule, ensure_ascii=False)}")
        return "\n".join(out)
    if kind == "route":
        r = d.get("route")
        cands = d.get("candidates") or []
        out = []
        if verbose and cands:
            out.append(candidate_table(cands))
        if r is None:
            return "\n".join(out) or None
        dd = r.decision
        dstr = (
            f"choice={dd.choice} conf={dd.confidence:.2f} p_none={dd.p_none:.2f} done={dd.done:.2f} {dd.latency_ms}ms"
            if dd
            else "-"
        )
        out.append(
            f"  [route] step={d.get('step')} {dstr} → kind={r.kind} source={r.source}"
            + (" cache=hit" if dd is not None and getattr(dd, "cache_hit", False) else "")
            + (f" choice={r.choice}" if r.choice else "")
            + (f" | {r.reason}" if r.reason else "")
        )
        return "\n".join(out)
    if kind == "grid":
        gr = d.get("result")
        if gr is None:
            return None
        retry_note = f" step={d.get('step')} try={d.get('retry')}" if d.get("retry") else f" step={d.get('step')}"
        head = f"  [grid]{retry_note} {'✓' if getattr(gr, 'ok', False) else '✗'} {getattr(gr, 'source', '') or 'grid'}"
        parts = []
        for st in (getattr(gr, "stages", None) or []):
            seg = f"{st.level}"
            if st.parent:
                seg += f"({st.parent})"
            seg += f" {st.rows}×{st.cols}"
            if st.error:
                seg += f" err={st.error[:60]}"
            elif st.level == "L3" and st.extra.get("mode") == "xy":
                seg += f" → {st.extra.get('x', '?')},{st.extra.get('y', '?')} conf={st.confidence:.2f}"
            else:
                seg += f" → {st.choice} conf={st.confidence:.2f} p={st.prob:.3f}"
            if st.visible is not None:
                seg += f" vis={st.visible:.2f}"
            if st.beam and len(st.beam) > 1:
                seg += f" beam={','.join(st.beam)}"
            if st.note:
                seg += f"（{st.note[:50]}）"
            seg += f" {st.latency_ms}ms"
            parts.append(seg)
        line = head + ("\n    " + "\n    ".join(parts) if parts else "")
        if getattr(gr, "candidate", None) is not None:
            line += f"\n    → {gr.reason}"
        elif getattr(gr, "reason", ""):
            line += f"\n    → {gr.reason}"
        return line
    if kind == "action":
        out = []
        for a in d.get("actions", []):
            out.append(
                f"  [action] step={d.get('step')} try={d.get('retry')} {a.type} {a.candidate_id or a.text[:20]} → result={a.result} method={a.method or '-'} {a.latency_ms}ms"
                + (f" safety={a.safety_decision}({a.safety_rule})" if a.safety_decision != "allow" else "")
                + (f" error={a.error}" if a.error else "")
            )
        return "\n".join(out) or None
    if kind == "text":
        return f"  [text] 将输入：{(d.get('text') or '')[:80]}"
    if kind == "note":
        return str(d.get("text") or "") or None
    if kind == "verify":
        v = d.get("verification")
        if v is None:
            return None
        skip = getattr(v, "noul_skipped", False)
        tim = f" ms={getattr(v, 'verify_ms', 0)}ms"
        if skip:
            tim += f" noul_skipped=1 reason={getattr(v, 'skip_reason', '') or '-'}"
        else:
            tim += f" ms_noul={getattr(v, 'noul_ms', 0)}ms"
            if getattr(v, "noul_source", "") == "merged":
                tim += " noul_source=merged"
        return (
            f"  [verify] step={d.get('step')} try={d.get('retry')} passed={v.passed} rule={v.rule.status}({v.rule.rule}) "
            f"noul={v.noul_score} weak={v.weak} dissent={v.noul_dissent}{tim} — {v.reason}"
        )
    if kind == "progress":
        return f"  [progress] 子目标 {d.get('step')} 完成 → 下一子目标：{d.get('next_subgoal')}"
    if kind == "retry":
        return f"  [retry] step={d.get('step')} 第 {d.get('retry')} 次重试：{d.get('reason')}"
    if kind == "relocate":
        return f"  [relocate] step={d.get('step')} retry={d.get('retry')} 重新定位候选 {d.get('old_id')} → {d.get('new_id')}「{d.get('text', '')[:24]}」"
    if kind == "failed":
        return f"  [failed] step={d.get('step')} 归因 {d.get('attribution')}：{d.get('reason')}"
    if kind == "finish":
        out = [
            f"\n  [finish] {d.get('status')} · steps={d.get('steps')} fallback={d.get('fallback_used')} elapsed={d.get('elapsed_ms')}ms"
            + (f" · 归因 {d.get('attribution')}" if d.get("attribution") else "")
        ]
        if d.get("reason"):
            out.append(f"          原因：{d.get('reason')}")
        if d.get("explanation"):
            out.append(f"          解释：{d.get('explanation')}")
        tim = d.get("timings")
        if isinstance(tim, dict) and tim.get("breakdown"):
            bt = str(tim.get("breakdown") or "")
            if bt.startswith("breakdown:"):
                out.append("  " + bt)
            else:
                out.append("  breakdown: " + bt)
        if d.get("trace_dir"):
            out.append(f"          trace：{d.get('trace_dir')}")
        return "\n".join(out)
    if kind == "frontmost_wait" and verbose:
        return f"  [open_app] 等待前台应用={d.get('target')} matched={d.get('matched')}"
    return None
