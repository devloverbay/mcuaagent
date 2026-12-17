"""Command line interface for MCUAAgent (macOS local side).

Commands:
  doctor       environment / permission / service connectivity check
  permissions  show TCC status, deep links, optional open settings
  observe      capture current window + AX/DOM/OCR + candidates + marks (no action)
  run          run a task end-to-end (or --dry-run: observe + plan + candidates + one 2B decision)
  probe-2b     send a synthetic request to the 2B service and show parsed result
  apps         list configured app aliases and running apps
  trace        print final.json of a run directory
  gui          launch the macOS menu bar app (NSStatusItem + main window)
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

from . import __version__
from .config import PROJECT_ROOT, Config, load_config
from .models import ObservationError

BANNER = f"MCUAAgent v{__version__}"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _print(msg: str = "") -> None:
    print(msg, flush=True)


def _load(args) -> Config:
    try:
        return load_config(getattr(args, "config", None))
    except Exception as e:
        _print(f"✗ 配置加载失败: {e}")
        raise SystemExit(2)


from .eventfmt import candidate_table as _candidate_table, format_event


def _event_printer(verbose: bool = False):
    def on_event(kind: str, d: dict) -> None:
        text = format_event(kind, d, verbose=verbose)
        if text:
            _print(text)

    return on_event


# ---------------------------------------------------------------------------
# doctor / permissions
# ---------------------------------------------------------------------------
def cmd_doctor(args) -> int:
    cfg = _load(args)
    _print(f"{BANNER} · doctor")
    _print(f"  Python {sys.version.split()[0]} · {platform.platform()} · config={cfg.path}")
    mock = bool(cfg.get("decision.mock", False))
    all_ds = str(cfg.get("decision.api", "")).lower() == "deepseek"
    if mock:
        _print("  决策模型：MOCK（本地启发式，不调用真实模型）")
    elif all_ds:
        spec_n = int(cfg.get("speculation.width", 3) or 3) if cfg.get("speculation.enabled") else 0
        _print(f"  决策模型：全 DeepSeek（{cfg.get('decision.deepseek.model') or cfg.get('llm.model')}）"
               f" · {'超前推理窗口×' + str(spec_n) if spec_n else '同步单步'}"
               f"  api_key={'已配置' if (cfg.get('llm.api_key') or cfg.get('decision.deepseek.api_key')) else '未配置'}")
    else:
        _print(f"  2B 决策：{cfg.get('decision.url')}  api_key={'已配置' if cfg.get('decision.api_key') else '未配置'} timeout={cfg.get('decision.timeout_s')}s")

    from .permissions.manager import PermissionManager, format_permission_report

    pm = PermissionManager()
    statuses = pm.check_all(include_capture_test=True, check_automation=bool(args.check_automation))
    _print("\n[权限 TCC]")
    _print(format_permission_report(statuses))
    if not pm.all_required_granted(statuses):
        _print("  → 运行 `mcuaagent permissions --open` 打开对应系统设置；授权后如仍失败请重启终端 / 进程（macOS 15 屏幕录制可能需要重启）。")

    _print("\n[服务连通性]")
    if mock:
        _print("  ✓ 决策模型：mock 模式")
    elif all_ds:
        try:
            from .decision.deepseek_client import DeepSeekDecisionClient

            ok, msg = DeepSeekDecisionClient(cfg).tcp_reachable()
            _print(f"  {'✓' if ok else '✗'} DeepSeek API TCP：{msg}")
        except Exception as e:
            _print(f"  ✗ DeepSeek 检查异常: {e}")
    else:
        try:
            from .decision.client_2b import DecisionClient

            ok, msg = DecisionClient(cfg).tcp_reachable()
            _print(f"  {'✓' if ok else '✗'} 2B TCP：{msg}")
            if ok:
                _print("    （仅验证端口可达；完整请求 / 响应结构请运行 `mcuaagent probe-2b`）")
        except Exception as e:
            _print(f"  ✗ 2B 检查异常: {e}")
    llm_ok = bool(cfg.get("llm.base_url") and cfg.get("llm.model"))
    if llm_ok:
        _print(f"  ✓ LLM：base_url={cfg.get('llm.base_url')} model={cfg.get('llm.model')} key={'已配置' if cfg.get('llm.api_key') else '未配置'}")
    else:
        _print("  · LLM：未配置（llm.base_url / llm.model 为空）→ 降级为单步 heuristic plan，2B 弃权/失败时任务直接 FAILED，没有 LLM 兜底")
    if cfg.get("browser.enabled"):
        _print(f"  · Chrome CDP：enabled，url={cfg.get('browser.cdp_url')}")
    else:
        _print("  · Chrome CDP：未启用（browser.enabled=false，可选项）")

    try:
        from .mac import windows as mac_windows

        disps = mac_windows.active_displays()
        _print("\n[显示器 / 多屏]")
        for d in disps:
            tag = "（主屏）" if d.get("main") else ""
            _print(f"  #{d['index']} id={d['id']}{tag} {d['bounds'].w:.0f}×{d['bounds'].h:.0f} pt / {d['pixel_width']}×{d['pixel_height']} px bounds=({d['bounds'].x:.0f},{d['bounds'].y:.0f})")
        ctrl_idx = int(cfg.get("obs.display", 1) or 1)
        ctrl_id = mac_windows.display_id(ctrl_idx)
        gui = mac_windows.choose_gui_display(disps, ctrl_id, cfg.get("gui.display", "other"))
        _print(f"  受控屏幕 obs.display={ctrl_idx}；主窗口 gui.display={cfg.get('gui.display', 'other')} → 显示器 #{gui['index']}（id={gui['id']}）"
               + ("；与受控屏幕不同 → 运行任务时主窗口保持显示" if gui and gui["id"] != ctrl_id else "；与受控屏幕相同 → 运行任务时主窗口自动隐藏"))
    except Exception as e:
        _print(f"\n[显示器] 读取失败: {e}")

    _print("\n[关键参数]")
    t = cfg.thresholds
    _print(f"  K={cfg.get('runtime.max_candidates')} max_steps={cfg.get('runtime.max_steps')} max_retry={cfg.get('runtime.max_retry')} "
           f"max_fallback={cfg.get('runtime.max_fallback')} OCR={'on' if cfg.get('ocr.enabled') else 'off'} "
           f"thresholds done={t['done']} abstain={t['abstain']} conf={t['conf']} gray={t['gray']} verify={t['verify']} "
           f"verify_mode={cfg.get('verify.mode')} safety.confirm_mode={cfg.get('safety.confirm_mode')}")
    contacts = cfg.section("safety").get("allowed_contacts") or []
    _print(f"  发送白名单联系人：{contacts if contacts else '（空 → 任何发送类动作都会被拦截）'}")

    if not pm.all_required_granted(statuses):
        return 1
    return 0


def cmd_permissions(args) -> int:
    from .permissions.manager import PermissionManager, format_permission_report

    pm = PermissionManager()
    statuses = pm.check_all(include_capture_test=True, check_automation=bool(args.check_automation))
    _print("[权限 TCC]")
    _print(format_permission_report(statuses))
    _print("\n系统设置深链（也可用 `mcuaagent permissions --open` 直接打开缺失项）：")
    for s in statuses:
        _print(f"  {s.key:<17} {s.settings_url}")
    if args.open:
        for s in statuses:
            if (s.required and not s.granted) or args.all:
                ok = pm.open_settings(s.key)
                _print(f"  → 已打开 {s.key}" if ok else f"  → 打开 {s.key} 失败")
    _print("\n提示：授权后如仍检测失败，请重启当前终端 / 进程（macOS 15 屏幕录制常需要重启）。")
    return 0 if pm.all_required_granted(statuses) else 1


# ---------------------------------------------------------------------------
# observe
# ---------------------------------------------------------------------------
def cmd_observe(args) -> int:
    from .candidates.builder import CandidateBuilder
    from .candidates.marks import render_marks
    from .obs.observer import Observer

    cfg = _load(args)
    if args.no_ocr:
        cfg.set("ocr.enabled", False)
    if getattr(args, "display", None):
        cfg.set("obs.display", int(args.display))
    observer = Observer(cfg, ocr_reader=False if args.no_ocr else None)
    builder = CandidateBuilder(cfg)
    try:
        obs = observer.observe("inspect", app=args.app, window_id=args.window)
    except ObservationError as e:
        _print(f"✗ 观测失败: {e}")
        return 2
    candidates = builder.build(obs, args.instruction or "")
    marks = render_marks(obs.screenshot, candidates)

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out) if args.out else (Path.cwd() / "runs" / f"observe_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)
    obs.screenshot.save(out_dir / "screenshot.png")
    marks.save(out_dir / "marks.png")
    (out_dir / "obs.json").write_text(json.dumps(obs.to_dict(include_nodes=True), ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "candidates.json").write_text(json.dumps([c.to_dict() for c in candidates], ensure_ascii=False, indent=2), encoding="utf-8")

    win = obs.window
    _print(f"{BANNER} · observe")
    _print(f"  前台应用：{obs.app_name} ({obs.app_bundle}) pid={obs.app_pid}")
    if win:
        _print(f"  窗口：#{win.window_id} 「{win.title[:60]}」 bounds(pt)={win.bounds.to_dict()} 截图(px)={obs.screenshot.size[0]}×{obs.screenshot.size[1]}")
    if obs.ax:
        _print(f"  AX 树：{len(obs.ax.nodes)} 节点，truncated={obs.ax.truncated}，error={obs.ax.error or '-'}，enhanced_attempted={obs.ax.enhanced_attempted}")
    _print(f"  DOM：{len(obs.dom_nodes)} 节点 · OCR：{'启用' if obs.ocr_used else '未启用'}（{obs.ocr_elapsed_ms} ms，{len(obs.ocr_nodes)} 行）")
    _print(f"  耗时：{obs.timing_ms}")
    _print(f"  指令：{(args.instruction or '（空）')[:80]}")
    _print(f"\n候选（{len(candidates)} 个 + none）：")
    _print(_candidate_table(candidates))
    _print(f"\n  输出目录：{out_dir}")
    _print(f"    screenshot.png / marks.png / obs.json / candidates.json")
    if args.open_result:
        import subprocess

        subprocess.Popen(["open", str(out_dir / "marks.png")])
    return 0


# ---------------------------------------------------------------------------
# run / dry-run
# ---------------------------------------------------------------------------
def _apply_run_overrides(cfg: Config, args) -> Config:
    if getattr(args, "mock", False):
        cfg.set("decision.mock", True)
    if getattr(args, "no_llm", False):
        cfg.set("llm.base_url", "")
        cfg.set("llm.model", "")
    if getattr(args, "max_steps", None):
        cfg.set("runtime.max_steps", int(args.max_steps))
    if getattr(args, "max_candidates", None):
        cfg.set("runtime.max_candidates", int(args.max_candidates))
    if getattr(args, "display", None):
        cfg.set("obs.display", int(args.display))
    return cfg


def _confirm_callback():
    def _confirm(sd) -> bool:
        try:
            ans = input(f"  ⚠ 需要确认：{sd.reason}（规则 {sd.rule}）允许执行？[y/N] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return False
        return ans in ("y", "yes")

    return _confirm


def cmd_run(args) -> int:
    from .factory import build_agent

    cfg = _apply_run_overrides(_load(args), args)
    if args.confirm:
        cfg.set("safety.confirm_mode", "ask")
    on_event = _event_printer(verbose=bool(args.verbose))
    _print(f"{BANNER} · run{' (dry-run)' if args.dry_run else ''} · task：{args.task}")
    if cfg.get("decision.mock"):
        mode = "MOCK 2B"
    elif cfg.get("hint_pipeline.enabled"):
        pe = cfg.get("hint_pipeline.execution.base_url") or cfg.get("llm.base_url")
        mode = f"Hint 异步架构（Planner 开始/replan + Predictor 只出 hint + 执行 API 纯坐标分离） @ {pe}"
    elif str(cfg.get("decision.api", "")).lower() == "deepseek":
        spec_n = int(cfg.get("speculation.width", 3) or 3) if cfg.get("speculation.enabled") else 0
        mode = f"DeepSeek 决策 @ {cfg.get('llm.base_url')}" + (f" · 超前推理窗口×{spec_n}" if spec_n else " · 同步")
    else:
        mode = f"2B @ {cfg.get('decision.url')}"
    llm = f"LLM {cfg.get('llm.model')} @ {cfg.get('llm.base_url')}" if (cfg.get("llm.base_url") and cfg.get("llm.model")) else "LLM 未配置（启发式 plan / 无兜底）"
    _print(f"  {mode} · {llm} · max_steps={cfg.get('runtime.max_steps')} max_fallback={cfg.get('runtime.max_fallback')}\n")
    try:
        bundle = build_agent(cfg, confirm_callback=_confirm_callback() if args.confirm else None, on_event=on_event, runs_dir=args.runs_dir)
    except Exception as e:
        _print(f"✗ 初始化失败: {type(e).__name__}: {e}")
        return 2

    if args.dry_run:
        return _run_dry(bundle, args)

    try:
        result = bundle.orchestrator.run(args.task)
    except KeyboardInterrupt:
        _print("\n  [interrupted] 用户中断")
        return 130
    except Exception as e:
        _print(f"✗ 运行异常: {type(e).__name__}: {e}")
        if args.verbose:
            import traceback

            traceback.print_exc()
        return 2
    return 0 if result.status == "SUCCESS" else 1


def _run_dry(bundle, args) -> int:
    from .candidates.marks import render_marks
    from .obs.summary import summarize_obs

    cfg = bundle.cfg
    out_dir = Path(args.runs_dir or cfg.get("logging.runs_dir", "runs")) / f"dryrun_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        obs = bundle.observer.observe("dry_run")
    except ObservationError as e:
        _print(f"✗ 观测失败: {e}")
        return 2
    plan = bundle.planner.plan(args.task, summarize_obs(obs))
    if str(getattr(plan, "clarification_question", "") or "").strip():
        from .runtime.failure_explain import format_clarification
        _print("  [question] " + format_clarification(plan.clarification_question, plan.clarification_options))
        _print(f"  输出目录：{out_dir}")
        return 0
    step = plan.current()
    candidates = bundle.builder.build(obs, step.instruction if step else "")
    marks = render_marks(obs.screenshot, candidates)
    obs.screenshot.save(out_dir / "obs.png")
    marks.save(out_dir / "marks.png")
    (out_dir / "obs.json").write_text(json.dumps(obs.to_dict(include_nodes=True), ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "plan.json").write_text(json.dumps(plan.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "candidates.json").write_text(json.dumps([c.to_dict() for c in candidates], ensure_ascii=False, indent=2), encoding="utf-8")

    _print(f"  [plan v{plan.version} · {plan.source}] 目标：{plan.goal}")
    for s in plan.steps:
        _print(f"      {s.id}. [{s.action_hint}{', need_text' if s.need_text else ''}] {s.instruction}")
    win = obs.window
    _print(f"  [obs] app={obs.app_name} ({obs.app_bundle}) window=#{win.window_id if win else '-'}「{(win.title if win else '')[:40]}」ax={len(obs.ax.nodes) if obs.ax else 0} ocr={'on' if obs.ocr_used else 'off'} total={obs.timing_ms.get('observe_total_ms')}ms")
    _print(f"\n当前子目标：{step.instruction if step else '-'}")
    _print(_candidate_table(candidates))

    if step is not None and step.action_hint == "open_app" and step.app_target:
        _print(f"\n[路由] 该子目标为直接 open_app（{step.app_target}），dry-run 不调用 2B、不执行动作。")
        _print(f"  输出目录：{out_dir}")
        return 0

    rule_done = bundle.rule_engine.rule_done(plan, obs)
    route = bundle.router.decide(
        task=args.task, obs=obs, plan=plan, candidates=candidates, marks_image=marks, step_no=1,
        fallback_used=0, history=[], rule_done=rule_done, high_risk=bundle.safety.is_high_risk_step(step),
    )
    (out_dir / "route.json").write_text(json.dumps(route.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    gr = getattr(route, "grid", None)
    if gr is not None:
        (out_dir / "grid.json").write_text(json.dumps(gr.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        for nm, im in (getattr(gr, "images", {}) or {}).items():
            try:
                im.save(out_dir / f"grid_{nm}.png")
            except Exception:
                pass
    dd = route.decision
    _print("\n[路由结果]（dry-run 不执行任何动作）")
    if dd is not None:
        _print(f"  2B：choice={dd.choice} confidence={dd.confidence:.3f} p_none={dd.p_none:.3f} done={dd.done:.3f} latency={dd.latency_ms}ms" + (f" error={dd.error}" if dd.error else ""))
        if dd.raw_excerpt:
            _print(f"  raw: {dd.raw_excerpt[:400]}")
    _print(f"  kind={route.kind} source={route.source}" + (f" choice={route.choice}" if route.choice else "") + (f" reason={route.reason}" if route.reason else ""))
    if gr is not None:
        gtxt = format_event("grid", {"step": 1, "retry": 0, "result": gr})
        if gtxt:
            _print(gtxt)
    if route.kind == "choice" and route.choice:
        c = getattr(route, "candidate", None) or next((x for x in candidates if x.id == route.choice), None)
        if c is not None:
            if getattr(c, "source", "") == "grid":
                cx, cy = c.bbox_pt.center if c.bbox_pt else (0.0, 0.0)
                _print(f"  → 将执行：点击网格定位点 {c.text}（屏幕 pt≈({cx:.0f},{cy:.0f})，norm=({c.point_norm[0]:.1f},{c.point_norm[1]:.1f})）")
            else:
                _print(f"  → 将执行：点击候选 {c.id}「{c.text[:30]}」（actions={c.actions or '-'}，优先 AXPress，否则坐标点击）")
    _print(f"  marks 截图：{out_dir / 'marks.png'}")
    _print(f"  输出目录：{out_dir}")
    return 0


# ---------------------------------------------------------------------------
# probe-2b
# ---------------------------------------------------------------------------
def _probe_candidates():
    from .models import Candidate

    return [
        Candidate(id="ax_1", source="ax", text="搜索框", role="AXTextField", actions=["AXPress"], bbox_pt=None,
                  bbox_norm=(120, 100, 480, 160), point_norm=(360, 180), score=0.95, rank=1, fingerprint="probe|1"),
        Candidate(id="ax_2", source="ax", text="发送", role="AXButton", actions=["AXPress"], bbox_pt=None,
                  bbox_norm=(560, 620, 360, 180), point_norm=(740, 710), score=0.80, rank=2, fingerprint="probe|2"),
    ]


def cmd_probe_2b(args) -> int:
    from PIL import Image, ImageDraw

    from .candidates.marks import render_marks
    from .decision.client_2b import DecisionClient, build_choice_payload, parse_decision
    from .decision.mock import MockDecisionClient
    from .mac.capture import data_url_from_pil

    cfg = _load(args)
    if getattr(args, "url", None):
        cfg.set("decision.url", args.url)
    if getattr(args, "mock", False):
        cfg.set("decision.mock", True)
    cands = _probe_candidates()
    img = Image.new("RGB", (900, 800), (248, 250, 252))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([100, 70, 630, 170], radius=16, outline=(100, 116, 139), width=3, fill=(255, 255, 255))
    d.rounded_rectangle([540, 590, 800, 720], radius=20, fill=(37, 99, 235))
    marks = render_marks(img, cands)
    url = data_url_from_pil(marks, max_side=int(cfg.get("decision.image_max_side", 0)))
    payload = build_choice_payload(
        url, cands, args.instruction,
        {"app": "probe", "window": "probe", "step": 1},
        "当前是否已经进入与张三的聊天窗口？",
    )
    mock = bool(cfg.get("decision.mock", False))
    _print(f"{BANNER} · probe-2b · {'mock 模式' if mock else cfg.get('decision.url')}")
    _print(f"  请求：images=1（{len(url) // 1024} KB data URL）· criteria={list(payload['questions']['next_control']['criteria'].keys())} · instruction={args.instruction}")
    if mock:
        client = MockDecisionClient()
        data, lat, err = {"choice": "ax_1", "confidence": 0.92, "p_none": 0.02, "done": 0.0, "note": "mock"}, 1, ""
    else:
        client = DecisionClient(cfg)
        data, lat, err = client.probe_payload(payload)
        client.close()
    if err:
        _print(f"✗ 请求失败（{lat} ms）：{err}")
        return 1
    _print(f"✓ HTTP 响应（{lat} ms）：")
    try:
        preview = json.dumps(data, ensure_ascii=False)
    except Exception:
        preview = str(data)
    _print("  " + (preview[:1200] + (" …" if len(preview) > 1200 else "")))
    parsed = parse_decision(data, [c.id for c in cands], latency_ms=lat, temperature=float(cfg.get("decision.probability_temperature", 1.0)))
    _print("\n解析结果：")
    _print(f"  choice={parsed.choice}  confidence={parsed.confidence:.3f}  p_none={parsed.p_none:.3f}  done={parsed.done:.3f}  error={parsed.error or '-'}")
    if parsed.error:
        _print("  → 解析失败：请根据上面的原始响应调整 mcuaagent/decision/client_2b.py 的 parse_decision 键名。")
        return 1
    return 0


# ---------------------------------------------------------------------------
# apps / trace
# ---------------------------------------------------------------------------
def cmd_scroll(args) -> int:
    from .exec.executor import ActionExecutor
    from .obs.observer import Observer
    from .safety.guard import SafetyGuard

    cfg = _load(args)
    obs = None
    if not getattr(args, "no_move", False):
        try:
            obs = Observer(cfg).observe("scroll")
        except Exception as e:
            _print(f"  · 观测失败，直接在当前鼠标位置滑动：{e}")
    executor = ActionExecutor(cfg, SafetyGuard(cfg))
    action = executor.scroll(
        float(args.dy), obs, dx=float(args.dx),
        duration_s=args.duration, speed=args.speed, unit=args.unit,
        move_to_window=not getattr(args, "no_move", False),
    )
    if action.result == "ok":
        _print(f"✓ 滑动完成：{action.text or ''}（{action.latency_ms}ms）")
        return 0
    _print(f"✗ 滑动失败：{action.error or action.result}")
    return 1


def cmd_draw(args) -> int:
    import json as _json
    from .decision.deepseek_client import DeepSeekDecisionClient
    from .exec.executor import ActionExecutor
    from .mac.capture import data_url_from_pil
    from .obs.observer import Observer
    from .safety.guard import SafetyGuard

    cfg = _load(args)
    if not args.deepseek and not getattr(args, "json_path", None):
        _print("✗ 需要 --deepseek \"画什么\" 或 --json <绘图 JSON 文件>")
        return 2
    try:
        obs = Observer(cfg).observe("draw")
    except Exception as e:
        _print(f"✗ 观测当前屏幕失败：{e}")
        return 1
    strokes = None
    canvas = list(args.canvas) if getattr(args, "canvas", None) else None
    if args.deepseek:
        client = DeepSeekDecisionClient(cfg)
        try:
            url = data_url_from_pil(obs.screenshot, max_side=int(cfg.get("vision.image_max_side", 1024) or 1024))
            plan = client.plan_drawing(url, args.deepseek, {"app": obs.app_bundle or obs.app_name,
                                                            "window": obs.window.title if obs.window else ""},
                                       context={"task": args.deepseek})
        finally:
            client.close()
        if not plan.get("ok"):
            _print(f"✗ DeepSeek 绘图规划失败：{plan.get('error')}")
            return 1
        strokes = plan.get("strokes") or []
        canvas = canvas or plan.get("canvas_norm") or list(cfg.get("draw.default_canvas_norm", [80, 160, 920, 900]))
        _print(f"✓ DeepSeek 生成 strokes={plan.get('count')} points={plan.get('total_points')} canvas_norm={canvas}（{plan.get('latency_ms')}ms）")
    else:
        try:
            data = _json.loads(open(args.json_path, encoding="utf-8").read())
        except Exception as e:
            _print(f"✗ 读取 JSON 失败：{e}")
            return 2
        if isinstance(data, list):
            strokes = data
        elif isinstance(data, dict):
            strokes = data.get("strokes") or []
            canvas = canvas or data.get("canvas_norm") or data.get("canvas")
        else:
            _print("✗ JSON 必须是 strokes 数组或 {\"canvas_norm\":[...],\"strokes\":[...]}")
            return 2
    if canvas is None:
        canvas = list(cfg.get("draw.default_canvas_norm", [80, 160, 920, 900]))
    executor = ActionExecutor(cfg, SafetyGuard(cfg))
    action = executor.draw_strokes(strokes or [], obs, canvas, duration_s=args.duration, speed=args.speed)
    if action.result == "ok":
        _print(f"✓ 绘制完成：{action.text or ''}（{action.latency_ms}ms）")
        return 0
    _print(f"✗ 绘制失败：{action.error or action.result}")
    return 1


def cmd_apps(args) -> int:
    cfg = _load(args)
    if getattr(args, "installed", False) or getattr(args, "search", None):
        from .mac import apps as mac_apps

        if getattr(args, "search", None):
            rows = mac_apps.suggest_apps(args.search, limit=15)
            _print(f"[已安装应用搜索：{args.search}]")
            if not rows:
                _print("  （没有匹配的已安装应用）")
            for r in rows:
                _print(f"  {r['score']:.2f}  {r['name']:<28} {r['path']}  bundle={r.get('bundle', '')}")
        else:
            rows = mac_apps.list_installed_apps()
            _print(f"[本机已安装应用] 共 {len(rows)} 个")
            for r in rows:
                _print(f"  {r['name']:<28} {r['path']}  bundle={r.get('bundle', '')}")
        return 0
    _print("[配置的 app 别名]")
    for alias, v in (cfg.section("apps").get("aliases") or {}).items():
        if isinstance(v, dict):
            _print(f"  {alias:<14} → bundle={v.get('bundle', ''):<32} name={v.get('name', '')}")
    _print("\n[当前运行中的应用（有窗口或前台）]")
    try:
        from .mac import windows

        seen = set()
        for a in sorted(windows.running_apps(), key=lambda x: (not x.get("active"), x.get("name") or "")):
            key = (a.get("bundle_id"), a.get("name"))
            if key in seen or not a.get("name"):
                continue
            seen.add(key)
            _print(f"  pid={a['pid']:<6} active={str(a.get('active')):<5} bundle={a.get('bundle_id', ''):<36} name={a.get('name', '')}")
    except Exception as e:
        _print(f"  （读取运行中应用失败: {e}）")
    return 0


def cmd_reflect(args) -> int:
    from .runtime.reflection import reflect_failure

    cfg = _load(args)
    res = reflect_failure(cfg, args.dir, on_event=lambda text: _print(text))
    if not res.get("ok"):
        _print(f"✗ 复盘失败：{res.get('error')}")
        return 1
    brief = {k: res.get(k) for k in ("signature", "category", "count", "promoted", "confidence",
                                     "symptom", "root_cause", "fix", "lesson", "skill_path", "store_path",
                                     "pending_path", "model_error")}
    _print(json.dumps(brief, ensure_ascii=False, indent=2))
    return 0


def cmd_trace(args) -> int:
    d = Path(args.dir)
    final = d / "final.json" if d.is_dir() else d
    if not final.is_file():
        _print(f"✗ 找不到 {final}")
        return 2
    data = json.loads(final.read_text(encoding="utf-8"))
    _print(json.dumps(data, ensure_ascii=False, indent=2))
    return 0


# ---------------------------------------------------------------------------
# gui
# ---------------------------------------------------------------------------
def cmd_gui(args) -> int:
    from .gui.app import main as gui_main

    return gui_main(config_path=getattr(args, "config", None), runs_dir=getattr(args, "runs_dir", None))


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mcuaagent", description="VLX macOS GUI Agent · macOS 本地端（决策器：VLX-Decide-2B）")
    parser.add_argument("--version", action="version", version=BANNER)
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add_config(p):
        p.add_argument("--config", "-c", default=None, help="配置文件路径（默认 configs/default.yaml）")

    p = sub.add_parser("doctor", help="检查权限、配置与服务连通性")
    add_config(p)
    p.add_argument("--check-automation", action="store_true", help="同时检测自动化权限（首次可能弹窗）")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("permissions", help="显示 / 打开 TCC 权限")
    p.add_argument("--open", action="store_true", help="打开缺失的必需权限对应系统设置")
    p.add_argument("--all", action="store_true", help="与 --open 同用：打开全部权限页面")
    p.add_argument("--check-automation", action="store_true")
    p.set_defaults(func=cmd_permissions)

    p = sub.add_parser("observe", help="抓取当前窗口截图 + AX/DOM/OCR + 候选 + marks（不执行动作）")
    add_config(p)
    p.add_argument("--app", default=None, help="指定应用（别名 / 名称 / bundle id），默认取前台应用")
    p.add_argument("--window", type=int, default=None, help="指定 window id")
    p.add_argument("--instruction", default="", help="候选排序用的当前子目标指令（如「点击搜索」）")
    p.add_argument("--out", default=None, help="输出目录")
    p.add_argument("--no-ocr", action="store_true", help="关闭 OCR 兜底")
    p.add_argument("--display", type=int, default=None, help="受控显示器序号（1=主屏，2=第二块屏；覆盖 obs.display）")
    p.add_argument("--open", dest="open_result", action="store_true", help="完成后打开 marks.png")
    p.set_defaults(func=cmd_observe)

    p = sub.add_parser("run", help="运行端到端任务（--dry-run 只做观测 + 规划 + 一次 2B 决策）")
    add_config(p)
    p.add_argument("task", help="任务文本，例如：打开微信，给张三发消息说我到了")
    p.add_argument("--dry-run", action="store_true", help="只观测 + 规划 + 候选 + 一次 2B 决策，不执行动作")
    p.add_argument("--mock", action="store_true", help="用本地 Mock 2B（联调用，不代表模型效果）")
    p.add_argument("--no-llm", action="store_true", help="禁用 LLM（单步 heuristic plan、无兜底）")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--max-candidates", type=int, default=None)
    p.add_argument("--display", type=int, default=None, help="受控显示器序号（1=主屏，2=第二块屏；覆盖 obs.display）")
    p.add_argument("--confirm", action="store_true", help="危险 / 发送类动作在终端交互确认（默认直接拦截）")
    p.add_argument("--runs-dir", default=None, help="trace 输出根目录（默认 runs/）")
    p.add_argument("--verbose", "-v", action="store_true")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("draw", help="在当前屏幕画布上用鼠标拖拽绘制（DeepSeek JSON strokes 或本地 JSON 文件）")
    add_config(p)
    p.add_argument("--deepseek", default=None, help="让 DeepSeek 看当前截图生成绘图 JSON（值为绘图指令，如「画一只简笔画小熊猫」）")
    p.add_argument("--json", dest="json_path", default=None, help="读取绘图 JSON 文件（{\"canvas_norm\":[x0,y0,x1,y1],\"strokes\":[...]} 或 strokes 数组）")
    p.add_argument("--canvas", nargs=4, type=float, default=None, metavar=("X0", "Y0", "X1", "Y1"),
                   help="覆盖画布区域（整屏 norm1000；x0 y0 左上，x1 y1 右下）")
    p.add_argument("--duration", type=float, default=None, help="单笔固定时长秒（覆盖 draw.duration_s）")
    p.add_argument("--speed", type=float, default=None, help="笔画速度 px/s（覆盖 draw.speed）")
    p.set_defaults(func=cmd_draw)

    p = sub.add_parser("scroll", help="直接执行一次滑动/滚轮（可设置持续时间与速度）")
    add_config(p)
    p.add_argument("--dy", type=float, default=-10.0, help="垂直滚动量（负=向下，正=向上；单位见 --unit）")
    p.add_argument("--dx", type=float, default=0.0, help="水平滚动量（负=向右/左，默认 0）")
    p.add_argument("--duration", type=float, default=None, help="持续时间秒（默认取配置 scroll.duration_s）")
    p.add_argument("--speed", type=float, default=None,
                   help="速度（unit/s）；>0 时总距离=速度×时间，方向由 dy/dx 符号决定；默认取配置 scroll.speed")
    p.add_argument("--unit", choices=("line", "pixel"), default=None, help="滚动单位（默认取配置 scroll.unit）")
    p.add_argument("--no-move", action="store_true", help="不观测/不移动鼠标到窗口中心，直接在当前鼠标位置滑动")
    p.set_defaults(func=cmd_scroll)

    p = sub.add_parser("probe-2b", help="发送一条合成请求验证 2B 服务与响应解析")
    add_config(p)
    p.add_argument("--url", default=None, help="临时覆盖 decision.url")
    p.add_argument("--instruction", default="点击搜索框")
    p.add_argument("--mock", action="store_true")
    p.set_defaults(func=cmd_probe_2b)

    p = sub.add_parser("apps", help="列出 app 别名与运行中的应用；--installed/--search 用命令查看已安装应用")
    add_config(p)
    p.add_argument("--installed", action="store_true", help="用命令扫描并列出本机已安装的 .app 应用")
    p.add_argument("--search", default=None, help="按名字模糊搜索本机已安装应用（如 --search \"WPS Office\"）")
    p.set_defaults(func=cmd_apps)

    p = sub.add_parser("reflect", help="对一次失败/暂停的 run trace 做自动复盘，写入 lessons 并生成/更新失败教训 skill")
    add_config(p)
    p.add_argument("dir", help="run 目录（含 final.json / events.jsonl / step_*.json）")
    p.set_defaults(func=cmd_reflect)

    p = sub.add_parser("trace", help="打印一次运行的 final.json")
    p.add_argument("dir", help="run 目录或 final.json")
    p.set_defaults(func=cmd_trace)

    p = sub.add_parser("gui", help="启动菜单栏 App（NSStatusItem + 主窗口）")
    add_config(p)
    p.add_argument("--runs-dir", default=None, help="trace 输出根目录（默认 runs/）")
    p.set_defaults(func=cmd_gui)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except SystemExit as e:
        return int(e.code or 0)
    except KeyboardInterrupt:
        _print("\n已中断")
        return 130


if __name__ == "__main__":
    sys.exit(main())
