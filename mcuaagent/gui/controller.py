"""UI-agnostic controller behind the menu bar GUI.

Runs agent tasks / quick actions in worker threads and pushes log lines, state changes,
preview frames and status badges through callbacks. The AppKit layer (app.py) is responsible
for marshalling callbacks onto the main thread.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import threading
import time
import traceback
from pathlib import Path
from typing import Callable, Optional

from ..candidates.builder import CandidateBuilder
from ..candidates.marks import render_marks
from ..config import load_config
from ..decision.client_2b import DecisionClient
from ..eventfmt import candidate_table, format_event
from ..factory import build_agent
from ..models import RouteResult
from ..obs.observer import Observer
from ..obs.summary import summarize_obs
from ..permissions.manager import PermissionManager, format_permission_report


class AgentController:
    def __init__(
        self,
        *,
        on_log: Callable[[str], None],
        on_state: Callable[[str, dict], None],
        on_preview: Callable[[str, bytes], None],
        on_badge: Callable[[str], None],
        config_path: Optional[str] = None,
        runs_dir: Optional[str] = None,
    ):
        self.on_log = on_log
        self.on_state = on_state
        self.on_preview = on_preview
        self.on_badge = on_badge
        self.config_path = config_path
        self.runs_dir = runs_dir
        self.last_trace_dir: str = ""
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._busy = False
        self._current = ""
        self._pending_clarification: Optional[dict] = None

    # ------------------------------------------------------------------ state
    @property
    def busy(self) -> bool:
        with self._lock:
            return self._busy

    def log(self, text: str) -> None:
        if text:
            self.on_log(text)

    def _begin(self, what: str) -> bool:
        with self._lock:
            if self._busy:
                self.log(f"⏳ 正在执行「{self._current}」，请稍候或先点「停止」")
                return False
            self._busy = True
            self._current = what
            self._stop.clear()
            return True

    def _end(self) -> None:
        with self._lock:
            self._busy = False
            self._current = ""

    def stop(self) -> None:
        self._stop.set()
        self.log("⏹ 已请求停止：将在当前步骤结束（或当前观测 / 请求超时）后生效，不会继续执行动作。")

    def pending_clarification(self) -> Optional[dict]:
        """Return the pending clarification context (original task + question + answers) if any."""
        with self._lock:
            return dict(self._pending_clarification) if self._pending_clarification else None

    def clear_pending_clarification(self) -> None:
        with self._lock:
            self._pending_clarification = None

    def _load_cfg(self):
        cfg = load_config(self.config_path)
        if self.runs_dir:
            cfg.set("logging.runs_dir", self.runs_dir)
        return cfg

    def _runs_path(self) -> Path:
        try:
            base = Path(self.runs_dir or self._load_cfg().get("logging.runs_dir", "runs"))
        except Exception:
            base = Path("runs")
        if not base.is_absolute():
            base = Path.cwd() / base
        base.mkdir(parents=True, exist_ok=True)
        return base

    # ------------------------------------------------------------------ events
    def _emit_preview(self, caption: str, image) -> None:
        if image is None:
            return
        try:
            thumb = image.convert("RGB")
            thumb.thumbnail((980, 980))
            buf = io.BytesIO()
            thumb.save(buf, format="PNG")
            self.on_preview(caption or "", buf.getvalue())
        except Exception:
            pass

    def _on_event(self, kind: str, data: dict) -> None:
        if kind == "preview":
            self._emit_preview(data.get("caption", ""), data.get("image"))
            return
        text = format_event(kind, data)
        if text:
            self.log(text)

    # ------------------------------------------------------------------ tasks
    def run_task(self, task: str, dry_run: bool = False) -> bool:
        """Start a task in a worker thread. Returns True when the task was actually started.

        If the previous run ended with NEEDS_INPUT (planner asked a clarification question), the next input is
        appended as the user's clarification answer to the original task instead of starting from scratch.
        """
        raw = (task or "").strip()
        if not raw:
            self.log("⚠ 请先输入任务，例如：打开备忘录")
            return False
        with self._lock:
            pending = dict(self._pending_clarification) if self._pending_clarification else None
        if pending:
            base_task = str(pending.get("base_task") or raw)
            answers = list(pending.get("answers") or []) + [raw]
            effective = base_task + "\n\n用户补充说明（回答澄清问题）：\n" + "\n".join(
                f"{i}. {a}" for i, a in enumerate(answers) if str(a).strip()
            )
            display_task = base_task
        else:
            base_task, answers, effective, display_task = raw, [], raw, raw
        if not self._begin("任务" if not dry_run else "dry-run"):
            return False
        threading.Thread(target=self._task_worker,
                         args=(effective, dry_run, display_task, base_task, answers),
                         daemon=True, name="mcuaagent-task").start()
        return True

    def _task_worker(self, task: str, dry_run: bool, display_task: Optional[str] = None,
                     base_task: Optional[str] = None, answers: Optional[list] = None) -> None:
        cfg = None
        display_task = display_task or task
        answers = list(answers or [])
        try:
            cfg = self._load_cfg()
            mock = bool(cfg.get("decision.mock", False))
            llm_ok = bool(cfg.get("llm.base_url") and cfg.get("llm.model"))
            if mock:
                mode = "MOCK 2B"
            elif cfg.get("hint_pipeline.enabled"):
                mode = "Hint 异步架构（Planner 开始/replan + Predictor 只出 hint + 执行 API 纯坐标分离）"
            elif str(cfg.get("decision.api", "")).lower() == "deepseek":
                spec_n = int(cfg.get("speculation.width", 3) or 3) if cfg.get("speculation.enabled") else 0
                mode = f"DeepSeek 决策 @ {cfg.get('llm.base_url')}" + (f" · 超前推理窗口×{spec_n}" if spec_n else " · 同步")
            else:
                mode = f"2B @ {cfg.get('decision.url')}"
            llm = f"LLM {cfg.get('llm.model')} @ {cfg.get('llm.base_url')}" if llm_ok else "LLM 未配置（启发式单步 plan / 2B 弃权无兜底）"
            self.log(
                f"\n══════ {'DRY-RUN' if dry_run else '任务'}：{display_task} ══════\n"
                f"  {mode} · {llm} · max_steps={cfg.get('runtime.max_steps')} max_fallback={cfg.get('runtime.max_fallback')} · dry_run={dry_run}"
            )
            if answers:
                self.log(f"  [clarify] 已结合用户补充回答继续原任务：{str(answers[-1])[:120]}")
            self.on_state("running", {"task": display_task, "effective_task": task, "dry_run": dry_run})
            bundle = build_agent(cfg, on_event=self._on_event, runs_dir=self.runs_dir, should_stop=self._stop.is_set)
            if dry_run:
                self._dry_run(bundle, task)
            else:
                result = bundle.orchestrator.run(task)
                self.last_trace_dir = result.trace_dir or self.last_trace_dir
                rdict = result.to_dict()
                if result.status == "NEEDS_INPUT":
                    q = str(result.clarification_question or result.reason or "").strip()
                    opts = list(result.clarification_options or [])
                    with self._lock:
                        self._pending_clarification = {
                            "base_task": base_task or display_task or task,
                            "answers": list(answers),
                            "question": q,
                            "options": opts,
                        }
                    self.on_state("NEEDS_INPUT", {"task": display_task, "result": rdict,
                                                  "question": q, "options": opts})
                else:
                    with self._lock:
                        self._pending_clarification = None
                    self.on_state(result.status, {"task": display_task, "result": rdict})
        except Exception as e:
            with self._lock:
                self._pending_clarification = None
            self.log(f"✗ 运行异常：{type(e).__name__}: {e}\n{traceback.format_exc()[-1200:]}")
            self.on_state("ERROR", {"error": str(e)})
        finally:
            self._end()
            self.refresh_status()

    def _dry_run(self, bundle, task: str) -> None:
        cfg = bundle.cfg
        out_dir = self._runs_path() / f"dryrun_{time.strftime('%Y%m%d_%H%M%S')}"
        out_dir.mkdir(parents=True, exist_ok=True)
        obs = bundle.observer.observe("dry_run")
        plan = bundle.planner.plan(task, summarize_obs(obs))
        cq = str(getattr(plan, "clarification_question", "") or "").strip()
        if cq:
            from ..runtime.failure_explain import format_clarification
            opts = list(getattr(plan, "clarification_options", []) or [])
            msg = format_clarification(cq, opts)
            self.log(f"  [question] 需要向用户补充信息：{msg}")
            with self._lock:
                self._pending_clarification = {"base_task": task, "answers": [], "question": cq, "options": opts}
            self.on_state("NEEDS_INPUT", {"task": task, "question": cq, "options": opts,
                                          "result": {"status": "NEEDS_INPUT", "reason": msg,
                                                     "clarification_question": cq,
                                                     "clarification_options": opts}})
            return
        step = plan.current()
        cands = bundle.builder.build(obs, step.instruction if step else "")
        marks = render_marks(obs.screenshot, cands)
        obs.screenshot.save(out_dir / "obs.png")
        marks.save(out_dir / "marks.png")
        (out_dir / "obs.json").write_text(json.dumps(obs.to_dict(include_nodes=True), ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "plan.json").write_text(json.dumps(plan.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "candidates.json").write_text(json.dumps([c.to_dict() for c in cands], ensure_ascii=False, indent=2), encoding="utf-8")
        self.last_trace_dir = str(out_dir)

        self._on_event("obs", {"obs": obs, "step": 0, "phase": "dry_run"})
        self._on_event("plan", {"plan": plan})
        self._on_event("preview", {"image": marks, "caption": f"DRY-RUN · 候选 {len(cands)} 个 · {(step.instruction if step else '')[:34]}"})
        self.log(candidate_table(cands))
        if step is not None and step.action_hint == "open_app" and step.app_target:
            route = RouteResult(kind="choice", source="plan_direct", reason=f"该子目标为直接 open_app（{step.app_target}），dry-run 不调用 2B、不执行动作。")
        else:
            rule_done = bundle.rule_engine.rule_done(plan, obs)
            route = bundle.router.decide(
                task=task, obs=obs, plan=plan, candidates=cands, marks_image=marks, step_no=1,
                fallback_used=0, history=[], rule_done=rule_done, high_risk=bundle.safety.is_high_risk_step(step),
            )
            if route.decision is not None and route.decision.raw_excerpt:
                self.log(f"  2B raw: {route.decision.raw_excerpt[:300]}")
        (out_dir / "route.json").write_text(json.dumps(route.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        gr = getattr(route, "grid", None)
        if gr is not None:
            (out_dir / "grid.json").write_text(json.dumps(gr.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
            g_imgs = getattr(gr, "images", {}) or {}
            for nm, im in g_imgs.items():
                try:
                    im.save(out_dir / f"grid_{nm}.png")
                except Exception:
                    pass
        self._on_event("route", {"route": route, "step": 1, "candidates": cands})
        if gr is not None:
            self._on_event("grid", {"result": gr, "step": 1, "retry": 0})
            if g_imgs:
                self._on_event("preview", {"image": list(g_imgs.values())[-1],
                                           "caption": f"DRY-RUN · 网格定位 {getattr(gr, 'chain', '')[:40]}"})
        if route.kind == "choice" and route.choice:
            c = getattr(route, "candidate", None) or next((x for x in cands if x.id == route.choice), None)
            if c is not None:
                if getattr(c, "source", "") == "grid":
                    self.log(f"  → 将执行：点击网格定位点 {c.text}（dry-run 未执行）")
                else:
                    self.log(f"  → 将执行：点击候选 {c.id}「{c.text[:30]}」（dry-run 未执行）")
        self.log(f"  [dry-run] 未执行任何动作；输出目录：{out_dir}")
        self.on_state("DRY_DONE", {"task": task, "out_dir": str(out_dir)})

    # ------------------------------------------------------------------ quick actions
    def observe_once(self) -> None:
        if not self._begin("观察当前窗口"):
            return
        threading.Thread(target=self._observe_worker, daemon=True, name="mcuaagent-observe").start()

    def _observe_worker(self) -> None:
        try:
            cfg = self._load_cfg()
            obs = Observer(cfg).observe("inspect")
            cands = CandidateBuilder(cfg).build(obs, "")
            marks = render_marks(obs.screenshot, cands)
            self._on_event("obs", {"obs": obs, "step": 0, "phase": "inspect"})
            title = ((obs.window.title if obs.window else "") or "")[:30]
            where = "整屏" if getattr(obs, "mode", "window") == "screen" else "窗口"
            self._on_event("preview", {"image": marks, "caption": f"观察（{where}）· {obs.app_name}「{title}」· 候选 {len(cands)} 个"})
            self.log(candidate_table(cands))
        except Exception as e:
            self.log(f"✗ 观察失败：{e}")
        finally:
            self._end()

    def check_permissions(self) -> None:
        if not self._begin("权限检查"):
            return
        threading.Thread(target=self._permissions_worker, daemon=True, name="mcuaagent-perms").start()

    def _permissions_worker(self) -> None:
        try:
            statuses = PermissionManager().check_all(include_capture_test=True, check_automation=False)
            self.log("[权限检查]\n" + format_permission_report(statuses))
            self.on_badge(self._badge_from_cfg_and(statuses))
            if not PermissionManager.all_required_granted(statuses):
                self.log("  → 在终端运行 `mcuaagent permissions --open` 可打开对应系统设置；授权后如仍失败请重启本 App。")
        except Exception as e:
            self.log(f"✗ 权限检查失败：{e}")
        finally:
            self._end()

    def probe_2b(self) -> None:
        if not self._begin("2B 探针"):
            return
        threading.Thread(target=self._probe_worker, daemon=True, name="mcuaagent-probe").start()

    def _probe_worker(self) -> None:
        try:
            from ..cli import cmd_probe_2b

            cfg = self._load_cfg()
            ns = argparse.Namespace(config=self.config_path, url=None, instruction="点击搜索框", mock=bool(cfg.get("decision.mock", False)))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cmd_probe_2b(ns)
            out = buf.getvalue().rstrip()
            self.log("[2B 探针]\n" + out + ("" if rc == 0 else f"\n  （退出码 {rc}）"))
        except Exception as e:
            self.log(f"✗ 2B 探针失败：{e}")
        finally:
            self._end()
            self.refresh_status()

    # ------------------------------------------------------------------ status badges
    @staticmethod
    def _badge_from_cfg_and(statuses=None) -> str:
        parts = []
        if statuses is not None:
            by_key = {s.key: s for s in statuses}
            ok = all(by_key[k].granted for k in ("accessibility", "screen_recording") if k in by_key)
            parts.append(f"权限 {'✓' if ok else '✗'}")
        return " · ".join(parts)

    def refresh_status(self) -> None:
        threading.Thread(target=self._badge_worker, daemon=True, name="mcuaagent-badge").start()

    def _badge_worker(self) -> None:
        try:
            cfg = self._load_cfg()
            pm = PermissionManager()
            ax_ok, _ = pm.accessibility()
            sr_ok, _ = pm.screen_recording()
            perm = "✓" if (ax_ok and sr_ok) else "✗"
            if bool(cfg.get("decision.mock", False)):
                reach = "mock"
            else:
                client = DecisionClient(cfg)
                try:
                    ok, _ = client.tcp_reachable()
                finally:
                    client.close()
                reach = "可达" if ok else "不可达"
            llm = "已配置" if (cfg.get("llm.base_url") and cfg.get("llm.model")) else "未配置"
            contacts = cfg.section("safety").get("allowed_contacts") or []
            self.on_badge(f"权限 {perm} · 2B {reach} · LLM {llm} · 白名单 {len(contacts)} 人")
        except Exception as e:
            self.on_badge(f"状态检查失败：{str(e)[:60]}")
