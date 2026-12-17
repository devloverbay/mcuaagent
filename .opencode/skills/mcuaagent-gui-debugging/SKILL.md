---
name: mcuaagent-gui-debugging
description: Debug and operate the MCUAAgent macOS GUI agent (all-DeepSeek multimodal mode, 2–3 request speculative look-ahead pipeline, config profiles, trace analysis). Use when MCUAAgent GUI runs the wrong config, clicks/typing fail, Calendar/Notes/Chrome tasks false-succeed or loop, prediction misses/rollback need checking, or when adding/fixing GUI automation behaviors in this repo.
license: MIT
---

# MCUAAgent GUI debugging playbook

MCUAAgent (`/Users/apple/InnoPt/LLMandVLXcua`) is a macOS GUI agent. This skill captures
real failure modes fixed during the all-DeepSeek + speculative look-ahead work
(branch `feat/all-deepseek-speculative`). Apply these checks first before hunting elsewhere.

## 0. Golden rules

1. **Config profile beats shell env**: users often paste `VAR=... \` lines that never reach the
   process. Always launch CLI/GUI with `-c configs/<profile>.yaml`, then verify the active config
   in the new run's `task.json`.
2. **Trace is truth**: `runs/<timestamp>_<task>/task.json` → `config`; `step_*_route.json`,
   `step_*_action*.json`, `step_*_verification.json`, `spec_events.json`, `timings.json`,
   `final.json`. Read these before theorizing from GUI log text.
3. **SafetyGuard blocks message sends by default**: `type_and_send`/`send` + Return requires
   `MCUAAGENT_ALLOWED_CONTACTS` and a whitelisted chat title. Never lower safety to "fix" a timeout;
   use `type_and_enter` for non-message Enter (see §4).
4. **Speculation never bypasses real verification**: predictions only pick candidates; actions are
   still serial, SafetyGuard-checked, and verified after `observe_after`. On any prediction or
   verification failure, roll back the look-ahead window and recover with a single sync API call.

## 1. Which config/profile is running?

| Profile | Mechanism |
| --- | --- |
| `configs/default.yaml` | default: VLX Decide API + grid-only clicks (`grid.enabled: true`, `only_clicks: true`) |
| `configs/local_cuda_2b.yaml` | local/CUDA VLX-Decide-2B via `legacy /v1/systemone`, `image_max_side: 768`, grid off |
| `configs/all_deepseek_speculative.yaml` | all-DeepSeek multimodal (`decision.api: deepseek`) + 2–3 request look-ahead speculation |

```bash
.venv/bin/mcuaagent doctor -c configs/all_deepseek_speculative.yaml
.venv/bin/mcuaagent run "任务" -c configs/all_deepseek_speculative.yaml --dry-run
.venv/bin/mcuaagent run "任务" -c configs/all_deepseek_speculative.yaml
.venv/bin/mcuaagent gui -c configs/all_deepseek_speculative.yaml
```

- Runner started with a stale config after killing/restarting: old GUI processes can keep running;
  check `ps aux | grep mcuaagent`, kill your own old GUI, relaunch with `-c`.
- Local overrides (endpoints, keys) live in ignored `.env`; profiles must never hardcode private
  tunnel URLs or tokens.
- Overlay profiles use `_base: default.yaml`; explicit keys in a `_base` profile beat `.env` values,
  while real shell env still wins. `MCUAAGENT_DECISION_IMAGE_MAX_SIDE` etc. are supported overrides.

## 2. Symptom → root cause checklist

| Symptom | Likely cause / fix |
| --- | --- |
| Web quiz/page: DeepSeek clicks `A：正确` static text repeatedly, no state change | Chrome AX gives content text/`AXGroup` only `AXShowMenu`/`AXScrollToVisible`; they are NOT clickable controls. `is_interactive_node` now requires click roles or strong actions (AXPress/AXOpen/AXConfirm/AXPick); static text no longer fills candidates/OCR-sparse count. Real A/B choice buttons are tiny controls near "请选择：A B" — vision grounding prompt explicitly says locate actual clickable button/radio, not display text; profile reduces `shortcuts.max_candidates` to 6 so page controls aren't crowded out of top-20. |
| Spreadsheet/WPS cells: pasted `姓名 学号 ...` all land in one cell or AXValue verify fails for multi-line text | Planner prompt requires TSV in text_intent: `\t` between columns, `\n` between rows, pure values only (`90`, not `语文90`); `write_text` prompt preserves tabs/newlines. Table tasks must not use a whole space-joined row as `done_rule text_visible`; use app + window title / single short cell. WPS grid cells often aren't exposed in AX — cell clicks need vision grounding. |
| Auto-reflection promoted unsafe advice ("放宽规则优先通过"/"忽略 noul") | `reflection._extract_pm` detects unsafe-advice regex, sets `is_generalizable=false`, confidence≤0.3, clears lesson, replaces fix with safe guidance; never promotes. Reflection prompt forbids weakening safety/verification. Existing bad entries cleaned from `.opencode/skills/mcuaagent-failure-lessons` (skill removed if no promoted entries). |
| Agent says app not found | Do not blindly retry `open -a` — first run discovery: `mcuaagent apps --installed` (scan all .app + mdfind) or `mcuaagent apps --search "<name>"` (fuzzy ranking). `apps.open_app()` now auto-tries high-similarity installed apps after command discovery; the runner logs `[apps] 未找到「X」，命令扫描本机已安装应用，相近候选：...` and writes trace event `app_discovery`. Fix config aliases for frequently used mismatches (e.g. WPS Office → wpsoffice.app, bundle com.kingsoft.wpsoffice.mac). |
| `open -a: Unable to find application named 'WPS Office'` (but WPS is installed) | Bundle filename is `/Applications/wpsoffice.app` (bundle id `com.kingsoft.wpsoffice.mac`; Spotlight `kMDItemDisplayName` = "WPS Office", Info.plist CFBundleDisplayName is only `wpsoffice`). Fixed via WPS aliases in `configs/default.yaml` + `apps._find_installed_app_path()` fallback (Info.plist names + Spotlight `mdfind` display name → `open -a <path>`). Inspect app: `defaults read /Applications/foo.app/Contents/Info CFBundleDisplayName CFBundleIdentifier; mdls -name kMDItemDisplayName /Applications/foo.app`. |
| GUI header says `2B @ api.om-agent.cn` even with DeepSeek profile | Old GUI binary or stale header; check `task.json config.decision.api`. Controller header now shows `DeepSeek 决策 · 超前推理窗口×N`. Restart GUI with `-c`. |
| Save dialog step `type_and_enter` fails with `UNKNOWN(send_text_visible) noul≈0` even after file saved | `type_and_enter` submits a non-message form/dialog; it must NOT go through the send-text-visible rule. Runner now sets `sent=True` only for `type_and_send/send` and passes `typed_text=""` for non-send press_key, so verification uses generic state_changed/window-title change instead of searching for the filename text (which disappears once the dialog closes). Planner prompt also says: save dialog = click filename field (click, need_text) → separate click Save button, avoid type_and_enter. Logs now show the full action chain via `step_*_action_chain.json`. |
| Nothing happens after typing URL / title then Enter | Planner marked step `type_and_send`; SafetyGuard blocked Return with `send_no_whitelist`. Fix: planner must use `type_and_enter` for URL/search/calendar/notes; only chat/mail uses `type_and_send`/`send`. Trace: `step_*_action_final.json` (`safety_rule: send_no_whitelist`). |
| Log only shows first action, hides type/Enter failure | Runner must emit full chain `actions=[action, final_action]`; verify `step_*_action_final.json`. |
| False SUCCESS mid-plan (`done=0.98`, steps 4/8) | Never accept noul `done` until `plan.is_finished()` (completion-check phase); ignore early done in `DecisionRouter._noul_done_allowed` and note "忽略2B done". |
| Calendar/quick popover says no candidate controls, OCR off | Popover is not in Calendar AX tree; menu-bar `AXMenuBarItem`s were counted as interactive and suppressed OCR. Observer now excludes `AXMenuBar*`/`AXMenuItem` from sparse count; candidate builder demotes menu-bar items unless instruction mentions 菜单/退出/偏好设置/全屏. |
| Typed text appends to leftover text (e.g. `回学校早八`) | Focused field had old content; enable `execution.select_all_before_type: true` (presses ⌘A before paste) in the profile. |
| Model picks menu bar "编辑/日历", ignores window buttons | Demote AXMenuBarItem/AXMenuItem score by 0.28 when no menu intent; prefer AX/OCR window controls. |
| Prediction misses (`target_miss:0.00`) / repeated replans / timeout | Cancel look-ahead window immediately; solve the problematic step with ONE synchronous grounded DeepSeek call; only after it verifies resume prediction for next step. Guard identical replans and stop to avoid burning `max_steps`. |
| Speculative click passed by rule `state_changed` but noul≈0 | Require noul agreement for speculative clicks (`speculation.require_noul_agree`): if `noul_score` exists and `< θ_verify` (0.6), mark failed and rollback/retry. |
| Long multi-app task hit rate drops / 50s+ | Normal: misses invalidate the window; keep `width=3` only for ≥5 predictable steps, split monolithic tasks, inspect `spec stat` `hit/miss/cancelled` in `timings.json` / `[finish] breakdown`. |
| Heavy obs/OCR/verify time | Tune profile: `verify.settle_ms: 120`, `stable_max_ms: 250`, `stable_poll_ms: 80`; reuse initial obs for direct `open_app` step 1; noul remains serial (~1s) unless merged/speculated. **Keep `ocr.recognition_level: accurate`** for Chinese UIs: `fast` produced garbled OCR on Notes (`é •E• ...`), making candidates useless. |
| Speculative hit selected Dock icon "备忘录" for target "备忘录窗口左上角的绿色全屏按钮" | Reconcile must not match an `AXDockItem` (or menu-bar item) unless target mentions 程序坞/dock/菜单; short-label containment needs quotes 「…」 / high coverage / button-like role. Fixed in `reconcile_prediction`; returns `target_miss` now. |
| Notes window AX tree truncated with buttons `bbox=None`; toolbar 全屏/标记 buttons missing | Notes AX may be huge/partial. Vision fallback (`vision.enabled: true`) now handles icon-only/missing controls: prediction miss -> cancel window -> single sync DeepSeek candidate call -> if still no valid candidate, `DeepSeekDecisionClient.ground_point()` asks the clean screenshot for norm1000 x/y (optional zoomed-crop refine) -> synthetic `Candidate(source="vision")` clicked with CGEvent + occlusion check; SafetyGuard judges vision points from the subgoal like grid points. Trace: `step_*_vision.json`, log `[vision] ...`. Still no freehand drawing action: "画小熊猫" as click steps is unsupported. |
| Speculative hit selected Dock icon "备忘录" for target "备忘录窗口左上角的绿色全屏按钮" | Reconcile must not match an `AXDockItem` (or menu-bar item) unless target mentions 程序坞/dock/菜单; short-label containment needs quotes 「…」 / high coverage / button-like role. Fixed in `reconcile_prediction`; returns `target_miss` now. |
| Local MPS 2B very slow (13s full screen) | Vision tokens scale with pixels; 768px ~3s, 448px ~1.3s; use CUDA/LAN 2B or `image_max_side: 768`. Never grid-click legacy 2B: legacy bbox is `[x,y,w,h]`, local model expects `[x1,y1,x2,y2]`. |

## 3. All-DeepSeek + speculative architecture (what is implemented)

- `mcuaagent/decision/deepseek_client.py`: DeepSeek Flash multimodal `decide / decide_merged / noul`
  and `complete_json` SSE streaming; `reasoning_effort: none` is fast (~0.5–1.2s at 768px).
- `mcuaagent/runtime/speculation.py`: `SpeculativeEngine` with `width` 2 or 3 in-flight requests.
  Worker 0 sees real marks image + candidate ids; workers 1..W-1 are told previous steps succeeded and
  predict semantic `target_text / shortcut / text / expect`. Events: `start / delta / ready /
  reconciled`; `spec_events.json` holds the stream. `reconcile_prediction()` maps predictions to
  real candidates by id, shortcut, or text similarity.
- `mcuaagent/runtime/speculative_runner.py`: Serial real execution + look-ahead window.
  - Hit → execute without new model call.
  - Prediction miss/timeout/error → cancel whole window, one synchronous DeepSeek `decide` solves
    the current step; after verification passes, start fresh window for next step.
  - Verification fail → rollback specs from next step (`_rollback_speculation`), enter
    `force_sync_step` so retries of this step use single sync calls; replan after max retry; identical
    replan stops. `spec_rollback` / `spec_sync_fallback` trace events.
  - Never execute speculative future actions optimistically; a wrong click cannot be undone in general.
- Enable only via profile `configs/all_deepseek_speculative.yaml` (`speculation.enabled: true`,
  `decision.api: deepseek`, grid off).

## 4. Planner / Safety / Executor invariants

- `PlanStep.action_hint` values: `click`, `right_click`, `double_click`, `open_app`, `scroll`, `draw`, `type_and_enter`, `type_and_send`, `send`.
  - Left click: AXPress first if available, then CGEvent left click. `right_click` / `double_click` skip AXPress and use CGEvent (`mouse_click(button="right", clicks=1)` / left clicks=2) with the same occlusion check. Right-click context menus are popup windows: if AX/OCR candidates after the click don't show the menu items, use vision fallback or keyboard menu navigation.
  - `click` + `need_text=true`: click field, type text, do NOT press Enter.
  - `type_and_enter`: click field, type, press Return (address bar, search, calendar title, notes);
    SafetyGuard's send whitelist does NOT apply.
  - `type_and_send` / `send`: chat/email only; Return goes through `check_send` whitelist + rate
    limit. Never mark URL/search/calendar fields with these.
- Runner/Orchestrator must press Return for `type_and_enter` too; emit all sub-actions.
- After every action: `observe_after` → `verifier.verify` → if failed rollback specs and retry
  (`max_retry`) → replan. `rule_first` still allows weak state_changed PASS, so speculative click
  requires noul agreement when noul is present.
- OCR sparse trigger excludes Dock and menu bar roles; candidate builder demotes menu bar items
  unless instruction contains `菜单 / menu / 退出 / 偏好设置 / 关于本机 / 全屏`.
- Text entry: `execution.select_all_before_type: true` presses ⌘A before paste to replace leftovers.
- Scroll/swipe (`action_hint: scroll` or CLI `mcuaagent scroll`):
  - config `scroll.unit` (`line|pixel`), `scroll.duration_s` (default 0.35s, 0=single event),
    `scroll.speed` (>0: total distance = speed × duration_s along sign(dy, dx); 0=use dy/dx),
    `scroll.frequency` (default 60 Hz); env `MCUAAGENT_SCROLL_*` override.
  - plan step fields: `scroll_dy` (negative=down, positive=up), `scroll_dx`, `scroll_duration_s`,
    `scroll_speed`, `scroll_unit`. Defaults if omitted: dy=-10, rest from config.
  - `mac_input.scroll()` interpolates via cumulative rounding over duration (smooth CGEvent stream).
  - Scrolling changes the viewport: after a verified scroll the runner cancels stale look-ahead
    predictions and starts a fresh window from the post-scroll observation.
  - Direct CLI: `mcuaagent scroll --dy -20 --duration 0.6 --speed 40 --unit line`
    (`--speed 0` uses dy/dx as total; `--no-move` skips observation/window centering).
- Freehand drawing (`action_hint: draw`, config `draw.enabled: true` only in all-DeepSeek profile):
  - Planner outputs `draw` + instruction describing what to draw (never click/scroll fake steps).
  - `DeepSeekDecisionClient.plan_drawing(clean_screenshot, instruction, state, context)` asks DeepSeek for JSON:
    `{"canvas_norm":[x0,y0,x1,y1] (screen norm1000), "strokes":[{"closed":bool,"smooth":bool,"duration_s":optional,"points":[[x,y],...] (0..1000 rel canvas)}]}`.
    Trace: `step_*_draw_plan.json`; log `[draw] DeepSeek 生成绘图 JSON ...`.
  - `ActionExecutor.draw_strokes()` maps canvas/strokes to global points and calls `mac_input.draw_polyline()` (Catmull-Rom smooth + arc-length resample + real CGEvent mouse down → dragged → up), supports `draw.duration_s` (0=auto), `draw.speed` px/s, `draw.frequency`, `draw.stroke_pause_s`.
  - Verification: `RuleEngine` checks pixel change inside the canvas bbox with `draw.pixel_diff_threshold` (default 0.002) → `draw_pixel_change` PASS, else UNKNOWN → noul.
  - SafetyGuard treats `draw` points like grid/vision (judged from subgoal keywords). After drawing, look-ahead window is cancelled/restarted from real observation.
  - Direct CLI: `mcuaagent draw -c configs/all_deepseek_speculative.yaml --deepseek "画一只简笔画小熊猫"`
    or `mcuaagent draw --json plan.json [--canvas x0 y0 x1 y1] [--duration D] [--speed S]`.

## 4.4 Hint 异步管线（`hint_pipeline.enabled: true`，默认用于 all_deepseek profile）

- 三/四角色（`mcuaagent/runtime/hint_runner.py` + `mcuaagent/decision/hint_clients.py`）：
  - Planner API（`LLMPlanner`）：仅开始 + replan。
  - Predictor API（`PredictorAPIClient`，独立 endpoint/model 可配 `hint_pipeline.predictor.*`）：输入 goal + plan + executed + 最新截图；只输出文本 hint（`action/target/context/done_when/text/keys/confidence`）与 `step_index/task_complete/needs_replan/prev_step_ok`，**不输出坐标**。
  - 本地 async Executor 循环（asyncio）：收到 hint 后调用执行 API；动作走 SafetyGuard + 单写者 OS 执行；用截图对比判单步。
  - 执行 API（`ExecutionAPIClient`，独立 endpoint/model `hint_pipeline.execution.*`）：只收 hint + 一张当前截图 + 最近尝试；当 `hint_pipeline.grid.enabled=true`（默认）时用**矩阵/网格定位**：L1 整屏 8×8 标注格 `g1_xx` 选格 → L2 选中格外扩 25% 放大后 12×12 子网格 `g2_xxx` 选格（DeepSeek 选格比直接估整屏坐标准得多，解决红绿灯/小按钮点偏）；点击点默认取 L2 子格中心，可选 `point_norm` 只在放大图内且落在所选子格附近时作格内精修（`grid.refine_point`）。`grid.enabled=false` 才退回旧的整屏 `point_norm` 直接坐标协议；找不到目标返回 not_found/ambiguous，不瞎猜。
- 观测是 **纯截图 + CGWindow 元数据**（`capture_light_observation`，~200ms），不读 AX 树、不跑 OCR、不建候选/marks；点击仍走 CGEvent，坐标来自矩阵定位（`image_pil` 原始高清截图用于裁剪放大，L1/L2 网格图发送给执行 API；`[执行 API] ... grid=g1_23→g2_005(格子中心|精修)`，trace 的 `execution.json` 含 `grid_chain/grid_refined`；`grid_used=true` 的 `bbox_norm` 是 L2 子格区域作 ROI）。local `point_candidate` 绑定点击点顶层窗口，跨 app 遮挡直接拒绝。`obs.window` 选前台 app 的**主窗口**（同 pid 中优先有标题且面积大者），避免把 Safari 地址栏下拉/收藏弹层这类独立 layer-0 小弹窗当成主窗口。Hint runner 启动时对初始截图做**稳定等待**（`obs.initial_stabilize_ms` 800、每 120ms 复查、整屏帧差 ≤ `obs.initial_stable_diff` 0.002 才用该帧规划/首步，最多等 800ms）：否则可能截到窗口/侧边栏/桌面过渡动画中的错位画面（如 Safari 红绿灯在屏幕外），首击偏掉且 ROI 大面积变化被误判 CHANGED。
- 动作后**单步成功 = 图片对比有变化**：ROI 来自执行 API `bbox_norm`（否则点 ± `roi_margin_norm`），`region_diff_ratio > hint_pipeline.pixel_diff_threshold`（默认 0.004）或 app/title/窗口面积有意义变化 → CHANGED；**仅 window_id 切换（弹层/下拉出现或消失）且标题/面积未变不算成功**，回落到像素对比；ROI 没变化再看整帧变化（full_frame_diff）。UNCHANGED 会延迟复核：普通动作 `recheck_delay_ms` 一次；导航动作（type_and_enter/type_and_send/Return）用 `navigation_settle_ms(600) + navigation_rechecks(6) × navigation_recheck_delay_ms(500)` 轮询等待慢网加载，直到截图真的变化；仍无变化则记录 attempts 回问 Predictor（同一 hint 连续失败 3 次强制 replan；相同计划 replan 拦截）。
- **失败/重试必须用最新截图**：失败 attempt 的 after 截图会成为下一 attempt 的 before 和下一次 Predictor 的截图（避免 Predictor 看旧图反复给同一 hint）；同一 hint 重试若执行 API 给出与上次失败完全相同坐标且截图未变，直接跳过重复点击（`[执行 API] ... 跳过重复点击`），让 Predictor 换策略。
- **合成快捷键必须显式按/放修饰键**（`mcuaagent/mac/input.py::press_key`）：以前只给 `cmd+v` 的 v keyDown/keyUp 设 Command flag，没发 Command 自己的 keyDown/keyUp，导致 WindowServer/AppKit 里 Command 残留；紧接着的普通 `return` 变成 **Cmd+Return**，Safari 地址栏会“在新标签页打开 URL”，当前标签仍停在起始页，于是 `type_and_enter` 一直新建标签页/被 Predictor 判没生效重复输入。修复：按顺序发修饰键 keyDown（flagsChanged）→ 主键 down/up（带组合 flags）→ 逆序修饰键 keyUp（逐步清 flags）→ 额外 flags=0 的清理事件；`tests/test_keyboard_events.py` 断言序列与 flags。
- **直接执行第一步（`hint_pipeline.direct_first_step: true`）**：Planner 给出计划后不先同步调 Predictor；直接从 `plan.steps[0]` 合成 hint（open_app→app_target/instruction，click/right_click/double_click→instruction，type*→instruction+text_intent，scroll→step scroll 参数），立刻进入执行并同时发出 Predictor 预取（成功+失败分支）。首步若 open_app 目标已在前台则跳过 direct，交给 Predictor 判完成/下一步。日志 `[direct] 按计划直接执行第一步...`、timings `direct_first_steps`。
- **超前预取（`hint_pipeline.speculative_prefetch: true`，解决推理等待）**：收到当前 hint 后立刻在后台用 asyncio 发下一次 `PredictorAPIClient.predict(speculative=True)`——输入当前截图 + `executed` 末尾追加一条“假设当前 hint 已成功(CHANGED)”的虚拟记录，与当前执行 API + 本地动作 + settle/截图并行；成功后再消费已就绪的下一步 hint，命中时无需等 Predictor（`[spec] 启动/命中/提前就绪 ... hidden`）。`speculative` 提示要求 Predictor 不因旧截图否定上一步/重复当前动作，只预测下一步；完成/重规划结论不直接采用，必须用真实截图重新判定。若预取 hint 与刚成功的 hint 完全相同（action/target/text/keys 签名一致，旧截图预取常见）会丢弃并同步问 Predictor，避免重复输入/重复点击。
- **失败分支预取（`speculative_prefetch_failure: true`）**：同一 hint 执行期间同时发第二条 Predictor 请求 `speculative=True, speculative_failure=True`（虚拟 UNCHANGED 记录 + previous_failure，提示换策略/不要重复失败 hint）；hint 失败时取消成功分支、直接消费失败分支 hint（`[spec] 失败后使用超前预测 hint`），不再同步等 Predictor。若失败分支超时/重复失败 hint/无效/已触发 replan 则丢弃回退同步 Predictor；失败分支同样有 `prefetch_wait_ms` 上限与停止轮询。timings `fail_prefetch_calls/ms/hits/misses/hidden_ms`。代价：每步最多额外 1 个并行 Predictor 请求。
- 若预取返回 `task_complete`，真实动作校验 CHANGED 后先用本地 `rule_engine.rule_done` 对真实截图做客观校验，显式 done_rule 通过则直接 SUCCESS（`done_source=done_rule_fast`）；否则视为未命中。**不要无限 await 预取**：动作成功后最多等 `prefetch_wait_ms`（默认 2000ms），每 30ms 轮询 `should_stop` 以立即响应停止；超时取消并同步问 Predictor（曾出现预取 17.4s 把后续步骤和停止按钮一起卡住）。timings：`prefetch_calls/prefetch_ms/prefetch_hits/prefetch_misses/prefetch_hidden_ms/fast_completion`。
- **完成判定双重校验**：Predictor 的 `task_complete` 前要逐项核对用户任务/`done_rule`（例如 example.com ≠ example.org，页面标题/内容相似不算完成）；本地还会用 `rule_engine.rule_done(plan, last_obs)` 对显式 done_rule 做客观校验（可能惰性 OCR 一次，仅完成判定，不用于定位/点击），不满足则拒绝完成、把 `done_rule` 未满足原因作为 `previous_failure` 回问 Predictor（连续 3 次仍不满足判 VERIFY_WRONG）。
- **防 Agent 点到自己的悬浮 HUD 而误停止**：三层修复——
  1) `HintPipelineRunner._top_window_at` 与 `mac/windows.hit_test_window_at` 都跳过 `pid == os.getpid()` 的本进程窗口（自己 GUI/悬浮 orb/输入条），否则点击浏览器地址栏中心等位置时会把候选绑定到自己的 HUD（`candidate.pid=自身`），`hit_test` 又放行 → 实际点击打到 orb 触发 `controller.stop()` 自停；
  2) `mac/input.py` 新增 `set_synthetic_click_shield(cb)`：`mouse_click`/`mouse_drag`/`draw_polyline`/`scroll` 发送合成鼠标事件前 `shield(True)`、结束后 `shield(False)`；
  3) GUI 在 `finish_launch` 注册 `_hud_click_shield`，worker 线程通过 `performSelectorOnMainThread_withObject_waitUntilDone_("setClickThrough:", NSNumber(bool), True)` 同步设置 `CallHud.setClickThrough_` → 仅在这些合成事件期间把所有 HUD 面板 `ignoresMouseEvents=True`（点击穿透到目标 app），之后恢复，因此用户物理点击 orb/输入框仍可手动停止/收起，Agent 合成点击永远不会打到自己。
- **配色改暖色毛玻璃（去掉紫/蓝）**：`orb.py` 调色板改为 GOLD/AMBER/CORAL/ROSE/PEACH/GREEN/RED，`ORBIT=[GOLD,AMBER,CORAL,ROSE,PEACH,GOLD]`；accent_rgb：idle=PEACH、speaking=CORAL、thinking=AMBER、success/listening=GREEN、error=RED；orb 虹膜金→琥珀→珊瑚渐变，shimmer 金色，`HudButton`/`HudIconButton` primary 为琥珀→珊瑚渐变。输入胶囊也改为真毛玻璃：`NSVisualEffectView(HUDWindow, BehindWindow, darkAqua)` 圆角 22px 作底 `glass` + `GlassSheenView`（白色 sheen/顶部高光/rim）+ 暖白占位/输入文字，`CallTypingView.drawRect_` 不再画深蓝胶囊；收缩成键盘按钮时 glass 变成 42×42 圆形 backdrop。状态 pill 仍自适应宽度（min128/max520），tint 跟着暖色 accent。
- **无需 GUI 动作的输入直接回答（direct_answer）**：`LLMPlanner._system_plan` 要求 Planner 先判断用户输入是否需要操作 GUI；纯聊天/问候/知识问答/翻译/写作/算术等直接返回 `{"kind":"answer","answer":"..."}`（也接受 `answer/reply/response` 字段），`normalize_plan` 生成 `Plan(steps=[], direct_answer=...)`；`HintPipelineRunner` 在规划后立刻 `SUCCESS done_source="direct_answer"`（不调 Predictor/执行 API/不做任何动作），`TaskResult.reason=answer`；GUI 的 AI 气泡显示这条回答，pill 显示「已回答 · xx s」。Orchestrator / SpeculativeRunner 也同样短路处理 direct_answer。CLI `mcuaagent run "你好，介绍一下你自己"` 实测 ~1.5s 直接回答。
- **自由绘制 `draw` 已接入 Hint 管线**：Predictor 可输出 `{"action":"draw","target":"画布区域","text":"要画的内容（如：一只简笔画小熊猫）"}`（旧版没有 draw，画熊猫会退化成 click/scroll）；本地 Executor 调 `ExecutionAPIClient.plan_drawing(hint, 截图, previous_attempts)`（独立执行 API 异步）让 DeepSeek 输出 `canvas_norm + strokes` JSON（`parse_drawing_reply` 校验/裁剪 0..1000 点、最多 80 笔画），再调 `ActionExecutor.draw_strokes()` 用真实 CGEvent 按下-拖动-抬起绘制（Catmull-Rom 平滑、`draw.*` 配置）；验证用 canvas bbox 作 ROI，阈值 `min(hint_pipeline.pixel_diff_threshold, draw.pixel_diff_threshold=0.002)`；日志 `[执行 API] ... action=draw canvas=... strokes=N points=M`，trace `_tryN_execution.json` 含 strokes。Predictor 提示要求：若还没进入绘图模式（底部标记/画笔工具栏未出现），先 click/key 打开标记工具，下一步再给 draw；不要点击画布/滚动代替绘制。`plan_drawing` 也支持超前预取（绘制耗时期间下一步 hint 已就绪）。
- **绘制验证与绘制模式恢复（2026-12 修）**：
  - 旧 draw 验证只看 canvas ROI 像素比例（阈值 0.002）：细线笔画只占 0.05–0.2% 会被误判 UNCHANGED → 反复重试/重复画；相反，“退出绘图模式导致底部标记工具栏消失/文本光标闪烁”这种大 UI 变化又被 full-frame fallback 误判 CHANGED。现在 `hint_runner._draw_stroke_diff` 按执行 API 给的 `canvas_norm + strokes` 重算全局笔画折线，在全分辨率截图上沿路径每点取样 ±6pt patch 检测墨迹像素变化（`draw_path_fraction >= 0.4` 或路径 bbox 内高分辨率 diff ratio > `draw.pixel_diff_threshold` 才 CHANGED）；draw 不再用 full-frame fallback，也不会把工具栏/光标变化当成画上了。
  - Notes 手绘是 inline drawing 对象：mouse-down 起点落在现有绘图对象上边界（如 y<117pt）之外会立刻退回文本编辑（底部标记工具栏消失、出现与绘图行等高的文本光标），之后所有 draw 都无效。`plan_drawing` prompt 要求 canvas_norm 落在正文可见绘图区、已有笔迹时所有 stroke 起点必须落在现有笔迹/绘图对象内部；Predictor prompt 要求绘图任务画出可辨认图形即 task_complete（不追求完美对称/独立无重叠），draw UNCHANGED 时先看绘图工具栏是否消失，消失就先 click 工具栏“标记/绘图”按钮（圆圈内笔尖图标）重新进入，有弹窗先关闭，不要臆造快捷键（cmd+shift+a 不是标记快捷键）。
  - draw 动作不启动/不消费超前预取（`_run_async` 中 `action == "draw"` 跳过 `_start_prefetch`；成功/失败分支也会丢弃旧截图预取），因为绘图结果必须由 Predictor 看最新截图判断，否则旧图预取会不断复读同一 draw hint。
  - 达到 `max_hints` 后不再直接 TIMEOUT：循环顶部会用最新真实截图做最后一次 Predictor 完成检查（并跑 done_rule），最后一步刚画完也能正常 SUCCESS；超前预取指向完成且 done_rule 通过也会在 max_hints 检查前先判完成。
- 日志：`Hint 异步架构（...纯坐标分离）`、`[predictor] step_index=...`、`[hint #N] ...`、`[执行 API] attempt=... point=...`、`[verify] single-step=CHANGED|UNCHANGED ratio=...`；trace：`step_XXX_hint.json / _tryN_execution.json / _tryN_action.json / _tryN_after.png / _tryN_verify.json`、`timings.json`（predictor/execution_ms、calls、hints、attempts、CHANGED/UNCHANGED、replans）。
- 其他 Hint 动作：Predictor 可输出 `wait`（`wait_ms` 200–5000，页面加载/动画时自动等待后重新截图预测；Predictor 既不给 hint 也不完成/重规划时 runner 自动 wait 800ms 再问），`key` 的 keys 必须是合法组合键（非法如「Safari 当前标签页」会被判 invalid_hint 回问，不会盲按）。
- 全屏 Dock/Notification Center 的 layer20/21 全屏透明 overlay 不再被 `hit_test_window_at` 当成点击目标（Dock 底部 90pt 图标带除外）；否则 Safari 地址栏会被误报 `occluded_by:程序坞/通知中心`。
- 配置：`configs/all_deepseek_speculative.yaml` 的 `hint_pipeline:`（enabled true、speculative_prefetch true、prefetch_wait_ms 2000、grid.enabled true / l1_grid 8 / l2_grid 12 / l2_pad_ratio 0.25 / refine_point true、image_max_side 1024、max_attempts 2、max_hints 25、navigation_settle_ms 600、navigation_recheck_delay_ms 500、navigation_rechecks 6、predictor/execution 独立 base_url/model/keys，留空复用 llm.*）。`speculation.enabled` 仅旧 runner 用；factory 优先 hint_pipeline。
- 性能：串行版本每步 Predictor 1.7–2.0s + 执行 API 1.4–1.5s + 本地动作/截图约 1s ≈ 4–5s/步；超前预取后除首步外 Predictor 等待应被隐藏。矩阵点击默认 L1+L2 两次执行 API 请求（约 2.5–3s/点击，换来小控件定位准确）；done_rule 快速完成省最后一次 Predictor ~1.5s。失败/预取未命中会回退同步 Predictor。若还要更快可调 `hint_pipeline.grid.refine_point`、减少网格层级或换更快执行模型，但不要退回整屏裸坐标。

## 4.5 Automatic failure post-mortem → skill

- When a run ends `FAILED`/`PAUSED` and `reflection.enabled: true` (all-DeepSeek profile), the runner spawns
  `mcuaagent.runtime.reflection.reflect_failure_async`: traces are redacted (keys/tokens/Bearer/credentials)
  and summarized by DeepSeek into symptom/root_cause/category/is_generalizable/fix/lesson/confidence.
- Storage: `.opencode/skills/mcuaagent-failure-lessons/references/failure_lessons.json` (deduped by stable
  signature = attribution + reason + category, count/confidence updated); unpromoted lessons go to
  `references/pending_lessons.md`; promoted lessons (count ≥ `reflection.min_count` default 2 OR confidence ≥
  `reflection.high_confidence` default 0.85) regenerate `.opencode/skills/mcuaagent-failure-lessons/SKILL.md`.
- Manual run: `mcuaagent reflect <run_dir>` (loads `.opencode/skills` project root; override
  `reflection.skills_dir` or `MCUAAGENT_REFLECTION_SKILLS_DIR`). Logs print `[reflect] 失败复盘已...`.
- Guards: never auto-edit the hand-curated `mcuaagent-gui-debugging/SKILL.md`; auto skill is separate and
  regenerated; no screenshots/base64 stored, secrets redacted, success/aborted runs skipped, env-only failures
  get low confidence / not generalizable.

## 4.6 GUI / call-animation HUD（cncontrol 风格，`mcuaagent/gui/orb.py` + `app.py`）

- **主面板保持原样**，默认不显示：应用启动只驻留菜单栏（NSStatusItem）；主面板只在菜单栏菜单「显示面板」时 `show_main_window` 弹出；主窗口 `sharingType=NSWindowSharingNone` 避免被 screencapture 捕获。
- **菜单栏「开始任务」→ cncontrol 通话时同款布局/动画**（`CallHud`，独立浮窗，不弹主面板）：
  - 顶部居中 orb（140×100）完整移植 `cncontrol/tools/hud_ui.swift` 的 `OrbHudView`：呼吸缩放、径向 accent glow、两圈扩张 pulse rings、两条反向旋转 angular-gradient 轨道弧、玻璃圆盘、thinking/speaking shimmer 扫光、高光椭圆、active 点、hover 红球 + “点击停止/点击关闭”胶囊（运行中点击 orb = 停止任务；空闲/完成点击 = 关闭 HUD）。orb 中央图标改为自绘矢量眼睛（白色杏仁眼 + 暖金/琥珀/珊瑚渐变虹膜 + 瞳孔高光），不再用丑的 “M” 字母。按钮图标用 `HudIconButton` 手绘矢量（chevron-down / arrow-up / keyboard），非文字符号。
  - orb 下方 status pill：**宽度按文字自适应**（`StatusPillView.preferredWidthForText_`，min 128 / max 520，等待态约 188，不再是一整条 520 长条），真正毛玻璃：`NSVisualEffectView(HUDWindow, BehindWindow, darkAqua)` 圆角胶囊作底 + 按状态 accent（蓝/绿/琥珀/红）低透明度 tint（`rgba(rgb,0.18)`）+ 白色 sheen/高光细线/rim，`StatusPillView` 透明叠加状态点（呼吸/脉冲）+ 13pt 白字。
  - pill 下方 speech bubble（`SpeechBubbleView`，白色圆角气泡+小尾巴，**只在任务结束显示 AI 返回的文字结果**（`_result_bubble_message`：SUCCESS 取 result.reason/detail 去掉 `task_complete:` 前缀；FAILED 取失败原因；ABORTED/ERROR/DRY_DONE 简短消息），等待/运行中气泡为空并隐藏；**绝不把日志灌进气泡**——`ui_append_log` 不更新 bubble，日志只在主面板）。
  - 等待输入时底部居中显示**单行**输入胶囊（`CallTypingView` 560×56，胶囊左右缩进 x=8..w-8，左侧 ⌄ 按钮 x=22 w=22、右侧 ↑ 发送 x=514 w=26，避免贴边；field x=52 w=452；暗玻璃胶囊 + 单行 `CallTextField`（cell usesSingleLineMode/wraps=false）占位“输入任务，回车发送…”；文字垂直居中需把 field frame y 从 14 调到 9.5（NSTextField 无边框 cell 会把文字画得比 frame 中心高约 4.5pt）；左侧圆形 ⌄ 收缩按钮 + 右下蓝紫圆形 ↑ 发送按钮（`HudIconButton` 在 NSButton 里是 flipped，图标 y 偏移需取反，否则箭头上下颠倒））；左侧 ⌄ 可手动收缩为 62×56 圆形键盘按钮，点击键盘按钮再展开聚焦。**运行/完成时输入胶囊保持当前展开/收缩状态，不自动收起**（需要客户手动点 ⌄/键盘按钮），只是 `show_running` 会 orderOut→orderFront 并 `NSApp.deactivate()` 让出键盘焦点给受控 app；任务由回车或 ↑ 调 `_call_send` 启动，写进 `call_hud.show_running(task)`（若运行中再次发送则忽略）。**输入面板 `CallInputPanel` 必须覆盖 `canBecomeKeyWindow`/`canBecomeMainWindow`（ObjC selector 名；写成 canBecomeKey 不生效），style 用 borderless（非 nonactivating），字段用 `CallTextField`（acceptsFirstMouse + mouseDown 激活并 makeFirstResponder）；实测 keyWindow 是 typing panel、first responder 是字段 NSTextView，`currentEditor().insertNewline_(None)` 能触发 `submit_` 回调。`show_waiting` 延迟 0.05s 等菜单关闭，0.08s 后再次 `_focus_typing`。**
  - 任务运行 `ui_apply_state("running")` 更新 orb/pill（thinking 琥珀 ↔ speaking 蓝按日志切换）、隐藏输入框并 `NSApp.deactivate()` 把焦点还给受控应用；完成后保留 orb（绿/红/灰）+ pill 结果 + bubble 结果，点击 orb 关闭。滚动日志 `ui_append_log` 跳过 `[obs]/[verify]/[spec]` 等噪声更新 bubble。
  - 「显示面板」打开旧主面板时暂时隐藏 CallHud（`_hud_suspended`），关闭面板后按当前状态恢复 running/done/waiting HUD。
- PyObjC 注意：`NSView`/`NSObject` 子类里纯 Python 辅助方法需 `@objc.python_method`（尤其含 keyword-only 参数或 Python 回调）；classmethod 工厂在 PyObjC 会被当 selector，改用模块级 `make_hud_button()`；NSTimer selector 方法必须叫 `tick_`；`NSWindow.setSharingType_(NSWindowSharingNone)` 可确保浮窗不被 screencapture 捕获（实测 pixel 为背景色）。
- 若 UI 启动崩溃先看 nohup log 的 `objc.BadPrototypeError` / selector 报错；检查 `orb.py` decorators。纯 Python 修改后需重启 GUI 进程（旧 pyc/进程不会自动加载）。

## 5. Debug commands / evidence collection

```bash
# active config of last run
.venv/bin/python - <<'EOF'
import json,glob,os
d=sorted(glob.glob('runs/2026*'))[-1]
j=json.load(open(d+'/task.json'))['config']
print(os.path.basename(d), j['decision'].get('api'), j['decision'].get('model'),
      'grid=',j['grid'].get('enabled'), 'spec=',j.get('speculation',{}).get('enabled'))
EOF

# action chain + verification + spec stats
cat runs/<run>/timings.json
grep -n 'spec_rollback\|spec_sync_fallback\|忽略2B done' runs/<run>/events.jsonl

# tests
.venv/bin/pytest -q tests/test_speculative.py tests/test_safety.py tests/test_router.py
```

- GUI logs are written to the nohup log path used at launch
  (`/private/var/folders/.../T/opencode/mcuaagent_gui_speculative.log`); inspect `ps` for the PID
  and `task.json` for real config.
- Real DeepSeek single-call check: call `DeepSeekDecisionClient.decide()` on a saved
  `step_*_before.png` + `candidates.json`; expect ~1s and valid JSON choice. Never use production
  secrets in tests or commit `.env`.
- After code changes to a running GUI: kill the old PID you launched, relaunch
  `.venv/bin/mcuaagent gui -c configs/all_deepseek_speculative.yaml`, verify OS window via
  `osascript ... System Events` if needed. Commit/push branch only after `pytest -q` passes.

## 6. When to split / stop

- Do not run monolithic multi-app tasks blindly if hit rate low; split into smaller tasks
  (Chrome URL first, Calendar event, Notes text) to isolate candidate generation issues.
- If repeated replans return the same plan, stop (guard) rather than increasing `max_steps`.
- Do not lower SafetyGuard or auto-approve sends to make tests pass; ask user for whitelist contacts.
