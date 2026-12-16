# VLX macOS GUI Agent（方案 v0.3 落地文档 + macOS 本地端）

macOS 上的「看屏 → 选控件 → 执行 → 校验」GUI Agent：**VLX-Decide-2B 当每步决策器**，规划 LLM 只负责拆步、写文字和低置信兜底；2B 推理放 Linux GPU，Mac 本机只跑 Agent。

## 文档导航

| 文档 | 内容 |
|---|---|
| [docs/01-项目策划书.md](./docs/01-项目策划书.md) | 背景与目标、范围与关键假设（5 项待确认的处理）、总体方案、接口契约、里程碑与验收（M0–M4）、评测方案、风险、资源预算、项目管理、待确认事项、术语表 |
| [docs/02-架构图.md](./docs/02-架构图.md) | 系统上下文图、部署拓扑图、分层模块架构图、观测→候选数据流水线、单步交互时序图、任务生命周期状态机、数据模型 ER 图、ADR 摘要 |
| [docs/03-流程图.md](./docs/03-流程图.md) | 主循环、决策路由与 LLM 兜底、AXPress/坐标点击执行、剪贴板文本输入、校验判定、失败归因、权限引导、评测与阈值标定、排期甘特图、微信发消息示例走查 |
| [docs/diagrams/](./docs/diagrams/) | 渲染好的 SVG（`index.html` 可直接在浏览器打开总览） |
| [docs/04-本地端使用说明.md](./docs/04-本地端使用说明.md) | macOS 本地端 `mcuaagent` 的安装、`.env` 接入已部署的 2B / LLM、命令清单、模块映射、2B 响应适配与已知限制 |

## macOS 本地端（代码已就绪）

代码在 `mcuaagent/`（Python 3.12 虚拟环境 `.venv/`，配置 `configs/default.yaml`，测试 `tests/`）。已实现：**整屏观测（默认：主屏整屏截图 + 可见窗口 / Dock 的 AX 合并 + 遮挡过滤 + 屏幕坐标 norm1000；`MCUAAGENT_OBS_MODE=window` 可切回窗口级）**、**常用 macOS 快捷键候选（⌘S 保存 / ⌘F 查找 / ⌘W 关闭 / ⌘Space / ↩ / ⎋ 等 24 个，id 为 `key_*`，与界面控件一起供 Decide 选择，危险快捷键走 SafetyGuard 确认）**、**多屏支持（`obs.display` 指定受控屏，默认 1=主屏；`gui.display=other` 让 MCUAAgent 主窗口自动落在第二块屏并保持显示，实时看日志/预览）**、**AX 菜单栏候选（顶层 `AXMenuBarItem` 精确 bbox + 展开菜单的 `AXMenuItem`，可直接 AXPress 打开菜单/点「退出」；菜单栏条带 OCR 被精确 AX 项取代）**、**网格视觉定位（粗到细、不依赖控件树；`grid.only_clicks: true` 默认：所有需要点击的步骤都用矩阵/网格定位点击，失败只重规划不退回候选点击；L1 整屏 8×8 粗网格 → L2 选中格外扩放大再 8×8 子网格（低置信 top-k beam）→ L3 可选 12×12 点阵（region.point）或 x/y 双 1D 问题；criteria 带该级图片 norm1000 的 bbox/point，真实 Decide API 验证，每次约 4–6 s）**、窗口截图 + AX 树 + DOM(窗口模式可选) + OCR 兜底、候选生成与 marks、决策模型客户端（默认 OmAI Decide API `/os/v1/chat/decisions`，兼容旧 `/v1/systemone`；容错响应解析）、规划 LLM（DeepSeek V4.1 Flash，OpenAI 兼容 plan / replan / pick / write_text，`reasoning_effort: low` 开启思考 / `none` 可关；**异步预取**：每步开始后在后台并行预取 LLM pick / 失败替代方案 replan / 待输入文本，与 VLX 决策执行重叠，未配置时启发式降级）、**性能优化（`verify.noul_policy: rule_first` 强规则跳过 noul；`decision.merged_post_action` 动作后合并 `verify_prev + next_choice + done` 为一次 Decide；`obs.parallel` 截图 capture ∥ AX；强证据动作 fast settle/stable；Decide LRU 缓存 TTL 300s；`timings.json` + `[finish] breakdown`；均可配置回退）**、主循环（rule_done → 2B → 弃权/灰区双问 → LLM 兜底 → 执行 → 规则+noul 校验 → 重试/重规划）、SafetyGuard、AXPress/CGEvent/剪贴板/open_app 执行器、TCC 权限检测、逐步 trace、CLI，以及**菜单栏 App（`mcuaagent gui`：NSStatusItem 菜单栏图标 + 主窗口，任务输入 / 开始·停止急停 / Dry-run / 观察 / 权限检查 / 2B 探针 / 实时日志 / marks 预览 / 打开 runs·配置·最近 trace）**。

```bash
cp .env.example .env        # 填入已部署的 2B 与 LLM 地址（见下）
.venv/bin/mcuaagent doctor   # 权限 / 2B 端口 / LLM 配置检查
.venv/bin/mcuaagent probe-2b # 用合成请求确认 2B 真实响应能被解析
.venv/bin/mcuaagent observe --instruction "点击搜索"   # 真实窗口 → 截图 + 候选 + marks.png
.venv/bin/mcuaagent run "打开备忘录" --dry-run         # 规划 + 候选 + 一次 2B 决策（不执行动作）
.venv/bin/mcuaagent run "打开备忘录" --confirm         # 完整主循环（危险/发送动作终端确认）
.venv/bin/mcuaagent gui                         # 菜单栏 App：任务输入 / 开始·停止 / 实时日志 + marks 预览（多屏时主窗口自动放另一块屏并保持显示）
.venv/bin/mcuaagent doctor                      # 查看显示器列表、受控屏幕与主窗口落屏
# 异步预取默认开启（llm.async_prefetch）；关闭：MCUAAGENT_LLM_ASYNC_PREFETCH=0
# 网格默认开启（configs/default.yaml 的 grid 段）；关闭：MCUAAGENT_GRID_ENABLED=false，L3：MCUAAGENT_GRID_L3=true
```

真实 `.env` 已配置：决策模型 **OmAI Decide API · `VLX-Decide-1.0-27B`**（`https://api.om-agent.cn/os/v1/chat/decisions`，`MCUAAGENT_DECISION_API=decide`；旧 `/v1/systemone` 以 `legacy` 兼容保留）与规划 LLM **DeepSeek V4.1 Flash**（`https://api.deepseek.com/v1`，`deepseek-flash`）。其他关键项：`MCUAAGENT_ALLOWED_CONTACTS`（发消息白名单，未配置则发送类动作全部拦截）。不接真实服务时可用 `--mock --no-llm` 走通本地流程。详见 [docs/04-本地端使用说明.md](./docs/04-本地端使用说明.md)。

### 全 DeepSeek + 超前推理（实验分支 `feat/all-deepseek-speculative`）

不再调用 VLX-Decide-2B：每步选择、校验（noul）与规划都由 **DeepSeek V4.1 Flash 多模态**（`decision.api: deepseek`）完成；并启用 2–3 路滚动超前推理：

```bash
mcuaagent doctor -c configs/all_deepseek_speculative.yaml
mcuaagent run "任务" -c configs/all_deepseek_speculative.yaml --dry-run
mcuaagent run "任务" -c configs/all_deepseek_speculative.yaml
mcuaagent gui -c configs/all_deepseek_speculative.yaml
```

- **`mcuaagent/runtime/speculation.py`**：维护 `speculation.width`（2 或 3）个同时在飞的 DeepSeek 请求。请求 0 带真实截图与候选 id；请求 1/2 被告知「前一步/前两步已执行成功」，用 SSE 流式返回后续步骤的语义预测（`target_text` / `shortcut` / `text` / `expect`），事件流写入 trace 的 `spec_events.json`。
- **`mcuaagent/runtime/speculative_runner.py`**：真实执行仍严格串行且每个动作都过 SafetyGuard 与真实屏幕校验。到达下一步时，把已就绪的语义预测对齐到真实候选（`reconcile_prediction`）：命中则直接执行（不等新模型调用）；未命中则取消旧窗口、从真实画面重启窗口，必要时退回同步 DeepSeek 决策。
- **`mcuaagent/decision/deepseek_client.py`**：OpenAI 兼容的多模态决策客户端，实现 `decide / decide_merged / noul / complete_json(stream)`。
- 配置见 `configs/all_deepseek_speculative.yaml`（`width: 3`、`image_max_side: 768`、`llm.reasoning_effort: none`、关闭网格与旧异步预取）。
- 注意：超前预测可能打不中真实新画面（例如自绘/弹窗界面），未命中会自动重启；该分支为实验特性，默认 `configs/default.yaml` 仍走 VLX 决策路径。

## 一页纸要点

| 维度 | 结论 |
|---|---|
| 部署 | Mac（Apple Silicon，macOS 14/15）跑 Agent；Linux GPU 起 VLX-Decide-2B 官方 runtime，通过 `POST /v1/systemone` 调用；LLM 走云端 API 或内网 |
| 观测 | CGWindowList 取窗口与 bounds → 按窗口截图（ScreenCaptureKit / `screencapture -l`，当前实现为后者）→ AX 树（2000 节点 / 超时 / 缓存）→ 浏览器 DOM（可选）→ 树稀疏时 Vision OCR |
| 候选 | 多源合并 → 过滤 → 去重 → 相关性排序 → **截断 ≤ 20（硬上限 30）** → 加 `none` → marks 编号叠加 |
| 坐标 | 统一窗口内归一化 0–1000，每步重读 CGWindow bounds；标记像素 = norm / 1000 × 图像宽高 |
| 执行 | `AXPress` 优先，失败再 `CGEvent` 坐标点击；中文一律剪贴板 + `Cmd+V`；执行前必经 SafetyGuard |
| 校验 | 规则三态（PASS / FAIL / UNKNOWN）优先，2B `noul` 补充；动作后先等 UI 稳定再做截图 / AX 校验 |
| 兜底 | `none` / `p_none > θ_abstain` / `confidence < τ_conf` → LLM `pick` 或 `replan`；默认 ≤ 3 次 / 任务 |
| 预算 | 单任务 ≤ 15 步；同一子目标重试 ≤ 2 次 |
| 验收 | M0 最小闭环（1 天）；M1 覆盖率 ≥ 90%、Top-1 ≥ 85%（K ≤ 20，1 周）；M2 10 任务成功率 ≥ 60%（2 周）；M3 危险动作 0 误触、单步 P50 ≤ 1.5 s / P95 ≤ 3 s（2 周）；M4 50 任务对比纯 LLM 并给出继续 / 回退建议（1 周） |

## 待确认的 5 项决策（已按推荐默认值展开，评审会拍板）

| # | 问题 | 推荐默认 | 需确认时点 |
|---|---|---|---|
| 1 | Mac 芯片 / 系统版本 | Apple Silicon + macOS 14/15（兼容 12.3+） | M0 前 |
| 2 | 2B 服务放哪 | 局域网 Linux GPU 服务端，Mac 只跑 Agent | M0 前 |
| 3 | 目标 app 列表 | T1（Finder/Safari/系统设置/备忘录）+ 浏览器 DOM 先行；微信、Electron 放 M2 | M1 前 |
| 4 | 是否允许 LLM 兜底 | 允许：2B 是每步默认决策器，LLM 负责 plan / replan / pick / write_text，兜底 ≤ 3 次 / 任务 | M1 前 |
| 5 | 是否加 OCR / 检测器 | M1 出 Vision OCR 原型，M2 用于微信；检测器本期不做 | M1 前 |

详见策划书 [第 2 节](./docs/01-项目策划书.md#2-范围与关键假设) 与 [第 10 节](./docs/01-项目策划书.md#10-待确认事项决策请求)。

## 如何预览图

- **Mermaid 源码**：三份文档内嵌的 ```` ```mermaid ```` 代码块，在 GitHub / OpenCode / VS Code（Markdown Preview Mermaid Support）中可直接渲染。
- **已渲染 SVG**：见 [docs/diagrams/](./docs/diagrams/)；浏览器打开 [docs/diagrams/index.html](./docs/diagrams/index.html) 可一次查看全部图。
- **重新生成**：`cd docs/diagrams && npm install && node render.mjs`（依赖 Node 18+、本机 Google Chrome；会重新渲染全部 SVG / PNG 并生成 `index.html`，详见 `docs/diagrams/render.mjs` 头部说明）。
