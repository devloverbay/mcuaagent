# 图目录（渲染产物）

本目录是 `docs/02-架构图.md` 与 `docs/03-流程图.md` 中 Mermaid 代码块的渲染结果，已随文档提交，**无需安装任何依赖即可直接查看**。

| 文件 | 说明 |
|---|---|
| `index.html` | 全部 16 张图的总览页（内联 SVG，不依赖网络；双击用浏览器打开即可） |
| `arch-01.svg` … `arch-07.svg` | 架构图（系统上下文、部署拓扑、分层模块、候选流水线、单步时序、任务状态机、数据模型 ER） |
| `flow-f1.svg` … `flow-f8.svg`、`flow-g1.svg` | 流程图（主循环、决策路由、执行、文本输入、校验判定、失败归因、权限引导、评测与标定、排期甘特图） |
| `png/*.png` | 同上图的 2× PNG，便于插入 PPT / 文档 |
| `manifest.json` | 图目录：编号、标题、类型、尺寸、来源文档与状态 |

## 修改图后重新生成

图源在 `../01-项目策划书.md`、`../02-架构图.md`、`../03-流程图.md` 的 ```` ```mermaid ```` 代码块中，改完后在仓库根目录执行：

```bash
cd docs/diagrams
npm install            # 首次需要；安装 mermaid 与 puppeteer-core
node render.mjs        # 使用本机 Google Chrome 无头渲染
```

- Chrome 不在 `/Applications/Google Chrome.app` 时：`CHROME_PATH=/path/to/chrome node render.mjs`。
- 需要 Node 18+。脚本会先 `mermaid.parse` 校验语法，任何一张图解析 / 渲染失败都会以非 0 退出码结束，不会生成坏图。
- 可选参数：`node render.mjs [docsDir] [outDir]`，默认读 `docs/`、输出到本目录。
- 新增图时确保其所在小节标题以编号开头（如 `## F9 xxx`、`## 8. xxx`），脚本据此生成 `flow-f9` / `arch-08` 之类的文件名。
