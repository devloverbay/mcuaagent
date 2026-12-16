#!/usr/bin/env node
/**
 * 把 docs/0x-*.md 里的 ```mermaid 代码块渲染成 SVG / PNG，并生成 docs/diagrams/index.html 总览。
 *
 * 用法：
 *   cd docs/diagrams && npm install && node render.mjs
 *   node render.mjs [docsDir] [outDir]        # 可选：指定输入 / 输出目录
 *
 * 依赖：Node 18+、mermaid、puppeteer-core、本机 Google Chrome
 *       （Chrome 不在默认路径时用环境变量 CHROME_PATH 指定）。
 */
import fs from 'node:fs';
import path from 'node:path';
import http from 'node:http';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const docsDir = path.resolve(process.argv[2] || path.join(__dirname, '..'));
const outDir = path.resolve(process.argv[3] || __dirname);
const pngDir = path.join(outDir, 'png');
fs.mkdirSync(pngDir, { recursive: true });

// ---------- 1. 解析 Markdown 中的 mermaid 代码块 ----------
const DOC_META = [
  { file: '01-项目策划书.md', slug: 'proposal', title: '项目策划书' },
  { file: '02-架构图.md', slug: 'arch', title: '架构图' },
  { file: '03-流程图.md', slug: 'flow', title: '流程图' },
];
const TYPE_LABEL = {
  flowchart: '流程图 / 架构图',
  sequenceDiagram: '时序图',
  stateDiagram: '状态机',
  'stateDiagram-v2': '状态机',
  erDiagram: 'ER 图',
  gantt: '甘特图',
  'block-beta': '模块图',
};

const diagrams = [];
const groups = [];
for (const meta of DOC_META) {
  const fp = path.join(docsDir, meta.file);
  if (!fs.existsSync(fp)) continue;
  const lines = fs.readFileSync(fp, 'utf8').split(/\r?\n/);
  const group = { ...meta, items: [] };
  let heading = '';
  let inBlock = false;
  let buf = [];
  let idx = 0;
  let startLine = 0;
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const h = line.match(/^##\s+(.*)$/);
    if (!inBlock && h) heading = h[1].trim();
    if (!inBlock && /^```mermaid\s*$/.test(line)) {
      inBlock = true;
      buf = [];
      startLine = i + 2;
      continue;
    }
    if (inBlock && /^```\s*$/.test(line)) {
      inBlock = false;
      idx++;
      const type = (buf[0] || '').trim().split(/\s+/)[0];
      const m = heading.match(/^([A-Z]\d+)/);
      const num = m ? m[1].toLowerCase() : String(idx).padStart(2, '0');
      const id = `${meta.slug}-${num}`;
      const item = { id, file: meta.file, group: meta.title, heading, type, typeLabel: TYPE_LABEL[type] || type, code: buf.join('\n') };
      group.items.push(item);
      diagrams.push(item);
      continue;
    }
    if (inBlock) buf.push(line);
  }
  groups.push(group);
}
console.log(`Found ${diagrams.length} diagrams in ${docsDir}`);

// ---------- 2. 起一个本地静态服务，把 mermaid 提供给浏览器 ----------
const distDir = path.join(__dirname, 'node_modules', 'mermaid', 'dist');
const MIME = { '.mjs': 'text/javascript; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8', '.json': 'application/json; charset=utf-8' };
const server = http.createServer((req, res) => {
  const u = decodeURIComponent((req.url || '/').split('?')[0]);
  if (u.startsWith('/dist/')) {
    const fp = path.normalize(path.join(distDir, u.slice('/dist/'.length)));
    if (!fp.startsWith(distDir) || !fs.existsSync(fp) || fs.statSync(fp).isDirectory()) {
      res.writeHead(404); res.end('not found'); return;
    }
    res.writeHead(200, { 'Content-Type': MIME[path.extname(fp)] || 'application/octet-stream' });
    fs.createReadStream(fp).pipe(res);
    return;
  }
  if (u === '/') {
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
    res.end('<!doctype html><html><head><meta charset="utf-8"></head><body style="margin:0;background:#fff"><div id="c"></div></body></html>');
    return;
  }
  res.writeHead(404); res.end('not found');
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const port = server.address().port;

// ---------- 3. 用无头 Chrome + Mermaid 渲染 ----------
const chromePath = process.env.CHROME_PATH || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
if (!fs.existsSync(chromePath)) {
  console.error(`Chrome not found at ${chromePath}. Set CHROME_PATH to your Chrome executable.`);
  process.exit(2);
}
const browser = await puppeteer.launch({
  executablePath: chromePath,
  headless: 'new',
  args: ['--no-sandbox', '--disable-gpu', '--font-render-hinting=none', '--force-color-profile=srgb'],
});
const page = await browser.newPage();
await page.setViewport({ width: 2000, height: 1400, deviceScaleFactor: 2 });
const pageLogs = [];
page.on('pageerror', (e) => pageLogs.push(`[pageerror] ${e.message}`));
await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: 'load' });
await page.evaluate(async () => {
  const mod = await import('/dist/mermaid.esm.min.mjs');
  const mermaid = mod.default;
  window.__mermaid = mermaid;
  mermaid.initialize({
    startOnLoad: false,
    securityLevel: 'loose',
    theme: 'default',
    fontFamily: '"PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif',
    themeVariables: { fontSize: '14px' },
    flowchart: { htmlLabels: true, useMaxWidth: false, curve: 'basis', padding: 12, nodeSpacing: 36, rankSpacing: 46, wrappingWidth: 360 },
    sequence: { useMaxWidth: false, wrap: false, actorMargin: 40, messageMargin: 34 },
    gantt: { useMaxWidth: false, leftPadding: 170, rightPadding: 40, topPadding: 50, fontSize: 13, sectionFontSize: 14, barHeight: 22, barGap: 6 },
    er: { useMaxWidth: false },
    state: { useMaxWidth: false },
  });
});

const manifest = {
  generatedAt: new Date().toISOString(),
  mermaid: JSON.parse(fs.readFileSync(path.join(__dirname, 'node_modules', 'mermaid', 'package.json'), 'utf8')).version,
  diagrams: [],
};
let failed = 0;
for (const d of diagrams) {
  let res;
  for (let attempt = 0; attempt < 2 && !res; attempt++) {
    res = await page.evaluate(async (id, code) => {
      const mermaid = window.__mermaid;
      mermaid.initialize({ startOnLoad: false, securityLevel: 'loose', theme: 'default', fontFamily: '"PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif', themeVariables: { fontSize: '14px' }, flowchart: { htmlLabels: true, useMaxWidth: false, curve: 'basis', padding: 12, nodeSpacing: 36, rankSpacing: 46, wrappingWidth: 360 }, sequence: { useMaxWidth: false, wrap: false, actorMargin: 40, messageMargin: 34 }, gantt: { useMaxWidth: false, leftPadding: 170, rightPadding: 40, topPadding: 50, fontSize: 13, sectionFontSize: 14, barHeight: 22, barGap: 6 }, er: { useMaxWidth: false }, state: { useMaxWidth: false } });
      try {
        await mermaid.parse(code);
      } catch (e) {
        return { ok: false, stage: 'parse', error: String(e && e.message ? e.message : e) };
      }
      try {
        const { svg } = await mermaid.render('svg_' + id.replace(/[^a-z0-9_]/gi, '_'), code);
        const c = document.getElementById('c');
        c.innerHTML = svg;
        const el = c.querySelector('svg');
        el.removeAttribute('style');
        const vb = el.viewBox.baseVal;
        const w = Math.ceil(vb.width || el.getBoundingClientRect().width);
        const h = Math.ceil(vb.height || el.getBoundingClientRect().height);
        el.setAttribute('width', w);
        el.setAttribute('height', h);
        el.style.maxWidth = 'none';
        el.style.background = '#ffffff';
        const clone = el.cloneNode(true);
        clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
        clone.setAttribute('xmlns:xlink', 'http://www.w3.org/1999/xlink');
        const svgText = '<?xml version="1.0" encoding="UTF-8"?>\n' + new XMLSerializer().serializeToString(clone);
        return { ok: true, svg: svgText, inline: el.outerHTML, width: w, height: h };
      } catch (e) {
        return { ok: false, stage: 'render', error: String(e && e.message ? e.message : e) };
      }
    }, d.id, d.code);
    if (res && !res.ok) {
      // 解析 / 渲染失败后页面里可能有残留的临时节点，清一下再试
      await page.evaluate(() => { document.getElementById('c').innerHTML = ''; document.querySelectorAll('[id^="dsvg_"], [id^="d"]').forEach(() => {}); });
    }
  }
  if (!res || !res.ok) {
    failed++;
    const stage = res ? res.stage : 'unknown';
    const error = res ? res.error : 'no result';
    console.error(`\n✗ ${d.id} (${d.heading}) ${stage} error:\n${error}\n`);
    manifest.diagrams.push({ id: d.id, file: d.file, group: d.group, heading: d.heading, type: d.type, status: 'error', stage, error });
    d.status = 'error';
    d.error = error;
    continue;
  }
  fs.writeFileSync(path.join(outDir, `${d.id}.svg`), res.svg);
  const el = await page.$('#c svg');
  await el.screenshot({ path: path.join(pngDir, `${d.id}.png`), type: 'png', captureBeyondViewport: true });
  console.log(`✓ ${d.id}  ${res.width}x${res.height}  [${d.type}]  ${d.heading}`);
  const entry = { id: d.id, file: d.file, group: d.group, heading: d.heading, type: d.type, status: 'ok', width: res.width, height: res.height, svg: `${d.id}.svg`, png: `png/${d.id}.png`, inline: res.inline };
  manifest.diagrams.push({ ...entry, inline: undefined });
  Object.assign(d, entry);
}
if (pageLogs.length) console.log('\nBrowser logs:\n' + pageLogs.join('\n'));
await browser.close();
server.close();

// ---------- 4. 生成总览 HTML（内联 SVG，不依赖网络与 Mermaid 运行时） ----------
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
const navHtml = groups
  .filter((g) => g.items.length)
  .map((g) => `<div class="nav-group"><div class="nav-title">${esc(g.title)}</div>${g.items
    .map((it) => `<a href="#${it.id}"><span class="nav-code">${esc((it.heading.match(/^([A-Z]?\d+)/) || [, it.id])[1])}</span>${esc(it.heading.replace(/^[A-Z]?\d+[\.、]?\s*/, ''))}</a>`)
    .join('')}</div>`)
  .join('');
const cardsHtml = groups
  .filter((g) => g.items.length)
  .map((g) => {
    const cards = g.items
      .map((it) => {
        const code = (it.heading.match(/^([A-Z]?\d+)/) || [, ''])[1];
        const title = it.heading.replace(/^[A-Z]?\d+[\.、]?\s*/, '');
        const mdHref = encodeURI('../' + it.file);
        if (it.status === 'error') {
          return `<article class="card" id="${it.id}"><header><div class="card-title"><span class="code">${esc(code)}</span>${esc(title)}</div></header><div class="error">渲染失败（${esc(it.error)}）<br><pre>${esc(it.code)}</pre></div></article>`;
        }
        return `<article class="card" id="${it.id}">
  <header>
    <div class="card-title"><span class="code">${esc(code)}</span>${esc(title)}</div>
    <div class="meta"><span class="badge">${esc(it.typeLabel)}</span><span class="badge light">${it.width}×${it.height}</span><a href="${mdHref}" class="badge light">来源：${esc(it.file)}</a></div>
  </header>
  <div class="figure" title="点击在新标签页打开 SVG 原图"><a href="${it.id}.svg" target="_blank" rel="noopener">${it.inline}</a></div>
  <footer><span>图较大时可在框内滚动查看</span><span><a href="${it.id}.svg" target="_blank" rel="noopener">打开 SVG</a> · <a href="${it.png}" target="_blank" rel="noopener">打开 PNG（2×）</a></span></footer>
</article>`;
      })
      .join('\n');
    return `<section class="group" id="group-${g.slug}"><h2>${esc(g.title)}<small>${esc(g.file)} · ${g.items.length} 张图</small></h2>\n${cards}</section>`;
  })
  .join('\n');

const okCount = manifest.diagrams.filter((d) => d.status === 'ok').length;
const html = `<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VLX macOS GUI Agent · 架构图与流程图总览</title>
<style>
  :root { --bg:#f4f6fb; --card:#fff; --ink:#1f2937; --muted:#6b7280; --line:#e5e7eb; --brand:#4338ca; --brand-soft:#eef2ff; }
  * { box-sizing: border-box; }
  html { scroll-behavior: smooth; }
  body { margin:0; background:var(--bg); color:var(--ink); font: 15px/1.6 -apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Segoe UI", sans-serif; }
  .layout { display:grid; grid-template-columns: 280px minmax(0, 1fr); min-height:100vh; }
  aside { position: sticky; top:0; align-self:start; height:100vh; overflow:auto; padding:28px 20px; background:#0f172a; color:#cbd5e1; }
  aside h1 { margin:0 0 4px; font-size:19px; color:#fff; letter-spacing:.2px; }
  aside .sub { font-size:12.5px; color:#94a3b8; margin-bottom:22px; }
  .nav-group { margin-bottom:20px; }
  .nav-title { font-size:12px; letter-spacing:.12em; color:#7dd3fc; text-transform:uppercase; margin-bottom:8px; }
  aside a { display:flex; gap:8px; align-items:baseline; color:#cbd5e1; text-decoration:none; font-size:13.5px; padding:5px 8px; border-radius:8px; }
  aside a:hover { background:#1e293b; color:#fff; }
  .nav-code { flex:0 0 34px; font: 600 11.5px/1.7 ui-monospace, SFMono-Regular, Menlo, monospace; color:#a5b4fc; }
  aside .docs { border-top:1px solid #1e293b; padding-top:16px; margin-top:8px; font-size:13px; }
  aside .docs a { display:block; padding:4px 0; color:#93c5fd; }
  main { padding:34px 40px 80px; min-width:0; }
  .hero { margin-bottom:26px; }
  .hero h2 { margin:0 0 8px; font-size:28px; letter-spacing:-.3px; }
  .hero p { margin:0; color:var(--muted); max-width: 900px; }
  .hero .stats { display:flex; flex-wrap:wrap; gap:8px; margin-top:14px; }
  .pill { background:var(--brand-soft); color:var(--brand); border-radius:999px; padding:4px 12px; font-size:12.5px; font-weight:600; }
  .group { margin-top:38px; }
  .group h2 { font-size:21px; margin:0 0 4px; display:flex; align-items:baseline; gap:12px; }
  .group h2 small { font-size:13px; font-weight:400; color:var(--muted); }
  .card { background:var(--card); border:1px solid var(--line); border-radius:16px; margin:18px 0 26px; overflow:hidden; box-shadow:0 1px 2px rgba(15,23,42,.04), 0 8px 24px -18px rgba(15,23,42,.25); scroll-margin-top:16px; }
  .card header { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px; padding:14px 18px; border-bottom:1px solid var(--line); }
  .card-title { font-size:16px; font-weight:650; display:flex; align-items:center; gap:10px; }
  .code { display:inline-flex; align-items:center; justify-content:center; min-width:42px; height:26px; padding:0 8px; border-radius:8px; background:var(--brand); color:#fff; font: 700 12.5px/1 ui-monospace, SFMono-Regular, Menlo, monospace; letter-spacing:.3px; }
  .meta { display:flex; flex-wrap:wrap; gap:6px; }
  .badge { font-size:12px; padding:3px 9px; border-radius:999px; background:#f1f5f9; color:#334155; text-decoration:none; white-space:nowrap; }
  .badge.light { background:#fff; border:1px solid var(--line); color:var(--muted); }
  a.badge:hover { color:var(--brand); border-color:#c7d2fe; }
  .figure { overflow:auto; max-height:80vh; background:#fff; padding:14px; }
  .figure a { display:block; width:max-content; margin:0 auto; }
  .figure svg { display:block; }
  .card footer { display:flex; flex-wrap:wrap; justify-content:space-between; gap:8px; padding:10px 18px; border-top:1px solid var(--line); color:var(--muted); font-size:12.5px; background:#fafbff; }
  .card footer a { color:var(--brand); text-decoration:none; }
  .card footer a:hover { text-decoration:underline; }
  .error { padding:18px; color:#b91c1c; background:#fef2f2; }
  .error pre { white-space:pre-wrap; color:#7f1d1d; }
  @media (max-width: 960px) { .layout { display:block; } aside { position:static; height:auto; } main { padding:22px 16px 60px; } .figure { max-height:none; } }
</style>
</head>
<body>
<div class="layout">
  <aside>
    <h1>VLX macOS GUI Agent</h1>
    <div class="sub">方案 v0.3 落地文档 · 架构图与流程图总览<br>生成于 ${esc(manifest.generatedAt.slice(0, 10))} · Mermaid ${esc(manifest.mermaid)}</div>
    <nav>${navHtml}
      <div class="docs"><div class="nav-title">文档</div>
        <a href="${encodeURI('../01-项目策划书.md')}">01 · 项目策划书</a>
        <a href="${encodeURI('../02-架构图.md')}">02 · 架构图（Mermaid 源码）</a>
        <a href="${encodeURI('../03-流程图.md')}">03 · 流程图（Mermaid 源码）</a>
        <a href="${encodeURI('../../README.md')}">README · 文档导航</a>
      </div>
    </nav>
  </aside>
  <main>
    <div class="hero">
      <h2>架构图与流程图总览</h2>
      <p>macOS 上的「看屏 → 选控件 → 执行 → 校验」GUI Agent：VLX-Decide-2B 当每步决策器，规划 LLM 只拆步、写文字、低置信兜底。所有图由 <code>docs/0*-*.md</code> 中的 Mermaid 源码渲染而来；带编号的卡片（如 F1、G1）与流程图文档章节一一对应。</p>
      <div class="stats"><span class="pill">${okCount} 张图</span><span class="pill">3 份文档</span><span class="pill">系统上下文 · 部署 · 分层 · 时序 · 状态机 · ER</span><span class="pill">主循环 · 决策路由 · 执行 · 输入 · 校验 · 归因 · 权限 · 标定</span></div>
    </div>
    ${cardsHtml}
  </main>
</div>
<script>
// 轻微超宽的图按比例缩到卡片宽度；大幅超宽的图保持原始字号，在框内横向滚动。
document.querySelectorAll('.figure').forEach(function (fig) {
  var svg = fig.querySelector('svg');
  if (!svg) return;
  var w = parseFloat(svg.getAttribute('width')), h = parseFloat(svg.getAttribute('height'));
  var avail = fig.clientWidth - 28;
  if (w > avail && w <= avail * 1.4) {
    svg.setAttribute('width', Math.floor(avail));
    svg.setAttribute('height', Math.round(h * avail / w));
  }
});
</script>
</body>
</html>
`;
fs.writeFileSync(path.join(outDir, 'index.html'), html);
fs.writeFileSync(path.join(outDir, 'manifest.json'), JSON.stringify(manifest, null, 2));
console.log(`\nDone. ok=${diagrams.length - failed}, failed=${failed}. Output: ${outDir}`);
process.exit(failed ? 1 : 0);
