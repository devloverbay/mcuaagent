"""Optional browser DOM probe via Chrome DevTools Protocol (best-effort).

Requires Chrome started with `--remote-debugging-port=9222 --remote-debugging-address=127.0.0.1`.
DOM rects are converted to global points using window.screenX/Y plus an estimated chrome offset;
this is an approximation (tabs / toolbars vary). Falls back silently to AX candidates on any error.
"""
from __future__ import annotations

import json
from typing import Any

from ..models import AXNode, Rect

CHROME_BUNDLES = {
    "com.google.Chrome",
    "com.google.Chrome.canary",
    "org.chromium.Chromium",
    "com.microsoft.edgemac",
    "com.brave.Browser",
    "com.vivaldi.Vivaldi",
}

_JS = r"""
(() => {
  const sel = 'button, a, input, textarea, select, [role="button"], [role="link"], [role="tab"], [role="menuitem"], [role="checkbox"], [role="radio"], [role="option"], [role="combobox"], [contenteditable="true"], [onclick]';
  const out = [];
  const seen = new Set();
  for (const el of document.querySelectorAll(sel)) {
    if (seen.has(el)) continue; seen.add(el);
    const r = el.getBoundingClientRect();
    if (r.width < 4 || r.height < 4) continue;
    const cs = getComputedStyle(el);
    if (cs.display === 'none' || cs.visibility === 'hidden' || parseFloat(cs.opacity) === 0) continue;
    const cx = r.left + r.width / 2, cy = r.top + r.height / 2;
    if (cx < 0 || cy < 0 || cx > window.innerWidth || cy > window.innerHeight) continue;
    let text = (el.innerText || el.value || el.getAttribute('aria-label') || el.getAttribute('placeholder') || el.getAttribute('title') || el.getAttribute('alt') || '').trim().replace(/\s+/g, ' ');
    if (text.length > 48) text = text.slice(0, 48);
    const rect = el.getBoundingClientRect();
    out.push({
      text: text,
      x: rect.left + window.screenX + Math.max(0, (window.outerWidth - window.innerWidth) / 2),
      y: rect.top + window.screenY + Math.max(0, window.outerHeight - window.innerHeight),
      w: rect.width, h: rect.height,
      disabled: !!el.disabled || el.getAttribute('aria-disabled') === 'true',
      tag: el.tagName.toLowerCase(), role: el.getAttribute('role') || ''
    });
  }
  return out;
})()
"""


class ChromeCDPProbe:
    def __init__(self, cdp_url: str = "http://127.0.0.1:9222", timeout_s: float = 2.0):
        self.cdp_url = (cdp_url or "").rstrip("/")
        self.timeout_s = float(timeout_s)
        self.last_error = ""

    def _pick_target(self) -> tuple[str, str]:
        import httpx

        r = httpx.get(f"{self.cdp_url}/json/list", timeout=self.timeout_s)
        r.raise_for_status()
        targets = r.json()
        for t in targets:
            if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                return str(t.get("url", "")), str(t["webSocketDebuggerUrl"])
        raise RuntimeError("没有可用的 page target")

    def collect(self) -> list[AXNode]:
        self.last_error = ""
        try:
            import websocket

            _url, ws_url = self._pick_target()
            ws = websocket.create_connection(ws_url, timeout=self.timeout_s, suppress_origin=True)
            try:
                ws.send(json.dumps({"id": 1, "method": "Runtime.evaluate", "params": {"expression": _JS, "returnByValue": True, "awaitPromise": False}}))
                raw = ""
                for _ in range(30):
                    raw = ws.recv()
                    try:
                        msg = json.loads(raw)
                    except Exception:
                        continue
                    if msg.get("id") == 1:
                        break
                else:
                    raise RuntimeError("CDP 响应超时")
            finally:
                try:
                    ws.close()
                except Exception:
                    pass
            if "error" in msg:
                raise RuntimeError(str(msg["error"])[:200])
            items = (((msg.get("result") or {}).get("result") or {}).get("value")) or []
            nodes: list[AXNode] = []
            for i, it in enumerate(items):
                try:
                    x, y, w, h = float(it["x"]), float(it["y"]), float(it["w"]), float(it["h"])
                except Exception:
                    continue
                text = str(it.get("text") or "").strip()[:48]
                if not text:
                    text = f"<{it.get('tag', 'element')}>"
                nodes.append(
                    AXNode(
                        index=i,
                        role="DOMElement",
                        subrole=str(it.get("role") or it.get("tag") or ""),
                        title=text,
                        bbox_pt=Rect(x, y, w, h),
                        enabled=not bool(it.get("disabled", False)),
                        actions=["DOMClick"],
                        depth=0,
                        source="dom",
                    )
                )
            return nodes
        except Exception as e:
            self.last_error = str(e)[:200]
            return []
