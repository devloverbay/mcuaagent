"""Common macOS keyboard shortcuts as selectable candidates for VLX-Decide.

Shortcut candidates are not drawn on the screenshot (no badge); their candidate id is `key_<rank>`
and their actions list is `["KEY:<combo>"]` (combo is understood by mcuaagent.mac.input.parse_key).
"""
from __future__ import annotations

import re
from typing import Any, Optional

from .mac.input import parse_key

MOD_SYMBOLS = {"ctrl": "⌃", "control": "⌃", "alt": "⌥", "option": "⌥", "opt": "⌥", "shift": "⇧", "cmd": "⌘", "command": "⌘"}
MOD_ORDER = {"ctrl": 0, "alt": 1, "shift": 2, "cmd": 3}
MOD_ALIASES = {"control": "ctrl", "option": "alt", "opt": "alt", "command": "cmd"}
KEY_ALIASES = {"enter": "return", "esc": "escape", "backspace": "delete"}
KEY_SYMBOLS = {
    "return": "↩", "enter": "↩", "escape": "⎋", "esc": "⎋", "tab": "⇥", "space": "␣", "delete": "⌫",
    "backspace": "⌫", "forward_delete": "⌦", "left": "←", "right": "→", "up": "↑", "down": "↓",
    "pageup": "⇞", "pagedown": "⇟", "home": "↖", "end": "↘",
}


def split_combo(combo: str) -> tuple[list[str], str]:
    """'Cmd + Shift + Z' -> (['cmd', 'shift'], 'z'). Modifiers are normalized & ordered."""
    parts = [p.strip().lower() for p in str(combo or "").split("+") if p.strip()]
    if not parts:
        return [], ""
    key = parts[-1]
    key = KEY_ALIASES.get(key, key)
    mods = []
    for p in parts[:-1]:
        m = MOD_ALIASES.get(p, p)
        if m not in mods:
            mods.append(m)
    mods.sort(key=lambda m: MOD_ORDER.get(m, 9))
    return mods, key


def normalize_combo(combo: str) -> str:
    mods, key = split_combo(combo)
    return "+".join(mods + ([key] if key else []))


def shortcut_symbols(combo: str) -> str:
    """Human/mac-style symbol string: cmd+shift+z -> ⇧⌘Z, cmd+space -> ⌘␣, cmd+` -> ⌘`."""
    mods, key = split_combo(combo)
    sym = "".join(MOD_SYMBOLS.get(m, m) for m in mods)
    if key in KEY_SYMBOLS:
        k = KEY_SYMBOLS[key]
    elif len(key) == 1:
        k = key.upper()
    else:
        k = key.capitalize()
    return sym + k


def is_valid_combo(combo: str) -> bool:
    try:
        parse_key(normalize_combo(combo))
        return True
    except Exception:
        return False


def shortcut_text(item: dict) -> str:
    """Candidate label shown in logs / criteria, e.g. '快捷键 ⌘S 保存'."""
    return f"快捷键 {shortcut_symbols(item.get('keys', ''))} {item.get('name', '').strip()}".strip()


def shortcut_match_text(item: dict) -> str:
    """Text used for relevance scoring (name + description + keywords)."""
    return f"{item.get('name', '')} {item.get('desc', '')} {item.get('keywords', '')}".strip()


def load_shortcut_items(cfg: Any) -> list[dict]:
    get = cfg.get if hasattr(cfg, "get") else (lambda k, d=None: d)
    items = get("shortcuts.items", []) or []
    out: list[dict] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        keys = str(it.get("keys", "")).strip()
        name = str(it.get("name", "")).strip()
        if not keys or not name or not is_valid_combo(keys):
            continue
        out.append({
            "keys": normalize_combo(keys),
            "name": name,
            "desc": str(it.get("desc", "") or "").strip(),
            "keywords": str(it.get("keywords", "") or "").strip(),
        })
    return out


# --------------------------------------------------------------------------- explicit shortcut in a plan step
_SYM_MODS = {"⌘": "cmd", "⇧": "shift", "⌥": "alt", "⌃": "ctrl"}
_MOD_WORD = r"(?:cmd|command|⌘|ctrl|control|⌃|opt|option|alt|⌥|shift|⇧)"
_KEY_WORD = r"(?:[A-Za-z0-9`\-\[\]\\;,./'=]|return|enter|escape|esc|tab|space|delete|backspace|left|right|up|down|f(?:1[0-2]|[1-9]))"
# "Cmd+L", "Cmd + Shift + Z", "⌘L", "⇧⌘Z"
_PLUS_RE = re.compile(rf"(({_MOD_WORD})\s*(?:\+\s*{_MOD_WORD}\s*)*\+\s*{_KEY_WORD})", re.I)
_SYMBOL_RE = re.compile(r"((?:[⌘⇧⌥⌃]\s*)+([A-Za-z0-9]))")


def _normalize_extracted_combo(raw: str) -> Optional[str]:
    raw = (raw or "").strip()
    if not raw:
        return None
    # translate macOS symbols -> words
    s = raw
    for sym, word in _SYM_MODS.items():
        s = s.replace(sym, word + "+")
    # insert '+' between adjacent modifier words without '+', e.g. "cmd+shift+ z" etc.
    s = re.sub(r"\s+", "", s)
    if s.endswith("+"):
        return None
    s = re.sub(r"\+{2,}", "+", s)
    # if multiple modifiers glued (e.g. "cmd+shiftz") locate key token at the end
    parts = s.split("+")
    if parts and parts[0].lower() not in ("cmd", "command", "ctrl", "control", "opt", "option", "alt", "shift"):
        return None
    combo = normalize_combo(s)
    mods, key = split_combo(combo)
    if not mods or not key:
        return None
    if not is_valid_combo(combo):
        return None
    return combo


def extract_combo_from_text(text: str) -> Optional[str]:
    """Extract an explicit keyboard shortcut from a plan-step instruction, e.g.
    '按 Cmd+L 快捷键聚焦 Chrome 地址栏' -> 'cmd+l'; '按快捷键 Cmd+W 关闭窗口' -> 'cmd+w';
    '按下 ⌘W 关闭' -> 'cmd+w'; '⇧⌘Z 重做' -> 'cmd+shift+z'. Returns None when no explicit combo is present."""
    t = str(text or "")
    if not t:
        return None
    for rx in (_PLUS_RE, _SYMBOL_RE):
        for m in rx.finditer(t):
            combo = _normalize_extracted_combo(m.group(1))
            if combo:
                return combo
    return None
