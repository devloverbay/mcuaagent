"""Configuration loading: YAML + .env + ${VAR:-default} expansion."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

from .models import ConfigError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


_DOTENV_KEYS: set = set()  # env keys that came only from .env (not from the caller's real environment)


def load_dotenv(path: Path) -> None:
    """Minimal .env loader: KEY=VALUE, optional quotes / `export ` prefix; never overrides real env."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip()
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", key):
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key not in os.environ:
            os.environ[key] = val
            _DOTENV_KEYS.add(key)


def _flatten_keys(data: Any, prefix: str = "") -> set:
    out: set = set()
    if isinstance(data, dict):
        for k, v in data.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict):
                out |= _flatten_keys(v, key)
            else:
                out.add(key)
    return out


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        def repl(m: re.Match) -> str:
            return os.environ.get(m.group(1), m.group(2) if m.group(2) is not None else "")
        return _ENV_PATTERN.sub(repl, value)
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    return value


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _coerce(text: str, kind: type) -> Any:
    if kind is bool:
        return text.strip().lower() in ("1", "true", "yes", "on")
    if kind is float:
        return float(text)
    if kind is int:
        return int(text)
    return text


# Environment overrides applied after YAML expansion (convenient for CI / one-off runs).
_ENV_OVERRIDES: dict[str, tuple[str, type]] = {
    "MCUAAGENT_DECISION_API": ("decision.api", str),
    "MCUAAGENT_DECISION_URL": ("decision.url", str),
    "MCUAAGENT_DECISION_MODEL": ("decision.model", str),
    "MCUAAGENT_DECISION_IMAGE_MAX_SIDE": ("decision.image_max_side", int),
    "MCUAAGENT_DECISION_API_KEY": ("decision.api_key", str),
    "MCUAAGENT_DECISION_MOCK": ("decision.mock", bool),
    "MCUAAGENT_DECISION_TIMEOUT_S": ("decision.timeout_s", float),
    "MCUAAGENT_LLM_BASE_URL": ("llm.base_url", str),
    "MCUAAGENT_LLM_API_KEY": ("llm.api_key", str),
    "MCUAAGENT_LLM_MODEL": ("llm.model", str),
    "MCUAAGENT_MOCK": ("decision.mock", bool),
    "MCUAAGENT_OCR_ENABLED": ("ocr.enabled", bool),
    "MCUAAGENT_BROWSER_ENABLED": ("browser.enabled", bool),
    "MCUAAGENT_GRID_ENABLED": ("grid.enabled", bool),
    "MCUAAGENT_GRID_L3": ("grid.l3.enabled", bool),
    "MCUAAGENT_LLM_ASYNC_PREFETCH": ("llm.async_prefetch.enabled", bool),
    "MCUAAGENT_LLM_REASONING_EFFORT": ("llm.reasoning_effort", str),
    "MCUAAGENT_VERIFY_NOUL_POLICY": ("verify.noul_policy", str),
    "MCUAAGENT_VERIFY_FAST_STRONG": ("verify.fast_strong_pass", bool),
    "MCUAAGENT_DECISION_MERGED": ("decision.merged_post_action", bool),
    "MCUAAGENT_DECISION_CACHE": ("decision.cache.enabled", bool),
    "MCUAAGENT_OBS_PARALLEL": ("obs.parallel", bool),
    "MCUAAGENT_DECISION_GRAY_DUAL": ("decision.gray_dual_question", bool),
    "MCUAAGENT_GRID_ON_LOW_CONF": ("grid.on_low_confidence", bool),
    "MCUAAGENT_AX_BG_TIMEOUT_MS": ("obs.screen_ax_bg_timeout_ms", int),
    "MCUAAGENT_RETRY_KEY_SHORTCUTS": ("runtime.retry_key_shortcuts", bool),
    "MCUAAGENT_GRID_ONLY_CLICKS": ("grid.only_clicks", bool),
    "MCUAAGENT_GRID_MIN_VISIBLE": ("grid.min_visible", float),
    "MCUAAGENT_GRID_MIN_L1_PROB": ("grid.min_l1_prob", float),
    "MCUAAGENT_GRID_MIN_SCORE": ("grid.min_score", float),
    "MCUAAGENT_DECISION_RETRY_BACKOFF_S": ("decision.retry_backoff_s", float),
    "MCUAAGENT_PRESERVE_DONE_RULE": ("llm.preserve_done_rule_on_replan", bool),
    "MCUAAGENT_PLAN_SHORTCUT_STEPS": ("runtime.plan_shortcut_steps", bool),
    "MCUAAGENT_PLAN_DIRECT_TYPING": ("runtime.plan_direct_typing", bool),
    "MCUAAGENT_SELECT_ALL_BEFORE_TYPE": ("execution.select_all_before_type", bool),
    "MCUAAGENT_SCROLL_UNIT": ("scroll.unit", str),
    "MCUAAGENT_SCROLL_DURATION_S": ("scroll.duration_s", float),
    "MCUAAGENT_SCROLL_SPEED": ("scroll.speed", float),
    "MCUAAGENT_SCROLL_FREQUENCY": ("scroll.frequency", int),
    "MCUAAGENT_REFLECTION_ENABLED": ("reflection.enabled", bool),
    "MCUAAGENT_REFLECTION_SKILLS_DIR": ("reflection.skills_dir", str),
    "MCUAAGENT_HINT_PIPELINE_ENABLED": ("hint_pipeline.enabled", bool),
    "MCUAAGENT_EXECUTION_MODEL": ("hint_pipeline.execution.model", str),
    "MCUAAGENT_EXECUTION_BASE_URL": ("hint_pipeline.execution.base_url", str),
    "MCUAAGENT_PREDICTOR_MODEL": ("hint_pipeline.predictor.model", str),
    "MCUAAGENT_PREDICTOR_BASE_URL": ("hint_pipeline.predictor.base_url", str),
    "MCUAAGENT_CAPTURE_HUD": ("gui.capture_hud", bool),
}


def _load_yaml_file(cfg_path: Path, seen: Optional[set] = None) -> dict:
    """Load a YAML config, resolving an optional `_base: <relative-or-abs yaml>` overlay chain."""
    try:
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise ConfigError(f"配置文件 {cfg_path} YAML 解析失败: {e}") from e
    if not isinstance(data, dict):
        raise ConfigError(f"配置文件 {cfg_path} 顶层必须是对象")
    base_ref = data.pop("_base", None)
    if not base_ref:
        return data
    seen = set(seen or set())
    key = str(cfg_path.resolve())
    if key in seen:
        raise ConfigError(f"配置文件 _base 循环引用: {cfg_path}")
    seen.add(key)
    base_path = Path(str(base_ref))
    if not base_path.is_absolute():
        base_path = (cfg_path.parent / base_path).resolve()
    if not base_path.is_file():
        raise ConfigError(f"配置文件 {cfg_path} 的 _base 不存在: {base_path}")
    return _deep_merge(_load_yaml_file(base_path, seen), data)


class Config:
    """Thin dict wrapper with dotted access: cfg.get('runtime.max_steps', 15)."""

    def __init__(self, data: dict, path: str = ""):
        self.data = data or {}
        self.path = path

    def get(self, dotted: str, default: Any = None) -> Any:
        cur: Any = self.data
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return default if cur is None else cur

    def section(self, name: str) -> dict:
        v = self.get(name, {})
        return v if isinstance(v, dict) else {}

    def set(self, dotted: str, value: Any) -> None:
        cur = self.data
        parts = dotted.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = value

    def with_overrides(self, **dotted_values: Any) -> "Config":
        import copy

        c = Config(copy.deepcopy(self.data), self.path)
        for k, v in dotted_values.items():
            if v is not None:
                c.set(k.replace("__", "."), v)
        return c

    @property
    def thresholds(self) -> dict:
        t = self.section("thresholds")
        return {
            "done": float(t.get("done", 0.70)),
            "abstain": float(t.get("abstain", 0.50)),
            "conf": float(t.get("conf", 0.50)),
            "gray": float(t.get("gray", 0.15)),
            "verify": float(t.get("verify", 0.60)),
        }

    @property
    def verify_mode(self) -> str:
        return str(self.get("verify.mode", "rule_first"))

    def public_dict(self) -> dict:
        """Config copy safe for trace logs (secrets masked)."""
        import copy

        d = copy.deepcopy(self.data)

        def scrub(x: Any) -> None:
            if isinstance(x, dict):
                for k, v in x.items():
                    if isinstance(v, str) and any(s in k.lower() for s in ("api_key", "token", "secret", "password")):
                        x[k] = "***" if v else ""
                    else:
                        scrub(v)
            elif isinstance(x, list):
                for v in x:
                    scrub(v)

        scrub(d)
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "Config":
        return cls(data)


def load_config(path: str | os.PathLike | None = None, *, env_dir: str | os.PathLike | None = None) -> Config:
    # .env lookup: an explicit env_dir restricts the lookup to that directory (useful for tests / CI);
    # otherwise cwd first, then the project root (earlier wins via setdefault).
    env_dirs = [Path(env_dir)] if env_dir is not None else [Path.cwd(), PROJECT_ROOT]
    for d in env_dirs:
        load_dotenv(d / ".env")
    cfg_path = Path(path) if path else Path(os.environ.get("MCUAAGENT_CONFIG", str(DEFAULT_CONFIG_PATH)))
    if not cfg_path.is_file():
        raise ConfigError(f"配置文件不存在: {cfg_path}")
    # Explicit keys set in an overlay profile (`_base: ...`) must beat values loaded only from .env;
    # real shell/process env still beats the profile. (default.yaml has no _base -> .env overrides as before.)
    raw_top = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    profile_explicit = _flatten_keys(raw_top) if isinstance(raw_top, dict) and "_base" in raw_top else set()
    data = _load_yaml_file(cfg_path)
    data = _expand_env(data)
    for env_key, (dotted, kind) in _ENV_OVERRIDES.items():
        if env_key in os.environ and os.environ[env_key] != "":
            if env_key in _DOTENV_KEYS and dotted in profile_explicit:
                continue
            cur: Any = data
            parts = dotted.split(".")
            for p in parts[:-1]:
                cur = cur.setdefault(p, {}) if isinstance(cur, dict) else {}
            if isinstance(cur, dict):
                try:
                    cur[parts[-1]] = _coerce(os.environ[env_key], kind)
                except ValueError:
                    pass
    # List / string overrides that don't fit the simple dotted mapping above.
    if os.environ.get("MCUAAGENT_ALLOWED_CONTACTS"):
        data.setdefault("safety", {})["allowed_contacts"] = [
            s.strip() for s in os.environ["MCUAAGENT_ALLOWED_CONTACTS"].split(",") if s.strip()
        ]
    if os.environ.get("MCUAAGENT_CONFIRM_MODE"):
        data.setdefault("safety", {})["confirm_mode"] = os.environ["MCUAAGENT_CONFIRM_MODE"].strip()
    if os.environ.get("MCUAAGENT_RUNS_DIR"):
        data.setdefault("logging", {})["runs_dir"] = os.environ["MCUAAGENT_RUNS_DIR"].strip()
    return Config(data, str(cfg_path))
