"""HTTP client for the VLX-Decide-2B service (`POST /v1/systemone`) + tolerant response parsing.

Request format follows 项目策划书 3.4.1. Response schema of the deployed service may differ slightly;
`parse_decision` accepts common shapes (flat JSON, nested per-question objects, OpenAI-style wrappers,
probability dicts / logits, yes/no noul values). If your server returns something else, run
`mcuaagent probe-2b` and adjust the key lists in this file.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import re
import socket
import threading
import time
from collections import OrderedDict, deque
from typing import Any, Optional
from urllib.parse import urlparse

import httpx

from ..candidates.builder import build_criteria
from ..models import Candidate, Decision

CHOICE_KEYS = ("choice", "selected", "selected_id", "selection", "answer", "prediction", "next_control", "picked", "pick", "action")
SCORE_KEYS = ("probabilities", "probs", "probability", "scores", "logits", "distribution", "dist")
P_NONE_KEYS = ("p_none", "none_prob", "prob_none", "none_p", "none")
CONF_KEYS = ("confidence", "conf", "top_p", "top_prob", "score")
DONE_KEYS = ("done", "noul", "done_prob", "done_probability", "completion", "completed", "is_done", "success")
TEXT_KEYS = ("content", "text", "output", "result", "response", "message", "answer")
YES_STRINGS = {"yes", "y", "true", "1", "是", "对", "成功", "已完成", "完成", "passed", "pass"}
NO_STRINGS = {"no", "n", "false", "0", "否", "不", "不是", "失败", "未完成", "未成功", "failed", "fail"}
UNSURE_STRINGS = {"unknown", "unsure", "uncertain", "不确定", "不知道", "maybe"}


def _maybe_json(text: str) -> Any:
    if not isinstance(text, str):
        return None
    t = text.strip()
    if not t:
        return None
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", t, re.S)
    if m:
        t = m.group(1).strip()
    try:
        return json.loads(t)
    except Exception:
        pass
    # first {...} or [...] block
    for op, cl in (("{", "}"), ("[", "]")):
        a, b = t.find(op), t.rfind(cl)
        if a != -1 and b > a:
            try:
                return json.loads(t[a : b + 1])
            except Exception:
                continue
    return None


def _iter_dicts(data: Any, max_items: int = 300):
    queue: deque = deque([data])
    n = 0
    while queue and n < max_items:
        cur = queue.popleft()
        n += 1
        if isinstance(cur, str):
            parsed = _maybe_json(cur)
            if isinstance(parsed, (dict, list)):
                queue.append(parsed)
            continue
        if isinstance(cur, list):
            for it in cur[:60]:
                if isinstance(it, (dict, list, str)):
                    queue.append(it)
            continue
        if isinstance(cur, dict):
            yield cur
            for v in cur.values():
                if isinstance(v, (dict, list)):
                    queue.append(v)
                elif isinstance(v, str) and any(ch in v for ch in "{["):
                    queue.append(v)


def _softmax(scores: dict[str, float], temperature: float = 1.0) -> dict[str, float]:
    t = max(1e-6, float(temperature or 1.0))
    vmax = max(scores.values())
    exps = {k: math.exp((v - vmax) / t) for k, v in scores.items()}
    s = sum(exps.values()) or 1.0
    return {k: v / s for k, v in exps.items()}


def _renormalize_temperature(probs: dict[str, float], temperature: float) -> dict[str, float]:
    t = float(temperature or 1.0)
    if abs(t - 1.0) < 1e-6:
        return probs
    eps = 1e-9
    powered = {k: max(eps, v) ** (1.0 / t) for k, v in probs.items()}
    s = sum(powered.values()) or 1.0
    return {k: v / s for k, v in powered.items()}


def _extract_scores(dicts: list[dict], candidate_ids: list[str]) -> Optional[dict[str, float]]:
    ids_with_none = list(candidate_ids) + ["none"]
    for d in dicts:
        for key in SCORE_KEYS:
            if key not in d:
                continue
            v = d[key]
            if isinstance(v, dict) and v:
                nums = {}
                ok = True
                for kk, vv in v.items():
                    if isinstance(vv, (int, float)) and not isinstance(vv, bool):
                        nums[str(kk)] = float(vv)
                    else:
                        ok = False
                        break
                if ok and nums:
                    return nums
            elif isinstance(v, list) and v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
                arr = [float(x) for x in v]
                if len(arr) == len(ids_with_none):
                    return dict(zip(ids_with_none, arr))
                if len(arr) == len(candidate_ids):
                    out = dict(zip(candidate_ids, arr))
                    out["none"] = 0.0
                    return out
            elif isinstance(v, str):
                parsed = _maybe_json(v)
                if isinstance(parsed, (dict, list)):
                    res = _extract_scores([{"x": parsed}], candidate_ids)
                    if res:
                        return res
    return None


def _normalize_probabilities(scores: dict[str, float], candidate_ids: list[str], temperature: float) -> dict[str, float]:
    vals = list(scores.values())
    is_prob = all(0.0 <= v <= 1.0 for v in vals) and abs(sum(vals) - 1.0) <= 0.08 and len(vals) > 0
    if is_prob:
        probs = _renormalize_temperature(scores, temperature)
    else:
        probs = _softmax(scores, temperature)
    # keep only valid option keys, renormalize
    valid = set(candidate_ids) | {"none"}
    probs = {k: v for k, v in probs.items() if k in valid and v >= 0}
    s = sum(probs.values())
    if s > 0:
        probs = {k: v / s for k, v in probs.items()}
    return probs


def _match_choice_str(v: Any, candidate_ids: list[str]) -> Optional[str]:
    if not isinstance(v, str):
        return None
    s = v.strip()
    if not s:
        return None
    low = s.lower()
    if low in ("none", "以上都不是", "都不是", "都不是以上", "null"):
        return "none"
    if s in candidate_ids:
        return s
    if low in candidate_ids:
        return low
    # string containing exactly one candidate id
    hits = [cid for cid in candidate_ids if re.search(rf"(?<![A-Za-z0-9_]){re.escape(cid)}(?![A-Za-z0-9_])", s)]
    if len(hits) == 1:
        return hits[0]
    return None


def _parse_noul_value(v: Any) -> Optional[float]:
    if v is None:
        return None
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    if isinstance(v, (int, float)):
        x = float(v)
        if 0.0 <= x <= 1.0:
            return x
        if 1.0 < x <= 100.0:
            return min(1.0, x / 100.0)
        return None
    if isinstance(v, str):
        s = v.strip().lower()
        if s in YES_STRINGS:
            return 1.0
        if s in NO_STRINGS:
            return 0.0
        if s in UNSURE_STRINGS:
            return 0.5
        try:
            return _parse_noul_value(float(s))
        except ValueError:
            return None
    if isinstance(v, dict):
        # e.g. {"yes": 0.8, "no": 0.2, "unknown": 0.0} or {"prob": 0.7, "answer": "yes"}
        for k in ("probability", "prob", "score", "p", "yes_prob", "p_yes"):
            if k in v:
                r = _parse_noul_value(v[k])
                if r is not None:
                    return r
        yes = v.get("yes", v.get("是", v.get("true")))
        no = v.get("no", v.get("否", v.get("false")))
        if isinstance(yes, (int, float)) or isinstance(no, (int, float)):
            y = float(yes or 0.0)
            n = float(no or 0.0)
            if 0 <= y <= 1 and 0 <= n <= 1 and (y + n) > 0:
                return y / (y + n)
        for k in ("answer", "label", "value", "result", "choice", "text"):
            if k in v:
                r = _parse_noul_value(v[k])
                if r is not None:
                    return r
    return None


def _extract_done(dicts: list[dict]) -> Optional[float]:
    for d in dicts:
        for key in DONE_KEYS:
            if key in d:
                r = _parse_noul_value(d[key])
                if r is not None:
                    return r
    return None


def _extract_texts(data: Any) -> list[str]:
    out: list[str] = []

    def walk(x: Any, depth: int = 0) -> None:
        if depth > 6 or len(out) > 60:
            return
        if isinstance(x, str):
            out.append(x)
        elif isinstance(x, list):
            for it in x:
                walk(it, depth + 1)
        elif isinstance(x, dict):
            for k, v in x.items():
                if k.lower() in TEXT_KEYS or k.lower() in ("choices", "results", "outputs"):
                    walk(v, depth + 1)

    walk(data)
    return out


def parse_decision(
    data: Any,
    candidate_ids: list[str],
    *,
    latency_ms: int = 0,
    temperature: float = 1.0,
) -> Decision:
    """Turn an arbitrary-ish service response into a Decision."""
    try:
        excerpt = json.dumps(data, ensure_ascii=False) if not isinstance(data, str) else data
    except Exception:
        excerpt = str(data)
    excerpt = (excerpt or "")[:2000]
    dicts = list(_iter_dicts(data)) if not isinstance(data, str) else list(_iter_dicts(data))

    probs = _extract_scores(dicts, candidate_ids)
    if probs:
        probs = _normalize_probabilities(probs, candidate_ids, temperature)

    # 1) explicit choice string
    choice: Optional[str] = None
    for d in dicts:
        for key in CHOICE_KEYS:
            if key in d and not isinstance(d[key], (dict, list)):
                c = _match_choice_str(d[key], candidate_ids)
                if c is not None:
                    choice = c
                    break
        if choice is not None:
            break
    # 2) choice from probability argmax
    if choice is None and probs:
        choice = max(probs.items(), key=lambda kv: kv[1])[0] if probs else None
    # 3) search free text outputs for a candidate id / none
    if choice is None:
        for txt in _extract_texts(data):
            c = _match_choice_str(txt, candidate_ids)
            if c is not None:
                choice = c
                break
            inner = _maybe_json(txt)
            if isinstance(inner, dict):
                sub = parse_decision(inner, candidate_ids, latency_ms=latency_ms, temperature=temperature)
                if not sub.error and sub.choice:
                    return sub
    if choice is None:
        return Decision(choice="none", confidence=0.0, done=_extract_done(dicts) or 0.0, latency_ms=latency_ms,
                        error="响应中无法解析 choice", raw_excerpt=excerpt, raw=data)

    # p_none
    p_none: Optional[float] = None
    if probs and "none" in probs:
        p_none = float(probs["none"])
    if p_none is None:
        for d in dicts:
            for key in P_NONE_KEYS:
                if key in d and key != "none" and isinstance(d[key], (int, float)) and not isinstance(d[key], bool):
                    v = float(d[key])
                    if 0.0 <= v <= 1.0:
                        p_none = v
                        break
            if p_none is not None:
                break
    if p_none is None:
        p_none = 1.0 if choice == "none" else 0.0

    # confidence: an explicit field returned by the service wins. The OmAI Decide API's
    # `confidence` is not identical to the top probability (choice=none can have confidence < p_none),
    # so the old "probs[choice]" rule must only be a fallback.
    confidence: Optional[float] = None
    for d in dicts:
        for key in CONF_KEYS:
            if key in d and isinstance(d[key], (int, float)) and not isinstance(d[key], bool):
                v = float(d[key])
                if 0.0 <= v <= 1.0:
                    confidence = v
                    break
            elif key in d and isinstance(d[key], str):
                try:
                    v = float(d[key])
                    if 0.0 <= v <= 1.0:
                        confidence = v
                        break
                except ValueError:
                    pass
        if confidence is not None:
            break
    if confidence is None and probs and choice in probs:
        confidence = float(probs[choice])
    probs_missing = confidence is None
    if confidence is None:
        confidence = 1.0 if choice != "none" else 0.0

    done = _extract_done(dicts)
    if done is None:
        done = 0.0

    return Decision(
        choice=choice,
        p_none=max(0.0, min(1.0, float(p_none))),
        confidence=max(0.0, min(1.0, float(confidence))),
        done=max(0.0, min(1.0, float(done))),
        latency_ms=latency_ms,
        raw_excerpt=("(no probabilities in response) " if probs_missing else "") + excerpt,
        probs=dict(probs or {}),
        raw=data,
    )


def parse_noul_score(data: Any) -> Optional[float]:
    if isinstance(data, (int, float, bool)):
        return _parse_noul_value(data)
    dicts = list(_iter_dicts(data))
    for d in dicts:
        for key in ("noul", "verify", "success", "passed", "done", "answer", "result", "probability", "score", "prob", "confidence"):
            if key in d:
                r = _parse_noul_value(d[key])
                if r is not None:
                    return r
    for key in ("probabilities", "probs", "distribution"):
        for d in dicts:
            v = d.get(key)
            if isinstance(v, dict):
                for k in ("yes", "true", "是", "pass", "success"):
                    if k in v and isinstance(v[k], (int, float)):
                        return float(v[k])
    for txt in _extract_texts(data):
        inner = _maybe_json(txt)
        if isinstance(inner, (dict, list)):
            r = parse_noul_score(inner)
            if r is not None:
                return r
        s = txt.strip().lower()
        if s in YES_STRINGS | NO_STRINGS | UNSURE_STRINGS:
            return _parse_noul_value(s)
    return None


DEFAULT_DECIDE_MODEL = "VLX-Decide-1.0-27B"
NONE_CRITERION = "以上都不是：画面中没有能推进当前子目标的候选控件"

# --------------------------------------------------------------------------- process-wide Decide LRU cache (P0-5)
_DECIDE_CACHE: "OrderedDict[str, tuple[float, Any]]" = OrderedDict()
_DECIDE_CACHE_LOCK = threading.Lock()


def decide_cache_key(payload: dict) -> Optional[str]:
    """Cache key = image sha256 + canonical questions + model (dict key order / none position normalised by sort_keys)."""
    try:
        img = None
        if isinstance(payload.get("images"), list) and payload["images"]:
            img = payload["images"][0]
        else:
            for part in payload.get("state") or []:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    img = (part.get("image_url") or {}).get("url")
                    break
        if not img:
            return None
        img_hash = hashlib.sha256(str(img).encode("utf-8")).hexdigest()
        canon = json.dumps({"model": payload.get("model"), "questions": payload.get("questions") or {}},
                           ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        q_hash = hashlib.sha256(canon.encode("utf-8")).hexdigest()
        return img_hash + ":" + q_hash
    except Exception:
        return None


def clear_decide_cache() -> None:
    with _DECIDE_CACHE_LOCK:
        _DECIDE_CACHE.clear()


def decide_cache_stats() -> int:
    with _DECIDE_CACHE_LOCK:
        return len(_DECIDE_CACHE)


def _order_criteria(candidates: list[Candidate], rng: Optional[random.Random], value_fn) -> dict:
    """Shuffle candidate order and insert `none` at a random position (avoid position bias)."""
    r = rng or random
    items = [(c.id, value_fn(c)) for c in candidates]
    r.shuffle(items)
    none_pos = r.randint(0, len(items))
    out: dict = {}
    inserted = False
    for i, (k, v) in enumerate(items):
        if i == none_pos:
            out["none"] = NONE_CRITERION
            inserted = True
        out[k] = v
    if not inserted:
        out["none"] = NONE_CRITERION
    return out


def build_choice_payload(
    image_data_url: str,
    candidates: list[Candidate],
    instruction: str,
    state: dict,
    done_instruction: str,
    rng: Optional[random.Random] = None,
    *,
    api: str = "decide",
    model: str = DEFAULT_DECIDE_MODEL,
) -> dict:
    """Build the request body for `next_control` (choice) + `done` (noul).

    api="decide"  -> OmAI Decide API: POST {endpoint}/os/v1/chat/decisions
                     {"model", "state": [text, image_url], "questions": {id: {type, instructions, criteria}}}
    api="legacy"  -> 方案 v0.3 的 POST /v1/systemone（images/coords/state/questions.next_control{render, criteria{id:{text,region}}}）
    """
    if str(api).lower() != "decide":
        criteria = build_criteria(candidates, rng=rng, shuffle=True)
        return {
            "images": [image_data_url],
            "coords": "norm1000",
            "state": state,
            "questions": {
                "next_control": {
                    "type": "choice",
                    "render": "marks",
                    "instructions": instruction,
                    "criteria": criteria,
                },
                "done": {"type": "noul", "instructions": done_instruction},
            },
        }

    # ---- OmAI Decide API ----
    def _crit_value(c: Candidate) -> str:
        if c.source == "key":  # keyboard shortcut: no mark on the screenshot, describe keys + purpose
            return f"{c.text}：{c.role_description}" if c.role_description else c.text
        return f"{c.text}（截图徽章编号 {c.rank}）"

    criteria = _order_criteria(candidates, rng, _crit_value)
    app = str((state or {}).get("app") or "未知")
    window = str((state or {}).get("window") or "")
    step = (state or {}).get("step", "?")
    state_text = "\n".join([
        f"应用：{app}；窗口：{window}；第 {step} 步。",
        "图片是当前 macOS 窗口截图。截图上叠加了候选控件的彩色圆形编号徽章，徽章上的数字就是候选编号"
        "（与 choice 候选项键的数字后缀一致，例如 ax_3 对应徽章 3；ax_/dom_/ocr_ 前缀只表示候选来源）。",
        "以 key_ 开头的候选项是键盘快捷指令（如按 ⌘S 保存、⌘F 查找、⌘W 关闭窗口、↩ 回车确认）：它们没有画面位置、不在截图上画徽章，直接按候选项的文字描述选择即可。",
        f"当前子目标：{instruction}",
        "请从 criteria 中选出最能推进当前子目标的一项——可以是点击某个界面控件，也可以是按下某个键盘快捷指令；如果候选里没有能推进子目标的选项，或当前无需操作，选择 none。",
    ])
    return {
        "model": model or DEFAULT_DECIDE_MODEL,
        "state": [state_text, {"type": "image_url", "image_url": {"url": image_data_url}}],
        "questions": {
            "next_control": {
                "type": "choice",
                "instructions": f"结合截图与当前子目标「{instruction}」，下一步应当操作哪个候选控件，或使用哪个键盘快捷指令？",
                "criteria": criteria,
            },
            "done": {
                "type": "noul",
                "instructions": done_instruction,
                "criteria": {
                    "true": "截图中的当前界面已经满足全部完成条件。",
                    "false": "截图中的当前界面尚未满足完成条件，或不能确定。",
                },
            },
        },
    }


def build_noul_payload(
    image_data_url: str,
    instruction: str,
    state: dict,
    *,
    api: str = "decide",
    model: str = DEFAULT_DECIDE_MODEL,
) -> dict:
    if str(api).lower() != "decide":
        return {
            "images": [image_data_url],
            "coords": "norm1000",
            "state": state,
            "questions": {"verify": {"type": "noul", "instructions": instruction}},
        }
    app = str((state or {}).get("app") or "未知")
    window = str((state or {}).get("window") or "")
    state_text = f"应用：{app}；窗口：{window}。\n图片是执行上一步操作后的 macOS 窗口截图。"
    return {
        "model": model or DEFAULT_DECIDE_MODEL,
        "state": [state_text, {"type": "image_url", "image_url": {"url": image_data_url}}],
        "questions": {
            "verify": {
                "type": "noul",
                "instructions": instruction,
                "criteria": {
                    "true": "截图表明上一步操作成功，界面出现了预期的状态变化。",
                    "false": "截图表明上一步操作未成功，或界面没有出现预期的状态变化。",
                },
            }
        },
    }


class DecisionClient:
    def __init__(self, cfg, transport: Optional[httpx.BaseTransport] = None):
        get = cfg.get if hasattr(cfg, "get") else (lambda k, d=None: d)
        self.url = str(get("decision.url", "http://127.0.0.1:8000/v1/systemone"))
        self.api_key = str(get("decision.api_key", "") or "")
        self.api = str(get("decision.api", "decide") or "decide").lower()
        self.model = str(get("decision.model", DEFAULT_DECIDE_MODEL) or DEFAULT_DECIDE_MODEL)
        self.timeout_s = float(get("decision.timeout_s", 30.0))
        self.connect_timeout_s = float(get("decision.connect_timeout_s", 5.0))
        self.retries = int(get("decision.retries", 1))
        self.retry_backoff_s = float(get("decision.retry_backoff_s", 0.0) or 0.0)
        self.temperature = float(get("decision.probability_temperature", 1.0))
        self.cache_enabled = bool(get("decision.cache.enabled", True))
        self.cache_ttl_s = float(get("decision.cache.ttl_s", 300.0))
        self.cache_maxsize = max(1, int(get("decision.cache.maxsize", 64)))
        self.last_cache_hit = False
        self._client = httpx.Client(
            timeout=httpx.Timeout(self.timeout_s, connect=self.connect_timeout_s),
            transport=transport,
            follow_redirects=True,
        )

    def _headers(self) -> dict:
        h = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass

    def _post(self, payload: dict) -> tuple[Any, int, str]:
        t0 = time.perf_counter()
        self.last_cache_hit = False
        cache_key = decide_cache_key(payload) if self.cache_enabled else None
        if cache_key:
            now = time.time()
            with _DECIDE_CACHE_LOCK:
                hit = _DECIDE_CACHE.get(cache_key)
                if hit is not None:
                    ts, cached = hit
                    if now - ts <= self.cache_ttl_s:
                        _DECIDE_CACHE.move_to_end(cache_key)
                        self.last_cache_hit = True
                        return copy.deepcopy(cached), 0, ""
                    _DECIDE_CACHE.pop(cache_key, None)
        last_err = ""
        for attempt in range(self.retries + 1):
            try:
                r = self._client.post(self.url, json=payload, headers=self._headers())
                lat = int((time.perf_counter() - t0) * 1000)
                if r.status_code >= 500 or r.status_code == 429:
                    last_err = f"HTTP {r.status_code}: {r.text[:200]}"
                    # back off before retrying transient 5xx / 429 (e.g. Decide API "上传并发已满，请稍后重试")
                    if attempt < self.retries and self.retry_backoff_s > 0:
                        time.sleep(self.retry_backoff_s * (attempt + 1))
                    continue
                if r.status_code >= 400:
                    return None, lat, f"HTTP {r.status_code}: {r.text[:300]}"
                try:
                    parsed = r.json()
                except Exception:
                    return r.text, lat, ""
                if cache_key:
                    try:
                        with _DECIDE_CACHE_LOCK:
                            _DECIDE_CACHE[cache_key] = (time.time(), copy.deepcopy(parsed))
                            _DECIDE_CACHE.move_to_end(cache_key)
                            while len(_DECIDE_CACHE) > self.cache_maxsize:
                                _DECIDE_CACHE.popitem(last=False)
                    except Exception:
                        pass
                return parsed, lat, ""
            except httpx.TimeoutException:
                last_err = f"请求超时（{self.timeout_s}s，第 {attempt + 1} 次）"
            except httpx.HTTPError as e:
                last_err = f"网络错误: {e}"
            except Exception as e:
                last_err = f"调用异常: {e}"
        return None, int((time.perf_counter() - t0) * 1000), last_err or "未知错误"

    def decide(
        self,
        image_data_url: str,
        candidates: list[Candidate],
        instruction: str,
        state: dict,
        done_instruction: str,
        rng: Optional[random.Random] = None,
    ) -> Decision:
        payload = build_choice_payload(image_data_url, candidates, instruction, state, done_instruction, rng=rng,
                                       api=self.api, model=self.model)
        data, lat, err = self._post(payload)
        if err:
            return Decision(error=err, latency_ms=lat, raw_excerpt=err)
        d = parse_decision(data, [c.id for c in candidates], latency_ms=lat, temperature=self.temperature)
        d.cache_hit = bool(self.last_cache_hit)
        return d

    def decide_merged(
        self,
        image_data_url: str,
        candidates: list[Candidate],
        next_instruction: str,
        state: dict,
        done_instruction: str,
        verify_question: Optional[str] = None,
        rng: Optional[random.Random] = None,
    ) -> "MergedReply":
        """P0-2: one Decide request with verify_prev (noul) + next_choice (choice) + done (noul)."""
        from .merged import build_merged_payload, parse_merged_reply

        expect_next = bool(next_instruction and candidates)
        payload = build_merged_payload(
            image_data_url, candidates, next_instruction, state, done_instruction, verify_question,
            model=self.model, rng=rng, api=self.api,
        )
        data, lat, err = self._post(payload)
        if err:
            from .merged import MergedReply

            return MergedReply(error=err, latency_ms=lat, cache_hit=bool(self.last_cache_hit))
        return parse_merged_reply(
            data, [c.id for c in candidates] if expect_next else [],
            expect_verify=bool(verify_question), expect_next=expect_next,
            latency_ms=lat, temperature=self.temperature, cache_hit=bool(self.last_cache_hit),
        )

    def noul(self, image_data_url: str, instruction: str, state: dict) -> tuple[Optional[float], int, str]:
        payload = build_noul_payload(image_data_url, instruction, state, api=self.api, model=self.model)
        data, lat, err = self._post(payload)
        if err:
            return None, lat, err
        score = parse_noul_score(data)
        if score is None:
            return None, lat, "响应中无法解析 noul"
        return max(0.0, min(1.0, float(score))), lat, ""

    def probe_payload(self, payload: dict) -> tuple[Any, int, str]:
        """Low-level helper used by `mcuaagent probe-2b`."""
        return self._post(payload)

    def grid_request(self, payload: dict) -> tuple[Any, int, str]:
        """Send a grid-grounding request payload (L1/L2/L3); returns (json, latency_ms, error)."""
        return self._post(payload)

    def tcp_reachable(self) -> tuple[bool, str]:
        try:
            u = urlparse(self.url)
            host = u.hostname or "127.0.0.1"
            port = u.port or (443 if u.scheme == "https" else 80)
            with socket.create_connection((host, port), timeout=min(3.0, self.connect_timeout_s)):
                return True, f"{host}:{port} 可连接"
        except Exception as e:
            return False, f"{self.url} 不可达: {e}"
