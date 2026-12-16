"""Objective rule checks (PASS / FAIL / UNKNOWN) for done_rule and post-action verification."""
from __future__ import annotations

from typing import Any, Optional

from PIL import Image

from ..candidates.rank import normalize_text
from ..constants import TEXT_INPUT_ROLES
from ..mac import apps as mac_apps
from ..mac.input import Clipboard  # noqa: F401  (re-export convenience for tests)
from ..obs.summary import summarize_obs  # noqa: F401
from ..models import ActionResult, Candidate, Observation, Plan, PlanStep, RuleResult

EXPLICIT_CHECK_TYPES = {"app", "window_title_contains", "window_title_not_contains", "text_visible", "ax_value_contains", "element_exists"}


# ---------------------------------------------------------------------------
# Screenshot hashing / diff (Pillow only)
# ---------------------------------------------------------------------------
def _gray(image: Image.Image, width: int = 0) -> Image.Image:
    g = image.convert("L")
    if width and g.width > width:
        h = max(1, round(g.height * width / g.width))
        g = g.resize((width, h), Image.BILINEAR)
    return g


def a_hash(image: Image.Image, size: int = 8) -> int:
    g = image.convert("L").resize((size, size), Image.BILINEAR)
    px = list(g.getdata())
    avg = sum(px) / max(1, len(px))
    bits = 0
    for i, p in enumerate(px):
        if p > avg:
            bits |= 1 << i
    return bits


def hamming(a: int, b: int) -> int:
    return bin(int(a) ^ int(b)).count("1")


def image_digest(image: Image.Image) -> str:
    """Strong content digest of a screenshot for OCR cache keys (aHash has only 64 bits and collides between
    similar-looking screens such as different open menus)."""
    try:
        import hashlib

        h = hashlib.blake2b(digest_size=16)
        h.update(str(image.size).encode())
        h.update(image.convert("RGB").tobytes())
        return h.hexdigest()
    except Exception:
        return ""


def a_hash_hex(image: Image.Image) -> str:
    return f"{a_hash(image):016x}"


def region_diff_ratio(
    before: Image.Image,
    after: Image.Image,
    *,
    bbox_norm: Optional[tuple[float, float, float, float]] = None,
    margin_norm: float = 25.0,
    analysis_width: int = 720,
    pixel_threshold: int = 22,
) -> float:
    """Fraction of pixels that changed (0..1) inside bbox+margin (or the whole image)."""
    if before is None or after is None:
        return 0.0
    if before.size != after.size:
        return 1.0
    a = _gray(before, analysis_width)
    b = _gray(after, analysis_width)
    w, h = a.size
    if bbox_norm is not None:
        x, y, bw, bh = bbox_norm
        x0 = max(0, int((x - margin_norm) / 1000.0 * w))
        y0 = max(0, int((y - margin_norm) / 1000.0 * h))
        x1 = min(w, int((x + bw + margin_norm) / 1000.0 * w) + 1)
        y1 = min(h, int((y + bh + margin_norm) / 1000.0 * h) + 1)
        if x1 - x0 >= 2 and y1 - y0 >= 2:
            a = a.crop((x0, y0, x1, y1))
            b = b.crop((x0, y0, x1, y1))
    pa, pb = list(a.getdata()), list(b.getdata())
    n = len(pa)
    if n == 0:
        return 0.0
    changed = sum(1 for u, v in zip(pa, pb) if abs(u - v) > pixel_threshold)
    return changed / n


# ---------------------------------------------------------------------------
class RuleEngine:
    def __init__(self, cfg, ocr_reader=None):
        self.cfg = cfg
        self.ocr_reader = ocr_reader
        get = cfg.get if hasattr(cfg, "get") else (lambda k, d=None: d)
        self.pixel_diff_threshold = float(get("verify.pixel_diff_threshold", 0.015))
        self.draw_pixel_diff_threshold = float(get("draw.pixel_diff_threshold", 0.002) or 0.002)
        self.margin_norm = float(get("verify.pixel_diff_margin_norm", 25.0))
        self.analysis_width = int(get("verify.image_analysis_width", 720))
        self.ocr_enabled = bool(get("ocr.enabled", True))
        self._ocr_text_cache: dict[str, list[str]] = {}
        self._ocr_ready: set[str] = set()

    # ----------------------------------------------------------- text helpers
    @staticmethod
    def _ax_texts(obs: Observation, include_inputs: bool = True) -> list[str]:
        out: list[str] = []
        if obs.ax is not None:
            for n in obs.ax.nodes:
                if not include_inputs and n.source == "ax" and n.role in TEXT_INPUT_ROLES:
                    continue  # editable-field AXValue is not evidence that a message was sent
                for v in (n.title, n.description, n.value, n.role_description):
                    if v and v.strip():
                        out.append(v)
        for n in obs.dom_nodes:
            if n.title:
                out.append(n.title)
        if obs.ocr_used:
            for n in obs.ocr_nodes:
                if n.title:
                    out.append(n.title)
        return out

    def _ensure_ocr(self, obs: Observation) -> list[str]:
        """Lazily run OCR for text_visible checks when the observation was not OCR'd yet."""
        # Strong screenshot digest: the 64-bit aHash collides between different open menus, which used to
        # return the OCR text of an earlier menu for a text_visible check.
        key = (image_digest(obs.screenshot) if obs.screenshot is not None else "") or obs.screenshot_phash or obs.obs_id
        if key in self._ocr_text_cache:
            return self._ocr_text_cache[key]
        texts: list[str] = []
        if obs.ocr_used and obs.ocr_nodes:
            texts = [n.title for n in obs.ocr_nodes if n.title]
        elif self.ocr_enabled and self.ocr_reader is not None and obs.screenshot is not None:
            try:
                items = self.ocr_reader.recognize(obs.screenshot)
                texts = [it.text for it in items if it.text]
            except Exception:
                texts = []
        if len(self._ocr_text_cache) > 120:
            self._ocr_text_cache.clear()
        self._ocr_text_cache[key] = texts
        return texts

    def _find_text(self, obs: Observation, needle: str, include_inputs: bool = True) -> tuple[bool, str, str]:
        nn = normalize_text(needle)
        if not nn:
            return False, "", ""
        for t in self._ax_texts(obs, include_inputs=include_inputs):
            if nn in normalize_text(t):
                return True, "ax_or_ocr", t[:60]
        # lazy OCR can be skipped for intermediate rule_done checks (expensive: ~0.6-1.9 s on full screenshot)
        if getattr(self, "_allow_lazy_ocr", True):
            for t in self._ensure_ocr(obs):
                if nn in normalize_text(t):
                    return True, "ocr", t[:60]
        return False, "", ""

    # ----------------------------------------------------------- explicit checks
    def _eval_one(self, check: dict, obs: Observation) -> tuple[str, dict]:
        t = str(check.get("type", "")).strip()
        v = check.get("value")
        ev: dict[str, Any] = {"type": t, "value": v}
        if obs is None:
            return "UNKNOWN", {**ev, "status": "UNKNOWN", "detail": "无观测数据"}
        if t == "app":
            target = str(v or "")
            info = {"bundle_id": obs.app_bundle, "name": obs.app_name}
            ok = mac_apps.frontmost_matches(self.cfg, target, info, obs.window)
            actual = f"{obs.app_bundle or obs.app_name}"
            return ("PASS" if ok else "FAIL"), {**ev, "status": "PASS" if ok else "FAIL", "actual": actual}
        if t in ("window_title_contains", "window_title_not_contains"):
            title = (obs.window.title if obs.window else "") or ""
            needle = str(v or "")
            contains = needle.lower() in title.lower()
            ok = contains if t == "window_title_contains" else (not contains)
            return ("PASS" if ok else "FAIL"), {**ev, "status": "PASS" if ok else "FAIL", "actual": title[:120]}
        if t in ("text_visible", "ax_value_contains", "element_exists"):
            found, src, actual = self._find_text(obs, str(v or ""))
            return ("PASS" if found else "FAIL"), {**ev, "status": "PASS" if found else "FAIL", "source": src, "actual": actual}
        return "UNKNOWN", {**ev, "status": "UNKNOWN", "detail": f"未知检查类型 {t}"}

    def _eval_check(self, check: Any, obs: Observation) -> tuple[str, dict]:
        if not isinstance(check, dict):
            return "UNKNOWN", {"status": "UNKNOWN", "detail": "非法检查项"}
        t = str(check.get("type", "")).strip()
        if t in ("all", "any"):
            subs = [c for c in (check.get("checks") or []) if isinstance(c, dict)]
            ev_subs = []
            statuses = []
            for c in subs:
                s, e = self._eval_check(c, obs)
                statuses.append(s)
                ev_subs.append(e)
            if not statuses:
                status = "UNKNOWN"
            elif t == "all":
                status = "FAIL" if "FAIL" in statuses else ("PASS" if all(s == "PASS" for s in statuses) else "UNKNOWN")
            else:
                status = "PASS" if "PASS" in statuses else ("FAIL" if all(s == "FAIL" for s in statuses) else "UNKNOWN")
            return status, {"type": t, "status": status, "checks": ev_subs}
        return self._eval_one(check, obs)

    def eval_checks(self, checks: list[dict], obs: Observation, rule: str = "checks") -> RuleResult:
        if not checks:
            return RuleResult("UNKNOWN", rule, [], "空检查列表")
        statuses, ev = [], []
        for c in checks:
            s, e = self._eval_check(c, obs)
            statuses.append(s)
            ev.append(e)
        if "FAIL" in statuses:
            status = "FAIL"
        elif all(s == "PASS" for s in statuses):
            status = "PASS"
        else:
            status = "UNKNOWN"
        failed = [e.get("value") for e, s in zip(ev, statuses) if s != "PASS"]
        reason = "" if status == "PASS" else f"未满足: {failed}"
        return RuleResult(status, rule, ev, reason)

    @staticmethod
    def extract_checks(rule: Any) -> list[dict]:
        if isinstance(rule, list):
            return [c for c in rule if isinstance(c, dict)]
        if not isinstance(rule, dict):
            return []
        if isinstance(rule.get("checks"), list):
            return [c for c in rule["checks"] if isinstance(c, dict)]
        if rule.get("type"):
            return [rule]
        return []

    def rule_done(self, plan: Plan, obs: Observation, allow_lazy_ocr: bool = True) -> bool:
        """Completion check. `allow_lazy_ocr=False` skips OCR for text_visible checks (AX/OCR nodes already present
        in obs are still used) — useful for intermediate steps while many subgoals remain."""
        if plan is None or obs is None:
            return False
        checks = self.extract_checks(plan.done_rule or {})
        checks = [c for c in checks if str(c.get("type", "")) in EXPLICIT_CHECK_TYPES]
        if not checks:
            return False
        prev = getattr(self, "_allow_lazy_ocr", True)
        self._allow_lazy_ocr = bool(allow_lazy_ocr)
        try:
            r = self.eval_checks(checks, obs, rule="done_rule")
        finally:
            self._allow_lazy_ocr = prev
        return r.status == "PASS"

    # ----------------------------------------------------------- post-action rules
    def verify_action(
        self,
        step: Optional[PlanStep],
        plan: Optional[Plan],
        before: Optional[Observation],
        after: Optional[Observation],
        action: ActionResult,
        candidate: Optional[Candidate] = None,
        *,
        typed_text: str = "",
        sent: bool = False,
    ) -> RuleResult:
        if after is None:
            return RuleResult("UNKNOWN", "verify", [], "缺少执行后观测")
        # 1) explicit expectation from the plan step
        if step is not None and step.expect:
            checks = self.extract_checks(step.expect)
            checks = [c for c in checks if str(c.get("type", "")) in EXPLICIT_CHECK_TYPES]
            if checks:
                r = self.eval_checks(checks, after, rule="expect")
                return RuleResult(r.status, "expect", r.evidence, r.reason)

        ev: list[dict] = []

        # 2) open_app
        if action.type == "open_app":
            target = action.text or (step.app_target if step else "") or ""
            info = {"bundle_id": after.app_bundle, "name": after.app_name}
            if mac_apps.frontmost_matches(self.cfg, target, info, after.window):
                return RuleResult("PASS", "open_app", [{"type": "app", "expected": target, "actual": after.app_bundle or after.app_name, "status": "PASS"}])
            return RuleResult("UNKNOWN", "open_app", [{"type": "app", "expected": target, "actual": after.app_bundle or after.app_name, "status": "UNKNOWN"}],
                              f"目标 app「{target}」尚未到前台（当前 {after.app_bundle or after.app_name}）")

        # 3) send (typed text + Return) / text visibility
        if sent or (action.type == "press_key" and typed_text):
            if typed_text:
                exp_n = normalize_text(typed_text)
                # If a readable input field still holds the text, the send almost certainly did not happen
                # (or is still pending). Check this BEFORE searching texts: OCR would also see the input box.
                readable = [
                    n for n in (after.ax.nodes if after.ax else [])
                    if n.source == "ax" and n.role in TEXT_INPUT_ROLES and n.bbox_pt is not None and n.value
                ]
                still_in_input = any(exp_n in normalize_text(n.value) for n in readable)
                ev.append({"type": "input_field_check", "still_contains_text": still_in_input, "status": "UNKNOWN" if still_in_input else "PASS"})
                if still_in_input:
                    return RuleResult("UNKNOWN", "send_text_visible", ev, "期望文本仍在输入框中，可能尚未发送")
                # Search AX static texts + OCR; exclude editable field values so a focused input box cannot fake success.
                found, src, actual = self._find_text(after, typed_text, include_inputs=False)
                ev.append({"type": "text_visible", "expected": typed_text[:60], "source": src, "actual": actual, "status": "PASS" if found else "UNKNOWN"})
                if found:
                    return RuleResult("PASS", "send_text_visible", ev)
                return RuleResult("UNKNOWN", "send_text_visible", ev, "未在界面中找到已发送文本（AX 与 OCR 均未命中）")
            # Enter without text: fall through to change detection

        # 4) typed text into an input field
        if action.type == "type_text":
            expected = typed_text or action.text
            exp_n = normalize_text(expected)
            fields = [n for n in (after.ax.nodes if after.ax else []) if n.role in TEXT_INPUT_ROLES and n.bbox_pt is not None]
            readable = [n for n in fields if n.value]
            hit = next((n for n in fields if exp_n and exp_n in normalize_text(n.value)), None)
            ev.append({"type": "typed_text", "expected": expected[:60], "readable_fields": len(readable),
                       "status": "PASS" if hit else ("FAIL" if readable else "UNKNOWN")})
            if hit is not None:
                return RuleResult("PASS", "type_text_axvalue", ev)
            if readable:
                return RuleResult("FAIL", "type_text_axvalue", ev, "可读输入框的 AXValue 不包含期望文本")
            return RuleResult("UNKNOWN", "type_text_axvalue", ev, "读不到输入框 AXValue，需 noul / OCR 判定")

        # 4.5) drawing: pixel change inside the drawing canvas region (small strokes may be < whole-screen threshold)
        if action.type == "draw":
            ev: list[dict] = []
            canvas_bbox = None
            for s in (action.steps or []):
                if isinstance(s, dict) and s.get("method") == "draw_canvas" and isinstance(s.get("canvas_norm"), (list, tuple)):
                    try:
                        canvas_bbox = tuple(float(v) for v in s["canvas_norm"][:4])
                    except (TypeError, ValueError):
                        canvas_bbox = None
                    break
            if before is not None and before.screenshot is not None and after.screenshot is not None:
                ratio = region_diff_ratio(
                    before.screenshot, after.screenshot, bbox_norm=canvas_bbox, margin_norm=0.0,
                    analysis_width=self.analysis_width,
                )
                status = "PASS" if ratio > self.draw_pixel_diff_threshold else "UNKNOWN"
                ev.append({"type": "draw_pixel_diff", "ratio": round(ratio, 5),
                           "threshold": self.draw_pixel_diff_threshold, "canvas_norm": canvas_bbox, "status": status})
                if status == "PASS":
                    return RuleResult("PASS", "draw_pixel_change", ev)
                return RuleResult("UNKNOWN", "draw_pixel_change", ev, "画布区域未观察到明显新增笔迹（需 noul 判定）")
            return RuleResult("UNKNOWN", "draw_pixel_change", [{"type": "draw_pixel_diff", "status": "UNKNOWN", "detail": "缺少截图"}],
                              "缺少绘图前后截图")

        # 5) generic change evidence for click / press_key / scroll
        change, evidence = self._change_evidence(before, after, candidate)
        ev.extend(evidence)
        if change == "PASS":
            return RuleResult("PASS", "state_changed", ev)
        return RuleResult("UNKNOWN", "state_changed", ev, "未观察到明确的状态变化（需 noul 判定）")

    def _change_evidence(self, before: Optional[Observation], after: Observation, candidate: Optional[Candidate]) -> tuple[str, list[dict]]:
        ev: list[dict] = []
        if before is None:
            return "UNKNOWN", ev
        if before.app_bundle != after.app_bundle or before.app_pid != after.app_pid:
            ev.append({"type": "app_changed", "before": before.app_bundle, "after": after.app_bundle, "status": "PASS"})
            return "PASS", ev
        if before.window and after.window:
            if before.window.window_id != after.window.window_id:
                ev.append({"type": "window_changed", "before": before.window.window_id, "after": after.window.window_id, "status": "PASS"})
                return "PASS", ev
            if (before.window.title or "") != (after.window.title or ""):
                ev.append({"type": "window_title_changed", "before": before.window.title, "after": after.window.title, "status": "PASS"})
                return "PASS", ev
        if before.screenshot is not None and after.screenshot is not None:
            bbox = candidate.bbox_norm if candidate is not None else None
            ratio = region_diff_ratio(
                before.screenshot, after.screenshot, bbox_norm=bbox, margin_norm=self.margin_norm,
                analysis_width=self.analysis_width,
            )
            status = "PASS" if ratio > self.pixel_diff_threshold else "UNKNOWN"
            ev.append({"type": "pixel_diff", "ratio": round(ratio, 4), "threshold": self.pixel_diff_threshold, "status": status})
            if status == "PASS":
                return "PASS", ev
        else:
            ev.append({"type": "pixel_diff", "status": "UNKNOWN", "detail": "缺少截图"})
        return "UNKNOWN", ev
