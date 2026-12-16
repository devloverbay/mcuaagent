"""Merged post-action Decide request (P0-2): verify_prev (noul) + next_choice (choice) + done (noul) in ONE call.

After an action and its settled observation, instead of (a) a separate noul Decide call for verification and
(b) another Decide choice call for the next subgoal, one request is sent with several questions that share the
same image / forward pass. The parsed `MergedReply` maps answers back by question key:
- `verify_prev` -> verification noul score for the previous action;
- `next_choice` -> a full `Decision` for the next subgoal (with `done` from the `done` question attached);
- `done`        -> completion noul score.
If verification fails the `next_choice` is discarded by the orchestrator; `done` is only used by the next step's
normal router evaluation (done > θ_done -> SUCCESS).
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Optional

from ..candidates.builder import build_criteria
from ..models import Candidate, Decision
from .client_2b import DEFAULT_DECIDE_MODEL, _order_criteria, parse_decision, parse_noul_score


@dataclass
class MergedReply:
    verify_score: Optional[float] = None
    verify_err: str = ""
    verify_present: bool = False
    next_decision: Optional[Decision] = None
    next_present: bool = False
    done: float = 0.0
    latency_ms: int = 0
    error: str = ""          # transport / HTTP error for the whole request
    cache_hit: bool = False


def _crit_value(c: Candidate) -> str:
    if c.source == "key":  # keyboard shortcut: no badge; describe keys + purpose
        return f"{c.text}：{c.role_description}" if c.role_description else c.text
    return f"{c.text}（截图徽章编号 {c.rank}）"


def build_merged_payload(
    image_data_url: str,
    candidates: list[Candidate],
    next_instruction: str,
    state: dict,
    done_instruction: str,
    verify_question: Optional[str] = None,
    *,
    model: str = DEFAULT_DECIDE_MODEL,
    rng: Optional[random.Random] = None,
    api: str = "decide",
) -> dict:
    """Build one merged post-action request payload (verify_prev + next_choice + done).

    api="decide" -> OmAI Decide API (state=[text, image_url]).
    api="legacy" -> POST /v1/systemone (images + coords + state object + criteria entries with `region`),
                    used by locally deployed VLX-Decide-2B services.
    """
    state = state or {}
    if str(api).lower() == "legacy":
        has_next = bool(next_instruction and candidates)
        questions: dict = {}
        if verify_question:
            questions["verify_prev"] = {"type": "noul", "instructions": verify_question}
        if has_next:
            criteria = build_criteria(candidates, rng=rng if rng is not None else random, shuffle=True)
            questions["next_choice"] = {
                "type": "choice",
                "render": "marks",
                "instructions": f"结合截图与下一步子目标「{next_instruction}」，下一步应当操作哪个候选控件，或使用哪个键盘快捷指令？如果候选里没有能推进子目标的选项，选择 none。",
                "criteria": criteria,
            }
            questions["done"] = {
                "type": "noul",
                "instructions": done_instruction or "当前界面是否已经满足任务的全部完成条件？",
            }
        return {
            "images": [image_data_url],
            "coords": "norm1000",
            "state": state,
            "questions": questions,
        }
    app = str(state.get("app") or "未知")
    window = str(state.get("window") or "")
    step = state.get("step", "?")
    lines = [
        f"应用：{app}；窗口：{window}；第 {step} 步（图片是执行上一步操作后的当前屏幕截图）。",
        "截图上叠加了候选控件的彩色圆形编号徽章，徽章上的数字就是候选编号（与 next_choice 候选项键的数字后缀一致，例如 ax_3 对应徽章 3；ax_/dom_/ocr_ 前缀只表示候选来源）。",
        "以 key_ 开头的候选项是键盘快捷指令（如按 ⌘S 保存、⌘F 查找、⌘W 关闭窗口、↩ 回车确认）：它们没有画面位置、不在截图上画徽章，直接按候选项的文字描述选择即可。",
        "本次请求可能同时包含：verify_prev（noul）上一步操作是否成功推进了上一步子目标；next_choice（choice）下一步应操作哪个候选控件 / 快捷键；done（noul）当前界面是否已经满足全部完成条件。各问题相互独立，请分别作答。",
    ]
    has_next = bool(next_instruction and candidates)
    if has_next:
        lines.append(f"下一步子目标（next_choice 用）：{next_instruction}")
    questions: dict = {}
    if verify_question:
        questions["verify_prev"] = {
            "type": "noul",
            "instructions": verify_question,
            "criteria": {
                "true": "截图表明上一步操作成功，界面出现了预期的状态变化。",
                "false": "截图表明上一步操作未成功，或界面没有出现预期的状态变化。",
            },
        }
    if has_next:
        criteria = _order_criteria(candidates, rng if rng is not None else random, _crit_value)
        questions["next_choice"] = {
            "type": "choice",
            "instructions": f"结合截图与下一步子目标「{next_instruction}」，下一步应当操作哪个候选控件，或使用哪个键盘快捷指令？如果候选里没有能推进子目标的选项，选择 none。",
            "criteria": criteria,
        }
        questions["done"] = {
            "type": "noul",
            "instructions": done_instruction or "当前界面是否已经满足任务的全部完成条件？",
            "criteria": {
                "true": "截图中的当前界面已经满足全部完成条件。",
                "false": "截图中的当前界面尚未满足完成条件，或不能确定。",
            },
        }
    return {
        "model": model or DEFAULT_DECIDE_MODEL,
        "state": ["\n".join(lines), {"type": "image_url", "image_url": {"url": image_data_url}}],
        "questions": questions,
    }


def parse_merged_reply(
    data: Any,
    next_ids: list[str],
    *,
    expect_verify: bool = False,
    expect_next: bool = False,
    latency_ms: int = 0,
    temperature: float = 1.0,
    cache_hit: bool = False,
) -> MergedReply:
    """Map `answers.verify_prev` / `answers.next_choice` / `answers.done` back into a MergedReply."""
    rep = MergedReply(latency_ms=latency_ms, cache_hit=cache_hit)
    answers = data.get("answers") if isinstance(data, dict) and isinstance(data.get("answers"), dict) else None
    if answers is None:
        # flat / legacy-shaped response: only next_choice can be parsed unambiguously
        if expect_next and next_ids:
            rep.next_decision = parse_decision(data, list(next_ids), latency_ms=latency_ms, temperature=temperature)
        if expect_verify:
            rep.verify_err = "响应缺少 answers.verify_prev"
        return rep

    if expect_verify:
        if "verify_prev" in answers:
            rep.verify_present = True
            rep.verify_score = parse_noul_score(answers.get("verify_prev"))
            if rep.verify_score is None:
                rep.verify_err = "响应中无法解析 verify_prev noul"
        else:
            rep.verify_err = "响应中缺少 answers.verify_prev"

    if "done" in answers:
        ds = parse_noul_score(answers.get("done"))
        if ds is not None:
            rep.done = max(0.0, min(1.0, float(ds)))

    if expect_next and next_ids:
        if "next_choice" in answers and isinstance(answers.get("next_choice"), (dict, str)):
            rep.next_present = True
            nd = parse_decision(answers["next_choice"], list(next_ids), latency_ms=latency_ms, temperature=temperature)
            nd.done = rep.done
            nd.cache_hit = bool(cache_hit)
            rep.next_decision = nd
        else:
            nd = Decision(choice="none", confidence=0.0, latency_ms=latency_ms, error="响应中缺少 answers.next_choice")
            nd.done = rep.done
            rep.next_decision = nd
    return rep
