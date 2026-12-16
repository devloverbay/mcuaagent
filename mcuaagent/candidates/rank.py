"""Candidate relevance scoring (lexical + source prior + position prior)."""
from __future__ import annotations

import re
from difflib import SequenceMatcher

_ASCII_WORD = re.compile(r"[a-z0-9_]+")
_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")
_PUNCT = re.compile(r"[\s\u3000，。、；：！？,.;:!?\"'“”‘’（）()\[\]{}<>《》【】|/\\_\-—…·~`@#$%^&*+=]+")


def normalize_text(text: str) -> str:
    return _PUNCT.sub("", (text or "").lower())


def tokenize(text: str) -> set[str]:
    t = (text or "").lower()
    toks: set[str] = set()
    for m in _ASCII_WORD.finditer(t):
        w = m.group(0)
        if len(w) >= 2 or w.isdigit():
            toks.add(w)
    for m in _CJK_RUN.finditer(t):
        run = m.group(0)
        if len(run) == 1:
            toks.add(run)
        else:
            for i in range(len(run) - 1):
                toks.add(run[i : i + 2])
    return toks


def text_match_score(candidate_text: str, instruction: str) -> float:
    """0..1: how well the candidate label matches the current subgoal instruction."""
    t = normalize_text(candidate_text)
    ins = normalize_text(instruction)
    if not t or not ins:
        return 0.0
    if t == ins:
        return 1.0
    if len(t) >= 2 and t in ins:
        return 0.80 + 0.15 * min(1.0, len(t) / max(1.0, len(ins)))
    if len(ins) >= 2 and ins in t:
        return 0.60
    # Tokenize the original texts (not the compact normalized strings) so ASCII word
    # boundaries like "Send message" survive.
    tt, it = tokenize(candidate_text), tokenize(instruction)
    if tt and it:
        inter = len(tt & it)
        if inter:
            cov = inter / len(tt)
            jac = inter / len(tt | it)
            return 0.25 + 0.45 * cov + 0.20 * jac
    ratio = SequenceMatcher(None, t, ins).ratio()
    return max(0.0, ratio - 0.55) * 0.5


def score_candidate(
    text: str,
    instruction: str,
    source: str,
    bbox_norm: tuple[float, float, float, float],
    *,
    source_prior: dict | None = None,
    role: str = "",
) -> float:
    priors = {"ax": 0.10, "dom": 0.10, "ocr": 0.03}
    if source_prior:
        priors.update({k: float(v) for k, v in source_prior.items()})
    prior = priors.get(source, 0.05)
    base = text_match_score(text, instruction)
    cy = bbox_norm[1] + bbox_norm[3] / 2.0
    pos = 1.0 - max(0.0, min(1000.0, cy)) / 1000.0  # tiny preference for elements nearer the top
    score = 0.80 * base + 0.22 * prior + 0.02 * pos
    if len(text) > 48:
        score -= 0.03
    if text.strip().isdigit():
        score -= 0.03
    return round(max(0.0, score), 4)
