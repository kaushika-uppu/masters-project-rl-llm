"""Helpers for parsing step judge output."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from src.judge.prompts import JUDGE_SYSTEM_PROMPT, build_judge_user_prompt
from src.training.rl.types import Problem, StepJudgement


_VALID_ESCAPES = frozenset('"\\/bfnrtu')
_HEX = frozenset("0123456789abcdefABCDEF")


def _repair_json_escapes(text: str) -> str:
    """Escape stray backslashes / raw control chars that make model JSON invalid.

    The judge embeds LaTeX (\\in, \\mathbb, \\frac, ...) inside string values. A lone
    backslash is not a valid JSON escape, so strict decoding rejects the whole object and
    the judgement is silently dropped (see `judgement_from_obj`). This walks the text
    tracking string state and escapes only the offending characters, leaving valid escapes
    (\\", \\\\, \\n, \\uXXXX, ...) untouched.
    """
    out: list[str] = []
    in_str = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if not in_str:
            out.append(ch)
            if ch == '"':
                in_str = True
            i += 1
            continue
        if ch == "\\":
            nxt = text[i + 1] if i + 1 < n else ""
            valid_u = nxt == "u" and all(c in _HEX for c in text[i + 2 : i + 6])
            if nxt in _VALID_ESCAPES and (nxt != "u" or valid_u):
                out.append(ch)
                out.append(nxt)
                i += 2
                continue
            out.append("\\\\")  # escape the stray backslash
            i += 1
            continue
        if ch == '"':
            in_str = False
            out.append(ch)
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 0x20:
            out.append("\\u%04x" % ord(ch))
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def _decode_first_object(text: str) -> dict[str, Any] | None:
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(text[i:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _extract_json(raw: str) -> dict[str, Any] | None:
    text = (raw or "").strip()
    if not text:
        return None

    obj = _decode_first_object(text)
    if obj is not None:
        return obj

    # Strict decode failed — almost always an unescaped LaTeX backslash inside a string
    # value (e.g. "\in", "\mathbb"). Repair the outermost {...} span and retry.
    start = text.find("{")
    if start == -1:
        return None
    end = text.rfind("}")
    span = text[start : end + 1] if end > start else text[start:]
    base = _repair_json_escapes(span)
    # Also try closing a truncated object (dropped trailing quote / brace).
    trimmed = base.rstrip().rstrip(",")
    for cand in (base, trimmed + "}", base + '"}'):
        obj = _decode_first_object(cand)
        if obj is not None:
            return obj
    return None


def _normalize_verdict(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().upper()
    return text if text in {"PROVED", "DISPROVED"} else None


def judgement_from_obj(
    obj: dict[str, Any] | None,
    *,
    fallback_history: list[str] | None = None,
    fallback_step: str = "",
) -> StepJudgement:
    if obj is None:
        return StepJudgement(
            valid=False,
            reason="judge parse error",
            state_summary="\n".join(fallback_history or []),
        )

    hist = fallback_history or []
    state = str(obj.get("state_summary") or "\n".join(hist + ([fallback_step] if fallback_step else [])))
    verdict = _normalize_verdict(obj.get("verdict"))
    is_terminal = bool(obj.get("is_terminal", False)) or verdict is not None
    valid = bool(obj.get("valid", False))
    reason = str(obj.get("reason", ""))
    if is_terminal and verdict is None:
        valid = False
        reason = f"{reason}; invalid terminal verdict".strip("; ")
    return StepJudgement(
        valid=valid,
        reason=reason,
        state_summary=state,
        is_terminal=is_terminal,
        verdict=verdict,
    )


def parse_step_judgement(raw: str, *, history: list[str] | None = None, step: str = "") -> StepJudgement:
    return judgement_from_obj(_extract_json(raw), fallback_history=history, fallback_step=step)


@dataclass
class OpenAICompatClient:
    complete_fn: Callable[[list[dict[str, str]]], str] | None = None

    def complete(self, messages: list[dict[str, str]]) -> str:
        if self.complete_fn is None:
            raise RuntimeError("OpenAICompatClient requires a complete_fn for now.")
        return self.complete_fn(messages)


class LLMJudge:
    def __init__(self, client: OpenAICompatClient):
        self.client = client

    def judge_step(self, problem: Problem, history: list[str], step: str) -> StepJudgement:
        messages = [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": build_judge_user_prompt(problem.statement, history, step)},
        ]
        return parse_step_judgement(self.client.complete(messages), history=history, step=step)

    def judge_steps_batch(self, problem: Problem, items: list[tuple[list[str], str]]) -> list[StepJudgement]:
        return [self.judge_step(problem, history, step) for history, step in items]


class DeterministicJudge:
    def judge_step(self, problem: Problem, history: list[str], step: str) -> StepJudgement:
        text = step.strip()
        low = text.lower()
        if any(marker in low for marker in ("invalid", "bad step", "nonsense")):
            return StepJudgement(
                valid=False,
                reason="deterministic invalid marker",
                state_summary="\n".join(history),
            )
        verdict = None
        is_terminal = False
        if "verdict" in low:
            if "disproved" in low:
                verdict = "DISPROVED"
            elif "proved" in low:
                verdict = "PROVED"
            is_terminal = verdict is not None
        return StepJudgement(
            valid=True,
            reason="deterministic accepted",
            state_summary="\n".join(history + [text]),
            is_terminal=is_terminal,
            verdict=verdict,
        )

    def judge_steps_batch(self, problem: Problem, items: list[tuple[list[str], str]]) -> list[StepJudgement]:
        return [self.judge_step(problem, history, step) for history, step in items]
