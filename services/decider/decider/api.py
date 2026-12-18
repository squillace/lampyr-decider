"""System One request handling, independent of the inference backend (so it is unit-testable without ONNX).

Request and response shapes follow TypeSafe's System One API as implemented by Kev
(github.com/jaredpalmer/kev, kev/api.py): typed questions `noul`, `choice` and `score`,
answers keyed by question id, and the confidence formulas of TypeSafe's reference adapter.

The backend is an NLI cross-encoder, not a pointer-head decision model: every option becomes a
hypothesis that is scored against the state (the premise). See docs/design.md.
"""

import json
import math
import time
from typing import Any, Protocol

from .render import RenderError, render

MAX_OPTIONS = 255
QUESTION_TYPES = ("noul", "choice", "score")


class RequestError(ValueError):
    """A request the server must refuse with 422."""


class Scorer(Protocol):
    name: str

    def score(self, premise: str, hypotheses: list[str]) -> "ScoreResult": ...

    def count_tokens(self, text: str) -> int: ...


class ScoreResult:
    """Per-hypothesis entailment logits and entailment probabilities, plus token accounting."""

    def __init__(self, entail_logits: list[float], entail_probs: list[float], input_tokens: int, truncated: bool = False):
        self.entail_logits = entail_logits
        self.entail_probs = entail_probs
        self.input_tokens = input_tokens
        self.truncated = truncated


def softmax(values: list[float], temperature: float = 1.0) -> list[float]:
    top = max(values)
    exps = [math.exp((v - top) / temperature) for v in values]
    total = sum(exps)
    return [e / total for e in exps]


def round_prob(p: float) -> float:
    return round(float(p), 6)


def choice_confidence(p: list[float]) -> float:
    """(p_max - 1/K) / (1 - 1/K); a single option has confidence 1."""
    k = len(p)
    if k <= 1:
        return 1.0
    return max(0.0, (max(p) - 1 / k) / (1 - 1 / k))


def score_confidence(p: list[float]) -> float:
    """max(0, 1 - E|level - mode| / D), D = mean distance of a uniform distribution from its middle."""
    k = len(p)
    if k <= 1:
        return 1.0
    middle = (k - 1) / 2
    d = sum(abs(i - middle) for i in range(k)) / k
    mode = max(range(k), key=lambda i: p[i])
    spread = sum(pi * abs(i - mode) for i, pi in enumerate(p))
    return max(0.0, 1 - spread / d)


def _label(name: str, description: str) -> str:
    return f"{name}: {description}" if description else name


def _hypothesis(template: str | None, instructions: str, option: str, description: str) -> str:
    if template:
        return template.format(instructions=instructions, option=option, description=description, label=_label(option, description))
    label = _label(option, description)
    if instructions:
        return f"{instructions} {label}."
    return f"This is about {label}."


def _text(value: Any, what: str) -> str:
    try:
        return render(value).strip()
    except RenderError as error:
        raise RequestError(f"{what}: {error}") from error


def _answer_noul(model: Scorer, state: str, instructions: str, criteria: Any, temperature: float):
    if criteria is not None and not isinstance(criteria, dict):
        raise RequestError("noul criteria must be an object with optional 'true' and 'false' descriptions")
    criteria = criteria or {}
    yes = _text(criteria.get("true"), "criteria.true")
    no = _text(criteria.get("false"), "criteria.false")
    if yes and no:
        result = model.score(state, [no, yes])
        p_yes = softmax(result.entail_logits, temperature)[1]
    elif yes or no:
        result = model.score(state, [yes or no])
        p = result.entail_probs[0]
        p_yes = p if yes else 1 - p
    elif instructions.endswith("?"):
        result = model.score(state, [f'The answer to "{instructions}" is no.', f'The answer to "{instructions}" is yes.'])
        p_yes = softmax(result.entail_logits, temperature)[1]
    elif instructions:
        result = model.score(state, [instructions])
        p_yes = result.entail_probs[0]
    else:
        raise RequestError("a noul question needs instructions or criteria")
    return {"type": "noul", "noul": round_prob(p_yes)}, result


def _answer_choice(model: Scorer, state: str, instructions: str, criteria: Any, temperature: float, template: str | None):
    if not isinstance(criteria, dict) or not criteria:
        raise RequestError("choice criteria must be a non-empty object of option: description|null")
    if len(criteria) > MAX_OPTIONS:
        raise RequestError(f"choice questions take at most {MAX_OPTIONS} options")
    keys = list(criteria)
    hyps = [_hypothesis(template, instructions, key, _text(criteria[key], f"criteria.{key}")) for key in keys]
    result = model.score(state, hyps)
    p = softmax(result.entail_logits, temperature)
    best = max(range(len(p)), key=lambda i: p[i])
    return {
        "type": "choice",
        "choice": keys[best],
        "confidence": round_prob(choice_confidence(p)),
        "probabilities": {k: round_prob(v) for k, v in zip(keys, p)},
    }, result


def _answer_score(model: Scorer, state: str, instructions: str, criteria: Any, temperature: float, template: str | None):
    if not isinstance(criteria, list) or not criteria:
        raise RequestError("score criteria must be a non-empty list of level descriptions, lowest first")
    if len(criteria) > MAX_OPTIONS:
        raise RequestError(f"score questions take at most {MAX_OPTIONS} levels")
    levels = [_text(level, f"criteria[{i}]") for i, level in enumerate(criteria)]
    keys = [str(i) for i in range(len(levels))]
    hyps = [_hypothesis(template, instructions, level, "") for level in levels]
    result = model.score(state, hyps)
    p = softmax(result.entail_logits, temperature)
    return {
        "type": "score",
        "score": round_prob(sum(i * pi for i, pi in enumerate(p))),
        "legend": dict(zip(keys, levels)),
        "probabilities": {k: round_prob(v) for k, v in zip(keys, p)},
        "confidence": round_prob(score_confidence(p)),
    }, result


def answer(model: Scorer, body: Any, temperature: float = 1.0) -> dict[str, Any]:
    """Answer a System One request body. Raises RequestError for anything that must be a 422."""
    started = time.perf_counter()
    if not isinstance(body, dict):
        raise RequestError("request body must be a JSON object")
    if "state" not in body:
        raise RequestError("'state' is required")
    state = _text(body["state"], "state")
    questions = body.get("questions")
    if not isinstance(questions, dict) or not questions:
        raise RequestError("'questions' must be a non-empty object keyed by question id")

    answers: dict[str, Any] = {}
    input_tokens = 0
    truncated = False
    for qid, question in questions.items():
        if not isinstance(question, dict):
            raise RequestError(f"question {qid!r} must be an object")
        qtype = question.get("type")
        if qtype not in QUESTION_TYPES:
            raise RequestError(f"question {qid!r}: type must be one of {', '.join(QUESTION_TYPES)}")
        instructions = _text(question.get("instructions"), f"question {qid!r} instructions")
        criteria = question.get("criteria")
        template = question.get("hypothesis_template")  # extension; not part of the System One API
        if template is not None and not isinstance(template, str):
            raise RequestError(f"question {qid!r}: hypothesis_template must be a string")
        if qtype == "noul":
            result_answer, result = _answer_noul(model, state, instructions, criteria, temperature)
        elif qtype == "choice":
            result_answer, result = _answer_choice(model, state, instructions, criteria, temperature, template)
        else:
            result_answer, result = _answer_score(model, state, instructions, criteria, temperature, template)
        answers[qid] = result_answer
        input_tokens += result.input_tokens
        truncated = truncated or result.truncated

    body_out: dict[str, Any] = {
        "model": body.get("model") or model.name,
        "answers": answers,
        "usage": {"input_tokens": input_tokens, "output_tokens": model.count_tokens(json.dumps(answers))},
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
    }
    if truncated:
        body_out["truncated"] = True
    return body_out
