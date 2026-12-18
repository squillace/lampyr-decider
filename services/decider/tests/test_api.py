"""Unit tests for the System One request layer, using a fake scorer (no ONNX needed)."""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from decider.api import (  # noqa: E402
    RequestError,
    ScoreResult,
    answer,
    choice_confidence,
    score_confidence,
)
from decider.render import render  # noqa: E402


class FakeScorer:
    """Entailment logit = sum of weights for keywords found in the hypothesis."""

    name = "fake"

    def __init__(self, weights=None):
        self.weights = weights or {}
        self.calls = []

    def score(self, premise, hypotheses):
        self.calls.append((premise, list(hypotheses)))
        logits = [sum(w for k, w in self.weights.items() if k in h.lower()) for h in hypotheses]
        probs = [1 / (1 + math.exp(-x)) for x in logits]
        return ScoreResult(logits, probs, input_tokens=10 * len(hypotheses))

    def count_tokens(self, text):
        return len(text.split())


def ticket(questions, state="I was charged twice for order 1182. Please refund one of the charges."):
    return {"state": state, "questions": questions}


def test_choice_picks_highest_and_sums_to_one():
    scorer = FakeScorer({"billing": 4.0, "shipping": 1.0})
    body = answer(scorer, ticket({"team": {"type": "choice", "instructions": "Which team should handle this?",
                                           "criteria": {"billing": "Charges and refunds", "shipping": "Deliveries", "returns": None}}}))
    team = body["answers"]["team"]
    assert team["type"] == "choice"
    assert team["choice"] == "billing"
    assert abs(sum(team["probabilities"].values()) - 1) < 1e-5
    assert list(team["probabilities"]) == ["billing", "shipping", "returns"]
    assert 0 < team["confidence"] <= 1
    assert body["model"] == "fake"
    assert body["usage"]["input_tokens"] == 30
    hyps = scorer.calls[0][1]
    assert hyps[0] == "Which team should handle this? billing: Charges and refunds."
    assert hyps[2] == "Which team should handle this? returns."


def test_noul_question_uses_yes_no_pair():
    scorer = FakeScorer({"is yes": 2.0})
    body = answer(scorer, ticket({"urgent": {"type": "noul", "instructions": "Does this need a reply today?"}}))
    assert body["answers"]["urgent"]["type"] == "noul"
    assert body["answers"]["urgent"]["noul"] > 0.5
    assert len(scorer.calls[0][1]) == 2


def test_noul_statement_uses_entailment_probability():
    scorer = FakeScorer({"billing": 3.0})
    body = answer(scorer, ticket({"b": {"type": "noul", "instructions": "This is about billing."}}))
    assert body["answers"]["b"]["noul"] == pytest.approx(1 / (1 + math.exp(-3.0)), abs=1e-6)


def test_noul_false_only_criteria_inverts():
    scorer = FakeScorer({"spam": 3.0})
    body = answer(scorer, ticket({"ok": {"type": "noul", "criteria": {"false": "This message is spam."}}}))
    assert body["answers"]["ok"]["noul"] < 0.5


def test_score_expected_level_legend_and_confidence():
    scorer = FakeScorer({"very angry": 5.0})
    body = answer(scorer, ticket({"anger": {"type": "score", "instructions": "How upset is the customer?",
                                            "criteria": ["calm", "annoyed", "very angry"]}}))
    a = body["answers"]["anger"]
    assert a["legend"] == {"0": "calm", "1": "annoyed", "2": "very angry"}
    assert 1.5 < a["score"] <= 2
    assert a["confidence"] > 0.5


def test_confidence_formulas():
    assert choice_confidence([1.0]) == 1.0
    assert choice_confidence([0.5, 0.5]) == 0.0
    assert choice_confidence([1.0, 0.0, 0.0]) == pytest.approx(1.0)
    assert score_confidence([1 / 3, 1 / 3, 1 / 3]) == pytest.approx(0.0, abs=1e-9)
    assert score_confidence([0.0, 1.0, 0.0]) == pytest.approx(1.0)


def test_hypothesis_template_extension():
    scorer = FakeScorer()
    answer(scorer, ticket({"t": {"type": "choice", "criteria": {"a": "first"},
                                 "hypothesis_template": "The ticket concerns {description}."}}))
    assert scorer.calls[0][1] == ["The ticket concerns first."]


def test_object_state_is_rendered_as_labelled_text():
    scorer = FakeScorer()
    answer(scorer, ticket({"t": {"type": "noul", "instructions": "Is this a pro customer?"}},
                          state={"ticket": "charged twice", "customer": {"tier": "pro", "tags": ["vip", "eu"]}}))
    assert scorer.calls[0][0] == "ticket: charged twice\ncustomer:\n  tier: pro\n  tags:\n    - vip\n    - eu"


def test_render_depth_limit():
    value = "x"
    for _ in range(40):
        value = [value]
    with pytest.raises(ValueError):
        render(value)


@pytest.mark.parametrize("body", [
    [],
    {"questions": {"q": {"type": "noul", "instructions": "x"}}},
    {"state": "s", "questions": {}},
    {"state": "s", "questions": {"q": {"type": "vote"}}},
    {"state": "s", "questions": {"q": {"type": "choice", "criteria": {}}}},
    {"state": "s", "questions": {"q": {"type": "score", "criteria": "high"}}},
    {"state": "s", "questions": {"q": {"type": "choice", "criteria": {str(i): None for i in range(256)}}}},
    {"state": "s", "questions": {"q": {"type": "noul"}}},
])
def test_invalid_requests_are_refused(body):
    with pytest.raises(RequestError):
        answer(FakeScorer(), body)
