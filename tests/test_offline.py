"""Tests that run without a GPU, a model or the dataset:  pytest -q"""
import json

from src.agents.vision import aggregate, run_vision
from src.baselines.b1_self_judge import run_b1
from src.cache import SignalCache
from src.contracts import Case, GapReport, Status, VisionReport
from src.data.mirage import row_to_case
from src.llm import MockClient, extract_json
from src.signals import vision_features

ROW = {
    "id": "mirage_mmmt_direct_dev_0",
    "images": [],
    "messages": [
        {"role": "user", "content": [{"type": "image", "text": None},
                                     {"type": "text", "text": "user: My tomato leaves have brown spots."}]},
        {"role": "assistant", "content": [{"type": "text", "text": "Are the spots on older or newer leaves?"}]},
    ],
    "raw_metadata": json.dumps({"original_id": "#1", "subset": "MMMT_Direct", "answer_type": "oeqa",
                                "decision": "<Clarify>", "dialog_turns": 1,
                                "known_goal": None, "missing_goal": None}),
}


def test_row_to_case():
    c = row_to_case(ROW, "dev", save_images=False)
    assert c.label == "Clarify"
    assert "brown spots" in c.dialogue
    assert c.expert_next.startswith("Are the spots")


def test_extract_json_handles_fences_and_think():
    assert extract_json('<think>hmm</think>```json\n{"a": {"b": 1}}\n```') == {"a": {"b": 1}}
    assert extract_json("no json here") is None


def test_aggregate_probabilities_sum_to_one():
    samples = [
        {"plant": "Tomato", "plant_confidence": 0.9, "problems": [{"label": "Early Blight", "confidence": 0.8},
                                                                 {"label": "septoria leaf spot", "confidence": 0.3}]},
        {"plant": "tomato", "plant_confidence": 0.8, "problems": [{"label": "early blight", "confidence": 0.6}]},
        {"plant": "potato", "plant_confidence": 0.5, "problems": [{"label": "late blight", "confidence": 0.5}]},
    ]
    hyps, plant, pconf, _ = aggregate(samples)
    assert hyps[0].label == "early blight"
    assert abs(sum(h.prob for h in hyps) - 1) < 1e-6
    assert plant == "tomato" and 0 < pconf < 1


def test_vision_agent_with_mock_and_cache(tmp_path):
    reply = {"plant": "tomato", "plant_confidence": 0.9,
             "problems": [{"label": "early blight", "confidence": 0.7}], "symptoms": ["brown rings"]}
    case = Case(case_id="x1", split="dev", dialogue="user: spots")
    rep = run_vision(case, MockClient([reply]), "mock", n_samples=3)
    assert rep.status == Status.OK and rep.samples == 3
    cache = SignalCache(tmp_path)
    cache.save("dev", rep)
    assert cache.has("dev", "vision", "x1")
    back = cache.load("dev", "vision", "x1", VisionReport)
    assert back.hypotheses[0].label == "early blight"
    f = vision_features(back)
    assert f["top1"] == 1.0 and f["entropy"] == 0.0


def test_vision_agent_failure_is_recorded():
    class Broken:
        def chat_json(self, *a, **k):
            from src.llm import LLMResult
            return LLMResult(None, "", 1, True, "ConnectionError")
    rep = run_vision(Case(case_id="x2", split="dev", dialogue=""), Broken(), "mock")
    assert rep.status == Status.FAILED and "ConnectionError" in rep.error
    assert vision_features(rep)["top1"] != vision_features(rep)["top1"]  # NaN


def test_b1_parses_decision():
    d = run_b1(Case(case_id="x3", split="dev", dialogue=""),
               MockClient([{"decision": "Clarify", "confidence": 0.8, "reason": "need crop"}]), "mock")
    assert d.action == "ASK" and abs(d.score - 0.8) < 1e-9


def test_gap_missing_count():
    g = GapReport(case_id="x", location="missing", timeline="missing", spread="present")
    assert g.missing_count() == 2
