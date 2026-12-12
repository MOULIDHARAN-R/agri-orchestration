"""Baseline B1: one vision-language model decides by itself whether to ask or answer.

This is the MIRAGE-style baseline the orchestrator must beat.
"""
from __future__ import annotations

from src.contracts import Case, Decision
from src.text import clip_dialogue

PROMPT_VERSION = "b1-v1"

SYSTEM = "You are an agricultural extension expert replying to a farmer or gardener. Reply with JSON only."

USER_TEMPLATE = """Conversation so far:
{dialogue}

Look at the photo(s). Before giving advice, decide your next move:
- "Clarify": you need more information from the user before you can give good advice.
- "Respond": you already have enough information to answer.

Reply with this JSON:
{{"decision": "Clarify" or "Respond", "confidence": <0 to 1>, "reason": "<one sentence>"}}"""


def run_b1(case: Case, client, model: str) -> Decision:
    res = client.chat_json(model, SYSTEM, USER_TEMPLATE.format(dialogue=clip_dialogue(case.dialogue)),
                           case.image_paths, temperature=0.0, seed=0)
    d = res.data or {}
    choice = str(d.get("decision", "")).strip().lower()
    action = "ASK" if choice.startswith("clar") else "RESPOND"
    try:
        conf = float(d.get("confidence", 0.5))
    except (TypeError, ValueError):
        conf = 0.5
    # score = model's belief that it should ask (for ROC curves later)
    score = conf if action == "ASK" else 1 - conf
    return Decision(case_id=case.case_id, action=action, rule="B1", score=score,
                    reason=str(d.get("reason", res.error or ""))[:300])
