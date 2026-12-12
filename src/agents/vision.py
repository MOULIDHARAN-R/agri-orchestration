"""Vision agent: looks at the photos and the dialogue, lists possible problems.

Probabilities come from repeated sampling: the model is asked N times at a
non-zero temperature, and each label's probability is the average confidence
it got across samples (0 when a sample did not list it). A label most samples
agree on gets a high probability; a split shows up as a flat distribution.
"""
from __future__ import annotations

import re
from collections import defaultdict

from src.contracts import Case, Hypothesis, Status, VisionReport
from src.text import clip_dialogue

PROMPT_VERSION = "vision-v1"

SYSTEM = (
    "You are a plant health expert looking at photos a gardener or farmer sent. "
    "Reply with JSON only."
)

USER_TEMPLATE = """Conversation so far:
{dialogue}

Look at the photo(s) and the conversation. Reply with this JSON:
{{
  "plant": "<most likely plant or crop, or 'unknown'>",
  "plant_confidence": <0 to 1>,
  "problems": [
    {{"label": "<short name of a possible problem, e.g. 'early blight', 'nitrogen deficiency', 'overwatering', 'no problem'>", "confidence": <0 to 1>}}
  ],
  "symptoms": ["<visible symptom>", "..."]
}}
List up to 5 possible problems, most likely first. Use short, standard names."""


def normalise(label: str) -> str:
    label = label.lower().strip()
    label = re.sub(r"[^a-z0-9 ]+", " ", label)
    return re.sub(r"\s+", " ", label).strip()


def aggregate(samples: list[dict], top_k: int = 5) -> tuple[list[Hypothesis], str | None, float, list[str]]:
    """Combine N sampled replies into one distribution over labels."""
    n = len(samples)
    score: dict[str, float] = defaultdict(float)
    plants: dict[str, int] = defaultdict(int)
    plant_conf, symptoms = [], []
    for s in samples:
        seen = set()
        for p in (s.get("problems") or [])[:top_k]:
            lab = normalise(str(p.get("label", "")))
            if not lab or lab in seen:
                continue
            seen.add(lab)
            try:
                c = float(p.get("confidence", 0))
            except (TypeError, ValueError):
                c = 0.0
            score[lab] += max(0.0, min(1.0, c)) / n
        if s.get("plant"):
            plants[normalise(str(s["plant"]))] += 1
        try:
            plant_conf.append(float(s.get("plant_confidence", 0)))
        except (TypeError, ValueError):
            pass
        symptoms += [str(x) for x in (s.get("symptoms") or [])]

    total = sum(score.values()) or 1.0
    hyps = sorted((Hypothesis(label=k, prob=v / total) for k, v in score.items()),
                  key=lambda h: h.prob, reverse=True)[:top_k]
    plant = max(plants, key=plants.get) if plants else None
    agreement = plants[plant] / n if plant else 0.0
    pconf = agreement * (sum(plant_conf) / len(plant_conf) if plant_conf else 0.0)
    return hyps, plant, pconf, list(dict.fromkeys(symptoms))[:8]


def run_vision(case: Case, client, model: str, n_samples: int = 3,
               temperature: float = 0.7) -> VisionReport:
    user = USER_TEMPLATE.format(dialogue=clip_dialogue(case.dialogue))
    samples, latency, errors, retried = [], 0, [], False
    for i in range(n_samples):
        res = client.chat_json(model, SYSTEM, user, case.image_paths,
                               temperature=temperature, seed=1000 + i)
        latency += res.latency_ms
        retried |= res.retried
        if res.data is not None:
            samples.append(res.data)
        else:
            errors.append(res.error or "no output")

    if not samples:
        return VisionReport(case_id=case.case_id, status=Status.FAILED, latency_ms=latency,
                            model=model, prompt_version=PROMPT_VERSION, error="; ".join(errors))

    hyps, plant, pconf, symptoms = aggregate(samples)
    status = Status.OK if len(samples) == n_samples and not retried else Status.DEGRADED
    return VisionReport(
        case_id=case.case_id, status=status, latency_ms=latency, model=model,
        prompt_version=PROMPT_VERSION, confidence=hyps[0].prob if hyps else 0.0,
        plant=plant, plant_conf=pconf, hypotheses=hyps, symptoms=symptoms,
        samples=len(samples), error="; ".join(errors) or None,
    )
