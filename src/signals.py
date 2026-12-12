"""Turn cached agent outputs into numbers a decision rule can use."""
from __future__ import annotations

import math

from src.contracts import Status, VisionReport


def vision_features(v: VisionReport | None) -> dict[str, float]:
    if v is None or v.status == Status.FAILED or not v.hypotheses:
        return {"top1": float("nan"), "margin": float("nan"),
                "entropy": float("nan"), "plant_conf": float("nan")}
    probs = [h.prob for h in v.hypotheses]
    top1 = probs[0]
    top2 = probs[1] if len(probs) > 1 else 0.0
    ent = -sum(p * math.log(p) for p in probs if p > 0)
    ent_norm = ent / math.log(len(probs)) if len(probs) > 1 else 0.0
    return {"top1": top1, "margin": top1 - top2, "entropy": ent_norm, "plant_conf": v.plant_conf}


# Which way each signal should point if it predicts "Clarify".
# +1: higher value -> more likely the expert asked. -1: the opposite.
DIRECTION = {"top1": -1, "margin": -1, "entropy": +1, "plant_conf": -1}
