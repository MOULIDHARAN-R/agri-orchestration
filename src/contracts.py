"""Typed messages between the Orchestrator and its agents.

Every agent returns one of these. Agents never talk to each other: the
Orchestrator reads these objects and decides. Free text never crosses an
agent boundary except inside a named field.
"""
from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class Status(str, Enum):
    OK = "ok"
    DEGRADED = "degraded"  # answered, but after a retry or with missing parts
    FAILED = "failed"      # no usable output: treat its signal as missing


# ---------- the case itself ----------

class Case(BaseModel):
    """One MIRAGE consultation, as the agents see it."""
    case_id: str
    split: str
    dialogue: str                      # the conversation so far (user: / expert: lines)
    image_paths: list[str] = []        # local image files
    label: Literal["Clarify", "Respond"] | None = None   # what the expert did
    expert_next: str | None = None     # the expert's actual next message (for later scoring)
    known_goal: str | None = None      # only in MMMT_Decomp
    missing_goal: str | None = None    # only in MMMT_Decomp


# ---------- what every agent sends back ----------

class AgentMessage(BaseModel):
    agent: str
    case_id: str
    status: Status = Status.OK
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    latency_ms: int = 0
    model: str = ""
    prompt_version: str = "v1"
    error: str | None = None


class Hypothesis(BaseModel):
    label: str                          # e.g. "early blight", "nitrogen deficiency"
    prob: float = Field(ge=0.0, le=1.0)


class VisionReport(AgentMessage):
    agent: str = "vision"
    plant: str | None = None
    plant_conf: float = 0.0
    hypotheses: list[Hypothesis] = []   # top-k, probabilities from repeated sampling
    symptoms: list[str] = []
    samples: int = 0                    # how many samples were drawn


class SecondOpinionReport(AgentMessage):
    agent: str = "second_opinion"
    hypotheses: list[Hypothesis] = []
    agreement: float = 0.0              # overlap with the vision agent's top guesses (0..1)


GapStatus = Literal["present", "missing", "unclear"]


class GapReport(AgentMessage):
    agent: str = "gap"
    plant_known: GapStatus = "unclear"
    location: GapStatus = "unclear"
    timeline: GapStatus = "unclear"
    spread: GapStatus = "unclear"
    care_history: GapStatus = "unclear"
    right_part_shown: GapStatus = "unclear"

    def missing_count(self) -> int:
        fields = ["plant_known", "location", "timeline", "spread", "care_history", "right_part_shown"]
        return sum(getattr(self, f) == "missing" for f in fields)


class Neighbour(BaseModel):
    case_id: str
    similarity: float
    label: Literal["Clarify", "Respond"] | None = None


class RetrievalReport(AgentMessage):
    agent: str = "retrieval"
    neighbours: list[Neighbour] = []
    ask_rate: float = 0.0               # share of similar past cases where the expert asked


class CandidateQuestion(BaseModel):
    text: str
    answers: list[str]                                   # e.g. ["old lower leaves", "new top leaves"]
    likelihood: dict[str, dict[str, float]] = {}         # hypothesis -> answer -> P(answer | hypothesis)


class QuestionReport(AgentMessage):
    agent: str = "question"
    candidates: list[CandidateQuestion] = []


# ---------- what the Orchestrator decides ----------

Action = Literal["ASK", "RESPOND", "ESCALATE", "RETAKE"]


class Decision(BaseModel):
    case_id: str
    action: Action
    rule: str                            # which decision rule produced it (B1, B4, DCG, ...)
    question: str | None = None
    score: float = 0.0                   # the number the rule thresholded (e.g. DCV, entropy)
    reason: str = ""
