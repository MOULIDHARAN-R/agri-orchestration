"""A small client for local models served by Ollama.

Every agent calls models through `chat_json`, which asks for JSON, retries
once with a repair instruction, and reports latency. Swap in another backend
(vLLM, llama.cpp) by writing a class with the same `chat_json` method.
"""
from __future__ import annotations

import base64
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import requests


@dataclass
class LLMResult:
    data: dict | None
    raw: str
    latency_ms: int
    retried: bool
    error: str | None = None


def _encode_image(path: str | Path, max_side: int) -> str:
    """Read an image, shrink it so its longest side is max_side, return base64 JPEG."""
    from PIL import Image
    import io

    img = Image.open(path).convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def extract_json(text: str) -> dict | None:
    """Pull the first JSON object out of a model reply (tolerates ```json fences and <think> blocks)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    return None
    return None


class OllamaClient:
    def __init__(self, host: str = "http://localhost:11434", timeout_s: int = 180,
                 max_image_side: int = 768, num_ctx: int = 8192):
        self.host = host.rstrip("/")
        self.timeout_s = timeout_s
        self.max_image_side = max_image_side
        self.num_ctx = num_ctx

    def _call(self, model: str, system: str, user: str, images: list[str],
              temperature: float, seed: int | None) -> str:
        msg = {"role": "user", "content": user}
        if images:
            msg["images"] = [_encode_image(p, self.max_image_side) for p in images]
        options = {"temperature": temperature, "num_ctx": self.num_ctx}
        if seed is not None:
            options["seed"] = seed
        r = requests.post(
            f"{self.host}/api/chat",
            json={"model": model, "stream": False, "format": "json", "think": False,
                  "messages": [{"role": "system", "content": system}, msg],
                  "options": options},
            timeout=self.timeout_s,
        )
        r.raise_for_status()
        return r.json()["message"]["content"]

    def chat_json(self, model: str, system: str, user: str, images: list[str] | None = None,
                  temperature: float = 0.0, seed: int | None = 0) -> LLMResult:
        images = images or []
        t0 = time.perf_counter()
        raw, err = "", None
        for attempt in range(2):  # one retry
            try:
                prompt = user if attempt == 0 else (
                    user + "\n\nYour last reply was not valid JSON. Reply with ONE valid JSON object only.")
                raw = self._call(model, system, prompt, images, temperature, seed)
                data = extract_json(raw)
                if data is not None:
                    return LLMResult(data, raw, int((time.perf_counter() - t0) * 1000), attempt > 0)
                err = "invalid JSON"
            except Exception as e:  # timeout, connection refused, HTTP error
                err = f"{type(e).__name__}: {e}"
        return LLMResult(None, raw, int((time.perf_counter() - t0) * 1000), True, err)


class RandomMockClient:
    """Plausible random replies for a dry run of the whole pipeline (results are meaningless)."""

    LABELS = ["early blight", "septoria leaf spot", "nitrogen deficiency", "overwatering",
              "spider mites", "aphids", "powdery mildew", "no problem"]

    def __init__(self, seed: int = 0):
        import random
        self.rng = random.Random(seed)

    def chat_json(self, model, system, user, images=None, temperature=0.0, seed=0) -> LLMResult:
        r = self.rng
        if '"decision"' in user:
            data = {"decision": r.choice(["Clarify", "Respond"]), "confidence": r.random(), "reason": "mock"}
        else:
            data = {"plant": r.choice(["tomato", "pepper", "rose"]), "plant_confidence": r.random(),
                    "problems": [{"label": l, "confidence": r.random()} for l in r.sample(self.LABELS, 3)],
                    "symptoms": ["mock symptom"]}
        return LLMResult(data, json.dumps(data), 1, False)


class MockClient:
    """Returns canned replies; used by tests so they run without a GPU."""

    def __init__(self, replies: list[dict]):
        self.replies = list(replies)
        self.calls = 0

    def chat_json(self, model, system, user, images=None, temperature=0.0, seed=0) -> LLMResult:
        reply = self.replies[self.calls % len(self.replies)]
        self.calls += 1
        return LLMResult(reply, json.dumps(reply), 5, False)
