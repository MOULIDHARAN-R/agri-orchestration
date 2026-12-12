"""Cache-then-ablate: each agent runs once per case and its output is saved.

Layout: signals/<split>/<agent>/<case_id>.json
Re-running a script skips cases already done, so a crash or a closed laptop
loses at most one case. Every decision rule and ablation later reads only
these files, never the models.
"""
from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel


class SignalCache:
    def __init__(self, root: str | Path = "signals"):
        self.root = Path(root)

    def path(self, split: str, agent: str, case_id: str) -> Path:
        return self.root / split / agent / f"{case_id}.json"

    def has(self, split: str, agent: str, case_id: str) -> bool:
        return self.path(split, agent, case_id).exists()

    def save(self, split: str, msg: BaseModel) -> None:
        p = self.path(split, msg.agent, msg.case_id)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(msg.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(p)  # atomic: a half-written file never looks finished

    def load(self, split: str, agent: str, case_id: str, model_cls: type[BaseModel]):
        p = self.path(split, agent, case_id)
        if not p.exists():
            return None
        return model_cls.model_validate(json.loads(p.read_text(encoding="utf-8")))

    def load_all(self, split: str, agent: str, model_cls: type[BaseModel]) -> dict:
        folder = self.root / split / agent
        out = {}
        if folder.exists():
            for p in sorted(folder.glob("*.json")):
                obj = model_cls.model_validate(json.loads(p.read_text(encoding="utf-8")))
                out[obj.case_id] = obj
        return out
