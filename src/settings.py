from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path = ROOT / "config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_client(cfg: dict):
    from src.llm import OllamaClient

    o = cfg["ollama"]
    return OllamaClient(o["host"], o["timeout_s"], o["max_image_side"], o["num_ctx"])
