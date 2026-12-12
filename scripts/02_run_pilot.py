"""Step 2: run the vision agent and baseline B1 on the pilot cases and cache everything.

Safe to stop and restart: finished cases are skipped.

    python scripts/02_run_pilot.py              # uses config.yaml (dev, 50 cases)
    python scripts/02_run_pilot.py --limit 10   # quick smoke test
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tqdm import tqdm  # noqa: E402

from src.agents.vision import run_vision  # noqa: E402
from src.baselines.b1_self_judge import run_b1  # noqa: E402
from src.cache import SignalCache  # noqa: E402
from src.contracts import Decision  # noqa: E402
from src.data.mirage import load_cases  # noqa: E402
from src.settings import load_config, make_client  # noqa: E402


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=cfg["data"]["limit"])
    ap.add_argument("--split", default=cfg["data"]["split"])
    ap.add_argument("--skip-b1", action="store_true")
    ap.add_argument("--mock", action="store_true",
                    help="dry run with random fake model replies (tests the plumbing, no GPU)")
    args = ap.parse_args()

    if args.mock:
        from src.llm import RandomMockClient
        client = RandomMockClient()
        cfg["paths"]["signals"] = "signals_mock"
    else:
        client = make_client(cfg)
    cache = SignalCache(cfg["paths"]["signals"])
    cases = load_cases(cfg["data"]["config"], args.split, args.limit)
    # save the case list too, so analysis never has to reload the dataset
    for c in cases:
        p = Path(cfg["paths"]["signals"]) / args.split / "cases" / f"{c.case_id}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(c.model_dump_json(indent=2), encoding="utf-8")

    failed = 0
    for c in tqdm(cases, desc="pilot"):
        if not cache.has(args.split, "vision", c.case_id):
            rep = run_vision(c, client, cfg["models"]["vision"],
                             cfg["vision"]["n_samples"], cfg["vision"]["temperature"])
            cache.save(args.split, rep)
            failed += rep.status == "failed"
        if not args.skip_b1 and not cache.has(args.split, "b1", c.case_id):
            d = run_b1(c, client, cfg["models"]["b1"])
            # store decisions in the same cache, under agent name "b1"
            cache.save(args.split, _as_msg(d))
    print(f"Done. Vision failures this run: {failed}. Now run: python scripts/03_analyse_pilot.py")


def _as_msg(d: Decision):
    from pydantic import BaseModel

    class B1Msg(BaseModel):
        agent: str = "b1"
        case_id: str
        decision: Decision
    return B1Msg(case_id=d.case_id, decision=d)


if __name__ == "__main__":
    main()
