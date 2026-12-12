"""Step 3: the Dec 17 go / no-go check. Reads only the cache, no models.

GO if  (a) the pipeline ran on >= 90% of cases, and
       (b) at least one vision signal separates Clarify from Respond with AUROC >= 0.65
           in the direction predicted in advance (signals.DIRECTION) AND its 95% range is above 0.5.
Also reports baseline B1 (the single model deciding alone), the number to beat.

    python scripts/03_analyse_pilot.py
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, roc_auc_score  # noqa: E402

from src.cache import SignalCache  # noqa: E402
from src.contracts import Case, VisionReport  # noqa: E402
from src.settings import load_config  # noqa: E402
from src.signals import DIRECTION, vision_features  # noqa: E402


def bootstrap_auc(y, s, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(set(y[idx])) == 2:
            vals.append(roc_auc_score(y[idx], s[idx]))
    return np.percentile(vals, [2.5, 97.5]) if vals else (float("nan"), float("nan"))


def main(split=None):
    cfg = load_config()
    if "--mock" in sys.argv:
        cfg["paths"]["signals"] = "signals_mock"
        print("(mock run: numbers are random, only the plumbing is being tested)\n")
    split = split or cfg["data"]["split"]
    root = Path(cfg["paths"]["signals"]) / split
    cases = {c.case_id: c for c in (Case.model_validate_json(p.read_text(encoding="utf-8"))
                                    for p in sorted((root / "cases").glob("*.json")))}
    cache = SignalCache(cfg["paths"]["signals"])
    vision = cache.load_all(split, "vision", VisionReport)

    ids = [i for i in cases if cases[i].label]
    y = [1 if cases[i].label == "Clarify" else 0 for i in ids]
    ran = sum(1 for i in ids if i in vision and vision[i].status != "failed")
    coverage = ran / max(1, len(ids))
    print(f"Cases with labels: {len(ids)}   Clarify share: {np.mean(y):.1%}")
    print(f"Vision agent produced output on {ran}/{len(ids)} ({coverage:.0%})")
    if vision:
        lat = [vision[i].latency_ms for i in ids if i in vision]
        print(f"Vision latency per case: median {np.median(lat) / 1000:.1f}s")

    report = {"n": len(ids), "coverage": coverage, "signals": {}}
    best = 0.0
    print("\nSignal        AUROC   95% CI          (0.5 = useless, >= 0.65 needed)")
    for name, sign in DIRECTION.items():
        pairs = [(yy, vision_features(vision.get(i))[name]) for yy, i in zip(y, ids)]
        pairs = [(yy, sign * v) for yy, v in pairs if not math.isnan(v)]
        if len({p[0] for p in pairs}) < 2:
            continue
        yy, ss = zip(*pairs)
        auc = roc_auc_score(yy, ss)
        lo, hi = bootstrap_auc(yy, ss)
        # counts only in the direction we predicted before looking, and only if the
        # 95% range stays above 0.5 (otherwise it may be luck)
        if lo > 0.5:
            best = max(best, auc)
        report["signals"][name] = {"auroc": auc, "ci": [lo, hi], "n": len(yy)}
        flag = "   <- opposite to predicted: inspect, not counted" if hi < 0.5 else ""
        print(f"{name:<12}  {auc:.3f}   [{lo:.2f}, {hi:.2f}]{flag}")

    # baseline B1
    b1_dir = root / "b1"
    if b1_dir.exists():
        preds = {}
        for p in b1_dir.glob("*.json"):
            d = json.loads(p.read_text(encoding="utf-8"))["decision"]
            preds[d["case_id"]] = 1 if d["action"] == "ASK" else 0
        common = [i for i in ids if i in preds]
        if common:
            yt = [1 if cases[i].label == "Clarify" else 0 for i in common]
            yp = [preds[i] for i in common]
            acc = float(np.mean(np.array(yt) == np.array(yp)))
            bal = balanced_accuracy_score(yt, yp)
            report["b1"] = {"accuracy": acc, "balanced_accuracy": bal, "ask_rate": float(np.mean(yp))}
            print(f"\nB1 (model decides alone): accuracy {acc:.1%}, balanced {bal:.1%}, asks {np.mean(yp):.0%} of the time")

    go = coverage >= 0.9 and best >= 0.65
    report["go"] = go
    print("\n" + ("GO: build the remaining agents." if go else
                  "NOT YET: check failures and prompts, try more cases; if still no signal by Dec 20, "
                  "switch to the analysis-paper plan."))
    out = Path(cfg["paths"]["results"]) / f"pilot_{split}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=float))
    print(f"Saved {out}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args[0] if args else None)
