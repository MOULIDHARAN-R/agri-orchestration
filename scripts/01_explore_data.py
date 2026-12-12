"""Step 1: download MIRAGE (MMMT), print label balance and a few example cases.

    python scripts/01_explore_data.py               # dev split, all cases
    python scripts/01_explore_data.py --split train
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.mirage import load_cases  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="MMMT_Direct")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--show", type=int, default=3)
    args = ap.parse_args()

    print(f"Loading MIRAGE {args.config} / {args.split} ...")
    cases = load_cases(args.config, args.split, args.limit, save_images=True)

    labels = Counter(c.label for c in cases)
    n_imgs = Counter(len(c.image_paths) for c in cases)
    lengths = sorted(len(c.dialogue) for c in cases)
    print(f"\nCases: {len(cases)}")
    print(f"Labels: {dict(labels)}  (Clarify share = {labels['Clarify'] / max(1, len(cases)):.1%})")
    print(f"Images per case: {dict(sorted(n_imgs.items()))}")
    print(f"Dialogue length (chars): median {lengths[len(lengths) // 2]}, max {lengths[-1]}")

    for c in cases[: args.show]:
        print("\n" + "=" * 70)
        print(f"{c.case_id}  label={c.label}  images={c.image_paths}")
        print("- dialogue -\n" + c.dialogue[:800])
        print("- expert's next message -\n" + (c.expert_next or "")[:400])

    out = Path("data") / f"{args.config}_{args.split}_summary.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"n": len(cases), "labels": labels, "images": n_imgs}, indent=2))
    print(f"\nSummary written to {out}")


if __name__ == "__main__":
    main()
