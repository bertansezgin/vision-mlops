"""CI evaluation gate: fail when a model scores below the recorded baseline on the gate set."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from vision_mlops.config import load_config, resolve
from vision_mlops.evaluate import evaluate


def check(score: float, baseline: float, tolerance: float) -> bool:
    return score >= baseline - tolerance


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", type=Path)
    ap.add_argument("--data", type=Path, default=resolve("data/gate"))
    ap.add_argument("--baseline", type=Path, default=resolve("metrics/gate_baseline.json"))
    ap.add_argument("--config")
    args = ap.parse_args()
    base = json.loads(args.baseline.read_text())
    result = evaluate(args.model, args.data, load_config(args.config))
    ok = check(result["map50"], base["map50"], base["tolerance"])
    print(
        f"gate mAP50 {result['map50']:.4f} | baseline {base['map50']:.4f} "
        f"- tolerance {base['tolerance']} | {'PASS' if ok else 'FAIL'}"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
