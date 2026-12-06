"""Entry point for `make run`: end-to-end demo on generated sample data."""
from __future__ import annotations

import argparse
import json
import os
import time

from src.data.generator import generate_bonds, load_bonds
from src.pipeline import run_pipeline


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=None, help="optional CSV with the same schema")
    p.add_argument("--n", type=int, default=5000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="outputs")
    a = p.parse_args()

    t0 = time.time()
    df = load_bonds(a.csv) if a.csv else generate_bonds(a.n, a.seed)
    results = [run_pipeline(df, alpha=al, seed=a.seed) for al in (0.2, 0.1, 0.05)]

    print(f"{'nominal':>8} {'coverage':>9} {'width':>7} {'MAE':>6}")
    for r in results:
        print(f"{r['nominal']:>8.2f} {r['coverage']:>9.3f} {r['mean_width']:>7.3f} {r['mae']:>6.3f}")
    if "by_bucket" in results[1]:
        print("\n90% intervals by liquidity bucket:")
        for k, v in results[1]["by_bucket"].items():
            print(f"  {k:<9} coverage={v['coverage']:.3f} width={v['mean_width']:.3f} n={int(v['n'])}")

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s -> {a.out}/metrics.json")


if __name__ == "__main__":
    main()