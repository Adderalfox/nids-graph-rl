"""Single-feature AUC per dataset: which cues flip sign between datasets (diagnostic only).

Example:
    uv run python scripts/audit_shift.py --source ton --datasets ton unsw cic bot --top 25
"""

from __future__ import annotations

import argparse
from pathlib import Path

from nidsrl.config import load_config
from nidsrl.experiments.shift_audit import feature_auc_table


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default="ton")
    ap.add_argument("--datasets", nargs="+", default=["ton", "unsw", "cic", "bot"])
    ap.add_argument("--run-stride", type=int, default=5)
    ap.add_argument("--max-edges", type=int, default=300_000)
    ap.add_argument("--top", type=int, default=25)
    args = ap.parse_args()
    cfg = load_config("configs/default.yaml")
    df = feature_auc_table(
        cfg.paths.data_processed, args.source, args.datasets,
        run_stride=args.run_stride, max_edges=args.max_edges,
    )  # fmt: skip
    out = Path("experiments/results")
    out.mkdir(parents=True, exist_ok=True)
    df.round(3).to_csv(out / f"shift_audit_{args.source}.csv")
    import pandas as pd

    pd.set_option("display.width", 200, "display.max_rows", 500)
    print(f"Single-feature ROC-AUC (>0.5 = larger value looks like attack), source={args.source}")
    print("\nMost sign-flipping features (strong on source, reversed elsewhere):")
    print(df.sort_values("worst_flip").head(args.top).round(3))
    node = df[df.index.str.contains("abs_|rel_")]
    print("\nNode features:")
    print(node.round(3))
    print(f"\nfull table: {out / f'shift_audit_{args.source}.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
