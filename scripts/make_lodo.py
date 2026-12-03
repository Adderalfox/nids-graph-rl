"""Build the multi-source (leave-one-dataset-out) configurations.

For each held-out source H in {unsw, cic, ton} the model trains on the OTHER two sources with one
pooled scaler (equal dataset weights, source train statistics only) and is tested zero-shot on H
(all rows) and BoT; `lodo_none` trains on all three sources and is tested on BoT (plus each
source's own test rows). Writes scalers/lodo_*.json and protocol_lodo.json.

Prerequisite: scripts/make_splits.py (per-dataset plans and scalers).
Example:
    uv run python scripts/make_lodo.py
"""

from __future__ import annotations

import json
from pathlib import Path

from nidsrl.config import load_config
from nidsrl.data.protocol import SOURCES_DEFAULT, build_multisource_pairs
from nidsrl.data.scaling import load_scaler, pool_scalers, save_scaler
from nidsrl.data.splits import load_plan


def main() -> int:
    root = Path(load_config("configs/default.yaml").paths.data_processed)
    plans = {p.stem: load_plan(p) for p in sorted((root / "splits").glob("*.json"))}
    configs = {}
    holdouts = [*SOURCES_DEFAULT, None]
    for held in holdouts:
        name = f"lodo_{held}" if held else "lodo_none"
        train = [s for s in SOURCES_DEFAULT if s != held]
        scaler = pool_scalers([load_scaler(root / "scalers" / f"{s}.json") for s in train])
        save_scaler(scaler, root / "scalers" / f"{name}.json")
        pairs = build_multisource_pairs(name, train, plans)
        configs[name] = {"sources": train, "pairs": pairs}
        print(f"== {name}: train on {train}")
        for p in pairs:
            print(
                f"   -> {p['target']:<5} {p['eval_set']:<5} shared={p['shared_groups']} "
                f"unseen={p['unseen_groups']}"
            )
    out = root / "protocol_lodo.json"
    out.write_text(json.dumps({"configs": configs}, indent=2), encoding="utf-8")
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
