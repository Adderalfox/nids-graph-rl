"""Dataset-shift audit: single-feature ROC-AUC (pair-window level) per dataset.

For each observation column and each node feature (of the pair's source and destination host,
absolute and window-relative), the AUC of that single column as an attack score, computed
separately on each dataset with the SOURCE scaler. A feature whose AUC is above 0.5 on the source
and below 0.5 on another dataset is a sign-flipping (non-transferable) cue. This is a diagnostic
for the paper's dataset-shift analysis, not a feature-selection step: any dataset that was
inspected here must not be used as an untouched test set for decisions taken from this table.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from nidsrl.data.prep import FEATURE_COLUMNS
from nidsrl.data.scaling import load_scaler
from nidsrl.data.splits import load_plan
from nidsrl.experiments.gat_supervised import collect_snap_run
from nidsrl.rl.env import N_CONT, N_HISTORY, EnvConfig, HostPairEnv
from nidsrl.rl.rundata import load_run, run_ids

NODE_NAMES = ["out_deg", "in_deg", "out_flows", "in_flows"]


def column_names() -> list[str]:
    obs = (
        [f"mean:{c}" for c in FEATURE_COLUMNS]
        + [f"max:{c}" for c in FEATURE_COLUMNS[:N_CONT]]
        + ["log_flow_count"]
        + [f"history{i}" for i in range(N_HISTORY)]
    )
    node = [
        f"{end}:{kind}_{n}" for end in ("src", "dst") for kind in ("abs", "rel") for n in NODE_NAMES
    ]
    return obs + node


def collect_edges(
    root: Path, dataset: str, source: str, split: str, run_stride: int, max_edges: int,
    seed: int, env_cfg: EnvConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """(features (E, d_obs + 16), labels (E,)) for pair-windows under a do-nothing policy."""
    scaler = load_scaler(root / "scalers" / f"{source}.json")
    plan = load_plan(root / "splits" / f"{dataset}.json")
    ids = run_ids(root / dataset, plan, split)[::run_stride]
    env = HostPairEnv(env_cfg)
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for rid in ids:
        run = load_run(root / dataset, plan, split, rid, scaler)
        if run.n_groups == 0:
            continue
        sr = collect_snap_run(env, run, None)
        for snap, a, b in zip(sr.snaps, sr.A, sr.B, strict=True):
            node = np.concatenate(
                [snap.node_x[snap.src][:, [0, 1, 2, 3, 4, 5, 6, 7]],
                 snap.node_x[snap.dst][:, [0, 1, 2, 3, 4, 5, 6, 7]]], axis=1,
            )  # fmt: skip
            xs.append(np.concatenate([snap.x, node], axis=1))
            ys.append(((a >= b) & (a > 0)).astype(np.int8))
    x, y = np.concatenate(xs), np.concatenate(ys)
    if len(y) > max_edges:
        sel = rng.choice(len(y), max_edges, replace=False)
        x, y = x[sel], y[sel]
    return x, y


def feature_auc_table(
    root: str | Path,
    source: str,
    datasets: list[str],
    *,
    run_stride: int = 5,
    max_edges: int = 300_000,
    seed: int = 0,
) -> pd.DataFrame:
    root = Path(root)
    names = column_names()
    out = {}
    for ds in datasets:
        split = "test" if ds == source else "all"
        x, y = collect_edges(root, ds, source, split, run_stride, max_edges, seed)
        aucs = []
        for j in range(x.shape[1]):
            col = x[:, j]
            if y.min() == y.max() or np.ptp(col) == 0:
                aucs.append(np.nan)
            else:
                aucs.append(float(roc_auc_score(y, col)))
        out[ds] = aucs
    df = pd.DataFrame(out, index=names)
    others = [d for d in datasets if d != source]
    # flip score: how strongly the source's direction is reversed on another dataset
    flips = pd.DataFrame(
        {d: (df[source] - 0.5) * (df[d] - 0.5) for d in others}, index=df.index
    )
    df["worst_flip"] = flips.min(axis=1)
    return df
