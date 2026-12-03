import json

import numpy as np

from nidsrl.data.protocol import build_multisource_pairs
from nidsrl.data.scaling import load_scaler, pool_scalers, save_scaler
from nidsrl.data.splits import load_plan
from nidsrl.experiments.pair_baseline import run_pair_baseline
from nidsrl.experiments.rl_common import MultiSourceData, make_data, source_pairs
from nidsrl.rl.env import class_weights


def _toy(mean, std, n):
    return {"columns": ["x", "y"], "mean": mean, "std": std, "n_flows": n, "clip": 10.0}


def test_pool_scalers_matches_exact_mixture_moments():
    rng = np.random.default_rng(0)
    a, b = rng.normal(2, 3, (4000, 2)), rng.normal(-1, 0.5, (1000, 2))
    sa, sb = _toy(a.mean(0).tolist(), a.std(0).tolist(), 4000), _toy(
        b.mean(0).tolist(), b.std(0).tolist(), 1000
    )
    both = np.concatenate([a, b])
    exact = pool_scalers([sa, sb], equal_weight=False)  # flow-weighted = pooling the raw rows
    assert np.allclose(exact["mean"], both.mean(0)) and np.allclose(exact["std"], both.std(0))
    eq = pool_scalers([sa, sb], equal_weight=True)  # each dataset counts once
    assert np.allclose(eq["mean"], (a.mean(0) + b.mean(0)) / 2)
    assert eq["n_flows"] == 5000


def _make_config(root, plans, name, sources):
    scs = [load_scaler(root / "scalers" / f"{s}.json") for s in sources]
    save_scaler(pool_scalers(scs), root / "scalers" / f"{name}.json")
    pairs = build_multisource_pairs(name, sources, plans)
    (root / "protocol_lodo.json").write_text(
        json.dumps({"configs": {name: {"sources": sources, "pairs": pairs}}}), encoding="utf-8"
    )
    return pairs


def test_multisource_pairs_and_data_pool(world):
    root, _, _ = world
    plans = {p.stem: load_plan(p) for p in (root / "splits").glob("*.json")}
    pairs = _make_config(root, plans, "lodo_c", ["a", "b"])
    by_t = {p["target"]: p for p in pairs}
    assert by_t["a"]["eval_set"] == "test" and by_t["a"]["kind"] == "in_dataset"
    assert by_t["c"]["eval_set"] == "all" and by_t["c"]["kind"] == "transfer"
    # shared groups use the UNION of the training sources
    assert set(by_t["c"]["shared_groups"]) <= set(plans["a"]["stats"]["train"]["groups"]) | set(
        plans["b"]["stats"]["train"]["groups"]
    )
    data = make_data(root, "lodo_c")
    assert isinstance(data, MultiSourceData)
    n_a = len(make_data(root, "a").ids("train"))
    n_b = len(make_data(root, "b").ids("train"))
    assert len(data.ids("train")) == n_a + n_b
    ua, ub = class_weights(data.plan)
    assert ua > 1 and ub < 1  # attacks are the minority
    assert source_pairs(root, "lodo_c", ["c"])[0]["target"] == "c"
    run = data.runs("train")[0]
    assert run.n_groups > 0


def test_pair_baseline_trains_on_pooled_sources_end_to_end(world):
    root, _, _ = world
    plans = {p.stem: load_plan(p) for p in (root / "splits").glob("*.json")}
    _make_config(root, plans, "lodo_c", ["a", "b"])
    out = run_pair_baseline(
        root, "lodo_c", 0, min_group_flows=50, benign_rate=0.5, max_iter=15,
        alert_actions=("block",), log=lambda *_: None,
    )  # fmt: skip
    pairs = {p["target"]: p for p in out["block"]["pairs"]}
    assert set(pairs) == {"a", "b", "c"}
    assert pairs["a"]["binary"]["tpr"] > 0.7 and pairs["b"]["binary"]["tpr"] > 0.7
