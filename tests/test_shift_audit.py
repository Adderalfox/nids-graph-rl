import numpy as np

from nidsrl.experiments.shift_audit import column_names, feature_auc_table
from nidsrl.graph.snapshot import NODE_DIM
from nidsrl.rl.env import OBS_DIM


def test_column_names_match_collected_width():
    assert len(column_names()) == OBS_DIM + 2 * NODE_DIM


def test_feature_auc_table_finds_the_label_correlated_feature(world):
    root, _, _ = world
    df = feature_auc_table(root, "a", ["a", "b"], run_stride=1, max_edges=50_000)
    assert list(df.index) == column_names()
    assert {"a", "b", "worst_flip"} <= set(df.columns)
    # the synthetic generator makes bytes strongly class dependent (see tests/helpers.py)
    strongest = (df["a"] - 0.5).abs().max()
    assert strongest > 0.3
    assert np.isfinite(df["a"].dropna()).all()
