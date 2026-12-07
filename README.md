# nids-graph-rl

Cross-dataset generalizable network intrusion detection with graph-based deep
reinforcement learning.

**Research question:** does a windowed host/flow graph encoder trained with a
Dueling Double DQN and topology-aware evolutionary experience replay degrade
less than baselines when trained on one dataset and tested zero-shot on others?

> Status: **Temporal GAT+GRU extension implemented; full-data experiments pending.**
> See `docs/PHASES.md` for the roadmap, design decisions, and experiment protocol.

## Setup (Windows, Git Bash)

Requires [uv](https://docs.astral.sh/uv/). Python is managed by uv.

```bash
# 1. Install the pinned Python (reads .python-version)
uv python install

# 2. Install the project dependencies (does not install the optional PyTorch extra)
uv sync

# 3. Verify
uv run python scripts/check_env.py
uv run pytest
uv run ruff check src tests scripts
```

`check_env.py` should report `seeding : OK`. The graph-DQN experiments require PyTorch;
use the PyTorch installation already present in your project environment. Do not run
`uv sync --extra gpu` as part of this workflow: that optional extra resolves and downloads
PyTorch. Plain `uv sync` installs the project and development dependencies without the
optional PyTorch extra. Add a dependency with `uv add <package>`, and a dev tool with
`uv add --dev <package>`.

## Repository layout

```
configs/      YAML configs (one per experiment, later phases)
src/nidsrl/   the package: data, graph, models, rl, eval, utils
scripts/      entry points (check_env.py now; train/evaluate later)
tests/        unit tests (seeding, config, run dirs; leakage/env/graph later)
experiments/  run outputs (git-ignored) and results summaries
docs/         roadmap, decision log (ADRs)
paper/        LaTeX source
data/         datasets (git-ignored; see data/README.md)
```

## Reproducibility rules

1. Every experiment is driven by a YAML config plus dotted overrides
   (`project.seed=1`). Unknown keys raise errors.
2. Every run writes its resolved config and git commit into
   `experiments/runs/<timestamp>_<tag>_s<seed>/`.
3. Reported numbers are mean ± std over 5 seeds.
4. Scalers and any learned preprocessing are fit on training data only.


## Temporal GAT + GRU experiments

The existing per-window GAT+D3QN is retained as the control (`--temporal-window 1`).
The temporal model uses a GRU over up to four recent observations for each host pair
(`--temporal-window 4`), then applies the current-window GAT and Dueling Double-DQN head.
Pair IDs are history lookup keys only and never become model features.

Run the short pipeline check first:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_temporal_grid.ps1 -Smoke
```

Run the three-seed comparison after the smoke run succeeds:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_temporal_grid.ps1 -Configs ton,cic -Seeds 0,1,2 -Epochs 2
```

The grid compares GAT+D3QN, GAT+GRU+D3QN, and GRU+D3QN without graph message passing.
It uses relative node features and drops the `host_fingerprint` feature group for all variants.
See `docs/PHASES.md` for the exact protocol and interpretation cautions.
