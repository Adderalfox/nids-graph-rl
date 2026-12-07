"""Window graph snapshots: hosts are nodes, active host pairs (the env's decision units) are edges.

Identity-free by construction: nodes are re-indexed locally per window, and node features are
degree/volume statistics only. Host IDs are never inputs (ADR 0003). Edge features are the
environment's pair-window observation (optionally masked by the feature policy), which already
carries each pair's own history.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from nidsrl.rl.env import N_CONT
from nidsrl.rl.rundata import N_FEATURES

LOGN_COL = N_FEATURES + N_CONT  # obs column holding log1p(flows) / 10
NODE_DIM = 8
# columns 0:4  "abs": log out/in degree, log out/in flows (depend on how big the network is)
# columns 4:8  "rel": the same four quantities relative to the window average
#                     log1p(deg * N / E) and log1p(flows * N / total_flows): scale-free
NODE_MODES = {"abs": (0, 4), "rel": (4, 8), "both": (0, 8), "none": (0, 0)}
_NODE_SCALE = np.array([5.0, 5.0, 12.0, 12.0], dtype=np.float32)


@dataclass
class Snapshot:
    x: np.ndarray  # (E, d) edge features
    src: np.ndarray  # (E,) local node index
    dst: np.ndarray  # (E,)
    node_x: np.ndarray  # (N, NODE_DIM): [abs(4) | rel(4)], see NODE_MODES
    edge_seq: np.ndarray | None = None  # (E, K, D+1): recent pair observations + relative gap
    edge_lengths: np.ndarray | None = None  # (E,): valid sequence lengths

    @property
    def n_edges(self) -> int:
        return len(self.src)

    @property
    def n_nodes(self) -> int:
        return len(self.node_x)

    def nbytes(self) -> int:
        extra = 0 if self.edge_seq is None else self.edge_seq.nbytes
        extra += 0 if self.edge_lengths is None else self.edge_lengths.nbytes
        return int(self.x.nbytes + self.src.nbytes + self.dst.nbytes + self.node_x.nbytes + extra)


def build_snapshot(
    obs: np.ndarray, src_ids: np.ndarray, dst_ids: np.ndarray, keep: np.ndarray | None = None,
    edge_seq: np.ndarray | None = None, edge_lengths: np.ndarray | None = None,
) -> Snapshot:
    """`obs` must be the FULL observation (the flow count is read from it before masking)."""
    e = len(obs)
    d = len(keep) if keep is not None else obs.shape[1]
    if e == 0:
        z = np.zeros(0, dtype=np.int64)
        return Snapshot(np.zeros((0, d), np.float32), z, z, np.zeros((0, NODE_DIM), np.float32),
                        edge_seq, edge_lengths)
    nodes, inv = np.unique(np.concatenate([src_ids, dst_ids]), return_inverse=True)
    s, t = inv[:e].astype(np.int64), inv[e:].astype(np.int64)
    n = len(nodes)
    flows = np.expm1(obs[:, LOGN_COL].astype(np.float64) * 10.0).clip(min=0.0)
    out_d = np.bincount(s, minlength=n).astype(np.float64)
    in_d = np.bincount(t, minlength=n).astype(np.float64)
    out_f = np.bincount(s, weights=flows, minlength=n)
    in_f = np.bincount(t, weights=flows, minlength=n)
    total_f = max(float(flows.sum()), 1.0)
    abs_x = np.log1p(np.stack([out_d, in_d, out_f, in_f], axis=1)).astype(np.float32)
    abs_x /= _NODE_SCALE
    rel_x = np.log1p(
        np.stack([out_d * n / e, in_d * n / e, out_f * n / total_f, in_f * n / total_f], axis=1)
    ).astype(np.float32) / 4.0
    node_x = np.concatenate([abs_x, rel_x], axis=1)
    x = (obs[:, keep] if keep is not None else obs).astype(np.float32)
    return Snapshot(x, s, t, node_x, edge_seq, edge_lengths)


@dataclass
class PairTemporalHistory:
    """Causal, per-host-pair observation history; pair keys are never model features."""

    window: int = 4
    _items: dict[int, deque[tuple[int, np.ndarray]]] = field(default_factory=dict)

    def reset(self) -> None:
        self._items.clear()

    def build(
        self, obs: np.ndarray, pair_keys: np.ndarray, t: int, keep: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.window < 1:
            raise ValueError("temporal window must be at least 1")
        x = (obs[:, keep] if keep is not None else obs).astype(np.float32)
        seq = np.zeros((len(x), self.window, x.shape[1] + 1), dtype=np.float16)
        lengths = np.zeros(len(x), dtype=np.int64)
        for i, (key, row) in enumerate(zip(pair_keys, x, strict=True)):
            k = int(key)
            items = self._items.setdefault(k, deque(maxlen=self.window))
            items.append((int(t), row.copy()))
            values = list(items)
            lengths[i] = len(values)
            for j, (stamp, value) in enumerate(values):
                dt = 1 if j == 0 else max(stamp - values[j - 1][0], 1)
                seq[i, j, :-1] = value
                seq[i, j, -1] = np.log1p(min(dt, 64)) / np.log(65.0)
        return seq, lengths


@dataclass
class GraphBatch:
    """Disjoint union of snapshots. edge_ptr[i]:edge_ptr[i+1] are snapshot i's edges."""

    x: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    node_x: np.ndarray
    edge_seq: np.ndarray
    edge_lengths: np.ndarray
    edge_ptr: np.ndarray
    node_ptr: np.ndarray


def collate(snaps: list[Snapshot]) -> GraphBatch:
    node_ptr = np.concatenate([[0], np.cumsum([s.n_nodes for s in snaps])]).astype(np.int64)
    edge_ptr = np.concatenate([[0], np.cumsum([s.n_edges for s in snaps])]).astype(np.int64)
    return GraphBatch(
        x=np.concatenate([s.x for s in snaps]),
        src=np.concatenate([s.src + node_ptr[i] for i, s in enumerate(snaps)]),
        dst=np.concatenate([s.dst + node_ptr[i] for i, s in enumerate(snaps)]),
        node_x=np.concatenate([s.node_x for s in snaps]),
        edge_seq=np.concatenate([
            s.edge_seq if s.edge_seq is not None else np.concatenate(
                [s.x[:, None, :], np.zeros((s.n_edges, 0, s.x.shape[1]), np.float32)], axis=1
            ) for s in snaps
        ]),
        edge_lengths=np.concatenate([
            s.edge_lengths if s.edge_lengths is not None else np.ones(s.n_edges, np.int64)
            for s in snaps
        ]),
        edge_ptr=edge_ptr,
        node_ptr=node_ptr,
    )
