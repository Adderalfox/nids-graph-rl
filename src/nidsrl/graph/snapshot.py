"""Window graph snapshots: hosts are nodes, active host pairs (the env's decision units) are edges.

Identity-free by construction: nodes are re-indexed locally per window, and node features are
degree/volume statistics only. Host IDs are never inputs (ADR 0003). Edge features are the
environment's pair-window observation (optionally masked by the feature policy), which already
carries each pair's own history.
"""

from __future__ import annotations

from dataclasses import dataclass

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

    @property
    def n_edges(self) -> int:
        return len(self.src)

    @property
    def n_nodes(self) -> int:
        return len(self.node_x)

    def nbytes(self) -> int:
        return int(self.x.nbytes + self.src.nbytes + self.dst.nbytes + self.node_x.nbytes)


def build_snapshot(
    obs: np.ndarray, src_ids: np.ndarray, dst_ids: np.ndarray, keep: np.ndarray | None = None
) -> Snapshot:
    """`obs` must be the FULL observation (the flow count is read from it before masking)."""
    e = len(obs)
    d = len(keep) if keep is not None else obs.shape[1]
    if e == 0:
        z = np.zeros(0, dtype=np.int64)
        return Snapshot(np.zeros((0, d), np.float32), z, z, np.zeros((0, NODE_DIM), np.float32))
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
    return Snapshot(x, s, t, node_x)


@dataclass
class GraphBatch:
    """Disjoint union of snapshots. edge_ptr[i]:edge_ptr[i+1] are snapshot i's edges."""

    x: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    node_x: np.ndarray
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
        edge_ptr=edge_ptr,
        node_ptr=node_ptr,
    )
