"""Space-syntax metrics for the pathway graph.

Implements the three highest-evidence metrics from indoor-wayfinding literature
(Peponis/Zimring/Gross), so the ranking can favour corridors that are actually
*important* to a human navigating the space:

* **Integration** -- (n-1) / sum(shortest-path distances from a node to every
  other node). Highly integrated nodes are central in the graph and correlate
  strongly with movement frequency (Peponis et al. 1990, r ~ -0.75).
* **DP-degree (Decision-Point degree)** -- the number of *other* nodes a given
  node can "see" along an unbroken axial line (Zimring; r ~ 0.6-0.8 with
  wayfinding success). Approximated here as the number of distinct nodes
  reachable from this node by walking along a single ranked segment (axial
  line) without crossing it.
* **Intelligibility** -- Pearson(local_connectivity, integration). A scalar
  that says how "legible" the network is (higher = easier to learn).

Edge length is taken from the segment the edge corresponds to (Euclidean
distance between consecutive node coords on that segment) so integration is
metric, not topological.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .pathway_builder import PathwayGraph, RankedSegment


@dataclass
class NetworkMetrics:
    integration: dict[int, float]      # node_id -> 1 / mean shortest-path dist
    dp_degree: dict[int, float]        # node_id -> # other nodes visible along an axial line
    connectivity: dict[int, float]     # node_id -> # graph neighbours (degree)
    intelligibility: float             # Pearson(connectivity, integration)


# ---------------------------------------------------------------------------
# Adjacency
# ---------------------------------------------------------------------------

def _weighted_adjacency(graph: PathwayGraph,
                        ranked: Sequence[RankedSegment],
                        ) -> tuple[np.ndarray, dict[int, int]]:
    """Return ``(W, idx_of)`` where ``W[i, j]`` is the metric distance between
    adjacent nodes (np.inf otherwise) and ``idx_of[node_id]`` maps a node id
    to its row/col index.

    Adjacency is induced by every ranked segment: consecutive node ids on
    that segment become connected, with weight = Euclidean distance between
    their stored coordinates.
    """
    n = len(graph.nodes)
    idx_of = {nd.id: i for i, nd in enumerate(graph.nodes)}
    W = np.full((n, n), np.inf, dtype=np.float64)
    np.fill_diagonal(W, 0.0)
    for edge in graph.edges:
        ids = edge.node_ids
        for k in range(len(ids) - 1):
            a, b = ids[k], ids[k + 1]
            ia, ib = idx_of[a], idx_of[b]
            d = float(np.linalg.norm(graph.nodes[ia].point - graph.nodes[ib].point))
            if d < W[ia, ib]:
                W[ia, ib] = d
                W[ib, ia] = d
    return W, idx_of


def _floyd_warshall(W: np.ndarray) -> np.ndarray:
    """All-pairs shortest paths (vectorised, OK for n up to ~hundreds)."""
    D = W.copy()
    n = D.shape[0]
    for k in range(n):
        D = np.minimum(D, D[:, k, None] + D[None, k, :])
    return D


# ---------------------------------------------------------------------------
# Integration
# ---------------------------------------------------------------------------

def compute_integration(graph: PathwayGraph,
                        ranked: Sequence[RankedSegment],
                        ) -> dict[int, float]:
    """Return ``{node_id: integration_value}``.

    Integration_i = (n - 1) / sum_{j != i, finite} d(i, j). Nodes in
    disconnected components only see their own component, which is the
    standard behaviour in space-syntax tools.
    """
    n = len(graph.nodes)
    if n < 2:
        return {nd.id: 0.0 for nd in graph.nodes}
    W, idx_of = _weighted_adjacency(graph, ranked)
    D = _floyd_warshall(W)
    out: dict[int, float] = {}
    for nd in graph.nodes:
        i = idx_of[nd.id]
        row = D[i]
        finite = np.isfinite(row) & (np.arange(n) != i)
        if not finite.any():
            out[nd.id] = 0.0
            continue
        s = float(row[finite].sum())
        if s <= 0:
            out[nd.id] = 0.0
        else:
            # Use n_reachable - 1 in numerator so isolated subgraphs aren't
            # punished simply for being small.
            out[nd.id] = float(int(finite.sum())) / s
    return out


# ---------------------------------------------------------------------------
# DP-degree (axial visibility approximation)
# ---------------------------------------------------------------------------

def compute_dp_degree(graph: PathwayGraph) -> dict[int, float]:
    """Return ``{node_id: dp_degree}``.

    A ranked segment is treated as one axial line. DP-degree of node X is the
    number of *distinct other nodes* lying on any axial line through X. This
    is the unobstructed-sight-line approximation: nodes on the same straight
    corridor see each other.
    """
    visible: dict[int, set[int]] = {nd.id: set() for nd in graph.nodes}
    for edge in graph.edges:
        ids = edge.node_ids
        for x in ids:
            for y in ids:
                if x != y:
                    visible[x].add(y)
    return {nid: float(len(s)) for nid, s in visible.items()}


# ---------------------------------------------------------------------------
# Connectivity & intelligibility
# ---------------------------------------------------------------------------

def compute_connectivity(graph: PathwayGraph) -> dict[int, float]:
    """Return ``{node_id: degree}`` (number of distinct adjacent nodes)."""
    nbrs: dict[int, set[int]] = {nd.id: set() for nd in graph.nodes}
    for edge in graph.edges:
        ids = edge.node_ids
        for k in range(len(ids) - 1):
            a, b = ids[k], ids[k + 1]
            nbrs[a].add(b)
            nbrs[b].add(a)
    return {nid: float(len(s)) for nid, s in nbrs.items()}


def compute_intelligibility(connectivity: dict[int, float],
                            integration: dict[int, float]) -> float:
    """Pearson correlation between connectivity and integration. Scalar in
    ``[-1, 1]``; >0.5 is generally regarded as a "legible" network.
    """
    keys = sorted(set(connectivity) & set(integration))
    if len(keys) < 3:
        return 0.0
    c = np.array([connectivity[k] for k in keys], dtype=np.float64)
    g = np.array([integration[k] for k in keys], dtype=np.float64)
    if c.std() < 1e-9 or g.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(c, g)[0, 1])


# ---------------------------------------------------------------------------
# Bundle + segment-level rank multiplier
# ---------------------------------------------------------------------------

def compute_metrics(graph: PathwayGraph,
                    ranked: Sequence[RankedSegment]) -> NetworkMetrics:
    integ = compute_integration(graph, ranked)
    dp = compute_dp_degree(graph)
    conn = compute_connectivity(graph)
    intel = compute_intelligibility(conn, integ)
    return NetworkMetrics(integration=integ, dp_degree=dp,
                          connectivity=conn, intelligibility=intel)


def _segment_node_ids(graph: PathwayGraph, segment_index: int) -> list[int]:
    for edge in graph.edges:
        if edge.segment_index == segment_index:
            return list(edge.node_ids)
    return []


def reweight_ranked(ranked: Sequence[RankedSegment],
                    graph: PathwayGraph,
                    metrics: NetworkMetrics,
                    integration_alpha: float = 1.0,
                    dp_beta: float = 0.5,
                    ) -> list[RankedSegment]:
    """Multiply each segment's importance by a space-syntax factor.

    The factor is the geometric mean of integration and ``log(1 + DP-degree)``
    over the nodes the segment touches. ``integration_alpha`` and ``dp_beta``
    let you tune how much each pulls.

    Returns a NEW list (does not mutate) sorted by new importance.
    """
    if not ranked or not graph.nodes:
        return list(ranked)
    integ_vals = np.array(list(metrics.integration.values()), dtype=np.float64)
    integ_max = float(integ_vals.max()) if len(integ_vals) else 1.0
    if integ_max <= 0:
        integ_max = 1.0

    new: list[RankedSegment] = []
    for seg_idx, rs in enumerate(ranked):
        node_ids = _segment_node_ids(graph, seg_idx)
        if not node_ids:
            new.append(rs)
            continue
        integs = [metrics.integration.get(nid, 0.0) / integ_max for nid in node_ids]
        dps = [metrics.dp_degree.get(nid, 0.0) for nid in node_ids]
        integ_factor = (float(np.mean(integs)) ** integration_alpha) if integration_alpha else 1.0
        dp_factor = float(np.mean([np.log1p(d) for d in dps])) ** dp_beta if dp_beta else 1.0
        # Floor factors so a zero-integration component doesn't zero importance.
        integ_factor = max(integ_factor, 0.05)
        dp_factor = max(dp_factor, 0.05)
        new_imp = rs.importance * integ_factor * dp_factor
        new.append(RankedSegment(
            segment=rs.segment,
            intersection_count=rs.intersection_count,
            crossing_points=rs.crossing_points,
            importance=float(new_imp),
        ))
    new.sort(key=lambda r: r.importance, reverse=True)
    return new
