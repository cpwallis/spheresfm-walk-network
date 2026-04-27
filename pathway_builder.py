"""Pathway dedup, intersection ranking, and planar-graph extraction.

Input: heterogeneous list of "rays" (label rays + corridor rays). Each ray is
a 3D line segment with start, end, length, mean confidence, and a free-form
`source_tag` so we can trace contributors back to the original detection /
keyframe.

Steps:

  1. Build a unified :class:`Segment` list.
  2. Direction-bucket pairs and merge those with `angle <= angle_thresh_deg`
     AND `min_segment_distance <= dist_thresh_m`. The merged survivor keeps
     the longest segment's geometry but expands its endpoints to span the
     union of contributors projected onto its line; bookkeeps `merged_count`.
  3. Iterate to fixed point via union-find.
  4. For each survivor, count crossings with other survivors (segment distance
     <= cross_dist_thresh_m AND angle > cross_angle_min_deg).
  5. Score = `length * log(1 + intersection_count) * mean_confidence`.
  6. Optionally cluster crossing points to form a planar graph
     (nodes = crossings, edges = surviving rays).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Segment:
    start: np.ndarray             # (3,)
    end: np.ndarray               # (3,)
    confidence: float             # mean depth confidence of contributors
    source_tags: list[str] = field(default_factory=list)
    merged_count: int = 1

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.end - self.start))

    @property
    def direction(self) -> np.ndarray:
        d = self.end - self.start
        n = float(np.linalg.norm(d))
        if n < 1e-9:
            return np.array([1.0, 0.0, 0.0])
        return d / n

    @property
    def midpoint(self) -> np.ndarray:
        return 0.5 * (self.start + self.end)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def segment_segment_distance(p1: np.ndarray, p2: np.ndarray,
                             q1: np.ndarray, q2: np.ndarray
                             ) -> tuple[float, np.ndarray, np.ndarray]:
    """Closest-point distance between two 3D line segments.

    Returns ``(distance, point_on_pq, point_on_qp)``. Uses the standard
    parametric formulation; degenerate cases (zero-length segment) reduce to
    point-segment distance.
    """
    u = p2 - p1
    v = q2 - q1
    w = p1 - q1
    a = float(u @ u)
    b = float(u @ v)
    c = float(v @ v)
    d = float(u @ w)
    e = float(v @ w)
    denom = a * c - b * b
    if denom < 1e-12:
        # Parallel: fall back to clamped projection.
        sc = 0.0
        tc = e / c if c > 1e-12 else 0.0
    else:
        sc = (b * e - c * d) / denom
        tc = (a * e - b * d) / denom
    sc = float(np.clip(sc, 0.0, 1.0))
    tc = float(np.clip(tc, 0.0, 1.0))
    pt_p = p1 + sc * u
    pt_q = q1 + tc * v
    return float(np.linalg.norm(pt_p - pt_q)), pt_p, pt_q


def segments_angle_deg(s1: Segment, s2: Segment) -> float:
    """Unsigned angle between segment directions, in degrees ([0, 90])."""
    cos = float(np.clip(abs(s1.direction @ s2.direction), 0.0, 1.0))
    return float(np.degrees(np.arccos(cos)))


def perp_line_separation(s1: Segment, s2: Segment) -> float:
    """Max perpendicular distance from one segment's midpoint to the other's
    *infinite* line. Used as the "are these on the same axial line?" test.

    Symmetric (max of both directions) so a long segment with an oblique
    short stub doesn't sneak through.
    """
    def _perp(p: np.ndarray, line_origin: np.ndarray, line_dir: np.ndarray) -> float:
        diff = p - line_origin
        proj = float(diff @ line_dir) * line_dir
        return float(np.linalg.norm(diff - proj))

    mid1 = 0.5 * (s1.start + s1.end)
    mid2 = 0.5 * (s2.start + s2.end)
    return max(_perp(mid2, s1.start, s1.direction),
               _perp(mid1, s2.start, s2.direction))


def axial_gap(s1: Segment, s2: Segment) -> float:
    """Along-axis gap between two parallel-ish segments.

    Projects both segments onto ``s1``'s direction and returns the gap
    between their 1-D extents (0 if they overlap). Lets us veto merges of
    truly distant collinear segments that would draw a line through walls.
    """
    line_dir = s1.direction
    line_origin = s1.start
    ts = [float((p - line_origin) @ line_dir)
          for p in (s1.start, s1.end, s2.start, s2.end)]
    t1_lo, t1_hi = min(ts[0], ts[1]), max(ts[0], ts[1])
    t2_lo, t2_hi = min(ts[2], ts[3]), max(ts[2], ts[3])
    if t1_hi < t2_lo:
        return t2_lo - t1_hi
    if t2_hi < t1_lo:
        return t1_lo - t2_hi
    return 0.0


# ---------------------------------------------------------------------------
# Direction bucketing for cheap candidate generation
# ---------------------------------------------------------------------------

def _direction_bucket(d: np.ndarray, n_bins: int = 12) -> tuple[int, int]:
    """Hash a unit direction onto an (azimuth_bin, elevation_bin) cell.

    Used as a coarse pre-filter so we only test pairs whose directions are
    plausibly parallel. We bucket the *unsigned* direction (so opposite-pointing
    rays land in the same bin).
    """
    if d[2] < 0:
        d = -d  # canonicalize hemisphere
    az = float(np.arctan2(d[1], d[0]))                  # [-pi, pi]
    el = float(np.arctan2(d[2], np.linalg.norm(d[:2])))  # [-pi/2, pi/2]
    az_bin = int((az + np.pi) / (2 * np.pi) * n_bins) % n_bins
    el_bin = int((el + np.pi / 2) / np.pi * n_bins)
    el_bin = max(0, min(n_bins - 1, el_bin))
    return az_bin, el_bin


def _candidate_pairs(segments: list[Segment], n_bins: int = 12
                     ) -> Iterable[tuple[int, int]]:
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, s in enumerate(segments):
        buckets[_direction_bucket(s.direction, n_bins)].append(i)
    # Yield pairs within each bucket plus immediate neighbours.
    seen: set[tuple[int, int]] = set()
    for (az, el), idxs in buckets.items():
        neighbours: list[int] = []
        for daz in (-1, 0, 1):
            for delv in (-1, 0, 1):
                key = ((az + daz) % n_bins,
                       max(0, min(n_bins - 1, el + delv)))
                neighbours.extend(buckets.get(key, []))
        unique = sorted(set(neighbours))
        for i in idxs:
            for j in unique:
                if j <= i:
                    continue
                if (i, j) in seen:
                    continue
                seen.add((i, j))
                yield i, j


# ---------------------------------------------------------------------------
# Merge step
# ---------------------------------------------------------------------------

def _merge_two(a: Segment, b: Segment) -> Segment:
    """Merge two parallel-ish segments.

    The merged line is taken from whichever input has higher confidence (with
    length as a tie-break). This lets a high-confidence walked-corridor anchor
    a stack of lower-confidence rays even when the rays collectively cover
    more length. Both inputs' endpoints are then projected onto that line and
    the merged segment spans the union of projections.
    """
    if a.confidence > b.confidence + 1e-6:
        anchor, other = a, b
    elif b.confidence > a.confidence + 1e-6:
        anchor, other = b, a
    else:
        anchor, other = (a, b) if a.length >= b.length else (b, a)
    line_dir = anchor.direction
    line_origin = anchor.start
    pts = [anchor.start, anchor.end, other.start, other.end]
    ts = [float((p - line_origin) @ line_dir) for p in pts]
    t_lo, t_hi = min(ts), max(ts)
    new_start = line_origin + t_lo * line_dir
    new_end = line_origin + t_hi * line_dir
    n_a, n_b = a.merged_count, b.merged_count
    # Confidence is the max of the two (we kept the better line, after all),
    # not the count-weighted mean which would dilute walks.
    conf = max(a.confidence, b.confidence)
    return Segment(
        start=new_start,
        end=new_end,
        confidence=float(conf),
        source_tags=list(a.source_tags) + list(b.source_tags),
        merged_count=n_a + n_b,
    )


def dedupe_segments(segments: Sequence[Segment],
                    angle_thresh_deg: float = 5.0,
                    dist_thresh_m: float = 0.5,
                    max_axial_gap_m: float = 6.0,
                    n_bins: int = 12,
                    max_iters: int = 8
                    ) -> list[Segment]:
    """Iteratively merge collinear & close-by segments until convergence.

    Two segments merge when:
      * their direction angle is below ``angle_thresh_deg``,
      * the perpendicular line-to-line separation (symmetric) is below
        ``dist_thresh_m``, and
      * the along-axis gap between them is at most ``max_axial_gap_m``
        (a hard cap to prevent two distant collinear hallways from being
        glued into one line that walks through walls).
    """
    work = [Segment(s.start.copy(), s.end.copy(), s.confidence,
                    list(s.source_tags), s.merged_count) for s in segments]
    for _ in range(max_iters):
        n = len(work)
        parent = list(range(n))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(i, j):
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj

        merged_any = False
        for i, j in _candidate_pairs(work, n_bins=n_bins):
            ang = segments_angle_deg(work[i], work[j])
            if ang > angle_thresh_deg:
                continue
            perp = perp_line_separation(work[i], work[j])
            if perp > dist_thresh_m:
                continue
            gap = axial_gap(work[i], work[j])
            if gap > max_axial_gap_m:
                continue
            union(i, j)
            merged_any = True

        # Build merged result via reduction within each group.
        groups: dict[int, list[int]] = defaultdict(list)
        for k in range(n):
            groups[find(k)].append(k)
        new_work: list[Segment] = []
        for idxs in groups.values():
            if len(idxs) == 1:
                new_work.append(work[idxs[0]])
                continue
            acc = work[idxs[0]]
            for k in idxs[1:]:
                acc = _merge_two(acc, work[k])
            new_work.append(acc)
        work = new_work
        if not merged_any:
            break
    return work


# ---------------------------------------------------------------------------
# Intersection counting & ranking
# ---------------------------------------------------------------------------

@dataclass
class RankedSegment:
    segment: Segment
    intersection_count: int
    crossing_points: list[np.ndarray]
    importance: float


def rank_segments(segments: Sequence[Segment],
                  cross_dist_thresh_m: float = 0.5,
                  cross_angle_min_deg: float = 10.0
                  ) -> list[RankedSegment]:
    """Score survivors by length * log(1 + crossings) * mean_confidence."""
    n = len(segments)
    crossings: list[list[np.ndarray]] = [[] for _ in range(n)]
    counts = [0] * n
    for i in range(n):
        for j in range(i + 1, n):
            ang = segments_angle_deg(segments[i], segments[j])
            if ang < cross_angle_min_deg:
                continue
            d, p_i, p_j = segment_segment_distance(
                segments[i].start, segments[i].end,
                segments[j].start, segments[j].end,
            )
            if d > cross_dist_thresh_m:
                continue
            mid = 0.5 * (p_i + p_j)
            crossings[i].append(mid)
            crossings[j].append(mid)
            counts[i] += 1
            counts[j] += 1
    out: list[RankedSegment] = []
    for s, c, pts in zip(segments, counts, crossings):
        importance = s.length * float(np.log1p(c)) * max(s.confidence, 0.0)
        out.append(RankedSegment(
            segment=s,
            intersection_count=c,
            crossing_points=pts,
            importance=importance,
        ))
    out.sort(key=lambda r: r.importance, reverse=True)
    return out


# ---------------------------------------------------------------------------
# Planar-graph extraction
# ---------------------------------------------------------------------------

@dataclass
class GraphNode:
    id: int
    point: np.ndarray
    edges: list[int] = field(default_factory=list)


@dataclass
class GraphEdge:
    id: int
    segment_index: int            # index into the input ranked list
    node_ids: list[int]           # ordered nodes along the segment


@dataclass
class PathwayGraph:
    nodes: list[GraphNode]
    edges: list[GraphEdge]


def build_pathway_graph(ranked: Sequence[RankedSegment],
                        node_cluster_radius: float = 0.75
                        ) -> PathwayGraph:
    """Cluster crossing points into nodes; carry edges along each segment.

    Each segment's start, end, and crossing points become candidate nodes.
    Nodes within ``node_cluster_radius`` of each other merge to a single node
    (centroid). Each segment becomes an edge whose ``node_ids`` are the
    chronologically (along-segment-parameter) ordered node ids it touches.
    """
    # Gather all candidate node points with backrefs.
    pts: list[np.ndarray] = []
    backrefs: list[list[tuple[int, float]]] = []  # parallel: [(seg_idx, t), ...]

    for seg_idx, rs in enumerate(ranked):
        s = rs.segment
        line_dir = s.direction
        for p in [s.start, s.end] + list(rs.crossing_points):
            t = float((p - s.start) @ line_dir)
            backrefs.append([(seg_idx, t)])
            pts.append(p)

    if not pts:
        return PathwayGraph(nodes=[], edges=[])

    pts_arr = np.stack(pts, axis=0)

    # Single-link cluster within node_cluster_radius via cKDTree.
    from scipy.spatial import cKDTree
    tree = cKDTree(pts_arr)
    pairs = tree.query_pairs(r=node_cluster_radius)

    n = len(pts)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    for i, j in pairs:
        union(i, j)

    # Build nodes (centroid per cluster).
    cluster_to_pts: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        cluster_to_pts[find(i)].append(i)
    cluster_to_node_id: dict[int, int] = {}
    nodes: list[GraphNode] = []
    for cid, members in cluster_to_pts.items():
        node_id = len(nodes)
        cluster_to_node_id[cid] = node_id
        centroid = pts_arr[members].mean(axis=0)
        nodes.append(GraphNode(id=node_id, point=centroid))

    # For each segment, collect (t, node_id) for every contributing point and
    # sort along-segment to form an ordered edge.
    seg_to_entries: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for global_idx, refs in enumerate(backrefs):
        node_id = cluster_to_node_id[find(global_idx)]
        for seg_idx, t in refs:
            seg_to_entries[seg_idx].append((t, node_id))

    edges: list[GraphEdge] = []
    for seg_idx, entries in seg_to_entries.items():
        entries.sort(key=lambda x: x[0])
        # De-duplicate consecutive duplicates.
        ordered_nodes: list[int] = []
        for _, nid in entries:
            if not ordered_nodes or ordered_nodes[-1] != nid:
                ordered_nodes.append(nid)
        if len(ordered_nodes) < 2:
            continue
        eid = len(edges)
        edges.append(GraphEdge(id=eid, segment_index=seg_idx,
                               node_ids=ordered_nodes))
        for nid in ordered_nodes:
            nodes[nid].edges.append(eid)

    return PathwayGraph(nodes=nodes, edges=edges)
