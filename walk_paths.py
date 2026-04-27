"""Walked-trajectory corridors derived from camera centers.

Treats the sequence of keyframe camera centers as the highest-confidence
corridor source: a person physically traversed it. Steps:

  1. Order keyframes by id, project to horizontal plane.
  2. Compute the heading turn at each interior keyframe; split the trajectory
     wherever ``|turn| > turn_threshold_deg``.
  3. For each contiguous segment, fit a single straight line via Total Least
     Squares (PCA on the 2D points, then lift Z back from the segment mean).
  4. Also keep the simplified polyline (Ramer-Douglas-Peucker, eps=0.15 m)
     for visualization layers.
  5. Optional refinement: extend each straight segment outward by what the
     forward-facing rays "saw" past the segment endpoints.

Outputs are :class:`WalkedCorridor` records ready to feed the dedup pool with
high confidence (~0.95).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .build_corridor_rays import CorridorRay
from .cube_camera import CubeFaceCamera, keyframe_centers


@dataclass
class WalkedCorridor:
    """A straight-fit segment derived from a contiguous run of keyframes."""

    kf_ids: list[int]                      # keyframe ids in this corridor
    centers_3d: np.ndarray                 # (K, 3) raw centers (debug / polyline)
    polyline_3d: np.ndarray                # (M, 3) RDP-simplified polyline
    start: np.ndarray                      # (3,) straight-line endpoint A
    end: np.ndarray                        # (3,) straight-line endpoint B
    fit_rms_m: float                       # RMS distance of centers to line
    extended_start: bool = False           # True if start was extended by sight
    extended_end: bool = False             # True if end was extended by sight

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


# ---------------------------------------------------------------------------
# Trajectory segmentation by curvature
# ---------------------------------------------------------------------------

def _horizontal_unit(v: np.ndarray, up: np.ndarray) -> np.ndarray | None:
    horiz = v - (v @ up) * up
    n = float(np.linalg.norm(horiz))
    if n < 1e-6:
        return None
    return horiz / n


def detect_turn_kfs(faces: Sequence[CubeFaceCamera],
                    up_axis: np.ndarray = np.array([0.0, 0.0, 1.0]),
                    window_m: float = 2.0,
                    turn_window_deg: float = 60.0,
                    min_step_m: float = 0.05,
                    instant_turn_deg: float = 30.0,
                    ) -> set[int]:
    """Identify keyframes that lie *inside* a turn, so they can be excluded
    from straight-walk fits.

    For each kf we compute the absolute heading change between consecutive
    horizontal step directions. We then use a sliding window of arc length
    ``\u00b1window_m`` and sum the heading changes inside it: if the sum
    exceeds ``turn_window_deg`` the kf is in a turn region. Sudden turns
    (single step exceeding ``instant_turn_deg``) are also flagged. Stationary
    kfs (step shorter than ``min_step_m``) are not flagged.
    """
    centers_by_kf = keyframe_centers(faces)
    kf_ids = sorted(centers_by_kf.keys())
    if len(kf_ids) < 3:
        return set()
    centers = np.stack([centers_by_kf[k] for k in kf_ids], axis=0)

    # Per-step horizontal direction & arc length.
    steps = centers[1:] - centers[:-1]
    step_lens = np.linalg.norm(steps, axis=1)
    horiz = steps - (steps @ up_axis)[:, None] * up_axis
    horiz_n = np.linalg.norm(horiz, axis=1)
    valid = horiz_n > 1e-6
    horiz_dir = np.zeros_like(horiz)
    horiz_dir[valid] = horiz[valid] / horiz_n[valid, None]

    # Heading change attributed to kf i (i in [1..N-2]) is the angle between
    # step (i-1 -> i) and step (i -> i+1).
    angles = np.zeros(len(kf_ids))  # degrees
    for i in range(1, len(kf_ids) - 1):
        if not (valid[i - 1] and valid[i] and step_lens[i - 1] >= min_step_m
                and step_lens[i] >= min_step_m):
            continue
        cos = float(np.clip(horiz_dir[i - 1] @ horiz_dir[i], -1.0, 1.0))
        angles[i] = float(np.degrees(np.arccos(cos)))

    # Arc length up to each kf.
    cum_path = np.concatenate([[0.0], np.cumsum(step_lens)])

    turn_kfs: set[int] = set()
    for i, k in enumerate(kf_ids):
        # Instantaneous turn check.
        if angles[i] >= instant_turn_deg:
            turn_kfs.add(k)
            continue
        # Windowed cumulative heading change.
        lo = cum_path[i] - window_m
        hi = cum_path[i] + window_m
        mask = (cum_path >= lo) & (cum_path <= hi)
        if float(angles[mask].sum()) >= turn_window_deg:
            turn_kfs.add(k)
    return turn_kfs


def segment_trajectory(faces: Sequence[CubeFaceCamera],
                       turn_threshold_deg: float = 30.0,
                       up_axis: np.ndarray = np.array([0.0, 0.0, 1.0]),
                       min_step_m: float = 0.05,
                       min_segment_kfs: int = 3,
                       turn_window_m: float = 2.0,
                       turn_window_deg: float = 60.0,
                       ) -> tuple[list[list[int]], set[int]]:
    """Return ``(runs, turn_kfs)``.

    ``runs`` are lists of contiguous *non-turn* keyframe ids. ``turn_kfs`` is
    the set of keyframes the algorithm decided lie inside a turning region;
    these are excluded from straight walks (a person physically curves around
    a corner, so cameras taken there don't sit on either of the two
    intersecting straight corridors).
    """
    centers_by_kf = keyframe_centers(faces)
    kf_ids = sorted(centers_by_kf.keys())
    if len(kf_ids) < 2:
        return [kf_ids[:]], set()

    turn_kfs = detect_turn_kfs(
        faces,
        up_axis=up_axis,
        window_m=turn_window_m,
        turn_window_deg=turn_window_deg,
        min_step_m=min_step_m,
        instant_turn_deg=turn_threshold_deg,
    )

    # Build runs of contiguous non-turn kfs.
    runs: list[list[int]] = []
    cur: list[int] = []
    for k in kf_ids:
        if k in turn_kfs:
            if len(cur) >= min_segment_kfs:
                runs.append(cur)
            cur = []
        else:
            cur.append(k)
    if len(cur) >= min_segment_kfs:
        runs.append(cur)
    return runs, turn_kfs


# ---------------------------------------------------------------------------
# Straight-line fit (TLS / PCA in 3D)
# ---------------------------------------------------------------------------

def _fit_line_tls(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Total-least-squares 3D line fit. Returns (origin, dir, rms)."""
    centroid = points.mean(axis=0)
    centered = points - centroid
    # Principal direction = first eigenvector of covariance.
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    direction = vt[0]
    direction = direction / np.linalg.norm(direction)
    # RMS residual: distance from each point to the line.
    proj = centered @ direction
    closest = proj[:, None] * direction[None, :]
    resid = centered - closest
    rms = float(np.sqrt(np.mean(np.sum(resid ** 2, axis=1))))
    return centroid, direction, rms


def _project_endpoints(points: np.ndarray, origin: np.ndarray, direction: np.ndarray
                       ) -> tuple[np.ndarray, np.ndarray]:
    ts = (points - origin) @ direction
    t_lo, t_hi = float(ts.min()), float(ts.max())
    return origin + t_lo * direction, origin + t_hi * direction


# ---------------------------------------------------------------------------
# RDP polyline simplification
# ---------------------------------------------------------------------------

def _rdp(points: np.ndarray, epsilon: float) -> np.ndarray:
    """Ramer-Douglas-Peucker simplification in 3D."""
    if len(points) < 3:
        return points.copy()
    start = points[0]
    end = points[-1]
    line = end - start
    line_n = float(np.linalg.norm(line))
    if line_n < 1e-9:
        # Collapsed -> all points coincident; keep just the endpoint pair.
        return np.stack([start, end], axis=0)
    line_dir = line / line_n
    # Perpendicular distance of every interior point to the chord.
    rel = points - start
    proj = rel @ line_dir
    perp = rel - proj[:, None] * line_dir[None, :]
    dist = np.linalg.norm(perp, axis=1)
    idx = int(np.argmax(dist))
    if dist[idx] > epsilon:
        left = _rdp(points[: idx + 1], epsilon)
        right = _rdp(points[idx:], epsilon)
        return np.concatenate([left[:-1], right], axis=0)
    return np.stack([start, end], axis=0)


# ---------------------------------------------------------------------------
# End-to-end builder
# ---------------------------------------------------------------------------

def build_walked_corridors(faces: Sequence[CubeFaceCamera],
                           turn_threshold_deg: float = 30.0,
                           rdp_epsilon_m: float = 0.15,
                           min_segment_kfs: int = 3,
                           max_chord_perp_m: float = 0.6,
                           min_split_length_m: float = 2.0,
                           turn_window_m: float = 2.0,
                           turn_window_deg: float = 60.0,
                           ) -> tuple[list[WalkedCorridor], set[int]]:
    """Build straight walked corridors from camera centers.

    Three-stage segmentation:
      1. Detect *turn regions*: any kf whose neighborhood within
         ``\u00b1turn_window_m`` of arc length accumulates more than
         ``turn_window_deg`` of heading change is in a turn. These are
         excluded from straight walks (the human curved through them).
      2. Group contiguous non-turn kfs into runs.
      3. As a backstop, recursively bisect any remaining run if a kf lies
         more than ``max_chord_perp_m`` from the chord (start->end straight
         line). Catches stragglers that the turn detector missed.

    Returns ``(walks, turn_kfs)``. ``turn_kfs`` is exposed for QA so the
    caller can colour the actual corner cameras differently.
    """
    centers_by_kf = keyframe_centers(faces)
    runs, turn_kfs = segment_trajectory(
        faces,
        turn_threshold_deg=turn_threshold_deg,
        min_segment_kfs=min_segment_kfs,
        turn_window_m=turn_window_m,
        turn_window_deg=turn_window_deg,
    )

    # Recursive chord-perp subdivision (RDP-on-trajectory).
    def _chord_perp(pts: np.ndarray) -> np.ndarray:
        chord = pts[-1] - pts[0]
        n = float(np.linalg.norm(chord))
        if n < 1e-9:
            return np.linalg.norm(pts - pts[0], axis=1)
        u = chord / n
        rel = pts - pts[0]
        proj = rel @ u
        perp = rel - proj[:, None] * u[None, :]
        return np.linalg.norm(perp, axis=1)

    def _split(run: list[int]) -> list[list[int]]:
        if len(run) < max(min_segment_kfs * 2, 4):
            return [run]
        pts = np.stack([centers_by_kf[k] for k in run], axis=0)
        dist = _chord_perp(pts)
        i = int(np.argmax(dist))
        if dist[i] <= max_chord_perp_m:
            return [run]
        # Reject splits that would leave a stub on either side.
        if i < min_segment_kfs or i > len(run) - min_segment_kfs:
            return [run]
        left_pts, right_pts = pts[: i + 1], pts[i:]
        left_len = float(np.linalg.norm(left_pts[-1] - left_pts[0]))
        right_len = float(np.linalg.norm(right_pts[-1] - right_pts[0]))
        if left_len < min_split_length_m or right_len < min_split_length_m:
            return [run]
        # Share the split kf so adjacent walks join visually.
        return _split(run[: i + 1]) + _split(run[i:])

    refined: list[list[int]] = []
    for run in runs:
        refined.extend(_split(run))

    out: list[WalkedCorridor] = []
    for run in refined:
        pts = np.stack([centers_by_kf[k] for k in run], axis=0)
        if len(pts) < 2:
            continue
        # Direction comes from TLS so it averages out tracking noise; the
        # endpoints, however, are anchored at the *real* camera centers of the
        # boundary keyframes so adjacent walks meet exactly at corner cameras.
        _, direction, rms = _fit_line_tls(pts)
        # Sign the direction so 'start' really is at the first kf.
        if float((pts[-1] - pts[0]) @ direction) < 0:
            direction = -direction
        a = pts[0].copy()
        b = pts[-1].copy()
        polyline = _rdp(pts, rdp_epsilon_m)
        out.append(WalkedCorridor(
            kf_ids=list(run),
            centers_3d=pts,
            polyline_3d=polyline,
            start=a,
            end=b,
            fit_rms_m=rms,
        ))
    return out, turn_kfs


# ---------------------------------------------------------------------------
# Snap rays to walked corridors & extend walks by sight
# ---------------------------------------------------------------------------

def _project_point_onto_line(p: np.ndarray, origin: np.ndarray,
                             direction: np.ndarray) -> tuple[float, np.ndarray]:
    t = float((p - origin) @ direction)
    return t, origin + t * direction


def snap_rays_to_walks(corridor_rays: list[CorridorRay],
                       walks: list[WalkedCorridor],
                       snap_angle_deg: float = 15.0,
                       snap_dist_m: float = 1.0,
                       origin_extent_pad_m: float = 2.0,
                       ) -> tuple[list[CorridorRay], int]:
    """Reproject corridor rays onto a nearby walked corridor's line.

    Snap criterion (all must hold):
      - ray direction is within ``snap_angle_deg`` of the walk's direction
        (sign-agnostic via ``abs(cos)``);
      - the **ray origin** (the camera, which is on or near the walk) lies
        within ``snap_dist_m`` of the walk's infinite line;
      - the ray-origin projection falls within the walk's extent extended by
        ``origin_extent_pad_m`` on each side (catches rays cast right at the
        ends of a walked segment).

    When snapping, both the origin and the endpoint are projected
    perpendicularly onto the walk's infinite line. This means the snapped
    segment's length matches the *along-walk* component of the original ray
    (not the original 3D length), so an off-axis ray that "sees" 5 m down the
    corridor produces a 5 m snapped segment along the corridor.

    Returns ``(snapped_rays, n_snapped)``.
    """
    if not walks:
        return list(corridor_rays), 0
    cos_thresh = float(np.cos(np.deg2rad(snap_angle_deg)))
    snapped: list[CorridorRay] = []
    n_snapped = 0
    for ray in corridor_rays:
        best: WalkedCorridor | None = None
        best_score = -np.inf
        for w in walks:
            cos = abs(float(ray.direction @ w.direction))
            if cos < cos_thresh:
                continue
            # Distance from the camera (ray origin) to the walk's infinite line.
            t_o, foot_o = _project_point_onto_line(ray.origin, w.start, w.direction)
            d = float(np.linalg.norm(ray.origin - foot_o))
            if d > snap_dist_m:
                continue
            # Origin must project onto/near the walk extent (forgive the ends).
            if t_o < -origin_extent_pad_m or t_o > w.length + origin_extent_pad_m:
                continue
            # Score: prefer aligned and close.
            score = cos / max(d, 1e-3)
            if score > best_score:
                best_score = score
                best = w
        if best is None:
            snapped.append(ray)
            continue
        # Project both endpoints onto the walk line.
        t_o, new_origin = _project_point_onto_line(ray.origin, best.start, best.direction)
        t_e, new_endpoint = _project_point_onto_line(ray.endpoint, best.start, best.direction)
        new_dir = best.direction.copy()
        if t_e < t_o:
            new_dir = -new_dir
        new_length = float(abs(t_e - t_o))
        # Drop snapped rays that collapse to ~0 length (origin and endpoint
        # both perpendicular to walk dir): they carry no along-corridor info.
        if new_length < 0.5:
            snapped.append(ray)
            continue
        snapped.append(CorridorRay(
            kf_id=ray.kf_id,
            face_name=ray.face_name,
            fan_index=ray.fan_index,
            yaw_offset_deg=ray.yaw_offset_deg,
            origin=new_origin,
            direction=new_dir,
            endpoint=new_endpoint,
            length=new_length,
            depth_source=ray.depth_source,
            depth_confidence=ray.depth_confidence,
        ))
        n_snapped += 1
    return snapped, n_snapped


def extend_walks_by_sight(walks: list[WalkedCorridor],
                          corridor_rays: list[CorridorRay],
                          snap_angle_deg: float = 15.0,
                          endpoint_radius_m: float = 2.0
                          ) -> int:
    """Extend each walk's endpoints outward to the farthest aligned ray hit.

    For each endpoint (start, end) of a walk: collect rays whose origin is
    within ``endpoint_radius_m`` AND whose direction is within
    ``snap_angle_deg`` of the walk direction (with the appropriate sign for
    that endpoint). Project the ray endpoints onto the walk line; if any
    projection lies *beyond* the current endpoint along the outward direction,
    move the endpoint there.

    Returns the number of endpoints that were extended.
    """
    if not walks or not corridor_rays:
        return 0
    cos_thresh = float(np.cos(np.deg2rad(snap_angle_deg)))
    n_extended = 0
    for w in walks:
        # Treat each end independently. "Outward" at start is -direction.
        for end_label in ("start", "end"):
            anchor = w.start if end_label == "start" else w.end
            outward = (-w.direction) if end_label == "start" else w.direction
            best_t = float((anchor - w.start) @ w.direction)  # signed param along w
            current_t = best_t
            for ray in corridor_rays:
                if float(np.linalg.norm(ray.origin - anchor)) > endpoint_radius_m:
                    continue
                # Direction must align with outward.
                if float(ray.direction @ outward) < cos_thresh:
                    continue
                t_proj, _ = _project_point_onto_line(ray.endpoint, w.start, w.direction)
                if end_label == "start" and t_proj < best_t:
                    best_t = t_proj
                elif end_label == "end" and t_proj > best_t:
                    best_t = t_proj
            if best_t != current_t:
                new_pt = w.start + best_t * w.direction
                if end_label == "start":
                    w.start = new_pt
                    w.extended_start = True
                else:
                    w.end = new_pt
                    w.extended_end = True
                n_extended += 1
    return n_extended
