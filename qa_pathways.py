"""Top-down and 3D QA visualisation of the label-geolocation pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from .build_corridor_rays import CorridorRay
from .cube_camera import CubeFaceCamera
from .detect_labels import CanonicalLabel
from .pathway_builder import RankedSegment
from .walk_paths import WalkedCorridor


def plot_topdown(out_path: str | Path,
                 faces: Sequence[CubeFaceCamera] | None,
                 labels: Sequence[CanonicalLabel] = (),
                 corridor_rays: Sequence[CorridorRay] = (),
                 ranked: Sequence[RankedSegment] = (),
                 walks: Sequence[WalkedCorridor] = (),
                 dense_points: np.ndarray | None = None,
                 gt_walks: Sequence[tuple[int, int]] = (),
                 turn_kfs: set[int] | None = None,
                 title: str = "Pathway QA (top-down)") -> None:
    """Save a PNG top-down (X-Y) overview of the pipeline outputs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 12))

    if dense_points is not None and len(dense_points):
        sub = dense_points[::max(1, len(dense_points) // 50000)]
        ax.scatter(sub[:, 0], sub[:, 1], s=0.2, c="lightgray", alpha=0.5,
                   label=f"dense points (subsampled, n={len(sub)})")

    if faces is not None:
        cs = np.stack([f.center for f in faces], axis=0)
        ax.scatter(cs[:, 0], cs[:, 1], s=4, c="black", label=f"camera centers (n={len(cs)})")
        # Highlight turn-region keyframes if provided.
        if turn_kfs:
            tcs = np.stack([f.center for f in faces if f.kf_id in turn_kfs], axis=0)
            if len(tcs):
                ax.scatter(tcs[:, 0], tcs[:, 1], s=18, facecolors="none",
                           edgecolors="red", linewidths=1.0,
                           label=f"turn kfs (n={len(turn_kfs)})")

    # Build a kf -> center lookup (mean of the cube faces sharing the kf id).
    kf_center: dict[int, np.ndarray] = {}
    if faces is not None:
        from collections import defaultdict
        bucket: dict[int, list[np.ndarray]] = defaultdict(list)
        for f in faces:
            bucket[f.kf_id].append(f.center)
        kf_center = {k: np.mean(v, axis=0) for k, v in bucket.items()}

    if gt_walks and kf_center:
        for i, (a, b) in enumerate(gt_walks):
            if a not in kf_center or b not in kf_center:
                print(f"[qa] GT walk skipped: kf {a} or {b} not in model")
                continue
            pa, pb = kf_center[a], kf_center[b]
            ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color="magenta",
                    linewidth=2.0, alpha=0.85, linestyle=":", zorder=5)
            ax.scatter([pa[0], pb[0]], [pa[1], pb[1]], s=40, marker="x",
                       c="magenta", zorder=6)
            mid = 0.5 * (pa + pb)
            length = float(np.linalg.norm(pa - pb))
            ax.annotate(f"GT{i}: {a}\u2194{b} ({length:.1f}m)",
                        (mid[0], mid[1]), fontsize=8, color="magenta",
                        ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white",
                                  ec="magenta", lw=0.7, alpha=0.9),
                        zorder=7)
        ax.plot([], [], color="magenta", linestyle=":", linewidth=2.0,
                label=f"ground-truth walks (n={len(gt_walks)})")

    if ranked:
        max_imp = max((r.importance for r in ranked), default=1.0) or 1.0
        for i, r in enumerate(ranked):
            s = r.segment
            w = 0.5 + 4.0 * (r.importance / max_imp)
            ax.plot([s.start[0], s.end[0]], [s.start[1], s.end[1]],
                    linewidth=w, color="tab:blue", alpha=0.7, zorder=8)
            # Place P# directly at the segment midpoint so it's obvious which
            # line each tag belongs to. High zorder + opaque box keeps it on
            # top of W#/GT/label annotations.
            mid = 0.5 * (s.start + s.end)
            ax.annotate(f"P{i}", (mid[0], mid[1]),
                        fontsize=9, color="white", weight="bold",
                        ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.25",
                                  fc="tab:blue", ec="white",
                                  lw=0.8, alpha=0.95),
                        zorder=20)
        ax.plot([], [], color="tab:blue", label=f"ranked pathways (n={len(ranked)})")

    if corridor_rays:
        for r in corridor_rays:
            ax.plot([r.origin[0], r.endpoint[0]], [r.origin[1], r.endpoint[1]],
                    linewidth=0.5, color="tab:green", alpha=0.4)
        ax.plot([], [], color="tab:green", label=f"corridor rays (n={len(corridor_rays)})")

    if walks:
        for i, w in enumerate(walks):
            poly = w.polyline_3d
            ax.plot(poly[:, 0], poly[:, 1], color="tab:orange", linewidth=1.5,
                    alpha=0.9, linestyle="--")
            ax.plot([w.start[0], w.end[0]], [w.start[1], w.end[1]],
                    color="tab:orange", linewidth=2.5, alpha=0.9)
            # Label each walk at its straight-line midpoint.
            wmid = 0.5 * (w.start + w.end)
            ax.annotate(f"W{i} (kf {w.kf_ids[0]}-{w.kf_ids[-1]}, "
                        f"{w.length:.1f}m, rms={w.fit_rms_m:.2f})",
                        (wmid[0], wmid[1]), fontsize=7, color="darkorange",
                        ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white",
                                  ec="tab:orange", lw=0.6, alpha=0.9))
        ax.plot([], [], color="tab:orange", label=f"walked corridors (n={len(walks)})")

    if labels:
        pts = np.stack([l.hit_point for l in labels], axis=0)
        ax.scatter(pts[:, 0], pts[:, 1], s=30, c="tab:red", marker="*",
                   label=f"labels (n={len(labels)})")
        for lbl, p in zip(labels, pts):
            ax.annotate(lbl.text, (p[0], p[1]), fontsize=7, color="tab:red",
                        xytext=(3, 3), textcoords="offset points")

    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("X (East, m local)")
    ax.set_ylabel("Y (North, m local)")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
