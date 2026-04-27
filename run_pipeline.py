"""End-to-end CLI driver for the label-geolocation pipeline.

Example
-------
    python -m label_geolocation.run_pipeline \
        --sparse-dir   E:/Data/Google_PoC/google_3-20-2026/VSLAM/vid_09/spheresfm_vslam/cube/gis_model/sparse/0 \
        --images-dir   E:/Data/Google_PoC/google_3-20-2026/VSLAM/vid_09/spheresfm_vslam/cube/dense/images \
        --gis-metadata E:/Data/Google_PoC/google_3-20-2026/VSLAM/vid_09/spheresfm_vslam/cube/gis_model/transform_metadata.json \
        --vslam-db     E:/Data/Google_PoC/google_3-20-2026/VSLAM/vid_09/vid_009.db \
        --mvs-depth-dir E:/Data/Google_PoC/google_3-20-2026/VSLAM/vid_09/spheresfm_vslam/cube/dense/stereo/depth_maps \
        --out-dir      ./label_geolocation_out \
        --smoke-label "Gravity Hill"

Phase skip flags allow re-running only later steps using cached intermediates
(``observations.npz`` / ``labels.npz`` / ``corridor.npz``).
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

from .build_corridor_rays import CorridorRay, build_corridor_rays
from .cube_camera import CubeFaceCamera, load_cube_cameras
from .depth_backend import (DenseCloudBackend, DepthCascade, MeshBackend,
                            MonocularDepthBackend, MvsDepthBackend,
                            load_dense_points_from_db)
from .detect_labels import (CanonicalLabel, EasyOcrLabelDetector,
                            LabelObservation, PaddleLabelDetector,
                            build_observations, cluster_observations)
from .gis_export import (load_gis_frame, write_lines_geojson,
                         write_lines_shapefile, write_points_geojson,
                         write_points_shapefile)
from .heading import estimate_headings
from .pathway_builder import (RankedSegment, Segment, build_pathway_graph,
                              dedupe_segments, rank_segments)
from .network_metrics import compute_metrics, reweight_ranked
from .qa_pathways import plot_topdown
from .walk_paths import (build_walked_corridors, extend_walks_by_sight,
                         snap_rays_to_walks)


# ---------------------------------------------------------------------------
# Pickled cache helpers (we use pickle, not parquet, for max simplicity)
# ---------------------------------------------------------------------------

def _save(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def _load(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__,
    )
    p.add_argument("--sparse-dir", required=True,
                   help="COLMAP sparse model dir (cameras/images.bin).")
    p.add_argument("--images-dir", required=True,
                   help="Cube-face image directory.")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--gis-metadata", default=None,
                   help="transform_metadata.json with 'centroid' for WGS84 export.")
    p.add_argument("--vslam-db", default=None,
                   help="stella_vslam DB containing dense_points (KD-tree tier).")
    p.add_argument("--mesh-path", default=None,
                   help="Triangle mesh (PLY/OBJ) for primary depth tier.")
    p.add_argument("--mvs-depth-dir", default=None,
                   help="COLMAP dense/stereo/depth_maps dir (MVS tier).")
    p.add_argument("--mvs-min-depth", type=float, default=0.5,
                   help="Reject MVS depths below this (meters); falls through "
                        "to next tier. Bumps from 0.1 m to filter wall-noise.")
    p.add_argument("--use-mono", action="store_true",
                   help="Enable monocular Depth-Anything tier (heavy).")
    p.add_argument("--ocr-backend", choices=["easyocr", "paddleocr"],
                   default="easyocr",
                   help="Which OCR engine to run for label detection.")
    # Phase toggles
    p.add_argument("--skip-detect", action="store_true",
                   help="Reuse cached detections from out-dir.")
    p.add_argument("--skip-corridor", action="store_true")
    p.add_argument("--smoke-label", action="append", default=None,
                   help="Label text(s) that MUST be found (logical AND). "
                        "Repeat the flag to require multiple labels.")
    p.add_argument("--smoke-similarity", type=float, default=0.8)
    p.add_argument("--max-detect-images", type=int, default=None,
                   help="Limit OCR to first N images (for fast iteration).")
    # Hyperparameters
    p.add_argument("--angle-thresh-deg", type=float, default=8.0,
                   help="Two segments collapse if their angle is below this.")
    p.add_argument("--dist-thresh-m", type=float, default=0.9,
                   help="Two parallel segments collapse within this perpendicular "
                        "distance. Default ~3 ft = min hallway width.")
    p.add_argument("--max-axial-gap-m", type=float, default=6.0,
                   help="Hard cap on along-axis gap allowed when merging two "
                        "collinear segments. Prevents drawing a single line "
                        "through walls between distant collinear hallways.")
    p.add_argument("--cross-dist-thresh-m", type=float, default=0.9)
    p.add_argument("--cross-angle-min-deg", type=float, default=10.0)
    p.add_argument("--node-cluster-radius", type=float, default=0.9)
    p.add_argument("--min-corridor-length", type=float, default=3.0)
    p.add_argument("--max-distance", type=float, default=25.0)
    p.add_argument("--text-cluster-distance", type=float, default=1.5)
    p.add_argument("--text-similarity", type=float, default=0.8)
    # Walked-trajectory corridor knobs.
    p.add_argument("--walk-turn-deg", type=float, default=30.0,
                   help="Instantaneous heading change (deg between two "
                        "consecutive steps) that flags a kf as a corner.")
    p.add_argument("--walk-turn-window-m", type=float, default=2.0,
                   help="Sliding-window arc length (m) over which we sum "
                        "heading changes to detect a *gradual* turn.")
    p.add_argument("--walk-turn-window-deg", type=float, default=60.0,
                   help="If the windowed heading-change sum at a kf exceeds "
                        "this, that kf is in a turn region and excluded "
                        "from straight walks. ~60deg over 2m matches a "
                        "clean 90deg hallway corner walked smoothly.")
    p.add_argument("--walk-min-kfs", type=int, default=3,
                   help="Minimum keyframes per walked-corridor segment.")
    p.add_argument("--walk-max-chord-perp", type=float, default=0.6,
                   help="Recursively bisect a walk if any keyframe lies more "
                        "than this perpendicular distance from the chord "
                        "(start-to-end straight line). Catches gradual curves "
                        "that don't trip the instantaneous turn threshold.")
    p.add_argument("--walk-min-split-length", type=float, default=2.0,
                   help="Don't subdivide a walk if either side would be "
                        "shorter than this.")
    p.add_argument("--walk-confidence", type=float, default=0.95,
                   help="Confidence to attach to walked-corridor segments.")
    p.add_argument("--snap-angle-deg", type=float, default=15.0,
                   help="Max angle between a ray and a walked corridor for snapping.")
    p.add_argument("--snap-dist-m", type=float, default=1.0,
                   help="Max distance from ray midpoint to walked corridor for snapping.")
    p.add_argument("--no-walk-snap", action="store_true",
                   help="Disable snapping rays onto walked corridors.")
    p.add_argument("--no-walk-extend", action="store_true",
                   help="Disable extending walked corridors by sight.")
    # Space-syntax (network) metrics.
    p.add_argument("--no-space-syntax", action="store_true",
                   help="Disable integration / DP-degree reweighting of "
                        "the ranked pathway list.")
    p.add_argument("--integration-alpha", type=float, default=1.0,
                   help="Exponent on integration in the rank multiplier. "
                        "0 disables it, >1 amplifies central corridors.")
    p.add_argument("--dp-beta", type=float, default=0.5,
                   help="Exponent on log(1+DP-degree) in rank multiplier.")
    p.add_argument("--gt-walk", action="append", default=None,
                   help="QA ground-truth walked path as 'kf_a,kf_b'. "
                        "Repeat the flag to add multiple. Drawn in magenta "
                        "on the QA top-down for visual comparison.")
    return p.parse_args()


def build_cascade(args, faces: list[CubeFaceCamera]) -> DepthCascade:
    mesh = dense = mvs = mono = None
    if args.mesh_path:
        print(f"[depth] loading mesh: {args.mesh_path}")
        mesh = MeshBackend(args.mesh_path)
    if args.vslam_db:
        print(f"[depth] loading dense points: {args.vslam_db}")
        pts = load_dense_points_from_db(args.vslam_db)
        print(f"[depth]   {len(pts):,} dense points")
        dense = DenseCloudBackend(pts)
    if args.mvs_depth_dir:
        print(f"[depth] MVS depth dir: {args.mvs_depth_dir} (min_depth={args.mvs_min_depth} m)")
        mvs = MvsDepthBackend(args.mvs_depth_dir, min_depth=args.mvs_min_depth)
    if args.use_mono:
        print("[depth] enabling monocular Depth-Anything tier")
        mono = MonocularDepthBackend(args.images_dir, mvs_backend=mvs)
    if not any([mesh, dense, mvs, mono]):
        print("[depth] WARNING: no depth backend configured; rays will not "
              "terminate. Provide --mesh-path / --vslam-db / --mvs-depth-dir.")
    return DepthCascade(mesh=mesh, dense=dense, mvs=mvs, mono=mono,
                        max_distance=args.max_distance)


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = out_dir / "_cache"

    # ------ Load cube cameras ----------------------------------------------
    print(f"[load] sparse model: {args.sparse_dir}")
    faces, by_kf = load_cube_cameras(args.sparse_dir)
    print(f"[load]   {len(faces)} cube faces over {len(by_kf)} keyframes")
    faces_by_name = {f.name: f for f in faces}

    cascade = build_cascade(args, faces)

    # ------ Phase 3: detection + observations ------------------------------
    obs_path = cache / "observations.pkl"
    labels_path = cache / "labels.pkl"
    if args.skip_detect and obs_path.exists() and labels_path.exists():
        print("[phase3] loading cached observations & labels")
        observations: list[LabelObservation] = _load(obs_path)
        labels: list[CanonicalLabel] = _load(labels_path)
    else:
        print(f"[phase3] running OCR backend: {args.ocr_backend}")
        if args.ocr_backend == "paddleocr":
            detector = PaddleLabelDetector()
        else:
            detector = EasyOcrLabelDetector()
        ocr_faces = faces if args.max_detect_images is None else faces[:args.max_detect_images]
        detections = detector.detect_many(ocr_faces, args.images_dir)
        print(f"[phase3]   {len(detections)} raw detections")
        observations = build_observations(
            detections, faces_by_name, cascade,
            max_distance=args.max_distance,
        )
        print(f"[phase3]   {len(observations)} terminated observations")
        labels = cluster_observations(
            observations,
            text_similarity_threshold=args.text_similarity,
            max_3d_distance=args.text_cluster_distance,
        )
        print(f"[phase3]   {len(labels)} canonical labels")
        _save(observations, obs_path)
        _save(labels, labels_path)

    # ------ Phase 4: corridor rays -----------------------------------------
    corridor_path = cache / "corridor.pkl"
    if args.skip_corridor and corridor_path.exists():
        corridor_rays: list[CorridorRay] = _load(corridor_path)
        print(f"[phase4] cached: {len(corridor_rays)} corridor rays")
    else:
        print("[phase4] estimating headings")
        headings = estimate_headings(faces)
        print("[phase4] casting corridor ray fans")
        corridor_rays = build_corridor_rays(
            by_kf, headings, cascade,
            min_corridor_length=args.min_corridor_length,
            max_corridor_length=args.max_distance,
        )
        print(f"[phase4]   {len(corridor_rays)} corridor rays")
        _save(corridor_rays, corridor_path)

    # ------ Phase 4b: walked-trajectory corridors ---------------------------
    print("[phase4b] segmenting walked trajectory")
    walks, turn_kfs = build_walked_corridors(
        faces,
        turn_threshold_deg=args.walk_turn_deg,
        min_segment_kfs=args.walk_min_kfs,
        max_chord_perp_m=args.walk_max_chord_perp,
        min_split_length_m=args.walk_min_split_length,
        turn_window_m=args.walk_turn_window_m,
        turn_window_deg=args.walk_turn_window_deg,
    )
    print(f"[phase4b]   {len(turn_kfs)} keyframes flagged as turn-region")
    print(f"[phase4b]   {len(walks)} walked corridors (lengths: "
          + ", ".join(f"{w.length:.1f}m" for w in walks[:8])
          + ("..." if len(walks) > 8 else "") + ")")
    if not args.no_walk_snap and walks:
        corridor_rays, n_snapped = snap_rays_to_walks(
            corridor_rays, walks,
            snap_angle_deg=args.snap_angle_deg,
            snap_dist_m=args.snap_dist_m,
        )
        print(f"[phase4b]   snapped {n_snapped}/{len(corridor_rays)} rays to walks")
    if not args.no_walk_extend and walks:
        n_ext = extend_walks_by_sight(
            walks, corridor_rays,
            snap_angle_deg=args.snap_angle_deg,
        )
        print(f"[phase4b]   extended {n_ext} walk endpoints by sight")

    # ------ Phase 5: unified rays -> dedup -> rank -> graph ----------------
    print("[phase5] building unified segment list")
    segments: list[Segment] = []
    for lbl in labels:
        c = lbl.canonical
        segments.append(Segment(
            start=c.ray_origin.copy(),
            end=c.hit_point.copy(),
            confidence=lbl.mean_confidence,
            source_tags=[f"label:{lbl.text}"],
        ))
    for r in corridor_rays:
        segments.append(Segment(
            start=r.origin.copy(),
            end=r.endpoint.copy(),
            confidence=r.depth_confidence,
            source_tags=[f"corridor:kf={r.kf_id}:fan={r.fan_index}"],
        ))
    for w in walks:
        segments.append(Segment(
            start=w.start.copy(),
            end=w.end.copy(),
            confidence=args.walk_confidence,
            source_tags=[f"walk:kfs={w.kf_ids[0]}-{w.kf_ids[-1]}"
                         + (":ext_s" if w.extended_start else "")
                         + (":ext_e" if w.extended_end else "")],
        ))
    print(f"[phase5]   {len(segments)} input segments")

    survivors = dedupe_segments(
        segments,
        angle_thresh_deg=args.angle_thresh_deg,
        dist_thresh_m=args.dist_thresh_m,
        max_axial_gap_m=args.max_axial_gap_m,
    )
    print(f"[phase5]   {len(survivors)} after dedup")

    ranked = rank_segments(
        survivors,
        cross_dist_thresh_m=args.cross_dist_thresh_m,
        cross_angle_min_deg=args.cross_angle_min_deg,
    )
    print(f"[phase5]   ranked. top importance: "
          f"{ranked[0].importance if ranked else 0.0:.3f}")

    graph = build_pathway_graph(ranked, node_cluster_radius=args.node_cluster_radius)
    print(f"[phase5]   graph: {len(graph.nodes)} nodes, {len(graph.edges)} edges")

    # ------ Phase 5b: space-syntax metrics ---------------------------------
    metrics = None
    if not args.no_space_syntax and graph.nodes:
        metrics = compute_metrics(graph, ranked)
        print(f"[phase5b] integration: max={max(metrics.integration.values(), default=0):.3f} "
              f"mean={float(np.mean(list(metrics.integration.values()) or [0])):.3f}")
        print(f"[phase5b] dp_degree:   max={max(metrics.dp_degree.values(), default=0):.0f} "
              f"mean={float(np.mean(list(metrics.dp_degree.values()) or [0])):.2f}")
        print(f"[phase5b] connectivity:max={max(metrics.connectivity.values(), default=0):.0f} "
              f"mean={float(np.mean(list(metrics.connectivity.values()) or [0])):.2f}")
        print(f"[phase5b] intelligibility: {metrics.intelligibility:.3f}  "
              f"({'legible' if metrics.intelligibility > 0.5 else 'low'})")
        ranked_old = ranked
        ranked = reweight_ranked(
            ranked, graph, metrics,
            integration_alpha=args.integration_alpha,
            dp_beta=args.dp_beta,
        )
        if ranked and ranked_old:
            print(f"[phase5b] reweighted. top importance: {ranked[0].importance:.3f} "
                  f"(was {ranked_old[0].importance:.3f})")

    # ------ Phase 6: GIS export --------------------------------------------
    if args.gis_metadata:
        print(f"[phase6] loading GIS frame: {args.gis_metadata}")
        gis = load_gis_frame(args.gis_metadata)

        # Pathways.
        path_lines_local = [np.stack([r.segment.start, r.segment.end], axis=0)
                            for r in ranked]
        path_lines_wgs = [gis.local_to_wgs84(line) for line in path_lines_local]
        path_props = [
            dict(
                length_m=r.segment.length,
                intersect=r.intersection_count,
                importance=r.importance,
                merged=r.segment.merged_count,
                conf=r.segment.confidence,
                source=";".join(r.segment.source_tags[:5]),
            )
            for r in ranked
        ]
        write_lines_geojson(out_dir / "pathways.geojson",
                            path_lines_wgs, path_props)
        write_lines_shapefile(out_dir / "pathways.shp",
                              path_lines_wgs, path_props)

        # Walked-trajectory polylines (separate visualization layer).
        if walks:
            walk_lines_local = [w.polyline_3d for w in walks]
            walk_lines_wgs = [gis.local_to_wgs84(line) for line in walk_lines_local]
            walk_props = [
                dict(
                    n_kfs=len(w.kf_ids),
                    kf_first=w.kf_ids[0],
                    kf_last=w.kf_ids[-1],
                    length_m=w.length,
                    fit_rms_m=w.fit_rms_m,
                    ext_start=int(w.extended_start),
                    ext_end=int(w.extended_end),
                )
                for w in walks
            ]
            write_lines_geojson(out_dir / "walked_corridors.geojson",
                                walk_lines_wgs, walk_props)
            write_lines_shapefile(out_dir / "walked_corridors.shp",
                                  walk_lines_wgs, walk_props)

        # Labels.
        if labels:
            pts_local = np.stack([l.hit_point for l in labels], axis=0)
            pts_wgs = gis.local_to_wgs84(pts_local)
            label_props = [
                dict(
                    text=l.text,
                    n_obs=l.n_observations,
                    conf=l.mean_confidence,
                    ray_len_m=l.canonical.ray_length,
                    src_image=l.canonical.face.name,
                    depth_src=l.canonical.depth_source,
                )
                for l in labels
            ]
            write_points_geojson(out_dir / "labels.geojson", pts_wgs, label_props)
            write_points_shapefile(out_dir / "labels.shp", pts_wgs, label_props)

        # Graph nodes (with space-syntax metrics, if computed).
        if graph.nodes:
            node_pts_local = np.stack([nd.point for nd in graph.nodes], axis=0)
            node_pts_wgs = gis.local_to_wgs84(node_pts_local)
            integ_max = (max(metrics.integration.values(), default=1.0)
                         if metrics is not None else 1.0) or 1.0
            node_props = []
            for nd in graph.nodes:
                p = {"node_id": int(nd.id)}
                if metrics is not None:
                    integ = metrics.integration.get(nd.id, 0.0)
                    p["integration"] = float(integ)
                    p["integ_norm"] = float(integ / integ_max)
                    p["dp_degree"] = float(metrics.dp_degree.get(nd.id, 0.0))
                    p["connectivity"] = float(metrics.connectivity.get(nd.id, 0.0))
                node_props.append(p)
            write_points_geojson(out_dir / "nodes.geojson",
                                 node_pts_wgs, node_props)
            write_points_shapefile(out_dir / "nodes.shp",
                                   node_pts_wgs, node_props)
            print(f"[phase6]   wrote {len(node_props)} nodes "
                  f"(metrics={'yes' if metrics is not None else 'no'})")
    else:
        print("[phase6] no --gis-metadata; skipping WGS84 export")

    # Local-frame JSON dump (always).
    summary = {
        "n_faces": len(faces),
        "n_keyframes": len(by_kf),
        "n_observations": len(observations),
        "n_labels": len(labels),
        "n_corridor_rays": len(corridor_rays),
        "n_walked_corridors": len(walks),
        "n_segments_in": len(segments),
        "n_segments_survivors": len(survivors),
        "n_graph_nodes": len(graph.nodes),
        "n_graph_edges": len(graph.edges),
    }
    if metrics is not None:
        summary["intelligibility"] = metrics.intelligibility
        summary["integration_max"] = float(max(metrics.integration.values(), default=0))
        summary["integration_mean"] = float(np.mean(list(metrics.integration.values()) or [0]))
        summary["dp_degree_max"] = float(max(metrics.dp_degree.values(), default=0))
        summary["dp_degree_mean"] = float(np.mean(list(metrics.dp_degree.values()) or [0]))
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # QA top-down.
    print("[phase6] writing QA top-down PNG")
    gt_walks: list[tuple[int, int]] = []
    for raw in (args.gt_walk or []):
        try:
            a, b = raw.split(",")
            gt_walks.append((int(a), int(b)))
        except Exception:
            print(f"[qa] could not parse --gt-walk '{raw}' (use 'kf_a,kf_b')")
    plot_topdown(
        out_dir / "qa_topdown.png",
        faces=faces,
        labels=labels,
        corridor_rays=corridor_rays,
        ranked=ranked,
        walks=walks,
        gt_walks=gt_walks,
        turn_kfs=turn_kfs,
    )

    # ------ Smoke test -----------------------------------------------------
    if args.smoke_label:
        from .detect_labels import _levenshtein_ratio, _normalize_text
        any_fail = False
        for target_raw in args.smoke_label:
            target = _normalize_text(target_raw)
            best = max(
                ((l, _levenshtein_ratio(_normalize_text(l.text), target))
                 for l in labels),
                key=lambda x: x[1],
                default=(None, 0.0),
            )
            lbl, ratio = best
            if lbl is None or ratio < args.smoke_similarity:
                print(f"[smoke] FAIL: '{target_raw}' not found "
                      f"(best ratio {ratio:.2f})")
                any_fail = True
            else:
                print(f"[smoke] OK: '{target_raw}' -> '{lbl.text}' "
                      f"(ratio {ratio:.2f}) at {lbl.hit_point.tolist()}, "
                      f"ray_len={lbl.canonical.ray_length:.2f} m")
        if any_fail:
            return 2

    print(f"[done] outputs in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
