# spheresfm-walk-network

Reconstruct an indoor pathway / corridor network from a [SphereSfM](https://github.com/json87/SphereSfM)
cube-face COLMAP model plus depth-terminated camera rays.

The pipeline takes a GIS-registered sparse model (camera poses + intrinsics)
and optional MVS / mesh / monocular depth, and produces:

- **Walked corridors** &mdash; straight segments fitted to the human-walked
  trajectory, with corner regions automatically excluded so the geometry
  matches what was actually traversed.
- **Sight-line corridor rays** &mdash; forward-facing rays from each keyframe,
  terminated by a depth cascade (mesh &rarr; dense KD-tree &rarr; MVS
  &rarr; monocular Depth-Anything).
- **Geolocated labels** &mdash; OCR detections (EasyOCR or PaddleOCR) on the
  cube faces, clustered into canonical labels and projected to WGS84.
- **A ranked, deduped pathway graph** (nodes & edges) exported as GeoJSON +
  ESRI Shapefile.

## Quick start

```powershell
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$env:PYTHONIOENCODING      = "utf-8"

python -m label_geolocation.run_pipeline `
  --sparse-dir   path\to\spheresfm\gis_model\sparse\0 `
  --images-dir   path\to\spheresfm\dense\images `
  --gis-metadata path\to\spheresfm\gis_model\transform_metadata.json `
  --mvs-depth-dir path\to\spheresfm\dense\stereo\depth_maps `
  --mvs-min-depth 0.5 `
  --out-dir       .\out
```

Useful optional flags:

| Flag | Purpose |
| --- | --- |
| `--use-mono` | Enable Depth-Anything monocular fallback. |
| `--gt-walk A,B` | Add a magenta QA overlay between camera-centre(kf A) and (kf B). |
| `--smoke-label "Foo"` | Fail (exit 2) unless a label fuzzy-matches `Foo`. Repeat for AND. |
| `--walk-turn-window-m 2.0 --walk-turn-window-deg 60.0` | Tune turn-region detection. |
| `--dist-thresh-m 0.9` | Minimum hallway-width parallel-segment merge distance. |

Run `python -m label_geolocation.run_pipeline --help` for the full list.

## Modules

| File | Role |
| --- | --- |
| `colmap_io.py` | Single canonical reader for COLMAP `.bin` files. |
| `cube_camera.py` | Loads cube-face poses into ray-castable cameras. |
| `gis_export.py` | GeoJSON + Shapefile writers (POLYLINEZ, POINTZ). |
| `heading.py` | Per-keyframe travel direction estimate. |
| `depth_backend.py` | Mesh / dense / MVS / monocular depth cascade. |
| `detect_labels.py` | OCR + 3D back-projection + clustering. |
| `build_corridor_rays.py` | Forward fan rays terminated by depth. |
| `walk_paths.py` | Trajectory &rarr; turn-region detection &rarr; straight walks. |
| `pathway_builder.py` | Dedup, rank, build graph from segments. |
| `qa_pathways.py` | Top-down QA PNG. |
| `run_pipeline.py` | End-to-end CLI (with pickle cache for re-runs). |

## Outputs

Created under `--out-dir`:

- `labels.geojson` / `labels.shp` &mdash; canonical labels (text, conf, ray length, source image).
- `pathways.geojson` / `pathways.shp` &mdash; ranked corridor segments (length, intersection count, importance).
- `walked_corridors.geojson` / `walked_corridors.shp` &mdash; RDP-simplified human-walked polylines.
- `qa_topdown.png` &mdash; visual overview (cameras, walks, rays, ranked paths, labels, GT overlay).
- `summary.json` &mdash; counts of each output stage.
- `_cache/*.pkl` &mdash; pickle cache for `--skip-detect` / `--skip-corridor` re-runs.

## License

Apache-2.0 &mdash; see [LICENSE](LICENSE).
