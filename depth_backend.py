"""Depth backend cascade for ray termination.

Given a world-space ray ``(origin, dir)`` (and optionally the originating cube
face plus pixel coordinates, used by some tiers), return a hit point on the
nearest scene surface.

Tiers, tried in order, are:

  1. **Mesh** — Open3D RaycastingScene over a triangle mesh
     (typically Poisson reconstruction of ``dense_points``).
  2. **Dense KD-tree** — parametric march along the ray, querying a
     ``scipy.spatial.cKDTree`` over the dense_points cloud; first segment
     with >= K points within radius `r` counts as a wall hit.
  3. **MVS depth map** — sample the COLMAP `.photometric.bin` depth at the
     originating pixel and back-project. Requires the originating
     ``CubeFaceCamera`` and ``(u, v)``.
  4. **Monocular** — per-image affine-fit Depth-Anything depth used as
     last resort (low confidence).

Each backend returns a :class:`RayHit` carrying ``source`` and
``confidence`` so downstream ranking can weight contributions.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from .cube_camera import CubeFaceCamera


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass
class RayHit:
    point: np.ndarray         # (3,) world coords
    distance: float           # along-ray distance (>= 0)
    source: str               # 'mesh' | 'dense_kd' | 'mvs' | 'mono'
    confidence: float         # 0..1


SOURCE_CONFIDENCE = {
    "mesh": 1.0,
    "dense_kd": 0.8,
    "mvs": 0.6,
    "mono": 0.3,
}


# ===========================================================================
# Tier 1 — Mesh (Open3D)
# ===========================================================================

class MeshBackend:
    """Raycast a triangle mesh via Open3D's tensor RaycastingScene."""

    def __init__(self, mesh_path: str | Path):
        import open3d as o3d  # lazy
        self._o3d = o3d
        mesh = o3d.io.read_triangle_mesh(str(mesh_path))
        if len(mesh.triangles) == 0:
            raise ValueError(f"Mesh has no triangles: {mesh_path}")
        self._scene = o3d.t.geometry.RaycastingScene()
        t_mesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
        self._scene.add_triangles(t_mesh)

    def cast(self, origin: np.ndarray, direction: np.ndarray,
             max_distance: float = 50.0) -> Optional[RayHit]:
        o3d = self._o3d
        rays = o3d.core.Tensor(
            [[float(origin[0]), float(origin[1]), float(origin[2]),
              float(direction[0]), float(direction[1]), float(direction[2])]],
            dtype=o3d.core.Dtype.Float32,
        )
        result = self._scene.cast_rays(rays)
        t_hit = float(result["t_hit"].numpy()[0])
        if not np.isfinite(t_hit) or t_hit > max_distance or t_hit <= 0:
            return None
        point = origin + t_hit * direction
        return RayHit(point=point, distance=t_hit,
                      source="mesh", confidence=SOURCE_CONFIDENCE["mesh"])


# ===========================================================================
# Tier 2 — Dense point-cloud KD-tree march
# ===========================================================================

class DenseCloudBackend:
    """March along the ray and report the first dense-point hit."""

    def __init__(self, points: np.ndarray,
                 step: float = 0.05,
                 radius: float = 0.15,
                 min_neighbors: int = 5,
                 max_distance: float = 50.0):
        from scipy.spatial import cKDTree  # lazy
        self.tree = cKDTree(np.asarray(points, dtype=np.float64))
        self.step = float(step)
        self.radius = float(radius)
        self.min_neighbors = int(min_neighbors)
        self.max_distance = float(max_distance)

    def cast(self, origin: np.ndarray, direction: np.ndarray,
             max_distance: float | None = None) -> Optional[RayHit]:
        max_d = float(max_distance if max_distance is not None else self.max_distance)
        n_steps = int(max_d / self.step) + 1
        ts = np.arange(1, n_steps + 1) * self.step
        sample_pts = origin[None, :] + ts[:, None] * direction[None, :]
        # Batch radius query.
        counts = self.tree.query_ball_point(sample_pts, r=self.radius,
                                            return_length=True)
        for i, c in enumerate(counts):
            if c >= self.min_neighbors:
                t = float(ts[i])
                return RayHit(point=sample_pts[i], distance=t,
                              source="dense_kd",
                              confidence=SOURCE_CONFIDENCE["dense_kd"])
        return None


def load_dense_points_from_db(db_path: str | Path) -> np.ndarray:
    """Read ``dense_points`` from a stella_vslam DB and return (N,3) GIS-frame.

    Mirrors :func:`vslam_esri_pipeline.colmap_exporter.read_dense_points`:
    swaps VSLAM (X=East, Y=Down, Z=North) -> GIS (X=East, Y=North, Z=Up).
    """
    import sqlite3
    conn = sqlite3.connect(str(db_path))
    rows = conn.execute("SELECT pos_w FROM dense_points").fetchall()
    conn.close()
    n = len(rows)
    out = np.empty((n, 3), dtype=np.float64)
    for i, (blob,) in enumerate(rows):
        xyz = np.frombuffer(blob, dtype=np.float64)
        out[i, 0] = xyz[0]
        out[i, 1] = xyz[2]
        out[i, 2] = -xyz[1]
    return out


# ===========================================================================
# Tier 3 — COLMAP MVS depth maps
# ===========================================================================

def read_colmap_depth_map(path: str | Path) -> np.ndarray:
    """Read a COLMAP ``.photometric.bin`` / ``.geometric.bin`` depth map.

    The file starts with a text header ``W&H&C&`` followed by float32 data.
    Lifted from sphere_sfm_pipeline/fuse_depth_maps.py.
    """
    with open(path, "rb") as f:
        header = b""
        while True:
            c = f.read(1)
            if c == b"&":
                header += c
                if header.count(b"&") == 3:
                    break
            else:
                header += c
        parts = header.decode().strip("&").split("&")
        w, h, _ch = int(parts[0]), int(parts[1]), int(parts[2])
        data = np.frombuffer(f.read(), dtype=np.float32).reshape(h, w)
    return data


class MvsDepthBackend:
    """Sample COLMAP MVS depth at a specific cube-face pixel.

    Unlike the mesh / KD backends, this tier requires the originating
    :class:`CubeFaceCamera` and integer pixel coordinates — it does NOT
    operate on arbitrary world rays. ``cast`` accepts those via kwargs.
    """

    def __init__(self, depth_dir: str | Path,
                 input_type: str = "photometric",
                 min_depth: float = 0.1,
                 max_depth: float = 50.0):
        self.depth_dir = Path(depth_dir)
        self.input_type = input_type
        self.min_depth = float(min_depth)
        self.max_depth = float(max_depth)
        self._cache: dict[str, np.ndarray | None] = {}

    def _load(self, image_name: str) -> np.ndarray | None:
        if image_name in self._cache:
            return self._cache[image_name]
        path = self.depth_dir / f"{image_name}.{self.input_type}.bin"
        if not path.exists():
            self._cache[image_name] = None
            return None
        try:
            self._cache[image_name] = read_colmap_depth_map(path)
        except Exception:
            self._cache[image_name] = None
        return self._cache[image_name]

    def sample(self, face: CubeFaceCamera, u: float, v: float
               ) -> Optional[RayHit]:
        depth = self._load(face.name)
        if depth is None:
            return None
        h, w = depth.shape
        ui = int(np.clip(round(u), 0, w - 1))
        vi = int(np.clip(round(v), 0, h - 1))
        d = float(depth[vi, ui])
        if not (self.min_depth < d < self.max_depth):
            # Try a small 3x3 median if the exact pixel is missing.
            patch = depth[max(vi - 1, 0):vi + 2, max(ui - 1, 0):ui + 2]
            valid = patch[(patch > self.min_depth) & (patch < self.max_depth)]
            if valid.size == 0:
                return None
            d = float(np.median(valid))

        # Back-project using face intrinsics + pose.
        x_cam = (u - face.cx) / face.fx * d
        y_cam = (v - face.cy) / face.fy * d
        z_cam = d
        p_cam = np.array([x_cam, y_cam, z_cam], dtype=np.float64)
        p_world = face.R.T @ (p_cam - face.t)
        return RayHit(point=p_world, distance=d,
                      source="mvs", confidence=SOURCE_CONFIDENCE["mvs"])


# ===========================================================================
# Tier 4 — Monocular depth (Depth-Anything-V2), affine-calibrated to MVS
# ===========================================================================

class MonocularDepthBackend:
    """Per-image affine-rescaled monocular depth.

    Depth-Anything-V2 (or any other backbone) produces a relative or pseudo-
    metric depth map. We fit ``d_metric ≈ s * d_mono + b`` per image using the
    MVS depth where available, then sample the rescaled monocular map at the
    detection pixel. Falls back to no-fit (s=1, b=0) when MVS coverage is
    below ``min_calib_pixels``.
    """

    def __init__(self, images_dir: str | Path,
                 mvs_backend: MvsDepthBackend | None = None,
                 model_name: str = "depth-anything/Depth-Anything-V2-Large-hf",
                 min_calib_pixels: int = 200,
                 min_depth: float = 0.1,
                 max_depth: float = 50.0,
                 device: str | None = None):
        self.images_dir = Path(images_dir)
        self.mvs_backend = mvs_backend
        self.model_name = model_name
        self.min_calib_pixels = int(min_calib_pixels)
        self.min_depth = float(min_depth)
        self.max_depth = float(max_depth)
        self._device = device
        self._pipe = None
        self._cache: dict[str, tuple[np.ndarray, float, float]] = {}

    def _ensure_pipe(self):
        if self._pipe is not None:
            return
        # Lazy import — heavy.
        from transformers import pipeline
        import torch
        device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._pipe = pipeline("depth-estimation",
                              model=self.model_name, device=device)

    def _load_calibrated(self, face: CubeFaceCamera
                         ) -> tuple[np.ndarray, float, float] | None:
        if face.name in self._cache:
            return self._cache[face.name]
        img_path = self.images_dir / face.name
        if not img_path.exists():
            return None
        self._ensure_pipe()
        from PIL import Image
        img = Image.open(img_path).convert("RGB")
        out = self._pipe(img)
        d_mono = np.array(out["predicted_depth"], dtype=np.float32)
        # Resize to image resolution if the pipeline downsampled.
        if d_mono.shape != (face.height, face.width):
            from PIL import Image as _Image
            d_mono = np.array(
                _Image.fromarray(d_mono).resize(
                    (face.width, face.height), _Image.BILINEAR),
                dtype=np.float32,
            )

        # Affine fit to MVS where available.
        s, b = 1.0, 0.0
        if self.mvs_backend is not None:
            mvs = self.mvs_backend._load(face.name)
            if mvs is not None and mvs.shape == d_mono.shape:
                valid = ((mvs > self.min_depth) & (mvs < self.max_depth)
                         & np.isfinite(d_mono) & (d_mono > 0))
                if int(valid.sum()) >= self.min_calib_pixels:
                    x = d_mono[valid].astype(np.float64)
                    y = mvs[valid].astype(np.float64)
                    A = np.stack([x, np.ones_like(x)], axis=1)
                    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
                    s, b = float(coef[0]), float(coef[1])
        d_metric = (d_mono * s + b).astype(np.float32)
        self._cache[face.name] = (d_metric, s, b)
        return self._cache[face.name]

    def sample(self, face: CubeFaceCamera, u: float, v: float
               ) -> Optional[RayHit]:
        cal = self._load_calibrated(face)
        if cal is None:
            return None
        depth, _s, _b = cal
        h, w = depth.shape
        ui = int(np.clip(round(u), 0, w - 1))
        vi = int(np.clip(round(v), 0, h - 1))
        d = float(depth[vi, ui])
        if not (self.min_depth < d < self.max_depth):
            return None
        x_cam = (u - face.cx) / face.fx * d
        y_cam = (v - face.cy) / face.fy * d
        z_cam = d
        p_cam = np.array([x_cam, y_cam, z_cam], dtype=np.float64)
        p_world = face.R.T @ (p_cam - face.t)
        return RayHit(point=p_world, distance=d,
                      source="mono", confidence=SOURCE_CONFIDENCE["mono"])


# ===========================================================================
# Cascade
# ===========================================================================

class DepthCascade:
    """Try multiple backends in order until one produces a hit."""

    def __init__(self,
                 mesh: MeshBackend | None = None,
                 dense: DenseCloudBackend | None = None,
                 mvs: MvsDepthBackend | None = None,
                 mono: MonocularDepthBackend | None = None,
                 max_distance: float = 50.0):
        self.mesh = mesh
        self.dense = dense
        self.mvs = mvs
        self.mono = mono
        self.max_distance = float(max_distance)

    def cast(self, origin: np.ndarray, direction: np.ndarray, *,
             face: CubeFaceCamera | None = None,
             uv: tuple[float, float] | None = None) -> Optional[RayHit]:
        """Run the cascade. ``face`` and ``uv`` enable the MVS/mono tiers."""
        if self.mesh is not None:
            hit = self.mesh.cast(origin, direction, max_distance=self.max_distance)
            if hit is not None:
                return hit
        if self.dense is not None:
            hit = self.dense.cast(origin, direction, max_distance=self.max_distance)
            if hit is not None:
                return hit
        if self.mvs is not None and face is not None and uv is not None:
            hit = self.mvs.sample(face, uv[0], uv[1])
            if hit is not None:
                return hit
        if self.mono is not None and face is not None and uv is not None:
            hit = self.mono.sample(face, uv[0], uv[1])
            if hit is not None:
                return hit
        return None

    def cast_many(self, origins: np.ndarray, directions: np.ndarray, *,
                  face: CubeFaceCamera | None = None,
                  uvs: Iterable[tuple[float, float]] | None = None
                  ) -> list[Optional[RayHit]]:
        uv_iter = list(uvs) if uvs is not None else [None] * len(origins)
        return [
            self.cast(o, d, face=face, uv=uv)
            for o, d, uv in zip(origins, directions, uv_iter)
        ]
