"""Cube-face pinhole camera wrapper.

A SphereSfM cubemap dense workspace contains one COLMAP image per cube face,
named ``NNNNNN_perspective_FFFFFFFF.jpg`` where ``NNNNNN`` is the keyframe id
and ``FFFFFFFF`` is the face index 0..5. All faces typically share a single
SIMPLE_PINHOLE camera with f = width/2 (90 deg FOV).

This module exposes :class:`CubeFaceCamera` with helpers to convert pixels into
world-space rays, plus :func:`load_cube_cameras` to bulk-load and group faces
by keyframe.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from .colmap_io import load_sparse_model

# Matches "000042_perspective_00000003.jpg" -> kf_id=42, face_idx=3
_CUBE_NAME_RE = re.compile(
    r"^(?P<kf>\d+)_perspective_(?P<face>\d+)\.(?:jpg|jpeg|png)$",
    re.IGNORECASE,
)


def _parse_cube_name(name: str) -> tuple[int, int] | None:
    base = name.replace("\\", "/").rsplit("/", 1)[-1]
    m = _CUBE_NAME_RE.match(base)
    if not m:
        return None
    return int(m.group("kf")), int(m.group("face"))


def _intrinsics_from_camera(cam: dict) -> tuple[float, float, float, float]:
    """Return (fx, fy, cx, cy) from a COLMAP camera dict.

    Supports SIMPLE_PINHOLE (model 0), PINHOLE (1), and SPHERE (11) — for
    SPHERE we fall back to SIMPLE_PINHOLE-style params which is what the cube
    faces actually use (they are pinhole, not the spherical pano camera).
    """
    model = cam["model_id"]
    p = cam["params"]
    if model in (0, 11):  # f, cx, cy
        return float(p[0]), float(p[0]), float(p[1]), float(p[2])
    if model == 1:  # fx, fy, cx, cy
        return float(p[0]), float(p[1]), float(p[2]), float(p[3])
    raise ValueError(f"Unsupported camera model_id={model} for cube faces")


@dataclass
class CubeFaceCamera:
    """A single posed pinhole cube face."""

    name: str           # filename as stored in images.bin (basename usually)
    kf_id: int
    face_idx: int
    image_id: int
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    R: np.ndarray       # (3,3) world -> camera
    t: np.ndarray       # (3,) world -> camera translation
    center: np.ndarray  # (3,) camera center in world frame  (= -R.T @ t)

    # ---- ray geometry -----------------------------------------------------

    def pixel_to_ray(self, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
        """Return (origin_world, direction_world_unit) for image pixel (u, v).

        Pixel (cx, cy) shoots along the optical axis. Direction is unit-length.
        """
        d_cam = np.array(
            [(u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0],
            dtype=np.float64,
        )
        d_world = self.R.T @ d_cam
        d_world /= np.linalg.norm(d_world)
        return self.center.copy(), d_world

    def pixels_to_rays(self, uv: np.ndarray
                       ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorised version of :meth:`pixel_to_ray`.

        Parameters
        ----------
        uv : (N, 2) array of (u, v) pixel coords.

        Returns
        -------
        origins : (N, 3) — all equal to ``self.center``.
        dirs    : (N, 3) — unit-length world directions.
        """
        uv = np.asarray(uv, dtype=np.float64)
        d_cam = np.empty((uv.shape[0], 3), dtype=np.float64)
        d_cam[:, 0] = (uv[:, 0] - self.cx) / self.fx
        d_cam[:, 1] = (uv[:, 1] - self.cy) / self.fy
        d_cam[:, 2] = 1.0
        d_world = d_cam @ self.R  # (N,3) @ (3,3); equiv to (R.T @ d_cam.T).T
        d_world /= np.linalg.norm(d_world, axis=1, keepdims=True)
        origins = np.broadcast_to(self.center, d_world.shape).copy()
        return origins, d_world

    def optical_axis_world(self) -> np.ndarray:
        """Unit vector of the camera +Z axis expressed in world frame."""
        d = self.R.T @ np.array([0.0, 0.0, 1.0])
        return d / np.linalg.norm(d)

    def horizontal_fov_rad(self) -> float:
        """Horizontal field of view in radians."""
        return 2.0 * float(np.arctan(self.width * 0.5 / self.fx))


def load_cube_cameras(sparse_dir: str | Path
                      ) -> tuple[list[CubeFaceCamera], dict[int, list[CubeFaceCamera]]]:
    """Load all cube-face cameras from a COLMAP sparse model.

    Returns
    -------
    faces : flat list of :class:`CubeFaceCamera`, in COLMAP image order.
    by_kf : dict ``kf_id -> list of faces`` for that keyframe (sorted by
        ``face_idx``). Faces whose names don't match the cube convention are
        silently skipped.
    """
    cameras, images, _ = load_sparse_model(sparse_dir)

    faces: list[CubeFaceCamera] = []
    for name, img in images.items():
        parsed = _parse_cube_name(name)
        if parsed is None:
            continue
        kf_id, face_idx = parsed
        cam = cameras[img["cam_id"]]
        fx, fy, cx, cy = _intrinsics_from_camera(cam)
        faces.append(CubeFaceCamera(
            name=name,
            kf_id=kf_id,
            face_idx=face_idx,
            image_id=img["id"],
            width=cam["width"],
            height=cam["height"],
            fx=fx, fy=fy, cx=cx, cy=cy,
            R=img["R"],
            t=img["tvec"].copy(),
            center=img["center"].copy(),
        ))

    by_kf: dict[int, list[CubeFaceCamera]] = defaultdict(list)
    for fc in faces:
        by_kf[fc.kf_id].append(fc)
    for kf in by_kf:
        by_kf[kf].sort(key=lambda f: f.face_idx)

    return faces, dict(by_kf)


def keyframe_centers(faces: Iterable[CubeFaceCamera]) -> dict[int, np.ndarray]:
    """Return one camera center per keyframe (averaged over its faces).

    Cube faces of the same keyframe should share an identical center, but
    floating-point round-off can make them differ by microns. Averaging is
    cheap and removes that noise for downstream heading estimation.
    """
    acc: dict[int, list[np.ndarray]] = defaultdict(list)
    for f in faces:
        acc[f.kf_id].append(f.center)
    return {kf: np.mean(np.stack(cs, axis=0), axis=0) for kf, cs in acc.items()}
