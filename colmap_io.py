"""COLMAP binary model readers.

Single canonical copy consolidating the duplicates that lived in
sphere_sfm_pipeline/{transform_sparse_to_gis, fuse_depth_maps, dense_ply_to_las,
create_esri_tables, debug_reproject, clean_splat_cloud}.py.

All readers operate on the standard COLMAP `cameras.bin`, `images.bin`,
`points3D.bin` binary format. Pose convention is COLMAP/world-to-camera:
  P_cam = R @ P_world + t,    camera_center_world = -R.T @ t
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import numpy as np

# COLMAP camera model id -> number of float64 parameters.
# 0 SIMPLE_PINHOLE (f, cx, cy)
# 1 PINHOLE        (fx, fy, cx, cy)
# 2 SIMPLE_RADIAL  (f, cx, cy, k)
# 3 RADIAL         (f, cx, cy, k1, k2)
# 4 OPENCV         (fx, fy, cx, cy, k1, k2, p1, p2)
# 11 SPHERE        (f, cx, cy)  (SphereSfM)
_PARAM_COUNTS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 11: 3}


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    """Quaternion (w, x, y, z) -> 3x3 rotation matrix (right-handed)."""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ])


def read_cameras_bin(path: str | Path) -> dict[int, dict[str, Any]]:
    """Read cameras.bin -> {cam_id: {model_id, width, height, params}}."""
    cameras: dict[int, dict[str, Any]] = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            cam_id = struct.unpack("<i", f.read(4))[0]
            model_id = struct.unpack("<i", f.read(4))[0]
            w = struct.unpack("<Q", f.read(8))[0]
            h = struct.unpack("<Q", f.read(8))[0]
            np_ = _PARAM_COUNTS.get(model_id, 4)
            params = list(struct.unpack(f"<{np_}d", f.read(8 * np_)))
            cameras[cam_id] = {
                "id": cam_id,
                "model_id": model_id,
                "width": int(w),
                "height": int(h),
                "params": params,
            }
    return cameras


def read_images_bin(path: str | Path, *, keep_points2d: bool = False
                    ) -> dict[str, dict[str, Any]]:
    """Read images.bin -> {image_name: image_dict}.

    Each image_dict has: id, name, cam_id, qvec, tvec, R (3x3 world->cam),
    center (3,) world-frame camera center. ``points2d`` is included only when
    ``keep_points2d`` is True (it can be large for dense models).
    """
    images: dict[str, dict[str, Any]] = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            img_id = struct.unpack("<i", f.read(4))[0]
            qw, qx, qy, qz = struct.unpack("<4d", f.read(32))
            tx, ty, tz = struct.unpack("<3d", f.read(24))
            cam_id = struct.unpack("<i", f.read(4))[0]
            name_bytes = bytearray()
            while True:
                c = f.read(1)
                if c == b"\x00":
                    break
                name_bytes += c
            name = name_bytes.decode("utf-8")
            n_pts = struct.unpack("<Q", f.read(8))[0]
            if keep_points2d:
                pts: list[tuple[float, float, int]] = []
                for _ in range(n_pts):
                    x, y = struct.unpack("<dd", f.read(16))
                    p3d_id = struct.unpack("<q", f.read(8))[0]
                    pts.append((x, y, p3d_id))
            else:
                f.read(n_pts * 24)
                pts = []

            qvec = np.array([qw, qx, qy, qz], dtype=np.float64)
            tvec = np.array([tx, ty, tz], dtype=np.float64)
            R = quat_to_rot(qvec)
            center = -R.T @ tvec

            images[name] = {
                "id": img_id,
                "name": name,
                "cam_id": cam_id,
                "qvec": qvec,
                "tvec": tvec,
                "R": R,
                "center": center,
                "points2d": pts,
            }
    return images


def read_points3d_bin(path: str | Path) -> dict[int, dict[str, Any]]:
    """Read points3D.bin -> {point_id: {xyz, rgb, error, track}}."""
    points: dict[int, dict[str, Any]] = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            pid = struct.unpack("<Q", f.read(8))[0]
            x, y, z = struct.unpack("<ddd", f.read(24))
            r, g, b = struct.unpack("<BBB", f.read(3))
            err = struct.unpack("<d", f.read(8))[0]
            track_len = struct.unpack("<Q", f.read(8))[0]
            track = []
            for _ in range(track_len):
                img_id, p2d_idx = struct.unpack("<ii", f.read(8))
                track.append((img_id, p2d_idx))
            points[int(pid)] = {
                "id": int(pid),
                "xyz": np.array([x, y, z], dtype=np.float64),
                "rgb": (int(r), int(g), int(b)),
                "error": float(err),
                "track": track,
            }
    return points


def load_sparse_model(sparse_dir: str | Path
                      ) -> tuple[dict[int, dict[str, Any]],
                                 dict[str, dict[str, Any]],
                                 dict[int, dict[str, Any]] | None]:
    """Load (cameras, images, points3d?) from a COLMAP sparse model directory.

    Points are optional: if `points3D.bin` is missing we return None for them.
    """
    sparse_dir = Path(sparse_dir)
    cameras = read_cameras_bin(sparse_dir / "cameras.bin")
    images = read_images_bin(sparse_dir / "images.bin")
    pts_path = sparse_dir / "points3D.bin"
    points = read_points3d_bin(pts_path) if pts_path.exists() else None
    return cameras, images, points
