"""Per-keyframe travel direction & forward-facing cube-face selection.

Travel direction is estimated by central differencing the keyframe centers
in keyframe-id order, with optional smoothing. The "forward face" for a
keyframe is the cube face whose optical axis has the largest *horizontal*
dot-product with that travel direction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cube_camera import CubeFaceCamera, keyframe_centers


@dataclass
class HeadingEstimate:
    kf_id: int
    travel_dir: np.ndarray          # unit-length, world frame
    speed: float                    # |Δposition| / Δkf_id  (meters per kf step)


def estimate_headings(faces: list[CubeFaceCamera],
                      smoothing_window: int = 3,
                      up_axis: np.ndarray = np.array([0.0, 0.0, 1.0])
                      ) -> dict[int, HeadingEstimate]:
    """Estimate per-keyframe travel direction.

    Parameters
    ----------
    faces : output of :func:`load_cube_cameras`.
    smoothing_window : odd int. Box-filter length applied to centers BEFORE
        differencing. 1 disables smoothing.
    up_axis : world up; the travel direction is projected onto the horizontal
        plane perpendicular to this axis (we only care about heading, not
        vertical motion through stairwells).
    """
    centers_by_kf = keyframe_centers(faces)
    kf_ids = sorted(centers_by_kf.keys())
    centers = np.stack([centers_by_kf[k] for k in kf_ids], axis=0)  # (K,3)

    if smoothing_window > 1:
        centers = _box_smooth(centers, smoothing_window)

    # Central difference, with forward/backward at endpoints.
    K = centers.shape[0]
    travel = np.zeros_like(centers)
    if K >= 3:
        travel[1:-1] = centers[2:] - centers[:-2]
        travel[0] = centers[1] - centers[0]
        travel[-1] = centers[-1] - centers[-2]
    elif K == 2:
        d = centers[1] - centers[0]
        travel[0] = d
        travel[1] = d
    elif K == 1:
        travel[0] = np.array([1.0, 0.0, 0.0])  # arbitrary

    # Steps in keyframe-id units (some kf_ids may be skipped).
    if K >= 2:
        kf_arr = np.array(kf_ids, dtype=np.float64)
        steps = np.zeros(K)
        steps[1:-1] = kf_arr[2:] - kf_arr[:-2]
        steps[0] = max(kf_arr[1] - kf_arr[0], 1.0)
        steps[-1] = max(kf_arr[-1] - kf_arr[-2], 1.0)
    else:
        steps = np.ones(K)

    speeds = np.linalg.norm(travel, axis=1) / np.maximum(steps, 1e-9)

    # Project onto horizontal plane and renormalize.
    up = up_axis / np.linalg.norm(up_axis)
    horiz = travel - (travel @ up)[:, None] * up
    norms = np.linalg.norm(horiz, axis=1, keepdims=True)
    safe = np.where(norms > 1e-9, norms, 1.0)
    travel_dir = horiz / safe
    # Where speed was effectively zero, leave a sentinel zero vector.
    travel_dir[norms[:, 0] <= 1e-9] = 0.0

    return {
        kf: HeadingEstimate(kf_id=kf, travel_dir=travel_dir[i], speed=float(speeds[i]))
        for i, kf in enumerate(kf_ids)
    }


def _box_smooth(arr: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return arr
    if window % 2 == 0:
        window += 1
    pad = window // 2
    padded = np.pad(arr, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones(window) / window
    out = np.empty_like(arr)
    for i in range(arr.shape[1]):
        out[:, i] = np.convolve(padded[:, i], kernel, mode="valid")
    return out


def select_forward_face(faces_in_kf: list[CubeFaceCamera],
                        travel_dir: np.ndarray,
                        up_axis: np.ndarray = np.array([0.0, 0.0, 1.0]),
                        max_tilt_deg: float = 30.0
                        ) -> CubeFaceCamera | None:
    """Return the cube face whose optical axis best matches ``travel_dir``.

    Faces whose optical axis tilts more than ``max_tilt_deg`` from horizontal
    (e.g. up/down faces) are rejected outright. Returns ``None`` if no face
    qualifies (e.g. the keyframe is stationary so travel_dir is zero).
    """
    if np.linalg.norm(travel_dir) < 1e-6:
        return None
    up = up_axis / np.linalg.norm(up_axis)
    cos_max_tilt = float(np.cos(np.deg2rad(max_tilt_deg)))

    best: CubeFaceCamera | None = None
    best_score = -np.inf
    for f in faces_in_kf:
        axis = f.optical_axis_world()
        # Reject up/down faces.
        horiz_axis = axis - (axis @ up) * up
        h_norm = np.linalg.norm(horiz_axis)
        if h_norm < cos_max_tilt:
            continue
        score = float(horiz_axis @ travel_dir) / max(h_norm, 1e-9)
        if score > best_score:
            best_score = score
            best = f
    return best
