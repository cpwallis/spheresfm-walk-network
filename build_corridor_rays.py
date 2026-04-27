"""Forward-facing corridor ray fans.

For each keyframe, the heading-aligned cube face (see :mod:`heading`) shoots a
fan of rays at small horizontal angular offsets from the principal point. Each
ray is terminated by the depth cascade. Rays shorter than
``min_corridor_length`` are dropped.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from .cube_camera import CubeFaceCamera
from .depth_backend import DepthCascade, RayHit
from .heading import HeadingEstimate, select_forward_face


@dataclass
class CorridorRay:
    kf_id: int
    face_name: str
    fan_index: int                # which fan offset
    yaw_offset_deg: float
    origin: np.ndarray            # (3,) world
    direction: np.ndarray         # (3,) unit world
    endpoint: np.ndarray          # (3,) world (origin + length * direction)
    length: float
    depth_source: str
    depth_confidence: float


def _fan_pixel_offsets(face: CubeFaceCamera,
                       yaw_offsets_deg: Sequence[float]
                       ) -> list[tuple[float, float, float]]:
    """Convert horizontal yaw offsets (deg) to pinhole image-plane (du, dv) pairs.

    Returns list of ``(u, v, yaw_deg)`` for each requested offset, all rooted
    at the principal point and along the image x-axis. Pitch offset is zero.
    """
    out: list[tuple[float, float, float]] = []
    for yaw in yaw_offsets_deg:
        # In the camera frame: a yaw rotation by +alpha shifts the principal
        # ray to (sin alpha, 0, cos alpha). Projecting back to the image plane:
        #   u = cx + fx * tan(alpha),  v = cy.
        u = face.cx + face.fx * float(np.tan(np.deg2rad(yaw)))
        v = face.cy
        # Clamp to within the image just in case (90 deg FOV face: fx = w/2,
        # so |yaw| up to ~44 deg stays inside).
        u = float(np.clip(u, 0.5, face.width - 1.5))
        out.append((u, v, float(yaw)))
    return out


def build_corridor_rays(by_kf: dict[int, list[CubeFaceCamera]],
                        headings: dict[int, HeadingEstimate],
                        depth_cascade: DepthCascade,
                        yaw_offsets_deg: Sequence[float] = (-5.0, -2.5, 0.0, 2.5, 5.0),
                        min_corridor_length: float = 3.0,
                        max_corridor_length: float = 50.0,
                        max_tilt_deg: float = 30.0
                        ) -> list[CorridorRay]:
    """Cast a fan from the forward face of each keyframe."""
    out: list[CorridorRay] = []
    for kf_id, faces_in_kf in by_kf.items():
        heading = headings.get(kf_id)
        if heading is None:
            continue
        face = select_forward_face(faces_in_kf, heading.travel_dir,
                                    max_tilt_deg=max_tilt_deg)
        if face is None:
            continue
        offsets = _fan_pixel_offsets(face, yaw_offsets_deg)
        for fan_index, (u, v, yaw) in enumerate(offsets):
            origin, direction = face.pixel_to_ray(u, v)
            hit: RayHit | None = depth_cascade.cast(
                origin, direction, face=face, uv=(u, v))
            if hit is None:
                continue
            length = float(hit.distance)
            if length < min_corridor_length or length > max_corridor_length:
                continue
            endpoint = origin + length * direction
            out.append(CorridorRay(
                kf_id=kf_id,
                face_name=face.name,
                fan_index=fan_index,
                yaw_offset_deg=yaw,
                origin=origin,
                direction=direction,
                endpoint=endpoint,
                length=length,
                depth_source=hit.source,
                depth_confidence=hit.confidence,
            ))
    return out
