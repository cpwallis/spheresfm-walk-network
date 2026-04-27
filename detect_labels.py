"""Text/sign label detection on cube-face images via PaddleOCR.

We use PaddleOCR's text-detection + recognition end-to-end to find any signage
in each cube face. Detections are returned as :class:`LabelDetection` records
with bounding box, recognized text, OCR confidence, and the pixel center used
later for ray casting.

PaddleOCR is imported lazily so the rest of the package remains usable
without it installed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .cube_camera import CubeFaceCamera


@dataclass
class LabelDetection:
    image_name: str
    kf_id: int
    face_idx: int
    text: str
    score: float
    bbox: np.ndarray              # (4, 2) polygon in pixel coords (PaddleOCR order)
    center_uv: np.ndarray         # (2,) pixel center
    height_px: float              # vertical extent in pixels (rough font height)


# A reasonably permissive default that still excludes one-character noise.
DEFAULT_TEXT_REGEX = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 .\-/&'()]{1,40}$")


class EasyOcrLabelDetector:
    """Wrapper around EasyOCR for batched cube-face inference.

    Lighter alternative to PaddleOCR — relies only on torch (already in the
    Trimble env). EasyOCR returns ``[(polygon, text, score), ...]`` per image.
    """

    def __init__(self,
                 lang_list: list[str] | None = None,
                 use_gpu: bool | None = None,
                 min_score: float = 0.5,
                 min_height_px: float = 14.0,
                 text_regex: re.Pattern | None = DEFAULT_TEXT_REGEX,
                 reader_kwargs: dict | None = None):
        self.lang_list = lang_list or ["en"]
        self.use_gpu = use_gpu
        self.min_score = float(min_score)
        self.min_height_px = float(min_height_px)
        self.text_regex = text_regex
        self.reader_kwargs = reader_kwargs or {}
        self._reader = None

    def _ensure_reader(self):
        if self._reader is not None:
            return
        import easyocr
        import torch
        gpu = (self.use_gpu if self.use_gpu is not None
               else torch.cuda.is_available())
        self._reader = easyocr.Reader(self.lang_list, gpu=gpu,
                                      **self.reader_kwargs)

    def detect_image(self, face: CubeFaceCamera, image_path: str | Path
                     ) -> list[LabelDetection]:
        self._ensure_reader()
        # EasyOCR accepts file paths directly.
        results = self._reader.readtext(str(image_path))
        return self._parse_easyocr_result(face, results)

    def detect_many(self, faces: Iterable[CubeFaceCamera],
                    images_dir: str | Path,
                    progress: bool = True) -> list[LabelDetection]:
        images_dir = Path(images_dir)
        faces = list(faces)
        out: list[LabelDetection] = []
        try:
            from tqdm import tqdm
            iterator = tqdm(faces, disable=not progress, desc="OCR")
        except ImportError:
            iterator = faces
        for face in iterator:
            img_path = images_dir / face.name
            if not img_path.exists():
                continue
            try:
                dets = self.detect_image(face, img_path)
            except Exception as e:
                print(f"[detect_labels] OCR failed on {face.name}: {e}")
                continue
            out.extend(dets)
        return out

    def _parse_easyocr_result(self, face: CubeFaceCamera, results
                              ) -> list[LabelDetection]:
        out: list[LabelDetection] = []
        for item in results or []:
            try:
                poly, text, score = item
            except (TypeError, ValueError):
                continue
            score = float(score)
            if score < self.min_score:
                continue
            text = (text or "").strip()
            if self.text_regex is not None and not self.text_regex.match(text):
                continue
            poly_arr = np.asarray(poly, dtype=np.float64)
            ymin = float(poly_arr[:, 1].min())
            ymax = float(poly_arr[:, 1].max())
            height_px = ymax - ymin
            if height_px < self.min_height_px:
                continue
            center = poly_arr.mean(axis=0)
            out.append(LabelDetection(
                image_name=face.name,
                kf_id=face.kf_id,
                face_idx=face.face_idx,
                text=text,
                score=score,
                bbox=poly_arr,
                center_uv=center,
                height_px=height_px,
            ))
        return out


class PaddleLabelDetector:
    """Wrapper around PaddleOCR for batched cube-face inference."""

    def __init__(self,
                 lang: str = "en",
                 use_gpu: bool | None = None,
                 min_score: float = 0.6,
                 min_height_px: float = 14.0,
                 text_regex: re.Pattern | None = DEFAULT_TEXT_REGEX,
                 paddle_kwargs: dict | None = None):
        self.lang = lang
        self.use_gpu = use_gpu
        self.min_score = float(min_score)
        self.min_height_px = float(min_height_px)
        self.text_regex = text_regex
        self.paddle_kwargs = paddle_kwargs or {}
        self._ocr = None

    def _ensure_ocr(self):
        if self._ocr is not None:
            return
        # Lazy import; PaddleOCR pulls in paddlepaddle which is heavy.
        from paddleocr import PaddleOCR
        kwargs = dict(use_angle_cls=True, lang=self.lang, show_log=False)
        if self.use_gpu is not None:
            kwargs["use_gpu"] = bool(self.use_gpu)
        kwargs.update(self.paddle_kwargs)
        self._ocr = PaddleOCR(**kwargs)

    def detect_image(self, face: CubeFaceCamera, image_path: str | Path
                     ) -> list[LabelDetection]:
        """Run OCR on a single cube face image."""
        self._ensure_ocr()
        result = self._ocr.ocr(str(image_path), cls=True)
        return self._parse_paddle_result(face, result)

    def detect_many(self, faces: Iterable[CubeFaceCamera],
                    images_dir: str | Path,
                    progress: bool = True) -> list[LabelDetection]:
        images_dir = Path(images_dir)
        faces = list(faces)
        out: list[LabelDetection] = []
        try:
            from tqdm import tqdm
            iterator = tqdm(faces, disable=not progress, desc="OCR")
        except ImportError:
            iterator = faces
        for face in iterator:
            img_path = images_dir / face.name
            if not img_path.exists():
                continue
            try:
                dets = self.detect_image(face, img_path)
            except Exception as e:
                print(f"[detect_labels] OCR failed on {face.name}: {e}")
                continue
            out.extend(dets)
        return out

    # ---- internal ---------------------------------------------------------

    def _parse_paddle_result(self, face: CubeFaceCamera, result
                             ) -> list[LabelDetection]:
        """PaddleOCR returns ``[ [ [poly, (text, score)], ... ] ]`` (per image)."""
        out: list[LabelDetection] = []
        if not result:
            return out
        page = result[0] if result and isinstance(result[0], list) else result
        if page is None:
            return out
        for item in page:
            try:
                poly = np.asarray(item[0], dtype=np.float64)  # (4, 2)
                text, score = item[1]
            except (TypeError, ValueError, IndexError):
                continue
            score = float(score)
            if score < self.min_score:
                continue
            text = (text or "").strip()
            if self.text_regex is not None and not self.text_regex.match(text):
                continue
            ymin = float(poly[:, 1].min())
            ymax = float(poly[:, 1].max())
            height_px = ymax - ymin
            if height_px < self.min_height_px:
                continue
            center = poly.mean(axis=0)
            out.append(LabelDetection(
                image_name=face.name,
                kf_id=face.kf_id,
                face_idx=face.face_idx,
                text=text,
                score=score,
                bbox=poly,
                center_uv=center,
                height_px=height_px,
            ))
        return out


# ---------------------------------------------------------------------------
# Observation construction (detection -> 3D ray hit)
# ---------------------------------------------------------------------------

@dataclass
class LabelObservation:
    detection: LabelDetection
    face: CubeFaceCamera
    ray_origin: np.ndarray        # (3,) world
    ray_direction: np.ndarray     # (3,) unit world
    hit_point: np.ndarray         # (3,) world
    ray_length: float
    depth_source: str
    depth_confidence: float


def build_observations(detections: Sequence[LabelDetection],
                       faces_by_name: dict[str, CubeFaceCamera],
                       depth_cascade,
                       max_distance: float = 25.0
                       ) -> list[LabelObservation]:
    """Cast each detection's center pixel through the depth cascade."""
    out: list[LabelObservation] = []
    for det in detections:
        face = faces_by_name.get(det.image_name)
        if face is None:
            continue
        u, v = float(det.center_uv[0]), float(det.center_uv[1])
        origin, direction = face.pixel_to_ray(u, v)
        hit = depth_cascade.cast(origin, direction, face=face, uv=(u, v))
        if hit is None or hit.distance > max_distance:
            continue
        out.append(LabelObservation(
            detection=det,
            face=face,
            ray_origin=origin,
            ray_direction=direction,
            hit_point=hit.point,
            ray_length=float(hit.distance),
            depth_source=hit.source,
            depth_confidence=hit.confidence,
        ))
    return out


# ---------------------------------------------------------------------------
# Clustering observations into canonical labels
# ---------------------------------------------------------------------------

@dataclass
class CanonicalLabel:
    text: str                            # canonical text (longest fuzzy-cluster member)
    hit_point: np.ndarray                # (3,) averaged 3D location
    canonical: LabelObservation          # the shortest-ray observation -> best image
    members: list[LabelObservation] = field(default_factory=list)

    @property
    def n_observations(self) -> int:
        return len(self.members)

    @property
    def mean_confidence(self) -> float:
        return float(np.mean([m.depth_confidence for m in self.members]))


def _normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().upper())


def _levenshtein_ratio(a: str, b: str) -> float:
    """Return similarity in [0, 1]. Uses difflib if python-Levenshtein absent."""
    try:
        import Levenshtein  # type: ignore
        return Levenshtein.ratio(a, b)
    except ImportError:
        from difflib import SequenceMatcher
        return SequenceMatcher(None, a, b).ratio()


def cluster_observations(observations: Sequence[LabelObservation],
                         text_similarity_threshold: float = 0.8,
                         max_3d_distance: float = 1.5
                         ) -> list[CanonicalLabel]:
    """Group observations by (text similarity AND 3D proximity).

    Single-link clustering: an observation joins a cluster if there exists any
    member with ``text_ratio >= threshold`` AND ``||hit_pt - member|| <= max_3d_distance``.
    """
    if not observations:
        return []
    normalized = [_normalize_text(o.detection.text) for o in observations]
    n = len(observations)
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

    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(observations[i].hit_point
                                     - observations[j].hit_point))
            if d > max_3d_distance:
                continue
            if _levenshtein_ratio(normalized[i], normalized[j]) < text_similarity_threshold:
                continue
            union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    labels: list[CanonicalLabel] = []
    for idxs in groups.values():
        members = [observations[i] for i in idxs]
        # Canonical observation: shortest ray (closest viewpoint).
        canonical = min(members, key=lambda o: o.ray_length)
        # Canonical text: the text that maximises summed similarity to others
        # (prevents OCR noise from dominating).
        canon_text = max(
            (members),
            key=lambda m: sum(
                _levenshtein_ratio(_normalize_text(m.detection.text),
                                   _normalize_text(o.detection.text))
                for o in members
            ),
        ).detection.text
        # Confidence-weighted mean 3D location.
        weights = np.array([m.depth_confidence for m in members])
        weights = weights / max(weights.sum(), 1e-9)
        hit_avg = np.sum(np.stack([m.hit_point for m in members], axis=0)
                         * weights[:, None], axis=0)
        labels.append(CanonicalLabel(
            text=canon_text,
            hit_point=hit_avg,
            canonical=canonical,
            members=members,
        ))
    return labels
