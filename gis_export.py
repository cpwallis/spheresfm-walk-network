"""Geographic-frame helpers and GeoJSON / Shapefile writers.

The SphereSfM cube model is registered into a *centered* GIS frame: world
coordinates are EPSG:3857 (East/North) + EGM96 height (EPSG:5773) minus a
constant ``centroid`` recorded in ``gis_model/transform_metadata.json``.

To get absolute coordinates: ``P_abs = P_local + centroid``.
To get WGS84 lon/lat/h:        ``Transformer(3857+5773 -> 4326+5773)``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

# pyproj is already used elsewhere in the repo (vslam_esri_pipeline).
from pyproj import Transformer


@dataclass
class GisFrame:
    """Centered-local <-> projected <-> WGS84 conversions."""

    centroid: np.ndarray            # (3,) offset to add to local coords
    proj_horizontal_epsg: int = 3857
    proj_vertical_epsg: int = 5773  # EGM96 heights
    geographic_epsg: int = 4326

    def __post_init__(self) -> None:
        # Compound CRS strings understood by pyproj.
        src = f"EPSG:{self.proj_horizontal_epsg}+{self.proj_vertical_epsg}"
        dst = f"EPSG:{self.geographic_epsg}+{self.proj_vertical_epsg}"
        self._to_wgs84 = Transformer.from_crs(src, dst, always_xy=True)

    # ---- conversions ------------------------------------------------------

    def local_to_projected(self, pts_local: np.ndarray) -> np.ndarray:
        """Add the centroid to lift centered-local back to absolute 3857+5773."""
        pts = np.asarray(pts_local, dtype=np.float64)
        return pts + self.centroid

    def projected_to_wgs84(self, pts_proj: np.ndarray) -> np.ndarray:
        """(N,3) projected -> (N,3) [lon, lat, ellipsoidal_or_egm96_h]."""
        pts = np.asarray(pts_proj, dtype=np.float64)
        lon, lat, h = self._to_wgs84.transform(pts[:, 0], pts[:, 1], pts[:, 2])
        return np.stack([lon, lat, h], axis=1)

    def local_to_wgs84(self, pts_local: np.ndarray) -> np.ndarray:
        return self.projected_to_wgs84(self.local_to_projected(pts_local))


def load_gis_frame(metadata_path: str | Path) -> GisFrame:
    """Load a ``gis_model/transform_metadata.json`` file.

    The schema (see STELLA_TO_CUBEMAP_PLAN.md L97/L113) carries at minimum
    ``centroid: [X, Y, Z]``. Optional fields ``horizontal_epsg`` /
    ``vertical_epsg`` / ``geographic_epsg`` override defaults.
    """
    metadata_path = Path(metadata_path)
    with open(metadata_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    if "centroid" not in meta:
        raise KeyError(f"transform_metadata is missing 'centroid': {metadata_path}")
    return GisFrame(
        centroid=np.asarray(meta["centroid"], dtype=np.float64),
        proj_horizontal_epsg=int(meta.get("horizontal_epsg", 3857)),
        proj_vertical_epsg=int(meta.get("vertical_epsg", 5773)),
        geographic_epsg=int(meta.get("geographic_epsg", 4326)),
    )


# ---------------------------------------------------------------------------
# GeoJSON writers
# ---------------------------------------------------------------------------

def write_lines_geojson(path: str | Path,
                        lines_wgs84: Sequence[np.ndarray],
                        properties: Sequence[dict]) -> None:
    """Write one MultiLineString-like FeatureCollection of LineStrings.

    ``lines_wgs84`` is a sequence of (N_i, 3) [lon, lat, h] arrays. ``properties``
    is parallel to ``lines_wgs84``.
    """
    path = Path(path)
    if len(lines_wgs84) != len(properties):
        raise ValueError("lines_wgs84 and properties must have the same length")
    features = []
    for coords, props in zip(lines_wgs84, properties):
        features.append({
            "type": "Feature",
            "geometry": {
                "type": "LineString",
                "coordinates": [[float(c[0]), float(c[1]), float(c[2])] for c in coords],
            },
            "properties": _jsonable(props),
        })
    fc = {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::4326"}},
        "features": features,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(fc, f, ensure_ascii=False)


def write_points_geojson(path: str | Path,
                         points_wgs84: np.ndarray,
                         properties: Sequence[dict]) -> None:
    """Write a Point FeatureCollection (lon, lat, h)."""
    path = Path(path)
    points_wgs84 = np.asarray(points_wgs84, dtype=np.float64)
    if len(points_wgs84) != len(properties):
        raise ValueError("points_wgs84 and properties must match in length")
    features = []
    for xyz, props in zip(points_wgs84, properties):
        features.append({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [float(xyz[0]), float(xyz[1]), float(xyz[2])],
            },
            "properties": _jsonable(props),
        })
    fc = {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::4326"}},
        "features": features,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(fc, f, ensure_ascii=False)


def _jsonable(props: dict) -> dict:
    """Coerce numpy scalars to plain Python so json.dump won't choke."""
    out = {}
    for k, v in props.items():
        if isinstance(v, (np.floating,)):
            out[k] = float(v)
        elif isinstance(v, (np.integer,)):
            out[k] = int(v)
        elif isinstance(v, np.ndarray):
            out[k] = v.tolist()
        else:
            out[k] = v
    return out


# ---------------------------------------------------------------------------
# Optional: Esri Shapefile writers (lazy import of pyshp)
# ---------------------------------------------------------------------------

def write_lines_shapefile(path: str | Path,
                          lines_wgs84: Sequence[np.ndarray],
                          properties: Sequence[dict]) -> None:
    """Write a 3D PolyLineZ shapefile via pyshp.

    Skips silently with a printed warning if pyshp / shapefile is not
    installed, since the GeoJSON output is the primary deliverable.
    """
    try:
        import shapefile  # type: ignore
    except ImportError:
        print(f"[gis_export] pyshp not installed, skipping {path}")
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    w = shapefile.Writer(str(path.with_suffix("")), shapeType=shapefile.POLYLINEZ)
    fields = _shapefile_fields(properties)
    for fname, ftype, fsize, fdec in fields:
        w.field(fname, ftype, fsize, fdec)
    for coords, props in zip(lines_wgs84, properties):
        line = [[float(c[0]), float(c[1]), float(c[2])] for c in coords]
        w.linez([line])
        w.record(*[_shapefile_value(props.get(fn[0])) for fn in fields])
    w.close()
    _write_prj(path.with_suffix(".prj"), epsg=4326)


def write_points_shapefile(path: str | Path,
                           points_wgs84: np.ndarray,
                           properties: Sequence[dict]) -> None:
    try:
        import shapefile  # type: ignore
    except ImportError:
        print(f"[gis_export] pyshp not installed, skipping {path}")
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    w = shapefile.Writer(str(path.with_suffix("")), shapeType=shapefile.POINTZ)
    fields = _shapefile_fields(properties)
    for fname, ftype, fsize, fdec in fields:
        w.field(fname, ftype, fsize, fdec)
    for xyz, props in zip(points_wgs84, properties):
        w.pointz(float(xyz[0]), float(xyz[1]), float(xyz[2]))
        w.record(*[_shapefile_value(props.get(fn[0])) for fn in fields])
    w.close()
    _write_prj(path.with_suffix(".prj"), epsg=4326)


def _shapefile_fields(properties: Iterable[dict]) -> list[tuple[str, str, int, int]]:
    """Infer (name, type, size, decimals) shapefile field schema from props."""
    keys: dict[str, type] = {}
    for p in properties:
        for k, v in p.items():
            if k in keys:
                continue
            if isinstance(v, bool):
                keys[k] = bool
            elif isinstance(v, (int, np.integer)):
                keys[k] = int
            elif isinstance(v, (float, np.floating)):
                keys[k] = float
            else:
                keys[k] = str
    fields = []
    for k, t in keys.items():
        # Shapefile field names are limited to 10 chars.
        name = k[:10]
        if t is int:
            fields.append((name, "N", 18, 0))
        elif t is float:
            fields.append((name, "F", 19, 6))
        elif t is bool:
            fields.append((name, "L", 1, 0))
        else:
            fields.append((name, "C", 254, 0))
    return fields


def _shapefile_value(v):
    if v is None:
        return ""
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, np.ndarray):
        return json.dumps(v.tolist())
    if isinstance(v, (list, dict)):
        return json.dumps(v)
    return v


def _write_prj(path: Path, epsg: int) -> None:
    """Best-effort .prj writer; uses pyproj's WKT2."""
    try:
        from pyproj import CRS
        wkt = CRS.from_epsg(epsg).to_wkt(version="WKT1_ESRI")
        path.write_text(wkt, encoding="utf-8")
    except Exception as e:
        print(f"[gis_export] failed to write .prj for EPSG:{epsg}: {e}")
