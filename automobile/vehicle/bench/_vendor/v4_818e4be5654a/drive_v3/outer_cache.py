"""Optional offline cache of the two deterministic outer routes."""
import hashlib
import os
from pathlib import Path
import tempfile
from zipfile import BadZipFile

import numpy as np
import scipy

from .map_model import Route

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "outer_routes.npz"
INPUTS = ("drive_v3/map_model.py", "drive_v3/geometry.py", "drive_v3/settings.py",
          "drive_v3/config/runtime.json", "map_localization/outer_driver/track.npz")


def fingerprint(track):
    digest = hashlib.sha256()
    for value in ("outer-routes-v1", track.id, np.__version__, scipy.__version__):
        digest.update(value.encode() + b"\0")
    for filename in INPUTS:
        digest.update(hashlib.sha256((ROOT / filename).read_bytes()).digest())
    return digest.hexdigest()


def read_route(track, direction, path=CACHE):
    if direction not in ("cw", "ccw") or not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as archive:
            if archive["fingerprint"].item() != fingerprint(track):
                return None
            points = archive[direction]
            clearance = float(archive[direction + "_clearance"].item())
            if (points.dtype != np.float64 or points.ndim != 2 or points.shape[1] != 2
                    or len(points) < 4 or not np.isfinite(points).all() or not np.isfinite(clearance)):
                return None
            return Route("outer_" + direction, points, True, clearance=clearance)
    except (BadZipFile, EOFError, KeyError, OSError, TypeError, ValueError):
        return None


def prepare(track, path=CACHE):
    fields = {"fingerprint": fingerprint(track)}
    for direction in ("cw", "ccw"):
        route = track.compute_outer_route(direction)
        fields[direction] = route.points
        fields[direction + "_clearance"] = route.clearance
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
    try:
        with name.open("wb") as stream:
            np.savez(stream, **fields)
        for direction in ("cw", "ccw"):
            loaded = read_route(track, direction, name)
            if (loaded is None or not np.array_equal(loaded.points, fields[direction])
                    or loaded.clearance != fields[direction + "_clearance"]):
                raise ValueError(f"outer route cache validation failed for {direction}")
        os.replace(name, path)
    finally:
        name.unlink(missing_ok=True)
