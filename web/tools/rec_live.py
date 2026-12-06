"""The overview's live gallery: one recorder per tile, each in a module of its own,
tools/rec_live_<tile>.py, so that a tile's recorder can be written without touching another's.

A tile module defines `record()`, which writes static/data/live-<tile>.json through `write`
(`from record import b64, write`), and a raster still, media/live/<tile>.png, through
`still_png` where the tile shows one. `live` runs every tile whose module exists; `live-<tile>`
runs one:

    bash tools/record.sh live
    bash tools/record.sh live-svd
"""

from __future__ import annotations

import importlib.util
import pathlib

TOOLS = pathlib.Path(__file__).resolve().parent
# Gallery order, as the overview shows the tiles.
TILES = ["svd", "heat", "fit", "lorenz", "gamma", "dist", "chirp", "spline", "space"]


def _module(tile: str):
    path = TOOLS / f"rec_live_{tile}.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _present() -> list[str]:
    return [t for t in TILES if (TOOLS / f"rec_live_{t}.py").exists()]


def _one(tile: str):
    return lambda: _module(tile).record()


def _all() -> None:
    for tile in _present():
        _module(tile).record()


RECORDERS = {"live": _all, **{f"live-{t}": _one(t) for t in _present()}}
