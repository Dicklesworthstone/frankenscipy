"""Records what SciPy returns for the inputs the site's live figures send FrankenSciPy.

Run through tools/record.sh, which supplies the pinned SciPy 1.17.1 / NumPy 2.4.3. Each chapter
keeps its recorders in tools/rec_<chapter>.py, a module with a `RECORDERS` dict of name → function;
each function writes one or more JSON files to web/static/data/ through `write`. Arrays of doubles
are stored as base64 of little-endian float64 (`b64`) so that every bit survives: the page decodes
them with `doubles()` and compares bit patterns, so a recording made with any other SciPy would be
a different experiment. Recording refuses to run on any other version.

    python tools/record.py              every recorder
    python tools/record.py hero proof   some of them
    python tools/record.py live         every tile of the overview's live gallery (tools/rec_live.py)
    python tools/record.py live-svd     one tile
"""

from __future__ import annotations

import base64
import datetime
import importlib.util
import json
import pathlib
import platform
import struct
import sys
import zlib

import numpy as np
import scipy

PIN = ("1.17.1", "2.4.3")
TOOLS = pathlib.Path(__file__).resolve().parent
WEB = TOOLS.parent
DATA = WEB / "static" / "data"
STILLS = WEB / "media" / "live"


def b64(values) -> str:
    """Little-endian float64 bytes, base64: the exact bits of every value."""
    return base64.b64encode(np.ascontiguousarray(values, dtype="<f8").tobytes()).decode()


def provenance() -> dict:
    return {
        "scipy": scipy.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "machine": f"{platform.system()} {platform.machine()}",
        "recorded": datetime.date.today().isoformat(),
    }


def write(name: str, payload: dict) -> None:
    """Writes static/data/<name>.json with the recording's provenance."""
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / f"{name}.json"
    path.write_text(json.dumps({"provenance": provenance(), **payload}, separators=(",", ":"), allow_nan=False))
    print(f"wrote {path.relative_to(WEB)} ({path.stat().st_size:,} bytes)")


def png(pixels) -> bytes:
    """An 8-bit array as a PNG file: h×w for grey, h×w×3 for colour. Each row is stored as its
    difference from the row above (PNG's Up filter), which suits smooth pictures, and deflated at
    the highest level. For a raster inside a tile's still (`still`), as a data: URI."""
    a = np.ascontiguousarray(pixels, dtype=np.uint8)
    if a.ndim not in (2, 3) or (a.ndim == 3 and a.shape[2] != 3):
        raise ValueError(f"png wants h×w or h×w×3 pixels, not {a.shape}")
    h, w = a.shape[:2]
    rows = a.reshape(h, -1)
    up = np.vstack([rows[:1], rows[1:] - rows[:-1]])
    raw = b"".join(b"\x02" + up[r].tobytes() for r in range(h))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", w, h, 8, 0 if a.ndim == 2 else 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")


def png_uri(pixels) -> str:
    """`png(pixels)` as a data: URI, for an <image> inside a still."""
    return "data:image/png;base64," + base64.b64encode(png(pixels)).decode()


def still(name: str, body: str) -> None:
    """Writes media/live/<name>.svg, the picture a gallery tile shows before its script runs: the
    tile's default state, drawn from the recording. `body` is SVG drawn in the stage's coordinates,
    400 wide and 300 tall; the page shows the file as an image, so it carries no text, since an
    image cannot use the page's fonts."""
    STILLS.mkdir(parents=True, exist_ok=True)
    path = STILLS / f"{name}.svg"
    path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 300" width="400" height="300">{body}</svg>')
    print(f"wrote {path.relative_to(WEB)} ({path.stat().st_size:,} bytes)")


def recorders() -> dict:
    """Every RECORDERS entry of every tools/rec_*.py, by name. The gallery's tile modules,
    tools/rec_live_<tile>.py, are loaded by tools/rec_live.py rather than here."""
    # The chapter modules `from record import b64, write`; this file runs as __main__ under -I.
    sys.modules.setdefault("record", sys.modules[__name__])
    found = {}
    for path in sorted(p for p in TOOLS.glob("rec_*.py") if not p.stem.startswith("rec_live_")):
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for name, fn in module.RECORDERS.items():
            if name in found:
                raise SystemExit(f"two recorders are named {name!r}")
            found[name] = fn
    return found


def main() -> int:
    if (scipy.__version__, np.__version__) != PIN:
        print(f"REFUSING: SciPy {scipy.__version__} / NumPy {np.__version__}; the site records against {PIN}", file=sys.stderr)
        return 2
    every = recorders()
    wanted = sys.argv[1:] or list(every)
    for name in wanted:
        if name not in every:
            print(f"no recorder named {name!r}; have {', '.join(every)}", file=sys.stderr)
            return 2
        every[name]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
