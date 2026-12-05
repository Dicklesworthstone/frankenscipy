"""Records what SciPy returns for the inputs the site's live figures send FrankenSciPy.

Run through tools/record.sh, which supplies the pinned SciPy 1.17.1 / NumPy 2.4.3. Each chapter
keeps its recorders in tools/rec_<chapter>.py, a module with a `RECORDERS` dict of name → function;
each function writes one or more JSON files to web/static/data/ through `write`. Arrays of doubles
are stored as base64 of little-endian float64 (`b64`) so that every bit survives: the page decodes
them with `doubles()` and compares bit patterns, so a recording made with any other SciPy would be
a different experiment. Recording refuses to run on any other version.

    python tools/record.py              every recorder
    python tools/record.py hero proof   some of them
"""

from __future__ import annotations

import base64
import datetime
import importlib.util
import json
import pathlib
import platform
import sys

import numpy as np
import scipy

PIN = ("1.17.1", "2.4.3")
TOOLS = pathlib.Path(__file__).resolve().parent
WEB = TOOLS.parent
DATA = WEB / "static" / "data"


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


def recorders() -> dict:
    """Every RECORDERS entry of every tools/rec_*.py, by name."""
    # The chapter modules `from record import b64, write`; this file runs as __main__ under -I.
    sys.modules.setdefault("record", sys.modules[__name__])
    found = {}
    for path in sorted(TOOLS.glob("rec_*.py")):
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
