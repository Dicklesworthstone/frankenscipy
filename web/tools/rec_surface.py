"""Chapter 01, the surface: every public SciPy name the census counts, and the Rosetta examples.

`surface-symbols` classifies each name exactly as scripts/symbol_census.py does, by loading that
script and calling its own functions (read-only), and adds what the census only counts: which Rust
item each name maps to and which diff_*.rs files compare it. Its totals must equal the committed
docs/planning/symbol_census.json, or the recording refuses.

`surface-rosetta` records SciPy's answers for the everyday calls the Rosetta figure runs live.
"""

import importlib.util
import json
import math
import pathlib
import subprocess

import numpy as np
from scipy import fft, integrate, interpolate, linalg, optimize, signal, special, stats

from record import write

REPO = pathlib.Path(__file__).resolve().parents[2]


def _census_module():
    path = REPO / "scripts" / "symbol_census.py"
    spec = importlib.util.spec_from_file_location("symbol_census", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def symbols() -> None:
    c = _census_module()
    dispositions = c.load_dispositions(c.DISPOSITIONS)
    uses = [(p.name, *c.diff_uses(p, c.MODMAP)) for p in sorted(c.DIFF_TESTS.glob("diff_*.rs"))]
    exported = {m: c.scipy_symbols(m) for m in c.MODMAP}
    modules, rows = [], []
    counts = {}
    for module, crate in sorted(c.MODMAP.items()):
        owner = c.owner_of(module, c.MODMAP)
        names = exported[module] - (exported[owner] if owner else set())
        surface = c.crate_surface(c.CRATES / crate / "src")
        mi = len(modules)
        modules.append({"module": module, "crate": crate})
        tally = dict.fromkeys(("scipy", "na", "real", "compared"), 0)
        for name in sorted(names):
            entry = dispositions.get((module, name))
            kind = entry["disposition"] if entry else None
            candidates = surface.get(c.norm(name), [])
            how = c.classify(name, candidates)
            rust_names = {x[1] for x in candidates} | {x[2] for x in candidates}
            # The Rust item a reader would look for: the adapted path, an exact name, or the first match.
            rust = ""
            if kind == "adapted":
                rust_names = {c.resolve_adapted(entry["rust"], c.CRATES)}
                rust = entry["rust"]
            elif how:
                items = [x for x in candidates if x[0] in ("fn", "struct", "enum", "const")]
                pick = next((x for x in items if x[1] == name), items[0] if items else candidates[0])
                rust = f"{crate.replace('-', '_')}::{pick[1]}"
            is_real = kind == "adapted" or (bool(how) and kind is None)
            files = sorted({f for f, refs, calls in uses if (module, name) in refs and calls & rust_names}) if is_real else []
            if is_real:
                status = "c" if files else "r"
            else:
                status = "n" if kind == "na" else "m"
            tally["scipy"] += 1
            tally["na"] += kind == "na"
            tally["real"] += is_real
            tally["compared"] += bool(files)
            reason = entry["reason"] if entry and not is_real else ("unmatched: no public Rust item of this name" if not is_real else "")
            if entry and entry.get("bead") and not is_real:
                reason += f" ({entry['bead']})"
            rows.append([mi, name, status, rust if is_real else "", files, reason])
        counts[module] = tally

    # Every per-name decision above must add up to what the census script itself computes on this
    # tree, module by module. The committed docs/planning/symbol_census.json may lag the tree when
    # diff tests land after it was written; only its `compared` column is allowed to differ.
    fresh = c.census(c.MODMAP, c.CRATES, dispositions, sorted(c.DIFF_TESTS.glob("diff_*.rs")))
    committed = json.loads((REPO / "docs/planning/symbol_census.json").read_text())
    for module, tally in counts.items():
        for key, value in tally.items():
            assert fresh["modules"][module][key] == value, f"{module} {key}: this table has {value}, the census script {fresh['modules'][module][key]}"
            if key != "compared":
                assert committed["modules"][module][key] == value, f"{module} {key}: {value} here, {committed['modules'][module][key]} committed"
    total = {k: sum(t[k] for t in counts.values()) for k in ("scipy", "na", "real", "compared")}
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True).stdout.strip()
    write(
        "surface-symbols",
        {"commit": commit, "total": total, "committed_compared": committed["total"]["compared"], "modules": modules, "rows": rows},
    )


# ---------------------------------------------------------------------------------------------
# The Rosetta examples. Inputs are built here with arithmetic only (no libm calls), stored in the
# recording, and sent to the engine by the page, so both sides start from the same bits.


def rosetta() -> None:
    ex = {}

    a = [[4.0, -2.0, 1.0, 3.0], [3.0, 6.0, -4.0, 2.0], [2.0, 1.0, 8.0, -5.0], [1.0, -3.0, 2.0, 7.0]]
    b = [1.0, -2.0, 3.0, 4.0]
    x = linalg.solve(np.array(a), np.array(b))
    ex["solve"] = {"inputs": {"a": a, "b": b}, "outputs": [{"name": "x", "values": x.tolist()}]}

    s1 = [5.1, 4.9, 6.2, 5.8, 6.0, 5.5, 5.3, 6.1]
    s2 = [4.1, 4.5, 3.9, 4.8, 4.4, 5.0, 4.2]
    r = stats.ttest_ind(s1, s2, equal_var=False)
    ex["welch"] = {
        "inputs": {"a": s1, "b": s2},
        "outputs": [
            {"name": "statistic", "values": [float(r.statistic)]},
            {"name": "pvalue", "values": [float(r.pvalue)]},
            {"name": "df", "values": [float(r.df)]},
        ],
    }

    x0 = [-1.2, 1.0]
    r = optimize.minimize(optimize.rosen, x0, method="BFGS")
    ex["bfgs"] = {
        "inputs": {"x0": x0},
        "outputs": [
            {"name": "x", "values": r.x.tolist()},
            {"name": "fun", "values": [float(r.fun)]},
            {"name": "nit", "values": [int(r.nit)], "count": True},
            {"name": "nfev", "values": [int(r.nfev)], "count": True},
        ],
    }

    # sqrt is correctly rounded on every platform, so the integrand is the same function on both sides.
    value, abserr, info = integrate.quad(lambda t: 1.0 / math.sqrt(t), 0.0, 1.0, full_output=1)
    ex["quad"] = {
        "inputs": {"a": 0.0, "b": 1.0},
        "outputs": [
            {"name": "integral", "values": [value]},
            {"name": "abserr", "values": [abserr]},
            {"name": "neval", "values": [int(info["neval"])], "count": True},
        ],
    }

    xs = [((k * k) % 7) - 3.0 + k / 8.0 for k in range(16)]
    spec = fft.rfft(np.array(xs))
    ex["rfft"] = {
        "inputs": {"x": xs},
        "outputs": [{"name": "re", "values": spec.real.tolist()}, {"name": "im", "values": spec.imag.tolist()}],
    }

    xs = [((k * 37) % 17) / 17.0 - 0.5 for k in range(64)]
    bb, aa = signal.butter(4, 0.2)
    y = signal.filtfilt(bb, aa, np.array(xs))
    ex["filtfilt"] = {
        "inputs": {"x": xs},
        "outputs": [{"name": "b", "values": bb.tolist()}, {"name": "a", "values": aa.tolist()}, {"name": "y", "values": y.tolist()}],
    }

    kx = [float(k) for k in range(10)]
    ky = [((k * 5) % 7) / 2.0 - 1.0 for k in range(10)]
    xq = [k / 4.0 for k in range(37)]
    sp = interpolate.CubicSpline(np.array(kx), np.array(ky))
    ex["spline"] = {"inputs": {"x": kx, "y": ky, "xq": xq}, "outputs": [{"name": "s(xq)", "values": sp(np.array(xq)).tolist()}]}

    ms = [-1.0, 0.0, 0.1, 0.5, 0.9, 0.99, 0.999999]
    ex["ellipk"] = {"inputs": {"m": ms}, "outputs": [{"name": "K(m)", "values": special.ellipk(np.array(ms)).tolist()}]}

    write("surface-rosetta", {"examples": ex})


RECORDERS = {"surface-symbols": symbols, "surface-rosetta": rosetta}
