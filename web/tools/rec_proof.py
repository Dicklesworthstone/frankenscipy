"""The "Checked against SciPy" chapter: one real diff test's cases, and a battery of functions."""

import pathlib
import re

import numpy as np
from scipy import special, stats

from record import b64, write

REPO = pathlib.Path(__file__).resolve().parents[2]
SCALED_BESSEL = REPO / "crates/fsci-conformance/tests/diff_special_scaled_bessel.rs"
CASE = re.compile(r'\("(\w+)",\s*"(\w+)",\s*([-\d.e]+),\s*([-\d.e]+),\s*([-\d.e]+)\)')


def scaled_bessel_cases():
    """The case table of diff_special_scaled_bessel.rs, read from the file itself."""
    cases = [
        {"case_id": m[0], "function": m[1], "order": float(m[2]), "z_re": float(m[3]), "z_im": float(m[4])}
        for m in CASE.findall(SCALED_BESSEL.read_text())
    ]
    if len(cases) != 8:
        raise SystemExit(f"expected the 8 cases of {SCALED_BESSEL.name}, found {len(cases)}")
    return cases


def diff() -> None:
    """What SciPy returns for those cases, computed as the test's inline script computes it."""
    out = []
    for case in scaled_bessel_cases():
        z = complex(case["z_re"], case["z_im"])
        if case["z_im"] == 0.0:
            z = case["z_re"]
        value = complex(getattr(special, case["function"])(case["order"], z))
        out.append({**case, "re": value.real, "im": value.imag})
    write("proof-diff", {"test": SCALED_BESSEL.name, "cases": out})


def gauntlet() -> None:
    """Fourteen special functions and two distributions over grids of 300 points."""
    n = 300
    tail = np.geomspace(1e-15, 0.5, n // 2)
    # (fn, SciPy call, fsci call, how the grid is spaced, the grid, SciPy's function)
    rows = [
        ("gamma", "scipy.special.gamma(x)", "fsci_special::gamma", "x from 0.05 to 30", np.linspace(0.05, 30.0, n), special.gamma),
        ("gammaln", "scipy.special.gammaln(x)", "fsci_special::gammaln", "x from 10⁻³ to 10⁶, log-spaced", np.geomspace(1e-3, 1e6, n), special.gammaln),
        ("digamma", "scipy.special.digamma(x)", "fsci_special::digamma", "x from 0.05 to 50", np.linspace(0.05, 50.0, n), special.digamma),
        ("erf", "scipy.special.erf(x)", "fsci_special::erf", "x from −5 to 5", np.linspace(-5.0, 5.0, n), special.erf),
        ("erfc", "scipy.special.erfc(x)", "fsci_special::erfc", "x from −3 to 26", np.linspace(-3.0, 26.0, n), special.erfc),
        ("erfcx", "scipy.special.erfcx(x)", "fsci_special::erfcx", "x from −3 to 100", np.linspace(-3.0, 100.0, n), special.erfcx),
        ("ndtri", "scipy.special.ndtri(p)", "fsci_special::ndtri", "p from 10⁻¹⁵ to 1 − 10⁻¹⁵", np.concatenate([tail, 1.0 - tail[::-1]]), special.ndtri),
        ("j0", "scipy.special.j0(x)", "fsci_special::j0", "x from 0 to 80", np.linspace(0.0, 80.0, n), special.j0),
        ("y0", "scipy.special.y0(x)", "fsci_special::y0", "x from 0.01 to 80", np.linspace(0.01, 80.0, n), special.y0),
        ("i0", "scipy.special.i0(x)", "fsci_special::i0", "x from 0 to 700", np.linspace(0.0, 700.0, n), special.i0),
        ("k0", "scipy.special.k0(x)", "fsci_special::k0", "x from 10⁻³ to 700, log-spaced", np.geomspace(1e-3, 700.0, n), special.k0),
        ("expit", "scipy.special.expit(x)", "fsci_special::expit", "x from −50 to 50", np.linspace(-50.0, 50.0, n), special.expit),
        ("ellipk", "scipy.special.ellipk(m)", "fsci_special::ellipk", "m from −10 to 0.999999", np.linspace(-10.0, 0.999999, n), special.ellipk),
        ("spence", "scipy.special.spence(x)", "fsci_special::spence", "x from 10⁻⁶ to 100, log-spaced", np.geomspace(1e-6, 100.0, n), special.spence),
        ("t_cdf", "scipy.stats.t.cdf(x, 5)", "StudentT::new(5.0).cdf", "x from −20 to 20", np.linspace(-20.0, 20.0, n), lambda x: stats.t.cdf(x, 5)),
        ("beta_ppf", "scipy.stats.beta.ppf(q, 2, 5)", "BetaDist::new(2.0, 5.0).ppf", "q from 0.001 to 0.999", np.linspace(0.001, 0.999, n), lambda q: stats.beta.ppf(q, 2, 5)),
    ]
    out = []
    for fn, py, rs, dom, xs, f in rows:
        values = np.asarray(f(xs), dtype=float)
        if not np.all(np.isfinite(values)):
            raise SystemExit(f"{fn}: SciPy returned a non-finite value on the grid; pick another domain")
        out.append({"fn": fn, "py": py, "rs": rs, "dom": dom, "xs": b64(xs), "values": b64(values)})
    write("proof-gauntlet", {"rows": out})


RECORDERS = {"proof-diff": diff, "proof-gauntlet": gauntlet}
