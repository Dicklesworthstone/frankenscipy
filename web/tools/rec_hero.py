"""The hero: four families of curves, one ridge per parameter value."""

import numpy as np
from scipy import signal, special, stats

from record import b64, write


def hero() -> None:
    families = {}

    xs = np.linspace(0.0, 40.0, 300)
    params = np.arange(20, dtype=float)
    families["jv"] = (params, xs, np.array([special.jv(v, xs) for v in params]))

    xs = np.linspace(-1.0, 1.0, 300)
    params = np.arange(20, dtype=float)
    # An integer degree takes SciPy's integer recurrence, as fsci's eval_legendre(u32, f64) does.
    families["legendre"] = (params, xs, np.array([special.eval_legendre(int(n), xs) for n in params]))

    xs = np.linspace(0.0, 30.0, 300)
    params = np.arange(1, 21, dtype=float)
    families["gamma"] = (params, xs, np.array([stats.gamma.pdf(xs, a) for a in params]))

    # The analog Butterworth prototype of each order, on an explicit log-spaced grid, so both sides
    # evaluate the response at exactly the same frequencies.
    xs = np.logspace(-1.0, 1.0, 300)
    params = np.arange(1, 21, dtype=float)
    rows = []
    for order in params:
        z, p, k = signal.buttap(int(order))
        b, a = signal.zpk2tf(z, p, k)
        _, h = signal.freqs(b, a, worN=xs)
        rows.append(np.abs(h))
    families["butter"] = (params, xs, np.array(rows))

    for name, (params, xs, values) in families.items():
        write(f"hero-{name}", {"family": name, "params": params.tolist(), "xs": xs.tolist(), "values": b64(values.ravel())})


RECORDERS = {"hero": hero}
