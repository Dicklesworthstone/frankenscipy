"""Tile 3, optimization: curve_fit pulls a damped oscillation out of noisy samples.

The samples are y = truth(t) + σ·z at 72 evenly spaced times on [0, 10], where truth is the model
y = A·e^(−t/τ)·cos(ωt + φ) + c at TRUE, and z is standard normal noise from NumPy's
`default_rng(seed)`, one draw of 72 for each of SEEDS. The reader steps through the seeds and the
noise levels LEVELS; the page builds each sample as `truth[i] + σ * z[i]`, the same two roundings
NumPy makes here, so both libraries fit the same doubles.

For every sample SciPy's `curve_fit` fits the model by Levenberg–Marquardt (its default without
bounds) from P0, with the model's Jacobian and ftol = xtol = gtol = 1e-12, which is the call
engine/src/live/fit.rs makes of fsci-opt. SciPy's parameters and their standard errors are
recorded for every sample; the page compares its own fit with the one for the sample it shows.

The still, media/live/fit.svg, is the default sample and SciPy's fit of it, drawn in the layout
overview-live-fit.ts draws in (the constants below), so the live drawing lands on it exactly.
"""

import math

import numpy as np
from scipy.optimize import curve_fit

from record import b64, still, write

# The model's parameters A, τ, ω, φ, c: the truth, and the guess every fit starts from.
TRUE = (2.0, 4.0, 3.0, 0.4, 0.3)
P0 = (1.0, 2.0, 2.5, 0.0, 0.0)
N = 72
SEEDS = (0, 1, 2, 3, 4, 5)
LEVELS = (0.1, 0.2, 0.35, 0.5, 0.65)
# The sample the tile opens at: LEVELS[NOISE] and SEEDS[SEED].
NOISE = 2
SEED = 0
TOL = 1e-12

# The stage's layout, 400×300, as overview-live-fit.ts has it (`L` there): the plot's frame, and
# inside it the time axis from t = 0 at X0 to t = 10 at X1 and the value axis from Y_LO at YB up
# to Y_HI at YT. Below the frame the stage is left to the agreement chip.
FRAME = (14, 14, 386, 250)
X0, X1 = 24, 376
YT, YB = 24, 240
Y_LO, Y_HI = -2.7, 3.6
# The curves are drawn through this many points, evenly spaced in t; a sample is a dot of radius DOT.
CURVE = 241
ENV = 4
DOT = 2.4


def model(t, A, tau, w, phi, c):
    return A * np.exp(-t / tau) * np.cos(w * t + phi) + c


def jac(t, A, tau, w, phi, c):
    """The model's derivatives with respect to A, τ, ω, φ, c (engine/src/live/fit.rs `jacobian`)."""
    e = np.exp(-t / tau)
    s = np.sin(w * t + phi)
    co = np.cos(w * t + phi)
    return np.stack([e * co, A * e * co * t / (tau * tau), -A * e * s * t, -A * e * s, np.ones_like(t)], axis=1)


def viridis(t: float) -> str:
    stops = [(68, 1, 84), (72, 36, 117), (65, 68, 135), (53, 95, 141), (42, 120, 142), (33, 145, 140),
             (34, 168, 132), (68, 191, 112), (122, 209, 81), (189, 223, 38), (253, 231, 37)]
    x = min(1.0, max(0.0, t)) * 10
    i = min(9, int(x))
    f = x - i
    c = [round(a + (b - a) * f) for a, b in zip(stops[i], stops[i + 1])]
    return f"rgb({c[0]},{c[1]},{c[2]})"


def X(t: float) -> float:
    return X0 + (X1 - X0) * t / 10


def Y(y: float) -> float:
    return YB - (YB - YT) * (y - Y_LO) / (Y_HI - Y_LO)


def f2(v: float) -> str:
    return f"{v:.2f}"


def line(ts, ys) -> str:
    return "M" + "L".join(f"{f2(X(a))} {f2(Y(b))}" for a, b in zip(ts, ys))


def draw(t, y, popt, pcov) -> str:
    """The tile's picture of one sample and its fit, as overview-live-fit.ts draws it."""
    fx, fy, fx1, fy1 = FRAME
    # The samples and their residuals run along viridis from blue at t = 0 to yellow at t = 10.
    stops = "".join(f'<stop offset="{j / 8:g}" stop-color="{viridis(0.3 + 0.68 * j / 8)}"/>' for j in range(9))
    defs = (
        f'<defs><linearGradient id="g" gradientUnits="userSpaceOnUse" x1="{X0}" y1="0" x2="{X1}" y2="0">{stops}</linearGradient>'
        f'<clipPath id="p"><rect x="{fx}" y="{fy}" width="{fx1 - fx}" height="{fy1 - fy}" rx="8"/></clipPath></defs>'
    )
    frame = f'<rect x="{fx + 0.5}" y="{fy + 0.5}" width="{fx1 - fx - 1}" height="{fy1 - fy - 1}" rx="7.5" fill="rgba(3,6,10,0.5)" stroke="rgba(190,210,230,0.22)"/>'
    # A tick at every whole t along the bottom, and the line y = 0.
    ticks = "".join(f"M{f2(X(k))} {fy1 - 1}v-5" for k in range(11)) + f"M{fx + 1} {f2(Y(0))}H{fx1 - 1}"
    axis = f'<path d="{ticks}" stroke="rgba(190,210,230,0.2)" fill="none"/>'

    tc = np.linspace(0.0, 10.0, CURVE)
    fit = model(tc, *popt)
    # The ±1σ band: the fitted curve's standard deviation from the parameters' covariance,
    # propagated through the model's gradient, sqrt(g(t)ᵀ · pcov · g(t)).
    g = jac(tc, *popt)
    sd = np.sqrt(np.maximum(0.0, np.einsum("ij,jk,ik->i", g, pcov, g)))
    band = line(tc, fit + sd) + "L" + line(tc[::-1], (fit - sd)[::-1])[1:] + "Z"
    # The fitted envelope, c ± |A|·e^(−t/τ), through every ENV-th of the curve's times.
    te = tc[::ENV]
    reach = abs(popt[0]) * np.exp(-te / popt[1])
    envelope = line(te, popt[4] + reach) + "L" + line(te[::-1], (popt[4] - reach)[::-1])[1:] + "Z"
    # Each sample's residual, from the sample to the fitted curve at its time.
    at = model(t, *popt)
    sticks = "".join(f"M{f2(X(a))} {f2(Y(b))}V{f2(Y(c))}" for a, b, c in zip(t, y, at))
    dots = "".join(f"M{f2(X(a) - DOT)} {f2(Y(b))}a{DOT} {DOT} 0 1 0 {2 * DOT} 0a{DOT} {DOT} 0 1 0 -{2 * DOT} 0" for a, b in zip(t, y))
    return (
        defs
        + frame
        + axis
        + '<g clip-path="url(#p)">'
        + f'<path d="{envelope}" fill="url(#g)" fill-opacity="0.13" stroke="url(#g)" stroke-opacity="0.32" stroke-width="0.8"/>'
        + f'<path d="{band}" fill="rgba(255,255,255,0.2)"/>'
        + f'<path d="{line(tc, model(tc, *TRUE))}" fill="none" stroke="rgba(253,231,37,0.6)" stroke-width="1.2" stroke-dasharray="4 3"/>'
        + f'<path d="{sticks}" stroke="url(#g)" stroke-opacity="0.55" fill="none"/>'
        + f'<path d="{dots}" fill="url(#g)"/>'
        + f'<path d="{line(tc, fit)}" fill="none" stroke="#fff" stroke-width="2" stroke-linejoin="round"/>'
        + "</g>"
    )


def samples():
    """The times, the true curve at them, and one row of standard normal noise per seed."""
    t = np.linspace(0.0, 10.0, N)
    noise = np.stack([np.random.default_rng(seed).standard_normal(N) for seed in SEEDS])
    return t, model(t, *TRUE), noise


def fit(t, y):
    return curve_fit(model, t, y, p0=P0, jac=jac, ftol=TOL, xtol=TOL, gtol=TOL)


def record() -> None:
    t, truth, noise = samples()
    popt = np.empty((len(LEVELS), len(SEEDS), 5))
    perr = np.empty_like(popt)
    for i, sigma in enumerate(LEVELS):
        for j in range(len(SEEDS)):
            # The page's `truth[i] + σ * z[i]`: one product and one sum, each rounded once.
            p, cov = fit(t, truth + sigma * noise[j])
            if not np.all(np.isfinite(cov)):
                raise SystemExit(f"curve_fit gave no covariance for σ = {sigma}, seed {SEEDS[j]}")
            popt[i, j] = p
            perr[i, j] = np.sqrt(np.diag(cov))
    y = truth + LEVELS[NOISE] * noise[SEED]
    still("fit", draw(t, y, *fit(t, y)))
    write(
        "live-fit",
        {
            "model": "A·exp(−t/τ)·cos(ωt + φ) + c",
            "call": "scipy.optimize.curve_fit(model, t, y, p0, jac=jac, ftol=1e-12, xtol=1e-12, gtol=1e-12): method 'lm'",
            "true": list(TRUE),
            "p0": list(P0),
            "levels": list(LEVELS),
            "seeds": list(SEEDS),
            "noise": NOISE,
            "seed": SEED,
            "t": b64(t),
            "truth": b64(truth),
            # One row of N standard normals per seed: numpy.random.default_rng(seed).standard_normal(N).
            "z": b64(noise),
            # SciPy's parameters and their standard errors, sqrt(diag(pcov)), for each noise level
            # (outer) and seed (inner), five each: A, τ, ω, φ, c.
            "popt": b64(popt),
            "perr": b64(perr),
        },
    )
