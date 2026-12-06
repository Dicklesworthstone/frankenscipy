"""Tile 4, ODEs: the Lorenz attractor and chaos.

The Lorenz system, σ = 10, ρ = 28, β = 8/3, integrated by SciPy's `solve_ivp` with DOP853 at
rtol 1e-10 and atol 1e-12, twice: from (−11, −15, 25), and from the same point with 1e-9 added to
x. That start lies within 0.03 of the attractor, so the runs join the butterfly at once rather
than falling onto it from outside. Both are sampled at t = i / RATE up to T, the times the page
asks fsci-integrate for. The runs stay one path until about t = 20, when the gap between them,
grown about e-fold every 1.1 time units, reaches 1; after that they trace different wings.

The comparison: the page's own two runs against SciPy's, every state (x, y, z of both runs) at
t = 0, 0.1, …, KEEP. Chaos amplifies a difference in the last bit as it amplifies the 1e-9 in the
start, so a comparison of the same algorithm is fair only while that growth is small; up to
t = KEEP it is a factor of a few hundred at most, and the two libraries agree to 11 digits or
more (median 14). SciPy's accepted step counts are recorded too: fsci-integrate takes the same
steps.

The still, media/live/lorenz.svg, is the tile's opening state drawn from SciPy's samples: both
runs, their glow, and the ring where they part, in the projection overview-live-lorenz.ts uses
(the same constants, `fit` and `project` there), so the live drawing lands on it exactly. T stops
where SciPy's and FrankenSciPy's samples still agree to a fraction of a pixel (0.04 at t = 30):
past t ≈ 32 their own last-bit differences, grown by the same chaos, would show.
"""

import math

import numpy as np
from scipy.integrate import solve_ivp

from record import b64, still, write

SIGMA, BETA = 10.0, 8.0 / 3.0
RHO = 28.0
Y0 = [-11.0, -15.0, 25.0]
DX = 1e-9
T = 30.0
RATE = 50
RTOL, ATOL = 1e-10, 1e-12
# The comparison window and its stride in samples: t = 0, 0.1, …, 5.
KEEP, EVERY = 5.0, 5

# The drawing, as overview-live-lorenz.ts draws it on the 400×300 stage: turned THETA about the z
# axis and tilted TILT toward the viewer, in a perspective whose eye is PERSP times the attractor's
# radius from its axis. The scale fits the attractor at TURNS turns, every SUB-th sample (enough:
# the margin takes what falls between), within HALF_W of the centre line across and SPAN_H down.
THETA, TILT, PERSP = -0.785, 0.2, 5.0
TURNS, SUB = 12, 8
HALF_W, SPAN_H = 184.0, 272.0
A_COLOUR, B_COLOUR = "rgb(80,200,255)", "rgb(255,150,70)"
GLOW, CORE = (3.4, 0.14), (0.9, 0.85)
RING = 4.5


def lorenz(_t, s):
    return [SIGMA * (s[1] - s[0]), s[0] * (RHO - s[2]) - s[1], s[0] * s[1] - BETA * s[2]]


def run(y0, times):
    r = solve_ivp(lorenz, (0.0, T), y0, method="DOP853", rtol=RTOL, atol=ATOL, t_eval=times, dense_output=True)
    assert r.success, r.message
    return r.y.T, len(r.sol.ts) - 1, r.nfev


def fit(a, b):
    """The view's constants from both runs' samples, as `fit` in overview-live-lorenz.ts."""
    both = np.vstack([a, b])
    zc = (both[:, 2].min() + both[:, 2].max()) / 2
    eye = PERSP * np.hypot(both[:, 0], both[:, 1]).max()
    view = {"zc": zc, "eye": eye, "s": 1.0, "cy": 0.0}
    wide, top, low = 0.0, -math.inf, math.inf
    sub = both[::SUB]
    for j in range(TURNS):
        x, up = project(sub, 2 * math.pi * j / TURNS, view, raw=True)
        wide = max(wide, np.abs(x).max())
        top, low = max(top, up.max()), min(low, up.min())
    view["s"] = min(HALF_W / wide, SPAN_H / (top - low))
    view["cy"] = 150 + view["s"] * (top + low) / 2
    return view


def project(p, theta, view, raw=False):
    """Stage coordinates of points p (rows of x y z), as `project` in overview-live-lorenz.ts."""
    c, s = math.cos(theta), math.sin(theta)
    across = p[:, 0] * c - p[:, 1] * s
    deep = p[:, 0] * s + p[:, 1] * c
    z = p[:, 2] - view["zc"]
    up = z * math.cos(TILT) + deep * math.sin(TILT)
    far = deep * math.cos(TILT) - z * math.sin(TILT)
    k = view["eye"] / (view["eye"] + far)
    if raw:
        return k * across, k * up
    return 200 + view["s"] * k * across, view["cy"] - view["s"] * k * up


def smooth(x, y) -> str:
    """The samples as one smooth path: through the midpoints, each sample a quadratic's control
    point, as `trace` in overview-live-lorenz.ts draws it."""
    mx, my = (x[:-1] + x[1:]) / 2, (y[:-1] + y[1:]) / 2
    out = [f"M{x[0]:.1f} {y[0]:.1f}L{mx[0]:.1f} {my[0]:.1f}"]
    out += [f"Q{x[i]:.1f} {y[i]:.1f} {mx[i]:.1f} {my[i]:.1f}" for i in range(1, len(x) - 1)]
    out.append(f"L{x[-1]:.1f} {y[-1]:.1f}")
    return "".join(out)


def parting(times, gap):
    """When the gap first reaches 1, interpolated in log gap between the samples around it."""
    over = np.nonzero(gap >= 1.0)[0]
    if not len(over):
        return None
    i = int(over[0])
    if i == 0:
        return float(times[0])
    lo, hi = math.log10(max(gap[i - 1], np.finfo(float).tiny)), math.log10(gap[i])
    return float(times[i - 1] + (times[i] - times[i - 1]) * (-lo) / (hi - lo))


def record() -> None:
    n = int(round(T * RATE))
    times = np.arange(n + 1) / RATE
    a, steps_a, nfev_a = run(Y0, times)
    b, steps_b, nfev_b = run([Y0[0] + DX, *Y0[1:]], times)
    gap = np.sqrt(((a - b) ** 2).sum(axis=1))
    part = parting(times, gap)

    kept = [i for i in range(0, n + 1, EVERY) if times[i] <= KEEP]
    states = np.concatenate([np.concatenate([a[i], b[i]]) for i in kept])

    view = fit(a, b)
    body = ['<style>.r{fill:none;mix-blend-mode:screen;stroke-linecap:round;stroke-linejoin:round}</style><defs>']
    for name, p in (("a", a), ("b", b)):
        x, y = project(p, THETA, view)
        body.append(f'<path id="{name}" d="{smooth(x, y)}"/>')
    body.append("</defs>")
    for name, colour in (("a", A_COLOUR), ("b", B_COLOUR)):
        for width, alpha in (GLOW, CORE):
            body.append(f'<use href="#{name}" class="r" stroke="{colour}" stroke-width="{width}" stroke-opacity="{alpha}"/>')
    if part is not None:
        # The ring where the runs part, on run A between the samples around the moment.
        i = int(math.floor(part * RATE))
        f = part * RATE - i
        where = a[i] + (a[min(i + 1, n)] - a[i]) * f
        x, y = project(where[None, :], THETA, view)
        cx, cy = float(x[0]), float(y[0])
        body.append(
            f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{RING}" fill="none" stroke="rgb(3,6,10)" stroke-opacity="0.75" stroke-width="3.2"/>'
            f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{RING}" fill="none" stroke="#fff" stroke-width="1.2"/>'
        )
    still("lorenz", "".join(body))

    write(
        "live-lorenz",
        {
            "system": "Lorenz, sigma = 10, rho = 28, beta = 8/3; solve_ivp(method='DOP853', rtol=1e-10, atol=1e-12, t_eval=arange(n + 1) / rate, dense_output=True)",
            "rho": RHO,
            "y0": Y0,
            "dx": DX,
            "t_end": T,
            "rate": RATE,
            "rtol": RTOL,
            "atol": ATOL,
            "keep": KEEP,
            "every": EVERY,
            # x y z of run A, then of run B, at t = 0, 0.1, …, KEEP: float64, base64.
            "states": b64(states),
            "part": part,
            "steps": [steps_a, steps_b],
            "nfev": [nfev_a, nfev_b],
        },
    )
