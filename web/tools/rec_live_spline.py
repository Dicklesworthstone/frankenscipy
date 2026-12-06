"""Tile 8, interpolation: three curves through the same ten points.

The points are a quiet stretch, a sharp jump and a slow decline: the shape where interpolants
disagree. SciPy's three piecewise cubics go through them: `CubicSpline` (its default not-a-knot
ends), `PchipInterpolator` and `Akima1DInterpolator`, each evaluated at M evenly spaced x across
the points (`np.linspace`). The page sends the same points to fsci-interpolate and compares its
three curves with these, value by value.

The still, media/live/spline.svg, is the tile's opening state drawn from SciPy's curves: PCHIP's
area, faded down to 0; where the cubic spline leaves the band between the heights of the two points
around it, shaded; the three curves; the cubic's largest excursion marked; and the points. Its
layout is the one overview-live-spline.ts draws in, so the live drawing lands on it exactly.
"""

import numpy as np
from scipy.interpolate import Akima1DInterpolator, CubicSpline, PchipInterpolator

from record import b64, still, write

# The default points, which the reader then moves up and down; x stays where it is.
X = [0.0, 0.9, 1.8, 3.1, 4.0, 4.6, 6.3, 7.3, 8.9, 10.0]
Y = [0.14, 0.15, 0.19, 0.21, 0.21, 0.81, 0.78, 0.58, 0.51, 0.51]
# How many x each curve is evaluated at.
M = 400
# The stage's layout, 400×300, the same numbers as overview-live-spline.ts: x runs from LEFT to
# RIGHT across the points, and a height v sits at BASE − v·SPAN, so 0 and 1, the range a point
# can be moved in, are at 240 and 50.
LEFT, RIGHT, BASE, SPAN = 24, 376, 240, 190
# A curve is outside a band when it is further out than this (the script's EPS).
EPS = 1e-9
# The curves' colours (the script's COLOUR), and the opacity of PCHIP's area at the height of 1.
CUBIC, PCHIP, AKIMA = "#ff6b81", "#c8e04a", "#6f9be0"
AREA = 0.3


def f2(v: float) -> str:
    return f"{v:.2f}"


def layout(x):
    sx = lambda v: LEFT + (v - x[0]) / (x[-1] - x[0]) * (RIGHT - LEFT)
    sy = lambda v: BASE - v * SPAN
    return sx, sy


def excursions(x, y, g, s):
    """How far `s` lies outside the band of the two points around each x of `g` (signed, 0
    inside), and the band edge it is measured from, as overview-live-spline.ts `excursions`."""
    i = np.clip(np.searchsorted(x, g, side="right") - 1, 0, len(x) - 2)
    lo = np.minimum(y[i], y[i + 1])
    hi = np.maximum(y[i], y[i + 1])
    edge = np.clip(s, lo, hi)
    return s - edge, edge


def shade(g, s, out, edge, sx, sy) -> str:
    """Each run of x where the curve is outside its band, closed back along the band's edge,
    with one point inside at either end, as overview-live-spline.ts `shade`."""
    d = []
    m = len(g)
    i = 0
    while i < m:
        if abs(out[i]) <= EPS:
            i += 1
            continue
        j = i
        while j < m and abs(out[j]) > EPS:
            j += 1
        a, b = max(i - 1, 0), min(j, m - 1)
        pts = [f"{f2(sx(g[k]))} {f2(sy(s[k]))}" for k in range(a, b + 1)]
        pts += [f"{f2(sx(g[k]))} {f2(sy(edge[k]))}" for k in range(b, a - 1, -1)]
        d.append("M" + "L".join(pts) + "Z")
        i = j
    return "".join(d)


def record() -> None:
    x = np.array(X)
    y = np.array(Y)
    g = np.linspace(x[0], x[-1], M)
    cubic = CubicSpline(x, y)(g)
    pchip = PchipInterpolator(x, y)(g)
    akima = Akima1DInterpolator(x, y)(g)
    sx, sy = layout(x)

    guides = f'<path d="M{LEFT} {f2(sy(0))}H{RIGHT}M{LEFT} {f2(sy(1))}H{RIGHT}" stroke="#bed2e6" stroke-opacity="0.16" stroke-dasharray="2 4"/>'
    out, edge = excursions(x, y, g, cubic)
    k = int(np.argmax(np.abs(out)))
    mark = (
        f'<path d="M{f2(sx(g[k]) - 3)} {f2(sy(edge[k]))}H{f2(sx(g[k]) + 3)}M{f2(sx(g[k]))} {f2(sy(edge[k]))}'
        f'V{f2(sy(cubic[k]))}M{f2(sx(g[k]) - 3)} {f2(sy(cubic[k]))}H{f2(sx(g[k]) + 3)}" stroke="{CUBIC}" stroke-width="1"/>'
    )
    line = lambda s: "M" + "L".join(f"{f2(sx(a))} {f2(sy(b))}" for a, b in zip(g, s))
    curve = lambda s, colour, width: (
        f'<path d="{line(s)}" fill="none" stroke="{colour}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"/>'
    )
    # PCHIP's area, from the curve down to 0, fading from the height of 1 to nothing at 0.
    area = (
        f'<defs><linearGradient id="lvp-fill" gradientUnits="userSpaceOnUse" x1="0" y1="{f2(sy(1))}" x2="0" y2="{f2(sy(0))}">'
        f'<stop offset="0" stop-color="{PCHIP}" stop-opacity="{AREA}"/><stop offset="1" stop-color="{PCHIP}" stop-opacity="0"/></linearGradient></defs>'
        f'<path d="{line(pchip)}L{RIGHT} {f2(sy(0))}L{LEFT} {f2(sy(0))}Z" fill="url(#lvp-fill)"/>'
    )
    points = "".join(f'<circle cx="{f2(sx(a))}" cy="{f2(sy(b))}" r="4.4" fill="#e9eef5" stroke="#05080c" stroke-width="1.6"/>' for a, b in zip(x, y))
    still(
        "spline",
        guides
        + area
        + f'<path d="{shade(g, cubic, out, edge, sx, sy)}" fill="{CUBIC}" fill-opacity="0.26"/>'
        + curve(akima, AKIMA, 1.8)
        + curve(cubic, CUBIC, 1.8)
        + curve(pchip, PCHIP, 2.2)
        + mark
        + points,
    )

    write(
        "live-spline",
        {
            "x": X,
            "y": Y,
            "m": M,
            # scipy.interpolate's three curves at np.linspace(x[0], x[-1], m), as float64.
            "cubic": b64(cubic),
            "pchip": b64(pchip),
            "akima": b64(akima),
        },
    )
