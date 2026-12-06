"""Tile 2, sparse: steady heat on a square plate.

The plate is a 64×64 grid of unknown temperatures, 4,096 of them, whose four edges are held at
zero. Two heaters and a sink sit on it, each spreading its heat over a disc of R nodes as the bump
q·(1 − d²/R²)². The steady temperatures solve L u = b, where L is the 5-point Laplacian, built as
SciPy's `kronsum(T, T)` of the second difference T = diags([−1, 2, −1]) in CSR, and b is the sum of
the bumps. SciPy's `cg` solves it to a relative residual of RTOL, and its answer is recorded here;
the page sends the same system to fsci-sparse, which builds the matrix with its own `diags` and
`kronsum` and solves it with its own `cg` at the same tolerance, and compares the temperatures.

The still, media/live/heat.svg, is the tile's opening state drawn from SciPy's temperatures: the
plate in the tile's palette, its isotherms, the sources, and the column of temperatures beside it.
Every number of the drawing is computed here as overview-live-heat.ts computes it (the palette, the
isotherm levels, the column's bins), so the live drawing lands on the still exactly.
"""

import math

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg

from record import b64, png_uri, still, write

# The grid's side, the sources' radius in nodes, and CG's relative tolerance (atol = 0).
N = 64
R = 5.0
RTOL = 1e-10
# The opening layout: x, y in the picture's node coordinates (the plate's nodes run 0…N+1 across
# and down; the interior unknowns are nodes 1…N) and the strength, + for a heater, − for a sink.
SOURCES = [(19.0, 21.0, 1.0), (45.0, 29.0, 1.0), (27.0, 47.0, -1.0)]
# The source the tile opens with selected.
SELECTED = 0

# The stage's layout, 400×300, as overview-live-heat.ts has it: the plate's square, and the column
# of temperatures beside it, NB bins from the hottest at the top to the coldest at the bottom.
PLATE = (14, 14, 272)
COL = (300, 14, 86, 272)
NB = 68
# Isotherms every M/LEVELS, where M is the largest |temperature|.
LEVELS = 8

# The palette, for u = temperature / M from −1 to 1: inferno for heat, an ice ramp for cold, both
# from the same near-black at zero, the plate's held edges. Eleven stops each, at |u| = 0, 0.1, … 1.
HOT = [(0, 0, 4), (22, 11, 57), (66, 10, 104), (106, 23, 110), (147, 38, 103), (188, 55, 84),
       (221, 81, 58), (243, 120, 25), (252, 165, 10), (246, 215, 70), (252, 255, 164)]
COLD = [(0, 0, 4), (5, 14, 38), (9, 28, 72), (13, 45, 106), (18, 66, 138), (26, 90, 164),
        (38, 117, 186), (58, 146, 204), (90, 176, 220), (140, 206, 234), (205, 235, 248)]


def lut() -> np.ndarray:
    """511 colours, index k for u = (k − 255)/255, as overview-live-heat.ts `LUT` builds them."""
    out = np.zeros((511, 3), dtype=np.uint8)
    for k in range(511):
        u = (k - 255) / 255
        stops = HOT if u >= 0 else COLD
        x = abs(u) * 10
        i = min(9, math.floor(x))
        f = x - i
        a, b = stops[i], stops[i + 1]
        out[k] = [math.floor(a[c] + (b[c] - a[c]) * f + 0.5) for c in range(3)]
    return out


def index(t: float, m: float) -> int:
    """A temperature's place in the palette, as `index` in overview-live-heat.ts."""
    return min(510, max(0, math.floor(255 + 255 * (t / m) + 0.5)))


def system():
    """L and b, as fsci-sparse builds them in engine/src/live/heat.rs."""
    side = -np.ones(N - 1)
    t = sp.diags([side, 2.0 * np.ones(N), side], [-1, 0, 1], shape=(N, N), format="csr")
    lap = sp.kronsum(t, t, format="csr")
    jj, ii = np.meshgrid(np.arange(N), np.arange(N))
    b = np.zeros((N, N))
    r2 = R * R
    for x, y, q in SOURCES:
        dy = (ii + 1).astype(np.float64) - y
        dx = (jj + 1).astype(np.float64) - x
        w = 1.0 - (dx * dx + dy * dy) / r2
        b += np.where(w > 0.0, q * (w * w), 0.0)
    return lap, b.ravel()


def fmt(v: float) -> str:
    return f"{v:.2f}"


def isotherms(g: np.ndarray, m: float) -> str:
    """Marching squares on the (N+2)² node grid at every level k·M/LEVELS inside the field's range,
    one segment per crossing pair, a saddle split by its centre, as `isotherms` in the script."""
    x0, y0, side = PLATE
    s = side / (N + 2)
    lo, hi = float(g.min()), float(g.max())
    levels = [k * m / LEVELS for k in range(-LEVELS + 1, LEVELS) if k != 0 and lo < k * m / LEVELS < hi]
    out = []
    size = N + 2
    for r in range(size - 1):
        for c in range(size - 1):
            a, b_, d, e = g[r, c], g[r, c + 1], g[r + 1, c + 1], g[r + 1, c]  # TL, TR, BR, BL
            cmin, cmax = min(a, b_, d, e), max(a, b_, d, e)
            for lv in levels:
                if lv < cmin or lv > cmax:
                    continue
                pts = []
                # Top, right, bottom, left, each from its first corner to its second.
                for (va, vb, xa, ya, xb, yb) in ((a, b_, c, r, c + 1, r), (b_, d, c + 1, r, c + 1, r + 1),
                                                 (d, e, c + 1, r + 1, c, r + 1), (e, a, c, r + 1, c, r)):
                    if (va > lv) != (vb > lv):
                        f = (lv - va) / (vb - va)
                        pts.append((x0 + (xa + (xb - xa) * f + 0.5) * s, y0 + (ya + (yb - ya) * f + 0.5) * s))
                if len(pts) == 2:
                    pairs = [(0, 1)]
                elif len(pts) == 4:
                    centre = (a + b_ + d + e) / 4
                    pairs = [(0, 1), (2, 3)] if (centre > lv) == (a > lv) else [(0, 3), (1, 2)]
                else:
                    continue
                for i, j in pairs:
                    out.append(f"M{fmt(pts[i][0])} {fmt(pts[i][1])}L{fmt(pts[j][0])} {fmt(pts[j][1])}")
    return "".join(out)


def at(g: np.ndarray, x: float, y: float) -> float:
    """The field at node coordinates (x, y), bilinear between the four nodes around it."""
    c = min(N, max(0, math.floor(x)))
    r = min(N, max(0, math.floor(y)))
    fx, fy = x - c, y - r
    top = g[r, c] + (g[r, c + 1] - g[r, c]) * fx
    bottom = g[r + 1, c] + (g[r + 1, c + 1] - g[r + 1, c]) * fx
    return float(top + (bottom - top) * fy)


def column(t: np.ndarray, g: np.ndarray, m: float, colours: np.ndarray) -> str:
    """How much of the plate sits at each temperature: NB bins from the hottest down to the
    coldest, each bar as long as the log of its count, in the palette's colour for its middle."""
    x, y, w, h = COL
    lo, hi = float(min(t.min(), 0.0)), float(max(t.max(), 0.0))
    step = h / NB
    width = (hi - lo) / NB
    counts = np.zeros(NB, dtype=int)
    for v in t:
        counts[min(NB - 1, max(0, math.floor((hi - v) / width)))] += 1
    top = math.log1p(counts.max())
    out = []
    for k in range(NB):
        if counts[k] == 0:
            continue
        mid = hi - (k + 0.5) * width
        rgb = colours[index(mid, m)]
        length = max(1.0, w * math.log1p(counts[k]) / top)
        out.append(f'<rect x="{x}" y="{fmt(y + k * step)}" width="{fmt(length)}" height="{fmt(step * 0.62)}" fill="rgb({rgb[0]},{rgb[1]},{rgb[2]})"/>')
    # The plate's held edges, zero, as a line across the column.
    zero = y + (hi - 0.0) / (hi - lo) * h
    out.append(f'<path d="M{x - 6} {fmt(zero)}H{x + w}" stroke="#fff" stroke-opacity="0.45" stroke-width="1"/>')
    # The selected source's temperature, a mark beside the column.
    sx, sy, _ = SOURCES[SELECTED]
    ty = y + (hi - at(g, sx, sy)) / (hi - lo) * h
    out.append(f'<path d="M{x - 9} {fmt(ty - 4)}L{x - 3} {fmt(ty)}L{x - 9} {fmt(ty + 4)}Z" fill="#fff"/>')
    return "".join(out)


def markers() -> str:
    """Each source as a ring and a dot over a dark halo; the selected one with four ticks."""
    x0, y0, side = PLATE
    s = side / (N + 2)
    out = []
    for i, (x, y, q) in enumerate(SOURCES):
        cx, cy = x0 + (x + 0.5) * s, y0 + (y + 0.5) * s
        ink = "#fff" if q > 0 else "#c9ecff" if q < 0 else "#9aa7b8"
        out.append(f'<circle cx="{fmt(cx)}" cy="{fmt(cy)}" r="6.5" fill="none" stroke="#05080c" stroke-opacity="0.55" stroke-width="3.4"/>')
        out.append(f'<circle cx="{fmt(cx)}" cy="{fmt(cy)}" r="6.5" fill="none" stroke="{ink}" stroke-width="1.4"/>')
        out.append(f'<circle cx="{fmt(cx)}" cy="{fmt(cy)}" r="1.6" fill="{ink}"/>')
        if i == SELECTED:
            d = f"M{fmt(cx)} {fmt(cy - 10)}v-4M{fmt(cx + 10)} {fmt(cy)}h4M{fmt(cx)} {fmt(cy + 10)}v4M{fmt(cx - 10)} {fmt(cy)}h-4"
            out.append(f'<path d="{d}" stroke="#05080c" stroke-opacity="0.55" stroke-width="3.4" stroke-linecap="round"/>')
            out.append(f'<path d="{d}" stroke="{ink}" stroke-width="1.4" stroke-linecap="round"/>')
    return "".join(out)


def record() -> None:
    lap, b = system()
    steps = [0]

    def count(_x) -> None:
        steps[0] += 1

    t, info = cg(lap, b, rtol=RTOL, atol=0.0, callback=count)
    if info != 0:
        raise SystemExit(f"scipy cg did not converge: info={info}")

    g = np.zeros((N + 2, N + 2))
    g[1:-1, 1:-1] = t.reshape(N, N)
    m = float(np.abs(t).max())
    colours = lut()
    idx = np.clip(np.floor(255 + 255 * (g / m) + 0.5), 0, 510).astype(np.int64)
    pixels = colours[idx]

    x, y, side = PLATE
    still(
        "heat",
        f'<defs><clipPath id="c"><rect x="{x}" y="{y}" width="{side}" height="{side}" rx="8"/></clipPath></defs>'
        f'<image x="{x}" y="{y}" width="{side}" height="{side}" clip-path="url(#c)" preserveAspectRatio="none" href="{png_uri(pixels)}"/>'
        f'<path d="{isotherms(g, m)}" fill="none" stroke="#fff" stroke-opacity="0.26" stroke-width="0.7"/>'
        f'<rect x="{x + 0.5}" y="{y + 0.5}" width="{side - 1}" height="{side - 1}" rx="7.5" fill="none" stroke="rgba(190,210,230,0.22)"/>'
        + markers()
        + column(t, g, m, colours),
    )

    write(
        "live-heat",
        {
            "source": f"a {N}×{N} grid, the 5-point Laplacian as scipy.sparse.kronsum(T, T) of T = diags([−1, 2, −1]) in CSR, "
            f"sources as bumps q(1 − d²/r²)² of radius {R:g} nodes, solved by scipy.sparse.linalg.cg(rtol={RTOL:g}, atol=0)",
            "n": N,
            "r": R,
            "rtol": RTOL,
            "src": [v for s in SOURCES for v in s],
            "selected": SELECTED,
            "nnz": int(lap.nnz),
            # The iterations SciPy's cg took, counted by its callback.
            "iterations": steps[0],
            # scipy.sparse.linalg.cg's temperatures, row by row.
            "t": b64(t),
        },
    )
