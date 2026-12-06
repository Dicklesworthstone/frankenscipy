"""Tile 6, statistics: fit a distribution to a sample.

The samples are NumPy's: `numpy.random.default_rng(seed).gamma(2.5, 1.6, 5000)` for each of four
seeds, rounded to three decimals as a measurement would be, and stored as whole thousandths (u16),
which is exactly what the page sends fsci-stats: both libraries fit the same doubles, k / 1000.
The page's slider takes the first n values of a sample, so one recorded sample serves every size.

For every seed and every size the slider offers, SciPy's answers are recorded here for the page to
compare against: `scipy.stats.gamma.fit(x, floc=0)` (SciPy solves log(a) − ψ(a) = log(mean) −
mean(log x) with brentq, then scale = mean / a), `scipy.stats.kstest(x, "gamma", args=(a, 0,
scale))` against that fit, `scipy.stats.kstwo(n).isf(0.05)` for the test's 5% band, and
`scipy.stats.gaussian_kde(x)` (Scott's rule) at every half unit of the drawing's grid, 0 to 13.

The still, media/live/dist.svg, is the tile's opening state drawn from SciPy's answers for the
opening seed and size, in the layout overview-live-dist.ts draws in, so the live drawing lands on
it exactly: the histogram, the true density, the KDE, the fitted density, and the KS bridge.
"""

import base64
import math

import numpy as np
from scipy import stats

from record import b64, still, write

# The distribution the samples are drawn from, and how they are drawn and recorded.
A, SCALE = 2.5, 1.6
SEEDS = [1, 2, 3, 4]
MAX_N = 5000
PER = 1000
SIZES = [50, 100, 200, 500, 1000, 2000, 5000]
# The tile opens on the first seed's first 1,000 values.
OPEN_SEED, OPEN_SIZE = 0, 4
# The curves' grid, numpy.linspace(LO, HI, POINTS), and the KDE's comparison points, every
# EVERY-th point of it.
LO, HI, POINTS, EVERY = 0.0, 13.0, 209, 8

# The stage's layout, 400×300, as overview-live-dist.ts has it. The density plot: data x from LO
# to HI across X0…X1, density 0 at BASE up to YMAX at TOP.
X0, X1, BASE, TOP, YMAX = 16.0, 386.0, 250.0, 22.0, 0.26
# The KS panel in the top right: its box, and inside it the bridge, ECDF − cdf for x in SPAN across
# BX0…BX1, in SPAN[2] columns, zero at BMID and ±1 bridge scale at BMID ∓ BHALF.
PANEL = (236.0, 14.0, 150.0, 96.0)
SPAN = (0.0, 12.0, 130)
BX0, BX1, BMID, BHALF = 246.0, 376.0, 70.0, 30.0
# Colours, as the script's.
MLE, KDE, TRUE, GAP = "#ffffff", "#c8e04a", "rgba(233,238,245,0.62)", "#fde725"
BAND = "rgb(95,211,141)"
# The bars' colour runs along viridis from T0 at LO to T1 at HI, and their opacity from FADE[0] at
# TOP to FADE[1] at BASE.
T0, T1 = 0.3, 1.0
FADE = (1.0, 0.5)


def bins(n: int) -> int:
    """The histogram's bins for n values: the Rice rule, ⌈2∛n⌉."""
    return math.ceil(2 * round(n ** (1 / 3), 9))


def viridis(t: float) -> str:
    stops = [(68, 1, 84), (72, 36, 117), (65, 68, 135), (53, 95, 141), (42, 120, 142), (33, 145, 140),
             (34, 168, 132), (68, 191, 112), (122, 209, 81), (189, 223, 38), (253, 231, 37)]
    x = min(1.0, max(0.0, t)) * 10
    i = min(9, int(x))
    f = x - i
    c = [round(a + (b - a) * f) for a, b in zip(stops[i], stops[i + 1])]
    return f"rgb({c[0]},{c[1]},{c[2]})"


def px(x: float) -> float:
    return X0 + (x - LO) / (HI - LO) * (X1 - X0)


def py(v: float) -> float:
    return BASE - v / YMAX * (BASE - TOP)


def curve(xs, vs) -> str:
    return "M" + "L".join(f"{px(x):.2f} {py(v):.2f}" for x, v in zip(xs, vs))


def histogram(x: np.ndarray, k: int) -> tuple[str, str]:
    """The bars and their tops, as overview-live-dist.ts `histogram` draws them: each bin's density
    is its count over n and its width, so the bars and the curves share one scale."""
    counts, edges = np.histogram(x, bins=k, range=(LO, HI))
    width = (HI - LO) / k
    bars, tops = [], []
    for c, e0, e1 in zip(counts, edges[:-1], edges[1:]):
        if c == 0:
            continue
        y = py(c / (len(x) * width))
        bars.append(f"M{px(e0) + 0.5:.2f} {BASE}V{y:.2f}H{px(e1) - 0.5:.2f}V{BASE}Z")
        tops.append(f"M{px(e0) + 0.5:.2f} {y:.2f}H{px(e1) - 0.5:.2f}")
    return "".join(bars), "".join(tops)


def bridge(x: np.ndarray, cdf) -> tuple[np.ndarray, np.ndarray, float, float]:
    """The KS bridge, ECDF − cdf, as engine/src/live/dist.rs reduces it: its lowest and highest value
    in each column of SPAN, and where its largest size is attained."""
    lo, hi, cols = SPAN
    s = np.sort(x)
    n = len(s)
    c = cdf(s)
    width = (hi - lo) / cols
    low = np.full(cols, np.inf)
    high = np.full(cols, -np.inf)
    gap = (0.0, math.nan, math.nan)
    for i in range(n):
        for e in (i / n, (i + 1) / n):
            d = e - c[i]
            if abs(d) > gap[0]:
                gap = (abs(d), s[i], d)
            if lo <= s[i] < hi:
                j = min(cols - 1, int((s[i] - lo) / width))
                low[j] = min(low[j], d)
                high[j] = max(high[j], d)
    edges = np.array([lo + j * width for j in range(cols + 1)])
    for j, (e, f) in enumerate(zip(edges, cdf(edges))):
        d = np.searchsorted(s, e, side="right") / n - f
        for k in (j - 1, j):
            if 0 <= k < cols:
                low[k] = min(low[k], d)
                high[k] = max(high[k], d)
    return low, high, gap[1], gap[2]


def panel(low, high, band: float, gap_x: float, gap_d: float) -> str:
    """The KS panel, as overview-live-dist.ts `panel` draws it: the 5% band, zero, the bridge as a
    ribbon from its lows to its highs, and the largest gap marked."""
    x, y, w, h = PANEL
    lo, hi, cols = SPAN
    scale = 1.3 * max(band, abs(gap_d))
    by = lambda d: BMID - d / scale * BHALF  # noqa: E731
    bx = lambda v: BX0 + (v - lo) / (hi - lo) * (BX1 - BX0)  # noqa: E731
    step = (BX1 - BX0) / cols
    top = [f"{BX0 + (j + 0.5) * step:.2f} {by(high[j]):.2f}" for j in range(cols)]
    bottom = [f"{BX0 + (j + 0.5) * step:.2f} {by(low[j]):.2f}" for j in reversed(range(cols))]
    gx, gy = bx(min(max(gap_x, lo), hi)), by(gap_d)
    return (
        f'<rect x="{x + 0.5}" y="{y + 0.5}" width="{w - 1}" height="{h - 1}" rx="7.5" fill="rgba(3,6,10,0.8)" stroke="rgba(190,210,230,0.16)"/>'
        f'<rect x="{BX0}" y="{by(band):.2f}" width="{BX1 - BX0}" height="{by(-band) - by(band):.2f}" fill="{BAND}" fill-opacity="0.1"/>'
        f'<path d="M{BX0} {by(band):.2f}H{BX1}M{BX0} {by(-band):.2f}H{BX1}" stroke="{BAND}" stroke-opacity="0.55" stroke-dasharray="3 3"/>'
        f'<path d="M{BX0} {BMID}H{BX1}" stroke="rgba(190,210,230,0.3)" stroke-width="0.8"/>'
        f'<path d="M{"L".join(top + bottom)}Z" fill="#e9eef5" stroke="#e9eef5" stroke-width="0.9" stroke-linejoin="round"/>'
        f'<path d="M{gx:.2f} {BMID}V{gy:.2f}" stroke="{GAP}" stroke-width="1.2"/>'
        f'<circle cx="{gx:.2f}" cy="{gy:.2f}" r="2.6" fill="{GAP}" stroke="#05080c"/>'
    )


def gradient() -> str:
    """The bars' colour along x, and their fade from the top of the plot to its base (`FADE`)."""
    stops = "".join(f'<stop offset="{j / 8}" stop-color="{viridis(T0 + (T1 - T0) * j / 8)}"/>' for j in range(9))
    return (
        f'<linearGradient id="t" gradientUnits="userSpaceOnUse" x1="{X0}" y1="0" x2="{X1}" y2="0">{stops}</linearGradient>'
        f'<linearGradient id="f" gradientUnits="userSpaceOnUse" x1="0" y1="{TOP}" x2="0" y2="{BASE}"><stop offset="0" stop-color="#fff" stop-opacity="{FADE[0]}"/><stop offset="1" stop-color="#fff" stop-opacity="{FADE[1]}"/></linearGradient>'
        f'<mask id="m" maskUnits="userSpaceOnUse" x="0" y="0" width="400" height="300"><rect width="400" height="300" fill="url(#f)"/></mask>'
    )


def record() -> None:
    grid = np.linspace(LO, HI, POINTS)
    truth = stats.gamma(A, scale=SCALE).pdf(grid)
    samples, answers = [], []
    for seed in SEEDS:
        draws = np.rint(np.random.default_rng(seed).gamma(A, SCALE, MAX_N) * PER)
        assert draws.min() >= 1 and draws.max() < 2**16, "a value is outside what a u16 of thousandths holds"
        k = draws.astype("<u2")
        samples.append(base64.b64encode(k.tobytes()).decode())
        x_all = k.astype(np.float64) / PER
        for n in SIZES:
            x = x_all[:n]
            a, loc, scale = stats.gamma.fit(x, floc=0)
            ks = stats.kstest(x, "gamma", args=(a, 0, scale))
            band = stats.kstwo(n).isf(0.05)
            kde = stats.gaussian_kde(x)(grid[::EVERY])
            answers.append([a, scale, ks.statistic, ks.pvalue, band, *kde])
            if (seed, n) == (SEEDS[OPEN_SEED], SIZES[OPEN_SIZE]):
                fitted = stats.gamma(a, scale=scale)
                bars, tops = histogram(x, bins(n))
                low, high, gap_x, gap_d = bridge(x, fitted.cdf)
                body = (
                    f"<defs>{gradient()}</defs>"
                    f'<path d="M{X0} {BASE + 0.5}H{X1}" stroke="rgba(190,210,230,0.28)"/>'
                    f'<path d="{bars}" fill="url(#t)" mask="url(#m)"/>'
                    f'<path d="{tops}" stroke="url(#t)" stroke-width="1.5" fill="none"/>'
                    f'<path d="{curve(grid, truth)}" fill="none" stroke="{TRUE}" stroke-width="1.4" stroke-dasharray="5 4"/>'
                    f'<path d="{curve(grid, gaussian(x, grid))}" fill="none" stroke="{KDE}" stroke-width="1.6" stroke-linejoin="round"/>'
                    f'<path d="{curve(grid, fitted.pdf(grid))}" fill="none" stroke="{MLE}" stroke-width="2.4" stroke-linejoin="round"/>'
                    + panel(low, high, band, gap_x, gap_d)
                )
                still("dist", body)
    width = 5 + len(grid[::EVERY])
    write(
        "live-dist",
        {
            "source": f"numpy.random.default_rng(seed).gamma({A}, {SCALE}, {MAX_N}) for seeds {SEEDS}, rounded to thousandths; a size n takes the first n values",
            "a": A,
            "scale": SCALE,
            "per": PER,
            "seeds": SEEDS,
            "sizes": SIZES,
            "bins": [bins(n) for n in SIZES],
            "open": [OPEN_SEED, OPEN_SIZE],
            "grid": [LO, HI, POINTS, EVERY],
            "span": list(SPAN),
            # Each seed's sample: whole thousandths, little-endian u16, base64.
            "samples": samples,
            # For each seed, then each size: shape a, scale, KS statistic, KS p-value, the 5% band,
            # and the KDE at grid[::EVERY]; `width` doubles each, base64 of float64.
            "width": width,
            "scipy": b64(np.array(answers, dtype=np.float64).ravel()),
        },
    )


def gaussian(x: np.ndarray, grid: np.ndarray) -> np.ndarray:
    return stats.gaussian_kde(x)(grid)
