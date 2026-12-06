"""Tile 5, special functions: the complex Gamma function, domain-coloured.

The tile evaluates Γ(z), 1/Γ(z) or log Γ(z) with fsci-special at the centre of every cell of a
200×150 grid over Re z ∈ [−5.5, 4.5], Im z ∈ [−3.75, 3.75], and colours each point by its value
w: the hue is arg w, and the brightness steps in bands, one for each factor of e in |w|.

This records, for each of the three functions, SciPy's `gamma`, `rgamma` and `loggamma` at a
sample of the grid (every tenth point along each axis, 300 points) and at the probe's opening
point, for the page to compare with fsci-special's answers at the same points. It records the
colour wheel the page paints with, and it draws the still, media/live/gamma.svg, from SciPy's
`gamma` on the whole grid, packed and painted exactly as overview-live-gamma.ts packs and paints
the engine's answer (`pack`, `paint`), so that the live picture lands on it.
"""

import base64

import numpy as np
from scipy import special

from record import b64, png_uri, still, write

# The grid and its window, as overview-live-gamma.ts asks for them (`GRID`).
W, H = 200, 150
X0, X1, Y0, Y1 = -5.5, 4.5, -3.75, 3.75
# The plot's place on the 400×300 stage, 4:3 like the window: x, y, width, height (`PLOT` there).
PLOT = (16, 12, 368, 276)
# Every tenth point along each axis, from the fifth: the sample compared with SciPy.
STEP, FROM = 10, 5
# Where the probe opens.
PROBE = (1.5, 2.0)
# The painting: bands of width S in ln|w|, darkened by DEPTH at the bottom of each, and the
# whole picture dimmed by up to TREND where |w| is far below e^MID (overview-live-gamma.ts `paint`).
S, DEPTH, TREND, MID, SPREAD = 1.0, 0.6, 0.8, -3.0, 2.5
# The colour wheel's place in the plot's top-right corner, its centre and its radii (`WHEEL` there).
WHEEL = (358, 37, 15, 9)
# The colour wheel's stops, sRGB, a closed loop interpolated in OKLab: arg w = 0 at the first.
STOPS = ["#f9c74f", "#f3722c", "#d1495b", "#8f3fa8", "#3a5bd9", "#0fb5ae", "#7bd389"]
FUNCTIONS = {"gamma": special.gamma, "rgamma": special.rgamma, "loggamma": special.loggamma}


def grid() -> np.ndarray:
    """The cell centres, row by row from the top, as the engine lays them out (live/gamma.rs)."""
    dx = (X1 - X0) / W
    dy = (Y1 - Y0) / H
    x = X0 + (np.arange(W) + 0.5) * dx
    y = Y1 - (np.arange(H) + 0.5) * dy
    return x[None, :] + 1j * y[:, None]


def sample() -> np.ndarray:
    """The points compared with SciPy: the sample of the grid, then the probe's opening point."""
    z = grid()[FROM::STEP, FROM::STEP].ravel()
    return np.concatenate([z, [complex(*PROBE)]])


# ---------- The colour wheel ----------
M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])


def wheel(n: int = 256) -> np.ndarray:
    """n colours round the loop of STOPS, as sRGB bytes: a Catmull-Rom path through the stops in
    OKLab, so that the hue turns smoothly and evenly with the phase."""
    rgb = np.array([[int(s[i : i + 2], 16) for i in (1, 3, 5)] for s in STOPS]) / 255
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    lab = np.cbrt(lin @ M1.T) @ M2.T
    k = len(STOPS)
    t = np.arange(n) / n * k
    i = np.floor(t).astype(int)
    f = (t - i)[:, None]
    p0, p1, p2, p3 = lab[(i - 1) % k], lab[i % k], lab[(i + 1) % k], lab[(i + 2) % k]
    path = 0.5 * (2 * p1 + (p2 - p0) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f**2 + (3 * p1 - p0 - 3 * p2 + p3) * f**3)
    out = np.clip((path @ np.linalg.inv(M2).T) ** 3 @ np.linalg.inv(M1).T, 0, 1)
    enc = np.where(out <= 0.0031308, 12.92 * out, 1.055 * out ** (1 / 2.4) - 0.055)
    return np.round(enc * 255).astype(np.uint8)


# ---------- Packing and painting, as the engine packs and the page paints ----------
def rust_round(x):
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def pack(w: np.ndarray):
    """ln|w| as u16 on the scale of its finite range (0 for a value that is not finite), and arg w
    as a byte, 256 to the turn: live/gamma.rs `pack`."""
    logs = np.log(np.abs(w))
    finite = np.isfinite(logs)
    lo, hi = logs[finite].min(), logs[finite].max()
    q = np.where(finite, rust_round(1.0 + (np.where(finite, logs, lo) - lo) / (hi - lo) * 65534.0), 0).astype(np.uint16)
    a = np.angle(w)
    ph = (rust_round(a / (2 * np.pi) * 256.0).astype(np.int64) % 256).astype(np.uint8)
    return q, ph, lo, hi


def paint(q: np.ndarray, ph: np.ndarray, lo: float, hi: float, lut: np.ndarray) -> np.ndarray:
    """The picture, h×w×3 bytes: overview-live-gamma.ts `paint`, step for step."""
    lm = lo + (q.astype(float) - 1) * ((hi - lo) / 65534)
    u = lm / S
    gy, gx = np.gradient(u)
    fw = np.maximum(np.hypot(gx, gy), 1e-4)

    def F(x):  # the integral of the sawtooth frac(x)
        fl = np.floor(x)
        return fl / 2 + (x - fl) ** 2 / 2

    # The sawtooth averaged over the cell: band edges drawn smooth, and rings packed tighter than
    # the grid (near a pole or a zero) fade to an even tone rather than alias.
    p = (F(u + fw / 2) - F(u - fw / 2)) / fw
    shade = (1 - DEPTH * (1 - p)) * (1 - TREND + TREND / (1 + np.exp(-(lm - MID) / SPREAD)))
    rgb = lut[ph].astype(float) * shade[..., None]
    rgb[q == 0] = 0
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


def legend(lut: np.ndarray, phase: float) -> str:
    """The colour wheel in the corner and its needle at the probe's phase, as the page draws them."""
    x, y, r, inner = WHEEL
    k_all = 48

    def p(rad, a):
        return f"{x + rad * np.cos(a):.2f} {y - rad * np.sin(a):.2f}"

    out = [f'<circle cx="{x}" cy="{y}" r="{r + 2.5}" fill="rgb(5,8,12)" fill-opacity="0.7" stroke="rgb(190,210,230)" stroke-opacity="0.25"/>']
    for k in range(k_all):
        a0 = k / k_all * 2 * np.pi
        a1 = (k + 1.05) / k_all * 2 * np.pi
        c = lut[int(np.floor(((k + 0.5) / k_all * 256) % 256 + 0.5))]
        out.append(
            f'<path fill="rgb({c[0]},{c[1]},{c[2]})" d="M{p(inner, a0)}L{p(r, a0)}A{r} {r} 0 0 0 {p(r, a1)}L{p(inner, a1)}A{inner} {inner} 0 0 1 {p(inner, a0)}Z"/>'
        )
    out.append(
        f'<path d="M{x + inner - 3} {y}H{x + r + 3}" stroke="#fff" stroke-width="2" stroke-linecap="round" transform="rotate({-phase * 180 / np.pi:.2f} {x} {y})"/>'
    )
    return "".join(out)


def record() -> None:
    z = grid()
    lut = wheel()
    q, ph, lo, hi = pack(special.gamma(z))
    pixels = paint(q, ph, lo, hi, lut)

    # The picture fills the plot, one grid point to a cell 1.84 units square. Its PNG carries one
    # more row and column on every side, copies of the edge, so that the browser's smoothing at the
    # edge blends with the picture rather than with nothing, as the canvas's does; the plot's
    # rounded rectangle clips it.
    x, y, pw, ph_ = PLOT
    cell = pw / W
    padded = np.pad(pixels, ((1, 1), (1, 1), (0, 0)), mode="edge")
    # The probe's mark at its opening point, as the page draws it (`mark`), without its label.
    px = x + (PROBE[0] - X0) / (X1 - X0) * pw
    py = y + (Y1 - PROBE[1]) / (Y1 - Y0) * ph_
    ticks = "".join(
        f"M{px + dx * 8:.2f} {py + dy * 8:.2f}L{px + dx * 15:.2f} {py + dy * 15:.2f}" for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
    )
    still(
        "gamma",
        f'<defs><clipPath id="c"><rect x="{x}" y="{y}" width="{pw}" height="{ph_}" rx="8"/></clipPath></defs>'
        f'<image x="{x - cell:.2f}" y="{y - cell:.2f}" width="{pw + 2 * cell:.2f}" height="{ph_ + 2 * cell:.2f}" preserveAspectRatio="none" clip-path="url(#c)" href="{png_uri(padded)}"/>'
        f'<rect x="{x + 0.5}" y="{y + 0.5}" width="{pw - 1}" height="{ph_ - 1}" rx="7.5" fill="none" stroke="rgba(190,210,230,0.22)"/>'
        f'<g fill="none" stroke-linecap="round">'
        f'<path d="{ticks}" stroke="#05080c" stroke-opacity="0.55" stroke-width="4"/>'
        f'<circle cx="{px:.2f}" cy="{py:.2f}" r="5" stroke="#05080c" stroke-opacity="0.55" stroke-width="4"/>'
        f'<path d="{ticks}" stroke="#fff" stroke-width="1.5"/>'
        f'<circle cx="{px:.2f}" cy="{py:.2f}" r="5" stroke="#fff" stroke-width="1.5"/></g>'
        + legend(lut, float(np.angle(special.gamma(complex(*PROBE))))),
    )

    pts = sample()
    values = {}
    for name, fn in FUNCTIONS.items():
        w = fn(pts)
        values[name] = b64(np.stack([w.real, w.imag], axis=1).ravel())
    write(
        "live-gamma",
        {
            "grid": {"w": W, "h": H, "x0": X0, "x1": X1, "y0": Y0, "y1": Y1},
            "probe": list(PROBE),
            # The compared points, [re, im, …] as doubles: every tenth grid point along each axis
            # from the fifth, row by row from the top, then the probe's opening point.
            "at": b64(np.stack([pts.real, pts.imag], axis=1).ravel()),
            # scipy.special.gamma, rgamma and loggamma at those points, [re, im, …] as doubles.
            "values": values,
            # The colour wheel, 256 sRGB triples from arg w = 0 round the turn.
            "wheel": base64.b64encode(lut.tobytes()).decode(),
        },
    )
