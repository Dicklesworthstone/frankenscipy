"""Tile 1, linear algebra: the SVD of a photograph.

The photograph is SciPy's own `scipy.datasets.ascent()`, a public-domain 512×512 picture of people
climbing stairs, which SciPy fetches from its dataset repository and checks against a pinned
SHA-256 (`pooch`). It is averaged over 4×4 blocks to 128×128 and rounded to whole grey levels, and
those integers are the matrix both libraries factor: the page sends them to fsci-linalg, and
SciPy's `svdvals` of the same matrix is recorded here for the page to compare against.

The still, media/live/svd.svg, is the tile's opening state drawn from SciPy's own `svd` of the
same matrix: the rank-K picture, and the singular values with the first K lit. Its layout is the
one overview-live-svd.ts draws in (`SVD_LAYOUT` there), so the live drawing lands on it exactly.
"""

import base64
import math

import numpy as np
from scipy import datasets, linalg

from record import b64, png_uri, still, write

SIDE = 128
# The rank the tile opens at, and so the rank of its still.
K = 20
# The stage's layout, 400×300: the picture's square, and the column of singular values beside it,
# one bar each, longer for larger values on a log scale from 10^LOG[0] to 10^LOG[1].
IMG = (14, 14, 272)
COL = (300, 14, 86, 272)
LOG = (-1.5, 4.2)


def viridis(t: float) -> str:
    stops = [(68, 1, 84), (72, 36, 117), (65, 68, 135), (53, 95, 141), (42, 120, 142), (33, 145, 140),
             (34, 168, 132), (68, 191, 112), (122, 209, 81), (189, 223, 38), (253, 231, 37)]
    x = min(1.0, max(0.0, t)) * 10
    i = min(9, int(x))
    f = x - i
    c = [round(a + (b - a) * f) for a, b in zip(stops[i], stops[i + 1])]
    return f"rgb({c[0]},{c[1]},{c[2]})"


def spectrum(s, k: int) -> str:
    """The column of bars, as overview-live-svd.ts `bars` draws it."""
    x, y, w, h = COL
    step = h / len(s)
    out = []
    for i, v in enumerate(s):
        t = (math.log10(max(v, 10 ** LOG[0])) - LOG[0]) / (LOG[1] - LOG[0])
        length = max(1.0, w * t)
        # Along viridis from yellow at the largest value, dimmed past the first k (`barColour` there).
        fill = viridis(0.97 - 0.8 * i / (len(s) - 1))
        dim = "" if i < k else ' fill-opacity="0.2"'
        out.append(f'<rect x="{x}" y="{y + i * step:.2f}" width="{length:.2f}" height="{step * 0.62:.2f}" fill="{fill}"{dim}/>')
    edge = y + k * step - step * 0.14
    out.append(f'<path d="M{x - 6} {edge:.2f}H{x + w}" stroke="#fff" stroke-width="1.2" stroke-opacity="0.85"/>')
    return "".join(out)


def record() -> None:
    photo = datasets.ascent()
    block = photo.shape[0] // SIDE
    small = photo.reshape(SIDE, block, SIDE, block).mean(axis=(1, 3))
    pixels = np.rint(small).astype(np.uint8)
    a = pixels.astype(np.float64)

    s = linalg.svdvals(a)
    u, sv, vt = linalg.svd(a)
    rank_k = np.clip(np.rint((u[:, :K] * sv[:K]) @ vt[:K]), 0, 255).astype(np.uint8)
    x, y, side = IMG
    still(
        "svd",
        f'<defs><clipPath id="c"><rect x="{x}" y="{y}" width="{side}" height="{side}" rx="8"/></clipPath></defs>'
        f'<image x="{x}" y="{y}" width="{side}" height="{side}" clip-path="url(#c)" href="{png_uri(rank_k)}"/>'
        f'<rect x="{x + 0.5}" y="{y + 0.5}" width="{side - 1}" height="{side - 1}" rx="7.5" fill="none" stroke="rgba(190,210,230,0.22)"/>'
        + spectrum(s, K),
    )

    write(
        "live-svd",
        {
            "source": f"scipy.datasets.ascent(), {photo.shape[0]}×{photo.shape[1]}, averaged over {block}×{block} blocks and rounded to whole grey levels",
            "w": SIDE,
            "h": SIDE,
            "k": K,
            # The pixels row by row, one byte each.
            "pixels": base64.b64encode(pixels.tobytes()).decode(),
            # scipy.linalg.svdvals(pixels as float64), largest first.
            "svdvals": b64(s),
        },
    )
