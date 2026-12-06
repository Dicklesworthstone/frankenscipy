"""Tile 9, spatial, clusters and images: Voronoi cells, k-means and edges, one tab each.

Every input is made here, from fixed seeds, and recorded for the page to send to the engine:

- Voronoi: 40 points spread over the drawing's box by best-candidate sampling (NumPy seed
  POINTS_SEED), in general position. SciPy's `Delaunay` and `Voronoi` (Qhull) of them are recorded:
  the triangles as sorted triples, and the Voronoi vertices in a canonical order, by the sorted
  indices of the points whose cells meet at each, since Qhull's own numbering is an accident of
  its search. The still, media/live/space.svg, is this tab drawn from SciPy's answer.
- k-means: 300 points from five Gaussian blobs (NumPy seed DATA_SEED). For each k from 2 to 8,
  k of the points picked by a seeded `rng.choice` are the initial centroids, as `minit='points'`
  does, and `kmeans2(data, init, iter=ITERS, minit='matrix')` is recorded, so both libraries
  start from the same centroids.
- Edges: SciPy's `ascent` photograph (as the svd tile uses it), a 4:3 crop averaged over 2×2
  blocks to 256×192 whole grey levels; `gaussian_filter` at SIGMA, then
  `generic_gradient_magnitude` with `sobel`, both with SciPy's defaults (mode 'reflect',
  truncate 4). The magnitudes on a grid of every STRIDE-th row and column are recorded.

The layout numbers (BOX, the colours, the radii) are the ones overview-live-space.ts draws with,
so the live drawing lands on the still.
"""

import base64
import math

import numpy as np
from scipy import datasets, ndimage
from scipy.cluster.vq import kmeans2, vq
from scipy.spatial import ConvexHull, Delaunay, KDTree, Voronoi

from record import b64, still, write

# The drawing's box on the 400×300 stage, 4:3, shared by the three tabs: x, y, width, height.
BOX = (16, 12, 368, 276)
# How far an unbounded cell's infinite ridges are carried before the cell is clipped to the box.
FAR = 1e6

# ---- Voronoi ----
N_POINTS = 40
POINTS_SEED = 9
# Points keep this far inside the box, and clear of the chip's corner (bottom left, the stage's
# x < CHIP[0] and y > CHIP[1]).
INSET = 14
CHIP = (300, 256)
# A cell's colour along viridis by the rank of its area, from TONE[0] for the smallest to
# TONE[0] + TONE[1] for the largest.
TONE = (0.05, 0.89)
FILL_OPACITY = 0.76
POINT_R = 2.4
HULL = "rgb(254 240 150)"

# ---- k-means ----
DATA_SEED = 4
# Five blobs: centre x, y, count, the two standard deviations, and the angle of the first.
BLOBS = [
    (92, 84, 70, 26, 13, 0.5),
    (204, 132, 65, 20, 16, -0.3),
    (322, 84, 60, 22, 12, 0.9),
    (310, 204, 55, 17, 25, 0.2),
    (110, 196, 50, 22, 12, -0.6),
]
K = 5
KS = range(2, 9)
INIT_SEED = 41
ITERS = 30

# ---- Edges ----
ROW0 = 72
W, H = 256, 192
SIGMA = 1.5
STRIDE, OFFSET = 4, 2


def viridis(t: float) -> str:
    stops = [(68, 1, 84), (72, 36, 117), (65, 68, 135), (53, 95, 141), (42, 120, 142), (33, 145, 140),
             (34, 168, 132), (68, 191, 112), (122, 209, 81), (189, 223, 38), (253, 231, 37)]
    x = min(1.0, max(0.0, t)) * 10
    i = min(9, int(x))
    f = x - i
    c = [round(a + (b - a) * f) for a, b in zip(stops[i], stops[i + 1])]
    return f"rgb({c[0]},{c[1]},{c[2]})"


# ---------------- Voronoi ----------------

def voronoi_points() -> np.ndarray:
    """Best-candidate sampling: each new point the farthest of 14 random tries from those placed."""
    rng = np.random.default_rng(POINTS_SEED)
    lo = np.array([BOX[0] + INSET, BOX[1] + INSET])
    hi = np.array([BOX[0] + BOX[2] - INSET, BOX[1] + BOX[3] - INSET])
    pts: list[np.ndarray] = []
    while len(pts) < N_POINTS:
        tries = rng.uniform(lo, hi, size=(14, 2))
        tries = tries[~((tries[:, 0] < CHIP[0]) & (tries[:, 1] > CHIP[1]))]
        if not len(tries):
            continue
        if not pts:
            pts.append(tries[0])
            continue
        d = np.min(np.linalg.norm(tries[:, None, :] - np.array(pts)[None], axis=2), axis=1)
        pts.append(tries[int(np.argmax(d))])
    return np.array(pts)


def cell(pts, vertices, region, rays, i, center):
    """Point i's cell before clipping, as space.rs `cell` builds it."""
    poly = [(vertices[v][0], vertices[v][1]) for v in region if v >= 0]
    if -1 in region and rays:
        p = pts[i]
        sx, sy = 0.0, 0.0
        for j, v in rays:
            q = pts[j]
            tx, ty = q[0] - p[0], q[1] - p[1]
            length = math.hypot(tx, ty)
            nx, ny = -ty / length, tx / length
            mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
            sign = -1.0 if (mx - center[0]) * nx + (my - center[1]) * ny < 0 else 1.0
            dx, dy = sign * nx, sign * ny
            poly.append((vertices[v][0] + FAR * dx, vertices[v][1] + FAR * dy))
            sx, sy = sx + dx, sy + dy
        length = math.hypot(sx, sy)
        if length > 1e-12:
            poly.append((p[0] + FAR * sx / length, p[1] + FAR * sy / length))
    m = max(1, len(poly))
    cx = sum(q[0] for q in poly) / m
    cy = sum(q[1] for q in poly) / m
    poly.sort(key=lambda q: math.atan2(q[1] - cy, q[0] - cx))
    return poly


def clip(poly, x0, y0, x1, y1):
    """Sutherland–Hodgman, as space.rs `clip`."""
    for axis, bound, low in ((0, x0, True), (0, x1, False), (1, y0, True), (1, y1, False)):
        if not poly:
            break

        def inside(p):
            return p[axis] >= bound if low else p[axis] <= bound

        def cut(a, b):
            t = (bound - a[axis]) / (b[axis] - a[axis])
            p = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]
            p[axis] = bound
            return tuple(p)

        out = []
        prev = poly[-1]
        for cur in poly:
            ci, pi = inside(cur), inside(prev)
            if ci and pi:
                out.append(cur)
            elif ci:
                out.append(cut(prev, cur))
                out.append(cur)
            elif pi:
                out.append(cut(prev, cur))
            prev = cur
        poly = out
    return poly


def area(poly) -> float:
    twice = 0.0
    for k, a in enumerate(poly):
        b = poly[(k + 1) % len(poly)]
        twice += a[0] * b[1] - b[0] * a[1]
    return abs(twice) / 2


def cells(pts, vor):
    n = len(pts)
    center = (sum(p[0] for p in pts) / n, sum(p[1] for p in pts) / n)
    rays = [[] for _ in range(n)]
    for (a, b), ridge in zip(vor.ridge_points, vor.ridge_vertices):
        if -1 in ridge:
            v = next((v for v in ridge if v >= 0), None)
            if v is not None:
                rays[a].append((int(b), v))
                rays[b].append((int(a), v))
    x0, y0, w, h = BOX
    return [clip(cell(pts, vor.vertices, vor.regions[vor.point_region[i]], rays[i], i, center), x0, y0, x0 + w, y0 + h) for i in range(n)]


def cell_tones(areas) -> list[float]:
    """Each cell's place along viridis, overview-live-space.ts `tones`: by its area's rank, the
    smallest darkest."""
    n = len(areas)
    order = sorted(range(n), key=lambda i: areas[i])
    rank = [0] * n
    for r, i in enumerate(order):
        rank[i] = r
    return [TONE[0] + TONE[1] * rank[i] / max(1, n - 1) for i in range(n)]


def voronoi_reference(pts):
    """SciPy's answer: canonical vertices (flat), canonical triangles (flat), mean NN distance, triangle count."""
    vor = Voronoi(pts)
    tri = Delaunay(pts)
    owners = [[] for _ in range(len(vor.vertices))]
    for i in range(len(pts)):
        for v in vor.regions[vor.point_region[i]]:
            if v >= 0:
                owners[v].append(i)
    order = sorted(range(len(owners)), key=lambda v: sorted(owners[v]))
    vertices = vor.vertices[order].ravel()
    triangles = [int(i) for t in sorted(sorted(int(i) for i in s) for s in tri.simplices) for i in t]
    d, _ = KDTree(pts).query(pts, k=2)
    return vertices, triangles, float(d[:, 1].mean()), len(tri.simplices)


def voronoi_still(pts) -> str:
    vor = Voronoi(pts)
    tri = Delaunay(pts)
    hull = ConvexHull(pts)
    polys = cells(pts, vor)
    f = lambda v: f"{v:.2f}"  # noqa: E731
    out = []
    tones = cell_tones([area(p) for p in polys])
    for poly, t in zip(polys, tones):
        if poly:
            d = "M" + "L".join(f"{f(x)} {f(y)}" for x, y in poly) + "Z"
            out.append(f'<path d="{d}" fill="{viridis(t)}" fill-opacity="{FILL_OPACITY}"/>')
    edges = sorted({(min(a, b), max(a, b)) for s in tri.simplices for a, b in ((s[0], s[1]), (s[1], s[2]), (s[2], s[0]))})
    tri_d = "".join(f"M{f(pts[a][0])} {f(pts[a][1])}L{f(pts[b][0])} {f(pts[b][1])}" for a, b in edges)
    hull_d = "M" + "L".join(f"{f(pts[v][0])} {f(pts[v][1])}" for v in hull.vertices) + "Z"
    dots = "".join(f"M{f(x - POINT_R)} {f(y)}a{POINT_R} {POINT_R} 0 1 0 {2 * POINT_R} 0a{POINT_R} {POINT_R} 0 1 0 {-2 * POINT_R} 0" for x, y in pts)
    x, y, w, h = BOX
    return (
        f'<defs><clipPath id="c"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8"/></clipPath></defs>'
        f'<g clip-path="url(#c)"><rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#03060a"/>'
        f'<g stroke="#05080c" stroke-width="1.6" stroke-linejoin="round">{"".join(out)}</g>'
        f'<path d="{tri_d}" fill="none" stroke="#fff" stroke-opacity="0.34" stroke-width="0.75"/>'
        f'<path d="{hull_d}" fill="none" stroke="{HULL}" stroke-width="1.6" stroke-linejoin="round"/>'
        f'<path d="{dots}" fill="#fff" stroke="#05080c" stroke-width="1"/></g>'
        f'<rect x="{x + 0.5}" y="{y + 0.5}" width="{w - 1}" height="{h - 1}" rx="7.5" fill="none" stroke="rgba(190,210,230,0.22)"/>'
    )


# ---------------- k-means ----------------

def kmeans_data() -> np.ndarray:
    rng = np.random.default_rng(DATA_SEED)
    out = []
    for cx, cy, n, s1, s2, angle in BLOBS:
        z = rng.standard_normal((n, 2)) * np.array([s1, s2])
        c, s = math.cos(angle), math.sin(angle)
        out.append(z @ np.array([[c, s], [-s, c]]) + np.array([cx, cy]))
    data = np.vstack(out)
    x0, y0, w, h = BOX
    return np.clip(data, [x0 + 6, y0 + 6], [x0 + w - 6, y0 + h - 6])


def kmeans_init(k: int) -> np.ndarray:
    """The indices of the points that start as centroids, as `minit='points'` picks them."""
    rng = np.random.default_rng(INIT_SEED * 100 + k)
    return np.sort(rng.choice(len(kmeans_data()), size=k, replace=False))


def kmeans_reference(data, k):
    init = data[kmeans_init(k)]
    centroids, _ = kmeans2(data, init, iter=ITERS, minit="matrix")
    _, dist = vq(data, centroids)
    # The iterations until the labels stop changing, as the page animates them.
    book, last, steps = init, None, 0
    for _ in range(ITERS):
        nxt, lab = kmeans2(data, book, iter=1, minit="matrix")
        if last is not None and np.array_equal(lab, last):
            break
        book, last, steps = nxt, lab, steps + 1
    return centroids, float(np.sum(dist**2)), steps


# ---------------- Edges ----------------

def edge_pixels() -> np.ndarray:
    photo = datasets.ascent()
    crop = photo[ROW0 : ROW0 + 2 * H, : 2 * W].astype(np.float64)
    return np.rint(crop.reshape(H, 2, W, 2).mean(axis=(1, 3))).astype(np.uint8)


def edge_reference(px, sigma):
    smooth = ndimage.gaussian_filter(px.astype(np.float64), sigma)
    return ndimage.generic_gradient_magnitude(smooth, ndimage.sobel)


def record() -> None:
    import warnings

    pts = voronoi_points()
    vertices, triangles, nn, ntri = voronoi_reference(pts)
    still("space", voronoi_still(pts))

    data = kmeans_data()
    inits, centroids, inertias, steps = {}, {}, {}, {}
    with warnings.catch_warnings():
        # kmeans2 warns when a cluster empties; the empty cluster keeps its centroid, as in fsci.
        warnings.simplefilter("ignore")
        for k in KS:
            c, inertia, s = kmeans_reference(data, k)
            inits[str(k)] = [int(i) for i in kmeans_init(k)]
            centroids[str(k)] = b64(c.ravel())
            inertias[str(k)] = inertia
            steps[str(k)] = s

    px = edge_pixels()
    mag = edge_reference(px, SIGMA)

    write(
        "live-space",
        {
            "box": list(BOX),
            "voronoi": {
                "source": f"{N_POINTS} points by best-candidate sampling, numpy.random.default_rng({POINTS_SEED}); scipy.spatial.Delaunay and Voronoi (Qhull)",
                # The points, x and y in turn.
                "points": b64(pts.ravel()),
                # The Voronoi vertices, x and y in turn, ordered by the sorted indices of the points whose cells meet there.
                "vertices": b64(vertices),
                # The Delaunay triangles, each sorted, in sorted order, flattened.
                "triangles": triangles,
                "ntri": ntri,
                # The mean distance from each point to its nearest neighbour (KDTree.query, k=2).
                "nn": nn,
            },
            "kmeans": {
                "source": f"{len(data)} points from {len(BLOBS)} Gaussian blobs, numpy.random.default_rng({DATA_SEED}); scipy.cluster.vq.kmeans2(data, init, iter={ITERS}, minit='matrix')",
                "data": b64(data.ravel()),
                "k": K,
                "iter": ITERS,
                # For each k, the indices of the points that start as centroids (numpy.random.default_rng(100 * INIT_SEED + k).choice).
                "init": inits,
                # kmeans2's centroids for each k, x and y in turn, in the order of `init`.
                "centroids": centroids,
                "inertia": inertias,
                "steps": steps,
            },
            "edges": {
                "source": f"scipy.datasets.ascent(), rows {ROW0}–{ROW0 + 2 * H - 1} and columns 0–{2 * W - 1}, averaged over 2×2 blocks and rounded; ndimage.generic_gradient_magnitude(ndimage.gaussian_filter(pixels, sigma), ndimage.sobel)",
                "w": W,
                "h": H,
                # The pixels row by row, one byte each.
                "pixels": base64.b64encode(px.tobytes()).decode(),
                "sigma": SIGMA,
                "stride": STRIDE,
                "offset": OFFSET,
                # The gradient magnitude at rows and columns OFFSET, OFFSET + STRIDE, ..., row by row.
                "sample": b64(mag[OFFSET::STRIDE, OFFSET::STRIDE].ravel()),
            },
        },
    )
