//! Tile 9, spatial, clusters and images: one op with a `mode` per tab of the tile.
//!
//! - `voronoi`: fsci-spatial's Delaunay triangulation, Voronoi diagram and convex hull of the
//!   page's points, and a KDTree for their mean nearest-neighbour distance. Each Voronoi cell is
//!   sent as a polygon clipped to the drawing's box, built from the crate's own vertices; an
//!   unbounded cell's two infinite ridges run outward as SciPy's `voronoi_plot_2d` draws them.
//! - `nearest`: the KDTree's nearest point to the pointer, for the hover.
//! - `kmeans`: fsci-cluster's `kmeans2` from the page's initial centroids (SciPy's
//!   `minit='matrix'`), once for the answer compared with SciPy, and one iteration at a time
//!   for the drawing, until the labels stop changing.
//! - `edges`: fsci-ndimage's Gaussian smoothing (`gaussian_filter1d` along each axis, as SciPy's
//!   `gaussian_filter` runs it), then `generic_gradient_magnitude` with `sobel` along both axes,
//!   and `label` of the strongest edges.
//!
//! tools/rec_live_space.py records SciPy's answers for the default inputs and draws the still
//! with the same polygon construction as `cell` here.

use fsci_cluster::{kmeans2, vq};
use fsci_ndimage::{BoundaryMode, NdArray, gaussian_filter1d, generic_gradient_magnitude, label, sobel};
use fsci_spatial::{ConvexHull, Delaunay, KDTree, Voronoi};
use serde_json::{Value, json};

use super::{b64_f32, b64_f64, bytes_b64, timed};
use crate::num::{b_or, f, nums, s, u, vec};

/// The most points the Voronoi tab sends, and the most the k-means tab clusters.
const MAX_POINTS: usize = 200;
const MAX_DATA: usize = 1000;
const MAX_K: usize = 8;
/// How far an unbounded cell's infinite ridges are carried before the cell is clipped to the box.
const FAR: f64 = 1e6;

pub fn handle(req: &Value) -> Result<Value, String> {
    match s(req, "mode")? {
        "voronoi" => voronoi(req),
        "nearest" => nearest(req),
        "kmeans" => kmeans(req),
        "edges" => edges(req),
        other => Err(format!("the space tile has no mode {other:?}; it has voronoi, nearest, kmeans and edges")),
    }
}

/// `points` as `[x0, y0, x1, y1, ...]`, at least three of them.
fn points(req: &Value) -> Result<Vec<Vec<f64>>, String> {
    let flat = vec(req, "points", 2 * MAX_POINTS)?;
    if flat.len() % 2 != 0 || flat.len() < 6 {
        return Err(format!("points holds {} numbers; it needs x and y for at least three points", flat.len()));
    }
    Ok(pairs(&flat))
}

/* ---------- Voronoi ---------- */

/// `{points, box: [x, y, w, h], compare}` → the diagram for drawing: `cells` (every cell's
/// clipped polygon, base64 f32, `counts[i]` corners for point i), `areas` (f32), `edges` (the
/// Delaunay triangulation's edges as index pairs), `hull` (counterclockwise), `ntri`, `nn` (the
/// mean distance from a point to its nearest neighbour) and `ms`, the crates' time. With
/// `compare`, also `vertices`, the Voronoi vertices in a canonical order (by the sorted indices of
/// the points whose cells meet there), and `triangles`, the Delaunay simplices as sorted triples in
/// sorted order, exactly, for the comparison with SciPy's Qhull.
fn voronoi(req: &Value) -> Result<Value, String> {
    let pts = points(req)?;
    let bx = vec(req, "box", 4)?;
    if bx.len() != 4 || bx[2] <= 0.0 || bx[3] <= 0.0 {
        return Err("box must be [x, y, width, height]".into());
    }
    let (solved, ms) = timed(|| -> Result<_, String> {
        let tri = Delaunay::new(&pts).map_err(|e| format!("Delaunay: {e}"))?;
        let vor = Voronoi::new(&pts).map_err(|e| format!("Voronoi: {e}"))?;
        let hull = ConvexHull::new(&pts).map_err(|e| format!("ConvexHull: {e}"))?;
        let tree = KDTree::new(&pts).map_err(|e| format!("KDTree: {e}"))?;
        let mut nn = 0.0;
        for p in &pts {
            let near = tree.query_k(p, 2).map_err(|e| format!("KDTree.query: {e}"))?;
            nn += near.get(1).map_or(0.0, |&(_, d)| d);
        }
        Ok((tri, vor, hull, nn / pts.len() as f64))
    });
    let (tri, vor, hull, nn) = solved?;

    // Each cell from the crate's region: its finite vertices, and for an unbounded region a far
    // point along each infinite ridge and one between them, ordered around and clipped to the box.
    let n = pts.len();
    let center = [
        pts.iter().map(|p| p[0]).sum::<f64>() / n as f64,
        pts.iter().map(|p| p[1]).sum::<f64>() / n as f64,
    ];
    let mut rays: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    for (pair, ridge) in vor.ridge_points.iter().zip(&vor.ridge_vertices) {
        if ridge.contains(&-1)
            && let Some(&v) = ridge.iter().find(|&&v| v >= 0)
        {
            rays[pair[0]].push((pair[1], v as usize));
            rays[pair[1]].push((pair[0], v as usize));
        }
    }
    let (x0, y0, x1, y1) = (bx[0], bx[1], bx[0] + bx[2], bx[1] + bx[3]);
    let mut corners: Vec<f32> = Vec::new();
    let mut counts = Vec::with_capacity(n);
    let mut areas = Vec::with_capacity(n);
    for i in 0..n {
        let region = &vor.regions[vor.point_region[i]];
        let poly = clip(cell(&pts, &vor.vertices, region, &rays[i], i, center), x0, y0, x1, y1);
        counts.push(poly.len());
        areas.push(area(&poly) as f32);
        corners.extend(poly.iter().flat_map(|p| [p[0] as f32, p[1] as f32]));
    }

    let mut edges: Vec<(usize, usize)> = tri
        .simplices
        .iter()
        .flat_map(|t| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])])
        .map(|(a, b)| (a.min(b), a.max(b)))
        .collect();
    edges.sort_unstable();
    edges.dedup();

    let mut out = json!({
        "cells": b64_f32(corners),
        "counts": counts,
        "areas": b64_f32(areas),
        "edges": edges.iter().flat_map(|&(a, b)| [a, b]).collect::<Vec<_>>(),
        "hull": hull.vertices,
        "ntri": tri.simplices.len(),
        "nn": nn,
        "ms": ms,
    });
    if b_or(req, "compare", false) {
        let (vertices, triangles) = canonical(&vor, &tri, n);
        out["vertices"] = nums(&vertices);
        out["triangles"] = json!(triangles);
    }
    Ok(out)
}

/// The polygon of point `i`'s cell before clipping, counterclockwise.
fn cell(pts: &[Vec<f64>], vertices: &[Vec<f64>], region: &[isize], rays: &[(usize, usize)], i: usize, center: [f64; 2]) -> Vec<[f64; 2]> {
    let mut poly: Vec<[f64; 2]> = region
        .iter()
        .filter(|&&v| v >= 0)
        .map(|&v| [vertices[v as usize][0], vertices[v as usize][1]])
        .collect();
    if region.contains(&-1) && !rays.is_empty() {
        let p = &pts[i];
        let mut sum = [0.0, 0.0];
        for &(j, v) in rays {
            // As voronoi_plot_2d: the ridge's normal, pointing away from the points' centre.
            let q = &pts[j];
            let (tx, ty) = (q[0] - p[0], q[1] - p[1]);
            let len = tx.hypot(ty);
            let (nx, ny) = (-ty / len, tx / len);
            let (mx, my) = ((p[0] + q[0]) / 2.0, (p[1] + q[1]) / 2.0);
            let sign = if (mx - center[0]) * nx + (my - center[1]) * ny < 0.0 { -1.0 } else { 1.0 };
            let (dx, dy) = (sign * nx, sign * ny);
            poly.push([vertices[v][0] + FAR * dx, vertices[v][1] + FAR * dy]);
            sum = [sum[0] + dx, sum[1] + dy];
        }
        let len = sum[0].hypot(sum[1]);
        if len > 1e-12 {
            poly.push([p[0] + FAR * sum[0] / len, p[1] + FAR * sum[1] / len]);
        }
    }
    let m = poly.len().max(1) as f64;
    let (cx, cy) = (poly.iter().map(|q| q[0]).sum::<f64>() / m, poly.iter().map(|q| q[1]).sum::<f64>() / m);
    poly.sort_by(|a, b| (a[1] - cy).atan2(a[0] - cx).total_cmp(&(b[1] - cy).atan2(b[0] - cx)));
    poly
}

/// Sutherland–Hodgman: a convex polygon clipped to the box, one side at a time.
fn clip(mut poly: Vec<[f64; 2]>, x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<[f64; 2]> {
    for (axis, bound, low) in [(0, x0, true), (0, x1, false), (1, y0, true), (1, y1, false)] {
        if poly.is_empty() {
            break;
        }
        let inside = |p: &[f64; 2]| if low { p[axis] >= bound } else { p[axis] <= bound };
        let cut = |a: &[f64; 2], b: &[f64; 2]| {
            let t = (bound - a[axis]) / (b[axis] - a[axis]);
            let mut p = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
            p[axis] = bound;
            p
        };
        let mut out = Vec::with_capacity(poly.len() + 2);
        let mut prev = poly[poly.len() - 1];
        for cur in poly {
            match (inside(&cur), inside(&prev)) {
                (true, true) => out.push(cur),
                (true, false) => {
                    out.push(cut(&prev, &cur));
                    out.push(cur);
                }
                (false, true) => out.push(cut(&prev, &cur)),
                (false, false) => {}
            }
            prev = cur;
        }
        poly = out;
    }
    poly
}

fn area(poly: &[[f64; 2]]) -> f64 {
    let mut twice = 0.0;
    for (k, a) in poly.iter().enumerate() {
        let b = poly[(k + 1) % poly.len()];
        twice += a[0] * b[1] - b[0] * a[1];
    }
    twice.abs() / 2.0
}

/// The Voronoi vertices ordered by the sorted indices of the points whose cells meet at each,
/// flattened as x, y; and the Delaunay triangles as sorted triples, sorted, flattened.
fn canonical(vor: &Voronoi, tri: &Delaunay, n: usize) -> (Vec<f64>, Vec<usize>) {
    let mut owners: Vec<Vec<usize>> = vec![Vec::new(); vor.vertices.len()];
    for i in 0..n {
        for &v in &vor.regions[vor.point_region[i]] {
            if v >= 0 {
                owners[v as usize].push(i);
            }
        }
    }
    let mut keyed: Vec<(Vec<usize>, usize)> = owners
        .into_iter()
        .enumerate()
        .map(|(v, mut o)| {
            o.sort_unstable();
            (o, v)
        })
        .collect();
    keyed.sort();
    let vertices = keyed.iter().flat_map(|&(_, v)| [vor.vertices[v][0], vor.vertices[v][1]]).collect();
    let mut triangles: Vec<Vec<usize>> = tri
        .simplices
        .iter()
        .map(|t| {
            let mut t = t.clone();
            t.sort_unstable();
            t
        })
        .collect();
    triangles.sort();
    (vertices, triangles.concat())
}

/// `{points, at: [x, y]}` → `{index, dist, ms}`: the KDTree's nearest point to `at`.
fn nearest(req: &Value) -> Result<Value, String> {
    let pts = points(req)?;
    let at = vec(req, "at", 2)?;
    if at.len() != 2 {
        return Err("at must be [x, y]".into());
    }
    let (found, ms) = timed(|| KDTree::new(&pts).and_then(|tree| tree.query(&at)));
    let (index, dist) = found.map_err(|e| format!("KDTree: {e}"))?;
    Ok(json!({ "index": index, "dist": dist, "ms": ms }))
}

/* ---------- k-means ---------- */

/// `{data, init, iter}` → `{centroids, labels, trail, steps, inertia, ms}`. `data` is the points
/// as base64 of little-endian f64, x and y in turn, as the recording holds them; `init` the
/// initial centroids, `[x0, y0, ...]`. `centroids` is `kmeans2(data, init, iter)`'s answer, exact,
/// and `ms` its time. `trail` (f32) and `labels` (one byte a point) are the iterations one at a
/// time, from `init` until the labels stop changing: `steps` moves of the centroids, `steps + 1`
/// positions in `trail`, and the labels before each move. `inertia` is the sum of the squared
/// distances from each point to its centroid, from `vq`.
fn kmeans(req: &Value) -> Result<Value, String> {
    let raw = bytes_b64(req, "data", 16 * MAX_DATA)?;
    if raw.len() % 16 != 0 || raw.len() < 32 {
        return Err("data must hold x and y, as base64 of f64, for at least two points".into());
    }
    let data = pairs(&raw.as_chunks::<8>().0.iter().map(|b| f64::from_le_bytes(*b)).collect::<Vec<_>>());
    let flat = vec(req, "init", 2 * MAX_K)?;
    if flat.len() % 2 != 0 || flat.len() < 2 {
        return Err("init must hold x and y for each initial centroid".into());
    }
    let init = pairs(&flat);
    let iter = u(req, "iter", 200)?.max(1);

    let (answer, ms) = timed(|| kmeans2(&data, &init, iter));
    let (centroids, _) = answer.map_err(|e| format!("kmeans2: {e}"))?;

    let mut book = init.clone();
    let mut trail: Vec<f32> = flatten(&book);
    let mut labels: Vec<u8> = Vec::with_capacity(data.len() * 16);
    let mut last: Option<Vec<usize>> = None;
    let mut steps = 0;
    for _ in 0..iter {
        let (next, lab) = kmeans2(&data, &book, 1).map_err(|e| format!("kmeans2: {e}"))?;
        if last.as_ref() == Some(&lab) {
            break;
        }
        labels.extend(lab.iter().map(|&l| l as u8));
        trail.extend(flatten(&next));
        book = next;
        last = Some(lab);
        steps += 1;
    }
    let (_, dist) = vq(&data, &centroids).map_err(|e| format!("vq: {e}"))?;
    let inertia: f64 = dist.iter().map(|d| d * d).sum();
    Ok(json!({
        "centroids": nums(&centroids.concat()),
        "trail": b64_f32(trail),
        "labels": bytes_to_b64(&labels),
        "steps": steps,
        "inertia": inertia,
        "ms": ms,
    }))
}

/// `[x0, y0, x1, y1, ...]` as rows `[x, y]`, as the crates take points.
fn pairs(flat: &[f64]) -> Vec<Vec<f64>> {
    flat.as_chunks::<2>().0.iter().map(|p| p.to_vec()).collect()
}

fn flatten(book: &[Vec<f64>]) -> Vec<f32> {
    book.iter().flat_map(|c| c.iter().map(|&v| v as f32)).collect()
}

/* ---------- Edges ---------- */

/// `{w, h, pixels, sigma, stride, offset}` → `{mag, scale, regions, ms}`. `pixels` is the
/// photograph row by row, one byte each, base64. The edge map is the gradient magnitude, by
/// `sobel` along both axes, of the image after `gaussian_filter` with `sigma`, both with SciPy's
/// defaults (mode `reflect`, truncate 4). `mag` is it for drawing, one byte a pixel, 255 at
/// `scale`, the 99.5th percentile; `regions` is how many connected regions `label` finds where it
/// passes a quarter of `scale`. With `stride`, `sample` holds the exact magnitudes at every
/// `stride`-th row and column from `offset` (base64 f64), for the comparison with SciPy.
fn edges(req: &Value) -> Result<Value, String> {
    let w = u(req, "w", 512)?;
    let h = u(req, "h", 512)?;
    let pixels = bytes_b64(req, "pixels", 512 * 512)?;
    if w < 3 || h < 3 || pixels.len() != w * h {
        return Err(format!("pixels has {} values; an image of {h} rows of {w} needs {}", pixels.len(), w * h));
    }
    let sigma = f(req, "sigma")?;
    if !(0.1..=8.0).contains(&sigma) {
        return Err(format!("sigma = {sigma} is outside this page's range of 0.1 to 8"));
    }
    let stride = u(req, "stride", 64)?;
    let offset = u(req, "offset", 63)?;
    let img = NdArray::new(pixels.iter().map(|&p| f64::from(p)).collect(), vec![h, w]).map_err(|e| format!("{e}"))?;

    let (found, ms) = timed(|| -> Result<(NdArray, f64, usize), String> {
        // SciPy's gaussian_filter is gaussian_filter1d along each axis in turn, and so is this.
        // fsci-ndimage's `gaussian_filter` takes a 2-D fast path for mode 'reflect' that starts a
        // scoped thread even when it needs only one, which a browser's WASI cannot do.
        let rows = gaussian_filter1d(&img, sigma, 0, 0, BoundaryMode::Reflect, 0.0).map_err(|e| format!("gaussian_filter1d: {e}"))?;
        let smooth = gaussian_filter1d(&rows, sigma, 1, 0, BoundaryMode::Reflect, 0.0).map_err(|e| format!("gaussian_filter1d: {e}"))?;
        let shape = smooth.shape.clone();
        let mag = generic_gradient_magnitude(&smooth, |a, axis| {
            sobel(a, axis, BoundaryMode::Reflect, 0.0).unwrap_or_else(|_| NdArray::zeros(shape.clone()))
        });
        let scale = percentile(&mag.data, 0.995);
        let strong = NdArray::new(mag.data.iter().map(|&m| f64::from(u8::from(m > 0.25 * scale))).collect(), mag.shape.clone()).map_err(|e| format!("{e}"))?;
        let (_, regions) = label(&strong).map_err(|e| format!("label: {e}"))?;
        Ok((mag, scale, regions))
    });
    let (mag, scale, regions) = found?;
    let shown: Vec<u8> = mag.data.iter().map(|&m| (255.0 * m / scale).round().clamp(0.0, 255.0) as u8).collect();
    let mut out = json!({
        "mag": bytes_to_b64(&shown),
        "scale": scale,
        "regions": regions,
        "ms": ms,
    });
    if stride > 0 {
        let sample = (offset..h)
            .step_by(stride)
            .flat_map(|r| (offset..w).step_by(stride).map(move |c| r * w + c))
            .map(|i| mag.data[i]);
        out["sample"] = json!(b64_f64(sample));
    }
    Ok(out)
}

/// The value below which a fraction `q` of `values` lie (the nearest rank), for the drawing's scale.
fn percentile(values: &[f64], q: f64) -> f64 {
    let mut v = values.to_vec();
    let k = ((q * v.len() as f64) as usize).min(v.len() - 1);
    let (_, kth, _) = v.select_nth_unstable_by(k, f64::total_cmp);
    if *kth > 0.0 { *kth } else { 1.0 }
}

/// Standard base64 with padding, for the bytes the page draws (live/mod.rs keeps its own encoder
/// private, so this tile carries one).
fn bytes_to_b64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let at = |i: usize| u32::from(chunk.get(i).copied().unwrap_or(0));
        let n = (at(0) << 16) | (at(1) << 8) | at(2);
        for i in 0..4 {
            out.push(if i <= chunk.len() {
                char::from(ALPHABET[((n >> (18 - 6 * i)) & 63) as usize])
            } else {
                '='
            });
        }
    }
    out
}
