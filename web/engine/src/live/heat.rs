//! Tile 2, sparse: steady heat on a square plate. The plate is an n×n grid of unknown
//! temperatures whose four edges are held at zero; the page places a few heat sources and sinks on
//! it. fsci-sparse assembles the 5-point Laplacian as a CSR matrix, `kronsum(T, T)` of the 1-D
//! second difference `T = diags([-1, 2, -1])`, exactly as `scipy.sparse.kronsum` builds it, and its
//! conjugate gradient solves `L u = b` for the temperatures (tools/rec_live_heat.py records SciPy's
//! `cg` on the same system).

use fsci_sparse::{IterativeSolveOptions, Shape2D, cg, diags, kronsum};
use serde_json::{Value, json};

use super::{b64_f64, timed};
use crate::num::{f, u, vec};

/// `{n, src, r, rtol}` → `{t, n, nnz, iterations, converged, residual, solve_ms, build_ms}`.
///
/// `n` is the grid's side, so the system has n² unknowns. `src` lists the sources as triples
/// `[x, y, q, ...]`: a position in the picture's node coordinates, where the plate's nodes run from
/// 0 to n + 1 across and down and the interior unknowns are nodes 1 to n, and a strength, positive
/// for a heater and negative for a sink. Each source spreads its heat over a disc of radius `r`
/// nodes as the bump `q (1 − d²/r²)²`, so the right-hand side is a smooth function of where the
/// sources sit. `rtol` is CG's relative tolerance, SciPy's `rtol`, with `atol = 0`.
///
/// `t` holds the n² temperatures row by row as base64 of f64, every bit, for the comparison with
/// SciPy. `solve_ms` is the time fsci-sparse's `cg` took, `build_ms` the time it took to assemble
/// the matrix, both apart from parsing the request and writing the reply.
pub fn handle(req: &Value) -> Result<Value, String> {
    let n = u(req, "n", 128)?;
    if n < 4 {
        return Err(format!("a plate of {n} by {n} is too small to draw; n must be at least 4"));
    }
    let src = vec(req, "src", 3 * 8)?;
    if src.len() % 3 != 0 || src.is_empty() {
        return Err("src must list each source as x, y and strength".into());
    }
    if src.iter().any(|v| !v.is_finite()) {
        return Err("every source's position and strength must be finite".into());
    }
    let r = f(req, "r")?;
    if !(r.is_finite() && r >= 1.0 && r <= n as f64) {
        return Err(format!("r must be between 1 and {n} nodes"));
    }
    let rtol = f(req, "rtol")?;
    if !(rtol.is_finite() && rtol >= 1e-14 && rtol < 1.0) {
        return Err("rtol must be between 1e-14 and 1".into());
    }

    // The matrix: L = kron(I, T) + kron(T, I), the 5-point stencil 4, −1, −1, −1, −1.
    let (matrix, build_ms) = timed(|| {
        let side = vec![-1.0; n - 1];
        let t = diags(&[side.clone(), vec![2.0; n], side], &[-1, 0, 1], Some(Shape2D::new(n, n)))?;
        kronsum(&t, &t)
    });
    let matrix = matrix.map_err(|e| format!("assembling the Laplacian: {e}"))?;

    // The right-hand side, unknown (i, j) at node (j + 1, i + 1), sources added in the order given.
    let r2 = r * r;
    let mut b = vec![0.0; n * n];
    for s in src.chunks_exact(3) {
        let (x, y, q) = (s[0], s[1], s[2]);
        for i in 0..n {
            let dy = (i + 1) as f64 - y;
            for j in 0..n {
                let dx = (j + 1) as f64 - x;
                let w = 1.0 - (dx * dx + dy * dy) / r2;
                if w > 0.0 {
                    b[i * n + j] += q * (w * w);
                }
            }
        }
    }

    let options = IterativeSolveOptions { tol: rtol, ..IterativeSolveOptions::default() };
    let (solved, solve_ms) = timed(|| cg(&matrix, &b, None, options));
    let solved = solved.map_err(|e| format!("cg: {e}"))?;
    Ok(json!({
        "t": b64_f64(solved.solution.iter().copied()),
        "n": n,
        "nnz": matrix.nnz(),
        "iterations": solved.iterations,
        "converged": solved.converged,
        "residual": solved.residual_norm,
        "solve_ms": solve_ms,
        "build_ms": build_ms,
    }))
}
