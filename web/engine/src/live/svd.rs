//! Tile 1, linear algebra: the singular value decomposition of a photograph. The page sends the
//! pixels of SciPy's `ascent` image, averaged down to 128×128 (tools/rec_live_svd.py); fsci-linalg
//! factors the matrix, and the page rebuilds the rank-k image from the factors as its slider moves.

use fsci_linalg::{DecompOptions, svd};
use serde_json::{Value, json};

use super::{b64_f32, bytes_b64, timed};
use crate::num::{nums, u};

/// `{w, h, pixels, keep}` → `{s, u, vt, keep, svd_ms}`. `pixels` is the image row by row, `h` rows
/// of `w` grey levels, one byte each in base64, as the recording holds them. `s` holds every singular value, largest first, as exact JSON numbers, for the
/// comparison with SciPy's `svdvals`. `u` is U's first `keep` columns, each column whole, and `vt`
/// is Vᵀ's first `keep` rows, both base64 of f32: they only feed the drawing. `svd_ms` is the time
/// fsci-linalg's `svd` took, apart from parsing the request and writing the reply.
pub fn handle(req: &Value) -> Result<Value, String> {
    let w = u(req, "w", 256)?;
    let h = u(req, "h", 256)?;
    let keep = u(req, "keep", 256)?;
    let pixels = bytes_b64(req, "pixels", 256 * 256)?;
    if w == 0 || h == 0 || pixels.len() != w * h {
        return Err(format!("pixels has {} values; an image of {h} rows of {w} needs {}", pixels.len(), w * h));
    }
    let a: Vec<Vec<f64>> = pixels.chunks(w).map(|row| row.iter().map(|&p| f64::from(p)).collect()).collect();
    let (result, svd_ms) = timed(|| svd(&a, DecompOptions::default()));
    let f = result.map_err(|e| format!("svd: {e:?}"))?;
    let keep = keep.min(f.s.len());
    let u_cols = (0..keep).flat_map(|j| f.u.iter().map(move |row| row[j] as f32));
    let vt_rows = f.vt.iter().take(keep).flat_map(|row| row.iter().map(|&v| v as f32));
    Ok(json!({
        "s": nums(&f.s),
        "u": b64_f32(u_cols),
        "vt": b64_f32(vt_rows),
        "keep": keep,
        "svd_ms": svd_ms,
    }))
}
