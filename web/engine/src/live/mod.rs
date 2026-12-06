//! The overview's live gallery: one module per tile, each behind its feature `live-<tile>`, and the
//! few helpers they share. A request names its tile as `live.<tile>`; a tile this build does not
//! carry answers with an error that lists the tiles it does.
//!
//! A tile's module exposes `pub fn handle(req: &Value) -> Result<Value, String>`. It reads its
//! inputs with `crate::num` (bounded, so a request cannot ask for unbounded work), calls the
//! crates' public API, and returns an object; the dispatcher adds `"ok": true`.

use serde_json::Value;

#[cfg(feature = "live-chirp")]
mod chirp;
#[cfg(feature = "live-dist")]
mod dist;
#[cfg(feature = "live-fit")]
mod fit;
#[cfg(feature = "live-gamma")]
mod gamma;
#[cfg(feature = "live-heat")]
mod heat;
#[cfg(feature = "live-lorenz")]
mod lorenz;
#[cfg(feature = "live-space")]
mod space;
#[cfg(feature = "live-spline")]
mod spline;
#[cfg(feature = "live-svd")]
mod svd;

pub fn handle(name: &str, req: &Value) -> Result<Value, String> {
    match name {
        #[cfg(feature = "live-svd")]
        "svd" => svd::handle(req),
        #[cfg(feature = "live-heat")]
        "heat" => heat::handle(req),
        #[cfg(feature = "live-fit")]
        "fit" => fit::handle(req),
        #[cfg(feature = "live-lorenz")]
        "lorenz" => lorenz::handle(req),
        #[cfg(feature = "live-gamma")]
        "gamma" => gamma::handle(req),
        #[cfg(feature = "live-dist")]
        "dist" => dist::handle(req),
        #[cfg(feature = "live-chirp")]
        "chirp" => chirp::handle(req),
        #[cfg(feature = "live-spline")]
        "spline" => spline::handle(req),
        #[cfg(feature = "live-space")]
        "space" => space::handle(req),
        _ => Err(format!("this engine has no tile {name:?}; it was built with: {}", tiles().join(", "))),
    }
}

/// Every tile in gallery order, whether this build carries it, and the crates its op calls.
const TILES: &[(&str, bool, &[&str])] = &[
    ("svd", cfg!(feature = "live-svd"), &["fsci-linalg"]),
    ("heat", cfg!(feature = "live-heat"), &["fsci-sparse"]),
    ("fit", cfg!(feature = "live-fit"), &["fsci-opt"]),
    ("lorenz", cfg!(feature = "live-lorenz"), &["fsci-integrate"]),
    ("gamma", cfg!(feature = "live-gamma"), &["fsci-special"]),
    ("dist", cfg!(feature = "live-dist"), &["fsci-stats"]),
    ("chirp", cfg!(feature = "live-chirp"), &["fsci-signal", "fsci-fft"]),
    ("spline", cfg!(feature = "live-spline"), &["fsci-interpolate"]),
    ("space", cfg!(feature = "live-space"), &["fsci-spatial", "fsci-cluster", "fsci-ndimage"]),
];

/// The tiles this build carries.
pub fn tiles() -> Vec<&'static str> {
    TILES.iter().filter(|t| t.1).map(|t| t.0).collect()
}

/// The crates this build's tiles call, each once.
pub fn crates() -> Vec<&'static str> {
    let mut out: Vec<&'static str> = Vec::new();
    for crate_name in TILES.iter().filter(|t| t.1).flat_map(|t| t.2.iter().copied()) {
        if !out.contains(&crate_name) {
            out.push(crate_name);
        }
    }
    out
}

/// Runs `f` and returns its value with the milliseconds it took, for a readout of the crate's own
/// time as distinct from the whole request's (the page's `Reply.ms`).
#[allow(dead_code)]
pub fn timed<T>(f: impl FnOnce() -> T) -> (T, f64) {
    let start = std::time::Instant::now();
    let value = f();
    (value, start.elapsed().as_secs_f64() * 1e3)
}

/// Floats as base64 of little-endian f32, for arrays that only feed a drawing: a quarter of the
/// JSON text, and parsed by the page in one pass (`_live-common.ts` `floats32`). Exact values for
/// a comparison with SciPy travel as JSON numbers instead (`crate::num::nums`).
#[allow(dead_code)]
pub fn b64_f32(values: impl IntoIterator<Item = f32>) -> String {
    let bytes: Vec<u8> = values.into_iter().flat_map(f32::to_le_bytes).collect();
    b64_u8(&bytes)
}

/// Floats as base64 of little-endian f64: every bit, in a third less text than JSON numbers
/// (`lib.ts` `doubles` reads them).
#[allow(dead_code)]
pub fn b64_f64(values: impl IntoIterator<Item = f64>) -> String {
    let bytes: Vec<u8> = values.into_iter().flat_map(f64::to_le_bytes).collect();
    b64_u8(&bytes)
}

/// A base64 field of the request as bytes, at most `max` of them: the compact way for the page to
/// send 8-bit data it already holds as base64, such as a recording's pixels, without building a
/// JSON array of numbers on the page's thread.
#[allow(dead_code)]
pub fn bytes_b64(req: &Value, key: &str, max: usize) -> Result<Vec<u8>, String> {
    let text = crate::num::s(req, key)?;
    if text.len() > max.div_ceil(3) * 4 {
        return Err(format!("{key} is above this page's limit of {max} bytes"));
    }
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let (mut acc, mut bits) = (0u32, 0u32);
    for c in text.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            _ => return Err(format!("{key} is not base64")),
        };
        acc = (acc << 6) | u32::from(v);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    Ok(out)
}

/// Bytes as standard base64 with padding, as `atob` reads them (`_live-common.ts` `bytes`): the
/// transport encoding of `b64_f32` and `b64_f64`, and of any 8- or 16-bit data a tile packs for
/// its drawing itself (a picture's pixels, a plane of quantized values).
pub fn b64_u8(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let at = |i: usize| u32::from(chunk.get(i).copied().unwrap_or(0));
        let n = (at(0) << 16) | (at(1) << 8) | at(2);
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(char::from(ALPHABET[((n >> (18 - 6 * i)) & 63) as usize]));
            } else {
                out.push('=');
            }
        }
    }
    out
}
