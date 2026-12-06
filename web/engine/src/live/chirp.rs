//! Tile 7, signal and FFT: a noisy chirp, its spectrogram, and a Butterworth filter that cleans it
//! up. The page sends the noisy signal SciPy's recorder made (tools/rec_live_chirp.py: a linear
//! chirp under a steady whine and white noise, NumPy's generator with a fixed seed); fsci-signal
//! designs a low-pass Butterworth filter in second-order sections, runs it forward and backward
//! (`sosfiltfilt`), and takes the spectrogram of what comes out, its FFTs fsci-fft's. The page
//! moves the cutoff and asks again.

use fsci_signal::{FilterType, butter_sos, sosfiltfilt, spectrogram};
use serde_json::{Value, json};

use super::{b64_f32, b64_f64, bytes_b64, timed};
use crate::num::{b_or, f, u};

/// The most samples the page may send.
const MAX: usize = 8192;

/// `{x, fs, cutoff, order, nperseg, noverlap, input}` → `{y, sy, nt, nf, filter_ms, spec_ms}`,
/// and `sx`, `input_ms` when `input` is true.
///
/// `x` is the signal as base64 of little-endian f64, as the recording holds it. The filter is
/// `butter_sos(order, cutoff / (fs / 2), Lowpass)`, applied with `sosfiltfilt`; `y` is its output,
/// every bit (base64 of f64), for the comparison with SciPy's `sosfiltfilt` and the page's
/// signal-to-noise figure. `sy` is `spectrogram(y, fs, "hann", nperseg, noverlap)` as base64 of
/// f32, time slice after time slice (`nt` of `nf` frequencies each): it only feeds the drawing.
/// With `input`, `sx` is the spectrogram of `x` itself in the same layout, every bit, for the
/// comparison with SciPy's `spectrogram`. `filter_ms` is the time fsci-signal took to design and
/// apply the filter and `spec_ms` the spectrogram of its output, apart from parsing and replying.
pub fn handle(req: &Value) -> Result<Value, String> {
    let raw = bytes_b64(req, "x", 8 * MAX)?;
    if raw.len() % 8 != 0 {
        return Err(format!("x has {} bytes, not a whole number of doubles", raw.len()));
    }
    let x: Vec<f64> = raw.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap_or([0; 8]))).collect();
    let fs = f(req, "fs")?;
    let cutoff = f(req, "cutoff")?;
    let order = u(req, "order", 12)?;
    let nperseg = u(req, "nperseg", 1024)?;
    let noverlap = u(req, "noverlap", 1023)?;
    if !(fs.is_finite() && fs > 0.0) {
        return Err(format!("fs = {fs} is not a sampling rate"));
    }
    if !(cutoff > 0.0 && cutoff < fs / 2.0) {
        return Err(format!("the cutoff, {cutoff} Hz, must lie between 0 and the Nyquist frequency, {} Hz", fs / 2.0));
    }
    if x.len() < nperseg {
        return Err(format!("x has {} samples, fewer than one segment of {nperseg}", x.len()));
    }

    // The design and the filtering together: the crate's own time for this cutoff.
    let (filtered, filter_ms) = timed(|| -> Result<_, String> {
        let sos = butter_sos(order, &[cutoff / (fs / 2.0)], FilterType::Lowpass).map_err(|e| format!("butter: {e}"))?;
        sosfiltfilt(&sos, &x).map_err(|e| format!("sosfiltfilt: {e}"))
    });
    let y = filtered?;

    let (out, spec_ms) = timed(|| spectrogram(&y, fs, Some("hann"), Some(nperseg), Some(noverlap)));
    let out = out.map_err(|e| format!("spectrogram: {e}"))?;
    let nt = out.sxx.len();
    let nf = out.sxx.first().map_or(0, Vec::len);

    let mut reply = json!({
        "y": b64_f64(y.iter().copied()),
        "sy": b64_f32(out.sxx.iter().flatten().map(|&v| v as f32)),
        "nt": nt,
        "nf": nf,
        "filter_ms": filter_ms,
        "spec_ms": spec_ms,
    });
    if b_or(req, "input", false) {
        let (sx, input_ms) = timed(|| spectrogram(&x, fs, Some("hann"), Some(nperseg), Some(noverlap)));
        let sx = sx.map_err(|e| format!("spectrogram: {e}"))?;
        reply["sx"] = Value::String(b64_f64(sx.sxx.iter().flatten().copied()));
        reply["input_ms"] = json!(input_ms);
    }
    Ok(reply)
}
