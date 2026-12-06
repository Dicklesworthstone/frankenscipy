//! Tile 6, statistics: fit a distribution to a sample. The page sends a sample NumPy drew from
//! Gamma(shape 2.5, scale 1.6), recorded to three decimals (tools/rec_live_dist.py), and the first
//! `n` of its values; fsci-stats fits a gamma to them by maximum likelihood with the location fixed
//! at zero (`scipy.stats.gamma.fit(x, floc=0)`), smooths them with a Gaussian KDE under Scott's rule
//! (`scipy.stats.gaussian_kde(x)`), and tests them against the fitted gamma with a one-sample
//! Kolmogorov–Smirnov test (`scipy.stats.kstest(x, "gamma", args=(a, 0, scale))`).

use fsci_stats::{ContinuousDistribution, GammaDist, GaussianKde, Kstwo, ks_1samp};
use serde_json::{Value, json};

use super::{b64_f32, b64_f64, bytes_b64, timed};
use crate::num::{f, num, nums, u, vec};

/// The most values a sample may hold, and the most points a curve, or columns a bridge, may have.
const MAX_N: usize = 20_000;
const MAX_POINTS: usize = 1_025;

/// `{data, n, per, lo, hi, points, span: [lo, hi, cols], truth: [a, scale]}` →
/// `{a, scale, ks: [statistic, pvalue], bw, kde, pdf, truth, bridge, band, gap, fit_ms, kde_ms, ks_ms}`.
///
/// `data` is the sample as base64 of little-endian u16, each value counted in units of 1/`per`
/// (the recording's thousandths), of which the first `n` are used. The curves are evaluated at
/// `points` evenly spaced values from `lo` to `hi`, numpy.linspace's grid: `kde` exactly (base64
/// of f64, for the comparison with SciPy), the fitted `pdf` and the `truth`'s pdf as base64 of
/// f32, which only feed the drawing.
///
/// The KS test is drawn as its bridge, the sample's ECDF minus the fitted cdf, over `span`: for
/// each of `cols` equal columns the lowest and highest value the bridge takes in it (`bridge`,
/// base64 of f32, low and high in turn), so that a sample of any size draws in a few hundred
/// points. `band` is the statistic's 5% critical value, `scipy.stats.kstwo(n).isf(0.05)`, and
/// `gap` is where the statistic is attained, `[x, ECDF − cdf]`. The times are the crate's own.
pub fn handle(req: &Value) -> Result<Value, String> {
    let n = u(req, "n", MAX_N)?;
    let raw = bytes_b64(req, "data", 2 * MAX_N)?;
    let per = f(req, "per")?;
    let (lo, hi) = (f(req, "lo")?, f(req, "hi")?);
    let points = u(req, "points", MAX_POINTS)?;
    let span = vec(req, "span", 3)?;
    let truth = vec(req, "truth", 2)?;
    if n < 2 || raw.len() < 2 * n {
        return Err(format!("data holds {} values; the fit asks for {n}, and at least 2", raw.len() / 2));
    }
    if !(per.is_finite() && per > 0.0) || !(lo.is_finite() && hi.is_finite() && lo < hi) || points < 2 {
        return Err("per must be positive, lo below hi, and points at least 2".into());
    }
    let cols = span.get(2).copied().unwrap_or(0.0);
    if span.len() != 3 || !(span[0].is_finite() && span[1].is_finite() && span[0] < span[1]) || !(1.0..=MAX_POINTS as f64).contains(&cols) || cols.fract() != 0.0 {
        return Err(format!("span must be [lo, hi, columns] with lo below hi and 1 to {MAX_POINTS} columns"));
    }
    let (blo, bhi, cols) = (span[0], span[1], cols as usize);
    if truth.len() != 2 || !truth.iter().all(|v| v.is_finite() && *v > 0.0) {
        return Err("truth must be a positive shape and scale".into());
    }
    let sample: Vec<f64> = raw.chunks_exact(2).take(n).map(|b| f64::from(u16::from_le_bytes([b[0], b[1]])) / per).collect();
    // numpy.linspace(lo, hi, points): lo + i·step, and the last point exactly hi.
    let step = (hi - lo) / (points - 1) as f64;
    let grid: Vec<f64> = (0..points).map(|i| if i == points - 1 { hi } else { lo + i as f64 * step }).collect();

    let (fitted, fit_ms) = timed(|| GammaDist::try_fit(&sample));
    let fitted = fitted.map_err(|e| format!("gamma fit: {e:?}"))?;
    let (kde, kde_ms) = timed(|| {
        let kde = GaussianKde::new(&sample);
        let values = kde.evaluate_many(&grid);
        (kde.bandwidth(), values)
    });
    let (ks, ks_ms) = timed(|| ks_1samp(&sample, |x| fitted.cdf(x)));
    let band = Kstwo::new(n).map_err(|e| format!("kstwo: {e:?}"))?.isf(0.05);

    // The bridge, for the drawing. Between two values of the sample the ECDF holds still while the
    // cdf rises, so the bridge's extremes in a column are at the values in it, just before and just
    // after the ECDF steps, or at the column's edges. The statistic is the largest of them in size,
    // and `gap` marks where; the statistic drawn and compared is the crate's.
    let mut sorted = sample.clone();
    sorted.sort_unstable_by(f64::total_cmp);
    let cdf_at = fitted.cdf_many(&sorted);
    let nf = n as f64;
    let width = (bhi - blo) / cols as f64;
    let mut low = vec![f64::INFINITY; cols];
    let mut high = vec![f64::NEG_INFINITY; cols];
    let mut put = |c: usize, v: f64| {
        low[c] = low[c].min(v);
        high[c] = high[c].max(v);
    };
    let mut gap = (0.0_f64, f64::NAN, f64::NAN);
    for (i, (&x, &c)) in sorted.iter().zip(&cdf_at).enumerate() {
        for e in [i as f64 / nf, (i + 1) as f64 / nf] {
            if (e - c).abs() > gap.0 {
                gap = ((e - c).abs(), x, e - c);
            }
            if (blo..bhi).contains(&x) {
                put((((x - blo) / width) as usize).min(cols - 1), e - c);
            }
        }
    }
    let edges: Vec<f64> = (0..=cols).map(|c| blo + c as f64 * width).collect();
    for (c, (&x, &f)) in edges.iter().zip(&fitted.cdf_many(&edges)).enumerate() {
        let e = sorted.partition_point(|&v| v <= x) as f64 / nf;
        if c > 0 {
            put(c - 1, e - f);
        }
        if c < cols {
            put(c, e - f);
        }
    }

    let truth = GammaDist::new(truth[0], truth[1]);
    Ok(json!({
        "a": num(fitted.a),
        "scale": num(fitted.scale),
        "ks": nums(&[ks.statistic, ks.pvalue]),
        "bw": num(kde.0),
        "kde": b64_f64(kde.1.iter().copied()),
        "pdf": b64_f32(fitted.pdf_many(&grid).into_iter().map(|v| v as f32)),
        "truth": b64_f32(truth.pdf_many(&grid).into_iter().map(|v| v as f32)),
        "bridge": b64_f32(low.iter().zip(&high).flat_map(|(&l, &h)| [l as f32, h as f32])),
        "band": num(band),
        "gap": nums(&[gap.1, gap.2]),
        "fit_ms": fit_ms,
        "kde_ms": kde_ms,
        "ks_ms": ks_ms,
    }))
}
