use crate::{StatsError, TdrTransform, TransformedDensityRejection};

/// The gap between the integrated tangent hat and the chord squeeze over one
/// cell, together with the median of the hat restricted to that cell.
struct RefinementCell {
    gap: f64,
    median: f64,
    anchor: f64,
    interval: (f64, f64),
}

impl<F: Fn(f64) -> f64> TransformedDensityRejection<F> {
    /// Integral of the lower envelope over the construction points.
    #[must_use]
    pub fn squeeze_area(&self) -> f64 {
        (0..self.points.len() - 1).map(|i| self.chord_area(i)).sum()
    }

    /// Fraction of the proposal area covered by the squeeze, in [0, 1].
    /// This lower bounds the acceptance rate without integrating the target.
    #[must_use]
    pub fn squeeze_hat_ratio(&self) -> f64 {
        (self.squeeze_area() / self.hat_area()).clamp(0.0, 1.0)
    }

    /// Refine a transformed-density rejection sampler before drawing samples.
    ///
    /// Each round adds points where the integrated gap between the hat and
    /// squeeze is largest. Refinement stops at the requested squeeze/hat area
    /// ratio, at the point budget, or when the remaining cells cannot be split
    /// into distinct representable points with positive density. Inspect
    /// [`Self::squeeze_hat_ratio`] for the achieved lower bound. The point
    /// budget includes the initial construction points. The two callbacks must
    /// describe a differentiable density concave under the selected transform.
    pub fn with_adaptive_transform<D: Fn(f64) -> f64>(
        pdf: F,
        dpdf: D,
        construction_points: &[f64],
        transform: TdrTransform,
        domain: (f64, f64),
        target_ratio: f64,
        max_points: usize,
    ) -> Result<Self, StatsError> {
        if !(target_ratio > 0.0 && target_ratio <= 1.0)
            || max_points < construction_points.len()
        {
            return Err(StatsError::InvalidArgument(
                "target ratio must be in (0, 1] and point budget must cover the initial points"
                    .into(),
            ));
        }
        let mut sampler =
            Self::with_transform(pdf, &dpdf, construction_points, transform, domain)?;
        while sampler.points.len() < max_points && sampler.squeeze_hat_ratio() < target_ratio {
            let mut cells = sampler.refinement_cells();
            cells.sort_by(|a, b| b.gap.total_cmp(&a.gap));
            let mean = cells.iter().map(|cell| cell.gap).sum::<f64>() / cells.len() as f64;
            let mut points = sampler.points.clone();
            for cell in cells {
                if points.len() == max_points || cell.gap <= 0.0 {
                    break;
                }
                if cell.gap < mean && points.len() > sampler.points.len() {
                    break;
                }
                let mut x = cell.median;
                // An overly broad tangent can put its median where the target
                // density underflows. Move back toward a known construction point.
                while x > cell.interval.0 && x < cell.interval.1 {
                    let density = (sampler.pdf)(x);
                    if density.is_finite() && density > 0.0 {
                        points.push(x);
                        break;
                    }
                    let next = x.midpoint(cell.anchor);
                    if next == x {
                        break;
                    }
                    x = next;
                }
            }
            if points.len() == sampler.points.len() {
                break;
            }
            points.sort_by(f64::total_cmp);
            sampler = Self::with_transform(sampler.pdf, &dpdf, &points, transform, domain)?;
        }
        Ok(sampler)
    }

    fn chord_area(&self, i: usize) -> f64 {
        let width = self.points[i + 1] - self.points[i];
        let (h0, h1) = (self.height[i], self.height[i + 1]);
        match self.transform {
            TdrTransform::InverseSquareRoot => width / -h0 / -h1,
            TdrTransform::Log => {
                let delta = (h1 - h0).abs();
                let mean = if delta == 0.0 {
                    h0.exp()
                } else {
                    h0.max(h1).exp() * (-(-delta).exp_m1() / delta)
                };
                mean * width
            }
        }
    }

    fn refinement_cells(&self) -> Vec<RefinementCell> {
        let area = |i: usize, a, b| {
            self.transform.area(self.points[i], self.height[i], self.slope[i], a, b)
        };
        let quantile = |i: usize, a, b, u| {
            self.transform.quantile(self.points[i], self.height[i], self.slope[i], a, b, u)
        };
        let tail = |i: usize, a, b| RefinementCell {
            gap: area(i, a, b),
            median: quantile(i, a, b, 0.5),
            anchor: self.points[i],
            interval: (a, b),
        };
        let last = self.points.len() - 1;
        let mut cells = Vec::with_capacity(self.points.len() + 1);
        cells.push(tail(0, self.domain.0, self.points[0]));
        for i in 0..last {
            let (a, z, b) = (self.points[i], self.bound[i], self.points[i + 1]);
            let left = area(i, a, z);
            let right = area(i + 1, z, b);
            let half = 0.5 * (left + right);
            let median = if half < left {
                quantile(i, a, z, half / left)
            } else if half > left {
                quantile(i + 1, z, b, (half - left) / right)
            } else {
                z
            };
            cells.push(RefinementCell {
                gap: (left + right - self.chord_area(i)).max(0.0),
                median,
                anchor: if median <= a.midpoint(b) { a } else { b },
                interval: (a, b),
            });
        }
        cells.push(tail(last, self.points[last], self.domain.1));
        cells
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn adaptive_cauchy_closes_most_of_the_envelope_gap() {
        let pdf = |x: f64| 1.0 / (1.0 + x * x);
        let dpdf = |x: f64| -2.0 * x * pdf(x).powi(2);
        let domain = (f64::NEG_INFINITY, f64::INFINITY);
        let fixed = TransformedDensityRejection::with_transform(
            pdf,
            dpdf,
            &[-1.0, 1.0],
            TdrTransform::InverseSquareRoot,
            domain,
        )
        .unwrap();
        let refined = TransformedDensityRejection::with_adaptive_transform(
            pdf,
            dpdf,
            &[-1.0, 1.0],
            TdrTransform::InverseSquareRoot,
            domain,
            0.97,
            256,
        )
        .unwrap();
        assert!(fixed.squeeze_hat_ratio() < 0.5);
        assert!(refined.squeeze_hat_ratio() >= 0.97);
        assert!(refined.squeeze_area() <= std::f64::consts::PI);
        assert!(refined.hat_area() >= std::f64::consts::PI);
        assert!(refined.points.len() <= 256);
        let mut rng = StdRng::seed_from_u64(651);
        let mut central = 0;
        for _ in 0..10_000 {
            let x = refined.try_sample_one(&mut rng).unwrap();
            central += usize::from(x.abs() <= 1.0);
        }
        assert!((4700..5300).contains(&central));
    }

    #[test]
    fn adaptive_log_sampler_recovers_from_underflow_in_broad_tail_proposals() {
        let normal = TransformedDensityRejection::with_adaptive_transform(
            |x| (-0.5 * x * x).exp(),
            |x| -x * (-0.5 * x * x).exp(),
            &[-0.001, 0.001],
            TdrTransform::Log,
            (f64::NEG_INFINITY, f64::INFINITY),
            0.97,
            256,
        )
        .unwrap();
        let area = (2.0 * std::f64::consts::PI).sqrt();
        assert!(normal.squeeze_hat_ratio() >= 0.97);
        assert!(normal.squeeze_area() <= area && area <= normal.hat_area());

        let exponential = TransformedDensityRejection::with_adaptive_transform(
            |x| (-x).exp(),
            |x| -(-x).exp(),
            &[0.0, 1.0],
            TdrTransform::Log,
            (0.0, f64::INFINITY),
            0.95,
            2,
        )
        .unwrap();
        assert!((exponential.squeeze_area() - (1.0 - (-1.0_f64).exp())).abs() < 1e-14);
        assert!((exponential.hat_area() - 1.0).abs() < 1e-14);
    }

    #[test]
    fn an_unsplittable_tail_does_not_hide_other_positive_gaps() {
        let lo = 2.0_f64.powi(53);
        let pdf = |x: f64| (-(x - lo) / 4.0).exp();
        let sampler = TransformedDensityRejection::with_adaptive_transform(
            pdf,
            |x| -0.25 * pdf(x),
            &[lo + 2.0, lo + 8.0],
            TdrTransform::Log,
            (lo, lo + 64.0),
            0.55,
            32,
        )
        .unwrap();
        assert!(sampler.squeeze_hat_ratio() >= 0.55);
    }

    #[test]
    fn refinement_respects_an_exact_envelope_and_a_limited_budget() {
        let uniform = TransformedDensityRejection::with_adaptive_transform(
            |_| 1.0,
            |_| 0.0,
            &[0.0, 2.0],
            TdrTransform::Log,
            (0.0, 2.0),
            1.0,
            20,
        )
        .unwrap();
        assert_eq!(uniform.points.len(), 2);
        assert_eq!(uniform.squeeze_area(), 2.0);
        assert_eq!(uniform.squeeze_hat_ratio(), 1.0);

        let normal = TransformedDensityRejection::with_adaptive_transform(
            |x| (-0.5 * x * x).exp(),
            |x| -x * (-0.5 * x * x).exp(),
            &[-1.0, 1.0],
            TdrTransform::Log,
            (f64::NEG_INFINITY, f64::INFINITY),
            0.999,
            3,
        )
        .unwrap();
        assert_eq!(normal.points.len(), 3);
        assert!(normal.squeeze_hat_ratio() > 0.0 && normal.squeeze_hat_ratio() < 0.999);
        assert!(
            TransformedDensityRejection::with_adaptive_transform(
                |_| 1.0,
                |_| 0.0,
                &[0.0, 1.0],
                TdrTransform::Log,
                (0.0, 1.0),
                0.9,
                1,
            )
            .is_err()
        );
    }
}
