//! Exact expected counts and Pearson goodness-of-fit statistics.

use crate::StatsError;
pub use num_rational::BigRational;

/// Allocate an integer sample size among categories in proportion to integer
/// weights. Each returned rational is reduced. Weights may include zeros but
/// must have a positive sum. Fixed-point probabilities can use their integer
/// numerators as weights when they have a common denominator.
///
/// The result is exact for the supplied weights. Irrational probabilities
/// (such as Benford probabilities) require an explicitly chosen approximation.
pub fn expected_counts_exact(total: u128, weights: &[u64]) -> Result<Vec<BigRational>, StatsError> {
    let sum: u128 = weights.iter().map(|&weight| u128::from(weight)).sum();
    if sum == 0 {
        return Err(StatsError::InvalidArgument(
            "expected weights must have a positive sum".into(),
        ));
    }
    let unit = BigRational::new(total.into(), sum.into());
    Ok(weights
        .iter()
        .map(|&weight| &unit * BigRational::from_integer(weight.into()))
        .collect())
}

/// Compute the exact Pearson statistic `Σ (observed - expected)² / expected`.
///
/// Observations are nonnegative integers. Omit the expected counts for a
/// uniform model, or supply one strictly positive rational per category.
/// The totals must agree exactly and there must be at least two categories
/// and one observation. A zero expectation has no finite rational statistic
/// and returns an error. The return value exposes its reduced numerator and
/// denominator through `numer()` and `denom()`. P-values are separate
/// floating-point approximations.
///
/// ```
/// use fsci_stats::{BigRational, chisquare_exact, expected_counts_exact};
///
/// let expected = expected_counts_exact(5, &[1, 2]).unwrap();
/// let statistic = chisquare_exact(&[2, 3], Some(&expected)).unwrap();
/// assert_eq!(statistic, BigRational::new(1.into(), 10.into()));
/// ```
pub fn chisquare_exact(
    observed: &[u64],
    expected: Option<&[BigRational]>,
) -> Result<BigRational, StatsError> {
    let n = observed.len();
    if n < 2 {
        return Err(StatsError::DataTooSmall {
            required: 2,
            got: n,
        });
    }
    let total: u128 = observed.iter().map(|&count| u128::from(count)).sum();
    if total == 0 {
        return Err(StatsError::InvalidArgument(
            "observed counts must have a positive sum".into(),
        ));
    }
    let uniform = BigRational::new(total.into(), n.into());
    if let Some(expected) = expected {
        if expected.len() != n {
            return Err(StatsError::ShapeMismatch {
                expected: n,
                actual: expected.len(),
            });
        }
        let zero = BigRational::from_integer(0.into());
        let mut sum = zero.clone();
        for count in expected {
            // Inspect the denominator too: BigRational::new_raw permits zero.
            if count.numer() <= zero.numer() || count.denom() <= zero.numer() {
                return Err(StatsError::InvalidArgument(
                    "expected counts require positive numerators and denominators".into(),
                ));
            }
            sum += count;
        }
        if sum != BigRational::from_integer(total.into()) {
            return Err(StatsError::InvalidArgument(
                "observed and expected totals must match exactly".into(),
            ));
        }
    }

    let mut statistic = BigRational::from_integer(0.into());
    for (i, &count) in observed.iter().enumerate() {
        let e = expected.map_or(&uniform, |values| &values[i]);
        let residual = BigRational::from_integer(count.into()) - e;
        statistic += &residual * &residual / e;
    }
    Ok(statistic)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ratio(n: i128, d: i128) -> BigRational {
        BigRational::new(n.into(), d.into())
    }

    #[test]
    fn fractional_counts_and_nonuniform_weights() {
        let expected = expected_counts_exact(5, &[1, 2]).unwrap();
        assert_eq!(expected, [ratio(5, 3), ratio(10, 3)]);
        assert_eq!(
            chisquare_exact(&[2, 3], Some(&expected)).unwrap(),
            ratio(1, 10)
        );
        assert_eq!(expected_counts_exact(5, &[2, 4]).unwrap(), expected);
        assert_eq!(
            expected_counts_exact(5, &[0, 1]).unwrap(),
            [ratio(0, 1), ratio(5, 1)]
        );
    }

    #[test]
    fn uniform_counts_above_float_and_machine_integer_limits() {
        let n = 1_u64 << 54;
        assert_eq!(
            chisquare_exact(&[n - 1, n + 1], None).unwrap(),
            ratio(1, 1_i128 << 53)
        );
        let hi = u64::MAX;
        let expected = expected_counts_exact(2 * u128::from(hi), &[hi, hi]).unwrap();
        assert_eq!(
            chisquare_exact(&[hi, hi], Some(&expected)).unwrap(),
            ratio(0, 1)
        );
    }

    #[test]
    fn undefined_statistics_and_mismatched_totals_fail() {
        assert!(expected_counts_exact(5, &[0, 0]).is_err());
        assert!(chisquare_exact(&[4], None).is_err());
        assert!(chisquare_exact(&[0, 0], None).is_err());
        assert!(chisquare_exact(&[2, 3], Some(&[ratio(5, 1)])).is_err());
        assert!(chisquare_exact(&[2, 3], Some(&[ratio(0, 1), ratio(5, 1)])).is_err());
        assert!(chisquare_exact(&[2, 3], Some(&[ratio(-1, 1), ratio(6, 1)])).is_err());
        let invalid = [BigRational::new_raw(1.into(), 0.into()), ratio(1, 1)];
        assert!(chisquare_exact(&[2, 3], Some(&invalid)).is_err());
        let n = 1_i128 << 54;
        let wrong = [ratio(n, 1), ratio(n + 1, 1)];
        assert!(chisquare_exact(&[1 << 54, 1 << 54], Some(&wrong)).is_err());
    }
}
