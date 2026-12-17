"""Differential acceptance tests for `frankenscipy.stats` against separate-process pinned SciPy."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import frankenscipy as fsci
from frankenscipy import (
    ConstantInputWarning,
    LinAlgError,
    NearConstantInputWarning,
)


@pytest.mark.parametrize(
    "family,shapes,loc,scale,xs,qs",
    [
        ("norm", (), 1.5, 2.25, [-2.0, 0.0, 1.5, 4.2], [0.01, 0.25, 0.5, 0.99]),
        ("t", (5.0,), -0.5, 1.75, [-3.0, -0.5, 0.0, 2.5], [0.05, 0.5, 0.95]),
        ("chi2", (4.0,), 0.25, 1.5, [0.5, 2.0, 5.5, 12.0], [0.1, 0.5, 0.9]),
        ("f", (3.0, 8.0), 0.0, 2.0, [0.4, 1.5, 4.0], [0.1, 0.5, 0.9]),
        ("beta", (2.5, 4.0), -1.0, 3.0, [-0.5, 0.2, 1.1, 1.8], [0.1, 0.5, 0.9]),
        ("gamma", (3.2,), 0.5, 1.8, [1.0, 3.0, 7.5], [0.1, 0.5, 0.9]),
        ("expon", (), -0.25, 2.5, [0.0, 1.0, 5.0], [0.05, 0.5, 0.95]),
    ],
)
def test_continuous_distributions_match_scipy(oracle, family, shapes, loc, scale, xs, qs):
    dist = getattr(fsci.stats, family)
    frozen = dist(*shapes, loc=loc, scale=scale)
    x_arr = np.array(xs, dtype=np.float64).reshape(2, -1) if len(xs) == 4 else np.array(xs)
    q_arr = np.array(qs, dtype=np.float64)

    for method in ("pdf", "logpdf", "cdf", "logcdf", "sf", "logsf"):
        got = getattr(frozen, method)(x_arr)
        got_direct = getattr(dist, method)(x_arr, *shapes, loc=loc, scale=scale)
        ref = np.asarray(
            oracle.call(
                "stats.continuous",
                family=family,
                shapes=list(shapes),
                loc=loc,
                scale=scale,
                method=method,
                x=x_arr,
            )["value"],
            dtype=np.float64,
        )
        np.testing.assert_allclose(got, got_direct, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(got, ref, rtol=1e-8, atol=1e-10)

    for method in ("ppf", "isf"):
        got = getattr(frozen, method)(q_arr)
        ref = np.asarray(
            oracle.call(
                "stats.continuous",
                family=family,
                shapes=list(shapes),
                loc=loc,
                scale=scale,
                method=method,
                x=q_arr,
            )["value"],
            dtype=np.float64,
        )
        np.testing.assert_allclose(got, ref, rtol=1e-7, atol=1e-8)

    for moment in ("mean", "var", "std", "entropy"):
        got_m = getattr(frozen, moment)()
        ref_m = oracle.call(
            "stats.continuous",
            family=family,
            shapes=list(shapes),
            loc=loc,
            scale=scale,
            method=moment,
        )["value"]
        assert np.isclose(got_m, ref_m, rtol=1e-10, atol=1e-11), f"{family}.{moment}: {got_m} vs {ref_m}"


@pytest.mark.parametrize(
    "family,shapes,loc,ks,qs",
    [
        ("poisson", (3.5,), 1.0, [0, 1, 2, 4, 7, 2.5], [0.05, 0.5, 0.95]),
        ("binom", (12, 0.35), 2.0, [1, 2, 5, 9, 14, 4.5], [0.05, 0.5, 0.95]),
    ],
)
def test_discrete_distributions_match_scipy(oracle, family, shapes, loc, ks, qs):
    dist = getattr(fsci.stats, family)
    frozen = dist(*shapes, loc=loc)
    k_arr = np.array(ks, dtype=np.float64)
    q_arr = np.array(qs, dtype=np.float64)

    for method in ("pmf", "logpmf", "cdf", "logcdf", "sf", "logsf"):
        got = getattr(frozen, method)(k_arr)
        ref = np.asarray(
            oracle.call(
                "stats.discrete",
                family=family,
                shapes=list(shapes),
                loc=loc,
                method=method,
                k=k_arr,
            )["value"],
            dtype=np.float64,
        )
        np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-11)

    for method in ("ppf", "isf"):
        got = getattr(frozen, method)(q_arr)
        ref = np.asarray(
            oracle.call(
                "stats.discrete",
                family=family,
                shapes=list(shapes),
                loc=loc,
                method=method,
                k=q_arr,
            )["value"],
            dtype=np.float64,
        )
        np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)

    for moment in ("mean", "var", "std"):
        got_m = getattr(frozen, moment)()
        ref_m = oracle.call(
            "stats.discrete", family=family, shapes=list(shapes), loc=loc, method=moment
        )["value"]
        assert np.isclose(got_m, ref_m, rtol=1e-12, atol=1e-12)


def test_covariance_representations_and_whiten_colorize_match_scipy(oracle):
    # 1. Diagonal (including singular zero variance and extreme scales)
    diag = np.array([4.0, 0.0, 9.0], dtype=np.float64)
    cov_d = fsci.stats.Covariance.from_diagonal(diag)
    x_2d = np.array([[2.0, 0.0, -3.0], [-4.0, 0.0, 6.0]], dtype=np.float64)
    z_2d = np.array([[1.0, 7.0, -0.5], [0.25, -3.0, 2.0]], dtype=np.float64)
    ref_d = oracle.call(
        "stats.covariance",
        spec={"kind": "diagonal", "diag": diag},
        whiten_x=x_2d,
        colorize_x=z_2d,
    )
    assert cov_d.rank == ref_d["rank"] == 2
    assert np.isclose(cov_d.log_pdet, ref_d["log_pdet"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cov_d.covariance, np.asarray(ref_d["covariance"]), atol=1e-14)
    w_got = cov_d.whiten(x_2d)
    c_got = cov_d.colorize(z_2d)
    assert w_got.shape == (2, 3) and c_got.shape == (2, 3)
    np.testing.assert_allclose(w_got, np.asarray(ref_d["whiten"]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(c_got, np.asarray(ref_d["colorize"]), rtol=1e-12, atol=1e-12)

    # 2. Cholesky
    chol = np.array([[2.0, 0.0], [0.5, 1.5]], dtype=np.float64)
    cov_c = fsci.stats.Covariance.from_cholesky(chol)
    x2 = np.array([1.2, -0.8], dtype=np.float64)
    ref_c = oracle.call(
        "stats.covariance",
        spec={"kind": "cholesky", "chol": chol},
        whiten_x=x2,
        colorize_x=x2,
    )
    assert cov_c.rank == ref_c["rank"] == 2
    assert np.isclose(cov_c.log_pdet, ref_c["log_pdet"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cov_c.whiten(x2), np.asarray(ref_c["whiten"]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cov_c.colorize(x2), np.asarray(ref_c["colorize"]), rtol=1e-12, atol=1e-12)

    # 3. Eigendecomposition (tiny scale 1e-240 and huge scale 1e240)
    theta = 0.6
    v = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    for scale in (1e-240, 1e240):
        w = np.array([1.5 * scale, 3.0 * scale], dtype=np.float64)
        cov_e = fsci.stats.Covariance.from_eigendecomposition((w, v))
        ref_e = oracle.call("stats.covariance", spec={"kind": "eigendecomposition", "w": w, "v": v})
        assert cov_e.rank == ref_e["rank"] == 2
        assert np.isclose(cov_e.log_pdet, ref_e["log_pdet"], rtol=1e-11, atol=1e-11)

    # 4. Precision
    prec = np.array([[2.0, -0.5], [-0.5, 1.5]], dtype=np.float64)
    cov_p = fsci.stats.Covariance.from_precision(prec)
    ref_p = oracle.call(
        "stats.covariance", spec={"kind": "precision", "precision": prec}, whiten_x=x2
    )
    assert cov_p.rank == ref_p["rank"] == 2
    assert np.isclose(cov_p.log_pdet, ref_p["log_pdet"], rtol=1e-11, atol=1e-11)
    # Orthogonal gauge: ||whiten(x)||_2^2 == x^T Precision x
    assert np.isclose(
        float(np.sum(cov_p.whiten(x2) ** 2)),
        float(np.sum(np.asarray(ref_p["whiten"]) ** 2)),
        rtol=1e-11,
        atol=1e-12,
    )


def test_multivariate_normal_full_and_singular_match_scipy(oracle):
    mean = np.array([1.0, -0.5], dtype=np.float64)
    cov = np.array([[2.0, 0.6], [0.6, 1.5]], dtype=np.float64)
    pts = np.array([[1.0, -0.5], [2.2, 0.3], [-0.4, -1.8]], dtype=np.float64)

    rv = fsci.stats.multivariate_normal(mean=mean, cov=cov)
    for method in ("pdf", "logpdf", "cdf"):
        got = getattr(rv, method)(pts)
        ref = np.asarray(
            oracle.call("stats.mvn", mean=mean, cov=cov, method=method, x=pts)["value"],
            dtype=np.float64,
        )
        tol = 1e-6 if method == "cdf" else 1e-11
        np.testing.assert_allclose(got, ref, rtol=tol, atol=tol)

    ent_got = rv.entropy()
    ent_ref = oracle.call("stats.mvn", mean=mean, cov=cov, method="entropy")["value"]
    assert np.isclose(ent_got, ent_ref, rtol=1e-12, atol=1e-12)

    # Singular covariance: fails closed when allow_singular=False, succeeds when allow_singular=True
    sing_cov = np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float64)
    with pytest.raises(LinAlgError):
        fsci.stats.multivariate_normal(mean=[0.0, 0.0], cov=sing_cov, allow_singular=False)

    rv_sing = fsci.stats.multivariate_normal(mean=[0.0, 0.0], cov=sing_cov, allow_singular=True)
    pt_in = np.array([1.0, 1.0], dtype=np.float64)
    pt_out = np.array([1.0, -1.0], dtype=np.float64)
    ref_in = oracle.call(
        "stats.mvn", mean=[0.0, 0.0], cov=sing_cov, allow_singular=True, method="logpdf", x=pt_in
    )["value"]
    ref_out = oracle.call(
        "stats.mvn", mean=[0.0, 0.0], cov=sing_cov, allow_singular=True, method="logpdf", x=pt_out
    )["value"]
    assert np.isclose(rv_sing.logpdf(pt_in), ref_in, rtol=1e-10, atol=1e-10)
    assert np.isneginf(rv_sing.logpdf(pt_out)) and np.isneginf(ref_out)


def test_hypothesis_tests_warnings_and_hardened_mode(oracle):
    a = np.array([2.1, 2.5, 3.0, 2.8, 3.3, 2.9, 3.1], dtype=np.float64)
    b = np.array([1.8, 2.0, 2.4, 2.1, 1.9, 2.3, 2.2, 2.5], dtype=np.float64)

    for equal_var in (True, False):
        for alt in ("two-sided", "less", "greater"):
            got = fsci.stats.ttest_ind(a, b, equal_var=equal_var, alternative=alt)
            ref = oracle.call("stats.ttest_ind", a=a, b=b, equal_var=equal_var, alternative=alt)
            assert np.isclose(got.statistic, ref["statistic"], rtol=1e-11, atol=1e-12)
            assert np.isclose(got.pvalue, ref["pvalue"], rtol=1e-10, atol=1e-12)
            assert np.isclose(got.df, ref["df"], rtol=1e-11, atol=1e-12)

    for alt in ("two-sided", "less", "greater"):
        got1 = fsci.stats.ttest_1samp(a, 2.5, alternative=alt)
        ref1 = oracle.call("stats.ttest_1samp", a=a, popmean=2.5, alternative=alt)
        assert np.isclose(got1.statistic, ref1["statistic"], rtol=1e-11, atol=1e-12)
        assert np.isclose(got1.pvalue, ref1["pvalue"], rtol=1e-10, atol=1e-12)

    # pearsonr & spearmanr normal + warning propagation
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
    y = np.array([1.2, 1.9, 3.1, 3.9, 5.2, 5.8], dtype=np.float64)
    pr = fsci.stats.pearsonr(x, y)
    pr_ref = oracle.call("stats.pearsonr", x=x, y=y)
    assert np.isclose(pr.statistic, pr_ref["statistic"], rtol=1e-12, atol=1e-12)
    assert np.isclose(pr.pvalue, pr_ref["pvalue"], rtol=1e-10, atol=1e-12)

    # Constant input emits ConstantInputWarning forwarded from core fsci-runtime!
    c_arr = np.array([5.0, 5.0, 5.0, 5.0, 5.0], dtype=np.float64)
    with warnings.catch_warnings(record=True) as caught_c:
        warnings.simplefilter("always")
        pr_c = fsci.stats.pearsonr(c_arr, [1.0, 2.0, 3.0, 4.0, 5.0])
    assert np.isnan(pr_c.statistic) and np.isnan(pr_c.pvalue)
    assert any(issubclass(w.category, ConstantInputWarning) for w in caught_c)

    # Near-constant input emits NearConstantInputWarning forwarded from core fsci-runtime!
    nc = np.array([1.0, 1.0, 1.0, 1.0, 1.0 + 1e-14], dtype=np.float64)
    with warnings.catch_warnings(record=True) as caught_nc:
        warnings.simplefilter("always")
        _ = fsci.stats.pearsonr(nc, [1.0, 2.0, 3.0, 4.0, 5.0])
    assert any(issubclass(w.category, NearConstantInputWarning) for w in caught_nc)

    # Spearmanr with ties and constant input warning
    sr = fsci.stats.spearmanr([1.0, 2.0, 2.0, 4.0, 5.0], [1.0, 3.0, 2.0, 4.0, 5.0])
    sr_ref = oracle.call(
        "stats.spearmanr", a=[1.0, 2.0, 2.0, 4.0, 5.0], b=[1.0, 3.0, 2.0, 4.0, 5.0]
    )
    assert np.isclose(sr.statistic, sr_ref["statistic"], rtol=1e-12, atol=1e-12)
    assert np.isclose(sr.pvalue, sr_ref["pvalue"], rtol=1e-10, atol=1e-12)
    with warnings.catch_warnings(record=True) as caught_sr:
        warnings.simplefilter("always")
        sr_c = fsci.stats.spearmanr(c_arr, [1.0, 2.0, 3.0, 4.0, 5.0])
    assert np.isnan(sr_c.statistic)
    assert any(issubclass(w.category, ConstantInputWarning) for w in caught_sr)

    # describe
    desc = fsci.stats.describe(a)
    desc_ref = oracle.call("stats.describe", a=a)
    assert desc.nobs == desc_ref["nobs"]
    np.testing.assert_allclose(desc.minmax, desc_ref["minmax"], rtol=1e-13, atol=1e-13)
    assert np.isclose(desc.mean, desc_ref["mean"], rtol=1e-12, atol=1e-12)
    assert np.isclose(desc.variance, desc_ref["variance"], rtol=1e-12, atol=1e-12)
    assert np.isclose(desc.skewness, desc_ref["skewness"], rtol=1e-11, atol=1e-12)
    assert np.isclose(desc.kurtosis, desc_ref["kurtosis"], rtol=1e-11, atol=1e-12)

    # ks_1samp (both callable CDF and named distribution)
    ks_sample = np.array([-1.2, -0.4, 0.1, 0.6, 1.1, 1.8], dtype=np.float64)
    ks_got = fsci.stats.ks_1samp(ks_sample, fsci.stats.norm.cdf)
    ks_named = fsci.stats.ks_1samp(ks_sample, "norm")
    ks_ref = oracle.call("stats.ks_1samp", x=ks_sample, cdf_family="norm")
    assert np.isclose(ks_got.statistic, ks_ref["statistic"], rtol=1e-12, atol=1e-12)
    assert np.isclose(ks_got.pvalue, ks_ref["pvalue"], rtol=1e-10, atol=1e-12)
    assert np.isclose(ks_named.statistic, ks_got.statistic, rtol=1e-14, atol=1e-14)

    # Hardened mode rejects non-finite samples explicitly
    with pytest.raises(ValueError):
        fsci.stats.describe([1.0, float("nan"), 3.0], mode="hardened")
    with pytest.raises(ValueError):
        fsci.stats.ttest_ind([1.0, float("nan"), 3.0], [1.0, 2.0, 3.0], mode="hardened")
