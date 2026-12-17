"""Tests for array conversion, strides, mutation safety, dtypes, unsupported features, and manifest."""

from __future__ import annotations

import hashlib
import sys

import numpy as np
import pytest

import frankenscipy as fsci
from frankenscipy import UnsupportedFeatureError


def _digest(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def test_non_contiguous_fortran_strided_and_negative_stride_views(oracle):
    # Base 6x6 matrix; take a non-contiguous strided slice [::2, ::2] and negative-stride [::-2, ::-2]
    rng = np.random.default_rng(2026)
    base_a = rng.standard_normal((6, 6)) + 5.0 * np.eye(6)
    base_b = rng.standard_normal(6)

    views = [
        ("fortran", np.asfortranarray(base_a[:3, :3]), np.asfortranarray(base_b[:3])),
        ("transposed", base_a[:3, :3].T, base_b[:3]),
        ("strided", base_a[::2, ::2], base_b[::2]),
        ("negative_stride", base_a[::-2, ::-2], base_b[::-2]),
    ]
    for label, a_view, b_view in views:
        assert not a_view.flags.c_contiguous or label == "fortran"
        x = fsci.linalg.solve(a_view, b_view)
        ref = np.asarray(
            oracle.call(
                "linalg.solve",
                a=np.ascontiguousarray(a_view),
                b=np.ascontiguousarray(b_view),
            )["x"]
        )
        np.testing.assert_allclose(x, ref, rtol=1e-12, atol=1e-12, err_msg=f"failed on {label}")
        assert x.flags.c_contiguous and x.dtype == np.float64

    # Non-contiguous view in stats (strided reversed 2D array)
    grid = np.linspace(-2.0, 2.0, 12, dtype=np.float64).reshape(3, 4)
    strided_grid = grid[::-1, ::2]
    assert not strided_grid.flags.c_contiguous
    got_cdf = fsci.stats.norm.cdf(strided_grid)
    ref_cdf = np.asarray(
        oracle.call("stats.continuous", family="norm", method="cdf", x=strided_grid.tolist())["value"]
    )
    assert got_cdf.shape == strided_grid.shape
    assert got_cdf.flags.c_contiguous and got_cdf.dtype == np.float64
    np.testing.assert_allclose(got_cdf, ref_cdf, rtol=1e-12, atol=1e-12)

    # Non-contiguous x0 in optimize.minimize
    x0_base = np.array([0.0, 99.0, 0.0, 99.0, 0.0], dtype=np.float64)
    x0_view = x0_base[::2]
    assert not x0_view.flags.c_contiguous
    res = fsci.optimize.minimize(
        lambda v: float(np.sum((v - np.array([1.0, -2.0, 3.0])) ** 2)),
        x0_view,
        method="BFGS",
    )
    assert res.success is True
    np.testing.assert_allclose(res.x, [1.0, -2.0, 3.0], rtol=1e-5, atol=1e-5)


def test_mutation_safety_readonly_and_overwrite_refusal():
    a = np.array([[4.0, 1.0], [1.0, 3.0]], dtype=np.float64)
    b = np.array([1.0, 2.0], dtype=np.float64)
    a_hash = _digest(a)
    b_hash = _digest(b)

    # Mutable arrays must be untouched byte-for-byte.
    x1 = fsci.linalg.solve(a, b)
    assert _digest(a) == a_hash and _digest(b) == b_hash
    # Mutating the output must never alias or modify inputs.
    x1[:] = -999.0
    assert _digest(b) == b_hash

    # Read-only arrays must succeed cleanly across all three domains.
    a_ro = a.copy()
    b_ro = b.copy()
    a_ro.flags.writeable = False
    b_ro.flags.writeable = False
    x2 = fsci.linalg.solve(a_ro, b_ro)
    np.testing.assert_allclose(a @ x2, b, rtol=1e-13, atol=1e-13)
    assert fsci.linalg.det(a_ro) == pytest.approx(11.0)
    assert fsci.stats.describe(b_ro).nobs == 2
    res_ro = fsci.optimize.minimize(lambda v: float(np.sum(v * v)), b_ro, method="BFGS")
    assert res_ro.success is True

    # overwrite_a=True / overwrite_b=True fail closed with UnsupportedFeatureError.
    with pytest.raises(UnsupportedFeatureError):
        fsci.linalg.solve(a, b, overwrite_a=True)
    with pytest.raises(UnsupportedFeatureError):
        fsci.linalg.solve(a, b, overwrite_b=True)
    with pytest.raises(UnsupportedFeatureError):
        fsci.linalg.inv(a, overwrite_a=True)
    with pytest.raises(UnsupportedFeatureError):
        fsci.linalg.cholesky(a, overwrite_a=True)


def test_dtype_promotion_precision_changes_and_refusals(oracle):
    # Integer and float32 inputs promote cleanly to float64 output dtype.
    a_i32 = np.array([[4, 1], [1, 3]], dtype=np.int32)
    b_i64 = np.array([1, 2], dtype=np.int64)
    x_int = fsci.linalg.solve(a_i32, b_i64)
    assert x_int.dtype == np.float64
    ref_int = np.asarray(oracle.call("linalg.solve", a=a_i32, b=b_i64, dtype="float64")["x"])
    np.testing.assert_allclose(x_int, ref_int, rtol=1e-13, atol=1e-13)

    # float32 precision change: input rounding to float32 shifts solution relative to float64,
    # and frankenscipy matches SciPy on the exact same float32 input.
    a_f64 = np.array([[1.0, 1.0 / 3.0], [1.0 / 3.0, 1.0 / 7.0]], dtype=np.float64)
    b_f64 = np.array([1.0, 1.0 / 5.0], dtype=np.float64)
    a_f32 = a_f64.astype(np.float32)
    b_f32 = b_f64.astype(np.float32)

    x_from_f32 = fsci.linalg.solve(a_f32, b_f32)
    x_from_f64 = fsci.linalg.solve(a_f64, b_f64)
    ref_from_f32 = np.asarray(oracle.call("linalg.solve", a=a_f32.astype(np.float64), b=b_f32.astype(np.float64))["x"])
    assert x_from_f32.dtype == np.float64
    np.testing.assert_allclose(x_from_f32, ref_from_f32, rtol=1e-12, atol=1e-12)
    # Confirm precision shift actually occurred between float32 and float64 inputs.
    assert np.max(np.abs(x_from_f32 - x_from_f64)) > 1e-8

    # uint8 / bool promotion in stats
    u8 = np.array([1, 2, 3, 4, 5], dtype=np.uint8)
    assert fsci.stats.describe(u8).mean == pytest.approx(3.0)

    # Complex dtypes fail closed with UnsupportedFeatureError (never silently drop imaginary part).
    c_mat = np.array([[1.0 + 1.0j, 0.0], [0.0, 2.0]], dtype=np.complex128)
    with pytest.raises(UnsupportedFeatureError, match="complex"):
        fsci.linalg.det(c_mat)
    with pytest.raises(UnsupportedFeatureError, match="complex"):
        fsci.stats.norm.pdf(np.array([1.0 + 2.0j], dtype=np.complex64))

    # Non-numeric dtypes fail closed with TypeError.
    with pytest.raises(TypeError, match="unsupported non-numeric dtype"):
        fsci.linalg.det(np.array([["a", "b"], ["c", "d"]]))
    with pytest.raises(TypeError, match="unsupported non-numeric dtype"):
        fsci.stats.describe(np.array([object(), object()], dtype=object))


def test_unsupported_features_fail_closed_across_all_domains():
    a = np.eye(2, dtype=np.float64)
    b = np.array([1.0, 2.0], dtype=np.float64)

    # linalg unsupported options/methods
    with pytest.raises(UnsupportedFeatureError):
        fsci.linalg.solve(a, b, assume_a="banded")
    with pytest.raises(UnsupportedFeatureError):
        fsci.linalg.solve(a, b, unknown_future_kwarg=True)
    with pytest.raises(UnsupportedFeatureError):
        fsci.linalg.qr(a, pivoting=True)
    with pytest.raises(UnsupportedFeatureError):
        fsci.linalg.qr(a, mode="raw")
    with pytest.raises(UnsupportedFeatureError):
        fsci.linalg.eigh(a, b=a)
    with pytest.raises(UnsupportedFeatureError):
        fsci.linalg.lstsq(a, b, lapack_driver="nonexistent")

    # optimize unsupported methods/options
    with pytest.raises(UnsupportedFeatureError):
        fsci.optimize.minimize(lambda x: float(np.sum(x * x)), [1.0], method="NotARealMethod")
    with pytest.raises(UnsupportedFeatureError):
        fsci.optimize.minimize(
            lambda x: float(np.sum(x * x)),
            [1.0],
            constraints=[{"type": "eq", "fun": lambda x: x[0] - 1.0}],
        )
    with pytest.raises(UnsupportedFeatureError):
        fsci.optimize.root_scalar(lambda x: x, method="itp", bracket=(-1.0, 1.0))
    with pytest.raises(UnsupportedFeatureError):
        fsci.optimize.linprog([1.0], method="simplex")
    with pytest.raises(UnsupportedFeatureError):
        fsci.optimize.linprog([1.0], integrality=[1])

    # stats unsupported operations/options
    with pytest.raises(UnsupportedFeatureError):
        fsci.stats.norm.rvs(size=5)
    with pytest.raises(UnsupportedFeatureError):
        fsci.stats.norm.fit([1.0, 2.0, 3.0])
    with pytest.raises(UnsupportedFeatureError):
        fsci.stats.ttest_ind([1.0, 2.0], [3.0, 4.0], nan_policy="omit")
    with pytest.raises(UnsupportedFeatureError):
        fsci.stats.describe([1.0, 2.0, 3.0], ddof=0)
    with pytest.raises(UnsupportedFeatureError):
        fsci.stats.ks_1samp([0.1, 0.2, 0.3], "cauchy")
    with pytest.raises(UnsupportedFeatureError):
        fsci.stats.ks_1samp([0.1, 0.2, 0.3], "norm", alternative="less")


def test_coverage_manifest_and_separate_denominators():
    manifest = fsci.coverage_manifest()
    assert manifest["package"] == "frankenscipy"
    assert manifest["scipy_delegation"] is False
    assert manifest["rust_workspace_isolated"] is True

    py_denom = manifest["python_qualified_denominator"]
    by_dom = py_denom["by_domain"]
    assert by_dom == {"linalg": 12, "optimize": 5, "stats": 17}
    assert py_denom["total_qualified_operations"] == 34

    rust_sep = manifest["rust_api_coverage_separation"]
    assert rust_sep["pure_rust_workspace_crates"] == 19
    assert rust_sep["python_binding_in_default_workspace"] is False
    assert rust_sep["tracked_separately_in"] == "docs/planning/symbol_census.json"

    # Every declared qualified operation must actually exist on its Python submodule.
    ops = fsci.qualified_operations()
    assert len(ops) == py_denom["total_qualified_operations"]
    for entry in ops:
        submod = getattr(fsci, entry["domain"])
        assert hasattr(submod, entry["name"]), f"Missing declared op {entry['domain']}.{entry['name']}"

    policy = fsci.array_policy()
    assert policy["output_float_dtype"] == "float64"
    assert "UnsupportedFeatureError" in policy["complex_dtype_policy"]
    assert "strict" in policy["runtime_modes"] and "hardened" in policy["runtime_modes"]
    assert not any(m == "scipy" or m.startswith("scipy.") for m in sys.modules)
