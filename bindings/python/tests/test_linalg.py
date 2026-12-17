"""Differential acceptance tests for `frankenscipy.linalg` against separate-process pinned SciPy."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import frankenscipy as fsci
from frankenscipy import LinAlgError, LinAlgWarning, UnsupportedFeatureError


def _hilbert(n: int) -> np.ndarray:
    i = np.arange(1, n + 1, dtype=np.float64)
    return 1.0 / (i[:, None] + i[None, :] - 1.0)


def test_solve_general_1d_and_2d_matches_scipy(oracle):
    a = np.array(
        [
            [3.2, -1.1, 0.4, 2.5],
            [1.7, 4.8, -0.9, -1.3],
            [-0.5, 2.2, 5.1, 0.8],
            [0.9, -0.4, 1.6, 3.9],
        ],
        dtype=np.float64,
    )
    b1 = np.array([1.0, -2.5, 3.7, 0.25], dtype=np.float64)
    b2 = np.array([[1.0, 0.5], [-2.5, 1.2], [3.7, -0.8], [0.25, 2.0]], dtype=np.float64)

    x1 = fsci.linalg.solve(a, b1)
    ref1 = np.asarray(oracle.call("linalg.solve", a=a, b=b1)["x"])
    np.testing.assert_allclose(x1, ref1, rtol=1e-12, atol=1e-13)
    assert x1.shape == (4,)

    x2 = fsci.linalg.solve(a, b2)
    ref2 = np.asarray(oracle.call("linalg.solve", a=a, b=b2)["x"])
    np.testing.assert_allclose(x2, ref2, rtol=1e-12, atol=1e-13)
    assert x2.shape == (4, 2)

    xt = fsci.linalg.solve(a, b1, transposed=True)
    reft = np.asarray(oracle.call("linalg.solve", a=a, b=b1, transposed=True)["x"])
    np.testing.assert_allclose(xt, reft, rtol=1e-12, atol=1e-13)


def test_solve_assumptions_and_casp_certificate(oracle):
    # Symmetric positive-definite matrix
    m = np.array([[4.0, 1.2, -0.5], [1.2, 3.5, 0.8], [-0.5, 0.8, 2.9]], dtype=np.float64)
    b = np.array([2.0, -1.0, 3.0], dtype=np.float64)

    for assume in ("gen", "sym", "pos"):
        x, cert = fsci.linalg.solve_with_certificate(m, b, assume_a=assume)
        ref = np.asarray(oracle.call("linalg.solve", a=m, b=b, assume_a=assume)["x"])
        np.testing.assert_allclose(x, ref, rtol=1e-12, atol=1e-13)
        assert cert["mode"] == "strict"
        assert cert["action"] is not None
        assert cert["rcond_estimate"] > 1e-4
        assert cert["backward_error"] is None or cert["backward_error"] < 1e-13

    # Diagonal and triangular assumptions
    diag = np.diag([2.0, -4.0, 5.0])
    xd = fsci.linalg.solve(diag, b, assume_a="diagonal")
    np.testing.assert_allclose(xd, b / np.array([2.0, -4.0, 5.0]), rtol=1e-14, atol=1e-14)


def test_ill_conditioned_warns_in_strict_and_rejects_in_hardened(oracle):
    # Hilbert(12) has cond ~ 1.7e16 (rcond ~ 5.8e-17 < 1e-14).
    h12 = _hilbert(12)
    b = np.ones(12, dtype=np.float64)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        x_strict, cert = fsci.linalg.solve_with_certificate(h12, b, mode="strict")
    assert any(issubclass(w.category, LinAlgWarning) for w in caught), (
        f"Expected LinAlgWarning on Hilbert(12), got {[w.category.__name__ for w in caught]}"
    )
    assert cert["warning"] == "ill_conditioned"
    assert cert["rcond_estimate"] < 1e-14
    # Residual should still be bounded in strict mode (and oracle also warns).
    ref = oracle.call("linalg.solve", a=h12, b=b)
    assert any("LinAlgWarning" in w for w in ref["warnings"])
    assert np.linalg.norm(h12 @ x_strict - b) < 1e-6

    # Hardened mode reuses core decision and rejects rcond < 1e-14 fail-closed.
    with pytest.raises(LinAlgError, match="hardened mode"):
        fsci.linalg.solve(h12, b, mode="hardened")

    # inv on ill-conditioned Hilbert(11) warns in strict mode (rcond < 1e-12) and matches
    # SciPy's inverse within ill-conditioned amplification bounds, while near-machine-singular
    # Hilbert(12) (rcond < eps, where SciPy also warns) fails closed with LinAlgError.
    h11 = _hilbert(11)
    with warnings.catch_warnings(record=True) as caught_inv:
        warnings.simplefilter("always")
        inv_h11 = fsci.linalg.inv(h11, mode="strict")
    assert any(issubclass(w.category, LinAlgWarning) for w in caught_inv)
    assert inv_h11.shape == (11, 11)
    ref_inv11 = oracle.call("linalg.inv", a=h11)
    ref_inv11_arr = np.asarray(ref_inv11["inv"])
    # For cond(H11) ~ 5e14, ||H11 @ inv - I|| is O(cond * eps) ~ 0.1-0.3 in both implementations;
    # check normalized backward error ||A @ X - I|| / (||A|| * ||X||) <= 1e-14 (machine-precision stable).
    fsci_be = np.linalg.norm(h11 @ inv_h11 - np.eye(11)) / (
        np.linalg.norm(h11) * np.linalg.norm(inv_h11)
    )
    scipy_be = np.linalg.norm(h11 @ ref_inv11_arr - np.eye(11)) / (
        np.linalg.norm(h11) * np.linalg.norm(ref_inv11_arr)
    )
    assert fsci_be < 1e-14 and scipy_be < 1e-14
    np.testing.assert_allclose(inv_h11, ref_inv11_arr, rtol=1e-1, atol=1e-1)

    ref_inv12 = oracle.call("linalg.inv", a=h12)
    assert any("LinAlgWarning" in w for w in ref_inv12["warnings"])
    with pytest.raises(LinAlgError):
        fsci.linalg.inv(h12, mode="strict")


def test_singular_and_non_pd_raise_linalg_error():
    singular = np.array([[1.0, 2.0], [2.0, 4.0]], dtype=np.float64)
    b = np.array([1.0, 2.0], dtype=np.float64)
    with pytest.raises(LinAlgError):
        fsci.linalg.solve(singular, b)
    with pytest.raises(LinAlgError):
        fsci.linalg.inv(singular)

    indefinite = np.array([[1.0, 2.0], [2.0, 1.0]], dtype=np.float64)
    with pytest.raises(LinAlgError):
        fsci.linalg.cholesky(indefinite)


def test_solve_triangular_matches_scipy(oracle):
    l_mat = np.array([[2.0, 99.0, 99.0], [1.5, 3.0, 99.0], [-0.5, 2.0, 4.0]], dtype=np.float64)
    b1 = np.array([4.0, 7.0, -3.0], dtype=np.float64)
    b2 = np.array([[4.0, 1.0], [7.0, -2.0], [-3.0, 5.0]], dtype=np.float64)

    for lower in (True, False):
        for trans in (0, 1, "T"):
            for unit_diag in (False, True):
                got1 = fsci.linalg.solve_triangular(
                    l_mat, b1, trans=trans, lower=lower, unit_diagonal=unit_diag
                )
                ref1 = np.asarray(
                    oracle.call(
                        "linalg.solve_triangular",
                        a=l_mat,
                        b=b1,
                        trans=trans,
                        lower=lower,
                        unit_diagonal=unit_diag,
                    )["x"]
                )
                np.testing.assert_allclose(got1, ref1, rtol=1e-13, atol=1e-13)

    got2 = fsci.linalg.solve_triangular(l_mat, b2, lower=True)
    ref2 = np.asarray(oracle.call("linalg.solve_triangular", a=l_mat, b=b2, lower=True)["x"])
    np.testing.assert_allclose(got2, ref2, rtol=1e-13, atol=1e-13)


def test_inv_det_lstsq_pinv_match_scipy(oracle):
    a_sq = np.array([[2.0, 1.0, -1.0], [-3.0, -1.0, 2.0], [-2.0, 1.0, 2.0]], dtype=np.float64)
    inv_got = fsci.linalg.inv(a_sq)
    inv_ref = np.asarray(oracle.call("linalg.inv", a=a_sq)["inv"])
    np.testing.assert_allclose(inv_got, inv_ref, rtol=1e-12, atol=1e-13)

    det_got = fsci.linalg.det(a_sq)
    det_ref = oracle.call("linalg.det", a=a_sq)["det"]
    assert np.isclose(det_got, det_ref, rtol=1e-12, atol=1e-13)

    # Tall overdetermined lstsq (1D and 2D RHS) across all 3 drivers
    a_tall = np.array(
        [[1.0, 1.0], [1.0, 2.0], [1.0, 3.0], [1.0, 4.0], [1.0, 5.0]], dtype=np.float64
    )
    b_tall = np.array([2.1, 3.9, 6.2, 7.8, 10.1], dtype=np.float64)
    for driver in ("gelsd", "gelsy", "gelss"):
        x, res, rank, s = fsci.linalg.lstsq(a_tall, b_tall, lapack_driver=driver)
        ref = oracle.call("linalg.lstsq", a=a_tall, b=b_tall, lapack_driver=driver)
        np.testing.assert_allclose(x, np.asarray(ref["x"]), rtol=1e-12, atol=1e-12)
        assert rank == ref["rank"]
        if driver == "gelsy":
            assert np.asarray(res).size == 0
            assert s.size == 0
        else:
            np.testing.assert_allclose(res, ref["residuals"], rtol=1e-11, atol=1e-12)
            np.testing.assert_allclose(s, np.asarray(ref["s"]), rtol=1e-12, atol=1e-12)

    b_2d = np.column_stack([b_tall, b_tall * 2.0 - 1.0])
    x2, res2, rank2, _ = fsci.linalg.lstsq(a_tall, b_2d)
    ref2 = oracle.call("linalg.lstsq", a=a_tall, b=b_2d)
    np.testing.assert_allclose(x2, np.asarray(ref2["x"]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res2, np.asarray(ref2["residuals"]), rtol=1e-11, atol=1e-12)
    assert rank2 == ref2["rank"]

    # Rank-deficient pinv with return_rank=True
    a_rank_def = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [1.0, 0.0, 1.0]], dtype=np.float64)
    p_got, r_got = fsci.linalg.pinv(a_rank_def, return_rank=True)
    p_ref = oracle.call("linalg.pinv", a=a_rank_def)
    np.testing.assert_allclose(p_got, np.asarray(p_ref["pinv"]), rtol=1e-11, atol=1e-12)
    assert r_got == p_ref["rank"] == 2


def test_lu_qr_svd_cholesky_eigh_match_scipy(oracle):
    # LU (P, L, U), permute_l, p_indices
    a_sq = np.array(
        [[2.0, 5.0, 8.0, 7.0], [5.0, 2.0, 2.0, 8.0], [7.0, 5.0, 6.0, 6.0], [5.0, 4.0, 4.0, 8.0]],
        dtype=np.float64,
    )
    p, l, u = fsci.linalg.lu(a_sq)
    np.testing.assert_allclose(p @ l @ u, a_sq, rtol=1e-12, atol=1e-12)
    ref_lu = oracle.call("linalg.lu", a=a_sq)
    np.testing.assert_allclose(p, np.asarray(ref_lu["p"]), atol=1e-14)
    np.testing.assert_allclose(l, np.asarray(ref_lu["l"]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(u, np.asarray(ref_lu["u"]), rtol=1e-12, atol=1e-12)

    pl, u2 = fsci.linalg.lu(a_sq, permute_l=True)
    np.testing.assert_allclose(pl @ u2, a_sq, rtol=1e-12, atol=1e-12)

    p_idx, l3, u3 = fsci.linalg.lu(a_sq, p_indices=True)
    ref_lu_idx = oracle.call("linalg.lu", a=a_sq, p_indices=True)
    np.testing.assert_array_equal(p_idx, np.asarray(ref_lu_idx["p"]))
    np.testing.assert_allclose((l3 @ u3)[p_idx], a_sq, rtol=1e-12, atol=1e-12)

    # QR full, economic, r on tall and wide matrices
    for a_rect in (
        np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.5]], dtype=np.float64),
        np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.5, 7.0, 8.0]], dtype=np.float64),
    ):
        m, n = a_rect.shape
        qf, rf = fsci.linalg.qr(a_rect, mode="full")
        assert qf.shape == (m, m) and rf.shape == (m, n)
        np.testing.assert_allclose(qf.T @ qf, np.eye(m), atol=1e-12)
        np.testing.assert_allclose(qf @ rf, a_rect, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.tril(rf, k=-1), 0.0, atol=1e-12)

        qe, re = fsci.linalg.qr(a_rect, mode="economic")
        k = min(m, n)
        assert qe.shape == (m, k) and re.shape == (k, n)
        np.testing.assert_allclose(qe.T @ qe, np.eye(k), atol=1e-12)
        np.testing.assert_allclose(qe @ re, a_rect, rtol=1e-12, atol=1e-12)

        (r_only,) = fsci.linalg.qr(a_rect, mode="r")
        ref_r = np.asarray(oracle.call("linalg.qr", a=a_rect, mode="r")["r"])
        # R rows are unique up to row sign flips.
        np.testing.assert_allclose(np.abs(r_only), np.abs(ref_r), rtol=1e-11, atol=1e-12)

    # SVD full_matrices=True, full_matrices=False, compute_uv=False on tall and wide
    for a_rect in (
        np.array([[1.0, 2.0], [3.0, 4.5], [5.0, 6.0], [7.0, 8.0]], dtype=np.float64),
        np.array([[2.0, 1.0, 0.5, -1.0], [0.2, 3.0, -2.0, 4.0]], dtype=np.float64),
    ):
        m, n = a_rect.shape
        k = min(m, n)
        u_full, s_full, vt_full = fsci.linalg.svd(a_rect, full_matrices=True)
        ref_svd = oracle.call("linalg.svd", a=a_rect, full_matrices=True)
        assert u_full.shape == (m, m) and s_full.shape == (k,) and vt_full.shape == (n, n)
        np.testing.assert_allclose(s_full, np.asarray(ref_svd["s"]), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(u_full.T @ u_full, np.eye(m), atol=1e-12)
        np.testing.assert_allclose(vt_full @ vt_full.T, np.eye(n), atol=1e-12)
        sigma = np.zeros((m, n), dtype=np.float64)
        np.fill_diagonal(sigma, s_full)
        np.testing.assert_allclose(u_full @ sigma @ vt_full, a_rect, rtol=1e-12, atol=1e-12)

        u_thin, s_thin, vt_thin = fsci.linalg.svd(a_rect, full_matrices=False)
        assert u_thin.shape == (m, k) and vt_thin.shape == (k, n)
        np.testing.assert_allclose(u_thin @ np.diag(s_thin) @ vt_thin, a_rect, rtol=1e-12, atol=1e-12)

        s_only = fsci.linalg.svd(a_rect, compute_uv=False)
        np.testing.assert_allclose(s_only, np.asarray(ref_svd["s"]), rtol=1e-12, atol=1e-12)

    # Cholesky upper & lower
    spd = np.array([[6.0, 2.0, 1.0], [2.0, 5.0, 1.5], [1.0, 1.5, 4.0]], dtype=np.float64)
    for lower in (False, True):
        c_got = fsci.linalg.cholesky(spd, lower=lower)
        c_ref = np.asarray(oracle.call("linalg.cholesky", a=spd, lower=lower)["factor"])
        np.testing.assert_allclose(c_got, c_ref, rtol=1e-12, atol=1e-13)

    # Eigh with poison in unused triangle + subsets
    sym_poison_upper = np.array(
        [
            [4.0, 999.0, -888.0, 777.0],
            [1.0, 3.0, 666.0, -555.0],
            [0.5, -0.2, 2.0, 444.0],
            [0.25, 0.75, -0.5, 5.0],
        ],
        dtype=np.float64,
    )
    w_l, v_l = fsci.linalg.eigh(sym_poison_upper, lower=True)
    ref_el = oracle.call("linalg.eigh", a=sym_poison_upper, lower=True)
    np.testing.assert_allclose(w_l, np.asarray(ref_el["w"]), rtol=1e-12, atol=1e-12)
    sym_true = np.tril(sym_poison_upper) + np.tril(sym_poison_upper, -1).T
    np.testing.assert_allclose(sym_true @ v_l, v_l @ np.diag(w_l), rtol=1e-12, atol=1e-12)

    w_idx = fsci.linalg.eigh(
        sym_true, eigvals_only=True, subset_by_index=(1, 2)
    )
    ref_idx = np.asarray(
        oracle.call("linalg.eigh", a=sym_true, eigvals_only=True, subset_by_index=[1, 2])["w"]
    )
    np.testing.assert_allclose(w_idx, ref_idx, rtol=1e-12, atol=1e-12)

    w_val = fsci.linalg.eigh(
        sym_true, eigvals_only=True, subset_by_value=(1.5, 4.5)
    )
    ref_val = np.asarray(
        oracle.call("linalg.eigh", a=sym_true, eigvals_only=True, subset_by_value=[1.5, 4.5])["w"]
    )
    np.testing.assert_allclose(w_val, ref_val, rtol=1e-12, atol=1e-12)


def test_empty_arrays_across_linalg():
    e00 = np.zeros((0, 0), dtype=np.float64)
    e0 = np.zeros((0,), dtype=np.float64)
    e03 = np.zeros((0, 3), dtype=np.float64)
    e30 = np.zeros((3, 0), dtype=np.float64)

    assert fsci.linalg.solve(e00, e0).shape == (0,)
    assert fsci.linalg.solve(e00, e03).shape == (0, 3)
    assert fsci.linalg.solve_triangular(e00, e0).shape == (0,)
    assert fsci.linalg.inv(e00).shape == (0, 0)
    assert fsci.linalg.det(e00) == 1.0

    x, res, rank, s = fsci.linalg.lstsq(e03, e0)
    assert x.shape == (3,) and np.all(x == 0.0) and rank == 0 and s.shape == (0,)
    assert np.asarray(res).shape == (0,)

    p_got, p_rank = fsci.linalg.pinv(e03, return_rank=True)
    assert p_got.shape == (3, 0) and p_rank == 0

    p, l, u = fsci.linalg.lu(e00)
    assert p.shape == (0, 0) and l.shape == (0, 0) and u.shape == (0, 0)

    qf, rf = fsci.linalg.qr(e30, mode="full")
    assert qf.shape == (3, 3) and rf.shape == (3, 0)
    qe, re = fsci.linalg.qr(e30, mode="economic")
    assert qe.shape == (3, 0) and re.shape == (0, 0)

    uf, sf, vtf = fsci.linalg.svd(e03, full_matrices=True)
    assert uf.shape == (0, 0) and sf.shape == (0,) and vtf.shape == (3, 3)
    ut, st, vtt = fsci.linalg.svd(e03, full_matrices=False)
    assert ut.shape == (0, 0) and st.shape == (0,) and vtt.shape == (0, 3)

    assert fsci.linalg.cholesky(e00).shape == (0, 0)
    w, v = fsci.linalg.eigh(e00)
    assert w.shape == (0,) and v.shape == (0, 0)


def test_rectangular_lu_fails_closed():
    rect = np.ones((3, 2), dtype=np.float64)
    with pytest.raises(UnsupportedFeatureError):
        fsci.linalg.lu(rect)
