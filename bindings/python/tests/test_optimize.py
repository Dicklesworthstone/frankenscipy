"""Differential acceptance tests for `frankenscipy.optimize` against separate-process pinned SciPy."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

import frankenscipy as fsci
from frankenscipy import OptimizeWarning, UnsupportedFeatureError


def _rosenbrock(x: np.ndarray) -> float:
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))


def _rosenbrock_jac(x: np.ndarray) -> np.ndarray:
    g = np.zeros_like(x, dtype=np.float64)
    g[:-1] += -400.0 * x[:-1] * (x[1:] - x[:-1] ** 2) - 2.0 * (1.0 - x[:-1])
    g[1:] += 200.0 * (x[1:] - x[:-1] ** 2)
    return g


def _rosenbrock_hess(x: np.ndarray) -> np.ndarray:
    n = len(x)
    h = np.zeros((n, n), dtype=np.float64)
    for i in range(n - 1):
        h[i, i] += 1200.0 * x[i] ** 2 - 400.0 * x[i + 1] + 2.0
        h[i, i + 1] -= 400.0 * x[i]
        h[i + 1, i] -= 400.0 * x[i]
        h[i + 1, i + 1] += 200.0
    return h


def _rosenbrock_hessp(x: np.ndarray, p: np.ndarray) -> np.ndarray:
    return _rosenbrock_hess(x) @ p


def _quad_aniso(x: np.ndarray) -> float:
    w = np.array([1.0, 5.0, 20.0], dtype=np.float64)
    t = np.array([1.5, -2.0, 0.75], dtype=np.float64)
    return float(np.sum(w * (x - t) ** 2))


def _quad_aniso_jac(x: np.ndarray) -> np.ndarray:
    w = np.array([1.0, 5.0, 20.0], dtype=np.float64)
    t = np.array([1.5, -2.0, 0.75], dtype=np.float64)
    return 2.0 * w * (x - t)


@pytest.mark.parametrize(
    "method,use_jac,use_hess,use_hessp,atol_x,atol_f",
    [
        ("BFGS", True, False, False, 1e-4, 1e-8),
        ("BFGS", False, False, False, 1e-4, 1e-8),
        ("CG", True, False, False, 1e-4, 1e-8),
        ("L-BFGS-B", True, False, False, 1e-4, 1e-8),
        ("Powell", False, False, False, 1e-3, 1e-6),
        ("Nelder-Mead", False, False, False, 1e-3, 1e-6),
        ("Newton-CG", True, True, False, 1e-4, 1e-8),
        ("trust-ncg", True, False, True, 1e-4, 1e-8),
        ("SLSQP", True, False, False, 1e-3, 1e-6),
        ("COBYLA", False, False, False, 1e-2, 1e-4),
    ],
)
def test_minimize_methods_match_scipy_values_and_convergence(
    oracle, method, use_jac, use_hess, use_hessp, atol_x, atol_f
):
    x0 = np.array([-1.2, 1.0], dtype=np.float64)
    # Use anisotropic quadratic for derivative-free COBYLA (Rosenbrock is famously slow for COBYLA)
    if method == "COBYLA":
        problem = "quadratic_aniso"
        x0 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        fun = _quad_aniso
        jac_fn = _quad_aniso_jac if use_jac else None
        hess_fn = None
        hessp_fn = None
        opts = {"maxiter": 2000}
    else:
        problem = "rosenbrock"
        fun = _rosenbrock
        jac_fn = _rosenbrock_jac if use_jac else None
        hess_fn = _rosenbrock_hess if use_hess else None
        hessp_fn = _rosenbrock_hessp if use_hessp else None
        opts = {"maxiter": 2000}

    got = fsci.optimize.minimize(
        fun, x0, method=method, jac=jac_fn, hess=hess_fn, hessp=hessp_fn, options=opts
    )
    ref = oracle.call(
        "optimize.minimize",
        problem=problem,
        x0=x0,
        method=method,
        use_jac=use_jac,
        use_hess=use_hess,
        use_hessp=use_hessp,
        options=opts,
    )

    assert got.success is True
    assert ref["success"] is True
    assert got.status == 0
    assert ref["status"] == 0
    assert got.nit >= 1 and got.nfev >= 1
    np.testing.assert_allclose(got.x, np.asarray(ref["x"]), rtol=1e-3, atol=atol_x)
    assert abs(got.fun - ref["fun"]) <= atol_f


def test_minimize_bounded_lbfgsb_and_casp_default_method(oracle):
    # Bounds force active constraint x[0] <= 0.5, x[1] >= -1.0, x[2] <= 0.25.
    x0 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    bounds = [(-2.0, 0.5), (-1.0, 2.0), (-2.0, 0.25)]

    # Default method=None reuses CASP selector -> L-BFGS-B because box bounds are present.
    casp_dec = fsci.optimize.select_method(x0, has_bounds=True)
    assert casp_dec["method"] == "L-BFGS-B"

    got = fsci.optimize.minimize(_quad_aniso, x0, jac=_quad_aniso_jac, bounds=bounds)
    ref = oracle.call(
        "optimize.minimize",
        problem="quadratic_aniso",
        x0=x0,
        method="L-BFGS-B",
        use_jac=True,
        bounds=bounds,
    )
    assert got.method == "L-BFGS-B"
    assert got.success is True and ref["success"] is True
    np.testing.assert_allclose(got.x, np.asarray(ref["x"]), rtol=1e-6, atol=1e-6)
    assert abs(got.fun - ref["fun"]) < 1e-10


def test_minimize_non_convergence_metadata_and_warnings(oracle):
    x0 = np.array([-1.2, 1.0], dtype=np.float64)
    got = fsci.optimize.minimize(
        _rosenbrock, x0, method="BFGS", jac=_rosenbrock_jac, options={"maxiter": 1}
    )
    ref = oracle.call(
        "optimize.minimize",
        problem="rosenbrock",
        x0=x0,
        method="BFGS",
        use_jac=True,
        options={"maxiter": 1},
    )
    assert got.success is False
    assert ref["success"] is False
    assert got.status != 0
    assert got.status_name == "max_iterations"
    assert got.nit <= 1
    assert isinstance(got.message, str) and len(got.message) > 0
    assert np.all(np.isfinite(got.x)) and math.isfinite(got.fun)

    # Unknown option warns in strict mode and fails closed in hardened mode.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_strict = fsci.optimize.minimize(
            _quad_aniso,
            np.array([0.0, 0.0, 0.0]),
            method="BFGS",
            jac=_quad_aniso_jac,
            options={"not_a_real_option": 42},
            mode="strict",
        )
    assert res_strict.success is True
    assert any(issubclass(w.category, OptimizeWarning) for w in caught)

    with pytest.raises(UnsupportedFeatureError, match="hardened mode"):
        fsci.optimize.minimize(
            _quad_aniso,
            np.array([0.0, 0.0, 0.0]),
            method="BFGS",
            jac=_quad_aniso_jac,
            options={"not_a_real_option": 42},
            mode="hardened",
        )


def test_minimize_callback_exception_propagation_and_early_stop():
    class CustomSentinelError(RuntimeError):
        pass

    def bad_fun(x):
        raise CustomSentinelError("boom inside objective")

    with pytest.raises(CustomSentinelError, match="boom inside objective"):
        fsci.optimize.minimize(bad_fun, [1.0, 2.0], method="BFGS")

    seen = []

    def stop_early(xk):
        seen.append(xk.copy())
        return len(seen) >= 2

    res = fsci.optimize.minimize(
        _rosenbrock, [-1.2, 1.0], method="BFGS", jac=_rosenbrock_jac, callback=stop_early
    )
    assert len(seen) >= 2
    assert res.status_name == "callback_stop" or res.success is False


@pytest.mark.parametrize(
    "method,bracket,x0,x1,use_fp,use_fp2",
    [
        ("brentq", (1.0, 2.0), None, None, False, False),
        ("brenth", (1.0, 2.0), None, None, False, False),
        ("bisect", (1.0, 2.0), None, None, False, False),
        ("ridder", (1.0, 2.0), None, None, False, False),
        ("toms748", (1.0, 2.0), None, None, False, False),
        ("secant", None, 1.0, 2.0, False, False),
        ("newton", None, 1.5, None, True, False),
        ("halley", None, 1.5, None, True, True),
    ],
)
def test_root_scalar_all_qualified_methods_match_scipy(
    oracle, method, bracket, x0, x1, use_fp, use_fp2
):
    f = lambda x: x**3 - x - 2.0
    fp = lambda x: 3.0 * x**2 - 1.0
    fp2 = lambda x: 6.0 * x

    got = fsci.optimize.root_scalar(
        f,
        method=method,
        bracket=bracket,
        x0=x0,
        x1=x1,
        fprime=fp if use_fp else None,
        fprime2=fp2 if use_fp2 else None,
    )
    ref = oracle.call(
        "optimize.root_scalar",
        problem="cubic",
        method=method,
        bracket=list(bracket) if bracket else None,
        x0=x0,
        x1=x1,
        use_fprime=use_fp,
        use_fprime2=use_fp2,
    )
    assert got.converged is True and ref["converged"] is True
    assert abs(got.root - ref["root"]) < 1e-11
    assert got.iterations >= 1 and got.function_calls >= 1


def test_root_scalar_and_brentq_non_convergence_and_sign_error():
    f = lambda x: math.cos(x) - x
    # maxiter=1 prevents convergence
    res = fsci.optimize.root_scalar(f, method="bisect", bracket=(0.0, 1.0), maxiter=1)
    assert res.converged is False
    assert res.status != 0

    with pytest.raises(RuntimeError):
        fsci.optimize.brentq(f, 0.0, 1.0, maxiter=1, disp=True)

    root, info = fsci.optimize.brentq(f, 0.0, 1.0, maxiter=1, full_output=True, disp=False)
    assert info.converged is False
    assert math.isfinite(root)

    # Same-sign bracket raises ValueError
    with pytest.raises(ValueError):
        fsci.optimize.brentq(lambda x: x * x + 1.0, -1.0, 1.0)


@pytest.mark.parametrize("method", ["highs", "highs-ds", "highs-ipm"])
def test_linprog_matches_scipy_values_and_duals(oracle, method):
    # Minimize -x0 - 2*x1 subject to x0 + x1 <= 4, x0 <= 2, x1 <= 3, x >= 0
    c = np.array([-1.0, -2.0], dtype=np.float64)
    a_ub = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    b_ub = np.array([4.0, 2.0, 3.0], dtype=np.float64)

    got = fsci.optimize.linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=(0.0, None), method=method)
    ref = oracle.call(
        "optimize.linprog", c=c, A_ub=a_ub, b_ub=b_ub, bounds=[0.0, None], method=method
    )
    assert got.success is True and ref["success"] is True
    assert got.status == 0 and ref["status"] == 0
    np.testing.assert_allclose(got.x, np.asarray(ref["x"]), rtol=1e-7, atol=1e-8)
    assert abs(got.fun - ref["fun"]) < 1e-8
    np.testing.assert_allclose(got.slack, np.asarray(ref["slack"]), rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(
        got.ineqlin.marginals, np.asarray(ref["ineqlin_marginals"]), rtol=1e-6, atol=1e-7
    )


def test_linprog_infeasible_and_unbounded_match_scipy(oracle):
    # Infeasible: x0 >= 0, x0 <= -1
    res_inf = fsci.optimize.linprog([1.0], A_ub=[[1.0]], b_ub=[-1.0], bounds=(0.0, None))
    ref_inf = oracle.call("optimize.linprog", c=[1.0], A_ub=[[1.0]], b_ub=[-1.0], bounds=[0.0, None])
    assert res_inf.success is False and ref_inf["success"] is False
    assert res_inf.status == 2 and ref_inf["status"] == 2
    assert res_inf.x is None

    # Unbounded: min -x0 s.t. x0 >= 0
    res_unb = fsci.optimize.linprog([-1.0], bounds=(0.0, None))
    ref_unb = oracle.call("optimize.linprog", c=[-1.0], bounds=[0.0, None])
    assert res_unb.success is False and ref_unb["success"] is False
    assert res_unb.status == 3 and ref_unb["status"] == 3
    assert res_unb.x is None
