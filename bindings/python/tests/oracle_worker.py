"""Standalone separate-process SciPy reference oracle worker.

NEVER imported by the frankenscipy adapter or test process; invoked exclusively
as a child subprocess using `FSCI_SCIPY_ORACLE_PYTHON` to compare frankenscipy
outputs against pinned SciPy over JSON lines.
"""

from __future__ import annotations

import json
import math
import sys
import warnings
from typing import Any

import numpy as np
import scipy
import scipy.linalg
import scipy.optimize
import scipy.stats


def _encode(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return _encode(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        if math.isnan(v):
            return {"__f__": "nan"}
        if math.isinf(v):
            return {"__f__": "inf" if v > 0 else "-inf"}
        return v
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (list, tuple)):
        return [_encode(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _encode(v) for k, v in obj.items()}
    return obj


def _decode(obj: Any) -> Any:
    if isinstance(obj, dict):
        if len(obj) == 1 and "__f__" in obj:
            tag = obj["__f__"]
            if tag == "nan":
                return float("nan")
            if tag == "inf":
                return float("inf")
            if tag == "-inf":
                return float("-inf")
        return {k: _decode(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode(x) for x in obj]
    return obj


def _make_array(data: Any, dtype: str | None = None) -> np.ndarray:
    if dtype is not None:
        return np.array(data, dtype=getattr(np, dtype))
    return np.asarray(data, dtype=np.float64)


def _objective_by_name(name: str):
    if name == "rosenbrock":
        def fun(x):
            x = np.asarray(x, dtype=np.float64)
            return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))

        def jac(x):
            x = np.asarray(x, dtype=np.float64)
            g = np.zeros_like(x)
            g[:-1] += -400.0 * x[:-1] * (x[1:] - x[:-1] ** 2) - 2.0 * (1.0 - x[:-1])
            g[1:] += 200.0 * (x[1:] - x[:-1] ** 2)
            return g

        def hess(x):
            x = np.asarray(x, dtype=np.float64)
            n = len(x)
            h = np.zeros((n, n), dtype=np.float64)
            for i in range(n - 1):
                h[i, i] += 1200.0 * x[i] ** 2 - 400.0 * x[i + 1] + 2.0
                h[i, i + 1] -= 400.0 * x[i]
                h[i + 1, i] -= 400.0 * x[i]
                h[i + 1, i + 1] += 200.0
            return h

        def hessp(x, p):
            return hess(x) @ np.asarray(p, dtype=np.float64)

        return fun, jac, hess, hessp

    if name == "quadratic_aniso":
        weights = np.array([1.0, 5.0, 20.0], dtype=np.float64)
        target = np.array([1.5, -2.0, 0.75], dtype=np.float64)

        def fun(x):
            x = np.asarray(x, dtype=np.float64)
            return float(np.sum(weights * (x - target) ** 2))

        def jac(x):
            x = np.asarray(x, dtype=np.float64)
            return 2.0 * weights * (x - target)

        def hess(x):
            return np.diag(2.0 * weights)

        def hessp(x, p):
            return 2.0 * weights * np.asarray(p, dtype=np.float64)

        return fun, jac, hess, hessp

    raise ValueError(f"unknown objective '{name}'")


def _scalar_fn_by_name(name: str):
    if name == "cubic":
        return (
            lambda x: x**3 - x - 2.0,
            lambda x: 3.0 * x**2 - 1.0,
            lambda x: 6.0 * x,
        )
    if name == "cos_minus_x":
        return (
            lambda x: math.cos(x) - x,
            lambda x: -math.sin(x) - 1.0,
            lambda x: -math.cos(x),
        )
    raise ValueError(f"unknown scalar fn '{name}'")


def _build_covariance(spec: dict[str, Any]) -> scipy.stats.Covariance:
    kind = spec["kind"]
    if kind == "diagonal":
        return scipy.stats.Covariance.from_diagonal(np.asarray(spec["diag"], dtype=np.float64))
    if kind == "cholesky":
        return scipy.stats.Covariance.from_cholesky(np.asarray(spec["chol"], dtype=np.float64))
    if kind == "eigendecomposition":
        w = np.asarray(spec["w"], dtype=np.float64)
        v = np.asarray(spec["v"], dtype=np.float64)
        return scipy.stats.Covariance.from_eigendecomposition((w, v))
    if kind == "precision":
        p = np.asarray(spec["precision"], dtype=np.float64)
        c = spec.get("covariance")
        if c is not None:
            return scipy.stats.Covariance.from_precision(p, np.asarray(c, dtype=np.float64))
        return scipy.stats.Covariance.from_precision(p)
    if kind == "psd":
        mat = np.asarray(spec["psd"], dtype=np.float64)
        w, v = np.linalg.eigh(mat)
        return scipy.stats.Covariance.from_eigendecomposition((w, v))
    raise ValueError(f"unknown covariance kind '{kind}'")


def handle(op: str, payload: dict[str, Any]) -> Any:
    if op == "info":
        return {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        }

    # ── linalg ──
    if op == "linalg.solve":
        a = _make_array(payload["a"], payload.get("dtype"))
        b = _make_array(payload["b"], payload.get("dtype"))
        kw = {}
        for k in ("assume_a", "lower", "transposed", "check_finite"):
            if k in payload and payload[k] is not None:
                kw[k] = payload[k]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            x = scipy.linalg.solve(a, b, **kw)
        return {
            "x": x,
            "warnings": [w.category.__name__ for w in caught],
        }

    if op == "linalg.solve_triangular":
        a = _make_array(payload["a"])
        b = _make_array(payload["b"])
        x = scipy.linalg.solve_triangular(
            a,
            b,
            trans=payload.get("trans", 0),
            lower=payload.get("lower", False),
            unit_diagonal=payload.get("unit_diagonal", False),
        )
        return {"x": x}

    if op == "linalg.inv":
        a = _make_array(payload["a"], payload.get("dtype"))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = scipy.linalg.inv(a)
        return {"inv": out, "warnings": [w.category.__name__ for w in caught]}

    if op == "linalg.det":
        a = _make_array(payload["a"], payload.get("dtype"))
        return {"det": float(scipy.linalg.det(a))}

    if op == "linalg.lstsq":
        a = _make_array(payload["a"])
        b = _make_array(payload["b"])
        x, res, rank, s = scipy.linalg.lstsq(
            a, b, cond=payload.get("cond"), lapack_driver=payload.get("lapack_driver", "gelsd")
        )
        return {"x": x, "residuals": res, "rank": int(rank), "s": s}

    if op == "linalg.pinv":
        a = _make_array(payload["a"])
        out, rank = scipy.linalg.pinv(
            a, atol=payload.get("atol"), rtol=payload.get("rtol"), return_rank=True
        )
        return {"pinv": out, "rank": int(rank)}

    if op == "linalg.lu":
        a = _make_array(payload["a"])
        if payload.get("permute_l"):
            pl, u = scipy.linalg.lu(a, permute_l=True)
            return {"pl": pl, "u": u}
        if payload.get("p_indices"):
            p, l, u = scipy.linalg.lu(a, p_indices=True)
            return {"p": p, "l": l, "u": u}
        p, l, u = scipy.linalg.lu(a)
        return {"p": p, "l": l, "u": u}

    if op == "linalg.qr":
        a = _make_array(payload["a"])
        mode = payload.get("mode", "full")
        out = scipy.linalg.qr(a, mode=mode)
        if mode == "r":
            return {"r": out[0]}
        return {"q": out[0], "r": out[1]}

    if op == "linalg.svd":
        a = _make_array(payload["a"])
        full_matrices = payload.get("full_matrices", True)
        compute_uv = payload.get("compute_uv", True)
        out = scipy.linalg.svd(a, full_matrices=full_matrices, compute_uv=compute_uv)
        if not compute_uv:
            return {"s": out}
        return {"u": out[0], "s": out[1], "vt": out[2]}

    if op == "linalg.cholesky":
        a = _make_array(payload["a"])
        return {"factor": scipy.linalg.cholesky(a, lower=payload.get("lower", False))}

    if op == "linalg.eigh":
        a = _make_array(payload["a"])
        kw: dict[str, Any] = {
            "lower": payload.get("lower", True),
            "eigvals_only": payload.get("eigvals_only", False),
        }
        if payload.get("subset_by_index") is not None:
            kw["subset_by_index"] = tuple(payload["subset_by_index"])
        if payload.get("subset_by_value") is not None:
            kw["subset_by_value"] = tuple(payload["subset_by_value"])
        out = scipy.linalg.eigh(a, **kw)
        if kw["eigvals_only"]:
            return {"w": out}
        return {"w": out[0], "v": out[1]}

    # ── optimize ──
    if op == "optimize.minimize":
        fun, jac, hess, hessp = _objective_by_name(payload["problem"])
        x0 = np.asarray(payload["x0"], dtype=np.float64)
        kw: dict[str, Any] = {"method": payload.get("method")}
        if payload.get("use_jac"):
            kw["jac"] = jac
        if payload.get("use_hess"):
            kw["hess"] = hess
        if payload.get("use_hessp"):
            kw["hessp"] = hessp
        if payload.get("bounds") is not None:
            kw["bounds"] = [tuple(b) for b in payload["bounds"]]
        if payload.get("tol") is not None:
            kw["tol"] = payload["tol"]
        if payload.get("options") is not None:
            kw["options"] = payload["options"]
        res = scipy.optimize.minimize(fun, x0, **kw)
        return {
            "x": res.x,
            "fun": float(res.fun),
            "success": bool(res.success),
            "status": int(res.status),
            "message": str(res.message),
            "nit": int(getattr(res, "nit", 0)),
            "nfev": int(getattr(res, "nfev", 0)),
            "njev": int(getattr(res, "njev", 0)),
        }

    if op == "optimize.root_scalar":
        f, fp, fp2 = _scalar_fn_by_name(payload["problem"])
        kw: dict[str, Any] = {}
        for k in ("method", "x0", "x1", "xtol", "rtol", "maxiter"):
            if payload.get(k) is not None:
                kw[k] = payload[k]
        if payload.get("bracket") is not None:
            kw["bracket"] = tuple(payload["bracket"])
        if payload.get("use_fprime"):
            kw["fprime"] = fp
        if payload.get("use_fprime2"):
            kw["fprime2"] = fp2
        res = scipy.optimize.root_scalar(f, **kw)
        return {
            "root": float(res.root),
            "converged": bool(res.converged),
            "flag": str(res.flag),
            "iterations": int(res.iterations),
            "function_calls": int(res.function_calls),
        }

    if op == "optimize.linprog":
        kw: dict[str, Any] = {"method": payload.get("method", "highs")}
        for k in ("A_ub", "b_ub", "A_eq", "b_eq"):
            if payload.get(k) is not None:
                kw[k] = np.asarray(payload[k], dtype=np.float64)
        if payload.get("bounds") is not None:
            kw["bounds"] = payload["bounds"]
        if payload.get("options") is not None:
            kw["options"] = payload["options"]
        res = scipy.optimize.linprog(np.asarray(payload["c"], dtype=np.float64), **kw)
        return {
            "x": None if res.x is None else res.x,
            "fun": None if res.fun is None else float(res.fun),
            "success": bool(res.success),
            "status": int(res.status),
            "nit": int(res.nit),
            "slack": None if res.slack is None else res.slack,
            "con": None if res.con is None else res.con,
            "ineqlin_marginals": (
                None
                if res.ineqlin is None or res.ineqlin.marginals is None
                else res.ineqlin.marginals
            ),
            "lower_marginals": (
                None
                if res.lower is None or res.lower.marginals is None
                else res.lower.marginals
            ),
        }

    # ── stats ──
    if op == "stats.continuous":
        dist = getattr(scipy.stats, payload["family"])
        shapes = payload.get("shapes", [])
        loc = payload.get("loc", 0.0)
        scale = payload.get("scale", 1.0)
        method = payload["method"]
        if method in ("mean", "var", "std", "entropy"):
            val = getattr(dist, method)(*shapes, loc=loc, scale=scale)
            return {"value": float(val)}
        x = payload["x"]
        if isinstance(x, list):
            x = np.asarray(x, dtype=np.float64)
        val = getattr(dist, method)(x, *shapes, loc=loc, scale=scale)
        return {"value": val}

    if op == "stats.discrete":
        dist = getattr(scipy.stats, payload["family"])
        shapes = payload.get("shapes", [])
        loc = payload.get("loc", 0.0)
        method = payload["method"]
        if method in ("mean", "var", "std"):
            val = getattr(dist, method)(*shapes, loc=loc)
            return {"value": float(val)}
        k = payload["k"]
        if isinstance(k, list):
            k = np.asarray(k, dtype=np.float64)
        val = getattr(dist, method)(k, *shapes, loc=loc)
        return {"value": val}

    if op == "stats.covariance":
        cov = _build_covariance(payload["spec"])
        out: dict[str, Any] = {
            "covariance": cov.covariance,
            "log_pdet": float(cov.log_pdet),
            "rank": int(cov.rank),
        }
        if "whiten_x" in payload:
            out["whiten"] = cov.whiten(np.asarray(payload["whiten_x"], dtype=np.float64))
        if "colorize_x" in payload:
            out["colorize"] = cov.colorize(np.asarray(payload["colorize_x"], dtype=np.float64))
        return out

    if op == "stats.mvn":
        mean = np.asarray(payload["mean"], dtype=np.float64)
        if "cov_spec" in payload:
            cov = _build_covariance(payload["cov_spec"])
            allow_singular = False
        else:
            cov = np.asarray(payload["cov"], dtype=np.float64)
            allow_singular = bool(payload.get("allow_singular", False))
        rv = scipy.stats.multivariate_normal(
            mean=mean, cov=cov, allow_singular=allow_singular
        )
        method = payload["method"]
        if method == "entropy":
            return {"value": float(rv.entropy())}
        x = np.asarray(payload["x"], dtype=np.float64)
        return {"value": getattr(rv, method)(x)}

    if op == "stats.ttest_ind":
        res = scipy.stats.ttest_ind(
            np.asarray(payload["a"], dtype=np.float64),
            np.asarray(payload["b"], dtype=np.float64),
            equal_var=payload.get("equal_var", True),
            alternative=payload.get("alternative", "two-sided"),
        )
        return {"statistic": float(res.statistic), "pvalue": float(res.pvalue), "df": float(res.df)}

    if op == "stats.ttest_1samp":
        res = scipy.stats.ttest_1samp(
            np.asarray(payload["a"], dtype=np.float64),
            float(payload["popmean"]),
            alternative=payload.get("alternative", "two-sided"),
        )
        return {"statistic": float(res.statistic), "pvalue": float(res.pvalue), "df": float(res.df)}

    if op == "stats.pearsonr":
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = scipy.stats.pearsonr(
                np.asarray(payload["x"], dtype=np.float64),
                np.asarray(payload["y"], dtype=np.float64),
                alternative=payload.get("alternative", "two-sided"),
            )
        return {
            "statistic": float(res.statistic),
            "pvalue": float(res.pvalue),
            "warnings": [w.category.__name__ for w in caught],
        }

    if op == "stats.spearmanr":
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = scipy.stats.spearmanr(
                np.asarray(payload["a"], dtype=np.float64),
                np.asarray(payload["b"], dtype=np.float64),
                alternative=payload.get("alternative", "two-sided"),
            )
        return {
            "statistic": float(res.statistic),
            "pvalue": float(res.pvalue),
            "warnings": [w.category.__name__ for w in caught],
        }

    if op == "stats.describe":
        res = scipy.stats.describe(np.asarray(payload["a"], dtype=np.float64))
        return {
            "nobs": int(res.nobs),
            "minmax": [float(res.minmax[0]), float(res.minmax[1])],
            "mean": float(res.mean),
            "variance": float(res.variance),
            "skewness": float(res.skewness),
            "kurtosis": float(res.kurtosis),
        }

    if op == "stats.ks_1samp":
        dist = getattr(scipy.stats, payload["cdf_family"])
        res = scipy.stats.ks_1samp(np.asarray(payload["x"], dtype=np.float64), dist.cdf)
        return {"statistic": float(res.statistic), "pvalue": float(res.pvalue)}

    raise ValueError(f"unknown oracle op '{op}'")


def main() -> int:
    for raw_line in sys.stdin:
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        req = _decode(json.loads(raw_line))
        op = req.get("op")
        if op == "quit":
            break
        try:
            res = handle(op, req.get("payload", {}))
            out = {"ok": True, "result": _encode(res)}
        except Exception as exc:  # noqa: BLE001
            out = {"ok": False, "error_type": type(exc).__name__, "error": str(exc)}
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
