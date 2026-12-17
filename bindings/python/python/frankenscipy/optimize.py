"""Qualified optimization and root-finding operations backed directly by `fsci-opt`."""

from __future__ import annotations

from typing import Any, Callable

from . import _native
from .exceptions import OptimizeWarning, UnsupportedFeatureError

_optimize = _native.optimize


class OptimizeResult(dict):
    """SciPy-compatible dict subclass supporting attribute access for optimization metadata."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__

    def __repr__(self) -> str:
        if not self:
            return f"{self.__class__.__name__}()"
        items = ", ".join(f"{k}={v!r}" for k, v in self.items())
        return f"{self.__class__.__name__}({items})"


class RootResults(OptimizeResult):
    """SciPy-compatible scalar root-finding result object with convergence metadata."""


def _reject_extra_kwargs(op_name: str, kwargs: dict[str, Any]) -> None:
    if kwargs:
        keys = ", ".join(sorted(kwargs))
        raise UnsupportedFeatureError(
            f"optimize.{op_name}: unsupported keyword argument(s): {keys} "
            "(no silent SciPy delegation)"
        )


def _normalize_args(args: Any) -> tuple[Any, ...]:
    if args is None:
        return ()
    if isinstance(args, tuple):
        return args
    return (args,)


def minimize(
    fun: Callable[..., float],
    x0: Any,
    args: tuple[Any, ...] = (),
    method: str | None = None,
    jac: Any = None,
    hess: Any = None,
    hessp: Any = None,
    bounds: Any = None,
    constraints: Any = (),
    tol: float | None = None,
    callback: Callable[..., Any] | None = None,
    options: dict[str, Any] | None = None,
    *,
    mode: str = "strict",
    **kwargs: Any,
) -> OptimizeResult:
    """Minimize a scalar function of one or more variables using `fsci-opt`."""
    _reject_extra_kwargs("minimize", kwargs)
    if constraints:
        raise UnsupportedFeatureError(
            "optimize.minimize: general constraints are outside the qualified Python subset; "
            "use box bounds or linprog for linear constraints"
        )
    if options is not None and not isinstance(options, dict):
        raise TypeError("options must be a dict or None")
    raw = _optimize.minimize(
        fun,
        x0,
        args=_normalize_args(args),
        method=method,
        jac=jac,
        hess=hess,
        hessp=hessp,
        bounds=bounds,
        tol=tol,
        callback=callback,
        options=options,
        mode=mode,
    )
    return OptimizeResult(raw)


def select_method(
    x0: Any,
    *,
    has_bounds: bool = False,
    has_constraints: bool = False,
    gradient_available: bool = True,
    hessian_product_available: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """Query `fsci-opt`'s CASP solver selection decision directly."""
    _reject_extra_kwargs("select_method", kwargs)
    return dict(
        _optimize.select_method(
            x0,
            has_bounds=has_bounds,
            has_constraints=has_constraints,
            gradient_available=gradient_available,
            hessian_product_available=hessian_product_available,
        )
    )


def root_scalar(
    f: Callable[..., float],
    args: tuple[Any, ...] = (),
    method: str | None = None,
    bracket: tuple[float, float] | list[float] | None = None,
    fprime: Any = None,
    fprime2: Any = None,
    x0: float | None = None,
    x1: float | None = None,
    xtol: float | None = None,
    rtol: float | None = None,
    maxiter: int | None = None,
    options: dict[str, Any] | None = None,
    *,
    mode: str = "strict",
    **kwargs: Any,
) -> RootResults:
    """Find a root of a scalar function using `fsci-opt`."""
    _reject_extra_kwargs("root_scalar", kwargs)
    if options:
        opt_copy = dict(options)
        if "xtol" in opt_copy and xtol is None:
            xtol = float(opt_copy.pop("xtol"))
        if "rtol" in opt_copy and rtol is None:
            rtol = float(opt_copy.pop("rtol"))
        if "maxiter" in opt_copy and maxiter is None:
            maxiter = int(opt_copy.pop("maxiter"))
        if opt_copy:
            keys = ", ".join(sorted(opt_copy))
            raise UnsupportedFeatureError(
                f"optimize.root_scalar: unsupported options key(s): {keys}"
            )
    bracket_arg: tuple[float, float] | None = None
    if bracket is not None:
        seq = list(bracket)
        if len(seq) != 2:
            raise ValueError(f"bracket must have length 2, got {len(seq)}")
        bracket_arg = (float(seq[0]), float(seq[1]))
    raw = _optimize.root_scalar(
        f,
        args=_normalize_args(args),
        method=method,
        bracket=bracket_arg,
        fprime=fprime,
        fprime2=fprime2,
        x0=None if x0 is None else float(x0),
        x1=None if x1 is None else float(x1),
        xtol=None if xtol is None else float(xtol),
        rtol=None if rtol is None else float(rtol),
        maxiter=maxiter,
        mode=mode,
    )
    return RootResults(raw)


def brentq(
    f: Callable[..., float],
    a: float,
    b: float,
    args: tuple[Any, ...] = (),
    xtol: float = 2e-12,
    rtol: float = 8.881784197001252e-16,
    maxiter: int = 100,
    full_output: bool = False,
    disp: bool = True,
    *,
    mode: str = "strict",
    **kwargs: Any,
) -> float | tuple[float, RootResults]:
    """Find a root of `f` in `[a, b]` using Brent's method (`fsci-opt`)."""
    _reject_extra_kwargs("brentq", kwargs)
    out = _optimize.brentq(
        f,
        float(a),
        float(b),
        args=_normalize_args(args),
        xtol=float(xtol),
        rtol=float(rtol),
        maxiter=int(maxiter),
        full_output=full_output,
        disp=disp,
        mode=mode,
    )
    if full_output:
        root, meta = out
        return float(root), RootResults(meta)
    return float(out)


def linprog(
    c: Any,
    A_ub: Any = None,
    b_ub: Any = None,
    A_eq: Any = None,
    b_eq: Any = None,
    bounds: Any = (0.0, None),
    method: str = "highs",
    callback: Any = None,
    options: dict[str, Any] | None = None,
    x0: Any = None,
    integrality: Any = None,
    *,
    mode: str = "strict",
    **kwargs: Any,
) -> OptimizeResult:
    """Solve a linear programming problem using `fsci-opt` (`highs`, `highs-ds`, `highs-ipm`)."""
    _reject_extra_kwargs("linprog", kwargs)
    if callback is not None:
        raise UnsupportedFeatureError("optimize.linprog: callback is not supported")
    if x0 is not None:
        raise UnsupportedFeatureError("optimize.linprog: warm-start x0 is not supported")
    if integrality is not None:
        raise UnsupportedFeatureError(
            "optimize.linprog: MILP integrality constraints are not supported in the qualified subset"
        )
    if options is not None and not isinstance(options, dict):
        raise TypeError("options must be a dict or None")
    raw = _optimize.linprog(
        c,
        a_ub=A_ub,
        b_ub=b_ub,
        a_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method=method,
        options=options,
        mode=mode,
    )
    for key in ("ineqlin", "eqlin", "lower", "upper"):
        raw[key] = OptimizeResult(raw[key])
    return OptimizeResult(raw)


__all__ = [
    "OptimizeResult",
    "OptimizeWarning",
    "RootResults",
    "minimize",
    "select_method",
    "root_scalar",
    "brentq",
    "linprog",
]
