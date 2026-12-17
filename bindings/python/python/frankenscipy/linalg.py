"""Qualified dense linear algebra operations backed directly by `fsci-linalg`."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import _native
from .exceptions import LinAlgError, LinAlgWarning, UnsupportedFeatureError

_linalg = _native.linalg


def _reject_extra_kwargs(op_name: str, kwargs: dict[str, Any]) -> None:
    if kwargs:
        keys = ", ".join(sorted(kwargs))
        raise UnsupportedFeatureError(
            f"linalg.{op_name}: unsupported keyword argument(s): {keys} "
            "(no silent SciPy delegation)"
        )


def _reject_overwrite(op_name: str, **flags: bool) -> None:
    for name, value in flags.items():
        if value:
            raise UnsupportedFeatureError(
                f"linalg.{op_name}: {name}=True is not supported; frankenscipy enforces "
                "non-mutating copy-on-boundary semantics"
            )


def solve(
    a: Any,
    b: Any,
    *,
    lower: bool = False,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    assume_a: str | None = None,
    transposed: bool = False,
    mode: str = "strict",
    **kwargs: Any,
) -> np.ndarray:
    """Solve linear system `a @ x = b` (or `a.T @ x = b` when `transposed=True`)."""
    _reject_extra_kwargs("solve", kwargs)
    _reject_overwrite("solve", overwrite_a=overwrite_a, overwrite_b=overwrite_b)
    return _linalg.solve(
        a,
        b,
        assume_a=assume_a,
        lower=lower,
        transposed=transposed,
        check_finite=check_finite,
        mode=mode,
    )


def solve_with_certificate(
    a: Any,
    b: Any,
    *,
    lower: bool = False,
    check_finite: bool = True,
    assume_a: str | None = None,
    transposed: bool = False,
    mode: str = "strict",
    **kwargs: Any,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Solve `a @ x = b` and return `(x, certificate)` exposing core CASP decision metadata."""
    _reject_extra_kwargs("solve_with_certificate", kwargs)
    return _linalg.solve_with_certificate(
        a,
        b,
        assume_a=assume_a,
        lower=lower,
        transposed=transposed,
        check_finite=check_finite,
        mode=mode,
    )


def solve_triangular(
    a: Any,
    b: Any,
    *,
    trans: int | str = 0,
    lower: bool = False,
    unit_diagonal: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    mode: str = "strict",
    **kwargs: Any,
) -> np.ndarray:
    """Solve triangular system `op(a) @ x = b`."""
    _reject_extra_kwargs("solve_triangular", kwargs)
    _reject_overwrite("solve_triangular", overwrite_b=overwrite_b)
    return _linalg.solve_triangular(
        a,
        b,
        trans=trans,
        lower=lower,
        unit_diagonal=unit_diagonal,
        check_finite=check_finite,
        mode=mode,
    )


def inv(
    a: Any,
    *,
    overwrite_a: bool = False,
    check_finite: bool = True,
    assume_a: str | None = None,
    lower: bool = False,
    mode: str = "strict",
    **kwargs: Any,
) -> np.ndarray:
    """Compute the inverse of a square real matrix."""
    _reject_extra_kwargs("inv", kwargs)
    _reject_overwrite("inv", overwrite_a=overwrite_a)
    return _linalg.inv(
        a,
        check_finite=check_finite,
        assume_a=assume_a,
        lower=lower,
        mode=mode,
    )


def det(
    a: Any,
    *,
    overwrite_a: bool = False,
    check_finite: bool = True,
    mode: str = "strict",
    **kwargs: Any,
) -> float:
    """Compute the determinant of a square real matrix."""
    _reject_extra_kwargs("det", kwargs)
    _reject_overwrite("det", overwrite_a=overwrite_a)
    return float(_linalg.det(a, check_finite=check_finite, mode=mode))


def lstsq(
    a: Any,
    b: Any,
    *,
    cond: float | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    lapack_driver: str = "gelsd",
    mode: str = "strict",
    **kwargs: Any,
) -> tuple[np.ndarray, np.ndarray | float, int, np.ndarray]:
    """Compute minimum-norm least-squares solution to `a @ x = b`."""
    _reject_extra_kwargs("lstsq", kwargs)
    _reject_overwrite("lstsq", overwrite_a=overwrite_a, overwrite_b=overwrite_b)
    return _linalg.lstsq(
        a,
        b,
        cond=cond,
        check_finite=check_finite,
        lapack_driver=lapack_driver,
        mode=mode,
    )


def pinv(
    a: Any,
    *,
    atol: float | None = None,
    rtol: float | None = None,
    return_rank: bool = False,
    check_finite: bool = True,
    mode: str = "strict",
    **kwargs: Any,
) -> np.ndarray | tuple[np.ndarray, int]:
    """Compute the Moore-Penrose pseudoinverse of a real matrix."""
    _reject_extra_kwargs("pinv", kwargs)
    return _linalg.pinv(
        a,
        atol=atol,
        rtol=rtol,
        return_rank=return_rank,
        check_finite=check_finite,
        mode=mode,
    )


def lu(
    a: Any,
    *,
    permute_l: bool = False,
    overwrite_a: bool = False,
    check_finite: bool = True,
    p_indices: bool = False,
    mode: str = "strict",
    **kwargs: Any,
) -> tuple[np.ndarray, ...]:
    """Compute pivoted LU decomposition of a square real matrix (`A = P @ L @ U`)."""
    _reject_extra_kwargs("lu", kwargs)
    _reject_overwrite("lu", overwrite_a=overwrite_a)
    return _linalg.lu(
        a,
        permute_l=permute_l,
        p_indices=p_indices,
        check_finite=check_finite,
        mode=mode,
    )


def qr(
    a: Any,
    *,
    overwrite_a: bool = False,
    lwork: int | None = None,
    mode: str = "full",
    pivoting: bool = False,
    check_finite: bool = True,
    runtime_mode: str = "strict",
    **kwargs: Any,
) -> tuple[np.ndarray, ...]:
    """Compute QR decomposition of a real matrix (`mode` in {'full', 'economic', 'r'})."""
    _reject_extra_kwargs("qr", kwargs)
    _reject_overwrite("qr", overwrite_a=overwrite_a)
    if lwork is not None:
        raise UnsupportedFeatureError(
            "linalg.qr: explicit lwork workspace sizing is not supported in the qualified subset"
        )
    return _linalg.qr(
        a,
        qr_mode=mode,
        pivoting=pivoting,
        check_finite=check_finite,
        runtime_mode=runtime_mode,
    )


def svd(
    a: Any,
    *,
    full_matrices: bool = True,
    compute_uv: bool = True,
    overwrite_a: bool = False,
    check_finite: bool = True,
    lapack_driver: str = "gesdd",
    mode: str = "strict",
    **kwargs: Any,
) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Singular Value Decomposition of a real matrix."""
    _reject_extra_kwargs("svd", kwargs)
    _reject_overwrite("svd", overwrite_a=overwrite_a)
    return _linalg.svd(
        a,
        full_matrices=full_matrices,
        compute_uv=compute_uv,
        check_finite=check_finite,
        lapack_driver=lapack_driver,
        mode=mode,
    )


def cholesky(
    a: Any,
    *,
    lower: bool = False,
    overwrite_a: bool = False,
    check_finite: bool = True,
    mode: str = "strict",
    **kwargs: Any,
) -> np.ndarray:
    """Compute Cholesky decomposition of a real symmetric positive-definite matrix."""
    _reject_extra_kwargs("cholesky", kwargs)
    _reject_overwrite("cholesky", overwrite_a=overwrite_a)
    return _linalg.cholesky(a, lower=lower, check_finite=check_finite, mode=mode)


def eigh(
    a: Any,
    b: Any | None = None,
    *,
    lower: bool = True,
    eigvals_only: bool = False,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    subset_by_index: tuple[int, int] | None = None,
    subset_by_value: tuple[float, float] | None = None,
    driver: str | None = None,
    type: int = 1,
    mode: str = "strict",
    **kwargs: Any,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Solve standard symmetric real eigenvalue problem."""
    _reject_extra_kwargs("eigh", kwargs)
    _reject_overwrite("eigh", overwrite_a=overwrite_a, overwrite_b=overwrite_b)
    if b is not None:
        raise UnsupportedFeatureError(
            "linalg.eigh: generalized eigenvalue problem (b != None) is not supported in the qualified subset"
        )
    if type != 1:
        raise UnsupportedFeatureError(
            f"linalg.eigh: type={type} is only applicable to generalized problems and not supported"
        )
    if driver is not None:
        raise UnsupportedFeatureError(
            f"linalg.eigh: explicit LAPACK driver='{driver}' selection is not supported"
        )
    idx_arg = (
        (int(subset_by_index[0]), int(subset_by_index[1]))
        if subset_by_index is not None
        else None
    )
    val_arg = (
        (float(subset_by_value[0]), float(subset_by_value[1]))
        if subset_by_value is not None
        else None
    )
    return _linalg.eigh(
        a,
        lower=lower,
        eigvals_only=eigvals_only,
        subset_by_index=idx_arg,
        subset_by_value=val_arg,
        check_finite=check_finite,
        mode=mode,
    )


__all__ = [
    "LinAlgError",
    "LinAlgWarning",
    "solve",
    "solve_with_certificate",
    "solve_triangular",
    "inv",
    "det",
    "lstsq",
    "pinv",
    "lu",
    "qr",
    "svd",
    "cholesky",
    "eigh",
]
