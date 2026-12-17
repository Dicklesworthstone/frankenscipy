"""Qualified statistical distributions, Covariance, multivariate normal, and hypothesis tests
backed directly by `fsci-stats`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from . import _native
from .exceptions import (
    ConstantInputWarning,
    DegenerateDataWarning,
    NearConstantInputWarning,
    UnsupportedFeatureError,
)

_stats = _native.stats
Covariance = _stats.Covariance


def _reject_extra_kwargs(op_name: str, kwargs: dict[str, Any]) -> None:
    if kwargs:
        keys = ", ".join(sorted(kwargs))
        raise UnsupportedFeatureError(
            f"stats.{op_name}: unsupported keyword argument(s): {keys} "
            "(no silent SciPy delegation)"
        )


def _reject_unsupported_axis_nan(
    op_name: str, axis: int | None, nan_policy: str
) -> None:
    if axis not in (0, None):
        raise UnsupportedFeatureError(
            f"stats.{op_name}: axis={axis!r} is not supported; qualified subset operates on 1-D samples (axis=0)"
        )
    if nan_policy != "propagate":
        raise UnsupportedFeatureError(
            f"stats.{op_name}: nan_policy={nan_policy!r} is not supported in the qualified subset "
            "(use nan_policy='propagate' or mode='hardened' for strict non-finite rejection)"
        )


class _FrozenContinuous:
    def __init__(self, family: str, shapes: tuple[float, ...], loc: float, scale: float):
        self._family = family
        self._shapes = [float(s) for s in shapes]
        self._loc = float(loc)
        self._scale = float(scale)

    def pdf(self, x: Any) -> Any:
        return _stats.continuous_eval(
            self._family, "pdf", x, self._shapes, loc=self._loc, scale=self._scale
        )

    def logpdf(self, x: Any) -> Any:
        return _stats.continuous_eval(
            self._family, "logpdf", x, self._shapes, loc=self._loc, scale=self._scale
        )

    def cdf(self, x: Any) -> Any:
        return _stats.continuous_eval(
            self._family, "cdf", x, self._shapes, loc=self._loc, scale=self._scale
        )

    def logcdf(self, x: Any) -> Any:
        return _stats.continuous_eval(
            self._family, "logcdf", x, self._shapes, loc=self._loc, scale=self._scale
        )

    def sf(self, x: Any) -> Any:
        return _stats.continuous_eval(
            self._family, "sf", x, self._shapes, loc=self._loc, scale=self._scale
        )

    def logsf(self, x: Any) -> Any:
        return _stats.continuous_eval(
            self._family, "logsf", x, self._shapes, loc=self._loc, scale=self._scale
        )

    def ppf(self, q: Any) -> Any:
        return _stats.continuous_eval(
            self._family, "ppf", q, self._shapes, loc=self._loc, scale=self._scale
        )

    def isf(self, q: Any) -> Any:
        return _stats.continuous_eval(
            self._family, "isf", q, self._shapes, loc=self._loc, scale=self._scale
        )

    def mean(self) -> float:
        return float(
            _stats.continuous_moment(
                self._family, "mean", self._shapes, loc=self._loc, scale=self._scale
            )
        )

    def var(self) -> float:
        return float(
            _stats.continuous_moment(
                self._family, "var", self._shapes, loc=self._loc, scale=self._scale
            )
        )

    def std(self) -> float:
        return float(
            _stats.continuous_moment(
                self._family, "std", self._shapes, loc=self._loc, scale=self._scale
            )
        )

    def entropy(self) -> float:
        return float(
            _stats.continuous_moment(
                self._family, "entropy", self._shapes, loc=self._loc, scale=self._scale
            )
        )

    def rvs(self, *args: Any, **kwargs: Any) -> Any:
        raise UnsupportedFeatureError(
            f"stats.{self._family}.rvs is outside the deterministic qualified Python subset"
        )

    def fit(self, *args: Any, **kwargs: Any) -> Any:
        raise UnsupportedFeatureError(
            f"stats.{self._family}.fit is outside the qualified Python subset"
        )


class _ContinuousFamily:
    def __init__(self, family: str, shape_names: tuple[str, ...]):
        self._family = family
        self._shape_names = shape_names

    def _parse_params(
        self, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[list[float], float, float]:
        kw = dict(kwargs)
        loc = float(kw.pop("loc", 0.0))
        scale = float(kw.pop("scale", 1.0))
        n_shapes = len(self._shape_names)
        if len(args) > n_shapes + 2:
            raise TypeError(
                f"{self._family}: too many positional arguments (expected at most {n_shapes + 2})"
            )
        shapes: list[float] = []
        for idx, name in enumerate(self._shape_names):
            if idx < len(args):
                if name in kw:
                    raise TypeError(
                        f"{self._family}: got multiple values for argument '{name}'"
                    )
                shapes.append(float(args[idx]))
            elif name in kw:
                shapes.append(float(kw.pop(name)))
            else:
                raise TypeError(
                    f"{self._family}: missing required shape parameter '{name}'"
                )
        if len(args) >= n_shapes + 1:
            loc = float(args[n_shapes])
        if len(args) >= n_shapes + 2:
            scale = float(args[n_shapes + 1])
        if kw:
            keys = ", ".join(sorted(kw))
            raise UnsupportedFeatureError(
                f"stats.{self._family}: unsupported keyword argument(s): {keys}"
            )
        return shapes, loc, scale

    def __call__(self, *args: Any, **kwargs: Any) -> _FrozenContinuous:
        shapes, loc, scale = self._parse_params(args, kwargs)
        # Eagerly validate shape/loc/scale through native backend.
        _stats.continuous_moment(self._family, "mean", shapes, loc=loc, scale=scale)
        return _FrozenContinuous(self._family, tuple(shapes), loc, scale)

    def _eval(self, op: str, x: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        shapes, loc, scale = self._parse_params(args, kwargs)
        return _stats.continuous_eval(self._family, op, x, shapes, loc=loc, scale=scale)

    def _moment(self, op: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> float:
        shapes, loc, scale = self._parse_params(args, kwargs)
        return float(_stats.continuous_moment(self._family, op, shapes, loc=loc, scale=scale))

    def pdf(self, x: Any, *args: Any, **kwargs: Any) -> Any:
        return self._eval("pdf", x, args, kwargs)

    def logpdf(self, x: Any, *args: Any, **kwargs: Any) -> Any:
        return self._eval("logpdf", x, args, kwargs)

    def cdf(self, x: Any, *args: Any, **kwargs: Any) -> Any:
        return self._eval("cdf", x, args, kwargs)

    def logcdf(self, x: Any, *args: Any, **kwargs: Any) -> Any:
        return self._eval("logcdf", x, args, kwargs)

    def sf(self, x: Any, *args: Any, **kwargs: Any) -> Any:
        return self._eval("sf", x, args, kwargs)

    def logsf(self, x: Any, *args: Any, **kwargs: Any) -> Any:
        return self._eval("logsf", x, args, kwargs)

    def ppf(self, q: Any, *args: Any, **kwargs: Any) -> Any:
        return self._eval("ppf", q, args, kwargs)

    def isf(self, q: Any, *args: Any, **kwargs: Any) -> Any:
        return self._eval("isf", q, args, kwargs)

    def mean(self, *args: Any, **kwargs: Any) -> float:
        return self._moment("mean", args, kwargs)

    def var(self, *args: Any, **kwargs: Any) -> float:
        return self._moment("var", args, kwargs)

    def std(self, *args: Any, **kwargs: Any) -> float:
        return self._moment("std", args, kwargs)

    def entropy(self, *args: Any, **kwargs: Any) -> float:
        return self._moment("entropy", args, kwargs)

    def rvs(self, *args: Any, **kwargs: Any) -> Any:
        raise UnsupportedFeatureError(
            f"stats.{self._family}.rvs is outside the deterministic qualified Python subset"
        )

    def fit(self, *args: Any, **kwargs: Any) -> Any:
        raise UnsupportedFeatureError(
            f"stats.{self._family}.fit is outside the qualified Python subset"
        )


class _FrozenDiscrete:
    def __init__(self, family: str, shapes: tuple[float, ...], loc: float):
        self._family = family
        self._shapes = [float(s) for s in shapes]
        self._loc = float(loc)

    def pmf(self, k: Any) -> Any:
        return _stats.discrete_eval(self._family, "pmf", k, self._shapes, loc=self._loc)

    def logpmf(self, k: Any) -> Any:
        return _stats.discrete_eval(self._family, "logpmf", k, self._shapes, loc=self._loc)

    def cdf(self, k: Any) -> Any:
        return _stats.discrete_eval(self._family, "cdf", k, self._shapes, loc=self._loc)

    def logcdf(self, k: Any) -> Any:
        return _stats.discrete_eval(self._family, "logcdf", k, self._shapes, loc=self._loc)

    def sf(self, k: Any) -> Any:
        return _stats.discrete_eval(self._family, "sf", k, self._shapes, loc=self._loc)

    def logsf(self, k: Any) -> Any:
        return _stats.discrete_eval(self._family, "logsf", k, self._shapes, loc=self._loc)

    def ppf(self, q: Any) -> Any:
        return _stats.discrete_eval(self._family, "ppf", q, self._shapes, loc=self._loc)

    def isf(self, q: Any) -> Any:
        return _stats.discrete_eval(self._family, "isf", q, self._shapes, loc=self._loc)

    def mean(self) -> float:
        return float(_stats.discrete_moment(self._family, "mean", self._shapes, loc=self._loc))

    def var(self) -> float:
        return float(_stats.discrete_moment(self._family, "var", self._shapes, loc=self._loc))

    def std(self) -> float:
        return float(_stats.discrete_moment(self._family, "std", self._shapes, loc=self._loc))

    def rvs(self, *args: Any, **kwargs: Any) -> Any:
        raise UnsupportedFeatureError(
            f"stats.{self._family}.rvs is outside the deterministic qualified Python subset"
        )


class _DiscreteFamily:
    def __init__(self, family: str, shape_names: tuple[str, ...]):
        self._family = family
        self._shape_names = shape_names

    def _parse_params(
        self, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[list[float], float]:
        kw = dict(kwargs)
        loc = float(kw.pop("loc", 0.0))
        n_shapes = len(self._shape_names)
        if len(args) > n_shapes + 1:
            raise TypeError(
                f"{self._family}: too many positional arguments (expected at most {n_shapes + 1})"
            )
        shapes: list[float] = []
        for idx, name in enumerate(self._shape_names):
            if idx < len(args):
                if name in kw:
                    raise TypeError(
                        f"{self._family}: got multiple values for argument '{name}'"
                    )
                shapes.append(float(args[idx]))
            elif name in kw:
                shapes.append(float(kw.pop(name)))
            else:
                raise TypeError(
                    f"{self._family}: missing required shape parameter '{name}'"
                )
        if len(args) >= n_shapes + 1:
            loc = float(args[n_shapes])
        if kw:
            keys = ", ".join(sorted(kw))
            raise UnsupportedFeatureError(
                f"stats.{self._family}: unsupported keyword argument(s): {keys}"
            )
        return shapes, loc

    def __call__(self, *args: Any, **kwargs: Any) -> _FrozenDiscrete:
        shapes, loc = self._parse_params(args, kwargs)
        _stats.discrete_moment(self._family, "mean", shapes, loc=loc)
        return _FrozenDiscrete(self._family, tuple(shapes), loc)

    def _eval(self, op: str, k: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        shapes, loc = self._parse_params(args, kwargs)
        return _stats.discrete_eval(self._family, op, k, shapes, loc=loc)

    def _moment(self, op: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> float:
        shapes, loc = self._parse_params(args, kwargs)
        return float(_stats.discrete_moment(self._family, op, shapes, loc=loc))

    def pmf(self, k: Any, *args: Any, **kwargs: Any) -> Any:
        return self._eval("pmf", k, args, kwargs)

    def logpmf(self, k: Any, *args: Any, **kwargs: Any) -> Any:
        return self._eval("logpmf", k, args, kwargs)

    def cdf(self, k: Any, *args: Any, **kwargs: Any) -> Any:
        return self._eval("cdf", k, args, kwargs)

    def logcdf(self, k: Any, *args: Any, **kwargs: Any) -> Any:
        return self._eval("logcdf", k, args, kwargs)

    def sf(self, k: Any, *args: Any, **kwargs: Any) -> Any:
        return self._eval("sf", k, args, kwargs)

    def logsf(self, k: Any, *args: Any, **kwargs: Any) -> Any:
        return self._eval("logsf", k, args, kwargs)

    def ppf(self, q: Any, *args: Any, **kwargs: Any) -> Any:
        return self._eval("ppf", q, args, kwargs)

    def isf(self, q: Any, *args: Any, **kwargs: Any) -> Any:
        return self._eval("isf", q, args, kwargs)

    def mean(self, *args: Any, **kwargs: Any) -> float:
        return self._moment("mean", args, kwargs)

    def var(self, *args: Any, **kwargs: Any) -> float:
        return self._moment("var", args, kwargs)

    def std(self, *args: Any, **kwargs: Any) -> float:
        return self._moment("std", args, kwargs)

    def rvs(self, *args: Any, **kwargs: Any) -> Any:
        raise UnsupportedFeatureError(
            f"stats.{self._family}.rvs is outside the deterministic qualified Python subset"
        )


norm = _ContinuousFamily("norm", ())
t = _ContinuousFamily("t", ("df",))
chi2 = _ContinuousFamily("chi2", ("df",))
f = _ContinuousFamily("f", ("dfn", "dfd"))
beta = _ContinuousFamily("beta", ("a", "b"))
gamma = _ContinuousFamily("gamma", ("a",))
expon = _ContinuousFamily("expon", ())

poisson = _DiscreteFamily("poisson", ("mu",))
binom = _DiscreteFamily("binom", ("n", "p"))


class _FrozenMultivariateNormal:
    def __init__(self, mean: Any = None, cov: Any = 1.0, allow_singular: bool = False):
        self._mean = mean
        self._cov = cov
        self._allow_singular = bool(allow_singular)
        # Validate eagerly via native backend.
        _stats.mvn_eval(
            "entropy",
            mean=self._mean,
            cov=self._cov,
            allow_singular=self._allow_singular,
        )

    def pdf(self, x: Any) -> Any:
        return _stats.mvn_eval(
            "pdf",
            x=x,
            mean=self._mean,
            cov=self._cov,
            allow_singular=self._allow_singular,
        )

    def logpdf(self, x: Any) -> Any:
        return _stats.mvn_eval(
            "logpdf",
            x=x,
            mean=self._mean,
            cov=self._cov,
            allow_singular=self._allow_singular,
        )

    def cdf(self, x: Any) -> Any:
        return _stats.mvn_eval(
            "cdf",
            x=x,
            mean=self._mean,
            cov=self._cov,
            allow_singular=self._allow_singular,
        )

    def entropy(self) -> float:
        return float(
            _stats.mvn_eval(
                "entropy",
                mean=self._mean,
                cov=self._cov,
                allow_singular=self._allow_singular,
            )
        )

    def rvs(self, *args: Any, **kwargs: Any) -> Any:
        raise UnsupportedFeatureError(
            "stats.multivariate_normal.rvs is outside the deterministic qualified Python subset"
        )


class _MultivariateNormalFamily:
    def __call__(
        self,
        mean: Any = None,
        cov: Any = 1.0,
        allow_singular: bool = False,
        **kwargs: Any,
    ) -> _FrozenMultivariateNormal:
        _reject_extra_kwargs("multivariate_normal", kwargs)
        return _FrozenMultivariateNormal(
            mean=mean, cov=cov, allow_singular=allow_singular
        )

    def pdf(
        self,
        x: Any,
        mean: Any = None,
        cov: Any = 1.0,
        allow_singular: bool = False,
        **kwargs: Any,
    ) -> Any:
        _reject_extra_kwargs("multivariate_normal.pdf", kwargs)
        return _stats.mvn_eval(
            "pdf", x=x, mean=mean, cov=cov, allow_singular=allow_singular
        )

    def logpdf(
        self,
        x: Any,
        mean: Any = None,
        cov: Any = 1.0,
        allow_singular: bool = False,
        **kwargs: Any,
    ) -> Any:
        _reject_extra_kwargs("multivariate_normal.logpdf", kwargs)
        return _stats.mvn_eval(
            "logpdf", x=x, mean=mean, cov=cov, allow_singular=allow_singular
        )

    def cdf(
        self,
        x: Any,
        mean: Any = None,
        cov: Any = 1.0,
        allow_singular: bool = False,
        **kwargs: Any,
    ) -> Any:
        _reject_extra_kwargs("multivariate_normal.cdf", kwargs)
        return _stats.mvn_eval(
            "cdf", x=x, mean=mean, cov=cov, allow_singular=allow_singular
        )

    def entropy(
        self,
        mean: Any = None,
        cov: Any = 1.0,
        allow_singular: bool = False,
        **kwargs: Any,
    ) -> float:
        _reject_extra_kwargs("multivariate_normal.entropy", kwargs)
        return float(
            _stats.mvn_eval(
                "entropy", mean=mean, cov=cov, allow_singular=allow_singular
            )
        )

    def rvs(self, *args: Any, **kwargs: Any) -> Any:
        raise UnsupportedFeatureError(
            "stats.multivariate_normal.rvs is outside the deterministic qualified Python subset"
        )


multivariate_normal = _MultivariateNormalFamily()


@dataclass(frozen=True)
class TtestResult:
    statistic: float
    pvalue: float
    df: float
    mode: str = "strict"


@dataclass(frozen=True)
class PearsonRResult:
    statistic: float
    pvalue: float
    mode: str = "strict"


@dataclass(frozen=True)
class SignificanceResult:
    statistic: float
    pvalue: float
    mode: str = "strict"


@dataclass(frozen=True)
class DescribeResult:
    nobs: int
    minmax: tuple[float, float]
    mean: float
    variance: float
    skewness: float
    kurtosis: float
    mode: str = "strict"


@dataclass(frozen=True)
class KstestResult:
    statistic: float
    pvalue: float
    mode: str = "strict"


def ttest_ind(
    a: Any,
    b: Any,
    *,
    axis: int | None = 0,
    equal_var: bool = True,
    nan_policy: str = "propagate",
    alternative: str = "two-sided",
    mode: str = "strict",
    **kwargs: Any,
) -> TtestResult:
    """Two-sample independent t-test (Student or Welch) backed by `fsci-stats`."""
    _reject_extra_kwargs("ttest_ind", kwargs)
    _reject_unsupported_axis_nan("ttest_ind", axis, nan_policy)
    raw = _stats.ttest_ind(
        a, b, equal_var=equal_var, alternative=alternative, mode=mode
    )
    return TtestResult(
        statistic=float(raw["statistic"]),
        pvalue=float(raw["pvalue"]),
        df=float(raw["df"]),
        mode=str(raw["mode"]),
    )


def ttest_1samp(
    a: Any,
    popmean: float,
    *,
    axis: int | None = 0,
    nan_policy: str = "propagate",
    alternative: str = "two-sided",
    mode: str = "strict",
    **kwargs: Any,
) -> TtestResult:
    """One-sample t-test backed by `fsci-stats`."""
    _reject_extra_kwargs("ttest_1samp", kwargs)
    _reject_unsupported_axis_nan("ttest_1samp", axis, nan_policy)
    raw = _stats.ttest_1samp(
        a, float(popmean), alternative=alternative, mode=mode
    )
    return TtestResult(
        statistic=float(raw["statistic"]),
        pvalue=float(raw["pvalue"]),
        df=float(raw["df"]),
        mode=str(raw["mode"]),
    )


def pearsonr(
    x: Any,
    y: Any,
    *,
    alternative: str = "two-sided",
    method: Any = None,
    axis: int | None = 0,
    mode: str = "strict",
    **kwargs: Any,
) -> PearsonRResult:
    """Pearson correlation coefficient and p-value backed by `fsci-stats`."""
    _reject_extra_kwargs("pearsonr", kwargs)
    if method is not None:
        raise UnsupportedFeatureError(
            "stats.pearsonr: custom permutation/resampling method objects are not supported"
        )
    if axis not in (0, None):
        raise UnsupportedFeatureError(
            f"stats.pearsonr: axis={axis!r} is not supported; pass 1-D arrays"
        )
    raw = _stats.pearsonr(x, y, alternative=alternative, mode=mode)
    return PearsonRResult(
        statistic=float(raw["statistic"]),
        pvalue=float(raw["pvalue"]),
        mode=str(raw["mode"]),
    )


def spearmanr(
    a: Any,
    b: Any = None,
    *,
    axis: int | None = 0,
    nan_policy: str = "propagate",
    alternative: str = "two-sided",
    mode: str = "strict",
    **kwargs: Any,
) -> SignificanceResult:
    """Spearman rank-order correlation coefficient backed by `fsci-stats`."""
    _reject_extra_kwargs("spearmanr", kwargs)
    _reject_unsupported_axis_nan("spearmanr", axis, nan_policy)
    if b is None:
        raise UnsupportedFeatureError(
            "stats.spearmanr: single 2-D matrix form (b=None) is not supported; pass paired 1-D arrays (a, b)"
        )
    raw = _stats.spearmanr(a, b, alternative=alternative, mode=mode)
    return SignificanceResult(
        statistic=float(raw["statistic"]),
        pvalue=float(raw["pvalue"]),
        mode=str(raw["mode"]),
    )


def describe(
    a: Any,
    *,
    axis: int | None = 0,
    ddof: int = 1,
    bias: bool = True,
    nan_policy: str = "propagate",
    mode: str = "strict",
    **kwargs: Any,
) -> DescribeResult:
    """Compute descriptive summary statistics backed by `fsci-stats`."""
    _reject_extra_kwargs("describe", kwargs)
    _reject_unsupported_axis_nan("describe", axis, nan_policy)
    if ddof != 1:
        raise UnsupportedFeatureError(
            f"stats.describe: ddof={ddof} is not supported in the qualified subset (expected ddof=1)"
        )
    if not bias:
        raise UnsupportedFeatureError(
            "stats.describe: bias=False is not supported in the qualified subset (expected bias=True)"
        )
    raw = _stats.describe(a, mode=mode)
    return DescribeResult(
        nobs=int(raw["nobs"]),
        minmax=(float(raw["minmax"][0]), float(raw["minmax"][1])),
        mean=float(raw["mean"]),
        variance=float(raw["variance"]),
        skewness=float(raw["skewness"]),
        kurtosis=float(raw["kurtosis"]),
        mode=str(raw["mode"]),
    )


def ks_1samp(
    x: Any,
    cdf: Callable[[float], float] | str,
    args: tuple[Any, ...] = (),
    *,
    alternative: str = "two-sided",
    method: str = "auto",
    axis: int | None = 0,
    nan_policy: str = "propagate",
    mode: str = "strict",
    **kwargs: Any,
) -> KstestResult:
    """One-sample two-sided Kolmogorov-Smirnov test backed by `fsci-stats`."""
    _reject_extra_kwargs("ks_1samp", kwargs)
    _reject_unsupported_axis_nan("ks_1samp", axis, nan_policy)
    if alternative != "two-sided":
        raise UnsupportedFeatureError(
            f"stats.ks_1samp: alternative='{alternative}' is not supported; qualified subset supports 'two-sided'"
        )
    if method != "auto":
        raise UnsupportedFeatureError(
            f"stats.ks_1samp: method='{method}' is not supported; qualified subset supports 'auto'"
        )
    if isinstance(cdf, str):
        qualified_cdfs = {
            "norm": norm,
            "t": t,
            "chi2": chi2,
            "f": f,
            "beta": beta,
            "gamma": gamma,
            "expon": expon,
        }
        if cdf not in qualified_cdfs:
            raise UnsupportedFeatureError(
                f"stats.ks_1samp: named distribution '{cdf}' is not in the qualified subset"
            )
        dist = qualified_cdfs[cdf]
        cdf_fn: Callable[[float], float] = lambda v: float(dist.cdf(v, *args))
    elif callable(cdf):
        if args:
            cdf_fn = lambda v: float(cdf(v, *args))
        else:
            cdf_fn = lambda v: float(cdf(v))
    else:
        raise TypeError("cdf must be a callable or qualified distribution name")

    raw = _stats.ks_1samp(x, cdf_fn, mode=mode)
    return KstestResult(
        statistic=float(raw["statistic"]),
        pvalue=float(raw["pvalue"]),
        mode=str(raw["mode"]),
    )


__all__ = [
    "Covariance",
    "ConstantInputWarning",
    "DegenerateDataWarning",
    "NearConstantInputWarning",
    "DescribeResult",
    "KstestResult",
    "PearsonRResult",
    "SignificanceResult",
    "TtestResult",
    "norm",
    "t",
    "chi2",
    "f",
    "beta",
    "gamma",
    "expon",
    "poisson",
    "binom",
    "multivariate_normal",
    "ttest_ind",
    "ttest_1samp",
    "pearsonr",
    "spearmanr",
    "describe",
    "ks_1samp",
]
