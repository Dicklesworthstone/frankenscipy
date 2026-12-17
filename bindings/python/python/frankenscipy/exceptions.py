"""Exception and warning hierarchy for the optional FrankenSciPy Python adapter."""

from __future__ import annotations


class FrankenSciPyError(Exception):
    """Base exception for FrankenSciPy Python adapter errors."""


class UnsupportedFeatureError(FrankenSciPyError, NotImplementedError):
    """Raised when an operation, method, dtype, or option is outside the qualified subset.

    FrankenSciPy fails closed with this error and never silently delegates to SciPy.
    """


class LinAlgError(FrankenSciPyError):
    """Raised when a linear algebra factorization or solve fails (e.g. singular, non-PD, or
    hardened-mode conditioning rejection)."""


class FrankenSciPyWarning(RuntimeWarning):
    """Base warning class for FrankenSciPy Python adapter diagnostics."""


class LinAlgWarning(FrankenSciPyWarning):
    """Emitted when a linear algebra operation detects an ill-conditioned matrix."""


class OptimizeWarning(FrankenSciPyWarning):
    """Emitted for optimization diagnostics such as unknown solver options in strict mode."""


class DegenerateDataWarning(FrankenSciPyWarning):
    """Emitted when statistical inputs are degenerate (matches scipy.stats.DegenerateDataWarning)."""


class ConstantInputWarning(DegenerateDataWarning):
    """Emitted when a correlation input is constant."""


class NearConstantInputWarning(DegenerateDataWarning):
    """Emitted when a correlation input is nearly constant."""


__all__ = [
    "FrankenSciPyError",
    "UnsupportedFeatureError",
    "LinAlgError",
    "FrankenSciPyWarning",
    "LinAlgWarning",
    "OptimizeWarning",
    "DegenerateDataWarning",
    "ConstantInputWarning",
    "NearConstantInputWarning",
]
