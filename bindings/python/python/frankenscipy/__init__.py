"""FrankenSciPy optional Python adapter for qualified SciPy workloads.

This package exposes a measured, qualified subset of `linalg`, `optimize`, and
`stats` operations backed directly by FrankenSciPy's safe Rust crates
(`fsci-linalg`, `fsci-opt`, `fsci-stats`, `fsci-runtime`).

SciPy is never imported or called at runtime; any operation, method, dtype, or
option outside the qualified subset fails closed with `UnsupportedFeatureError`.
"""

from __future__ import annotations

from . import exceptions
from . import _native
from . import linalg, optimize, stats
from .exceptions import (
    ConstantInputWarning,
    DegenerateDataWarning,
    FrankenSciPyError,
    FrankenSciPyWarning,
    LinAlgError,
    LinAlgWarning,
    NearConstantInputWarning,
    OptimizeWarning,
    UnsupportedFeatureError,
)
from .manifest import array_policy, coverage_manifest, qualified_operations

__version__: str = _native.__version__

__all__ = [
    "__version__",
    "exceptions",
    "linalg",
    "optimize",
    "stats",
    "FrankenSciPyError",
    "UnsupportedFeatureError",
    "LinAlgError",
    "FrankenSciPyWarning",
    "LinAlgWarning",
    "OptimizeWarning",
    "DegenerateDataWarning",
    "ConstantInputWarning",
    "NearConstantInputWarning",
    "coverage_manifest",
    "qualified_operations",
    "array_policy",
]
