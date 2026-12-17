"""Machine-readable coverage manifest and array semantics policy."""

from __future__ import annotations

from typing import Any

from . import _native


def coverage_manifest() -> dict[str, Any]:
    """Return the complete qualified Python adapter manifest.

    Reports the qualified Python operation denominator separately from the
    19-crate pure-Rust workspace symbol census.
    """
    return _native.coverage_manifest()


def qualified_operations() -> list[dict[str, str]]:
    """Return the list of qualified Python operations backed directly by FrankenSciPy Rust crates."""
    return list(_native.coverage_manifest()["qualified_operations"])


def array_policy() -> dict[str, Any]:
    """Return the explicit array conversion, stride, mutation, dtype, exception, and warning contract."""
    return _native.array_policy()


__all__ = [
    "coverage_manifest",
    "qualified_operations",
    "array_policy",
]
