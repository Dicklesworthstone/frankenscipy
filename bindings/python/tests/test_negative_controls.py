"""Negative controls proving anti-delegation enforcement and oracle defect sensitivity."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

import frankenscipy as fsci


def test_negative_control_inprocess_scipy_import_is_blocked():
    with pytest.raises(AssertionError, match="FORBIDDEN in-process SciPy import"):
        import scipy  # noqa: F401
    with pytest.raises(AssertionError, match="FORBIDDEN in-process SciPy import"):
        import scipy.linalg  # noqa: F401


def test_negative_control_oracle_comparator_catches_numerical_defect(oracle):
    a = np.array([[3.0, 1.0], [1.0, 2.0]], dtype=np.float64)
    b = np.array([9.0, 8.0], dtype=np.float64)
    ref = np.asarray(oracle.call("linalg.solve", a=a, b=b)["x"])
    perturbed = fsci.linalg.solve(a, b) + 1e-6
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(perturbed, ref, rtol=1e-12, atol=1e-12)


def test_negative_control_clean_subprocess_executes_without_loading_scipy():
    code = """
import json, sys
import numpy as np
import frankenscipy as fsci

x = fsci.linalg.solve([[3.0, 1.0], [1.0, 2.0]], [9.0, 8.0])
opt = fsci.optimize.minimize(lambda v: float(np.sum((v - 1.0) ** 2)), [0.0, 0.0], method="BFGS")
p = fsci.stats.norm.cdf(0.0)
scipy_mods = [m for m in sys.modules if m == "scipy" or m.startswith("scipy.")]
print(json.dumps({
    "x": x.tolist(),
    "opt_success": bool(opt.success),
    "cdf0": float(p),
    "scipy_mods": scipy_mods,
}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(proc.stdout)
    assert data["scipy_mods"] == []
    np.testing.assert_allclose(data["x"], [2.0, 3.0], rtol=1e-12, atol=1e-12)
    assert data["opt_success"] is True
    assert data["cdf0"] == pytest.approx(0.5)
