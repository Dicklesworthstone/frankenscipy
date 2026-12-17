"""Pytest harness enforcing strict in-process SciPy isolation and separate-process oracle RPC."""

from __future__ import annotations

import importlib.abc
import json
import math
import os
import pathlib
import subprocess
import sys
from typing import Any

import numpy as np
import pytest


class _SciPyImportBlocker(importlib.abc.MetaPathFinder):
    """Fail-closed import hook that forbids importing `scipy` inside the adapter test process."""

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname == "scipy" or fullname.startswith("scipy."):
            raise AssertionError(
                f"FORBIDDEN in-process SciPy import detected ({fullname!r}): "
                "frankenscipy must execute with zero SciPy delegation."
            )
        return None


# Install the blocker immediately at conftest load time, before any test module imports frankenscipy.
if not any(isinstance(f, _SciPyImportBlocker) for f in sys.meta_path):
    sys.meta_path.insert(0, _SciPyImportBlocker())

# Assert SciPy was not preloaded either.
assert not any(
    m == "scipy" or m.startswith("scipy.") for m in sys.modules
), "scipy was unexpectedly present in sys.modules at test startup"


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


class SeparateProcessSciPyOracle:
    """Persistent subprocess running pinned SciPy in an isolated Python environment."""

    def __init__(self, python_executable: str):
        worker_path = pathlib.Path(__file__).resolve().parent / "oracle_worker.py"
        self.python_executable = python_executable
        self._proc = subprocess.Popen(
            [python_executable, str(worker_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.info = self.call("info")

    def call(self, op: str, **payload: Any) -> Any:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        req = json.dumps({"op": op, "payload": _encode(payload)})
        self._proc.stdin.write(req + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            stderr_out = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"SciPy oracle worker exited unexpectedly: {stderr_out}")
        resp = _decode(json.loads(line))
        if not resp.get("ok"):
            raise RuntimeError(
                f"SciPy oracle error for {op}: {resp.get('error_type')}: {resp.get('error')}"
            )
        return resp["result"]

    def close(self) -> None:
        if self._proc.poll() is None and self._proc.stdin is not None:
            try:
                self._proc.stdin.write(json.dumps({"op": "quit"}) + "\n")
                self._proc.stdin.flush()
            except BrokenPipeError:
                pass
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.terminate()


@pytest.fixture(scope="session")
def oracle() -> SeparateProcessSciPyOracle:
    oracle_py = os.environ.get("FSCI_SCIPY_ORACLE_PYTHON")
    if not oracle_py:
        pytest.fail(
            "FSCI_SCIPY_ORACLE_PYTHON must point to the separate pinned SciPy interpreter "
            "for differential oracle verification."
        )
    client = SeparateProcessSciPyOracle(oracle_py)
    yield client
    client.close()


@pytest.fixture(autouse=True)
def _assert_no_scipy_loaded():
    assert not any(
        m == "scipy" or m.startswith("scipy.") for m in sys.modules
    ), "scipy leaked into sys.modules before test"
    yield
    assert not any(
        m == "scipy" or m.startswith("scipy.") for m in sys.modules
    ), "scipy leaked into sys.modules during test"
