"""The algorithms chapter: LSODA's history, minimizer paths and QUADPACK's subintervals.

Each recorder runs SciPy on exactly the inputs the page sends fsci-web (engine/src/ports.rs), with
the model functions written out in the same operations and order on both sides.
"""

import math

import numpy as np
from scipy import integrate, optimize

from record import b64, write

# ---------------------------------------------------------------------------------------------
# LSODA: Robertson's chemical kinetics through odeint, at odeint's defaults.

LSODA_T = np.concatenate([[0.0], np.logspace(-5.0, 11.0, 200)])


def robertson(y, t):
    return [
        -0.04 * y[0] + 1.0e4 * y[1] * y[2],
        0.04 * y[0] - 1.0e4 * y[1] * y[2] - 3.0e7 * y[1] * y[1],
        3.0e7 * y[1] * y[1],
    ]


def lsoda() -> None:
    calls = [0]

    def f(y, t):
        calls[0] += 1
        return robertson(y, t)

    y, info = integrate.odeint(f, [1.0, 0.0, 0.0], LSODA_T, full_output=True)
    write(
        "ports-lsoda",
        {
            "call": "scipy.integrate.odeint(robertson, [1, 0, 0], t, full_output=True)",
            "t": LSODA_T.tolist(),
            "y": b64(np.asarray(y).ravel()),
            "hu": b64(info["hu"]),
            "tcur": b64(info["tcur"]),
            "tsw": b64(info["tsw"]),
            "nst": [int(v) for v in info["nst"]],
            "nfe": [int(v) for v in info["nfe"]],
            "nje": [int(v) for v in info["nje"]],
            "nqu": [int(v) for v in info["nqu"]],
            "mused": [int(v) for v in info["mused"]],
            "message": info["message"],
            "rhs_calls": calls[0],
        },
    )


# ---------------------------------------------------------------------------------------------
# Minimizers on Rosenbrock's function from (-1.2, 1), the textbook start.

METHODS = ["nelder-mead", "powell", "cg", "bfgs", "l-bfgs-b", "tnc", "slsqp", "cobyla"]
X0 = [-1.2, 1.0]


def rosenbrock(x):
    # The same operations as engine/src/ports.rs `rosenbrock`; scipy.optimize.rosen rounds 100·t²
    # differently from fsci_opt::rosen, so neither library's helper is used.
    t1 = x[1] - x[0] * x[0]
    t2 = 1.0 - x[0]
    return 100.0 * (t1 * t1) + t2 * t2


def minimize() -> None:
    runs = {}
    for method in METHODS:
        path = [list(X0)]

        def callback(xk):
            path.append([float(v) for v in np.asarray(xk)])

        r = optimize.minimize(rosenbrock, np.array(X0), method=method, callback=callback)
        runs[method] = {
            "x": [float(v) for v in r.x],
            "fun": float(r.fun),
            "success": bool(r.success),
            "status": int(r.status),
            "message": str(r.message),
            "nit": int(r.get("nit", -1)),
            "nfev": int(r.nfev),
            "njev": int(r.get("njev", -1)),
            "path": path,
        }
    write("ports-minimize", {"x0": X0, "runs": runs})


# ---------------------------------------------------------------------------------------------
# QUADPACK on [0, 1], with integrands that use only arithmetic and sqrt (both correctly rounded).


def inv_sqrt(x):
    return 1.0 / math.sqrt(x)


def peak(x):
    d = x - 0.3
    return 1.0 / (d * d + 1.0e-4)


def kink(x):
    return math.sqrt(abs(x - 1.0 / 3.0))


def quad() -> None:
    cases = {}
    for name, f in [("inv_sqrt", inv_sqrt), ("peak", peak), ("kink", kink)]:
        out = integrate.quad(f, 0.0, 1.0, full_output=1)
        value, abserr, info = out[0], out[1], out[2]
        last = int(info["last"])
        cases[name] = {
            "value": float(value),
            "abserr": float(abserr),
            "neval": int(info["neval"]),
            "last": last,
            "ier": 0 if len(out) == 3 else -1,
            "message": "" if len(out) == 3 else str(out[3]),
            "alist": [float(v) for v in info["alist"][:last]],
            "blist": [float(v) for v in info["blist"][:last]],
            "rlist": [float(v) for v in info["rlist"][:last]],
            "elist": [float(v) for v in info["elist"][:last]],
            "iord": [int(v) for v in info["iord"][:last]],
        }
    write("ports-quad", {"call": "scipy.integrate.quad(f, 0, 1, full_output=1)", "cases": cases})


# ---------------------------------------------------------------------------------------------
# The same requests through fsci-web compiled natively for the machine that records, so the page
# can show that FrankenSciPy gives the same bits in a browser as on that machine.


def native() -> None:
    import json
    import os
    import pathlib
    import subprocess

    engine = pathlib.Path(__file__).resolve().parent.parent / "engine"
    candidates = [os.environ.get("FSCI_NATIVE"), engine / "dist-ports" / "fsci-web-native", engine / "dist" / "fsci-web-native"]
    binary = None
    for c in candidates:
        if not c or not pathlib.Path(c).is_file():
            continue
        info = json.loads(subprocess.run([str(c)], input=b'{"op":"engine.info"}', capture_output=True, check=True).stdout)
        if "ports" in info.get("chapters", []):
            binary = pathlib.Path(c)
            break
    if binary is None:
        raise SystemExit("no native fsci-web with the ports chapter: run NATIVE=1 FEATURES=hero,ports bash engine/build.sh")

    def run(request):
        reply = json.loads(subprocess.run([str(binary)], input=json.dumps(request).encode(), capture_output=True, check=True).stdout)
        if not reply.get("ok"):
            raise SystemExit(f"native engine refused {request['op']}: {reply.get('error')}")
        reply.pop("ok", None)
        reply.pop("evals", None)
        return reply

    write(
        "ports-native",
        {
            "engine": run({"op": "engine.info"}),
            "lsoda": run({"op": "ports.lsoda", "t": LSODA_T.tolist()}),
            "minimize": {m: run({"op": "ports.minimize", "method": m, "x0": X0}) for m in METHODS},
            "quad": {k: run({"op": "ports.quad", "integrand": k}) for k in ["inv_sqrt", "peak", "kink"]},
        },
    )


RECORDERS = {"ports-lsoda": lsoda, "ports-minimize": minimize, "ports-quad": quad, "ports-native": native}
