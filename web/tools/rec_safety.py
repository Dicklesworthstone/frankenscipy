"""The "Safe to embed" chapter: the cross-platform battery, run natively and as WebAssembly.

`safety-native` runs the site's engine compiled for this machine (engine/build.sh with NATIVE=1)
on the same request the page sends the WebAssembly build, `safety.bits`, and stores its reply. The
page then compares the two bit for bit. It also stores the release WebAssembly engine's reply,
run under Node's WASI, so the chapter can state the comparison when the page is built; WebAssembly
arithmetic is specified bit for bit, so any browser computes the same values. SciPy plays no part
in it; the pinned SciPy only stamps the provenance, as for every dataset.
"""

import json
import os
import pathlib
import platform
import subprocess
import tempfile

from record import WEB, write

# Runs one request through a WASI command module with Node's built-in WASI and prints the reply.
NODE_WASI = r"""
import { readFileSync, writeFileSync, openSync, closeSync } from "node:fs";
import { WASI } from "node:wasi";
const dir = process.env.WASI_DIR;
writeFileSync(`${dir}/in.json`, process.env.WASI_REQUEST);
const stdin = openSync(`${dir}/in.json`, "r"), stdout = openSync(`${dir}/out.json`, "w");
const wasi = new WASI({ version: "preview1", stdin, stdout, args: ["fsci-web"], returnOnExit: true });
const instance = await WebAssembly.instantiate(await WebAssembly.compile(readFileSync(process.env.WASI_MODULE)), wasi.getImportObject());
wasi.start(instance);
closeSync(stdin); closeSync(stdout);
process.stdout.write(readFileSync(`${dir}/out.json`, "utf8"));
"""


def ask_wasm(module: pathlib.Path, request: dict) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        env = {**os.environ, "WASI_DIR": tmp, "WASI_MODULE": str(module), "WASI_REQUEST": json.dumps(request)}
        done = subprocess.run(["node", "--no-warnings", "--input-type=module", "-e", NODE_WASI], env=env, capture_output=True, text=True, check=True, timeout=120)
    reply = json.loads(done.stdout)
    if not reply.get("ok"):
        raise SystemExit(f"the WebAssembly engine refused {request['op']}: {reply.get('error')}")
    return reply


def native_engine() -> pathlib.Path:
    named = os.environ.get("NATIVE_ENGINE")
    candidates = [pathlib.Path(named)] if named else []
    candidates += [WEB / "engine/dist/fsci-web-native", WEB / "engine/dist-safety/fsci-web-native"]
    for path in candidates:
        if path.is_file():
            return path
    raise SystemExit("no native engine: run `NATIVE=1 bash engine/build.sh` first (or set NATIVE_ENGINE)")


def ask(engine: pathlib.Path, request: dict) -> dict:
    done = subprocess.run([str(engine)], input=json.dumps(request), capture_output=True, text=True, check=True, timeout=120)
    reply = json.loads(done.stdout)
    if not reply.get("ok"):
        raise SystemExit(f"the native engine refused {request['op']}: {reply.get('error')}")
    return reply


def safety_native() -> None:
    engine = native_engine()
    info = ask(engine, {"op": "engine.info"})
    bits = ask(engine, {"op": "safety.bits"})
    module = pathlib.Path(os.environ.get("WASM_ENGINE") or WEB / "engine/dist/fsci-web.wasm")
    wasm = ask_wasm(module, {"op": "safety.bits"})
    write(
        "safety-native",
        {
            "engine": {
                "commit": info["commit"],
                "target": f"{platform.machine()}-{platform.system().lower()}",
                "machine": platform.platform(),
                "processor": platform.processor() or platform.machine(),
            },
            "rows": bits["rows"],
            # The same battery from the WebAssembly engine, for the numbers the page states when built.
            "wasm": {"module": module.name, "rows": wasm["rows"]},
        },
    )


RECORDERS = {"safety-native": safety_native}
