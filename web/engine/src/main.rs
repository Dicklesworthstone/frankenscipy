//! fsci-web: FrankenSciPy's own crates, run by the website in the reader's browser.
//!
//! One request per run. The page writes `{"op": "<chapter>.<name>", ...}` to stdin and reads one
//! JSON reply from stdout: `{"ok": true, ...}` or `{"ok": false, "error": "..."}`. Every op calls
//! the published crates' public API; nothing here reimplements a numerical routine.
//!
//! Floats travel as JSON numbers, which serde_json writes in shortest round-trip form, so the page
//! receives the exact bits the crate produced. Non-finite values travel as the strings "NaN",
//! "inf" and "-inf" (see `num`).
#![forbid(unsafe_code)]

use std::io::{Read, Write};

use serde_json::{Value, json};

mod num;

#[cfg(feature = "casp")]
mod casp;
#[cfg(feature = "coverage")]
mod coverage;
#[cfg(feature = "hero")]
mod hero;
#[cfg(feature = "ports")]
mod ports;
#[cfg(feature = "proof")]
mod proof;
#[cfg(feature = "safety")]
mod safety;

fn main() {
    let mut input = String::new();
    let reply = match std::io::stdin().read_to_string(&mut input) {
        Ok(_) => match serde_json::from_str::<Value>(&input) {
            Ok(request) => dispatch(&request),
            Err(err) => json!({ "ok": false, "error": format!("the request is not JSON: {err}") }),
        },
        Err(err) => json!({ "ok": false, "error": format!("stdin: {err}") }),
    };
    let mut out = std::io::stdout().lock();
    // A failed write has nowhere to be reported; the page sees an empty reply instead.
    let _ = out.write_all(reply.to_string().as_bytes());
    let _ = out.flush();
}

fn dispatch(request: &Value) -> Value {
    let op = request.get("op").and_then(Value::as_str).unwrap_or("");
    let (area, name) = op.split_once('.').unwrap_or((op, ""));
    let result: Result<Value, String> = match area {
        "engine" => info(),
        #[cfg(feature = "hero")]
        "hero" => hero::handle(name, request),
        #[cfg(feature = "coverage")]
        "coverage" => coverage::handle(name, request),
        #[cfg(feature = "proof")]
        "proof" => proof::handle(name, request),
        #[cfg(feature = "casp")]
        "casp" => casp::handle(name, request),
        #[cfg(feature = "ports")]
        "ports" => ports::handle(name, request),
        #[cfg(feature = "safety")]
        "safety" => safety::handle(name, request),
        _ => Err(format!("unknown op {op:?} (this build has: {})", built().join(", "))),
    };
    match result {
        Ok(Value::Object(mut map)) => {
            map.insert("ok".into(), Value::Bool(true));
            Value::Object(map)
        }
        Ok(other) => json!({ "ok": true, "value": other }),
        Err(error) => json!({ "ok": false, "error": error }),
    }
}

/// The chapters this build was compiled with.
fn built() -> Vec<&'static str> {
    let mut on = vec!["engine"];
    if cfg!(feature = "hero") {
        on.push("hero");
    }
    if cfg!(feature = "coverage") {
        on.push("coverage");
    }
    if cfg!(feature = "proof") {
        on.push("proof");
    }
    if cfg!(feature = "casp") {
        on.push("casp");
    }
    if cfg!(feature = "ports") {
        on.push("ports");
    }
    if cfg!(feature = "safety") {
        on.push("safety");
    }
    on
}

/// What this engine is: the crates it carries, the commit it was built from, and its target.
fn info() -> Result<Value, String> {
    Ok(json!({
        "engine": env!("CARGO_PKG_NAME"),
        "commit": option_env!("FSCI_WEB_COMMIT").unwrap_or("unknown"),
        "built": option_env!("FSCI_WEB_BUILT").unwrap_or("unknown"),
        "target": if cfg!(target_os = "wasi") { "wasm32-wasip1" } else { std::env::consts::ARCH },
        "chapters": built(),
        "crates": [
            "fsci-runtime", "fsci-linalg", "fsci-special", "fsci-stats", "fsci-integrate",
            "fsci-opt", "fsci-fft", "fsci-signal", "fsci-sparse", "fsci-interpolate"
        ],
    }))
}
