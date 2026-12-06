//! fsci-live: the engine behind the overview's live gallery, a second WASI command beside fsci-web.
//!
//! The protocol is fsci-web's (src/main.rs): the page writes `{"op": "live.<tile>", ...}` to stdin
//! and reads one JSON reply from stdout, `{"ok": true, ...}` or `{"ok": false, "error": "..."}`.
//! Each tile of the gallery is one module (src/live/<tile>.rs) behind its own cargo feature, so the
//! hero's engine never grows with the gallery and one tile can be built alone. Every op calls the
//! crates' public API; nothing here reimplements a numerical routine.
//!
//! Floats travel as in fsci-web: JSON numbers in shortest round-trip form, non-finite values as the
//! strings "NaN", "inf" and "-inf" (see `num`). Bulk arrays that only feed a drawing may travel as
//! base64 of little-endian floats instead (`live::b64_f32`), which is smaller and faster to parse.
#![forbid(unsafe_code)]

use std::io::{Read, Write};

use serde_json::{Value, json};

mod live;
mod num;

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
        "engine" => Ok(info()),
        "live" => live::handle(name, request),
        _ => Err(format!(
            "unknown op {op:?}: this is the gallery's engine, with live.{}",
            live::tiles().join(", live.")
        )),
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

/// What this engine is: the tiles and crates it carries, the commit it was built from, its target.
fn info() -> Value {
    json!({
        "engine": "fsci-live",
        "commit": option_env!("FSCI_WEB_COMMIT").unwrap_or("unknown"),
        "built": option_env!("FSCI_WEB_BUILT").unwrap_or("unknown"),
        "target": if cfg!(target_os = "wasi") { "wasm32-wasip1" } else { std::env::consts::ARCH },
        "tiles": live::tiles(),
        "crates": live::crates(),
    })
}
