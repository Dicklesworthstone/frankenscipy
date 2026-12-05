//! Moving numbers across the JSON boundary without losing a bit.
//!
//! JSON has no NaN or infinity, so those travel as strings; the page's `decode` turns them back.
//! Finite values are written by serde_json in shortest round-trip form, which parses back to the
//! same f64 in JavaScript.
#![allow(dead_code)]

use serde_json::{Value, json};

/// One f64 as JSON, keeping non-finite values.
pub fn num(x: f64) -> Value {
    if x.is_finite() {
        json!(x)
    } else if x.is_nan() {
        json!("NaN")
    } else if x > 0.0 {
        json!("inf")
    } else {
        json!("-inf")
    }
}

pub fn nums(xs: &[f64]) -> Value {
    Value::Array(xs.iter().map(|&x| num(x)).collect())
}

pub fn rows(rows: &[Vec<f64>]) -> Value {
    Value::Array(rows.iter().map(|r| nums(r)).collect())
}

/// Reads one f64 from a request value: a number, or one of the strings `num` writes.
pub fn as_f64(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => match s.as_str() {
            "NaN" => Some(f64::NAN),
            "inf" => Some(f64::INFINITY),
            "-inf" => Some(f64::NEG_INFINITY),
            "-0" => Some(-0.0),
            _ => s.parse().ok(),
        },
        _ => None,
    }
}

/// A required f64 field of the request.
pub fn f(req: &Value, key: &str) -> Result<f64, String> {
    req.get(key).and_then(as_f64).ok_or_else(|| format!("{key} must be a number"))
}

/// An optional f64 field, with a default.
pub fn f_or(req: &Value, key: &str, default: f64) -> f64 {
    req.get(key).and_then(as_f64).unwrap_or(default)
}

/// A required unsigned integer field, bounded so a request cannot ask for unbounded work.
pub fn u(req: &Value, key: &str, max: usize) -> Result<usize, String> {
    let n = req
        .get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("{key} must be a non-negative integer"))?;
    let n = usize::try_from(n).map_err(|_| format!("{key} is too large"))?;
    if n > max {
        return Err(format!("{key} = {n} is above this page's limit of {max}"));
    }
    Ok(n)
}

pub fn s<'a>(req: &'a Value, key: &str) -> Result<&'a str, String> {
    req.get(key).and_then(Value::as_str).ok_or_else(|| format!("{key} must be a string"))
}

pub fn b_or(req: &Value, key: &str, default: bool) -> bool {
    req.get(key).and_then(Value::as_bool).unwrap_or(default)
}

/// A required array of f64, bounded in length.
pub fn vec(req: &Value, key: &str, max: usize) -> Result<Vec<f64>, String> {
    let arr = req.get(key).and_then(Value::as_array).ok_or_else(|| format!("{key} must be an array"))?;
    if arr.len() > max {
        return Err(format!("{key} has {} values, above this page's limit of {max}", arr.len()));
    }
    arr.iter()
        .enumerate()
        .map(|(i, v)| as_f64(v).ok_or_else(|| format!("{key}[{i}] is not a number")))
        .collect()
}

/// A required matrix (array of rows), bounded in each dimension.
pub fn matrix(req: &Value, key: &str, max: usize) -> Result<Vec<Vec<f64>>, String> {
    let arr = req.get(key).and_then(Value::as_array).ok_or_else(|| format!("{key} must be an array of rows"))?;
    if arr.len() > max {
        return Err(format!("{key} has {} rows, above this page's limit of {max}", arr.len()));
    }
    arr.iter()
        .enumerate()
        .map(|(i, row)| {
            let row = row.as_array().ok_or_else(|| format!("{key}[{i}] is not a row"))?;
            if row.len() > max {
                return Err(format!("{key}[{i}] is longer than this page's limit of {max}"));
            }
            row.iter()
                .enumerate()
                .map(|(j, v)| as_f64(v).ok_or_else(|| format!("{key}[{i}][{j}] is not a number")))
                .collect()
        })
        .collect()
}

/// A Debug name for an enum value, as the page shows it.
pub fn name<T: std::fmt::Debug>(v: &T) -> String {
    format!("{v:?}")
}
