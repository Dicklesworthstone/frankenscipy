//! Tile 8, interpolation: draggable points under CubicSpline, PCHIP and Akima.
//!
//! A placeholder until the tile is written: the gallery builds with every tile's feature on, so
//! each tile's module exists from the start, and the page shows this tile's still meanwhile. The
//! tile guide in web/.redesign-plan.md says what replaces it.

use serde_json::Value;

pub fn handle(_req: &Value) -> Result<Value, String> {
    Err("the spline tile's op is not written yet".into())
}
