//! Tile 6, statistics: a sample, its histogram, a maximum-likelihood fit and a KDE.
//!
//! A placeholder until the tile is written: the gallery builds with every tile's feature on, so
//! each tile's module exists from the start, and the page shows this tile's still meanwhile. The
//! tile guide in web/.redesign-plan.md says what replaces it.

use serde_json::Value;

pub fn handle(_req: &Value) -> Result<Value, String> {
    Err("the dist tile's op is not written yet".into())
}
