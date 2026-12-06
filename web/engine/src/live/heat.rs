//! Tile 2, sparse: heat on a plate, a 2D Poisson problem on a CSR Laplacian solved by CG.
//!
//! A placeholder until the tile is written: the gallery builds with every tile's feature on, so
//! each tile's module exists from the start, and the page shows this tile's still meanwhile. The
//! tile guide in web/.redesign-plan.md says what replaces it.

use serde_json::Value;

pub fn handle(_req: &Value) -> Result<Value, String> {
    Err("the heat tile's op is not written yet".into())
}
