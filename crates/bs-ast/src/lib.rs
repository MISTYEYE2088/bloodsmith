//! Typed AST, type table, and canonical Blood source printer for BloodSmith.

/// Top-level Blood module synthesized by BloodSmith.
#[derive(Debug, Clone)]
pub struct Program {
    pub namespace: String,
    pub seed: u64,
    pub source: String,
}
