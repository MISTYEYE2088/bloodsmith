//! Clean-room `tree-sitter-blood` parser-AST corpus loader, 14-operator structure-aware CST
//! mutator & cross-file subtree splicer, and CST-aware structural delta reducer.

pub mod corpus;
pub mod mutator;
pub mod parser;
pub mod reduce;

pub use corpus::{
    load_corpus, CorpusSeed, DonorPool, DONOR_NODE_KINDS, MAX_DONORS_PER_KIND, MAX_DONOR_BYTES,
};
pub use mutator::{
    ensure_standalone_test_harness, mutate_blood_ast, mutate_blood_ast_op, AstMutOp, MutatedOutput,
};
pub use parser::{blood_language, NodeSpan, ParsedBlood, TOP_LEVEL_ITEM_KINDS};
pub use reduce::{reduce_blood_cst, CstReduceStats};

#[cfg(test)]
mod tests;
