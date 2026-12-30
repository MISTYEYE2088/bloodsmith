//! Metamorphic AST reduction lifting equivalence transforms over the 9-pass reducer.

use crate::{reduce_program_with_oracle, ReduceOutput};
use anyhow::Result;
use bs_ast::Program;

/// Reduce `initial` under an arbitrary metamorphic transform `transform: &Program -> Option<A>`
/// (e.g. a 2-package workspace split, EMI variant, or normalized artifact) while preserving a
/// metamorphic oracle predicate `oracle(original, &artifact)`.
pub fn reduce_metamorphic_with_artifact<A, T, F>(
    initial: &Program,
    max_oracle_calls: usize,
    mut transform: T,
    mut oracle: F,
) -> Result<ReduceOutput>
where
    T: FnMut(&Program) -> Option<A>,
    F: FnMut(&Program, &A) -> Result<bool>,
{
    reduce_program_with_oracle(initial, max_oracle_calls, |cand| match transform(cand) {
        Some(artifact) => oracle(cand, &artifact),
        None => Ok(false),
    })
}

/// Reduce `initial` under a program-to-program metamorphic transform `transform: &Program -> Option<Program>`
/// while preserving `oracle(cand, &mutated)`.
pub fn reduce_metamorphic<T, F>(
    initial: &Program,
    max_oracle_calls: usize,
    transform: T,
    oracle: F,
) -> Result<ReduceOutput>
where
    T: FnMut(&Program) -> Option<Program>,
    F: FnMut(&Program, &Program) -> Result<bool>,
{
    reduce_metamorphic_with_artifact(initial, max_oracle_calls, transform, oracle)
}
