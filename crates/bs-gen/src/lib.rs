//! Scope- and ownership-aware random Blood program generators.

use bs_ast::Program;

/// Fuzzing campaign selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Campaign {
    Soundness,
    Prover,
    AbiDiff,
    EffectsConc,
    EmiInc,
}

/// Generate a placeholder program for wiring smoke tests.
pub fn generate_seed(campaign: Campaign, seed: u64) -> Program {
    let source = format!(
        "namespace bs_seed_{seed}\n\npub fn case_0() -> u64 {{\n    {seed}u64\n}}\n\ntest \"t_0\" {{\n    assert case_0() == {seed}u64\n}}\n"
    );
    let _ = campaign;
    Program {
        namespace: format!("bs_seed_{seed}"),
        seed,
        source,
    }
}
