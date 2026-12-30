//! Scope- and ownership-aware random Blood program generators.

pub mod abi_diff;
pub mod deep_simd_closure;
pub mod prover;
pub mod soundness;

use bs_ast::CaseUnit;
use serde::{Deserialize, Serialize};

/// Fuzzing campaign selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Campaign {
    /// Campaign A: Adversarial & compositional safe-Blood ownership soundness hunter.
    Soundness,
    /// Campaign B: BIR numeric prover & checked arithmetic / bounds / contract hunter.
    Prover,
    /// Campaign C: Csmith-style random type-DAG, layout, niche, f16/f64, ABI & const parity hunter.
    AbiDiff,
    /// Campaign D: SIMD (`std.simd.*`), `f16` edge bits, nested `@inline` closures & `?`/`try`/`catch`.
    SimdClosure,
    /// Combined mix rotating across all implemented campaigns.
    Mixed,
}

impl Campaign {
    pub fn name(self) -> &'static str {
        match self {
            Self::Soundness => "soundness",
            Self::Prover => "prover",
            Self::AbiDiff => "abi-diff",
            Self::SimdClosure => "simd-closure",
            Self::Mixed => "mixed",
        }
    }
}

/// Deterministically generate a single `CaseUnit` for `(campaign, seed)`.
pub fn generate_case(campaign: Campaign, seed: u64) -> CaseUnit {
    match campaign {
        Campaign::Soundness => soundness::generate_soundness_case(seed),
        Campaign::Prover => prover::generate_prover_case(seed),
        Campaign::AbiDiff => abi_diff::generate_abi_diff_case(seed),
        Campaign::SimdClosure => deep_simd_closure::generate_simd_closure_case(seed),
        Campaign::Mixed => match seed % 4 {
            0 => soundness::generate_soundness_case(seed),
            1 => prover::generate_prover_case(seed),
            2 => abi_diff::generate_abi_diff_case(seed),
            _ => deep_simd_closure::generate_simd_closure_case(seed),
        },
    }
}
