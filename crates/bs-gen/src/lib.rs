//! Unified clean-room Blood AST synthesis, Profiled EMI, Metamorphic transforms,
//! 4-file incremental AST mutation, and adversarial soundness boundary probes.

pub mod emi;
pub mod inc_ast;
pub mod metamorphic;
pub mod soundness;
pub mod synth;

use bs_ast::{CaseUnit, Program};
use serde::{Deserialize, Serialize};
use synth::SynthProfile;

/// Fuzzing campaign selector (100% unified around clean-room `synth` + `Adversarial`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Campaign {
    /// Full orthogonal random-topology Blood AST synthesis (generics, traits, refined, @align, simd, closures, Arena, interval raw math, const parity).
    SynthFull,
    /// Interval-tracked raw checked arithmetic, bounds elimination, and contract-heavy synthesis.
    SynthProver,
    /// Generic structs/enums, blanket trait impls, `view E` non-nullable projection, and higher-order closures.
    SynthGenerics,
    /// Deep Blood ownership Rules 1–16 (`view`, disjoint fields, `Box`, `Vec<view str>`, `Arena`, `defer`/`errdefer`).
    SynthOwnership,
    /// Native multi-threaded structured concurrency (`scope`/`fork`/`all`, `Tasks.Deterministic == PoolTasks`).
    SynthConcurrency,
    /// Adversarial boundary probes targeting ownership/lifetime rejection soundness.
    Adversarial,
    /// Combined mix rotating across all VM-compatible unified `synth` profiles.
    Mixed,
}

impl Campaign {
    pub fn name(self) -> &'static str {
        match self {
            Self::SynthFull => "synth-full",
            Self::SynthProver => "synth-prover",
            Self::SynthGenerics => "synth-generics",
            Self::SynthOwnership => "synth-ownership",
            Self::SynthConcurrency => "synth-concurrency",
            Self::Adversarial => "adversarial",
            Self::Mixed => "mixed",
        }
    }

    pub fn parse_name(s: &str) -> Option<Self> {
        match s.trim() {
            "synth-full" | "full" | "ortho-ast" | "csmith" => Some(Self::SynthFull),
            "synth-prover" | "prover" => Some(Self::SynthProver),
            "synth-generics" | "generics" => Some(Self::SynthGenerics),
            "synth-ownership" | "ownership" | "own-ast" => Some(Self::SynthOwnership),
            "synth-concurrency" | "concurrency" | "conc-pool" | "ortho-conc" => {
                Some(Self::SynthConcurrency)
            }
            "adversarial" | "soundness" => Some(Self::Adversarial),
            "mixed" => Some(Self::Mixed),
            _ => None,
        }
    }

    pub fn synth_profile(self, seed: u64) -> Option<SynthProfile> {
        match self {
            Self::SynthFull => Some(SynthProfile::Full),
            Self::SynthProver => Some(SynthProfile::ProverHeavy),
            Self::SynthGenerics => Some(SynthProfile::GenericsHeavy),
            Self::SynthOwnership => Some(SynthProfile::OwnershipHeavy),
            Self::SynthConcurrency => Some(SynthProfile::ConcurrencyPool),
            Self::Adversarial => None,
            Self::Mixed => Some(match seed % 4 {
                0 => SynthProfile::Full,
                1 => SynthProfile::ProverHeavy,
                2 => SynthProfile::GenericsHeavy,
                _ => SynthProfile::OwnershipHeavy,
            }),
        }
    }

    pub fn requires_native(self) -> bool {
        matches!(self, Self::SynthConcurrency)
    }
}

/// Deterministically synthesize a typed `Program` for any `synth`-backed campaign.
pub fn generate_program(campaign: Campaign, seed: u64) -> Option<Program> {
    campaign
        .synth_profile(seed)
        .map(|p| synth::synthesize_program(p, seed))
}

/// Deterministically generate a single `CaseUnit` for `(campaign, seed)`.
pub fn generate_case(campaign: Campaign, seed: u64) -> CaseUnit {
    match campaign.synth_profile(seed) {
        Some(p) => synth::synthesize_case(p, seed),
        None => soundness::generate_soundness_case(seed),
    }
}
