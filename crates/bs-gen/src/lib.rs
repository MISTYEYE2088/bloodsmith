//! Scope- and ownership-aware random Blood program generators.

pub mod abi_diff;
pub mod conc_ast;
pub mod csmith;
pub mod csmith_ast;
pub mod ctx;
pub mod deep_simd_closure;
pub mod derive_roundtrip;
pub mod emi;
pub mod inc_ast;
pub mod incremental;
pub mod metamorphic;
pub mod ortho_ast;
pub mod own_ast;
pub mod own_graph;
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
    /// Campaign E: True Csmith-style recursive typed-AST generator with SafeMath & const parity.
    Csmith,
    /// Campaign F: Deep folded sub-place ownership & collection (`Map`/`OrderedMap`/`SoA`/`Bytes`) churn.
    OwnGraph,
    /// Campaign G: `@derive(std.Json, bind.Pack, Eq, Ord, Hash, Default, Show)` roundtrip & algebraic laws.
    DeriveRoundtrip,
    /// Campaign H: Typed-AST Blood ownership & borrow-graph synthesizer (Rules 3, 4, 5, 8, 11, 12, 13, 14).
    OwnAst,
    /// Campaign I: Typed-AST structured concurrency synthesizer (`Tasks.Deterministic`, VM+native+x64+ASan).
    ConcAst,
    /// Campaign J: Native multi-threaded differential concurrency (`Tasks.Deterministic` vs `PoolTasks`).
    ConcPool,
    /// Campaign K: Unified orthogonal AST (generics + traits + refined + @align + simd + closures + Arena + interval-tracked raw checked arithmetic).
    OrthoAst,
    /// Campaign L: Unified orthogonal AST + structured concurrency (`@align` × `fork`/`scope`/`all` across `Deterministic == PoolTasks`).
    OrthoConc,
    /// Combined mix rotating across all single-file VM-compatible campaigns.
    Mixed,
}

impl Campaign {
    pub fn name(self) -> &'static str {
        match self {
            Self::Soundness => "soundness",
            Self::Prover => "prover",
            Self::AbiDiff => "abi-diff",
            Self::SimdClosure => "simd-closure",
            Self::Csmith => "csmith",
            Self::OwnGraph => "own-graph",
            Self::DeriveRoundtrip => "derive-roundtrip",
            Self::OwnAst => "own-ast",
            Self::ConcAst => "conc-ast",
            Self::ConcPool => "conc-pool",
            Self::OrthoAst => "ortho-ast",
            Self::OrthoConc => "ortho-conc",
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
        Campaign::Csmith => csmith_ast::generate_csmith_ast_case(seed),
        Campaign::OwnGraph => own_graph::generate_own_graph_case(seed),
        Campaign::DeriveRoundtrip => derive_roundtrip::generate_derive_roundtrip_case(seed),
        Campaign::OwnAst => own_ast::generate_own_ast_case(seed),
        Campaign::ConcAst => conc_ast::generate_conc_ast_case(seed),
        Campaign::ConcPool => conc_ast::generate_conc_pool_case(seed),
        Campaign::OrthoAst => ortho_ast::generate_ortho_ast_case(seed),
        Campaign::OrthoConc => ortho_ast::generate_ortho_conc_case(seed),
        Campaign::Mixed => match seed % 10 {
            0 => soundness::generate_soundness_case(seed),
            1 => prover::generate_prover_case(seed),
            2 => abi_diff::generate_abi_diff_case(seed),
            3 => deep_simd_closure::generate_simd_closure_case(seed),
            4 => csmith_ast::generate_csmith_ast_case(seed),
            5 => own_graph::generate_own_graph_case(seed),
            6 => derive_roundtrip::generate_derive_roundtrip_case(seed),
            7 => own_ast::generate_own_ast_case(seed),
            8 => conc_ast::generate_conc_ast_case(seed),
            _ => ortho_ast::generate_ortho_ast_case(seed),
        },
    }
}
