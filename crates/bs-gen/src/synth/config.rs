//! Synthesis profiles and randomized structural budgets for the unified Blood AST synthesizer.

use rand::Rng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

/// Feature-emphasis profile for random-topology Blood program synthesis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SynthProfile {
    /// Balanced orthogonal mix across all Blood language features.
    Full,
    /// Heavy emphasis on refined types, tight integer intervals, raw checked arithmetic,
    /// raw array indexing, and interval-proven `requires`/`ensures` contracts.
    ProverHeavy,
    /// Heavy emphasis on generic structs, generic non-nullable enums (`view E`),
    /// user traits, blanket generic impls, and higher-order capturing closures.
    GenericsHeavy,
    /// Heavy emphasis on affine ownership, `str`/`Vec`/`Box`, `view` borrows with disjoint
    /// sibling field mutation, `move` transfers, `defer`/`errdefer`, and `Arena` slices.
    OwnershipHeavy,
    /// Orthogonal synthesis plus structured concurrency (`scope`/`fork`/`all`/`Task.join_ok`)
    /// verified deterministically across `Tasks.Deterministic` vs `PoolTasks`.
    ConcurrencyPool,
}

impl SynthProfile {
    pub const ALL: &'static [Self] = &[
        Self::Full,
        Self::ProverHeavy,
        Self::GenericsHeavy,
        Self::OwnershipHeavy,
        Self::ConcurrencyPool,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::ProverHeavy => "prover-heavy",
            Self::GenericsHeavy => "generics-heavy",
            Self::OwnershipHeavy => "ownership-heavy",
            Self::ConcurrencyPool => "concurrency-pool",
        }
    }

    pub fn campaign_name(self) -> &'static str {
        match self {
            Self::Full => "synth-full",
            Self::ProverHeavy => "synth-prover",
            Self::GenericsHeavy => "synth-generics",
            Self::OwnershipHeavy => "synth-ownership",
            Self::ConcurrencyPool => "synth-conc-pool",
        }
    }
}

/// Randomized structural budgets governing a single synthesized Blood program.
///
/// Sampled per seed via [`SynthConfig::sample`] so every seed exhibits genuine structural
/// diversity (type counts, helper DAG size, expression/CFG depth, feature toggles).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SynthConfig {
    pub profile: SynthProfile,
    /// Number of refined types (`0..=3`).
    pub num_refined: usize,
    /// Number of concrete structs (`1..=4`).
    pub num_concrete_structs: usize,
    /// Number of generic structs (`1..=2`).
    pub num_generic_structs: usize,
    /// Number of concrete value enums (`1..=2`).
    pub num_concrete_enums: usize,
    /// Whether to declare a non-nullable generic enum (`0..=1`).
    pub emit_generic_enum: bool,
    /// Whether to declare a dedicated error enum for `fails`/`try`/`catch`/`errdefer`.
    pub emit_error_enum: bool,
    /// Number of user traits (`1..=2`).
    pub num_traits: usize,
    /// Whether to declare a local `service` + default `layer` + delegating wrapper `layer`.
    pub emit_service: bool,
    /// Total number of helper functions in the acyclic call DAG (`3..=7`).
    pub num_helpers: usize,
    /// Maximum recursive expression depth (`3..=5`).
    pub max_expr_depth: usize,
    /// Maximum nested control-flow depth (`2..=4`).
    pub max_cfg_depth: usize,
    /// Min/max top-level statements synthesized inside each regular helper body.
    pub helper_stmts_min: usize,
    pub helper_stmts_max: usize,
    /// Min/max top-level statements synthesized inside `case_main`.
    pub entry_stmts_min: usize,
    pub entry_stmts_max: usize,
    /// Probability of emitting raw checked `Expr::Binary` when interval analysis proves safety.
    pub prefer_raw_checked_prob: f64,
    /// Whether to synthesize a pure `const`-eligible helper + `pub const` parity checks.
    pub emit_const_parity: bool,
    /// Whether to synthesize a `provide { std.mem.Arena }` helper.
    pub emit_arena_helper: bool,
    /// Whether to synthesize a higher-order capturing closure helper.
    pub emit_ho_closure_helper: bool,
    /// Whether to synthesize a `view GenEnum<A, str>` helper (requires `emit_generic_enum`).
    pub emit_view_enum_helper: bool,
    /// Whether to emit `pub fn main() -> u8` for standalone compilation.
    pub emit_main: bool,
}

impl SynthConfig {
    /// Sample a genuinely varied structural configuration for `(profile, rng)`.
    pub fn sample(profile: SynthProfile, rng: &mut ChaCha8Rng) -> Self {
        match profile {
            SynthProfile::Full => {
                let emit_generic_enum = rng.gen_bool(0.75);
                let num_concrete_structs = rng.gen_range(1..=3);
                let num_generic_structs = rng.gen_range(1..=2);
                Self {
                    profile,
                    num_refined: rng.gen_range(0..=3),
                    num_concrete_structs,
                    num_generic_structs,
                    num_concrete_enums: rng.gen_range(1..=2),
                    emit_generic_enum,
                    emit_error_enum: rng.gen_bool(0.75),
                    num_traits: rng.gen_range(1..=2),
                    emit_service: rng.gen_bool(0.65),
                    num_helpers: rng.gen_range(3..=7),
                    max_expr_depth: rng.gen_range(3..=4),
                    max_cfg_depth: rng.gen_range(2..=3),
                    helper_stmts_min: 3,
                    helper_stmts_max: rng.gen_range(5..=9),
                    entry_stmts_min: 6,
                    entry_stmts_max: rng.gen_range(9..=15),
                    prefer_raw_checked_prob: rng.gen_range(0.80..=0.95),
                    emit_const_parity: rng.gen_bool(0.85),
                    emit_arena_helper: rng.gen_bool(0.70),
                    emit_ho_closure_helper: rng.gen_bool(0.75),
                    emit_view_enum_helper: emit_generic_enum && rng.gen_bool(0.85),
                    emit_main: true,
                }
            }
            SynthProfile::ProverHeavy => {
                let emit_generic_enum = rng.gen_bool(0.50);
                Self {
                    profile,
                    num_refined: rng.gen_range(1..=3),
                    num_concrete_structs: rng.gen_range(1..=3),
                    num_generic_structs: rng.gen_range(1..=2),
                    num_concrete_enums: rng.gen_range(1..=2),
                    emit_generic_enum,
                    emit_error_enum: rng.gen_bool(0.60),
                    num_traits: rng.gen_range(1..=2),
                    emit_service: rng.gen_bool(0.50),
                    num_helpers: rng.gen_range(4..=7),
                    max_expr_depth: rng.gen_range(3..=5),
                    max_cfg_depth: rng.gen_range(2..=4),
                    helper_stmts_min: 4,
                    helper_stmts_max: rng.gen_range(6..=10),
                    entry_stmts_min: 7,
                    entry_stmts_max: rng.gen_range(10..=16),
                    prefer_raw_checked_prob: 0.98,
                    emit_const_parity: true,
                    emit_arena_helper: rng.gen_bool(0.55),
                    emit_ho_closure_helper: rng.gen_bool(0.55),
                    emit_view_enum_helper: emit_generic_enum && rng.gen_bool(0.70),
                    emit_main: true,
                }
            }
            SynthProfile::GenericsHeavy => {
                let emit_generic_enum = true;
                Self {
                    profile,
                    num_refined: rng.gen_range(0..=2),
                    num_concrete_structs: rng.gen_range(1..=3),
                    num_generic_structs: 2,
                    num_concrete_enums: rng.gen_range(1..=2),
                    emit_generic_enum,
                    emit_error_enum: rng.gen_bool(0.65),
                    num_traits: rng.gen_range(1..=2),
                    emit_service: rng.gen_bool(0.55),
                    num_helpers: rng.gen_range(4..=7),
                    max_expr_depth: rng.gen_range(3..=4),
                    max_cfg_depth: rng.gen_range(2..=3),
                    helper_stmts_min: 3,
                    helper_stmts_max: rng.gen_range(5..=8),
                    entry_stmts_min: 6,
                    entry_stmts_max: rng.gen_range(9..=14),
                    prefer_raw_checked_prob: rng.gen_range(0.75..=0.90),
                    emit_const_parity: rng.gen_bool(0.80),
                    emit_arena_helper: rng.gen_bool(0.60),
                    emit_ho_closure_helper: true,
                    emit_view_enum_helper: true,
                    emit_main: true,
                }
            }
            SynthProfile::OwnershipHeavy => {
                let emit_generic_enum = rng.gen_bool(0.85);
                Self {
                    profile,
                    num_refined: rng.gen_range(0..=2),
                    num_concrete_structs: rng.gen_range(2..=4),
                    num_generic_structs: rng.gen_range(1..=2),
                    num_concrete_enums: rng.gen_range(1..=2),
                    emit_generic_enum,
                    emit_error_enum: true,
                    num_traits: rng.gen_range(1..=2),
                    emit_service: rng.gen_bool(0.65),
                    num_helpers: rng.gen_range(4..=7),
                    max_expr_depth: rng.gen_range(3..=4),
                    max_cfg_depth: rng.gen_range(2..=3),
                    helper_stmts_min: 4,
                    helper_stmts_max: rng.gen_range(6..=9),
                    entry_stmts_min: 7,
                    entry_stmts_max: rng.gen_range(10..=15),
                    prefer_raw_checked_prob: rng.gen_range(0.75..=0.90),
                    emit_const_parity: rng.gen_bool(0.75),
                    emit_arena_helper: true,
                    emit_ho_closure_helper: rng.gen_bool(0.80),
                    emit_view_enum_helper: emit_generic_enum,
                    emit_main: true,
                }
            }
            SynthProfile::ConcurrencyPool => {
                let emit_generic_enum = rng.gen_bool(0.70);
                Self {
                    profile,
                    num_refined: rng.gen_range(0..=2),
                    num_concrete_structs: rng.gen_range(1..=3),
                    num_generic_structs: rng.gen_range(1..=2),
                    num_concrete_enums: rng.gen_range(1..=2),
                    emit_generic_enum,
                    emit_error_enum: rng.gen_bool(0.65),
                    num_traits: rng.gen_range(1..=2),
                    emit_service: rng.gen_bool(0.55),
                    num_helpers: rng.gen_range(4..=7),
                    max_expr_depth: rng.gen_range(3..=4),
                    max_cfg_depth: rng.gen_range(2..=3),
                    helper_stmts_min: 3,
                    helper_stmts_max: rng.gen_range(5..=8),
                    entry_stmts_min: 6,
                    entry_stmts_max: rng.gen_range(9..=13),
                    prefer_raw_checked_prob: rng.gen_range(0.80..=0.92),
                    emit_const_parity: rng.gen_bool(0.80),
                    emit_arena_helper: rng.gen_bool(0.65),
                    emit_ho_closure_helper: rng.gen_bool(0.70),
                    emit_view_enum_helper: emit_generic_enum && rng.gen_bool(0.75),
                    emit_main: true,
                }
            }
        }
    }
}
