//! Multi-file Incremental Compilation Soundness Fuzzer (`hunt-inc`).
//!
//! Inspired by real P1 incremental-cache bugs (e.g., #12354: growing an error enum leaves
//! stale compiled code in `blood test`), generates seeded 3-file Blood workspaces and applies
//! multi-step semantic edits across files, comparing a **warm persistent store** (with verdict
//! cache ENABLED) against a **fresh empty cold store** across `vm`, `llvm-dev`, `llvm-rel`, `x64`.

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileSpec {
    pub rel_path: String,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IncStep {
    pub label: String,
    pub files: Vec<FileSpec>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IncScenario {
    pub seed: u64,
    pub mutation_kind: String,
    pub steps: Vec<IncStep>,
}

#[derive(Debug, Clone)]
struct WsState {
    err_extra_variant: bool,
    err_payload_u64: bool,
    struct_reordered: bool,
    struct_repr_c: bool,
    default_val: u64,
    const_k: u64,
    inline_fn: bool,
    layer_bump: u64,
    trait_default_delta: u64,
    helper_delta: u64,
    use_explicit_fail: bool,
    requires_strict: bool,
}

impl WsState {
    fn render(&self) -> Vec<FileSpec> {
        let extra_var = if self.err_extra_variant {
            "    Extra { tag: u64, note: str },\n"
        } else {
            ""
        };
        let err_field = if self.err_payload_u64 {
            "code: u64, aux: u64"
        } else {
            "code: u16"
        };
        let repr_attr = if self.struct_repr_c { "@repr(C)\n" } else { "" };
        let cfg_fields = if self.struct_reordered {
            format!(
                "    pub tag: u16,\n    pub weight: u64 = {}u64,\n    pub name: str = \"v\",\n",
                self.default_val
            )
        } else {
            format!(
                "    pub weight: u64 = {}u64,\n    pub name: str = \"v\",\n    pub tag: u16,\n",
                self.default_val
            )
        };

        let types_blood = format!(
            "namespace incws\n\n\
             @derive(Eq, Show)\n\
             pub enum AppErr {{\n\
             {extra_var}\
                 Bad {{ {err_field} }},\n\
                 Empty,\n\
             }}\n\n\
             @derive(Eq, Show)\n\
             {repr_attr}pub struct Cfg {{\n\
             {cfg_fields}\
             }}\n\n\
             pub const BASE_K: u64 = {}u64\n\n\
             pub trait Score {{\n\
                 fn base(self) -> u64\n\
                 fn score(self) -> u64 {{ self.base().wrapping_add({}u64) }}\n\
             }}\n\n\
             impl Score for Cfg {{\n\
                 fn base(self) -> u64 {{ self.weight ^ self.tag.to_u64() ^ self.name.len() }}\n\
             }}\n\n\
             pub service Meter default Meter.Live {{\n\
                 fn offset() -> u64\n\
                 fn scale(x: u64) -> u64\n\
             }}\n\n\
             pub layer Meter.Live: Meter {{\n\
                 fn offset() -> u64 {{ {}u64 }}\n\
                 fn scale(x: u64) -> u64 {{ x.wrapping_mul(3u64).wrapping_add(1u64) }}\n\
             }}\n\n\
             pub layer Meter.Wrap: Meter needs {{ Meter }} {{\n\
                 fn offset() -> u64 {{ Meter.offset().wrapping_add(7u64) }}\n\
                 ..\n\
             }}\n",
            self.const_k, self.trait_default_delta, self.layer_bump
        );

        let inline_attr = if self.inline_fn { "@inline\n" } else { "" };
        let err_ctor = if self.err_payload_u64 {
            "AppErr.Bad { code: x, aux: x ^ BASE_K }"
        } else {
            "AppErr.Bad { code: x.to_u16() }"
        };
        let err_match = if self.err_extra_variant {
            if self.err_payload_u64 {
                "        AppErr.Extra { tag, note } => tag ^ note.len()\n        AppErr.Bad { code, aux } => code ^ aux\n        AppErr.Empty => 99u64\n"
            } else {
                "        AppErr.Extra { tag, note } => tag ^ note.len()\n        AppErr.Bad { code } => code.to_u64()\n        AppErr.Empty => 99u64\n"
            }
        } else if self.err_payload_u64 {
            "        AppErr.Bad { code, aux } => code ^ aux\n        AppErr.Empty => 99u64\n"
        } else {
            "        AppErr.Bad { code } => code.to_u64()\n        AppErr.Empty => 99u64\n"
        };
        let trigger_fail = if self.use_explicit_fail {
            if self.err_extra_variant {
                "    if x == 3u64 { fail AppErr.Extra { tag: 777u64, note: \"extra-err-payload-past-sso-23b\" } }\n"
            } else {
                "    if x == 3u64 { fail AppErr.Empty }\n"
            }
        } else {
            ""
        };
        let req_clause = if self.requires_strict {
            "requires x < 1000u64 "
        } else {
            ""
        };

        let logic_blood = format!(
            "namespace incws\n\n\
             {inline_attr}pub fn step_calc(x: u64) -> u64 {req_clause}needs {{ Meter }} fails {{ AppErr }} {{\n\
             {trigger_fail}\
                 if (x & 1u64) == 1u64 {{ fail {err_ctor} }}\n\
                 let c = Cfg {{ tag: x.to_u16() }}\n\
                 let s = c.score()\n\
                 Meter.scale(s.wrapping_add(Meter.offset()).wrapping_add(BASE_K).wrapping_add({}u64))\n\
             }}\n\n\
             pub fn eval_all() -> u64 {{\n\
                 provide {{ Meter.Live, Meter.Wrap }} {{\n\
                     let acc: u64 = 17u64\n\
                     for i in 0u64..8u64 {{\n\
                         let v: u64 = try {{\n\
                             step_calc(i)?\n\
                         }} catch {{\n\
             {err_match}\
                         }}\n\
                         acc = (acc ^ v).wrapping_mul(11400714819323198485u64).wrapping_add(14029467366897019727u64)\n\
                     }}\n\
                     acc\n\
                 }}\n\
             }}\n",
            self.helper_delta
        );

        let main_blood = "namespace incws\n\n\
             pub fn main() -> u8 {\n\
                 (eval_all() & 255u64).to_u8()\n\
             }\n\n\
             test \"t_0\" {\n\
                 assert eval_all() == 0u64\n\
             }\n"
            .to_string();

        vec![
            FileSpec {
                rel_path: "src/types.blood".to_string(),
                content: types_blood,
            },
            FileSpec {
                rel_path: "src/logic.blood".to_string(),
                content: logic_blood,
            },
            FileSpec {
                rel_path: "src/main.blood".to_string(),
                content: main_blood,
            },
        ]
    }
}

/// Generate a multi-step seeded incremental edit chain mutating cross-file types, enums, defaults,
/// consts, traits, `@inline`, layers, and contracts.
pub fn generate_inc_scenario(seed: u64, n_edits: usize) -> IncScenario {
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x1C0u64.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut st = WsState {
        err_extra_variant: rng.gen_bool(0.3),
        err_payload_u64: rng.gen_bool(0.4),
        struct_reordered: rng.gen_bool(0.5),
        struct_repr_c: rng.gen_bool(0.5),
        default_val: rng.gen_range(1..100),
        const_k: rng.gen_range(1..1000),
        inline_fn: rng.gen_bool(0.5),
        layer_bump: rng.gen_range(1..50),
        trait_default_delta: rng.gen_range(1..50),
        helper_delta: rng.gen_range(1..50),
        use_explicit_fail: rng.gen_bool(0.5),
        requires_strict: rng.gen_bool(0.5),
    };

    let mut steps = Vec::with_capacity(n_edits + 1);
    steps.push(IncStep {
        label: "init".to_string(),
        files: st.render(),
    });

    let mut mut_labels = Vec::new();
    for step_i in 1..=n_edits {
        let m = rng.gen_range(0..12);
        let lbl = match m {
            0 => {
                st.err_extra_variant = !st.err_extra_variant;
                "toggle_err_variant"
            }
            1 => {
                st.err_payload_u64 = !st.err_payload_u64;
                "change_err_payload"
            }
            2 => {
                st.struct_reordered = !st.struct_reordered;
                "reorder_struct_fields"
            }
            3 => {
                st.struct_repr_c = !st.struct_repr_c;
                "toggle_repr_c"
            }
            4 => {
                st.default_val = st.default_val.wrapping_add(rng.gen_range(1..97));
                "edit_field_default"
            }
            5 => {
                st.const_k = st.const_k.wrapping_add(rng.gen_range(1..997));
                "edit_const"
            }
            6 => {
                st.inline_fn = !st.inline_fn;
                "toggle_inline"
            }
            7 => {
                st.layer_bump = st.layer_bump.wrapping_add(rng.gen_range(1..31));
                "edit_layer_op"
            }
            8 => {
                st.trait_default_delta = st.trait_default_delta.wrapping_add(rng.gen_range(1..41));
                "edit_trait_default"
            }
            9 => {
                st.helper_delta = st.helper_delta.wrapping_add(rng.gen_range(1..53));
                "edit_helper_body"
            }
            10 => {
                st.use_explicit_fail = !st.use_explicit_fail;
                "toggle_explicit_fail"
            }
            _ => {
                st.requires_strict = !st.requires_strict;
                "toggle_requires"
            }
        };
        mut_labels.push(lbl.to_string());
        steps.push(IncStep {
            label: format!("step{step_i}_{lbl}"),
            files: st.render(),
        });
    }

    IncScenario {
        seed,
        mutation_kind: mut_labels.join("+"),
        steps,
    }
}
