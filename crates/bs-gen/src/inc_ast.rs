//! Structured Multi-File AST Incremental Compilation Soundness Fuzzer (`inc_ast`).
//!
//! Generates a 4-file Blood package (`types.blood`, `helpers.blood`, `logic.blood`, `main.blood`)
//! and applies 16 orthogonal cross-file semantic & ABI-layout AST mutations (including nested
//! struct-inside-error-enum growth across register/sret thresholds, `@repr(C)`/`@align(32)`,
//! transitive `const`-backed field defaults, trait default method edits, service layer delegation,
//! cross-file helper relocation, and plain struct return-ABI growth).
//!
//! Every step compares a **warm persistent store** (verdict cache ON, incremental patch ON)
//! against a **fresh cold store** across BOTH `blood test` AND `blood run --dev`!

use bs_ast::{MultiFileScenario, MultiFileStep};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

#[derive(Debug, Clone)]
struct IncPkgState {
    // ABI & layout axes
    nested_err_wide: bool,     // Grows ErrPayload inside AppErr 8B -> 32B (sret boundary!) WITHOUT editing logic/main!
    nested_err_align32: bool,  // Flips @align(32) on nested ErrPayload (types.blood only!)
    err_extra_variant: bool,   // Adds/removes variant on AppErr
    out_val_wide: bool,        // Grows plain non-error return struct OutVal 16B -> 40B (register -> sret!)
    cfg_reordered: bool,       // Reorders fields of struct Cfg (types.blood only!)
    cfg_repr_c: bool,          // Flips @repr(C) on struct Cfg
    cfg_align32: bool,         // Flips @align(32) on struct Cfg
    // Transitive defaults, consts, traits, services, contracts
    default_const_val: u64,    // Edits `const DEF_WEIGHT` used as field default of `Cfg.weight`
    base_const_k: u64,         // Edits `const BASE_K` referenced across helpers + logic
    trait_default_delta: u64,  // Edits default method body of `trait Score` in types.blood
    layer_base_bias: u64,      // Edits `Meter.Live.offset()` in types.blood
    layer_wrap_delegate: bool, // Switches `Meter.Wrap.scale` between override and `..` delegation
    // Helper / relocation / attribute axes
    helper_inline: bool,       // Flips `@inline` on cross-file helper
    helper_wrap: bool,         // Flips `@overflow(wrap)` on cross-file helper
    helper_delta: u64,         // Edits helper computation body
    helper_requires: bool,     // Toggles `requires` contract on helper
    mix_in_logic_file: bool,   // Relocates `compute_mix` between `helpers.blood` and `logic.blood`!
    trigger_wide_err: bool,    // Toggles whether `AppErr.Nested` fail path is taken
}

impl IncPkgState {
    fn render_files(&self) -> Vec<(String, String)> {
        // --- 1. src/types.blood ---
        let err_payload_align = if self.nested_err_align32 {
            "@repr(C)\n@align(32)\n"
        } else {
            ""
        };
        let err_payload_fields = if self.nested_err_wide {
            "    pub code: u64,\n    pub aux1: u64 = 11u64,\n    pub aux2: u64 = 22u64,\n    pub aux3: u64 = 33u64,\n"
        } else {
            "    pub code: u64,\n"
        };
        let extra_var = if self.err_extra_variant {
            "    Extra { tag: u64, note: str },\n"
        } else {
            ""
        };

        let out_val_fields = if self.out_val_wide {
            "    pub a: u64,\n    pub b: u64,\n    pub c: u64 = 3u64,\n    pub d: u64 = 5u64,\n    pub e: u64 = 7u64,\n"
        } else {
            "    pub a: u64,\n    pub b: u64,\n"
        };

        let mut cfg_attrs = String::new();
        if self.cfg_repr_c {
            cfg_attrs.push_str("@repr(C)\n");
        }
        if self.cfg_align32 {
            cfg_attrs.push_str("@align(32)\n");
        }
        let cfg_fields = if self.cfg_reordered {
            "    pub tag: u16,\n    pub weight: u64 = DEF_WEIGHT,\n    pub name: str = \"v\",\n"
        } else {
            "    pub weight: u64 = DEF_WEIGHT,\n    pub name: str = \"v\",\n    pub tag: u16,\n"
        };

        let wrap_scale = if self.layer_wrap_delegate {
            "    ..\n"
        } else {
            "    fn scale(x: u64) -> u64 { Meter.scale(x).wrapping_add(13u64) }\n"
        };

        let types_blood = format!(
            "namespace incws\n\n\
             pub const DEF_WEIGHT: u64 = {}u64\n\
             pub const BASE_K: u64 = {}u64\n\n\
             @derive(Eq)\n\
             {err_payload_align}pub struct ErrPayload {{\n\
             {err_payload_fields}\
             }}\n\n\
             @derive(Eq)\n\
             pub enum AppErr {{\n\
             {extra_var}\
                 Nested {{ p: ErrPayload }},\n\
                 Empty,\n\
             }}\n\n\
             @derive(Copy, Eq)\n\
             pub struct OutVal {{\n\
             {out_val_fields}\
             }}\n\n\
             @derive(Eq)\n\
             {cfg_attrs}pub struct Cfg {{\n\
             {cfg_fields}\
             }}\n\n\
             pub trait Score {{\n\
                 fn base(s: Self) -> u64\n\
                 fn score(s: Self) -> u64 {{ s.base().wrapping_add({}u64) }}\n\
             }}\n\n\
             impl Score for Cfg {{\n\
                 fn base(s: Self) -> u64 {{ s.weight ^ s.tag.to_u64() ^ s.name.len() }}\n\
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
             {wrap_scale}\
             }}\n",
            self.default_const_val, self.base_const_k, self.trait_default_delta, self.layer_base_bias
        );

        let mix_fn = "pub fn compute_mix(a: u64, b: u64) -> u64 {\n\
                          (a ^ b).wrapping_mul(11400714819323198485u64).wrapping_add(14029467366897019727u64)\n\
                      }\n";

        // --- 2. src/helpers.blood ---
        let mut h_attrs = String::new();
        if self.helper_inline {
            h_attrs.push_str("@inline\n");
        }
        if self.helper_wrap {
            h_attrs.push_str("@overflow(wrap)\n");
        }
        let req = if self.helper_requires {
            " requires x < 1000u64"
        } else {
            ""
        };
        let fail_line = if self.trigger_wide_err {
            "    if (x & 1u64) == 1u64 { fail AppErr.Nested { p: ErrPayload { code: x ^ BASE_K } } }\n"
        } else if self.err_extra_variant {
            "    if x == 3u64 { fail AppErr.Extra { tag: 777u64, note: \"extra-err-payload-past-sso-23b\" } }\n"
        } else {
            "    if x == 3u64 { fail AppErr.Empty }\n"
        };
        let mix_in_helpers = if self.mix_in_logic_file { "" } else { mix_fn };

        let helpers_blood = format!(
            "namespace incws\n\n\
             {mix_in_helpers}\n\
             {h_attrs}pub fn make_out(x: u64) -> OutVal needs {{ Meter }} fails {{ AppErr }}{req} {{\n\
             {fail_line}\
                 let c = Cfg {{ tag: x.to_u16() }}\n\
                 let s = c.score()\n\
                 let v = Meter.scale(s.wrapping_add(Meter.offset()).wrapping_add(BASE_K).wrapping_add({}u64))\n\
                 OutVal {{ a: v, b: v ^ x }}\n\
             }}\n",
            self.helper_delta
        );

        // --- 3. src/logic.blood ---
        // Notice: `logic.blood` ONLY accesses `p.code` on `ErrPayload` and `o.a`/`o.b` on `OutVal`!
        // So growing `ErrPayload` or `OutVal` with defaulted fields does NOT modify `logic.blood`
        // at all — testing transitive ABI/sret cache invalidation across untouched files!
        let extra_arm = if self.err_extra_variant {
            "                AppErr.Extra { tag, note } => tag ^ note.len()\n"
        } else {
            ""
        };
        let mix_in_logic = if self.mix_in_logic_file { mix_fn } else { "" };

        let logic_blood = format!(
            "namespace incws\n\n\
             {mix_in_logic}\n\
             pub fn eval_all() -> u64 {{\n\
                 provide {{ Meter.Live, Meter.Wrap }} {{\n\
                     let acc: u64 = 17u64\n\
                     for i in 0u64..8u64 {{\n\
                         let v: u64 = try {{\n\
                             let o = make_out(i)?\n\
                             o.a ^ o.b\n\
                         }} catch {{\n\
             {extra_arm}\
                             AppErr.Nested {{ p }} => p.code.wrapping_add(19u64)\n\
                             AppErr.Empty => 99u64\n\
                         }}\n\
                         acc = compute_mix(acc, v)\n\
                     }}\n\
                     acc\n\
                 }}\n\
             }}\n"
        );

        // --- 4. src/main.blood ---
        // Never touched during mutations — exercises maximal stale-caller caching in both
        // `blood test` (`t_0`) and `blood run --dev incws.main` (`main()`)!
        let main_blood = "namespace incws\n\n\
             pub fn main() -> u8 {\n\
                 (eval_all() & 127u64).to_u8()\n\
             }\n\n\
             test \"t_0\" {\n\
                 assert eval_all() == 0u64\n\
             }\n"
            .to_string();

        vec![
            ("src/types.blood".to_string(), types_blood),
            ("src/helpers.blood".to_string(), helpers_blood),
            ("src/logic.blood".to_string(), logic_blood),
            ("src/main.blood".to_string(), main_blood),
        ]
    }
}

/// Generate a multi-step seeded AST-driven incremental compilation scenario with 16 mutation kinds.
pub fn generate_inc_ast_scenario(seed: u64, n_edits: usize) -> MultiFileScenario {
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x1C0A_5700_9E37_79B9u64);
    let mut st = IncPkgState {
        nested_err_wide: rng.gen_bool(0.35),
        nested_err_align32: rng.gen_bool(0.25),
        err_extra_variant: rng.gen_bool(0.3),
        out_val_wide: rng.gen_bool(0.35),
        cfg_reordered: rng.gen_bool(0.5),
        cfg_repr_c: rng.gen_bool(0.4),
        cfg_align32: rng.gen_bool(0.25),
        default_const_val: rng.gen_range(1..100),
        base_const_k: rng.gen_range(1..1000),
        trait_default_delta: rng.gen_range(1..50),
        layer_base_bias: rng.gen_range(1..50),
        layer_wrap_delegate: rng.gen_bool(0.5),
        helper_inline: rng.gen_bool(0.5),
        helper_wrap: rng.gen_bool(0.3),
        helper_delta: rng.gen_range(1..50),
        helper_requires: rng.gen_bool(0.4),
        mix_in_logic_file: rng.gen_bool(0.5),
        trigger_wide_err: rng.gen_bool(0.65),
    };

    let mut steps = Vec::with_capacity(n_edits + 1);
    steps.push(MultiFileStep {
        label: "init".to_string(),
        files: st.render_files(),
    });

    let mut labels = Vec::new();
    for step_i in 1..=n_edits {
        let lbl = match rng.gen_range(0..16) {
            0 => {
                st.nested_err_wide = !st.nested_err_wide;
                "grow_nested_err_payload"
            }
            1 => {
                st.nested_err_align32 = !st.nested_err_align32;
                "toggle_nested_err_align32"
            }
            2 => {
                st.err_extra_variant = !st.err_extra_variant;
                "toggle_err_variant"
            }
            3 => {
                st.out_val_wide = !st.out_val_wide;
                "grow_out_val_sret"
            }
            4 => {
                st.cfg_reordered = !st.cfg_reordered;
                "reorder_cfg_fields"
            }
            5 => {
                st.cfg_repr_c = !st.cfg_repr_c;
                "toggle_cfg_repr_c"
            }
            6 => {
                st.cfg_align32 = !st.cfg_align32;
                "toggle_cfg_align32"
            }
            7 => {
                st.default_const_val = st.default_const_val.wrapping_add(rng.gen_range(1..97));
                "edit_transitive_const_default"
            }
            8 => {
                st.base_const_k = st.base_const_k.wrapping_add(rng.gen_range(1..997));
                "edit_base_const"
            }
            9 => {
                st.trait_default_delta = st.trait_default_delta.wrapping_add(rng.gen_range(1..41));
                "edit_trait_default_body"
            }
            10 => {
                st.layer_base_bias = st.layer_base_bias.wrapping_add(rng.gen_range(1..31));
                "edit_layer_body"
            }
            11 => {
                st.layer_wrap_delegate = !st.layer_wrap_delegate;
                "toggle_layer_delegation"
            }
            12 => {
                st.helper_inline = !st.helper_inline;
                "toggle_helper_inline"
            }
            13 => {
                st.helper_wrap = !st.helper_wrap;
                "toggle_helper_overflow_wrap"
            }
            14 => {
                st.mix_in_logic_file = !st.mix_in_logic_file;
                "relocate_fn_across_files"
            }
            _ => {
                st.helper_requires = !st.helper_requires;
                st.trigger_wide_err = !st.trigger_wide_err;
                "toggle_requires_and_err_path"
            }
        };
        labels.push(lbl.to_string());
        steps.push(MultiFileStep {
            label: format!("step{step_i}_{lbl}"),
            files: st.render_files(),
        });
    }

    MultiFileScenario {
        seed,
        summary: labels.join("+"),
        steps,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_4file_scenario_with_untouched_main() {
        let sc = generate_inc_ast_scenario(1, 5);
        assert_eq!(sc.steps.len(), 6);
        assert_eq!(sc.steps[0].files.len(), 4);
        // `src/main.blood` must remain byte-identical across edits to maximize stale-caller testing!
        let m0 = &sc.steps[0].files[3].1;
        for step in &sc.steps[1..] {
            assert_eq!(&step.files[3].1, m0);
        }
    }
}
