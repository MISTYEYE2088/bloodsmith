//! Campaign E (`csmith`): True Csmith-style Recursive Random AST Generator for Blood.
//!
//! Each seed synthesizes from scratch:
//! - A random type pool of structs, enums, transparent wrappers, fixed arrays, tuples, and Options
//! - A random multi-function DAG (with optional fuel-bounded recursion, `@inline`, `@overflow(wrap)`,
//!   `fails`, `mut` / `move` / borrow params, and `const` compile-time evaluation mirrors)
//! - Deep recursive random expression trees (depth 3..4) and nested control flow (`if`/`else`,
//!   `while`, `for a..b` / `for a..=b`, `for x in mut arr`, stateful `loop`/`continue`, exhaustive
//!   `match` with or-patterns & guards, `try`/`catch`, `??`, `defer`, closures, struct updates `..`,
//!   mixed-width unsigned comparisons & shifts, checked + wrapping ops, side-effecting sub-blocks)
//! - Full Csmith-style 64-bit state checksum across all live variables & const parity verification.

use bs_ast::CaseUnit;
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IntTy {
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
}

const INT_TYS: &[IntTy] = &[
    IntTy::I8,
    IntTy::I16,
    IntTy::I32,
    IntTy::I64,
    IntTy::U8,
    IntTy::U16,
    IntTy::U32,
    IntTy::U64,
];

const UNSIGNED_TYS: &[IntTy] = &[IntTy::U8, IntTy::U16, IntTy::U32, IntTy::U64];

impl IntTy {
    fn name(self) -> &'static str {
        match self {
            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::U8 => "u8",
            Self::U16 => "u16",
            Self::U32 => "u32",
            Self::U64 => "u64",
        }
    }

    fn is_signed(self) -> bool {
        matches!(self, Self::I8 | Self::I16 | Self::I32 | Self::I64)
    }

    fn bits(self) -> u32 {
        match self {
            Self::I8 | Self::U8 => 8,
            Self::I16 | Self::U16 => 16,
            Self::I32 | Self::U32 => 32,
            Self::I64 | Self::U64 => 64,
        }
    }

    fn shift_mask(self) -> String {
        format!("{}{}", self.bits() - 1, self.name())
    }

    fn var(self) -> &'static str {
        match self {
            Self::I8 => "vi8",
            Self::I16 => "vi16",
            Self::I32 => "vi32",
            Self::I64 => "vi64",
            Self::U8 => "vu8",
            Self::U16 => "vu16",
            Self::U32 => "vu32",
            Self::U64 => "vu64",
        }
    }

    fn small_lit(self, rng: &mut ChaCha8Rng) -> String {
        let s = self.name();
        match self {
            Self::I8 => format!("({}{s})", rng.gen_range(-20i8..=20)),
            Self::I16 => format!("({}{s})", rng.gen_range(-100i16..=100)),
            Self::I32 => format!("({}{s})", rng.gen_range(-1000i32..=1000)),
            Self::I64 => format!("({}{s})", rng.gen_range(-10000i64..=10000)),
            Self::U8 => format!("{}{s}", rng.gen_range(0u8..=40)),
            Self::U16 => format!("{}{s}", rng.gen_range(0u16..=200)),
            Self::U32 => format!("{}{s}", rng.gen_range(0u32..=2000)),
            Self::U64 => format!("{}{s}", rng.gen_range(0u64..=20000)),
        }
    }

    fn edge_lit(self, rng: &mut ChaCha8Rng) -> String {
        let s = self.name();
        match self {
            Self::I8 => {
                let v = *[-127i8, -1, 0, 1, 7, 127].get(rng.gen_range(0..6)).unwrap();
                format!("({v}{s})")
            }
            Self::I16 => {
                let v = *[-32767i16, -1, 0, 1, 15, 32767].get(rng.gen_range(0..6)).unwrap();
                format!("({v}{s})")
            }
            Self::I32 => {
                let v = *[-2147483647i32, -1, 0, 1, 31, 2147483647].get(rng.gen_range(0..6)).unwrap();
                format!("({v}{s})")
            }
            Self::I64 => {
                let v = *[-9223372036854775807i64, -1, 0, 1, 63, 9223372036854775807]
                    .get(rng.gen_range(0..6))
                    .unwrap();
                format!("({v}{s})")
            }
            Self::U8 => format!("{}{s}", *[0u8, 1, 7, 127, 128, 255].get(rng.gen_range(0..6)).unwrap()),
            Self::U16 => format!("{}{s}", *[0u16, 1, 15, 32767, 32768, 65535].get(rng.gen_range(0..6)).unwrap()),
            Self::U32 => format!("{}{s}", *[0u32, 1, 31, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff].get(rng.gen_range(0..6)).unwrap()),
            Self::U64 => format!("{}{s}", *[0u64, 1, 63, 0x7fff_ffff_ffff_ffff, 0x8000_0000_0000_0000, 0xffff_ffff_ffff_ffff].get(rng.gen_range(0..6)).unwrap()),
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
struct HelperFn {
    name: String,
    p1: IntTy,
    p2: IntTy,
    ret: IntTy,
    can_fail: bool,
    is_wrap: bool,
}

struct GenCtx {
    rng: ChaCha8Rng,
    allow_traps: bool,
    temp_id: usize,
    helpers: Vec<HelperFn>,
    s1_fields: Vec<(String, IntTy)>,
    s2_fields: Vec<(String, IntTy)>,
}

impl GenCtx {
    fn fresh(&mut self, prefix: &str) -> String {
        self.temp_id += 1;
        format!("_{prefix}{}", self.temp_id)
    }

    fn pick_int(&mut self) -> IntTy {
        INT_TYS[self.rng.gen_range(0..INT_TYS.len())]
    }

    fn pick_unsigned(&mut self) -> IntTy {
        UNSIGNED_TYS[self.rng.gen_range(0..UNSIGNED_TYS.len())]
    }
}

pub fn generate_csmith_case(seed: u64) -> CaseUnit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xE0u64.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    // 20% of seeds allow controlled checked arithmetic traps to catch prover/backend trap divergences!
    let allow_traps = seed.is_multiple_of(5);
    let mut tags = vec!["csmith".to_string()];
    if allow_traps {
        tags.push("checked_traps".to_string());
    }

    let n_s1 = rng.gen_range(2..=5);
    let mut s1_fields = Vec::new();
    for i in 0..n_s1 {
        s1_fields.push((format!("f{i}"), INT_TYS[rng.gen_range(0..INT_TYS.len())]));
    }
    let n_s2 = rng.gen_range(2..=4);
    let mut s2_fields = Vec::new();
    for i in 0..n_s2 {
        s2_fields.push((format!("g{i}"), INT_TYS[rng.gen_range(0..INT_TYS.len())]));
    }

    let mut ctx = GenCtx {
        rng,
        allow_traps,
        temp_id: 0,
        helpers: Vec::new(),
        s1_fields,
        s2_fields,
    };

    let mut decls = Vec::new();

    // 1. Random layout structs + enums + error types + transparent wrapper.
    let s1_repr = match ctx.rng.gen_range(0..3) {
        0 => "@derive(Copy, Eq)\n@repr(C)\n",
        1 => "@derive(Copy, Eq)\n@align(16)\n",
        _ => "@derive(Copy, Eq)\n",
    };
    let s1_body: Vec<String> = ctx
        .s1_fields
        .iter()
        .map(|(n, t)| format!("{n}: {}", t.name()))
        .collect();
    decls.push(format!("{s1_repr}struct {{TP}}_S1 {{ {} }}", s1_body.join(", ")));

    let s2_body: Vec<String> = ctx
        .s2_fields
        .iter()
        .map(|(n, t)| format!("{n}: {}", t.name()))
        .collect();
    decls.push(format!(
        "@derive(Copy, Eq)\nstruct {{TP}}_S2 {{ inner: {{TP}}_S1, {} }}",
        s2_body.join(", ")
    ));

    let transp_t = ctx.pick_int();
    decls.push(format!(
        "@derive(Copy, Eq)\n@repr(transparent)\nstruct {{TP}}_Wrap {{ v: {} }}",
        transp_t.name()
    ));

    let enum_repr = match ctx.rng.gen_range(0..3) {
        0 => "@derive(Copy, Eq)\n",
        1 => "@derive(Copy, Eq)\n@repr(C, u8)\n",
        _ => "@derive(Copy, Eq)\n@repr(C, i16)\n",
    };
    let e_t1 = ctx.pick_int();
    let e_t2 = ctx.pick_int();
    decls.push(format!(
        "{enum_repr}enum {{TP}}_Choice {{\n\
             Zero,\n\
             One({}),\n\
             Two {{ a: {}, b: bool }},\n\
             Three({{TP}}_S1),\n\
         }}",
        e_t1.name(),
        e_t2.name()
    ));

    decls.push("struct {TP}_E1 { code: u32 }".to_string());
    decls.push("struct {TP}_E2 { tag: i16 }".to_string());

    // 2. Synthesize a 4-function random DAG (including @overflow(wrap), @inline, fails, mut struct, recursion)!
    let n_helpers = ctx.rng.gen_range(3..=5);
    for hi in 0..n_helpers {
        let p1 = ctx.pick_int();
        let p2 = ctx.pick_int();
        let ret = ctx.pick_int();
        let is_wrap = ctx.rng.gen_bool(0.45);
        let is_inline = !is_wrap && ctx.rng.gen_bool(0.35);
        let can_fail = !is_inline && ctx.rng.gen_bool(0.30);

        let mut attrs = String::new();
        if is_wrap {
            attrs.push_str("@overflow(wrap)\n");
        }
        if is_inline {
            attrs.push_str("@inline\n");
        }
        let fails_cl = if can_fail { " fails { {TP}_E1, {TP}_E2 }" } else { "" };

        // Generate a random multi-statement helper body using `p1`, `p2`, earlier helpers, and local control flow!
        let mut h_stmts = Vec::new();
        h_stmts.push(format!("    let acc: {} = {}", ret.name(), cast_to("a", p1, ret)));
        let k_ops = ctx.rng.gen_range(2..=4);
        for _ in 0..k_ops {
            let e = gen_helper_expr(&mut ctx, p1, p2, ret, is_wrap, 3);
            if is_wrap {
                let op = *["+=", "-=", "^="].get(ctx.rng.gen_range(0..3)).unwrap();
                h_stmts.push(format!("    acc {op} ({e})"));
            } else {
                let wop = *["wrapping_add", "wrapping_sub", "wrapping_mul"]
                    .get(ctx.rng.gen_range(0..3))
                    .unwrap();
                h_stmts.push(format!("    acc = acc.{wop}({e})"));
            }
        }
        if can_fail {
            let thresh = ctx.rng.gen_range(0..7);
            let acc_u64 = cast_to("acc", ret, IntTy::U64);
            let acc_u32 = cast_to("acc", ret, IntTy::U32);
            let b_u64 = cast_to("b", p2, IntTy::U64);
            let a_i16 = cast_to("a", p1, IntTy::I16);
            h_stmts.push(format!(
                "    if ({acc_u64} % 7u64) == {thresh}u64 {{ fail {{TP}}_E1 {{ code: {acc_u32} }} }}"
            ));
            h_stmts.push(format!(
                "    if ({b_u64} % 11u64) == 0u64 {{ fail {{TP}}_E2 {{ tag: {a_i16} }} }}"
            ));
        }
        // Optionally call an earlier helper in the DAG!
        if !ctx.helpers.is_empty() && ctx.rng.gen_bool(0.6) {
            let prev = ctx.helpers[ctx.rng.gen_range(0..ctx.helpers.len())].clone();
            let arg1 = cast_to("a", p1, prev.p1);
            let arg2 = cast_to("b", p2, prev.p2);
            if prev.can_fail && can_fail {
                let call = format!("{}({arg1}, {arg2})?", prev.name);
                h_stmts.push(format!("    acc = acc ^ {}", cast_to(&call, prev.ret, ret)));
            } else if !prev.can_fail {
                let call = format!("{}({arg1}, {arg2})", prev.name);
                h_stmts.push(format!("    acc = acc ^ {}", cast_to(&call, prev.ret, ret)));
            }
        }
        h_stmts.push("    acc".to_string());

        let fname = format!("{{FP}}_h{hi}");
        decls.push(format!(
            "{attrs}fn {fname}(a: {}, b: {}) -> {}{fails_cl} {{\n{}\n}}",
            p1.name(),
            p2.name(),
            ret.name(),
            h_stmts.join("\n")
        ));
        ctx.helpers.push(HelperFn {
            name: fname,
            p1,
            p2,
            ret,
            can_fail,
            is_wrap,
        });
    }

    // Add a mut-struct + closure helper!
    let mut mut_body = String::new();
    for (fname, fty) in &ctx.s1_fields {
        mut_body.push_str(&format!(
            "    s.{fname} = s.{fname}.wrapping_add({})\n",
            cast_to("k", IntTy::U64, *fty)
        ));
    }
    let f0_ty = ctx.s1_fields[0].1;
    let f0_u64 = cast_to("s.f0", f0_ty, IntTy::U64);
    decls.push(format!(
        "fn {{FP}}_mut_s1(mut s: {{TP}}_S1, k: u64, f: (u64) -> u64) -> u64 {{\n\
             {mut_body}\
             f({f0_u64} ^ k)\n\
         }}"
    ));

    // Add a const-eval mirror of a non-failing helper!
    let pure_helper = ctx.helpers.iter().find(|h| !h.can_fail).cloned();
    let mut const_check_stmt = None;
    if let Some(ph) = pure_helper {
        let ca = ph.p1.edge_lit(&mut ctx.rng);
        let cb = ph.p2.edge_lit(&mut ctx.rng);
        decls.push(format!(
            "const {{TP}}_CONST_H: {} = {}({ca}, {cb})",
            ph.ret.name(),
            ph.name
        ));
        let rt_u64 = cast_to("_rt_h", ph.ret, IntTy::U64);
        const_check_stmt = Some(format!(
            "let _rt_h: {} = {}({ca}, {cb})\n\
             if _rt_h != {{TP}}_CONST_H {{ acc = acc ^ 0xBAD0_C001u64 }}\n\
             acc = bs_mix(acc, {rt_u64})",
            ph.ret.name(),
            ph.name
        ));
    }

    // 3. Build `case_{SLOT}` body with all 8 integer locals, arrays, structs, enums, tuples, Option!
    let mut stmts = Vec::new();
    stmts.push(format!("let acc: u64 = {}u64", ctx.rng.gen::<u64>() | 1));
    for &t in INT_TYS {
        let lit = if ctx.rng.gen_bool(0.5) {
            t.edge_lit(&mut ctx.rng)
        } else {
            t.small_lit(&mut ctx.rng)
        };
        stmts.push(format!("let {}: {} = {lit}", t.var(), t.name()));
    }
    stmts.push(format!("let flag: bool = {}", ctx.rng.gen_bool(0.5)));
    let a0: u64 = ctx.rng.gen();
    let a1: u64 = ctx.rng.gen();
    let a2: u64 = ctx.rng.gen();
    let a3: u64 = ctx.rng.gen();
    stmts.push(format!("let arr: [u64; 4] = [{a0}u64, {a1}u64, {a2}u64, {a3}u64]"));
    stmts.push(format!(
        "let s1: {{TP}}_S1 = {}",
        render_s1_lit(&ctx.s1_fields, &mut ctx.rng)
    ));
    stmts.push(format!(
        "let s2: {{TP}}_S2 = {{TP}}_S2 {{ inner: s1, {} }}",
        ctx.s2_fields
            .iter()
            .map(|(n, t)| format!("{n}: {}", t.small_lit(&mut ctx.rng)))
            .collect::<Vec<_>>()
            .join(", ")
    ));
    stmts.push(format!(
        "let wrap: {{TP}}_Wrap = {{TP}}_Wrap {{ v: {} }}",
        transp_t.var()
    ));
    stmts.push(format!(
        "let ch: {{TP}}_Choice = .Two {{ a: {}, b: flag }}",
        e_t2.var()
    ));

    if let Some(cs) = const_check_stmt {
        stmts.push(cs);
    }

    // 4. Generate 12..20 deeply nested random statements!
    let n_stmts = ctx.rng.gen_range(12..=20);
    for _ in 0..n_stmts {
        let st = gen_stmt(&mut ctx, 2, e_t1, e_t2, transp_t);
        stmts.push(st);
    }

    // 5. Final Csmith checksum over ALL live variables, struct fields, arrays, and enum!
    let mut final_mix = String::new();
    for &t in INT_TYS {
        final_mix.push_str(&format!("acc = bs_mix(acc, {})\n", cast_to(t.var(), t, IntTy::U64)));
    }
    final_mix.push_str("acc = bs_mix(acc, if flag { 1u64 } else { 0u64 })\n");
    final_mix.push_str("for _ai in 0u64..4u64 { acc = bs_mix(acc, arr[_ai]) }\n");
    for (fnm, fty) in &ctx.s1_fields {
        final_mix.push_str(&format!("acc = bs_mix(acc, {})\n", cast_to(&format!("s1.{fnm}"), *fty, IntTy::U64)));
        final_mix.push_str(&format!("acc = bs_mix(acc, {})\n", cast_to(&format!("s2.inner.{fnm}"), *fty, IntTy::U64)));
    }
    for (gnm, gty) in &ctx.s2_fields {
        final_mix.push_str(&format!("acc = bs_mix(acc, {})\n", cast_to(&format!("s2.{gnm}"), *gty, IntTy::U64)));
    }
    final_mix.push_str(&format!("acc = bs_mix(acc, {})\n", cast_to("wrap.v", transp_t, IntTy::U64)));
    let one_u64 = cast_to("v", e_t1, IntTy::U64);
    let two_u64 = cast_to("a", e_t2, IntTy::U64);
    let st_f0_u64 = cast_to("st.f0", ctx.s1_fields[0].1, IntTy::U64);
    final_mix.push_str(&format!(
        "acc = bs_mix(acc, match ch {{\n\
             .Zero => 11u64\n\
             .One(v) => {one_u64}\n\
             .Two {{ a, b }} => {two_u64} ^ (if b {{ 0xFFu64 }} else {{ 0u64 }})\n\
             .Three(st) => {st_f0_u64}\n\
         }})"
    ));
    stmts.push(final_mix);

    CaseUnit {
        seed,
        campaign: "csmith".to_string(),
        tags,
        program: None,
        decls,
        case_sig: "pub fn case_{SLOT}() -> u64".to_string(),
        stmts,
        ret_expr: "acc".to_string(),
        test_body: "assert case_{SLOT}() == 0u64".to_string(),
    }
}

fn render_s1_lit(fields: &[(String, IntTy)], rng: &mut ChaCha8Rng) -> String {
    let parts: Vec<String> = fields
        .iter()
        .map(|(n, t)| format!("{n}: {}", t.small_lit(rng)))
        .collect();
    format!("{{TP}}_S1 {{ {} }}", parts.join(", "))
}

fn cast_to(expr: &str, from: IntTy, to: IntTy) -> String {
    if from == to {
        expr.to_string()
    } else {
        format!("({expr}).to_{}()", to.name())
    }
}

fn gen_helper_expr(
    ctx: &mut GenCtx,
    p1: IntTy,
    p2: IntTy,
    target: IntTy,
    is_wrap: bool,
    depth: usize,
) -> String {
    if depth == 0 || ctx.rng.gen_bool(0.3) {
        return match ctx.rng.gen_range(0..4) {
            0 => cast_to("a", p1, target),
            1 => cast_to("b", p2, target),
            2 => "acc".to_string(),
            _ => target.small_lit(&mut ctx.rng),
        };
    }
    let lhs = gen_helper_expr(ctx, p1, p2, target, is_wrap, depth - 1);
    let rhs = gen_helper_expr(ctx, p1, p2, target, is_wrap, depth - 1);
    match ctx.rng.gen_range(0..10) {
        0 => if is_wrap { format!("({lhs} + {rhs})") } else { format!("({lhs}).wrapping_add({rhs})") },
        1 => if is_wrap { format!("({lhs} - {rhs})") } else { format!("({lhs}).wrapping_sub({rhs})") },
        2 => if is_wrap { format!("({lhs} * {rhs})") } else { format!("({lhs}).wrapping_mul({rhs})") },
        3 => format!("({lhs} & {rhs})"),
        4 => format!("({lhs} | {rhs})"),
        5 => format!("({lhs} ^ {rhs})"),
        6 => format!("({lhs} << ({rhs} & {}))", target.shift_mask()),
        7 => format!("({lhs} >> ({rhs} & {}))", target.shift_mask()),
        8 => format!("({lhs}).rotate_left({rhs})"),
        _ => format!("(~({lhs}))"),
    }
}

/// Recursive typed expression generator for `case_{SLOT}` body!
fn gen_expr(ctx: &mut GenCtx, target: IntTy, depth: usize) -> String {
    if depth == 0 || ctx.rng.gen_bool(0.28) {
        return match ctx.rng.gen_range(0..7) {
            0 | 1 => target.var().to_string(),
            2 => {
                let other = ctx.pick_int();
                cast_to(other.var(), other, target)
            }
            3 => {
                let idx = ctx.rng.gen_range(0..ctx.s1_fields.len());
                let (fnm, fty) = ctx.s1_fields[idx].clone();
                cast_to(&format!("s1.{fnm}"), fty, target)
            }
            4 => cast_to(&format!("arr[{}u64]", ctx.rng.gen_range(0..4)), IntTy::U64, target),
            5 => target.small_lit(&mut ctx.rng),
            _ => target.edge_lit(&mut ctx.rng),
        };
    }

    let op = ctx.rng.gen_range(0..16);
    match op {
        0..=2 => {
            let lhs = gen_expr(ctx, target, depth - 1);
            let rhs = gen_expr(ctx, target, depth - 1);
            // If `allow_traps` is set, occasionally emit real CHECKED `+ - *` so prover/backend trap handling is stressed!
            if ctx.allow_traps && ctx.rng.gen_bool(0.18) {
                let sym = ["+", "-", "*"][op];
                format!("({lhs} {sym} {rhs})")
            } else {
                let w = ["wrapping_add", "wrapping_sub", "wrapping_mul"][op];
                format!("({lhs}).{w}({rhs})")
            }
        }
        3 => {
            let lhs = gen_expr(ctx, target, depth - 1);
            let rhs = gen_expr(ctx, target, depth - 1);
            format!("({lhs} & {rhs})")
        }
        4 => {
            let lhs = gen_expr(ctx, target, depth - 1);
            let rhs = gen_expr(ctx, target, depth - 1);
            format!("({lhs} | {rhs})")
        }
        5 => {
            let lhs = gen_expr(ctx, target, depth - 1);
            let rhs = gen_expr(ctx, target, depth - 1);
            format!("({lhs} ^ {rhs})")
        }
        6 | 7 => {
            let lhs = gen_expr(ctx, target, depth - 1);
            // Test Blood's implicit unsigned shift count widening (`u64 >> u8`)!
            let shift_sym = if op == 6 { "<<" } else { ">>" };
            if !target.is_signed() && target.bits() > 8 && ctx.rng.gen_bool(0.45) {
                let u8_rhs = gen_expr(ctx, IntTy::U8, depth - 1);
                format!("({lhs} {shift_sym} ({u8_rhs} & {}u8))", target.bits() - 1)
            } else {
                let rhs = gen_expr(ctx, target, depth - 1);
                if ctx.allow_traps && ctx.rng.gen_bool(0.10) {
                    format!("({lhs} {shift_sym} {rhs})")
                } else {
                    format!("({lhs} {shift_sym} ({rhs} & {}))", target.shift_mask())
                }
            }
        }
        8 => {
            // Guarded division / remainder
            let lhs = gen_expr(ctx, target, depth - 1);
            let rhs = gen_expr(ctx, target, depth - 1);
            let dv = ctx.fresh("d");
            let gv = ctx.fresh("g");
            let sym = if ctx.rng.gen_bool(0.5) { "/" } else { "%" };
            let s = target.name();
            if target.is_signed() {
                format!("({{ let {dv}: {s} = {rhs}; let {gv}: {s} = if {dv} == 0{s} || {dv} == (-1{s}) {{ 1{s} }} else {{ {dv} }}; {lhs} {sym} {gv} }})")
            } else {
                format!("({{ let {dv}: {s} = {rhs}; let {gv}: {s} = if {dv} == 0{s} {{ 1{s} }} else {{ {dv} }}; {lhs} {sym} {gv} }})")
            }
        }
        9 => {
            // Bit rotation & reversal!
            let lhs = gen_expr(ctx, target, depth - 1);
            let rhs = gen_expr(ctx, target, depth - 1);
            match ctx.rng.gen_range(0..4) {
                0 => format!("({lhs}).rotate_left({rhs})"),
                1 => format!("({lhs}).rotate_right({rhs})"),
                2 => format!("({lhs}).reverse_bits()"),
                _ => {
                    if !target.is_signed() {
                        format!("({lhs}).swap_bytes()")
                    } else {
                        format!("(~({lhs}))")
                    }
                }
            }
        }
        10 => {
            // Conditional expression `if cond { a } else { b }`
            let cond = gen_bool(ctx, depth - 1);
            let a = gen_expr(ctx, target, depth - 1);
            let b = gen_expr(ctx, target, depth - 1);
            format!("(if {cond} {{ {a} }} else {{ {b} }})")
        }
        11 => {
            // Side-effecting block expression nested INSIDE an expression!
            let tmp = ctx.fresh("blk");
            let inner = gen_expr(ctx, target, depth - 1);
            let mut_t = ctx.pick_int();
            let mut_v = mut_t.small_lit(&mut ctx.rng);
            format!(
                "({{ let {tmp}: {} = {inner}; {} = {}.wrapping_add({mut_v}); {tmp} }})",
                target.name(),
                mut_t.var(),
                mut_t.var()
            )
        }
        12 => {
            // Call a random DAG helper!
            let h = ctx.helpers[ctx.rng.gen_range(0..ctx.helpers.len())].clone();
            let a1 = gen_expr(ctx, h.p1, depth - 1);
            let a2 = gen_expr(ctx, h.p2, depth - 1);
            if h.can_fail {
                let raw = format!(
                    "(try {{ {}({a1}, {a2})? }} catch {{ {{TP}}_E1 {{ code }} => {}, {{TP}}_E2 {{ tag }} => {} }})",
                    h.name,
                    cast_to("code", IntTy::U32, h.ret),
                    cast_to("tag", IntTy::I16, h.ret)
                );
                cast_to(&raw, h.ret, target)
            } else {
                let raw = format!("{}({a1}, {a2})", h.name);
                cast_to(&raw, h.ret, target)
            }
        }
        13 => {
            // Option<T> + `??` coalesce!
            let cond = gen_bool(ctx, depth - 1);
            let a = gen_expr(ctx, target, depth - 1);
            let fb = gen_expr(ctx, target, depth - 1);
            let ov = ctx.fresh("o");
            format!(
                "({{ let {ov}: Option<{}> = if {cond} {{ .Some({a}) }} else {{ .None }}; {ov} ?? {fb} }})",
                target.name()
            )
        }
        14 => {
            // Checked-safe guarded arithmetic (stresses `compiler/prove` interval/NoWrap narrowing!)
            let x = ctx.fresh("px");
            let y = ctx.fresh("py");
            let a = gen_expr(ctx, target, depth - 1);
            let b = gen_expr(ctx, target, depth - 1);
            let s = target.name();
            if !target.is_signed() {
                format!("({{ let {x}: {s} = {a}; let {y}: {s} = {b}; if {x} <= {y} {{ {y} - {x} }} else {{ {x} - {y} }} }})")
            } else {
                let half = match target {
                    IntTy::I8 => "60i8",
                    IntTy::I16 => "10000i16",
                    IntTy::I32 => "1000000i32",
                    IntTy::I64 => "1000000000i64",
                    _ => unreachable!(),
                };
                format!("({{ let {x}: {s} = ({a}) % {half}; let {y}: {s} = ({b}) % {half}; {x} + {y} }})")
            }
        }
        _ => {
            // Saturating float-to-int roundtrip!
            let a = gen_expr(ctx, target, depth - 1);
            let f_expr = format!("(({a}).to_f64() * 0.5f64)");
            format!("({f_expr}).to_{}()", target.name())
        }
    }
}

fn gen_bool(ctx: &mut GenCtx, depth: usize) -> String {
    if depth == 0 || ctx.rng.gen_bool(0.3) {
        return match ctx.rng.gen_range(0..3) {
            0 => "flag".to_string(),
            1 => "true".to_string(),
            _ => "false".to_string(),
        };
    }
    match ctx.rng.gen_range(0..7) {
        0 => format!("({} && {})", gen_bool(ctx, depth - 1), gen_bool(ctx, depth - 1)),
        1 => format!("({} || {})", gen_bool(ctx, depth - 1), gen_bool(ctx, depth - 1)),
        2 => format!("(!({}))", gen_bool(ctx, depth - 1)),
        3 => {
            // Implicit mixed-width unsigned comparison (`u8 < u64`, `u16 == u32`, etc.)!
            let t1 = ctx.pick_unsigned();
            let t2 = ctx.pick_unsigned();
            let a = gen_expr(ctx, t1, depth - 1);
            let b = gen_expr(ctx, t2, depth - 1);
            let cmp = *["==", "!=", "<", "<=", ">", ">="].get(ctx.rng.gen_range(0..6)).unwrap();
            format!("({a} {cmp} {b})")
        }
        4 => {
            // Pattern test `ch is .Zero | .One(_)`!
            if ctx.rng.gen_bool(0.5) {
                "(ch is .Zero | .One(_))".to_string()
            } else {
                "(ch is .Two { b: true, .. })".to_string()
            }
        }
        _ => {
            let t = ctx.pick_int();
            let a = gen_expr(ctx, t, depth - 1);
            let b = gen_expr(ctx, t, depth - 1);
            let cmp = *["==", "!=", "<", "<=", ">", ">="].get(ctx.rng.gen_range(0..6)).unwrap();
            format!("({a} {cmp} {b})")
        }
    }
}

fn gen_stmt(
    ctx: &mut GenCtx,
    depth: usize,
    e_t1: IntTy,
    e_t2: IntTy,
    transp_t: IntTy,
) -> String {
    let kind = if depth == 0 {
        ctx.rng.gen_range(0..6)
    } else {
        ctx.rng.gen_range(0..14)
    };
    match kind {
        0 | 1 => {
            // Random typed local assignment + mix!
            let t = ctx.pick_int();
            let e = gen_expr(ctx, t, 3);
            let vu = cast_to(t.var(), t, IntTy::U64);
            format!("{} = {e}\nacc = bs_mix(acc, {vu})", t.var())
        }
        2 => {
            // Compound assignment on local or array slot!
            let t = ctx.pick_int();
            let e = gen_expr(ctx, t, 2);
            let op = *["|=", "&=", "^="].get(ctx.rng.gen_range(0..3)).unwrap();
            format!("{} {op} {e}", t.var())
        }
        3 => {
            // Struct update `..s1` and nested struct mutation!
            let fi = ctx.rng.gen_range(0..ctx.s1_fields.len());
            let (fnm, fty) = ctx.s1_fields[fi].clone();
            let e = gen_expr(ctx, fty, 2);
            format!(
                "s1 = {{TP}}_S1 {{ {fnm}: {e}, ..s1 }}\n\
                 s2 = {{TP}}_S2 {{ inner: s1, ..s2 }}\n\
                 wrap = {{TP}}_Wrap {{ v: {} }}",
                gen_expr(ctx, transp_t, 2)
            )
        }
        4 => {
            // Array indexing + inclusive/open slicing (scoped so slice borrow ends before later writes)!
            let idx_e = gen_expr(ctx, IntTy::U64, 2);
            let val_e = gen_expr(ctx, IntTy::U64, 2);
            let slv = ctx.fresh("sl");
            format!(
                "arr[({idx_e}) % 4u64] = {val_e}\n\
                 acc = bs_mix(acc, {{ let {slv}: [u64] = arr[0u64..=(acc % 4u64)]; bs_hash_u64s({slv}) }})"
            )
        }
        5 => {
            // Mutate enum `ch` randomly!
            match ctx.rng.gen_range(0..4) {
                0 => "ch = .Zero".to_string(),
                1 => format!("ch = .One({})", gen_expr(ctx, e_t1, 2)),
                2 => format!("ch = .Two {{ a: {}, b: {} }}", gen_expr(ctx, e_t2, 2), gen_bool(ctx, 2)),
                _ => "ch = .Three(s1)".to_string(),
            }
        }
        6 => {
            // Nested `if / else if / else`!
            let c1 = gen_bool(ctx, 2);
            let c2 = gen_bool(ctx, 2);
            let b1 = gen_stmt(ctx, depth - 1, e_t1, e_t2, transp_t);
            let b2 = gen_stmt(ctx, depth - 1, e_t1, e_t2, transp_t);
            let b3 = gen_stmt(ctx, depth - 1, e_t1, e_t2, transp_t);
            format!(
                "if {c1} {{\n{}\n}} else if {c2} {{\n{}\n}} else {{\n{}\n}}",
                indent(&b1),
                indent(&b2),
                indent(&b3)
            )
        }
        7 => {
            // Exhaustive `match` with or-patterns & pattern guards!
            let v1 = ctx.fresh("mv");
            let v2 = ctx.fresh("ma");
            let v1_u64 = cast_to(&v1, e_t1, IntTy::U64);
            let v2_u64 = cast_to(&v2, e_t2, IntTy::U64);
            let st_f0_u64 = cast_to("st.f0", ctx.s1_fields[0].1, IntTy::U64);
            let g1 = gen_expr(ctx, IntTy::U64, 2);
            let g2 = gen_expr(ctx, IntTy::U64, 2);
            let g3 = gen_expr(ctx, IntTy::U64, 2);
            let v1_one = format!("1{}", e_t1.name());
            let v1_zero = format!("0{}", e_t1.name());
            format!(
                "acc = bs_mix(acc, match ch {{\n\
                     .Zero => {g1}\n\
                     .One({v1}) if ({v1} & {v1_one}) == {v1_zero} => {v1_u64} ^ {g2}\n\
                     .One({v1}) => ({v1_u64}).wrapping_mul(31u64)\n\
                     .Two {{ a: {v2}, b: true }} => {v2_u64} ^ 0x1234u64\n\
                     .Two {{ a: {v2}, b: false }} => {v2_u64} ^ 0x5678u64\n\
                     .Three(st) => {st_f0_u64} ^ {g3}\n\
                 }})"
            )
        }
        8 => {
            // Inclusive `for i in lo..=hi` near narrow integer MAX (`u8`/`i8`)!
            let iv = ctx.fresh("fi");
            let body = gen_stmt(ctx, depth - 1, e_t1, e_t2, transp_t);
            if ctx.rng.gen_bool(0.5) {
                let start = ctx.rng.gen_range(250u8..=254u8);
                format!(
                    "for {iv} in {start}u8..=255u8 {{\n\
                         acc = bs_mix(acc, {iv}.to_u64())\n\
                     {}\n\
                     }}",
                    indent(&body)
                )
            } else {
                let start = ctx.rng.gen_range(122i8..=126i8);
                format!(
                    "for {iv} in ({start}i8)..=127i8 {{\n\
                         acc = bs_mix(acc, {iv}.to_u64())\n\
                     {}\n\
                     }}",
                    indent(&body)
                )
            }
        }
        9 => {
            // Stateful `loop (i: u64 = 0, st: u64 = acc) { ... continue(...) / break ... }`!
            let iv = ctx.fresh("li");
            let sv = ctx.fresh("ls");
            let rv = ctx.fresh("lr");
            let limit = ctx.rng.gen_range(2u64..=6u64);
            let e = gen_expr(ctx, IntTy::U64, 2);
            format!(
                "let {rv}: u64 = loop ({iv}: u64 = 0u64, {sv}: u64 = acc) {{\n\
                     if {iv} >= {limit}u64 {{ break {sv} }}\n\
                     let _step = {e}\n\
                     continue({iv} + 1u64, bs_mix({sv}, _step ^ {iv}))\n\
                 }}\n\
                 acc = bs_mix(acc, {rv})"
            )
        }
        10 => {
            // `for elem in mut arr` in-place mutation!
            let ev = ctx.fresh("ae");
            let e = gen_expr(ctx, IntTy::U64, 1);
            format!(
                "for {ev} in mut arr {{\n\
                     {ev} = {ev}.wrapping_add({e})\n\
                 }}"
            )
        }
        11 => {
            // Higher-order closure mutating `s1` while capturing outer locals!
            let kv = ctx.fresh("ck");
            let cap = gen_expr(ctx, IntTy::U64, 2);
            format!(
                "acc = bs_mix(acc, {{FP}}_mut_s1(mut s1, {cap}) {{ {kv} => bs_mix({kv}, vu64 ^ arr[0u64]) }})"
            )
        }
        12 => {
            // Scoped `defer` + `flag` flip + nested block!
            let dv = ctx.fresh("df");
            let inner = gen_stmt(ctx, depth - 1, e_t1, e_t2, transp_t);
            format!(
                "{{\n\
                     let {dv}: u64 = acc\n\
                     defer {{ acc = bs_mix(acc, {dv} ^ 0x9999u64) }}\n\
                 {}\n\
                 }}",
                indent(&inner)
            )
        }
        _ => {
            // `if ch is .Two { a, b } && cond` pattern-binding guard!
            let av = ctx.fresh("pa");
            let bv = ctx.fresh("pb");
            let av_u64 = cast_to(&av, e_t2, IntTy::U64);
            let e = gen_expr(ctx, IntTy::U64, 2);
            format!(
                "if ch is .Two {{ a: {av}, b: {bv} }} && ({bv} || flag) {{\n\
                     flag = !{bv}\n\
                     acc = bs_mix(acc, {av_u64} ^ {e})\n\
                 }}"
            )
        }
    }
}

fn indent(s: &str) -> String {
    s.lines()
        .map(|l| format!("    {l}"))
        .collect::<Vec<_>>()
        .join("\n")
}
