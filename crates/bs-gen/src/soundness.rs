//! Campaign A: Ownership Soundness Hunter (`std.Unsafe`-free).
//!
//! Combines two strategies:
//! 1. **Targeted GHSA-family probes**: multi-hop view laundering, dual-field slice aliasing,
//!    partial move + refill + unwind, `defer`/`errdefer`, `Arena` escape, stateful `layer`
//!    borrows, `@inline` closure aliasing, trait/impl dispatch, and `std.mem.{replace,swap,take}`.
//! 2. **Compositional Random Ownership CFG Generator**: synthesizes random helper functions
//!    (random binders `"" | "mut " | "move "`, `@inline`, `from { ... }`, closures, traits,
//!    `fails`) and random 6..14-statement control-flow bodies over real >23B heap `str`,
//!    `Vec<str>`, `Vec<u64>`, `Box<Pair>`, `Pair`, `ViewBox`, `DualStr`, `Option<view str>`,
//!    `Option<Pair>`, and `[str]` slices. Any program accepted by `blood check` is executed under
//!    ASan + guard-underflow + 0xDD heap scrub + VM differential checks.

use bs_ast::CaseUnit;
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Strategy {
    RandomCompositional,
    ViewLaundering,
    DualFieldAliasing,
    PartialMoveRefill,
    DeferAndFailUnwind,
    ArenaEscape,
    StatefulLayerBorrow,
    ContainerReborrowChurn,
    InlineClosureAliasing,
    TraitAndClosureMatrix,
}

pub fn generate_soundness_case(seed: u64) -> CaseUnit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x50u64.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    // 60% Compositional Random Ownership CFG (infinite search space!), 40% targeted deep probes.
    let strategy = if seed % 10 < 6 {
        Strategy::RandomCompositional
    } else {
        match (seed / 10) % 9 {
            0 => Strategy::ViewLaundering,
            1 => Strategy::DualFieldAliasing,
            2 => Strategy::PartialMoveRefill,
            3 => Strategy::DeferAndFailUnwind,
            4 => Strategy::ArenaEscape,
            5 => Strategy::StatefulLayerBorrow,
            6 => Strategy::ContainerReborrowChurn,
            7 => Strategy::InlineClosureAliasing,
            _ => Strategy::TraitAndClosureMatrix,
        }
    };

    if strategy == Strategy::RandomCompositional {
        return generate_compositional_own_case(&mut rng, seed);
    }

    let mut decls = clean_base_decls();
    let mut stmts = Vec::new();
    let mut tags = Vec::new();

    stmts.push(format!("let acc: u64 = {}u64", rng.gen::<u64>() | 1));
    stmts.push(format!(
        "let s0: str = bs_heap_str({}u64)",
        rng.gen_range(1u64..1000)
    ));
    stmts.push(format!(
        "let s1: str = bs_heap_str({}u64)",
        rng.gen_range(1001u64..2000)
    ));
    stmts.push("let vs: Vec<str> = [bs_heap_str(10u64), bs_heap_str(20u64), bs_heap_str(30u64), bs_heap_str(40u64)]".to_string());
    stmts.push("let ns: Vec<u64> = [11u64, 22u64, 33u64, 44u64, 55u64, 66u64]".to_string());
    stmts.push(
        "let pair: {TP}_Pair = {TP}_Pair { a: bs_heap_str(77u64), b: bs_heap_str(88u64) }"
            .to_string(),
    );
    stmts.push(format!("let cond: bool = {}", rng.gen_bool(0.5)));

    match strategy {
        Strategy::ViewLaundering => {
            emit_view_laundering(&mut rng, 0, &mut decls, &mut stmts, &mut tags)
        }
        Strategy::DualFieldAliasing => {
            emit_dual_field_aliasing(&mut rng, 0, &mut decls, &mut stmts, &mut tags)
        }
        Strategy::PartialMoveRefill => {
            emit_partial_move_refill(&mut rng, 0, &mut decls, &mut stmts, &mut tags)
        }
        Strategy::DeferAndFailUnwind => {
            emit_defer_fail_unwind(&mut rng, 0, &mut decls, &mut stmts, &mut tags)
        }
        Strategy::ArenaEscape => emit_arena_escape(&mut rng, 0, &mut decls, &mut stmts, &mut tags),
        Strategy::StatefulLayerBorrow => {
            emit_stateful_layer_borrow(&mut rng, 0, &mut decls, &mut stmts, &mut tags)
        }
        Strategy::ContainerReborrowChurn => {
            emit_container_reborrow_churn(&mut rng, 0, &mut decls, &mut stmts, &mut tags)
        }
        Strategy::InlineClosureAliasing => {
            emit_inline_closure_aliasing(&mut rng, 0, &mut decls, &mut stmts, &mut tags)
        }
        Strategy::TraitAndClosureMatrix => {
            emit_trait_closure_matrix(&mut rng, 0, &mut decls, &mut stmts, &mut tags)
        }
        Strategy::RandomCompositional => unreachable!(),
    }

    stmts.push("acc = bs_mix(acc, bs_churn(acc))".to_string());

    CaseUnit {
        seed,
        campaign: "soundness".to_string(),
        tags,
        program: None,
        decls,
        case_sig: "pub fn case_{SLOT}() -> u64".to_string(),
        stmts,
        ret_expr: "acc".to_string(),
        test_body: "assert case_{SLOT}() == 0u64".to_string(),
    }
}

/// 100% check-clean shared declarations used by all targeted soundness cases.
fn clean_base_decls() -> Vec<String> {
    vec![
        "struct {TP}_Pair { a: str, b: str }".to_string(),
        "struct {TP}_ViewBox { v: view str, tag: u64 }".to_string(),
        "struct {TP}_DualSlice { left: [u64], right: [u64] }".to_string(),
        "struct {TP}_DualStr { left: [str], right: [str] }".to_string(),
        "struct {TP}_Err { code: u64, msg: str }".to_string(),
        "enum {TP}_MaybeView { Empty, Held(view str), Both { x: view str, y: u64 } }".to_string(),
        "enum {TP}_Node { Leaf(str), Branch { label: str, next: Box<{TP}_Node> } }".to_string(),
        "fn {FP}_drop_str(move s: str) -> u64 { bs_hash_str(s) }".to_string(),
        "fn {FP}_drop_vec(move v: Vec<str>) -> u64 { bs_hash_strs(v.view_of()) }".to_string(),
        "fn {FP}_drop_pair(move p: {TP}_Pair) -> u64 { bs_mix(bs_hash_str(p.a), bs_hash_str(p.b)) }".to_string(),
        "fn {FP}_grow_vec(mut v: Vec<str>, tag: u64) {\n    let i: u64 = 0u64\n    while i < 48u64 {\n        v.push(bs_heap_str(tag.wrapping_add(i)))\n        i += 1u64\n    }\n}".to_string(),
        "fn {FP}_grow_u64s(mut v: Vec<u64>, tag: u64) {\n    let i: u64 = 0u64\n    while i < 64u64 {\n        v.push(tag.wrapping_add(i))\n        i += 1u64\n    }\n}".to_string(),
        "fn {FP}_id_generic<T>(move x: T) -> T { x }".to_string(),
        "fn {FP}_pick_str(a: str, b: str, take_a: bool) -> view str from { a, b } {\n    if take_a { a[0u64..24u64] } else { b[0u64..24u64] }\n}".to_string(),
        "fn {FP}_reborrow_slice(mut xs: [u64]) -> [u64] from { xs } { xs }".to_string(),
        "fn {FP}_ro_to_slice(xs: [u64]) -> [u64] from { xs } { xs }".to_string(),
        "fn {FP}_slice_first(xs: [str]) -> view str from { xs } { xs[0u64] }".to_string(),
    ]
}

// ---------------------------------------------------------------------------
// Compositional Random Ownership CFG Generator (infinite combinatorial space)
// ---------------------------------------------------------------------------

fn generate_compositional_own_case(rng: &mut ChaCha8Rng, seed: u64) -> CaseUnit {
    let mut decls = clean_base_decls();
    let mut tags = vec!["comp_own".to_string()];

    // Synthesize 2 random helper functions (`aux0`, `aux1`) with randomized binders,
    // `@inline`, `from { ... }`, return types, and bodies.
    let mut aux_sigs: Vec<(String, String, String, String)> = Vec::new();
    for hi in 0..2 {
        let inline_ann = if rng.gen_bool(0.45) { "@inline\n" } else { "" };
        let b1 = *["", "mut ", "move "].get(rng.gen_range(0..3)).unwrap();
        let b2 = *["", "mut ", "move "].get(rng.gen_range(0..3)).unwrap();
        let ret_ty = *["u64", "str", "view str", "{TP}_ViewBox"]
            .get(rng.gen_range(0..4))
            .unwrap();
        let from_clause = if ret_ty == "view str" || ret_ty == "{TP}_ViewBox" {
            match (b1 != "move ", b2 != "move ") {
                (true, true) => match rng.gen_range(0..3) {
                    0 => " from { a }",
                    1 => " from { b }",
                    _ => " from { a, b }",
                },
                (true, false) => " from { a }",
                (false, true) => " from { b }",
                (false, false) => "",
            }
        } else {
            ""
        };
        let body = gen_aux_body(rng, b1, b2, ret_ty);
        decls.push(format!(
            "{inline_ann}fn {{FP}}_aux{hi}({b1}a: str, {b2}b: str) -> {ret_ty}{from_clause} {{\n{body}\n}}"
        ));
        aux_sigs.push((
            format!("{{FP}}_aux{hi}"),
            b1.to_string(),
            b2.to_string(),
            ret_ty.to_string(),
        ));
    }

    // Synthesize a random higher-order helper (`ho`) that accepts a closure & a mut/borrow/move arg.
    let ho_inline = if rng.gen_bool(0.5) { "@inline\n" } else { "" };
    let ho_binder = *["", "mut ", "move "].get(rng.gen_range(0..3)).unwrap();
    let ho_body = match ho_binder {
        "mut " => "    x.push(\"-ho-grown-past-sso-limit-0123456789abcdef\")\n    let _ = bs_churn(13u64)\n    bs_mix(bs_hash_str(x), f(x.len()))",
        "move " => "    let h = {FP}_drop_str(move x)\n    let _ = bs_churn(14u64)\n    bs_mix(h, f(h))",
        _ => "    bs_mix(bs_hash_str(x), f(x.len()))",
    };
    decls.push(format!(
        "{ho_inline}fn {{FP}}_ho({ho_binder}x: str, f: (u64) -> u64) -> u64 {{\n{ho_body}\n}}"
    ));

    // Synthesize a random slice/vec helper (`slh`).
    let sl_mode = rng.gen_range(0..3);
    let sl_decl = match sl_mode {
        0 => "fn {FP}_slh(mut xs: [str], k: u64) -> view str from { xs } {\n    if xs.len() > 0u64 { xs[0u64] = bs_heap_str(k) }\n    xs[0u64][0u64..24u64]\n}",
        1 => "fn {FP}_slh(xs: [str], k: u64) -> view str from { xs } {\n    xs[k % xs.len()][0u64..24u64]\n}",
        _ => "fn {FP}_slh(mut xs: [str], k: u64) -> [str] from { xs } {\n    if xs.len() > 1u64 { std.mem.swap(mut xs[0u64], mut xs[1u64]) }\n    xs\n}",
    };
    decls.push(sl_decl.to_string());
    tags.push(format!("slm{sl_mode}"));

    let mut stmts = Vec::new();
    stmts.push(format!("let acc: u64 = {}u64", rng.gen::<u64>() | 1));
    stmts.push(format!(
        "let s0: str = bs_heap_str({}u64)",
        rng.gen_range(1u64..500)
    ));
    stmts.push(format!(
        "let s1: str = bs_heap_str({}u64)",
        rng.gen_range(501u64..1000)
    ));
    stmts.push("let vw: view str = s0[0u64..24u64]".to_string());
    stmts.push("let vb: {TP}_ViewBox = {TP}_ViewBox { v: s1[0u64..24u64], tag: 1u64 }".to_string());
    stmts.push("let ov: Option<view str> = .Some(s0[0u64..20u64])".to_string());
    stmts.push("let vs: Vec<str> = [bs_heap_str(10u64), bs_heap_str(20u64), bs_heap_str(30u64), bs_heap_str(40u64)]".to_string());
    stmts.push("let ns: Vec<u64> = [1u64, 2u64, 3u64, 4u64, 5u64, 6u64]".to_string());
    stmts.push(
        "let p: {TP}_Pair = {TP}_Pair { a: bs_heap_str(70u64), b: bs_heap_str(80u64) }".to_string(),
    );
    stmts.push("let bx: Box<{TP}_Pair> = Box.new({TP}_Pair { a: bs_heap_str(90u64), b: bs_heap_str(91u64) })".to_string());
    stmts.push(format!("let c0: bool = {}", rng.gen_bool(0.5)));
    stmts.push(format!("let c1: bool = {}", rng.gen_bool(0.5)));

    // Keep compositional bodies compact enough (5..10 stmts) that a solid fraction pass `blood check`
    // AND execute complex multi-step heap/view/drop interactions!
    let n_stmts = rng.gen_range(5..10);
    for k in 0..n_stmts {
        let st = gen_comp_stmt(rng, k, &aux_sigs, ho_binder, sl_mode);
        stmts.push(st);
    }

    // Read surviving values after heap churn so any hidden UAF/dangling view explodes!
    stmts.push("acc = bs_mix(acc, bs_churn(acc))".to_string());
    let tail_pick = rng.gen_range(0..5);
    let tail = match tail_pick {
        0 => "acc = bs_mix(acc, bs_hash_view(vw))",
        1 => "acc = bs_mix(acc, bs_hash_view(vb.v))",
        2 => "if ov is .Some(_fv) { acc = bs_mix(acc, bs_hash_view(_fv)) }",
        3 => "acc = bs_mix(acc, bs_hash_str(p.a) ^ bs_hash_str(p.b))",
        _ => "acc = bs_mix(acc, bs_hash_strs(vs.view_of()))",
    };
    stmts.push(tail.to_string());

    CaseUnit {
        seed,
        campaign: "soundness".to_string(),
        tags,
        program: None,
        decls,
        case_sig: "pub fn case_{SLOT}() -> u64".to_string(),
        stmts,
        ret_expr: "acc".to_string(),
        test_body: "assert case_{SLOT}() == 0u64".to_string(),
    }
}

fn gen_aux_body(rng: &mut ChaCha8Rng, b1: &str, b2: &str, ret_ty: &str) -> String {
    match ret_ty {
        "u64" => {
            let mut opts: Vec<&str> = vec![
                "    bs_mix(bs_hash_str(a), bs_hash_str(b))",
                "    let w: view str = a[0u64..20u64]\n    bs_mix(bs_hash_view(w), bs_hash_str(b))",
            ];
            if b1 == "mut " {
                opts.push(
                    "    a = bs_heap_str(301u64)\n    bs_mix(bs_hash_str(a), bs_hash_str(b))",
                );
                opts.push("    a.push(\"-aux-mut-0123456789abcdef\")\n    bs_mix(bs_hash_str(a), bs_hash_str(b))");
            }
            if b2 == "move " {
                opts.push("    let h = {FP}_drop_str(move b)\n    bs_mix(h, bs_hash_str(a))");
            }
            opts[rng.gen_range(0..opts.len())].to_string()
        }
        "str" => {
            let mut opts: Vec<&str> = vec![
                "    bs_heap_str(bs_hash_str(a) ^ bs_hash_str(b))",
                "    let t: str = a.clone()\n    t.push(b)\n    t",
            ];
            if b1 == "move " {
                opts.push("    a");
            }
            if b2 == "mut " {
                opts.push("    b.push(\"-ret-str-0123456789\")\n    bs_heap_str(b.len())");
            }
            opts[rng.gen_range(0..opts.len())].to_string()
        }
        "view str" => match (b1 != "move ", b2 != "move ") {
            (true, true) => {
                if rng.gen_bool(0.5) {
                    "    if a.len() >= b.len() { a[0u64..20u64] } else { b[0u64..20u64] }"
                        .to_string()
                } else {
                    "    a[0u64..20u64]".to_string()
                }
            }
            (true, false) => "    a[0u64..20u64]".to_string(),
            (false, true) => "    b[0u64..20u64]".to_string(),
            (false, false) => {
                "    let loc: str = bs_heap_str(444u64)\n    loc[0u64..20u64]".to_string()
            }
        },
        _ => {
            // `{TP}_ViewBox`
            if b1 != "move " {
                "    {TP}_ViewBox { v: a[0u64..20u64], tag: b.len() }".to_string()
            } else if b2 != "move " {
                "    {TP}_ViewBox { v: b[0u64..20u64], tag: a.len() }".to_string()
            } else {
                "    {TP}_ViewBox { v: a[0u64..20u64], tag: 0u64 }".to_string()
            }
        }
    }
}

fn gen_comp_stmt(
    rng: &mut ChaCha8Rng,
    k: usize,
    aux_sigs: &[(String, String, String, String)],
    ho_binder: &str,
    sl_mode: usize,
) -> String {
    let pick = rng.gen_range(0..26);
    let tag: u64 = rng.gen_range(100..9000);
    match pick {
        0 => format!("s0 = bs_heap_str({tag}u64)"),
        1 => format!("s1 = bs_heap_str({tag}u64)"),
        2 => "s0.push(\"-grow-past-cap-0123456789abcdef0123456789\")".to_string(),
        3 => "vw = s0[0u64..24u64]".to_string(),
        4 => "vw = s1[0u64..24u64]".to_string(),
        5 => "vw = p.a[0u64..24u64]".to_string(),
        6 => "vw = vs[0u64][0u64..24u64]".to_string(),
        7 => "vb = {TP}_ViewBox { v: vs[0u64][0u64..22u64], tag: acc }".to_string(),
        8 => "ov = vs.get_view(0u64)".to_string(),
        9 => format!("{{FP}}_grow_vec(mut vs, {tag}u64)"),
        10 => format!("vs[0u64] = bs_heap_str({tag}u64)"),
        11 => "acc = bs_mix(acc, bs_hash_view(vw))".to_string(),
        12 => "acc = bs_mix(acc, bs_hash_view(vb.v))".to_string(),
        13 => format!("if ov is .Some(_ov{k}) {{ acc = bs_mix(acc, bs_hash_view(_ov{k})) }}"),
        14 => format!("let _old{k} = std.mem.replace(mut p.a, bs_heap_str({tag}u64))\nacc = bs_mix(acc, {{FP}}_drop_str(move _old{k}))"),
        15 => "std.mem.swap(mut p.a, mut p.b)".to_string(),
        16 => format!("std.mem.swap(mut s0, mut s1)\ns1 = bs_heap_str({tag}u64)"),
        17 => format!(
            "if c0 {{\n    let _m{k} = {{FP}}_drop_str(move p.a)\n    acc = bs_mix(acc, _m{k})\n    p.a = bs_heap_str({tag}u64)\n}}"
        ),
        18 => format!(
            "if c1 {{\n    vw = {{FP}}_pick_str(s0, s1, c0)\n}} else {{\n    vb = {{TP}}_ViewBox {{ v: p.b[0u64..22u64], tag: {tag}u64 }}\n}}"
        ),
        19 => format!(
            "let _li{k}: u64 = 0u64\nwhile _li{k} < 3u64 {{\n    let _lv{k}: view str = vs[0u64][0u64..20u64]\n    acc = bs_mix(acc, bs_hash_view(_lv{k}))\n    vs.push(bs_heap_str({tag}u64 + _li{k}))\n    _li{k} += 1u64\n}}"
        ),
        20 => format!(
            "let _bpv{k}: view {{TP}}_Pair = bx.view()\nvw = _bpv{k}.a[0u64..22u64]\nif c0 {{ bx.set({{TP}}_Pair {{ a: bs_heap_str({tag}u64), b: bs_heap_str({tag}u64 + 1u64) }}) }}"
        ),
        21 => format!(
            "for _el{k} in mut vs {{\n    _el{k}.push(\"-loop-mut-0123456789abcdef\")\n}}"
        ),
        22 => {
            // Call one of the randomized `aux` helpers!
            let (name, b1, b2, ret) = &aux_sigs[rng.gen_range(0..aux_sigs.len())];
            let str_pool = ["s0", "s1", "p.a", "p.b"];
            let a1_raw = str_pool[rng.gen_range(0..str_pool.len())];
            let a2_raw = str_pool[rng.gen_range(0..str_pool.len())];
            let a1 = format_binder_arg(b1, a1_raw, tag);
            let a2 = format_binder_arg(b2, a2_raw, tag + 1);
            let call = format!("{name}({a1}, {a2})");
            match ret.as_str() {
                "u64" => format!("acc = bs_mix(acc, {call})"),
                "str" => format!("s1 = {call}"),
                "view str" => format!("vw = {call}"),
                _ => format!("vb = {call}"),
            }
        }
        23 => {
            // Call higher-order closure helper `ho`!
            let arg_raw = *["s0", "s1", "p.a"].get(rng.gen_range(0..3)).unwrap();
            let arg = format_binder_arg(ho_binder, arg_raw, tag);
            let body = match rng.gen_range(0..3) {
                0 => "n => bs_mix(n, bs_hash_view(vw))",
                1 => "n => bs_mix(n, bs_hash_str(s0))",
                _ => "n => bs_mix(n, bs_hash_view(vb.v))",
            };
            format!("acc = bs_mix(acc, {{FP}}_ho({arg}) {{ {body} }})")
        }
        24 => {
            // Call slice helper `slh`!
            if sl_mode == 0 {
                format!("let _ms{k}: [str] = vs.items.slice_mut(0u64, 2u64)\nvw = {{FP}}_slh(mut _ms{k}, {tag}u64)")
            } else if sl_mode == 1 {
                format!("vw = {{FP}}_slh(vs.view_of(), {tag}u64)")
            } else {
                format!("let _ms{k}: [str] = vs.items.slice_mut(0u64, 2u64)\nlet _r{k}: [str] = {{FP}}_slh(mut _ms{k}, {tag}u64)\nacc = bs_mix(acc, bs_hash_strs(_r{k}))")
            }
        }
        _ => {
            // `defer` inside a nested block interacting with views/owners!
            format!(
                "{{\n    let _ds{k}: str = bs_heap_str({tag}u64)\n    let _dv{k}: view str = _ds{k}[0u64..22u64]\n    defer {{ acc = bs_mix(acc, bs_hash_view(_dv{k})) }}\n    if c0 {{ _ds{k}.push(\"-defer-grow-0123456789abcdef\") }}\n}}"
            )
        }
    }
}

fn format_binder_arg(binder: &str, name: &str, tag: u64) -> String {
    match binder {
        "mut " => format!("mut {name}"),
        "move " => {
            // Sometimes move a fresh heap str so the variable stays alive; sometimes move the real local!
            if tag.is_multiple_of(2) {
                format!("bs_heap_str({tag}u64)")
            } else {
                format!("move {name}")
            }
        }
        _ => name.to_string(),
    }
}

// ---------------------------------------------------------------------------
// Targeted GHSA-Family Deep Soundness Scenarios
// ---------------------------------------------------------------------------

fn emit_view_laundering(
    rng: &mut ChaCha8Rng,
    idx: usize,
    decls: &mut Vec<String>,
    stmts: &mut Vec<String>,
    tags: &mut Vec<String>,
) {
    let variant = rng.gen_range(0..8);
    tags.push(format!("view_launder_v{variant}"));
    let p = format!("vl{idx}");
    match variant {
        0 => {
            // Multi-hop: wrap view in struct, pass struct through generic `id_generic`, grow vec, read!
            stmts.push(format!(
                "let {p}_vb = {{FP}}_id_generic<{{TP}}_ViewBox>({{TP}}_ViewBox {{ v: vs[0u64][0u64..28u64], tag: 1u64 }})\n\
                 {{FP}}_grow_vec(mut vs, 500u64)\n\
                 acc = bs_mix(acc, bs_churn(11u64))\n\
                 acc = bs_mix(acc, bs_hash_view({p}_vb.v))"
            ));
        }
        1 => {
            // Launder `Option<view str>` through `id_generic`, then `s0.push(...)` past capacity!
            stmts.push(format!(
                "let {p}_opt: Option<view str> = {{FP}}_id_generic<Option<view str>>(.Some(s0[0u64..28u64]))\n\
                 s0.push(\"-extended-past-capacity-0123456789abcdef0123456789\")\n\
                 acc = bs_mix(acc, bs_churn(22u64))\n\
                 if {p}_opt is .Some({p}_v) {{ acc = bs_mix(acc, bs_hash_view({p}_v)) }}"
            ));
        }
        2 => {
            // Store view of loop-local string inside outer enum across loop iterations!
            stmts.push(format!(
                "let {p}_m: {{TP}}_MaybeView = .Empty\n\
                 let {p}_k: u64 = 0u64\n\
                 while {p}_k < 3u64 {{\n\
                     let {p}_loc: str = bs_heap_str(300u64 + {p}_k)\n\
                     if {p}_k == 1u64 {{ {p}_m = .Held({p}_loc[0u64..28u64]) }}\n\
                     {p}_k += 1u64\n\
                 }}\n\
                 acc = bs_mix(acc, bs_churn(33u64))\n\
                 match {p}_m {{\n\
                     .Empty => ()\n\
                     .Held({p}_v) => {{ acc = bs_mix(acc, bs_hash_view({p}_v)) }}\n\
                     .Both {{ x, y }} => {{ acc = bs_mix(acc, bs_hash_view(x) ^ y) }}\n\
                 }}"
            ));
        }
        3 => {
            // Launder `view str` via `Vec<view str>` pushed inside a nested block!
            stmts.push(format!(
                "let {p}_views: Vec<view str> = []\n\
                 {{\n\
                     let {p}_tmp: str = bs_heap_str(404u64)\n\
                     {p}_views.push({p}_tmp[0u64..26u64])\n\
                 }}\n\
                 acc = bs_mix(acc, bs_churn(44u64))\n\
                 if {p}_views.len() > 0u64 {{ acc = bs_mix(acc, bs_hash_view({p}_views[0u64])) }}"
            ));
        }
        4 => {
            // Passing slice through read-only helper + `id_generic`, then trying to mutate it!
            decls.push(format!(
                "fn {{FP}}_{p}_mut_write(mut xs: [u64], v: u64) -> u64 {{\n\
                     if xs.len() > 0u64 {{ xs[0u64] = v }}\n\
                     bs_hash_u64s(xs)\n\
                 }}"
            ));
            stmts.push(format!(
                "let {p}_sl: [u64] = {{FP}}_id_generic<[u64]>({{FP}}_ro_to_slice(ns.view_of()))\n\
                 {{FP}}_grow_u64s(mut ns, 777u64)\n\
                 acc = bs_mix(acc, bs_churn(66u64))\n\
                 acc = bs_mix(acc, {{FP}}_{p}_mut_write(mut {p}_sl, 0xCAFEu64))\n\
                 acc = bs_mix(acc, bs_hash_u64s({p}_sl))"
            ));
        }
        5 => {
            // Launder slice via tuple returned from helper, then `std.mem.take` on field!
            decls.push(format!(
                "fn {{FP}}_{p}_tup(p: {{TP}}_Pair) -> (view str, u64) from {{ p }} {{\n\
                     (p.a[0u64..26u64], p.b.len())\n\
                 }}"
            ));
            stmts.push(format!(
                "let ({p}_v, {p}_n) = {{FP}}_{p}_tup(pair)\n\
                 let _taken = std.mem.take(mut pair.a)\n\
                 acc = bs_mix(acc, {{FP}}_drop_str(move _taken))\n\
                 acc = bs_mix(acc, bs_churn(88u64))\n\
                 acc = bs_mix(acc, bs_hash_view({p}_v) ^ {p}_n)"
            ));
        }
        6 => {
            // `Box<Pair>` view + `Box.set` replacement!
            stmts.push(format!(
                "let {p}_bp: Box<{{TP}}_Pair> = Box.new({{TP}}_Pair {{ a: bs_heap_str(123u64), b: bs_heap_str(456u64) }})\n\
                 let {p}_vp: view {{TP}}_Pair = {p}_bp.view()\n\
                 let {p}_va: view str = {p}_vp.a[0u64..24u64]\n\
                 {p}_bp.set({{TP}}_Pair {{ a: bs_heap_str(789u64), b: bs_heap_str(987u64) }})\n\
                 acc = bs_mix(acc, bs_churn(99u64))\n\
                 acc = bs_mix(acc, bs_hash_view({p}_va))"
            ));
        }
        _ => {
            // `Option<view str>` extracted via `??` / `unwrap_or` after moving owner!
            stmts.push(format!(
                "let {p}_fallback: str = bs_heap_str(900u64)\n\
                 let {p}_ov: Option<view str> = if cond {{ .Some(s0[0u64..24u64]) }} else {{ .None }}\n\
                 let {p}_v: view str = {p}_ov ?? {p}_fallback[0u64..24u64]\n\
                 s0 = bs_heap_str(901u64)\n\
                 acc = bs_mix(acc, bs_churn(101u64))\n\
                 acc = bs_mix(acc, bs_hash_view({p}_v))"
            ));
        }
    }
}

fn emit_dual_field_aliasing(
    rng: &mut ChaCha8Rng,
    idx: usize,
    decls: &mut Vec<String>,
    stmts: &mut Vec<String>,
    tags: &mut Vec<String>,
) {
    let variant = rng.gen_range(0..5);
    tags.push(format!("dual_alias_v{variant}"));
    let p = format!("da{idx}");
    match variant {
        0 => {
            // Generic pair struct holding two slices of the SAME `Vec<str>`!
            decls.push(format!(
                "struct {{TP}}_{p}_GenPair<A, B> {{ first: A, second: B }}\n\
                 fn {{FP}}_{p}_use(mut g: {{TP}}_{p}_GenPair<[str], [str]>) -> u64 {{\n\
                     let v: view str = g.second[0u64][0u64..24u64]\n\
                     g.first[0u64] = bs_heap_str(9999u64)\n\
                     let _ = bs_churn(111u64)\n\
                     bs_hash_view(v)\n\
                 }}"
            ));
            stmts.push(format!(
                "let {p}_sl: [str] = vs.items.slice_mut(0u64, 3u64)\n\
                 let {p}_g = {{TP}}_{p}_GenPair<[str], [str]> {{ first: {p}_sl, second: {p}_sl }}\n\
                 acc = bs_mix(acc, {{FP}}_{p}_use(mut {p}_g))"
            ));
        }
        1 => {
            // Tuple `(sl, sl)` destructured/indexed and passed to `(mut [str], [str])`.
            decls.push(format!(
                "fn {{FP}}_{p}_two(mut a: [str], b: [str]) -> u64 {{\n\
                     let w: view str = b[0u64][0u64..24u64]\n\
                     a[0u64] = bs_heap_str(7777u64)\n\
                     let _ = bs_churn(222u64)\n\
                     bs_hash_view(w)\n\
                 }}"
            ));
            stmts.push(format!(
                "let {p}_sl: [str] = vs.items.slice_mut(0u64, 2u64)\n\
                 let {p}_t = ({p}_sl, {p}_sl)\n\
                 acc = bs_mix(acc, {{FP}}_{p}_two(mut {p}_t.0, {p}_t.1))"
            ));
        }
        2 => {
            // Array of 2 slices `[sl, sl]` indexed at `[0]` and `[1]`!
            decls.push(format!(
                "fn {{FP}}_{p}_two(mut a: [str], b: [str]) -> u64 {{\n\
                     let w: view str = b[0u64][0u64..24u64]\n\
                     a[0u64] = bs_heap_str(8888u64)\n\
                     let _ = bs_churn(223u64)\n\
                     bs_hash_view(w)\n\
                 }}"
            ));
            stmts.push(format!(
                "let {p}_sl: [str] = vs.items.slice_mut(0u64, 2u64)\n\
                 let {p}_arr: [[str]; 2] = [{p}_sl, {p}_sl]\n\
                 acc = bs_mix(acc, {{FP}}_{p}_two(mut {p}_arr[0u64], {p}_arr[1u64]))"
            ));
        }
        3 => {
            // `Vec<[str]>` holding two copies of the same slice!
            decls.push(format!(
                "fn {{FP}}_{p}_two(mut a: [str], b: [str]) -> u64 {{\n\
                     let w: view str = b[0u64][0u64..24u64]\n\
                     a[0u64] = bs_heap_str(8889u64)\n\
                     let _ = bs_churn(224u64)\n\
                     bs_hash_view(w)\n\
                 }}"
            ));
            stmts.push(format!(
                "let {p}_sl: [str] = vs.items.slice_mut(0u64, 2u64)\n\
                 let {p}_v: Vec<[str]> = [{p}_sl, {p}_sl]\n\
                 acc = bs_mix(acc, {{FP}}_{p}_two(mut {p}_v[0u64], {p}_v[1u64]))"
            ));
        }
        _ => {
            // Rebind slice across `if` branch and mutate both potential backing owners.
            stmts.push(format!(
                "let {p}_other: Vec<str> = [bs_heap_str(1u64), bs_heap_str(2u64)]\n\
                 let {p}_sl: [str] = if cond {{ vs.items.slice_mut(0u64, 2u64) }} else {{ {p}_other.items.slice_mut(0u64, 2u64) }}\n\
                 {{FP}}_grow_vec(mut vs, 5555u64)\n\
                 {{FP}}_grow_vec(mut {p}_other, 6666u64)\n\
                 acc = bs_mix(acc, bs_churn(555u64))\n\
                 acc = bs_mix(acc, bs_hash_strs({p}_sl))"
            ));
        }
    }
}

fn emit_partial_move_refill(
    rng: &mut ChaCha8Rng,
    idx: usize,
    decls: &mut Vec<String>,
    stmts: &mut Vec<String>,
    tags: &mut Vec<String>,
) {
    let variant = rng.gen_range(0..5);
    tags.push(format!("partial_move_v{variant}"));
    let p = format!("pm{idx}");
    match variant {
        0 => {
            // Partial move inside `if`, refill only one arm, then struct update `..pair`!
            stmts.push(format!(
                "if cond {{ acc = bs_mix(acc, {{FP}}_drop_str(move pair.a)) }}\n\
                 let {p}_p2 = {{TP}}_Pair {{ b: bs_heap_str(1313u64), ..pair }}\n\
                 acc = bs_mix(acc, {{FP}}_drop_pair(move {p}_p2))"
            ));
        }
        1 => {
            // Stateful `loop` moving and conditionally refilling `pair.a` across iterations!
            stmts.push(format!(
                "let {p}_res: u64 = loop (i: u64 = 0u64, h: u64 = acc) {{\n\
                     if i >= 3u64 {{ break h }}\n\
                     let got = {{FP}}_drop_str(move pair.a)\n\
                     if i < 2u64 {{ pair.a = bs_heap_str(1400u64 + i) }}\n\
                     continue(i + 1u64, bs_mix(h, got))\n\
                 }}\n\
                 acc = bs_mix(acc, {p}_res)"
            ));
        }
        2 => {
            // `match move` on `Option<Pair>` extracting field `a` while dropping `b`.
            stmts.push(format!(
                "let {p}_opt: Option<{{TP}}_Pair> = .Some({{TP}}_Pair {{ a: bs_heap_str(21u64), b: bs_heap_str(22u64) }})\n\
                 let {p}_got: str = match move {p}_opt {{\n\
                     .Some({p}_x) => {p}_x.a\n\
                     .None => bs_heap_str(23u64)\n\
                 }}\n\
                 acc = bs_mix(acc, bs_hash_str({p}_got))"
            ));
        }
        3 => {
            // Recursive enum (`Node` with `Box<Node>`) `match move` + `Box.into_inner(move next)`!
            stmts.push(format!(
                "let {p}_n: {{TP}}_Node = .Branch {{\n\
                     label: bs_heap_str(301u64),\n\
                     next: Box.new({{TP}}_Node.Leaf(bs_heap_str(302u64))),\n\
                 }}\n\
                 match move {p}_n {{\n\
                     .Leaf({p}_s) => {{ acc = bs_mix(acc, bs_hash_str({p}_s)) }}\n\
                     .Branch {{ label, next }} => {{\n\
                         acc = bs_mix(acc, bs_hash_str(label))\n\
                         let {p}_inner = Box.into_inner(move next)\n\
                         match move {p}_inner {{\n\
                             .Leaf({p}_s2) => {{ acc = bs_mix(acc, bs_hash_str({p}_s2)) }}\n\
                             .Branch {{ label: {p}_l2, .. }} => {{ acc = bs_mix(acc, bs_hash_str({p}_l2)) }}\n\
                         }}\n\
                     }}\n\
                 }}"
            ));
        }
        _ => {
            // `let .Some(p) = o else { fail ... }` + `if move o is .Some(p)`!
            decls.push(format!(
                "fn {{FP}}_{p}_check(move o: Option<{{TP}}_Pair>, flag: bool) -> u64 fails {{ {{TP}}_Err }} {{\n\
                     if flag {{\n\
                         let .Some(p) = o else {{ fail {{TP}}_Err {{ code: 1u64, msg: bs_heap_str(1u64) }} }}\n\
                         return {{FP}}_drop_pair(move p)\n\
                     }}\n\
                     if move o is .Some(p) {{ {{FP}}_drop_pair(move p) }} else {{ 7u64 }}\n\
                 }}"
            ));
            stmts.push(format!(
                "let {p}_o: Option<{{TP}}_Pair> = .Some({{TP}}_Pair {{ a: bs_heap_str(51u64), b: bs_heap_str(52u64) }})\n\
                 acc = bs_mix(acc, try {{ {{FP}}_{p}_check(move {p}_o, cond)? }} catch {{ {{TP}}_Err {{ code, msg }} => code ^ bs_hash_str(msg) }})"
            ));
        }
    }
}

fn emit_defer_fail_unwind(
    rng: &mut ChaCha8Rng,
    idx: usize,
    decls: &mut Vec<String>,
    stmts: &mut Vec<String>,
    tags: &mut Vec<String>,
) {
    let variant = rng.gen_range(0..3);
    tags.push(format!("defer_unwind_v{variant}"));
    let p = format!("df{idx}");
    match variant {
        0 => {
            // `defer` reads view while body grows/replaces backing string before early return / fail!
            decls.push(format!(
                "fn {{FP}}_{p}_fn(flag: bool) -> u64 fails {{ {{TP}}_Err }} {{\n\
                     let acc: u64 = 1u64\n\
                     let loc: str = bs_heap_str(707u64)\n\
                     let vw: view str = loc[0u64..26u64]\n\
                     defer {{ acc = bs_mix(acc, bs_hash_view(vw)) }}\n\
                     loc.push(\"-grown-beyond-initial-heap-alloc-0123456789abcdef\")\n\
                     let _ = bs_churn(700u64)\n\
                     if flag {{ fail {{TP}}_Err {{ code: 9u64, msg: bs_heap_str(9u64) }} }}\n\
                     acc\n\
                 }}"
            ));
            stmts.push(format!(
                "acc = bs_mix(acc, try {{ {{FP}}_{p}_fn(cond)? }} catch {{ {{TP}}_Err {{ code, msg }} => code ^ bs_hash_str(msg) }})"
            ));
        }
        1 => {
            // `defer` inside a loop with `break` and `vs` reallocation.
            stmts.push(format!(
                "let {p}_acc: u64 = 0u64\n\
                 let {p}_i: u64 = 0u64\n\
                 while {p}_i < 3u64 {{\n\
                     let {p}_v: view str = vs[0u64][0u64..24u64]\n\
                     defer {{ {p}_acc = bs_mix({p}_acc, bs_hash_view({p}_v)) }}\n\
                     {{FP}}_grow_vec(mut vs, 800u64 + {p}_i)\n\
                     if {p}_i == 1u64 {{ break }}\n\
                     {p}_i += 1u64\n\
                 }}\n\
                 acc = bs_mix(acc, {p}_acc)"
            ));
        }
        _ => {
            // `errdefer` + `defer` LIFO ordering when `?` triggers!
            decls.push(format!(
                "fn {{FP}}_{p}_boom() -> u64 fails {{ {{TP}}_Err }} {{\n\
                     fail {{TP}}_Err {{ code: 5u64, msg: bs_heap_str(5u64) }}\n\
                 }}\n\
                 fn {{FP}}_{p}_run() -> u64 fails {{ {{TP}}_Err }} {{\n\
                     let s: str = bs_heap_str(909u64)\n\
                     let r: u64 = 0u64\n\
                     defer {{ r = bs_mix(r, bs_hash_str(s)) }}\n\
                     errdefer {{ r = bs_mix(r, {{FP}}_drop_str(move s)) }}\n\
                     let _ = {{FP}}_{p}_boom()?\n\
                     r\n\
                 }}"
            ));
            stmts.push(format!(
                "acc = bs_mix(acc, try {{ {{FP}}_{p}_run()? }} catch {{ {{TP}}_Err {{ code, msg }} => code ^ bs_hash_str(msg) }})"
            ));
        }
    }
}

fn emit_arena_escape(
    rng: &mut ChaCha8Rng,
    idx: usize,
    decls: &mut Vec<String>,
    stmts: &mut Vec<String>,
    tags: &mut Vec<String>,
) {
    let variant = rng.gen_range(0..4);
    tags.push(format!("arena_escape_v{variant}"));
    let p = format!("ar{idx}");
    match variant {
        0 => {
            stmts.push(format!(
                "let {p}_esc: Option<[u64]> = .None\n\
                 provide {{ std.mem.Arena }} {{\n\
                     let {p}_a: [u64] = std.slice.new<u64>(16u64, 0x1234_5678u64)\n\
                     {p}_esc = .Some({p}_a)\n\
                 }}\n\
                 acc = bs_mix(acc, bs_churn(801u64))\n\
                 if {p}_esc is .Some({p}_sl) {{ acc = bs_mix(acc, bs_hash_u64s({p}_sl)) }}"
            ));
        }
        1 => {
            stmts.push(format!(
                "let {p}_d: {{TP}}_DualSlice = provide {{ std.mem.Arena }} {{\n\
                     let {p}_a: [u64] = std.slice.new<u64>(8u64, 42u64)\n\
                     {{FP}}_id_generic<{{TP}}_DualSlice>({{TP}}_DualSlice {{ left: {p}_a, right: {p}_a }})\n\
                 }}\n\
                 acc = bs_mix(acc, bs_churn(802u64))\n\
                 acc = bs_mix(acc, bs_hash_u64s({p}_d.left))"
            ));
        }
        2 => {
            decls.push(format!(
                "struct {{TP}}_{p}_ArenaErr {{ sl: [u64] }}\n\
                 fn {{FP}}_{p}_throw() -> u64 fails {{ {{TP}}_{p}_ArenaErr }} {{\n\
                     provide {{ std.mem.Arena }} {{\n\
                         let a: [u64] = std.slice.new<u64>(8u64, 77u64)\n\
                         fail {{TP}}_{p}_ArenaErr {{ sl: a }}\n\
                     }}\n\
                 }}"
            ));
            stmts.push(format!(
                "acc = bs_mix(acc, try {{ {{FP}}_{p}_throw()? }} catch {{ {{TP}}_{p}_ArenaErr {{ sl }} => bs_hash_u64s(sl) }})"
            ));
        }
        _ => {
            decls.push(format!("@inline fn {{FP}}_{p}_run(f: () -> ()) {{ f() }}"));
            stmts.push(format!(
                "let {p}_saved: [u64] = ns.view_of()\n\
                 provide {{ std.mem.Arena }} {{\n\
                     let {p}_a: [u64] = std.slice.new<u64>(16u64, 99u64)\n\
                     {{FP}}_{p}_run() {{ {p}_saved = {p}_a }}\n\
                 }}\n\
                 acc = bs_mix(acc, bs_churn(803u64))\n\
                 acc = bs_mix(acc, bs_hash_u64s({p}_saved))"
            ));
        }
    }
}

fn emit_stateful_layer_borrow(
    rng: &mut ChaCha8Rng,
    idx: usize,
    decls: &mut Vec<String>,
    stmts: &mut Vec<String>,
    tags: &mut Vec<String>,
) {
    let variant = rng.gen_range(0..2);
    tags.push(format!("layer_borrow_v{variant}"));
    let p = format!("ly{idx}");
    decls.push(format!(
        "service {{TP}}_{p}_Svc {{\n\
             fn peek() -> view str\n\
             fn size() -> u64\n\
         }}\n\
         layer {{TP}}_{p}_Svc.Live: {{TP}}_{p}_Svc {{\n\
             let backing: str = bs_heap_str(5151u64)\n\
             fn peek() -> view str {{ backing[0u64..28u64] }}\n\
             fn size() -> u64 {{ backing.len() }}\n\
         }}"
    ));
    if variant == 0 {
        stmts.push(format!(
            "let {p}_escaped: view str = provide {{ {{TP}}_{p}_Svc.Live }} {{\n\
                 {{TP}}_{p}_Svc.peek()\n\
             }}\n\
             acc = bs_mix(acc, bs_churn(901u64))\n\
             acc = bs_mix(acc, bs_hash_view({p}_escaped))"
        ));
    } else {
        stmts.push(format!(
            "let {p}_out: Option<view str> = .None\n\
             provide {{ {{TP}}_{p}_Svc.Live }} {{\n\
                 {p}_out = .Some({{TP}}_{p}_Svc.peek())\n\
                 acc = bs_mix(acc, {{TP}}_{p}_Svc.size())\n\
             }}\n\
             acc = bs_mix(acc, bs_churn(902u64))\n\
             if {p}_out is .Some({p}_v) {{ acc = bs_mix(acc, bs_hash_view({p}_v)) }}"
        ));
    }
}

fn emit_container_reborrow_churn(
    rng: &mut ChaCha8Rng,
    idx: usize,
    _decls: &mut Vec<String>,
    stmts: &mut Vec<String>,
    tags: &mut Vec<String>,
) {
    let variant = rng.gen_range(0..3);
    tags.push(format!("container_churn_v{variant}"));
    let p = format!("cc{idx}");
    match variant {
        0 => {
            // `for x in move vs` with early `break` (valid Blood code — checks partial drain drop!).
            stmts.push(format!(
                "let {p}_k: u64 = 0u64\n\
                 for {p}_item in move vs {{\n\
                     acc = bs_mix(acc, bs_hash_str({p}_item))\n\
                     {p}_k += 1u64\n\
                     if {p}_k == 2u64 {{ break }}\n\
                 }}"
            ));
        }
        1 => {
            // `std.mem.swap` + `std.mem.replace` + `Vec.swap_remove` + `Vec.truncate` (valid heavy churn!).
            stmts.push(format!(
                "std.mem.swap(mut pair.a, mut pair.b)\n\
                 let {p}_old = std.mem.replace(mut vs[0u64], bs_heap_str(2021u64))\n\
                 acc = bs_mix(acc, {{FP}}_drop_str(move {p}_old))\n\
                 let {p}_rm = try vs.take(1u64)\n\
                 if {p}_rm is .Ok({p}_s) {{ acc = bs_mix(acc, {{FP}}_drop_str(move {p}_s)) }}\n\
                 vs.truncate(1u64)\n\
                 acc = bs_mix(acc, bs_hash_strs(vs.view_of()))"
            ));
        }
        _ => {
            // `for x in mut vs` modifying strings in place + `Vec.pop` loop!
            stmts.push(format!(
                "for {p}_el in mut vs {{\n\
                     {p}_el.push(\"-mut-iter-0123456789abcdef\")\n\
                 }}\n\
                 while (try vs.pop()).ok() is .Some({p}_popped) {{\n\
                     acc = bs_mix(acc, bs_hash_str({p}_popped))\n\
                 }}"
            ));
        }
    }
}

fn emit_inline_closure_aliasing(
    rng: &mut ChaCha8Rng,
    idx: usize,
    decls: &mut Vec<String>,
    stmts: &mut Vec<String>,
    tags: &mut Vec<String>,
) {
    let variant = rng.gen_range(0..3);
    tags.push(format!("inline_closure_v{variant}"));
    let p = format!("ic{idx}");
    match variant {
        0 => {
            // `@inline` taking TWO closures: first returns a `view str` into `s0`, second mutates `s0`!
            decls.push(format!(
                "@inline fn {{FP}}_{p}_twice(f: () -> view str from {{ f }}, g: () -> ()) -> u64 {{\n\
                     let a: view str = f()\n\
                     g()\n\
                     let _ = bs_churn(515u64)\n\
                     bs_hash_view(a)\n\
                 }}"
            ));
            stmts.push(format!(
                "acc = bs_mix(acc, {{FP}}_{p}_twice({{ => s0[0u64..26u64] }}, {{ => s0 = bs_heap_str(5151u64) }}))"
            ));
        }
        1 => {
            // Nested `@inline` closures forwarding a `mut` capture!
            decls.push(format!(
                "@inline fn {{FP}}_{p}_outer(f: () -> u64) -> u64 {{ f() }}\n\
                 @inline fn {{FP}}_{p}_inner(mut x: str, g: () -> u64) -> u64 {{\n\
                     x = bs_heap_str(6161u64)\n\
                     let _ = bs_churn(616u64)\n\
                     bs_mix(bs_hash_str(x), g())\n\
                 }}"
            ));
            stmts.push(format!(
                "let {p}_v: view str = s0[0u64..24u64]\n\
                 acc = bs_mix(acc, {{FP}}_{p}_outer() {{ {{FP}}_{p}_inner(mut s0) {{ bs_hash_view({p}_v) }} }})"
            ));
        }
        _ => {
            // `@inline` closure that `fail`s through a callback forwarding `fails E` with a live `defer`!
            decls.push(format!(
                "@inline fn {{FP}}_{p}_apply(f: (u64) -> u64 fails E) -> u64 fails E {{\n\
                     let tmp: str = bs_heap_str(7171u64)\n\
                     let res: u64 = f(tmp.len())?\n\
                     bs_mix(res, bs_hash_str(tmp))\n\
                 }}"
            ));
            stmts.push(format!(
                "acc = bs_mix(acc, try {{\n\
                     {{FP}}_{p}_apply() {{ n => if cond {{ fail {{TP}}_Err {{ code: n, msg: bs_heap_str(n) }} }} else {{ n * 3u64 }} }}?\n\
                 }} catch {{\n\
                     {{TP}}_Err {{ code, msg }} => code ^ bs_hash_str(msg)\n\
                 }})"
            ));
        }
    }
}

fn emit_trait_closure_matrix(
    rng: &mut ChaCha8Rng,
    idx: usize,
    decls: &mut Vec<String>,
    stmts: &mut Vec<String>,
    tags: &mut Vec<String>,
) {
    let variant = rng.gen_range(0..2);
    tags.push(format!("trait_borrow_v{variant}"));
    let p = format!("tr{idx}");
    decls.push(format!(
        "trait {{TP}}_{p}_Lend {{\n\
             fn lend(self) -> view str\n\
             fn smash(mut self, tag: u64)\n\
         }}\n\
         impl {{TP}}_{p}_Lend for {{TP}}_Pair {{\n\
             fn lend(self) -> view str {{ self.a[0u64..24u64] }}\n\
             fn smash(mut self, tag: u64) {{ self.a = bs_heap_str(tag) }}\n\
         }}\n\
         fn {{FP}}_{p}_gen_lend<T: {{TP}}_{p}_Lend>(x: T) -> view str from {{ x }} {{ x.lend() }}\n\
         fn {{FP}}_{p}_gen_smash<T: {{TP}}_{p}_Lend>(mut x: T, tag: u64) {{ x.smash(tag) }}"
    ));
    if variant == 0 {
        // Generic trait method `lend` returning a view, then generic `smash` mutating it!
        stmts.push(format!(
            "let {p}_v: view str = {{FP}}_{p}_gen_lend(pair)\n\
             {{FP}}_{p}_gen_smash(mut pair, 8282u64)\n\
             acc = bs_mix(acc, bs_churn(828u64))\n\
             acc = bs_mix(acc, bs_hash_view({p}_v))"
        ));
    } else {
        // Valid generic trait call chain with `Vec<Pair>` & `Box<Pair>`!
        stmts.push(format!(
            "let {p}_v1: view str = {{FP}}_{p}_gen_lend(pair)\n\
             acc = bs_mix(acc, bs_hash_view({p}_v1))\n\
             {{FP}}_{p}_gen_smash(mut pair, 8383u64)\n\
             let {p}_v2: view str = {{FP}}_{p}_gen_lend(pair)\n\
             acc = bs_mix(acc, bs_hash_view({p}_v2))"
        ));
    }
}
