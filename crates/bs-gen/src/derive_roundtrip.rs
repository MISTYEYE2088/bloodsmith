//! Campaign G (`derive-roundtrip`): Algebraic & Roundtrip Property Fuzzer for Blood's `@derive`
//! ecosystem (`std.Json`, `bind.Pack`, `Eq`, `Ord`, `Hash`, `Default`, `Show`) across arbitrary
//! random nested structs, enums, ZSTs, Option chains, default fields, omit_empty, tricky strings,
//! boundary integers, and cross-backend (`vm`, `llvm-dev`, `llvm-rel`, `x64`) execution.

use bs_ast::CaseUnit;
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

const TRICKY_STRS: &[&str] = &[
    "\"\"",
    "\"a\"",
    "\"hello\\\"world\\\\slash\\n\\r\\t\"",
    "\"01234567890123456789012\"",             // exactly 23B (SSO max!)
    "\"012345678901234567890123\"",            // 24B (first heap byte!)
    "\"caf\\u{e9} \\u{20ac} \\u{1f600}\"",     // multi-byte UTF-8 + 4-byte emoji
    "\"null\"",
    "\"true\"",
    "\"12345\"",
    "\"   leading and trailing   \"",
    "\"bs-long-heap-string-0123456789abcdef-ghijklmnop\"",
];

pub fn generate_derive_roundtrip_case(seed: u64) -> CaseUnit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xA7u64.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut decls = Vec::new();
    let mut stmts = Vec::new();
    let mut tags = vec!["derive_roundtrip".to_string()];

    let use_omit_empty = rng.gen_bool(0.5);
    let use_defaults = rng.gen_bool(0.5);
    let enum_repr = match rng.gen_range(0..3) {
        0 => "",
        1 => "@repr(C, u8)\n",
        _ => "@repr(C, i16)\n",
    };
    if use_omit_empty {
        tags.push("omit_empty".to_string());
    }
    if use_defaults {
        tags.push("defaults".to_string());
    }

    let def_str = if use_defaults { " = \"def\"" } else { "" };
    let def_u64 = if use_defaults { " = 42u64" } else { "" };
    let omit_attr = if use_omit_empty {
        "@std.Json(omit_empty)\n    "
    } else {
        ""
    };

    // 1. ZST + Inner struct + Outer enum + Top record deriving EVERYTHING!
    decls.push(
        "@derive(Copy, Eq, Ord, Hash, Show, Default, std.Json, std.bind.Pack)\n\
         struct {TP}_Empty {}"
            .to_string(),
    );
    decls.push(format!(
        "@derive(Eq, Ord, Hash, Show, Default, std.Json, std.bind.Pack)\n\
         struct {{TP}}_Leaf {{\n\
             k: i64,\n\
             u: u64{def_u64},\n\
             b: bool,\n\
             {omit_attr}note: Option<str>,\n\
             label: str{def_str},\n\
         }}"
    ));
    decls.push(format!(
        "@derive(Eq, Ord, Hash, Show, std.Json, std.bind.Pack)\n\
         {enum_repr}enum {{TP}}_Val {{\n\
             Nil,\n\
             Num(i32),\n\
             Txt(str),\n\
             Node {{ leaf: {{TP}}_Leaf, extra: Option<u16> }},\n\
             Pair(u8, bool),\n\
         }}"
    ));
    decls.push(format!(
        "@derive(Eq, Ord, Hash, Show, Default, std.Json, std.bind.Pack)\n\
         struct {{TP}}_Doc {{\n\
             empty: {{TP}}_Empty,\n\
             title: str{def_str},\n\
             {omit_attr}opt_num: Option<i64>,\n\
             nested_opt: Option<Option<bool>>,\n\
             vals: Vec<{{TP}}_Val>,\n\
             nums: Vec<u16>,\n\
         }}"
    ));

    // Helper: pack/unpack roundtrip!
    decls.push(
        "fn {FP}_pack_rt(d: {TP}_Doc) -> {TP}_Doc fails { std.Malformed, std.bind.TooLarge } {\n\
             let raw: Vec<u8> = []\n\
             d.pack(mut raw.items)\n\
             let src = raw.view_of()\n\
             let r = std.bind.reader(src)?\n\
             let out: {TP}_Doc = std.bind.Pack.unpack(src, mut r)?\n\
             std.bind.finished(src, r)?\n\
             out\n\
         }"
        .to_string(),
    );

    // Helper: construct deterministic varied Doc values!
    let mk_doc = |rng: &mut ChaCha8Rng, var: &str| -> String {
        let s_title = TRICKY_STRS[rng.gen_range(0..TRICKY_STRS.len())];
        let s_label = TRICKY_STRS[rng.gen_range(0..TRICKY_STRS.len())];
        let s_txt = TRICKY_STRS[rng.gen_range(0..TRICKY_STRS.len())];
        let s_note = if rng.gen_bool(0.5) {
            format!(".Some({})", TRICKY_STRS[rng.gen_range(0..TRICKY_STRS.len())])
        } else {
            ".None".to_string()
        };
        let k_val: i64 = *[i64::MIN + 1, -1, 0, 1, 9007199254740993, i64::MAX]
            .get(rng.gen_range(0..6))
            .unwrap();
        let u_val: u64 = *[0, 1, 42, 0x1_0000_0000, u64::MAX]
            .get(rng.gen_range(0..5))
            .unwrap();
        let opt_num = match rng.gen_range(0..3) {
            0 => ".None".to_string(),
            1 => ".Some(0i64)".to_string(),
            _ => format!(".Some(({k_val}i64))"),
        };
        let nested_opt = match rng.gen_range(0..4) {
            0 => ".None",
            1 => ".Some(.None)",
            2 => ".Some(.Some(false))",
            _ => ".Some(.Some(true))",
        };
        let b_val = rng.gen_bool(0.5);
        let n_val: i32 = *[i32::MIN + 1, -1, 0, 7, i32::MAX]
            .get(rng.gen_range(0..5))
            .unwrap();
        let extra = if rng.gen_bool(0.5) { ".Some(65535u16)" } else { ".None" };
        format!(
            "let {var} = {{TP}}_Doc {{\n\
                 empty: {{TP}}_Empty {{}},\n\
                 title: {s_title},\n\
                 opt_num: {opt_num},\n\
                 nested_opt: {nested_opt},\n\
                 vals: [\n\
                     .Nil,\n\
                     .Num(({n_val}i32)),\n\
                     .Txt({s_txt}),\n\
                     .Node {{ leaf: {{TP}}_Leaf {{ k: ({k_val}i64), u: {u_val}u64, b: {b_val}, note: {s_note}, label: {s_label} }}, extra: {extra} }},\n\
                     .Pair(255u8, {b_val}),\n\
                 ],\n\
                 nums: [0u16, 1u16, 32768u16, 65535u16],\n\
             }}"
        )
    };

    stmts.push(format!("let acc: u64 = {}u64", rng.gen::<u64>() | 1));
    stmts.push(mk_doc(&mut rng, "d0"));
    stmts.push(mk_doc(&mut rng, "d1"));
    stmts.push("let d_def: {TP}_Doc = std.Default.default()".to_string());

    // 1. JSON encode -> decode roundtrip MUST equal original (and assert failure traps immediately if broken!)
    stmts.push(
        "let j0: str = std.json.encode(d0)\n\
         let d0_json = try { std.json.decode<{TP}_Doc>(j0)? } catch { std.json.Bad { .. } => { assert false; d_def.clone() } }\n\
         assert d0_json == d0\n\
         let j1: str = std.json.encode(d1)\n\
         let d1_json = try { std.json.decode<{TP}_Doc>(j1)? } catch { std.json.Bad { .. } => { assert false; d_def.clone() } }\n\
         assert d1_json == d1\n\
         acc = bs_mix(acc, bs_hash_str(j0) ^ bs_hash_str(j1))"
            .to_string(),
    );

    // 2. bind.Pack encode -> decode roundtrip MUST equal original!
    stmts.push(
        "let d0_pack = try { {FP}_pack_rt(d0)? } catch { _ => { assert false; d_def.clone() } }\n\
         assert d0_pack == d0\n\
         let d1_pack = try { {FP}_pack_rt(d1)? } catch { _ => { assert false; d_def.clone() } }\n\
         assert d1_pack == d1"
            .to_string(),
    );

    // 3. Algebraic Eq / Ord / Hash / Show laws!
    stmts.push(
        "assert d0 == d0\n\
         assert d0.cmp(d0) == .Equal\n\
         assert (d0 == d1) == (d1 == d0)\n\
         let c01 = d0.cmp(d1)\n\
         let c10 = d1.cmp(d0)\n\
         assert (c01 == .Equal) == (d0 == d1)\n\
         assert (c01 == .Less) == (c10 == .Greater)\n\
         assert (c01 == .Greater) == (c10 == .Less)\n\
         if d0 == d1 { assert d0.hash() == d1.hash() }\n\
         assert d0_json.hash() == d0.hash()\n\
         assert d0_pack.hash() == d0.hash()\n\
         let sh0: str = std.text.show(d0)\n\
         let sh1: str = std.text.show(d0_json)\n\
         assert sh0 == sh1\n\
         acc = bs_mix(acc, d0.hash() ^ d1.hash() ^ bs_hash_str(sh0))"
            .to_string(),
    );

    CaseUnit {
        seed,
        campaign: "derive-roundtrip".to_string(),
        tags,
        decls,
        case_sig: "pub fn case_{SLOT}() -> u64".to_string(),
        stmts,
        ret_expr: "acc".to_string(),
        test_body: "assert case_{SLOT}() == 0u64".to_string(),
    }
}
