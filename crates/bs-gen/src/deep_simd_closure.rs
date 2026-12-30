//! Campaign D: SIMD (`std.simd.*`), `f16` Edge Bit-Patterns, Nested `@inline` Closures,
//! `?` / `try...catch` / `Option` / `Result` / `fails E` Control-Flow & `const` Parity Hunter.
//!
//! Specifically targets the highest-yield cross-backend miscompile zones seen in `anomalyco/blood`:
//! - `f16` / `f16x4` / `f16x8` / `f32x4` / `f64x2` conversions, NaN/Inf/-0/subnormal bit patterns
//! - `i8x16` / `i8x32` / `i32x4` / `u32x8` / `u64x4` `sdot`, `sat_add`, `sat_sub`, `select`, `bitmask`,
//!   `reduce_add`, `min`, `max`, `load`, `store`, checked vs `@overflow(wrap)` vector arithmetic
//! - `simd<T, N>` and `f16` inside `@repr(C)` structs, enums, tuples, and multi-argument calls
//! - `@inline` and non-`@inline` nested closures mixing `Option?`, `Result?`, `fails E`, `try...catch`,
//!   `defer`, and recursive enclosing functions

use bs_ast::CaseUnit;
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

const F16_EDGE_BITS: &[u16] = &[
    0x0000, // +0.0
    0x8000, // -0.0
    0x0001, // smallest positive subnormal
    0x8001, // smallest negative subnormal
    0x03ff, // largest positive subnormal
    0x0400, // smallest normal
    0x3c00, // 1.0
    0xbc00, // -1.0
    0x4000, // 2.0
    0x4200, // 3.0
    0x7bff, // max finite
    0xfbff, // min finite
    0x7c00, // +inf
    0xfc00, // -inf
    0x7e00, // qNaN
    0x7c01, // sNaN (historically triggered x64 divergence #7836!)
    0xfe01, // negative qNaN
];

pub fn generate_simd_closure_case(seed: u64) -> CaseUnit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xD0u64.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut decls = Vec::new();
    let mut stmts = Vec::new();
    let mut tags = vec!["simd_closure".to_string()];

    let mode = (seed % 4) as usize;
    tags.push(format!("sc_m{mode}"));

    // Common error & struct types containing f16 + simd!
    let f0 = F16_EDGE_BITS[rng.gen_range(0..F16_EDGE_BITS.len())];
    let f1 = F16_EDGE_BITS[rng.gen_range(0..F16_EDGE_BITS.len())];
    let f2 = F16_EDGE_BITS[rng.gen_range(0..F16_EDGE_BITS.len())];
    let f3 = F16_EDGE_BITS[rng.gen_range(0..F16_EDGE_BITS.len())];

    decls.push(
        "@derive(Copy)\n\
         @repr(C)\n\
         struct {TP}_HalfPair { a: f16, b: f16, tag: u32, tail: u64 }"
            .to_string(),
    );
    decls.push(
        "@derive(Copy)\n\
         @repr(C)\n\
         struct {TP}_SimdPack { v4: simd<i32, 4>, h4: simd<f16, 4>, k: u8 }"
            .to_string(),
    );
    decls.push("enum {TP}_Err { A { code: u64 }, B { code: i32 } }".to_string());

    // Canonicalize NaN bit patterns only when needed? NO — test BOTH exact bits and NaN-canonical!
    // Wait: x86 vs VM may quiet sNaN differently on arithmetic, so test exact `is_nan` + finite bits,
    // AND exact `to_bits` on casts (`f16 -> f32 -> f64 -> f16`) which Blood explicitly tests for parity!
    decls.push(
        "fn {FP}_hash_f32(x: f32) -> u64 {\n\
             if x != x { 0x7fc0_0000u64 } else { x.to_bits().to_u64() }\n\
         }\n\
         fn {FP}_hash_f64(x: f64) -> u64 {\n\
             if x != x { 0x7ff8_0000_0000_0000u64 } else { x.to_bits() }\n\
         }\n\
         fn {FP}_hash_f16(x: f16) -> u64 {\n\
             let f = x.to_f32()\n\
             if f != f { 0x7e00u64 } else { x.to_bits().to_u64() }\n\
         }"
        .to_string(),
    );

    decls.push(
        "fn {FP}_half_abi(p: {TP}_HalfPair, q: {TP}_HalfPair, s: {TP}_SimdPack, extra: f16) -> ({TP}_HalfPair, u64) {\n\
             let h: u64 = bs_mix({FP}_hash_f16(p.a), {FP}_hash_f16(p.b))\n\
             h = bs_mix(h, p.tag.to_u64() ^ p.tail)\n\
             h = bs_mix(h, {FP}_hash_f16(q.a) ^ {FP}_hash_f16(q.b))\n\
             h = bs_mix(h, {FP}_hash_f16(extra))\n\
             let arr = std.simd.i32x4.to_array(s.v4)\n\
             for i in 0u64..4u64 { h = bs_mix(h, arr[i].to_u64()) }\n\
             let hf = std.simd.f16x4.to_array(s.h4)\n\
             for i in 0u64..4u64 { h = bs_mix(h, {FP}_hash_f16(hf[i])) }\n\
             h = bs_mix(h, s.k.to_u64())\n\
             let out = {TP}_HalfPair { a: q.b, b: extra, tag: p.tag ^ q.tag, tail: h }\n\
             (out, h)\n\
         }"
        .to_string(),
    );

    stmts.push(format!("let acc: u64 = {}u64", rng.gen::<u64>() | 1));
    stmts.push(format!(
        "let h0: f16 = std.f16.from_bits({f0}u16)\n\
         let h1: f16 = std.f16.from_bits({f1}u16)\n\
         let h2: f16 = std.f16.from_bits({f2}u16)\n\
         let h3: f16 = std.f16.from_bits({f3}u16)"
    ));

    // 1. Always exercise f16 <-> f32 <-> f64 conversions + struct ABI!
    stmts.push(
        "let hp0 = {TP}_HalfPair { a: h0, b: h1, tag: 0x1234_5678u32, tail: acc }\n\
         let hp1 = {TP}_HalfPair { a: h2, b: h3, tag: 0x9abc_def0u32, tail: acc ^ 0x55u64 }\n\
         let sp = {TP}_SimdPack {\n\
             v4: std.simd.i32x4.from_array([1i32, -2i32, 300i32, -40000i32]),\n\
             h4: std.simd.f16x4.from_array([h0, h1, h2, h3]),\n\
             k: 7u8,\n\
         }\n\
         let (hp2, abi_h) = {FP}_half_abi(hp0, hp1, sp, h2)\n\
         acc = bs_mix(acc, abi_h ^ hp2.tail ^ {FP}_hash_f16(hp2.a) ^ {FP}_hash_f16(hp2.b))"
            .to_string(),
    );

    // 2. Mode-specific deep SIMD or closure/control-flow stress!
    match mode {
        0 => {
            // Integer SIMD: i8x16, i8x32, sdot, sat_add/sat_sub, popcount, bitmask, select, load/store!
            let b0: i8 = rng.gen_range(-128..=127);
            let b1: i8 = rng.gen_range(-128..=127);
            let b2: u8 = rng.gen::<u8>();
            stmts.push(format!(
                "let a16 = std.simd.i8x16.splat(({b0}i8))\n\
                 let b16 = std.simd.i8x16.from_array([\n\
                     ({b1}i8), 1i8, -1i8, 127i8, -128i8, 0i8, 42i8, -42i8,\n\
                     10i8, -10i8, 63i8, -64i8, 5i8, -5i8, 120i8, -120i8,\n\
                 ])\n\
                 let sat_a = std.simd.i8x16.sat_add(a16, b16)\n\
                 let sat_s = std.simd.i8x16.sat_sub(a16, b16)\n\
                 let wrap_a = std.simd.i8x16.wrapping_add(a16, b16)\n\
                 let mn = std.simd.i8x16.min(sat_a, sat_s)\n\
                 let mx = std.simd.i8x16.max(sat_a, wrap_a)\n\
                 let mask16 = a16 < b16\n\
                 let bm16: u32 = std.simd.boolx16.bitmask(mask16)\n\
                 let sel16 = std.simd.i8x16.select(mask16, mn, mx)\n\
                 let dot = std.simd.i8x16.sdot(std.simd.i32x4.splat(7i32), a16, b16)\n\
                 let dot_arr = std.simd.i32x4.to_array(dot)\n\
                 acc = bs_mix(acc, bm16.to_u64() ^ std.simd.i8x16.reduce_add(sel16).to_u64())\n\
                 for di in 0u64..4u64 {{ acc = bs_mix(acc, dot_arr[di].to_u64()) }}\n\
                 let a32 = std.simd.i8x32.splat(({b0}i8))\n\
                 let b32 = std.simd.i8x32.splat(({b1}i8))\n\
                 let p32 = std.simd.i8x32.popcount(a32 ^ b32)\n\
                 acc = bs_mix(acc, std.simd.i8x32.reduce_add(p32).to_u64() ^ std.simd.i8x32.reduce_min(a32).to_u64() ^ std.simd.i8x32.reduce_max(b32).to_u64())\n\
                 let u16v = std.simd.u8x16.splat({b2}u8)\n\
                 let buf: Vec<u8> = Vec.filled<u8>(32u64, 0u8)\n\
                 let sl_mut: [u8] = buf.items.slice_mut(0u64, 32u64)\n\
                 std.simd.u8x16.store(u16v, mut sl_mut, 3u64)\n\
                 let reloaded = std.simd.u8x16.load(buf.view_of(), 3u64)\n\
                 acc = bs_mix(acc, std.simd.u8x16.lane(reloaded, 7u64).to_u64())"
            ));
        }
        1 => {
            // Float SIMD: f16x4, f32x4, f64x2 — add/sub/mul/fma/abs/neg/min/max/select/reduce!
            stmts.push(
                "let vf1 = std.simd.f32x4.from_array([1.25f32, -2.5f32, 0.0f32, 16.5f32])\n\
                 let vf2 = std.simd.f32x4.from_array([-0.5f32, 4.0f32, -0.0f32, 0.25f32])\n\
                 let vf3 = std.simd.f32x4.from_array([3.0f32, -1.0f32, 2.0f32, 8.0f32])\n\
                 let fma = std.simd.f32x4.fma(vf1, vf2, vf3)\n\
                 let cmp = vf1 <= vf2\n\
                 let sel = std.simd.f32x4.select(cmp, vf1 + vf2, vf1 - vf3)\n\
                 let fa = std.simd.f32x4.to_array(fma)\n\
                 let sa = std.simd.f32x4.to_array(sel)\n\
                 for fi in 0u64..4u64 {\n\
                     acc = bs_mix(acc, {FP}_hash_f32(fa[fi]) ^ {FP}_hash_f32(sa[fi]))\n\
                 }\n\
                 acc = bs_mix(acc, std.simd.boolx4.bitmask(cmp).to_u64())\n\
                 let vh1 = std.simd.f16x4.from_array([std.f16.from_bits(0x3c00u16), std.f16.from_bits(0xbc00u16), std.f16.from_bits(0x4000u16), std.f16.from_bits(0x0400u16)])\n\
                 let vh2 = std.simd.f16x4.from_array([std.f16.from_bits(0x4200u16), std.f16.from_bits(0x3800u16), std.f16.from_bits(0x8000u16), std.f16.from_bits(0x3c00u16)])\n\
                 let vh_sum = std.simd.f16x4.add(vh1, vh2)\n\
                 let vh_mul = std.simd.f16x4.mul(vh1, vh2)\n\
                 let vh_abs = std.simd.f16x4.abs(std.simd.f16x4.neg(vh_sum))\n\
                 let vha = std.simd.f16x4.to_array(vh_abs)\n\
                 let vhm = std.simd.f16x4.to_array(vh_mul)\n\
                 for hi in 0u64..4u64 {\n\
                     acc = bs_mix(acc, {FP}_hash_f16(vha[hi]) ^ {FP}_hash_f16(vhm[hi]))\n\
                 }"
                .to_string(),
            );
        }
        2 => {
            // Wide integer SIMD: u32x8, u64x4, i32x8 arithmetic, shifts, bitops, comparisons!
            let k0: u32 = rng.gen::<u32>();
            let k1: u64 = rng.gen::<u64>();
            let sh: u32 = rng.gen_range(0..32);
            let sh64: u64 = rng.gen_range(0..64);
            decls.push(
                "@overflow(wrap)\n\
                 fn {FP}_wide_simd(k0: u32, k1: u64, sh: u32, sh64: u64) -> u64 {\n\
                     let a = std.simd.u32x8.splat(k0)\n\
                     let b = std.simd.u32x8.from_array([1u32, 2u32, 3u32, 4u32, 0xffff_ffffu32, 0x8000_0000u32, 0u32, 7u32])\n\
                     let c = (a + b) ^ (a - b)\n\
                     let d = (c << std.simd.u32x8.splat(sh)) | (c >> std.simd.u32x8.splat(31u32 - sh))\n\
                     let bm = std.simd.boolx8.bitmask(c > b)\n\
                     let arr = std.simd.u32x8.to_array(d)\n\
                     let h: u64 = bm.to_u64()\n\
                     for i in 0u64..8u64 { h = bs_mix(h, arr[i].to_u64()) }\n\
                     let u4a = std.simd.u64x4.splat(k1)\n\
                     let u4b = std.simd.u64x4.from_array([0u64, 1u64, 0xffff_ffff_ffff_ffffu64, 0x8000_0000_0000_0000u64])\n\
                     let u4c = (u4a * u4b) ^ (u4a >> std.simd.u64x4.splat(sh64))\n\
                     let u4arr = std.simd.u64x4.to_array(u4c)\n\
                     for i in 0u64..4u64 { h = bs_mix(h, u4arr[i]) }\n\
                     h\n\
                 }"
                .to_string(),
            );
            stmts.push(format!(
                "acc = bs_mix(acc, {{FP}}_wide_simd({k0}u32, {k1}u64, {sh}u32, {sh64}u64))"
            ));
        }
        _ => {
            // Deep nested `@inline` / non-`@inline` closures + `fails E` + `Option?` + `Result?` + `defer` + recursive call!
            let flag = rng.gen_bool(0.5);
            let lim = rng.gen_range(2u64..6u64);
            decls.push(
                "@inline\n\
                 fn {FP}_wrap_inline(x: u64, f: (u64) -> u64 fails E) -> u64 fails E {\n\
                     let out: u64 = x\n\
                     defer { out = bs_mix(out, 0x1111u64) }\n\
                     let v = f(x ^ 0x2222u64)?\n\
                     bs_mix(out, v)\n\
                 }\n\
                 fn {FP}_wrap_plain(x: u64, f: (u64) -> u64 fails E) -> u64 fails E {\n\
                     let a = f(x + 1u64)?\n\
                     bs_mix(a, x)\n\
                 }\n\
                 fn {FP}_opt_nested(n: u64, stop: bool) -> Option<u64> {\n\
                     if n == 0u64 { return if stop { .None } else { .Some(99u64) } }\n\
                     let sub = match {FP}_opt_nested(n - 1u64, stop) {\n\
                         .Some(v) => v\n\
                         .None => return .None\n\
                     }\n\
                     .Some(bs_mix(sub, n))\n\
                 }\n\
                 fn {FP}_res_in_try(n: u64, fail_it: bool) -> Result<u64, u64> {\n\
                     let inner: u64 = try {\n\
                         let v1 = {FP}_wrap_inline(n) { k =>\n\
                             if fail_it && (k & 1u64) == 1u64 { fail {TP}_Err.A { code: k } }\n\
                             if !fail_it && (k & 2u64) == 2u64 { fail {TP}_Err.B { code: k.to_i32() } }\n\
                             bs_mix(k, n)\n\
                         }\n\
                         let v2 = {FP}_wrap_plain(v1) { k =>\n\
                             if fail_it && (k & 4u64) == 4u64 { fail {TP}_Err.A { code: k } }\n\
                             bs_mix(k, v1)\n\
                         }?\n\
                         bs_mix(v1, v2)\n\
                     } catch {\n\
                         {TP}_Err.A { code } => code ^ 0xAAAAu64\n\
                         {TP}_Err.B { code } => code.to_u64() ^ 0xBBBBu64\n\
                     }\n\
                     if (inner & 3u64) == 0u64 { .Err(inner) } else { .Ok(inner) }\n\
                 }\n\
                 fn {FP}_apply_once(x: u64, f: (u64) -> u64) -> u64 { f(x) }\n\
                 fn {FP}_rec_closure(fuel: u64, x: u64) -> u64 {\n\
                     if fuel == 0u64 { return x }\n\
                     let stepped = {FP}_apply_once(x ^ 0x33u64) { y => bs_mix(y, fuel) }\n\
                     {FP}_rec_closure(fuel - 1u64, stepped)\n\
                 }"
                .to_string(),
            );
            stmts.push(format!(
                "let o_res = {{FP}}_opt_nested({lim}u64, {flag}) ?? 777u64\n\
                 acc = bs_mix(acc, o_res)\n\
                 let r_res: u64 = match {{FP}}_res_in_try(acc & 15u64, {flag}) {{\n\
                     .Ok(v) => v\n\
                     .Err(e) => e ^ 0x5555u64\n\
                 }}\n\
                 acc = bs_mix(acc, r_res)\n\
                 acc = bs_mix(acc, {{FP}}_rec_closure({lim}u64, acc))"
            ));
        }
    }

    CaseUnit {
        seed,
        campaign: "simd-closure".to_string(),
        tags,
        program: None,
        decls,
        case_sig: "pub fn case_{SLOT}() -> u64".to_string(),
        stmts,
        ret_expr: "acc".to_string(),
        test_body: "assert case_{SLOT}() == 0u64".to_string(),
    }
}
