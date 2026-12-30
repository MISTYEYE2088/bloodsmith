//! Campaign B: BIR Prover (`compiler/prove`), Checked Arithmetic, Contracts, Refinements,
//! Inclusive Slicing, Mixed-Width Comparisons, and `const` vs Runtime Parity Hunter.

use bs_ast::CaseUnit;
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

pub fn generate_prover_case(seed: u64) -> CaseUnit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xB0u64.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut decls = Vec::new();
    let mut stmts = Vec::new();
    let mut tags = Vec::new();

    let scenario = (seed % 5) as usize;
    tags.push(format!("prover_s{scenario}"));

    let init_acc = rng.gen::<u64>() | 1;
    let bound: u64 = rng.gen_range(8..64);
    let edge_u8: u8 = *[0u8, 1, 127, 128, 254, 255].get(rng.gen_range(0..6)).unwrap();
    let edge_i8: i8 = *[-128i8, -127, -1, 0, 1, 127].get(rng.gen_range(0..6)).unwrap();
    let edge_i32: i32 = *[i32::MIN, i32::MIN + 1, -1, 0, 1, i32::MAX - 1, i32::MAX]
        .get(rng.gen_range(0..7))
        .unwrap();
    let edge_u32: u32 = *[0u32, 1, 31, 32, 63, 64, u32::MAX - 1, u32::MAX]
        .get(rng.gen_range(0..8))
        .unwrap();
    let edge_i64: i64 = *[i64::MIN, i64::MIN + 1, -1, 0, 1, i64::MAX - 1, i64::MAX]
        .get(rng.gen_range(0..7))
        .unwrap();

    // Const vs runtime parity helper!
    let c_a: u64 = rng.gen_range(1..10000);
    let c_b: u64 = rng.gen_range(1..64);
    let c_s: i64 = rng.gen_range(-5000..5000);
    decls.push(format!(
        "fn {{FP}}_pure_calc(a: u64, b: u64, s: i64) -> u64 {{\n\
             let sh: u64 = b % 64u64\n\
             let x: u64 = a.wrapping_mul(2654435761u64) ^ (a >> sh)\n\
             let y: i64 = if s == (-9223372036854775807i64 - 1i64) {{ 7i64 }} else {{ -s }}\n\
             let d: u64 = (b % 13u64) + 1u64\n\
             bs_mix(x / d, (x % d) ^ y.to_u64())\n\
         }}\n\
         const {{TP}}_CONST_VAL: u64 = {{FP}}_pure_calc({c_a}u64, {c_b}u64, {c_s}i64)"
    ));

    // Refined type & contract helper!
    let refine_max: u64 = rng.gen_range(16..120);
    decls.push(format!(
        "type {{TP}}_Small = u64 where self <= {refine_max}u64\n\
         fn {{FP}}_contract_fn(a: u64, b: u64, xs: [u64]) -> u64\n\
             requires a <= b && b <= xs.len()\n\
             ensures {{ r => r >= 0u64 }}\n\
         {{\n\
             let acc: u64 = 0u64\n\
             let at: u64 = a\n\
             while b - at >= 2u64 {{\n\
                 acc = bs_mix(acc, xs[at].wrapping_add(xs[at + 1u64]))\n\
                 at = at + 2u64\n\
             }}\n\
             if at < b {{ acc = bs_mix(acc, xs[at]) }}\n\
             acc\n\
         }}"
    ));

    // Checked vs wrapping arithmetic + narrow/widen + shift edge cases.
    decls.push(
        "@overflow(wrap)\n\
         fn {FP}_wrap_ops(x: i32, y: u32, z: i8) -> u64 {\n\
             let a: i32 = x + (-x) - 1i32\n\
             let b: i32 = x << y.to_i32()\n\
             let c: i32 = x >> y.to_i32()\n\
             let d: i8 = z * (-1i8)\n\
             bs_mix(a.to_u64() ^ b.to_u64(), c.to_u64() ^ d.to_u64())\n\
         }"
        .to_string(),
    );

    stmts.push(format!("let acc: u64 = {init_acc}u64"));
    stmts.push(format!("let vu8: u8 = {edge_u8}u8"));
    stmts.push(format!("let vi8: i8 = ({edge_i8}i8)"));
    stmts.push(format!("let vi32: i32 = ({edge_i32}i32)"));
    stmts.push(format!("let vu32: u32 = {edge_u32}u32"));
    stmts.push(format!("let vi64: i64 = ({edge_i64}i64)"));

    // 1. Always verify const-eval == runtime-eval!
    stmts.push(format!(
        "let rt_val: u64 = {{FP}}_pure_calc({c_a}u64, {c_b}u64, {c_s}i64)\n\
         if rt_val != {{TP}}_CONST_VAL {{ acc = acc ^ 0xBAD0_C057u64 }}\n\
         acc = bs_mix(acc, rt_val)"
    ));

    // 2. Prover-stressed checked bounds / contract / induction loop.
    stmts.push(format!(
        "let buf: Vec<u64> = Vec.filled<u64>({bound}u64, 0u64)\n\
         for i in 0u64..buf.len() {{\n\
             buf[i] = bs_mix(i, acc)\n\
         }}\n\
         let lo: u64 = acc % ({bound}u64 + 1u64)\n\
         let hi: u64 = lo + ((acc >> 8u64) % ({bound}u64 - lo + 1u64))\n\
         acc = bs_mix(acc, {{FP}}_contract_fn(lo, hi, buf.view_of()))"
    ));

    // 3. Scenario-specific prover stress!
    match scenario {
        0 => {
            // Checked arithmetic with guarded bounds that the prover tries to prove `NoWrap` / `InRange`.
            stmts.push(
                "let u: u64 = acc & 0x7FFF_FFFFu64\n\
                 let v: u64 = (acc >> 16u64) & 0x7FFF_FFFFu64\n\
                 if u <= v {\n\
                     let diff: u64 = v - u\n\
                     let sum: u64 = u + diff\n\
                     acc = bs_mix(acc, sum ^ (diff << (u & 31u64)))\n\
                 }"
                .to_string(),
            );
            // Signed checked arithmetic near boundaries with path guards!
            stmts.push(
                "if vi32 > (-2147483647i32) && vi32 < 2147483647i32 {\n\
                     let neg: i32 = -vi32\n\
                     let back: i32 = neg + vi32\n\
                     acc = bs_mix(acc, back.to_u64() ^ neg.to_u64())\n\
                 }"
                .to_string(),
            );
        }
        1 => {
            // Inclusive slicing `buf[a..=b]` + narrow integer index widening + open slicing!
            stmts.push(
                "let sl_lo: u8 = (acc & 3u64).to_u8()\n\
                 let sl_hi: u8 = sl_lo + ((acc >> 4u64) & 3u64).to_u8()\n\
                 let sub: [u64] = buf[sl_lo.to_u64()..=sl_hi.to_u64()]\n\
                 let tail: [u64] = buf[sl_lo.to_u64()..]\n\
                 acc = bs_mix(acc, bs_hash_u64s(sub) ^ bs_hash_u64s(tail))"
                .to_string(),
            );
            // Mixed unsigned comparison & shift widening (`u8`/`u32` vs `u64`).
            stmts.push(
                "if vu8 < buf.len() {\n\
                     let x: u64 = buf[vu8.to_u64()]\n\
                     let s: u8 = vu8 & 63u8\n\
                     acc = bs_mix(acc, (x >> s) ^ (x << s))\n\
                 }"
                .to_string(),
            );
        }
        2 => {
            // Refined type `where` + path narrowing + `check()` constructor.
            stmts.push(format!(
                "let raw: u64 = acc % ({refine_max}u64 + 10u64)\n\
                 if raw <= {refine_max}u64 {{\n\
                     let sm: {{TP}}_Small = {{TP}}_Small(raw)\n\
                     let back: u64 = sm\n\
                     acc = bs_mix(acc, back)\n\
                 }}\n\
                 if {{TP}}_Small.check(raw) is .Some(ok_sm) {{\n\
                     let b2: u64 = ok_sm\n\
                     acc = bs_mix(acc, b2)\n\
                 }}"
            ));
        }
        3 => {
            // Signed & unsigned division/remainder with prover `NonZero` and `MIN / -1` edge guards.
            stmts.push(
                "if vi64 != 0i64 && !(vi64 == (-9223372036854775807i64 - 1i64) && vi8 == (-1i8)) {\n\
                     let d64: i64 = if vi8 == 0i8 { 1i64 } else { vi8.to_i64() }\n\
                     let q: i64 = vi64 / d64\n\
                     let r: i64 = vi64 % d64\n\
                     acc = bs_mix(acc, q.to_u64() ^ r.to_u64())\n\
                 }"
                .to_string(),
            );
            stmts.push(
                "let r1: u32 = vu32.rotate_left(vu32)\n\
                 let r2: i32 = vi32.rotate_right(vi32)\n\
                 let r3: u32 = vu32.reverse_bits().swap_bytes()\n\
                 acc = bs_mix(acc, r1.to_u64() ^ r2.to_u64() ^ r3.to_u64())"
                .to_string(),
            );
        }
        _ => {
            // `@overflow(wrap)` interacting with checked callers + stateful `loop` induction bounds.
            stmts.push("acc = bs_mix(acc, {FP}_wrap_ops(vi32, vu32, vi8))".to_string());
            stmts.push(
                "let total: u64 = loop (i: u64 = 0u64, rem: u64 = buf.len(), sum: u64 = acc) {\n\
                     if rem == 0u64 { break sum }\n\
                     let idx: u64 = buf.len() - rem\n\
                     continue(i + 1u64, rem - 1u64, bs_mix(sum, buf[idx] ^ i))\n\
                 }\n\
                 acc = bs_mix(acc, total)"
                .to_string(),
            );
        }
    }

    CaseUnit {
        seed,
        campaign: "prover".to_string(),
        tags,
        program: None,
        decls,
        case_sig: "pub fn case_{SLOT}() -> u64".to_string(),
        stmts,
        ret_expr: "acc".to_string(),
        test_body: "assert case_{SLOT}() == 0u64".to_string(),
    }
}
