//! Csmith-grade trap-free SafeMath & Checksum runtime prelude in pure Blood.
//!
//! Every generated integer/float/index operation uses these helpers unless explicitly testing
//! checked traps, guaranteeing 0 unintended overflow, division-by-zero, `MIN / -1`, shift-OOB,
//! or NaN-bit-representation divergence across VM, LLVM-dev, LLVM-release, and native x64.

use crate::types::ALL_INT_TYS;
use std::fmt::Write;

/// Generate the full BloodSafeMath + checksum runtime prelude (emitted once per file/batch).
pub fn render_safe_math_prelude() -> String {
    let mut out = String::with_capacity(8192);
    out.push_str(
        r#"// === BloodSmith Csmith-Grade SafeMath & Checksum Prelude ===

@inline
fn bs_mix(h: u64, v: u64) -> u64 {
    (h ^ v).wrapping_mul(11400714819323198485u64).wrapping_add(14029467366897019727u64)
}

@inline
fn bs_safe_idx(idx: u64, len: u64) -> u64 {
    if len == 0u64 { 0u64 } else { idx % len }
}

/// Canonical bit hash for f32 (maps -0.0 -> +0.0 and NaN -> fixed sentinel).
@inline
fn bs_hash_f32(x: f32) -> u64 {
    if x.is_nan() {
        0x7fc00000u64
    } else if x == 0.0f32 {
        0u64
    } else {
        x.to_bits().to_u64()
    }
}

/// Canonical bit hash for f64 (maps -0.0 -> +0.0 and NaN -> fixed sentinel).
@inline
fn bs_hash_f64(x: f64) -> u64 {
    if x.is_nan() {
        0x7ff8000000000000u64
    } else if x == 0.0f64 {
        0u64
    } else {
        x.to_bits()
    }
}

/// Finite-clamped float arithmetic (avoids Inf/NaN cross-backend non-determinism).
@inline
fn bs_clamp_f32(x: f32) -> f32 {
    if !x.is_finite() { 0.0f32 }
    else if x > 1000000.0f32 { 1000000.0f32 }
    else if x < -1000000.0f32 { -1000000.0f32 }
    else { x }
}

@inline
fn bs_clamp_f64(x: f64) -> f64 {
    if !x.is_finite() { 0.0f64 }
    else if x > 1000000000.0f64 { 1000000000.0f64 }
    else if x < -1000000000.0f64 { -1000000000.0f64 }
    else { x }
}

@inline
fn bs_safe_fadd_f32(a: f32, b: f32) -> f32 { bs_clamp_f32(a + b) }
@inline
fn bs_safe_fsub_f32(a: f32, b: f32) -> f32 { bs_clamp_f32(a - b) }
@inline
fn bs_safe_fmul_f32(a: f32, b: f32) -> f32 { bs_clamp_f32(a * b) }
@inline
fn bs_safe_fdiv_f32(a: f32, b: f32) -> f32 {
    if !b.is_finite() || (b > -0.001f32 && b < 0.001f32) { bs_clamp_f32(a) } else { bs_clamp_f32(a / b) }
}

@inline
fn bs_safe_fadd_f64(a: f64, b: f64) -> f64 { bs_clamp_f64(a + b) }
@inline
fn bs_safe_fsub_f64(a: f64, b: f64) -> f64 { bs_clamp_f64(a - b) }
@inline
fn bs_safe_fmul_f64(a: f64, b: f64) -> f64 { bs_clamp_f64(a * b) }
@inline
fn bs_safe_fdiv_f64(a: f64, b: f64) -> f64 {
    if !b.is_finite() || (b > -0.0001f64 && b < 0.0001f64) { bs_clamp_f64(a) } else { bs_clamp_f64(a / b) }
}

/// Allocate a heap-backed string strictly longer than Blood's 23-byte inline SSO limit.
fn bs_heap_str(tag: u64) -> str {
    let s: str = "bs-heap-alloc-past-sso-23b-"
    s.push_u64(tag)
    s.push("-tail-0123456789abcdef")
    s
}

/// Hash every byte of an owned/borrowed `str` to force full heap-buffer dereference.
fn bs_hash_str(s: str) -> u64 {
    let h: u64 = bs_mix(0x517cc1b727220a95u64, s.len())
    let n: u64 = s.len()
    let i: u64 = 0u64
    while i < n {
        h = bs_mix(h, s.byte(i).to_u64())
        i += 1u64
    }
    h
}

/// Hash every byte of a `view str` without copying.
fn bs_hash_view(s: view str) -> u64 {
    let h: u64 = bs_mix(0x9e3779b97f4a7c15u64, s.len())
    let n: u64 = s.len()
    let i: u64 = 0u64
    while i < n {
        h = bs_mix(h, s.byte(i).to_u64())
        i += 1u64
    }
    h
}

/// Hash every element of a `[u64]` slice.
fn bs_hash_u64s(xs: [u64]) -> u64 {
    let h: u64 = bs_mix(0x2545f4914f6cdd1du64, xs.len())
    let i: u64 = 0u64
    while i < xs.len() {
        h = bs_mix(h, xs[i])
        i += 1u64
    }
    h
}

/// Hash every string in a `[str]` slice.
fn bs_hash_strs(xs: [str]) -> u64 {
    let h: u64 = bs_mix(0xa0761d6478bd642fu64, xs.len())
    let i: u64 = 0u64
    while i < xs.len() {
        h = bs_mix(h, bs_hash_str(xs[i]))
        i += 1u64
    }
    h
}

/// Allocate and drop same-size heap buffers so freed memory is aggressively reused/scrubbed.
fn bs_churn(tag: u64) -> u64 {
    let acc: u64 = tag
    let i: u64 = 0u64
    while i < 16u64 {
        let tmp: str = bs_heap_str(tag.wrapping_add(i.wrapping_mul(17u64)))
        let v: Vec<u64> = Vec.filled<u64>(12u64, tag ^ i)
        acc = bs_mix(acc, tmp.byte(0u64).to_u64() ^ v[0u64])
        i += 1u64
    }
    acc
}
"#,
    );

    // Emit full SafeMath family for every integer width (i8..i64, u8..u64).
    for &p in ALL_INT_TYS {
        let t = p.name();
        let bits = p.bit_width();
        let mask = bits - 1;
        let _ = writeln!(
            out,
            "@inline fn bs_safe_add_{t}(a: {t}, b: {t}) -> {t} {{ a.wrapping_add(b) }}"
        );
        let _ = writeln!(
            out,
            "@inline fn bs_safe_sub_{t}(a: {t}, b: {t}) -> {t} {{ a.wrapping_sub(b) }}"
        );
        let _ = writeln!(
            out,
            "@inline fn bs_safe_mul_{t}(a: {t}, b: {t}) -> {t} {{ a.wrapping_mul(b) }}"
        );
        let _ = writeln!(
            out,
            "@inline fn bs_safe_neg_{t}(a: {t}) -> {t} {{ a.wrapping_neg() }}"
        );
        if p.is_signed() {
            let _ = writeln!(
                out,
                "@inline fn bs_safe_div_{t}(a: {t}, b: {t}) -> {t} {{ if b == 0{t} || (a == std.{t}.MIN && b == (-1{t})) {{ a }} else {{ a / b }} }}"
            );
            let _ = writeln!(
                out,
                "@inline fn bs_safe_rem_{t}(a: {t}, b: {t}) -> {t} {{ if b == 0{t} || (a == std.{t}.MIN && b == (-1{t})) {{ 0{t} }} else {{ a % b }} }}"
            );
            let _ = writeln!(
                out,
                "@inline fn bs_safe_shl_{t}(a: {t}, b: {t}) -> {t} {{ let s: {t} = b & {mask}{t}; a << s }}"
            );
            let _ = writeln!(
                out,
                "@inline fn bs_safe_shr_{t}(a: {t}, b: {t}) -> {t} {{ let s: {t} = b & {mask}{t}; a >> s }}"
            );
        } else {
            let _ = writeln!(
                out,
                "@inline fn bs_safe_div_{t}(a: {t}, b: {t}) -> {t} {{ if b == 0{t} {{ a }} else {{ a / b }} }}"
            );
            let _ = writeln!(
                out,
                "@inline fn bs_safe_rem_{t}(a: {t}, b: {t}) -> {t} {{ if b == 0{t} {{ 0{t} }} else {{ a % b }} }}"
            );
            let _ = writeln!(
                out,
                "@inline fn bs_safe_shl_{t}(a: {t}, b: {t}) -> {t} {{ let s: {t} = b & {mask}{t}; a << s }}"
            );
            let _ = writeln!(
                out,
                "@inline fn bs_safe_shr_{t}(a: {t}, b: {t}) -> {t} {{ let s: {t} = b & {mask}{t}; a >> s }}"
            );
        }
    }

    out
}
