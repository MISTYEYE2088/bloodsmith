//! Typed/structured Blood program units and batch assembly for BloodSmith.

use serde::{Deserialize, Serialize};

/// A single self-contained test case that can be rendered standalone or packed into a batch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaseUnit {
    pub seed: u64,
    pub campaign: String,
    pub tags: Vec<String>,
    /// Top-level helper types/functions/services/layers/consts using `{TP}` and `{FP}` slot prefixes.
    pub decls: Vec<String>,
    /// Function header lines for `case_{SLOT}` (excluding opening `{`).
    pub case_sig: String,
    /// Ordered top-level statements inside `case_{SLOT}` (each removable/shrinkable).
    pub stmts: Vec<String>,
    /// Final return expression of `case_{SLOT}` (must evaluate to `u64`).
    pub ret_expr: String,
    /// Test wrapper body invoking `case_{SLOT}()` (typically `assert case_{SLOT}() == 0u64`).
    pub test_body: String,
}

/// Shared pure Blood runtime helpers emitted once at the top of a generated file.
pub const SHARED_PRELUDE: &str = r#"namespace bsfuzz

fn bs_mix(h: u64, v: u64) -> u64 {
    (h ^ v).wrapping_mul(11400714819323198485u64).wrapping_add(14029467366897019727u64)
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
"#;

impl CaseUnit {
    /// Instantiate slot placeholders (`{SLOT}`, `{TP}`, `{FP}`) for a concrete batch slot.
    pub fn render_for_slot(&self, slot: usize) -> String {
        let tp = format!("C{slot}");
        let fp = format!("c{slot}");
        let slot_s = slot.to_string();
        let subst = |s: &str| {
            s.replace("{SLOT}", &slot_s)
                .replace("{TP}", &tp)
                .replace("{FP}", &fp)
        };

        let mut out = String::new();
        out.push_str(&format!(
            "// seed: {} campaign: {} tags: [{}]\n",
            self.seed,
            self.campaign,
            self.tags.join(", ")
        ));
        for decl in &self.decls {
            out.push_str(&subst(decl));
            if !decl.ends_with('\n') {
                out.push('\n');
            }
            out.push('\n');
        }
        out.push_str(&subst(&self.case_sig));
        out.push_str(" {\n");
        for st in &self.stmts {
            for line in subst(st).lines() {
                out.push_str("    ");
                out.push_str(line);
                out.push('\n');
            }
        }
        out.push_str("    ");
        out.push_str(&subst(&self.ret_expr));
        out.push_str("\n}\n\n");
        out.push_str(&format!("test \"t_{slot}\" {{\n"));
        for line in subst(&self.test_body).lines() {
            out.push_str("    ");
            out.push_str(line);
            out.push('\n');
        }
        out.push_str("}\n");
        out
    }

    pub fn render_standalone(&self) -> String {
        let mut out = String::from(SHARED_PRELUDE);
        out.push('\n');
        out.push_str(&self.render_for_slot(0));
        out
    }
}

/// Render a batch of cases into a single compilable Blood source file.
pub fn render_batch(cases: &[CaseUnit]) -> String {
    let mut out = String::from(SHARED_PRELUDE);
    for (slot, unit) in cases.iter().enumerate() {
        out.push('\n');
        out.push_str(&unit.render_for_slot(slot));
    }
    out
}
