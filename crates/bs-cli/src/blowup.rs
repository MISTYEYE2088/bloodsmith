//! Compiler Algorithmic Complexity & Memory Blowup Oracle (`bloodsmith hunt-blowup`).
//!
//! Targets exponential / super-quadratic compiler hangs and OOMs (`#12568`, `#12565`, `#12564`,
//! `#12018` classes) across 7 parameterized Blood families whose source size AND runtime data size
//! scale linearly in `N`, so any super-quadratic wall-time or peak-RSS explosion in `blood check`
//! (or `--emit ir`) is an unmistakable compiler complexity bug!

use crate::io::RunStore;
use anyhow::Result;
use bs_exec::{FindingKind, Runner, RunnerConfig};
use serde::Serialize;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy)]
pub struct BlowupFamily {
    pub name: &'static str,
    pub steps: &'static [usize],
    pub generator: fn(usize) -> String,
}

pub const ALL_BLOWUP_FAMILIES: &[BlowupFamily] = &[
    BlowupFamily {
        name: "derive_vec_dag",
        steps: &[4, 8, 12, 16, 20],
        generator: gen_derive_vec_dag,
    },
    BlowupFamily {
        name: "multi_exit_owned_drops",
        steps: &[16, 32, 48, 64, 80, 96],
        generator: gen_multi_exit_owned_drops,
    },
    BlowupFamily {
        name: "defer_return_matrix",
        steps: &[40, 60, 80, 100, 120, 140],
        generator: gen_defer_return_matrix,
    },
    BlowupFamily {
        name: "nested_defer_errdefer",
        steps: &[6, 10, 14, 18, 22, 26],
        generator: gen_nested_defer_errdefer,
    },
    BlowupFamily {
        name: "tuple_type_dag_infer",
        steps: &[4, 8, 12, 16, 20, 24],
        generator: gen_tuple_type_dag_infer,
    },
    BlowupFamily {
        name: "prover_branch_join",
        steps: &[8, 16, 24, 32, 48],
        generator: gen_prover_branch_join,
    },
    BlowupFamily {
        name: "view_origin_fanout",
        steps: &[6, 12, 18, 24, 32],
        generator: gen_view_origin_fanout,
    },
    BlowupFamily {
        name: "generic_fn_chain",
        steps: &[4, 8, 12, 16, 20],
        generator: gen_generic_fn_chain,
    },
    BlowupFamily {
        name: "match_arm_owned_locals",
        steps: &[8, 16, 24, 32, 40],
        generator: gen_match_arm_owned_locals,
    },
    BlowupFamily {
        name: "inline_closure_chain",
        steps: &[4, 6, 8, 10, 12],
        generator: gen_inline_closure_chain,
    },
];

#[derive(Debug, Clone, Serialize)]
pub struct BlowupPoint {
    pub n: usize,
    pub loc: usize,
    pub ok: bool,
    pub crashed: bool,
    pub timed_out: bool,
    pub elapsed_ms: u128,
    pub peak_rss_mb: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct BlowupFamilyReport {
    pub family: String,
    pub points: Vec<BlowupPoint>,
    pub flagged: bool,
    pub reason: Option<String>,
}

/// Run all (or selected) scaling complexity families against `runner_cfg`, recording any
/// crash, timeout, RSS explosion (> `rss_limit_mb`), or super-quadratic step blowup as a
/// standalone finding in `RunStore`.
#[allow(clippy::too_many_arguments)]
pub fn run_hunt_blowup(
    runner_cfg: RunnerConfig,
    families_filter: Option<String>,
    also_build_ir: bool,
    rss_limit_mb: u64,
    time_limit_ms: u128,
    out_dir: PathBuf,
) -> Result<Vec<BlowupFamilyReport>> {
    let compiler = runner_cfg.compiler.clone();
    let per_step_timeout_sec = runner_cfg.timeout_sec;
    let runner = Runner::new(runner_cfg);
    let mut store = RunStore::open(
        &out_dir,
        &compiler,
        1,
        false,
        serde_json::json!({
            "mode": "hunt-blowup",
            "per_step_timeout_sec": per_step_timeout_sec,
            "rss_limit_mb": rss_limit_mb,
            "time_limit_ms": time_limit_ms,
        }),
    )?;

    let selected: Vec<&BlowupFamily> = match families_filter {
        Some(ref f) if !f.trim().is_empty() => {
            let names: Vec<&str> = f
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            ALL_BLOWUP_FAMILIES
                .iter()
                .filter(|fam| names.contains(&fam.name))
                .collect()
        }
        _ => ALL_BLOWUP_FAMILIES.iter().collect(),
    };

    let mut reports = Vec::new();
    for (fidx, fam) in selected.iter().enumerate() {
        let mut points = Vec::new();
        let mut flagged = false;
        let mut flag_reason: Option<String> = None;

        for &n in fam.steps {
            let src = (fam.generator)(n);
            let loc = src.lines().count();
            let tmp = runner.make_temp_dir()?;
            let pkg = tmp.path().join("pkg");
            let db = tmp.path().join("db");
            Runner::write_package(&pkg, "bsblow", &src)?;

            let ck = runner.run_check(&pkg, &db, false, per_step_timeout_sec)?;
            let mut total_elapsed_ms = ck.elapsed_ms;
            let mut rss_bytes = ck.peak_rss_bytes;
            let mut timed_out = ck.timed_out;
            let mut crashed = ck.crashed;
            let mut ir_detail: Option<String> = None;

            if also_build_ir && ck.ok && !ck.crashed && !ck.timed_out {
                let t_ir = std::time::Instant::now();
                let ir_run = runner.run_mode(&pkg, &db, bs_exec::OracleMode::LlvmIrVerify, 1)?;
                let ir_ms = t_ir.elapsed().as_millis();
                total_elapsed_ms = total_elapsed_ms.saturating_add(ir_ms);
                if ir_run.timed_out {
                    timed_out = true;
                    ir_detail = Some(format!("build_ir_timeout({ir_ms}ms)"));
                } else {
                    match &ir_run.outcomes[0] {
                        bs_exec::Outcome::Crash { detail } => {
                            crashed = true;
                            ir_detail = Some(detail.clone());
                        }
                        bs_exec::Outcome::InvalidIr { detail } => {
                            crashed = true;
                            ir_detail = Some(format!("INVALID_IR: {detail}"));
                        }
                        _ => {}
                    }
                }
                let _ = rss_bytes;
                rss_bytes = ck.peak_rss_bytes;
            }

            let rss_mb = (rss_bytes as f64) / (1024.0 * 1024.0);
            let pt = BlowupPoint {
                n,
                loc,
                ok: ck.ok,
                crashed,
                timed_out,
                elapsed_ms: total_elapsed_ms,
                peak_rss_mb: (rss_mb * 10.0).round() / 10.0,
            };
            eprintln!(
                "[blowup:{}] N={n:2} loc={loc:4} | ok={} crash={} to={} | time={}ms | rss={:.1}MiB",
                fam.name, pt.ok, pt.crashed, pt.timed_out, pt.elapsed_ms, pt.peak_rss_mb
            );
            points.push(pt.clone());

            // Check blowup / crash / timeout thresholds!
            let mut hit_kind: Option<FindingKind> = None;
            let mut reason: Option<String> = None;
            if crashed {
                hit_kind = Some(FindingKind::CompilerCrash);
                reason = Some(format!(
                    "compiler_crash_at_N={n}: {}",
                    ir_detail
                        .or_else(|| ck.diagnostics.first().cloned())
                        .unwrap_or_default()
                ));
            } else if timed_out {
                hit_kind = Some(FindingKind::ComplexityBlowup);
                reason = Some(format!(
                    "timeout_at_N={n} (>{per_step_timeout_sec}s, rss={:.1}MiB, loc={loc})",
                    rss_mb
                ));
            } else if rss_mb >= (rss_limit_mb as f64) {
                hit_kind = Some(FindingKind::ComplexityBlowup);
                reason = Some(format!(
                    "rss_blowup_at_N={n}: {:.1}MiB >= {rss_limit_mb}MiB (time={}ms, loc={loc})",
                    rss_mb, total_elapsed_ms
                ));
            } else if total_elapsed_ms >= time_limit_ms {
                hit_kind = Some(FindingKind::ComplexityBlowup);
                reason = Some(format!(
                    "time_blowup_at_N={n}: {}ms >= {time_limit_ms}ms (rss={:.1}MiB, loc={loc})",
                    total_elapsed_ms, rss_mb
                ));
            } else if points.len() >= 3 {
                // Detect super-quadratic growth across consecutive points once time > 1500ms!
                let prev = &points[points.len() - 2];
                if pt.elapsed_ms > 1500 && prev.elapsed_ms > 150 {
                    let ratio = (pt.elapsed_ms as f64) / (prev.elapsed_ms as f64);
                    let n_ratio = (pt.n as f64) / (prev.n.max(1) as f64);
                    if ratio > (n_ratio.powi(3) * 2.5).max(6.0) {
                        hit_kind = Some(FindingKind::ComplexityBlowup);
                        reason = Some(format!(
                            "super_cubic_growth_at_N={n}: {}ms -> {}ms ({:.1}x for N {}->{}, rss={:.1}MiB)",
                            prev.elapsed_ms, pt.elapsed_ms, ratio, prev.n, pt.n, rss_mb
                        ));
                    }
                }
            }

            if let (Some(kind), Some(rsn)) = (hit_kind, reason) {
                flagged = true;
                flag_reason = Some(rsn.clone());
                let sig = format!(
                    "blowup:{}:N={n}:{}",
                    fam.name,
                    rsn.chars().take(80).collect::<String>()
                );
                let tags = vec!["blowup".into(), fam.name.into(), format!("N={n}")];
                if let Some((bug_id, fp)) =
                    store.register_hit_fingerprint("blowup", &kind, &sig, &tags)
                {
                    let mut outcomes = HashMap::new();
                    outcomes.insert("check_elapsed_ms".into(), pt.elapsed_ms.to_string());
                    outcomes.insert("peak_rss_mb".into(), format!("{:.1}", pt.peak_rss_mb));
                    outcomes.insert("check_ok".into(), pt.ok.to_string());
                    outcomes.insert("reason".into(), rsn.clone());
                    let entry = store.drop_blood_finding(
                        &bug_id,
                        &fp,
                        (fidx as u64) * 1000 + (n as u64),
                        "blowup",
                        kind,
                        &sig,
                        &tags,
                        &outcomes,
                        &src,
                        None,
                        None,
                        loc,
                        loc,
                        Some(serde_json::json!({ "points": points })),
                    )?;
                    eprintln!(
                        "[HIT-BLOWUP] {} ({}) N={n} -> {}",
                        entry.bug_id, fam.name, entry.primary_file
                    );
                }
                break; // Don't OOM host by pushing larger N after already blowing up!
            }
        }

        reports.push(BlowupFamilyReport {
            family: fam.name.to_string(),
            points,
            flagged,
            reason: flag_reason,
        });
    }

    store.save_checkpoint(0)?;
    println!("{}", serde_json::to_string_pretty(&reports)?);
    Ok(reports)
}

// =========================================================================
// 7 Linear-Size Scaling Families for Compiler Complexity Blowup Detection
// =========================================================================

/// Family 1: DAG of N `@derive(Eq, Ord, Hash, Show)` structs holding `Vec<S_{k-1}>`
/// (constant 48B runtime layout per struct, linear source size; tests `@derive`/coherence/trait DAG scaling).
fn gen_derive_vec_dag(n: usize) -> String {
    let mut s = String::from("namespace bsblow\n\n@derive(Eq, Ord, Hash, Show)\npub struct S0 { pub a: u64, pub b: str }\n\n");
    for k in 1..=n {
        let _ = writeln!(
            s,
            "@derive(Eq, Ord, Hash, Show)\npub struct S{k} {{ pub left: Vec<S{p}>, pub right: Vec<S{p}>, pub tag: u64 }}",
            p = k - 1
        );
    }
    let _ = writeln!(
        s,
        "\npub fn case_0() -> u64 {{\n    let x: S{n} = S{n} {{ left: [], right: [], tag: {n}u64 }}\n    let y: S{n} = S{n} {{ left: [], right: [], tag: {n}u64 }}\n    let eq: bool = x == y\n    let h: u64 = std.Hash.hash(x)\n    if eq {{ h }} else {{ 0u64 }}\n}}\n\ntest \"t_0\" {{\n    assert case_0() == case_0()\n}}"
    );
    s
}

/// Family 2: Function with N live owned `str` locals, N conditional early exits (`return` / `fail`),
/// `defer`, and `errdefer` — tests drop-elaboration & ownership liveness CFG blowup.
fn gen_multi_exit_owned_drops(n: usize) -> String {
    let mut s = String::from(
        "namespace bsblow\n\npub enum DropErr { Code { v: u64 } }\n\npub fn multi_drop(k: u64) -> u64 fails { DropErr } {\n    let acc: u64 = k\n",
    );
    for i in 0..n {
        let _ = writeln!(
            s,
            "    let s{i}: str = \"owned-heap-buffer-item-{i}-0123456789\""
        );
        let _ = writeln!(s, "    defer {{ acc ^= s{i}.len() }}");
        if i % 3 == 0 {
            let _ = writeln!(s, "    errdefer {{ acc ^= {i}u64 }}");
        }
        let _ = writeln!(s, "    if k == {}u64 {{ return acc ^ s{i}.len() }}", i + 1);
        if i % 2 == 1 {
            let _ = writeln!(
                s,
                "    if k == {}u64 {{ fail DropErr.Code {{ v: acc ^ s{i}.len() }} }}",
                i + 100
            );
        }
    }
    s.push_str("    acc\n}\n\npub fn case_0() -> u64 {\n    try { multi_drop(999u64)? } catch { DropErr.Code { v } => v }\n}\n\ntest \"t_0\" {\n    assert case_0() == case_0()\n}\n");
    s
}

/// Family 2b: Flat scalar `defer` + `match` early `return`s (zero nesting, zero strings —
/// exposes Θ(D²·E²) memory/time blowup in `blood check` vs O(D+E) for `defer` + `?`).
fn gen_defer_return_matrix(n: usize) -> String {
    let mut s = String::from(
        "namespace bsblow\n\npub fn dispatch(k: u64) -> u64 {\n    let acc: u64 = k\n",
    );
    for i in 0..n {
        let _ = writeln!(s, "    defer {{ acc ^= {i}u64 }}");
    }
    s.push_str("    match k {\n");
    for i in 0..n {
        let _ = writeln!(s, "        {i}u64 => return acc ^ {i}u64,");
    }
    s.push_str("        _ => acc,\n    }\n}\n\npub fn case_0() -> u64 { dispatch(5u64) }\n\ntest \"t_0\" { assert case_0() == case_0() }\n");
    s
}

/// Family 3: N sequential guarded `if` diamond branches feeding RAW checked arithmetic & `arr[x]`
/// — tests Blood's BIR numeric prover path-splitting & interval join scaling!
fn gen_prover_branch_join(n: usize) -> String {
    let mut s = String::from(
        "namespace bsblow\n\npub fn prove_chain(a: i32, b: i32, arr: [u64; 8]) -> u64 requires a >= 0i32 && a <= 100i32 && b >= 1i32 && b <= 10i32 {\n    let x: i32 = a\n    let idx: u64 = 0u64\n    let acc: u64 = 0u64\n",
    );
    for i in 0..n {
        let _ = writeln!(
            s,
            "    if (x + {i}i32) % 2i32 == 0i32 {{\n        x = (x + b) % 50i32\n        idx = (idx + 1u64) % 8u64\n    }} else {{\n        x = (x + 3i32) % 50i32\n        idx = (idx + 3u64) % 8u64\n    }}\n    acc = acc.wrapping_add(arr[idx]).wrapping_add((x / b).to_u64())",
        );
    }
    s.push_str("    acc\n}\n\npub fn case_0() -> u64 {\n    let arr: [u64; 8] = [1u64, 2u64, 3u64, 4u64, 5u64, 6u64, 7u64, 8u64]\n    prove_chain(17i32, 3i32, arr)\n}\n\ntest \"t_0\" {\n    assert case_0() == case_0()\n}\n");
    s
}

/// Family 4: Chained `view str` origin-set fanout across N owned strings & conditional branches
/// — tests Blood's view-origin tracking & alias/conflict checking scaling!
fn gen_view_origin_fanout(n: usize) -> String {
    let mut s = String::from("namespace bsblow\n\npub fn pick_view(");
    let params: Vec<String> = (0..n).map(|i| format!("a{i}: str")).collect();
    let origins: Vec<String> = (0..n).map(|i| format!("a{i}")).collect();
    let _ = writeln!(
        s,
        "{}, sel: u64) -> view str from {{ {} }} {{",
        params.join(", "),
        origins.join(", ")
    );
    s.push_str("    let cur: view str = a0[0u64..4u64]\n");
    for i in 1..n {
        let _ = writeln!(s, "    if sel == {i}u64 {{ cur = a{i}[0u64..4u64] }}");
    }
    s.push_str("    cur\n}\n\npub fn case_0() -> u64 {\n");
    for i in 0..n {
        let _ = writeln!(
            s,
            "    let s{i}: str = \"view-origin-fanout-string-{i}-012345\""
        );
    }
    let args: Vec<String> = (0..n).map(|i| format!("s{i}")).collect();
    let _ = writeln!(
        s,
        "    let v: view str = pick_view({}, {}u64)\n    v.len()\n}}\n\ntest \"t_0\" {{\n    assert case_0() == 4u64\n}}",
        args.join(", "),
        n / 2
    );
    s
}

/// Family 5: Chain of N generic functions calling each other through nested `Wrap<T>`
/// — tests generic monomorphization / type substitution / specialization table scaling!
fn gen_generic_fn_chain(n: usize) -> String {
    let mut s = String::from(
        "namespace bsblow\n\n@derive(Copy, Eq)\npub struct Box1<T> { pub a: T, pub b: u64 }\n\npub trait Eval { fn eval(s: Self) -> u64; }\nimpl Eval for u64 { fn eval(s: u64) -> u64 { s } }\nimpl<T: Eval> Eval for Box1<T> { fn eval(s: Box1<T>) -> u64 { s.a.eval().wrapping_add(s.b) } }\n\n",
    );
    s.push_str("pub fn step_0<T: Eval>(x: T) -> u64 { x.eval() }\n");
    for k in 1..=n {
        let _ = writeln!(
            s,
            "pub fn step_{k}<T: Eval + std.Copy>(x: T) -> u64 {{\n    let w: Box1<T> = Box1<T> {{ a: x, b: {k}u64 }}\n    step_{p}<Box1<T>>(w).wrapping_add(step_{p}<T>(x))\n}}",
            p = k - 1
        );
    }
    let _ = writeln!(
        s,
        "\npub fn case_0() -> u64 {{\n    step_{n}<u64>(7u64)\n}}\n\ntest \"t_0\" {{\n    assert case_0() == case_0()\n}}"
    );
    s
}

/// Family 6: N-variant enum matched with N arms binding owned fields + mutating outer state
/// — tests match-exhaustiveness, decision-tree compilation, and BIR block-merge scaling!
fn gen_match_arm_owned_locals(n: usize) -> String {
    let mut s = String::from("namespace bsblow\n\npub enum BigEnum {\n");
    for i in 0..n {
        let _ = writeln!(s, "    V{i} {{ a: u64, b: str, c: i32 }},");
    }
    s.push_str("}\n\npub fn dispatch(e: BigEnum, mut acc: u64) -> u64 {\n    match e {\n");
    for i in 0..n {
        let _ = writeln!(
            s,
            "        BigEnum.V{i} {{ a, b, c }} => {{\n            let tmp: str = b.clone()\n            acc = acc.wrapping_add(a).wrapping_add(tmp.len()).wrapping_add(c.to_u64())\n            acc\n        }}",
        );
    }
    s.push_str("    }\n}\n\npub fn case_0() -> u64 {\n    let acc: u64 = 1u64\n    let e: BigEnum = BigEnum.V0 { a: 7u64, b: \"hello-big-enum-variant-payload\", c: 3i32 }\n    dispatch(e, mut acc)\n}\n\ntest \"t_0\" {\n    assert case_0() == case_0()\n}\n");
    s
}

/// Family 8: N nested `if` / `try` scopes each registering `defer` + `errdefer` + owned `str`
/// — tests whether drop-block / unwind-edge generation scales linearly or exponentially with nesting depth!
fn gen_nested_defer_errdefer(n: usize) -> String {
    let mut s = String::from(
        "namespace bsblow\n\npub enum NestErr { Hit { k: u64 } }\n\npub fn nested_drop(k: u64) -> u64 fails { NestErr } {\n    let acc: u64 = k\n",
    );
    for i in 0..n {
        let _ = writeln!(
            s,
            "    let d{i}: str = \"nested-defer-owned-str-{i}-0123456\""
        );
        let _ = writeln!(s, "    defer {{ acc ^= d{i}.len() }}");
        let _ = writeln!(s, "    errdefer {{ acc ^= {i}u64 }}");
        let _ = writeln!(
            s,
            "    if k == {}u64 {{ fail NestErr.Hit {{ k: acc }} }}",
            i + 1
        );
        let _ = writeln!(s, "    if k != {}u64 {{", i + 200);
    }
    s.push_str("    acc ^= 1u64\n");
    for _ in 0..n {
        s.push_str("    }\n");
    }
    s.push_str("    acc\n}\n\npub fn case_0() -> u64 {\n    try { nested_drop(999u64)? } catch { NestErr.Hit { k } => k }\n}\n\ntest \"t_0\" {\n    assert case_0() == case_0()\n}\n");
    s
}

/// Family 9: Type-inference DAG via `Vec` / `Box` (`let x_k = [x_{k-1}, x_{k-1}]` or `Box` pairs)
/// — linear source size & tiny runtime heap, tests type-interner sharing vs exponential AST/type expansion (`#12568` class)!
fn gen_tuple_type_dag_infer(n: usize) -> String {
    let mut s = String::from(
        "namespace bsblow\n\npub struct Pair<A, B> { pub a: A, pub b: B }\n\npub fn pair_id<T>(move x: T) -> Pair<Box<T>, u64> {\n    Pair<Box<T>, u64> { a: Box.new(move x), b: 1u64 }\n}\n\npub fn dag_infer() -> u64 {\n    let x0: u64 = 7u64\n",
    );
    for i in 1..=n {
        let p = i - 1;
        let _ = writeln!(s, "    let x{i} = pair_id(move x{p})");
    }
    let _ = writeln!(
        s,
        "    x{n}.b\n}}\n\npub fn case_0() -> u64 {{ dag_infer() }}\n\ntest \"t_0\" {{ assert case_0() == 1u64 }}"
    );
    s
}

/// Family 7: Chained `@inline` higher-order functions passing capturing closures
/// — tests `@inline` closure splicing & ownership re-checking scaling!
fn gen_inline_closure_chain(n: usize) -> String {
    let mut s = String::from("namespace bsblow\n\n");
    s.push_str("@inline\npub fn ho_0(x: u64, f: (u64) -> u64) -> u64 { f(x) }\n");
    for k in 1..=n {
        let _ = writeln!(
            s,
            "@inline\npub fn ho_{k}(x: u64, f: (u64) -> u64) -> u64 {{\n    let local_{k}: u64 = x.wrapping_add({k}u64)\n    ho_{p}(local_{k}, {{ v => f(v).wrapping_add(local_{k}) }})\n}}",
            p = k - 1
        );
    }
    let _ = writeln!(
        s,
        "\npub fn case_0() -> u64 {{\n    let base: u64 = 11u64\n    ho_{n}(base, {{ v => v.wrapping_mul(3u64).wrapping_add(base) }})\n}}\n\ntest \"t_0\" {{\n    assert case_0() == case_0()\n}}"
    );
    s
}
