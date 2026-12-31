//! Generator verification & structural diversity telemetry (`bloodsmith verify-gen`).

use anyhow::{bail, Context, Result};
use bs_ast::AstStats;
use bs_exec::{OracleMode, Outcome, Runner, RunnerConfig};
use bs_gen::{generate_case, Campaign};
use rayon::prelude::*;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::time::Instant;

#[derive(Debug, Clone, Serialize)]
pub struct DiagCount {
    pub diagnostic: String,
    pub count: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct VerifyGenReport {
    pub campaign: String,
    pub oracle_mode: String,
    pub start_seed: u64,
    pub count: usize,
    pub elapsed_ms: u128,
    pub check_accepted: usize,
    pub check_rejected: usize,
    pub check_crashed: usize,
    pub check_timed_out: usize,
    pub check_accept_pct: f64,
    pub runtime_values: usize,
    pub runtime_traps: usize,
    pub non_trap_pct: f64,
    pub avg_loc: f64,
    pub avg_stmts: f64,
    pub avg_exprs: f64,
    pub avg_funcs: f64,
    pub avg_structs: f64,
    pub avg_safe_math_ops: f64,
    pub avg_raw_checked_ops: f64,
    pub max_cfg_depth: usize,
    pub max_expr_depth: usize,
    pub distinct_struct_counts: usize,
    pub distinct_fn_counts: usize,
    pub distinct_stmt_counts: usize,
    pub distinct_raw_checked_ops: usize,
    pub features_covered: Vec<String>,
    pub feature_counts: BTreeMap<String, usize>,
    pub top_diagnostics: Vec<DiagCount>,
}

struct SeedSample {
    loc: usize,
    ast_stats: Option<AstStats>,
    check_ok: bool,
    check_crashed: bool,
    check_timed_out: bool,
    diagnostics: Vec<String>,
    runtime_outcome: Option<Outcome>,
}

#[allow(clippy::too_many_arguments)]
pub fn run_verify_gen(
    runner_cfg: RunnerConfig,
    campaign: Campaign,
    start_seed: u64,
    count: usize,
    workers: usize,
    min_accept_pct: f64,
    min_non_trap_pct: f64,
) -> Result<VerifyGenReport> {
    if count == 0 {
        bail!("verify-gen --count must be at least 1");
    }

    let oracle_mode = if campaign.requires_native() {
        OracleMode::LlvmDev
    } else {
        OracleMode::Vm
    };

    let runner = Runner::new(runner_cfg);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers.max(1))
        .build()
        .context("build verify-gen worker pool")?;

    let start = Instant::now();
    let seeds: Vec<u64> = (0..count).map(|i| start_seed + (i as u64)).collect();

    let samples: Vec<SeedSample> = pool.install(|| {
        seeds
            .par_iter()
            .map(|&seed| evaluate_seed_sample(&runner, campaign, seed, oracle_mode))
            .collect::<Result<Vec<_>>>()
    })?;

    let report = aggregate_verify_report(
        campaign,
        oracle_mode,
        start_seed,
        start.elapsed().as_millis(),
        &samples,
    );

    eprintln!(
        "[verify-gen:{}] mode={} n={} | accept={:.2}% ({}/{}) crash={} | non-trap={:.2}% ({}/{}) | loc={:.1} stmts={:.1} raw_ops={:.1} | diversity(struct={}, fn={}, stmt={}, raw_op={}) | {}ms",
        report.campaign,
        report.oracle_mode,
        report.count,
        report.check_accept_pct,
        report.check_accepted,
        report.count,
        report.check_crashed,
        report.non_trap_pct,
        report.runtime_values,
        report.runtime_values + report.runtime_traps,
        report.avg_loc,
        report.avg_stmts,
        report.avg_raw_checked_ops,
        report.distinct_struct_counts,
        report.distinct_fn_counts,
        report.distinct_stmt_counts,
        report.distinct_raw_checked_ops,
        report.elapsed_ms
    );
    println!("{}", serde_json::to_string_pretty(&report)?);

    let mut failures = Vec::new();
    if report.check_crashed > 0 {
        failures.push(format!("check_crashed={} > 0", report.check_crashed));
    }
    if report.check_accept_pct < min_accept_pct {
        failures.push(format!(
            "check_accept_pct={:.2}% < min_accept_pct={:.2}%",
            report.check_accept_pct, min_accept_pct
        ));
    }
    if report.non_trap_pct < min_non_trap_pct {
        failures.push(format!(
            "non_trap_pct={:.2}% < min_non_trap_pct={:.2}%",
            report.non_trap_pct, min_non_trap_pct
        ));
    }
    if !failures.is_empty() {
        bail!("verify-gen gate failed: {}", failures.join("; "));
    }

    Ok(report)
}

fn evaluate_seed_sample(
    runner: &Runner,
    campaign: Campaign,
    seed: u64,
    oracle_mode: OracleMode,
) -> Result<SeedSample> {
    let unit = generate_case(campaign, seed);
    let src = unit.render_standalone();
    let loc = src.lines().count();
    let ast_stats = unit.ast_stats();

    let (check, runs) = runner.evaluate_single(&src, &[oracle_mode])?;
    let runtime_outcome = if check.ok {
        runs.into_iter()
            .next()
            .and_then(|r| r.outcomes.into_iter().next())
    } else {
        None
    };

    Ok(SeedSample {
        loc,
        ast_stats,
        check_ok: check.ok,
        check_crashed: check.crashed,
        check_timed_out: check.timed_out,
        diagnostics: check.diagnostics,
        runtime_outcome,
    })
}

fn aggregate_verify_report(
    campaign: Campaign,
    oracle_mode: OracleMode,
    start_seed: u64,
    elapsed_ms: u128,
    samples: &[SeedSample],
) -> VerifyGenReport {
    let count = samples.len();
    let denom = count.max(1) as f64;

    let mut check_accepted = 0usize;
    let mut check_rejected = 0usize;
    let mut check_crashed = 0usize;
    let mut check_timed_out = 0usize;
    let mut runtime_values = 0usize;
    let mut runtime_traps = 0usize;

    let mut sum_loc = 0usize;
    let mut stats_count = 0usize;
    let mut sum_stmts = 0usize;
    let mut sum_exprs = 0usize;
    let mut sum_funcs = 0usize;
    let mut sum_structs = 0usize;
    let mut sum_safe_math = 0usize;
    let mut sum_raw_checked = 0usize;
    let mut max_cfg_depth = 0usize;
    let mut max_expr_depth = 0usize;

    let mut distinct_structs = BTreeSet::new();
    let mut distinct_funcs = BTreeSet::new();
    let mut distinct_stmts = BTreeSet::new();
    let mut distinct_raw_ops = BTreeSet::new();
    let mut feature_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut diag_freq: HashMap<String, usize> = HashMap::new();

    for s in samples {
        sum_loc += s.loc;
        if let Some(ref st) = s.ast_stats {
            stats_count += 1;
            sum_stmts += st.stmts;
            sum_exprs += st.exprs;
            sum_funcs += st.functions;
            sum_structs += st.structs;
            sum_safe_math += st.safe_math_ops;
            sum_raw_checked += st.raw_checked_ops;
            max_cfg_depth = max_cfg_depth.max(st.max_cfg_depth);
            max_expr_depth = max_expr_depth.max(st.max_expr_depth);
            distinct_structs.insert(st.structs);
            distinct_funcs.insert(st.functions);
            distinct_stmts.insert(st.stmts);
            distinct_raw_ops.insert(st.raw_checked_ops);
            for feat in &st.features {
                *feature_counts.entry(feat.clone()).or_insert(0) += 1;
            }
        }

        if s.check_crashed {
            check_crashed += 1;
        } else if s.check_timed_out {
            check_timed_out += 1;
        } else if s.check_ok {
            check_accepted += 1;
        } else {
            check_rejected += 1;
        }

        if !s.check_ok {
            for d in &s.diagnostics {
                let key = normalize_diag_line(d);
                if !key.is_empty() {
                    *diag_freq.entry(key).or_insert(0) += 1;
                }
            }
        }

        if let Some(ref out) = s.runtime_outcome {
            match out {
                Outcome::Value { .. } => runtime_values += 1,
                Outcome::Trap { .. }
                | Outcome::SafetyViolation { .. }
                | Outcome::Failed { .. }
                | Outcome::Timeout
                | Outcome::Crash { .. }
                | Outcome::Gap { .. }
                | Outcome::Refused { .. }
                | Outcome::InvalidIr { .. }
                | Outcome::Missing => runtime_traps += 1,
                Outcome::IrVerified { .. } => {}
            }
        }
    }

    let mut top_diagnostics: Vec<DiagCount> = diag_freq
        .into_iter()
        .map(|(diagnostic, count)| DiagCount { diagnostic, count })
        .collect();
    top_diagnostics.sort_by(|a, b| {
        b.count
            .cmp(&a.count)
            .then_with(|| a.diagnostic.cmp(&b.diagnostic))
    });
    top_diagnostics.truncate(15);

    let stats_denom = stats_count.max(1) as f64;
    let rt_total = runtime_values + runtime_traps;
    let check_accept_pct = round2((check_accepted as f64) * 100.0 / denom);
    let non_trap_pct = if rt_total == 0 {
        0.0
    } else {
        round2((runtime_values as f64) * 100.0 / (rt_total as f64))
    };

    let features_covered: Vec<String> = feature_counts.keys().cloned().collect();

    VerifyGenReport {
        campaign: campaign.name().to_string(),
        oracle_mode: oracle_mode.name().to_string(),
        start_seed,
        count,
        elapsed_ms,
        check_accepted,
        check_rejected,
        check_crashed,
        check_timed_out,
        check_accept_pct,
        runtime_values,
        runtime_traps,
        non_trap_pct,
        avg_loc: round2((sum_loc as f64) / denom),
        avg_stmts: round2((sum_stmts as f64) / stats_denom),
        avg_exprs: round2((sum_exprs as f64) / stats_denom),
        avg_funcs: round2((sum_funcs as f64) / stats_denom),
        avg_structs: round2((sum_structs as f64) / stats_denom),
        avg_safe_math_ops: round2((sum_safe_math as f64) / stats_denom),
        avg_raw_checked_ops: round2((sum_raw_checked as f64) / stats_denom),
        max_cfg_depth,
        max_expr_depth,
        distinct_struct_counts: distinct_structs.len(),
        distinct_fn_counts: distinct_funcs.len(),
        distinct_stmt_counts: distinct_stmts.len(),
        distinct_raw_checked_ops: distinct_raw_ops.len(),
        features_covered,
        feature_counts,
        top_diagnostics,
    }
}

fn normalize_diag_line(diag: &str) -> String {
    let first = diag.trim().lines().next().unwrap_or("").trim();
    first.chars().take(140).collect()
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aggregate_verify_report_tracks_diversity_and_rates() {
        let mut s1 = AstStats {
            structs: 3,
            functions: 5,
            stmts: 22,
            exprs: 70,
            max_cfg_depth: 3,
            max_expr_depth: 4,
            safe_math_ops: 6,
            raw_checked_ops: 9,
            ..Default::default()
        };
        s1.features.insert("generics".into());
        s1.features.insert("raw_checked_arith".into());

        let mut s2 = AstStats {
            structs: 5,
            functions: 7,
            stmts: 31,
            exprs: 95,
            max_cfg_depth: 4,
            max_expr_depth: 5,
            safe_math_ops: 8,
            raw_checked_ops: 14,
            ..Default::default()
        };
        s2.features.insert("generics".into());
        s2.features.insert("refined".into());

        let samples = vec![
            SeedSample {
                loc: 120,
                ast_stats: Some(s1),
                check_ok: true,
                check_crashed: false,
                check_timed_out: false,
                diagnostics: vec![],
                runtime_outcome: Some(Outcome::Value {
                    value: "123".into(),
                }),
            },
            SeedSample {
                loc: 160,
                ast_stats: Some(s2),
                check_ok: true,
                check_crashed: false,
                check_timed_out: false,
                diagnostics: vec![],
                runtime_outcome: Some(Outcome::Trap {
                    trap: "integer_overflow".into(),
                }),
            },
            SeedSample {
                loc: 80,
                ast_stats: None,
                check_ok: false,
                check_crashed: false,
                check_timed_out: false,
                diagnostics: vec!["E0123: borrow conflict".into()],
                runtime_outcome: None,
            },
        ];

        let r = aggregate_verify_report(Campaign::SynthFull, OracleMode::Vm, 1, 500, &samples);
        assert_eq!(r.count, 3);
        assert_eq!(r.check_accepted, 2);
        assert_eq!(r.check_rejected, 1);
        assert_eq!(r.check_crashed, 0);
        assert_eq!(r.check_accept_pct, 66.67);
        assert_eq!(r.runtime_values, 1);
        assert_eq!(r.runtime_traps, 1);
        assert_eq!(r.non_trap_pct, 50.0);
        assert_eq!(r.distinct_struct_counts, 2);
        assert_eq!(r.distinct_fn_counts, 2);
        assert_eq!(r.distinct_stmt_counts, 2);
        assert_eq!(r.distinct_raw_checked_ops, 2);
        assert_eq!(r.max_cfg_depth, 4);
        assert_eq!(r.max_expr_depth, 5);
        assert_eq!(
            r.features_covered,
            vec!["generics", "raw_checked_arith", "refined"]
        );
        assert_eq!(r.top_diagnostics.len(), 1);
        assert_eq!(r.top_diagnostics[0].diagnostic, "E0123: borrow conflict");
    }
}
