use anyhow::{Context, Result};
use bs_ast::{render_batch, AstStats, CaseUnit, Program};
use bs_exec::{
    analyze_slot, extract_rejected_slots, summarize_slot_outcomes, FindingKind, ModeRun,
    OracleMode, Outcome, Runner, RunnerConfig,
};
use bs_gen::{
    csmith_ast::generate_csmith_program,
    ctx::GenConfig,
    emi::{instrument_for_emi_probe, mutate_emi_variant},
    generate_case,
    inc_ast::generate_inc_ast_scenario,
    Campaign,
};
use bs_reduce::{reduce_case, reduce_inc_scenario, reduce_program_with_oracle};
use clap::{Parser, Subcommand, ValueEnum};
use rayon::prelude::*;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;
use tempfile::TempDir;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliCampaign {
    Soundness,
    Prover,
    AbiDiff,
    SimdClosure,
    Csmith,
    OwnGraph,
    DeriveRoundtrip,
    Mixed,
}

impl From<CliCampaign> for Campaign {
    fn from(value: CliCampaign) -> Self {
        match value {
            CliCampaign::Soundness => Campaign::Soundness,
            CliCampaign::Prover => Campaign::Prover,
            CliCampaign::AbiDiff => Campaign::AbiDiff,
            CliCampaign::SimdClosure => Campaign::SimdClosure,
            CliCampaign::Csmith => Campaign::Csmith,
            CliCampaign::OwnGraph => Campaign::OwnGraph,
            CliCampaign::DeriveRoundtrip => Campaign::DeriveRoundtrip,
            CliCampaign::Mixed => Campaign::Mixed,
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "bloodsmith",
    version,
    about = "Csmith-grade typed AST fuzzer, profiled EMI engine, incremental soundness fuzzer, and AST reducer for Blood"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Print a single generated Blood program (or its typed AST JSON) for inspection.
    Emit {
        #[arg(long, value_enum, default_value_t = CliCampaign::Csmith)]
        campaign: CliCampaign,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        /// Emit serialized `bs_ast::Program` JSON instead of Blood source (for AST-backed campaigns).
        #[arg(long)]
        json_ast: bool,
    },
    /// Generator quality gate: verify `blood check` acceptance rate, runtime non-trap rate, and AST richness.
    VerifyGen {
        #[arg(long, value_enum, default_value_t = CliCampaign::Csmith)]
        campaign: CliCampaign,
        #[arg(long, default_value = "blood")]
        compiler: PathBuf,
        #[arg(long)]
        std_store: Option<PathBuf>,
        #[arg(long)]
        blood_cc: Option<PathBuf>,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long, default_value_t = 64)]
        count: u64,
        #[arg(long, default_value_t = 4)]
        workers: usize,
        #[arg(long, default_value_t = 20)]
        timeout: u64,
        #[arg(long, default_value_t = 2)]
        blood_jobs: usize,
        /// Fail with non-zero exit code if check acceptance falls below this percentage.
        #[arg(long, default_value_t = 98.0)]
        min_accept_pct: f64,
        /// Fail with non-zero exit code if non-trap Value completion falls below this percentage.
        #[arg(long, default_value_t = 95.0)]
        min_non_trap_pct: f64,
    },
    /// Run a batched, multi-core, multi-oracle bug hunting sweep.
    Hunt {
        #[arg(long, value_enum, default_value_t = CliCampaign::Csmith)]
        campaign: CliCampaign,
        #[arg(long, default_value = "blood")]
        compiler: PathBuf,
        #[arg(long)]
        std_store: Option<PathBuf>,
        #[arg(long)]
        blood_cc: Option<PathBuf>,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long, default_value_t = 64)]
        count: u64,
        #[arg(long, default_value_t = 8)]
        batch: usize,
        #[arg(long, default_value_t = 4)]
        workers: usize,
        #[arg(long, default_value = "vm,llvm-dev,llvm-rel,x64")]
        modes: String,
        #[arg(long, default_value_t = 20)]
        timeout: u64,
        #[arg(long, default_value_t = 2)]
        blood_jobs: usize,
        #[arg(long, default_value = "./repros")]
        out: PathBuf,
        #[arg(long, default_value_t = 80)]
        max_reduce_calls: usize,
        #[arg(long)]
        no_reduce: bool,
    },
    /// Run Profiled EMI (Equivalence Modulo Inputs) differential fuzzing on typed ASTs.
    HuntEmi {
        #[arg(long, default_value = "blood")]
        compiler: PathBuf,
        #[arg(long)]
        std_store: Option<PathBuf>,
        #[arg(long)]
        blood_cc: Option<PathBuf>,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long, default_value_t = 32)]
        count: u64,
        #[arg(long, default_value_t = 2)]
        variants: usize,
        #[arg(long, default_value_t = 4)]
        workers: usize,
        #[arg(long, default_value = "vm,llvm-dev,llvm-rel,x64")]
        modes: String,
        #[arg(long, default_value_t = 20)]
        timeout: u64,
        #[arg(long, default_value_t = 2)]
        blood_jobs: usize,
        #[arg(long, default_value = "./repros-emi")]
        out: PathBuf,
        #[arg(long, default_value_t = 60)]
        max_reduce_calls: usize,
        #[arg(long)]
        no_reduce: bool,
    },
    /// Run warm-vs-cold 4-file AST incremental compilation soundness fuzzing (both `blood test` & `blood run --dev`).
    HuntInc {
        #[arg(long, default_value = "blood")]
        compiler: PathBuf,
        #[arg(long)]
        std_store: Option<PathBuf>,
        #[arg(long)]
        blood_cc: Option<PathBuf>,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long, default_value_t = 32)]
        count: u64,
        #[arg(long, default_value_t = 4)]
        edits: usize,
        #[arg(long, default_value_t = 4)]
        workers: usize,
        #[arg(long, default_value = "vm,llvm-dev,x64")]
        modes: String,
        /// Also compare warm vs cold `blood run --dev incws.main` in addition to `blood test`.
        #[arg(long)]
        check_dev_run: bool,
        /// Automatically minimize any failing multi-step edit chain to a minimal 2-step repro.
        #[arg(long, default_value_t = true)]
        minimize: bool,
        #[arg(long, default_value_t = 25)]
        timeout: u64,
        #[arg(long, default_value_t = 2)]
        blood_jobs: usize,
        #[arg(long, default_value = "./repros-inc")]
        out: PathBuf,
    },
    /// Offline AST-aware reducer for a saved `program.json` repro.
    Reduce {
        #[arg(long)]
        program: PathBuf,
        #[arg(long, default_value = "blood")]
        compiler: PathBuf,
        #[arg(long)]
        std_store: Option<PathBuf>,
        #[arg(long)]
        blood_cc: Option<PathBuf>,
        #[arg(long, default_value = "vm,llvm-dev,llvm-rel,x64")]
        modes: String,
        #[arg(long, default_value_t = 20)]
        timeout: u64,
        #[arg(long, default_value_t = 2)]
        blood_jobs: usize,
        #[arg(long, default_value_t = 150)]
        max_calls: usize,
        #[arg(long)]
        out: PathBuf,
    },
}

#[derive(Debug, Default, Serialize)]
struct HuntSummary {
    campaign: String,
    compiler: String,
    modes: Vec<String>,
    workers: usize,
    generated: u64,
    check_accepted: u64,
    check_rejected: u64,
    check_crashed: u64,
    check_accept_pct: f64,
    executed_ok: u64,
    runtime_values: u64,
    runtime_traps: u64,
    non_trap_pct: f64,
    findings_total: u64,
    findings_unique: u64,
    elapsed_ms: u128,
    repros: Vec<SavedFinding>,
}

#[derive(Debug, Serialize)]
struct SavedFinding {
    seed: u64,
    kind: FindingKind,
    fingerprint: String,
    signature: String,
    tags: Vec<String>,
    outcomes: HashMap<String, String>,
    original_lines: usize,
    reduced_lines: usize,
    repro_dir: String,
}

#[derive(Debug, Default, Serialize)]
struct VerifyGenReport {
    campaign: String,
    compiler: String,
    generated: u64,
    check_accepted: u64,
    check_rejected: u64,
    check_crashed: u64,
    check_accept_pct: f64,
    runtime_values: u64,
    runtime_traps: u64,
    runtime_other: u64,
    non_trap_pct: f64,
    avg_loc: f64,
    avg_stmts: f64,
    avg_exprs: f64,
    avg_funcs: f64,
    avg_structs: f64,
    avg_safe_math_ops: f64,
    max_cfg_depth: usize,
    max_expr_depth: usize,
    features_covered: Vec<String>,
    top_diagnostics: Vec<(String, usize, u64)>,
    elapsed_ms: u128,
    passed_gate: bool,
}

#[derive(Debug, Default, Serialize)]
struct EmiSummary {
    compiler: String,
    modes: Vec<String>,
    seeds_generated: u64,
    probes_ok: u64,
    probes_failed: u64,
    variants_tested: u64,
    variants_check_ok: u64,
    variants_check_rejected: u64,
    total_dead_branches_found: u64,
    total_branches_mutated: u64,
    total_live_stmts_wrapped: u64,
    mismatches: u64,
    elapsed_ms: u128,
    repros: Vec<String>,
}

#[derive(Debug, Default, Serialize)]
struct IncSummary {
    compiler: String,
    modes: Vec<String>,
    check_dev_run: bool,
    generated: u64,
    steps_compared: u64,
    verdicts_ok: u64,
    refused: u64,
    mismatches: u64,
    elapsed_ms: u128,
    repros: Vec<String>,
}

struct SharedState {
    seen_sigs: HashSet<String>,
    summary: HuntSummary,
}

fn parse_modes(modes: &str) -> Result<Vec<OracleMode>> {
    let parsed: Vec<OracleMode> = modes
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(OracleMode::parse)
        .collect::<Result<Vec<_>>>()?;
    if parsed.is_empty() {
        anyhow::bail!("--modes must list at least one oracle mode");
    }
    Ok(parsed)
}

fn fingerprint_finding(kind: &FindingKind, sig: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(format!("{kind:?}|{sig}").as_bytes());
    let digest = hasher.finalize();
    format!("{:016x}", u64::from_be_bytes(digest[..8].try_into().unwrap()))
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Emit {
            campaign,
            seed,
            json_ast,
        } => {
            let unit = generate_case(campaign.into(), seed);
            if json_ast {
                if let Some(ref prog) = unit.program {
                    println!("{}", serde_json::to_string_pretty(prog)?);
                } else {
                    anyhow::bail!(
                        "campaign '{}' does not yet emit a typed Program AST",
                        unit.campaign
                    );
                }
            } else {
                print!("{}", unit.render_standalone());
            }
        }
        Command::VerifyGen {
            campaign,
            compiler,
            std_store,
            blood_cc,
            seed,
            count,
            workers,
            timeout,
            blood_jobs,
            min_accept_pct,
            min_non_trap_pct,
        } => {
            run_verify_gen(
                campaign.into(),
                compiler,
                std_store,
                blood_cc,
                seed,
                count,
                workers,
                timeout,
                blood_jobs,
                min_accept_pct,
                min_non_trap_pct,
            )?;
        }
        Command::Hunt {
            campaign,
            compiler,
            std_store,
            blood_cc,
            seed,
            count,
            batch,
            workers,
            modes,
            timeout,
            blood_jobs,
            out,
            max_reduce_calls,
            no_reduce,
        } => {
            run_hunt(
                campaign.into(),
                compiler,
                std_store,
                blood_cc,
                seed,
                count,
                batch,
                workers,
                &modes,
                timeout,
                blood_jobs,
                out,
                max_reduce_calls,
                no_reduce,
            )?;
        }
        Command::HuntEmi {
            compiler,
            std_store,
            blood_cc,
            seed,
            count,
            variants,
            workers,
            modes,
            timeout,
            blood_jobs,
            out,
            max_reduce_calls,
            no_reduce,
        } => {
            run_hunt_emi(
                compiler,
                std_store,
                blood_cc,
                seed,
                count,
                variants,
                workers,
                &modes,
                timeout,
                blood_jobs,
                out,
                max_reduce_calls,
                no_reduce,
            )?;
        }
        Command::HuntInc {
            compiler,
            std_store,
            blood_cc,
            seed,
            count,
            edits,
            workers,
            modes,
            check_dev_run,
            minimize,
            timeout,
            blood_jobs,
            out,
        } => {
            run_hunt_inc(
                compiler,
                std_store,
                blood_cc,
                seed,
                count,
                edits,
                workers,
                &modes,
                check_dev_run,
                minimize,
                timeout,
                blood_jobs,
                out,
            )?;
        }
        Command::Reduce {
            program,
            compiler,
            std_store,
            blood_cc,
            modes,
            timeout,
            blood_jobs,
            max_calls,
            out,
        } => {
            run_offline_reduce(
                program, compiler, std_store, blood_cc, &modes, timeout, blood_jobs, max_calls, out,
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_verify_gen(
    camp: Campaign,
    compiler: PathBuf,
    std_store: Option<PathBuf>,
    blood_cc: Option<PathBuf>,
    seed: u64,
    count: u64,
    workers: usize,
    timeout: u64,
    blood_jobs: usize,
    min_accept_pct: f64,
    min_non_trap_pct: f64,
) -> Result<()> {
    let runner = Runner::new(RunnerConfig {
        compiler: compiler.clone(),
        std_store,
        blood_cc,
        timeout_sec: timeout,
        jobs: blood_jobs,
    });
    let t0 = Instant::now();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers.max(1))
        .build()?;

    struct Accum {
        check_accepted: u64,
        check_rejected: u64,
        check_crashed: u64,
        runtime_values: u64,
        runtime_traps: u64,
        runtime_other: u64,
        total_loc: u64,
        total_stmts: u64,
        total_exprs: u64,
        total_funcs: u64,
        total_structs: u64,
        total_safe_math: u64,
        ast_counted: u64,
        max_cfg_depth: usize,
        max_expr_depth: usize,
        features: BTreeSet<String>,
        diag_hist: BTreeMap<String, (usize, u64)>,
    }

    let acc = Mutex::new(Accum {
        check_accepted: 0,
        check_rejected: 0,
        check_crashed: 0,
        runtime_values: 0,
        runtime_traps: 0,
        runtime_other: 0,
        total_loc: 0,
        total_stmts: 0,
        total_exprs: 0,
        total_funcs: 0,
        total_structs: 0,
        total_safe_math: 0,
        ast_counted: 0,
        max_cfg_depth: 0,
        max_expr_depth: 0,
        features: BTreeSet::new(),
        diag_hist: BTreeMap::new(),
    });

    let seeds: Vec<u64> = (0..count).map(|i| seed.wrapping_add(i)).collect();
    pool.install(|| -> Result<()> {
        seeds.par_iter().try_for_each(|&s| -> Result<()> {
            let unit = generate_case(camp, s);
            let src = unit.render_standalone();
            let loc = src.lines().count() as u64;
            let ast_st: Option<AstStats> = unit.ast_stats();

            let (ck, runs) = runner.evaluate_single(&src, &[OracleMode::Vm])?;

            let mut g = acc.lock().unwrap();
            g.total_loc += loc;
            if let Some(st) = ast_st {
                g.ast_counted += 1;
                g.total_stmts += st.stmts as u64;
                g.total_exprs += st.exprs as u64;
                g.total_funcs += st.functions as u64;
                g.total_structs += st.structs as u64;
                g.total_safe_math += st.safe_math_ops as u64;
                g.max_cfg_depth = g.max_cfg_depth.max(st.max_cfg_depth);
                g.max_expr_depth = g.max_expr_depth.max(st.max_expr_depth);
                for f in st.features {
                    g.features.insert(f);
                }
            }

            if ck.crashed {
                g.check_crashed += 1;
                let key = format!(
                    "CRASH: {}",
                    ck.diagnostics.first().cloned().unwrap_or_default()
                );
                g.diag_hist
                    .entry(key)
                    .and_modify(|e| e.0 += 1)
                    .or_insert((1, s));
            } else if !ck.ok {
                g.check_rejected += 1;
                let key = ck
                    .diagnostics
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "unknown check error".to_string());
                let norm = key.chars().take(120).collect::<String>();
                g.diag_hist
                    .entry(norm)
                    .and_modify(|e| e.0 += 1)
                    .or_insert((1, s));
            } else {
                g.check_accepted += 1;
                if let Some(run) = runs.first() {
                    match &run.outcomes[0] {
                        Outcome::Value { .. } => g.runtime_values += 1,
                        Outcome::Trap { trap } => {
                            g.runtime_traps += 1;
                            let key = format!("TRAP: {trap}");
                            g.diag_hist
                                .entry(key)
                                .and_modify(|e| e.0 += 1)
                                .or_insert((1, s));
                        }
                        other => {
                            g.runtime_other += 1;
                            let key = format!("OTHER: {}", other.summary());
                            let norm = key.chars().take(120).collect::<String>();
                            g.diag_hist
                                .entry(norm)
                                .and_modify(|e| e.0 += 1)
                                .or_insert((1, s));
                        }
                    }
                }
            }
            Ok(())
        })
    })?;

    let g = acc.lock().unwrap();
    let denom = count.max(1) as f64;
    let accept_pct = (g.check_accepted as f64) * 100.0 / denom;
    let non_trap_denom = g.check_accepted.max(1) as f64;
    let non_trap_pct = (g.runtime_values as f64) * 100.0 / non_trap_denom;
    let ast_denom = g.ast_counted.max(1) as f64;

    let mut top_diags: Vec<(String, usize, u64)> = g
        .diag_hist
        .iter()
        .map(|(k, &(cnt, sample_seed))| (k.clone(), cnt, sample_seed))
        .collect();
    top_diags.sort_by_key(|b| std::cmp::Reverse(b.1));
    top_diags.truncate(15);

    let passed_gate = g.check_crashed == 0
        && accept_pct >= min_accept_pct
        && non_trap_pct >= min_non_trap_pct;

    let report = VerifyGenReport {
        campaign: camp.name().to_string(),
        compiler: compiler.display().to_string(),
        generated: count,
        check_accepted: g.check_accepted,
        check_rejected: g.check_rejected,
        check_crashed: g.check_crashed,
        check_accept_pct: (accept_pct * 100.0).round() / 100.0,
        runtime_values: g.runtime_values,
        runtime_traps: g.runtime_traps,
        runtime_other: g.runtime_other,
        non_trap_pct: (non_trap_pct * 100.0).round() / 100.0,
        avg_loc: (g.total_loc as f64 / denom * 10.0).round() / 10.0,
        avg_stmts: (g.total_stmts as f64 / ast_denom * 10.0).round() / 10.0,
        avg_exprs: (g.total_exprs as f64 / ast_denom * 10.0).round() / 10.0,
        avg_funcs: (g.total_funcs as f64 / ast_denom * 10.0).round() / 10.0,
        avg_structs: (g.total_structs as f64 / ast_denom * 10.0).round() / 10.0,
        avg_safe_math_ops: (g.total_safe_math as f64 / ast_denom * 10.0).round() / 10.0,
        max_cfg_depth: g.max_cfg_depth,
        max_expr_depth: g.max_expr_depth,
        features_covered: g.features.iter().cloned().collect(),
        top_diagnostics: top_diags,
        elapsed_ms: t0.elapsed().as_millis(),
        passed_gate,
    };

    println!("{}", serde_json::to_string_pretty(&report)?);
    if !passed_gate {
        anyhow::bail!(
            "verify-gen quality gate FAILED: accept={:.2}% (min {:.2}%), non_trap={:.2}% (min {:.2}%), crashes={}",
            accept_pct,
            min_accept_pct,
            non_trap_pct,
            min_non_trap_pct,
            g.check_crashed
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_hunt(
    camp: Campaign,
    compiler: PathBuf,
    std_store: Option<PathBuf>,
    blood_cc: Option<PathBuf>,
    seed: u64,
    count: u64,
    batch: usize,
    workers: usize,
    modes: &str,
    timeout: u64,
    blood_jobs: usize,
    out: PathBuf,
    max_reduce_calls: usize,
    no_reduce: bool,
) -> Result<()> {
    let parsed_modes = parse_modes(modes)?;
    let runner = Runner::new(RunnerConfig {
        compiler: compiler.clone(),
        std_store,
        blood_cc,
        timeout_sec: timeout,
        jobs: blood_jobs,
    });
    let batch_size = batch.max(1);
    let num_workers = workers.max(1);
    let t0 = Instant::now();

    let shared = Mutex::new(SharedState {
        seen_sigs: HashSet::new(),
        summary: HuntSummary {
            campaign: camp.name().to_string(),
            compiler: compiler.display().to_string(),
            modes: parsed_modes.iter().map(|m| m.name().to_string()).collect(),
            workers: num_workers,
            generated: count,
            ..Default::default()
        },
    });

    let seeds: Vec<u64> = (0..count).map(|i| seed.wrapping_add(i)).collect();
    let chunks: Vec<Vec<u64>> = seeds.chunks(batch_size).map(|c| c.to_vec()).collect();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(num_workers)
        .build()
        .context("build rayon thread pool")?;

    pool.install(|| -> Result<()> {
        chunks.par_iter().try_for_each(|chunk| -> Result<()> {
            let units: Vec<CaseUnit> = chunk.iter().map(|&s| generate_case(camp, s)).collect();
            process_batch(
                &runner,
                &units,
                &parsed_modes,
                &out,
                max_reduce_calls,
                !no_reduce,
                &shared,
            )
        })
    })?;

    let mut guard = shared.lock().unwrap();
    guard.summary.elapsed_ms = t0.elapsed().as_millis();
    let denom = count.max(1) as f64;
    guard.summary.check_accept_pct =
        ((guard.summary.check_accepted as f64) * 100.0 / denom * 100.0).round() / 100.0;
    let rt_denom = (guard.summary.runtime_values + guard.summary.runtime_traps).max(1) as f64;
    guard.summary.non_trap_pct =
        ((guard.summary.runtime_values as f64) * 100.0 / rt_denom * 100.0).round() / 100.0;
    guard.summary.repros.sort_by_key(|r| r.seed);
    println!("{}", serde_json::to_string_pretty(&guard.summary)?);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_hunt_emi(
    compiler: PathBuf,
    std_store: Option<PathBuf>,
    blood_cc: Option<PathBuf>,
    seed: u64,
    count: u64,
    variants: usize,
    workers: usize,
    modes: &str,
    timeout: u64,
    blood_jobs: usize,
    out: PathBuf,
    max_reduce_calls: usize,
    no_reduce: bool,
) -> Result<()> {
    let parsed_modes = parse_modes(modes)?;
    let runner = Runner::new(RunnerConfig {
        compiler: compiler.clone(),
        std_store,
        blood_cc,
        timeout_sec: timeout,
        jobs: blood_jobs,
    });
    let t0 = Instant::now();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers.max(1))
        .build()?;

    let summary = Mutex::new(EmiSummary {
        compiler: compiler.display().to_string(),
        modes: parsed_modes.iter().map(|m| m.name().to_string()).collect(),
        seeds_generated: count,
        ..Default::default()
    });

    let seeds: Vec<u64> = (0..count).map(|i| seed.wrapping_add(i)).collect();
    let cfg = GenConfig::default();

    pool.install(|| -> Result<()> {
        seeds.par_iter().try_for_each(|&s| -> Result<()> {
            let orig = generate_csmith_program(s, &cfg);
            let (probe, _slots) = instrument_for_emi_probe(&orig);
            let Some(hits) = runner.run_emi_probe(&probe)? else {
                summary.lock().unwrap().probes_failed += 1;
                return Ok(());
            };
            summary.lock().unwrap().probes_ok += 1;

            // Generate all EMI variants for this seed and pack `[orig, v0, ..., vK]` into ONE
            // single batched Blood package so compilation is amortized across all variants!
            let mut variant_progs = Vec::with_capacity(variants.max(1));
            for vi in 0..variants.max(1) {
                let vseed = s.wrapping_mul(1009).wrapping_add(vi as u64 + 1);
                let (variant, estats) = mutate_emi_variant(&orig, hits, vseed);
                {
                    let mut g = summary.lock().unwrap();
                    g.variants_tested += 1;
                    g.total_dead_branches_found += estats.dead_branches_found as u64;
                    g.total_branches_mutated +=
                        (estats.branches_pruned + estats.branches_augmented) as u64;
                    g.total_live_stmts_wrapped += estats.live_stmts_wrapped as u64;
                }
                variant_progs.push(variant);
            }

            let mut units = Vec::with_capacity(1 + variant_progs.len());
            units.push(CaseUnit::from_program(orig.clone()));
            for vp in &variant_progs {
                units.push(CaseUnit::from_program(vp.clone()));
            }

            let tmp = TempDir::new().context("emi batch temp dir")?;
            let workdir = tmp.path().join("pkg");
            let db = tmp.path().join("db");
            let batch_src = render_batch(&units);
            Runner::write_package(&workdir, "bsfuzz", &batch_src)?;

            let ck = runner.run_check(&workdir, &db, true, runner.config().timeout_sec + 25)?;
            if ck.crashed {
                // Fall back to checking each variant individually to pinpoint crasher.
                for (vi, vp) in variant_progs.iter().enumerate() {
                    let (vck, _) = runner.evaluate_program(vp, &[])?;
                    if vck.crashed {
                        save_emi_finding(
                            &runner,
                            &out,
                            s,
                            vi,
                            &orig,
                            vp,
                            &Outcome::Missing,
                            &[],
                            "emi_check_crash",
                            &parsed_modes,
                            max_reduce_calls,
                            !no_reduce,
                            &summary,
                        )?;
                    }
                }
                return Ok(());
            }
            if !ck.ok {
                summary.lock().unwrap().variants_check_rejected += variant_progs.len() as u64;
                return Ok(());
            }
            summary.lock().unwrap().variants_check_ok += variant_progs.len() as u64;

            let mut runs = Vec::with_capacity(parsed_modes.len());
            for &m in &parsed_modes {
                runs.push(runner.run_mode(&workdir, &db, m, units.len())?);
            }

            // First check slot 0 (`orig`) for cross-backend divergence.
            if let Some((kind, sig)) = analyze_slot(&runs, 0) {
                let dir = out.join(format!("emi-orig-seed-{s}-{}", sanitize_filename(&sig)));
                fs::create_dir_all(&dir)?;
                fs::write(dir.join("orig.blood"), orig.render_standalone())?;
                fs::write(dir.join("program.json"), serde_json::to_string_pretty(&orig)?)?;
                fs::write(
                    dir.join("meta.json"),
                    serde_json::to_string_pretty(&serde_json::json!({
                        "seed": s,
                        "kind": kind,
                        "signature": sig,
                        "outcomes": summarize_slot_outcomes(&runs, 0),
                    }))?,
                )?;
                let mut g = summary.lock().unwrap();
                g.mismatches += 1;
                g.repros.push(dir.display().to_string());
                return Ok(());
            }

            let baseline = runs[0].outcomes[0].clone();
            if !matches!(baseline, Outcome::Value { .. }) {
                return Ok(());
            }

            // EMI invariant: EVERY backend on EVERY variant slot (1..=K) MUST equal `baseline`!
            for (vi, vp) in variant_progs.iter().enumerate() {
                let slot = vi + 1;
                let diverged = runs.iter().find(|r| r.outcomes[slot] != baseline);
                if let Some(bad_run) = diverged {
                    // Confirm in isolation before saving!
                    let (iso_ck, iso_runs) = runner.evaluate_program(vp, &parsed_modes)?;
                    if iso_ck.ok && iso_runs.iter().any(|r| r.outcomes[0] != baseline) {
                        let sig = format!(
                            "emi_mismatch:{}:{}_vs_{}",
                            bad_run.mode.name(),
                            baseline.summary(),
                            bad_run.outcomes[slot].summary()
                        );
                        save_emi_finding(
                            &runner,
                            &out,
                            s,
                            vi,
                            &orig,
                            vp,
                            &baseline,
                            &iso_runs,
                            &sig,
                            &parsed_modes,
                            max_reduce_calls,
                            !no_reduce,
                            &summary,
                        )?;
                    }
                }
            }
            Ok(())
        })
    })?;

    let mut g = summary.lock().unwrap();
    g.elapsed_ms = t0.elapsed().as_millis();
    println!("{}", serde_json::to_string_pretty(&*g)?);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn save_emi_finding(
    runner: &Runner,
    out: &Path,
    seed: u64,
    vi: usize,
    orig: &Program,
    variant: &Program,
    baseline: &Outcome,
    vruns: &[ModeRun],
    sig: &str,
    modes: &[OracleMode],
    max_reduce_calls: usize,
    do_reduce: bool,
    summary: &Mutex<EmiSummary>,
) -> Result<()> {
    let dir = out.join(format!("emi-seed-{seed}-v{vi}-{}", sanitize_filename(sig)));
    fs::create_dir_all(&dir)?;
    fs::write(dir.join("orig.blood"), orig.render_standalone())?;
    fs::write(dir.join("variant.blood"), variant.render_standalone())?;
    fs::write(
        dir.join("program.json"),
        serde_json::to_string_pretty(variant)?,
    )?;
    fs::write(
        dir.join("package.blood"),
        "Package { name: \"bsfuzz\" }\n",
    )?;

    let mut red_stats = None;
    if do_reduce && max_reduce_calls > 0 && !vruns.is_empty() {
        let out_red = reduce_program_with_oracle(variant, max_reduce_calls, |cand| {
            let (ck, runs) = runner.evaluate_program(cand, modes)?;
            if !ck.ok {
                return Ok(false);
            }
            // Preserve cross-backend mismatch OR divergence from baseline!
            Ok(analyze_slot(&runs, 0).is_some())
        })?;
        fs::write(dir.join("variant_reduced.blood"), &out_red.source)?;
        red_stats = Some(out_red.stats);
    }

    fs::write(
        dir.join("meta.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "seed": seed,
            "variant_index": vi,
            "signature": sig,
            "baseline": baseline,
            "variant_outcomes": summarize_slot_outcomes(vruns, 0),
            "reduce_stats": red_stats,
        }))?,
    )?;
    eprintln!("[EMI-FOUND] seed={seed} v={vi} sig={sig} dir={}", dir.display());
    let mut g = summary.lock().unwrap();
    g.mismatches += 1;
    g.repros.push(dir.display().to_string());
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_hunt_inc(
    compiler: PathBuf,
    std_store: Option<PathBuf>,
    blood_cc: Option<PathBuf>,
    seed: u64,
    count: u64,
    edits: usize,
    workers: usize,
    modes: &str,
    check_dev_run: bool,
    minimize: bool,
    timeout: u64,
    blood_jobs: usize,
    out: PathBuf,
) -> Result<()> {
    let parsed_modes = parse_modes(modes)?;
    let runner = Runner::new(RunnerConfig {
        compiler: compiler.clone(),
        std_store,
        blood_cc,
        timeout_sec: timeout,
        jobs: blood_jobs,
    });
    let t0 = Instant::now();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers.max(1))
        .build()?;

    let summary = Mutex::new(IncSummary {
        compiler: compiler.display().to_string(),
        modes: parsed_modes.iter().map(|m| m.name().to_string()).collect(),
        check_dev_run,
        generated: count,
        ..Default::default()
    });

    let seeds: Vec<u64> = (0..count).map(|i| seed.wrapping_add(i)).collect();
    pool.install(|| -> Result<()> {
        seeds.par_iter().try_for_each(|&s| -> Result<()> {
            let scen = generate_inc_ast_scenario(s, edits);
            // Each mode gets its OWN isolated persistent warm workspace + DB so switching backends
            // between steps never clobbers or masks mode-specific incremental caches!
            let mut mode_temps = Vec::with_capacity(parsed_modes.len());
            for _ in &parsed_modes {
                mode_temps.push(TempDir::new()?);
            }

            for (si, step) in scen.steps.iter().enumerate() {
                // Compute ground-truth cold VM oracle once per step (fast ~0.2s); only if a warm
                // mode disagrees with cold VM do we confirm against cold same-mode!
                let cold_vm_outcome = if si > 0 {
                    let ctmp = TempDir::new()?;
                    let cws = ctmp.path().join("ws");
                    let cdb = ctmp.path().join("db");
                    Runner::write_multi_file_package(&cws, "incws", &step.files)?;
                    let cr = runner.run_mode_opts(&cws, &cdb, OracleMode::Vm, 1, true, true)?;
                    Some((cr.outcomes[0].clone(), cr.raw_details[0].clone()))
                } else {
                    None
                };

                let mut found_here = false;
                for (mi, &mode) in parsed_modes.iter().enumerate() {
                    let warm_ws = mode_temps[mi].path().join("ws");
                    let warm_db = mode_temps[mi].path().join("db");
                    Runner::write_multi_file_package(&warm_ws, "incws", &step.files)?;

                    let warm_run =
                        runner.run_mode_opts(&warm_ws, &warm_db, mode, 1, false, false)?;
                    if si == 0 {
                        if check_dev_run && matches!(mode, OracleMode::X64 | OracleMode::LlvmDev) {
                            let _ = runner.run_dev_binary(
                                &warm_ws,
                                &warm_db,
                                "incws.main",
                                mode == OracleMode::X64,
                                false,
                            )?;
                        }
                        continue;
                    }

                    let (ref cold_vm, ref cold_vm_det) = cold_vm_outcome.as_ref().unwrap();
                    {
                        let mut g = summary.lock().unwrap();
                        g.steps_compared += 1;
                        if matches!(cold_vm, Outcome::Refused { .. } | Outcome::Missing) {
                            g.refused += 1;
                        } else if warm_run.outcomes[0] == *cold_vm {
                            g.verdicts_ok += 1;
                        }
                    }

                    if warm_run.outcomes[0] != *cold_vm {
                        // Confirm against fresh cold run of the SAME mode to classify incremental vs cold bug.
                        let ctmp = TempDir::new()?;
                        let cws = ctmp.path().join("ws");
                        let cdb = ctmp.path().join("db");
                        Runner::write_multi_file_package(&cws, "incws", &step.files)?;
                        let cold_same =
                            runner.run_mode_opts(&cws, &cdb, mode, 1, true, true)?;
                        let (oracle_out, oracle_det, chan) =
                            if warm_run.outcomes[0] != cold_same.outcomes[0] {
                                (
                                    cold_same.outcomes[0].clone(),
                                    cold_same.raw_details[0].clone(),
                                    "blood_test_inc",
                                )
                            } else {
                                (cold_vm.clone(), cold_vm_det.clone(), "blood_test_cold_diff")
                            };

                        let min_scen = if minimize && chan == "blood_test_inc" {
                            reduce_inc_scenario(&runner, &scen, si, mode, false)?
                        } else {
                            scen.clone()
                        };
                        save_inc_repro(
                            &out,
                            s,
                            si,
                            &step.label,
                            mode.name(),
                            chan,
                            &scen,
                            &min_scen,
                            &warm_run.outcomes[0],
                            &oracle_out,
                            &warm_run.raw_details[0],
                            &oracle_det,
                            &summary,
                        )?;
                        found_here = true;
                        break;
                    }

                    // Optional `blood run --dev incws.main` warm-vs-cold oracle!
                    if check_dev_run && matches!(mode, OracleMode::X64 | OracleMode::LlvmDev) {
                        let is_x64 = mode == OracleMode::X64;
                        let warm_bin = runner.run_dev_binary(
                            &warm_ws,
                            &warm_db,
                            "incws.main",
                            is_x64,
                            false,
                        )?;
                        // Expected exit code `(eval_all & 127)` directly from cold VM value!
                        let expected_bin = match cold_vm {
                            Outcome::Value { value } => value
                                .parse::<u64>()
                                .map(|v| Outcome::Value {
                                    value: format!("exit:{}", v & 127),
                                })
                                .unwrap_or_else(|_| Outcome::Missing),
                            _ => Outcome::Missing,
                        };
                        {
                            let mut g = summary.lock().unwrap();
                            g.steps_compared += 1;
                            if warm_bin == expected_bin {
                                g.verdicts_ok += 1;
                            }
                        }
                        if expected_bin != Outcome::Missing && warm_bin != expected_bin {
                            let min_scen = if minimize {
                                reduce_inc_scenario(&runner, &scen, si, mode, true)?
                            } else {
                                scen.clone()
                            };
                            save_inc_repro(
                                &out,
                                s,
                                si,
                                &step.label,
                                mode.name(),
                                "blood_run_dev",
                                &scen,
                                &min_scen,
                                &warm_bin,
                                &expected_bin,
                                "",
                                "",
                                &summary,
                            )?;
                            found_here = true;
                            break;
                        }
                    }
                }
                if found_here {
                    break;
                }
            }
            Ok(())
        })
    })?;

    let mut g = summary.lock().unwrap();
    g.elapsed_ms = t0.elapsed().as_millis();
    println!("{}", serde_json::to_string_pretty(&*g)?);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn save_inc_repro(
    out: &Path,
    seed: u64,
    step_idx: usize,
    step_label: &str,
    mode_name: &str,
    channel: &str,
    full_scen: &bs_ast::MultiFileScenario,
    min_scen: &bs_ast::MultiFileScenario,
    warm: &Outcome,
    cold: &Outcome,
    warm_detail: &str,
    cold_detail: &str,
    summary: &Mutex<IncSummary>,
) -> Result<()> {
    let dir = out.join(format!(
        "inc-seed-{seed}-step{step_idx}-{}-{channel}-{mode_name}",
        sanitize_filename(step_label)
    ));
    fs::create_dir_all(&dir)?;
    fs::write(
        dir.join("scenario_full.json"),
        serde_json::to_string_pretty(full_scen)?,
    )?;
    fs::write(
        dir.join("scenario_minimized.json"),
        serde_json::to_string_pretty(min_scen)?,
    )?;
    // Materialize minimized step files directly on disk for instant manual reproduction!
    for (idx, st) in min_scen.steps.iter().enumerate() {
        let sdir = dir.join(format!("step_{idx}_{}", sanitize_filename(&st.label)));
        Runner::write_multi_file_package(&sdir, "incws", &st.files)?;
    }
    fs::write(
        dir.join("diff.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "seed": seed,
            "step_index": step_idx,
            "step_label": step_label,
            "channel": channel,
            "mode": mode_name,
            "minimized_steps": min_scen.steps.len(),
            "warm": warm,
            "cold": cold,
            "warm_detail": warm_detail,
            "cold_detail": cold_detail,
        }))?,
    )?;
    eprintln!(
        "[INC-MISMATCH] seed={seed} step={step_idx} ({step_label}) {channel}/{mode_name} steps={}->{} warm={} vs cold={}",
        full_scen.steps.len(),
        min_scen.steps.len(),
        warm.summary(),
        cold.summary()
    );
    let mut g = summary.lock().unwrap();
    g.mismatches += 1;
    g.repros.push(dir.display().to_string());
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_offline_reduce(
    program_path: PathBuf,
    compiler: PathBuf,
    std_store: Option<PathBuf>,
    blood_cc: Option<PathBuf>,
    modes: &str,
    timeout: u64,
    blood_jobs: usize,
    max_calls: usize,
    out_dir: PathBuf,
) -> Result<()> {
    let parsed_modes = parse_modes(modes)?;
    let runner = Runner::new(RunnerConfig {
        compiler,
        std_store,
        blood_cc,
        timeout_sec: timeout,
        jobs: blood_jobs,
    });
    let raw = fs::read_to_string(&program_path)
        .with_context(|| format!("read {}", program_path.display()))?;
    let prog: Program = serde_json::from_str(&raw).context("parse program.json")?;
    let (ck, runs) = runner.evaluate_program(&prog, &parsed_modes)?;
    let target = if ck.crashed {
        (FindingKind::CompilerCrash, "check_crash".to_string())
    } else if !ck.ok {
        anyhow::bail!("program does not pass blood check and did not crash");
    } else if let Some((k, s)) = analyze_slot(&runs, 0) {
        (k, s)
    } else {
        anyhow::bail!("program did not trigger any finding across modes={modes}");
    };
    let (target_kind, target_sig) = target;
    let unit = CaseUnit::from_program(prog);
    let red = reduce_case(&runner, &unit, &parsed_modes, &target_kind, &target_sig, max_calls)?;
    fs::create_dir_all(&out_dir)?;
    fs::write(out_dir.join("repro.blood"), &red.source)?;
    fs::write(out_dir.join("package.blood"), "Package { name: \"bsfuzz\" }\n")?;
    if let Some(ref p) = red.program {
        fs::write(out_dir.join("program.json"), serde_json::to_string_pretty(p)?)?;
    }
    println!("{}", serde_json::to_string_pretty(&red.stats)?);
    Ok(())
}

fn process_batch(
    runner: &Runner,
    units: &[CaseUnit],
    modes: &[OracleMode],
    out_dir: &Path,
    max_reduce_calls: usize,
    do_reduce: bool,
    shared: &Mutex<SharedState>,
) -> Result<()> {
    if units.is_empty() {
        return Ok(());
    }
    let tmp = TempDir::new().context("batch temp dir")?;
    let workdir = tmp.path().join("pkg");
    let db = tmp.path().join("db");
    let src = render_batch(units);
    Runner::write_package(&workdir, "bsfuzz", &src)?;

    let check = runner.run_check(&workdir, &db, true, runner.config().timeout_sec + 20)?;
    if check.crashed {
        if units.len() == 1 {
            shared.lock().unwrap().summary.check_crashed += 1;
            let sig = format!(
                "check_crash:{}",
                check.diagnostics.first().cloned().unwrap_or_default()
            );
            record_finding(
                runner,
                &units[0],
                modes,
                FindingKind::CompilerCrash,
                &sig,
                &[],
                out_dir,
                max_reduce_calls,
                do_reduce,
                shared,
            )?;
            return Ok(());
        }
        let mid = units.len() / 2;
        process_batch(runner, &units[..mid], modes, out_dir, max_reduce_calls, do_reduce, shared)?;
        process_batch(runner, &units[mid..], modes, out_dir, max_reduce_calls, do_reduce, shared)?;
        return Ok(());
    }

    if !check.ok {
        if units.len() == 1 {
            shared.lock().unwrap().summary.check_rejected += 1;
            return Ok(());
        }
        let rejected = extract_rejected_slots(&check.diagnostics, units.len());
        if !rejected.is_empty() && rejected.len() < units.len() {
            let rej_set: HashSet<usize> = rejected.into_iter().collect();
            shared.lock().unwrap().summary.check_rejected += rej_set.len() as u64;
            let survivors: Vec<CaseUnit> = units
                .iter()
                .enumerate()
                .filter_map(|(i, u)| (!rej_set.contains(&i)).then_some(u.clone()))
                .collect();
            return process_batch(
                runner,
                &survivors,
                modes,
                out_dir,
                max_reduce_calls,
                do_reduce,
                shared,
            );
        }
        let mid = units.len() / 2;
        process_batch(runner, &units[..mid], modes, out_dir, max_reduce_calls, do_reduce, shared)?;
        process_batch(runner, &units[mid..], modes, out_dir, max_reduce_calls, do_reduce, shared)?;
        return Ok(());
    }

    shared.lock().unwrap().summary.check_accepted += units.len() as u64;
    let mut runs = Vec::with_capacity(modes.len());
    for &m in modes {
        runs.push(runner.run_mode(&workdir, &db, m, units.len())?);
    }

    let whole_batch_infra = runs.iter().any(|r| r.timed_out || r.parse_error.is_some());
    if whole_batch_infra && units.len() > 1 {
        shared.lock().unwrap().summary.check_accepted -= units.len() as u64;
        let mid = units.len() / 2;
        process_batch(runner, &units[..mid], modes, out_dir, max_reduce_calls, do_reduce, shared)?;
        process_batch(runner, &units[mid..], modes, out_dir, max_reduce_calls, do_reduce, shared)?;
        return Ok(());
    }

    for (slot, unit) in units.iter().enumerate() {
        if let Some((kind, sig)) = analyze_slot(&runs, slot) {
            let isolated_src = unit.render_standalone();
            let (iso_ck, iso_runs) = runner.evaluate_single(&isolated_src, modes)?;
            if iso_ck.crashed {
                record_finding(
                    runner,
                    unit,
                    modes,
                    FindingKind::CompilerCrash,
                    "isolated_check_crash",
                    &iso_runs,
                    out_dir,
                    max_reduce_calls,
                    do_reduce,
                    shared,
                )?;
            } else if iso_ck.ok {
                if let Some((ikind, isig)) = analyze_slot(&iso_runs, 0) {
                    record_finding(
                        runner,
                        unit,
                        modes,
                        ikind,
                        &isig,
                        &iso_runs,
                        out_dir,
                        max_reduce_calls,
                        do_reduce,
                        shared,
                    )?;
                } else {
                    let bsig = format!("batch_only:{sig}");
                    record_finding(
                        runner,
                        unit,
                        modes,
                        kind,
                        &bsig,
                        &runs,
                        out_dir,
                        0,
                        false,
                        shared,
                    )?;
                }
            }
        } else {
            let mut g = shared.lock().unwrap();
            g.summary.executed_ok += 1;
            if let Some(first_run) = runs.first() {
                match first_run.outcomes[slot] {
                    Outcome::Value { .. } => g.summary.runtime_values += 1,
                    Outcome::Trap { .. } => g.summary.runtime_traps += 1,
                    _ => {}
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn record_finding(
    runner: &Runner,
    unit: &CaseUnit,
    modes: &[OracleMode],
    kind: FindingKind,
    sig: &str,
    runs: &[ModeRun],
    out_dir: &Path,
    max_reduce_calls: usize,
    do_reduce: bool,
    shared: &Mutex<SharedState>,
) -> Result<()> {
    let fp = fingerprint_finding(&kind, sig);
    let dedup_key = format!("{fp}|{}", unit.tags.join("+"));
    {
        let mut guard = shared.lock().unwrap();
        guard.summary.findings_total += 1;
        if !guard.seen_sigs.insert(dedup_key) {
            return Ok(());
        }
        guard.summary.findings_unique += 1;
    }

    let (final_src, final_prog, orig_lines, red_lines) = if do_reduce && max_reduce_calls > 0 {
        let out = reduce_case(runner, unit, modes, &kind, sig, max_reduce_calls)?;
        (
            out.source,
            out.program,
            out.stats.original_lines,
            out.stats.reduced_lines,
        )
    } else {
        let s = unit.render_standalone();
        let n = s.lines().count();
        (s, unit.program.clone(), n, n)
    };

    let dir_name = format!(
        "{}-seed-{}-{}-{}",
        unit.campaign,
        unit.seed,
        &fp[..8],
        sanitize_filename(sig)
    );
    let repro_dir = out_dir.join(dir_name);
    fs::create_dir_all(&repro_dir)?;
    fs::write(repro_dir.join("repro.blood"), &final_src)?;
    fs::write(
        repro_dir.join("package.blood"),
        "Package { name: \"bsfuzz\" }\n",
    )?;
    if let Some(ref prog) = final_prog {
        fs::write(
            repro_dir.join("program.json"),
            serde_json::to_string_pretty(prog)?,
        )?;
    }

    let outcomes = if runs.is_empty() {
        HashMap::new()
    } else {
        summarize_slot_outcomes(runs, 0)
    };

    let saved = SavedFinding {
        seed: unit.seed,
        kind,
        fingerprint: fp,
        signature: sig.to_string(),
        tags: unit.tags.clone(),
        outcomes,
        original_lines: orig_lines,
        reduced_lines: red_lines,
        repro_dir: repro_dir.display().to_string(),
    };
    fs::write(
        repro_dir.join("meta.json"),
        serde_json::to_string_pretty(&saved)?,
    )?;
    eprintln!(
        "[FOUND] seed={} kind={:?} fp={} sig={} lines={}->{} dir={}",
        saved.seed,
        saved.kind,
        &saved.fingerprint[..8],
        saved.signature,
        saved.original_lines,
        saved.reduced_lines,
        saved.repro_dir
    );
    shared.lock().unwrap().summary.repros.push(saved);
    Ok(())
}

fn sanitize_filename(s: &str) -> String {
    let mut out: String = s
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(40)
        .collect();
    if out.is_empty() {
        out.push_str("finding");
    }
    out
}
