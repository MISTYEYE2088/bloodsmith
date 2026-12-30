mod blowup;
mod io;
mod meta_cmd;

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
use io::{FindingJsonArtifact, RunStore};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant};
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
    OwnAst,
    ConcAst,
    ConcPool,
    OrthoAst,
    OrthoConc,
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
            CliCampaign::OwnAst => Campaign::OwnAst,
            CliCampaign::ConcAst => Campaign::ConcAst,
            CliCampaign::ConcPool => Campaign::ConcPool,
            CliCampaign::OrthoAst => Campaign::OrthoAst,
            CliCampaign::OrthoConc => Campaign::OrthoConc,
            CliCampaign::Mixed => Campaign::Mixed,
        }
    }
}

fn parse_campaign_name(s: &str) -> Result<Campaign> {
    match s.trim() {
        "soundness" => Ok(Campaign::Soundness),
        "prover" => Ok(Campaign::Prover),
        "abi-diff" => Ok(Campaign::AbiDiff),
        "simd-closure" => Ok(Campaign::SimdClosure),
        "csmith" => Ok(Campaign::Csmith),
        "own-graph" => Ok(Campaign::OwnGraph),
        "derive-roundtrip" => Ok(Campaign::DeriveRoundtrip),
        "own-ast" => Ok(Campaign::OwnAst),
        "conc-ast" => Ok(Campaign::ConcAst),
        "conc-pool" => Ok(Campaign::ConcPool),
        "ortho-ast" => Ok(Campaign::OrthoAst),
        "ortho-conc" => Ok(Campaign::OrthoConc),
        "mixed" => Ok(Campaign::Mixed),
        other => anyhow::bail!("unknown campaign: '{other}'"),
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "bloodsmith",
    version,
    about = "Csmith-grade typed AST fuzzer, profiled EMI engine, incremental soundness fuzzer, AST reducer, and marathon runner for Blood"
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
        #[arg(long, default_value_t = 98.0)]
        min_accept_pct: f64,
        #[arg(long, default_value_t = 95.0)]
        min_non_trap_pct: f64,
    },
    /// Run a batched, multi-core, multi-oracle bug hunting sweep with per-finding atomic file drops.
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
        #[arg(long, default_value = "./run-hunt")]
        out: PathBuf,
        /// Resume from `<out>/state.json` if present (continues `next_seed` & dedup set).
        #[arg(long)]
        resume: bool,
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
        #[arg(long, default_value = "./run-emi")]
        out: PathBuf,
        #[arg(long)]
        resume: bool,
        #[arg(long, default_value_t = 60)]
        max_reduce_calls: usize,
        #[arg(long)]
        no_reduce: bool,
    },
    /// Run warm-vs-cold 4-file AST incremental compilation soundness fuzzing.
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
        #[arg(long)]
        check_dev_run: bool,
        #[arg(long, default_value_t = true)]
        minimize: bool,
        #[arg(long, default_value_t = 25)]
        timeout: u64,
        #[arg(long, default_value_t = 2)]
        blood_jobs: usize,
        #[arg(long, default_value = "./run-inc")]
        out: PathBuf,
        #[arg(long)]
        resume: bool,
    },
    /// Unified resumable long-running orchestrator cycling Csmith, OwnAst, ConcAst, ConcPool, EMI, and Incremental fuzzers.
    Marathon {
        /// Optional declarative JSON config file overriding defaults (CLI flags still apply if omitted).
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long, default_value = "blood")]
        compiler: PathBuf,
        #[arg(long)]
        std_store: Option<PathBuf>,
        #[arg(long)]
        blood_cc: Option<PathBuf>,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        /// Stop after this many total seeds (0 = unlimited when `--duration` is set).
        #[arg(long, default_value_t = 0)]
        count: u64,
        /// Stop cleanly after this many wall-clock seconds (0 = unlimited when `--count` is set).
        #[arg(long, default_value_t = 1800)]
        duration: u64,
        /// Comma-separated single-file campaigns rotated per round.
        #[arg(
            long,
            default_value = "ortho-ast,csmith,own-ast,abi-diff,prover,simd-closure,own-graph,derive-roundtrip,soundness"
        )]
        campaigns: String,
        #[arg(long, default_value_t = 8)]
        batch: usize,
        #[arg(long, default_value_t = 4)]
        workers: usize,
        /// Differential modes for VM-compatible campaigns.
        #[arg(long, default_value = "vm,llvm-dev,llvm-rel,x64")]
        modes: String,
        /// Native-only modes for `conc-pool` (`Tasks.Deterministic == PoolTasks`) and sanitizer sweeps.
        #[arg(long, default_value = "llvm-dev,x64,asan-dev")]
        native_modes: String,
        /// Run a Profiled EMI mini-wave every N campaign rounds (0 = disable).
        #[arg(long, default_value_t = 3)]
        emi_every: usize,
        /// Run a 4-file AST incremental mini-wave every N campaign rounds (0 = disable).
        #[arg(long, default_value_t = 4)]
        inc_every: usize,
        /// Run a native multi-threaded `conc-pool` mini-wave every N campaign rounds (0 = disable).
        #[arg(long, default_value_t = 3)]
        pool_every: usize,
        #[arg(long, default_value_t = 20)]
        timeout: u64,
        #[arg(long, default_value_t = 2)]
        blood_jobs: usize,
        #[arg(long, default_value = "./run-marathon")]
        out: PathBuf,
        /// Resume cleanly from `<out>/state.json`.
        #[arg(long)]
        resume: bool,
        #[arg(long, default_value_t = 80)]
        max_reduce_calls: usize,
        #[arg(long)]
        no_reduce: bool,
    },
    /// Offline AST-aware reducer for a saved `BUG-*.json` finding or raw `program.json`.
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
    /// Run Metamorphic Frontend/Ownership Oracle (M1..M7 + 2-package split) and Real-Corpus Seed Mutator.
    HuntMeta {
        #[arg(long, default_value = "blood")]
        compiler: PathBuf,
        #[arg(long)]
        std_store: Option<PathBuf>,
        #[arg(long)]
        blood_cc: Option<PathBuf>,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        /// Number of synthesized AST seeds to mutate across M1..M7 (0 to run corpus-only).
        #[arg(long, default_value_t = 24)]
        count: u64,
        /// AST seed source: `ortho-ast`, `csmith`, `own-ast`, or `mixed`.
        #[arg(long, default_value = "mixed")]
        source: String,
        /// Optional real-corpus directories containing `.blood` files to mutate & verify.
        #[arg(long)]
        corpus_dir: Vec<PathBuf>,
        #[arg(long, default_value_t = 60)]
        max_corpus: usize,
        #[arg(long, default_value_t = 4)]
        workers: usize,
        #[arg(long, default_value = "vm,llvm-ir,wasm32")]
        modes: String,
        /// Enable M7 2-package workspace split (`bslib` + `bsapp`) cross-package oracle.
        #[arg(long, default_value_t = true)]
        two_pkg: bool,
        #[arg(long, default_value_t = 25)]
        timeout: u64,
        #[arg(long, default_value_t = 2)]
        blood_jobs: usize,
        #[arg(long, default_value = "./run-meta")]
        out: PathBuf,
        #[arg(long)]
        resume: bool,
    },
    /// Run Compiler Algorithmic Scaling / Memory Blowup Detector across 7 linear-size families.
    HuntBlowup {
        #[arg(long, default_value = "blood")]
        compiler: PathBuf,
        #[arg(long)]
        std_store: Option<PathBuf>,
        #[arg(long)]
        blood_cc: Option<PathBuf>,
        /// Optional comma-separated family filter (default: all 9 families).
        #[arg(long)]
        families: Option<String>,
        /// Also run `blood build --emit ir` (monomorphization + BIR + LLVM lowering) after `check`.
        #[arg(long)]
        build_ir: bool,
        #[arg(long, default_value_t = 25)]
        timeout: u64,
        /// Flag any single check exceeding this peak RSS (MiB).
        #[arg(long, default_value_t = 800)]
        rss_limit_mb: u64,
        /// Flag any single check exceeding this wall time (ms).
        #[arg(long, default_value_t = 12000)]
        time_limit_ms: u128,
        #[arg(long, default_value_t = 2)]
        blood_jobs: usize,
        #[arg(long, default_value = "./run-blowup")]
        out: PathBuf,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MarathonFileConfig {
    compiler: Option<PathBuf>,
    std_store: Option<PathBuf>,
    blood_cc: Option<PathBuf>,
    seed: Option<u64>,
    count: Option<u64>,
    duration: Option<u64>,
    campaigns: Option<String>,
    batch: Option<usize>,
    workers: Option<usize>,
    modes: Option<String>,
    native_modes: Option<String>,
    emi_every: Option<usize>,
    inc_every: Option<usize>,
    pool_every: Option<usize>,
    timeout: Option<u64>,
    blood_jobs: Option<usize>,
    out: Option<PathBuf>,
    resume: Option<bool>,
    max_reduce_calls: Option<usize>,
    no_reduce: Option<bool>,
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
            resume,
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
                resume,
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
            resume,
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
                resume,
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
            resume,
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
                resume,
            )?;
        }
        Command::Marathon {
            config,
            mut compiler,
            mut std_store,
            mut blood_cc,
            mut seed,
            mut count,
            mut duration,
            mut campaigns,
            mut batch,
            mut workers,
            mut modes,
            mut native_modes,
            mut emi_every,
            mut inc_every,
            mut pool_every,
            mut timeout,
            mut blood_jobs,
            mut out,
            mut resume,
            mut max_reduce_calls,
            mut no_reduce,
        } => {
            if let Some(cfg_path) = config {
                let raw = fs::read_to_string(&cfg_path)
                    .with_context(|| format!("read marathon config {}", cfg_path.display()))?;
                let fc: MarathonFileConfig =
                    serde_json::from_str(&raw).context("parse marathon config JSON")?;
                if let Some(v) = fc.compiler { compiler = v; }
                if fc.std_store.is_some() { std_store = fc.std_store; }
                if fc.blood_cc.is_some() { blood_cc = fc.blood_cc; }
                if let Some(v) = fc.seed { seed = v; }
                if let Some(v) = fc.count { count = v; }
                if let Some(v) = fc.duration { duration = v; }
                if let Some(v) = fc.campaigns { campaigns = v; }
                if let Some(v) = fc.batch { batch = v; }
                if let Some(v) = fc.workers { workers = v; }
                if let Some(v) = fc.modes { modes = v; }
                if let Some(v) = fc.native_modes { native_modes = v; }
                if let Some(v) = fc.emi_every { emi_every = v; }
                if let Some(v) = fc.inc_every { inc_every = v; }
                if let Some(v) = fc.pool_every { pool_every = v; }
                if let Some(v) = fc.timeout { timeout = v; }
                if let Some(v) = fc.blood_jobs { blood_jobs = v; }
                if let Some(v) = fc.out { out = v; }
                if let Some(v) = fc.resume { resume = v; }
                if let Some(v) = fc.max_reduce_calls { max_reduce_calls = v; }
                if let Some(v) = fc.no_reduce { no_reduce = v; }
            }
            run_marathon(
                compiler,
                std_store,
                blood_cc,
                seed,
                count,
                duration,
                &campaigns,
                batch,
                workers,
                &modes,
                &native_modes,
                emi_every,
                inc_every,
                pool_every,
                timeout,
                blood_jobs,
                out,
                resume,
                max_reduce_calls,
                no_reduce,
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
        Command::HuntMeta {
            compiler,
            std_store,
            blood_cc,
            seed,
            count,
            source,
            corpus_dir,
            max_corpus,
            workers,
            modes,
            two_pkg,
            timeout,
            blood_jobs,
            out,
            resume,
        } => {
            let parsed_modes = parse_modes(&modes)?;
            meta_cmd::run_hunt_meta(
                compiler,
                std_store,
                blood_cc,
                seed,
                count,
                &source,
                corpus_dir,
                max_corpus,
                workers,
                &parsed_modes,
                two_pkg,
                timeout,
                blood_jobs,
                out,
                resume,
            )?;
        }
        Command::HuntBlowup {
            compiler,
            std_store,
            blood_cc,
            families,
            build_ir,
            timeout,
            rss_limit_mb,
            time_limit_ms,
            blood_jobs,
            out,
        } => {
            blowup::run_hunt_blowup(
                compiler,
                std_store,
                blood_cc,
                families,
                build_ir,
                timeout,
                rss_limit_mb,
                time_limit_ms,
                blood_jobs,
                out,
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

    // `conc-pool` and `ortho-conc` use `PoolTasks`, which requires native execution instead of VM.
    let probe_mode = if matches!(camp, Campaign::ConcPool | Campaign::OrthoConc) {
        OracleMode::LlvmDev
    } else {
        OracleMode::Vm
    };

    let seeds: Vec<u64> = (0..count).map(|i| seed.wrapping_add(i)).collect();
    pool.install(|| -> Result<()> {
        seeds.par_iter().try_for_each(|&s| -> Result<()> {
            let unit = generate_case(camp, s);
            let src = unit.render_standalone();
            let loc = src.lines().count() as u64;
            let ast_st: Option<AstStats> = unit.ast_stats();

            let (ck, runs) = runner.evaluate_single(&src, &[probe_mode])?;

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
    resume: bool,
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

    let cfg_json = serde_json::json!({
        "command": "hunt",
        "campaign": camp.name(),
        "compiler": compiler.display().to_string(),
        "modes": parsed_modes.iter().map(|m| m.name()).collect::<Vec<_>>(),
        "seed": seed,
        "count": count,
        "batch": batch_size,
        "workers": num_workers,
        "resume": resume,
    });
    let store = Mutex::new(RunStore::open(&out, &compiler, seed, resume, cfg_json)?);
    let start_seed = store.lock().unwrap().state.next_seed;
    let seeds: Vec<u64> = (0..count).map(|i| start_seed.wrapping_add(i)).collect();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(num_workers)
        .build()
        .context("build rayon thread pool")?;

    // Execute in wave chunks of `batch_size * num_workers` so checkpoints & progress flush steadily!
    let wave_size = batch_size * num_workers;
    for wave in seeds.chunks(wave_size) {
        let chunks: Vec<Vec<u64>> = wave.chunks(batch_size).map(|c| c.to_vec()).collect();
        pool.install(|| -> Result<()> {
            chunks.par_iter().try_for_each(|chunk| -> Result<()> {
                let units: Vec<CaseUnit> = chunk.iter().map(|&s| generate_case(camp, s)).collect();
                process_batch(
                    &runner,
                    camp.name(),
                    &units,
                    &parsed_modes,
                    max_reduce_calls,
                    !no_reduce,
                    &store,
                )
            })
        })?;
        let mut g = store.lock().unwrap();
        g.state.next_seed = wave.last().copied().unwrap_or(start_seed).wrapping_add(1);
        g.save_checkpoint(t0.elapsed().as_millis())?;
        let secs = t0.elapsed().as_secs_f64().max(0.001);
        eprintln!(
            "[hunt:{}] seeds={} | {:.1}s ({:.1}/s) | accept={}/{} | hits={}",
            camp.name(),
            g.state.total_generated,
            secs,
            g.state.total_generated as f64 / secs,
            g.state.total_accepted,
            g.state.total_generated,
            g.state.findings_unique,
        );
    }

    let g = store.lock().unwrap();
    g.save_checkpoint(t0.elapsed().as_millis())?;
    let mut final_st = g.state.clone();
    final_st.elapsed_ms_total += t0.elapsed().as_millis();
    println!("{}", serde_json::to_string_pretty(&g.build_summary_json(&final_st))?);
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
    resume: bool,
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
    let cfg_json = serde_json::json!({
        "command": "hunt-emi",
        "compiler": compiler.display().to_string(),
        "modes": parsed_modes.iter().map(|m| m.name()).collect::<Vec<_>>(),
        "seed": seed,
        "count": count,
        "variants": variants,
        "workers": workers,
        "resume": resume,
    });
    let store = Mutex::new(RunStore::open(&out, &compiler, seed, resume, cfg_json)?);
    let start_seed = store.lock().unwrap().state.next_seed;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers.max(1))
        .build()?;
    let seeds: Vec<u64> = (0..count).map(|i| start_seed.wrapping_add(i)).collect();

    run_emi_wave(
        &runner,
        &pool,
        &seeds,
        variants,
        &parsed_modes,
        max_reduce_calls,
        !no_reduce,
        &store,
    )?;

    let mut g = store.lock().unwrap();
    g.state.next_seed = start_seed.wrapping_add(count);
    g.save_checkpoint(t0.elapsed().as_millis())?;
    let mut final_st = g.state.clone();
    final_st.elapsed_ms_total += t0.elapsed().as_millis();
    println!("{}", serde_json::to_string_pretty(&g.build_summary_json(&final_st))?);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_emi_wave(
    runner: &Runner,
    pool: &rayon::ThreadPool,
    seeds: &[u64],
    variants: usize,
    parsed_modes: &[OracleMode],
    max_reduce_calls: usize,
    do_reduce: bool,
    store: &Mutex<RunStore>,
) -> Result<()> {
    let cfg = GenConfig::default();
    pool.install(|| -> Result<()> {
        seeds.par_iter().try_for_each(|&s| -> Result<()> {
            let orig = generate_csmith_program(s, &cfg);
            let (probe, _slots) = instrument_for_emi_probe(&orig);
            let Some(hits) = runner.run_emi_probe(&probe)? else {
                return Ok(());
            };

            let mut variant_progs = Vec::with_capacity(variants.max(1));
            for vi in 0..variants.max(1) {
                let vseed = s.wrapping_mul(1009).wrapping_add(vi as u64 + 1);
                let (variant, _estats) = mutate_emi_variant(&orig, hits, vseed);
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
            {
                let mut g = store.lock().unwrap();
                let st = &mut g.state;
                let n = variant_progs.len() as u64;
                st.total_generated += n;
                let entry = st.per_campaign.entry("emi".into()).or_default();
                entry.generated += n;
                if ck.crashed {
                    st.total_crashed += 1;
                    entry.check_crashed += 1;
                } else if ck.ok {
                    st.total_accepted += n;
                    entry.check_accepted += n;
                } else {
                    st.total_rejected += n;
                    entry.check_rejected += n;
                }
            }

            if ck.crashed {
                for (vi, vp) in variant_progs.iter().enumerate() {
                    let (vck, _) = runner.evaluate_program(vp, &[])?;
                    if vck.crashed {
                        record_emi_finding(
                            runner,
                            s,
                            vi,
                            &orig,
                            vp,
                            &Outcome::Missing,
                            &[],
                            FindingKind::CompilerCrash,
                            "emi_check_crash",
                            parsed_modes,
                            max_reduce_calls,
                            do_reduce,
                            store,
                        )?;
                    }
                }
                return Ok(());
            }
            if !ck.ok {
                return Ok(());
            }

            let mut runs = Vec::with_capacity(parsed_modes.len());
            for &m in parsed_modes {
                runs.push(runner.run_mode(&workdir, &db, m, units.len())?);
            }

            if let Some((kind, sig)) = analyze_slot(&runs, 0) {
                record_emi_finding(
                    runner,
                    s,
                    0,
                    &orig,
                    &orig,
                    &runs[0].outcomes[0],
                    &runs,
                    kind,
                    &format!("emi_orig:{sig}"),
                    parsed_modes,
                    max_reduce_calls,
                    do_reduce,
                    store,
                )?;
                return Ok(());
            }

            let baseline = runs[0].outcomes[0].clone();
            if !matches!(baseline, Outcome::Value { .. }) {
                return Ok(());
            }

            for (vi, vp) in variant_progs.iter().enumerate() {
                let slot = vi + 1;
                if let Some(bad_run) = runs.iter().find(|r| r.outcomes[slot] != baseline) {
                    let (iso_ck, iso_runs) = runner.evaluate_program(vp, parsed_modes)?;
                    if iso_ck.ok && iso_runs.iter().any(|r| r.outcomes[0] != baseline) {
                        let sig = format!(
                            "emi_mismatch:{}:{}_vs_{}",
                            bad_run.mode.name(),
                            baseline.tag(),
                            bad_run.outcomes[slot].tag()
                        );
                        record_emi_finding(
                            runner,
                            s,
                            vi,
                            &orig,
                            vp,
                            &baseline,
                            &iso_runs,
                            FindingKind::BackendMismatch,
                            &sig,
                            parsed_modes,
                            max_reduce_calls,
                            do_reduce,
                            store,
                        )?;
                    }
                } else {
                    let mut g = store.lock().unwrap();
                    g.state.total_values += 1;
                    g.state.per_campaign.entry("emi".into()).or_default().runtime_values += 1;
                }
            }
            Ok(())
        })
    })
}

#[allow(clippy::too_many_arguments)]
fn record_emi_finding(
    runner: &Runner,
    seed: u64,
    vi: usize,
    orig: &Program,
    variant: &Program,
    baseline: &Outcome,
    vruns: &[ModeRun],
    kind: FindingKind,
    sig: &str,
    modes: &[OracleMode],
    max_reduce_calls: usize,
    do_reduce: bool,
    store: &Mutex<RunStore>,
) -> Result<()> {
    let tags = vec!["emi".to_string(), format!("v{vi}")];
    let hit = store
        .lock()
        .unwrap()
        .register_hit_fingerprint("emi", &kind, sig, &tags);
    let Some((bug_id, fp)) = hit else {
        return Ok(());
    };

    let (final_src, final_prog, orig_lines, red_lines) = if do_reduce && max_reduce_calls > 0 && !vruns.is_empty() {
        let out_red = reduce_program_with_oracle(variant, max_reduce_calls, |cand| {
            let (ck, runs) = runner.evaluate_program(cand, modes)?;
            if !ck.ok {
                return Ok(false);
            }
            Ok(analyze_slot(&runs, 0).is_some())
        })?;
        (
            out_red.source,
            out_red.program,
            out_red.stats.original_lines,
            out_red.stats.reduced_lines,
        )
    } else {
        let s = variant.render_standalone();
        let n = s.lines().count();
        (s, Some(variant.clone()), n, n)
    };

    let mut outcomes = if vruns.is_empty() {
        HashMap::new()
    } else {
        summarize_slot_outcomes(vruns, 0)
    };
    outcomes.insert("orig_baseline".to_string(), baseline.summary());

    let entry = store.lock().unwrap().drop_blood_finding(
        &bug_id,
        &fp,
        seed,
        "emi",
        kind,
        sig,
        &tags,
        &outcomes,
        &final_src,
        Some(orig.render_standalone()),
        final_prog,
        orig_lines,
        red_lines,
        Some(serde_json::json!({ "variant_index": vi })),
    )?;
    eprintln!(
        "[HIT] {} (emi) seed={} v={} lines={}->{} -> {}",
        entry.bug_id, seed, vi, orig_lines, red_lines, entry.primary_file
    );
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
    resume: bool,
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
    let cfg_json = serde_json::json!({
        "command": "hunt-inc",
        "compiler": compiler.display().to_string(),
        "modes": parsed_modes.iter().map(|m| m.name()).collect::<Vec<_>>(),
        "seed": seed,
        "count": count,
        "edits": edits,
        "check_dev_run": check_dev_run,
        "resume": resume,
    });
    let store = Mutex::new(RunStore::open(&out, &compiler, seed, resume, cfg_json)?);
    let start_seed = store.lock().unwrap().state.next_seed;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers.max(1))
        .build()?;
    let seeds: Vec<u64> = (0..count).map(|i| start_seed.wrapping_add(i)).collect();

    run_inc_wave(
        &runner,
        &pool,
        &seeds,
        edits,
        &parsed_modes,
        check_dev_run,
        minimize,
        &store,
    )?;

    let mut g = store.lock().unwrap();
    g.state.next_seed = start_seed.wrapping_add(count);
    g.save_checkpoint(t0.elapsed().as_millis())?;
    let mut final_st = g.state.clone();
    final_st.elapsed_ms_total += t0.elapsed().as_millis();
    println!("{}", serde_json::to_string_pretty(&g.build_summary_json(&final_st))?);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_inc_wave(
    runner: &Runner,
    pool: &rayon::ThreadPool,
    seeds: &[u64],
    edits: usize,
    parsed_modes: &[OracleMode],
    check_dev_run: bool,
    minimize: bool,
    store: &Mutex<RunStore>,
) -> Result<()> {
    pool.install(|| -> Result<()> {
        seeds.par_iter().try_for_each(|&s| -> Result<()> {
            let scen = generate_inc_ast_scenario(s, edits);
            let mut mode_temps = Vec::with_capacity(parsed_modes.len());
            for _ in parsed_modes {
                mode_temps.push(TempDir::new()?);
            }

            for (si, step) in scen.steps.iter().enumerate() {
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
                        let mut g = store.lock().unwrap();
                        let st = &mut g.state;
                        st.total_generated += 1;
                        let ce = st.per_campaign.entry("inc".into()).or_default();
                        ce.generated += 1;
                        if matches!(cold_vm, Outcome::Refused { .. } | Outcome::Missing) {
                            st.total_rejected += 1;
                            ce.check_rejected += 1;
                        } else {
                            st.total_accepted += 1;
                            ce.check_accepted += 1;
                            if warm_run.outcomes[0] == *cold_vm {
                                st.total_values += 1;
                                ce.runtime_values += 1;
                            }
                        }
                    }

                    if warm_run.outcomes[0] != *cold_vm {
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

                        let kind = if warm_run.outcomes[0].is_safety_violation()
                            || oracle_out.is_safety_violation()
                        {
                            FindingKind::SoundnessMemorySafety
                        } else {
                            FindingKind::BackendMismatch
                        };
                        let sig = format!(
                            "inc:{chan}:{}:{}:{}_vs_{}",
                            mode.name(),
                            step.label,
                            warm_run.outcomes[0].tag(),
                            oracle_out.tag()
                        );
                        let tags = vec![chan.to_string(), mode.name().to_string()];
                        let hit = store
                            .lock()
                            .unwrap()
                            .register_hit_fingerprint("inc", &kind, &sig, &tags);
                        if let Some((bug_id, fp)) = hit {
                            let min_scen = if minimize && chan == "blood_test_inc" {
                                reduce_inc_scenario(runner, &scen, si, mode, false)?
                            } else {
                                scen.clone()
                            };
                            let entry = store.lock().unwrap().drop_inc_finding(
                                &bug_id,
                                &fp,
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
                            )?;
                            eprintln!(
                                "[HIT] {} (inc/{}/{}) seed={} step={} -> {}",
                                entry.bug_id, chan, mode.name(), s, si, entry.primary_file
                            );
                        }
                        found_here = true;
                        break;
                    }

                    if check_dev_run && matches!(mode, OracleMode::X64 | OracleMode::LlvmDev) {
                        let is_x64 = mode == OracleMode::X64;
                        let warm_bin = runner.run_dev_binary(
                            &warm_ws,
                            &warm_db,
                            "incws.main",
                            is_x64,
                            false,
                        )?;
                        let expected_bin = match cold_vm {
                            Outcome::Value { value } => value
                                .parse::<u64>()
                                .map(|v| Outcome::Value {
                                    value: format!("exit:{}", v & 127),
                                })
                                .unwrap_or_else(|_| Outcome::Missing),
                            _ => Outcome::Missing,
                        };
                        if expected_bin != Outcome::Missing && warm_bin != expected_bin {
                            let kind = if warm_bin.is_safety_violation() {
                                FindingKind::SoundnessMemorySafety
                            } else {
                                FindingKind::BackendMismatch
                            };
                            let sig = format!(
                                "inc:blood_run_dev:{}:{}:{}_vs_{}",
                                mode.name(),
                                step.label,
                                warm_bin.tag(),
                                expected_bin.tag()
                            );
                            let tags = vec!["blood_run_dev".to_string(), mode.name().to_string()];
                            let hit = store
                                .lock()
                                .unwrap()
                                .register_hit_fingerprint("inc", &kind, &sig, &tags);
                            if let Some((bug_id, fp)) = hit {
                                let min_scen = if minimize {
                                    reduce_inc_scenario(runner, &scen, si, mode, true)?
                                } else {
                                    scen.clone()
                                };
                                let entry = store.lock().unwrap().drop_inc_finding(
                                    &bug_id,
                                    &fp,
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
                                )?;
                                eprintln!(
                                    "[HIT] {} (inc/run_dev/{}) seed={} step={} -> {}",
                                    entry.bug_id, mode.name(), s, si, entry.primary_file
                                );
                            }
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
    })
}

/// Unified resumable long-running orchestrator rotating all BloodSmith engines.
#[allow(clippy::too_many_arguments)]
fn run_marathon(
    compiler: PathBuf,
    std_store: Option<PathBuf>,
    blood_cc: Option<PathBuf>,
    seed: u64,
    max_count: u64,
    duration_sec: u64,
    campaigns_csv: &str,
    batch: usize,
    workers: usize,
    modes: &str,
    native_modes: &str,
    emi_every: usize,
    inc_every: usize,
    pool_every: usize,
    timeout: u64,
    blood_jobs: usize,
    out: PathBuf,
    resume: bool,
    max_reduce_calls: usize,
    no_reduce: bool,
) -> Result<()> {
    let parsed_modes = parse_modes(modes)?;
    let parsed_native_modes = parse_modes(native_modes)?;
    let camp_list: Vec<Campaign> = campaigns_csv
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(parse_campaign_name)
        .collect::<Result<Vec<_>>>()?;
    if camp_list.is_empty() {
        anyhow::bail!("--campaigns must list at least one campaign");
    }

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
    let deadline = if duration_sec > 0 {
        Some(t0 + Duration::from_secs(duration_sec))
    } else {
        None
    };

    let cfg_json = serde_json::json!({
        "command": "marathon",
        "compiler": compiler.display().to_string(),
        "campaigns": camp_list.iter().map(|c| c.name()).collect::<Vec<_>>(),
        "modes": parsed_modes.iter().map(|m| m.name()).collect::<Vec<_>>(),
        "native_modes": parsed_native_modes.iter().map(|m| m.name()).collect::<Vec<_>>(),
        "seed": seed,
        "max_count": max_count,
        "duration_sec": duration_sec,
        "batch": batch_size,
        "workers": num_workers,
        "emi_every": emi_every,
        "inc_every": inc_every,
        "pool_every": pool_every,
        "resume": resume,
    });
    let store = Mutex::new(RunStore::open(&out, &compiler, seed, resume, cfg_json)?);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(num_workers)
        .build()
        .context("build rayon thread pool")?;

    let mut round: usize = 0;
    let mut seeds_this_session: u64 = 0;
    let wave_seeds = (batch_size * num_workers) as u64;

    loop {
        if let Some(dl) = deadline {
            if Instant::now() >= dl {
                break;
            }
        }
        if max_count > 0 && seeds_this_session >= max_count {
            break;
        }

        let camp = camp_list[round % camp_list.len()];
        let cur_seed = store.lock().unwrap().state.next_seed;
        let rem = if max_count > 0 {
            (max_count - seeds_this_session).min(wave_seeds)
        } else {
            wave_seeds
        };
        if rem == 0 {
            break;
        }

        // 1. Primary single-file campaign wave (batched across workers)
        let wave: Vec<u64> = (0..rem).map(|i| cur_seed.wrapping_add(i)).collect();
        let chunks: Vec<Vec<u64>> = wave.chunks(batch_size).map(|c| c.to_vec()).collect();
        let wave_modes = if camp == Campaign::ConcPool {
            &parsed_native_modes
        } else {
            &parsed_modes
        };
        pool.install(|| -> Result<()> {
            chunks.par_iter().try_for_each(|chunk| -> Result<()> {
                let units: Vec<CaseUnit> = chunk.iter().map(|&s| generate_case(camp, s)).collect();
                process_batch(
                    &runner,
                    camp.name(),
                    &units,
                    wave_modes,
                    max_reduce_calls,
                    !no_reduce,
                    &store,
                )
            })
        })?;
        seeds_this_session += rem;
        let mut next_s = cur_seed.wrapping_add(rem);

        // 2. Periodic native `conc-pool` (`Tasks.Deterministic == PoolTasks`) mini-wave
        if pool_every > 0
            && (round + 1).is_multiple_of(pool_every)
            && deadline.is_none_or(|dl| Instant::now() < dl)
        {
            let p_count = (num_workers * 2) as u64;
            let p_seeds: Vec<u64> = (0..p_count).map(|i| next_s.wrapping_add(i)).collect();
            let p_chunks: Vec<Vec<u64>> = p_seeds.chunks(2).map(|c| c.to_vec()).collect();
            pool.install(|| -> Result<()> {
                p_chunks.par_iter().try_for_each(|chunk| -> Result<()> {
                    let units: Vec<CaseUnit> = chunk
                        .iter()
                        .map(|&s| generate_case(Campaign::ConcPool, s))
                        .collect();
                    process_batch(
                        &runner,
                        "conc-pool",
                        &units,
                        &parsed_native_modes,
                        max_reduce_calls,
                        !no_reduce,
                        &store,
                    )
                })
            })?;
            next_s = next_s.wrapping_add(p_count);
            seeds_this_session += p_count;
        }

        // 3. Periodic Profiled EMI mini-wave
        if emi_every > 0
            && (round + 1).is_multiple_of(emi_every)
            && deadline.is_none_or(|dl| Instant::now() < dl)
        {
            let e_count = num_workers as u64;
            let e_seeds: Vec<u64> = (0..e_count).map(|i| next_s.wrapping_add(i)).collect();
            run_emi_wave(
                &runner,
                &pool,
                &e_seeds,
                2,
                &parsed_modes,
                max_reduce_calls,
                !no_reduce,
                &store,
            )?;
            next_s = next_s.wrapping_add(e_count);
            seeds_this_session += e_count;
        }

        // 4. Periodic 4-file AST Incremental mini-wave
        if inc_every > 0
            && (round + 1).is_multiple_of(inc_every)
            && deadline.is_none_or(|dl| Instant::now() < dl)
        {
            let i_count = (num_workers / 2).max(2) as u64;
            let i_seeds: Vec<u64> = (0..i_count).map(|i| next_s.wrapping_add(i)).collect();
            let inc_modes: Vec<OracleMode> = parsed_modes
                .iter()
                .copied()
                .filter(|m| matches!(m, OracleMode::Vm | OracleMode::LlvmDev | OracleMode::X64))
                .collect();
            let inc_modes = if inc_modes.is_empty() {
                vec![OracleMode::Vm, OracleMode::LlvmDev, OracleMode::X64]
            } else {
                inc_modes
            };
            run_inc_wave(&runner, &pool, &i_seeds, 4, &inc_modes, false, true, &store)?;
            next_s = next_s.wrapping_add(i_count);
            seeds_this_session += i_count;
        }

        round += 1;
        {
            let mut g = store.lock().unwrap();
            g.state.next_seed = next_s;
            g.save_checkpoint(t0.elapsed().as_millis())?;
            let secs = t0.elapsed().as_secs_f64().max(0.001);
            let acc_pct = (g.state.total_accepted as f64) * 100.0
                / (g.state.total_generated.max(1) as f64);
            let _ = g.append_event(&serde_json::json!({
                "event": "round",
                "round": round,
                "campaign": camp.name(),
                "next_seed": next_s,
                "total_generated": g.state.total_generated,
                "accept_pct": (acc_pct * 100.0).round() / 100.0,
                "findings_unique": g.state.findings_unique,
                "elapsed_sec": (secs * 10.0).round() / 10.0,
            }));
            eprintln!(
                "[marathon r={round} camp={}] total={} ({:.1}/s) | accept={:.1}% | hits={} | next_seed={next_s}",
                camp.name(),
                g.state.total_generated,
                seeds_this_session as f64 / secs,
                acc_pct,
                g.state.findings_unique,
            );
        }
    }

    let g = store.lock().unwrap();
    g.save_checkpoint(t0.elapsed().as_millis())?;
    let mut final_st = g.state.clone();
    final_st.elapsed_ms_total += t0.elapsed().as_millis();
    let _ = g.append_event(&serde_json::json!({
        "event": "finished",
        "rounds": round,
        "findings_unique": final_st.findings_unique,
        "total_generated": final_st.total_generated,
    }));
    println!("{}", serde_json::to_string_pretty(&g.build_summary_json(&final_st))?);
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
    // Accept EITHER a `BUG-*.json` FindingJsonArtifact OR a raw `Program` JSON!
    let prog: Program = if let Ok(art) = serde_json::from_str::<FindingJsonArtifact>(&raw) {
        art.program
            .context("finding JSON does not contain a typed `program` AST")?
    } else {
        serde_json::from_str(&raw).context("parse program JSON")?
    };

    let (ck, runs) = runner.evaluate_program(&prog, &parsed_modes)?;
    let (target_kind, target_sig) = if ck.crashed {
        (FindingKind::CompilerCrash, "check_crash".to_string())
    } else if !ck.ok {
        anyhow::bail!("program does not pass blood check and did not crash");
    } else if let Some((k, s)) = analyze_slot(&runs, 0) {
        (k, s)
    } else {
        anyhow::bail!("program did not trigger any finding across modes={modes}");
    };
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
    camp_name: &str,
    units: &[CaseUnit],
    modes: &[OracleMode],
    max_reduce_calls: usize,
    do_reduce: bool,
    store: &Mutex<RunStore>,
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
            {
                let mut g = store.lock().unwrap();
                g.state.total_generated += 1;
                g.state.total_crashed += 1;
                let ce = g.state.per_campaign.entry(camp_name.into()).or_default();
                ce.generated += 1;
                ce.check_crashed += 1;
            }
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
                max_reduce_calls,
                do_reduce,
                store,
            )?;
            return Ok(());
        }
        let mid = units.len() / 2;
        process_batch(runner, camp_name, &units[..mid], modes, max_reduce_calls, do_reduce, store)?;
        process_batch(runner, camp_name, &units[mid..], modes, max_reduce_calls, do_reduce, store)?;
        return Ok(());
    }

    if !check.ok {
        if units.len() == 1 {
            let mut g = store.lock().unwrap();
            g.state.total_generated += 1;
            g.state.total_rejected += 1;
            let ce = g.state.per_campaign.entry(camp_name.into()).or_default();
            ce.generated += 1;
            ce.check_rejected += 1;
            return Ok(());
        }
        let rejected = extract_rejected_slots(&check.diagnostics, units.len());
        if !rejected.is_empty() && rejected.len() < units.len() {
            let rej_set: HashSet<usize> = rejected.into_iter().collect();
            {
                let mut g = store.lock().unwrap();
                let n = rej_set.len() as u64;
                g.state.total_generated += n;
                g.state.total_rejected += n;
                let ce = g.state.per_campaign.entry(camp_name.into()).or_default();
                ce.generated += n;
                ce.check_rejected += n;
            }
            let survivors: Vec<CaseUnit> = units
                .iter()
                .enumerate()
                .filter_map(|(i, u)| (!rej_set.contains(&i)).then_some(u.clone()))
                .collect();
            return process_batch(
                runner,
                camp_name,
                &survivors,
                modes,
                max_reduce_calls,
                do_reduce,
                store,
            );
        }
        let mid = units.len() / 2;
        process_batch(runner, camp_name, &units[..mid], modes, max_reduce_calls, do_reduce, store)?;
        process_batch(runner, camp_name, &units[mid..], modes, max_reduce_calls, do_reduce, store)?;
        return Ok(());
    }

    let mut runs = Vec::with_capacity(modes.len());
    for &m in modes {
        runs.push(runner.run_mode(&workdir, &db, m, units.len())?);
    }

    let whole_batch_infra = runs.iter().any(|r| r.timed_out || r.parse_error.is_some());
    if whole_batch_infra && units.len() > 1 {
        let mid = units.len() / 2;
        process_batch(runner, camp_name, &units[..mid], modes, max_reduce_calls, do_reduce, store)?;
        process_batch(runner, camp_name, &units[mid..], modes, max_reduce_calls, do_reduce, store)?;
        return Ok(());
    }

    {
        let mut g = store.lock().unwrap();
        let n = units.len() as u64;
        g.state.total_generated += n;
        g.state.total_accepted += n;
        let ce = g.state.per_campaign.entry(camp_name.into()).or_default();
        ce.generated += n;
        ce.check_accepted += n;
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
                    max_reduce_calls,
                    do_reduce,
                    store,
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
                        max_reduce_calls,
                        do_reduce,
                        store,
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
                        0,
                        false,
                        store,
                    )?;
                }
            }
        } else {
            let mut g = store.lock().unwrap();
            let first_out = runs.first().map(|r| &r.outcomes[slot]);
            match first_out {
                Some(Outcome::Value { .. }) => {
                    g.state.total_values += 1;
                    g.state
                        .per_campaign
                        .entry(camp_name.into())
                        .or_default()
                        .runtime_values += 1;
                }
                Some(Outcome::Trap { .. }) => {
                    g.state.total_traps += 1;
                    g.state
                        .per_campaign
                        .entry(camp_name.into())
                        .or_default()
                        .runtime_traps += 1;
                }
                _ => {}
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
    max_reduce_calls: usize,
    do_reduce: bool,
    store: &Mutex<RunStore>,
) -> Result<()> {
    let hit = store
        .lock()
        .unwrap()
        .register_hit_fingerprint(&unit.campaign, &kind, sig, &unit.tags);
    let Some((bug_id, fp)) = hit else {
        return Ok(());
    };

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

    let outcomes = if runs.is_empty() {
        HashMap::new()
    } else {
        summarize_slot_outcomes(runs, 0)
    };

    let entry = store.lock().unwrap().drop_blood_finding(
        &bug_id,
        &fp,
        unit.seed,
        &unit.campaign,
        kind,
        sig,
        &unit.tags,
        &outcomes,
        &final_src,
        None,
        final_prog,
        orig_lines,
        red_lines,
        None,
    )?;
    eprintln!(
        "[HIT] {} ({}) seed={} kind={:?} lines={}->{} -> {}",
        entry.bug_id, unit.campaign, unit.seed, entry.kind, orig_lines, red_lines, entry.primary_file
    );
    Ok(())
}
