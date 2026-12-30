use anyhow::{Context, Result};
use bs_ast::{render_batch, CaseUnit};
use bs_exec::{
    analyze_slot, extract_rejected_slots, summarize_slot_outcomes, FindingKind, ModeRun,
    OracleMode, Runner, RunnerConfig,
};
use bs_gen::{generate_case, incremental::generate_inc_scenario, Campaign};
use bs_reduce::reduce_case;
use clap::{Parser, Subcommand, ValueEnum};
use rayon::prelude::*;
use serde::Serialize;
use std::collections::{HashMap, HashSet};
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
#[command(name = "bloodsmith", about = "Csmith-like fuzzer and bug hunter for Blood")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Print a single generated Blood program for inspection.
    Emit {
        #[arg(long, value_enum, default_value_t = CliCampaign::Soundness)]
        campaign: CliCampaign,
        #[arg(long, default_value_t = 1)]
        seed: u64,
    },
    /// Run a batched, multi-core, multi-oracle bug hunting sweep.
    Hunt {
        #[arg(long, value_enum, default_value_t = CliCampaign::Soundness)]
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
        #[arg(long, default_value_t = 16)]
        batch: usize,
        #[arg(long, default_value_t = 4)]
        workers: usize,
        #[arg(long, default_value = "vm,asan-dev,guard-underflow")]
        modes: String,
        #[arg(long, default_value_t = 20)]
        timeout: u64,
        #[arg(long, default_value_t = 2)]
        blood_jobs: usize,
        #[arg(long, default_value = "./repros")]
        out: PathBuf,
        #[arg(long, default_value_t = 40)]
        max_reduce_calls: usize,
        #[arg(long)]
        no_reduce: bool,
    },
    /// Run warm-vs-cold multi-file incremental cache soundness fuzzing (inspired by #12354).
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
        #[arg(long, default_value_t = 25)]
        timeout: u64,
        #[arg(long, default_value_t = 2)]
        blood_jobs: usize,
        #[arg(long, default_value = "./repros-inc")]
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
    executed_ok: u64,
    findings_total: u64,
    findings_unique: u64,
    elapsed_ms: u128,
    repros: Vec<SavedFinding>,
}

#[derive(Debug, Serialize)]
struct SavedFinding {
    seed: u64,
    kind: FindingKind,
    signature: String,
    tags: Vec<String>,
    outcomes: HashMap<String, String>,
    original_lines: usize,
    reduced_lines: usize,
    repro_dir: String,
}

struct SharedState {
    seen_sigs: HashSet<String>,
    summary: HuntSummary,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Emit { campaign, seed } => {
            let unit = generate_case(campaign.into(), seed);
            print!("{}", unit.render_standalone());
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
            let parsed_modes: Vec<OracleMode> = modes
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(OracleMode::parse)
                .collect::<Result<Vec<_>>>()?;
            if parsed_modes.is_empty() {
                anyhow::bail!("--modes must list at least one oracle mode");
            }
            let cfg = RunnerConfig {
                compiler: compiler.clone(),
                std_store,
                blood_cc,
                timeout_sec: timeout,
                jobs: blood_jobs,
            };
            let runner = Runner::new(cfg);
            let camp: Campaign = campaign.into();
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
            guard.summary.repros.sort_by_key(|r| r.seed);
            println!("{}", serde_json::to_string_pretty(&guard.summary)?);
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
            timeout,
            blood_jobs,
            out,
        } => {
            let parsed_modes: Vec<OracleMode> = modes
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(OracleMode::parse)
                .collect::<Result<Vec<_>>>()?;
            let cfg = RunnerConfig {
                compiler: compiler.clone(),
                std_store,
                blood_cc,
                timeout_sec: timeout,
                jobs: blood_jobs,
            };
            let runner = Runner::new(cfg);
            let t0 = Instant::now();
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers.max(1))
                .build()?;

            #[derive(Debug, Default, Serialize)]
            struct IncSummary {
                generated: u64,
                steps_compared: u64,
                mismatches: u64,
                elapsed_ms: u128,
                repros: Vec<String>,
            }
            let summary = Mutex::new(IncSummary {
                generated: count,
                ..Default::default()
            });

            let seeds: Vec<u64> = (0..count).map(|i| seed.wrapping_add(i)).collect();
            pool.install(|| -> Result<()> {
                seeds.par_iter().try_for_each(|&s| -> Result<()> {
                    let scen = generate_inc_scenario(s, edits);
                    let warm_tmp = TempDir::new()?;
                    let warm_ws = warm_tmp.path().join("ws");
                    let warm_db = warm_tmp.path().join("db");

                    for (si, step) in scen.steps.iter().enumerate() {
                        let pairs: Vec<(String, String)> = step
                            .files
                            .iter()
                            .map(|f| (f.rel_path.clone(), f.content.clone()))
                            .collect();
                        Runner::write_multi_file_package(&warm_ws, "incws", &pairs)?;

                        for &mode in &parsed_modes {
                            // Warm run: verdict cache ON, x64 fresh=false!
                            let warm_run =
                                runner.run_mode_opts(&warm_ws, &warm_db, mode, 1, false, false)?;
                            if si == 0 {
                                continue;
                            }
                            // Cold oracle: brand new empty workspace + brand new empty db + verdict cache OFF + x64 fresh=true!
                            let cold_tmp = TempDir::new()?;
                            let cold_ws = cold_tmp.path().join("ws");
                            let cold_db = cold_tmp.path().join("db");
                            Runner::write_multi_file_package(&cold_ws, "incws", &pairs)?;
                            let cold_run =
                                runner.run_mode_opts(&cold_ws, &cold_db, mode, 1, true, true)?;

                            summary.lock().unwrap().steps_compared += 1;
                            if warm_run.outcomes[0] != cold_run.outcomes[0] {
                                let dir = out.join(format!(
                                    "inc-seed-{}-step{}-{}-{}",
                                    s,
                                    si,
                                    step.label,
                                    mode.name()
                                ));
                                fs::create_dir_all(&dir)?;
                                fs::write(
                                    dir.join("scenario.json"),
                                    serde_json::to_string_pretty(&scen)?,
                                )?;
                                fs::write(
                                    dir.join("diff.json"),
                                    serde_json::to_string_pretty(&serde_json::json!({
                                        "seed": s,
                                        "step_index": si,
                                        "step_label": step.label,
                                        "mode": mode.name(),
                                        "warm": warm_run.outcomes[0],
                                        "cold": cold_run.outcomes[0],
                                        "warm_detail": warm_run.raw_details[0],
                                        "cold_detail": cold_run.raw_details[0],
                                    }))?,
                                )?;
                                eprintln!(
                                    "[INC-MISMATCH] seed={} step={} ({}) mode={} warm={} vs cold={}",
                                    s,
                                    si,
                                    step.label,
                                    mode.name(),
                                    warm_run.outcomes[0].summary(),
                                    cold_run.outcomes[0].summary()
                                );
                                let mut g = summary.lock().unwrap();
                                g.mismatches += 1;
                                g.repros.push(dir.display().to_string());
                                break;
                            }
                        }
                    }
                    Ok(())
                })
            })?;

            let mut g = summary.lock().unwrap();
            g.elapsed_ms = t0.elapsed().as_millis();
            println!("{}", serde_json::to_string_pretty(&*g)?);
        }
    }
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
            shared.lock().unwrap().summary.executed_ok += 1;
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
    let dedup_key = format!("{:?}|{sig}|{}", kind, unit.tags.join("+"));
    {
        let mut guard = shared.lock().unwrap();
        guard.summary.findings_total += 1;
        if !guard.seen_sigs.insert(dedup_key) {
            return Ok(());
        }
        guard.summary.findings_unique += 1;
    }

    let (final_src, orig_lines, red_lines) = if do_reduce && max_reduce_calls > 0 {
        let out = reduce_case(runner, unit, modes, &kind, sig, max_reduce_calls)?;
        (out.source, out.stats.original_lines, out.stats.reduced_lines)
    } else {
        let s = unit.render_standalone();
        let n = s.lines().count();
        (s, n, n)
    };

    let dir_name = format!(
        "{}-seed-{}-{}",
        unit.campaign,
        unit.seed,
        sanitize_filename(sig)
    );
    let repro_dir = out_dir.join(dir_name);
    fs::create_dir_all(&repro_dir)?;
    fs::write(repro_dir.join("repro.blood"), &final_src)?;
    fs::write(
        repro_dir.join("package.blood"),
        "Package { name: \"bsfuzz\" }\n",
    )?;

    let outcomes = if runs.is_empty() {
        HashMap::new()
    } else {
        summarize_slot_outcomes(runs, 0)
    };

    let saved = SavedFinding {
        seed: unit.seed,
        kind,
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
        "[FOUND] seed={} kind={:?} sig={} lines={}->{} dir={}",
        saved.seed,
        saved.kind,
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
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .take(48)
        .collect();
    if out.is_empty() {
        out.push_str("finding");
    }
    out
}
