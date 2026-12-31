//! Multi-oracle batched hunting (`hunt`), Profiled EMI (`hunt-emi`), 4-file AST incremental
//! hunting (`hunt-inc`), and offline 9-pass AST reduction (`reduce`).

use crate::cli::{parse_finding_kind, parse_modes};
use crate::io::{atomic_write_json, FindingJsonArtifact, RunStore};
use anyhow::{bail, Context, Result};
use bs_ast::{render_batch, CaseUnit, MultiFileScenario, Program};
use bs_cov::{CoverageSnapshot, GlobalCoverage};
use bs_exec::{
    analyze_slot, extract_rejected_slots, summarize_slot_outcomes, CheckResult, FindingKind,
    ModeRun, OracleMode, Outcome, Runner, RunnerConfig,
};
use bs_gen::emi::{instrument_for_emi_probe, mutate_emi_variant};
use bs_gen::inc_ast::generate_inc_ast_scenario;
use bs_gen::synth::{synthesize_program, SynthProfile};
use bs_gen::{generate_case, Campaign};
use bs_reduce::{reduce_case, reduce_inc_scenario, reduce_program_with_oracle};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Summary metrics returned by each hunting wave (shared by standalone commands and `marathon`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WaveMetrics {
    pub generated: u64,
    pub accepted: u64,
    pub rejected: u64,
    pub crashed: u64,
    pub values: u64,
    pub traps: u64,
    pub findings_total: u64,
    pub findings_unique: u64,
    pub elapsed_ms: u128,
    #[serde(default)]
    pub new_edges: u32,
    #[serde(default)]
    pub rare_edges: u32,
    #[serde(default)]
    pub cov_execs: u64,
}

/// Observe a slice of SanitizerCoverage snapshots into `global_cov`, accumulating
/// `new_edges`, `rare_edges`, and `cov_execs` into `metrics`.
///
/// Returns `(batch_new_edges, batch_rare_edges, merged_hit_edges)` where `merged_hit_edges`
/// is populated whenever `batch_new_edges > 0` for cross-pollination into `CorpusQueue`.
pub fn observe_cov_snapshots(
    global_cov: &mut GlobalCoverage,
    snapshots: &[CoverageSnapshot],
    metrics: &mut WaveMetrics,
) -> (u32, u32, Vec<u32>) {
    let mut batch_new = 0u32;
    let mut batch_rare = 0u32;
    for snap in snapshots {
        let delta = global_cov.observe(snap);
        batch_new = batch_new.saturating_add(delta.new_edges);
        batch_rare = batch_rare.saturating_add(delta.rare_edges);
        metrics.new_edges = metrics.new_edges.saturating_add(delta.new_edges);
        metrics.rare_edges = metrics.rare_edges.saturating_add(delta.rare_edges);
        metrics.cov_execs = metrics.cov_execs.saturating_add(1);
    }
    let mut merged_edges = Vec::new();
    if batch_new > 0 {
        for snap in snapshots {
            merged_edges.extend(snap.hit_edges());
        }
        merged_edges.sort_unstable();
        merged_edges.dedup();
    }
    (batch_new, batch_rare, merged_edges)
}

/// Evaluate a typed `Program` across `modes`, capturing `blood-cov` snapshots on `check` and
/// the first oracle mode whenever `runner.has_coverage()` is enabled.
pub(crate) fn evaluate_program_with_coverage(
    runner: &Runner,
    program: &Program,
    modes: &[OracleMode],
) -> Result<(CheckResult, Vec<ModeRun>, Vec<CoverageSnapshot>)> {
    if !runner.has_coverage() {
        let (ck, runs) = runner.evaluate_program(program, modes)?;
        return Ok((ck, runs, Vec::new()));
    }
    let src = program.render_standalone();
    let tmp = runner.make_temp_dir().context("create temp dir")?;
    let workdir = tmp.path().join("pkg");
    let db = tmp.path().join("db");
    Runner::write_package(&workdir, "bs_eval", &src)?;

    let mut snaps = Vec::new();
    let (check, check_snap) =
        runner.run_check_with_coverage(&workdir, &db, false, runner.config().timeout_sec + 15)?;
    if let Some(s) = check_snap {
        snaps.push(s);
    }
    if !check.ok {
        return Ok((check, Vec::new(), snaps));
    }

    let mut runs = Vec::with_capacity(modes.len());
    for (idx, &m) in modes.iter().enumerate() {
        if idx == 0 {
            let (run, mode_snap) = runner.run_mode_with_coverage(&workdir, &db, m, 1)?;
            if let Some(s) = mode_snap {
                snaps.push(s);
            }
            runs.push(run);
        } else {
            runs.push(runner.run_mode(&workdir, &db, m, 1)?);
        }
    }
    Ok((check, runs, snaps))
}

pub(crate) fn load_or_init_cov(out_dir: &Path, resume: bool) -> Result<GlobalCoverage> {
    let cov_path = out_dir.join("coverage_state.bin");
    if resume && cov_path.is_file() {
        GlobalCoverage::load_binary(&cov_path).with_context(|| {
            format!(
                "failed to load existing coverage checkpoint {} (refusing to overwrite corrupt state)",
                cov_path.display()
            )
        })
    } else {
        Ok(GlobalCoverage::new())
    }
}

pub(crate) fn save_cov_files(out_dir: &Path, global_cov: &GlobalCoverage) -> Result<()> {
    global_cov.save_binary(&out_dir.join("coverage_state.bin"))?;
    atomic_write_json(
        &out_dir.join("coverage_summary.json"),
        &global_cov.summary(),
    )?;
    Ok(())
}

const EMI_PROFILES: &[SynthProfile] = &[
    SynthProfile::Full,
    SynthProfile::ProverHeavy,
    SynthProfile::GenericsHeavy,
    SynthProfile::OwnershipHeavy,
];

// =========================================================================
// 1. Batched Multi-Oracle Differential Hunting (`bloodsmith hunt`)
// =========================================================================

#[allow(clippy::too_many_arguments)]
pub fn run_hunt(
    runner_cfg: RunnerConfig,
    campaign: Campaign,
    start_seed: u64,
    count: usize,
    batch_size: usize,
    workers: usize,
    modes: Vec<OracleMode>,
    out_dir: PathBuf,
    resume: bool,
    max_reduce_calls: usize,
    no_reduce: bool,
) -> Result<()> {
    if count == 0 {
        bail!("hunt --count must be at least 1");
    }
    let compiler = runner_cfg.compiler.clone();
    let config_json = serde_json::json!({
        "mode": "hunt",
        "campaign": campaign.name(),
        "start_seed": start_seed,
        "count": count,
        "batch": batch_size.max(1),
        "workers": workers.max(1),
        "modes": modes.iter().map(|m| m.name()).collect::<Vec<_>>(),
        "max_reduce_calls": max_reduce_calls,
        "no_reduce": no_reduce,
    });
    let mut store = RunStore::open(&out_dir, &compiler, start_seed, resume, config_json)?;
    let runner = Runner::new(runner_cfg);
    let mut global_cov = if runner.has_coverage() {
        Some(load_or_init_cov(&out_dir, resume)?)
    } else {
        None
    };

    let seed0 = store.state.next_seed;
    let metrics = run_hunt_wave(
        &runner,
        &mut store,
        campaign,
        seed0,
        count,
        batch_size,
        workers,
        &modes,
        max_reduce_calls,
        no_reduce,
        global_cov.as_mut(),
        None,
    )?;

    if let Some(ref gcov) = global_cov {
        save_cov_files(&out_dir, gcov)?;
    }
    store.append_event(&serde_json::json!({
        "event": "finished",
        "campaign": campaign.name(),
        "metrics": metrics,
    }))?;
    store.save_checkpoint(0)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&store.build_summary_json(&store.state))?
    );
    Ok(())
}

/// Execute one batched hunting wave against `runner` and persist findings/checkpoints to `store`.
///
/// When `global_cov` is `Some` and `runner.has_coverage()` is enabled, captures compiler-side
/// SanitizerCoverage snapshots on `check` and the first oracle mode of each batch, updates
/// `WaveMetrics.{new_edges, rare_edges, cov_execs}`, and optionally collects up to 4 interesting
/// `(standalone_source, hit_edges)` samples for cross-pollination into `CorpusQueue` / `DonorPool`.
#[allow(clippy::too_many_arguments)]
pub fn run_hunt_wave(
    runner: &Runner,
    store: &mut RunStore,
    campaign: Campaign,
    start_seed: u64,
    count: usize,
    batch_size: usize,
    workers: usize,
    modes: &[OracleMode],
    max_reduce_calls: usize,
    no_reduce: bool,
    mut global_cov: Option<&mut GlobalCoverage>,
    mut interesting_samples: Option<&mut Vec<(String, Vec<u32>)>>,
) -> Result<WaveMetrics> {
    if count == 0 {
        return Ok(WaveMetrics::default());
    }
    let eff_batch = batch_size.max(1);
    let eff_workers = workers.max(1);
    let camp_name = campaign.name();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(eff_workers)
        .build()
        .context("build hunt worker pool")?;

    let wave_start = Instant::now();
    let mut total = WaveMetrics::default();
    let all_seeds: Vec<u64> = (0..count).map(|i| start_seed + (i as u64)).collect();
    let batches: Vec<&[u64]> = all_seeds.chunks(eff_batch).collect();

    // Process in checkpoint waves of `eff_workers` batches so crashes never lose progress.
    for chunk in batches.chunks(eff_workers) {
        let chunk_start = Instant::now();
        let results: Vec<BatchOutcome> = pool.install(|| {
            chunk
                .par_iter()
                .map(|seed_slice| eval_seed_batch(runner, campaign, seed_slice, modes))
                .collect::<Result<Vec<_>>>()
        })?;

        let mut chunk_next_seed = store.state.next_seed;
        for res in results {
            total.generated += res.generated;
            total.accepted += res.accepted;
            total.rejected += res.rejected;
            total.crashed += res.crashed;
            total.values += res.values;
            total.traps += res.traps;

            if let Some(ref mut gcov) = global_cov {
                let (batch_new, _batch_rare, merged_edges) =
                    observe_cov_snapshots(gcov, &res.cov_snapshots, &mut total);
                if batch_new > 0 {
                    if let (Some(ref mut samples), Some(src)) =
                        (interesting_samples.as_mut(), res.sample_source)
                    {
                        if samples.len() < 4 {
                            samples.push((src, merged_edges));
                        }
                    }
                }
            }

            store.state.total_generated += res.generated;
            store.state.total_accepted += res.accepted;
            store.state.total_rejected += res.rejected;
            store.state.total_crashed += res.crashed;
            store.state.total_values += res.values;
            store.state.total_traps += res.traps;
            if res.max_seed_exclusive > chunk_next_seed {
                chunk_next_seed = res.max_seed_exclusive;
            }
            {
                let cs = store
                    .state
                    .per_campaign
                    .entry(camp_name.to_string())
                    .or_default();
                cs.generated += res.generated;
                cs.check_accepted += res.accepted;
                cs.check_rejected += res.rejected;
                cs.check_crashed += res.crashed;
                cs.runtime_values += res.values;
                cs.runtime_traps += res.traps;
            }

            for cand in res.findings {
                total.findings_total += 1;
                if let Some((bug_id, fp)) = store.register_hit_fingerprint(
                    camp_name,
                    &cand.kind,
                    &cand.sig,
                    &cand.unit.tags,
                ) {
                    total.findings_unique += 1;
                    let orig_src = cand.unit.render_standalone();
                    let orig_lines = orig_src.lines().count();

                    let (final_src, final_prog, reduced_lines, reduce_meta) =
                        if !no_reduce && max_reduce_calls > 0 {
                            match reduce_case(
                                runner,
                                &cand.unit,
                                modes,
                                &cand.kind,
                                &cand.sig,
                                max_reduce_calls,
                            ) {
                                Ok(red) => (
                                    red.source,
                                    red.program,
                                    red.stats.reduced_lines,
                                    Some(serde_json::to_value(&red.stats)?),
                                ),
                                Err(err) => {
                                    eprintln!("[hunt] reducer error on {bug_id}: {err}");
                                    (
                                        orig_src.clone(),
                                        cand.unit.program.clone(),
                                        orig_lines,
                                        None,
                                    )
                                }
                            }
                        } else {
                            (
                                orig_src.clone(),
                                cand.unit.program.clone(),
                                orig_lines,
                                None,
                            )
                        };

                    let entry = store.drop_blood_finding(
                        &bug_id,
                        &fp,
                        cand.unit.seed,
                        camp_name,
                        cand.kind.clone(),
                        &cand.sig,
                        &cand.unit.tags,
                        &cand.outcomes,
                        &final_src,
                        Some(orig_src),
                        final_prog,
                        orig_lines,
                        reduced_lines,
                        reduce_meta,
                    )?;
                    eprintln!(
                        "[HIT] {} ({}) seed={} kind={:?} sig={} lines={}->{} -> {}",
                        entry.bug_id,
                        camp_name,
                        entry.seed,
                        entry.kind,
                        entry.signature,
                        entry.original_lines,
                        entry.reduced_lines,
                        entry.primary_file
                    );
                }
            }
        }

        // Advance `next_seed` watermark only after every finding in this chunk is safely persisted.
        if chunk_next_seed > store.state.next_seed {
            store.state.next_seed = chunk_next_seed;
        }
        let chunk_ms = chunk_start.elapsed().as_millis();
        store.state.elapsed_ms_total += chunk_ms;
        store.append_event(&serde_json::json!({
            "event": "batch",
            "campaign": camp_name,
            "next_seed": store.state.next_seed,
            "generated": store.state.total_generated,
            "accepted": store.state.total_accepted,
            "unique_findings": store.state.findings_unique,
            "chunk_ms": chunk_ms,
        }))?;
        store.save_checkpoint(0)?;
        eprintln!(
            "[hunt:{camp_name}] seeds={} acc={}/{} rej={} crash={} vals={} traps={} hits={} ({}ms)",
            store.state.total_generated,
            store.state.total_accepted,
            store.state.total_generated,
            store.state.total_rejected,
            store.state.total_crashed,
            store.state.total_values,
            store.state.total_traps,
            store.state.findings_unique,
            chunk_ms
        );
    }

    total.elapsed_ms = wave_start.elapsed().as_millis();
    Ok(total)
}

struct CandidateFinding {
    unit: CaseUnit,
    kind: FindingKind,
    sig: String,
    outcomes: HashMap<String, String>,
}

#[derive(Default)]
struct BatchOutcome {
    generated: u64,
    accepted: u64,
    rejected: u64,
    crashed: u64,
    values: u64,
    traps: u64,
    max_seed_exclusive: u64,
    findings: Vec<CandidateFinding>,
    cov_snapshots: Vec<CoverageSnapshot>,
    sample_source: Option<String>,
}

fn eval_seed_batch(
    runner: &Runner,
    campaign: Campaign,
    seeds: &[u64],
    modes: &[OracleMode],
) -> Result<BatchOutcome> {
    let mut out = BatchOutcome {
        generated: seeds.len() as u64,
        max_seed_exclusive: seeds.iter().copied().max().map_or(0, |s| s + 1),
        ..Default::default()
    };
    if seeds.is_empty() {
        return Ok(out);
    }

    let units: Vec<CaseUnit> = seeds.iter().map(|&s| generate_case(campaign, s)).collect();
    let check_wall = runner.config().timeout_sec + 25;

    let tmp = runner.make_temp_dir()?;
    let pkg = tmp.path().join("pkg");
    let db = tmp.path().join("db");
    let batch_src = render_batch(&units);
    Runner::write_package(&pkg, "bsfuzz", &batch_src)?;
    let (check, check_snap) = runner.run_check_with_coverage(&pkg, &db, true, check_wall)?;
    if let Some(snap) = check_snap {
        out.cov_snapshots.push(snap);
    }

    if check.ok {
        out.accepted += units.len() as u64;
        if out.sample_source.is_none() {
            out.sample_source = units.first().map(CaseUnit::render_standalone);
        }
        eval_checked_batch(runner, &pkg, &db, &units, modes, &mut out)?;
        return Ok(out);
    }

    // Fast path when `blood check --all-errors` pinpoints rejected slots without crashing.
    if !check.crashed && !check.timed_out && units.len() > 1 {
        let bad_slots = extract_rejected_slots(&check.diagnostics, units.len());
        if !bad_slots.is_empty() && bad_slots.len() < units.len() {
            let bad_set: BTreeSet<usize> = bad_slots.into_iter().collect();
            let good_units: Vec<CaseUnit> = units
                .iter()
                .enumerate()
                .filter(|(i, _)| !bad_set.contains(i))
                .map(|(_, u)| u.clone())
                .collect();
            out.rejected += bad_set.len() as u64;

            let tmp2 = runner.make_temp_dir()?;
            let pkg2 = tmp2.path().join("pkg");
            let db2 = tmp2.path().join("db");
            Runner::write_package(&pkg2, "bsfuzz", &render_batch(&good_units))?;
            let (ck2, ck2_snap) = runner.run_check_with_coverage(&pkg2, &db2, true, check_wall)?;
            if let Some(snap) = ck2_snap {
                out.cov_snapshots.push(snap);
            }
            if ck2.ok {
                out.accepted += good_units.len() as u64;
                if out.sample_source.is_none() {
                    out.sample_source = good_units.first().map(CaseUnit::render_standalone);
                }
                eval_checked_batch(runner, &pkg2, &db2, &good_units, modes, &mut out)?;
                return Ok(out);
            }
            // Fall through to bisection on the remaining subset.
            let mut accepted = Vec::new();
            bisect_check_units(runner, &good_units, check_wall, &mut accepted, &mut out)?;
            if !accepted.is_empty() {
                if out.sample_source.is_none() {
                    out.sample_source = accepted.first().map(CaseUnit::render_standalone);
                }
                run_repacked_accepted(runner, &accepted, modes, check_wall, &mut out)?;
            }
            return Ok(out);
        }
    }

    // Check crashed, timed out, or diagnostics did not partition cleanly -> binary bisect!
    let mut accepted = Vec::new();
    bisect_check_units(runner, &units, check_wall, &mut accepted, &mut out)?;
    if !accepted.is_empty() {
        if out.sample_source.is_none() {
            out.sample_source = accepted.first().map(CaseUnit::render_standalone);
        }
        run_repacked_accepted(runner, &accepted, modes, check_wall, &mut out)?;
    }
    Ok(out)
}

fn bisect_check_units(
    runner: &Runner,
    units: &[CaseUnit],
    check_wall: u64,
    accepted: &mut Vec<CaseUnit>,
    out: &mut BatchOutcome,
) -> Result<()> {
    if units.is_empty() {
        return Ok(());
    }
    let tmp = runner.make_temp_dir()?;
    let pkg = tmp.path().join("pkg");
    let db = tmp.path().join("db");
    let src = if units.len() == 1 {
        units[0].render_standalone()
    } else {
        render_batch(units)
    };
    Runner::write_package(&pkg, "bsfuzz", &src)?;
    let ck = runner.run_check(&pkg, &db, true, check_wall)?;

    if ck.ok {
        accepted.extend_from_slice(units);
        return Ok(());
    }

    if units.len() == 1 {
        let u = units[0].clone();
        if ck.crashed {
            out.crashed += 1;
            let diag = extract_first_diag(&ck.diagnostics);
            let mut outcomes = HashMap::new();
            outcomes.insert("check".into(), format!("crash({diag})"));
            out.findings.push(CandidateFinding {
                unit: u,
                kind: FindingKind::CompilerCrash,
                sig: format!("check_crash:{diag}"),
                outcomes,
            });
        } else if ck.timed_out {
            out.crashed += 1;
            let mut outcomes = HashMap::new();
            outcomes.insert("check".into(), "timeout".into());
            out.findings.push(CandidateFinding {
                unit: u,
                kind: FindingKind::Timeout,
                sig: "check_timeout".to_string(),
                outcomes,
            });
        } else {
            out.rejected += 1;
        }
        return Ok(());
    }

    let mid = units.len() / 2;
    bisect_check_units(runner, &units[..mid], check_wall, accepted, out)?;
    bisect_check_units(runner, &units[mid..], check_wall, accepted, out)?;
    Ok(())
}

fn run_repacked_accepted(
    runner: &Runner,
    accepted: &[CaseUnit],
    modes: &[OracleMode],
    check_wall: u64,
    out: &mut BatchOutcome,
) -> Result<()> {
    out.accepted += accepted.len() as u64;
    let tmp = runner.make_temp_dir()?;
    let pkg = tmp.path().join("pkg");
    let db = tmp.path().join("db");
    let src = if accepted.len() == 1 {
        accepted[0].render_standalone()
    } else {
        render_batch(accepted)
    };
    Runner::write_package(&pkg, "bsfuzz", &src)?;
    let ck = runner.run_check(&pkg, &db, false, check_wall)?;
    if !ck.ok {
        // Rare cross-slot interaction: evaluate each unit cleanly as a singleton.
        for u in accepted {
            verify_singleton_case(runner, u, modes, out)?;
        }
        return Ok(());
    }
    eval_checked_batch(runner, &pkg, &db, accepted, modes, out)
}

fn eval_checked_batch(
    runner: &Runner,
    pkg: &Path,
    db: &Path,
    units: &[CaseUnit],
    modes: &[OracleMode],
    out: &mut BatchOutcome,
) -> Result<()> {
    let mut runs = Vec::with_capacity(modes.len());
    for (idx, &mode) in modes.iter().enumerate() {
        if idx == 0 {
            let (run, mode_snap) = runner.run_mode_with_coverage(pkg, db, mode, units.len())?;
            if let Some(snap) = mode_snap {
                out.cov_snapshots.push(snap);
            }
            runs.push(run);
        } else {
            runs.push(runner.run_mode(pkg, db, mode, units.len())?);
        }
    }

    let batch_infra_issue = units.len() > 1 && has_batch_wide_failure(&runs);
    if batch_infra_issue {
        bisect_mode_failure(runner, units, modes, out)?;
        return Ok(());
    }

    tally_runtime_stats(&runs, units.len(), out);

    for (slot, unit) in units.iter().enumerate() {
        if analyze_slot(&runs, slot).is_some() {
            if units.len() == 1 {
                if let Some((kind, sig)) = analyze_slot(&runs, 0) {
                    out.findings.push(CandidateFinding {
                        unit: unit.clone(),
                        kind,
                        sig,
                        outcomes: summarize_slot_outcomes(&runs, 0),
                    });
                }
            } else {
                // Always re-verify batch hits as standalone singletons to eliminate cross-talk.
                verify_singleton_case(runner, unit, modes, out)?;
            }
        }
    }
    Ok(())
}

fn has_batch_wide_failure(runs: &[ModeRun]) -> bool {
    runs.iter().any(|r| {
        r.timed_out
            || r.parse_error.is_some()
            || (r.mode.is_ir_only()
                && matches!(
                    r.outcomes.first(),
                    Some(
                        Outcome::Crash { .. }
                            | Outcome::InvalidIr { .. }
                            | Outcome::Timeout
                            | Outcome::SafetyViolation { .. }
                    )
                ))
    })
}

fn bisect_mode_failure(
    runner: &Runner,
    units: &[CaseUnit],
    modes: &[OracleMode],
    out: &mut BatchOutcome,
) -> Result<()> {
    if units.is_empty() {
        return Ok(());
    }
    if units.len() == 1 {
        return verify_singleton_case(runner, &units[0], modes, out);
    }
    let mid = units.len() / 2;
    for half in [&units[..mid], &units[mid..]] {
        let tmp = runner.make_temp_dir()?;
        let pkg = tmp.path().join("pkg");
        let db = tmp.path().join("db");
        let src = if half.len() == 1 {
            half[0].render_standalone()
        } else {
            render_batch(half)
        };
        Runner::write_package(&pkg, "bsfuzz", &src)?;
        let ck = runner.run_check(&pkg, &db, false, runner.config().timeout_sec + 20)?;
        if !ck.ok {
            for u in half {
                verify_singleton_case(runner, u, modes, out)?;
            }
            continue;
        }
        let mut runs = Vec::with_capacity(modes.len());
        for &mode in modes {
            runs.push(runner.run_mode(&pkg, &db, mode, half.len())?);
        }
        if half.len() > 1 && has_batch_wide_failure(&runs) {
            bisect_mode_failure(runner, half, modes, out)?;
        } else {
            tally_runtime_stats(&runs, half.len(), out);
            for (slot, unit) in half.iter().enumerate() {
                if analyze_slot(&runs, slot).is_some() {
                    verify_singleton_case(runner, unit, modes, out)?;
                }
            }
        }
    }
    Ok(())
}

fn verify_singleton_case(
    runner: &Runner,
    unit: &CaseUnit,
    modes: &[OracleMode],
    out: &mut BatchOutcome,
) -> Result<()> {
    let standalone = unit.render_standalone();
    let (ck, runs) = runner.evaluate_single(&standalone, modes)?;
    if !ck.ok {
        if ck.crashed {
            let diag = extract_first_diag(&ck.diagnostics);
            let mut outcomes = HashMap::new();
            outcomes.insert("check".into(), format!("crash({diag})"));
            out.findings.push(CandidateFinding {
                unit: unit.clone(),
                kind: FindingKind::CompilerCrash,
                sig: format!("check_crash:{diag}"),
                outcomes,
            });
        } else if ck.timed_out {
            let mut outcomes = HashMap::new();
            outcomes.insert("check".into(), "timeout".into());
            out.findings.push(CandidateFinding {
                unit: unit.clone(),
                kind: FindingKind::Timeout,
                sig: "check_timeout".to_string(),
                outcomes,
            });
        }
        return Ok(());
    }
    if let Some((kind, sig)) = analyze_slot(&runs, 0) {
        out.findings.push(CandidateFinding {
            unit: unit.clone(),
            kind,
            sig,
            outcomes: summarize_slot_outcomes(&runs, 0),
        });
    }
    Ok(())
}

fn tally_runtime_stats(runs: &[ModeRun], slot_count: usize, out: &mut BatchOutcome) {
    let Some(primary) = runs.iter().find(|r| !r.mode.is_ir_only()) else {
        return;
    };
    for slot in 0..slot_count {
        match primary.outcomes.get(slot) {
            Some(Outcome::Value { .. }) => out.values += 1,
            Some(
                Outcome::Trap { .. }
                | Outcome::SafetyViolation { .. }
                | Outcome::Failed { .. }
                | Outcome::Timeout
                | Outcome::Crash { .. },
            ) => out.traps += 1,
            _ => {}
        }
    }
}

// =========================================================================
// 2. Profiled EMI Hunting (`bloodsmith hunt-emi`)
// =========================================================================

#[allow(clippy::too_many_arguments)]
pub fn run_hunt_emi(
    runner_cfg: RunnerConfig,
    start_seed: u64,
    count: usize,
    variants: usize,
    workers: usize,
    modes: Vec<OracleMode>,
    out_dir: PathBuf,
    resume: bool,
    max_reduce_calls: usize,
    no_reduce: bool,
) -> Result<()> {
    if count == 0 {
        bail!("hunt-emi --count must be at least 1");
    }
    let compiler = runner_cfg.compiler.clone();
    let config_json = serde_json::json!({
        "mode": "hunt-emi",
        "start_seed": start_seed,
        "count": count,
        "variants": variants.max(1),
        "workers": workers.max(1),
        "modes": modes.iter().map(|m| m.name()).collect::<Vec<_>>(),
        "max_reduce_calls": max_reduce_calls,
        "no_reduce": no_reduce,
    });
    let mut store = RunStore::open(&out_dir, &compiler, start_seed, resume, config_json)?;
    let runner = Runner::new(runner_cfg);
    let mut global_cov = if runner.has_coverage() {
        Some(load_or_init_cov(&out_dir, resume)?)
    } else {
        None
    };

    let seed0 = store.state.next_seed;
    let metrics = run_emi_wave(
        &runner,
        &mut store,
        seed0,
        count,
        variants,
        workers,
        &modes,
        max_reduce_calls,
        no_reduce,
        global_cov.as_mut(),
    )?;

    if let Some(ref gcov) = global_cov {
        save_cov_files(&out_dir, gcov)?;
    }
    store.append_event(&serde_json::json!({
        "event": "finished",
        "campaign": "emi",
        "metrics": metrics,
    }))?;
    store.save_checkpoint(0)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&store.build_summary_json(&store.state))?
    );
    Ok(())
}

/// Execute one Profiled EMI hunting wave rotating across `Full`, `ProverHeavy`, `GenericsHeavy`,
/// and `OwnershipHeavy` synthesized programs.
#[allow(clippy::too_many_arguments)]
pub fn run_emi_wave(
    runner: &Runner,
    store: &mut RunStore,
    start_seed: u64,
    count: usize,
    variants: usize,
    workers: usize,
    modes: &[OracleMode],
    max_reduce_calls: usize,
    no_reduce: bool,
    mut global_cov: Option<&mut GlobalCoverage>,
) -> Result<WaveMetrics> {
    if count == 0 {
        return Ok(WaveMetrics::default());
    }
    let eff_variants = variants.max(1);
    let eff_workers = workers.max(1);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(eff_workers)
        .build()
        .context("build emi worker pool")?;

    let wave_start = Instant::now();
    let mut total = WaveMetrics::default();
    let seeds: Vec<u64> = (0..count).map(|i| start_seed + (i as u64)).collect();

    for chunk in seeds.chunks(eff_workers * 2) {
        let chunk_start = Instant::now();
        let results: Vec<EmiSeedResult> = pool.install(|| {
            chunk
                .par_iter()
                .map(|&seed| eval_emi_seed(runner, seed, eff_variants, modes))
                .collect::<Result<Vec<_>>>()
        })?;

        let mut chunk_next_seed = store.state.next_seed;
        for res in results {
            total.generated += res.generated;
            total.accepted += res.accepted;
            total.rejected += res.rejected;
            total.crashed += res.crashed;
            total.values += res.values;
            total.traps += res.traps;
            if let Some(ref mut gcov) = global_cov {
                let _ = observe_cov_snapshots(gcov, &res.cov_snapshots, &mut total);
            }

            store.state.total_generated += res.generated;
            store.state.total_accepted += res.accepted;
            store.state.total_rejected += res.rejected;
            store.state.total_crashed += res.crashed;
            store.state.total_values += res.values;
            store.state.total_traps += res.traps;
            if res.seed + 1 > chunk_next_seed {
                chunk_next_seed = res.seed + 1;
            }
            {
                let cs = store.state.per_campaign.entry("emi".into()).or_default();
                cs.generated += res.generated;
                cs.check_accepted += res.accepted;
                cs.check_rejected += res.rejected;
                cs.check_crashed += res.crashed;
                cs.runtime_values += res.values;
                cs.runtime_traps += res.traps;
            }

            for hit in res.hits {
                total.findings_total += 1;
                if let Some((bug_id, fp)) =
                    store.register_hit_fingerprint("emi", &hit.kind, &hit.sig, &hit.tags)
                {
                    total.findings_unique += 1;
                    let orig_src = hit.variant.render_standalone();
                    let orig_lines = orig_src.lines().count();

                    let (final_src, final_prog, base_src_opt, reduced_lines, reduce_meta) =
                        if !no_reduce && max_reduce_calls > 0 {
                            reduce_emi_hit(runner, &hit, modes, max_reduce_calls)?
                        } else {
                            (
                                orig_src.clone(),
                                Some(hit.variant.clone()),
                                Some(hit.orig.render_standalone()),
                                orig_lines,
                                None,
                            )
                        };

                    let entry = store.drop_blood_finding(
                        &bug_id,
                        &fp,
                        hit.seed,
                        "emi",
                        hit.kind.clone(),
                        &hit.sig,
                        &hit.tags,
                        &hit.outcomes,
                        &final_src,
                        base_src_opt,
                        final_prog,
                        orig_lines,
                        reduced_lines,
                        Some(serde_json::json!({
                            "profile": hit.profile_name,
                            "variant_seed": hit.variant_seed,
                            "is_value_flip": hit.is_emi_flip,
                            "reduce_stats": reduce_meta,
                        })),
                    )?;
                    eprintln!(
                        "[HIT-EMI] {} seed={} profile={} kind={:?} sig={} lines={}->{} -> {}",
                        entry.bug_id,
                        entry.seed,
                        hit.profile_name,
                        entry.kind,
                        entry.signature,
                        entry.original_lines,
                        entry.reduced_lines,
                        entry.primary_file
                    );
                }
            }
        }

        if chunk_next_seed > store.state.next_seed {
            store.state.next_seed = chunk_next_seed;
        }
        let chunk_ms = chunk_start.elapsed().as_millis();
        store.state.elapsed_ms_total += chunk_ms;
        store.append_event(&serde_json::json!({
            "event": "batch",
            "campaign": "emi",
            "next_seed": store.state.next_seed,
            "generated": store.state.total_generated,
            "unique_findings": store.state.findings_unique,
            "chunk_ms": chunk_ms,
        }))?;
        store.save_checkpoint(0)?;
    }

    total.elapsed_ms = wave_start.elapsed().as_millis();
    Ok(total)
}

struct EmiHit {
    seed: u64,
    profile_name: String,
    variant_seed: u64,
    is_emi_flip: bool,
    orig: Program,
    variant: Program,
    kind: FindingKind,
    sig: String,
    tags: Vec<String>,
    outcomes: HashMap<String, String>,
}

struct EmiSeedResult {
    seed: u64,
    generated: u64,
    accepted: u64,
    rejected: u64,
    crashed: u64,
    values: u64,
    traps: u64,
    hits: Vec<EmiHit>,
    cov_snapshots: Vec<CoverageSnapshot>,
}

fn eval_emi_seed(
    runner: &Runner,
    seed: u64,
    variants: usize,
    modes: &[OracleMode],
) -> Result<EmiSeedResult> {
    let profile = EMI_PROFILES[(seed as usize) % EMI_PROFILES.len()];
    let orig = synthesize_program(profile, seed);
    let mut res = EmiSeedResult {
        seed,
        generated: 1,
        accepted: 0,
        rejected: 0,
        crashed: 0,
        values: 0,
        traps: 0,
        hits: Vec::new(),
        cov_snapshots: Vec::new(),
    };

    let (orig_ck, orig_runs, orig_snaps) = evaluate_program_with_coverage(runner, &orig, modes)?;
    res.cov_snapshots.extend(orig_snaps);
    if !orig_ck.ok {
        if orig_ck.crashed {
            res.crashed += 1;
            let diag = extract_first_diag(&orig_ck.diagnostics);
            let mut outcomes = HashMap::new();
            outcomes.insert("orig:check".into(), format!("crash({diag})"));
            res.hits.push(EmiHit {
                seed,
                profile_name: profile.name().into(),
                variant_seed: 0,
                is_emi_flip: false,
                orig: orig.clone(),
                variant: orig,
                kind: FindingKind::CompilerCrash,
                sig: format!("emi:orig_check_crash:{diag}"),
                tags: vec!["emi".into(), profile.name().into(), "orig".into()],
                outcomes,
            });
        } else {
            res.rejected += 1;
        }
        return Ok(res);
    }
    res.accepted += 1;

    if let Some((kind, sig)) = analyze_slot(&orig_runs, 0) {
        res.hits.push(EmiHit {
            seed,
            profile_name: profile.name().into(),
            variant_seed: 0,
            is_emi_flip: false,
            orig: orig.clone(),
            variant: orig.clone(),
            kind,
            sig: format!("emi:orig:{sig}"),
            tags: vec!["emi".into(), profile.name().into(), "orig".into()],
            outcomes: summarize_slot_outcomes(&orig_runs, 0),
        });
    }

    // Obtain baseline VM outcome on `orig`.
    let orig_vm = match orig_runs.iter().find(|r| r.mode == OracleMode::Vm) {
        Some(r) => r.outcomes[0].clone(),
        None => {
            let (_, vm_runs) = runner.evaluate_program(&orig, &[OracleMode::Vm])?;
            vm_runs
                .first()
                .map(|r| r.outcomes[0].clone())
                .unwrap_or(Outcome::Missing)
        }
    };
    match orig_vm {
        Outcome::Value { .. } => res.values += 1,
        Outcome::Trap { .. } | Outcome::SafetyViolation { .. } | Outcome::Failed { .. } => {
            res.traps += 1;
        }
        _ => {}
    }

    let (probe, profiled_slots) = instrument_for_emi_probe(&orig);
    if profiled_slots == 0 {
        return Ok(res);
    }
    let Some(hits_mask) = runner.run_emi_probe(&probe)? else {
        return Ok(res);
    };

    for v in 0..variants {
        let variant_seed = seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add((v as u64) + 1);
        let (variant_prog, emi_stats) = mutate_emi_variant(&orig, hits_mask, variant_seed);
        if emi_stats.branches_pruned + emi_stats.branches_augmented + emi_stats.live_stmts_wrapped
            == 0
        {
            continue;
        }
        res.generated += 1;
        let (var_ck, var_runs, var_snaps) =
            evaluate_program_with_coverage(runner, &variant_prog, modes)?;
        res.cov_snapshots.extend(var_snaps);
        if !var_ck.ok {
            if var_ck.crashed {
                res.crashed += 1;
                let diag = extract_first_diag(&var_ck.diagnostics);
                let mut outcomes = HashMap::new();
                outcomes.insert("variant:check".into(), format!("crash({diag})"));
                res.hits.push(EmiHit {
                    seed,
                    profile_name: profile.name().into(),
                    variant_seed,
                    is_emi_flip: false,
                    orig: orig.clone(),
                    variant: variant_prog,
                    kind: FindingKind::CompilerCrash,
                    sig: format!("emi:var_check_crash:{diag}"),
                    tags: vec!["emi".into(), profile.name().into(), format!("v{v}")],
                    outcomes,
                });
            } else {
                res.rejected += 1;
                let diag = extract_first_diag(&var_ck.diagnostics);
                let mut outcomes = HashMap::new();
                outcomes.insert("orig:check".into(), "ok".into());
                outcomes.insert("variant:check".into(), format!("rejected({diag})"));
                res.hits.push(EmiHit {
                    seed,
                    profile_name: profile.name().into(),
                    variant_seed,
                    is_emi_flip: true,
                    orig: orig.clone(),
                    variant: variant_prog,
                    kind: FindingKind::MetamorphicCheckFlip,
                    sig: format!("emi:check_flip:{diag}"),
                    tags: vec!["emi".into(), profile.name().into(), format!("v{v}")],
                    outcomes,
                });
            }
            continue;
        }
        res.accepted += 1;

        if let Some((kind, sig)) = analyze_slot(&var_runs, 0) {
            res.hits.push(EmiHit {
                seed,
                profile_name: profile.name().into(),
                variant_seed,
                is_emi_flip: false,
                orig: orig.clone(),
                variant: variant_prog,
                kind,
                sig: format!("emi:{sig}"),
                tags: vec!["emi".into(), profile.name().into(), format!("v{v}")],
                outcomes: summarize_slot_outcomes(&var_runs, 0),
            });
            continue;
        }

        // Check `orig_vm != variant_vm` value/verdict flip!
        let var_vm = match var_runs.iter().find(|r| r.mode == OracleMode::Vm) {
            Some(r) => r.outcomes[0].clone(),
            None => {
                let (_, vm_runs) = runner.evaluate_program(&variant_prog, &[OracleMode::Vm])?;
                vm_runs
                    .first()
                    .map(|r| r.outcomes[0].clone())
                    .unwrap_or(Outcome::Missing)
            }
        };
        match var_vm {
            Outcome::Value { .. } => res.values += 1,
            Outcome::Trap { .. } | Outcome::SafetyViolation { .. } | Outcome::Failed { .. } => {
                res.traps += 1;
            }
            _ => {}
        }

        if orig_vm.is_verdict() && var_vm.is_verdict() && orig_vm != var_vm {
            let mut outcomes = summarize_slot_outcomes(&var_runs, 0);
            outcomes.insert("orig:vm".into(), orig_vm.summary());
            outcomes.insert("variant:vm".into(), var_vm.summary());
            res.hits.push(EmiHit {
                seed,
                profile_name: profile.name().into(),
                variant_seed,
                is_emi_flip: true,
                orig: orig.clone(),
                variant: variant_prog,
                kind: FindingKind::MetamorphicValueFlip,
                sig: format!("emi:value_flip:{}_vs_{}", orig_vm.tag(), var_vm.tag()),
                tags: vec!["emi".into(), profile.name().into(), format!("v{v}")],
                outcomes,
            });
        }
    }

    Ok(res)
}

#[allow(clippy::type_complexity)]
fn reduce_emi_hit(
    runner: &Runner,
    hit: &EmiHit,
    modes: &[OracleMode],
    max_reduce_calls: usize,
) -> Result<(
    String,
    Option<Program>,
    Option<String>,
    usize,
    Option<serde_json::Value>,
)> {
    if !hit.is_emi_flip {
        let target_kind = hit.kind.clone();
        let target_sig = hit
            .sig
            .strip_prefix("emi:orig:")
            .or_else(|| hit.sig.strip_prefix("emi:"))
            .unwrap_or(&hit.sig)
            .to_string();
        let red = reduce_program_with_oracle(&hit.variant, max_reduce_calls, |cand| {
            let (ck, runs) = runner.evaluate_program(cand, modes)?;
            if !ck.ok {
                return Ok(matches!(target_kind, FindingKind::CompilerCrash) && ck.crashed);
            }
            match analyze_slot(&runs, 0) {
                Some((k, s)) => Ok(k == target_kind && (target_sig.is_empty() || s == target_sig)),
                None => Ok(false),
            }
        })?;
        let stats_json = serde_json::to_value(&red.stats)?;
        return Ok((
            red.source,
            red.program,
            Some(hit.orig.render_standalone()),
            red.stats.reduced_lines,
            Some(stats_json),
        ));
    }

    // For EMI check/value flip: reduce `orig` via 9-pass `reduce_program_with_oracle` while
    // re-probing and re-mutating with `hit.variant_seed`!
    let target_kind = hit.kind.clone();
    let vseed = hit.variant_seed;
    let red = reduce_program_with_oracle(&hit.orig, max_reduce_calls, |cand| {
        let (orig_ck, orig_runs) = runner.evaluate_program(cand, &[OracleMode::Vm])?;
        if !orig_ck.ok {
            return Ok(false);
        }
        let (probe, slots) = instrument_for_emi_probe(cand);
        if slots == 0 {
            return Ok(false);
        }
        let Some(mask) = runner.run_emi_probe(&probe)? else {
            return Ok(false);
        };
        let (var_prog, _) = mutate_emi_variant(cand, mask, vseed);
        let (var_ck, var_runs) = runner.evaluate_program(&var_prog, &[OracleMode::Vm])?;
        match target_kind {
            FindingKind::MetamorphicCheckFlip => {
                Ok(!var_ck.ok && !var_ck.crashed && !var_ck.timed_out)
            }
            FindingKind::MetamorphicValueFlip => {
                if !var_ck.ok {
                    return Ok(false);
                }
                let o0 = orig_runs
                    .first()
                    .map(|r| &r.outcomes[0])
                    .unwrap_or(&Outcome::Missing);
                let v0 = var_runs
                    .first()
                    .map(|r| &r.outcomes[0])
                    .unwrap_or(&Outcome::Missing);
                Ok(o0.is_verdict() && v0.is_verdict() && o0 != v0)
            }
            _ => Ok(false),
        }
    })?;

    let reduced_orig = red.program.unwrap_or_else(|| hit.orig.clone());
    let (probe, _) = instrument_for_emi_probe(&reduced_orig);
    let final_variant = if let Ok(Some(mask)) = runner.run_emi_probe(&probe) {
        mutate_emi_variant(&reduced_orig, mask, vseed).0
    } else {
        hit.variant.clone()
    };
    let final_src = final_variant.render_standalone();
    let final_lines = final_src.lines().count();
    let stats_json = serde_json::to_value(&red.stats)?;
    Ok((
        final_src,
        Some(final_variant),
        Some(reduced_orig.render_standalone()),
        final_lines,
        Some(stats_json),
    ))
}

// =========================================================================
// 3. 4-File AST Incremental Warm-vs-Cold Hunting (`bloodsmith hunt-inc`)
// =========================================================================

#[allow(clippy::too_many_arguments)]
pub fn run_hunt_inc(
    runner_cfg: RunnerConfig,
    start_seed: u64,
    count: usize,
    edits: usize,
    workers: usize,
    modes: Vec<OracleMode>,
    check_dev_run: bool,
    out_dir: PathBuf,
    resume: bool,
    no_reduce: bool,
) -> Result<()> {
    if count == 0 {
        bail!("hunt-inc --count must be at least 1");
    }
    let compiler = runner_cfg.compiler.clone();
    let config_json = serde_json::json!({
        "mode": "hunt-inc",
        "start_seed": start_seed,
        "count": count,
        "edits": edits.max(1),
        "workers": workers.max(1),
        "modes": modes.iter().map(|m| m.name()).collect::<Vec<_>>(),
        "check_dev_run": check_dev_run,
        "no_reduce": no_reduce,
    });
    let mut store = RunStore::open(&out_dir, &compiler, start_seed, resume, config_json)?;
    let runner = Runner::new(runner_cfg);
    let mut global_cov = if runner.has_coverage() {
        Some(load_or_init_cov(&out_dir, resume)?)
    } else {
        None
    };

    let seed0 = store.state.next_seed;
    let metrics = run_inc_wave(
        &runner,
        &mut store,
        seed0,
        count,
        edits,
        workers,
        &modes,
        check_dev_run,
        no_reduce,
        global_cov.as_mut(),
    )?;

    if let Some(ref gcov) = global_cov {
        save_cov_files(&out_dir, gcov)?;
    }
    store.append_event(&serde_json::json!({
        "event": "finished",
        "campaign": "inc",
        "metrics": metrics,
    }))?;
    store.save_checkpoint(0)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&store.build_summary_json(&store.state))?
    );
    Ok(())
}

/// Execute one 4-file AST incremental warm-vs-cold hunting wave.
#[allow(clippy::too_many_arguments)]
pub fn run_inc_wave(
    runner: &Runner,
    store: &mut RunStore,
    start_seed: u64,
    count: usize,
    edits: usize,
    workers: usize,
    modes: &[OracleMode],
    check_dev_run: bool,
    no_reduce: bool,
    mut global_cov: Option<&mut GlobalCoverage>,
) -> Result<WaveMetrics> {
    if count == 0 {
        return Ok(WaveMetrics::default());
    }
    let eff_edits = edits.max(1);
    let eff_workers = workers.max(1);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(eff_workers)
        .build()
        .context("build inc worker pool")?;

    let wave_start = Instant::now();
    let mut total = WaveMetrics::default();
    let seeds: Vec<u64> = (0..count).map(|i| start_seed + (i as u64)).collect();

    for chunk in seeds.chunks(eff_workers * 2) {
        let chunk_start = Instant::now();
        let results: Vec<IncSeedResult> = pool.install(|| {
            chunk
                .par_iter()
                .map(|&seed| eval_inc_seed(runner, seed, eff_edits, modes, check_dev_run))
                .collect::<Result<Vec<_>>>()
        })?;

        let mut chunk_next_seed = store.state.next_seed;
        for res in results {
            total.generated += res.steps_total;
            total.accepted += res.steps_ok;
            total.values += res.values;
            total.traps += res.traps;
            if let Some(ref mut gcov) = global_cov {
                let _ = observe_cov_snapshots(gcov, &res.cov_snapshots, &mut total);
            }

            store.state.total_generated += res.steps_total;
            store.state.total_accepted += res.steps_ok;
            store.state.total_values += res.values;
            store.state.total_traps += res.traps;
            if res.seed + 1 > chunk_next_seed {
                chunk_next_seed = res.seed + 1;
            }
            {
                let cs = store.state.per_campaign.entry("inc".into()).or_default();
                cs.generated += res.steps_total;
                cs.check_accepted += res.steps_ok;
                cs.runtime_values += res.values;
                cs.runtime_traps += res.traps;
            }

            for hit in res.hits {
                total.findings_total += 1;
                let kind = if hit.warm.is_safety_violation() || hit.cold.is_safety_violation() {
                    FindingKind::SoundnessMemorySafety
                } else if matches!(hit.warm, Outcome::Crash { .. })
                    || matches!(hit.cold, Outcome::Crash { .. })
                {
                    FindingKind::CompilerCrash
                } else {
                    FindingKind::BackendMismatch
                };
                let sig = format!(
                    "inc:{}:{}:{}:{}_vs_{}",
                    hit.channel,
                    hit.mode.name(),
                    hit.step_label,
                    hit.warm.tag(),
                    hit.cold.tag()
                );
                let tags = vec![
                    "inc".into(),
                    hit.channel.to_string(),
                    hit.mode.name().into(),
                    hit.step_label.clone(),
                ];

                if let Some((bug_id, fp)) =
                    store.register_hit_fingerprint("inc", &kind, &sig, &tags)
                {
                    total.findings_unique += 1;
                    let min_scen = if !no_reduce {
                        reduce_inc_scenario(
                            runner,
                            &hit.scenario,
                            hit.step_idx,
                            hit.mode,
                            hit.channel == "dev-run",
                        )
                        .unwrap_or_else(|_| truncated_scenario(&hit.scenario, hit.step_idx))
                    } else {
                        truncated_scenario(&hit.scenario, hit.step_idx)
                    };

                    let entry = store.drop_inc_finding(
                        &bug_id,
                        &fp,
                        hit.seed,
                        hit.step_idx,
                        &hit.step_label,
                        hit.mode.name(),
                        hit.channel,
                        &hit.scenario,
                        &min_scen,
                        &hit.warm,
                        &hit.cold,
                        &hit.warm_detail,
                        &hit.cold_detail,
                    )?;
                    eprintln!(
                        "[HIT-INC] {} seed={} step={} ({}) mode={} channel={} steps={}->{} -> {}",
                        entry.bug_id,
                        entry.seed,
                        hit.step_idx,
                        hit.step_label,
                        hit.mode.name(),
                        hit.channel,
                        entry.original_lines,
                        entry.reduced_lines,
                        entry.primary_file
                    );
                }
            }
        }

        if chunk_next_seed > store.state.next_seed {
            store.state.next_seed = chunk_next_seed;
        }
        let chunk_ms = chunk_start.elapsed().as_millis();
        store.state.elapsed_ms_total += chunk_ms;
        store.append_event(&serde_json::json!({
            "event": "batch",
            "campaign": "inc",
            "next_seed": store.state.next_seed,
            "generated": store.state.total_generated,
            "unique_findings": store.state.findings_unique,
            "chunk_ms": chunk_ms,
        }))?;
        store.save_checkpoint(0)?;
    }

    total.elapsed_ms = wave_start.elapsed().as_millis();
    Ok(total)
}

struct IncHit {
    seed: u64,
    step_idx: usize,
    step_label: String,
    mode: OracleMode,
    channel: &'static str,
    scenario: MultiFileScenario,
    warm: Outcome,
    cold: Outcome,
    warm_detail: String,
    cold_detail: String,
}

struct IncSeedResult {
    seed: u64,
    steps_total: u64,
    steps_ok: u64,
    values: u64,
    traps: u64,
    hits: Vec<IncHit>,
    cov_snapshots: Vec<CoverageSnapshot>,
}

fn eval_inc_seed(
    runner: &Runner,
    seed: u64,
    edits: usize,
    modes: &[OracleMode],
    check_dev_run: bool,
) -> Result<IncSeedResult> {
    let scenario = generate_inc_ast_scenario(seed, edits);
    let mut res = IncSeedResult {
        seed,
        steps_total: scenario.steps.len() as u64,
        steps_ok: 0,
        values: 0,
        traps: 0,
        hits: Vec::new(),
        cov_snapshots: Vec::new(),
    };

    let tmp = runner.make_temp_dir()?;
    let warm_pkg = tmp.path().join("warm_pkg");
    let mut prev_files: BTreeSet<String> = BTreeSet::new();

    // Maintain one isolated warm DB per oracle mode so caches never cross-contaminate!
    let warm_dbs: Vec<(OracleMode, PathBuf)> = modes
        .iter()
        .map(|&m| (m, tmp.path().join(format!("warm_db_{}", m.name()))))
        .collect();
    let mut mode_broken: Vec<bool> = vec![false; modes.len()];

    let dev_channels: Vec<(OracleMode, bool, PathBuf)> = if check_dev_run {
        vec![
            (OracleMode::LlvmDev, false, tmp.path().join("warm_dev_llvm")),
            (OracleMode::X64, true, tmp.path().join("warm_dev_x64")),
        ]
    } else {
        Vec::new()
    };
    let mut dev_broken: Vec<bool> = vec![false; dev_channels.len()];

    for (step_idx, step) in scenario.steps.iter().enumerate() {
        let cur_files: BTreeSet<String> = step.files.iter().map(|(p, _)| p.clone()).collect();
        for old in prev_files.difference(&cur_files) {
            let p = warm_pkg.join(old);
            if p.is_file() {
                let _ = fs::remove_file(&p);
            }
        }
        Runner::write_multi_file_package(&warm_pkg, "inc_pkg", &step.files)?;
        prev_files = cur_files;

        // Cold workspace isolated for this step.
        let cold_tmp = runner.make_temp_dir()?;
        let cold_pkg = cold_tmp.path().join("pkg");
        Runner::write_multi_file_package(&cold_pkg, "inc_pkg", &step.files)?;

        let mut any_ok_this_step = false;

        for (mi, &(mode, ref warm_db)) in warm_dbs.iter().enumerate() {
            if mode_broken[mi] {
                continue;
            }
            let cold_db = cold_tmp.path().join(format!("cold_db_{}", mode.name()));
            let warm_run = runner.run_mode_opts(&warm_pkg, warm_db, mode, 1, false, false)?;
            let cold_run = if mi == 0 && runner.has_coverage() {
                let (run, snap) = runner.run_mode_with_coverage(&cold_pkg, &cold_db, mode, 1)?;
                if let Some(s) = snap {
                    res.cov_snapshots.push(s);
                }
                run
            } else {
                runner.run_mode_opts(&cold_pkg, &cold_db, mode, 1, true, true)?
            };
            let warm_out = warm_run
                .outcomes
                .first()
                .cloned()
                .unwrap_or(Outcome::Missing);
            let cold_out = cold_run
                .outcomes
                .first()
                .cloned()
                .unwrap_or(Outcome::Missing);
            let warm_detail = warm_run.raw_details.first().cloned().unwrap_or_default();
            let cold_detail = cold_run.raw_details.first().cloned().unwrap_or_default();

            match &cold_out {
                Outcome::Value { .. } => {
                    res.values += 1;
                    any_ok_this_step = true;
                }
                Outcome::Trap { .. } => {
                    res.traps += 1;
                    any_ok_this_step = true;
                }
                _ => {}
            }

            if is_inc_divergence(&warm_out, &cold_out) {
                mode_broken[mi] = true;
                res.hits.push(IncHit {
                    seed,
                    step_idx,
                    step_label: step.label.clone(),
                    mode,
                    channel: "test",
                    scenario: scenario.clone(),
                    warm: warm_out,
                    cold: cold_out,
                    warm_detail,
                    cold_detail,
                });
            }
        }

        for (di, &(mode, is_x64, ref warm_dev_db)) in dev_channels.iter().enumerate() {
            if dev_broken[di] {
                continue;
            }
            let cold_dev_db = cold_tmp.path().join(format!("cold_dev_{di}"));
            let warm_out =
                runner.run_dev_binary(&warm_pkg, warm_dev_db, "incws.main", is_x64, false)?;
            let cold_out =
                runner.run_dev_binary(&cold_pkg, &cold_dev_db, "incws.main", is_x64, true)?;
            if is_inc_divergence(&warm_out, &cold_out) {
                dev_broken[di] = true;
                let wd = warm_out.summary();
                let cd = cold_out.summary();
                res.hits.push(IncHit {
                    seed,
                    step_idx,
                    step_label: step.label.clone(),
                    mode,
                    channel: "dev-run",
                    scenario: scenario.clone(),
                    warm: warm_out,
                    cold: cold_out,
                    warm_detail: wd,
                    cold_detail: cd,
                });
            }
        }

        if any_ok_this_step {
            res.steps_ok += 1;
        }
    }

    Ok(res)
}

fn is_inc_divergence(warm: &Outcome, cold: &Outcome) -> bool {
    warm != cold
        || warm.is_safety_violation()
        || cold.is_safety_violation()
        || matches!(warm, Outcome::Crash { .. } | Outcome::InvalidIr { .. })
        || matches!(cold, Outcome::Crash { .. } | Outcome::InvalidIr { .. })
}

fn truncated_scenario(scen: &MultiFileScenario, step_idx: usize) -> MultiFileScenario {
    let end = (step_idx + 1).min(scen.steps.len());
    MultiFileScenario {
        seed: scen.seed,
        summary: scen.summary.clone(),
        steps: scen.steps[..end].to_vec(),
    }
}

// =========================================================================
// 4. Offline 9-Pass AST Reducer (`bloodsmith reduce`)
// =========================================================================

#[allow(clippy::too_many_arguments)]
pub fn run_offline_reduce(
    runner_cfg: RunnerConfig,
    input: PathBuf,
    modes_override: Option<String>,
    kind_override: Option<String>,
    sig_override: Option<String>,
    max_reduce_calls: usize,
    out_blood: Option<PathBuf>,
    out_json: Option<PathBuf>,
) -> Result<()> {
    let raw = fs::read_to_string(&input)
        .with_context(|| format!("read input JSON {}", input.display()))?;

    let (program, inferred_modes, inferred_kind, inferred_sig) = load_reducible_input(&raw)?;

    let modes = match modes_override {
        Some(spec) => parse_modes(&spec)?,
        None if !inferred_modes.is_empty() => inferred_modes,
        None => vec![
            OracleMode::Vm,
            OracleMode::LlvmDev,
            OracleMode::LlvmRel,
            OracleMode::X64,
            OracleMode::LlvmIrVerify,
        ],
    };

    let runner = Runner::new(runner_cfg);

    let (target_kind, target_sig) = match (kind_override, inferred_kind) {
        (Some(k), _) => (
            parse_finding_kind(&k)?,
            sig_override.or(inferred_sig).unwrap_or_default(),
        ),
        (None, Some(k)) => (k, sig_override.or(inferred_sig).unwrap_or_default()),
        (None, None) => {
            // Raw Program JSON with no explicit kind: auto-probe once to discover the finding!
            let (ck, runs) = runner.evaluate_program(&program, &modes)?;
            if !ck.ok {
                if ck.crashed {
                    (
                        FindingKind::CompilerCrash,
                        sig_override.unwrap_or_else(|| {
                            format!("check_crash:{}", extract_first_diag(&ck.diagnostics))
                        }),
                    )
                } else if ck.timed_out {
                    (
                        FindingKind::Timeout,
                        sig_override.unwrap_or_else(|| "check_timeout".to_string()),
                    )
                } else {
                    bail!(
                        "input program fails blood check without crashing: {}",
                        extract_first_diag(&ck.diagnostics)
                    );
                }
            } else if let Some((k, s)) = analyze_slot(&runs, 0) {
                (k, sig_override.unwrap_or(s))
            } else {
                bail!(
                    "no finding reproduced on input program across modes {:?}",
                    modes.iter().map(|m| m.name()).collect::<Vec<_>>()
                );
            }
        }
    };

    eprintln!(
        "[reduce] input={} kind={:?} sig={} modes={:?} budget={}",
        input.display(),
        target_kind,
        target_sig,
        modes.iter().map(|m| m.name()).collect::<Vec<_>>(),
        max_reduce_calls
    );

    let unit = CaseUnit::from_program(program);
    let reduced = reduce_case(
        &runner,
        &unit,
        &modes,
        &target_kind,
        &target_sig,
        max_reduce_calls,
    )?;

    if let Some(ref p) = out_blood {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(p, &reduced.source)
            .with_context(|| format!("write reduced blood file {}", p.display()))?;
    }
    if let Some(ref p) = out_json {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        if let Some(ref prog) = reduced.program {
            fs::write(p, serde_json::to_string_pretty(prog)?)
                .with_context(|| format!("write reduced program JSON {}", p.display()))?;
        }
    }

    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "input": input,
            "kind": target_kind,
            "signature": target_sig,
            "stats": reduced.stats,
            "out_blood": out_blood,
            "out_json": out_json,
        }))?
    );
    Ok(())
}

/// Load either a saved `BUG-*.json` (`FindingJsonArtifact`) OR a raw `bs_ast::Program` JSON.
#[allow(clippy::type_complexity)]
pub(crate) fn load_reducible_input(
    raw: &str,
) -> Result<(
    Program,
    Vec<OracleMode>,
    Option<FindingKind>,
    Option<String>,
)> {
    if let Ok(artifact) = serde_json::from_str::<FindingJsonArtifact>(raw) {
        let Some(prog) = artifact.program else {
            bail!(
                "FindingJsonArtifact '{}' does not contain a typed `program` AST for reduction",
                artifact.bug_id
            );
        };
        let mut keys: Vec<&String> = artifact.outcomes.keys().collect();
        keys.sort();
        let mut modes = Vec::new();
        for k in keys {
            if let Ok(m) = OracleMode::parse(k) {
                modes.push(m);
            }
        }
        return Ok((prog, modes, Some(artifact.kind), Some(artifact.signature)));
    }

    if let Ok(prog) = serde_json::from_str::<Program>(raw) {
        return Ok((prog, Vec::new(), None, None));
    }

    bail!("input JSON is neither a FindingJsonArtifact (`BUG-*.json`) nor a raw `bs_ast::Program`")
}

/// Extract a compact first diagnostic line suitable for finding signatures.
pub(crate) fn extract_first_diag(diags: &[String]) -> String {
    diags
        .first()
        .map(|d| d.trim().lines().next().unwrap_or("").trim())
        .filter(|s| !s.is_empty())
        .unwrap_or("unknown")
        .chars()
        .take(100)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use bs_exec::CheckResult;
    use bs_gen::synth::{synthesize_program, SynthProfile};

    #[test]
    fn load_reducible_input_accepts_both_raw_program_and_finding_artifact() {
        let prog = synthesize_program(SynthProfile::Full, 7);
        let raw_prog = serde_json::to_string(&prog).expect("serialize program");
        let (p1, modes1, kind1, sig1) = load_reducible_input(&raw_prog).expect("load raw program");
        assert_eq!(p1.seed, 7);
        assert!(modes1.is_empty());
        assert!(kind1.is_none());
        assert!(sig1.is_none());

        let mut outcomes = HashMap::new();
        outcomes.insert("vm".into(), "value(1)".into());
        outcomes.insert("x64".into(), "value(2)".into());
        let artifact = FindingJsonArtifact {
            bug_id: "BUG-0001".into(),
            seed: 7,
            campaign: "synth-full".into(),
            compiler: "blood".into(),
            compiler_version: "0.0.27".into(),
            kind: FindingKind::BackendMismatch,
            fingerprint: "deadbeefcafebabe".into(),
            signature: "vm_vs_x64:value_vs_value".into(),
            tags: vec!["synth".into()],
            outcomes,
            original_lines: 100,
            reduced_lines: 40,
            found_unix_sec: 1234,
            program: Some(prog),
            orig_source: None,
            inc_full: None,
            inc_minimized: None,
            extra: None,
        };
        let raw_art = serde_json::to_string(&artifact).expect("serialize artifact");
        let (p2, modes2, kind2, sig2) = load_reducible_input(&raw_art).expect("load artifact");
        assert_eq!(p2.seed, 7);
        assert_eq!(modes2, vec![OracleMode::Vm, OracleMode::X64]);
        assert_eq!(kind2, Some(FindingKind::BackendMismatch));
        assert_eq!(sig2.as_deref(), Some("vm_vs_x64:value_vs_value"));
    }

    #[test]
    fn check_result_smoke_helper_extracts_first_diag() {
        let ck = CheckResult {
            ok: false,
            crashed: true,
            timed_out: false,
            diagnostics: vec!["ICE: solver panic\nbacktrace line 2".into()],
            raw_stdout: String::new(),
            raw_stderr: String::new(),
            elapsed_ms: 10,
            peak_rss_bytes: 0,
        };
        assert_eq!(extract_first_diag(&ck.diagnostics), "ICE: solver panic");
        assert_eq!(extract_first_diag(&[]), "unknown");
    }

    #[test]
    fn observe_cov_snapshots_updates_wave_metrics_and_returns_merged_edges() {
        let mut gcov = GlobalCoverage::new();
        let mut metrics = WaveMetrics::default();

        let s1 = CoverageSnapshot::from_hit_edges(128, &[1, 5, 10]);
        let s2 = CoverageSnapshot::from_hit_edges(128, &[5, 20, 128]);
        let (new1, rare1, merged1) =
            observe_cov_snapshots(&mut gcov, &[s1.clone(), s2], &mut metrics);
        assert_eq!(new1, 5);
        assert_eq!(rare1, 6);
        assert_eq!(merged1, vec![1, 5, 10, 20, 128]);
        assert_eq!(metrics.new_edges, 5);
        assert_eq!(metrics.rare_edges, 6);
        assert_eq!(metrics.cov_execs, 2);

        // Re-observing already-covered snapshot reports 0 new edges and empty merged vector.
        let (new2, _rare2, merged2) = observe_cov_snapshots(&mut gcov, &[s1], &mut metrics);
        assert_eq!(new2, 0);
        assert!(merged2.is_empty());
        assert_eq!(metrics.cov_execs, 3);
    }
}
