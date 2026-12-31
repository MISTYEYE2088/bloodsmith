//! Coverage-guided evolutionary `tree-sitter-blood` AST corpus fuzzing engine
//! (`bloodsmith hunt-corpus` and marathon `corpus-ast` waves).
//!
//! Combines real Blood corpus files + synthesized `synth` seeds in a shared [`DonorPool`] and
//! AFLFast-scheduled [`CorpusQueue`], captures real compiler-side SanitizerCoverage (`blood-cov`)
//! edge bitsets on both `blood check` and backend/codegen modes, promotes edge-discovering
//! mutants back into the evolutionary queue, and shrinks unique findings via
//! [`bs_corpus::reduce_blood_cst`].

use crate::cli::{parse_modes, HuntCorpusArgs};
use crate::hunt_cmd::{extract_first_diag, WaveMetrics};
use crate::io::{atomic_write_json, RunStore};
use crate::toolchain_cmd::resolve_runner_config;
use anyhow::{bail, Context, Result};
use bs_corpus::{
    ensure_standalone_test_harness, load_corpus, mutate_blood_ast, reduce_blood_cst, DonorPool,
    ParsedBlood,
};
use bs_cov::{CorpusQueue, CoverageDelta, CoverageSnapshot, GlobalCoverage, DEFAULT_MAX_ENTRIES};
use bs_exec::{summarize_slot_outcomes, FindingKind, ModeRun, OracleMode, Outcome, Runner};
use bs_gen::synth::{synthesize_program, SynthProfile};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

const DEFAULT_CORPUS_DURATION_SEC: u64 = 300;
const DEFAULT_WARMUP_LIMIT: usize = 32;
const MAX_BATCH_MUTANTS: usize = 16;
const SYNTH_SEED_PROFILES: &[SynthProfile] = &[
    SynthProfile::Full,
    SynthProfile::ProverHeavy,
    SynthProfile::GenericsHeavy,
    SynthProfile::OwnershipHeavy,
];

/// Configuration for a single evolutionary CST-corpus fuzzing wave.
#[derive(Debug, Clone)]
pub struct CorpusWaveConfig {
    /// Starting PRNG and mutant seed for this wave.
    pub seed: u64,
    /// Optional hard cap on mutated programs evaluated during this wave.
    pub budget: Option<usize>,
    /// Optional wall-clock time limit in seconds for this wave.
    pub duration_sec: Option<u64>,
    /// Parallel `rayon` worker threads for batch evaluation.
    pub workers: usize,
    /// CST havoc mutation steps per mutant (`0` = random 2..=5).
    pub havoc_steps: usize,
    /// Oracle modes executed on check-accepted mutants.
    pub modes: Vec<OracleMode>,
    /// Flag compiler memory blowups above this peak RSS (in MiB; `0` disables).
    pub rss_limit_mb: u64,
    /// Maximum oracle calls during automatic `reduce_blood_cst` minimization.
    pub max_reduce_calls: usize,
    /// Disable automatic CST reduction on findings.
    pub no_reduce: bool,
    /// Output directory where coverage & corpus checkpoints are persisted atomically.
    pub out_dir: PathBuf,
    /// Maximum number of unseeded initial candidates evaluated during bounded warm-up.
    pub warmup_limit: usize,
}

/// Telemetry returned by [`run_corpus_wave`] (consumed by both `hunt-corpus` and `marathon`).
#[derive(Debug, Clone, Default, Serialize)]
pub struct CorpusWaveResult {
    pub metrics: WaveMetrics,
    pub mutants_evaluated: u64,
    pub valid_cst_mutants: u64,
    pub promoted_seeds: u64,
    pub queue_len: usize,
    pub total_edges: u32,
    pub covered_edges: u32,
    pub coverage_pct: f64,
    pub next_rng_seed: u64,
}

/// A single CST-mutated Blood candidate produced by [`generate_mutant_batch`].
#[derive(Debug, Clone)]
pub struct GeneratedMutant {
    pub seed: u64,
    pub source: String,
    pub ops: Vec<String>,
    pub valid_cst: bool,
}

/// Standalone CLI entrypoint for `bloodsmith hunt-corpus`.
pub fn run_hunt_corpus(args: HuntCorpusArgs) -> Result<()> {
    let runner_cfg = resolve_runner_config(&args.tc, args.timeout, args.jobs)?;
    let modes = parse_modes(&args.modes)?;
    let corpus_dirs: Vec<PathBuf> = args
        .corpus_dir
        .into_iter()
        .filter(|p| !p.as_os_str().is_empty())
        .collect();

    let duration_sec = match (args.duration, args.count) {
        (Some(d), _) => Some(d),
        (None, Some(_)) => None,
        (None, None) => Some(DEFAULT_CORPUS_DURATION_SEC),
    };

    let compiler = runner_cfg.compiler.clone();
    let config_json = serde_json::json!({
        "mode": "hunt-corpus",
        "corpus_dirs": corpus_dirs,
        "seed_from_synth": args.seed_from_synth,
        "max_corpus_files": args.max_corpus_files,
        "max_file_bytes": args.max_file_bytes,
        "seed": args.seed,
        "count": args.count,
        "duration_sec": duration_sec,
        "workers": args.workers.max(1),
        "havoc_steps": args.havoc_steps,
        "modes": modes.iter().map(|m| m.name()).collect::<Vec<_>>(),
        "rss_limit_mb": args.rss_limit_mb,
        "max_reduce_calls": args.max_reduce_calls,
        "no_reduce": args.no_reduce,
        "has_coverage": runner_cfg.cov_compiler.is_some(),
        "cov_compiler": runner_cfg.cov_compiler,
    });
    let mut store = RunStore::open(&args.out, &compiler, args.seed, args.resume, config_json)?;
    let runner = Runner::new(runner_cfg);

    let cov_state_path = args.out.join("coverage_state.bin");
    let queue_path = args.out.join("corpus_queue.json");

    let mut global_cov = if args.resume && cov_state_path.is_file() {
        GlobalCoverage::load_binary(&cov_state_path).with_context(|| {
            format!(
                "failed to resume coverage state {} (refusing to overwrite corrupt file)",
                cov_state_path.display()
            )
        })?
    } else {
        GlobalCoverage::new()
    };

    let mut queue = if args.resume && queue_path.is_file() {
        CorpusQueue::load_json(&queue_path).with_context(|| {
            format!(
                "failed to resume corpus queue {} (refusing to overwrite corrupt file)",
                queue_path.display()
            )
        })?
    } else {
        CorpusQueue::new(DEFAULT_MAX_ENTRIES)
    };

    let mut donors = DonorPool::new();
    if !queue.is_empty() {
        ingest_queue_into_donors(&queue, &mut donors, 256);
    }

    let initial_seeds = collect_initial_seeds(
        &corpus_dirs,
        args.max_corpus_files,
        args.max_file_bytes,
        args.seed_from_synth,
        args.seed,
        &mut donors,
    )?;

    if queue.is_empty() && initial_seeds.is_empty() {
        bail!("corpus queue is empty; supply --corpus-dir <DIR> and/or --seed-from-synth <N> > 0");
    }

    let wave_cfg = CorpusWaveConfig {
        seed: store.state.next_seed.max(args.seed),
        budget: args.count,
        duration_sec,
        workers: args.workers.max(1),
        havoc_steps: args.havoc_steps,
        modes,
        rss_limit_mb: args.rss_limit_mb,
        max_reduce_calls: args.max_reduce_calls,
        no_reduce: args.no_reduce,
        out_dir: args.out.clone(),
        warmup_limit: DEFAULT_WARMUP_LIMIT,
    };

    let result = run_corpus_wave(
        &runner,
        &mut store,
        &mut global_cov,
        &mut queue,
        &mut donors,
        &initial_seeds,
        &wave_cfg,
    )?;

    store.append_event(&serde_json::json!({
        "event": "finished",
        "campaign": "corpus-ast",
        "result": result,
    }))?;
    save_corpus_checkpoints(&args.out, &global_cov, &queue)?;
    store.save_checkpoint(0)?;

    let mut summary = store.build_summary_json(&store.state);
    if let Some(obj) = summary.as_object_mut() {
        obj.insert(
            "coverage".into(),
            serde_json::to_value(global_cov.summary())?,
        );
        obj.insert("corpus_queue_len".into(), serde_json::json!(queue.len()));
        obj.insert(
            "donor_snippets".into(),
            serde_json::json!(donors.total_snippets()),
        );
    }
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

/// Collect initial `(source, origin)` corpus seeds from real `.blood` directories and/or
/// deterministic `synth` programs while populating `donors` with valid `tree-sitter-blood` subtrees.
pub fn collect_initial_seeds(
    corpus_dirs: &[PathBuf],
    max_corpus_files: usize,
    max_file_bytes: usize,
    seed_from_synth: usize,
    base_seed: u64,
    donors: &mut DonorPool,
) -> Result<Vec<(String, String)>> {
    let mut collected = Vec::new();
    let existing_donors_empty = donors.is_empty();

    if !corpus_dirs.is_empty() && max_corpus_files > 0 {
        let valid_dirs: Vec<PathBuf> = corpus_dirs.iter().filter(|d| d.exists()).cloned().collect();
        if !valid_dirs.is_empty() {
            let (seeds, loaded_donors) =
                load_corpus(&valid_dirs, max_corpus_files, max_file_bytes)?;
            if existing_donors_empty {
                *donors = loaded_donors;
            } else {
                for seed in &seeds {
                    ingest_source_into_donors(&seed.source, donors);
                }
            }
            for seed in seeds {
                collected.push((seed.source, format!("corpus:{}", seed.name)));
            }
        }
    }

    for i in 0..seed_from_synth {
        let s = base_seed.wrapping_add(i as u64);
        let profile = SYNTH_SEED_PROFILES[i % SYNTH_SEED_PROFILES.len()];
        let prog = synthesize_program(profile, s);
        let src = prog.render_standalone();
        ingest_source_into_donors(&src, donors);
        collected.push((src, format!("synth:{}:{s}", profile.name())));
    }

    Ok(collected)
}

/// Insert pre-collected `(source, origin)` seeds into `queue` with default neutral cost metadata
/// (used when coverage warm-up is skipped or for the tail beyond `warmup_limit`).
pub fn insert_initial_seeds(seeds: &[(String, String)], queue: &mut CorpusQueue) -> usize {
    let mut inserted = 0usize;
    for (src, origin) in seeds {
        if queue
            .add_seed(src.clone(), origin.clone(), None, Vec::new(), 1_000)
            .is_some()
        {
            inserted += 1;
        }
    }
    inserted
}

/// Parse `source` with `tree-sitter-blood` and ingest clean CST subtrees into `donors`.
pub fn ingest_source_into_donors(source: &str, donors: &mut DonorPool) -> bool {
    match ParsedBlood::parse(source) {
        Ok(parsed) if !parsed.has_error() => {
            donors.ingest_parsed(&parsed);
            true
        }
        _ => false,
    }
}

/// Re-populate `donors` from up to `limit` existing [`CorpusQueue`] entries (e.g. after `--resume`).
pub fn ingest_queue_into_donors(queue: &CorpusQueue, donors: &mut DonorPool, limit: usize) {
    for entry in queue.entries().iter().take(limit) {
        let _ = ingest_source_into_donors(&entry.source, donors);
    }
}

/// Generate a deduplicated batch of up to `batch_size` CST-valid Blood mutants from `parent_source`.
pub fn generate_mutant_batch(
    parent_source: &str,
    donors: &DonorPool,
    base_seed: u64,
    batch_size: usize,
    havoc_steps: usize,
) -> Vec<GeneratedMutant> {
    let mut batch = Vec::with_capacity(batch_size);
    let mut seen_sources = HashSet::with_capacity(batch_size + 1);
    seen_sources.insert(parent_source.to_string());

    for i in 0..batch_size {
        let mut_seed = base_seed.wrapping_add(i as u64);
        let candidate = match mutate_blood_ast(parent_source, donors, mut_seed, havoc_steps) {
            Ok(out) if out.valid_cst && !seen_sources.contains(&out.source) => Some(out),
            _ => {
                // Retry once with an alternative mixed seed and dynamic 2..=5 havoc steps.
                let retry_seed = mut_seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A;
                mutate_blood_ast(parent_source, donors, retry_seed, 0)
                    .ok()
                    .filter(|out| out.valid_cst && !seen_sources.contains(&out.source))
            }
        };

        if let Some(out) = candidate {
            seen_sources.insert(out.source.clone());
            batch.push(GeneratedMutant {
                seed: mut_seed,
                source: out.source,
                ops: out.ops,
                valid_cst: out.valid_cst,
            });
        }
    }

    batch
}

/// Reusable evolutionary `tree-sitter-blood` CST fuzzing wave invoked by both
/// `bloodsmith hunt-corpus` and `bloodsmith marathon` (`corpus-ast` wave).
pub fn run_corpus_wave(
    runner: &Runner,
    store: &mut RunStore,
    global_cov: &mut GlobalCoverage,
    queue: &mut CorpusQueue,
    donors: &mut DonorPool,
    initial_seeds: &[(String, String)],
    cfg: &CorpusWaveConfig,
) -> Result<CorpusWaveResult> {
    let wave_start = Instant::now();
    let eff_workers = cfg.workers.max(1);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(eff_workers)
        .build()
        .context("build corpus worker pool")?;

    let mut result = CorpusWaveResult {
        next_rng_seed: cfg.seed,
        ..Default::default()
    };

    // 1. Bounded warm-up for any newly supplied initial seeds not yet in `queue`.
    if !initial_seeds.is_empty() {
        warm_up_initial_seeds(
            runner,
            &pool,
            store,
            global_cov,
            queue,
            donors,
            initial_seeds,
            cfg,
            &mut result,
        )?;
    }

    if queue.is_empty() {
        let sum = global_cov.summary();
        result.total_edges = sum.total_edges;
        result.covered_edges = sum.covered_edges;
        result.coverage_pct = sum.coverage_pct;
        result.metrics.elapsed_ms = wave_start.elapsed().as_millis();
        return Ok(result);
    }

    if donors.is_empty() {
        ingest_queue_into_donors(queue, donors, 128);
    }

    let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed ^ 0x517C_C1B7_2722_0A95);
    let mut next_mut_seed = cfg.seed;
    let mut consecutive_empty = 0usize;
    let mut batches_run = 0usize;

    let remaining_budget = |evaluated: u64| -> usize {
        match cfg.budget {
            Some(cap) => cap.saturating_sub(evaluated as usize),
            None => usize::MAX,
        }
    };
    let time_active = || -> bool {
        cfg.duration_sec
            .is_none_or(|limit| wave_start.elapsed().as_secs() < limit)
    };

    while time_active() && remaining_budget(result.mutants_evaluated) > 0 {
        let Some((parent, energy)) = queue.select_next(global_cov, &mut rng) else {
            break;
        };

        let batch_cap = energy
            .clamp(1, MAX_BATCH_MUTANTS)
            .min(remaining_budget(result.mutants_evaluated));
        if batch_cap == 0 {
            break;
        }

        let batch = generate_mutant_batch(
            &parent.source,
            donors,
            next_mut_seed,
            batch_cap,
            cfg.havoc_steps,
        );
        next_mut_seed = next_mut_seed.wrapping_add(batch_cap as u64);

        if batch.is_empty() {
            consecutive_empty += 1;
            if consecutive_empty >= 32 {
                break;
            }
            continue;
        }
        consecutive_empty = 0;

        let batch_start = Instant::now();
        let evals: Vec<MutantEvalResult> = pool.install(|| {
            batch
                .par_iter()
                .map(|m| eval_corpus_mutant(runner, m, &cfg.modes, cfg.rss_limit_mb))
                .collect::<Result<Vec<_>>>()
        })?;

        let mut batch_new_edges = 0u32;
        let mut batch_next_seed = store.state.next_seed;

        for ev in evals {
            result.mutants_evaluated += 1;
            if ev.mutant.valid_cst {
                result.valid_cst_mutants += 1;
            }

            result.metrics.generated += 1;
            store.state.total_generated += 1;
            if ev.mutant.seed + 1 > batch_next_seed {
                batch_next_seed = ev.mutant.seed + 1;
            }

            if ev.check_crashed || ev.check_timed_out {
                result.metrics.crashed += 1;
                store.state.total_crashed += 1;
            } else if ev.check_ok {
                result.metrics.accepted += 1;
                store.state.total_accepted += 1;
            } else {
                result.metrics.rejected += 1;
                store.state.total_rejected += 1;
            }

            result.metrics.values += ev.values;
            result.metrics.traps += ev.traps;
            store.state.total_values += ev.values;
            store.state.total_traps += ev.traps;

            {
                let cs = store
                    .state
                    .per_campaign
                    .entry("corpus-ast".into())
                    .or_default();
                cs.generated += 1;
                if ev.check_crashed || ev.check_timed_out {
                    cs.check_crashed += 1;
                } else if ev.check_ok {
                    cs.check_accepted += 1;
                } else {
                    cs.check_rejected += 1;
                }
                cs.runtime_values += ev.values;
                cs.runtime_traps += ev.traps;
            }

            // Feed every coverage snapshot into `GlobalCoverage` and promote edge-discovering mutants!
            let mut combined_delta = CoverageDelta::default();
            let mut any_snap = false;
            for snap in &ev.cov_snapshots {
                let d = global_cov.observe(snap);
                any_snap = true;
                combined_delta.total_edges = d.total_edges;
                combined_delta.exec_hit_edges = combined_delta
                    .exec_hit_edges
                    .saturating_add(d.exec_hit_edges);
                combined_delta.new_edges = combined_delta.new_edges.saturating_add(d.new_edges);
                combined_delta.rare_edges = combined_delta.rare_edges.saturating_add(d.rare_edges);
                combined_delta.rarity_score += d.rarity_score;
                combined_delta.global_covered = d.global_covered;

                result.metrics.new_edges = result.metrics.new_edges.saturating_add(d.new_edges);
                result.metrics.rare_edges = result.metrics.rare_edges.saturating_add(d.rare_edges);
                result.metrics.cov_execs = result.metrics.cov_execs.saturating_add(1);
            }
            batch_new_edges = batch_new_edges.saturating_add(combined_delta.new_edges);

            if any_snap && combined_delta.is_interesting() {
                let merged_edges = merge_snapshot_edges(&ev.cov_snapshots);
                let op_label = if ev.mutant.ops.is_empty() {
                    "mut".to_string()
                } else {
                    ev.mutant.ops.join("+")
                };
                let origin = format!("mut:p{}:{op_label}", parent.id);
                if queue
                    .add_seed(
                        ev.mutant.source.clone(),
                        origin,
                        Some(&combined_delta),
                        merged_edges,
                        ev.exec_us,
                    )
                    .is_some()
                {
                    result.promoted_seeds += 1;
                    let _ = ingest_source_into_donors(&ev.mutant.source, donors);
                }
            }

            // Record any discovered bug, shrink with `reduce_blood_cst`, and drop atomically!
            if let Some(hit) = ev.finding {
                result.metrics.findings_total += 1;
                let mut tags = vec!["corpus-ast".into(), format!("parent_{}", parent.id)];
                tags.extend(ev.mutant.ops.iter().take(4).cloned());

                if let Some((bug_id, fp)) =
                    store.register_hit_fingerprint("corpus-ast", &hit.kind, &hit.sig, &tags)
                {
                    result.metrics.findings_unique += 1;
                    queue.record_finding_for(parent.id);

                    let orig_src = ensure_standalone_test_harness(&ev.mutant.source);
                    let orig_lines = orig_src.lines().count();

                    let (final_src, reduced_lines, reduce_meta) =
                        if !cfg.no_reduce && cfg.max_reduce_calls > 0 {
                            let target_kind = hit.kind.clone();
                            let target_sig = hit.sig.clone();
                            let modes_ref = &cfg.modes;
                            let rss_limit_mb = cfg.rss_limit_mb;
                            match reduce_blood_cst(&orig_src, cfg.max_reduce_calls, |cand| {
                                verify_corpus_repro(
                                    runner,
                                    cand,
                                    modes_ref,
                                    rss_limit_mb,
                                    &target_kind,
                                    &target_sig,
                                )
                            }) {
                                Ok((red_src, stats)) => (
                                    red_src,
                                    stats.reduced_lines,
                                    Some(serde_json::to_value(&stats)?),
                                ),
                                Err(err) => {
                                    eprintln!("[corpus-ast] reducer error on {bug_id}: {err}");
                                    (orig_src.clone(), orig_lines, None)
                                }
                            }
                        } else {
                            (orig_src.clone(), orig_lines, None)
                        };

                    let entry = store.drop_blood_finding(
                        &bug_id,
                        &fp,
                        ev.mutant.seed,
                        "corpus-ast",
                        hit.kind.clone(),
                        &hit.sig,
                        &tags,
                        &hit.outcomes,
                        &final_src,
                        Some(orig_src),
                        None,
                        orig_lines,
                        reduced_lines,
                        Some(serde_json::json!({
                            "parent_id": parent.id,
                            "parent_origin": parent.origin,
                            "ops": ev.mutant.ops,
                            "peak_rss_bytes": ev.peak_rss_bytes,
                            "reduce_stats": reduce_meta,
                        })),
                    )?;
                    eprintln!(
                        "[HIT-CORPUS] {} seed={} parent={} kind={:?} sig={} lines={}->{} -> {}",
                        entry.bug_id,
                        entry.seed,
                        parent.id,
                        entry.kind,
                        entry.signature,
                        entry.original_lines,
                        entry.reduced_lines,
                        entry.primary_file
                    );
                }
            }
        }

        // Advance `next_seed` watermark only after all findings in this batch have been dropped.
        if batch_next_seed > store.state.next_seed {
            store.state.next_seed = batch_next_seed;
        }
        batches_run += 1;
        let batch_ms = batch_start.elapsed().as_millis();
        store.state.elapsed_ms_total += batch_ms;
        let cov_sum = global_cov.summary();
        eprintln!(
            "[corpus-ast] eval={} acc={} rej={} crash={} hits={} | edges={}/{} ({:.2}%) +{} queue={} ({}ms)",
            result.mutants_evaluated,
            result.metrics.accepted,
            result.metrics.rejected,
            result.metrics.crashed,
            result.metrics.findings_unique,
            cov_sum.covered_edges,
            cov_sum.total_edges,
            cov_sum.coverage_pct,
            batch_new_edges,
            queue.len(),
            batch_ms,
        );

        if batches_run.is_multiple_of(2) || batch_new_edges > 0 {
            store.append_event(&serde_json::json!({
                "event": "corpus_batch",
                "evaluated": result.mutants_evaluated,
                "promoted": result.promoted_seeds,
                "queue_len": queue.len(),
                "batch_new_edges": batch_new_edges,
                "coverage": cov_sum,
                "batch_ms": batch_ms,
            }))?;
            save_corpus_checkpoints(&cfg.out_dir, global_cov, queue)?;
            store.save_checkpoint(0)?;
        }
    }

    let final_sum = global_cov.summary();
    result.queue_len = queue.len();
    result.total_edges = final_sum.total_edges;
    result.covered_edges = final_sum.covered_edges;
    result.coverage_pct = final_sum.coverage_pct;
    result.next_rng_seed = next_mut_seed;
    result.metrics.elapsed_ms = wave_start.elapsed().as_millis();

    save_corpus_checkpoints(&cfg.out_dir, global_cov, queue)?;
    store.save_checkpoint(0)?;
    Ok(result)
}

#[allow(clippy::too_many_arguments)]
fn warm_up_initial_seeds(
    runner: &Runner,
    pool: &rayon::ThreadPool,
    store: &mut RunStore,
    global_cov: &mut GlobalCoverage,
    queue: &mut CorpusQueue,
    donors: &mut DonorPool,
    initial_seeds: &[(String, String)],
    cfg: &CorpusWaveConfig,
    result: &mut CorpusWaveResult,
) -> Result<()> {
    // Filter out seeds already present in `queue` (important on `--resume` or later marathon waves).
    let existing_sources: HashSet<&str> =
        queue.entries().iter().map(|e| e.source.as_str()).collect();
    let fresh: Vec<&(String, String)> = initial_seeds
        .iter()
        .filter(|(src, _)| !existing_sources.contains(src.as_str()))
        .collect();
    if fresh.is_empty() {
        return Ok(());
    }

    if !runner.has_coverage() || cfg.warmup_limit == 0 {
        let owned: Vec<(String, String)> = fresh.into_iter().cloned().collect();
        let _ = insert_initial_seeds(&owned, queue);
        return Ok(());
    }

    let warmup_n = fresh.len().min(cfg.warmup_limit);
    let warmup_indices = select_stratified_indices(fresh.len(), warmup_n);
    let warmup_set: HashSet<usize> = warmup_indices.iter().copied().collect();

    let warmup_items: Vec<(usize, &(String, String))> = warmup_indices
        .iter()
        .map(|&idx| (idx, fresh[idx]))
        .collect();

    let warmup_start = Instant::now();
    let evals: Vec<(&str, &str, WarmupEval)> = pool.install(|| {
        warmup_items
            .par_iter()
            .map(|&(_, (src, origin))| {
                let ev = eval_warmup_seed(runner, src, &cfg.modes, cfg.rss_limit_mb)?;
                Ok((src.as_str(), origin.as_str(), ev))
            })
            .collect::<Result<Vec<_>>>()
    })?;

    let mut warmup_new_edges = 0u32;
    for (src, origin, ev) in evals {
        let mut combined_delta = CoverageDelta::default();
        let mut any_snap = false;
        for snap in &ev.cov_snapshots {
            let d = global_cov.observe(snap);
            any_snap = true;
            combined_delta.total_edges = d.total_edges;
            combined_delta.exec_hit_edges = combined_delta
                .exec_hit_edges
                .saturating_add(d.exec_hit_edges);
            combined_delta.new_edges = combined_delta.new_edges.saturating_add(d.new_edges);
            combined_delta.rare_edges = combined_delta.rare_edges.saturating_add(d.rare_edges);
            combined_delta.rarity_score += d.rarity_score;
            combined_delta.global_covered = d.global_covered;

            result.metrics.new_edges = result.metrics.new_edges.saturating_add(d.new_edges);
            result.metrics.rare_edges = result.metrics.rare_edges.saturating_add(d.rare_edges);
            result.metrics.cov_execs = result.metrics.cov_execs.saturating_add(1);
        }
        warmup_new_edges = warmup_new_edges.saturating_add(combined_delta.new_edges);

        let hit_edges = if any_snap {
            merge_snapshot_edges(&ev.cov_snapshots)
        } else {
            Vec::new()
        };
        let _ = queue.add_seed(
            src.to_string(),
            origin.to_string(),
            any_snap.then_some(&combined_delta),
            hit_edges,
            ev.exec_us,
        );
        let _ = ingest_source_into_donors(src, donors);

        if let Some(hit) = ev.finding {
            result.metrics.findings_total += 1;
            let tags = vec!["corpus-ast".into(), "warmup".into(), origin.to_string()];
            if let Some((bug_id, fp)) =
                store.register_hit_fingerprint("corpus-ast", &hit.kind, &hit.sig, &tags)
            {
                result.metrics.findings_unique += 1;
                let harnessed = ensure_standalone_test_harness(src);
                let lines = harnessed.lines().count();
                let _ = store.drop_blood_finding(
                    &bug_id,
                    &fp,
                    0,
                    "corpus-ast",
                    hit.kind,
                    &hit.sig,
                    &tags,
                    &hit.outcomes,
                    &harnessed,
                    Some(src.to_string()),
                    None,
                    lines,
                    lines,
                    Some(serde_json::json!({ "origin": origin, "warmup": true })),
                )?;
            }
        }
    }

    // Add remaining non-warmed initial seeds so they remain available for selection & splicing.
    for (idx, (src, origin)) in fresh.iter().enumerate() {
        if !warmup_set.contains(&idx) {
            let _ = queue.add_seed(src.clone(), origin.clone(), None, Vec::new(), 1_000);
        }
    }

    let cov_sum = global_cov.summary();
    eprintln!(
        "[corpus-ast] warmup={} seeds | edges={}/{} ({:.2}%) +{} queue={} donors={} ({}ms)",
        warmup_n,
        cov_sum.covered_edges,
        cov_sum.total_edges,
        cov_sum.coverage_pct,
        warmup_new_edges,
        queue.len(),
        donors.total_snippets(),
        warmup_start.elapsed().as_millis(),
    );
    Ok(())
}

/// Choose `limit` evenly spaced indices across `0..len` so warm-up samples both real corpus files
/// and synthesized seeds.
fn select_stratified_indices(len: usize, limit: usize) -> Vec<usize> {
    if limit == 0 || len == 0 {
        return Vec::new();
    }
    if limit >= len {
        return (0..len).collect();
    }
    let mut out = Vec::with_capacity(limit);
    let mut seen = HashSet::with_capacity(limit);
    for i in 0..limit {
        let idx = (i * len) / limit;
        if seen.insert(idx) {
            out.push(idx);
        }
    }
    out
}

struct CorpusFinding {
    kind: FindingKind,
    sig: String,
    outcomes: HashMap<String, String>,
}

struct WarmupEval {
    exec_us: u64,
    cov_snapshots: Vec<CoverageSnapshot>,
    finding: Option<CorpusFinding>,
}

struct MutantEvalResult {
    mutant: GeneratedMutant,
    check_ok: bool,
    check_crashed: bool,
    check_timed_out: bool,
    peak_rss_bytes: u64,
    values: u64,
    traps: u64,
    exec_us: u64,
    cov_snapshots: Vec<CoverageSnapshot>,
    finding: Option<CorpusFinding>,
}

fn eval_warmup_seed(
    runner: &Runner,
    source: &str,
    modes: &[OracleMode],
    rss_limit_mb: u64,
) -> Result<WarmupEval> {
    let start = Instant::now();
    let harnessed = ensure_standalone_test_harness(source);
    let tmp = runner.make_temp_dir()?;
    let pkg = tmp.path().join("pkg");
    let db = tmp.path().join("db");
    Runner::write_package(&pkg, "bsfuzz", &harnessed)?;

    let mut snaps = Vec::new();
    let check_wall = runner.config().timeout_sec + 15;
    let (check, check_snap) = runner.run_check_with_coverage(&pkg, &db, false, check_wall)?;
    if let Some(s) = check_snap {
        snaps.push(s);
    }

    let mut finding = check_result_to_finding(&check, rss_limit_mb);
    if finding.is_none() && check.ok {
        if let Some(&first_mode) = modes.first() {
            let (run, mode_snap) = runner.run_mode_with_coverage(&pkg, &db, first_mode, 1)?;
            if let Some(s) = mode_snap {
                snaps.push(s);
            }
            if let Some((kind, sig)) = analyze_corpus_runs(std::slice::from_ref(&run)) {
                finding = Some(CorpusFinding {
                    kind,
                    sig,
                    outcomes: summarize_slot_outcomes(std::slice::from_ref(&run), 0),
                });
            }
        }
    }

    let exec_us = start.elapsed().as_micros().min(u64::MAX as u128) as u64;
    Ok(WarmupEval {
        exec_us: exec_us.max(1),
        cov_snapshots: snaps,
        finding,
    })
}

fn eval_corpus_mutant(
    runner: &Runner,
    mutant: &GeneratedMutant,
    modes: &[OracleMode],
    rss_limit_mb: u64,
) -> Result<MutantEvalResult> {
    let start = Instant::now();
    let harnessed = ensure_standalone_test_harness(&mutant.source);
    let tmp = runner.make_temp_dir()?;
    let pkg = tmp.path().join("pkg");
    let db = tmp.path().join("db");
    Runner::write_package(&pkg, "bsfuzz", &harnessed)?;

    let mut snaps = Vec::new();
    let check_wall = runner.config().timeout_sec + 15;
    let (check, check_snap) = runner.run_check_with_coverage(&pkg, &db, false, check_wall)?;
    if let Some(s) = check_snap {
        snaps.push(s);
    }

    let mut finding = check_result_to_finding(&check, rss_limit_mb);
    let mut values = 0u64;
    let mut traps = 0u64;

    if finding.is_none() && check.ok && !modes.is_empty() {
        let mut runs = Vec::with_capacity(modes.len());
        for (idx, &mode) in modes.iter().enumerate() {
            // Capture compiler coverage on the first mode AND `llvm-ir` (codegen/IR emitter edges).
            let capture_cov = idx == 0 || mode == OracleMode::LlvmIrVerify;
            if capture_cov {
                let (run, mode_snap) = runner.run_mode_with_coverage(&pkg, &db, mode, 1)?;
                if let Some(s) = mode_snap {
                    snaps.push(s);
                }
                runs.push(run);
            } else {
                runs.push(runner.run_mode(&pkg, &db, mode, 1)?);
            }
        }

        if let Some(primary) = runs.iter().find(|r| !r.mode.is_ir_only()) {
            match primary.outcomes.first() {
                Some(Outcome::Value { .. }) => values += 1,
                Some(
                    Outcome::Trap { .. } | Outcome::SafetyViolation { .. } | Outcome::Crash { .. },
                ) => traps += 1,
                _ => {}
            }
        }

        if let Some((kind, sig)) = analyze_corpus_runs(&runs) {
            finding = Some(CorpusFinding {
                kind,
                sig,
                outcomes: summarize_slot_outcomes(&runs, 0),
            });
        }
    }

    let exec_us = start.elapsed().as_micros().min(u64::MAX as u128) as u64;
    Ok(MutantEvalResult {
        mutant: mutant.clone(),
        check_ok: check.ok,
        check_crashed: check.crashed,
        check_timed_out: check.timed_out,
        peak_rss_bytes: check.peak_rss_bytes,
        values,
        traps,
        exec_us: exec_us.max(1),
        cov_snapshots: snaps,
        finding,
    })
}

fn check_result_to_finding(
    check: &bs_exec::CheckResult,
    rss_limit_mb: u64,
) -> Option<CorpusFinding> {
    let rss_limit_bytes = rss_limit_mb.saturating_mul(1024 * 1024);
    if check.crashed {
        let diag = extract_first_diag(&check.diagnostics);
        let mut outcomes = HashMap::new();
        outcomes.insert("check".into(), format!("crash({diag})"));
        return Some(CorpusFinding {
            kind: FindingKind::CompilerCrash,
            sig: format!("corpus:check_crash:{diag}"),
            outcomes,
        });
    }
    if check.timed_out {
        let mut outcomes = HashMap::new();
        outcomes.insert("check".into(), "timeout".into());
        return Some(CorpusFinding {
            kind: FindingKind::Timeout,
            sig: "corpus:check_timeout".to_string(),
            outcomes,
        });
    }
    if rss_limit_bytes > 0 && check.peak_rss_bytes > rss_limit_bytes {
        let rss_mb = (check.peak_rss_bytes as f64) / (1024.0 * 1024.0);
        let mut outcomes = HashMap::new();
        outcomes.insert("check_ok".into(), check.ok.to_string());
        outcomes.insert("peak_rss_mb".into(), format!("{rss_mb:.1}"));
        outcomes.insert("check_elapsed_ms".into(), check.elapsed_ms.to_string());
        return Some(CorpusFinding {
            kind: FindingKind::ComplexityBlowup,
            sig: format!("corpus:rss_blowup:>{rss_limit_mb}MiB"),
            outcomes,
        });
    }
    None
}

/// Analyze multi-mode execution results for a CST-mutated corpus program.
///
/// Flags `SafetyViolation`, `InvalidIr`, `Crash`, IR-compiler `Timeout`, and cross-backend
/// `Value`/`Trap` (or `Value` vs `Failed`) differential mismatches while avoiding false positives
/// on unanimous user-assertion failures (`Failed` vs `Failed`) or unharnessed `Missing` slots.
pub fn analyze_corpus_runs(runs: &[ModeRun]) -> Option<(FindingKind, String)> {
    if runs.is_empty() {
        return None;
    }

    // Priority 1: Memory-safety violation in safe code.
    for r in runs {
        if let Some(Outcome::SafetyViolation { signal, .. }) = r.outcomes.first() {
            return Some((
                FindingKind::SoundnessMemorySafety,
                format!("corpus:soundness:{}:{signal}", r.mode.name()),
            ));
        }
    }

    // Priority 1b: Invalid LLVM IR rejected by `opt -passes=verify`.
    for r in runs {
        if let Some(Outcome::InvalidIr { detail }) = r.outcomes.first() {
            return Some((
                FindingKind::InvalidLlvmIr,
                format!("corpus:invalid_ir:{}:{}", r.mode.name(), first_line(detail)),
            ));
        }
    }

    // Priority 2: Compiler or runtime process crash.
    for r in runs {
        if let Some(Outcome::Crash { detail }) = r.outcomes.first() {
            return Some((
                FindingKind::CompilerCrash,
                format!("corpus:crash:{}:{}", r.mode.name(), first_line(detail)),
            ));
        }
    }

    // Priority 2b: Compiler timeout in an IR/lint build mode.
    for r in runs {
        if r.mode.is_ir_only() && matches!(r.outcomes.first(), Some(Outcome::Timeout)) {
            return Some((
                FindingKind::Timeout,
                format!("corpus:ir_timeout:{}", r.mode.name()),
            ));
        }
    }

    // Priority 3: Cross-backend `Value`/`Trap` differential mismatch across non-IR exec modes.
    let exec_runs: Vec<(&ModeRun, &Outcome)> = runs
        .iter()
        .filter(|r| !r.mode.is_ir_only())
        .filter_map(|r| {
            let out = r.outcomes.first()?;
            match out {
                Outcome::Value { .. } | Outcome::Trap { .. } | Outcome::Failed { .. } => {
                    Some((r, out))
                }
                _ => None,
            }
        })
        .collect();

    if exec_runs.len() >= 2 {
        let (first_run, first_out) = exec_runs[0];
        for &(other_run, other_out) in &exec_runs[1..] {
            // Mutated programs can legitimately fail their own `assert` unanimously across engines.
            if matches!(first_out, Outcome::Failed { .. })
                && matches!(other_out, Outcome::Failed { .. })
            {
                continue;
            }
            if first_out != other_out {
                let scrub_diff = matches!(
                    (first_run.mode, other_run.mode),
                    (
                        OracleMode::Vm,
                        OracleMode::ScrubDev
                            | OracleMode::ScrubRel
                            | OracleMode::AsanDev
                            | OracleMode::AsanRel
                            | OracleMode::Guard
                            | OracleMode::GuardUnderflow
                    ) | (
                        OracleMode::ScrubDev
                            | OracleMode::ScrubRel
                            | OracleMode::AsanDev
                            | OracleMode::AsanRel
                            | OracleMode::Guard
                            | OracleMode::GuardUnderflow,
                        OracleMode::Vm
                    )
                ) && matches!(first_out, Outcome::Value { .. })
                    && matches!(other_out, Outcome::Value { .. });

                let kind = if scrub_diff {
                    FindingKind::SoundnessMemorySafety
                } else {
                    FindingKind::BackendMismatch
                };
                return Some((
                    kind,
                    format!(
                        "corpus:{}_vs_{}:{}_vs_{}",
                        first_run.mode.name(),
                        other_run.mode.name(),
                        first_out.tag(),
                        other_out.tag(),
                    ),
                ));
            }
        }
    }

    None
}

/// Re-evaluate a CST-reduced candidate to verify that the exact target bug kind/signature still reproduces.
fn verify_corpus_repro(
    runner: &Runner,
    candidate: &str,
    modes: &[OracleMode],
    rss_limit_mb: u64,
    target_kind: &FindingKind,
    target_sig: &str,
) -> Result<bool> {
    let harnessed = ensure_standalone_test_harness(candidate);
    let tmp = runner.make_temp_dir()?;
    let pkg = tmp.path().join("pkg");
    let db = tmp.path().join("db");
    Runner::write_package(&pkg, "bsfuzz", &harnessed)?;

    let check_wall = runner.config().timeout_sec + 15;
    let check = runner.run_check(&pkg, &db, false, check_wall)?;

    if let Some(hit) = check_result_to_finding(&check, rss_limit_mb) {
        return Ok(&hit.kind == target_kind && sig_matches(target_sig, &hit.sig));
    }

    if !check.ok || target_sig.starts_with("corpus:check_") || target_sig.starts_with("corpus:rss_")
    {
        return Ok(false);
    }

    let mut runs = Vec::with_capacity(modes.len());
    for &mode in modes {
        runs.push(runner.run_mode(&pkg, &db, mode, 1)?);
    }
    match analyze_corpus_runs(&runs) {
        Some((kind, sig)) => Ok(&kind == target_kind && sig_matches(target_sig, &sig)),
        None => Ok(false),
    }
}

fn sig_matches(target: &str, actual: &str) -> bool {
    if target.is_empty() || target == actual {
        return true;
    }
    // Allow line-number/detail variations within the same bug channel & mode prefix
    // (e.g., `corpus:check_crash:...`, `corpus:crash:llvm-ir:...`, `corpus:invalid_ir:wasm32:...`).
    if let (Some(t_prefix), Some(a_prefix)) =
        (sig_channel_prefix(target), sig_channel_prefix(actual))
    {
        return t_prefix == a_prefix;
    }
    false
}

fn sig_channel_prefix(sig: &str) -> Option<&str> {
    if sig.starts_with("corpus:check_crash:") {
        return Some("corpus:check_crash:");
    }
    if sig.starts_with("corpus:rss_blowup:") {
        return Some("corpus:rss_blowup:");
    }
    let mut colons = 0usize;
    for (idx, ch) in sig.char_indices() {
        if ch == ':' {
            colons += 1;
            if colons == 3 {
                return Some(&sig[..=idx]);
            }
        }
    }
    None
}

fn merge_snapshot_edges(snapshots: &[CoverageSnapshot]) -> Vec<u32> {
    let mut edges = Vec::new();
    for snap in snapshots {
        edges.extend(snap.hit_edges());
    }
    edges.sort_unstable();
    edges.dedup();
    edges
}

fn save_corpus_checkpoints(
    out_dir: &Path,
    global_cov: &GlobalCoverage,
    queue: &CorpusQueue,
) -> Result<()> {
    global_cov.save_binary(&out_dir.join("coverage_state.bin"))?;
    atomic_write_json(
        &out_dir.join("coverage_summary.json"),
        &global_cov.summary(),
    )?;
    queue.save_json(&out_dir.join("corpus_queue.json"))?;
    Ok(())
}

fn first_line(s: &str) -> String {
    s.trim()
        .lines()
        .next()
        .unwrap_or("")
        .trim()
        .chars()
        .take(100)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn seeds_corpus_queue_and_donor_pool_from_synth_and_real_dir() {
        let tmp = TempDir::new().expect("tempdir");
        let corpus_dir = tmp.path().join("blood_corpus");
        fs::create_dir_all(&corpus_dir).expect("create corpus dir");
        fs::write(
            corpus_dir.join("sample_a.blood"),
            "namespace sample\n\npub fn add_one(x: u64) -> u64 {\n    if x > 10u64 {\n        x + 1u64\n    } else {\n        x + 2u64\n    }\n}\n",
        )
        .expect("write sample_a.blood");

        let mut queue = CorpusQueue::new(64);
        let mut donors = DonorPool::new();
        let seeds = collect_initial_seeds(&[corpus_dir], 16, 32_768, 4, 10, &mut donors)
            .expect("collect_initial_seeds");
        let inserted = insert_initial_seeds(&seeds, &mut queue);

        assert_eq!(inserted, 5, "1 real corpus file + 4 synth seeds");
        assert_eq!(queue.len(), 5);
        assert!(
            !donors.is_empty(),
            "donor pool must extract CST snippets from real + synth sources"
        );
        assert!(donors.total_snippets() >= 10);
        assert!(queue
            .entries()
            .iter()
            .any(|e| e.origin == "corpus:sample_a"));
        assert!(queue
            .entries()
            .iter()
            .any(|e| e.origin.starts_with("synth:")));
    }

    #[test]
    fn generate_mutant_batch_produces_valid_cst_mutants() {
        let mut queue = CorpusQueue::new(32);
        let mut donors = DonorPool::new();
        let seeds =
            collect_initial_seeds(&[], 0, 32_768, 4, 1, &mut donors).expect("collect synth seeds");
        let inserted = insert_initial_seeds(&seeds, &mut queue);
        assert_eq!(inserted, 4);
        let parent = &queue.entries()[0].source;

        let batch = generate_mutant_batch(parent, &donors, 100, 6, 3);
        assert!(
            !batch.is_empty(),
            "CST mutator must produce at least one valid mutant from synth seed"
        );
        let mut uniq = HashSet::new();
        for m in &batch {
            assert!(m.valid_cst, "every emitted mutant must have valid CST");
            assert_ne!(&m.source, parent, "mutant must differ from parent");
            assert!(
                uniq.insert(m.source.clone()),
                "batch mutants must be deduplicated"
            );
            let parsed = ParsedBlood::parse(&m.source).expect("parse mutant");
            assert!(!parsed.has_error(), "mutant must parse without CST errors");
        }
    }

    #[test]
    fn analyze_corpus_runs_flags_real_bugs_without_false_positives_on_mutated_asserts() {
        let mk_run = |mode: OracleMode, outcome: Outcome| ModeRun {
            mode,
            exit_code: Some(0),
            timed_out: false,
            parse_error: None,
            outcomes: vec![outcome],
            raw_details: vec![String::new()],
            stderr: String::new(),
        };

        // Unanimous mutated assertion failure must NOT trigger a false positive.
        let unanimous_fail = vec![
            mk_run(
                OracleMode::Vm,
                Outcome::Failed {
                    detail: "assertion_failed: 1 == 2".into(),
                },
            ),
            mk_run(
                OracleMode::LlvmDev,
                Outcome::Failed {
                    detail: "assertion_failed: 1 == 2".into(),
                },
            ),
        ];
        assert!(analyze_corpus_runs(&unanimous_fail).is_none());

        // Value mismatch between VM and x64 -> BackendMismatch.
        let mismatch = vec![
            mk_run(OracleMode::Vm, Outcome::Value { value: "42".into() }),
            mk_run(OracleMode::X64, Outcome::Value { value: "99".into() }),
        ];
        let (kind, sig) = analyze_corpus_runs(&mismatch).expect("mismatch detected");
        assert_eq!(kind, FindingKind::BackendMismatch);
        assert_eq!(sig, "corpus:vm_vs_x64:value_vs_value");

        // Invalid LLVM IR -> InvalidLlvmIr.
        let bad_ir = vec![
            mk_run(OracleMode::Vm, Outcome::Missing),
            mk_run(
                OracleMode::LlvmIrVerify,
                Outcome::InvalidIr {
                    detail: "opt verify error: phi type mismatch".into(),
                },
            ),
        ];
        let (kind, sig) = analyze_corpus_runs(&bad_ir).expect("invalid ir detected");
        assert_eq!(kind, FindingKind::InvalidLlvmIr);
        assert!(sig.starts_with("corpus:invalid_ir:llvm-ir:"));

        // SafetyViolation -> SoundnessMemorySafety.
        let safety = vec![mk_run(
            OracleMode::LlvmDev,
            Outcome::SafetyViolation {
                signal: "asan:heap-use-after-free".into(),
                detail: "uaf".into(),
            },
        )];
        let (kind, sig) = analyze_corpus_runs(&safety).expect("safety detected");
        assert_eq!(kind, FindingKind::SoundnessMemorySafety);
        assert_eq!(sig, "corpus:soundness:llvm-dev:asan:heap-use-after-free");
    }

    #[test]
    fn run_corpus_wave_end_to_end_with_mock_cov_compiler_promotes_and_checkpoints() {
        #[cfg(unix)]
        use std::os::unix::fs::PermissionsExt;

        let tmp = TempDir::new().expect("tempdir");
        let work_root = tmp.path().join("work");
        let out_dir = tmp.path().join("out");
        let snap_check = tmp.path().join("snap_check.bin");
        let snap_mut = tmp.path().join("snap_mut.bin");

        fs::write(
            &snap_check,
            CoverageSnapshot::from_hit_edges(64, &[1, 2, 3]).to_bytes(),
        )
        .expect("write snap_check");
        fs::write(
            &snap_mut,
            CoverageSnapshot::from_hit_edges(64, &[1, 2, 3, 17, 42]).to_bytes(),
        )
        .expect("write snap_mut");

        let mock_bin = tmp.path().join("mock-blood-cov");
        let script = format!(
            r#"#!/bin/sh
set -eu
if [ "${{1:-}}" = "--version" ]; then
    echo "blood 0.0.27-mock-cov"
    exit 0
fi
subcmd=""
for arg in "$@"; do
    case "$arg" in
        check|test|lint|build) subcmd="$arg"; break ;;
    esac
done
if [ -n "${{BLOODSMITH_COV_OUT:-}}" ]; then
    if [ "$subcmd" = "test" ]; then
        cp '{snap_mut}' "$BLOODSMITH_COV_OUT"
    else
        cp '{snap_check}' "$BLOODSMITH_COV_OUT"
    fi
fi
if [ "$subcmd" = "check" ]; then
    echo '{{"ok":true,"diagnostics":[],"peak_rss_bytes":1048576}}'
    exit 0
fi
if [ "$subcmd" = "test" ]; then
    echo '{{"choices":[{{"name":"bsfuzz.t_0","refusal":"","observation":{{"engine":"vm","stop":"Complete","detail":"","stdout":"","stderr":"","cutover":""}}}}],"refusals":[]}}'
    exit 0
fi
if [ "$subcmd" = "lint" ]; then
    echo '{{"ok":true,"warnings":[]}}'
    exit 0
fi
exit 0
"#,
            snap_check = snap_check.display(),
            snap_mut = snap_mut.display(),
        );
        fs::write(&mock_bin, script).expect("write mock script");
        #[cfg(unix)]
        fs::set_permissions(&mock_bin, fs::Permissions::from_mode(0o755)).expect("chmod 0755");

        let runner = Runner::new(bs_exec::RunnerConfig {
            compiler: mock_bin.clone(),
            std_store: None,
            blood_cc: None,
            work_root: Some(work_root),
            cov_compiler: Some(mock_bin.clone()),
            cov_out: None,
            timeout_sec: 10,
            jobs: 1,
        });

        let mut store = RunStore::open(
            &out_dir,
            &mock_bin,
            1,
            false,
            serde_json::json!({"test": true}),
        )
        .expect("open RunStore");
        let mut global_cov = GlobalCoverage::new();
        let mut queue = CorpusQueue::new(64);
        let mut donors = DonorPool::new();
        let initial_seeds =
            collect_initial_seeds(&[], 0, 32_768, 2, 1, &mut donors).expect("collect synth seeds");

        let wave_cfg = CorpusWaveConfig {
            seed: 10,
            budget: Some(3),
            duration_sec: Some(30),
            workers: 2,
            havoc_steps: 2,
            modes: vec![OracleMode::Vm, OracleMode::BloodLint],
            rss_limit_mb: 1536,
            max_reduce_calls: 10,
            no_reduce: true,
            out_dir: out_dir.clone(),
            warmup_limit: 1,
        };

        let res = run_corpus_wave(
            &runner,
            &mut store,
            &mut global_cov,
            &mut queue,
            &mut donors,
            &initial_seeds,
            &wave_cfg,
        )
        .expect("run_corpus_wave");

        assert_eq!(res.mutants_evaluated, 3);
        assert_eq!(res.total_edges, 64);
        assert_eq!(res.covered_edges, 5, "edges 1, 2, 3, 17, 42 covered");
        assert!(res.metrics.new_edges >= 5);
        assert!(res.metrics.cov_execs >= 4);
        assert!(out_dir.join("coverage_state.bin").is_file());
        assert!(out_dir.join("coverage_summary.json").is_file());
        assert!(out_dir.join("corpus_queue.json").is_file());

        // Verify persisted checkpoints reload cleanly.
        let reloaded_cov =
            GlobalCoverage::load_binary(&out_dir.join("coverage_state.bin")).expect("reload cov");
        assert_eq!(reloaded_cov.covered_edges(), 5);
        let reloaded_queue =
            CorpusQueue::load_json(&out_dir.join("corpus_queue.json")).expect("reload queue");
        assert_eq!(reloaded_queue.len(), queue.len());
    }
}
