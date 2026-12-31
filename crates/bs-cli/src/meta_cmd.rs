//! Metamorphic AST (`M1..M7`) & real-corpus source mutation oracle (`bloodsmith hunt-meta`)
//! with automatic `reduce_metamorphic` / `reduce_metamorphic_with_artifact` minimization.

use crate::cli::MetaSource;
use crate::corpus_cmd::analyze_corpus_runs;
use crate::hunt_cmd::{
    evaluate_program_with_coverage, extract_first_diag, load_or_init_cov, observe_cov_snapshots,
    save_cov_files, WaveMetrics,
};
use crate::io::RunStore;
use anyhow::{bail, Context, Result};
use bs_ast::Program;
use bs_corpus::{
    ensure_standalone_test_harness, load_corpus, mutate_blood_ast, reduce_blood_cst, CorpusSeed,
    DonorPool,
};
use bs_cov::{CoverageSnapshot, GlobalCoverage};
use bs_exec::{
    analyze_slot, summarize_slot_outcomes, FindingKind, OracleMode, Outcome, Runner, RunnerConfig,
};
use bs_gen::metamorphic::{
    apply_ast_transform, build_two_package_split, MetaTransform, TwoPackageSplit,
    ALL_SINGLE_PKG_TRANSFORMS,
};
use bs_gen::synth::synthesize_program;
use bs_reduce::{reduce_metamorphic, reduce_metamorphic_with_artifact};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::time::Instant;

const CORPUS_MAX_FILE_BYTES: usize = 32_768;
const CORPUS_MUTANTS_PER_SEED: usize = 4;

#[allow(clippy::too_many_arguments)]
pub fn run_hunt_meta(
    runner_cfg: RunnerConfig,
    source: MetaSource,
    start_seed: u64,
    count: usize,
    workers: usize,
    modes: Vec<OracleMode>,
    enable_two_pkg: bool,
    corpus_dirs: Vec<PathBuf>,
    max_corpus: usize,
    out_dir: PathBuf,
    resume: bool,
    max_reduce_calls: usize,
    no_reduce: bool,
) -> Result<()> {
    let corpus_dirs: Vec<PathBuf> = corpus_dirs
        .into_iter()
        .filter(|p| !p.as_os_str().is_empty())
        .collect();
    if source == MetaSource::Corpus && corpus_dirs.is_empty() {
        bail!("hunt-meta --source corpus requires at least one --corpus-dir");
    }
    if count == 0 && corpus_dirs.is_empty() {
        bail!("hunt-meta requires either --count >= 1 or at least one --corpus-dir");
    }

    let compiler = runner_cfg.compiler.clone();
    let config_json = serde_json::json!({
        "mode": "hunt-meta",
        "source": source.name(),
        "start_seed": start_seed,
        "count": count,
        "workers": workers.max(1),
        "modes": modes.iter().map(|m| m.name()).collect::<Vec<_>>(),
        "two_pkg": enable_two_pkg,
        "corpus_dirs": corpus_dirs,
        "max_corpus": max_corpus,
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
    let metrics = run_meta_wave(
        &runner,
        &mut store,
        source,
        seed0,
        count,
        workers,
        &modes,
        enable_two_pkg,
        &corpus_dirs,
        max_corpus,
        max_reduce_calls,
        no_reduce,
        global_cov.as_mut(),
    )?;

    if let Some(ref gcov) = global_cov {
        save_cov_files(&out_dir, gcov)?;
    }
    store.append_event(&serde_json::json!({
        "event": "finished",
        "campaign": "meta",
        "metrics": metrics,
    }))?;
    store.save_checkpoint(0)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&store.build_summary_json(&store.state))?
    );
    Ok(())
}

/// Execute one metamorphic wave (`M1..M6` + optional `M7` 2-package split + optional
/// `tree-sitter-blood` CST real-corpus mutation).
#[allow(clippy::too_many_arguments)]
pub fn run_meta_wave(
    runner: &Runner,
    store: &mut RunStore,
    source: MetaSource,
    start_seed: u64,
    count: usize,
    workers: usize,
    modes: &[OracleMode],
    enable_two_pkg: bool,
    corpus_dirs: &[PathBuf],
    max_corpus: usize,
    max_reduce_calls: usize,
    no_reduce: bool,
    mut global_cov: Option<&mut GlobalCoverage>,
) -> Result<WaveMetrics> {
    let eff_workers = workers.max(1);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(eff_workers)
        .build()
        .context("build meta worker pool")?;

    let wave_start = Instant::now();
    let mut total = WaveMetrics::default();

    // --- Pipeline A: Synthesized AST metamorphic transforms M1..M7 ---
    if source.includes_synth() && count > 0 {
        let seeds: Vec<u64> = (0..count).map(|i| start_seed + (i as u64)).collect();
        for chunk in seeds.chunks(eff_workers * 2) {
            let chunk_start = Instant::now();
            let results: Vec<MetaSeedResult> = pool.install(|| {
                chunk
                    .par_iter()
                    .map(|&seed| eval_meta_seed(runner, source, seed, modes, enable_two_pkg))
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
                    let cs = store.state.per_campaign.entry("meta".into()).or_default();
                    cs.generated += res.generated;
                    cs.check_accepted += res.accepted;
                    cs.check_rejected += res.rejected;
                    cs.check_crashed += res.crashed;
                    cs.runtime_values += res.values;
                    cs.runtime_traps += res.traps;
                }

                for hit in res.hits {
                    total.findings_total += 1;
                    let camp_label = format!("meta-{}", hit.transform.name());
                    if let Some((bug_id, fp)) =
                        store.register_hit_fingerprint(&camp_label, &hit.kind, &hit.sig, &hit.tags)
                    {
                        total.findings_unique += 1;
                        drop_ast_meta_hit(
                            runner,
                            store,
                            &bug_id,
                            &fp,
                            &camp_label,
                            &hit,
                            modes,
                            max_reduce_calls,
                            no_reduce,
                        )?;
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
                "campaign": "meta",
                "next_seed": store.state.next_seed,
                "generated": store.state.total_generated,
                "unique_findings": store.state.findings_unique,
                "chunk_ms": chunk_ms,
            }))?;
            store.save_checkpoint(0)?;
        }
    }

    // --- Pipeline B: Real-corpus `.blood` CST-validated mutation (`bs-corpus`) ---
    if source.includes_corpus(!corpus_dirs.is_empty()) && !corpus_dirs.is_empty() && max_corpus > 0
    {
        let valid_dirs: Vec<PathBuf> = corpus_dirs.iter().filter(|d| d.exists()).cloned().collect();
        if !valid_dirs.is_empty() {
            let (corpus, donors) = load_corpus(&valid_dirs, max_corpus, CORPUS_MAX_FILE_BYTES)?;
            if !corpus.is_empty() {
                let corpus_start = Instant::now();
                let results: Vec<CorpusMetaResult> = pool.install(|| {
                    corpus
                        .par_iter()
                        .enumerate()
                        .map(|(idx, seed)| {
                            let base_seed = start_seed.wrapping_add((idx as u64) * 16 + 1);
                            eval_corpus_seed(runner, idx as u64, base_seed, seed, &donors, modes)
                        })
                        .collect::<Result<Vec<_>>>()
                })?;

                for res in results {
                    total.generated += res.generated;
                    total.accepted += res.accepted;
                    total.rejected += res.rejected;
                    total.crashed += res.crashed;
                    if let Some(ref mut gcov) = global_cov {
                        let _ = observe_cov_snapshots(gcov, &res.cov_snapshots, &mut total);
                    }

                    store.state.total_generated += res.generated;
                    store.state.total_accepted += res.accepted;
                    store.state.total_rejected += res.rejected;
                    store.state.total_crashed += res.crashed;
                    {
                        let cs = store
                            .state
                            .per_campaign
                            .entry("meta-corpus".into())
                            .or_default();
                        cs.generated += res.generated;
                        cs.check_accepted += res.accepted;
                        cs.check_rejected += res.rejected;
                        cs.check_crashed += res.crashed;
                    }

                    for hit in res.hits {
                        total.findings_total += 1;
                        let camp_label = format!("meta-corpus-{}", hit.mutation);
                        if let Some((bug_id, fp)) = store.register_hit_fingerprint(
                            &camp_label,
                            &hit.kind,
                            &hit.sig,
                            &hit.tags,
                        ) {
                            total.findings_unique += 1;
                            let orig_lines = hit.mutated_source.lines().count();
                            let (final_src, reduced_lines, reduce_meta) =
                                if !no_reduce && max_reduce_calls > 0 {
                                    let target_kind = hit.kind.clone();
                                    let target_is_check = hit.sig.contains(":check_")
                                        || hit.sig.contains(":orig_crash:");
                                    match reduce_blood_cst(
                                        &hit.mutated_source,
                                        max_reduce_calls,
                                        |cand| {
                                            verify_meta_corpus_repro(
                                                runner,
                                                cand,
                                                modes,
                                                &target_kind,
                                                target_is_check,
                                            )
                                        },
                                    ) {
                                        Ok((red_src, stats)) => (
                                            red_src,
                                            stats.reduced_lines,
                                            Some(serde_json::to_value(&stats)?),
                                        ),
                                        Err(err) => {
                                            eprintln!(
                                                "[meta-corpus] CST reducer error on {bug_id}: {err}"
                                            );
                                            (hit.mutated_source.clone(), orig_lines, None)
                                        }
                                    }
                                } else {
                                    (hit.mutated_source.clone(), orig_lines, None)
                                };

                            let entry = store.drop_blood_finding(
                                &bug_id,
                                &fp,
                                hit.idx,
                                &camp_label,
                                hit.kind.clone(),
                                &hit.sig,
                                &hit.tags,
                                &hit.outcomes,
                                &final_src,
                                Some(hit.orig_source),
                                None,
                                orig_lines,
                                reduced_lines,
                                Some(serde_json::json!({
                                    "corpus_path": hit.corpus_path,
                                    "mutation": hit.mutation,
                                    "ops": hit.ops,
                                    "reduce_stats": reduce_meta,
                                })),
                            )?;
                            eprintln!(
                                "[HIT-META-CORPUS] {} ({}) kind={:?} sig={} lines={}->{} -> {}",
                                entry.bug_id,
                                hit.mutation,
                                entry.kind,
                                entry.signature,
                                entry.original_lines,
                                entry.reduced_lines,
                                entry.primary_file
                            );
                        }
                    }
                }

                let corpus_ms = corpus_start.elapsed().as_millis();
                store.state.elapsed_ms_total += corpus_ms;
                store.save_checkpoint(0)?;
            }
        }
    }

    total.elapsed_ms = wave_start.elapsed().as_millis();
    Ok(total)
}

// =========================================================================
// Synthesized AST Metamorphic Evaluation (M1..M7)
// =========================================================================

struct AstMetaHit {
    seed: u64,
    transform: MetaTransform,
    orig: Program,
    mutated: Option<Program>,
    two_pkg: Option<TwoPackageSplit>,
    kind: FindingKind,
    sig: String,
    tags: Vec<String>,
    outcomes: HashMap<String, String>,
}

struct MetaSeedResult {
    seed: u64,
    generated: u64,
    accepted: u64,
    rejected: u64,
    crashed: u64,
    values: u64,
    traps: u64,
    hits: Vec<AstMetaHit>,
    cov_snapshots: Vec<CoverageSnapshot>,
}

fn eval_meta_seed(
    runner: &Runner,
    source: MetaSource,
    seed: u64,
    modes: &[OracleMode],
    enable_two_pkg: bool,
) -> Result<MetaSeedResult> {
    let profile = source.synth_profile(seed);
    let orig = synthesize_program(profile, seed);
    let mut res = MetaSeedResult {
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
            res.hits.push(AstMetaHit {
                seed,
                transform: MetaTransform::M1TailToReturn,
                orig: orig.clone(),
                mutated: Some(orig),
                two_pkg: None,
                kind: FindingKind::CompilerCrash,
                sig: format!("meta:orig_check_crash:{diag}"),
                tags: vec!["meta".into(), profile.name().into(), "orig".into()],
                outcomes,
            });
        } else {
            res.rejected += 1;
        }
        return Ok(res);
    }
    res.accepted += 1;

    // Select a baseline execution mode (`Vm` preferred, else first non-IR mode) for value-flip checks.
    let base_mode = select_base_exec_mode(modes);
    let orig_base = match orig_runs.iter().find(|r| r.mode == base_mode) {
        Some(r) => r.outcomes[0].clone(),
        None => {
            let (_, base_runs) = runner.evaluate_program(&orig, &[base_mode])?;
            base_runs
                .first()
                .map(|r| r.outcomes[0].clone())
                .unwrap_or(Outcome::Missing)
        }
    };
    match orig_base {
        Outcome::Value { .. } => res.values += 1,
        Outcome::Trap { .. } | Outcome::SafetyViolation { .. } | Outcome::Failed { .. } => {
            res.traps += 1;
        }
        _ => {}
    }

    // --- Single-package transforms M1..M6 ---
    for &xf in ALL_SINGLE_PKG_TRANSFORMS {
        let Some(mutated) = apply_ast_transform(&orig, xf) else {
            continue;
        };
        res.generated += 1;
        let (mut_ck, mut_runs, mut_snaps) =
            evaluate_program_with_coverage(runner, &mutated, modes)?;
        res.cov_snapshots.extend(mut_snaps);
        if !mut_ck.ok {
            let diag = extract_first_diag(&mut_ck.diagnostics);
            if mut_ck.crashed {
                res.crashed += 1;
                let mut outcomes = HashMap::new();
                outcomes.insert("orig:check".into(), "ok".into());
                outcomes.insert("mut:check".into(), format!("crash({diag})"));
                res.hits.push(AstMetaHit {
                    seed,
                    transform: xf,
                    orig: orig.clone(),
                    mutated: Some(mutated),
                    two_pkg: None,
                    kind: FindingKind::CompilerCrash,
                    sig: format!("meta:{}:check_crash:{diag}", xf.name()),
                    tags: vec!["meta".into(), xf.name().into(), profile.name().into()],
                    outcomes,
                });
            } else if mut_ck.timed_out {
                res.crashed += 1;
                let mut outcomes = HashMap::new();
                outcomes.insert("orig:check".into(), "ok".into());
                outcomes.insert("mut:check".into(), "timeout".into());
                res.hits.push(AstMetaHit {
                    seed,
                    transform: xf,
                    orig: orig.clone(),
                    mutated: Some(mutated),
                    two_pkg: None,
                    kind: FindingKind::Timeout,
                    sig: format!("meta:{}:check_timeout", xf.name()),
                    tags: vec!["meta".into(), xf.name().into(), profile.name().into()],
                    outcomes,
                });
            } else {
                res.rejected += 1;
                let mut outcomes = HashMap::new();
                outcomes.insert("orig:check".into(), "ok".into());
                outcomes.insert("mut:check".into(), format!("rejected({diag})"));
                res.hits.push(AstMetaHit {
                    seed,
                    transform: xf,
                    orig: orig.clone(),
                    mutated: Some(mutated),
                    two_pkg: None,
                    kind: FindingKind::MetamorphicCheckFlip,
                    sig: format!("meta:{}:check_flip:{diag}", xf.name()),
                    tags: vec!["meta".into(), xf.name().into(), profile.name().into()],
                    outcomes,
                });
            }
            continue;
        }
        res.accepted += 1;

        if let Some((kind, sig)) = analyze_slot(&mut_runs, 0) {
            res.hits.push(AstMetaHit {
                seed,
                transform: xf,
                orig: orig.clone(),
                mutated: Some(mutated),
                two_pkg: None,
                kind,
                sig: format!("meta:{}:{sig}", xf.name()),
                tags: vec!["meta".into(), xf.name().into(), profile.name().into()],
                outcomes: summarize_slot_outcomes(&mut_runs, 0),
            });
            continue;
        }

        let mut_base = match mut_runs.iter().find(|r| r.mode == base_mode) {
            Some(r) => r.outcomes[0].clone(),
            None => {
                let (_, base_runs) = runner.evaluate_program(&mutated, &[base_mode])?;
                base_runs
                    .first()
                    .map(|r| r.outcomes[0].clone())
                    .unwrap_or(Outcome::Missing)
            }
        };
        if orig_base.is_verdict() && mut_base.is_verdict() && orig_base != mut_base {
            let mut outcomes = summarize_slot_outcomes(&mut_runs, 0);
            outcomes.insert(format!("orig:{}", base_mode.name()), orig_base.summary());
            outcomes.insert(format!("mut:{}", base_mode.name()), mut_base.summary());
            res.hits.push(AstMetaHit {
                seed,
                transform: xf,
                orig: orig.clone(),
                mutated: Some(mutated),
                two_pkg: None,
                kind: FindingKind::MetamorphicValueFlip,
                sig: format!(
                    "meta:{}:value_flip:{}_vs_{}",
                    xf.name(),
                    orig_base.tag(),
                    mut_base.tag()
                ),
                tags: vec!["meta".into(), xf.name().into(), profile.name().into()],
                outcomes,
            });
        }
    }

    // --- Optional M7: 2-Package Workspace Split (`bslib` + `bsapp`) ---
    if enable_two_pkg {
        res.generated += 1;
        let split = build_two_package_split(&orig);
        let m7_modes = two_pkg_exec_modes(modes);
        let (m7_ck, m7_runs) = evaluate_two_package_split(runner, &split, &m7_modes)?;
        if !m7_ck.ok {
            let diag = extract_first_diag(&m7_ck.diagnostics);
            if m7_ck.crashed {
                res.crashed += 1;
                let mut outcomes = HashMap::new();
                outcomes.insert("orig:check".into(), "ok".into());
                outcomes.insert("m7:check".into(), format!("crash({diag})"));
                res.hits.push(AstMetaHit {
                    seed,
                    transform: MetaTransform::M7TwoPackageSplit,
                    orig: orig.clone(),
                    mutated: None,
                    two_pkg: Some(split),
                    kind: FindingKind::CompilerCrash,
                    sig: format!("meta:m7-two-package-split:check_crash:{diag}"),
                    tags: vec![
                        "meta".into(),
                        MetaTransform::M7TwoPackageSplit.name().into(),
                        profile.name().into(),
                    ],
                    outcomes,
                });
            } else if m7_ck.timed_out {
                res.crashed += 1;
                let mut outcomes = HashMap::new();
                outcomes.insert("orig:check".into(), "ok".into());
                outcomes.insert("m7:check".into(), "timeout".into());
                res.hits.push(AstMetaHit {
                    seed,
                    transform: MetaTransform::M7TwoPackageSplit,
                    orig: orig.clone(),
                    mutated: None,
                    two_pkg: Some(split),
                    kind: FindingKind::Timeout,
                    sig: "meta:m7-two-package-split:check_timeout".to_string(),
                    tags: vec![
                        "meta".into(),
                        MetaTransform::M7TwoPackageSplit.name().into(),
                        profile.name().into(),
                    ],
                    outcomes,
                });
            } else {
                res.rejected += 1;
                let mut outcomes = HashMap::new();
                outcomes.insert("orig:check".into(), "ok".into());
                outcomes.insert("m7:check".into(), format!("rejected({diag})"));
                res.hits.push(AstMetaHit {
                    seed,
                    transform: MetaTransform::M7TwoPackageSplit,
                    orig: orig.clone(),
                    mutated: None,
                    two_pkg: Some(split),
                    kind: FindingKind::MetamorphicCheckFlip,
                    sig: format!("meta:m7-two-package-split:check_flip:{diag}"),
                    tags: vec![
                        "meta".into(),
                        MetaTransform::M7TwoPackageSplit.name().into(),
                        profile.name().into(),
                    ],
                    outcomes,
                });
            }
        } else {
            res.accepted += 1;
            if let Some((kind, sig)) = analyze_slot(&m7_runs, 0) {
                res.hits.push(AstMetaHit {
                    seed,
                    transform: MetaTransform::M7TwoPackageSplit,
                    orig: orig.clone(),
                    mutated: None,
                    two_pkg: Some(split),
                    kind,
                    sig: format!("meta:m7-two-package-split:{sig}"),
                    tags: vec![
                        "meta".into(),
                        MetaTransform::M7TwoPackageSplit.name().into(),
                        profile.name().into(),
                    ],
                    outcomes: summarize_slot_outcomes(&m7_runs, 0),
                });
            } else {
                let m7_base = m7_runs
                    .iter()
                    .find(|r| r.mode == base_mode)
                    .or_else(|| m7_runs.first())
                    .map(|r| r.outcomes[0].clone())
                    .unwrap_or(Outcome::Missing);
                if orig_base.is_verdict() && m7_base.is_verdict() && orig_base != m7_base {
                    let mut outcomes = summarize_slot_outcomes(&m7_runs, 0);
                    outcomes.insert(format!("orig:{}", base_mode.name()), orig_base.summary());
                    outcomes.insert(format!("m7:{}", base_mode.name()), m7_base.summary());
                    res.hits.push(AstMetaHit {
                        seed,
                        transform: MetaTransform::M7TwoPackageSplit,
                        orig: orig.clone(),
                        mutated: None,
                        two_pkg: Some(split),
                        kind: FindingKind::MetamorphicValueFlip,
                        sig: format!(
                            "meta:m7-two-package-split:value_flip:{}_vs_{}",
                            orig_base.tag(),
                            m7_base.tag()
                        ),
                        tags: vec![
                            "meta".into(),
                            MetaTransform::M7TwoPackageSplit.name().into(),
                            profile.name().into(),
                        ],
                        outcomes,
                    });
                }
            }
        }
    }

    Ok(res)
}

#[allow(clippy::too_many_arguments)]
fn drop_ast_meta_hit(
    runner: &Runner,
    store: &mut RunStore,
    bug_id: &str,
    fp: &str,
    camp_label: &str,
    hit: &AstMetaHit,
    modes: &[OracleMode],
    max_reduce_calls: usize,
    no_reduce: bool,
) -> Result<()> {
    let base_mode = select_base_exec_mode(modes);
    let do_reduce = !no_reduce && max_reduce_calls > 0;

    if hit.transform == MetaTransform::M7TwoPackageSplit {
        let orig_split = hit
            .two_pkg
            .as_ref()
            .map(format_two_pkg_source)
            .unwrap_or_else(|| format_two_pkg_source(&build_two_package_split(&hit.orig)));
        let orig_lines = orig_split.lines().count();
        let m7_modes = two_pkg_exec_modes(modes);

        let (reduced_orig, reduce_stats) = if do_reduce {
            let target_kind = hit.kind.clone();
            match reduce_metamorphic_with_artifact(
                &hit.orig,
                max_reduce_calls,
                |cand| Some(build_two_package_split(cand)),
                |cand, split| {
                    verify_two_pkg_trigger(runner, cand, split, &m7_modes, base_mode, &target_kind)
                },
            ) {
                Ok(red) => (
                    red.program.unwrap_or_else(|| hit.orig.clone()),
                    Some(serde_json::to_value(&red.stats)?),
                ),
                Err(err) => {
                    eprintln!("[meta] M7 reducer error on {bug_id}: {err}");
                    (hit.orig.clone(), None)
                }
            }
        } else {
            (hit.orig.clone(), None)
        };

        let final_split = build_two_package_split(&reduced_orig);
        let final_src = format_two_pkg_source(&final_split);
        let reduced_lines = final_src.lines().count();

        let entry = store.drop_blood_finding(
            bug_id,
            fp,
            hit.seed,
            camp_label,
            hit.kind.clone(),
            &hit.sig,
            &hit.tags,
            &hit.outcomes,
            &final_src,
            Some(reduced_orig.render_standalone()),
            Some(reduced_orig),
            orig_lines,
            reduced_lines,
            Some(serde_json::json!({
                "transform": hit.transform.name(),
                "lib_name": final_split.lib_name,
                "lib_source": final_split.lib_source,
                "app_name": final_split.app_name,
                "app_source": final_split.app_source,
                "reduce_stats": reduce_stats,
            })),
        )?;
        eprintln!(
            "[HIT-META] {} ({}) seed={} kind={:?} sig={} lines={}->{} -> {}",
            entry.bug_id,
            hit.transform.name(),
            entry.seed,
            entry.kind,
            entry.signature,
            entry.original_lines,
            entry.reduced_lines,
            entry.primary_file
        );
        return Ok(());
    }

    // M1..M6 single-package transform: automatically run `bs_reduce::reduce_metamorphic`!
    let xf = hit.transform;
    let orig_mut_src = hit
        .mutated
        .as_ref()
        .map(Program::render_standalone)
        .unwrap_or_else(|| hit.orig.render_standalone());
    let orig_lines = orig_mut_src.lines().count();

    let (reduced_orig, reduced_mut, reduce_stats) = if do_reduce {
        let target_kind = hit.kind.clone();
        match reduce_metamorphic(
            &hit.orig,
            max_reduce_calls,
            |cand| apply_ast_transform(cand, xf),
            |cand, mutated| {
                verify_single_pkg_trigger(runner, cand, mutated, modes, base_mode, &target_kind)
            },
        ) {
            Ok(red) => {
                let ro = red.program.unwrap_or_else(|| hit.orig.clone());
                let rm = apply_ast_transform(&ro, xf)
                    .or_else(|| hit.mutated.clone())
                    .unwrap_or_else(|| ro.clone());
                (ro, rm, Some(serde_json::to_value(&red.stats)?))
            }
            Err(err) => {
                eprintln!("[meta] reducer error on {bug_id}: {err}");
                let rm = hit.mutated.clone().unwrap_or_else(|| hit.orig.clone());
                (hit.orig.clone(), rm, None)
            }
        }
    } else {
        let rm = hit.mutated.clone().unwrap_or_else(|| hit.orig.clone());
        (hit.orig.clone(), rm, None)
    };

    let final_src = reduced_mut.render_standalone();
    let reduced_lines = final_src.lines().count();

    let entry = store.drop_blood_finding(
        bug_id,
        fp,
        hit.seed,
        camp_label,
        hit.kind.clone(),
        &hit.sig,
        &hit.tags,
        &hit.outcomes,
        &final_src,
        Some(reduced_orig.render_standalone()),
        Some(reduced_orig),
        orig_lines,
        reduced_lines,
        Some(serde_json::json!({
            "transform": xf.name(),
            "reduce_stats": reduce_stats,
        })),
    )?;
    eprintln!(
        "[HIT-META] {} ({}) seed={} kind={:?} sig={} lines={}->{} -> {}",
        entry.bug_id,
        xf.name(),
        entry.seed,
        entry.kind,
        entry.signature,
        entry.original_lines,
        entry.reduced_lines,
        entry.primary_file
    );
    Ok(())
}

fn verify_single_pkg_trigger(
    runner: &Runner,
    cand: &Program,
    mutated: &Program,
    modes: &[OracleMode],
    base_mode: OracleMode,
    target_kind: &FindingKind,
) -> Result<bool> {
    let orig_modes = if matches!(target_kind, FindingKind::MetamorphicValueFlip) {
        vec![base_mode]
    } else {
        vec![]
    };
    let (orig_ck, orig_runs) = runner.evaluate_program(cand, &orig_modes)?;
    if !orig_ck.ok {
        return Ok(false);
    }

    match target_kind {
        FindingKind::MetamorphicCheckFlip => {
            let (mut_ck, _) = runner.evaluate_program(mutated, &[])?;
            Ok(!mut_ck.ok && !mut_ck.crashed && !mut_ck.timed_out)
        }
        FindingKind::MetamorphicValueFlip => {
            let (mut_ck, mut_runs) = runner.evaluate_program(mutated, &[base_mode])?;
            if !mut_ck.ok {
                return Ok(false);
            }
            let o0 = orig_runs
                .first()
                .map(|r| &r.outcomes[0])
                .unwrap_or(&Outcome::Missing);
            let m0 = mut_runs
                .first()
                .map(|r| &r.outcomes[0])
                .unwrap_or(&Outcome::Missing);
            Ok(o0.is_verdict() && m0.is_verdict() && o0 != m0)
        }
        _ => {
            let (mut_ck, mut_runs) = runner.evaluate_program(mutated, modes)?;
            if !mut_ck.ok {
                return Ok(match target_kind {
                    FindingKind::CompilerCrash => mut_ck.crashed,
                    FindingKind::Timeout => mut_ck.timed_out,
                    _ => false,
                });
            }
            Ok(analyze_slot(&mut_runs, 0)
                .map(|(k, _)| &k == target_kind)
                .unwrap_or(false))
        }
    }
}

fn verify_two_pkg_trigger(
    runner: &Runner,
    cand: &Program,
    split: &TwoPackageSplit,
    m7_modes: &[OracleMode],
    base_mode: OracleMode,
    target_kind: &FindingKind,
) -> Result<bool> {
    let orig_modes = if matches!(target_kind, FindingKind::MetamorphicValueFlip) {
        vec![base_mode]
    } else {
        vec![]
    };
    let (orig_ck, orig_runs) = runner.evaluate_program(cand, &orig_modes)?;
    if !orig_ck.ok {
        return Ok(false);
    }

    match target_kind {
        FindingKind::MetamorphicCheckFlip => {
            let (m7_ck, _) = evaluate_two_package_split(runner, split, &[])?;
            Ok(!m7_ck.ok && !m7_ck.crashed && !m7_ck.timed_out)
        }
        FindingKind::MetamorphicValueFlip => {
            let (m7_ck, m7_runs) = evaluate_two_package_split(runner, split, &[base_mode])?;
            if !m7_ck.ok {
                return Ok(false);
            }
            let o0 = orig_runs
                .first()
                .map(|r| &r.outcomes[0])
                .unwrap_or(&Outcome::Missing);
            let m0 = m7_runs
                .first()
                .map(|r| &r.outcomes[0])
                .unwrap_or(&Outcome::Missing);
            Ok(o0.is_verdict() && m0.is_verdict() && o0 != m0)
        }
        _ => {
            let (m7_ck, m7_runs) = evaluate_two_package_split(runner, split, m7_modes)?;
            if !m7_ck.ok {
                return Ok(match target_kind {
                    FindingKind::CompilerCrash => m7_ck.crashed,
                    FindingKind::Timeout => m7_ck.timed_out,
                    _ => false,
                });
            }
            Ok(analyze_slot(&m7_runs, 0)
                .map(|(k, _)| &k == target_kind)
                .unwrap_or(false))
        }
    }
}

fn evaluate_two_package_split(
    runner: &Runner,
    split: &TwoPackageSplit,
    exec_modes: &[OracleMode],
) -> Result<(bs_exec::CheckResult, Vec<bs_exec::ModeRun>)> {
    let tmp = runner.make_temp_dir()?;
    let ws = tmp.path().join("ws");
    let db = tmp.path().join("db");
    Runner::write_two_package_workspace(
        &ws,
        &split.lib_name,
        &split.lib_source,
        &split.app_name,
        &split.app_source,
    )?;
    let ck = runner.run_check(&ws, &db, false, runner.config().timeout_sec + 15)?;
    if !ck.ok {
        return Ok((ck, Vec::new()));
    }
    let mut runs = Vec::with_capacity(exec_modes.len());
    for &m in exec_modes {
        runs.push(runner.run_mode(&ws, &db, m, 1)?);
    }
    Ok((ck, runs))
}

fn select_base_exec_mode(modes: &[OracleMode]) -> OracleMode {
    if modes.contains(&OracleMode::Vm) {
        return OracleMode::Vm;
    }
    modes
        .iter()
        .copied()
        .find(|m| !m.is_ir_only())
        .unwrap_or(OracleMode::Vm)
}

fn two_pkg_exec_modes(modes: &[OracleMode]) -> Vec<OracleMode> {
    let exec: Vec<OracleMode> = modes.iter().copied().filter(|m| !m.is_ir_only()).collect();
    if exec.is_empty() {
        vec![OracleMode::Vm]
    } else {
        exec
    }
}

fn format_two_pkg_source(split: &TwoPackageSplit) -> String {
    format!(
        "// === [M7 Two-Package Split: lib_pkg ({})] ===\n{}\n// === [M7 Two-Package Split: app_pkg ({})] ===\n{}\n",
        split.lib_name, split.lib_source, split.app_name, split.app_source
    )
}

// =========================================================================
// Pipeline B: Real-Corpus `.blood` CST-Validated Mutation (`bs-corpus`)
// =========================================================================

struct CorpusHit {
    idx: u64,
    corpus_path: PathBuf,
    mutation: String,
    ops: Vec<String>,
    orig_source: String,
    mutated_source: String,
    kind: FindingKind,
    sig: String,
    tags: Vec<String>,
    outcomes: HashMap<String, String>,
}

struct CorpusMetaResult {
    generated: u64,
    accepted: u64,
    rejected: u64,
    crashed: u64,
    hits: Vec<CorpusHit>,
    cov_snapshots: Vec<CoverageSnapshot>,
}

fn eval_corpus_seed(
    runner: &Runner,
    idx: u64,
    base_seed: u64,
    seed: &CorpusSeed,
    donors: &DonorPool,
    modes: &[OracleMode],
) -> Result<CorpusMetaResult> {
    let mut res = CorpusMetaResult {
        generated: 1,
        accepted: 0,
        rejected: 0,
        crashed: 0,
        hits: Vec::new(),
        cov_snapshots: Vec::new(),
    };

    let orig_harnessed = ensure_standalone_test_harness(&seed.source);
    let tmp = runner.make_temp_dir()?;
    let orig_pkg = tmp.path().join("orig_pkg");
    let orig_db = tmp.path().join("orig_db");
    Runner::write_package(&orig_pkg, "bsfuzz", &orig_harnessed)?;
    let (orig_ck, orig_snap) = runner.run_check_with_coverage(
        &orig_pkg,
        &orig_db,
        false,
        runner.config().timeout_sec + 15,
    )?;
    if let Some(s) = orig_snap {
        res.cov_snapshots.push(s);
    }
    if !orig_ck.ok {
        if orig_ck.crashed {
            res.crashed += 1;
            let diag = extract_first_diag(&orig_ck.diagnostics);
            let mut outcomes = HashMap::new();
            outcomes.insert("orig:check".into(), format!("crash({diag})"));
            res.hits.push(CorpusHit {
                idx,
                corpus_path: seed.path.clone(),
                mutation: "orig".into(),
                ops: Vec::new(),
                orig_source: seed.source.clone(),
                mutated_source: orig_harnessed,
                kind: FindingKind::CompilerCrash,
                sig: format!("meta-corpus:orig_crash:{diag}"),
                tags: vec!["meta-corpus".into(), seed.name.clone()],
                outcomes,
            });
        } else {
            res.rejected += 1;
        }
        return Ok(res);
    }
    res.accepted += 1;

    let mut seen_variants = HashSet::new();
    seen_variants.insert(seed.source.clone());

    for variant_i in 0..CORPUS_MUTANTS_PER_SEED {
        let mut_seed = base_seed.wrapping_add(variant_i as u64);
        let havoc_steps = 1 + (variant_i % 3);
        let Ok(mutated) = mutate_blood_ast(&seed.source, donors, mut_seed, havoc_steps) else {
            continue;
        };
        if !mutated.valid_cst || !seen_variants.insert(mutated.source.clone()) {
            continue;
        }

        let mut_name = if mutated.ops.is_empty() {
            format!("cst_v{variant_i}")
        } else {
            mutated.ops.join("+")
        };
        let mut_harnessed = ensure_standalone_test_harness(&mutated.source);

        res.generated += 1;
        let mtmp = runner.make_temp_dir()?;
        let mpkg = mtmp.path().join("pkg");
        let mdb = mtmp.path().join("db");
        Runner::write_package(&mpkg, "bsfuzz", &mut_harnessed)?;
        let (mck, mck_snap) =
            runner.run_check_with_coverage(&mpkg, &mdb, false, runner.config().timeout_sec + 15)?;
        if let Some(s) = mck_snap {
            res.cov_snapshots.push(s);
        }

        if !mck.ok {
            let diag = extract_first_diag(&mck.diagnostics);
            if mck.crashed {
                res.crashed += 1;
                let mut outcomes = HashMap::new();
                outcomes.insert("orig:check".into(), "ok".into());
                outcomes.insert("mut:check".into(), format!("crash({diag})"));
                res.hits.push(CorpusHit {
                    idx,
                    corpus_path: seed.path.clone(),
                    mutation: mut_name.clone(),
                    ops: mutated.ops,
                    orig_source: seed.source.clone(),
                    mutated_source: mut_harnessed,
                    kind: FindingKind::CompilerCrash,
                    sig: format!("meta-corpus:{mut_name}:check_crash:{diag}"),
                    tags: vec!["meta-corpus".into(), mut_name, seed.name.clone()],
                    outcomes,
                });
            } else if mck.timed_out {
                res.crashed += 1;
                let mut outcomes = HashMap::new();
                outcomes.insert("orig:check".into(), "ok".into());
                outcomes.insert("mut:check".into(), "timeout".into());
                res.hits.push(CorpusHit {
                    idx,
                    corpus_path: seed.path.clone(),
                    mutation: mut_name.clone(),
                    ops: mutated.ops,
                    orig_source: seed.source.clone(),
                    mutated_source: mut_harnessed,
                    kind: FindingKind::Timeout,
                    sig: format!("meta-corpus:{mut_name}:check_timeout"),
                    tags: vec!["meta-corpus".into(), mut_name, seed.name.clone()],
                    outcomes,
                });
            } else {
                res.rejected += 1;
            }
            continue;
        }
        res.accepted += 1;

        if !modes.is_empty() {
            let mut runs = Vec::with_capacity(modes.len());
            for (mi, &m) in modes.iter().enumerate() {
                if mi == 0 {
                    let (run, snap) = runner.run_mode_with_coverage(&mpkg, &mdb, m, 1)?;
                    if let Some(s) = snap {
                        res.cov_snapshots.push(s);
                    }
                    runs.push(run);
                } else {
                    runs.push(runner.run_mode(&mpkg, &mdb, m, 1)?);
                }
            }
            if let Some((kind, sig)) = analyze_corpus_runs(&runs) {
                res.hits.push(CorpusHit {
                    idx,
                    corpus_path: seed.path.clone(),
                    mutation: mut_name.clone(),
                    ops: mutated.ops,
                    orig_source: seed.source.clone(),
                    mutated_source: mut_harnessed,
                    kind,
                    sig: format!("meta-corpus:{mut_name}:{sig}"),
                    tags: vec!["meta-corpus".into(), mut_name, seed.name.clone()],
                    outcomes: summarize_slot_outcomes(&runs, 0),
                });
            }
        }
    }

    Ok(res)
}

fn verify_meta_corpus_repro(
    runner: &Runner,
    candidate: &str,
    modes: &[OracleMode],
    target_kind: &FindingKind,
    target_is_check: bool,
) -> Result<bool> {
    let harnessed = ensure_standalone_test_harness(candidate);
    let tmp = runner.make_temp_dir()?;
    let pkg = tmp.path().join("pkg");
    let db = tmp.path().join("db");
    Runner::write_package(&pkg, "bsfuzz", &harnessed)?;
    let ck = runner.run_check(&pkg, &db, false, runner.config().timeout_sec + 15)?;
    if !ck.ok {
        return Ok(match target_kind {
            FindingKind::CompilerCrash => ck.crashed,
            FindingKind::Timeout => ck.timed_out,
            _ => false,
        });
    }
    if target_is_check {
        return Ok(false);
    }
    let mut runs = Vec::with_capacity(modes.len());
    for &m in modes {
        runs.push(runner.run_mode(&pkg, &db, m, 1)?);
    }
    Ok(analyze_corpus_runs(&runs).is_some_and(|(k, _)| &k == target_kind))
}
