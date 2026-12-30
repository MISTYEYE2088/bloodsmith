//! Metamorphic Frontend/Ownership Oracle & Real-Corpus Mutator Runner (`bloodsmith hunt-meta`).
//!
//! For each seed:
//! 1. Generates a baseline typed `Program` (rotating `ortho-ast`, `csmith`, `own-ast`) and checks
//!    baseline `blood check` + `vm` checksum (and optionally `llvm-ir`/`wasm32`).
//! 2. Applies all 6 single-package equivalence-preserving AST transforms (`M1..M6`) PLUS
//!    2-package workspace split (`M7_TwoPackageSplit` — `#12558` surface!).
//! 3. Flags:
//!    - `CompilerCrash` if baseline or any variant crashes `blood check` / codegen
//!    - `MetamorphicCheckFlip` if baseline `P` PASSED `blood check`, yet equivalence-preserving `P'`
//!      was REJECTED by `blood check` (`#12346`, `#12350`, `#12467`, `#12532`, `#12558`!)
//!    - `MetamorphicValueFlip` if both `P` and `P'` pass check, yet produce different checksums!
//!    - `InvalidLlvmIr` / `BackendMismatch` if any configured oracle mode catches a fault.
//! 4. Optionally ALSO mutates real `.blood` corpus files from `--corpus-dir` (`C1..C3`), catching
//!    metamorphic check flips, crashes, and IR verification failures on real idiomatic Blood code!

use crate::io::RunStore;
use anyhow::Result;
use bs_ast::Program;
use bs_exec::{analyze_slot, FindingKind, OracleMode, Outcome, Runner, RunnerConfig};
use bs_gen::{
    csmith_ast::generate_csmith_program,
    ctx::GenConfig,
    metamorphic::{
        apply_ast_transform, build_two_package_split, load_corpus_seeds, mutate_corpus_source,
        ALL_SINGLE_PKG_TRANSFORMS,
    },
    ortho_ast::generate_ortho_ast_program,
    own_ast::generate_own_ast_program,
};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Instant;
use tempfile::TempDir;

#[allow(clippy::too_many_arguments)]
pub fn run_hunt_meta(
    compiler: PathBuf,
    std_store: Option<PathBuf>,
    blood_cc: Option<PathBuf>,
    seed: u64,
    count: u64,
    source_kind: &str,
    corpus_dirs: Vec<PathBuf>,
    max_corpus: usize,
    workers: usize,
    modes: &[OracleMode],
    enable_two_pkg: bool,
    timeout: u64,
    blood_jobs: usize,
    out_dir: PathBuf,
    resume: bool,
) -> Result<()> {
    let runner = Runner::new(RunnerConfig {
        compiler: compiler.clone(),
        std_store,
        blood_cc,
        timeout_sec: timeout,
        jobs: blood_jobs,
    });

    let store = Mutex::new(RunStore::open(
        &out_dir,
        &compiler,
        seed,
        resume,
        serde_json::json!({
            "mode": "hunt-meta",
            "source_kind": source_kind,
            "count": count,
            "corpus_dirs": corpus_dirs.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
            "enable_two_pkg": enable_two_pkg,
            "modes": modes.iter().map(|m| m.name()).collect::<Vec<_>>(),
        }),
    )?);

    let start_seed = if resume {
        store.lock().unwrap().state.next_seed
    } else {
        seed
    };

    let t0 = Instant::now();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers.max(1))
        .build()?;

    // Phase 1: Typed-AST Metamorphic Fuzzing (`M1..M6` + `M7_TwoPackageSplit`)
    if count > 0 {
        let seeds: Vec<u64> = (0..count).map(|i| start_seed.wrapping_add(i)).collect();
        pool.install(|| -> Result<()> {
            seeds.par_iter().try_for_each(|&s| -> Result<()> {
                let base = build_meta_base_program(source_kind, s);
                eval_ast_metamorphic_seed(&runner, &base, modes, enable_two_pkg, &store)
            })
        })?;
        let mut g = store.lock().unwrap();
        g.state.next_seed = start_seed.wrapping_add(count);
        g.save_checkpoint(t0.elapsed().as_millis())?;
    }

    // Phase 2: Real-Corpus `.blood` Metamorphic Seed Fuzzing (`C1..C3` + multi-oracle)
    if !corpus_dirs.is_empty() {
        let corpus_seeds = load_corpus_seeds(&corpus_dirs, max_corpus);
        eprintln!(
            "[hunt-meta] loaded {} real-corpus .blood seeds from {} dir(s)",
            corpus_seeds.len(),
            corpus_dirs.len()
        );
        pool.install(|| -> Result<()> {
            corpus_seeds
                .par_iter()
                .enumerate()
                .try_for_each(|(idx, cs)| -> Result<()> {
                    eval_corpus_seed(&runner, idx as u64, &cs.label, &cs.source, modes, &store)
                })
        })?;
        store.lock().unwrap().save_checkpoint(t0.elapsed().as_millis())?;
    }

    let g = store.lock().unwrap();
    let mut snap = g.state.clone();
    snap.elapsed_ms_total += t0.elapsed().as_millis();
    eprintln!(
        "[hunt-meta] done in {:.1}s | gen={} accepted={} | unique_hits={}",
        t0.elapsed().as_secs_f64(),
        snap.total_generated,
        snap.total_accepted,
        snap.findings_unique
    );
    println!("{}", serde_json::to_string_pretty(&g.build_summary_json(&snap))?);
    Ok(())
}

fn build_meta_base_program(source_kind: &str, seed: u64) -> Program {
    match source_kind {
        "ortho-ast" | "ortho" => generate_ortho_ast_program(seed),
        "csmith" => generate_csmith_program(seed, &GenConfig::default()),
        "own-ast" => generate_own_ast_program(seed),
        _ => match seed % 3 {
            0 => generate_ortho_ast_program(seed),
            1 => generate_csmith_program(seed, &GenConfig::default()),
            _ => generate_own_ast_program(seed),
        },
    }
}

fn record_check_stats(store: &Mutex<RunStore>, camp: &str, ck: &bs_exec::CheckResult) {
    let mut g = store.lock().unwrap();
    g.state.total_generated += 1;
    if ck.crashed {
        g.state.total_crashed += 1;
    } else if ck.ok {
        g.state.total_accepted += 1;
    } else {
        g.state.total_rejected += 1;
    }
    let ce = g.state.per_campaign.entry(camp.to_string()).or_default();
    ce.generated += 1;
    if ck.crashed {
        ce.check_crashed += 1;
    } else if ck.ok {
        ce.check_accepted += 1;
    } else {
        ce.check_rejected += 1;
    }
}

fn eval_ast_metamorphic_seed(
    runner: &Runner,
    base: &Program,
    modes: &[OracleMode],
    enable_two_pkg: bool,
    store: &Mutex<RunStore>,
) -> Result<()> {
    let base_src = base.render_standalone();
    let (base_ck, base_runs) = runner.evaluate_single(&base_src, modes)?;

    record_check_stats(store, "meta-base", &base_ck);

    if base_ck.crashed {
        drop_meta_hit(
            store,
            base.seed,
            "meta-base",
            FindingKind::CompilerCrash,
            &format!(
                "base_check_crash:{}",
                base_ck.diagnostics.first().cloned().unwrap_or_default()
            ),
            &base.tags,
            HashMap::from([("base_check".into(), format!("{:?}", base_ck.diagnostics))]),
            &base_src,
            None,
            Some(base.clone()),
            None,
        )?;
        return Ok(());
    }
    if !base_ck.ok {
        return Ok(());
    }

    // Check if baseline itself already exposes a backend mismatch or invalid LLVM IR!
    if let Some((kind, sig)) = analyze_slot(&base_runs, 0) {
        let mut outs = HashMap::new();
        for r in &base_runs {
            outs.insert(r.mode.name().to_string(), r.outcomes[0].summary());
        }
        drop_meta_hit(
            store,
            base.seed,
            "meta-base",
            kind,
            &sig,
            &base.tags,
            outs,
            &base_src,
            None,
            Some(base.clone()),
            None,
        )?;
        return Ok(());
    }

    // Extract baseline canonical value (from first non-IR execution mode, typically `vm`).
    let base_val = base_runs
        .iter()
        .find(|r| !r.mode.is_ir_only())
        .map(|r| r.outcomes[0].clone());

    // Run M1..M6 single-package metamorphic transforms!
    for &xf in ALL_SINGLE_PKG_TRANSFORMS {
        let Some(mutated) = apply_ast_transform(base, xf) else {
            continue;
        };
        let mut_src = mutated.render_standalone();
        let (ck, runs) = runner.evaluate_single(&mut_src, modes)?;
        let camp = format!("meta-{}", xf.name());
        record_check_stats(store, &camp, &ck);

        if ck.crashed {
            drop_meta_hit(
                store,
                base.seed,
                &camp,
                FindingKind::CompilerCrash,
                &format!(
                    "meta_crash:{}:{}",
                    xf.name(),
                    ck.diagnostics.first().cloned().unwrap_or_default()
                ),
                &mutated.tags.clone(),
                HashMap::from([("check_crash".into(), format!("{:?}", ck.diagnostics))]),
                &mut_src,
                Some(base_src.clone()),
                Some(mutated),
                None,
            )?;
            continue;
        }

        // KEY METAMORPHIC ORACLE 1: Valid `P` passed `blood check`, but equivalence-preserving `P'` was REJECTED!
        if !ck.ok {
            let first_diag = ck.diagnostics.first().cloned().unwrap_or_else(|| "rejected".into());
            let sig = format!(
                "meta_check_flip:{}:{}",
                xf.name(),
                first_diag.chars().take(90).collect::<String>()
            );
            drop_meta_hit(
                store,
                base.seed,
                &camp,
                FindingKind::MetamorphicCheckFlip,
                &sig,
                &mutated.tags.clone(),
                HashMap::from([
                    ("base_check".into(), "ok".into()),
                    ("mutated_check".into(), first_diag),
                ]),
                &mut_src,
                Some(base_src.clone()),
                Some(mutated),
                Some(serde_json::json!({ "diagnostics": ck.diagnostics })),
            )?;
            continue;
        }

        // Check multi-oracle soundness / IR verification / backend mismatch on `P'`
        if let Some((kind, sig)) = analyze_slot(&runs, 0) {
            let mut outs = HashMap::new();
            for r in &runs {
                outs.insert(r.mode.name().to_string(), r.outcomes[0].summary());
            }
            drop_meta_hit(
                store,
                base.seed,
                &camp,
                kind,
                &format!("meta_{}:{}", xf.name(), sig),
                &mutated.tags.clone(),
                outs,
                &mut_src,
                Some(base_src.clone()),
                Some(mutated),
                None,
            )?;
            continue;
        }

        // KEY METAMORPHIC ORACLE 2: `P` and `P'` both checked cleanly, but produced DIFFERENT checksums!
        let mut_val = runs
            .iter()
            .find(|r| !r.mode.is_ir_only())
            .map(|r| r.outcomes[0].clone());
        if let (Some(bv), Some(mv)) = (&base_val, &mut_val) {
            if bv != mv {
                let sig = format!(
                    "meta_value_flip:{}:{}_vs_{}",
                    xf.name(),
                    bv.tag(),
                    mv.tag()
                );
                drop_meta_hit(
                    store,
                    base.seed,
                    &camp,
                    FindingKind::MetamorphicValueFlip,
                    &sig,
                    &mutated.tags.clone(),
                    HashMap::from([
                        ("base_outcome".into(), bv.summary()),
                        ("mutated_outcome".into(), mv.summary()),
                    ]),
                    &mut_src,
                    Some(base_src.clone()),
                    Some(mutated),
                    None,
                )?;
            }
        }
    }

    // Run M7: 2-Package Workspace Split (`bslib` + `bsapp`) — targets `#12558`!
    if enable_two_pkg {
        let split = build_two_package_split(base);
        let tmp = TempDir::new()?;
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
        let camp = "meta-m7-two-package-split";
        record_check_stats(store, camp, &ck);

        let combined_src = format!(
            "// === lib_pkg/src/main.blood (package bslib) ===\n{}\n\n// === app_pkg/src/main.blood (package bsapp) ===\n{}\n",
            split.lib_source, split.app_source
        );
        if ck.crashed {
            drop_meta_hit(
                store,
                base.seed,
                camp,
                FindingKind::CompilerCrash,
                &format!(
                    "m7_ws_crash:{}",
                    ck.diagnostics.first().cloned().unwrap_or_default()
                ),
                &["m7-two-package-split".into()],
                HashMap::from([("ws_check".into(), format!("{:?}", ck.diagnostics))]),
                &combined_src,
                Some(base_src),
                None,
                None,
            )?;
        } else if !ck.ok {
            let first_diag = ck.diagnostics.first().cloned().unwrap_or_else(|| "rejected".into());
            let sig = format!(
                "meta_check_flip:m7-two-package-split:{}",
                first_diag.chars().take(90).collect::<String>()
            );
            drop_meta_hit(
                store,
                base.seed,
                camp,
                FindingKind::MetamorphicCheckFlip,
                &sig,
                &["m7-two-package-split".into()],
                HashMap::from([
                    ("single_pkg_check".into(), "ok".into()),
                    ("two_pkg_check".into(), first_diag),
                ]),
                &combined_src,
                Some(base_src),
                None,
                Some(serde_json::json!({ "diagnostics": ck.diagnostics })),
            )?;
        } else if let Some(ref bv) = base_val {
            // Run `bsapp` in VM and verify exact checksum parity across package boundary!
            let vm_run = runner.run_mode(&ws, &db, OracleMode::Vm, 1)?;
            let ws_val = &vm_run.outcomes[0];
            if !matches!(ws_val, Outcome::Missing) && ws_val != bv {
                let sig = format!(
                    "meta_value_flip:m7-two-package-split:{}_vs_{}",
                    bv.tag(),
                    ws_val.tag()
                );
                drop_meta_hit(
                    store,
                    base.seed,
                    camp,
                    FindingKind::MetamorphicValueFlip,
                    &sig,
                    &["m7-two-package-split".into()],
                    HashMap::from([
                        ("single_pkg_vm".into(), bv.summary()),
                        ("two_pkg_vm".into(), ws_val.summary()),
                    ]),
                    &combined_src,
                    Some(base_src),
                    None,
                    None,
                )?;
            }
        }
    }

    Ok(())
}

fn eval_corpus_seed(
    runner: &Runner,
    idx: u64,
    label: &str,
    src: &str,
    modes: &[OracleMode],
    store: &Mutex<RunStore>,
) -> Result<()> {
    let tmp = TempDir::new()?;
    let pkg = tmp.path().join("pkg");
    let db = tmp.path().join("db");
    Runner::write_package(&pkg, "bscorpus", src)?;
    let base_ck = runner.run_check(&pkg, &db, false, runner.config().timeout_sec + 10)?;

    if base_ck.crashed {
        drop_meta_hit(
            store,
            idx,
            "corpus-base",
            FindingKind::CompilerCrash,
            &format!("corpus_crash:{label}"),
            &["corpus".into(), label.into()],
            HashMap::from([("check".into(), format!("{:?}", base_ck.diagnostics))]),
            src,
            None,
            None,
            None,
        )?;
        return Ok(());
    }
    if !base_ck.ok {
        // Real corpus file may depend on workspace packages outside std; skip cleanly.
        return Ok(());
    }

    // Run IR verification / wasm32 on the real corpus file if requested!
    let ir_modes: Vec<OracleMode> = modes.iter().copied().filter(|m| m.is_ir_only()).collect();
    if !ir_modes.is_empty() && src.contains("fn main(") {
        let mut ir_runs = Vec::new();
        for m in &ir_modes {
            ir_runs.push(runner.run_mode(&pkg, &db, *m, 1)?);
        }
        if let Some((kind, sig)) = analyze_slot(&ir_runs, 0) {
            let mut outs = HashMap::new();
            for r in &ir_runs {
                outs.insert(r.mode.name().to_string(), r.outcomes[0].summary());
            }
            drop_meta_hit(
                store,
                idx,
                "corpus-ir",
                kind,
                &format!("corpus:{label}:{sig}"),
                &["corpus".into(), label.into()],
                outs,
                src,
                None,
                None,
                None,
            )?;
        }
    }

    // Apply C1..C3 equivalence-preserving source mutations and check for check-accept -> reject flips!
    for (mname, msrc) in mutate_corpus_source(src) {
        let mtmp = TempDir::new()?;
        let mpkg = mtmp.path().join("pkg");
        let mdb = mtmp.path().join("db");
        Runner::write_package(&mpkg, "bscorpus", &msrc)?;
        let mck = runner.run_check(&mpkg, &mdb, false, runner.config().timeout_sec + 10)?;
        let camp = format!("corpus-{mname}");
        record_check_stats(store, &camp, &mck);
        if mck.crashed {
            drop_meta_hit(
                store,
                idx,
                &camp,
                FindingKind::CompilerCrash,
                &format!("corpus_mut_crash:{mname}:{label}"),
                &["corpus".into(), label.into(), mname],
                HashMap::from([("check".into(), format!("{:?}", mck.diagnostics))]),
                &msrc,
                Some(src.to_string()),
                None,
                None,
            )?;
        } else if !mck.ok {
            let diag = mck.diagnostics.first().cloned().unwrap_or_else(|| "rejected".into());
            let sig = format!(
                "corpus_check_flip:{mname}:{label}:{}",
                diag.chars().take(80).collect::<String>()
            );
            drop_meta_hit(
                store,
                idx,
                &camp,
                FindingKind::MetamorphicCheckFlip,
                &sig,
                &["corpus".into(), label.into(), mname],
                HashMap::from([
                    ("base_check".into(), "ok".into()),
                    ("mutated_check".into(), diag),
                ]),
                &msrc,
                Some(src.to_string()),
                None,
                Some(serde_json::json!({ "diagnostics": mck.diagnostics })),
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn drop_meta_hit(
    store: &Mutex<RunStore>,
    seed: u64,
    campaign: &str,
    kind: FindingKind,
    sig: &str,
    tags: &[String],
    outcomes: HashMap<String, String>,
    source: &str,
    orig_source: Option<String>,
    program: Option<Program>,
    extra: Option<serde_json::Value>,
) -> Result<()> {
    let mut g = store.lock().unwrap();
    let Some((bug_id, fp)) = g.register_hit_fingerprint(campaign, &kind, sig, tags) else {
        return Ok(());
    };
    let lines = source.lines().count();
    let entry = g.drop_blood_finding(
        &bug_id,
        &fp,
        seed,
        campaign,
        kind,
        sig,
        tags,
        &outcomes,
        source,
        orig_source,
        program,
        lines,
        lines,
        extra,
    )?;
    eprintln!(
        "[HIT-META] {} ({}) seed={} kind={:?} -> {}",
        entry.bug_id, campaign, seed, entry.kind, entry.primary_file
    );
    Ok(())
}
