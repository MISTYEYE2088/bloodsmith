//! Unified resumable multi-weapon marathon orchestrator (`bloodsmith marathon`).
//!
//! Cycles single-file `synth` + `adversarial` differential campaigns alongside periodic
//! native concurrency, Profiled EMI, Metamorphic `M1..M7` (with automatic reduction),
//! 4-file AST incremental warm-vs-cold, and optional complexity-blowup waves.

use crate::blowup;
use crate::cli::{
    parse_campaigns, parse_modes, MarathonArgs, MarathonFileConfig, MetaSource, StringOrList,
    ToolchainArgs,
};
use crate::hunt_cmd::{run_emi_wave, run_hunt_wave, run_inc_wave};
use crate::io::RunStore;
use crate::meta_cmd::run_meta_wave;
use crate::toolchain_cmd::resolve_runner_config;
use anyhow::Result;
use bs_exec::{OracleMode, Runner};
use bs_gen::Campaign;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const DEFAULT_MARATHON_CAMPAIGNS: &str =
    "synth-full,synth-prover,synth-generics,synth-ownership,adversarial";
pub const DEFAULT_MARATHON_MODES: &str = "vm,llvm-dev,llvm-rel,x64,llvm-ir";
pub const DEFAULT_MARATHON_NATIVE_MODES: &str = "llvm-dev,llvm-rel,x64,asan-dev,llvm-ir";
pub const DEFAULT_MARATHON_META_MODES: &str = "vm,llvm-ir,wasm32";
pub const DEFAULT_MARATHON_INC_MODES: &str = "vm,llvm-dev,x64";

/// Fully merged and validated marathon runtime configuration.
#[derive(Debug, Clone)]
pub struct ResolvedMarathonConfig {
    pub tc: ToolchainArgs,
    pub start_seed: u64,
    pub duration_sec: Option<u64>,
    pub count: Option<usize>,
    pub campaigns: Vec<Campaign>,
    pub modes: Vec<OracleMode>,
    pub native_modes: Vec<OracleMode>,
    pub meta_modes: Vec<OracleMode>,
    pub inc_modes: Vec<OracleMode>,
    pub round_size: usize,
    pub batch: usize,
    pub workers: usize,
    pub conc_every: usize,
    pub emi_every: usize,
    pub emi_variants: usize,
    pub meta_every: usize,
    pub inc_every: usize,
    pub inc_edits: usize,
    pub inc_dev_run: bool,
    pub run_blowup: bool,
    pub timeout: u64,
    pub jobs: usize,
    pub max_reduce_calls: usize,
    pub no_reduce: bool,
    pub out: PathBuf,
    pub resume: bool,
}

impl ResolvedMarathonConfig {
    /// Merge built-in defaults, optional `--config <json>`, and explicit CLI flags
    /// (`explicit CLI > JSON config > built-in defaults`).
    pub fn resolve(args: &MarathonArgs) -> Result<Self> {
        let file = match &args.config {
            Some(path) => MarathonFileConfig::load(path)?,
            None => MarathonFileConfig::default(),
        };

        let compiler = if args.tc.compiler != Path::new("blood") {
            args.tc.compiler.clone()
        } else {
            file.compiler
                .unwrap_or_else(|| PathBuf::from("blood"))
        };
        let tc = ToolchainArgs {
            compiler,
            std_store: args.tc.std_store.clone().or(file.std_store),
            blood_cc: args.tc.blood_cc.clone().or(file.blood_cc),
            toolchain: args.tc.toolchain.clone().or(file.toolchain),
            work_root: args.tc.work_root.clone().or(file.work_root),
        };

        let start_seed = args.start_seed.or(file.start_seed).unwrap_or(1);
        let count = args.count.or(file.count);
        let duration_sec = match (args.duration.or(file.duration), count) {
            (Some(d), _) => Some(d),
            (None, Some(_)) => None,
            (None, None) => Some(3600),
        };

        let campaigns_csv = args
            .campaigns
            .clone()
            .or_else(|| file.campaigns.map(StringOrList::into_csv))
            .unwrap_or_else(|| DEFAULT_MARATHON_CAMPAIGNS.to_string());
        let modes_csv = args
            .modes
            .clone()
            .or_else(|| file.modes.map(StringOrList::into_csv))
            .unwrap_or_else(|| DEFAULT_MARATHON_MODES.to_string());
        let native_modes_csv = args
            .native_modes
            .clone()
            .or_else(|| file.native_modes.map(StringOrList::into_csv))
            .unwrap_or_else(|| DEFAULT_MARATHON_NATIVE_MODES.to_string());
        let meta_modes_csv = args
            .meta_modes
            .clone()
            .or_else(|| file.meta_modes.map(StringOrList::into_csv))
            .unwrap_or_else(|| DEFAULT_MARATHON_META_MODES.to_string());
        let inc_modes_csv = args
            .inc_modes
            .clone()
            .or_else(|| file.inc_modes.map(StringOrList::into_csv))
            .unwrap_or_else(|| DEFAULT_MARATHON_INC_MODES.to_string());

        Ok(Self {
            tc,
            start_seed,
            duration_sec,
            count,
            campaigns: parse_campaigns(&campaigns_csv)?,
            modes: parse_modes(&modes_csv)?,
            native_modes: parse_modes(&native_modes_csv)?,
            meta_modes: parse_modes(&meta_modes_csv)?,
            inc_modes: parse_modes(&inc_modes_csv)?,
            round_size: args.round_size.or(file.round_size).unwrap_or(32).max(1),
            batch: args.batch.or(file.batch).unwrap_or(8).max(1),
            workers: args.workers.or(file.workers).unwrap_or(4).max(1),
            conc_every: args.conc_every.or(file.conc_every).unwrap_or(3),
            emi_every: args.emi_every.or(file.emi_every).unwrap_or(3),
            emi_variants: args.emi_variants.or(file.emi_variants).unwrap_or(2).max(1),
            meta_every: args.meta_every.or(file.meta_every).unwrap_or(4),
            inc_every: args.inc_every.or(file.inc_every).unwrap_or(4),
            inc_edits: args.inc_edits.or(file.inc_edits).unwrap_or(8).max(1),
            inc_dev_run: args.inc_dev_run || file.inc_dev_run.unwrap_or(false),
            run_blowup: args.run_blowup || file.run_blowup.unwrap_or(false),
            timeout: args.timeout.or(file.timeout).unwrap_or(20).max(1),
            jobs: args.jobs.or(file.jobs).unwrap_or(2).max(1),
            max_reduce_calls: args.max_reduce_calls.or(file.max_reduce_calls).unwrap_or(80),
            no_reduce: args.no_reduce || file.no_reduce.unwrap_or(false),
            out: args
                .out
                .clone()
                .or(file.out)
                .unwrap_or_else(|| PathBuf::from("out/marathon")),
            resume: args.resume || file.resume.unwrap_or(false),
        })
    }

    fn to_config_json(&self) -> serde_json::Value {
        serde_json::json!({
            "mode": "marathon",
            "start_seed": self.start_seed,
            "duration_sec": self.duration_sec,
            "count": self.count,
            "campaigns": self.campaigns.iter().map(|c| c.name()).collect::<Vec<_>>(),
            "modes": self.modes.iter().map(|m| m.name()).collect::<Vec<_>>(),
            "native_modes": self.native_modes.iter().map(|m| m.name()).collect::<Vec<_>>(),
            "meta_modes": self.meta_modes.iter().map(|m| m.name()).collect::<Vec<_>>(),
            "inc_modes": self.inc_modes.iter().map(|m| m.name()).collect::<Vec<_>>(),
            "round_size": self.round_size,
            "batch": self.batch,
            "workers": self.workers,
            "conc_every": self.conc_every,
            "emi_every": self.emi_every,
            "emi_variants": self.emi_variants,
            "meta_every": self.meta_every,
            "inc_every": self.inc_every,
            "inc_edits": self.inc_edits,
            "inc_dev_run": self.inc_dev_run,
            "run_blowup": self.run_blowup,
            "timeout": self.timeout,
            "jobs": self.jobs,
            "max_reduce_calls": self.max_reduce_calls,
            "no_reduce": self.no_reduce,
        })
    }
}

/// Run the unified resumable multi-weapon marathon session.
pub fn run_marathon(args: MarathonArgs) -> Result<()> {
    let cfg = ResolvedMarathonConfig::resolve(&args)?;
    let runner_cfg = resolve_runner_config(&cfg.tc, cfg.timeout, cfg.jobs)?;
    let compiler = runner_cfg.compiler.clone();

    let mut store = RunStore::open(
        &cfg.out,
        &compiler,
        cfg.start_seed,
        cfg.resume,
        cfg.to_config_json(),
    )?;

    let session_start = Instant::now();

    // Optional one-shot complexity blowup scan into `<out>/blowup/`.
    if cfg.run_blowup {
        let blowup_dir = cfg.out.join("blowup");
        let already_ran = cfg.resume && blowup_dir.join("summary.json").is_file();
        if !already_ran {
            eprintln!("[marathon] running initial complexity blowup scan -> {}", blowup_dir.display());
            let mut bcfg = runner_cfg.clone();
            bcfg.timeout_sec = bcfg.timeout_sec.max(30);
            let reports = blowup::run_hunt_blowup(bcfg, None, false, 2048, 15_000, blowup_dir)?;
            let flagged = reports.iter().filter(|r| r.flagged).count();
            store.append_event(&serde_json::json!({
                "event": "blowup_wave",
                "families": reports.len(),
                "flagged": flagged,
            }))?;
            store.save_checkpoint(0)?;
        }
    }

    let runner = Runner::new(runner_cfg);
    let mut session_seeds: usize = 0;
    let mut round: usize = 0;

    let remaining_budget = |used: usize| -> usize {
        match cfg.count {
            Some(cap) => cap.saturating_sub(used),
            None => usize::MAX,
        }
    };
    let budget_active = |used: usize| -> bool {
        let time_ok = cfg
            .duration_sec
            .is_none_or(|d| session_start.elapsed().as_secs() < d);
        let count_ok = remaining_budget(used) > 0;
        time_ok && count_ok
    };

    while budget_active(session_seeds) {
        round += 1;
        let camp = cfg.campaigns[(round - 1) % cfg.campaigns.len()];
        let camp_modes = if camp.requires_native() {
            &cfg.native_modes
        } else {
            &cfg.modes
        };

        // 1. Primary single-file campaign rotation wave.
        let n_primary = cfg.round_size.min(remaining_budget(session_seeds));
        if n_primary > 0 {
            let seed0 = store.state.next_seed;
            eprintln!(
                "[marathon] round={round} wave=campaign({}) seed={seed0} count={n_primary}",
                camp.name()
            );
            let wm = run_hunt_wave(
                &runner,
                &mut store,
                camp,
                seed0,
                n_primary,
                cfg.batch,
                cfg.workers,
                camp_modes,
                cfg.max_reduce_calls,
                cfg.no_reduce,
            )?;
            session_seeds += n_primary;
            store.append_event(&serde_json::json!({
                "event": "marathon_round",
                "round": round,
                "wave": camp.name(),
                "metrics": wm,
            }))?;
            store.save_checkpoint(0)?;
        }

        // 2. Periodic native concurrency wave (`SynthConcurrency` on `native_modes`).
        if cfg.conc_every > 0
            && round.is_multiple_of(cfg.conc_every)
            && budget_active(session_seeds)
        {
            let n_conc = (cfg.round_size / 2)
                .max(4)
                .min(remaining_budget(session_seeds));
            let seed0 = store.state.next_seed;
            eprintln!(
                "[marathon] round={round} wave=synth-concurrency seed={seed0} count={n_conc}"
            );
            let wm = run_hunt_wave(
                &runner,
                &mut store,
                Campaign::SynthConcurrency,
                seed0,
                n_conc,
                cfg.batch.clamp(1, 4),
                cfg.workers,
                &cfg.native_modes,
                cfg.max_reduce_calls,
                cfg.no_reduce,
            )?;
            session_seeds += n_conc;
            store.append_event(&serde_json::json!({
                "event": "marathon_round",
                "round": round,
                "wave": "synth-concurrency",
                "metrics": wm,
            }))?;
            store.save_checkpoint(0)?;
        }

        // 3. Periodic Profiled EMI wave on unified `synth`.
        if cfg.emi_every > 0
            && round.is_multiple_of(cfg.emi_every)
            && budget_active(session_seeds)
        {
            let n_emi = (cfg.round_size / 4)
                .max(4)
                .min(remaining_budget(session_seeds));
            let seed0 = store.state.next_seed;
            eprintln!(
                "[marathon] round={round} wave=emi seed={seed0} count={n_emi} variants={}",
                cfg.emi_variants
            );
            let wm = run_emi_wave(
                &runner,
                &mut store,
                seed0,
                n_emi,
                cfg.emi_variants,
                cfg.workers,
                &cfg.modes,
                cfg.max_reduce_calls,
                cfg.no_reduce,
            )?;
            session_seeds += n_emi;
            store.append_event(&serde_json::json!({
                "event": "marathon_round",
                "round": round,
                "wave": "emi",
                "metrics": wm,
            }))?;
            store.save_checkpoint(0)?;
        }

        // 4. Periodic Metamorphic M1..M7 wave (with automatic metamorphic reduction).
        if cfg.meta_every > 0
            && round.is_multiple_of(cfg.meta_every)
            && budget_active(session_seeds)
        {
            let n_meta = (cfg.round_size / 4)
                .max(4)
                .min(remaining_budget(session_seeds));
            let seed0 = store.state.next_seed;
            eprintln!("[marathon] round={round} wave=meta seed={seed0} count={n_meta}");
            let wm = run_meta_wave(
                &runner,
                &mut store,
                MetaSource::Mixed,
                seed0,
                n_meta,
                cfg.workers,
                &cfg.meta_modes,
                true,
                &[],
                0,
                cfg.max_reduce_calls,
                cfg.no_reduce,
            )?;
            session_seeds += n_meta;
            store.append_event(&serde_json::json!({
                "event": "marathon_round",
                "round": round,
                "wave": "meta",
                "metrics": wm,
            }))?;
            store.save_checkpoint(0)?;
        }

        // 5. Periodic 4-file AST incremental warm-vs-cold wave.
        if cfg.inc_every > 0
            && round.is_multiple_of(cfg.inc_every)
            && budget_active(session_seeds)
        {
            let n_inc = (cfg.round_size / 8)
                .max(2)
                .min(remaining_budget(session_seeds));
            let seed0 = store.state.next_seed;
            eprintln!(
                "[marathon] round={round} wave=inc seed={seed0} count={n_inc} edits={}",
                cfg.inc_edits
            );
            let wm = run_inc_wave(
                &runner,
                &mut store,
                seed0,
                n_inc,
                cfg.inc_edits,
                cfg.workers.clamp(1, 4),
                &cfg.inc_modes,
                cfg.inc_dev_run,
                cfg.no_reduce,
            )?;
            session_seeds += n_inc;
            store.append_event(&serde_json::json!({
                "event": "marathon_round",
                "round": round,
                "wave": "inc",
                "metrics": wm,
            }))?;
            store.save_checkpoint(0)?;
        }
    }

    store.append_event(&serde_json::json!({
        "event": "finished",
        "rounds": round,
        "session_seeds": session_seeds,
        "session_elapsed_ms": session_start.elapsed().as_millis(),
    }))?;
    store.save_checkpoint(0)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&store.build_summary_json(&store.state))?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::{Cli, Command};
    use clap::Parser;
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn resolved_marathon_defaults_match_specification() {
        let cli = Cli::try_parse_from(["bloodsmith", "marathon"]).expect("parse defaults");
        let Command::Marathon(args) = cli.command else {
            panic!("expected marathon");
        };
        let cfg = ResolvedMarathonConfig::resolve(&args).expect("resolve defaults");
        assert_eq!(
            cfg.campaigns,
            vec![
                Campaign::SynthFull,
                Campaign::SynthProver,
                Campaign::SynthGenerics,
                Campaign::SynthOwnership,
                Campaign::Adversarial,
            ]
        );
        assert_eq!(
            cfg.modes,
            vec![
                OracleMode::Vm,
                OracleMode::LlvmDev,
                OracleMode::LlvmRel,
                OracleMode::X64,
                OracleMode::LlvmIrVerify,
            ]
        );
        assert_eq!(
            cfg.native_modes,
            vec![
                OracleMode::LlvmDev,
                OracleMode::LlvmRel,
                OracleMode::X64,
                OracleMode::AsanDev,
                OracleMode::LlvmIrVerify,
            ]
        );
        assert_eq!(
            cfg.meta_modes,
            vec![OracleMode::Vm, OracleMode::LlvmIrVerify, OracleMode::Wasm32]
        );
        assert_eq!(cfg.conc_every, 3);
        assert_eq!(cfg.emi_every, 3);
        assert_eq!(cfg.meta_every, 4);
        assert_eq!(cfg.inc_every, 4);
        assert!(!cfg.run_blowup);
        assert_eq!(cfg.duration_sec, Some(3600));
        assert_eq!(cfg.count, None);
    }

    #[test]
    fn cli_flags_override_json_config_and_json_overrides_defaults() {
        let tmp = TempDir::new().expect("tempdir");
        let cfg_file = tmp.path().join("m.json");
        fs::write(
            &cfg_file,
            r#"{
                "toolchain": "/from/json/latest.json",
                "work_root": "/from/json/work",
                "duration": 1800,
                "count": 500,
                "campaigns": ["synth-full", "synth-ownership"],
                "modes": "vm,x64",
                "conc_every": 2,
                "emi_every": 5,
                "meta_every": 6,
                "inc_every": 7,
                "run_blowup": true,
                "out": "/from/json/out"
            }"#,
        )
        .expect("write config");

        let cli = Cli::try_parse_from([
            "bloodsmith",
            "marathon",
            "--config",
            cfg_file.to_str().unwrap(),
            "--duration",
            "120",
            "--work-root",
            "/from/cli/work",
            "--resume",
        ])
        .expect("parse marathon with config");
        let Command::Marathon(args) = cli.command else {
            panic!("expected marathon");
        };
        let cfg = ResolvedMarathonConfig::resolve(&args).expect("resolve merged");

        // CLI overrides JSON:
        assert_eq!(cfg.duration_sec, Some(120));
        assert_eq!(cfg.tc.work_root, Some(PathBuf::from("/from/cli/work")));
        assert!(cfg.resume);

        // JSON overrides defaults:
        assert_eq!(
            cfg.tc.toolchain,
            Some(PathBuf::from("/from/json/latest.json"))
        );
        assert_eq!(cfg.count, Some(500));
        assert_eq!(
            cfg.campaigns,
            vec![Campaign::SynthFull, Campaign::SynthOwnership]
        );
        assert_eq!(cfg.modes, vec![OracleMode::Vm, OracleMode::X64]);
        assert_eq!(cfg.conc_every, 2);
        assert_eq!(cfg.emi_every, 5);
        assert_eq!(cfg.meta_every, 6);
        assert_eq!(cfg.inc_every, 7);
        assert!(cfg.run_blowup);
        assert_eq!(cfg.out, PathBuf::from("/from/json/out"));
    }
}
