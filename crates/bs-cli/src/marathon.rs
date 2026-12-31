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
use crate::corpus_cmd::{
    collect_initial_seeds, ingest_queue_into_donors, ingest_source_into_donors, run_corpus_wave,
    CorpusWaveConfig,
};
use crate::hunt_cmd::{run_emi_wave, run_hunt_wave, run_inc_wave, WaveMetrics};
use crate::io::{atomic_write_json, RunStore};
use crate::meta_cmd::run_meta_wave;
use crate::toolchain_cmd::resolve_runner_config;
use anyhow::{Context, Result};
use bs_corpus::DonorPool;
use bs_cov::{
    CampaignPowerSchedule, CorpusQueue, CoverageDelta, GlobalCoverage, DEFAULT_MAX_ENTRIES,
};
use bs_exec::{OracleMode, Runner};
use bs_gen::Campaign;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const DEFAULT_MARATHON_CAMPAIGNS: &str =
    "synth-full,synth-prover,synth-generics,synth-ownership,adversarial";
pub const DEFAULT_MARATHON_MODES: &str = "vm,llvm-dev,llvm-rel,x64,llvm-ir";
pub const DEFAULT_MARATHON_NATIVE_MODES: &str = "llvm-dev,llvm-rel,x64,asan-dev,llvm-ir";
pub const DEFAULT_MARATHON_META_MODES: &str = "vm,llvm-ir,wasm32";
pub const DEFAULT_MARATHON_INC_MODES: &str = "vm,llvm-dev,x64";

const DEFAULT_CORPUS_MAX_FILE_BYTES: usize = 32_768;
const DEFAULT_CORPUS_SYNTH_SEEDS: usize = 16;
const DEFAULT_CORPUS_RSS_LIMIT_MB: u64 = 1536;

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
    pub corpus_dirs: Vec<PathBuf>,
    pub corpus_every: usize,
    pub corpus_max_files: usize,
    pub adaptive_energy: bool,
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
            file.compiler.unwrap_or_else(|| PathBuf::from("blood"))
        };
        let tc = ToolchainArgs {
            compiler,
            std_store: args.tc.std_store.clone().or(file.std_store),
            blood_cc: args.tc.blood_cc.clone().or(file.blood_cc),
            toolchain: args.tc.toolchain.clone().or(file.toolchain),
            cov_toolchain: args.tc.cov_toolchain.clone().or(file.cov_toolchain),
            cov_compiler: args.tc.cov_compiler.clone().or(file.cov_compiler),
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

        let cli_corpus_dirs: Vec<PathBuf> = args
            .corpus_dir
            .iter()
            .filter(|p| !p.as_os_str().is_empty())
            .cloned()
            .collect();
        let corpus_dirs = if !cli_corpus_dirs.is_empty() {
            cli_corpus_dirs
        } else if let Some(file_dirs) = file.corpus_dir {
            file_dirs
                .into_csv()
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
                .collect()
        } else {
            Vec::new()
        };

        let adaptive_energy = if args.no_adaptive_energy {
            false
        } else if args.adaptive_energy {
            true
        } else {
            file.adaptive_energy.unwrap_or(true)
        };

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
            corpus_dirs,
            corpus_every: args.corpus_every.or(file.corpus_every).unwrap_or(3),
            corpus_max_files: args
                .corpus_max_files
                .or(file.corpus_max_files)
                .unwrap_or(192),
            adaptive_energy,
            timeout: args.timeout.or(file.timeout).unwrap_or(20).max(1),
            jobs: args.jobs.or(file.jobs).unwrap_or(2).max(1),
            max_reduce_calls: args
                .max_reduce_calls
                .or(file.max_reduce_calls)
                .unwrap_or(80),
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
            "corpus_dirs": self.corpus_dirs,
            "corpus_every": self.corpus_every,
            "corpus_max_files": self.corpus_max_files,
            "adaptive_energy": self.adaptive_energy,
            "cov_toolchain": self.tc.cov_toolchain,
            "cov_compiler": self.tc.cov_compiler,
            "timeout": self.timeout,
            "jobs": self.jobs,
            "max_reduce_calls": self.max_reduce_calls,
            "no_reduce": self.no_reduce,
        })
    }
}

fn load_or_init_power_schedule(path: &Path, resume: bool) -> Result<CampaignPowerSchedule> {
    if resume && path.is_file() {
        let bytes = fs::read(path)
            .with_context(|| format!("read power schedule checkpoint {}", path.display()))?;
        serde_json::from_slice::<CampaignPowerSchedule>(&bytes).with_context(|| {
            format!(
                "parse corrupt power schedule checkpoint {} (refusing to overwrite)",
                path.display()
            )
        })
    } else {
        Ok(CampaignPowerSchedule::default())
    }
}

fn load_or_init_global_cov(path: &Path, resume: bool) -> Result<GlobalCoverage> {
    if resume && path.is_file() {
        GlobalCoverage::load_binary(path).with_context(|| {
            format!(
                "load corrupt coverage checkpoint {} (refusing to overwrite)",
                path.display()
            )
        })
    } else {
        Ok(GlobalCoverage::new())
    }
}

fn load_or_init_corpus_queue(path: &Path, resume: bool) -> Result<CorpusQueue> {
    if resume && path.is_file() {
        CorpusQueue::load_json(path).with_context(|| {
            format!(
                "load corrupt corpus queue checkpoint {} (refusing to overwrite)",
                path.display()
            )
        })
    } else {
        Ok(CorpusQueue::new(DEFAULT_MAX_ENTRIES))
    }
}

fn save_marathon_cov_checkpoints(
    out_dir: &Path,
    global_cov: &GlobalCoverage,
    power_schedule: &CampaignPowerSchedule,
    corpus_queue: &CorpusQueue,
) -> Result<()> {
    global_cov.save_binary(&out_dir.join("coverage_state.bin"))?;
    atomic_write_json(
        &out_dir.join("coverage_summary.json"),
        &global_cov.summary(),
    )?;
    atomic_write_json(&out_dir.join("power_schedule.json"), power_schedule)?;
    corpus_queue.save_json(&out_dir.join("corpus_queue.json"))?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn record_wave_telemetry(
    cfg: &ResolvedMarathonConfig,
    runner: &Runner,
    store: &mut RunStore,
    global_cov: &GlobalCoverage,
    power_schedule: &mut CampaignPowerSchedule,
    corpus_queue: &CorpusQueue,
    round: usize,
    wave_name: &str,
    wm: &WaveMetrics,
) -> Result<()> {
    let execs = wm.generated.max(wm.cov_execs).max(1);
    power_schedule.record_wave(
        wave_name,
        execs,
        wm.new_edges,
        wm.rare_edges,
        wm.findings_unique as u32,
    );

    let cov_sum = global_cov.summary();
    if runner.has_coverage() || cov_sum.total_edges > 0 {
        eprintln!(
            "[cov] wave={wave_name} edges={}/{} ({:.2}%) +{} rare={} mult={:.2}x queue={}",
            cov_sum.covered_edges,
            cov_sum.total_edges,
            cov_sum.coverage_pct,
            wm.new_edges,
            wm.rare_edges,
            power_schedule.energy_multiplier(wave_name),
            corpus_queue.len(),
        );
    }

    store.append_event(&serde_json::json!({
        "event": "marathon_round",
        "round": round,
        "wave": wave_name,
        "metrics": wm,
    }))?;
    store.append_event(&serde_json::json!({
        "event": "coverage",
        "round": round,
        "wave": wave_name,
        "new_edges": wm.new_edges,
        "rare_edges": wm.rare_edges,
        "cov_execs": wm.cov_execs,
        "summary": cov_sum,
    }))?;
    store.append_event(&serde_json::json!({
        "event": "power_schedule",
        "round": round,
        "wave": wave_name,
        "adaptive_energy": cfg.adaptive_energy,
        "multiplier": power_schedule.energy_multiplier(wave_name),
        "arms": power_schedule.report(),
    }))?;

    save_marathon_cov_checkpoints(&cfg.out, global_cov, power_schedule, corpus_queue)?;
    store.save_checkpoint(0)?;
    Ok(())
}

fn cross_pollinate_samples(
    wave_name: &str,
    samples: Vec<(String, Vec<u32>)>,
    corpus_queue: &mut CorpusQueue,
    donor_pool: &mut DonorPool,
) {
    for (src, hit_edges) in samples {
        let _ = ingest_source_into_donors(&src, donor_pool);
        let delta = CoverageDelta {
            new_edges: 1,
            exec_hit_edges: hit_edges.len() as u32,
            ..CoverageDelta::default()
        };
        let _ = corpus_queue.add_seed(
            src,
            format!("cross:{wave_name}"),
            Some(&delta),
            hit_edges,
            1_000,
        );
    }
}

/// Run the unified resumable multi-weapon marathon session with compiler-side SanitizerCoverage
/// feedback, UCB1 adaptive power scheduling, and evolutionary `corpus-ast` waves.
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

    let mut global_cov = load_or_init_global_cov(&cfg.out.join("coverage_state.bin"), cfg.resume)?;
    let mut power_schedule =
        load_or_init_power_schedule(&cfg.out.join("power_schedule.json"), cfg.resume)?;
    let mut corpus_queue =
        load_or_init_corpus_queue(&cfg.out.join("corpus_queue.json"), cfg.resume)?;
    let mut donor_pool = DonorPool::new();
    if !corpus_queue.is_empty() {
        ingest_queue_into_donors(&corpus_queue, &mut donor_pool, 256);
    }

    let mut pending_initial_corpus_seeds = if cfg.corpus_every > 0 {
        collect_initial_seeds(
            &cfg.corpus_dirs,
            cfg.corpus_max_files,
            DEFAULT_CORPUS_MAX_FILE_BYTES,
            DEFAULT_CORPUS_SYNTH_SEEDS,
            cfg.start_seed,
            &mut donor_pool,
        )?
    } else {
        Vec::new()
    };

    save_marathon_cov_checkpoints(&cfg.out, &global_cov, &power_schedule, &corpus_queue)?;

    let session_start = Instant::now();

    // Optional one-shot complexity blowup scan into `<out>/blowup/`.
    if cfg.run_blowup {
        let blowup_dir = cfg.out.join("blowup");
        let already_ran = cfg.resume && blowup_dir.join("summary.json").is_file();
        if !already_ran {
            eprintln!(
                "[marathon] running initial complexity blowup scan -> {}",
                blowup_dir.display()
            );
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
    if runner.has_coverage() {
        eprintln!(
            "[marathon] SanitizerCoverage active (adaptive_energy={}, corpus_every={})",
            cfg.adaptive_energy, cfg.corpus_every
        );
    }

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
    let scale_budget = |ps: &CampaignPowerSchedule, wave_name: &str, base_size: usize| -> usize {
        if cfg.adaptive_energy && runner.has_coverage() {
            ps.wave_budget(wave_name, base_size)
        } else {
            base_size.max(1)
        }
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
        let n_primary = scale_budget(&power_schedule, camp.name(), cfg.round_size)
            .min(remaining_budget(session_seeds));
        if n_primary > 0 {
            let seed0 = store.state.next_seed;
            eprintln!(
                "[marathon] round={round} wave=campaign({}) seed={seed0} count={n_primary}",
                camp.name()
            );
            let mut interesting_samples = Vec::new();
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
                Some(&mut global_cov),
                Some(&mut interesting_samples),
            )?;
            cross_pollinate_samples(
                camp.name(),
                interesting_samples,
                &mut corpus_queue,
                &mut donor_pool,
            );
            session_seeds += n_primary;
            record_wave_telemetry(
                &cfg,
                &runner,
                &mut store,
                &global_cov,
                &mut power_schedule,
                &corpus_queue,
                round,
                camp.name(),
                &wm,
            )?;
        }

        // 2. Periodic native concurrency wave (`SynthConcurrency` on `native_modes`).
        if cfg.conc_every > 0
            && round.is_multiple_of(cfg.conc_every)
            && budget_active(session_seeds)
        {
            let base = (cfg.round_size / 2).max(4);
            let n_conc = scale_budget(&power_schedule, "synth-concurrency", base)
                .min(remaining_budget(session_seeds));
            let seed0 = store.state.next_seed;
            eprintln!(
                "[marathon] round={round} wave=synth-concurrency seed={seed0} count={n_conc}"
            );
            let mut interesting_samples = Vec::new();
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
                Some(&mut global_cov),
                Some(&mut interesting_samples),
            )?;
            cross_pollinate_samples(
                "synth-concurrency",
                interesting_samples,
                &mut corpus_queue,
                &mut donor_pool,
            );
            session_seeds += n_conc;
            record_wave_telemetry(
                &cfg,
                &runner,
                &mut store,
                &global_cov,
                &mut power_schedule,
                &corpus_queue,
                round,
                "synth-concurrency",
                &wm,
            )?;
        }

        // 3. Periodic Profiled EMI wave on unified `synth`.
        if cfg.emi_every > 0 && round.is_multiple_of(cfg.emi_every) && budget_active(session_seeds)
        {
            let base = (cfg.round_size / 4).max(4);
            let n_emi =
                scale_budget(&power_schedule, "emi", base).min(remaining_budget(session_seeds));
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
                Some(&mut global_cov),
            )?;
            session_seeds += n_emi;
            record_wave_telemetry(
                &cfg,
                &runner,
                &mut store,
                &global_cov,
                &mut power_schedule,
                &corpus_queue,
                round,
                "emi",
                &wm,
            )?;
        }

        // 4. Periodic Metamorphic M1..M7 wave (with automatic metamorphic reduction).
        if cfg.meta_every > 0
            && round.is_multiple_of(cfg.meta_every)
            && budget_active(session_seeds)
        {
            let base = (cfg.round_size / 4).max(4);
            let n_meta =
                scale_budget(&power_schedule, "meta", base).min(remaining_budget(session_seeds));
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
                Some(&mut global_cov),
            )?;
            session_seeds += n_meta;
            record_wave_telemetry(
                &cfg,
                &runner,
                &mut store,
                &global_cov,
                &mut power_schedule,
                &corpus_queue,
                round,
                "meta",
                &wm,
            )?;
        }

        // 5. Periodic 4-file AST incremental warm-vs-cold wave.
        if cfg.inc_every > 0 && round.is_multiple_of(cfg.inc_every) && budget_active(session_seeds)
        {
            let base = (cfg.round_size / 8).max(2);
            let n_inc =
                scale_budget(&power_schedule, "inc", base).min(remaining_budget(session_seeds));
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
                Some(&mut global_cov),
            )?;
            session_seeds += n_inc;
            record_wave_telemetry(
                &cfg,
                &runner,
                &mut store,
                &global_cov,
                &mut power_schedule,
                &corpus_queue,
                round,
                "inc",
                &wm,
            )?;
        }

        // 6. Periodic coverage-guided evolutionary `tree-sitter-blood` corpus AST wave.
        if cfg.corpus_every > 0
            && round.is_multiple_of(cfg.corpus_every)
            && budget_active(session_seeds)
        {
            let base = (cfg.round_size / 2).max(8);
            let n_corpus = scale_budget(&power_schedule, "corpus-ast", base)
                .min(remaining_budget(session_seeds));
            let seed0 = store.state.next_seed;
            let remaining_wall = cfg
                .duration_sec
                .map(|d| d.saturating_sub(session_start.elapsed().as_secs()).max(1));
            eprintln!(
                "[marathon] round={round} wave=corpus-ast seed={seed0} budget={n_corpus} queue={}",
                corpus_queue.len()
            );
            let wave_cfg = CorpusWaveConfig {
                seed: seed0,
                budget: Some(n_corpus),
                duration_sec: remaining_wall,
                workers: cfg.workers,
                havoc_steps: 3,
                modes: cfg.modes.clone(),
                rss_limit_mb: DEFAULT_CORPUS_RSS_LIMIT_MB,
                max_reduce_calls: cfg.max_reduce_calls,
                no_reduce: cfg.no_reduce,
                out_dir: cfg.out.clone(),
                warmup_limit: 32,
            };
            let initial_slice = std::mem::take(&mut pending_initial_corpus_seeds);
            let c_res = run_corpus_wave(
                &runner,
                &mut store,
                &mut global_cov,
                &mut corpus_queue,
                &mut donor_pool,
                &initial_slice,
                &wave_cfg,
            )?;
            session_seeds += (c_res.mutants_evaluated as usize).max(1).min(n_corpus);
            record_wave_telemetry(
                &cfg,
                &runner,
                &mut store,
                &global_cov,
                &mut power_schedule,
                &corpus_queue,
                round,
                "corpus-ast",
                &c_res.metrics,
            )?;
        }
    }

    store.append_event(&serde_json::json!({
        "event": "finished",
        "rounds": round,
        "session_seeds": session_seeds,
        "session_elapsed_ms": session_start.elapsed().as_millis(),
        "coverage": global_cov.summary(),
        "power_schedule": power_schedule.report(),
    }))?;
    save_marathon_cov_checkpoints(&cfg.out, &global_cov, &power_schedule, &corpus_queue)?;
    store.save_checkpoint(0)?;
    let mut summary = store.build_summary_json(&store.state);
    if let Some(obj) = summary.as_object_mut() {
        obj.insert(
            "coverage".into(),
            serde_json::to_value(global_cov.summary())?,
        );
        obj.insert(
            "power_schedule".into(),
            serde_json::to_value(power_schedule.report())?,
        );
        obj.insert(
            "corpus_queue_len".into(),
            serde_json::json!(corpus_queue.len()),
        );
    }
    println!("{}", serde_json::to_string_pretty(&summary)?);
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
        assert_eq!(cfg.corpus_every, 3);
        assert_eq!(cfg.corpus_max_files, 192);
        assert!(cfg.corpus_dirs.is_empty());
        assert!(cfg.adaptive_energy);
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
                "cov_toolchain": "/from/json/latest-cov.json",
                "work_root": "/from/json/work",
                "duration": 1800,
                "count": 500,
                "campaigns": ["synth-full", "synth-ownership"],
                "modes": "vm,x64",
                "conc_every": 2,
                "emi_every": 5,
                "meta_every": 6,
                "inc_every": 7,
                "corpus_dir": ["/from/json/ex1", "/from/json/ex2"],
                "corpus_every": 4,
                "corpus_max_files": 96,
                "adaptive_energy": true,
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
            "--no-adaptive-energy",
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
        assert!(!cfg.adaptive_energy);
        assert!(cfg.resume);

        // JSON overrides defaults:
        assert_eq!(
            cfg.tc.toolchain,
            Some(PathBuf::from("/from/json/latest.json"))
        );
        assert_eq!(
            cfg.tc.cov_toolchain,
            Some(PathBuf::from("/from/json/latest-cov.json"))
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
        assert_eq!(
            cfg.corpus_dirs,
            vec![
                PathBuf::from("/from/json/ex1"),
                PathBuf::from("/from/json/ex2"),
            ]
        );
        assert_eq!(cfg.corpus_every, 4);
        assert_eq!(cfg.corpus_max_files, 96);
        assert!(cfg.run_blowup);
        assert_eq!(cfg.out, PathBuf::from("/from/json/out"));
    }

    #[test]
    fn corrupt_marathon_checkpoints_error_instead_of_silently_resetting() {
        let tmp = TempDir::new().expect("tempdir");
        let cov_path = tmp.path().join("coverage_state.bin");
        let sched_path = tmp.path().join("power_schedule.json");
        let queue_path = tmp.path().join("corpus_queue.json");

        fs::write(&cov_path, b"BADMAGIC123456").unwrap();
        fs::write(&sched_path, "{corrupt json").unwrap();
        fs::write(&queue_path, "{corrupt queue").unwrap();

        assert!(load_or_init_global_cov(&cov_path, true).is_err());
        assert!(load_or_init_power_schedule(&sched_path, true).is_err());
        assert!(load_or_init_corpus_queue(&queue_path, true).is_err());

        // Verify none of the corrupt files were modified or clobbered.
        assert_eq!(fs::read(&cov_path).unwrap(), b"BADMAGIC123456");
        assert_eq!(fs::read_to_string(&sched_path).unwrap(), "{corrupt json");
        assert_eq!(fs::read_to_string(&queue_path).unwrap(), "{corrupt queue");

        // Fresh (non-resume) mode still initializes clean defaults.
        assert_eq!(
            load_or_init_global_cov(&cov_path, false)
                .unwrap()
                .summary()
                .total_edges,
            0
        );
        assert_eq!(
            load_or_init_power_schedule(&sched_path, false)
                .unwrap()
                .total_pulls,
            0
        );
        assert!(load_or_init_corpus_queue(&queue_path, false)
            .unwrap()
            .is_empty());
    }
}
