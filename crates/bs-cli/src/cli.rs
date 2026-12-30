//! Command-line interface schema, argument parsers, and declarative marathon config.

use anyhow::{bail, Context, Result};
use bs_exec::{FindingKind, OracleMode};
use bs_gen::synth::SynthProfile;
use bs_gen::Campaign;
use clap::{Args, Parser, Subcommand, ValueEnum};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

/// Top-level CLI entrypoint for the `bloodsmith` binary.
#[derive(Debug, Clone, Parser)]
#[command(
    name = "bloodsmith",
    version,
    about = "Clean-room multi-oracle differential, EMI, metamorphic, and incremental fuzzer for Blood"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

/// Shared compiler / toolchain / disk-scratch arguments used across hunting subcommands.
#[derive(Debug, Clone, Args, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolchainArgs {
    /// Path or binary name of the Blood compiler (`blood`).
    #[arg(long, default_value = "blood")]
    pub compiler: PathBuf,

    /// Optional explicit `BLOOD_STD_STORE` directory override.
    #[arg(long)]
    pub std_store: Option<PathBuf>,

    /// Optional explicit `BLOOD_CC` C/sanitizer driver wrapper override.
    #[arg(long)]
    pub blood_cc: Option<PathBuf>,

    /// Load compiler, `std-store`, and `BLOOD_CC` from a toolchain manifest (`manifest.json` /
    /// `latest.json`) or toolchain directory. Only loaded when explicitly passed.
    #[arg(long, value_name = "PATH")]
    pub toolchain: Option<PathBuf>,

    /// Disk-backed scratch root for temporary build/test packages (defaults to
    /// `~/.cache/bloodsmith/work`, never `/tmp` tmpfs).
    #[arg(long, value_name = "DIR")]
    pub work_root: Option<PathBuf>,
}

impl Default for ToolchainArgs {
    fn default() -> Self {
        Self {
            compiler: PathBuf::from("blood"),
            std_store: None,
            blood_cc: None,
            toolchain: None,
            work_root: None,
        }
    }
}

/// CLI campaign selector mapping 1:1 onto [`bs_gen::Campaign`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CliCampaign {
    #[value(name = "synth-full", alias = "full", alias = "ortho-ast", alias = "csmith")]
    SynthFull,
    #[value(name = "synth-prover", alias = "prover")]
    SynthProver,
    #[value(name = "synth-generics", alias = "generics")]
    SynthGenerics,
    #[value(name = "synth-ownership", alias = "ownership", alias = "own-ast")]
    SynthOwnership,
    #[value(
        name = "synth-concurrency",
        alias = "concurrency",
        alias = "conc-pool",
        alias = "ortho-conc"
    )]
    SynthConcurrency,
    #[value(name = "adversarial", alias = "soundness")]
    Adversarial,
    #[value(name = "mixed")]
    Mixed,
}

impl From<CliCampaign> for Campaign {
    fn from(value: CliCampaign) -> Self {
        match value {
            CliCampaign::SynthFull => Campaign::SynthFull,
            CliCampaign::SynthProver => Campaign::SynthProver,
            CliCampaign::SynthGenerics => Campaign::SynthGenerics,
            CliCampaign::SynthOwnership => Campaign::SynthOwnership,
            CliCampaign::SynthConcurrency => Campaign::SynthConcurrency,
            CliCampaign::Adversarial => Campaign::Adversarial,
            CliCampaign::Mixed => Campaign::Mixed,
        }
    }
}

/// Synthesized AST profile selector for metamorphic hunting (`hunt-meta`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MetaSource {
    #[value(name = "synth-full")]
    SynthFull,
    #[value(name = "synth-prover")]
    SynthProver,
    #[value(name = "synth-generics")]
    SynthGenerics,
    #[value(name = "synth-ownership")]
    SynthOwnership,
    #[value(name = "mixed")]
    Mixed,
}

impl MetaSource {
    pub fn name(self) -> &'static str {
        match self {
            Self::SynthFull => "synth-full",
            Self::SynthProver => "synth-prover",
            Self::SynthGenerics => "synth-generics",
            Self::SynthOwnership => "synth-ownership",
            Self::Mixed => "mixed",
        }
    }

    pub fn synth_profile(self, seed: u64) -> SynthProfile {
        match self {
            Self::SynthFull => SynthProfile::Full,
            Self::SynthProver => SynthProfile::ProverHeavy,
            Self::SynthGenerics => SynthProfile::GenericsHeavy,
            Self::SynthOwnership => SynthProfile::OwnershipHeavy,
            Self::Mixed => match seed % 4 {
                0 => SynthProfile::Full,
                1 => SynthProfile::ProverHeavy,
                2 => SynthProfile::GenericsHeavy,
                _ => SynthProfile::OwnershipHeavy,
            },
        }
    }
}

/// Subcommands of `bloodsmith`.
#[derive(Debug, Clone, Subcommand)]
pub enum Command {
    /// Generate and print a single deterministic Blood test program (or AST/stats JSON).
    Emit {
        #[arg(long, value_enum, default_value_t = CliCampaign::SynthFull)]
        campaign: CliCampaign,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        /// Output serialized `Program` AST JSON instead of Blood source.
        #[arg(long, default_value_t = false)]
        dump_ast_json: bool,
        /// Output structural `AstStats` JSON instead of Blood source.
        #[arg(long, default_value_t = false)]
        stats: bool,
    },

    /// Manage cached development Blood toolchains (`build-dev`, `status`, `list`).
    Toolchain {
        #[command(subcommand)]
        action: ToolchainCommand,
    },

    /// Measure generator check-acceptance, non-trap rate, AST telemetry, and structural diversity.
    VerifyGen {
        #[command(flatten)]
        tc: ToolchainArgs,
        #[arg(long, value_enum, default_value_t = CliCampaign::SynthFull)]
        campaign: CliCampaign,
        #[arg(long, default_value_t = 1)]
        start_seed: u64,
        #[arg(long, default_value_t = 32)]
        count: usize,
        #[arg(long, default_value_t = 4)]
        workers: usize,
        #[arg(long, default_value_t = 20)]
        timeout: u64,
        #[arg(long, default_value_t = 2)]
        jobs: usize,
        #[arg(long, default_value_t = 95.0)]
        min_accept_pct: f64,
        #[arg(long, default_value_t = 95.0)]
        min_non_trap_pct: f64,
    },

    /// Run batched multi-oracle differential hunting with bisection and 9-pass AST reduction.
    Hunt {
        #[command(flatten)]
        tc: ToolchainArgs,
        #[arg(long, value_enum, default_value_t = CliCampaign::SynthFull)]
        campaign: CliCampaign,
        #[arg(long, default_value_t = 1)]
        start_seed: u64,
        #[arg(long, default_value_t = 64)]
        count: usize,
        #[arg(long, default_value_t = 8)]
        batch: usize,
        #[arg(long, default_value_t = 4)]
        workers: usize,
        #[arg(long, default_value = "vm,llvm-dev,llvm-rel,x64,llvm-ir")]
        modes: String,
        #[arg(long, default_value_t = 20)]
        timeout: u64,
        #[arg(long, default_value_t = 2)]
        jobs: usize,
        #[arg(long, default_value = "out/hunt")]
        out: PathBuf,
        #[arg(long, default_value_t = false)]
        resume: bool,
        #[arg(long, default_value_t = 80)]
        max_reduce_calls: usize,
        #[arg(long, default_value_t = false)]
        no_reduce: bool,
    },

    /// Run Profiled EMI (Equivalence Modulo Inputs) hunting across unified `synth` profiles.
    HuntEmi {
        #[command(flatten)]
        tc: ToolchainArgs,
        #[arg(long, default_value_t = 1)]
        start_seed: u64,
        #[arg(long, default_value_t = 32)]
        count: usize,
        #[arg(long, default_value_t = 3)]
        variants: usize,
        #[arg(long, default_value_t = 4)]
        workers: usize,
        #[arg(long, default_value = "vm,llvm-dev,llvm-rel,x64,llvm-ir")]
        modes: String,
        #[arg(long, default_value_t = 20)]
        timeout: u64,
        #[arg(long, default_value_t = 2)]
        jobs: usize,
        #[arg(long, default_value = "out/hunt-emi")]
        out: PathBuf,
        #[arg(long, default_value_t = false)]
        resume: bool,
        #[arg(long, default_value_t = 80)]
        max_reduce_calls: usize,
        #[arg(long, default_value_t = false)]
        no_reduce: bool,
    },

    /// Run metamorphic M1..M7 AST transforms + optional real-corpus source mutation with auto-reduction.
    HuntMeta {
        #[command(flatten)]
        tc: ToolchainArgs,
        #[arg(long, value_enum, default_value_t = MetaSource::Mixed)]
        source: MetaSource,
        #[arg(long, default_value_t = 1)]
        start_seed: u64,
        #[arg(long, default_value_t = 32)]
        count: usize,
        #[arg(long, default_value_t = 4)]
        workers: usize,
        #[arg(long, default_value = "vm,llvm-ir,wasm32")]
        modes: String,
        /// Disable the M7 2-package workspace split transform.
        #[arg(long, default_value_t = false)]
        no_two_pkg: bool,
        /// Optional real `.blood` corpus directories to mutate alongside synthesized seeds.
        #[arg(long, value_name = "DIR")]
        corpus_dir: Vec<PathBuf>,
        /// Maximum number of real-corpus `.blood` files to load.
        #[arg(long, default_value_t = 64)]
        max_corpus: usize,
        #[arg(long, default_value_t = 20)]
        timeout: u64,
        #[arg(long, default_value_t = 2)]
        jobs: usize,
        #[arg(long, default_value = "out/hunt-meta")]
        out: PathBuf,
        #[arg(long, default_value_t = false)]
        resume: bool,
        #[arg(long, default_value_t = 80)]
        max_reduce_calls: usize,
        #[arg(long, default_value_t = false)]
        no_reduce: bool,
    },

    /// Run 4-file AST incremental warm-vs-cold compilation soundness hunting.
    HuntInc {
        #[command(flatten)]
        tc: ToolchainArgs,
        #[arg(long, default_value_t = 1)]
        start_seed: u64,
        #[arg(long, default_value_t = 24)]
        count: usize,
        #[arg(long, default_value_t = 8)]
        edits: usize,
        #[arg(long, default_value_t = 2)]
        workers: usize,
        #[arg(long, default_value = "vm,llvm-dev,x64")]
        modes: String,
        /// Also compare warm vs cold `blood run --dev` on both LLVM and x64 dev backends.
        #[arg(long, default_value_t = false)]
        check_dev_run: bool,
        #[arg(long, default_value_t = 20)]
        timeout: u64,
        #[arg(long, default_value_t = 2)]
        jobs: usize,
        #[arg(long, default_value = "out/hunt-inc")]
        out: PathBuf,
        #[arg(long, default_value_t = false)]
        resume: bool,
        #[arg(long, default_value_t = false)]
        no_reduce: bool,
    },

    /// Run parameterized linear-size compiler complexity & memory blowup oracle.
    HuntBlowup {
        #[command(flatten)]
        tc: ToolchainArgs,
        /// Optional comma-separated subset of blowup family names.
        #[arg(long)]
        families: Option<String>,
        /// Also time and verify `blood build --emit ir` after `blood check`.
        #[arg(long, default_value_t = false)]
        also_build_ir: bool,
        #[arg(long, default_value_t = 2048)]
        rss_limit_mb: u64,
        #[arg(long, default_value_t = 15000)]
        time_limit_ms: u128,
        #[arg(long, default_value_t = 30)]
        timeout: u64,
        #[arg(long, default_value_t = 2)]
        jobs: usize,
        #[arg(long, default_value = "out/hunt-blowup")]
        out: PathBuf,
    },

    /// Run the unified resumable multi-weapon marathon orchestrator.
    Marathon(Box<MarathonArgs>),

    /// Offline 9-pass AST reducer on a saved `BUG-*.json` artifact or raw `Program` JSON.
    Reduce {
        #[command(flatten)]
        tc: ToolchainArgs,
        /// Path to a saved `BUG-*.json` (`FindingJsonArtifact`) or raw `Program` JSON file.
        #[arg(long, value_name = "JSON")]
        input: PathBuf,
        /// Optional comma-separated oracle modes override.
        #[arg(long)]
        modes: Option<String>,
        /// Optional target `FindingKind` override (e.g. `backend-mismatch`, `compiler-crash`).
        #[arg(long)]
        kind: Option<String>,
        /// Optional target signature override.
        #[arg(long)]
        sig: Option<String>,
        #[arg(long, default_value_t = 200)]
        max_reduce_calls: usize,
        #[arg(long, default_value_t = 20)]
        timeout: u64,
        #[arg(long, default_value_t = 2)]
        jobs: usize,
        /// Write reduced standalone `.blood` repro to this path.
        #[arg(long, value_name = "FILE")]
        out_blood: Option<PathBuf>,
        /// Write reduced `Program` AST JSON to this path.
        #[arg(long, value_name = "FILE")]
        out_json: Option<PathBuf>,
    },
}

/// Subcommands under `bloodsmith toolchain`.
#[derive(Debug, Clone, Subcommand)]
pub enum ToolchainCommand {
    /// Build and cache a version-pinned development Blood compiler + matching `std-store`.
    BuildDev {
        #[arg(long, default_value = "/root/projects/blood")]
        blood_repo: PathBuf,
        #[arg(long, default_value = "blood")]
        seed_compiler: PathBuf,
        #[arg(long)]
        cache_root: Option<PathBuf>,
        #[arg(long, default_value_t = 2)]
        jobs: usize,
        #[arg(long, default_value = "2")]
        opt_level: String,
        #[arg(long, default_value = "off")]
        lto: String,
        #[arg(long, default_value_t = false)]
        force: bool,
        #[arg(long, default_value_t = 900)]
        timeout: u64,
    },

    /// Inspect cache status, latest manifest, disk work root, and ASan clang wrapper status.
    Status {
        #[arg(long)]
        cache_root: Option<PathBuf>,
        #[arg(long)]
        toolchain: Option<PathBuf>,
    },

    /// List all cached toolchains sorted newest first.
    List {
        #[arg(long)]
        cache_root: Option<PathBuf>,
    },
}

/// CLI flags for `bloodsmith marathon`.
///
/// Precedence when `--config <json>` is supplied:
/// explicit CLI flag > JSON config file > built-in defaults.
#[derive(Debug, Clone, Args)]
pub struct MarathonArgs {
    #[command(flatten)]
    pub tc: ToolchainArgs,

    /// Optional JSON file (`MarathonFileConfig`) specifying declarative marathon overrides.
    #[arg(long, value_name = "JSON")]
    pub config: Option<PathBuf>,

    /// Starting seed for new sessions (default: `1`).
    #[arg(long)]
    pub start_seed: Option<u64>,

    /// Wall-clock time budget in seconds (defaults to `3600` if neither `--duration` nor `--count` is set).
    #[arg(long)]
    pub duration: Option<u64>,

    /// Maximum total seeds/programs to evaluate across this session.
    #[arg(long)]
    pub count: Option<usize>,

    /// Comma-separated single-file campaigns to rotate
    /// (default: `"synth-full,synth-prover,synth-generics,synth-ownership,adversarial"`).
    #[arg(long)]
    pub campaigns: Option<String>,

    /// Comma-separated default oracle modes
    /// (default: `"vm,llvm-dev,llvm-rel,x64,llvm-ir"`).
    #[arg(long)]
    pub modes: Option<String>,

    /// Comma-separated native oracle modes for concurrency waves
    /// (default: `"llvm-dev,llvm-rel,x64,asan-dev,llvm-ir"`).
    #[arg(long)]
    pub native_modes: Option<String>,

    /// Comma-separated oracle modes for metamorphic waves
    /// (default: `"vm,llvm-ir,wasm32"`).
    #[arg(long)]
    pub meta_modes: Option<String>,

    /// Comma-separated oracle modes for incremental waves
    /// (default: `"vm,llvm-dev,x64"`).
    #[arg(long)]
    pub inc_modes: Option<String>,

    /// Seeds per primary campaign round (default: `32`).
    #[arg(long)]
    pub round_size: Option<usize>,

    /// Cases packed per compilation batch (default: `8`).
    #[arg(long)]
    pub batch: Option<usize>,

    /// Parallel worker threads (default: `4`).
    #[arg(long)]
    pub workers: Option<usize>,

    /// Run a native concurrency wave every N rounds (`0` disables; default: `3`).
    #[arg(long)]
    pub conc_every: Option<usize>,

    /// Run a Profiled EMI wave every N rounds (`0` disables; default: `3`).
    #[arg(long)]
    pub emi_every: Option<usize>,

    /// EMI variants generated per profiled seed (default: `2`).
    #[arg(long)]
    pub emi_variants: Option<usize>,

    /// Run a Metamorphic M1..M7 wave every N rounds (`0` disables; default: `4`).
    #[arg(long)]
    pub meta_every: Option<usize>,

    /// Run a 4-file incremental AST wave every N rounds (`0` disables; default: `4`).
    #[arg(long)]
    pub inc_every: Option<usize>,

    /// Edit steps per incremental AST scenario (default: `8`).
    #[arg(long)]
    pub inc_edits: Option<usize>,

    /// Enable warm-vs-cold `blood run --dev` checking during incremental waves.
    #[arg(long, default_value_t = false)]
    pub inc_dev_run: bool,

    /// Run `hunt-blowup` once at session start into `<out>/blowup/`.
    #[arg(long, default_value_t = false)]
    pub run_blowup: bool,

    /// Per-case compiler/test timeout in seconds (default: `20`).
    #[arg(long)]
    pub timeout: Option<u64>,

    /// Compiler internal `BLOOD_JOBS` parallelism per subprocess (default: `2`).
    #[arg(long)]
    pub jobs: Option<usize>,

    /// Oracle call budget for automatic 9-pass reduction (default: `80`).
    #[arg(long)]
    pub max_reduce_calls: Option<usize>,

    /// Disable automatic AST/metamorphic/incremental reduction.
    #[arg(long, default_value_t = false)]
    pub no_reduce: bool,

    /// Output directory for `RunStore` checkpoints and findings (default: `"out/marathon"`).
    #[arg(long)]
    pub out: Option<PathBuf>,

    /// Resume from `<out>/state.json` if present.
    #[arg(long, default_value_t = false)]
    pub resume: bool,
}

/// JSON-serializable helper allowing either `"a,b,c"` or `["a", "b", "c"]` in config files.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum StringOrList {
    Csv(String),
    List(Vec<String>),
}

impl StringOrList {
    pub fn into_csv(self) -> String {
        match self {
            Self::Csv(s) => s,
            Self::List(xs) => xs.join(","),
        }
    }
}

/// Declarative JSON configuration file schema for `bloodsmith marathon --config <path>`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MarathonFileConfig {
    pub compiler: Option<PathBuf>,
    pub std_store: Option<PathBuf>,
    pub blood_cc: Option<PathBuf>,
    pub toolchain: Option<PathBuf>,
    pub work_root: Option<PathBuf>,
    pub start_seed: Option<u64>,
    pub duration: Option<u64>,
    pub count: Option<usize>,
    pub campaigns: Option<StringOrList>,
    pub modes: Option<StringOrList>,
    pub native_modes: Option<StringOrList>,
    pub meta_modes: Option<StringOrList>,
    pub inc_modes: Option<StringOrList>,
    pub round_size: Option<usize>,
    pub batch: Option<usize>,
    pub workers: Option<usize>,
    pub conc_every: Option<usize>,
    pub emi_every: Option<usize>,
    pub emi_variants: Option<usize>,
    pub meta_every: Option<usize>,
    pub inc_every: Option<usize>,
    pub inc_edits: Option<usize>,
    pub inc_dev_run: Option<bool>,
    pub run_blowup: Option<bool>,
    pub timeout: Option<u64>,
    pub jobs: Option<usize>,
    pub max_reduce_calls: Option<usize>,
    pub no_reduce: Option<bool>,
    pub out: Option<PathBuf>,
    pub resume: Option<bool>,
}

impl MarathonFileConfig {
    pub fn load(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("read marathon config {}", path.display()))?;
        serde_json::from_str(&raw)
            .with_context(|| format!("parse marathon config JSON {}", path.display()))
    }
}

/// Parse a comma-separated list of [`OracleMode`] names, preserving order and deduplicating.
pub fn parse_modes(spec: &str) -> Result<Vec<OracleMode>> {
    let mut modes = Vec::new();
    let mut seen = HashSet::new();
    for tok in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let mode = OracleMode::parse(tok)?;
        if seen.insert(mode) {
            modes.push(mode);
        }
    }
    if modes.is_empty() {
        bail!("oracle mode list must not be empty");
    }
    Ok(modes)
}

/// Parse a comma-separated list of [`Campaign`] names, preserving order.
pub fn parse_campaigns(spec: &str) -> Result<Vec<Campaign>> {
    let mut campaigns = Vec::new();
    for tok in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let Some(c) = Campaign::parse_name(tok) else {
            bail!("unknown campaign name: '{tok}'");
        };
        campaigns.push(c);
    }
    if campaigns.is_empty() {
        bail!("campaign list must not be empty");
    }
    Ok(campaigns)
}

/// Parse a [`FindingKind`] from snake_case or kebab-case CLI text.
pub fn parse_finding_kind(spec: &str) -> Result<FindingKind> {
    let norm = spec.trim().to_ascii_lowercase().replace('-', "_");
    match norm.as_str() {
        "soundness_memory_safety" | "soundness" => Ok(FindingKind::SoundnessMemorySafety),
        "compiler_crash" | "crash" => Ok(FindingKind::CompilerCrash),
        "backend_mismatch" | "mismatch" => Ok(FindingKind::BackendMismatch),
        "property_assertion_failed" | "prop_fail" => Ok(FindingKind::PropertyAssertionFailed),
        "invalid_llvm_ir" | "invalid_ir" => Ok(FindingKind::InvalidLlvmIr),
        "metamorphic_check_flip" | "meta_check_flip" => Ok(FindingKind::MetamorphicCheckFlip),
        "metamorphic_value_flip" | "meta_value_flip" => Ok(FindingKind::MetamorphicValueFlip),
        "complexity_blowup" | "blowup" => Ok(FindingKind::ComplexityBlowup),
        "timeout" => Ok(FindingKind::Timeout),
        other => bail!("unknown finding kind: '{other}'"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use tempfile::TempDir;

    #[test]
    fn parses_emit_and_verify_gen_and_toolchain_subcommands() {
        let cli = Cli::try_parse_from([
            "bloodsmith",
            "emit",
            "--campaign",
            "synth-prover",
            "--seed",
            "42",
            "--stats",
        ])
        .expect("parse emit");
        match cli.command {
            Command::Emit {
                campaign,
                seed,
                dump_ast_json,
                stats,
            } => {
                assert_eq!(campaign, CliCampaign::SynthProver);
                assert_eq!(Campaign::from(campaign), Campaign::SynthProver);
                assert_eq!(seed, 42);
                assert!(!dump_ast_json);
                assert!(stats);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let cli_vg = Cli::try_parse_from([
            "bloodsmith",
            "verify-gen",
            "--campaign",
            "synth-concurrency",
            "--count",
            "12",
            "--min-accept-pct",
            "90.0",
            "--min-non-trap-pct",
            "85.0",
        ])
        .expect("parse verify-gen");
        match cli_vg.command {
            Command::VerifyGen {
                campaign,
                count,
                min_accept_pct,
                min_non_trap_pct,
                ..
            } => {
                assert_eq!(Campaign::from(campaign), Campaign::SynthConcurrency);
                assert_eq!(count, 12);
                assert!((min_accept_pct - 90.0).abs() < f64::EPSILON);
                assert!((min_non_trap_pct - 85.0).abs() < f64::EPSILON);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let cli_tc = Cli::try_parse_from([
            "bloodsmith",
            "toolchain",
            "build-dev",
            "--jobs",
            "4",
            "--force",
        ])
        .expect("parse toolchain build-dev");
        match cli_tc.command {
            Command::Toolchain {
                action: ToolchainCommand::BuildDev { jobs, force, .. },
            } => {
                assert_eq!(jobs, 4);
                assert!(force);
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn parses_modes_campaigns_and_finding_kinds() {
        let modes = parse_modes("vm, llvm-dev, x64, vm, llvm-ir").expect("parse modes");
        assert_eq!(
            modes,
            vec![
                OracleMode::Vm,
                OracleMode::LlvmDev,
                OracleMode::X64,
                OracleMode::LlvmIrVerify
            ]
        );
        assert!(parse_modes(" , ").is_err());
        assert!(parse_modes("not-a-mode").is_err());

        let camps = parse_campaigns("synth-full,synth-generics,adversarial").expect("parse camps");
        assert_eq!(
            camps,
            vec![
                Campaign::SynthFull,
                Campaign::SynthGenerics,
                Campaign::Adversarial
            ]
        );
        assert!(parse_campaigns("unknown-camp").is_err());

        assert_eq!(
            parse_finding_kind("backend-mismatch").unwrap(),
            FindingKind::BackendMismatch
        );
        assert_eq!(
            parse_finding_kind("metamorphic_check_flip").unwrap(),
            FindingKind::MetamorphicCheckFlip
        );
        assert!(parse_finding_kind("bogus").is_err());
    }

    #[test]
    fn marathon_file_config_parses_csv_and_list_and_rejects_unknown_fields() {
        let tmp = TempDir::new().expect("tempdir");
        let cfg_path = tmp.path().join("marathon.json");
        fs::write(
            &cfg_path,
            r#"{
                "duration": 600,
                "count": 200,
                "campaigns": ["synth-full", "synth-prover"],
                "modes": "vm,llvm-dev,x64",
                "conc_every": 5,
                "emi_every": 2,
                "meta_every": 6,
                "inc_every": 7,
                "run_blowup": true,
                "resume": true
            }"#,
        )
        .expect("write config");

        let loaded = MarathonFileConfig::load(&cfg_path).expect("load config");
        assert_eq!(loaded.duration, Some(600));
        assert_eq!(loaded.count, Some(200));
        assert_eq!(
            loaded.campaigns.unwrap().into_csv(),
            "synth-full,synth-prover"
        );
        assert_eq!(loaded.modes.unwrap().into_csv(), "vm,llvm-dev,x64");
        assert_eq!(loaded.conc_every, Some(5));
        assert_eq!(loaded.emi_every, Some(2));
        assert_eq!(loaded.meta_every, Some(6));
        assert_eq!(loaded.inc_every, Some(7));
        assert_eq!(loaded.run_blowup, Some(true));
        assert_eq!(loaded.resume, Some(true));

        let bad_path = tmp.path().join("bad.json");
        fs::write(&bad_path, r#"{"unknown_field": 123}"#).expect("write bad config");
        assert!(MarathonFileConfig::load(&bad_path).is_err());
    }
}
