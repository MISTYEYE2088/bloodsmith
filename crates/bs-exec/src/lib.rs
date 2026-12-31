//! Multi-backend Blood compiler runner, batch packer, bisector, and oracle comparator.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use tempfile::TempDir;

/// Execution channel used for differential and memory-safety checking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum OracleMode {
    Vm,
    LlvmDev,
    LlvmRel,
    X64,
    AsanDev,
    AsanRel,
    Guard,
    GuardUnderflow,
    ScrubDev,
    ScrubRel,
    Ubsan,
    /// Emit host LLVM IR (`blood build --emit ir`) and verify every `.ll` shard with `opt -passes=verify`.
    LlvmIrVerify,
    /// Emit release-mode LLVM IR (`blood build --release --emit ir`) and verify every `.ll` shard.
    LlvmIrRel,
    /// Cross-target 32-bit WASM IR lowering (`--target wasm32-unknown-unknown --emit ir`) + `opt -passes=verify`.
    Wasm32,
    /// Release ThinLTO build (`blood build --release --lto=thin --opt=3`) crash / linker verifier.
    LlvmLtoThin,
    /// `blood --json lint` frontend/lint-pass ICE & crash detector.
    BloodLint,
}

impl OracleMode {
    pub fn name(self) -> &'static str {
        match self {
            Self::Vm => "vm",
            Self::LlvmDev => "llvm-dev",
            Self::LlvmRel => "llvm-rel",
            Self::X64 => "x64",
            Self::AsanDev => "asan-dev",
            Self::AsanRel => "asan-rel",
            Self::Guard => "guard",
            Self::GuardUnderflow => "guard-underflow",
            Self::ScrubDev => "scrub-dev",
            Self::ScrubRel => "scrub-rel",
            Self::Ubsan => "ubsan",
            Self::LlvmIrVerify => "llvm-ir",
            Self::LlvmIrRel => "llvm-ir-rel",
            Self::Wasm32 => "wasm32",
            Self::LlvmLtoThin => "lto-thin",
            Self::BloodLint => "lint",
        }
    }

    pub fn expected_engine(self) -> &'static str {
        match self {
            Self::Vm => "vm",
            Self::LlvmDev | Self::X64 | Self::AsanDev | Self::ScrubDev | Self::Ubsan => "native",
            Self::LlvmRel | Self::AsanRel | Self::ScrubRel => "release",
            Self::Guard | Self::GuardUnderflow => "guarded",
            Self::LlvmIrVerify => "llvm-ir",
            Self::LlvmIrRel => "llvm-ir-rel",
            Self::Wasm32 => "wasm32",
            Self::LlvmLtoThin => "lto-thin",
            Self::BloodLint => "lint",
        }
    }

    pub fn is_sanitizer(self) -> bool {
        matches!(self, Self::AsanDev | Self::AsanRel | Self::Ubsan)
    }

    pub fn is_ir_only(self) -> bool {
        matches!(
            self,
            Self::LlvmIrVerify
                | Self::LlvmIrRel
                | Self::Wasm32
                | Self::LlvmLtoThin
                | Self::BloodLint
        )
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s.trim() {
            "vm" => Ok(Self::Vm),
            "llvm-dev" => Ok(Self::LlvmDev),
            "llvm-rel" => Ok(Self::LlvmRel),
            "x64" => Ok(Self::X64),
            "asan-dev" | "asan" => Ok(Self::AsanDev),
            "asan-rel" => Ok(Self::AsanRel),
            "guard" => Ok(Self::Guard),
            "guard-underflow" => Ok(Self::GuardUnderflow),
            "scrub-dev" | "scrub" => Ok(Self::ScrubDev),
            "scrub-rel" => Ok(Self::ScrubRel),
            "ubsan" => Ok(Self::Ubsan),
            "llvm-ir" | "ir" => Ok(Self::LlvmIrVerify),
            "llvm-ir-rel" | "ir-rel" => Ok(Self::LlvmIrRel),
            "wasm32" | "wasm" => Ok(Self::Wasm32),
            "lto-thin" | "lto" => Ok(Self::LlvmLtoThin),
            "lint" | "blood-lint" => Ok(Self::BloodLint),
            other => anyhow::bail!("unknown oracle mode: '{other}'"),
        }
    }
}

/// Normalized execution outcome for a single test slot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Outcome {
    Value {
        value: String,
    },
    Trap {
        trap: String,
    },
    SafetyViolation {
        signal: String,
        detail: String,
    },
    Failed {
        detail: String,
    },
    Timeout,
    Crash {
        detail: String,
    },
    Gap {
        detail: String,
    },
    Refused {
        reason: String,
    },
    /// LLVM IR shards emitted and verified cleanly by `opt -passes=verify`.
    IrVerified {
        shards: usize,
    },
    /// Emitted LLVM IR failed `opt -passes=verify` validation!
    InvalidIr {
        detail: String,
    },
    Missing,
}

impl Outcome {
    pub fn tag(&self) -> &'static str {
        match self {
            Self::Value { .. } => "value",
            Self::Trap { .. } => "trap",
            Self::SafetyViolation { .. } => "safety_violation",
            Self::Failed { .. } => "failed",
            Self::Timeout => "timeout",
            Self::Crash { .. } => "crash",
            Self::Gap { .. } => "gap",
            Self::Refused { .. } => "refused",
            Self::IrVerified { .. } => "ir_verified",
            Self::InvalidIr { .. } => "invalid_ir",
            Self::Missing => "missing",
        }
    }

    pub fn summary(&self) -> String {
        match self {
            Self::Value { value } => format!("value({value})"),
            Self::Trap { trap } => format!("trap({trap})"),
            Self::SafetyViolation { signal, detail } => {
                format!("SAFETY({signal}: {})", first_line(detail))
            }
            Self::Failed { detail } => format!("failed({})", first_line(detail)),
            Self::Timeout => "timeout".to_string(),
            Self::Crash { detail } => format!("crash({})", first_line(detail)),
            Self::Gap { detail } => format!("gap({})", first_line(detail)),
            Self::Refused { reason } => format!("refused({})", first_line(reason)),
            Self::IrVerified { shards } => format!("ir_verified({shards}_shards)"),
            Self::InvalidIr { detail } => format!("INVALID_IR({})", first_line(detail)),
            Self::Missing => "missing".to_string(),
        }
    }

    pub fn is_safety_violation(&self) -> bool {
        matches!(self, Self::SafetyViolation { .. })
    }

    pub fn is_verdict(&self) -> bool {
        matches!(
            self,
            Self::Value { .. } | Self::Trap { .. } | Self::Failed { .. }
        )
    }
}

/// High-level bug classification for triage & deduplication.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FindingKind {
    /// Safe Blood code (no std.Unsafe) triggered ASan, guard-page SIGSEGV, runtime ownership
    /// trap (use_after_free / double_free / empty_read / change_under_view), or scrub UAF diff.
    SoundnessMemorySafety,
    /// Compiler crashed or emitted malformed JSON / ICE on valid or adversarial source.
    CompilerCrash,
    /// Two backends disagreed on exact value or trap kind (miscompile / prover unsoundness).
    BackendMismatch,
    /// An internal property/roundtrip/algebraic `assert` failed unanimously across backends.
    PropertyAssertionFailed,
    /// Compiler emitted invalid LLVM IR rejected by `opt -passes=verify`.
    InvalidLlvmIr,
    /// Equivalence-preserving metamorphic transform flipped `blood check` accept -> reject.
    MetamorphicCheckFlip,
    /// Equivalence-preserving metamorphic transform changed the runtime checksum.
    MetamorphicValueFlip,
    /// Super-quadratic compiler wall-time or memory (RSS) blowup across scaling parameter N.
    ComplexityBlowup,
    /// Unexpected timeout on a guaranteed-terminating generated program.
    Timeout,
}

#[derive(Debug, Clone)]
pub struct RunnerConfig {
    pub compiler: PathBuf,
    pub std_store: Option<PathBuf>,
    pub blood_cc: Option<PathBuf>,
    pub work_root: Option<PathBuf>,
    /// Optional SanitizerCoverage-instrumented Blood compiler binary (`blood-cov`).
    pub cov_compiler: Option<PathBuf>,
    /// When set on a coverage-traced runner, writes `BSCOV001` edge bitsets here.
    pub cov_out: Option<PathBuf>,
    pub timeout_sec: u64,
    pub jobs: usize,
}

impl Default for RunnerConfig {
    fn default() -> Self {
        Self {
            compiler: PathBuf::from("blood"),
            std_store: None,
            blood_cc: None,
            work_root: None,
            cov_compiler: None,
            cov_out: None,
            timeout_sec: 20,
            jobs: 2,
        }
    }
}

impl RunnerConfig {
    /// Construct a `RunnerConfig` directly from a `bs_toolchain::ToolchainManifest`.
    pub fn from_manifest(
        manifest: &bs_toolchain::ToolchainManifest,
        timeout_sec: u64,
        jobs: usize,
        work_root: Option<PathBuf>,
    ) -> Self {
        Self {
            compiler: manifest.compiler_bin.clone(),
            std_store: manifest.std_store.clone(),
            blood_cc: manifest.blood_cc.clone(),
            work_root,
            cov_compiler: manifest.cov_compiler_bin.clone(),
            cov_out: None,
            timeout_sec,
            jobs,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckResult {
    pub ok: bool,
    pub crashed: bool,
    pub timed_out: bool,
    pub diagnostics: Vec<String>,
    pub raw_stdout: String,
    pub raw_stderr: String,
    #[serde(default)]
    pub elapsed_ms: u128,
    #[serde(default)]
    pub peak_rss_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModeRun {
    pub mode: OracleMode,
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub parse_error: Option<String>,
    pub outcomes: Vec<Outcome>,
    pub raw_details: Vec<String>,
    pub stderr: String,
}

#[derive(Debug, Deserialize)]
struct CheckJsonAny {
    ok: bool,
    #[serde(default)]
    diagnostics: Vec<serde_json::Value>,
    #[serde(default)]
    message: String,
    #[serde(default)]
    error: String,
    #[serde(default)]
    why: String,
    #[serde(default)]
    peak_rss_bytes: u64,
}

#[derive(Debug, Deserialize)]
struct TestJson {
    #[serde(default)]
    choices: Vec<ChoiceJson>,
    #[serde(default)]
    refusals: Vec<RefusalJson>,
}

#[derive(Debug, Deserialize)]
struct ChoiceJson {
    name: String,
    #[serde(default)]
    refusal: String,
    observation: Option<ObsJson>,
}

#[derive(Debug, Deserialize)]
struct ObsJson {
    #[serde(default)]
    engine: String,
    #[serde(default)]
    stop: String,
    #[serde(default)]
    detail: String,
    #[serde(default)]
    stdout: String,
    #[serde(default)]
    stderr: String,
    #[serde(default)]
    cutover: String,
}

#[derive(Debug, Deserialize)]
struct RefusalJson {
    name: String,
    why: String,
}

pub struct Runner {
    cfg: RunnerConfig,
}

impl Runner {
    pub fn new(cfg: RunnerConfig) -> Self {
        Self { cfg }
    }

    pub fn config(&self) -> &RunnerConfig {
        &self.cfg
    }

    /// Create an isolated scratch directory under `cfg.work_root` (disk-backed!) when configured,
    /// avoiding RAM-backed `/tmp` tmpfs exhaustion during long fuzzing sessions.
    pub fn make_temp_dir(&self) -> Result<TempDir> {
        if let Some(ref root) = self.cfg.work_root {
            fs::create_dir_all(root)
                .with_context(|| format!("create work_root {}", root.display()))?;
            tempfile::tempdir_in(root)
                .with_context(|| format!("create temp dir in {}", root.display()))
        } else {
            TempDir::new().context("create temp dir")
        }
    }

    pub fn write_package(dir: &Path, pkg_name: &str, source: &str) -> Result<()> {
        let src_dir = dir.join("src");
        fs::create_dir_all(&src_dir)?;
        fs::write(
            dir.join("package.blood"),
            format!("Package {{ name: \"{pkg_name}\" }}\n"),
        )?;
        fs::write(src_dir.join("main.blood"), source)?;
        Ok(())
    }

    pub fn write_multi_file_package(
        dir: &Path,
        pkg_name: &str,
        files: &[(String, String)],
    ) -> Result<()> {
        fs::create_dir_all(dir)?;
        fs::write(
            dir.join("package.blood"),
            format!("Package {{ name: \"{pkg_name}\" }}\n"),
        )?;
        for (rel, content) in files {
            let p = dir.join(rel);
            if let Some(parent) = p.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(p, content)?;
        }
        Ok(())
    }

    /// Write a 2-package Blood workspace (`lib_pkg` + `app_pkg` depending on `lib_pkg`) for
    /// cross-package metamorphic testing (`#12558` class).
    pub fn write_two_package_workspace(
        root: &Path,
        lib_name: &str,
        lib_src: &str,
        app_name: &str,
        app_src: &str,
    ) -> Result<()> {
        let lib_dir = root.join("lib_pkg").join("src");
        let app_dir = root.join("app_pkg").join("src");
        fs::create_dir_all(&lib_dir)?;
        fs::create_dir_all(&app_dir)?;
        fs::write(
            root.join("workspace.blood"),
            "Workspace { members: [\"lib_pkg\", \"app_pkg\"] }\n",
        )?;
        fs::write(
            root.join("lib_pkg").join("package.blood"),
            format!("Package {{ name: \"{lib_name}\" }}\n"),
        )?;
        fs::write(lib_dir.join("main.blood"), lib_src)?;
        fs::write(
            root.join("app_pkg").join("package.blood"),
            format!("Package {{ name: \"{app_name}\", deps: [Dep {{ name: \"{lib_name}\" }}] }}\n"),
        )?;
        fs::write(app_dir.join("main.blood"), app_src)?;
        Ok(())
    }

    fn base_cmd_opts(
        &self,
        workdir: &Path,
        db: &Path,
        extra_env: &[(&str, &str)],
        all_errors: bool,
        disable_verdict_cache: bool,
    ) -> Command {
        let mut cmd = Command::new(&self.cfg.compiler);
        cmd.current_dir(workdir);
        for key in [
            "BLOOD_DEV_BACKEND",
            "BLOOD_DEV_STRICT",
            "BLOOD_DEV_FRESH",
            "BLOOD_DEV_JIT",
            "BLOOD_DEV_STATS",
            "BLOOD_TEST_VM",
            "BLOOD_DB",
            "BLOOD_BRANCH",
            "BLOOD_RT_SCRUB",
            "BLOOD_RT_NOCACHE",
            "BLOOD_RT_GUARD",
            "BLOOD_RT_GUARD_UNDERFLOW",
            "BLOOD_NO_VERDICT_CACHE",
        ] {
            cmd.env_remove(key);
        }
        cmd.env("LC_ALL", "C.UTF-8");
        if disable_verdict_cache {
            cmd.env("BLOOD_NO_VERDICT_CACHE", "1");
        }
        cmd.env("BLOOD_BACKTRACE", "1");
        cmd.env("BLOOD_JOBS", self.cfg.jobs.max(1).to_string());
        if let Some(std_store) = &self.cfg.std_store {
            cmd.env("BLOOD_STD_STORE", std_store);
        }
        if let Some(cc) = &self.cfg.blood_cc {
            cmd.env("BLOOD_CC", cc);
        }
        cmd.env_remove(bs_toolchain::COV_OUT_ENV);
        if let Some(cov_out) = &self.cfg.cov_out {
            cmd.env(bs_toolchain::COV_OUT_ENV, cov_out);
        }
        for (k, v) in extra_env {
            cmd.env(k, v);
        }
        cmd.arg("--db").arg(db).arg("--json");
        if all_errors {
            cmd.arg("--all-errors");
        }
        cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
        cmd
    }

    /// Returns `true` when a SanitizerCoverage-instrumented compiler (`cov_compiler`) is configured.
    pub fn has_coverage(&self) -> bool {
        self.cfg.cov_compiler.is_some()
    }

    /// Returns a derived `Runner` targeting `cov_compiler` with `BLOODSMITH_COV_OUT` directed
    /// to `cov_out` (auto-selecting a sibling `std-store` beside `cov_compiler` when present).
    pub fn with_cov_output(&self, cov_out: PathBuf) -> Option<Runner> {
        let cov_bin = self.cfg.cov_compiler.as_ref()?;
        let mut cfg = self.cfg.clone();
        cfg.compiler = cov_bin.clone();
        if let Some(parent) = cov_bin.parent() {
            let sibling_store = parent.join("std-store");
            if sibling_store.exists() {
                cfg.std_store = Some(sibling_store);
            }
        }
        cfg.cov_out = Some(cov_out);
        Some(Runner::new(cfg))
    }

    /// Run `blood check` using `cov_compiler` (when configured) and capture its `BSCOV001` snapshot.
    pub fn run_check_with_coverage(
        &self,
        workdir: &Path,
        db: &Path,
        all_errors: bool,
        wall_sec: u64,
    ) -> Result<(CheckResult, Option<bs_cov::CoverageSnapshot>)> {
        if !self.has_coverage() {
            return Ok((self.run_check(workdir, db, all_errors, wall_sec)?, None));
        }
        let cov_tmp = self.make_temp_dir().context("cov check temp dir")?;
        let cov_path = cov_tmp.path().join("cov.bin");
        let cov_runner = self
            .with_cov_output(cov_path.clone())
            .expect("has_coverage checked");
        let res = cov_runner.run_check(workdir, db, all_errors, wall_sec)?;
        let snap = bs_cov::CoverageSnapshot::read_file(&cov_path).ok();
        Ok((res, snap))
    }

    /// Run any `OracleMode` using `cov_compiler` (when configured) and capture its `BSCOV001` snapshot.
    pub fn run_mode_with_coverage(
        &self,
        workdir: &Path,
        db: &Path,
        mode: OracleMode,
        slot_count: usize,
    ) -> Result<(ModeRun, Option<bs_cov::CoverageSnapshot>)> {
        if !self.has_coverage() {
            return Ok((self.run_mode(workdir, db, mode, slot_count)?, None));
        }
        let cov_tmp = self.make_temp_dir().context("cov mode temp dir")?;
        let cov_path = cov_tmp.path().join("cov.bin");
        let cov_runner = self
            .with_cov_output(cov_path.clone())
            .expect("has_coverage checked");
        let res = cov_runner.run_mode(workdir, db, mode, slot_count)?;
        let snap = bs_cov::CoverageSnapshot::read_file(&cov_path).ok();
        Ok((res, snap))
    }

    fn base_cmd(
        &self,
        workdir: &Path,
        db: &Path,
        extra_env: &[(&str, &str)],
        all_errors: bool,
    ) -> Command {
        self.base_cmd_opts(workdir, db, extra_env, all_errors, true)
    }

    pub fn run_check(
        &self,
        workdir: &Path,
        db: &Path,
        all_errors: bool,
        wall_sec: u64,
    ) -> Result<CheckResult> {
        let mut cmd = self.base_cmd(workdir, db, &[], all_errors);
        cmd.arg("check");
        let out = run_with_timeout(cmd, Duration::from_secs(wall_sec.max(5)))?;
        let proc_rss_bytes = out.peak_rss_kb.saturating_mul(1024);
        if out.timed_out {
            return Ok(CheckResult {
                ok: false,
                crashed: false,
                timed_out: true,
                diagnostics: vec!["blood check timed out".to_string()],
                raw_stdout: out.stdout,
                raw_stderr: out.stderr,
                elapsed_ms: out.elapsed_ms,
                peak_rss_bytes: proc_rss_bytes,
            });
        }
        if let Some(parsed) = parse_last_json::<CheckJsonAny>(&out.stdout) {
            let mut diags = Vec::new();
            for v in parsed.diagnostics {
                if let Some(s) = v.as_str() {
                    diags.push(s.to_string());
                } else if let Some(obj) = v.as_object() {
                    let code = obj.get("code").and_then(|x| x.as_str()).unwrap_or("");
                    let msg = obj.get("message").and_then(|x| x.as_str()).unwrap_or("");
                    let sym = obj.get("symbol").and_then(|x| x.as_str()).unwrap_or("");
                    diags.push(format!("{code} ({sym}): {msg}"));
                }
            }
            if diags.is_empty() && !parsed.ok {
                for fallback in [&parsed.message, &parsed.error, &parsed.why] {
                    if !fallback.trim().is_empty() {
                        diags.push(fallback.trim().to_string());
                        break;
                    }
                }
            }
            let crashed = out.exit_code.is_none()
                || out.stderr.contains("blood trap:")
                || out.stderr.contains("AddressSanitizer");
            return Ok(CheckResult {
                ok: parsed.ok && out.exit_code == Some(0) && !crashed,
                crashed,
                timed_out: false,
                diagnostics: diags,
                raw_stdout: out.stdout,
                raw_stderr: out.stderr,
                elapsed_ms: out.elapsed_ms,
                peak_rss_bytes: parsed.peak_rss_bytes.max(proc_rss_bytes),
            });
        }
        Ok(CheckResult {
            ok: false,
            crashed: true,
            timed_out: false,
            diagnostics: vec![format!(
                "non-json check output (exit={:?}): {}",
                out.exit_code,
                first_line(&out.stderr)
            )],
            raw_stdout: out.stdout,
            raw_stderr: out.stderr,
            elapsed_ms: out.elapsed_ms,
            peak_rss_bytes: proc_rss_bytes,
        })
    }

    pub fn run_mode(
        &self,
        workdir: &Path,
        db: &Path,
        mode: OracleMode,
        slot_count: usize,
    ) -> Result<ModeRun> {
        self.run_mode_opts(workdir, db, mode, slot_count, true, true)
    }

    /// Run `blood test` with full control over verdict caching and x64 fresh-provider mode
    /// (for warm-vs-cold incremental cache fuzzing!).
    pub fn run_mode_opts(
        &self,
        workdir: &Path,
        db: &Path,
        mode: OracleMode,
        slot_count: usize,
        disable_verdict_cache: bool,
        x64_fresh: bool,
    ) -> Result<ModeRun> {
        if mode.is_ir_only() {
            return self.run_ir_verify_mode(workdir, db, mode, slot_count);
        }
        let mut extra_env: Vec<(&str, &str)> = Vec::new();
        match mode {
            OracleMode::Vm => {}
            OracleMode::LlvmDev => extra_env.push(("BLOOD_DEV_BACKEND", "llvm")),
            OracleMode::LlvmRel => {}
            OracleMode::X64 => {
                extra_env.push(("BLOOD_DEV_BACKEND", "x64"));
                extra_env.push(("BLOOD_DEV_STRICT", "1"));
                extra_env.push(("BLOOD_DEV_FRESH", if x64_fresh { "1" } else { "0" }));
            }
            OracleMode::AsanDev | OracleMode::AsanRel => {
                extra_env.push(("BLOOD_RT_SCRUB", "1"));
                extra_env.push(("BLOOD_RT_NOCACHE", "1"));
                extra_env.push((
                    "ASAN_OPTIONS",
                    "detect_leaks=0:abort_on_error=1:halt_on_error=1",
                ));
            }
            OracleMode::Guard | OracleMode::GuardUnderflow => {
                extra_env.push(("BLOOD_RT_SCRUB", "1"));
                extra_env.push(("BLOOD_RT_NOCACHE", "1"));
            }
            OracleMode::ScrubDev => {
                extra_env.push(("BLOOD_DEV_BACKEND", "llvm"));
                extra_env.push(("BLOOD_RT_SCRUB", "1"));
                extra_env.push(("BLOOD_RT_NOCACHE", "1"));
            }
            OracleMode::ScrubRel => {
                extra_env.push(("BLOOD_RT_SCRUB", "1"));
                extra_env.push(("BLOOD_RT_NOCACHE", "1"));
            }
            OracleMode::Ubsan => {
                extra_env.push(("BLOOD_RT_SCRUB", "1"));
            }
            OracleMode::LlvmIrVerify
            | OracleMode::LlvmIrRel
            | OracleMode::Wasm32
            | OracleMode::LlvmLtoThin
            | OracleMode::BloodLint => unreachable!(),
        }

        let per_test = self.cfg.timeout_sec.clamp(2, 600);
        let wall = (per_test.saturating_mul(slot_count.max(1) as u64) + 30).min(1800);
        let mut cmd = self.base_cmd_opts(workdir, db, &extra_env, false, disable_verdict_cache);
        cmd.arg("test");
        match mode {
            OracleMode::Vm => {
                cmd.args(["--engine", "vm"]);
            }
            OracleMode::LlvmDev | OracleMode::X64 | OracleMode::ScrubDev => {
                cmd.args(["--engine", "native"]);
            }
            OracleMode::LlvmRel | OracleMode::ScrubRel => {
                cmd.args(["--engine", "native", "--release"]);
            }
            OracleMode::AsanDev => {
                cmd.args(["--engine", "native", "--asan"]);
            }
            OracleMode::AsanRel => {
                cmd.args(["--engine", "native", "--release", "--asan"]);
            }
            OracleMode::Guard => {
                cmd.args(["--engine", "native", "--guard"]);
            }
            OracleMode::GuardUnderflow => {
                cmd.args(["--engine", "native", "--guard=underflow"]);
            }
            OracleMode::Ubsan => {
                cmd.args(["--engine", "native", "--ubsan"]);
            }
            OracleMode::LlvmIrVerify
            | OracleMode::LlvmIrRel
            | OracleMode::Wasm32
            | OracleMode::LlvmLtoThin
            | OracleMode::BloodLint => unreachable!(),
        }
        cmd.args(["--timeout", &per_test.to_string()]);

        let out = run_with_timeout(cmd, Duration::from_secs(wall))?;
        if out.timed_out {
            return Ok(ModeRun {
                mode,
                exit_code: None,
                timed_out: true,
                parse_error: None,
                outcomes: vec![Outcome::Timeout; slot_count],
                raw_details: vec![format!("process timed out after {wall}s"); slot_count],
                stderr: out.stderr,
            });
        }

        let Some(parsed) = parse_last_json::<TestJson>(&out.stdout) else {
            let err = format!(
                "failed to decode test JSON (exit={:?}): {}",
                out.exit_code,
                first_line(&out.stderr)
            );
            let outcome = if looks_like_memory_safety_crash(&out.stderr, &out.stdout) {
                Outcome::SafetyViolation {
                    signal: "process_memory_error".to_string(),
                    detail: format!("{}\n{}", out.stderr, out.stdout),
                }
            } else {
                Outcome::Crash {
                    detail: err.clone(),
                }
            };
            return Ok(ModeRun {
                mode,
                exit_code: out.exit_code,
                timed_out: false,
                parse_error: Some(err),
                outcomes: vec![outcome; slot_count],
                raw_details: vec![out.stderr.clone(); slot_count],
                stderr: out.stderr,
            });
        };

        let mut outcomes = vec![Outcome::Missing; slot_count];
        let mut raw_details = vec![String::new(); slot_count];
        let mut global_refusal: Option<String> = None;

        for rf in &parsed.refusals {
            if matches!(rf.name.as_str(), "request" | "selection" | "execution") {
                global_refusal = Some(rf.why.clone());
            } else if let Some(slot) = slot_from_test_name(&rf.name) {
                if slot < slot_count {
                    outcomes[slot] = Outcome::Refused {
                        reason: rf.why.clone(),
                    };
                    raw_details[slot] = rf.why.clone();
                }
            }
        }

        let exp_engine = mode.expected_engine();
        for ch in &parsed.choices {
            let Some(slot) = slot_from_test_name(&ch.name) else {
                continue;
            };
            if slot >= slot_count {
                continue;
            }
            if !ch.refusal.is_empty() {
                outcomes[slot] = Outcome::Refused {
                    reason: ch.refusal.clone(),
                };
                raw_details[slot] = ch.refusal.clone();
                continue;
            }
            match &ch.observation {
                Some(obs) => {
                    let combined = combine_obs_detail(obs);
                    outcomes[slot] = normalize_observation(obs, exp_engine, &combined);
                    raw_details[slot] = combined;
                }
                None => {
                    outcomes[slot] = Outcome::Refused {
                        reason: "missing observation".to_string(),
                    };
                }
            }
        }

        if let Some(reason) = global_refusal {
            for i in 0..slot_count {
                if matches!(outcomes[i], Outcome::Missing) {
                    outcomes[i] = Outcome::Refused {
                        reason: reason.clone(),
                    };
                    raw_details[i] = reason.clone();
                }
            }
        }

        Ok(ModeRun {
            mode,
            exit_code: out.exit_code,
            timed_out: false,
            parse_error: None,
            outcomes,
            raw_details,
            stderr: out.stderr,
        })
    }

    /// Emit LLVM IR (`--emit ir`, host or `--target wasm32-unknown-unknown`) and run
    /// `/usr/bin/opt -passes=verify -disable-output` on every emitted `.ll` shard!
    fn run_ir_verify_mode(
        &self,
        workdir: &Path,
        db: &Path,
        mode: OracleMode,
        slot_count: usize,
    ) -> Result<ModeRun> {
        if mode == OracleMode::BloodLint {
            return self.run_lint_mode(workdir, db, slot_count);
        }
        // Prepare an isolated copy with a synthetic `pub fn main() -> u8` entry if the package
        // does not already define `fn main(`.
        let main_path = workdir.join("src").join("main.blood");
        let orig_src = fs::read_to_string(&main_path).unwrap_or_default();
        let ns = orig_src
            .lines()
            .find_map(|l| l.trim().strip_prefix("namespace "))
            .map(|s| s.trim().to_string())
            .unwrap_or_else(|| "bsfuzz".to_string());

        let ir_tmp = self.make_temp_dir().context("ir verify temp dir")?;
        let ir_pkg = ir_tmp.path().join("pkg");
        let ir_db = ir_tmp.path().join("db");
        let ir_out = ir_tmp.path().join("ir_shards");
        let mut src_for_ir = orig_src.clone();
        if !src_for_ir.contains("fn main(") {
            let mut calls = String::new();
            for s in 0..slot_count {
                if src_for_ir.contains(&format!("fn case_{s}(")) {
                    calls.push_str(&format!("    h = h ^ case_{s}()\n"));
                }
            }
            if calls.is_empty() {
                calls.push_str("    h = 0u64\n");
            }
            let body = if src_for_ir.contains("needs { std.tasks.Tasks }") {
                format!("    provide {{ std.tasks.PoolTasks }} {{\n{calls}    }}\n")
            } else {
                calls
            };
            src_for_ir.push_str(&format!(
                "\npub fn main() -> u8 {{\n    let h: u64 = 0u64\n{body}    if h == 0u64 {{ 0u8 }} else {{ 1u8 }}\n}}\n"
            ));
        }
        let pkg_name = fs::read_to_string(workdir.join("package.blood"))
            .ok()
            .and_then(|s| s.split('"').nth(1).map(|x| x.to_string()))
            .unwrap_or_else(|| "bsfuzz".to_string());
        Self::write_package(&ir_pkg, &pkg_name, &src_for_ir)?;
        let _ = db; // Use fresh `ir_db` so synthetic `main` never perturbs caller's `db`.

        let entry_sym = format!("{ns}.main");
        let mut cmd = Command::new(&self.cfg.compiler);
        cmd.current_dir(&ir_pkg);
        for key in ["BLOOD_DEV_BACKEND", "BLOOD_DB", "BLOOD_NO_VERDICT_CACHE"] {
            cmd.env_remove(key);
        }
        cmd.env("LC_ALL", "C.UTF-8");
        cmd.env("BLOOD_BACKTRACE", "1");
        cmd.env("BLOOD_JOBS", self.cfg.jobs.max(1).to_string());
        if let Some(std_store) = &self.cfg.std_store {
            cmd.env("BLOOD_STD_STORE", std_store);
        }
        if let Some(cc) = &self.cfg.blood_cc {
            cmd.env("BLOOD_CC", cc);
        }
        cmd.env_remove(bs_toolchain::COV_OUT_ENV);
        if let Some(cov_out) = &self.cfg.cov_out {
            cmd.env(bs_toolchain::COV_OUT_ENV, cov_out);
        }
        cmd.arg("--db").arg(&ir_db).arg("build");
        match mode {
            OracleMode::Wasm32 => {
                cmd.args(["--target", "wasm32-unknown-unknown", "--emit", "ir"]);
            }
            OracleMode::LlvmIrRel => {
                cmd.args(["--release", "--emit", "ir"]);
            }
            OracleMode::LlvmLtoThin => {
                cmd.args(["--release", "--lto=thin", "--opt=3"]);
            }
            _ => {
                cmd.args(["--emit", "ir"]);
            }
        }
        cmd.args([&entry_sym, "-o"])
            .arg(&ir_out)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let wall = (self.cfg.timeout_sec + 35).max(30);
        let out = run_with_timeout(cmd, Duration::from_secs(wall))?;
        if out.timed_out {
            return Ok(ModeRun {
                mode,
                exit_code: None,
                timed_out: true,
                parse_error: None,
                outcomes: vec![Outcome::Timeout; slot_count],
                raw_details: vec![format!("emit-ir timed out after {wall}s"); slot_count],
                stderr: out.stderr,
            });
        }

        let combined = format!("{}\n{}", out.stderr, out.stdout);
        if out.exit_code != Some(0) {
            let outcome = if combined.contains("blood trap:")
                || combined.contains("panic")
                || combined.contains("ICE")
                || out.exit_code.is_none()
                || looks_like_memory_safety_crash(&out.stderr, &out.stdout)
            {
                Outcome::Crash {
                    detail: format!(
                        "emit-ir failed (exit={:?}): {}",
                        out.exit_code,
                        combined.trim()
                    ),
                }
            } else if mode == OracleMode::Wasm32
                && (combined.contains("unsupported on wasm")
                    || combined.contains("not available on wasm")
                    || combined.contains("target"))
            {
                Outcome::Refused {
                    reason: first_line(&combined),
                }
            } else {
                Outcome::Crash {
                    detail: format!(
                        "emit-ir error (exit={:?}): {}",
                        out.exit_code,
                        combined.trim()
                    ),
                }
            };
            return Ok(ModeRun {
                mode,
                exit_code: out.exit_code,
                timed_out: false,
                parse_error: None,
                outcomes: vec![outcome; slot_count],
                raw_details: vec![combined; slot_count],
                stderr: out.stderr,
            });
        }

        if mode == OracleMode::LlvmLtoThin {
            return Ok(ModeRun {
                mode,
                exit_code: Some(0),
                timed_out: false,
                parse_error: None,
                outcomes: vec![Outcome::IrVerified { shards: 1 }; slot_count],
                raw_details: vec!["lto-thin build succeeded".to_string(); slot_count],
                stderr: out.stderr,
            });
        }

        // Collect all emitted `.ll` shards and verify each with `/usr/bin/opt -passes=verify -disable-output`.
        let mut ll_files = Vec::new();
        if ir_out.is_file() {
            ll_files.push(ir_out.clone());
        } else if ir_out.is_dir() {
            if let Ok(rd) = fs::read_dir(&ir_out) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("ll") {
                        ll_files.push(p);
                    }
                }
            }
        }
        ll_files.sort();
        if ll_files.is_empty() {
            return Ok(ModeRun {
                mode,
                exit_code: out.exit_code,
                timed_out: false,
                parse_error: None,
                outcomes: vec![
                    Outcome::Crash {
                        detail: format!("emit-ir produced 0 .ll files: {}", combined.trim()),
                    };
                    slot_count
                ],
                raw_details: vec![combined; slot_count],
                stderr: out.stderr,
            });
        }

        let opt_bin = if Path::new("/usr/bin/opt").is_file() {
            "/usr/bin/opt"
        } else {
            "opt"
        };
        for ll in &ll_files {
            let mut vcmd = Command::new(opt_bin);
            vcmd.args(["-passes=verify", "-disable-output"])
                .arg(ll)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            let vout = run_with_timeout(vcmd, Duration::from_secs(20))?;
            if vout.exit_code != Some(0) {
                let detail = format!(
                    "opt -passes=verify failed on {}: {}",
                    ll.file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("shard.ll"),
                    vout.stderr.trim()
                );
                return Ok(ModeRun {
                    mode,
                    exit_code: vout.exit_code,
                    timed_out: vout.timed_out,
                    parse_error: None,
                    outcomes: vec![
                        Outcome::InvalidIr {
                            detail: detail.clone()
                        };
                        slot_count
                    ],
                    raw_details: vec![detail; slot_count],
                    stderr: vout.stderr,
                });
            }
        }

        Ok(ModeRun {
            mode,
            exit_code: Some(0),
            timed_out: false,
            parse_error: None,
            outcomes: vec![
                Outcome::IrVerified {
                    shards: ll_files.len()
                };
                slot_count
            ],
            raw_details: vec![format!("verified {} .ll shards", ll_files.len()); slot_count],
            stderr: out.stderr,
        })
    }

    /// Run `blood --json lint` and flag any compiler crash, trap, or malformed non-JSON exit.
    fn run_lint_mode(&self, workdir: &Path, db: &Path, slot_count: usize) -> Result<ModeRun> {
        let mut cmd = self.base_cmd(workdir, db, &[], false);
        cmd.arg("lint");
        let wall = (self.cfg.timeout_sec + 15).max(20);
        let out = run_with_timeout(cmd, Duration::from_secs(wall))?;
        if out.timed_out {
            return Ok(ModeRun {
                mode: OracleMode::BloodLint,
                exit_code: None,
                timed_out: true,
                parse_error: None,
                outcomes: vec![Outcome::Timeout; slot_count],
                raw_details: vec![format!("blood lint timed out after {wall}s"); slot_count],
                stderr: out.stderr,
            });
        }
        let crashed = out.exit_code.is_none()
            || matches!(out.exit_code, Some(c) if c >= 2)
            || out.stderr.contains("blood trap:")
            || looks_like_memory_safety_crash(&out.stderr, &out.stdout)
            || parse_last_json::<serde_json::Value>(&out.stdout).is_none();
        if crashed {
            let detail = format!(
                "blood lint crashed (exit={:?}): {}",
                out.exit_code,
                first_line(&out.stderr)
            );
            return Ok(ModeRun {
                mode: OracleMode::BloodLint,
                exit_code: out.exit_code,
                timed_out: false,
                parse_error: None,
                outcomes: vec![
                    Outcome::Crash {
                        detail: detail.clone()
                    };
                    slot_count
                ],
                raw_details: vec![detail; slot_count],
                stderr: out.stderr,
            });
        }
        Ok(ModeRun {
            mode: OracleMode::BloodLint,
            exit_code: out.exit_code,
            timed_out: false,
            parse_error: None,
            outcomes: vec![Outcome::IrVerified { shards: 1 }; slot_count],
            raw_details: vec!["lint ok".to_string(); slot_count],
            stderr: out.stderr,
        })
    }

    /// Run a single self-contained `.blood` source across all requested modes in an isolated temp dir.
    pub fn evaluate_single(
        &self,
        source: &str,
        modes: &[OracleMode],
    ) -> Result<(CheckResult, Vec<ModeRun>)> {
        let tmp = self.make_temp_dir().context("create temp dir")?;
        let workdir = tmp.path().join("pkg");
        let db = tmp.path().join("db");
        Self::write_package(&workdir, "bs_eval", source)?;
        let check = self.run_check(&workdir, &db, false, self.cfg.timeout_sec + 15)?;
        if !check.ok {
            return Ok((check, Vec::new()));
        }
        let mut runs = Vec::with_capacity(modes.len());
        for &m in modes {
            runs.push(self.run_mode(&workdir, &db, m, 1)?);
        }
        Ok((check, runs))
    }

    /// Evaluate a typed `bs_ast::Program` across all requested oracle modes.
    pub fn evaluate_program(
        &self,
        program: &bs_ast::Program,
        modes: &[OracleMode],
    ) -> Result<(CheckResult, Vec<ModeRun>)> {
        let src = program.render_standalone();
        self.evaluate_single(&src, modes)
    }

    /// Execute an EMI-instrumented probe program in Blood's VM and parse the 64-bit branch-hit bitmask.
    pub fn run_emi_probe(&self, probe: &bs_ast::Program) -> Result<Option<u64>> {
        let src = probe.render_standalone();
        let (ck, runs) = self.evaluate_single(&src, &[OracleMode::Vm])?;
        if !ck.ok || runs.is_empty() {
            return Ok(None);
        }
        match &runs[0].outcomes[0] {
            Outcome::Value { value } => Ok(value.parse::<u64>().ok()),
            _ => Ok(None),
        }
    }

    /// Execute `blood run --dev <entry>` (used by incremental fuzzing alongside `blood test`!).
    pub fn run_dev_binary(
        &self,
        workdir: &Path,
        db: &Path,
        entry: &str,
        x64: bool,
        fresh: bool,
    ) -> Result<Outcome> {
        let mut extra_env: Vec<(&str, &str)> = Vec::new();
        if x64 {
            extra_env.push(("BLOOD_DEV_BACKEND", "x64"));
            extra_env.push(("BLOOD_DEV_STRICT", "1"));
            extra_env.push(("BLOOD_DEV_FRESH", if fresh { "1" } else { "0" }));
        } else {
            extra_env.push(("BLOOD_DEV_BACKEND", "llvm"));
        }
        let mut cmd = Command::new(&self.cfg.compiler);
        cmd.current_dir(workdir);
        for key in [
            "BLOOD_DEV_BACKEND",
            "BLOOD_DEV_STRICT",
            "BLOOD_DEV_FRESH",
            "BLOOD_DB",
            "BLOOD_NO_VERDICT_CACHE",
        ] {
            cmd.env_remove(key);
        }
        cmd.env("LC_ALL", "C.UTF-8");
        cmd.env("BLOOD_BACKTRACE", "1");
        cmd.env("BLOOD_JOBS", self.cfg.jobs.max(1).to_string());
        if let Some(std_store) = &self.cfg.std_store {
            cmd.env("BLOOD_STD_STORE", std_store);
        }
        if let Some(cc) = &self.cfg.blood_cc {
            cmd.env("BLOOD_CC", cc);
        }
        for (k, v) in extra_env {
            cmd.env(k, v);
        }
        cmd.arg("--db").arg(db).args(["run", "--dev", entry]);
        cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
        let out = run_with_timeout(cmd, Duration::from_secs(self.cfg.timeout_sec + 25))?;
        if out.timed_out {
            return Ok(Outcome::Timeout);
        }
        let combined = format!("{}\n{}", out.stderr, out.stdout);
        if looks_like_memory_safety_crash(&out.stderr, &out.stdout) {
            return Ok(Outcome::SafetyViolation {
                signal: extract_signal_tag(&combined),
                detail: combined,
            });
        }
        match out.exit_code {
            Some(code) if (0..128).contains(&code) => Ok(Outcome::Value {
                value: format!("exit:{code}"),
            }),
            Some(code) => Ok(Outcome::SafetyViolation {
                signal: format!("signal_{}", code - 128),
                detail: combined,
            }),
            None => Ok(Outcome::SafetyViolation {
                signal: "terminated_by_signal".to_string(),
                detail: combined,
            }),
        }
    }
}

/// Inspect outcomes across modes for slot `slot` and classify if there is a bug finding.
pub fn analyze_slot(runs: &[ModeRun], slot: usize) -> Option<(FindingKind, String)> {
    if runs.is_empty() {
        return None;
    }
    // Priority 1: Any memory-safety violation in safe code!
    for r in runs {
        if let Outcome::SafetyViolation { signal, .. } = &r.outcomes[slot] {
            return Some((
                FindingKind::SoundnessMemorySafety,
                format!("soundness:{}:{}", r.mode.name(), signal),
            ));
        }
    }
    // Priority 1b: Invalid LLVM IR rejected by `opt -passes=verify`!
    for r in runs {
        if let Outcome::InvalidIr { detail } = &r.outcomes[slot] {
            return Some((
                FindingKind::InvalidLlvmIr,
                format!("invalid_ir:{}:{}", r.mode.name(), first_line(detail)),
            ));
        }
    }
    // Priority 2: Any crash!
    for r in runs {
        if let Outcome::Crash { detail } = &r.outcomes[slot] {
            return Some((
                FindingKind::CompilerCrash,
                format!("crash:{}:{}", r.mode.name(), first_line(detail)),
            ));
        }
    }
    // Priority 3: Cross-backend value/trap divergence (ignoring IR-only `IrVerified` modes!).
    let exec_runs: Vec<&ModeRun> = runs
        .iter()
        .filter(|r| !matches!(r.outcomes[slot], Outcome::IrVerified { .. }))
        .collect();
    if exec_runs.len() >= 2 {
        let first = &exec_runs[0].outcomes[slot];
        for other in &exec_runs[1..] {
            let cur = &other.outcomes[slot];
            // Ignore intentional harness-only engine policy refusals (e.g. VM-only Deterministic fibers
            // refusing `--engine native` with "use --engine vm", or PoolTasks refusing `--engine vm`).
            let expected_engine_refusal = |o: &Outcome| match o {
                Outcome::Refused { reason } => {
                    reason.contains("use --engine vm")
                        || reason.contains("requires native")
                        || reason.contains("refuses it")
                        || reason.contains("unsupported on wasm")
                }
                _ => false,
            };
            if expected_engine_refusal(first) || expected_engine_refusal(cur) {
                continue;
            }
            if cur != first {
                // If scrub/guard/asan returned a DIFFERENT value than vm/llvm, that strongly signals
                // reading freed 0xDD-scrubbed memory or uninitialized/dangling memory!
                let scrub_diff = matches!(
                    (exec_runs[0].mode, other.mode),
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
                ) && matches!(first, Outcome::Value { .. })
                    && matches!(cur, Outcome::Value { .. });
                let kind = if scrub_diff {
                    FindingKind::SoundnessMemorySafety
                } else {
                    FindingKind::BackendMismatch
                };
                return Some((
                    kind,
                    format!(
                        "{}_vs_{}:{}_vs_{}",
                        exec_runs[0].mode.name(),
                        other.mode.name(),
                        first.tag(),
                        cur.tag()
                    ),
                ));
            }
        }
    }
    // Priority 4: Unanimous internal property assertion failure (not the outer `== 0u64` harness).
    if let Some(first_exec) = exec_runs.first() {
        if let Outcome::Failed { detail } = &first_exec.outcomes[slot] {
            return Some((
                FindingKind::PropertyAssertionFailed,
                format!(
                    "prop_fail:{}:{}",
                    first_exec.mode.name(),
                    first_line(detail)
                ),
            ));
        }
    }
    // Priority 5: Any timeout on a terminating program.
    for r in runs {
        if matches!(r.outcomes[slot], Outcome::Timeout) {
            return Some((FindingKind::Timeout, format!("timeout:{}", r.mode.name())));
        }
    }
    None
}

/// Extract case slot indices mentioned in `--all-errors` check diagnostics (e.g., `case_12` or `c12_`).
pub fn extract_rejected_slots(diagnostics: &[String], slot_count: usize) -> Vec<usize> {
    let mut bad = vec![false; slot_count];
    for d in diagnostics {
        for (idx, flag) in bad.iter_mut().enumerate() {
            if *flag {
                continue;
            }
            let pat_case = format!("case_{idx}");
            let pat_helper = format!("c{idx}_");
            let pat_type = format!("C{idx}_");
            let pat_const = format!("K{idx}_");
            let pat_test = format!("t_{idx}");
            if contains_ident(d, &pat_case)
                || d.contains(&pat_helper)
                || d.contains(&pat_type)
                || d.contains(&pat_const)
                || contains_ident(d, &pat_test)
            {
                *flag = true;
            }
        }
    }
    bad.into_iter()
        .enumerate()
        .filter_map(|(i, is_bad)| is_bad.then_some(i))
        .collect()
}

fn contains_ident(haystack: &str, ident: &str) -> bool {
    let bytes = haystack.as_bytes();
    let mut start = 0;
    while let Some(pos) = haystack[start..].find(ident) {
        let abs = start + pos;
        let end = abs + ident.len();
        let before_ok = abs == 0 || !is_ident_byte(bytes[abs - 1]);
        let after_ok = end == bytes.len() || !is_ident_byte(bytes[end]);
        if before_ok && after_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn combine_obs_detail(obs: &ObsJson) -> String {
    let mut parts = Vec::new();
    if !obs.detail.trim().is_empty() {
        parts.push(obs.detail.trim().to_string());
    }
    if !obs.stderr.trim().is_empty() {
        parts.push(obs.stderr.trim().to_string());
    }
    if !obs.stdout.trim().is_empty() {
        parts.push(obs.stdout.trim().to_string());
    }
    parts.join("\n")
}

fn looks_like_memory_safety_crash(stderr: &str, stdout: &str) -> bool {
    let combined = format!("{stderr}\n{stdout}");
    combined.contains("AddressSanitizer:")
        || combined.contains("ERROR: AddressSanitizer")
        || combined.contains("UndefinedBehaviorSanitizer")
        || combined.contains("ThreadSanitizer:")
        || combined.contains("signal 11")
        || combined.contains("signal 6")
        || combined.contains("signal 7")
        || combined.contains("signal 4")
        || combined.contains("SIGSEGV")
        || combined.contains("SIGABRT")
        || combined.contains("SIGBUS")
        || combined.contains("double free")
        || combined.contains("corrupted")
        || combined.contains("heap-use-after-free")
        || combined.contains("heap-buffer-overflow")
        || combined.contains("stack-use-after-return")
        || combined.contains("stack-use-after-scope")
}

const OWNERSHIP_SAFETY_TRAPS: &[&str] = &[
    "use_after_free",
    "double_free",
    "empty_read",
    "change_under_view",
];

fn normalize_observation(obs: &ObsJson, expected_engine: &str, combined: &str) -> Outcome {
    if !obs.cutover.is_empty() {
        return Outcome::Gap {
            detail: format!("{expected_engine} cutover: {}", obs.cutover),
        };
    }
    if obs.engine != expected_engine {
        return Outcome::Gap {
            detail: format!(
                "engine mismatch: expected {expected_engine}, got {}",
                obs.engine
            ),
        };
    }
    match obs.stop.as_str() {
        "Complete" => Outcome::Value {
            value: "0".to_string(),
        },
        "Timeout" => Outcome::Timeout,
        "Crash" => {
            if let Some(asan_kind) = extract_asan_error(combined) {
                Outcome::SafetyViolation {
                    signal: asan_kind,
                    detail: combined.to_string(),
                }
            } else if looks_like_memory_safety_crash(combined, "") {
                Outcome::SafetyViolation {
                    signal: extract_signal_tag(combined),
                    detail: combined.to_string(),
                }
            } else {
                Outcome::Crash {
                    detail: combined.to_string(),
                }
            }
        }
        "Gap" => Outcome::Gap {
            detail: combined.to_string(),
        },
        "Failed" => {
            if let Some(asan_kind) = extract_asan_error(combined) {
                return Outcome::SafetyViolation {
                    signal: asan_kind,
                    detail: combined.to_string(),
                };
            }
            if let Some(v) = extract_assert_lhs(&obs.detail) {
                return Outcome::Value { value: v };
            }
            if let Some(trap) = extract_trap_kind(combined) {
                if OWNERSHIP_SAFETY_TRAPS.contains(&trap.as_str()) {
                    return Outcome::SafetyViolation {
                        signal: format!("trap:{trap}"),
                        detail: combined.to_string(),
                    };
                }
                return Outcome::Trap { trap };
            }
            Outcome::Failed {
                detail: combined.to_string(),
            }
        }
        other => Outcome::Failed {
            detail: format!("stop={other} {combined}"),
        },
    }
}

fn extract_asan_error(text: &str) -> Option<String> {
    if let Some(pos) = text.find("ERROR: AddressSanitizer: ") {
        let rest = &text[pos + "ERROR: AddressSanitizer: ".len()..];
        let tok: String = rest
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
            .collect();
        if !tok.is_empty() {
            return Some(format!("asan:{tok}"));
        }
        return Some("asan:error".to_string());
    }
    None
}

fn extract_signal_tag(text: &str) -> String {
    for sig in [
        "signal 11",
        "signal 6",
        "signal 7",
        "signal 4",
        "SIGSEGV",
        "SIGABRT",
        "SIGBUS",
    ] {
        if text.contains(sig) {
            return sig.replace(' ', "_").to_lowercase();
        }
    }
    "runtime_crash".to_string()
}

fn extract_assert_lhs(detail: &str) -> Option<String> {
    let (before, _) = detail.split_once(" != 0")?;
    let tail = before.trim().lines().last()?.trim();
    let tok = if let Some((_, after)) = tail.split_once("assertion_failed:") {
        after.trim()
    } else {
        tail
    };
    if !tok.is_empty() && tok.bytes().all(|b| b.is_ascii_digit()) {
        Some(tok.to_string())
    } else {
        None
    }
}

fn extract_trap_kind(text: &str) -> Option<String> {
    if let Some((_, rest)) = text.split_once("blood trap:") {
        let first = rest.trim().lines().next().unwrap_or("").trim();
        let tok: String = first
            .chars()
            .take_while(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == '_')
            .collect();
        if !tok.is_empty() && tok != "assertion_failed" {
            return Some(tok);
        }
    }
    let first = text.trim().lines().next().unwrap_or("").trim();
    let known = [
        "integer_overflow",
        "division_by_zero",
        "shift_out_of_bounds",
        "bounds_check",
        "requires_violation",
        "ensures_violation",
        "arena_out_of_memory",
        "step_budget_exceeded",
        "utf8_boundary",
        "heap_budget_exceeded",
        "buffer_copy_budget_exceeded",
        "empty_read",
        "use_after_free",
        "double_free",
        "change_under_view",
        "deadlock",
    ];
    if known.contains(&first) {
        return Some(first.to_string());
    }
    None
}

fn slot_from_test_name(name: &str) -> Option<usize> {
    let (_, after) = name.split_once(".t_")?;
    after.trim().parse::<usize>().ok()
}

fn first_line(s: &str) -> String {
    s.trim().lines().next().unwrap_or("").trim().to_string()
}

fn parse_last_json<T: for<'de> Deserialize<'de>>(stdout: &str) -> Option<T> {
    let trimmed = stdout.trim();
    if trimmed.starts_with('{') && trimmed.ends_with('}') {
        if let Ok(v) = serde_json::from_str::<T>(trimmed) {
            return Some(v);
        }
    }
    for line in stdout.lines().rev() {
        let t = line.trim();
        if t.starts_with('{') && t.ends_with('}') {
            if let Ok(v) = serde_json::from_str::<T>(t) {
                return Some(v);
            }
        }
    }
    None
}

struct CmdOut {
    exit_code: Option<i32>,
    timed_out: bool,
    stdout: String,
    stderr: String,
    elapsed_ms: u128,
    peak_rss_kb: u64,
}

/// Read peak RSS (`VmHWM:` or `VmRSS:` in KiB) from Linux `/proc/<pid>/status`.
fn read_proc_rss_kb(pid: u32) -> u64 {
    let Ok(text) = fs::read_to_string(format!("/proc/{pid}/status")) else {
        return 0;
    };
    let mut hwm = 0u64;
    let mut rss = 0u64;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            if let Some(val) = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
            {
                hwm = val;
            }
        } else if let Some(rest) = line.strip_prefix("VmRSS:") {
            if let Some(val) = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
            {
                rss = val;
            }
        }
    }
    hwm.max(rss)
}

const MAX_CAPTURE_BYTES: usize = 2 * 1024 * 1024;
const PIPE_JOIN_TIMEOUT: Duration = Duration::from_millis(500);

#[cfg(unix)]
fn kill_process_group(pid: u32) {
    extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    const SIGKILL: i32 = 9;
    if let Ok(pgid) = i32::try_from(pid) {
        if pgid > 0 {
            // SAFETY: sending SIGKILL to the child's dedicated process group (-pgid) created via
            // `CommandExt::process_group(0)` terminates the child and all descendants it spawned.
            unsafe {
                let _ = kill(-pgid, SIGKILL);
            }
        }
    }
}

fn spawn_bounded_pipe_reader<R: std::io::Read + Send + 'static>(
    mut reader: R,
) -> std::sync::mpsc::Receiver<Vec<u8>> {
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        let mut chunk = [0u8; 8192];
        loop {
            match reader.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    buf.extend_from_slice(&chunk[..n]);
                    if buf.len() > MAX_CAPTURE_BYTES * 2 {
                        let excess = buf.len() - MAX_CAPTURE_BYTES;
                        buf.drain(..excess);
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        if buf.len() > MAX_CAPTURE_BYTES {
            let excess = buf.len() - MAX_CAPTURE_BYTES;
            buf.drain(..excess);
        }
        let _ = tx.send(buf);
    });
    rx
}

fn run_with_timeout(mut cmd: Command, limit: Duration) -> Result<CmdOut> {
    cmd.stdin(Stdio::null());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }

    let mut child = cmd.spawn().context("spawn blood command")?;
    let pid = child.id();
    let out_rx = child.stdout.take().map(spawn_bounded_pipe_reader);
    let err_rx = child.stderr.take().map(spawn_bounded_pipe_reader);

    let start = Instant::now();
    let mut timed_out = false;
    let mut peak_rss_kb = 0u64;
    let status = loop {
        peak_rss_kb = peak_rss_kb.max(read_proc_rss_kb(pid));
        match child.try_wait() {
            Ok(Some(st)) => break Some(st),
            Ok(None) => {
                if start.elapsed() >= limit {
                    timed_out = true;
                    #[cfg(unix)]
                    kill_process_group(pid);
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            Err(err) => {
                #[cfg(unix)]
                kill_process_group(pid);
                let _ = child.kill();
                let _ = child.wait();
                return Err(err).context("wait on blood command");
            }
        }
    };

    let elapsed_ms = start.elapsed().as_millis();
    let drain_wait = if timed_out {
        PIPE_JOIN_TIMEOUT
    } else {
        Duration::from_secs(2)
    };
    let stdout = out_rx
        .and_then(|rx| rx.recv_timeout(drain_wait).ok())
        .map(|b| String::from_utf8_lossy(&b).into_owned())
        .unwrap_or_default();
    let stderr = err_rx
        .and_then(|rx| rx.recv_timeout(drain_wait).ok())
        .map(|b| String::from_utf8_lossy(&b).into_owned())
        .unwrap_or_default();
    Ok(CmdOut {
        exit_code: status.and_then(|s| s.code()),
        timed_out,
        stdout,
        stderr,
        elapsed_ms,
        peak_rss_kb,
    })
}

/// Format a map of mode -> outcome summary for repro reports.
pub fn summarize_slot_outcomes(runs: &[ModeRun], slot: usize) -> HashMap<String, String> {
    runs.iter()
        .map(|r| (r.mode.name().to_string(), r.outcomes[slot].summary()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_assert_lhs_and_ownership_traps() {
        assert_eq!(
            extract_assert_lhs("assertion_failed: 123456789 != 0"),
            Some("123456789".to_string())
        );
        let obs = ObsJson {
            engine: "native".to_string(),
            stop: "Failed".to_string(),
            detail: "blood trap: use_after_free in foo at main.blood:12".to_string(),
            stdout: String::new(),
            stderr: String::new(),
            cutover: String::new(),
        };
        let norm = normalize_observation(&obs, "native", &obs.detail);
        assert!(norm.is_safety_violation());
    }

    #[test]
    fn extracts_rejected_case_slots() {
        let diags = vec![
            "[own] view_escapes in fuzz.case_3 at src/main.blood:40".to_string(),
            "[check] type_mismatch in fuzz.c12_helper".to_string(),
        ];
        assert_eq!(extract_rejected_slots(&diags, 16), vec![3, 12]);
    }

    #[cfg(unix)]
    #[test]
    fn run_with_timeout_kills_descendant_process_group_promptly() {
        let mut cmd = Command::new("sh");
        cmd.args(["-c", "sleep 30 & echo started; sleep 30"]);
        cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

        let t0 = Instant::now();
        let out = run_with_timeout(cmd, Duration::from_millis(250)).expect("run_with_timeout");
        let elapsed = t0.elapsed();

        assert!(out.timed_out, "expected command to time out");
        assert!(
            elapsed < Duration::from_secs(3),
            "timed-out command with background descendant holding pipes hung for {elapsed:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn run_with_timeout_caps_large_stdout_memory() {
        // Emit ~3.5 MiB of output (> MAX_CAPTURE_BYTES = 2 MiB) and verify capture is bounded.
        let mut cmd = Command::new("sh");
        cmd.args([
            "-c",
            "head -c 3670016 /dev/zero | tr '\\0' 'A'; echo TAIL_MARKER",
        ]);
        cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

        let out = run_with_timeout(cmd, Duration::from_secs(10)).expect("run_with_timeout");
        assert!(!out.timed_out);
        assert_eq!(out.exit_code, Some(0));
        assert!(
            out.stdout.len() <= MAX_CAPTURE_BYTES,
            "stdout len {} exceeded MAX_CAPTURE_BYTES {}",
            out.stdout.len(),
            MAX_CAPTURE_BYTES
        );
        assert!(
            out.stdout.contains("TAIL_MARKER"),
            "bounded capture must retain output tail"
        );
    }
}
