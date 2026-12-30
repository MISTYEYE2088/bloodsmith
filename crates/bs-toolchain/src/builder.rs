//! Automated, version-pinned Blood compiler build and cache orchestration.

use crate::fs_util::{
    absolutize, default_cache_root, is_executable_file, remove_dir_all_writable,
};
use crate::manifest::{
    probe_blood_version_with_timeout, read_manifest_file, save_manifest, ToolchainManifest,
    MANIFEST_FILE_NAME,
};
use crate::process::{format_failure_diagnostics, run_command_with_timeout};
use crate::sancov::{
    ensure_sancov_cc_wrapper_with_timeout, COV_OUT_ENV, SANCOV_COMPILE_TIMEOUT,
};
use crate::wrapper::ensure_asan_clang_wrapper;
use anyhow::{bail, Context, Result};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const GIT_PROBE_TIMEOUT: Duration = Duration::from_secs(30);
const VERSION_PROBE_MAX_TIMEOUT: Duration = Duration::from_secs(30);
const LATEST_POINTER_FILE_NAME: &str = "latest.json";
const LATEST_COV_POINTER_FILE_NAME: &str = "latest-cov.json";

/// Configuration options for building and caching a development Blood toolchain.
#[derive(Debug, Clone)]
pub struct BuildDevOptions {
    pub blood_repo: PathBuf,
    pub seed_compiler: PathBuf,
    pub cache_root: PathBuf,
    pub jobs: usize,
    pub opt_level: String,
    pub lto: String,
    pub coverage: bool,
    pub force_rebuild: bool,
    pub timeout_sec: u64,
}

impl Default for BuildDevOptions {
    fn default() -> Self {
        Self {
            blood_repo: PathBuf::new(),
            seed_compiler: PathBuf::new(),
            cache_root: default_cache_root(),
            jobs: 2,
            opt_level: String::from("2"),
            lto: String::from("off"),
            coverage: false,
            force_rebuild: false,
            timeout_sec: 900,
        }
    }
}

impl BuildDevOptions {
    /// Creates options with safe defaults (`jobs = 2`, `opt_level = "2"`,
    /// `lto = "off"`, `coverage = false`, `timeout_sec = 900`, disk-backed
    /// `default_cache_root()`).
    pub fn new(blood_repo: impl Into<PathBuf>, seed_compiler: impl Into<PathBuf>) -> Self {
        Self {
            blood_repo: blood_repo.into(),
            seed_compiler: seed_compiler.into(),
            ..Self::default()
        }
    }

    /// Returns the profile label recorded in [`ToolchainManifest::profile`],
    /// e.g. `"release-opt2-lto-off"` or `"release-opt2-lto-off-sancov"`.
    pub fn profile_name(&self) -> String {
        if self.coverage {
            format!("release-opt{}-lto-{}-sancov", self.opt_level, self.lto)
        } else {
            format!("release-opt{}-lto-{}", self.opt_level, self.lto)
        }
    }
}

/// Builds (or returns a valid cached copy of) the Blood compiler and its
/// matching `std-store` pinned to `HEAD` of `opts.blood_repo`.
pub fn build_dev_toolchain(opts: &BuildDevOptions) -> Result<ToolchainManifest> {
    if opts.jobs == 0 {
        bail!("BuildDevOptions.jobs must be at least 1");
    }
    if opts.timeout_sec == 0 {
        bail!("BuildDevOptions.timeout_sec must be at least 1");
    }
    if opts.opt_level.trim().is_empty() {
        bail!("BuildDevOptions.opt_level must not be empty");
    }
    if opts.lto.trim().is_empty() {
        bail!("BuildDevOptions.lto must not be empty");
    }

    let blood_repo = absolutize(&opts.blood_repo)?;
    if !blood_repo.is_dir() {
        bail!(
            "blood_repo does not exist or is not a directory: {}",
            blood_repo.display()
        );
    }

    let cache_root = absolutize(&opts.cache_root)?;
    let deadline = Instant::now() + Duration::from_secs(opts.timeout_sec);

    let git_timeout = remaining_timeout(deadline, "git rev-parse HEAD")?.min(GIT_PROBE_TIMEOUT);
    let git_sha = resolve_git_head(&blood_repo, git_timeout)?;
    let git_short = git_sha[..12].to_string();

    let target_dir = if opts.coverage {
        cache_root.join(format!("{git_short}-cov"))
    } else {
        cache_root.join(&git_short)
    };
    let manifest_path = target_dir.join(MANIFEST_FILE_NAME);

    if !opts.force_rebuild {
        if let Some(mut cached) = try_load_valid_cached(&manifest_path, &git_sha, opts.coverage) {
            if opts.coverage {
                sync_non_cov_manifest_cov_bin(&cache_root, &git_short, &cached.compiler_bin)?;
            } else if cached.cov_compiler_bin.is_none() {
                let cov_bin = cache_root.join(format!("{git_short}-cov")).join("blood");
                if is_executable_file(&cov_bin) {
                    cached.cov_compiler_bin = Some(cov_bin);
                }
            }
            return Ok(cached);
        }
    }

    let seed_compiler = absolutize(&opts.seed_compiler)?;
    if !is_executable_file(&seed_compiler) {
        bail!(
            "seed_compiler does not exist or is not executable: {}",
            seed_compiler.display()
        );
    }

    let sancov_cc = if opts.coverage {
        let wrapper_timeout =
            remaining_timeout(deadline, "sancov cc wrapper")?.min(SANCOV_COMPILE_TIMEOUT);
        Some(ensure_sancov_cc_wrapper_with_timeout(
            &cache_root,
            wrapper_timeout,
        )?)
    } else {
        None
    };

    let db_dir = target_dir.join("db");
    let compiler_bin = target_dir.join("blood");
    let std_store_dir = target_dir.join("std-store");

    // Clear stale artifacts before rebuilding so failed runs never leave a stale manifest.
    if opts.force_rebuild {
        if manifest_path.exists() {
            let _ = fs::remove_file(&manifest_path);
        }
        remove_dir_all_writable(&db_dir)?;
    }
    remove_dir_all_writable(&std_store_dir)?;
    if compiler_bin.exists() {
        fs::remove_file(&compiler_bin).with_context(|| {
            format!(
                "failed to remove stale compiler binary {}",
                compiler_bin.display()
            )
        })?;
    }

    fs::create_dir_all(&db_dir)
        .with_context(|| format!("failed to create db directory {}", db_dir.display()))?;

    let jobs_str = opts.jobs.to_string();

    // Step 1: Compile Blood compiler binary with seed_compiler.
    let compiler_timeout = remaining_timeout(deadline, "blood compiler build")?;
    let mut build_cmd = Command::new(&seed_compiler);
    build_cmd
        .current_dir(&blood_repo)
        .env("BLOOD_JOBS", &jobs_str)
        .env_remove(COV_OUT_ENV)
        .arg("--db")
        .arg(&db_dir)
        .arg("build")
        .arg("--release")
        .arg(format!("--lto={}", opts.lto))
        .arg(format!("--opt={}", opts.opt_level))
        .arg("blood.drive.main")
        .arg("-o")
        .arg(&compiler_bin);
    if let Some(ref cc) = sancov_cc {
        build_cmd
            .env("BLOOD_RELEASE_CC", "clang")
            .env("BLOOD_CC", cc);
    }

    let build_out =
        run_command_with_timeout(&mut build_cmd, compiler_timeout, "build blood compiler")?;
    if !build_out.status.success() {
        bail!(
            "blood compiler build failed with {}: {}",
            build_out.status,
            format_failure_diagnostics(&build_out)
        );
    }
    if !is_executable_file(&compiler_bin) {
        bail!(
            "blood compiler build succeeded but output binary is missing or not executable: {}",
            compiler_bin.display()
        );
    }

    // Step 2: Build matching std-store using the newly compiled binary.
    let std_timeout = remaining_timeout(deadline, "blood std-store build")?;
    let mut std_cmd = Command::new(&compiler_bin);
    std_cmd
        .current_dir(&blood_repo)
        .env("BLOOD_JOBS", &jobs_str)
        .env_remove(COV_OUT_ENV)
        .arg("--db")
        .arg(&db_dir)
        .arg("build")
        .arg("--std-store")
        .arg(&std_store_dir);

    let std_out = run_command_with_timeout(&mut std_cmd, std_timeout, "build blood std-store")?;
    if !std_out.status.success() {
        bail!(
            "blood std-store build failed with {}: {}",
            std_out.status,
            format_failure_diagnostics(&std_out)
        );
    }
    if !std_store_dir.exists() {
        bail!(
            "blood std-store build succeeded but std-store directory is missing: {}",
            std_store_dir.display()
        );
    }

    // Step 3: Probe blood --version with BLOOD_STD_STORE set.
    let version_timeout =
        remaining_timeout(deadline, "blood --version probe")?.min(VERSION_PROBE_MAX_TIMEOUT);
    let blood_version =
        probe_blood_version_with_timeout(&compiler_bin, Some(&std_store_dir), version_timeout)?;

    // Step 4: Ensure host sanitizer clang wrapper if needed.
    let blood_cc = ensure_asan_clang_wrapper(&cache_root)?;

    // Step 5: Atomically write manifest.json and update latest pointer(s).
    let built_unix_sec = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());

    let cov_compiler_bin = if opts.coverage {
        Some(compiler_bin.clone())
    } else {
        let sibling_cov_bin = cache_root.join(format!("{git_short}-cov")).join("blood");
        if is_executable_file(&sibling_cov_bin) {
            Some(sibling_cov_bin)
        } else {
            None
        }
    };

    let manifest = ToolchainManifest {
        git_sha,
        git_short: git_short.clone(),
        blood_version,
        built_unix_sec,
        compiler_bin: compiler_bin.clone(),
        cov_compiler_bin,
        std_store: Some(std_store_dir),
        blood_cc,
        db_dir,
        profile: opts.profile_name(),
    };

    save_manifest(&manifest_path, &manifest)?;
    if opts.coverage {
        let latest_cov_path = cache_root.join(LATEST_COV_POINTER_FILE_NAME);
        save_manifest(&latest_cov_path, &manifest)?;
        sync_non_cov_manifest_cov_bin(&cache_root, &git_short, &compiler_bin)?;
    } else {
        let latest_path = cache_root.join(LATEST_POINTER_FILE_NAME);
        save_manifest(&latest_path, &manifest)?;
    }

    Ok(manifest)
}

fn sync_non_cov_manifest_cov_bin(
    cache_root: &Path,
    git_short: &str,
    cov_compiler_bin: &Path,
) -> Result<()> {
    let non_cov_manifest_path = cache_root.join(git_short).join(MANIFEST_FILE_NAME);
    if !non_cov_manifest_path.is_file() {
        return Ok(());
    }
    if let Ok(mut non_cov) = read_manifest_file(&non_cov_manifest_path) {
        if non_cov.cov_compiler_bin.as_deref() != Some(cov_compiler_bin) {
            non_cov.cov_compiler_bin = Some(cov_compiler_bin.to_path_buf());
            save_manifest(&non_cov_manifest_path, &non_cov)?;
        }
    }
    Ok(())
}

fn remaining_timeout(deadline: Instant, stage: &str) -> Result<Duration> {
    let now = Instant::now();
    if now >= deadline {
        bail!("toolchain build budget exhausted before {stage}");
    }
    Ok(deadline.saturating_duration_since(now))
}

fn resolve_git_head(repo: &Path, timeout: Duration) -> Result<String> {
    let mut cmd = Command::new("git");
    cmd.arg("-C").arg(repo).arg("rev-parse").arg("HEAD");
    let out = run_command_with_timeout(&mut cmd, timeout, "git rev-parse HEAD")
        .with_context(|| format!("failed to query git HEAD in {}", repo.display()))?;
    if !out.status.success() {
        bail!(
            "git rev-parse HEAD in {} exited with {}: {}",
            repo.display(),
            out.status,
            format_failure_diagnostics(&out)
        );
    }

    let sha = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if sha.len() < 12 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!(
            "git rev-parse HEAD in {} returned unexpected SHA: {:?}",
            repo.display(),
            sha
        );
    }
    Ok(sha)
}

fn try_load_valid_cached(
    manifest_path: &Path,
    expected_git_sha: &str,
    expect_coverage: bool,
) -> Option<ToolchainManifest> {
    if !manifest_path.is_file() {
        return None;
    }
    let manifest = read_manifest_file(manifest_path).ok()?;
    if manifest.git_sha != expected_git_sha {
        return None;
    }
    if !is_executable_file(&manifest.compiler_bin) {
        return None;
    }
    if expect_coverage
        && !manifest
            .cov_compiler_bin
            .as_deref()
            .is_some_and(is_executable_file)
    {
        return None;
    }
    if !manifest.std_store.as_deref().is_some_and(Path::exists) {
        return None;
    }
    if !manifest
        .blood_cc
        .as_deref()
        .is_none_or(is_executable_file)
    {
        return None;
    }
    Some(manifest)
}
