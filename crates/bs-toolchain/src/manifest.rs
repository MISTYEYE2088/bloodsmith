//! Toolchain manifest schema, atomic persistence, version probing, and discovery.

use crate::fs_util::{atomic_write_file, is_executable_file};
use crate::process::{format_failure_diagnostics, run_command_with_timeout};
use crate::sancov::COV_OUT_ENV;
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, UNIX_EPOCH};

const VERSION_PROBE_TIMEOUT: Duration = Duration::from_secs(30);
pub(crate) const MANIFEST_FILE_NAME: &str = "manifest.json";

/// Persistent metadata describing a cached or legacy Blood compiler toolchain.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolchainManifest {
    pub git_sha: String,
    pub git_short: String,
    pub blood_version: String,
    pub built_unix_sec: u64,
    pub compiler_bin: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_compiler_bin: Option<PathBuf>,
    pub std_store: Option<PathBuf>,
    pub blood_cc: Option<PathBuf>,
    pub db_dir: PathBuf,
    pub profile: String,
}

/// Atomically serializes and writes a [`ToolchainManifest`] as pretty JSON.
pub fn save_manifest(path: &Path, manifest: &ToolchainManifest) -> Result<()> {
    let mut json = serde_json::to_string_pretty(manifest)
        .context("failed to serialize toolchain manifest to JSON")?;
    json.push('\n');
    atomic_write_file(path, json.as_bytes(), None)
        .with_context(|| format!("failed to atomically write manifest {}", path.display()))
}

pub(crate) fn read_manifest_file(path: &Path) -> Result<ToolchainManifest> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("failed to read toolchain manifest {}", path.display()))?;
    serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse toolchain manifest JSON {}", path.display()))
}

/// Probes `<compiler> --version` with optional `BLOOD_STD_STORE` environment
/// variable and a bounded execution timeout.
pub fn probe_blood_version(compiler: &Path, std_store: Option<&Path>) -> Result<String> {
    probe_blood_version_with_timeout(compiler, std_store, VERSION_PROBE_TIMEOUT)
}

pub(crate) fn probe_blood_version_with_timeout(
    compiler: &Path,
    std_store: Option<&Path>,
    timeout: Duration,
) -> Result<String> {
    if !compiler.exists() {
        bail!("blood compiler binary does not exist: {}", compiler.display());
    }
    if !is_executable_file(compiler) {
        bail!(
            "blood compiler binary is not an executable file: {}",
            compiler.display()
        );
    }

    let mut cmd = Command::new(compiler);
    cmd.arg("--version").env_remove(COV_OUT_ENV);
    if let Some(store) = std_store {
        cmd.env("BLOOD_STD_STORE", store);
    }

    let label = format!("{} --version", compiler.display());
    let out = run_command_with_timeout(&mut cmd, timeout, &label)?;
    if !out.status.success() {
        bail!(
            "{} --version exited with {}: {}",
            compiler.display(),
            out.status,
            format_failure_diagnostics(&out)
        );
    }

    let stdout_str = String::from_utf8_lossy(&out.stdout);
    let version_line = first_non_empty_line(&stdout_str).or_else(|| {
        let stderr_str = String::from_utf8_lossy(&out.stderr);
        first_non_empty_line(&stderr_str)
    });

    match version_line {
        Some(line) => Ok(line),
        None => bail!("{} --version produced empty output", compiler.display()),
    }
}

fn first_non_empty_line(text: &str) -> Option<String> {
    text.lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .map(str::to_string)
}

/// Loads a [`ToolchainManifest`] from:
/// 1. A direct `manifest.json` (or `latest.json`) file path,
/// 2. A toolchain directory containing `manifest.json`, or
/// 3. A legacy toolchain directory containing `blood` (or `bin/blood`) and `std-store`,
///    synthesizing a manifest by probing `blood --version`.
pub fn load_manifest(path: &Path) -> Result<ToolchainManifest> {
    if !path.exists() {
        bail!("toolchain path does not exist: {}", path.display());
    }

    if path.is_file() {
        let mut manifest = read_manifest_file(path)?;
        populate_cov_compiler_bin(&mut manifest, path.parent());
        return Ok(manifest);
    }

    if !path.is_dir() {
        bail!(
            "toolchain path is neither a regular file nor a directory: {}",
            path.display()
        );
    }

    let manifest_file = path.join(MANIFEST_FILE_NAME);
    if manifest_file.is_file() {
        let mut manifest = read_manifest_file(&manifest_file)?;
        populate_cov_compiler_bin(&mut manifest, Some(path));
        return Ok(manifest);
    }

    // Legacy directory layout: <dir>/blood (or <dir>/bin/blood) + <dir>/std-store.
    let std_store = path.join("std-store");
    let direct_bin = path.join("blood");
    let nested_bin = path.join("bin").join("blood");
    let compiler_bin = if direct_bin.is_file() {
        Some(direct_bin)
    } else if nested_bin.is_file() {
        Some(nested_bin)
    } else {
        None
    };

    if let (Some(compiler_bin), true) = (compiler_bin, std_store.exists()) {
        if !is_executable_file(&compiler_bin) {
            bail!(
                "legacy toolchain binary is not executable: {}",
                compiler_bin.display()
            );
        }

        let blood_version = probe_blood_version(&compiler_bin, Some(&std_store)).with_context(
            || {
                format!(
                    "failed to probe legacy blood binary in {}",
                    path.display()
                )
            },
        )?;

        let built_unix_sec = fs::metadata(&compiler_bin)
            .ok()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_secs());

        let mut manifest = ToolchainManifest {
            git_sha: String::from("unknown"),
            git_short: String::from("legacy"),
            blood_version,
            built_unix_sec,
            compiler_bin,
            cov_compiler_bin: None,
            std_store: Some(std_store),
            blood_cc: None,
            db_dir: path.join("db"),
            profile: String::from("legacy"),
        };
        populate_cov_compiler_bin(&mut manifest, Some(path));
        return Ok(manifest);
    }

    bail!(
        "directory {} contains neither {} nor a legacy blood + std-store layout",
        path.display(),
        MANIFEST_FILE_NAME
    );
}

fn populate_cov_compiler_bin(manifest: &mut ToolchainManifest, hint_dir: Option<&Path>) {
    if manifest.cov_compiler_bin.is_some() {
        return;
    }

    if let Some(dir) = hint_dir {
        if let Some(found) = discover_sibling_cov_compiler(dir) {
            manifest.cov_compiler_bin = Some(found);
            return;
        }
    }

    if let Some(bin_dir) = manifest.compiler_bin.parent() {
        if hint_dir != Some(bin_dir) {
            if let Some(found) = discover_sibling_cov_compiler(bin_dir) {
                manifest.cov_compiler_bin = Some(found);
            }
        }
    }
}

fn discover_sibling_cov_compiler(dir: &Path) -> Option<PathBuf> {
    if let (Some(parent), Some(name)) = (dir.parent(), dir.file_name()) {
        let mut cov_dir_name = name.to_os_string();
        cov_dir_name.push("-cov");
        let sibling_bin = parent.join(cov_dir_name).join("blood");
        if is_executable_file(&sibling_bin) {
            return Some(sibling_bin);
        }
    }

    let local_bin = dir.join("blood-cov");
    if is_executable_file(&local_bin) {
        return Some(local_bin);
    }

    None
}

/// Lists all valid cached [`ToolchainManifest`] entries stored under `cache_root`.
///
/// Returns an empty vector if `cache_root` does not yet exist. Entries are
/// sorted deterministically with the most recently built toolchain first.
pub fn list_cached_toolchains(cache_root: &Path) -> Result<Vec<ToolchainManifest>> {
    if !cache_root.exists() {
        return Ok(Vec::new());
    }
    if !cache_root.is_dir() {
        bail!(
            "toolchain cache root is not a directory: {}",
            cache_root.display()
        );
    }

    let mut manifests = Vec::new();
    let entries = fs::read_dir(cache_root)
        .with_context(|| format!("failed to read cache root {}", cache_root.display()))?;

    for entry_res in entries {
        let entry = entry_res
            .with_context(|| format!("failed to read entry in {}", cache_root.display()))?;
        let entry_path = entry.path();
        if !entry_path.is_dir() {
            continue;
        }
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str.starts_with('.') || name_str == "wrappers" {
            continue;
        }

        let manifest_path = entry_path.join(MANIFEST_FILE_NAME);
        if !manifest_path.is_file() {
            continue;
        }
        if let Ok(manifest) = read_manifest_file(&manifest_path) {
            manifests.push(manifest);
        }
    }

    manifests.sort_by(|a, b| {
        Reverse(a.built_unix_sec)
            .cmp(&Reverse(b.built_unix_sec))
            .then_with(|| a.git_short.cmp(&b.git_short))
            .then_with(|| a.compiler_bin.cmp(&b.compiler_bin))
    });

    Ok(manifests)
}
