//! Toolchain subcommand handlers (`build-dev`, `status`, `list`) and shared `RunnerConfig` resolution.

use crate::cli::{ToolchainArgs, ToolchainCommand};
use anyhow::{bail, Context, Result};
use bs_exec::RunnerConfig;
use bs_toolchain::{
    build_dev_toolchain, default_cache_root, disk_work_root, ensure_asan_clang_wrapper,
    list_cached_toolchains, load_manifest, needs_vendor_lowercase_triple, BuildDevOptions,
    ToolchainManifest,
};
use serde::Serialize;
use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Resolve a [`RunnerConfig`] from CLI [`ToolchainArgs`], timeout, and compiler job count.
///
/// - Loads a [`ToolchainManifest`] ONLY when `--toolchain <path>` is explicitly supplied so
///   `--compiler blood` remains explicit and predictable.
/// - Always resolves `work_root` through [`bs_toolchain::disk_work_root`] so scratch packages
///   never fill RAM-backed `/tmp` tmpfs.
pub fn resolve_runner_config(
    args: &ToolchainArgs,
    timeout_sec: u64,
    jobs: usize,
) -> Result<RunnerConfig> {
    let work_root = disk_work_root(args.work_root.as_deref())
        .context("resolve disk-backed work_root")?;
    let eff_jobs = jobs.max(1);

    if let Some(ref tc_path) = args.toolchain {
        let manifest = load_manifest(tc_path)
            .with_context(|| format!("load toolchain manifest from {}", tc_path.display()))?;
        let mut cfg =
            RunnerConfig::from_manifest(&manifest, timeout_sec, eff_jobs, Some(work_root));
        if let Some(ref ss) = args.std_store {
            cfg.std_store = Some(ss.clone());
        }
        if let Some(ref cc) = args.blood_cc {
            cfg.blood_cc = Some(cc.clone());
        } else if cfg.blood_cc.is_none() {
            cfg.blood_cc = ensure_asan_clang_wrapper(&default_cache_root()).ok().flatten();
        }
        return Ok(cfg);
    }

    Ok(RunnerConfig {
        compiler: args.compiler.clone(),
        std_store: args.std_store.clone(),
        blood_cc: args.blood_cc.clone(),
        work_root: Some(work_root),
        timeout_sec,
        jobs: eff_jobs,
    })
}

#[derive(Debug, Serialize)]
struct ToolchainStatusReport {
    cache_root: PathBuf,
    work_root: PathBuf,
    cached_count: usize,
    latest: Option<ToolchainManifest>,
    host_clang_triple: Option<String>,
    needs_asan_wrapper: bool,
    asan_normalized_triple: Option<String>,
}

/// Dispatch `bloodsmith toolchain <build-dev|status|list>`.
pub fn run_toolchain_cmd(action: ToolchainCommand) -> Result<()> {
    match action {
        ToolchainCommand::BuildDev {
            blood_repo,
            seed_compiler,
            cache_root,
            jobs,
            opt_level,
            lto,
            force,
            timeout,
        } => {
            let resolved_seed = resolve_executable_path(&seed_compiler)?;
            let mut opts = BuildDevOptions::new(blood_repo, resolved_seed);
            opts.cache_root = cache_root.unwrap_or_else(default_cache_root);
            opts.jobs = jobs;
            opts.opt_level = opt_level;
            opts.lto = lto;
            opts.force_rebuild = force;
            opts.timeout_sec = timeout;

            eprintln!(
                "[toolchain] building dev Blood compiler from {} (jobs={}, opt={}, lto={}, cache={})",
                opts.blood_repo.display(),
                opts.jobs,
                opts.opt_level,
                opts.lto,
                opts.cache_root.display()
            );
            let manifest = build_dev_toolchain(&opts)?;
            eprintln!(
                "[toolchain] ready: {} ({}) -> {}",
                manifest.git_short,
                manifest.blood_version,
                manifest.compiler_bin.display()
            );
            println!("{}", serde_json::to_string_pretty(&manifest)?);
            Ok(())
        }
        ToolchainCommand::Status {
            cache_root,
            toolchain,
        } => {
            let root = cache_root.unwrap_or_else(default_cache_root);
            let work_root = disk_work_root(None)?;
            let cached = list_cached_toolchains(&root)?;

            let latest = if let Some(ref tc) = toolchain {
                Some(load_manifest(tc)?)
            } else {
                let latest_path = root.join("latest.json");
                if latest_path.is_file() {
                    load_manifest(&latest_path).ok()
                } else {
                    cached.first().cloned()
                }
            };

            let host_clang_triple = probe_host_clang_triple();
            let asan_normalized_triple = host_clang_triple
                .as_deref()
                .and_then(needs_vendor_lowercase_triple);

            let report = ToolchainStatusReport {
                cache_root: root,
                work_root,
                cached_count: cached.len(),
                latest,
                host_clang_triple,
                needs_asan_wrapper: asan_normalized_triple.is_some(),
                asan_normalized_triple,
            };
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
        ToolchainCommand::List { cache_root } => {
            let root = cache_root.unwrap_or_else(default_cache_root);
            let manifests = list_cached_toolchains(&root)?;
            println!("{}", serde_json::to_string_pretty(&manifests)?);
            Ok(())
        }
    }
}

/// Resolve a bare binary name (such as `"blood"`) via `PATH`, or return an explicit path as-is.
fn resolve_executable_path(bin: &Path) -> Result<PathBuf> {
    if bin.components().count() > 1 || bin.is_absolute() {
        return Ok(bin.to_path_buf());
    }
    if let Some(path_var) = env::var_os("PATH") {
        for dir in env::split_paths(&path_var) {
            let cand = dir.join(bin);
            if cand.is_file() {
                return Ok(cand);
            }
        }
    }
    bail!(
        "seed compiler '{}' not found in PATH; pass an explicit --seed-compiler path",
        bin.display()
    );
}

fn probe_host_clang_triple() -> Option<String> {
    let out = Command::new("clang").arg("-dumpmachine").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let triple = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (!triple.is_empty()).then_some(triple)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bs_toolchain::save_manifest;
    use tempfile::TempDir;

    #[test]
    fn resolve_runner_config_respects_explicit_compiler_and_disk_work_root() {
        let tmp = TempDir::new().expect("tempdir");
        let work = tmp.path().join("disk-work");
        let args = ToolchainArgs {
            compiler: PathBuf::from("/custom/bin/blood"),
            std_store: Some(PathBuf::from("/custom/std-store")),
            blood_cc: None,
            toolchain: None,
            work_root: Some(work.clone()),
        };

        let cfg = resolve_runner_config(&args, 30, 3).expect("resolve config");
        assert_eq!(cfg.compiler, PathBuf::from("/custom/bin/blood"));
        assert_eq!(cfg.std_store, Some(PathBuf::from("/custom/std-store")));
        assert_eq!(cfg.blood_cc, None);
        assert_eq!(cfg.work_root, Some(work.clone()));
        assert!(work.is_dir());
        assert_eq!(cfg.timeout_sec, 30);
        assert_eq!(cfg.jobs, 3);
    }

    #[test]
    fn resolve_runner_config_loads_manifest_only_when_explicit_and_allows_overrides() {
        let tmp = TempDir::new().expect("tempdir");
        let tc_dir = tmp.path().join("tc");
        let manifest_path = tc_dir.join("manifest.json");
        let manifest = ToolchainManifest {
            git_sha: "abcdef0123456789abcdef0123456789abcdef01".to_string(),
            git_short: "abcdef012345".to_string(),
            blood_version: "blood 0.0.27-dev".to_string(),
            built_unix_sec: 1_750_000_000,
            compiler_bin: tc_dir.join("blood"),
            std_store: Some(tc_dir.join("std-store")),
            blood_cc: Some(tc_dir.join("bloodsmith-clang")),
            db_dir: tc_dir.join("db"),
            profile: "release-opt2-lto-off".to_string(),
        };
        save_manifest(&manifest_path, &manifest).expect("save manifest");

        let work = tmp.path().join("work");
        let args = ToolchainArgs {
            compiler: PathBuf::from("blood"),
            std_store: None,
            blood_cc: Some(PathBuf::from("/override/cc")),
            toolchain: Some(manifest_path),
            work_root: Some(work.clone()),
        };

        let cfg = resolve_runner_config(&args, 15, 0).expect("resolve from manifest");
        assert_eq!(cfg.compiler, tc_dir.join("blood"));
        assert_eq!(cfg.std_store, Some(tc_dir.join("std-store")));
        assert_eq!(cfg.blood_cc, Some(PathBuf::from("/override/cc")));
        assert_eq!(cfg.work_root, Some(work));
        assert_eq!(cfg.timeout_sec, 15);
        assert_eq!(cfg.jobs, 1, "jobs must be clamped to at least 1");
    }

    #[test]
    fn resolve_runner_config_default_work_root_never_in_tmp() {
        let args = ToolchainArgs::default();
        let cfg = resolve_runner_config(&args, 20, 2).expect("default config");
        let work_root = cfg.work_root.expect("work_root must always be populated");
        assert!(work_root.is_dir());
        assert!(
            !work_root.starts_with(Path::new("/tmp")),
            "work_root must never live under /tmp: {}",
            work_root.display()
        );
    }
}
