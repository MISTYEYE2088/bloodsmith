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
/// - Populates `cov_compiler` with precedence:
///   1. explicit `--cov-compiler`,
///   2. `--cov-toolchain` manifest (`cov_compiler_bin` or `compiler_bin`),
///   3. `--toolchain` manifest's `cov_compiler_bin` (including auto-discovered sibling `-cov/blood`).
/// - Always resolves `work_root` through [`bs_toolchain::disk_work_root`] so scratch packages
///   never fill RAM-backed `/tmp` tmpfs.
pub fn resolve_runner_config(
    args: &ToolchainArgs,
    timeout_sec: u64,
    jobs: usize,
) -> Result<RunnerConfig> {
    let work_root =
        disk_work_root(args.work_root.as_deref()).context("resolve disk-backed work_root")?;
    let eff_jobs = jobs.max(1);

    let explicit_cov_compiler = if let Some(ref cov_bin) = args.cov_compiler {
        Some(cov_bin.clone())
    } else if let Some(ref cov_tc) = args.cov_toolchain {
        let cov_manifest = load_manifest(cov_tc).with_context(|| {
            format!("load coverage toolchain manifest from {}", cov_tc.display())
        })?;
        Some(
            cov_manifest
                .cov_compiler_bin
                .unwrap_or(cov_manifest.compiler_bin),
        )
    } else {
        None
    };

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
            cfg.blood_cc = ensure_asan_clang_wrapper(&default_cache_root())
                .ok()
                .flatten();
        }
        if explicit_cov_compiler.is_some() {
            cfg.cov_compiler = explicit_cov_compiler;
        }
        return Ok(cfg);
    }

    Ok(RunnerConfig {
        compiler: args.compiler.clone(),
        std_store: args.std_store.clone(),
        blood_cc: args.blood_cc.clone(),
        work_root: Some(work_root),
        cov_compiler: explicit_cov_compiler,
        cov_out: None,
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
    cov_compiler_bin: Option<PathBuf>,
    host_clang_triple: Option<String>,
    needs_asan_wrapper: bool,
    asan_normalized_triple: Option<String>,
}

fn resolve_status_cov_compiler_bin(
    cache_root: &Path,
    toolchain: Option<&Path>,
    latest: Option<&ToolchainManifest>,
) -> Option<PathBuf> {
    if let Some(cov_bin) = latest.and_then(|m| m.cov_compiler_bin.clone()) {
        return Some(cov_bin);
    }
    let sibling_latest_cov = toolchain
        .and_then(|p| if p.is_file() { p.parent() } else { Some(p) })
        .map(|d| d.join("latest-cov.json"))
        .filter(|p| p.is_file());
    let latest_cov_path = sibling_latest_cov.unwrap_or_else(|| cache_root.join("latest-cov.json"));
    if latest_cov_path.is_file() {
        load_manifest(&latest_cov_path)
            .ok()
            .map(|m| m.cov_compiler_bin.unwrap_or(m.compiler_bin))
    } else {
        None
    }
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
            coverage,
            force,
            timeout,
        } => {
            let resolved_seed = resolve_executable_path(&seed_compiler)?;
            let mut opts = BuildDevOptions::new(blood_repo, resolved_seed);
            opts.cache_root = cache_root.unwrap_or_else(default_cache_root);
            opts.jobs = jobs;
            opts.opt_level = opt_level;
            opts.lto = lto;
            opts.coverage = coverage;
            opts.force_rebuild = force;
            opts.timeout_sec = timeout;

            eprintln!(
                "[toolchain] building dev Blood compiler from {} (jobs={}, opt={}, lto={}, coverage={}, cache={})",
                opts.blood_repo.display(),
                opts.jobs,
                opts.opt_level,
                opts.lto,
                opts.coverage,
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

            let cov_compiler_bin =
                resolve_status_cov_compiler_bin(&root, toolchain.as_deref(), latest.as_ref());

            let host_clang_triple = probe_host_clang_triple();
            let asan_normalized_triple = host_clang_triple
                .as_deref()
                .and_then(needs_vendor_lowercase_triple);

            let report = ToolchainStatusReport {
                cache_root: root,
                work_root,
                cached_count: cached.len(),
                latest,
                cov_compiler_bin,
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
    use std::fs;
    use tempfile::TempDir;

    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;

    fn make_exec(path: &Path) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create parent");
        }
        fs::write(path, "#!/bin/sh\nexit 0\n").expect("write exec");
        #[cfg(unix)]
        fs::set_permissions(path, fs::Permissions::from_mode(0o755)).expect("chmod 0755");
    }

    #[test]
    fn resolve_runner_config_respects_explicit_compiler_and_disk_work_root() {
        let tmp = TempDir::new().expect("tempdir");
        let work = tmp.path().join("disk-work");
        let args = ToolchainArgs {
            compiler: PathBuf::from("/custom/bin/blood"),
            std_store: Some(PathBuf::from("/custom/std-store")),
            blood_cc: None,
            toolchain: None,
            cov_toolchain: None,
            cov_compiler: None,
            work_root: Some(work.clone()),
        };

        let cfg = resolve_runner_config(&args, 30, 3).expect("resolve config");
        assert_eq!(cfg.compiler, PathBuf::from("/custom/bin/blood"));
        assert_eq!(cfg.std_store, Some(PathBuf::from("/custom/std-store")));
        assert_eq!(cfg.blood_cc, None);
        assert_eq!(cfg.cov_compiler, None);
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
            cov_compiler_bin: None,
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
            cov_toolchain: None,
            cov_compiler: None,
            work_root: Some(work.clone()),
        };

        let cfg = resolve_runner_config(&args, 15, 0).expect("resolve from manifest");
        assert_eq!(cfg.compiler, tc_dir.join("blood"));
        assert_eq!(cfg.std_store, Some(tc_dir.join("std-store")));
        assert_eq!(cfg.blood_cc, Some(PathBuf::from("/override/cc")));
        assert_eq!(cfg.cov_compiler, None);
        assert_eq!(cfg.work_root, Some(work));
        assert_eq!(cfg.timeout_sec, 15);
        assert_eq!(cfg.jobs, 1, "jobs must be clamped to at least 1");
    }

    #[test]
    fn resolve_runner_config_wires_cov_compiler_with_proper_precedence() {
        let tmp = TempDir::new().expect("tempdir");
        let work = tmp.path().join("work");

        // Create base toolchain with sibling `<dir>-cov/blood` auto-discovery.
        let tc_dir = tmp.path().join("abcdef012345");
        let sibling_cov_bin = tmp.path().join("abcdef012345-cov").join("blood");
        make_exec(&sibling_cov_bin);
        let manifest_path = tc_dir.join("manifest.json");
        let manifest = ToolchainManifest {
            git_sha: "abcdef0123456789abcdef0123456789abcdef01".to_string(),
            git_short: "abcdef012345".to_string(),
            blood_version: "blood 0.0.27-dev".to_string(),
            built_unix_sec: 1_750_000_000,
            compiler_bin: tc_dir.join("blood"),
            cov_compiler_bin: None,
            std_store: Some(tc_dir.join("std-store")),
            blood_cc: None,
            db_dir: tc_dir.join("db"),
            profile: "release-opt2-lto-off".to_string(),
        };
        save_manifest(&manifest_path, &manifest).expect("save base manifest");

        // Create separate --cov-toolchain manifest.
        let cov_tc_dir = tmp.path().join("custom-cov");
        let cov_tc_bin = cov_tc_dir.join("blood");
        let cov_manifest_path = cov_tc_dir.join("manifest.json");
        let cov_manifest = ToolchainManifest {
            git_sha: "1111111111111111111111111111111111111111".to_string(),
            git_short: "111111111111".to_string(),
            blood_version: "blood 0.0.27-cov".to_string(),
            built_unix_sec: 1_750_000_100,
            compiler_bin: cov_tc_bin.clone(),
            cov_compiler_bin: Some(cov_tc_bin.clone()),
            std_store: Some(cov_tc_dir.join("std-store")),
            blood_cc: None,
            db_dir: cov_tc_dir.join("db"),
            profile: "release-opt2-lto-off-sancov".to_string(),
        };
        save_manifest(&cov_manifest_path, &cov_manifest).expect("save cov manifest");

        // (c) Fallback to --toolchain manifest's auto-discovered sibling `<dir>-cov/blood`.
        let args_c = ToolchainArgs {
            toolchain: Some(tc_dir.clone()),
            work_root: Some(work.clone()),
            ..ToolchainArgs::default()
        };
        let cfg_c = resolve_runner_config(&args_c, 20, 2).expect("resolve (c)");
        assert_eq!(cfg_c.cov_compiler, Some(sibling_cov_bin));

        // (b) Explicit --cov-toolchain overrides --toolchain's cov_compiler_bin.
        let args_b = ToolchainArgs {
            toolchain: Some(tc_dir.clone()),
            cov_toolchain: Some(cov_manifest_path.clone()),
            work_root: Some(work.clone()),
            ..ToolchainArgs::default()
        };
        let cfg_b = resolve_runner_config(&args_b, 20, 2).expect("resolve (b)");
        assert_eq!(cfg_b.cov_compiler, Some(cov_tc_bin.clone()));

        // (b') --cov-toolchain also works without --toolchain.
        let args_b_no_tc = ToolchainArgs {
            cov_toolchain: Some(cov_manifest_path.clone()),
            work_root: Some(work.clone()),
            ..ToolchainArgs::default()
        };
        let cfg_b2 = resolve_runner_config(&args_b_no_tc, 20, 2).expect("resolve (b')");
        assert_eq!(cfg_b2.cov_compiler, Some(cov_tc_bin));

        // (a) Explicit --cov-compiler overrides both --cov-toolchain and --toolchain.
        let explicit_bin = PathBuf::from("/explicit/blood-cov");
        let args_a = ToolchainArgs {
            toolchain: Some(tc_dir),
            cov_toolchain: Some(cov_manifest_path),
            cov_compiler: Some(explicit_bin.clone()),
            work_root: Some(work),
            ..ToolchainArgs::default()
        };
        let cfg_a = resolve_runner_config(&args_a, 20, 2).expect("resolve (a)");
        assert_eq!(cfg_a.cov_compiler, Some(explicit_bin));
    }

    #[test]
    fn status_discovers_cov_compiler_from_latest_or_latest_cov_json() {
        let tmp = TempDir::new().expect("tempdir");
        let cache = tmp.path().join("toolchains");
        let latest_cov = cache.join("latest-cov.json");
        let cov_bin = cache.join("abc123-cov/blood");

        let cov_manifest = ToolchainManifest {
            git_sha: "abc1230000000000000000000000000000000000".to_string(),
            git_short: "abc123000000".to_string(),
            blood_version: "blood 0.0.27-cov".to_string(),
            built_unix_sec: 1_750_000_200,
            compiler_bin: cov_bin.clone(),
            cov_compiler_bin: Some(cov_bin.clone()),
            std_store: Some(cache.join("abc123-cov/std-store")),
            blood_cc: None,
            db_dir: cache.join("abc123-cov/db"),
            profile: "release-opt2-lto-off-sancov".to_string(),
        };
        save_manifest(&latest_cov, &cov_manifest).expect("save latest-cov.json");

        assert_eq!(
            resolve_status_cov_compiler_bin(&cache, None, None),
            Some(cov_bin.clone())
        );

        let direct_bin = PathBuf::from("/direct/blood-cov");
        let mut with_cov = cov_manifest;
        with_cov.cov_compiler_bin = Some(direct_bin.clone());
        assert_eq!(
            resolve_status_cov_compiler_bin(&cache, None, Some(&with_cov)),
            Some(direct_bin)
        );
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
