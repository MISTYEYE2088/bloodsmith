use sha2::{Digest, Sha256};
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

/// Pinned `tree-sitter-cli` patch version used only on cache miss when
/// `BLOODSMITH_TS_BLOOD_PARSER_DIR` is not supplied.
const TREE_SITTER_CLI_SPEC: &str = "tree-sitter-cli@0.25.10";

fn main() {
    println!("cargo:rerun-if-changed=vendor/tree-sitter-blood/grammar.js");
    println!("cargo:rerun-if-changed=vendor/tree-sitter-blood/src/scanner.c");
    println!("cargo:rerun-if-env-changed=BLOODSMITH_TS_BLOOD_PARSER_DIR");
    println!("cargo:rerun-if-env-changed=BLOODSMITH_TS_BLOOD_CACHE");

    let manifest_dir =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR must be set"));

    let vendor_dir = manifest_dir.join("vendor").join("tree-sitter-blood");
    let grammar_path = vendor_dir.join("grammar.js");
    let scanner_path = vendor_dir.join("src").join("scanner.c");

    // 1. Offline / air-gapped override: pre-generated `parser.c` + `tree_sitter/parser.h`.
    let compile_src_dir = if let Some(explicit_dir) = resolve_explicit_parser_dir() {
        explicit_dir
    } else {
        let grammar_bytes = fs::read(&grammar_path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", grammar_path.display()));
        let scanner_bytes = fs::read(&scanner_path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", scanner_path.display()));

        let sha12 = compute_sha12(&grammar_bytes, &scanner_bytes);
        let cache_root = resolve_cache_root(&out_dir);
        let cache_entry = cache_root.join(&sha12);
        let cache_src = cache_entry.join("src");

        if is_complete_parser_dir(&cache_src) {
            cache_src
        } else {
            generate_and_cache(&vendor_dir, &out_dir, &cache_root, &sha12)
        }
    };

    cc::Build::new()
        .include(&compile_src_dir)
        .file(compile_src_dir.join("parser.c"))
        .file(&scanner_path)
        .opt_level(2)
        .warnings(false)
        .compile("tree-sitter-blood");
}

fn is_complete_parser_dir(src_dir: &Path) -> bool {
    src_dir.join("parser.c").is_file() && src_dir.join("tree_sitter").join("parser.h").is_file()
}

fn resolve_explicit_parser_dir() -> Option<PathBuf> {
    let raw = env::var("BLOODSMITH_TS_BLOOD_PARSER_DIR").ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let dir = PathBuf::from(trimmed);
    let candidate = if is_complete_parser_dir(&dir) {
        dir
    } else if is_complete_parser_dir(&dir.join("src")) {
        dir.join("src")
    } else {
        panic!(
            "BLOODSMITH_TS_BLOOD_PARSER_DIR={} does not contain parser.c and tree_sitter/parser.h",
            dir.display()
        );
    };
    Some(candidate)
}

fn compute_sha12(grammar_js: &[u8], scanner_c: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(grammar_js);
    hasher.update([0u8]);
    hasher.update(scanner_c);
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(12);
    for byte in &digest[..6] {
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

fn resolve_cache_root(out_dir: &Path) -> PathBuf {
    if let Ok(explicit) = env::var("BLOODSMITH_TS_BLOOD_CACHE") {
        if !explicit.trim().is_empty() {
            return PathBuf::from(explicit);
        }
    }
    if let Ok(home) = env::var("HOME") {
        if !home.trim().is_empty() {
            return PathBuf::from(home)
                .join(".cache")
                .join("bloodsmith")
                .join("ts-blood-cache");
        }
    }
    out_dir.join("ts-blood-cache")
}

fn generate_and_cache(
    vendor_dir: &Path,
    out_dir: &Path,
    cache_root: &Path,
    sha12: &str,
) -> PathBuf {
    let work_dir = out_dir.join(format!("ts-blood-gen-{sha12}-{}", std::process::id()));
    if work_dir.exists() {
        let _ = fs::remove_dir_all(&work_dir);
    }
    copy_dir_recursive(vendor_dir, &work_dir).unwrap_or_else(|e| {
        panic!(
            "failed to copy {} into {}: {e}",
            vendor_dir.display(),
            work_dir.display()
        )
    });

    let status = Command::new("npx")
        .args(["--yes", TREE_SITTER_CLI_SPEC, "generate"])
        .current_dir(&work_dir)
        .status()
        .unwrap_or_else(|e| {
            panic!(
                "failed to invoke `npx --yes {TREE_SITTER_CLI_SPEC} generate` ({e}); \
                 for offline/Node-free builds set BLOODSMITH_TS_BLOOD_PARSER_DIR to a directory \
                 containing pre-generated parser.c and tree_sitter/parser.h"
            )
        });
    assert!(
        status.success(),
        "`npx --yes {TREE_SITTER_CLI_SPEC} generate` failed with status {status}"
    );

    let generated_src = work_dir.join("src");
    assert!(
        is_complete_parser_dir(&generated_src),
        "tree-sitter generate did not produce parser.c and tree_sitter/parser.h in {}",
        generated_src.display()
    );

    match save_to_cache_atomic(&generated_src, cache_root, sha12) {
        Ok(cached_src) => cached_src,
        Err(_) => generated_src,
    }
}

/// Atomically publish `generated_src` into `<cache_root>/<sha12>/src` via a unique staging
/// directory + directory `rename`, avoiding torn writes when parallel Cargo builds race.
fn save_to_cache_atomic(
    generated_src: &Path,
    cache_root: &Path,
    sha12: &str,
) -> std::io::Result<PathBuf> {
    fs::create_dir_all(cache_root)?;
    let target_entry = cache_root.join(sha12);
    let target_src = target_entry.join("src");
    if is_complete_parser_dir(&target_src) {
        return Ok(target_src);
    }

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let stage_entry = cache_root.join(format!(".tmp-{sha12}-{}-{nanos}", std::process::id()));
    let stage_src = stage_entry.join("src");
    let stage_ts_dir = stage_src.join("tree_sitter");
    fs::create_dir_all(&stage_ts_dir)?;

    for file_name in ["parser.c", "scanner.c"] {
        let src = generated_src.join(file_name);
        if src.is_file() {
            fs::copy(&src, stage_src.join(file_name))?;
        }
    }

    let gen_ts_dir = generated_src.join("tree_sitter");
    if gen_ts_dir.is_dir() {
        for entry in fs::read_dir(&gen_ts_dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_file() {
                fs::copy(&path, stage_ts_dir.join(entry.file_name()))?;
            }
        }
    }

    match fs::rename(&stage_entry, &target_entry) {
        Ok(()) => Ok(target_src),
        Err(err) => {
            let _ = fs::remove_dir_all(&stage_entry);
            if is_complete_parser_dir(&target_src) {
                Ok(target_src)
            } else {
                Err(err)
            }
        }
    }
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> std::io::Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let path = entry.path();
        let target = dst.join(entry.file_name());
        if path.is_dir() {
            copy_dir_recursive(&path, &target)?;
        } else {
            fs::copy(&path, &target)?;
        }
    }
    Ok(())
}
