use sha2::{Digest, Sha256};
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=vendor/tree-sitter-blood/grammar.js");
    println!("cargo:rerun-if-changed=vendor/tree-sitter-blood/src/scanner.c");
    println!("cargo:rerun-if-env-changed=BLOODSMITH_TS_BLOOD_CACHE");

    let manifest_dir =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR must be set"));

    let vendor_dir = manifest_dir.join("vendor").join("tree-sitter-blood");
    let grammar_path = vendor_dir.join("grammar.js");
    let scanner_path = vendor_dir.join("src").join("scanner.c");

    let grammar_bytes = fs::read(&grammar_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", grammar_path.display()));
    let scanner_bytes = fs::read(&scanner_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", scanner_path.display()));

    let sha12 = compute_sha12(&grammar_bytes, &scanner_bytes);
    let cache_root = resolve_cache_root(&out_dir);
    let cache_src = cache_root.join(&sha12).join("src");

    let parser_c = cache_src.join("parser.c");
    let parser_h = cache_src.join("tree_sitter").join("parser.h");

    let compile_src_dir = if parser_c.is_file() && parser_h.is_file() {
        cache_src
    } else {
        generate_and_cache(&vendor_dir, &out_dir, &cache_src, &sha12)
    };

    cc::Build::new()
        .include(&compile_src_dir)
        .file(compile_src_dir.join("parser.c"))
        .file(&scanner_path)
        .opt_level(2)
        .warnings(false)
        .compile("tree-sitter-blood");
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
    cache_src: &Path,
    sha12: &str,
) -> PathBuf {
    let work_dir = out_dir.join(format!("ts-blood-gen-{sha12}"));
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
        .args(["--yes", "tree-sitter-cli@0.25", "generate"])
        .current_dir(&work_dir)
        .status()
        .expect("failed to invoke `npx --yes tree-sitter-cli@0.25 generate`");
    assert!(
        status.success(),
        "`npx --yes tree-sitter-cli@0.25 generate` failed with status {status}"
    );

    let generated_src = work_dir.join("src");
    assert!(
        generated_src.join("parser.c").is_file()
            && generated_src.join("tree_sitter").join("parser.h").is_file(),
        "tree-sitter generate did not produce parser.c and tree_sitter/parser.h in {}",
        generated_src.display()
    );

    if save_to_cache(&generated_src, cache_src).is_ok() {
        cache_src.to_path_buf()
    } else {
        generated_src
    }
}

fn save_to_cache(generated_src: &Path, cache_src: &Path) -> std::io::Result<()> {
    let cache_ts_dir = cache_src.join("tree_sitter");
    fs::create_dir_all(&cache_ts_dir)?;

    for file_name in ["parser.c", "scanner.c"] {
        let src = generated_src.join(file_name);
        if src.is_file() {
            fs::copy(&src, cache_src.join(file_name))?;
        }
    }

    let gen_ts_dir = generated_src.join("tree_sitter");
    if gen_ts_dir.is_dir() {
        for entry in fs::read_dir(&gen_ts_dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_file() {
                fs::copy(&path, cache_ts_dir.join(entry.file_name()))?;
            }
        }
    }
    Ok(())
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
