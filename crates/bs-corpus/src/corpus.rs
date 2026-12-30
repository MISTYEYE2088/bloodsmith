//! Deterministic Blood corpus loader and CST-kind-indexed donor subtree pool.

use crate::parser::{walk_tree, ParsedBlood};
use anyhow::{Context, Result};
use rand::RngCore;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

/// Maximum byte length for a single donor CST snippet stored in [`DonorPool`].
pub const MAX_DONOR_BYTES: usize = 512;

/// Maximum number of deduplicated donor snippets retained per CST node kind.
pub const MAX_DONORS_PER_KIND: usize = 256;

/// Named CST node kinds extracted into [`DonorPool`] for structure-aware splicing and grafting.
pub const DONOR_NODE_KINDS: &[&str] = &[
    "binary_expr",
    "unary_expr",
    "call_expr",
    "generic_call_expr",
    "if_expr",
    "match_expr",
    "match_arm",
    "let_statement",
    "defer_statement",
    "assert_expr",
    "block",
    "attribute",
    "fn_item",
    "struct_item",
    "enum_item",
    "number",
    "boolean",
    "closure",
    "try_expr",
    "catch_expr",
    "requires_clause",
    "ensures_clause",
    "scope_expr",
    "fork_expr",
    "return_expr",
    "break_expr",
    "fail_expr",
    "assignment_expr",
];

const SKIPPED_DIRS: &[&str] = &[".git", "target"];
const SKIPPED_FILES: &[&str] = &["package.blood", "workspace.blood"];

/// Metadata and verified source for a single Blood seed file loaded from disk.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorpusSeed {
    /// Original filesystem path of the `.blood` source file.
    pub path: PathBuf,
    /// Display name derived from the file stem.
    pub name: String,
    /// Full UTF-8 Blood source code.
    pub source: String,
    /// Lowercase hex SHA-256 digest of `source`.
    pub sha256: String,
    /// Whether the file contains at least one `test_item`.
    pub has_test: bool,
    /// Whether the file defines a top-level `fn main(...)`.
    pub has_main: bool,
    /// Number of direct top-level items in `source_file`.
    pub item_count: usize,
}

/// Deduplicated pool of clean CST subtree snippets indexed by tree-sitter node kind.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DonorPool {
    by_kind: BTreeMap<String, Vec<String>>,
}

impl DonorPool {
    /// Creates an empty [`DonorPool`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Extracts clean (`!node.has_error()`) donor subtrees from `parsed` into the pool.
    ///
    /// Snippets longer than [`MAX_DONOR_BYTES`] bytes are skipped, duplicates are ignored, and
    /// each node kind is capped at [`MAX_DONORS_PER_KIND`] entries.
    pub fn ingest_parsed(&mut self, parsed: &ParsedBlood) {
        walk_tree(parsed.tree().root_node(), |node| {
            if !node.is_named() || node.has_error() {
                return;
            }
            let kind = node.kind();
            if !DONOR_NODE_KINDS.contains(&kind) {
                return;
            }
            let snippet = parsed.node_text(node).trim();
            if snippet.is_empty() || snippet.len() > MAX_DONOR_BYTES {
                return;
            }
            let bucket = self.by_kind.entry(kind.to_string()).or_default();
            if bucket.len() >= MAX_DONORS_PER_KIND {
                return;
            }
            if !bucket.iter().any(|existing| existing == snippet) {
                bucket.push(snippet.to_string());
            }
        });
    }

    /// Deterministically picks a donor snippet of exact CST `kind` using `rng`.
    #[must_use]
    pub fn pick<'a>(&'a self, kind: &str, rng: &mut ChaCha8Rng) -> Option<&'a str> {
        let bucket = self.by_kind.get(kind)?;
        if bucket.is_empty() {
            return None;
        }
        let idx = (rng.next_u64() as usize) % bucket.len();
        bucket.get(idx).map(String::as_str)
    }

    /// Returns all stored snippets for `kind`, or an empty slice if none exist.
    #[must_use]
    pub fn snippets_for(&self, kind: &str) -> &[String] {
        self.by_kind.get(kind).map_or(&[], Vec::as_slice)
    }

    /// Returns the total number of snippets across all CST node kinds.
    #[must_use]
    pub fn total_snippets(&self) -> usize {
        self.by_kind.values().map(Vec::len).sum()
    }

    /// Returns the number of distinct CST node kinds currently populated.
    #[must_use]
    pub fn kind_count(&self) -> usize {
        self.by_kind.len()
    }

    /// Returns `true` if no donor snippets have been ingested.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.total_snippets() == 0
    }
}

/// Recursively loads Blood corpus seeds and builds a [`DonorPool`] from `roots`.
///
/// Walks `.blood` files in deterministic lexicographical order, skips `package.blood`,
/// `workspace.blood`, `.git`, `target`, and files larger than `max_bytes` (when `max_bytes > 0`),
/// deduplicates by SHA-256, parses every candidate via `tree-sitter-blood`, retains only
/// error-free files containing at least one top-level item, populates the [`DonorPool`], and
/// stops once `max_files` seeds are collected (when `max_files > 0`).
pub fn load_corpus(
    roots: &[PathBuf],
    max_files: usize,
    max_bytes: usize,
) -> Result<(Vec<CorpusSeed>, DonorPool)> {
    let mut candidate_paths = Vec::new();
    for root in roots {
        collect_blood_files(root, max_bytes, &mut candidate_paths)
            .with_context(|| format!("failed to scan corpus root {}", root.display()))?;
    }
    candidate_paths.sort();
    candidate_paths.dedup();

    let mut seeds = Vec::new();
    let mut donors = DonorPool::new();
    let mut seen_hashes = HashSet::new();

    for path in candidate_paths {
        if max_files > 0 && seeds.len() >= max_files {
            break;
        }
        let Ok(source) = fs::read_to_string(&path) else {
            continue;
        };
        if max_bytes > 0 && source.len() > max_bytes {
            continue;
        }
        let sha256 = sha256_hex(source.as_bytes());
        if !seen_hashes.insert(sha256.clone()) {
            continue;
        }
        let Ok(parsed) = ParsedBlood::parse(&source) else {
            continue;
        };
        if parsed.has_error() {
            continue;
        }
        let item_count = parsed.top_level_items().len();
        if item_count == 0 {
            continue;
        }

        donors.ingest_parsed(&parsed);

        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("unnamed")
            .to_string();
        let has_test = parsed.has_test_item();
        let has_main = parsed.has_main_fn();

        seeds.push(CorpusSeed {
            path,
            name,
            source,
            sha256,
            has_test,
            has_main,
            item_count,
        });
    }

    Ok((seeds, donors))
}

fn collect_blood_files(path: &Path, max_bytes: usize, out: &mut Vec<PathBuf>) -> Result<()> {
    let meta = fs::metadata(path)
        .with_context(|| format!("failed to stat {}", path.display()))?;

    if meta.is_file() {
        if is_eligible_blood_file(path, meta.len(), max_bytes) {
            out.push(path.to_path_buf());
        }
        return Ok(());
    }

    if !meta.is_dir() {
        return Ok(());
    }

    let mut stack = vec![path.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(read_dir) = fs::read_dir(&dir) else {
            continue;
        };
        let mut entries: Vec<PathBuf> = read_dir
            .filter_map(|e| e.ok().map(|entry| entry.path()))
            .collect();
        entries.sort();

        // Push subdirectories in reverse so popping processes them in sorted order.
        let mut subdirs = Vec::new();
        for entry_path in entries {
            let Ok(entry_meta) = fs::symlink_metadata(&entry_path) else {
                continue;
            };
            if entry_meta.file_type().is_symlink() {
                continue;
            }
            if entry_meta.is_dir() {
                if let Some(dir_name) = entry_path.file_name().and_then(|n| n.to_str()) {
                    if SKIPPED_DIRS.contains(&dir_name) {
                        continue;
                    }
                }
                subdirs.push(entry_path);
            } else if entry_meta.is_file()
                && is_eligible_blood_file(&entry_path, entry_meta.len(), max_bytes)
            {
                out.push(entry_path);
            }
        }
        for subdir in subdirs.into_iter().rev() {
            stack.push(subdir);
        }
    }

    Ok(())
}

fn is_eligible_blood_file(path: &Path, byte_len: u64, max_bytes: usize) -> bool {
    if max_bytes > 0 && byte_len > max_bytes as u64 {
        return false;
    }
    let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    if SKIPPED_FILES.contains(&file_name) {
        return false;
    }
    path.extension().and_then(|e| e.to_str()) == Some("blood")
}

pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}
