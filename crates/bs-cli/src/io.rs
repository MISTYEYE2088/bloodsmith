//! Crash-safe long-run I/O store (`RunStore`) with atomic per-finding single-file drops,
//! append-only JSONL event logging, and resumable checkpoint state (`state.json`).
//!
//! Layout inside `<out>/`:
//! - `config.json`   : resolved run configuration & compiler version captured at start
//! - `state.json`    : atomically persisted checkpoint (`next_seed`, `seen_fingerprints`, counters)
//! - `summary.json`  : atomically persisted cumulative summary
//! - `events.jsonl`  : line-buffered append-only event stream (`batch`, `finding`, `finished`)
//! - `findings/`     : every unique hit immediately drops its own standalone file:
//!     * `BUG-0001-<fp8>-<campaign>-seed<S>.blood` (self-contained runnable Blood repro with header)
//!     * `BUG-0001-<fp8>-<campaign>-seed<S>.json`  (structured outcomes, raw logs, typed Program AST)
//!     * (for multi-file inc hits: `.md` standalone report + `.json` full & minimized step snapshots)

use anyhow::{Context, Result};
use bs_ast::{MultiFileScenario, Program};
use bs_exec::{FindingKind, Outcome};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

/// Per-campaign cumulative execution metrics persisted across resume boundaries.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CampaignStats {
    pub generated: u64,
    pub check_accepted: u64,
    pub check_rejected: u64,
    pub check_crashed: u64,
    pub runtime_values: u64,
    pub runtime_traps: u64,
    pub findings_total: u64,
    pub findings_unique: u64,
}

/// Persistent resumable checkpoint stored atomically in `<out>/state.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RunState {
    pub compiler: String,
    pub compiler_version: String,
    pub started_unix_sec: u64,
    pub updated_unix_sec: u64,
    pub elapsed_ms_total: u128,
    pub next_seed: u64,
    pub next_bug_seq: u64,
    pub total_generated: u64,
    pub total_accepted: u64,
    pub total_rejected: u64,
    pub total_crashed: u64,
    pub total_values: u64,
    pub total_traps: u64,
    pub findings_total: u64,
    pub findings_unique: u64,
    pub seen_fingerprints: HashSet<String>,
    pub per_campaign: BTreeMap<String, CampaignStats>,
    pub findings: Vec<FindingIndexEntry>,
}

/// Compact summary row stored in `state.json` / `summary.json` for every dropped finding file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FindingIndexEntry {
    pub bug_id: String,
    pub seed: u64,
    pub campaign: String,
    pub kind: FindingKind,
    pub fingerprint: String,
    pub signature: String,
    pub primary_file: String,
    pub json_file: String,
    pub original_lines: usize,
    pub reduced_lines: usize,
    pub found_unix_sec: u64,
}

/// Complete machine-readable JSON sidecar dropped alongside each `.blood` / `.md` finding file.
#[derive(Debug, Serialize, Deserialize)]
pub struct FindingJsonArtifact {
    pub bug_id: String,
    pub seed: u64,
    pub campaign: String,
    pub compiler: String,
    pub compiler_version: String,
    pub kind: FindingKind,
    pub fingerprint: String,
    pub signature: String,
    pub tags: Vec<String>,
    pub outcomes: HashMap<String, String>,
    pub original_lines: usize,
    pub reduced_lines: usize,
    pub found_unix_sec: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub program: Option<Program>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub orig_source: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inc_full: Option<MultiFileScenario>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inc_minimized: Option<MultiFileScenario>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extra: Option<serde_json::Value>,
}

pub struct RunStore {
    root: PathBuf,
    findings_dir: PathBuf,
    events_path: PathBuf,
    state_path: PathBuf,
    summary_path: PathBuf,
    pub state: RunState,
}

impl RunStore {
    /// Open or create a run directory.
    ///
    /// When `resume == true` and `state.json` exists:
    /// - Refuses to resume if `state.json` or `config.json` is corrupt.
    /// - Verifies that the compiler version and run mode match the checkpoint so stats from
    ///   incompatible compiler versions or subcommands are never silently mixed.
    /// - Preserves the original `config.json` intact and records an auditable `resume_session`
    ///   entry in `events.jsonl`.
    pub fn open(
        root: &Path,
        compiler: &Path,
        initial_seed: u64,
        resume: bool,
        config_json: serde_json::Value,
    ) -> Result<Self> {
        let findings_dir = root.join("findings");
        fs::create_dir_all(&findings_dir)
            .with_context(|| format!("create findings dir {}", findings_dir.display()))?;

        let events_path = root.join("events.jsonl");
        let state_path = root.join("state.json");
        let summary_path = root.join("summary.json");
        let config_path = root.join("config.json");
        let compiler_version = probe_compiler_version(compiler);
        let resumed_existing = resume && state_path.is_file();

        let state = if resumed_existing {
            let raw = fs::read_to_string(&state_path)
                .with_context(|| format!("read checkpoint {}", state_path.display()))?;
            let mut st: RunState = serde_json::from_str(&raw)
                .with_context(|| format!("parse corrupt checkpoint {}", state_path.display()))?;

            if !st.compiler_version.is_empty()
                && st.compiler_version != "unknown"
                && compiler_version != "unknown"
                && st.compiler_version != compiler_version
            {
                anyhow::bail!(
                    "cannot resume {}: checkpoint compiler_version '{}' differs from current '{}' (use a fresh --out directory for a new compiler version)",
                    root.display(),
                    st.compiler_version,
                    compiler_version
                );
            }

            if config_path.is_file() {
                let raw_cfg = fs::read_to_string(&config_path)
                    .with_context(|| format!("read existing config {}", config_path.display()))?;
                let existing_cfg: serde_json::Value = serde_json::from_str(&raw_cfg)
                    .with_context(|| format!("parse corrupt config {}", config_path.display()))?;
                let prev_mode = existing_cfg.get("mode").and_then(|v| v.as_str());
                let cur_mode = config_json.get("mode").and_then(|v| v.as_str());
                if let (Some(pm), Some(cm)) = (prev_mode, cur_mode) {
                    if pm != cm {
                        anyhow::bail!(
                            "cannot resume {}: existing config mode '{}' differs from current mode '{}'",
                            root.display(),
                            pm,
                            cm
                        );
                    }
                }
            }

            if st.compiler.is_empty() {
                st.compiler = compiler.display().to_string();
            }
            if st.compiler_version.is_empty() || st.compiler_version == "unknown" {
                st.compiler_version = compiler_version.clone();
            }
            st
        } else {
            let now = now_unix_sec();
            RunState {
                compiler: compiler.display().to_string(),
                compiler_version: compiler_version.clone(),
                started_unix_sec: now,
                updated_unix_sec: now,
                next_seed: initial_seed,
                next_bug_seq: 1,
                ..Default::default()
            }
        };

        if !resumed_existing || !config_path.is_file() {
            atomic_write_json(&config_path, &config_json)?;
        }

        let store = Self {
            root: root.to_path_buf(),
            findings_dir,
            events_path,
            state_path,
            summary_path,
            state,
        };
        if resumed_existing {
            store.append_event(&serde_json::json!({
                "event": "resume_session",
                "ts": now_unix_sec(),
                "compiler": compiler.display().to_string(),
                "compiler_version": compiler_version,
                "next_seed": store.state.next_seed,
                "config": config_json,
            }))?;
        }
        store.save_checkpoint(0)?;
        Ok(store)
    }

    /// Record whether `(campaign, kind, sig)` is a brand-new unique fingerprint.
    pub fn register_hit_fingerprint(
        &mut self,
        campaign: &str,
        kind: &FindingKind,
        sig: &str,
        _tags: &[String],
    ) -> Option<(String, String)> {
        let fp = fingerprint_finding(kind, sig);
        let dedup_key = format!("{fp}|{campaign}");
        self.state.findings_total += 1;
        self.state
            .per_campaign
            .entry(campaign.to_string())
            .or_default()
            .findings_total += 1;

        if !self.state.seen_fingerprints.insert(dedup_key) {
            return None;
        }
        self.state.findings_unique += 1;
        self.state
            .per_campaign
            .entry(campaign.to_string())
            .or_default()
            .findings_unique += 1;
        let seq = self.state.next_bug_seq;
        self.state.next_bug_seq += 1;
        let bug_id = format!("BUG-{seq:04}");
        Some((bug_id, fp))
    }

    /// Atomically drop ONE standalone `.blood` file + companion `.json` file for a single-file hit.
    #[allow(clippy::too_many_arguments)]
    pub fn drop_blood_finding(
        &mut self,
        bug_id: &str,
        fingerprint: &str,
        seed: u64,
        campaign: &str,
        kind: FindingKind,
        sig: &str,
        tags: &[String],
        outcomes: &HashMap<String, String>,
        source: &str,
        orig_source: Option<String>,
        program: Option<Program>,
        original_lines: usize,
        reduced_lines: usize,
        extra: Option<serde_json::Value>,
    ) -> Result<FindingIndexEntry> {
        let now = now_unix_sec();
        let stem = format!(
            "{bug_id}-{}-{}-seed{seed}",
            &fingerprint[..8],
            sanitize_token(campaign)
        );
        let blood_path = self.findings_dir.join(format!("{stem}.blood"));
        let json_path = self.findings_dir.join(format!("{stem}.json"));

        // Build self-contained single-file Blood repro with full metadata header comments.
        let mut header = String::new();
        header.push_str(
            "// =========================================================================\n",
        );
        header.push_str(&format!("// BloodSmith Finding: {bug_id}\n"));
        header.push_str(&format!("// Campaign:    {campaign}\n"));
        header.push_str(&format!("// Seed:        {seed}\n"));
        header.push_str(&format!("// Kind:        {kind:?}\n"));
        header.push_str(&format!("// Fingerprint: {fingerprint}\n"));
        header.push_str(&format!("// Signature:   {sig}\n"));
        header.push_str(&format!(
            "// Compiler:    {} ({})\n",
            self.state.compiler, self.state.compiler_version
        ));
        header.push_str(&format!("// Tags:        [{}]\n", tags.join(", ")));
        header.push_str(&format!(
            "// Reduced:     {original_lines} -> {reduced_lines} lines\n"
        ));
        let mut sorted_modes: Vec<(&String, &String)> = outcomes.iter().collect();
        sorted_modes.sort_by_key(|(k, _)| *k);
        for (m, o) in sorted_modes {
            header.push_str(&format!("// Outcome[{m}]: {o}\n"));
        }
        header.push_str(
            "// =========================================================================\n\n",
        );
        header.push_str(source);

        atomic_write_bytes(&blood_path, header.as_bytes())?;

        let artifact = FindingJsonArtifact {
            bug_id: bug_id.to_string(),
            seed,
            campaign: campaign.to_string(),
            compiler: self.state.compiler.clone(),
            compiler_version: self.state.compiler_version.clone(),
            kind: kind.clone(),
            fingerprint: fingerprint.to_string(),
            signature: sig.to_string(),
            tags: tags.to_vec(),
            outcomes: outcomes.clone(),
            original_lines,
            reduced_lines,
            found_unix_sec: now,
            program,
            orig_source,
            inc_full: None,
            inc_minimized: None,
            extra,
        };
        atomic_write_json(&json_path, &artifact)?;

        let entry = FindingIndexEntry {
            bug_id: bug_id.to_string(),
            seed,
            campaign: campaign.to_string(),
            kind,
            fingerprint: fingerprint.to_string(),
            signature: sig.to_string(),
            primary_file: blood_path.display().to_string(),
            json_file: json_path.display().to_string(),
            original_lines,
            reduced_lines,
            found_unix_sec: now,
        };
        self.state.findings.push(entry.clone());
        self.append_event(&serde_json::json!({
            "event": "finding",
            "ts": now,
            "entry": entry,
        }))?;
        self.save_checkpoint(0)?;
        Ok(entry)
    }

    /// Atomically drop ONE standalone `.md` report + companion `.json` snapshot for a multi-file incremental hit.
    #[allow(clippy::too_many_arguments)]
    pub fn drop_inc_finding(
        &mut self,
        bug_id: &str,
        fingerprint: &str,
        seed: u64,
        step_idx: usize,
        step_label: &str,
        mode_name: &str,
        channel: &str,
        full_scen: &MultiFileScenario,
        min_scen: &MultiFileScenario,
        warm: &Outcome,
        cold: &Outcome,
        warm_detail: &str,
        cold_detail: &str,
    ) -> Result<FindingIndexEntry> {
        let now = now_unix_sec();
        let stem = format!(
            "{bug_id}-{}-inc-seed{seed}-step{step_idx}-{}",
            &fingerprint[..8],
            sanitize_token(mode_name)
        );
        let md_path = self.findings_dir.join(format!("{stem}.md"));
        let json_path = self.findings_dir.join(format!("{stem}.json"));

        let mut md = String::new();
        md.push_str(&format!("# BloodSmith Incremental Finding `{bug_id}`\n\n"));
        md.push_str(&format!(
            "- **Seed**: `{seed}` (step `{step_idx}`: `{step_label}`)\n"
        ));
        md.push_str(&format!(
            "- **Channel / Mode**: `{channel}` / `{mode_name}`\n"
        ));
        md.push_str(&format!("- **Fingerprint**: `{fingerprint}`\n"));
        md.push_str(&format!(
            "- **Compiler**: `{}` (`{}`)\n",
            self.state.compiler, self.state.compiler_version
        ));
        md.push_str(&format!(
            "- **Steps Minimized**: `{}` -> `{}`\n",
            full_scen.steps.len(),
            min_scen.steps.len()
        ));
        md.push_str(&format!("- **Warm Outcome**: `{}`\n", warm.summary()));
        md.push_str(&format!("- **Cold Outcome**: `{}`\n\n", cold.summary()));
        if !warm_detail.trim().is_empty() {
            md.push_str("## Warm Detail\n```text\n");
            md.push_str(warm_detail.trim());
            md.push_str("\n```\n\n");
        }
        if !cold_detail.trim().is_empty() {
            md.push_str("## Cold Detail\n```text\n");
            md.push_str(cold_detail.trim());
            md.push_str("\n```\n\n");
        }
        for (i, st) in min_scen.steps.iter().enumerate() {
            md.push_str(&format!("## Minimized Step {i}: `{}`\n\n", st.label));
            for (rel, content) in &st.files {
                md.push_str(&format!("### `{rel}`\n```blood\n{content}\n```\n\n"));
            }
        }
        atomic_write_bytes(&md_path, md.as_bytes())?;

        let mut outcomes = HashMap::new();
        outcomes.insert(format!("warm:{mode_name}"), warm.summary());
        outcomes.insert(format!("cold:{mode_name}"), cold.summary());
        let sig = format!(
            "inc:{channel}:{mode_name}:{step_label}:{}_vs_{}",
            warm.tag(),
            cold.tag()
        );
        let kind = if warm.is_safety_violation() || cold.is_safety_violation() {
            FindingKind::SoundnessMemorySafety
        } else {
            FindingKind::BackendMismatch
        };

        let artifact = FindingJsonArtifact {
            bug_id: bug_id.to_string(),
            seed,
            campaign: "inc".to_string(),
            compiler: self.state.compiler.clone(),
            compiler_version: self.state.compiler_version.clone(),
            kind: kind.clone(),
            fingerprint: fingerprint.to_string(),
            signature: sig.clone(),
            tags: vec![
                channel.to_string(),
                mode_name.to_string(),
                step_label.to_string(),
            ],
            outcomes,
            original_lines: full_scen.steps.len(),
            reduced_lines: min_scen.steps.len(),
            found_unix_sec: now,
            program: None,
            orig_source: None,
            inc_full: Some(full_scen.clone()),
            inc_minimized: Some(min_scen.clone()),
            extra: Some(serde_json::json!({
                "warm_detail": warm_detail,
                "cold_detail": cold_detail,
            })),
        };
        atomic_write_json(&json_path, &artifact)?;

        let entry = FindingIndexEntry {
            bug_id: bug_id.to_string(),
            seed,
            campaign: "inc".to_string(),
            kind,
            fingerprint: fingerprint.to_string(),
            signature: sig,
            primary_file: md_path.display().to_string(),
            json_file: json_path.display().to_string(),
            original_lines: full_scen.steps.len(),
            reduced_lines: min_scen.steps.len(),
            found_unix_sec: now,
        };
        self.state.findings.push(entry.clone());
        self.append_event(&serde_json::json!({
            "event": "finding",
            "ts": now,
            "entry": entry,
        }))?;
        self.save_checkpoint(0)?;
        Ok(entry)
    }

    pub fn append_event(&self, value: &serde_json::Value) -> Result<()> {
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.events_path)
            .with_context(|| format!("open {}", self.events_path.display()))?;
        writeln!(f, "{}", serde_json::to_string(value)?)?;
        f.flush()?;
        Ok(())
    }

    pub fn save_checkpoint(&self, extra_elapsed_ms: u128) -> Result<()> {
        let mut snap = self.state.clone();
        snap.updated_unix_sec = now_unix_sec();
        snap.elapsed_ms_total += extra_elapsed_ms;
        atomic_write_json(&self.state_path, &snap)?;
        atomic_write_json(&self.summary_path, &self.build_summary_json(&snap))?;
        Ok(())
    }

    pub fn build_summary_json(&self, st: &RunState) -> serde_json::Value {
        let denom = st.total_generated.max(1) as f64;
        let accept_pct = ((st.total_accepted as f64) * 100.0 / denom * 100.0).round() / 100.0;
        let rt_denom = (st.total_values + st.total_traps).max(1) as f64;
        let non_trap_pct = ((st.total_values as f64) * 100.0 / rt_denom * 100.0).round() / 100.0;
        serde_json::json!({
            "out_dir": self.root.display().to_string(),
            "findings_dir": self.findings_dir.display().to_string(),
            "compiler": st.compiler,
            "compiler_version": st.compiler_version,
            "next_seed": st.next_seed,
            "total_generated": st.total_generated,
            "total_accepted": st.total_accepted,
            "total_rejected": st.total_rejected,
            "total_crashed": st.total_crashed,
            "check_accept_pct": accept_pct,
            "total_values": st.total_values,
            "total_traps": st.total_traps,
            "non_trap_pct": non_trap_pct,
            "findings_total": st.findings_total,
            "findings_unique": st.findings_unique,
            "elapsed_ms_total": st.elapsed_ms_total,
            "per_campaign": st.per_campaign,
            "findings": st.findings,
        })
    }
}

pub fn fingerprint_finding(kind: &FindingKind, sig: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(format!("{kind:?}|{sig}").as_bytes());
    let digest = hasher.finalize();
    format!(
        "{:016x}",
        u64::from_be_bytes(digest[..8].try_into().unwrap())
    )
}

pub fn sanitize_token(s: &str) -> String {
    let mut out: String = s
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(32)
        .collect();
    if out.is_empty() {
        out.push_str("item");
    }
    out
}

pub fn now_unix_sec() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn probe_compiler_version(compiler: &Path) -> String {
    Command::new(compiler)
        .arg("--version")
        .output()
        .ok()
        .map(|o| {
            String::from_utf8_lossy(&o.stdout)
                .trim()
                .lines()
                .next()
                .unwrap_or("unknown")
                .to_string()
        })
        .unwrap_or_else(|| "unknown".to_string())
}

pub(crate) fn atomic_write_json<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    let bytes = serde_json::to_vec_pretty(value)?;
    atomic_write_bytes(path, &bytes)
}

pub(crate) fn atomic_write_bytes(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("create parent dir {}", parent.display()))?;
        }
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    fs::write(&tmp, bytes).with_context(|| format!("write temp {}", tmp.display()))?;
    fs::rename(&tmp, path)
        .with_context(|| format!("rename {} -> {}", tmp.display(), path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn per_finding_drops_single_file_and_resumes_dedup() {
        let tmp = TempDir::new().unwrap();
        let out = tmp.path().join("run1");
        let mut store =
            RunStore::open(&out, Path::new("blood"), 100, false, serde_json::json!({})).unwrap();

        let (bug1, fp1) = store
            .register_hit_fingerprint(
                "csmith",
                &FindingKind::BackendMismatch,
                "vm_vs_x64:value_vs_value",
                &["csmith-ast".into()],
            )
            .unwrap();
        assert_eq!(bug1, "BUG-0001");
        // Same fingerprint + tags must be deduplicated!
        assert!(store
            .register_hit_fingerprint(
                "csmith",
                &FindingKind::BackendMismatch,
                "vm_vs_x64:value_vs_value",
                &["csmith-ast".into()],
            )
            .is_none());

        let mut outcomes = HashMap::new();
        outcomes.insert("vm".into(), "value(111)".into());
        outcomes.insert("x64".into(), "value(222)".into());
        let entry = store
            .drop_blood_finding(
                &bug1,
                &fp1,
                100,
                "csmith",
                FindingKind::BackendMismatch,
                "vm_vs_x64:value_vs_value",
                &["csmith-ast".into()],
                &outcomes,
                "namespace bsfuzz\nfn case_0() -> u64 { 1u64 }\n",
                None,
                None,
                50,
                2,
                None,
            )
            .unwrap();
        assert!(Path::new(&entry.primary_file).is_file());
        assert!(Path::new(&entry.json_file).is_file());
        let text = fs::read_to_string(&entry.primary_file).unwrap();
        assert!(text.contains("BloodSmith Finding: BUG-0001"));
        assert!(text.contains("Outcome[vm]: value(111)"));

        store.state.next_seed = 164;
        store.save_checkpoint(500).unwrap();

        // Resume from state.json: next_seed, next_bug_seq, and dedup set MUST be restored!
        let mut resumed =
            RunStore::open(&out, Path::new("blood"), 1, true, serde_json::json!({})).unwrap();
        assert_eq!(resumed.state.next_seed, 164);
        assert_eq!(resumed.state.next_bug_seq, 2);
        assert!(resumed
            .register_hit_fingerprint(
                "csmith",
                &FindingKind::BackendMismatch,
                "vm_vs_x64:value_vs_value",
                &["csmith-ast".into()],
            )
            .is_none());
    }

    #[test]
    fn resume_preserves_original_config_and_rejects_mode_or_version_mismatch_or_corruption() {
        let tmp = TempDir::new().unwrap();
        let out = tmp.path().join("run_env");
        let orig_cfg = serde_json::json!({
            "mode": "marathon",
            "round_size": 16,
        });
        let mut store =
            RunStore::open(&out, Path::new("blood"), 10, false, orig_cfg.clone()).unwrap();
        store.state.compiler_version = "blood 0.0.28 (#aaaa)".to_string();
        store.save_checkpoint(0).unwrap();

        // Resuming with a different mode MUST error without clobbering config.json.
        let err_mode = RunStore::open(
            &out,
            Path::new("blood"),
            10,
            true,
            serde_json::json!({ "mode": "hunt-corpus", "round_size": 99 }),
        );
        assert!(err_mode.is_err(), "mode mismatch on resume must fail");
        let saved_cfg: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(out.join("config.json")).unwrap()).unwrap();
        assert_eq!(
            saved_cfg, orig_cfg,
            "config.json must stay immutable on failed resume"
        );

        // Resuming with matching mode preserves original config.json and logs resume_session.
        let _ok = RunStore::open(
            &out,
            Path::new("/nonexistent/blood_probe_unknown"),
            10,
            true,
            serde_json::json!({ "mode": "marathon", "round_size": 32 }),
        )
        .unwrap();
        let saved_cfg2: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(out.join("config.json")).unwrap()).unwrap();
        assert_eq!(
            saved_cfg2, orig_cfg,
            "original config.json must remain untouched across --resume"
        );
        let events = fs::read_to_string(out.join("events.jsonl")).unwrap();
        assert!(events.contains("\"event\":\"resume_session\""));

        // Corrupt state.json MUST error and MUST NOT be overwritten with empty defaults.
        let corrupt = "{not-valid-json";
        fs::write(out.join("state.json"), corrupt).unwrap();
        let err_corrupt = RunStore::open(&out, Path::new("blood"), 10, true, orig_cfg);
        assert!(
            err_corrupt.is_err(),
            "corrupt state.json must fail on resume"
        );
        assert_eq!(
            fs::read_to_string(out.join("state.json")).unwrap(),
            corrupt,
            "corrupt state.json must not be clobbered"
        );
    }

    #[test]
    fn mid_chunk_finding_drop_keeps_next_seed_watermark_consistent() {
        let tmp = TempDir::new().unwrap();
        let out = tmp.path().join("run_watermark");
        let mut store = RunStore::open(
            &out,
            Path::new("blood"),
            100,
            false,
            serde_json::json!({"mode": "hunt"}),
        )
        .unwrap();

        // Simulate a chunk [100..108) producing 2 findings where process crashes after finding #1
        // before committing `chunk_next_seed = 108`.
        let (bug1, fp1) = store
            .register_hit_fingerprint("synth-full", &FindingKind::CompilerCrash, "sig_one", &[])
            .unwrap();
        store
            .drop_blood_finding(
                &bug1,
                &fp1,
                101,
                "synth-full",
                FindingKind::CompilerCrash,
                "sig_one",
                &[],
                &HashMap::new(),
                "pub fn main() -> u8 { 0u8 }\n",
                None,
                None,
                1,
                1,
                None,
            )
            .unwrap();

        // Crash before advancing next_seed -> resume must start from 100, deduplicate sig_one,
        // and still capture sig_two!
        let mut resumed = RunStore::open(
            &out,
            Path::new("blood"),
            1,
            true,
            serde_json::json!({"mode": "hunt"}),
        )
        .unwrap();
        assert_eq!(resumed.state.next_seed, 100);
        assert!(
            resumed
                .register_hit_fingerprint("synth-full", &FindingKind::CompilerCrash, "sig_one", &[])
                .is_none(),
            "already-dropped finding #1 must be deduplicated on replay"
        );
        let (bug2, _fp2) = resumed
            .register_hit_fingerprint("synth-full", &FindingKind::CompilerCrash, "sig_two", &[])
            .expect("finding #2 in replayed chunk must not be lost");
        assert_eq!(bug2, "BUG-0002");
    }
}
