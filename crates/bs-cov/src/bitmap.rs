//! SanitizerCoverage snapshot parsing, bitset scanning, and global edge-frequency tracking.

use std::fs;
use std::path::Path;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::atomic_write_bytes;

/// Binary magic header for per-execution SanitizerCoverage snapshot files (`BSCOV001`).
pub const COV_MAGIC: &[u8; 8] = b"BSCOV001";

/// Binary magic header for persisted [`GlobalCoverage`] checkpoint files (`BSGCOV01`).
pub const GLOBAL_COV_MAGIC: &[u8; 8] = b"BSGCOV01";

/// Default frequency threshold below which an edge is considered rare (`freq < 4`).
pub const DEFAULT_RARE_THRESHOLD: u32 = 4;

const SNAPSHOT_HEADER_LEN: usize = 16;
const GLOBAL_HEADER_LEN: usize = 32;

/// Computes the packed bitset byte length required for `total_edges` guards (`1..=total_edges`).
#[inline]
fn bitset_len(total_edges: u32) -> usize {
    (total_edges as usize / 8) + 1
}

/// Decodes a little-endian `u32` from a 4-byte slice.
#[inline]
fn read_u32_le(slice: &[u8]) -> u32 {
    let mut arr = [0u8; 4];
    arr.copy_from_slice(slice);
    u32::from_le_bytes(arr)
}

/// Decodes a little-endian `u64` from an 8-byte slice.
#[inline]
fn read_u64_le(slice: &[u8]) -> u64 {
    let mut arr = [0u8; 8];
    arr.copy_from_slice(slice);
    u64::from_le_bytes(arr)
}

/// Iterates all set guard IDs in `1..=total_edges` in ascending order using 64-bit word skipping.
fn for_each_hit_edge(total_edges: u32, bits: &[u8], mut f: impl FnMut(u32)) {
    if total_edges == 0 || bits.is_empty() {
        return;
    }

    let max_bytes = bitset_len(total_edges).min(bits.len());
    let slice = &bits[..max_bytes];
    let mut chunks = slice.chunks_exact(8);
    let mut byte_idx = 0usize;

    for chunk in &mut chunks {
        let mut arr = [0u8; 8];
        arr.copy_from_slice(chunk);
        let mut word = u64::from_le_bytes(arr);
        if byte_idx == 0 {
            // Guard ID 0 is reserved/unused; valid guard IDs are 1..=total_edges.
            word &= !1u64;
        }
        while word != 0 {
            let bit = word.trailing_zeros();
            let edge_id = (byte_idx as u64) * 8 + u64::from(bit);
            if edge_id <= u64::from(total_edges) {
                f(edge_id as u32);
            }
            word &= word - 1;
        }
        byte_idx += 8;
    }

    for &raw_byte in chunks.remainder() {
        let mut byte = raw_byte;
        if byte_idx == 0 {
            byte &= !1u8;
        }
        while byte != 0 {
            let bit = byte.trailing_zeros();
            let edge_id = (byte_idx as u64) * 8 + u64::from(bit);
            if edge_id <= u64::from(total_edges) {
                f(edge_id as u32);
            }
            byte &= byte - 1;
        }
        byte_idx += 1;
    }
}

/// Per-execution SanitizerCoverage bitset decoded from a `BSCOV001` dump.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoverageSnapshot {
    /// Total number of instrumented SanitizerCoverage guards (`1..=total_edges`).
    pub total_edges: u32,
    /// Number of hits recorded in the snapshot header.
    pub hit_count: u32,
    /// Packed edge bitset where guard `i` (`1 <= i <= total_edges`) occupies bit `(i & 7)` of byte `(i >> 3)`.
    pub bits: Vec<u8>,
}

impl CoverageSnapshot {
    /// Decodes a [`CoverageSnapshot`] from a `BSCOV001` byte buffer.
    ///
    /// Validates the 8-byte magic header, minimum header length, and exact bitset length.
    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        if data.len() < SNAPSHOT_HEADER_LEN {
            bail!(
                "coverage snapshot too short: {} bytes (expected at least {})",
                data.len(),
                SNAPSHOT_HEADER_LEN
            );
        }

        if &data[0..8] != COV_MAGIC {
            bail!(
                "invalid coverage snapshot magic: expected {:?}, got {:?}",
                COV_MAGIC,
                &data[0..8]
            );
        }

        let total_edges = read_u32_le(&data[8..12]);
        let hit_count = read_u32_le(&data[12..16]);
        let expected_bitset_len = bitset_len(total_edges);
        let expected_len = SNAPSHOT_HEADER_LEN
            .checked_add(expected_bitset_len)
            .context("coverage snapshot size overflow")?;

        if data.len() != expected_len {
            bail!(
                "invalid coverage snapshot length: got {} bytes, expected {} for total_edges={}",
                data.len(),
                expected_len,
                total_edges
            );
        }

        Ok(Self {
            total_edges,
            hit_count,
            bits: data[SNAPSHOT_HEADER_LEN..].to_vec(),
        })
    }

    /// Reads and decodes a `BSCOV001` snapshot from disk.
    pub fn read_file(path: &Path) -> Result<Self> {
        let data = fs::read(path)
            .with_context(|| format!("failed to read coverage snapshot {}", path.display()))?;
        Self::from_bytes(&data)
            .with_context(|| format!("failed to parse coverage snapshot {}", path.display()))
    }

    /// Serializes this snapshot into the `BSCOV001` binary format.
    pub fn to_bytes(&self) -> Vec<u8> {
        let expected_bitset_len = bitset_len(self.total_edges);
        let mut out = Vec::with_capacity(SNAPSHOT_HEADER_LEN + expected_bitset_len);
        out.extend_from_slice(COV_MAGIC);
        out.extend_from_slice(&self.total_edges.to_le_bytes());
        out.extend_from_slice(&self.hit_count.to_le_bytes());

        if self.bits.len() >= expected_bitset_len {
            out.extend_from_slice(&self.bits[..expected_bitset_len]);
        } else {
            out.extend_from_slice(&self.bits);
            out.resize(SNAPSHOT_HEADER_LEN + expected_bitset_len, 0);
        }
        out
    }

    /// Constructs a synthetic snapshot from a total guard count and list of hit guard IDs.
    ///
    /// Out-of-range guard IDs (`0` or `> total_edges`) are ignored, and duplicate IDs are
    /// counted once in `hit_count`.
    pub fn from_hit_edges(total_edges: u32, edges: &[u32]) -> Self {
        let mut bits = vec![0u8; bitset_len(total_edges)];
        let mut hit_count = 0u32;

        for &edge_id in edges {
            if edge_id == 0 || edge_id > total_edges {
                continue;
            }
            let byte_idx = (edge_id >> 3) as usize;
            let mask = 1u8 << (edge_id & 7);
            if (bits[byte_idx] & mask) == 0 {
                bits[byte_idx] |= mask;
                hit_count += 1;
            }
        }

        Self {
            total_edges,
            hit_count,
            bits,
        }
    }

    /// Returns `true` if `edge_id` (`1 <= edge_id <= total_edges`) is marked hit in this snapshot.
    pub fn is_edge_hit(&self, edge_id: u32) -> bool {
        if edge_id == 0 || edge_id > self.total_edges {
            return false;
        }
        let byte_idx = (edge_id >> 3) as usize;
        let mask = 1u8 << (edge_id & 7);
        self.bits.get(byte_idx).is_some_and(|&b| (b & mask) != 0)
    }

    /// Returns all hit guard IDs (`1..=total_edges`) in ascending order.
    pub fn hit_edges(&self) -> Vec<u32> {
        let cap = (self.hit_count.min(self.total_edges) as usize).min(65_536);
        let mut edges = Vec::with_capacity(cap);
        for_each_hit_edge(self.total_edges, &self.bits, |id| edges.push(id));
        edges
    }
}

/// Incremental novelty and rarity metrics yielded by observing a single [`CoverageSnapshot`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CoverageDelta {
    /// Total instrumented guard count known globally after observing the snapshot.
    pub total_edges: u32,
    /// Number of unique valid edges (`1..=snap.total_edges`) hit during this execution.
    pub exec_hit_edges: u32,
    /// Number of edges hit for the first time globally during this execution.
    pub new_edges: u32,
    /// Number of hit edges whose prior global hit frequency was strictly below `rare_threshold`.
    pub rare_edges: u32,
    /// Sum of `1.0 / (1.0 + prior_freq)` across all edges hit in this execution.
    pub rarity_score: f64,
    /// Total globally covered unique edges after observing this execution.
    pub global_covered: u32,
}

impl CoverageDelta {
    /// Returns `true` if this execution discovered at least one previously unseen edge.
    pub fn is_interesting(&self) -> bool {
        self.new_edges > 0
    }
}

/// High-level summary of cumulative global coverage state.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CoverageSummary {
    /// Total number of instrumented guards tracked.
    pub total_edges: u32,
    /// Number of unique guards hit at least once.
    pub covered_edges: u32,
    /// Percentage of covered guards (`0.0..=100.0`).
    pub coverage_pct: f64,
    /// Total executions observed.
    pub total_execs: u64,
    /// Number of executions that discovered at least one new edge.
    pub new_edge_discoveries: u64,
    /// Number of covered edges with `0 < freq < rare_threshold`.
    pub rare_edge_count: u32,
}

/// Cumulative global edge-frequency tracker with rarity scoring and atomic binary checkpoints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlobalCoverage {
    total_edges: u32,
    covered_edges: u32,
    edge_freq: Vec<u32>,
    total_execs: u64,
    new_edge_discoveries: u64,
    rare_threshold: u32,
}

impl Default for GlobalCoverage {
    fn default() -> Self {
        Self::new()
    }
}

impl GlobalCoverage {
    /// Creates an empty [`GlobalCoverage`] tracker using [`DEFAULT_RARE_THRESHOLD`] (`4`).
    pub fn new() -> Self {
        Self::with_rare_threshold(DEFAULT_RARE_THRESHOLD)
    }

    /// Creates an empty [`GlobalCoverage`] tracker with a custom rarity threshold.
    pub fn with_rare_threshold(rare_threshold: u32) -> Self {
        Self {
            total_edges: 0,
            covered_edges: 0,
            edge_freq: vec![0u32; 1],
            total_execs: 0,
            new_edge_discoveries: 0,
            rare_threshold,
        }
    }

    /// Observes a single execution snapshot, updating global edge frequencies and returning its delta.
    pub fn observe(&mut self, snap: &CoverageSnapshot) -> CoverageDelta {
        if snap.total_edges > self.total_edges {
            self.total_edges = snap.total_edges;
            self.edge_freq.resize(self.total_edges as usize + 1, 0);
        }

        let mut exec_hit_edges = 0u32;
        let mut new_edges = 0u32;
        let mut rare_edges = 0u32;
        let mut rarity_score = 0.0f64;

        for_each_hit_edge(snap.total_edges, &snap.bits, |id| {
            exec_hit_edges += 1;
            let slot = &mut self.edge_freq[id as usize];
            let freq = *slot;
            if freq == 0 {
                new_edges += 1;
                self.covered_edges += 1;
            }
            if freq < self.rare_threshold {
                rare_edges += 1;
            }
            rarity_score += 1.0 / (1.0 + f64::from(freq));
            *slot = freq.saturating_add(1);
        });

        self.total_execs = self.total_execs.saturating_add(1);
        if new_edges > 0 {
            self.new_edge_discoveries = self.new_edge_discoveries.saturating_add(1);
        }

        CoverageDelta {
            total_edges: self.total_edges,
            exec_hit_edges,
            new_edges,
            rare_edges,
            rarity_score,
            global_covered: self.covered_edges,
        }
    }

    /// Returns the cumulative hit frequency for `edge_id` (`0` if unseen or out of range).
    pub fn edge_frequency(&self, edge_id: u32) -> u32 {
        if edge_id == 0 || edge_id > self.total_edges {
            return 0;
        }
        self.edge_freq.get(edge_id as usize).copied().unwrap_or(0)
    }

    /// Returns total instrumented edge count known globally.
    pub fn total_edges(&self) -> u32 {
        self.total_edges
    }

    /// Returns total unique covered edges.
    pub fn covered_edges(&self) -> u32 {
        self.covered_edges
    }

    /// Returns total number of executions observed.
    pub fn total_execs(&self) -> u64 {
        self.total_execs
    }

    /// Returns total number of executions that yielded at least one new edge.
    pub fn new_edge_discoveries(&self) -> u64 {
        self.new_edge_discoveries
    }

    /// Returns the configured rarity threshold.
    pub fn rare_threshold(&self) -> u32 {
        self.rare_threshold
    }

    /// Returns covered edge percentage in `0.0..=100.0` (`0.0` if `total_edges == 0`).
    pub fn coverage_pct(&self) -> f64 {
        if self.total_edges == 0 {
            return 0.0;
        }
        (f64::from(self.covered_edges) * 100.0) / f64::from(self.total_edges)
    }

    /// Produces a [`CoverageSummary`] snapshot of the current global state.
    pub fn summary(&self) -> CoverageSummary {
        let rare_edge_count = self
            .edge_freq
            .iter()
            .skip(1)
            .take(self.total_edges as usize)
            .filter(|&&freq| freq > 0 && freq < self.rare_threshold)
            .count() as u32;

        CoverageSummary {
            total_edges: self.total_edges,
            covered_edges: self.covered_edges,
            coverage_pct: self.coverage_pct(),
            total_execs: self.total_execs,
            new_edge_discoveries: self.new_edge_discoveries,
            rare_edge_count,
        }
    }

    /// Atomically persists the global coverage checkpoint in `BSGCOV01` binary format.
    pub fn save_binary(&self, path: &Path) -> Result<()> {
        let freq_len = self.total_edges as usize + 1;
        let payload_len = freq_len
            .checked_mul(4)
            .and_then(|n| n.checked_add(GLOBAL_HEADER_LEN))
            .context("global coverage checkpoint size overflow")?;

        let mut buf = Vec::with_capacity(payload_len);
        buf.extend_from_slice(GLOBAL_COV_MAGIC);
        buf.extend_from_slice(&self.total_edges.to_le_bytes());
        buf.extend_from_slice(&self.rare_threshold.to_le_bytes());
        buf.extend_from_slice(&self.total_execs.to_le_bytes());
        buf.extend_from_slice(&self.new_edge_discoveries.to_le_bytes());

        for idx in 0..freq_len {
            let freq = self.edge_freq.get(idx).copied().unwrap_or(0);
            buf.extend_from_slice(&freq.to_le_bytes());
        }

        atomic_write_bytes(path, &buf)
    }

    /// Loads a [`GlobalCoverage`] checkpoint from a `BSGCOV01` binary file, reconstructing
    /// `covered_edges` from the persisted edge frequencies.
    pub fn load_binary(path: &Path) -> Result<Self> {
        let data = fs::read(path)
            .with_context(|| format!("failed to read global coverage {}", path.display()))?;

        if data.len() < GLOBAL_HEADER_LEN {
            bail!(
                "global coverage file too short: {} bytes (expected at least {})",
                data.len(),
                GLOBAL_HEADER_LEN
            );
        }

        if &data[0..8] != GLOBAL_COV_MAGIC {
            bail!(
                "invalid global coverage magic: expected {:?}, got {:?}",
                GLOBAL_COV_MAGIC,
                &data[0..8]
            );
        }

        let total_edges = read_u32_le(&data[8..12]);
        let rare_threshold = read_u32_le(&data[12..16]);
        let total_execs = read_u64_le(&data[16..24]);
        let new_edge_discoveries = read_u64_le(&data[24..32]);

        let freq_len = (total_edges as usize)
            .checked_add(1)
            .context("global coverage edge count overflow")?;
        let expected_len = freq_len
            .checked_mul(4)
            .and_then(|n| n.checked_add(GLOBAL_HEADER_LEN))
            .context("global coverage file size overflow")?;

        if data.len() != expected_len {
            bail!(
                "invalid global coverage file length: got {} bytes, expected {} for total_edges={}",
                data.len(),
                expected_len,
                total_edges
            );
        }

        let mut edge_freq = Vec::with_capacity(freq_len);
        for chunk in data[GLOBAL_HEADER_LEN..].chunks_exact(4) {
            edge_freq.push(read_u32_le(chunk));
        }

        let covered_edges = edge_freq
            .iter()
            .skip(1)
            .filter(|&&freq| freq > 0)
            .count() as u32;

        Ok(Self {
            total_edges,
            covered_edges,
            edge_freq,
            total_execs,
            new_edge_discoveries,
            rare_threshold,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn snapshot_roundtrip_and_boundary_bit_indexing() {
        let edges = [1, 7, 8, 9, 1024];
        let snap = CoverageSnapshot::from_hit_edges(1024, &edges);

        assert_eq!(snap.total_edges, 1024);
        assert_eq!(snap.hit_count, 5);
        assert_eq!(snap.bits.len(), ((1024 + 8) / 8) as usize);

        // Verify exact bit positions per BSCOV001 contract:
        // guard i -> byte (i >> 3), bit (i & 7)
        assert_eq!(snap.bits[0], (1u8 << 1) | (1u8 << 7));
        assert_eq!(snap.bits[1], (1u8 << 0) | (1u8 << 1));
        assert_eq!(snap.bits[128], 1u8 << 0);

        for &e in &edges {
            assert!(snap.is_edge_hit(e), "expected edge {e} to be hit");
        }
        assert!(!snap.is_edge_hit(0));
        assert!(!snap.is_edge_hit(2));
        assert!(!snap.is_edge_hit(1023));
        assert!(!snap.is_edge_hit(1025));
        assert_eq!(snap.hit_edges(), edges);

        let encoded = snap.to_bytes();
        assert_eq!(&encoded[0..8], COV_MAGIC);
        assert_eq!(encoded.len(), 16 + 129);

        let decoded = CoverageSnapshot::from_bytes(&encoded).expect("valid BSCOV001 decode");
        assert_eq!(decoded, snap);

        let dir = TempDir::new().expect("tempdir");
        let path = dir.path().join("exec.bscov");
        fs::write(&path, &encoded).expect("write snapshot");
        let from_file = CoverageSnapshot::read_file(&path).expect("read_file");
        assert_eq!(from_file, snap);
    }

    #[test]
    fn snapshot_ignores_out_of_range_and_duplicate_edges() {
        let snap = CoverageSnapshot::from_hit_edges(10, &[0, 3, 3, 10, 11, 999]);
        assert_eq!(snap.hit_count, 2);
        assert_eq!(snap.hit_edges(), vec![3, 10]);
        assert!(!snap.is_edge_hit(0));
        assert!(!snap.is_edge_hit(11));
    }

    #[test]
    fn snapshot_rejects_invalid_magic_and_truncated_buffers() {
        // Too short for header.
        let err = CoverageSnapshot::from_bytes(b"BSCOV").unwrap_err();
        assert!(err.to_string().contains("too short"));

        // Wrong magic.
        let mut bad_magic = CoverageSnapshot::from_hit_edges(8, &[1]).to_bytes();
        bad_magic[0..8].copy_from_slice(b"BADMAGIC");
        let err = CoverageSnapshot::from_bytes(&bad_magic).unwrap_err();
        assert!(err.to_string().contains("invalid coverage snapshot magic"));

        // Truncated bitset.
        let valid = CoverageSnapshot::from_hit_edges(64, &[1, 64]).to_bytes();
        let err = CoverageSnapshot::from_bytes(&valid[..valid.len() - 1]).unwrap_err();
        assert!(err.to_string().contains("invalid coverage snapshot length"));

        // Trailing garbage bytes.
        let mut extended = valid;
        extended.push(0);
        let err = CoverageSnapshot::from_bytes(&extended).unwrap_err();
        assert!(err.to_string().contains("invalid coverage snapshot length"));
    }

    #[test]
    fn global_coverage_tracks_novelty_rarity_decay_and_summary() {
        let mut global = GlobalCoverage::new(); // default rare_threshold = 4
        let snap = CoverageSnapshot::from_hit_edges(100, &[1, 8, 64]);

        // Hit 1: all 3 edges are new (prior freq 0 -> rarity 1.0 each).
        let d1 = global.observe(&snap);
        assert!(d1.is_interesting());
        assert_eq!(d1.exec_hit_edges, 3);
        assert_eq!(d1.new_edges, 3);
        assert_eq!(d1.rare_edges, 3);
        assert!((d1.rarity_score - 3.0).abs() < 1e-9);
        assert_eq!(d1.global_covered, 3);

        // Hit 2: prior freq 1 -> rarity 0.5 each, still rare (< 4).
        let d2 = global.observe(&snap);
        assert!(!d2.is_interesting());
        assert_eq!(d2.new_edges, 0);
        assert_eq!(d2.rare_edges, 3);
        assert!((d2.rarity_score - 1.5).abs() < 1e-9);

        // Hit 3: prior freq 2 -> rarity 1/3 each, still rare (< 4).
        let d3 = global.observe(&snap);
        assert_eq!(d3.rare_edges, 3);
        assert!((d3.rarity_score - 1.0).abs() < 1e-9);

        // Hit 4: prior freq 3 -> rarity 0.25 each, still rare (< 4).
        let d4 = global.observe(&snap);
        assert_eq!(d4.rare_edges, 3);
        assert!((d4.rarity_score - 0.75).abs() < 1e-9);

        // Hit 5: prior freq 4 -> no longer rare (4 < 4 is false), rarity 0.2 each.
        let d5 = global.observe(&snap);
        assert_eq!(d5.rare_edges, 0);
        assert!((d5.rarity_score - 0.6).abs() < 1e-9);

        // Add one more edge that stays rare (freq = 1 < 4).
        let snap2 = CoverageSnapshot::from_hit_edges(100, &[99]);
        let d6 = global.observe(&snap2);
        assert!(d6.is_interesting());
        assert_eq!(d6.new_edges, 1);
        assert_eq!(d6.global_covered, 4);

        let summary = global.summary();
        assert_eq!(summary.total_edges, 100);
        assert_eq!(summary.covered_edges, 4);
        assert!((summary.coverage_pct - 4.0).abs() < 1e-9);
        assert_eq!(summary.total_execs, 6);
        assert_eq!(summary.new_edge_discoveries, 2);
        assert_eq!(summary.rare_edge_count, 1); // only edge 99 has 0 < freq < 4
    }

    #[test]
    fn global_coverage_grows_dynamically_with_larger_snapshots() {
        let mut global = GlobalCoverage::with_rare_threshold(3);

        let small = CoverageSnapshot::from_hit_edges(16, &[1, 16]);
        let d1 = global.observe(&small);
        assert_eq!(d1.total_edges, 16);
        assert_eq!(d1.new_edges, 2);

        let larger = CoverageSnapshot::from_hit_edges(512, &[16, 256, 512]);
        let d2 = global.observe(&larger);
        assert_eq!(d2.total_edges, 512);
        assert_eq!(d2.exec_hit_edges, 3);
        assert_eq!(d2.new_edges, 2);
        assert_eq!(d2.global_covered, 4);

        assert_eq!(global.edge_frequency(1), 1);
        assert_eq!(global.edge_frequency(16), 2);
        assert_eq!(global.edge_frequency(256), 1);
        assert_eq!(global.edge_frequency(512), 1);
        assert_eq!(global.edge_frequency(513), 0);
    }

    #[test]
    fn global_coverage_binary_save_and_load_roundtrip() {
        let mut global = GlobalCoverage::with_rare_threshold(5);
        global.observe(&CoverageSnapshot::from_hit_edges(200, &[1, 7, 64, 200]));
        global.observe(&CoverageSnapshot::from_hit_edges(200, &[7, 64, 150]));

        let dir = TempDir::new().expect("tempdir");
        let checkpoint = dir.path().join("nested/state/global.bsgcov");
        global.save_binary(&checkpoint).expect("save_binary");

        let loaded = GlobalCoverage::load_binary(&checkpoint).expect("load_binary");
        assert_eq!(loaded, global);
        assert_eq!(loaded.covered_edges(), 5);
        assert_eq!(loaded.edge_frequency(7), 2);
        assert_eq!(loaded.edge_frequency(150), 1);
        assert_eq!(loaded.summary(), global.summary());

        // Corrupted magic should fail cleanly.
        let mut raw = fs::read(&checkpoint).expect("read raw");
        raw[0..8].copy_from_slice(b"NOTVALID");
        let bad_path = dir.path().join("bad.bsgcov");
        fs::write(&bad_path, &raw).expect("write bad");
        assert!(GlobalCoverage::load_binary(&bad_path).is_err());

        // Overwriting existing checkpoint atomically leaves no stray temp files.
        global.observe(&CoverageSnapshot::from_hit_edges(200, &[199]));
        global.save_binary(&checkpoint).expect("overwrite save_binary");
        let reloaded = GlobalCoverage::load_binary(&checkpoint).expect("reload");
        assert_eq!(reloaded.covered_edges(), 6);
        let entries: Vec<_> = fs::read_dir(checkpoint.parent().expect("parent"))
            .expect("read_dir")
            .collect();
        assert_eq!(entries.len(), 1);
    }

    #[test]
    fn dirty_guard_zero_and_trailing_bits_are_ignored() {
        // total_edges = 9 -> bitset_len = 2 bytes; valid guard IDs are 1..=9.
        // Set bit 0 (invalid guard 0), valid guard 1, valid guard 9, and invalid guards 10..=15.
        let raw_bits = vec![0b0000_0011u8, 0b1111_1110u8];
        let snap = CoverageSnapshot {
            total_edges: 9,
            hit_count: 9,
            bits: raw_bits,
        };
        assert_eq!(snap.hit_edges(), vec![1, 9]);
        assert!(!snap.is_edge_hit(0));
        assert!(!snap.is_edge_hit(10));

        let mut global = GlobalCoverage::new();
        let delta = global.observe(&snap);
        assert_eq!(delta.exec_hit_edges, 2);
        assert_eq!(delta.new_edges, 2);
        assert_eq!(delta.global_covered, 2);
        assert_eq!(global.edge_frequency(0), 0);
        assert_eq!(global.edge_frequency(1), 1);
        assert_eq!(global.edge_frequency(9), 1);

        // Also test empty (total_edges = 0) snapshot and checkpoint roundtrip.
        let empty = CoverageSnapshot::from_hit_edges(0, &[0, 1]);
        assert_eq!(empty.hit_edges(), Vec::<u32>::new());
        let decoded_empty =
            CoverageSnapshot::from_bytes(&empty.to_bytes()).expect("decode empty snapshot");
        assert_eq!(decoded_empty, empty);
        let empty_global = GlobalCoverage::new();
        assert_eq!(empty_global.coverage_pct(), 0.0);
        let dir = TempDir::new().expect("tempdir");
        let empty_path = dir.path().join("empty.bsgcov");
        empty_global.save_binary(&empty_path).expect("save empty");
        assert_eq!(
            GlobalCoverage::load_binary(&empty_path).expect("load empty"),
            empty_global
        );
    }
}
