//! Evolutionary corpus queue (AFLFast-style power schedule) and UCB1 campaign arm scheduler.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::atomic_write_bytes;
use crate::bitmap::{CoverageDelta, GlobalCoverage};

/// Default maximum corpus capacity before eviction kicks in.
pub const DEFAULT_MAX_ENTRIES: usize = 2048;

const MIN_ENERGY: usize = 1;
const MAX_ENERGY: usize = 32;
const FUZZ_DECAY_EXPONENT: f64 = 1.35;
const EMA_ALPHA: f64 = 0.35;
const UNEXPLORED_MULTIPLIER: f64 = 1.25;
const MIN_MULTIPLIER: f64 = 0.5;
const MAX_MULTIPLIER: f64 = 2.5;

type CostKey = (u128, usize, u64, u64);

/// Computes a lowercase hexadecimal SHA-256 digest for deduplicating corpus inputs.
fn sha256_hex(source: &str) -> String {
    let digest = Sha256::digest(source.as_bytes());
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

/// Computes the deterministic favored-edge cost key preferring smaller `source_len * exec_us.max(1)`.
#[inline]
fn entry_cost_key(source_len: usize, exec_us: u64, id: u64) -> CostKey {
    let product = (source_len as u128).saturating_mul(u128::from(exec_us.max(1)));
    (product, source_len, exec_us, id)
}

/// Computes static retention priority for capacity eviction (lower value is evicted first).
fn eviction_priority(entry: &CorpusEntry) -> f64 {
    let base = 1.0
        + entry.rarity_score.max(0.0)
        + f64::from(entry.discovered_new_edges) * 0.5
        + f64::from(entry.rare_edges) * 0.25
        + f64::from(entry.findings_produced) * 20.0;
    let decay = 1.0 / (1.0 + f64::from(entry.fuzz_count)).powf(FUZZ_DECAY_EXPONENT);
    let size_factor = 1.0 / (1.0 + (entry.source_len as f64 / 1024.0).ln_1p());
    let score = base * decay * size_factor;
    if score.is_finite() {
        score
    } else {
        0.0
    }
}

/// Orders two non-favored eviction candidates so the lowest-priority (worst) entry compares `Less`.
fn cmp_eviction_candidate(a: &CorpusEntry, b: &CorpusEntry) -> Ordering {
    eviction_priority(a)
        .total_cmp(&eviction_priority(b))
        .then_with(|| b.fuzz_count.cmp(&a.fuzz_count))
        .then_with(|| a.id.cmp(&b.id))
}

/// Orders two favored entries so the most over-fuzzed (and oldest on ties) compares `Less`.
fn cmp_overfuzzed_oldest(a: &CorpusEntry, b: &CorpusEntry) -> Ordering {
    b.fuzz_count
        .cmp(&a.fuzz_count)
        .then_with(|| a.id.cmp(&b.id))
}

/// A single coverage-interesting input retained in the evolutionary [`CorpusQueue`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CorpusEntry {
    /// Monotonically assigned entry identifier (`>= 1`).
    pub id: u64,
    /// Lowercase SHA-256 hex digest of [`Self::source`].
    pub source_hash: String,
    /// Source text of the corpus seed.
    pub source: String,
    /// Provenance label describing which generator/mutator produced this seed.
    pub origin: String,
    /// Byte length of [`Self::source`].
    pub source_len: usize,
    /// New edges discovered when this seed was first observed.
    pub discovered_new_edges: u32,
    /// Rare edges hit when this seed was first observed.
    pub rare_edges: u32,
    /// Initial rarity score recorded at insertion time.
    pub rarity_score: f64,
    /// Execution latency in microseconds.
    pub exec_us: u64,
    /// Number of times this seed has been scheduled for mutation/fuzzing.
    pub fuzz_count: u32,
    /// Number of crash/miscompile findings attributed to mutations of this seed.
    pub findings_produced: u32,
    /// Guard IDs hit by this seed during coverage observation.
    pub hit_edges: Vec<u32>,
}

/// Bounded evolutionary corpus with favored-edge tracking and AFLFast-inspired power scheduling.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorpusQueue {
    entries: Vec<CorpusEntry>,
    #[serde(skip)]
    seen_hashes: HashSet<String>,
    #[serde(skip)]
    favored_by_edge: HashMap<u32, u64>,
    #[serde(skip)]
    favored_counts: HashMap<u64, usize>,
    #[serde(skip)]
    entry_costs: HashMap<u64, CostKey>,
    next_id: u64,
    max_entries: usize,
}

impl Default for CorpusQueue {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_ENTRIES)
    }
}

impl CorpusQueue {
    /// Creates an empty [`CorpusQueue`] bounded to at most `max_entries` (clamped to `>= 1`).
    pub fn new(max_entries: usize) -> Self {
        Self {
            entries: Vec::new(),
            seen_hashes: HashSet::new(),
            favored_by_edge: HashMap::new(),
            favored_counts: HashMap::new(),
            entry_costs: HashMap::new(),
            next_id: 1,
            max_entries: max_entries.max(1),
        }
    }

    /// Returns the number of seeds currently retained in the queue.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the corpus queue contains no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns a slice of all retained [`CorpusEntry`] items.
    pub fn entries(&self) -> &[CorpusEntry] {
        &self.entries
    }

    /// Deduplicates and inserts a new corpus seed, updating favored-edge winners and enforcing capacity.
    ///
    /// Returns `None` if an identical source (by SHA-256) has already been seen; otherwise returns
    /// the newly assigned entry ID.
    pub fn add_seed(
        &mut self,
        source: String,
        origin: String,
        delta: Option<&CoverageDelta>,
        hit_edges: Vec<u32>,
        exec_us: u64,
    ) -> Option<u64> {
        let source_hash = sha256_hex(&source);
        if self.seen_hashes.contains(&source_hash) {
            return None;
        }

        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        let source_len = source.len();

        let (discovered_new_edges, rare_edges, rarity_score) = match delta {
            Some(d) => (d.new_edges, d.rare_edges, d.rarity_score),
            None => (0, 0, 0.0),
        };

        let entry = CorpusEntry {
            id,
            source_hash: source_hash.clone(),
            source,
            origin,
            source_len,
            discovered_new_edges,
            rare_edges,
            rarity_score,
            exec_us,
            fuzz_count: 0,
            findings_produced: 0,
            hit_edges,
        };

        self.seen_hashes.insert(source_hash);
        let cost = entry_cost_key(entry.source_len, entry.exec_us, entry.id);
        self.entry_costs.insert(entry.id, cost);
        self.update_favored_for_entry(entry.id, cost, &entry.hit_edges);
        self.entries.push(entry);

        while self.entries.len() > self.max_entries {
            self.evict_one();
        }

        Some(id)
    }

    /// Returns `true` if `entry_id` is currently the smallest/fastest winner for at least one edge.
    pub fn is_favored(&self, entry_id: u64) -> bool {
        self.favored_counts.get(&entry_id).is_some_and(|&c| c > 0)
    }

    /// Computes AFLFast-inspired mutation energy in `1..=32` for `entry` against live `global` frequencies.
    pub fn compute_energy(&self, entry: &CorpusEntry, global: &GlobalCoverage) -> usize {
        Self::quantize_energy(self.compute_energy_f64(entry, global))
    }

    /// Performs weighted roulette selection across corpus entries, increments the selected entry's
    /// `fuzz_count`, and returns `(cloned_entry, energy)`.
    pub fn select_next(
        &mut self,
        global: &GlobalCoverage,
        rng: &mut ChaCha8Rng,
    ) -> Option<(CorpusEntry, usize)> {
        if self.entries.is_empty() {
            return None;
        }

        let mut raw_scores = Vec::with_capacity(self.entries.len());
        let mut weights = Vec::with_capacity(self.entries.len());
        let mut total_weight = 0.0f64;

        for entry in &self.entries {
            let raw = self.compute_energy_f64(entry, global);
            let favored_weight = if self.is_favored(entry.id) { 1.5 } else { 1.0 };
            let weight = (raw * favored_weight).max(1e-6);
            raw_scores.push(raw);
            weights.push(weight);
            total_weight += weight;
        }

        let chosen_idx = if total_weight > 0.0 && total_weight.is_finite() {
            let target = rng.gen_range(0.0..total_weight);
            let mut cumulative = 0.0f64;
            let mut picked = self.entries.len() - 1;
            for (idx, &w) in weights.iter().enumerate() {
                cumulative += w;
                if target < cumulative {
                    picked = idx;
                    break;
                }
            }
            picked
        } else {
            rng.gen_range(0..self.entries.len())
        };

        let energy = Self::quantize_energy(raw_scores[chosen_idx]);
        let entry = &mut self.entries[chosen_idx];
        entry.fuzz_count = entry.fuzz_count.saturating_add(1);
        Some((entry.clone(), energy))
    }

    /// Increments `findings_produced` for the seed matching `entry_id` if still retained.
    pub fn record_finding_for(&mut self, entry_id: u64) {
        if let Some(entry) = self.entries.iter_mut().find(|e| e.id == entry_id) {
            entry.findings_produced = entry.findings_produced.saturating_add(1);
        }
    }

    /// Atomically persists the corpus queue to JSON via temp-file write + rename.
    pub fn save_json(&self, path: &Path) -> Result<()> {
        let bytes = serde_json::to_vec_pretty(self).context("failed to serialize corpus queue")?;
        atomic_write_bytes(path, &bytes)
    }

    /// Loads a [`CorpusQueue`] from JSON and cleanly rebuilds `seen_hashes` and `favored_by_edge`.
    pub fn load_json(path: &Path) -> Result<Self> {
        let bytes =
            fs::read(path).with_context(|| format!("failed to read corpus {}", path.display()))?;
        let mut queue: Self = serde_json::from_slice(&bytes)
            .with_context(|| format!("failed to parse corpus JSON {}", path.display()))?;
        queue.rebuild_indices();
        Ok(queue)
    }

    /// Computes unrounded floating-point energy score for both quantized energy and selection weighting.
    fn compute_energy_f64(&self, entry: &CorpusEntry, global: &GlobalCoverage) -> f64 {
        let live_rarity = if entry.hit_edges.is_empty() {
            entry.rarity_score.max(0.0)
        } else {
            entry
                .hit_edges
                .iter()
                .map(|&edge_id| 1.0 / (1.0 + f64::from(global.edge_frequency(edge_id))))
                .sum::<f64>()
        };

        let rarity_factor = 1.0 + 4.0 * live_rarity.ln_1p();
        let size_factor =
            (1.6 / (1.0 + (entry.source_len as f64 / 4096.0).sqrt())).clamp(0.5, 1.6);
        let speed_factor =
            (1.6 / (1.0 + (entry.exec_us.max(1) as f64 / 50_000.0).sqrt())).clamp(0.5, 1.6);
        let favored_factor = if self.is_favored(entry.id) { 2.0 } else { 1.0 };
        let finding_factor = 1.0 + 0.25 * f64::from(entry.findings_produced.min(4));
        let decay = 1.0 / (1.0 + f64::from(entry.fuzz_count)).powf(FUZZ_DECAY_EXPONENT);

        let raw =
            rarity_factor * size_factor * speed_factor * favored_factor * finding_factor * decay;
        if raw.is_finite() && raw > 0.0 {
            raw
        } else {
            MIN_ENERGY as f64
        }
    }

    /// Clamps and rounds a raw floating-point energy score into `1..=32`.
    #[inline]
    fn quantize_energy(raw: f64) -> usize {
        if !raw.is_finite() {
            return MIN_ENERGY;
        }
        (raw.round() as usize).clamp(MIN_ENERGY, MAX_ENERGY)
    }

    /// Updates `favored_by_edge` and `favored_counts` when introducing `entry_id`.
    fn update_favored_for_entry(&mut self, entry_id: u64, cost: CostKey, hit_edges: &[u32]) {
        for &edge_id in hit_edges {
            if edge_id == 0 {
                continue;
            }
            match self.favored_by_edge.get(&edge_id).copied() {
                None => {
                    self.favored_by_edge.insert(edge_id, entry_id);
                    *self.favored_counts.entry(entry_id).or_insert(0) += 1;
                }
                Some(prev_id) if prev_id != entry_id => {
                    let prev_cost = self.entry_costs.get(&prev_id).copied();
                    let replaces = prev_cost.is_none_or(|pc| cost < pc);
                    if replaces {
                        self.favored_by_edge.insert(edge_id, entry_id);
                        if let Some(count) = self.favored_counts.get_mut(&prev_id) {
                            *count = count.saturating_sub(1);
                            if *count == 0 {
                                self.favored_counts.remove(&prev_id);
                            }
                        }
                        *self.favored_counts.entry(entry_id).or_insert(0) += 1;
                    }
                }
                Some(_) => {}
            }
        }
    }

    /// Evicts one seed, preferring the lowest-priority non-favored entry and falling back to the
    /// oldest over-fuzzed entry when every seed is favored.
    fn evict_one(&mut self) {
        if self.entries.is_empty() {
            return;
        }

        let non_favored_victim = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| !self.is_favored(e.id))
            .min_by(|(_, a), (_, b)| cmp_eviction_candidate(a, b))
            .map(|(idx, _)| idx);

        if let Some(idx) = non_favored_victim {
            let removed = self.entries.swap_remove(idx);
            self.entry_costs.remove(&removed.id);
            return;
        }

        if let Some((idx, _)) = self
            .entries
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| cmp_overfuzzed_oldest(a, b))
        {
            self.entries.swap_remove(idx);
            self.rebuild_favored_indices();
        }
    }

    /// Rebuilds `favored_by_edge`, `favored_counts`, and `entry_costs` from `self.entries`.
    fn rebuild_favored_indices(&mut self) {
        self.favored_by_edge.clear();
        self.favored_counts.clear();
        self.entry_costs.clear();

        let items: Vec<(u64, CostKey, Vec<u32>)> = self
            .entries
            .iter()
            .map(|e| {
                (
                    e.id,
                    entry_cost_key(e.source_len, e.exec_us, e.id),
                    e.hit_edges.clone(),
                )
            })
            .collect();

        for (id, cost, hit_edges) in items {
            self.entry_costs.insert(id, cost);
            self.update_favored_for_entry(id, cost, &hit_edges);
        }
    }

    /// Rebuilds all derived lookup tables (`seen_hashes`, `favored_by_edge`, `next_id`) after load.
    fn rebuild_indices(&mut self) {
        self.max_entries = self.max_entries.max(1);
        self.seen_hashes.clear();
        let mut max_id = 0u64;
        for entry in &self.entries {
            max_id = max_id.max(entry.id);
            self.seen_hashes.insert(entry.source_hash.clone());
        }
        self.next_id = self.next_id.max(max_id.saturating_add(1)).max(1);
        self.rebuild_favored_indices();
    }
}

/// Cumulative productivity statistics for a single campaign arm (generator/mutator strategy).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ArmStats {
    /// Unique strategy/arm identifier.
    pub name: String,
    /// Number of waves executed by this arm.
    pub pulls: u64,
    /// Cumulative executions performed by this arm.
    pub total_execs: u64,
    /// Cumulative new coverage edges discovered by this arm.
    pub new_edges: u64,
    /// Cumulative rare edges hit by this arm.
    pub rare_edges: u64,
    /// Cumulative compiler findings (crashes/miscompiles) produced by this arm.
    pub findings: u64,
    /// Exponential moving average of per-wave yield (`alpha = 0.35`).
    pub ema_yield: f64,
}

impl ArmStats {
    /// Computes cumulative mean yield per execution across all waves recorded for this arm.
    fn mean_yield(&self) -> f64 {
        let weighted_reward =
            self.new_edges as f64 + 0.10 * self.rare_edges as f64 + 50.0 * self.findings as f64;
        weighted_reward / (self.total_execs.max(1) as f64)
    }

    /// Computes blended exploitation score combining recent EMA yield and cumulative mean yield.
    fn exploit_score(&self) -> f64 {
        0.6 * self.ema_yield + 0.4 * self.mean_yield()
    }
}

/// Adaptive UCB1 campaign scheduler that dynamically allocates wave budgets across fuzzing arms.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CampaignPowerSchedule {
    /// Per-arm statistics indexed deterministically by arm name.
    pub arms: BTreeMap<String, ArmStats>,
    /// Total number of waves recorded across all arms.
    pub total_pulls: u64,
}

impl CampaignPowerSchedule {
    /// Records the outcome of a single campaign wave for `name`, updating cumulative totals and EMA yield.
    pub fn record_wave(
        &mut self,
        name: &str,
        execs: u64,
        new_edges: u32,
        rare_edges: u32,
        findings: u32,
    ) {
        let wave_yield = (f64::from(new_edges)
            + 0.10 * f64::from(rare_edges)
            + 50.0 * f64::from(findings))
            / (execs.max(1) as f64);

        let arm = self
            .arms
            .entry(name.to_string())
            .or_insert_with(|| ArmStats {
                name: name.to_string(),
                ..ArmStats::default()
            });

        if arm.pulls == 0 {
            arm.ema_yield = wave_yield;
        } else {
            arm.ema_yield = EMA_ALPHA * wave_yield + (1.0 - EMA_ALPHA) * arm.ema_yield;
        }

        arm.pulls = arm.pulls.saturating_add(1);
        arm.total_execs = arm.total_execs.saturating_add(execs);
        arm.new_edges = arm.new_edges.saturating_add(u64::from(new_edges));
        arm.rare_edges = arm.rare_edges.saturating_add(u64::from(rare_edges));
        arm.findings = arm.findings.saturating_add(u64::from(findings));
        self.total_pulls = self.total_pulls.saturating_add(1);
    }

    /// Computes the adaptive budget multiplier for `name`, strictly bounded to `[0.5, 2.5]`.
    ///
    /// Unexplored arms (`pulls == 0`) receive an exploration bonus multiplier of `1.25`.
    pub fn energy_multiplier(&self, name: &str) -> f64 {
        let Some(target) = self.arms.get(name) else {
            return UNEXPLORED_MULTIPLIER;
        };
        if target.pulls == 0 {
            return UNEXPLORED_MULTIPLIER;
        }

        let explored: Vec<&ArmStats> = self.arms.values().filter(|a| a.pulls > 0).collect();
        if explored.is_empty() {
            return UNEXPLORED_MULTIPLIER;
        }

        let explored_pulls_sum: u64 = explored.iter().map(|a| a.pulls).sum();
        let effective_total_pulls = self.total_pulls.max(explored_pulls_sum).max(1);
        let ln_total = (effective_total_pulls as f64 + 1.0).ln();

        let mean_exploit =
            explored.iter().map(|a| a.exploit_score()).sum::<f64>() / (explored.len() as f64);
        let exploration_scale = (0.30 * mean_exploit).max(1e-4);

        let ucb = |arm: &ArmStats| -> f64 {
            let exploration_bonus = exploration_scale * (ln_total / (arm.pulls as f64)).sqrt();
            arm.exploit_score() + exploration_bonus
        };

        let mean_ucb = explored.iter().map(|a| ucb(a)).sum::<f64>() / (explored.len() as f64);
        if mean_ucb <= 0.0 || !mean_ucb.is_finite() {
            return 1.0;
        }

        let normalized = ucb(target) / mean_ucb;
        if !normalized.is_finite() {
            return 1.0;
        }
        normalized.clamp(MIN_MULTIPLIER, MAX_MULTIPLIER)
    }

    /// Computes the integer execution budget for the next wave of `name` (always at least `1`).
    pub fn wave_budget(&self, name: &str, base_round_size: usize) -> usize {
        ((base_round_size as f64 * self.energy_multiplier(name)).round() as usize).max(1)
    }

    /// Returns a deterministic report of all registered arm statistics sorted by arm name.
    pub fn report(&self) -> Vec<ArmStats> {
        self.arms.values().cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitmap::CoverageSnapshot;
    use rand::SeedableRng;
    use tempfile::TempDir;

    #[test]
    fn corpus_queue_deduplicates_by_sha256() {
        let mut queue = CorpusQueue::new(16);
        let id1 = queue.add_seed(
            "fn main() { 1 }".to_string(),
            "gen".to_string(),
            None,
            vec![1, 2],
            500,
        );
        let id2 = queue.add_seed(
            "fn main() { 1 }".to_string(),
            "mut".to_string(),
            None,
            vec![1, 2],
            100,
        );
        let id3 = queue.add_seed(
            "fn main() { 2 }".to_string(),
            "gen".to_string(),
            None,
            vec![3],
            500,
        );

        assert_eq!(id1, Some(1));
        assert_eq!(id2, None);
        assert_eq!(id3, Some(2));
        assert_eq!(queue.len(), 2);
        assert!(!queue.is_empty());
        assert_eq!(queue.entries()[0].source_hash.len(), 64);
    }

    #[test]
    fn corpus_queue_replaces_favored_edge_with_smaller_faster_seed() {
        let mut queue = CorpusQueue::new(16);

        // Large & slow seed covers edges 10, 20.
        let slow_src = "x".repeat(200);
        let slow_id = queue
            .add_seed(slow_src, "gen".to_string(), None, vec![10, 20], 5_000)
            .expect("insert slow");
        assert!(queue.is_favored(slow_id));

        // Smaller/faster seed covers edge 10 only -> steals edge 10, slow still favored for 20.
        let fast10_id = queue
            .add_seed("a".repeat(20), "mut".to_string(), None, vec![10], 500)
            .expect("insert fast10");
        assert!(queue.is_favored(fast10_id));
        assert!(queue.is_favored(slow_id));

        // Smaller/faster seed covers edge 20 -> slow_id loses its last favored edge.
        let fast20_id = queue
            .add_seed("b".repeat(20), "mut".to_string(), None, vec![20], 500)
            .expect("insert fast20");
        assert!(queue.is_favored(fast20_id));
        assert!(!queue.is_favored(slow_id));

        // Even larger/slower seed on edge 10 does NOT displace fast10_id.
        let worse_id = queue
            .add_seed("z".repeat(500), "gen".to_string(), None, vec![10], 10_000)
            .expect("insert worse");
        assert!(!queue.is_favored(worse_id));
        assert!(queue.is_favored(fast10_id));
    }

    #[test]
    fn aflfast_energy_favors_rare_fresh_over_common_overfuzzed_and_clamps_bounds() {
        let mut global = GlobalCoverage::new();
        // Make edge 1 common (hit 100 times), edge 2..=6 rare (hit 1 time each).
        let common_snap = CoverageSnapshot::from_hit_edges(64, &[1]);
        for _ in 0..100 {
            global.observe(&common_snap);
        }
        let rare_snap = CoverageSnapshot::from_hit_edges(64, &[2, 3, 4, 5, 6]);
        let rare_delta = global.observe(&rare_snap);

        let mut queue = CorpusQueue::new(16);
        let rare_id = queue
            .add_seed(
                "fn r() {}".to_string(),
                "gen".to_string(),
                Some(&rare_delta),
                vec![2, 3, 4, 5, 6],
                500,
            )
            .expect("insert rare");
        let common_id = queue
            .add_seed(
                "fn c() {}".to_string(),
                "gen".to_string(),
                None,
                vec![1],
                500,
            )
            .expect("insert common");

        let rare_entry = queue
            .entries()
            .iter()
            .find(|e| e.id == rare_id)
            .cloned()
            .expect("rare entry");
        let mut common_entry = queue
            .entries()
            .iter()
            .find(|e| e.id == common_id)
            .cloned()
            .expect("common entry");

        let rare_energy = queue.compute_energy(&rare_entry, &global);
        let common_fresh_energy = queue.compute_energy(&common_entry, &global);
        assert!(
            rare_energy > common_fresh_energy,
            "rare ({rare_energy}) should exceed common ({common_fresh_energy})"
        );
        assert!((1..=32).contains(&rare_energy));

        // Over-fuzzed common seed cools down to minimum energy.
        common_entry.fuzz_count = 20;
        let common_stale_energy = queue.compute_energy(&common_entry, &global);
        assert_eq!(common_stale_energy, 1);
        assert!(rare_energy > common_stale_energy);

        // Fallback to entry.rarity_score when hit_edges is empty.
        let fallback_delta = CoverageDelta {
            rarity_score: 8.0,
            ..CoverageDelta::default()
        };
        let fb_id = queue
            .add_seed(
                "fn fb() {}".to_string(),
                "gen".to_string(),
                Some(&fallback_delta),
                Vec::new(),
                1_000,
            )
            .expect("insert fallback");
        let fb_entry = queue
            .entries()
            .iter()
            .find(|e| e.id == fb_id)
            .expect("fb entry");
        let fb_energy = queue.compute_energy(fb_entry, &global);
        assert!(fb_energy > 1 && fb_energy <= 32);
    }

    #[test]
    fn corpus_queue_eviction_preserves_favored_entries_and_falls_back_cleanly() {
        let mut queue = CorpusQueue::new(3);

        // Two favored seeds (unique edges 1 and 2).
        let fav1 = queue
            .add_seed("f1".to_string(), "gen".to_string(), None, vec![1], 100)
            .expect("fav1");
        let fav2 = queue
            .add_seed("f2".to_string(), "gen".to_string(), None, vec![2], 100)
            .expect("fav2");

        // Non-favored seed (slower/larger on edge 1).
        let non_fav_old = queue
            .add_seed(
                "non_fav_old_padding".to_string(),
                "gen".to_string(),
                None,
                vec![1],
                5_000,
            )
            .expect("non_fav_old");
        assert!(!queue.is_favored(non_fav_old));

        // Adding a 3rd favored seed (unique edge 3) must evict non_fav_old, keeping all favored seeds!
        let fav3 = queue
            .add_seed("f3".to_string(), "gen".to_string(), None, vec![3], 100)
            .expect("fav3");

        assert_eq!(queue.len(), 3);
        let ids: HashSet<u64> = queue.entries().iter().map(|e| e.id).collect();
        assert!(ids.contains(&fav1));
        assert!(ids.contains(&fav2));
        assert!(ids.contains(&fav3));
        assert!(!ids.contains(&non_fav_old));

        // Now all 3 retained entries are favored. Fuzz fav2 heavily, then insert fav4 (edge 4):
        // fallback eviction should drop over-fuzzed fav2.
        let mut global = GlobalCoverage::new();
        global.observe(&CoverageSnapshot::from_hit_edges(10, &[1, 2, 3, 4]));
        for entry in &mut queue.entries {
            if entry.id == fav2 {
                entry.fuzz_count = 50;
            }
        }
        let fav4 = queue
            .add_seed("f4".to_string(), "gen".to_string(), None, vec![4], 100)
            .expect("fav4");
        assert_eq!(queue.len(), 3);
        let ids_after: HashSet<u64> = queue.entries().iter().map(|e| e.id).collect();
        assert!(!ids_after.contains(&fav2));
        assert!(ids_after.contains(&fav4));
        assert!(!queue.is_favored(fav2));
    }

    #[test]
    fn corpus_queue_select_next_and_record_finding_work_deterministically() {
        let mut global = GlobalCoverage::new();
        global.observe(&CoverageSnapshot::from_hit_edges(32, &[1, 2, 3]));
        for _ in 0..40 {
            global.observe(&CoverageSnapshot::from_hit_edges(32, &[1]));
        }

        let mut queue = CorpusQueue::new(16);
        let rare_id = queue
            .add_seed("rare".to_string(), "gen".to_string(), None, vec![2, 3], 200)
            .expect("rare");
        let common_id = queue
            .add_seed("common".to_string(), "gen".to_string(), None, vec![1], 200)
            .expect("common");

        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let (picked, energy) = queue
            .select_next(&global, &mut rng)
            .expect("select_next yields entry");
        assert!((1..=32).contains(&energy));
        assert_eq!(picked.fuzz_count, 1);

        queue.record_finding_for(rare_id);
        let rare_entry = queue
            .entries()
            .iter()
            .find(|e| e.id == rare_id)
            .expect("rare exists");
        assert_eq!(rare_entry.findings_produced, 1);

        // Verify common_id still exists and empty queue returns None.
        assert!(queue.entries().iter().any(|e| e.id == common_id));
        let mut empty = CorpusQueue::new(8);
        assert!(empty.select_next(&global, &mut rng).is_none());
    }

    #[test]
    fn corpus_queue_json_roundtrip_rebuilds_seen_hashes_and_favored_edges() {
        let mut queue = CorpusQueue::new(32);
        let slow_id = queue
            .add_seed(
                "slow_seed_body_padding".to_string(),
                "gen".to_string(),
                None,
                vec![5, 6],
                4_000,
            )
            .expect("slow");
        let fast_id = queue
            .add_seed("fast".to_string(), "mut".to_string(), None, vec![5], 200)
            .expect("fast");
        queue.record_finding_for(fast_id);

        let dir = TempDir::new().expect("tempdir");
        let path = dir.path().join("corpus/queue.json");
        queue.save_json(&path).expect("save_json");

        let mut loaded = CorpusQueue::load_json(&path).expect("load_json");
        assert_eq!(loaded.len(), 2);
        assert!(loaded.is_favored(fast_id));
        assert!(loaded.is_favored(slow_id)); // still favored for edge 6

        // Dedup index must be rebuilt cleanly.
        assert_eq!(
            loaded.add_seed("fast".to_string(), "dup".to_string(), None, vec![5], 100),
            None
        );

        // Next assigned ID must not collide with loaded IDs.
        let new_id = loaded
            .add_seed("new".to_string(), "mut".to_string(), None, vec![6], 100)
            .expect("insert new");
        assert!(new_id > fast_id.max(slow_id));
        assert!(loaded.is_favored(new_id));
        assert!(!loaded.is_favored(slow_id)); // new seed beat slow_id on edge 6
    }

    #[test]
    fn campaign_power_schedule_ucb1_adapts_and_clamps_strictly() {
        let mut sched = CampaignPowerSchedule::default();

        // Unexplored arm gets 1.25x exploration boost.
        assert!((sched.energy_multiplier("fresh_arm") - 1.25).abs() < 1e-9);
        assert_eq!(sched.wave_budget("fresh_arm", 100), 125);
        assert_eq!(sched.wave_budget("fresh_arm", 0), 1); // always .max(1)

        // Record productive waves for "coverage_mutator" and stagnant waves for "random_gen".
        for _ in 0..6 {
            sched.record_wave("coverage_mutator", 100, 15, 20, 0);
            sched.record_wave("random_gen", 100, 0, 0, 0);
        }

        let productive_mult = sched.energy_multiplier("coverage_mutator");
        let stagnant_mult = sched.energy_multiplier("random_gen");
        assert!(
            productive_mult > stagnant_mult,
            "productive ({productive_mult}) must beat stagnant ({stagnant_mult})"
        );
        assert!((0.5..=2.5).contains(&productive_mult));
        assert!((0.5..=2.5).contains(&stagnant_mult));
        assert!(
            sched.wave_budget("coverage_mutator", 100) > sched.wave_budget("random_gen", 100)
        );

        // Extreme finding burst + extra stagnant arms must still clamp strictly to [0.5, 2.5].
        sched.record_wave("jackpot_arm", 10, 50, 50, 10);
        for i in 0..5 {
            sched.record_wave(&format!("stagnant_{i}"), 1_000, 0, 0, 0);
        }
        for arm in sched.report() {
            let m = sched.energy_multiplier(&arm.name);
            assert!(
                (0.5..=2.5).contains(&m),
                "multiplier {m} for {} out of [0.5, 2.5]",
                arm.name
            );
        }

        // Report is sorted deterministically by arm name.
        let names: Vec<String> = sched.report().into_iter().map(|a| a.name).collect();
        let mut sorted = names.clone();
        sorted.sort();
        assert_eq!(names, sorted);
    }

    #[test]
    fn campaign_power_schedule_ema_responds_to_regime_shift() {
        let mut sched = CampaignPowerSchedule::default();

        // Arm A starts hot, Arm B starts cold.
        for _ in 0..4 {
            sched.record_wave("arm_a", 100, 20, 10, 0);
            sched.record_wave("arm_b", 100, 1, 0, 0);
        }
        assert!(sched.energy_multiplier("arm_a") > sched.energy_multiplier("arm_b"));

        // Regime shift: Arm A dries up while Arm B surges with new edges and a finding.
        for _ in 0..6 {
            sched.record_wave("arm_a", 100, 0, 0, 0);
            sched.record_wave("arm_b", 100, 25, 20, 1);
        }
        assert!(sched.energy_multiplier("arm_b") > sched.energy_multiplier("arm_a"));
    }

    #[test]
    fn energy_rewards_favored_small_fast_and_weighted_selection_prefers_high_energy() {
        let mut global = GlobalCoverage::new();
        for _ in 0..50 {
            global.observe(&CoverageSnapshot::from_hit_edges(64, &[1]));
        }
        global.observe(&CoverageSnapshot::from_hit_edges(64, &[2, 3, 4]));

        let mut queue = CorpusQueue::new(16);
        let fast_small_id = queue
            .add_seed(
                "fn a() {}".to_string(),
                "gen".to_string(),
                None,
                vec![2, 3, 4],
                400,
            )
            .expect("fast_small");
        // Larger/slower seed hitting the exact same rare edges -> non-favored!
        let slow_large_id = queue
            .add_seed(
                "fn b() { /* ".to_string() + &"x".repeat(4_000) + " */ }",
                "gen".to_string(),
                None,
                vec![2, 3, 4],
                80_000,
            )
            .expect("slow_large");
        // Common, slow, non-favored-like seed (favored only on common edge 1).
        let common_id = queue
            .add_seed(
                "fn c() { /* ".to_string() + &"y".repeat(4_000) + " */ }",
                "gen".to_string(),
                None,
                vec![1],
                80_000,
            )
            .expect("common");

        assert!(queue.is_favored(fast_small_id));
        assert!(!queue.is_favored(slow_large_id));

        let fast_entry = queue
            .entries()
            .iter()
            .find(|e| e.id == fast_small_id)
            .expect("fast");
        let slow_entry = queue
            .entries()
            .iter()
            .find(|e| e.id == slow_large_id)
            .expect("slow");
        let common_entry = queue
            .entries()
            .iter()
            .find(|e| e.id == common_id)
            .expect("common");

        let e_fast = queue.compute_energy(fast_entry, &global);
        let e_slow = queue.compute_energy(slow_entry, &global);
        let e_common = queue.compute_energy(common_entry, &global);
        assert!(
            e_fast > e_slow && e_slow > e_common,
            "expected fast({e_fast}) > slow({e_slow}) > common({e_common})"
        );

        // Statistical check across 60 selections: fast+rare+favored seed gets picked more often
        // than slow+common seed even after decay cools it down.
        let mut rng = ChaCha8Rng::seed_from_u64(1337);
        let mut picks_fast = 0usize;
        let mut picks_common = 0usize;
        for _ in 0..60 {
            let (entry, energy) = queue.select_next(&global, &mut rng).expect("select");
            assert!((1..=32).contains(&energy));
            if entry.id == fast_small_id {
                picks_fast += 1;
            } else if entry.id == common_id {
                picks_common += 1;
            }
        }
        assert!(
            picks_fast > picks_common,
            "expected favored rare seed ({picks_fast}) picked more than slow common ({picks_common})"
        );
    }
}
