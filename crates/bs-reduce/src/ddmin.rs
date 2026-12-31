//! Generic budget-tracked Zeller Delta Debugging (`ddmin`).
//!
//! Features:
//! - Hard call-budget enforcement via [`BudgetOracle`].
//! - O(1) empty-set fast path before chunk partitioning.
//! - Single-element fast exit when `items.len() == 1`.
//! - Tail-first complement search (preserving earlier declarations/bindings in imperative code).
//! - Subset / single-element fallback search for non-monotone predicates.

use anyhow::Result;

/// Wraps an interestingness predicate with a hard upper bound on oracle evaluations.
pub struct BudgetOracle<P> {
    pred: P,
    budget: usize,
    calls: usize,
}

impl<P> BudgetOracle<P> {
    /// Construct a new budget-tracked oracle allowing at most `budget` evaluations of `pred`.
    pub fn new(pred: P, budget: usize) -> Self {
        Self {
            pred,
            budget,
            calls: 0,
        }
    }

    /// Number of oracle calls performed so far.
    pub fn calls(&self) -> usize {
        self.calls
    }

    /// Configured maximum number of oracle calls.
    pub fn budget(&self) -> usize {
        self.budget
    }

    /// Remaining oracle calls before exhaustion.
    pub fn remaining(&self) -> usize {
        self.budget.saturating_sub(self.calls)
    }

    /// True once the call budget has been completely consumed.
    pub fn exhausted(&self) -> bool {
        self.calls >= self.budget
    }

    /// Evaluate `pred(candidate)` if budget remains; otherwise return `Ok(false)` without calling `pred`.
    pub fn test<T>(&mut self, candidate: &T) -> Result<bool>
    where
        P: FnMut(&T) -> Result<bool>,
    {
        if self.exhausted() {
            return Ok(false);
        }
        self.calls += 1;
        (self.pred)(candidate)
    }
}

/// Compute `n` balanced non-empty contiguous `[start, end)` chunk ranges covering `0..len`.
fn partition_ranges(len: usize, n: usize) -> Vec<(usize, usize)> {
    let k = n.clamp(1, len);
    (0..k)
        .map(|i| (i * len / k, (i + 1) * len / k))
        .filter(|(s, e)| s < e)
        .collect()
}

/// Delta-debug `items` into a 1-minimal subsequence while skipping subsets for which `build`
/// returns `None` (without spending oracle budget on statically invalid subsets).
pub fn ddmin_vec_try<T, C, P, B>(
    items: &[T],
    oracle: &mut BudgetOracle<P>,
    mut build: B,
) -> Result<Vec<T>>
where
    T: Clone,
    P: FnMut(&C) -> Result<bool>,
    B: FnMut(&[T]) -> Option<C>,
{
    if items.is_empty() || oracle.exhausted() {
        return Ok(items.to_vec());
    }

    // O(1) empty-set fast path (also resolves single-element inputs in 1 oracle call).
    if let Some(empty_cand) = build(&[]) {
        if oracle.test(&empty_cand)? {
            return Ok(Vec::new());
        }
    }

    // Single-element check: `[]` is the only strict subset of a 1-element slice and it failed
    // (or was disallowed), so `[items[0]]` is already 1-minimal.
    if items.len() == 1 {
        return Ok(items.to_vec());
    }

    let mut cur = items.to_vec();
    let mut n = 2usize;

    while cur.len() >= 2 && !oracle.exhausted() {
        let len = cur.len();
        let n_clamped = n.min(len);
        let ranges = partition_ranges(len, n_clamped);
        let k = ranges.len();
        let mut reduced = false;

        // Phase 1: Tail-first complement search (removes later chunks first so earlier bindings
        // remain in scope, maximizing hit rate on imperative/typed ASTs).
        for &(start, end) in ranges.iter().rev() {
            if oracle.exhausted() {
                break;
            }
            let mut complement = Vec::with_capacity(len - (end - start));
            complement.extend_from_slice(&cur[..start]);
            complement.extend_from_slice(&cur[end..]);
            if let Some(cand) = build(&complement) {
                if oracle.test(&cand)? {
                    cur = complement;
                    n = (k - 1).max(2);
                    reduced = true;
                    break;
                }
            }
        }

        // Phase 2: Subset search (only when k > 2, since for k == 2 subsets and complements
        // are identical sets). At k == cur.len(), this performs single-element checks.
        if !reduced && k > 2 && !oracle.exhausted() {
            for &(start, end) in &ranges {
                if oracle.exhausted() {
                    break;
                }
                let subset = &cur[start..end];
                if let Some(cand) = build(subset) {
                    if oracle.test(&cand)? {
                        cur = subset.to_vec();
                        n = 2;
                        reduced = true;
                        break;
                    }
                }
            }
        }

        if !reduced {
            if n_clamped >= cur.len() {
                break;
            }
            n = (n_clamped.saturating_mul(2)).min(cur.len());
        }
    }

    Ok(cur)
}

/// Standard Zeller Delta Debugging over a slice `items`, building a candidate `C` for every subset.
pub fn ddmin_vec<T, C, P, B>(
    items: &[T],
    oracle: &mut BudgetOracle<P>,
    mut build: B,
) -> Result<Vec<T>>
where
    T: Clone,
    P: FnMut(&C) -> Result<bool>,
    B: FnMut(&[T]) -> C,
{
    ddmin_vec_try(items, oracle, |slice| Some(build(slice)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ddmin_empty_input_makes_zero_calls() {
        let mut oracle = BudgetOracle::new(|_: &Vec<i32>| Ok(true), 10);
        let out = ddmin_vec(&[] as &[i32], &mut oracle, |s| s.to_vec()).unwrap();
        assert!(out.is_empty());
        assert_eq!(oracle.calls(), 0);
    }

    #[test]
    fn ddmin_all_empty_fast_path_is_o1() {
        let items: Vec<usize> = (0..64).collect();
        let mut oracle = BudgetOracle::new(|_: &Vec<usize>| Ok(true), 100);
        let out = ddmin_vec(&items, &mut oracle, |s| s.to_vec()).unwrap();
        assert!(out.is_empty());
        assert_eq!(oracle.calls(), 1);
    }

    #[test]
    fn ddmin_single_element_needed_and_unneeded() {
        let mut oracle_need = BudgetOracle::new(|xs: &Vec<i32>| Ok(xs.contains(&7)), 10);
        let out = ddmin_vec(&[7], &mut oracle_need, |s| s.to_vec()).unwrap();
        assert_eq!(out, vec![7]);
        assert_eq!(oracle_need.calls(), 1);

        let mut oracle_drop = BudgetOracle::new(|_: &Vec<i32>| Ok(true), 10);
        let out2 = ddmin_vec(&[7], &mut oracle_drop, |s| s.to_vec()).unwrap();
        assert!(out2.is_empty());
        assert_eq!(oracle_drop.calls(), 1);
    }

    #[test]
    fn ddmin_finds_minimal_subset_and_prefers_tail_removal() {
        let items: Vec<usize> = (0..16).collect();
        let mut oracle = BudgetOracle::new(
            |xs: &Vec<usize>| Ok(xs.contains(&1) && xs.contains(&5)),
            200,
        );
        let out = ddmin_vec(&items, &mut oracle, |s| s.to_vec()).unwrap();
        assert_eq!(out, vec![1, 5]);
        assert!(
            oracle.calls() < 30,
            "expected fast reduction, got {} calls",
            oracle.calls()
        );
    }

    #[test]
    fn ddmin_handles_non_monotone_single_element_predicate() {
        // Only the exact singleton `[3]` satisfies the predicate (complements all fail).
        let items = vec![0, 1, 2, 3, 4];
        let mut oracle = BudgetOracle::new(|xs: &Vec<i32>| Ok(xs.as_slice() == [3]), 100);
        let out = ddmin_vec(&items, &mut oracle, |s| s.to_vec()).unwrap();
        assert_eq!(out, vec![3]);
    }

    #[test]
    fn ddmin_respects_hard_budget() {
        let items: Vec<usize> = (0..32).collect();
        let mut oracle =
            BudgetOracle::new(|xs: &Vec<usize>| Ok(xs.contains(&0) && xs.contains(&31)), 5);
        let _ = ddmin_vec(&items, &mut oracle, |s| s.to_vec()).unwrap();
        assert_eq!(oracle.calls(), 5);
        assert!(oracle.exhausted());
        assert_eq!(oracle.remaining(), 0);
    }
}
