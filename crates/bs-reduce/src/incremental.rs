//! Incremental multi-step scenario reducer (`MultiFileScenario`).
//!
//! Strategy:
//! 1. Truncate the scenario to `steps[..=failing_step_idx]` and compute the target step's cold
//!    baseline outcome once.
//! 2. Fast 2-step `(prefix[i], target)` pair search from closest backwards (`i = target - 1 ..= 0`),
//!    which catches the overwhelming majority of stale-cache / partial-invalidation bugs in O(1)-O(k).
//! 3. Greedy backwards subsequence fallback when >= 3 steps are genuinely required to trigger the
//!    incremental divergence.

use anyhow::{Context, Result};
use bs_ast::{MultiFileScenario, MultiFileStep};
use bs_exec::{OracleMode, Outcome, Runner};
use std::collections::BTreeSet;
use std::fs;
use tempfile::TempDir;

/// Reduce a multi-step incremental compilation scenario down to a minimal reproducing step sequence.
pub fn reduce_inc_scenario(
    runner: &Runner,
    scenario: &MultiFileScenario,
    failing_step_idx: usize,
    mode: OracleMode,
    use_dev_run: bool,
) -> Result<MultiFileScenario> {
    if scenario.steps.is_empty() {
        return Ok(scenario.clone());
    }
    let target_idx = failing_step_idx.min(scenario.steps.len() - 1);
    if target_idx == 0 {
        return Ok(MultiFileScenario {
            seed: scenario.seed,
            summary: scenario.summary.clone(),
            steps: vec![scenario.steps[0].clone()],
        });
    }

    let target = &scenario.steps[target_idx];
    let cold_outcome = eval_cold_step(runner, target, mode, use_dev_run)?;

    let reduced_steps = reduce_inc_steps_with_oracle(&scenario.steps, target_idx, |cand_steps| {
        let warm_outcome = eval_warm_steps(runner, cand_steps, mode, use_dev_run)?;
        Ok(is_inc_repro(&cold_outcome, &warm_outcome))
    })?;

    let orig_len = target_idx + 1;
    let summary = if reduced_steps.len() < orig_len {
        format!(
            "{} (reduced {} -> {} steps)",
            scenario.summary,
            orig_len,
            reduced_steps.len()
        )
    } else {
        scenario.summary.clone()
    };

    Ok(MultiFileScenario {
        seed: scenario.seed,
        summary,
        steps: reduced_steps,
    })
}

/// Core step-sequence reduction algorithm decoupled from `Runner` for deterministic testing.
pub(crate) fn reduce_inc_steps_with_oracle<F>(
    steps: &[MultiFileStep],
    failing_step_idx: usize,
    mut reproduces: F,
) -> Result<Vec<MultiFileStep>>
where
    F: FnMut(&[MultiFileStep]) -> Result<bool>,
{
    if steps.is_empty() {
        return Ok(Vec::new());
    }
    let target_idx = failing_step_idx.min(steps.len() - 1);
    if target_idx == 0 {
        return Ok(vec![steps[0].clone()]);
    }

    let prefix = &steps[..target_idx];
    let target = &steps[target_idx];

    // Phase 1: Fast 2-step `(prefix[i], target)` pair search from closest step backwards.
    for i in (0..prefix.len()).rev() {
        let pair = vec![prefix[i].clone(), target.clone()];
        if reproduces(&pair)? {
            return Ok(pair);
        }
    }

    // Phase 2: Greedy subsequence fallback when no 2-step pair suffices (>= 3 steps required).
    // Since all 1-prefix-element pairs were already tested in Phase 1, any reproducing sequence
    // must retain at least 2 prefix steps.
    let mut kept: Vec<MultiFileStep> = prefix.to_vec();
    loop {
        let mut dropped_any = false;
        let mut idx = kept.len();
        while idx > 0 && kept.len() > 2 {
            idx -= 1;
            let mut trial = Vec::with_capacity(kept.len());
            trial.extend_from_slice(&kept[..idx]);
            trial.extend_from_slice(&kept[idx + 1..]);
            trial.push(target.clone());
            if reproduces(&trial)? {
                kept.remove(idx);
                dropped_any = true;
            }
        }
        if !dropped_any || kept.len() <= 2 {
            break;
        }
    }

    kept.push(target.clone());
    Ok(kept)
}

fn is_inc_repro(cold: &Outcome, warm: &Outcome) -> bool {
    warm != cold || warm.is_safety_violation() || matches!(warm, Outcome::Crash { .. })
}

fn eval_cold_step(
    runner: &Runner,
    step: &MultiFileStep,
    mode: OracleMode,
    use_dev_run: bool,
) -> Result<Outcome> {
    let tmp = TempDir::new().context("create cold inc temp dir")?;
    let pkg = tmp.path().join("pkg");
    let db = tmp.path().join("db");
    Runner::write_multi_file_package(&pkg, "inc_pkg", &step.files)?;

    if use_dev_run {
        let entry = detect_entry_symbol(&step.files);
        let x64 = matches!(mode, OracleMode::X64);
        runner.run_dev_binary(&pkg, &db, &entry, x64, true)
    } else {
        let run = runner.run_mode_opts(&pkg, &db, mode, 1, true, true)?;
        Ok(run.outcomes.into_iter().next().unwrap_or(Outcome::Missing))
    }
}

fn eval_warm_steps(
    runner: &Runner,
    steps: &[MultiFileStep],
    mode: OracleMode,
    use_dev_run: bool,
) -> Result<Outcome> {
    let tmp = TempDir::new().context("create warm inc temp dir")?;
    let pkg = tmp.path().join("pkg");
    let db = tmp.path().join("db");
    let mut prev_files: BTreeSet<String> = BTreeSet::new();
    let mut last_outcome = Outcome::Missing;
    let x64 = matches!(mode, OracleMode::X64);

    for step in steps {
        let cur_files: BTreeSet<String> = step.files.iter().map(|(p, _)| p.clone()).collect();
        for old in prev_files.difference(&cur_files) {
            let path = pkg.join(old);
            if path.is_file() {
                let _ = fs::remove_file(&path);
            }
        }
        Runner::write_multi_file_package(&pkg, "inc_pkg", &step.files)?;
        prev_files = cur_files;

        if use_dev_run {
            let entry = detect_entry_symbol(&step.files);
            last_outcome = runner.run_dev_binary(&pkg, &db, &entry, x64, false)?;
        } else {
            let run = runner.run_mode_opts(&pkg, &db, mode, 1, false, false)?;
            last_outcome = run.outcomes.into_iter().next().unwrap_or(Outcome::Missing);
        }
    }

    Ok(last_outcome)
}

fn detect_entry_symbol(files: &[(String, String)]) -> String {
    let main_content = files
        .iter()
        .find(|(p, _)| p == "src/main.blood")
        .or_else(|| files.iter().find(|(_, c)| c.contains("fn main(")))
        .map(|(_, c)| c.as_str())
        .unwrap_or("");
    let ns = main_content
        .lines()
        .find_map(|l| l.trim().strip_prefix("namespace "))
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .unwrap_or("bsfuzz");
    format!("{ns}.main")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_step(label: &str) -> MultiFileStep {
        MultiFileStep {
            label: label.to_string(),
            files: vec![("src/main.blood".to_string(), format!("// {label}\n"))],
        }
    }

    #[test]
    fn prefers_closest_two_step_pair_backwards() {
        let steps = vec![
            mk_step("s0"),
            mk_step("s1"),
            mk_step("s2"),
            mk_step("s3"),
            mk_step("target"),
        ];
        // Both (s1, target) and (s3, target) reproduce; search from closest backwards must find (s3, target) first!
        let mut tested: Vec<Vec<String>> = Vec::new();
        let reduced = reduce_inc_steps_with_oracle(&steps, 4, |cand| {
            let labels: Vec<String> = cand.iter().map(|s| s.label.clone()).collect();
            tested.push(labels.clone());
            Ok(labels == ["s1", "target"] || labels == ["s3", "target"])
        })
        .unwrap();

        let out_labels: Vec<&str> = reduced.iter().map(|s| s.label.as_str()).collect();
        assert_eq!(out_labels, vec!["s3", "target"]);
        assert_eq!(tested.len(), 1, "should hit on the very first closest pair");
    }

    #[test]
    fn falls_back_to_greedy_subsequence_for_three_step_bug() {
        let steps = vec![
            mk_step("s0"),
            mk_step("s1"),
            mk_step("s2"),
            mk_step("s3"),
            mk_step("s4"),
            mk_step("target"),
        ];
        // Bug genuinely requires `s1`, `s3`, and `target` in order.
        let reduced =
            reduce_inc_steps_with_oracle(&steps, 5, |cand| {
                let labels: Vec<&str> = cand.iter().map(|s| s.label.as_str()).collect();
                Ok(labels.contains(&"s1")
                    && labels.contains(&"s3")
                    && labels.last() == Some(&"target"))
            })
            .unwrap();

        let out_labels: Vec<&str> = reduced.iter().map(|s| s.label.as_str()).collect();
        assert_eq!(out_labels, vec!["s1", "s3", "target"]);
    }

    #[test]
    fn handles_single_step_and_truncates_after_failing_step() {
        let steps = vec![mk_step("s0"), mk_step("s1"), mk_step("after")];
        let out0 = reduce_inc_steps_with_oracle(&steps, 0, |_| Ok(true)).unwrap();
        assert_eq!(out0.len(), 1);
        assert_eq!(out0[0].label, "s0");

        let out1 = reduce_inc_steps_with_oracle(&steps, 1, |c| {
            Ok(c.iter().map(|s| s.label.as_str()).collect::<Vec<_>>() == ["s0", "s1"])
        })
        .unwrap();
        assert_eq!(
            out1.iter().map(|s| s.label.as_str()).collect::<Vec<_>>(),
            vec!["s0", "s1"]
        );
    }
}
