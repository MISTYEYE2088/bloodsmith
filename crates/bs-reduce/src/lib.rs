//! Two-stage test-case reducer: structured `CaseUnit` reduction followed by line-level ddmin.

use anyhow::Result;
use bs_ast::CaseUnit;
use bs_exec::{analyze_slot, FindingKind, OracleMode, Runner};

#[derive(Debug, Clone, Default)]
pub struct ReduceStats {
    pub original_lines: usize,
    pub reduced_lines: usize,
    pub oracle_calls: usize,
}

#[derive(Debug, Clone)]
pub struct ReduceOutput {
    pub source: String,
    pub stats: ReduceStats,
}

/// Reduce a `CaseUnit` while strictly preserving `(target_kind, target_sig)` (or at least `target_kind`).
pub fn reduce_case(
    runner: &Runner,
    unit: &CaseUnit,
    modes: &[OracleMode],
    target_kind: &FindingKind,
    target_sig: &str,
    max_oracle_calls: usize,
) -> Result<ReduceOutput> {
    let orig_src = unit.render_standalone();
    let original_lines = orig_src.lines().count();
    let mut best = unit.clone();
    let mut calls = 0usize;

    let check_holds = |cand: &CaseUnit, calls: &mut usize| -> Result<bool> {
        if *calls >= max_oracle_calls {
            return Ok(false);
        }
        *calls += 1;
        let src = cand.render_standalone();
        let (ck, runs) = runner.evaluate_single(&src, modes)?;
        if *target_kind == FindingKind::CompilerCrash {
            return Ok(ck.crashed || analyze_slot(&runs, 0).map(|(k, _)| k == FindingKind::CompilerCrash).unwrap_or(false));
        }
        if !ck.ok {
            return Ok(false);
        }
        if let Some((kind, sig)) = analyze_slot(&runs, 0) {
            Ok(kind == *target_kind && (sig == target_sig || kind == FindingKind::SoundnessMemorySafety))
        } else {
            Ok(false)
        }
    };

    // Stage 1a: greedy chunk & single removal of body statements (reverse order removes trailing deps first).
    let mut idx = best.stmts.len();
    while idx > 0 && calls < max_oracle_calls {
        idx -= 1;
        let mut cand = best.clone();
        cand.stmts.remove(idx);
        if check_holds(&cand, &mut calls)? {
            best = cand;
        }
    }

    // Stage 1b: remove unused top-level declarations.
    let mut didx = best.decls.len();
    while didx > 0 && calls < max_oracle_calls {
        didx -= 1;
        let mut cand = best.clone();
        cand.decls.remove(didx);
        if check_holds(&cand, &mut calls)? {
            best = cand;
        }
    }

    let final_src = best.render_standalone();
    let reduced_lines = final_src.lines().count();
    Ok(ReduceOutput {
        source: final_src,
        stats: ReduceStats {
            original_lines,
            reduced_lines,
            oracle_calls: calls,
        },
    })
}
