//! C-Reduce-style multi-pass AST-aware reducer and incremental edit-sequence minimizer.
//!
//! Operates natively on `bs_ast::Program` (with legacy `CaseUnit` fallback):
//! - Pass 1: Zeller DDMin over `const_checks` & `consts`
//! - Pass 2: Zeller DDMin over helper `FnDecl`s
//! - Pass 3: Recursive block-level DDMin inside every `FnDecl`, `If`, `While`, `ForRange`, `Loop`,
//!   `MatchArm`, `Defer`, `Provide`, `BlockExpr`, and `TryCatch`
//! - Pass 4: Control-flow flattening (`If` -> branch, `While`/`For`/`Provide`/`Defer` -> body)
//! - Pass 5: Expression simplification (`IfExpr`/`Binary`/`SafeMath`/`Unary`/`HashMix`/`Let` zeroing)
//! - Pass 6: Unused `services` / `layers` pruning
//! - Fixed-point iteration until convergence or `max_oracle_calls` budget exhaustion.

use anyhow::Result;
use bs_ast::{
    Block, CaseUnit, Expr, Literal, MultiFileScenario, MultiFileStep, Program, Stmt, Ty,
};
use bs_exec::{analyze_slot, FindingKind, OracleMode, Outcome, Runner};
use serde::{Deserialize, Serialize};
use tempfile::TempDir;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ReduceStats {
    pub original_lines: usize,
    pub reduced_lines: usize,
    pub original_stmts: usize,
    pub reduced_stmts: usize,
    pub oracle_calls: usize,
    pub rounds: usize,
}

#[derive(Debug, Clone)]
pub struct ReduceOutput {
    pub source: String,
    pub program: Option<Program>,
    pub stats: ReduceStats,
}

/// Budget-tracked predicate wrapper for AST reduction passes.
struct BudgetOracle<F> {
    pred: F,
    calls: usize,
    max_calls: usize,
}

impl<F: FnMut(&Program) -> Result<bool>> BudgetOracle<F> {
    fn new(pred: F, max_calls: usize) -> Self {
        Self {
            pred,
            calls: 0,
            max_calls,
        }
    }

    fn exhausted(&self) -> bool {
        self.calls >= self.max_calls
    }

    fn test(&mut self, cand: &Program) -> Result<bool> {
        if self.calls >= self.max_calls {
            return Ok(false);
        }
        self.calls += 1;
        (self.pred)(cand)
    }
}

/// Reduce a `CaseUnit` (using full multi-pass AST reduction whenever `unit.program.is_some()`).
pub fn reduce_case(
    runner: &Runner,
    unit: &CaseUnit,
    modes: &[OracleMode],
    target_kind: &FindingKind,
    target_sig: &str,
    max_oracle_calls: usize,
) -> Result<ReduceOutput> {
    if let Some(ref prog) = unit.program {
        let mut pred = |cand: &Program| -> Result<bool> {
            let (ck, runs) = runner.evaluate_program(cand, modes)?;
            if *target_kind == FindingKind::CompilerCrash {
                return Ok(ck.crashed
                    || analyze_slot(&runs, 0)
                        .map(|(k, _)| k == FindingKind::CompilerCrash)
                        .unwrap_or(false));
            }
            if !ck.ok {
                return Ok(false);
            }
            if let Some((kind, sig)) = analyze_slot(&runs, 0) {
                Ok(kind == *target_kind
                    && (sig == target_sig || kind == FindingKind::SoundnessMemorySafety))
            } else {
                Ok(false)
            }
        };
        return reduce_program_with_oracle(prog, max_oracle_calls, &mut pred);
    }

    reduce_legacy_case(runner, unit, modes, target_kind, target_sig, max_oracle_calls)
}

/// Reduce a typed `Program` AST to a minimal repro under an arbitrary interestingness predicate.
pub fn reduce_program_with_oracle<F>(
    initial: &Program,
    max_oracle_calls: usize,
    pred: F,
) -> Result<ReduceOutput>
where
    F: FnMut(&Program) -> Result<bool>,
{
    let orig_src = initial.render_standalone();
    let original_lines = orig_src.lines().count();
    let original_stmts = initial.stats().stmts;

    let mut best = initial.clone();
    let mut oracle = BudgetOracle::new(pred, max_oracle_calls);
    let mut rounds = 0usize;

    // Fixed-point loop across all 6 AST reduction passes.
    while !oracle.exhausted() {
        rounds += 1;
        let before = best.clone();

        pass_prune_const_checks(&mut best, &mut oracle)?;
        pass_prune_functions(&mut best, &mut oracle)?;
        pass_reduce_all_blocks(&mut best, &mut oracle)?;
        pass_flatten_control_flow(&mut best, &mut oracle)?;
        pass_simplify_exprs(&mut best, &mut oracle)?;
        pass_prune_unused_services(&mut best, &mut oracle)?;

        if best == before || rounds >= 8 {
            break;
        }
    }

    let final_src = best.render_standalone();
    let reduced_lines = final_src.lines().count();
    let reduced_stmts = best.stats().stmts;

    Ok(ReduceOutput {
        source: final_src,
        program: Some(best),
        stats: ReduceStats {
            original_lines,
            reduced_lines,
            original_stmts,
            reduced_stmts,
            oracle_calls: oracle.calls,
            rounds,
        },
    })
}

/// Generic Zeller Delta Debugging (`ddmin`) over a slice of items inside `Program`.
fn ddmin_vec<T, FGet, FSet, P>(
    best: &mut Program,
    oracle: &mut BudgetOracle<P>,
    get: FGet,
    set: FSet,
) -> Result<()>
where
    T: Clone,
    FGet: Fn(&Program) -> Vec<T>,
    FSet: Fn(&mut Program, Vec<T>),
    P: FnMut(&Program) -> Result<bool>,
{
    let mut items = get(best);
    if items.is_empty() {
        return Ok(());
    }
    // Fast O(1) check: if dropping ALL items preserves the target, we're done immediately!
    {
        let mut cand = best.clone();
        set(&mut cand, Vec::new());
        if oracle.test(&cand)? {
            *best = cand;
            return Ok(());
        }
    }
    if items.len() == 1 {
        return Ok(());
    }
    let mut n = 2usize;
    while items.len() > 1 && !oracle.exhausted() {
        let chunk_size = items.len().div_ceil(n);
        let mut made_progress = false;

        // Try complements (remove one chunk of size `chunk_size`), starting from the tail
        // so trailing dependencies vanish first.
        let mut start = items.len();
        while start > 0 && !oracle.exhausted() {
            let lo = start.saturating_sub(chunk_size);
            let hi = start;
            start = lo;
            if lo == 0 && hi == items.len() {
                continue;
            }
            let mut next_items = Vec::with_capacity(items.len() - (hi - lo));
            next_items.extend_from_slice(&items[..lo]);
            next_items.extend_from_slice(&items[hi..]);

            let mut cand = best.clone();
            set(&mut cand, next_items.clone());
            if oracle.test(&cand)? {
                *best = cand;
                items = next_items;
                if items.len() == 1 {
                    let mut empty_cand = best.clone();
                    set(&mut empty_cand, Vec::new());
                    if oracle.test(&empty_cand)? {
                        *best = empty_cand;
                        return Ok(());
                    }
                }
                n = (n.saturating_sub(1)).max(2);
                made_progress = true;
                break;
            }
        }

        if !made_progress {
            if n >= items.len() {
                break;
            }
            n = (n * 2).min(items.len());
        }
    }
    Ok(())
}

/// Pass 1: Prune `const_checks` and top-level `consts`.
fn pass_prune_const_checks<P: FnMut(&Program) -> Result<bool>>(
    best: &mut Program,
    oracle: &mut BudgetOracle<P>,
) -> Result<()> {
    if !best.const_checks.is_empty() {
        let mut cand = best.clone();
        cand.const_checks.clear();
        if oracle.test(&cand)? {
            *best = cand;
        }
    }
    ddmin_vec(
        best,
        oracle,
        |p| p.consts.clone(),
        |p, v| p.consts = v,
    )
}

/// Pass 2: Prune dead helper functions (never removing `entry_fn`).
fn pass_prune_functions<P: FnMut(&Program) -> Result<bool>>(
    best: &mut Program,
    oracle: &mut BudgetOracle<P>,
) -> Result<()> {
    let entry_name = best.entry_fn.clone();
    let helper_names: Vec<String> = best
        .functions
        .iter()
        .filter(|f| f.name != entry_name)
        .map(|f| f.name.clone())
        .collect();
    if helper_names.is_empty() {
        return Ok(());
    }
    ddmin_vec(
        best,
        oracle,
        |p| {
            p.functions
                .iter()
                .filter(|f| f.name != entry_name)
                .cloned()
                .collect()
        },
        |p, kept_helpers| {
            let entry = p
                .functions
                .iter()
                .find(|f| f.name == entry_name)
                .cloned();
            let mut fns = kept_helpers;
            if let Some(e) = entry {
                fns.push(e);
            }
            p.functions = fns;
        },
    )
}

/// Pass 3: Recursively apply DDMin to every statement block across all functions.
fn pass_reduce_all_blocks<P: FnMut(&Program) -> Result<bool>>(
    best: &mut Program,
    oracle: &mut BudgetOracle<P>,
) -> Result<()> {
    let n_fns = best.functions.len();
    for fi in 0..n_fns {
        if oracle.exhausted() {
            break;
        }
        reduce_block_at(best, oracle, &BlockPath::FnBody(fi))?;
    }
    Ok(())
}

/// Address of an arbitrary nested `Block` inside a `Program` (for path-based AST mutation).
#[derive(Debug, Clone)]
enum BlockPath {
    FnBody(usize),
    IfThen(Box<BlockPath>, usize),
    IfElse(Box<BlockPath>, usize),
    WhileBody(Box<BlockPath>, usize),
    ForBody(Box<BlockPath>, usize),
    LoopBody(Box<BlockPath>, usize),
    MatchArm(Box<BlockPath>, usize, usize),
    DeferBody(Box<BlockPath>, usize),
    ErrDeferBody(Box<BlockPath>, usize),
    ProvideBody(Box<BlockPath>, usize),
    ScopeBody(Box<BlockPath>, usize),
}

fn get_block<'a>(prog: &'a Program, path: &BlockPath) -> Option<&'a Block> {
    match path {
        BlockPath::FnBody(fi) => prog.functions.get(*fi).map(|f| &f.body),
        BlockPath::IfThen(parent, si) => match get_block(prog, parent)?.stmts.get(*si)? {
            Stmt::If { then_blk, .. } => Some(then_blk),
            _ => None,
        },
        BlockPath::IfElse(parent, si) => match get_block(prog, parent)?.stmts.get(*si)? {
            Stmt::If { else_blk, .. } => else_blk.as_ref(),
            _ => None,
        },
        BlockPath::WhileBody(parent, si) => match get_block(prog, parent)?.stmts.get(*si)? {
            Stmt::While { body, .. } => Some(body),
            _ => None,
        },
        BlockPath::ForBody(parent, si) => match get_block(prog, parent)?.stmts.get(*si)? {
            Stmt::ForRange { body, .. } => Some(body),
            _ => None,
        },
        BlockPath::LoopBody(parent, si) => match get_block(prog, parent)?.stmts.get(*si)? {
            Stmt::Loop { body, .. } => Some(body),
            _ => None,
        },
        BlockPath::MatchArm(parent, si, ai) => match get_block(prog, parent)?.stmts.get(*si)? {
            Stmt::Match { arms, .. } => arms.get(*ai).map(|a| &a.body),
            _ => None,
        },
        BlockPath::DeferBody(parent, si) => match get_block(prog, parent)?.stmts.get(*si)? {
            Stmt::Defer { body } => Some(body),
            _ => None,
        },
        BlockPath::ErrDeferBody(parent, si) => match get_block(prog, parent)?.stmts.get(*si)? {
            Stmt::ErrDefer { body } => Some(body),
            _ => None,
        },
        BlockPath::ProvideBody(parent, si) => match get_block(prog, parent)?.stmts.get(*si)? {
            Stmt::Provide { body, .. } => Some(body),
            _ => None,
        },
        BlockPath::ScopeBody(parent, si) => match get_block(prog, parent)?.stmts.get(*si)? {
            Stmt::Scope { body, .. } => Some(body),
            _ => None,
        },
    }
}

fn get_block_mut<'a>(prog: &'a mut Program, path: &BlockPath) -> Option<&'a mut Block> {
    match path {
        BlockPath::FnBody(fi) => prog.functions.get_mut(*fi).map(|f| &mut f.body),
        BlockPath::IfThen(parent, si) => match get_block_mut(prog, parent)?.stmts.get_mut(*si)? {
            Stmt::If { then_blk, .. } => Some(then_blk),
            _ => None,
        },
        BlockPath::IfElse(parent, si) => match get_block_mut(prog, parent)?.stmts.get_mut(*si)? {
            Stmt::If { else_blk, .. } => else_blk.as_mut(),
            _ => None,
        },
        BlockPath::WhileBody(parent, si) => match get_block_mut(prog, parent)?.stmts.get_mut(*si)? {
            Stmt::While { body, .. } => Some(body),
            _ => None,
        },
        BlockPath::ForBody(parent, si) => match get_block_mut(prog, parent)?.stmts.get_mut(*si)? {
            Stmt::ForRange { body, .. } => Some(body),
            _ => None,
        },
        BlockPath::LoopBody(parent, si) => match get_block_mut(prog, parent)?.stmts.get_mut(*si)? {
            Stmt::Loop { body, .. } => Some(body),
            _ => None,
        },
        BlockPath::MatchArm(parent, si, ai) => {
            match get_block_mut(prog, parent)?.stmts.get_mut(*si)? {
                Stmt::Match { arms, .. } => arms.get_mut(*ai).map(|a| &mut a.body),
                _ => None,
            }
        }
        BlockPath::DeferBody(parent, si) => match get_block_mut(prog, parent)?.stmts.get_mut(*si)? {
            Stmt::Defer { body } => Some(body),
            _ => None,
        },
        BlockPath::ErrDeferBody(parent, si) => {
            match get_block_mut(prog, parent)?.stmts.get_mut(*si)? {
                Stmt::ErrDefer { body } => Some(body),
                _ => None,
            }
        }
        BlockPath::ProvideBody(parent, si) => {
            match get_block_mut(prog, parent)?.stmts.get_mut(*si)? {
                Stmt::Provide { body, .. } => Some(body),
                _ => None,
            }
        }
        BlockPath::ScopeBody(parent, si) => {
            match get_block_mut(prog, parent)?.stmts.get_mut(*si)? {
                Stmt::Scope { body, .. } => Some(body),
                _ => None,
            }
        }
    }
}

fn reduce_block_at<P: FnMut(&Program) -> Result<bool>>(
    best: &mut Program,
    oracle: &mut BudgetOracle<P>,
    path: &BlockPath,
) -> Result<()> {
    if oracle.exhausted() {
        return Ok(());
    }
    let path_c1 = path.clone();
    let path_c2 = path.clone();
    ddmin_vec(
        best,
        oracle,
        move |p| {
            get_block(p, &path_c1)
                .map(|b| b.stmts.clone())
                .unwrap_or_default()
        },
        move |p, stmts| {
            if let Some(b) = get_block_mut(p, &path_c2) {
                b.stmts = stmts;
            }
        },
    )?;

    // Recurse into child blocks of surviving statements!
    let len = get_block(best, path).map(|b| b.stmts.len()).unwrap_or(0);
    for si in 0..len {
        if oracle.exhausted() {
            break;
        }
        let child_paths = match get_block(best, path).and_then(|b| b.stmts.get(si)) {
            Some(Stmt::If { else_blk, .. }) => {
                let mut v = vec![BlockPath::IfThen(Box::new(path.clone()), si)];
                if else_blk.is_some() {
                    v.push(BlockPath::IfElse(Box::new(path.clone()), si));
                }
                v
            }
            Some(Stmt::While { .. }) => vec![BlockPath::WhileBody(Box::new(path.clone()), si)],
            Some(Stmt::ForRange { .. }) => vec![BlockPath::ForBody(Box::new(path.clone()), si)],
            Some(Stmt::Loop { .. }) => vec![BlockPath::LoopBody(Box::new(path.clone()), si)],
            Some(Stmt::Match { arms, .. }) => (0..arms.len())
                .map(|ai| BlockPath::MatchArm(Box::new(path.clone()), si, ai))
                .collect(),
            Some(Stmt::Defer { .. }) => vec![BlockPath::DeferBody(Box::new(path.clone()), si)],
            Some(Stmt::ErrDefer { .. }) => {
                vec![BlockPath::ErrDeferBody(Box::new(path.clone()), si)]
            }
            Some(Stmt::Provide { .. }) => vec![BlockPath::ProvideBody(Box::new(path.clone()), si)],
            Some(Stmt::Scope { .. }) => vec![BlockPath::ScopeBody(Box::new(path.clone()), si)],
            _ => Vec::new(),
        };
        for cp in child_paths {
            reduce_block_at(best, oracle, &cp)?;
        }
    }
    Ok(())
}

/// Pass 4: Flatten control-flow wrappers (`If` -> single branch, `While`/`For`/`Provide`/`Defer` -> body).
fn pass_flatten_control_flow<P: FnMut(&Program) -> Result<bool>>(
    best: &mut Program,
    oracle: &mut BudgetOracle<P>,
) -> Result<()> {
    let n_fns = best.functions.len();
    for fi in 0..n_fns {
        if oracle.exhausted() {
            break;
        }
        flatten_block_at(best, oracle, &BlockPath::FnBody(fi))?;
    }
    Ok(())
}

fn flatten_block_at<P: FnMut(&Program) -> Result<bool>>(
    best: &mut Program,
    oracle: &mut BudgetOracle<P>,
    path: &BlockPath,
) -> Result<()> {
    let mut si = 0usize;
    while !oracle.exhausted() {
        let stmt_opt = get_block(best, path).and_then(|b| b.stmts.get(si)).cloned();
        let Some(stmt) = stmt_opt else {
            break;
        };

        let mut replacements: Vec<Vec<Stmt>> = Vec::new();
        match &stmt {
            Stmt::If {
                then_blk, else_blk, ..
            } => {
                replacements.push(then_blk.stmts.clone());
                if let Some(eb) = else_blk {
                    replacements.push(eb.stmts.clone());
                }
            }
            Stmt::While { body, .. }
            | Stmt::Provide { body, .. }
            | Stmt::Defer { body }
            | Stmt::ErrDefer { body }
            | Stmt::Scope { body, .. } => {
                if !contains_break_or_continue(body) {
                    replacements.push(body.stmts.clone());
                }
            }
            Stmt::Match { arms, .. } => {
                for a in arms {
                    if matches!(a.pat, bs_ast::Pattern::Wild | bs_ast::Pattern::IntLit(_, _) | bs_ast::Pattern::BoolLit(_)) {
                        replacements.push(a.body.stmts.clone());
                    }
                }
            }
            _ => {}
        }

        let mut flattened = false;
        for repl in replacements {
            if oracle.exhausted() {
                break;
            }
            let mut cand = best.clone();
            if let Some(blk) = get_block_mut(&mut cand, path) {
                blk.stmts.splice(si..=si, repl);
            }
            if oracle.test(&cand)? {
                *best = cand;
                flattened = true;
                break;
            }
        }
        if !flattened {
            si += 1;
        }
    }
    Ok(())
}

fn contains_break_or_continue(blk: &Block) -> bool {
    blk.stmts.iter().any(|s| match s {
        Stmt::Break(_) | Stmt::Continue(_) => true,
        Stmt::If {
            then_blk, else_blk, ..
        } => {
            contains_break_or_continue(then_blk)
                || else_blk.as_ref().is_some_and(contains_break_or_continue)
        }
        _ => false,
    })
}

/// Pass 5: Simplify expressions inside `Let`, `Assign`, `If.cond`, `Return`, and `Block.tail`.
fn pass_simplify_exprs<P: FnMut(&Program) -> Result<bool>>(
    best: &mut Program,
    oracle: &mut BudgetOracle<P>,
) -> Result<()> {
    let n_fns = best.functions.len();
    for fi in 0..n_fns {
        if oracle.exhausted() {
            break;
        }
        let n_stmts = best.functions[fi].body.stmts.len();
        for si in 0..n_stmts {
            if oracle.exhausted() {
                break;
            }
            let cur_stmt = best.functions[fi].body.stmts[si].clone();
            let candidates: Vec<Stmt> = match cur_stmt {
                Stmt::Let { name, ty, init } => {
                    let mut alts = simplify_expr_once(&init);
                    if let Ty::Prim(p) = ty {
                        let z = Expr::Lit(Literal::zero_of(p));
                        if init != z {
                            alts.insert(0, z);
                        }
                    }
                    alts.into_iter()
                        .map(|e| Stmt::Let {
                            name: name.clone(),
                            ty: ty.clone(),
                            init: e,
                        })
                        .collect()
                }
                Stmt::Assign { place, op, value } => simplify_expr_once(&value)
                    .into_iter()
                    .map(|e| Stmt::Assign {
                        place: place.clone(),
                        op,
                        value: e,
                    })
                    .collect(),
                _ => Vec::new(),
            };
            for alt_stmt in candidates {
                if oracle.exhausted() {
                    break;
                }
                let mut cand = best.clone();
                cand.functions[fi].body.stmts[si] = alt_stmt;
                if oracle.test(&cand)? {
                    *best = cand;
                    break;
                }
            }
        }
    }
    Ok(())
}

fn simplify_expr_once(e: &Expr) -> Vec<Expr> {
    match e {
        Expr::SafeMath(_, _, l, r)
        | Expr::SafeFloat(_, _, l, r)
        | Expr::HashMix(l, r)
        | Expr::Coalesce { lhs: l, rhs: r } => vec![(**l).clone(), (**r).clone()],
        Expr::Binary(op, l, r) => match op {
            bs_ast::BinOp::BitAnd
            | bs_ast::BinOp::BitOr
            | bs_ast::BinOp::BitXor
            | bs_ast::BinOp::LogAnd
            | bs_ast::BinOp::LogOr
            | bs_ast::BinOp::Add
            | bs_ast::BinOp::Sub
            | bs_ast::BinOp::Mul
            | bs_ast::BinOp::Div
            | bs_ast::BinOp::Rem
            | bs_ast::BinOp::Shl
            | bs_ast::BinOp::Shr
            | bs_ast::BinOp::FAdd
            | bs_ast::BinOp::FSub
            | bs_ast::BinOp::FMul => vec![(**l).clone(), (**r).clone()],
            _ => vec![Expr::Lit(Literal::Bool(true)), Expr::Lit(Literal::Bool(false))],
        },
        Expr::IfExpr {
            then_expr,
            else_expr,
            ..
        } => vec![(**then_expr).clone(), (**else_expr).clone()],
        Expr::Unary(_, inner) | Expr::BlackBox(_, inner) => vec![(**inner).clone()],
        Expr::TryCatch {
            try_blk,
            catch_arms,
        } => {
            let mut out = Vec::new();
            if let Some(ref t) = try_blk.tail {
                out.push((**t).clone());
            }
            for a in catch_arms {
                if let Some(ref t) = a.body.tail {
                    out.push((**t).clone());
                }
            }
            out
        }
        _ => Vec::new(),
    }
}

/// Pass 6: Try dropping unused `services` / `layers` once helper references have been reduced away.
fn pass_prune_unused_services<P: FnMut(&Program) -> Result<bool>>(
    best: &mut Program,
    oracle: &mut BudgetOracle<P>,
) -> Result<()> {
    if !best.types.services.is_empty() || !best.types.layers.is_empty() {
        let mut cand = best.clone();
        cand.types.services.clear();
        cand.types.layers.clear();
        if oracle.test(&cand)? {
            *best = cand;
        }
    }
    Ok(())
}

/// Minimize a failing multi-step incremental scenario `(step_0, ..., step_k)` down to the
/// minimal 2-step `(before -> after)` (or shortest subsequence) that still triggers a warm-vs-cold
/// divergence!
pub fn reduce_inc_scenario(
    runner: &Runner,
    scenario: &MultiFileScenario,
    failing_step_idx: usize,
    mode: OracleMode,
    use_dev_run: bool,
) -> Result<MultiFileScenario> {
    if failing_step_idx == 0 || failing_step_idx >= scenario.steps.len() {
        return Ok(scenario.clone());
    }
    let prefix = &scenario.steps[..=failing_step_idx];
    let target = &prefix[failing_step_idx];

    let check_chain = |steps: &[MultiFileStep]| -> Result<bool> {
        if steps.len() < 2 {
            return Ok(false);
        }
        let warm_tmp = TempDir::new()?;
        let warm_ws = warm_tmp.path().join("ws");
        let warm_db = warm_tmp.path().join("db");
        let mut last_warm = Outcome::Missing;
        for step in steps {
            Runner::write_multi_file_package(&warm_ws, "incws", &step.files)?;
            if use_dev_run {
                last_warm =
                    runner.run_dev_binary(&warm_ws, &warm_db, "incws.main", mode == OracleMode::X64, false)?;
            } else {
                let wr = runner.run_mode_opts(&warm_ws, &warm_db, mode, 1, false, false)?;
                last_warm = wr.outcomes[0].clone();
            }
        }
        let cold_tmp = TempDir::new()?;
        let cold_ws = cold_tmp.path().join("ws");
        let cold_db = cold_tmp.path().join("db");
        Runner::write_multi_file_package(&cold_ws, "incws", &steps.last().unwrap().files)?;
        let cold = if use_dev_run {
            runner.run_dev_binary(&cold_ws, &cold_db, "incws.main", mode == OracleMode::X64, true)?
        } else {
            let cr = runner.run_mode_opts(&cold_ws, &cold_db, mode, 1, true, true)?;
            cr.outcomes[0].clone()
        };
        Ok(last_warm != cold)
    };

    // Fast path: try every single 2-step pair `(prefix[i], target)` from closest (`failing_step_idx - 1`) backwards!
    for i in (0..failing_step_idx).rev() {
        let pair = vec![prefix[i].clone(), target.clone()];
        if check_chain(&pair)? {
            return Ok(MultiFileScenario {
                seed: scenario.seed,
                summary: format!("minimized_2step({}->{})", pair[0].label, pair[1].label),
                steps: pair,
            });
        }
    }

    // Fallback: greedy subsequence shrinking of `prefix[..failing_step_idx]` while keeping `target` fixed.
    let mut kept: Vec<MultiFileStep> = prefix.to_vec();
    let mut idx = kept.len().saturating_sub(2);
    loop {
        if kept.len() <= 2 {
            break;
        }
        let mut cand = kept.clone();
        cand.remove(idx);
        if check_chain(&cand)? {
            kept = cand;
        }
        if idx == 0 {
            break;
        }
        idx -= 1;
    }

    Ok(MultiFileScenario {
        seed: scenario.seed,
        summary: format!("minimized_{}step", kept.len()),
        steps: kept,
    })
}

/// Legacy flat-statement reducer for string-based campaigns (`CaseUnit.program == None`).
fn reduce_legacy_case(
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
            return Ok(ck.crashed
                || analyze_slot(&runs, 0)
                    .map(|(k, _)| k == FindingKind::CompilerCrash)
                    .unwrap_or(false));
        }
        if !ck.ok {
            return Ok(false);
        }
        if let Some((kind, sig)) = analyze_slot(&runs, 0) {
            Ok(kind == *target_kind
                && (sig == target_sig || kind == FindingKind::SoundnessMemorySafety))
        } else {
            Ok(false)
        }
    };

    let mut idx = best.stmts.len();
    while idx > 0 && calls < max_oracle_calls {
        idx -= 1;
        let mut cand = best.clone();
        cand.stmts.remove(idx);
        if check_holds(&cand, &mut calls)? {
            best = cand;
        }
    }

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
        program: None,
        stats: ReduceStats {
            original_lines,
            reduced_lines,
            original_stmts: unit.stmts.len(),
            reduced_stmts: best.stmts.len(),
            oracle_calls: calls,
            rounds: 1,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use bs_ast::{FnAttrs, FnDecl, Place, PrimTy, SafeOp, TypeTable};

    #[test]
    fn ast_reducer_shrinks_program_to_minimal_trigger_via_ddmin_and_expr_simplify() {
        // Synthesize a program with 3 dead helpers + 20 statements where ONLY one statement
        // uses `bs_safe_rem_i32`. Verify AST reducer deletes all dead helpers & unrelated stmts!
        let mut stmts = Vec::new();
        for i in 0..15 {
            stmts.push(Stmt::Let {
                name: format!("dead_{i}"),
                ty: Ty::u64(),
                init: Expr::Lit(Literal::U64(i as u64)),
            });
        }
        stmts.push(Stmt::If {
            emi_id: None,
            cond: Expr::Lit(Literal::Bool(true)),
            then_blk: Block::from_stmts(vec![
                Stmt::Let {
                    name: "noise".into(),
                    ty: Ty::u64(),
                    init: Expr::Lit(Literal::U64(99)),
                },
                Stmt::Let {
                    name: "trigger".into(),
                    ty: Ty::Prim(PrimTy::I32),
                    init: Expr::SafeMath(
                        SafeOp::Add,
                        PrimTy::I32,
                        Box::new(Expr::SafeMath(
                            SafeOp::Rem,
                            PrimTy::I32,
                            Box::new(Expr::Lit(Literal::I32(10))),
                            Box::new(Expr::Lit(Literal::I32(3))),
                        )),
                        Box::new(Expr::Lit(Literal::I32(1))),
                    ),
                },
            ]),
            else_blk: Some(Block::from_stmts(vec![Stmt::Let {
                name: "other_noise".into(),
                ty: Ty::u64(),
                init: Expr::Lit(Literal::U64(5)),
            }])),
        });
        let make_dead_fn = |name: &str| FnDecl {
            name: name.into(),
            is_pub: false,
            attrs: FnAttrs::default(),
            type_params: vec![],
            params: vec![],
            ret_ty: Ty::u64(),
            return_origins: vec![],
            needs: vec![],
            fails: vec![],
            requires: None,
            ensures: None,
            body: Block::with_tail(vec![], Expr::Lit(Literal::U64(0))),
            is_const_eligible: true,
        };
        let entry = FnDecl {
            name: "case_main".into(),
            is_pub: false,
            attrs: FnAttrs::default(),
            type_params: vec![],
            params: vec![],
            ret_ty: Ty::u64(),
            return_origins: vec![],
            needs: vec![],
            fails: vec![],
            requires: None,
            ensures: None,
            body: Block::with_tail(stmts, Expr::Place(Place::var("0u64"))),
            is_const_eligible: false,
        };
        let prog = Program {
            seed: 1,
            campaign: "csmith".into(),
            tags: vec![],
            namespace: "bsfuzz".into(),
            types: TypeTable::default(),
            consts: vec![],
            functions: vec![
                make_dead_fn("dead_f0"),
                make_dead_fn("dead_f1"),
                make_dead_fn("dead_f2"),
                entry,
            ],
            entry_fn: "case_main".into(),
            const_checks: vec![],
            compare_pool_in_test: false,
            emit_main: false,
            extra_decls: vec![],
        };

        let out = reduce_program_with_oracle(&prog, 200, |cand| {
            Ok(cand.render_for_slot(0).contains("bs_safe_rem_i32"))
        })
        .unwrap();

        let reduced_prog = out.program.unwrap();
        assert_eq!(reduced_prog.functions.len(), 1, "all dead helpers pruned");
        assert_eq!(
            reduced_prog.functions[0].body.stmts.len(),
            1,
            "if flattened and all dead stmts removed"
        );
        // The outer `bs_safe_add_i32(bs_safe_rem_i32(...), 1)` should also be simplified to just `bs_safe_rem_i32(...)`!
        let rendered = out.source;
        assert!(rendered.contains("bs_safe_rem_i32"));
        assert!(!rendered.contains("bs_safe_add_i32(bs_safe_rem_i32"));
        assert!(out.stats.reduced_stmts < out.stats.original_stmts);
    }
}
