//! Nine fixed-point AST reduction passes over [`bs_ast::Program`].
//!
//! Pass pipeline order per fixed-point round:
//! 1. [`pass_prune_const_checks_and_consts`]
//! 2. [`pass_prune_functions`]
//! 3. [`pass_prune_impls_and_traits`]
//! 4. [`pass_prune_dead_types`]
//! 5. [`pass_reduce_all_blocks`]
//! 6. [`pass_flatten_control_flow`]
//! 7. [`pass_simplify_exprs`]
//! 8. [`pass_simplify_attrs_and_contracts`]
//! 9. [`pass_prune_services_and_extras`]

use crate::ddmin::{ddmin_vec, ddmin_vec_try, BudgetOracle};
use crate::type_remap::{collect_used_type_ids, prune_and_remap_types, prune_unused_types};
use anyhow::Result;
use bs_ast::{
    BinOp, Block, CallArg, Expr, Literal, MatchArm, Pattern, Place, Program, Stmt, Ty, UnOp,
};
use std::collections::BTreeSet;

/// Execute one complete round of all 9 reduction passes on `prog`.
/// Returns `Ok(true)` if any pass simplified `prog`.
pub fn run_all_passes<P>(prog: &mut Program, oracle: &mut BudgetOracle<P>) -> Result<bool>
where
    P: FnMut(&Program) -> Result<bool>,
{
    let mut changed = false;
    if !oracle.exhausted() && pass_prune_const_checks_and_consts(prog, oracle)? {
        changed = true;
    }
    if !oracle.exhausted() && pass_prune_functions(prog, oracle)? {
        changed = true;
    }
    if !oracle.exhausted() && pass_prune_impls_and_traits(prog, oracle)? {
        changed = true;
    }
    if !oracle.exhausted() && pass_prune_dead_types(prog, oracle)? {
        changed = true;
    }
    if !oracle.exhausted() && pass_reduce_all_blocks(prog, oracle)? {
        changed = true;
    }
    if !oracle.exhausted() && pass_flatten_control_flow(prog, oracle)? {
        changed = true;
    }
    if !oracle.exhausted() && pass_simplify_exprs(prog, oracle)? {
        changed = true;
    }
    if !oracle.exhausted() && pass_simplify_attrs_and_contracts(prog, oracle)? {
        changed = true;
    }
    if !oracle.exhausted() && pass_prune_services_and_extras(prog, oracle)? {
        changed = true;
    }
    Ok(changed)
}

// ============================================================================
// Pass 1: Prune `const_checks` and top-level `consts`
// ============================================================================

pub fn pass_prune_const_checks_and_consts<P>(
    prog: &mut Program,
    oracle: &mut BudgetOracle<P>,
) -> Result<bool>
where
    P: FnMut(&Program) -> Result<bool>,
{
    let mut changed = false;

    if !prog.const_checks.is_empty() && !oracle.exhausted() {
        let orig = prog.const_checks.clone();
        let snap = prog.clone();
        let reduced = ddmin_vec(&orig, oracle, |sub| {
            let mut cand = snap.clone();
            cand.const_checks = sub.to_vec();
            cand
        })?;
        if reduced.len() < prog.const_checks.len() {
            prog.const_checks = reduced;
            changed = true;
        }
    }

    if !prog.consts.is_empty() && !oracle.exhausted() {
        let orig = prog.consts.clone();
        let snap = prog.clone();
        let reduced = ddmin_vec(&orig, oracle, |sub| {
            let mut cand = snap.clone();
            cand.consts = sub.to_vec();
            cand
        })?;
        if reduced.len() < prog.consts.len() {
            prog.consts = reduced;
            changed = true;
        }
    }

    Ok(changed)
}

// ============================================================================
// Pass 2: Prune helper functions (never removing `entry_fn`)
// ============================================================================

pub fn pass_prune_functions<P>(prog: &mut Program, oracle: &mut BudgetOracle<P>) -> Result<bool>
where
    P: FnMut(&Program) -> Result<bool>,
{
    let helper_indices: Vec<usize> = prog
        .functions
        .iter()
        .enumerate()
        .filter_map(|(i, f)| (f.name != prog.entry_fn).then_some(i))
        .collect();

    if helper_indices.is_empty() || oracle.exhausted() {
        return Ok(false);
    }

    let snap = prog.clone();
    let reduced_indices = ddmin_vec(&helper_indices, oracle, |keep_helpers| {
        let keep_set: BTreeSet<usize> = keep_helpers.iter().copied().collect();
        let mut cand = snap.clone();
        cand.functions = snap
            .functions
            .iter()
            .enumerate()
            .filter(|&(i, f)| f.name == snap.entry_fn || keep_set.contains(&i))
            .map(|(_, f)| f.clone())
            .collect();
        cand
    })?;

    if reduced_indices.len() < helper_indices.len() {
        let keep_set: BTreeSet<usize> = reduced_indices.into_iter().collect();
        prog.functions = prog
            .functions
            .iter()
            .enumerate()
            .filter(|&(i, f)| f.name == prog.entry_fn || keep_set.contains(&i))
            .map(|(_, f)| f.clone())
            .collect();
        return Ok(true);
    }

    Ok(false)
}

// ============================================================================
// Pass 3: Prune `impls` and `traits`
// ============================================================================

pub fn pass_prune_impls_and_traits<P>(
    prog: &mut Program,
    oracle: &mut BudgetOracle<P>,
) -> Result<bool>
where
    P: FnMut(&Program) -> Result<bool>,
{
    let mut changed = false;

    if !prog.types.impls.is_empty() && !oracle.exhausted() {
        let orig = prog.types.impls.clone();
        let snap = prog.clone();
        let reduced = ddmin_vec(&orig, oracle, |sub| {
            let mut cand = snap.clone();
            cand.types.impls = sub.to_vec();
            cand
        })?;
        if reduced.len() < prog.types.impls.len() {
            prog.types.impls = reduced;
            changed = true;
        }
    }

    if !prog.types.traits.is_empty() && !oracle.exhausted() {
        let orig = prog.types.traits.clone();
        let snap = prog.clone();
        let reduced = ddmin_vec(&orig, oracle, |sub| {
            let mut cand = snap.clone();
            let mut traits = sub.to_vec();
            for (idx, tr) in traits.iter_mut().enumerate() {
                tr.id = idx;
            }
            cand.types.traits = traits;
            cand
        })?;
        if reduced.len() < prog.types.traits.len() {
            let mut traits = reduced;
            for (idx, tr) in traits.iter_mut().enumerate() {
                tr.id = idx;
            }
            prog.types.traits = traits;
            changed = true;
        }
    }

    Ok(changed)
}

// ============================================================================
// Pass 4: Prune dead user types (`refined`, `structs`, `enums`) with full ID remapping
// ============================================================================

pub fn pass_prune_dead_types<P>(prog: &mut Program, oracle: &mut BudgetOracle<P>) -> Result<bool>
where
    P: FnMut(&Program) -> Result<bool>,
{
    if oracle.exhausted() {
        return Ok(false);
    }

    let used = collect_used_type_ids(prog);
    let dead_refined: Vec<usize> = (0..prog.types.refined.len())
        .filter(|id| !used.refined.contains(id))
        .collect();
    let dead_structs: Vec<usize> = (0..prog.types.structs.len())
        .filter(|id| !used.structs.contains(id))
        .collect();
    let dead_enums: Vec<usize> = (0..prog.types.enums.len())
        .filter(|id| !used.enums.contains(id))
        .collect();

    if dead_refined.is_empty() && dead_structs.is_empty() && dead_enums.is_empty() {
        return Ok(false);
    }

    // Fast path: prune ALL unreferenced refined/struct/enum types in 1 oracle call.
    let batch_cand = prune_unused_types(prog);
    if oracle.test(&batch_cand)? {
        *prog = batch_cand;
        return Ok(true);
    }

    // Fallback: a seemingly-unused type might itself trigger a compiler bug (e.g., layout ICE).
    // Delta-debug each dead category independently while keeping all live IDs intact.
    let mut changed = false;

    if !dead_refined.is_empty() && !oracle.exhausted() {
        let used_now = collect_used_type_ids(prog);
        let dead_now: Vec<usize> = (0..prog.types.refined.len())
            .filter(|id| !used_now.refined.contains(id))
            .collect();
        let all_structs: BTreeSet<usize> = (0..prog.types.structs.len()).collect();
        let all_enums: BTreeSet<usize> = (0..prog.types.enums.len()).collect();
        let snap = prog.clone();
        let kept_dead = ddmin_vec_try(&dead_now, oracle, |sub| {
            let mut keep_r = used_now.refined.clone();
            keep_r.extend(sub.iter().copied());
            prune_and_remap_types(&snap, &all_structs, &all_enums, &keep_r)
        })?;
        if kept_dead.len() < dead_now.len() {
            let mut keep_r = used_now.refined;
            keep_r.extend(kept_dead);
            if let Some(updated) =
                prune_and_remap_types(prog, &all_structs, &all_enums, &keep_r)
            {
                *prog = updated;
                changed = true;
            }
        }
    }

    if !dead_structs.is_empty() && !oracle.exhausted() {
        let used_now = collect_used_type_ids(prog);
        let dead_now: Vec<usize> = (0..prog.types.structs.len())
            .filter(|id| !used_now.structs.contains(id))
            .collect();
        let all_enums: BTreeSet<usize> = (0..prog.types.enums.len()).collect();
        let all_refined: BTreeSet<usize> = (0..prog.types.refined.len()).collect();
        let snap = prog.clone();
        let kept_dead = ddmin_vec_try(&dead_now, oracle, |sub| {
            let mut keep_s = used_now.structs.clone();
            keep_s.extend(sub.iter().copied());
            prune_and_remap_types(&snap, &keep_s, &all_enums, &all_refined)
        })?;
        if kept_dead.len() < dead_now.len() {
            let mut keep_s = used_now.structs;
            keep_s.extend(kept_dead);
            if let Some(updated) =
                prune_and_remap_types(prog, &keep_s, &all_enums, &all_refined)
            {
                *prog = updated;
                changed = true;
            }
        }
    }

    if !dead_enums.is_empty() && !oracle.exhausted() {
        let used_now = collect_used_type_ids(prog);
        let dead_now: Vec<usize> = (0..prog.types.enums.len())
            .filter(|id| !used_now.enums.contains(id))
            .collect();
        let all_structs: BTreeSet<usize> = (0..prog.types.structs.len()).collect();
        let all_refined: BTreeSet<usize> = (0..prog.types.refined.len()).collect();
        let snap = prog.clone();
        let kept_dead = ddmin_vec_try(&dead_now, oracle, |sub| {
            let mut keep_e = used_now.enums.clone();
            keep_e.extend(sub.iter().copied());
            prune_and_remap_types(&snap, &all_structs, &keep_e, &all_refined)
        })?;
        if kept_dead.len() < dead_now.len() {
            let mut keep_e = used_now.enums;
            keep_e.extend(kept_dead);
            if let Some(updated) =
                prune_and_remap_types(prog, &all_structs, &keep_e, &all_refined)
            {
                *prog = updated;
                changed = true;
            }
        }
    }

    Ok(changed)
}

// ============================================================================
// Pass 5: Recursive block ddmin across all functions, impls, traits, layers, and nested blocks
// ============================================================================

pub fn pass_reduce_all_blocks<P>(prog: &mut Program, oracle: &mut BudgetOracle<P>) -> Result<bool>
where
    P: FnMut(&Program) -> Result<bool>,
{
    let mut changed = false;

    for fn_idx in 0..prog.functions.len() {
        if oracle.exhausted() {
            break;
        }
        let snap = prog.clone();
        let mut body = prog.functions[fn_idx].body.clone();
        let rebuild = |new_blk: &Block| {
            let mut cand = snap.clone();
            cand.functions[fn_idx].body = new_blk.clone();
            cand
        };
        if reduce_block(&mut body, oracle, &rebuild)? {
            prog.functions[fn_idx].body = body;
            changed = true;
        }
    }

    for imp_idx in 0..prog.types.impls.len() {
        for m_idx in 0..prog.types.impls[imp_idx].methods.len() {
            if oracle.exhausted() {
                break;
            }
            let snap = prog.clone();
            let mut body = prog.types.impls[imp_idx].methods[m_idx].body.clone();
            let rebuild = |new_blk: &Block| {
                let mut cand = snap.clone();
                cand.types.impls[imp_idx].methods[m_idx].body = new_blk.clone();
                cand
            };
            if reduce_block(&mut body, oracle, &rebuild)? {
                prog.types.impls[imp_idx].methods[m_idx].body = body;
                changed = true;
            }
        }
    }

    for tr_idx in 0..prog.types.traits.len() {
        for m_idx in 0..prog.types.traits[tr_idx].methods.len() {
            if oracle.exhausted() {
                break;
            }
            let Some(mut body) = prog.types.traits[tr_idx].methods[m_idx].default_body.clone()
            else {
                continue;
            };
            let snap = prog.clone();
            let rebuild = |new_blk: &Block| {
                let mut cand = snap.clone();
                cand.types.traits[tr_idx].methods[m_idx].default_body = Some(new_blk.clone());
                cand
            };
            if reduce_block(&mut body, oracle, &rebuild)? {
                prog.types.traits[tr_idx].methods[m_idx].default_body = Some(body);
                changed = true;
            }
        }
    }

    for l_idx in 0..prog.types.layers.len() {
        for op_idx in 0..prog.types.layers[l_idx].ops.len() {
            if oracle.exhausted() {
                break;
            }
            let snap = prog.clone();
            let mut body = prog.types.layers[l_idx].ops[op_idx].body.clone();
            let rebuild = |new_blk: &Block| {
                let mut cand = snap.clone();
                cand.types.layers[l_idx].ops[op_idx].body = new_blk.clone();
                cand
            };
            if reduce_block(&mut body, oracle, &rebuild)? {
                prog.types.layers[l_idx].ops[op_idx].body = body;
                changed = true;
            }
        }
    }

    Ok(changed)
}

fn reduce_block<P>(
    blk: &mut Block,
    oracle: &mut BudgetOracle<P>,
    rebuild: &dyn Fn(&Block) -> Program,
) -> Result<bool>
where
    P: FnMut(&Program) -> Result<bool>,
{
    let mut changed = false;

    if !blk.stmts.is_empty() && !oracle.exhausted() {
        let orig_stmts = blk.stmts.clone();
        let tail_snap = blk.tail.clone();
        let reduced = ddmin_vec(&orig_stmts, oracle, |sub| {
            rebuild(&Block {
                stmts: sub.to_vec(),
                tail: tail_snap.clone(),
            })
        })?;
        if reduced.len() < blk.stmts.len() {
            blk.stmts = reduced;
            changed = true;
        }
    }

    for i in 0..blk.stmts.len() {
        if oracle.exhausted() {
            break;
        }
        if !stmt_has_nested_blocks(&blk.stmts[i]) {
            continue;
        }
        let prefix = blk.stmts[..i].to_vec();
        let suffix = blk.stmts[i + 1..].to_vec();
        let tail_snap = blk.tail.clone();
        let rebuild_stmt = |new_stmt: &Stmt| {
            let mut stmts = Vec::with_capacity(prefix.len() + 1 + suffix.len());
            stmts.extend_from_slice(&prefix);
            stmts.push(new_stmt.clone());
            stmts.extend_from_slice(&suffix);
            rebuild(&Block {
                stmts,
                tail: tail_snap.clone(),
            })
        };
        if reduce_stmt_blocks(&mut blk.stmts[i], oracle, &rebuild_stmt)? {
            changed = true;
        }
    }

    if let Some(ref mut tail) = blk.tail {
        if !oracle.exhausted() && expr_has_nested_blocks(tail) {
            let stmts_snap = blk.stmts.clone();
            let rebuild_tail = |new_tail: &Expr| {
                rebuild(&Block {
                    stmts: stmts_snap.clone(),
                    tail: Some(Box::new(new_tail.clone())),
                })
            };
            if reduce_expr_blocks(tail, oracle, &rebuild_tail)? {
                changed = true;
            }
        }
    }

    Ok(changed)
}

fn reduce_stmt_blocks<P>(
    stmt: &mut Stmt,
    oracle: &mut BudgetOracle<P>,
    rebuild: &dyn Fn(&Stmt) -> Program,
) -> Result<bool>
where
    P: FnMut(&Program) -> Result<bool>,
{
    let mut changed = false;
    match stmt {
        Stmt::If {
            emi_id,
            cond,
            then_blk,
            else_blk,
        } => {
            let emi = *emi_id;
            let cond_snap = cond.clone();
            let else_snap = else_blk.clone();
            let rebuild_then = |new_then: &Block| {
                rebuild(&Stmt::If {
                    emi_id: emi,
                    cond: cond_snap.clone(),
                    then_blk: new_then.clone(),
                    else_blk: else_snap.clone(),
                })
            };
            if reduce_block(then_blk, oracle, &rebuild_then)? {
                changed = true;
            }
            if !oracle.exhausted() {
                if let Some(eb) = else_blk {
                    let then_snap = then_blk.clone();
                    let rebuild_else = |new_else: &Block| {
                        rebuild(&Stmt::If {
                            emi_id: emi,
                            cond: cond_snap.clone(),
                            then_blk: then_snap.clone(),
                            else_blk: Some(new_else.clone()),
                        })
                    };
                    if reduce_block(eb, oracle, &rebuild_else)? {
                        changed = true;
                    }
                }
            }
        }
        Stmt::While {
            fuel_var,
            max_iters,
            cond,
            body,
        } => {
            let fv = fuel_var.clone();
            let mi = *max_iters;
            let cond_snap = cond.clone();
            let rebuild_body = |new_body: &Block| {
                rebuild(&Stmt::While {
                    fuel_var: fv.clone(),
                    max_iters: mi,
                    cond: cond_snap.clone(),
                    body: new_body.clone(),
                })
            };
            if reduce_block(body, oracle, &rebuild_body)? {
                changed = true;
            }
        }
        Stmt::ForRange {
            var,
            start,
            end,
            inclusive,
            body,
        } => {
            let v = var.clone();
            let s = start.clone();
            let e = end.clone();
            let inc = *inclusive;
            let rebuild_body = |new_body: &Block| {
                rebuild(&Stmt::ForRange {
                    var: v.clone(),
                    start: s.clone(),
                    end: e.clone(),
                    inclusive: inc,
                    body: new_body.clone(),
                })
            };
            if reduce_block(body, oracle, &rebuild_body)? {
                changed = true;
            }
        }
        Stmt::Loop { inits, body } => {
            let inits_snap = inits.clone();
            let rebuild_body = |new_body: &Block| {
                rebuild(&Stmt::Loop {
                    inits: inits_snap.clone(),
                    body: new_body.clone(),
                })
            };
            if reduce_block(body, oracle, &rebuild_body)? {
                changed = true;
            }
        }
        Stmt::Match { scrutinee, arms } => {
            if arms.len() > 1 && !oracle.exhausted() {
                let sc = scrutinee.clone();
                let orig_arms = arms.clone();
                let reduced_arms = ddmin_vec_try(&orig_arms, oracle, |sub| {
                    if sub.is_empty() {
                        return None;
                    }
                    Some(rebuild(&Stmt::Match {
                        scrutinee: sc.clone(),
                        arms: sub.to_vec(),
                    }))
                })?;
                if reduced_arms.len() < arms.len() {
                    *arms = reduced_arms;
                    changed = true;
                }
            }
            for arm_idx in 0..arms.len() {
                if oracle.exhausted() {
                    break;
                }
                let sc = scrutinee.clone();
                let arms_snap = arms.clone();
                let rebuild_arm = |new_body: &Block| {
                    let mut next_arms = arms_snap.clone();
                    next_arms[arm_idx].body = new_body.clone();
                    rebuild(&Stmt::Match {
                        scrutinee: sc.clone(),
                        arms: next_arms,
                    })
                };
                if reduce_block(&mut arms[arm_idx].body, oracle, &rebuild_arm)? {
                    changed = true;
                }
            }
        }
        Stmt::Defer { body } => {
            let rebuild_body = |new_body: &Block| rebuild(&Stmt::Defer { body: new_body.clone() });
            if reduce_block(body, oracle, &rebuild_body)? {
                changed = true;
            }
        }
        Stmt::ErrDefer { body } => {
            let rebuild_body =
                |new_body: &Block| rebuild(&Stmt::ErrDefer { body: new_body.clone() });
            if reduce_block(body, oracle, &rebuild_body)? {
                changed = true;
            }
        }
        Stmt::Provide { layer, body } => {
            let l = layer.clone();
            let rebuild_body = |new_body: &Block| {
                rebuild(&Stmt::Provide {
                    layer: l.clone(),
                    body: new_body.clone(),
                })
            };
            if reduce_block(body, oracle, &rebuild_body)? {
                changed = true;
            }
        }
        Stmt::Scope {
            max_concurrency,
            body,
        } => {
            let mc = *max_concurrency;
            let rebuild_body = |new_body: &Block| {
                rebuild(&Stmt::Scope {
                    max_concurrency: mc,
                    body: new_body.clone(),
                })
            };
            if reduce_block(body, oracle, &rebuild_body)? {
                changed = true;
            }
        }
        Stmt::Let { name, ty, init } => {
            if expr_has_nested_blocks(init) {
                let n = name.clone();
                let t = ty.clone();
                let rebuild_init = |new_init: &Expr| {
                    rebuild(&Stmt::Let {
                        name: n.clone(),
                        ty: t.clone(),
                        init: new_init.clone(),
                    })
                };
                if reduce_expr_blocks(init, oracle, &rebuild_init)? {
                    changed = true;
                }
            }
        }
        Stmt::LetTuple { names, init } => {
            if expr_has_nested_blocks(init) {
                let ns = names.clone();
                let rebuild_init = |new_init: &Expr| {
                    rebuild(&Stmt::LetTuple {
                        names: ns.clone(),
                        init: new_init.clone(),
                    })
                };
                if reduce_expr_blocks(init, oracle, &rebuild_init)? {
                    changed = true;
                }
            }
        }
        Stmt::Assign { place, op, value } => {
            if expr_has_nested_blocks(value) {
                let p = place.clone();
                let o = *op;
                let rebuild_val = |new_val: &Expr| {
                    rebuild(&Stmt::Assign {
                        place: p.clone(),
                        op: o,
                        value: new_val.clone(),
                    })
                };
                if reduce_expr_blocks(value, oracle, &rebuild_val)? {
                    changed = true;
                }
            }
        }
        Stmt::Expr(e) => {
            if expr_has_nested_blocks(e) {
                let rebuild_e = |ne: &Expr| rebuild(&Stmt::Expr(ne.clone()));
                if reduce_expr_blocks(e, oracle, &rebuild_e)? {
                    changed = true;
                }
            }
        }
        Stmt::Return(Some(e)) => {
            if expr_has_nested_blocks(e) {
                let rebuild_e = |ne: &Expr| rebuild(&Stmt::Return(Some(ne.clone())));
                if reduce_expr_blocks(e, oracle, &rebuild_e)? {
                    changed = true;
                }
            }
        }
        Stmt::Break(Some(e)) => {
            if expr_has_nested_blocks(e) {
                let rebuild_e = |ne: &Expr| rebuild(&Stmt::Break(Some(ne.clone())));
                if reduce_expr_blocks(e, oracle, &rebuild_e)? {
                    changed = true;
                }
            }
        }
        Stmt::Fail(e) => {
            if expr_has_nested_blocks(e) {
                let rebuild_e = |ne: &Expr| rebuild(&Stmt::Fail(ne.clone()));
                if reduce_expr_blocks(e, oracle, &rebuild_e)? {
                    changed = true;
                }
            }
        }
        Stmt::Assert(e) => {
            if expr_has_nested_blocks(e) {
                let rebuild_e = |ne: &Expr| rebuild(&Stmt::Assert(ne.clone()));
                if reduce_expr_blocks(e, oracle, &rebuild_e)? {
                    changed = true;
                }
            }
        }
        Stmt::AssertEq { lhs, rhs } => {
            if expr_has_nested_blocks(lhs) {
                let r = rhs.clone();
                let rebuild_l = |nl: &Expr| {
                    rebuild(&Stmt::AssertEq {
                        lhs: nl.clone(),
                        rhs: r.clone(),
                    })
                };
                if reduce_expr_blocks(lhs, oracle, &rebuild_l)? {
                    changed = true;
                }
            }
            if !oracle.exhausted() && expr_has_nested_blocks(rhs) {
                let l = lhs.clone();
                let rebuild_r = |nr: &Expr| {
                    rebuild(&Stmt::AssertEq {
                        lhs: l.clone(),
                        rhs: nr.clone(),
                    })
                };
                if reduce_expr_blocks(rhs, oracle, &rebuild_r)? {
                    changed = true;
                }
            }
        }
        Stmt::Return(None) | Stmt::Break(None) | Stmt::Continue(_) => {}
    }
    Ok(changed)
}

fn reduce_expr_blocks<P>(
    expr: &mut Expr,
    oracle: &mut BudgetOracle<P>,
    rebuild: &dyn Fn(&Expr) -> Program,
) -> Result<bool>
where
    P: FnMut(&Program) -> Result<bool>,
{
    let mut changed = false;
    match expr {
        Expr::BlockExpr(blk) => {
            let rebuild_blk = |b: &Block| rebuild(&Expr::BlockExpr(Box::new(b.clone())));
            if reduce_block(blk, oracle, &rebuild_blk)? {
                changed = true;
            }
        }
        Expr::Fork(blk) => {
            let rebuild_blk = |b: &Block| rebuild(&Expr::Fork(Box::new(b.clone())));
            if reduce_block(blk, oracle, &rebuild_blk)? {
                changed = true;
            }
        }
        Expr::ScopeExpr {
            max_concurrency,
            body,
        } => {
            let mc = *max_concurrency;
            let rebuild_blk = |b: &Block| {
                rebuild(&Expr::ScopeExpr {
                    max_concurrency: mc,
                    body: Box::new(b.clone()),
                })
            };
            if reduce_block(body, oracle, &rebuild_blk)? {
                changed = true;
            }
        }
        Expr::ProvideExpr { layer, body } => {
            let l = layer.clone();
            let rebuild_blk = |b: &Block| {
                rebuild(&Expr::ProvideExpr {
                    layer: l.clone(),
                    body: Box::new(b.clone()),
                })
            };
            if reduce_block(body, oracle, &rebuild_blk)? {
                changed = true;
            }
        }
        Expr::Closure { params, body } => {
            let ps = params.clone();
            let rebuild_blk = |b: &Block| {
                rebuild(&Expr::Closure {
                    params: ps.clone(),
                    body: Box::new(b.clone()),
                })
            };
            if reduce_block(body, oracle, &rebuild_blk)? {
                changed = true;
            }
        }
        Expr::TryCatch {
            try_blk,
            catch_arms,
        } => {
            let arms_snap = catch_arms.clone();
            let rebuild_try = |b: &Block| {
                rebuild(&Expr::TryCatch {
                    try_blk: Box::new(b.clone()),
                    catch_arms: arms_snap.clone(),
                })
            };
            if reduce_block(try_blk, oracle, &rebuild_try)? {
                changed = true;
            }
            for arm_idx in 0..catch_arms.len() {
                if oracle.exhausted() {
                    break;
                }
                let try_snap = try_blk.clone();
                let arms_snap = catch_arms.clone();
                let rebuild_arm = |b: &Block| {
                    let mut next = arms_snap.clone();
                    next[arm_idx].body = b.clone();
                    rebuild(&Expr::TryCatch {
                        try_blk: try_snap.clone(),
                        catch_arms: next,
                    })
                };
                if reduce_block(&mut catch_arms[arm_idx].body, oracle, &rebuild_arm)? {
                    changed = true;
                }
            }
        }
        Expr::All(xs) => {
            for i in 0..xs.len() {
                if oracle.exhausted() || !expr_has_nested_blocks(&xs[i]) {
                    continue;
                }
                let snap = xs.clone();
                let rebuild_i = |ne: &Expr| {
                    let mut next = snap.clone();
                    next[i] = ne.clone();
                    rebuild(&Expr::All(next))
                };
                if reduce_expr_blocks(&mut xs[i], oracle, &rebuild_i)? {
                    changed = true;
                }
            }
        }
        _ => {}
    }
    Ok(changed)
}

fn stmt_has_nested_blocks(st: &Stmt) -> bool {
    match st {
        Stmt::If { .. }
        | Stmt::While { .. }
        | Stmt::ForRange { .. }
        | Stmt::Loop { .. }
        | Stmt::Match { .. }
        | Stmt::Defer { .. }
        | Stmt::ErrDefer { .. }
        | Stmt::Provide { .. }
        | Stmt::Scope { .. } => true,
        Stmt::Let { init, .. } | Stmt::LetTuple { init, .. } => expr_has_nested_blocks(init),
        Stmt::Assign { value, .. } => expr_has_nested_blocks(value),
        Stmt::Expr(e) | Stmt::Fail(e) | Stmt::Assert(e) => expr_has_nested_blocks(e),
        Stmt::AssertEq { lhs, rhs } => {
            expr_has_nested_blocks(lhs) || expr_has_nested_blocks(rhs)
        }
        Stmt::Return(Some(e)) | Stmt::Break(Some(e)) => expr_has_nested_blocks(e),
        Stmt::Return(None) | Stmt::Break(None) | Stmt::Continue(_) => false,
    }
}

fn expr_has_nested_blocks(e: &Expr) -> bool {
    match e {
        Expr::BlockExpr(_)
        | Expr::TryCatch { .. }
        | Expr::Fork(_)
        | Expr::ScopeExpr { .. }
        | Expr::ProvideExpr { .. }
        | Expr::Closure { .. } => true,
        Expr::All(xs) => xs.iter().any(expr_has_nested_blocks),
        _ => false,
    }
}

// ============================================================================
// Pass 6: Control-flow flattening
// ============================================================================

pub fn pass_flatten_control_flow<P>(
    prog: &mut Program,
    oracle: &mut BudgetOracle<P>,
) -> Result<bool>
where
    P: FnMut(&Program) -> Result<bool>,
{
    let mut changed = false;

    for fn_idx in 0..prog.functions.len() {
        if oracle.exhausted() {
            break;
        }
        let snap = prog.clone();
        let mut body = prog.functions[fn_idx].body.clone();
        let rebuild = |new_blk: &Block| {
            let mut cand = snap.clone();
            cand.functions[fn_idx].body = new_blk.clone();
            cand
        };
        if flatten_block(&mut body, oracle, &rebuild)? {
            prog.functions[fn_idx].body = body;
            changed = true;
        }
    }

    for imp_idx in 0..prog.types.impls.len() {
        for m_idx in 0..prog.types.impls[imp_idx].methods.len() {
            if oracle.exhausted() {
                break;
            }
            let snap = prog.clone();
            let mut body = prog.types.impls[imp_idx].methods[m_idx].body.clone();
            let rebuild = |new_blk: &Block| {
                let mut cand = snap.clone();
                cand.types.impls[imp_idx].methods[m_idx].body = new_blk.clone();
                cand
            };
            if flatten_block(&mut body, oracle, &rebuild)? {
                prog.types.impls[imp_idx].methods[m_idx].body = body;
                changed = true;
            }
        }
    }

    for l_idx in 0..prog.types.layers.len() {
        for op_idx in 0..prog.types.layers[l_idx].ops.len() {
            if oracle.exhausted() {
                break;
            }
            let snap = prog.clone();
            let mut body = prog.types.layers[l_idx].ops[op_idx].body.clone();
            let rebuild = |new_blk: &Block| {
                let mut cand = snap.clone();
                cand.types.layers[l_idx].ops[op_idx].body = new_blk.clone();
                cand
            };
            if flatten_block(&mut body, oracle, &rebuild)? {
                prog.types.layers[l_idx].ops[op_idx].body = body;
                changed = true;
            }
        }
    }

    Ok(changed)
}

fn block_to_stmts(blk: &Block) -> Vec<Stmt> {
    let mut out = blk.stmts.clone();
    if let Some(ref tail) = blk.tail {
        out.push(Stmt::Expr((**tail).clone()));
    }
    out
}

fn splice_stmts(stmts: &[Stmt], idx: usize, replacement: &[Stmt]) -> Vec<Stmt> {
    let mut out = Vec::with_capacity(stmts.len().saturating_sub(1) + replacement.len());
    out.extend_from_slice(&stmts[..idx]);
    out.extend_from_slice(replacement);
    out.extend_from_slice(&stmts[idx + 1..]);
    out
}

fn pattern_is_binding_free(pat: &Pattern) -> bool {
    match pat {
        Pattern::Wild
        | Pattern::IntLit(_, _)
        | Pattern::BoolLit(_)
        | Pattern::OptionNone => true,
        Pattern::Ident(_) | Pattern::OptionSome(_) => false,
        Pattern::EnumVariant { bindings, .. }
        | Pattern::LeadingDotVariant { bindings, .. } => bindings.is_empty(),
        Pattern::Or(ps) => ps.iter().all(pattern_is_binding_free),
    }
}

fn block_has_bare_loop_ctrl(blk: &Block) -> bool {
    blk.stmts.iter().any(stmt_has_bare_loop_ctrl)
        || blk.tail.as_deref().is_some_and(expr_has_bare_loop_ctrl)
}

fn stmt_has_bare_loop_ctrl(st: &Stmt) -> bool {
    match st {
        Stmt::Break(_) | Stmt::Continue(_) => true,
        // Nested loops capture their own break/continue.
        Stmt::While { .. } | Stmt::ForRange { .. } | Stmt::Loop { .. } => false,
        Stmt::If {
            then_blk, else_blk, ..
        } => {
            block_has_bare_loop_ctrl(then_blk)
                || else_blk.as_ref().is_some_and(block_has_bare_loop_ctrl)
        }
        Stmt::Match { arms, .. } => arms.iter().any(|a| block_has_bare_loop_ctrl(&a.body)),
        Stmt::Defer { body }
        | Stmt::ErrDefer { body }
        | Stmt::Provide { body, .. }
        | Stmt::Scope { body, .. } => block_has_bare_loop_ctrl(body),
        Stmt::Let { init, .. } | Stmt::LetTuple { init, .. } => expr_has_bare_loop_ctrl(init),
        Stmt::Assign { value, .. } => expr_has_bare_loop_ctrl(value),
        Stmt::Expr(e) | Stmt::Fail(e) | Stmt::Assert(e) => expr_has_bare_loop_ctrl(e),
        Stmt::AssertEq { lhs, rhs } => {
            expr_has_bare_loop_ctrl(lhs) || expr_has_bare_loop_ctrl(rhs)
        }
        Stmt::Return(Some(e)) => expr_has_bare_loop_ctrl(e),
        Stmt::Return(None) => false,
    }
}

fn expr_has_bare_loop_ctrl(e: &Expr) -> bool {
    match e {
        Expr::BlockExpr(blk)
        | Expr::ScopeExpr { body: blk, .. }
        | Expr::ProvideExpr { body: blk, .. } => block_has_bare_loop_ctrl(blk),
        Expr::TryCatch {
            try_blk,
            catch_arms,
        } => {
            block_has_bare_loop_ctrl(try_blk)
                || catch_arms
                    .iter()
                    .any(|a| block_has_bare_loop_ctrl(&a.body))
        }
        _ => false,
    }
}

fn block_mentions_var(blk: &Block, var: &str) -> bool {
    blk.stmts.iter().any(|s| stmt_mentions_var(s, var))
        || blk
            .tail
            .as_deref()
            .is_some_and(|e| expr_mentions_var(e, var))
}

fn stmt_mentions_var(st: &Stmt, var: &str) -> bool {
    match st {
        Stmt::Let { init, .. } | Stmt::LetTuple { init, .. } => expr_mentions_var(init, var),
        Stmt::Assign { place, value, .. } => {
            place_mentions_var(place, var) || expr_mentions_var(value, var)
        }
        Stmt::Expr(e) | Stmt::Fail(e) | Stmt::Assert(e) => expr_mentions_var(e, var),
        Stmt::AssertEq { lhs, rhs } => {
            expr_mentions_var(lhs, var) || expr_mentions_var(rhs, var)
        }
        Stmt::If {
            cond,
            then_blk,
            else_blk,
            ..
        } => {
            expr_mentions_var(cond, var)
                || block_mentions_var(then_blk, var)
                || else_blk
                    .as_ref()
                    .is_some_and(|eb| block_mentions_var(eb, var))
        }
        Stmt::While { cond, body, .. } => {
            expr_mentions_var(cond, var) || block_mentions_var(body, var)
        }
        Stmt::ForRange {
            start, end, body, ..
        } => {
            expr_mentions_var(start, var)
                || expr_mentions_var(end, var)
                || block_mentions_var(body, var)
        }
        Stmt::Loop { inits, body } => {
            inits.iter().any(|(_, _, e)| expr_mentions_var(e, var))
                || block_mentions_var(body, var)
        }
        Stmt::Match { scrutinee, arms } => {
            expr_mentions_var(scrutinee, var)
                || arms.iter().any(|a| {
                    a.guard.as_ref().is_some_and(|g| expr_mentions_var(g, var))
                        || block_mentions_var(&a.body, var)
                })
        }
        Stmt::Defer { body }
        | Stmt::ErrDefer { body }
        | Stmt::Provide { body, .. }
        | Stmt::Scope { body, .. } => block_mentions_var(body, var),
        Stmt::Return(opt) | Stmt::Break(opt) => {
            opt.as_ref().is_some_and(|e| expr_mentions_var(e, var))
        }
        Stmt::Continue(args) => args.iter().any(|e| expr_mentions_var(e, var)),
    }
}

fn place_mentions_var(p: &Place, var: &str) -> bool {
    match p {
        Place::Var(v) => v == var,
        Place::Field(base, _) | Place::TupleIdx(base, _) => place_mentions_var(base, var),
        Place::Index(base, idx) => place_mentions_var(base, var) || expr_mentions_var(idx, var),
    }
}

fn expr_mentions_var(e: &Expr, var: &str) -> bool {
    match e {
        Expr::Lit(_) | Expr::ConstRef(_) | Expr::OptionNone(_) => false,
        Expr::Place(p) | Expr::MovePlace(p) => place_mentions_var(p, var),
        Expr::Unary(_, inner)
        | Expr::Cast { expr: inner, .. }
        | Expr::OptionSome(inner)
        | Expr::BlackBox(_, inner)
        | Expr::SafeIdx { idx: inner, .. } => expr_mentions_var(inner, var),
        Expr::Binary(_, l, r)
        | Expr::SafeMath(_, _, l, r)
        | Expr::SafeFloat(_, _, l, r)
        | Expr::Coalesce { lhs: l, rhs: r }
        | Expr::HashMix(l, r) => expr_mentions_var(l, var) || expr_mentions_var(r, var),
        Expr::UserCall { args, .. }
        | Expr::GenericCall { args, .. }
        | Expr::AssocCall { args, .. }
        | Expr::BuiltinCall { args, .. } => args.iter().any(|a| expr_mentions_var(&a.expr, var)),
        Expr::MethodCall { receiver, args, .. } => {
            expr_mentions_var(receiver, var)
                || args.iter().any(|a| expr_mentions_var(&a.expr, var))
        }
        Expr::StructLit { fields, rest, .. } => {
            fields.iter().any(|(_, v)| expr_mentions_var(v, var))
                || rest.as_deref().is_some_and(|r| expr_mentions_var(r, var))
        }
        Expr::GenericStructLit { fields, .. }
        | Expr::EnumLit { fields, .. }
        | Expr::GenericEnumLit { fields, .. } => {
            fields.iter().any(|(_, v)| expr_mentions_var(v, var))
        }
        Expr::TupleLit(xs) | Expr::ArrayLit(xs) | Expr::VecLit { elems: xs, .. } | Expr::All(xs) => {
            xs.iter().any(|x| expr_mentions_var(x, var))
        }
        Expr::IfExpr {
            cond,
            then_expr,
            else_expr,
        } => {
            expr_mentions_var(cond, var)
                || expr_mentions_var(then_expr, var)
                || expr_mentions_var(else_expr, var)
        }
        Expr::BlockExpr(blk)
        | Expr::Fork(blk)
        | Expr::ScopeExpr { body: blk, .. }
        | Expr::ProvideExpr { body: blk, .. }
        | Expr::Closure { body: blk, .. } => block_mentions_var(blk, var),
        Expr::TryCatch {
            try_blk,
            catch_arms,
        } => {
            block_mentions_var(try_blk, var)
                || catch_arms.iter().any(|a| {
                    a.guard.as_ref().is_some_and(|g| expr_mentions_var(g, var))
                        || block_mentions_var(&a.body, var)
                })
        }
        Expr::StrSliceView { base, lo, hi } => {
            expr_mentions_var(base, var)
                || expr_mentions_var(lo, var)
                || expr_mentions_var(hi, var)
        }
    }
}

/// Produce candidate flat statement sequences that eliminate the control-flow wrapper `stmt`.
fn flatten_replacements(stmt: &Stmt) -> Vec<Vec<Stmt>> {
    match stmt {
        Stmt::If {
            then_blk, else_blk, ..
        } => {
            let mut reps = vec![block_to_stmts(then_blk)];
            if let Some(eb) = else_blk {
                let eb_stmts = block_to_stmts(eb);
                if eb_stmts != reps[0] {
                    reps.push(eb_stmts);
                }
            }
            reps
        }
        Stmt::While { fuel_var, body, .. } => {
            if !block_has_bare_loop_ctrl(body) && !block_mentions_var(body, fuel_var) {
                vec![block_to_stmts(body)]
            } else {
                Vec::new()
            }
        }
        Stmt::ForRange {
            var, start, body, ..
        } => {
            if block_has_bare_loop_ctrl(body) {
                return Vec::new();
            }
            if !block_mentions_var(body, var) {
                vec![block_to_stmts(body)]
            } else {
                let mut rep = vec![Stmt::Let {
                    name: var.clone(),
                    ty: Ty::Inferred,
                    init: start.clone(),
                }];
                rep.extend(block_to_stmts(body));
                vec![rep]
            }
        }
        Stmt::Loop { inits, body } => {
            if block_has_bare_loop_ctrl(body) {
                return Vec::new();
            }
            let mut rep: Vec<Stmt> = inits
                .iter()
                .map(|(name, ty, init)| Stmt::Let {
                    name: name.clone(),
                    ty: ty.clone(),
                    init: init.clone(),
                })
                .collect();
            rep.extend(block_to_stmts(body));
            vec![rep]
        }
        Stmt::Provide { body, .. }
        | Stmt::Defer { body }
        | Stmt::ErrDefer { body }
        | Stmt::Scope { body, .. } => vec![block_to_stmts(body)],
        Stmt::Match { scrutinee, arms } => {
            let mut reps = Vec::new();
            for arm in arms {
                if pattern_is_binding_free(&arm.pat) {
                    let cand = block_to_stmts(&arm.body);
                    if !reps.contains(&cand) {
                        reps.push(cand);
                    }
                } else if let Pattern::Ident(name) = &arm.pat {
                    let mut cand = vec![Stmt::Let {
                        name: name.clone(),
                        ty: Ty::Inferred,
                        init: scrutinee.clone(),
                    }];
                    cand.extend(block_to_stmts(&arm.body));
                    if !reps.contains(&cand) {
                        reps.push(cand);
                    }
                }
            }
            reps
        }
        _ => Vec::new(),
    }
}

fn flatten_block<P>(
    blk: &mut Block,
    oracle: &mut BudgetOracle<P>,
    rebuild: &dyn Fn(&Block) -> Program,
) -> Result<bool>
where
    P: FnMut(&Program) -> Result<bool>,
{
    let mut changed = false;
    let mut i = 0;

    while i < blk.stmts.len() && !oracle.exhausted() {
        let reps = flatten_replacements(&blk.stmts[i]);
        let mut flattened = false;

        for rep in reps {
            if oracle.exhausted() {
                break;
            }
            let new_stmts = splice_stmts(&blk.stmts, i, &rep);
            let cand_blk = Block {
                stmts: new_stmts.clone(),
                tail: blk.tail.clone(),
            };
            if oracle.test(&rebuild(&cand_blk))? {
                blk.stmts = new_stmts;
                changed = true;
                flattened = true;
                break;
            }
        }

        if flattened {
            // Re-inspect position `i` in case newly spliced statements can also be flattened.
            continue;
        }

        // For `if ... { ... } else { ... }`, try dropping only the `else` branch.
        if !oracle.exhausted() {
            if let Stmt::If {
                emi_id,
                cond,
                then_blk,
                else_blk: Some(_),
            } = &blk.stmts[i]
            {
                let dropped_else = Stmt::If {
                    emi_id: *emi_id,
                    cond: cond.clone(),
                    then_blk: then_blk.clone(),
                    else_blk: None,
                };
                let new_stmts = splice_stmts(&blk.stmts, i, &[dropped_else]);
                let cand_blk = Block {
                    stmts: new_stmts.clone(),
                    tail: blk.tail.clone(),
                };
                if oracle.test(&rebuild(&cand_blk))? {
                    blk.stmts = new_stmts;
                    changed = true;
                }
            }
        }

        // Recurse into any remaining nested blocks inside `blk.stmts[i]`.
        if !oracle.exhausted() && stmt_has_nested_blocks(&blk.stmts[i]) {
            let prefix = blk.stmts[..i].to_vec();
            let suffix = blk.stmts[i + 1..].to_vec();
            let tail_snap = blk.tail.clone();
            let rebuild_stmt = |new_stmt: &Stmt| {
                let mut stmts = Vec::with_capacity(prefix.len() + 1 + suffix.len());
                stmts.extend_from_slice(&prefix);
                stmts.push(new_stmt.clone());
                stmts.extend_from_slice(&suffix);
                rebuild(&Block {
                    stmts,
                    tail: tail_snap.clone(),
                })
            };
            if flatten_stmt_children(&mut blk.stmts[i], oracle, &rebuild_stmt)? {
                changed = true;
            }
        }

        i += 1;
    }

    Ok(changed)
}

fn flatten_stmt_children<P>(
    stmt: &mut Stmt,
    oracle: &mut BudgetOracle<P>,
    rebuild: &dyn Fn(&Stmt) -> Program,
) -> Result<bool>
where
    P: FnMut(&Program) -> Result<bool>,
{
    let mut changed = false;
    match stmt {
        Stmt::If {
            emi_id,
            cond,
            then_blk,
            else_blk,
        } => {
            let emi = *emi_id;
            let c = cond.clone();
            let eb_snap = else_blk.clone();
            let rebuild_then = |b: &Block| {
                rebuild(&Stmt::If {
                    emi_id: emi,
                    cond: c.clone(),
                    then_blk: b.clone(),
                    else_blk: eb_snap.clone(),
                })
            };
            if flatten_block(then_blk, oracle, &rebuild_then)? {
                changed = true;
            }
            if !oracle.exhausted() {
                if let Some(eb) = else_blk {
                    let tb_snap = then_blk.clone();
                    let rebuild_else = |b: &Block| {
                        rebuild(&Stmt::If {
                            emi_id: emi,
                            cond: c.clone(),
                            then_blk: tb_snap.clone(),
                            else_blk: Some(b.clone()),
                        })
                    };
                    if flatten_block(eb, oracle, &rebuild_else)? {
                        changed = true;
                    }
                }
            }
        }
        Stmt::While {
            fuel_var,
            max_iters,
            cond,
            body,
        } => {
            let fv = fuel_var.clone();
            let mi = *max_iters;
            let c = cond.clone();
            let rebuild_body = |b: &Block| {
                rebuild(&Stmt::While {
                    fuel_var: fv.clone(),
                    max_iters: mi,
                    cond: c.clone(),
                    body: b.clone(),
                })
            };
            if flatten_block(body, oracle, &rebuild_body)? {
                changed = true;
            }
        }
        Stmt::ForRange {
            var,
            start,
            end,
            inclusive,
            body,
        } => {
            let v = var.clone();
            let s = start.clone();
            let e = end.clone();
            let inc = *inclusive;
            let rebuild_body = |b: &Block| {
                rebuild(&Stmt::ForRange {
                    var: v.clone(),
                    start: s.clone(),
                    end: e.clone(),
                    inclusive: inc,
                    body: b.clone(),
                })
            };
            if flatten_block(body, oracle, &rebuild_body)? {
                changed = true;
            }
        }
        Stmt::Loop { inits, body } => {
            let ins = inits.clone();
            let rebuild_body = |b: &Block| {
                rebuild(&Stmt::Loop {
                    inits: ins.clone(),
                    body: b.clone(),
                })
            };
            if flatten_block(body, oracle, &rebuild_body)? {
                changed = true;
            }
        }
        Stmt::Match { scrutinee, arms } => {
            for arm_idx in 0..arms.len() {
                if oracle.exhausted() {
                    break;
                }
                let sc = scrutinee.clone();
                let arms_snap = arms.clone();
                let rebuild_arm = |b: &Block| {
                    let mut next = arms_snap.clone();
                    next[arm_idx].body = b.clone();
                    rebuild(&Stmt::Match {
                        scrutinee: sc.clone(),
                        arms: next,
                    })
                };
                if flatten_block(&mut arms[arm_idx].body, oracle, &rebuild_arm)? {
                    changed = true;
                }
            }
        }
        Stmt::Defer { body } => {
            let rebuild_body = |b: &Block| rebuild(&Stmt::Defer { body: b.clone() });
            if flatten_block(body, oracle, &rebuild_body)? {
                changed = true;
            }
        }
        Stmt::ErrDefer { body } => {
            let rebuild_body = |b: &Block| rebuild(&Stmt::ErrDefer { body: b.clone() });
            if flatten_block(body, oracle, &rebuild_body)? {
                changed = true;
            }
        }
        Stmt::Provide { layer, body } => {
            let l = layer.clone();
            let rebuild_body = |b: &Block| {
                rebuild(&Stmt::Provide {
                    layer: l.clone(),
                    body: b.clone(),
                })
            };
            if flatten_block(body, oracle, &rebuild_body)? {
                changed = true;
            }
        }
        Stmt::Scope {
            max_concurrency,
            body,
        } => {
            let mc = *max_concurrency;
            let rebuild_body = |b: &Block| {
                rebuild(&Stmt::Scope {
                    max_concurrency: mc,
                    body: b.clone(),
                })
            };
            if flatten_block(body, oracle, &rebuild_body)? {
                changed = true;
            }
        }
        _ => {}
    }
    Ok(changed)
}

// ============================================================================
// Pass 7: Expression simplification, `Let` primitive zeroing, and tail simplification
// ============================================================================

pub fn pass_simplify_exprs<P>(prog: &mut Program, oracle: &mut BudgetOracle<P>) -> Result<bool>
where
    P: FnMut(&Program) -> Result<bool>,
{
    let mut changed = false;

    // Simplify top-level `const` initializers.
    for c_idx in 0..prog.consts.len() {
        if oracle.exhausted() {
            break;
        }
        let snap = prog.clone();
        let ty = prog.consts[c_idx].ty.clone();
        let mut val = prog.consts[c_idx].value.clone();
        let rebuild = |ne: &Expr| {
            let mut cand = snap.clone();
            cand.consts[c_idx].value = ne.clone();
            cand
        };
        if simplify_typed_expr(&mut val, Some(&ty), oracle, &rebuild)? {
            prog.consts[c_idx].value = val;
            changed = true;
        }
    }

    // Simplify function bodies (plus optional contracts).
    for fn_idx in 0..prog.functions.len() {
        if oracle.exhausted() {
            break;
        }
        let ret_ty = prog.functions[fn_idx].ret_ty.clone();
        let snap = prog.clone();
        let mut body = prog.functions[fn_idx].body.clone();
        let rebuild = |nb: &Block| {
            let mut cand = snap.clone();
            cand.functions[fn_idx].body = nb.clone();
            cand
        };
        if simplify_block_exprs(&mut body, Some(&ret_ty), oracle, &rebuild)? {
            prog.functions[fn_idx].body = body;
            changed = true;
        }
    }

    // Simplify impl method bodies.
    for imp_idx in 0..prog.types.impls.len() {
        for m_idx in 0..prog.types.impls[imp_idx].methods.len() {
            if oracle.exhausted() {
                break;
            }
            let ret_ty = prog.types.impls[imp_idx].methods[m_idx].ret_ty.clone();
            let snap = prog.clone();
            let mut body = prog.types.impls[imp_idx].methods[m_idx].body.clone();
            let rebuild = |nb: &Block| {
                let mut cand = snap.clone();
                cand.types.impls[imp_idx].methods[m_idx].body = nb.clone();
                cand
            };
            if simplify_block_exprs(&mut body, Some(&ret_ty), oracle, &rebuild)? {
                prog.types.impls[imp_idx].methods[m_idx].body = body;
                changed = true;
            }
        }
    }

    // Simplify layer op bodies.
    for l_idx in 0..prog.types.layers.len() {
        for op_idx in 0..prog.types.layers[l_idx].ops.len() {
            if oracle.exhausted() {
                break;
            }
            let ret_ty = prog.types.layers[l_idx].ops[op_idx].ret_ty.clone();
            let snap = prog.clone();
            let mut body = prog.types.layers[l_idx].ops[op_idx].body.clone();
            let rebuild = |nb: &Block| {
                let mut cand = snap.clone();
                cand.types.layers[l_idx].ops[op_idx].body = nb.clone();
                cand
            };
            if simplify_block_exprs(&mut body, Some(&ret_ty), oracle, &rebuild)? {
                prog.types.layers[l_idx].ops[op_idx].body = body;
                changed = true;
            }
        }
    }

    Ok(changed)
}

fn simplify_typed_expr<P>(
    expr: &mut Expr,
    expected_ty: Option<&Ty>,
    oracle: &mut BudgetOracle<P>,
    rebuild: &dyn Fn(&Expr) -> Program,
) -> Result<bool>
where
    P: FnMut(&Program) -> Result<bool>,
{
    let mut changed = false;

    if let Some(Ty::Prim(p)) = expected_ty {
        let zero = Expr::Lit(Literal::zero_of(*p));
        if *expr != zero && !oracle.exhausted() && oracle.test(&rebuild(&zero))? {
            *expr = zero;
            return Ok(true);
        }
    }

    if !oracle.exhausted() && simplify_expr(expr, oracle, rebuild)? {
        changed = true;
    }

    Ok(changed)
}

fn simplify_bool_expr<P>(
    expr: &mut Expr,
    oracle: &mut BudgetOracle<P>,
    rebuild: &dyn Fn(&Expr) -> Program,
) -> Result<bool>
where
    P: FnMut(&Program) -> Result<bool>,
{
    if !matches!(expr, Expr::Lit(Literal::Bool(_))) {
        for b in [true, false] {
            if oracle.exhausted() {
                return Ok(false);
            }
            let lit = Expr::Lit(Literal::Bool(b));
            if oracle.test(&rebuild(&lit))? {
                *expr = lit;
                return Ok(true);
            }
        }
    }
    simplify_expr(expr, oracle, rebuild)
}

fn simplify_block_exprs<P>(
    blk: &mut Block,
    expected_tail_ty: Option<&Ty>,
    oracle: &mut BudgetOracle<P>,
    rebuild: &dyn Fn(&Block) -> Program,
) -> Result<bool>
where
    P: FnMut(&Program) -> Result<bool>,
{
    let mut changed = false;

    // Simplify block tail first (if simplifying tail disconnects earlier bindings, next round prunes them).
    if let Some(ref mut tail) = blk.tail {
        if !oracle.exhausted() {
            let stmts_snap = blk.stmts.clone();
            let rebuild_tail = |ne: &Expr| {
                rebuild(&Block {
                    stmts: stmts_snap.clone(),
                    tail: Some(Box::new(ne.clone())),
                })
            };
            if simplify_typed_expr(tail, expected_tail_ty, oracle, &rebuild_tail)? {
                changed = true;
            }
        }
    }

    for i in 0..blk.stmts.len() {
        if oracle.exhausted() {
            break;
        }
        let prefix = blk.stmts[..i].to_vec();
        let suffix = blk.stmts[i + 1..].to_vec();
        let tail_snap = blk.tail.clone();
        let rebuild_stmt = |new_stmt: &Stmt| {
            let mut stmts = Vec::with_capacity(prefix.len() + 1 + suffix.len());
            stmts.extend_from_slice(&prefix);
            stmts.push(new_stmt.clone());
            stmts.extend_from_slice(&suffix);
            rebuild(&Block {
                stmts,
                tail: tail_snap.clone(),
            })
        };
        if simplify_stmt_exprs(&mut blk.stmts[i], oracle, &rebuild_stmt)? {
            changed = true;
        }
    }

    Ok(changed)
}

fn simplify_stmt_exprs<P>(
    stmt: &mut Stmt,
    oracle: &mut BudgetOracle<P>,
    rebuild: &dyn Fn(&Stmt) -> Program,
) -> Result<bool>
where
    P: FnMut(&Program) -> Result<bool>,
{
    let mut changed = false;
    match stmt {
        Stmt::Let { name, ty, init } => {
            let n = name.clone();
            let t = ty.clone();
            let rebuild_init = |ne: &Expr| {
                rebuild(&Stmt::Let {
                    name: n.clone(),
                    ty: t.clone(),
                    init: ne.clone(),
                })
            };
            if simplify_typed_expr(init, Some(&t), oracle, &rebuild_init)? {
                changed = true;
            }
        }
        Stmt::LetTuple { names, init } => {
            let ns = names.clone();
            let rebuild_init = |ne: &Expr| {
                rebuild(&Stmt::LetTuple {
                    names: ns.clone(),
                    init: ne.clone(),
                })
            };
            if simplify_expr(init, oracle, &rebuild_init)? {
                changed = true;
            }
        }
        Stmt::Assign { place, op, value } => {
            let o = *op;
            let val_snap = value.clone();
            {
                let rebuild_p = |np: &Place| {
                    rebuild(&Stmt::Assign {
                        place: np.clone(),
                        op: o,
                        value: val_snap.clone(),
                    })
                };
                if simplify_place_exprs(place, oracle, &rebuild_p)? {
                    changed = true;
                }
            }
            if !oracle.exhausted() {
                let p_snap = place.clone();
                let rebuild_v = |nv: &Expr| {
                    rebuild(&Stmt::Assign {
                        place: p_snap.clone(),
                        op: o,
                        value: nv.clone(),
                    })
                };
                if simplify_expr(value, oracle, &rebuild_v)? {
                    changed = true;
                }
            }
        }
        Stmt::Expr(e) => {
            let rebuild_e = |ne: &Expr| rebuild(&Stmt::Expr(ne.clone()));
            if simplify_expr(e, oracle, &rebuild_e)? {
                changed = true;
            }
        }
        Stmt::If {
            emi_id,
            cond,
            then_blk,
            else_blk,
        } => {
            let emi = *emi_id;
            {
                let tb = then_blk.clone();
                let eb = else_blk.clone();
                let rebuild_c = |nc: &Expr| {
                    rebuild(&Stmt::If {
                        emi_id: emi,
                        cond: nc.clone(),
                        then_blk: tb.clone(),
                        else_blk: eb.clone(),
                    })
                };
                if simplify_bool_expr(cond, oracle, &rebuild_c)? {
                    changed = true;
                }
            }
            if !oracle.exhausted() {
                let c = cond.clone();
                let eb = else_blk.clone();
                let rebuild_tb = |nb: &Block| {
                    rebuild(&Stmt::If {
                        emi_id: emi,
                        cond: c.clone(),
                        then_blk: nb.clone(),
                        else_blk: eb.clone(),
                    })
                };
                if simplify_block_exprs(then_blk, None, oracle, &rebuild_tb)? {
                    changed = true;
                }
            }
            if !oracle.exhausted() {
                if let Some(eb) = else_blk {
                    let c = cond.clone();
                    let tb = then_blk.clone();
                    let rebuild_eb = |nb: &Block| {
                        rebuild(&Stmt::If {
                            emi_id: emi,
                            cond: c.clone(),
                            then_blk: tb.clone(),
                            else_blk: Some(nb.clone()),
                        })
                    };
                    if simplify_block_exprs(eb, None, oracle, &rebuild_eb)? {
                        changed = true;
                    }
                }
            }
        }
        Stmt::While {
            fuel_var,
            max_iters,
            cond,
            body,
        } => {
            let fv = fuel_var.clone();
            let mi = *max_iters;
            {
                let b = body.clone();
                let rebuild_c = |nc: &Expr| {
                    rebuild(&Stmt::While {
                        fuel_var: fv.clone(),
                        max_iters: mi,
                        cond: nc.clone(),
                        body: b.clone(),
                    })
                };
                if simplify_bool_expr(cond, oracle, &rebuild_c)? {
                    changed = true;
                }
            }
            if !oracle.exhausted() {
                let c = cond.clone();
                let rebuild_b = |nb: &Block| {
                    rebuild(&Stmt::While {
                        fuel_var: fv.clone(),
                        max_iters: mi,
                        cond: c.clone(),
                        body: nb.clone(),
                    })
                };
                if simplify_block_exprs(body, None, oracle, &rebuild_b)? {
                    changed = true;
                }
            }
        }
        Stmt::ForRange {
            var,
            start,
            end,
            inclusive,
            body,
        } => {
            let v = var.clone();
            let inc = *inclusive;
            {
                let e = end.clone();
                let b = body.clone();
                let rebuild_s = |ns: &Expr| {
                    rebuild(&Stmt::ForRange {
                        var: v.clone(),
                        start: ns.clone(),
                        end: e.clone(),
                        inclusive: inc,
                        body: b.clone(),
                    })
                };
                if simplify_expr(start, oracle, &rebuild_s)? {
                    changed = true;
                }
            }
            if !oracle.exhausted() {
                let s = start.clone();
                let b = body.clone();
                let rebuild_e = |ne: &Expr| {
                    rebuild(&Stmt::ForRange {
                        var: v.clone(),
                        start: s.clone(),
                        end: ne.clone(),
                        inclusive: inc,
                        body: b.clone(),
                    })
                };
                if simplify_expr(end, oracle, &rebuild_e)? {
                    changed = true;
                }
            }
            if !oracle.exhausted() {
                let s = start.clone();
                let e = end.clone();
                let rebuild_b = |nb: &Block| {
                    rebuild(&Stmt::ForRange {
                        var: v.clone(),
                        start: s.clone(),
                        end: e.clone(),
                        inclusive: inc,
                        body: nb.clone(),
                    })
                };
                if simplify_block_exprs(body, None, oracle, &rebuild_b)? {
                    changed = true;
                }
            }
        }
        Stmt::Loop { inits, body } => {
            for idx in 0..inits.len() {
                if oracle.exhausted() {
                    break;
                }
                let ty = inits[idx].1.clone();
                let inits_snap = inits.clone();
                let b_snap = body.clone();
                let rebuild_i = |ne: &Expr| {
                    let mut next = inits_snap.clone();
                    next[idx].2 = ne.clone();
                    rebuild(&Stmt::Loop {
                        inits: next,
                        body: b_snap.clone(),
                    })
                };
                if simplify_typed_expr(&mut inits[idx].2, Some(&ty), oracle, &rebuild_i)? {
                    changed = true;
                }
            }
            if !oracle.exhausted() {
                let inits_snap = inits.clone();
                let rebuild_b = |nb: &Block| {
                    rebuild(&Stmt::Loop {
                        inits: inits_snap.clone(),
                        body: nb.clone(),
                    })
                };
                if simplify_block_exprs(body, None, oracle, &rebuild_b)? {
                    changed = true;
                }
            }
        }
        Stmt::Match { scrutinee, arms } => {
            {
                let arms_snap = arms.clone();
                let rebuild_sc = |ns: &Expr| {
                    rebuild(&Stmt::Match {
                        scrutinee: ns.clone(),
                        arms: arms_snap.clone(),
                    })
                };
                if simplify_expr(scrutinee, oracle, &rebuild_sc)? {
                    changed = true;
                }
            }
            for arm_idx in 0..arms.len() {
                if oracle.exhausted() {
                    break;
                }
                if arms[arm_idx].guard.is_some() {
                    let sc = scrutinee.clone();
                    let arms_snap = arms.clone();
                    let rebuild_g = |ng: &Expr| {
                        let mut next = arms_snap.clone();
                        next[arm_idx].guard = Some(ng.clone());
                        rebuild(&Stmt::Match {
                            scrutinee: sc.clone(),
                            arms: next,
                        })
                    };
                    if let Some(ref mut g) = arms[arm_idx].guard {
                        if simplify_bool_expr(g, oracle, &rebuild_g)? {
                            changed = true;
                        }
                    }
                }
                if !oracle.exhausted() {
                    let sc = scrutinee.clone();
                    let arms_snap = arms.clone();
                    let rebuild_b = |nb: &Block| {
                        let mut next = arms_snap.clone();
                        next[arm_idx].body = nb.clone();
                        rebuild(&Stmt::Match {
                            scrutinee: sc.clone(),
                            arms: next,
                        })
                    };
                    if simplify_block_exprs(&mut arms[arm_idx].body, None, oracle, &rebuild_b)? {
                        changed = true;
                    }
                }
            }
        }
        Stmt::Defer { body } => {
            let rebuild_b = |nb: &Block| rebuild(&Stmt::Defer { body: nb.clone() });
            if simplify_block_exprs(body, None, oracle, &rebuild_b)? {
                changed = true;
            }
        }
        Stmt::ErrDefer { body } => {
            let rebuild_b = |nb: &Block| rebuild(&Stmt::ErrDefer { body: nb.clone() });
            if simplify_block_exprs(body, None, oracle, &rebuild_b)? {
                changed = true;
            }
        }
        Stmt::Provide { layer, body } => {
            let l = layer.clone();
            let rebuild_b = |nb: &Block| {
                rebuild(&Stmt::Provide {
                    layer: l.clone(),
                    body: nb.clone(),
                })
            };
            if simplify_block_exprs(body, None, oracle, &rebuild_b)? {
                changed = true;
            }
        }
        Stmt::Scope {
            max_concurrency,
            body,
        } => {
            let mc = *max_concurrency;
            let rebuild_b = |nb: &Block| {
                rebuild(&Stmt::Scope {
                    max_concurrency: mc,
                    body: nb.clone(),
                })
            };
            if simplify_block_exprs(body, None, oracle, &rebuild_b)? {
                changed = true;
            }
        }
        Stmt::Return(Some(e)) => {
            let rebuild_e = |ne: &Expr| rebuild(&Stmt::Return(Some(ne.clone())));
            if simplify_expr(e, oracle, &rebuild_e)? {
                changed = true;
            }
        }
        Stmt::Fail(e) => {
            let rebuild_e = |ne: &Expr| rebuild(&Stmt::Fail(ne.clone()));
            if simplify_expr(e, oracle, &rebuild_e)? {
                changed = true;
            }
        }
        Stmt::Break(Some(e)) => {
            let rebuild_e = |ne: &Expr| rebuild(&Stmt::Break(Some(ne.clone())));
            if simplify_expr(e, oracle, &rebuild_e)? {
                changed = true;
            }
        }
        Stmt::Continue(args) => {
            for idx in 0..args.len() {
                if oracle.exhausted() {
                    break;
                }
                let snap = args.clone();
                let rebuild_i = |ne: &Expr| {
                    let mut next = snap.clone();
                    next[idx] = ne.clone();
                    rebuild(&Stmt::Continue(next))
                };
                if simplify_expr(&mut args[idx], oracle, &rebuild_i)? {
                    changed = true;
                }
            }
        }
        Stmt::Assert(e) => {
            let rebuild_e = |ne: &Expr| rebuild(&Stmt::Assert(ne.clone()));
            if simplify_bool_expr(e, oracle, &rebuild_e)? {
                changed = true;
            }
        }
        Stmt::AssertEq { lhs, rhs } => {
            {
                let r = rhs.clone();
                let rebuild_l = |nl: &Expr| {
                    rebuild(&Stmt::AssertEq {
                        lhs: nl.clone(),
                        rhs: r.clone(),
                    })
                };
                if simplify_expr(lhs, oracle, &rebuild_l)? {
                    changed = true;
                }
            }
            if !oracle.exhausted() {
                let l = lhs.clone();
                let rebuild_r = |nr: &Expr| {
                    rebuild(&Stmt::AssertEq {
                        lhs: l.clone(),
                        rhs: nr.clone(),
                    })
                };
                if simplify_expr(rhs, oracle, &rebuild_r)? {
                    changed = true;
                }
            }
        }
        Stmt::Return(None) | Stmt::Break(None) => {}
    }
    Ok(changed)
}

fn push_unique(cands: &mut Vec<Expr>, cur: &Expr, cand: Expr) {
    if cand != *cur && !cands.contains(&cand) {
        cands.push(cand);
    }
}

/// Strictly-shrinking candidate replacements for an [`Expr`] node.
fn expr_simplifications(e: &Expr) -> Vec<Expr> {
    let mut out = Vec::new();
    match e {
        Expr::Binary(op, l, r) => match op {
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                push_unique(&mut out, e, Expr::Lit(Literal::Bool(true)));
                push_unique(&mut out, e, Expr::Lit(Literal::Bool(false)));
            }
            BinOp::LogAnd | BinOp::LogOr => {
                push_unique(&mut out, e, Expr::Lit(Literal::Bool(false)));
                push_unique(&mut out, e, Expr::Lit(Literal::Bool(true)));
                push_unique(&mut out, e, (**l).clone());
                push_unique(&mut out, e, (**r).clone());
            }
            BinOp::BitAnd
            | BinOp::BitOr
            | BinOp::BitXor
            | BinOp::Add
            | BinOp::Sub
            | BinOp::Mul
            | BinOp::Div
            | BinOp::Rem
            | BinOp::Shl
            | BinOp::Shr
            | BinOp::FAdd
            | BinOp::FSub
            | BinOp::FMul => {
                push_unique(&mut out, e, (**l).clone());
                push_unique(&mut out, e, (**r).clone());
            }
        },
        Expr::SafeMath(_, ty, l, r) | Expr::SafeFloat(_, ty, l, r) => {
            push_unique(&mut out, e, Expr::Lit(Literal::zero_of(*ty)));
            push_unique(&mut out, e, (**l).clone());
            push_unique(&mut out, e, (**r).clone());
        }
        Expr::SafeIdx { .. } => {
            push_unique(&mut out, e, Expr::Lit(Literal::U64(0)));
        }
        Expr::Unary(op, inner) => match op {
            UnOp::Not => {
                push_unique(&mut out, e, Expr::Lit(Literal::Bool(false)));
                push_unique(&mut out, e, Expr::Lit(Literal::Bool(true)));
                push_unique(&mut out, e, (**inner).clone());
            }
            UnOp::SafeNeg(ty) => {
                push_unique(&mut out, e, Expr::Lit(Literal::zero_of(*ty)));
                push_unique(&mut out, e, (**inner).clone());
            }
            UnOp::BitNot | UnOp::FloatNeg => {
                push_unique(&mut out, e, (**inner).clone());
            }
        },
        Expr::Cast { target, .. } => {
            push_unique(&mut out, e, Expr::Lit(Literal::zero_of(*target)));
        }
        Expr::IfExpr {
            then_expr,
            else_expr,
            ..
        } => {
            push_unique(&mut out, e, (**then_expr).clone());
            push_unique(&mut out, e, (**else_expr).clone());
        }
        Expr::BlockExpr(blk) => {
            if let Some(ref tail) = blk.tail {
                push_unique(&mut out, e, (**tail).clone());
            }
        }
        Expr::TryCatch {
            try_blk,
            catch_arms,
        } => {
            if let Some(ref tail) = try_blk.tail {
                push_unique(&mut out, e, (**tail).clone());
            }
            push_unique(&mut out, e, Expr::BlockExpr(try_blk.clone()));
            for arm in catch_arms {
                if pattern_is_binding_free(&arm.pat) {
                    if let Some(ref tail) = arm.body.tail {
                        push_unique(&mut out, e, (**tail).clone());
                    }
                    push_unique(&mut out, e, Expr::BlockExpr(Box::new(arm.body.clone())));
                }
            }
        }
        Expr::Coalesce { lhs, rhs } => {
            push_unique(&mut out, e, (**rhs).clone());
            if let Expr::OptionSome(inner) = &**lhs {
                push_unique(&mut out, e, (**inner).clone());
            }
        }
        Expr::HashMix(h, v) => {
            push_unique(&mut out, e, Expr::Lit(Literal::U64(0)));
            push_unique(&mut out, e, (**h).clone());
            push_unique(&mut out, e, (**v).clone());
        }
        Expr::BlackBox(ty, inner) => {
            push_unique(&mut out, e, Expr::Lit(Literal::zero_of(*ty)));
            push_unique(&mut out, e, (**inner).clone());
        }
        Expr::ScopeExpr { body, .. } | Expr::ProvideExpr { body, .. } => {
            if let Some(ref tail) = body.tail {
                push_unique(&mut out, e, (**tail).clone());
            }
            push_unique(&mut out, e, Expr::BlockExpr(body.clone()));
        }
        _ => {}
    }
    out
}

fn expr_weight(e: &Expr) -> usize {
    match e {
        Expr::Lit(_) | Expr::ConstRef(_) | Expr::OptionNone(_) => 1,
        Expr::Place(p) | Expr::MovePlace(p) => place_weight(p),
        Expr::Unary(_, inner)
        | Expr::Cast { expr: inner, .. }
        | Expr::OptionSome(inner)
        | Expr::BlackBox(_, inner)
        | Expr::SafeIdx { idx: inner, .. } => 1 + expr_weight(inner),
        Expr::Binary(_, l, r)
        | Expr::SafeMath(_, _, l, r)
        | Expr::SafeFloat(_, _, l, r)
        | Expr::Coalesce { lhs: l, rhs: r }
        | Expr::HashMix(l, r) => 1 + expr_weight(l) + expr_weight(r),
        Expr::UserCall { args, .. }
        | Expr::GenericCall { args, .. }
        | Expr::AssocCall { args, .. }
        | Expr::BuiltinCall { args, .. } => {
            1 + args.iter().map(|a| expr_weight(&a.expr)).sum::<usize>()
        }
        Expr::MethodCall { receiver, args, .. } => {
            1 + expr_weight(receiver) + args.iter().map(|a| expr_weight(&a.expr)).sum::<usize>()
        }
        Expr::StructLit { fields, rest, .. } => {
            1 + fields.iter().map(|(_, v)| expr_weight(v)).sum::<usize>()
                + rest.as_deref().map_or(0, expr_weight)
        }
        Expr::GenericStructLit { fields, .. }
        | Expr::EnumLit { fields, .. }
        | Expr::GenericEnumLit { fields, .. } => {
            1 + fields.iter().map(|(_, v)| expr_weight(v)).sum::<usize>()
        }
        Expr::TupleLit(xs) | Expr::ArrayLit(xs) | Expr::VecLit { elems: xs, .. } | Expr::All(xs) => {
            1 + xs.iter().map(expr_weight).sum::<usize>()
        }
        Expr::IfExpr {
            cond,
            then_expr,
            else_expr,
        } => 1 + expr_weight(cond) + expr_weight(then_expr) + expr_weight(else_expr),
        Expr::BlockExpr(blk) => 1 + block_weight(blk),
        Expr::TryCatch {
            try_blk,
            catch_arms,
        } => {
            2 + block_weight(try_blk)
                + catch_arms
                    .iter()
                    .map(|a| 1 + block_weight(&a.body))
                    .sum::<usize>()
        }
        Expr::Fork(blk)
        | Expr::ScopeExpr { body: blk, .. }
        | Expr::ProvideExpr { body: blk, .. }
        | Expr::Closure { body: blk, .. } => 2 + block_weight(blk),
        Expr::StrSliceView { base, lo, hi } => {
            1 + expr_weight(base) + expr_weight(lo) + expr_weight(hi)
        }
    }
}

fn place_weight(p: &Place) -> usize {
    match p {
        Place::Var(_) => 1,
        Place::Field(base, _) | Place::TupleIdx(base, _) => 1 + place_weight(base),
        Place::Index(base, idx) => 1 + place_weight(base) + expr_weight(idx),
    }
}

fn block_weight(blk: &Block) -> usize {
    blk.stmts.len() + blk.tail.as_deref().map_or(0, expr_weight)
}

fn simplify_place_exprs<P>(
    place: &mut Place,
    oracle: &mut BudgetOracle<P>,
    rebuild: &dyn Fn(&Place) -> Program,
) -> Result<bool>
where
    P: FnMut(&Program) -> Result<bool>,
{
    match place {
        Place::Var(_) => Ok(false),
        Place::Field(base, f) => {
            let fname = f.clone();
            let rebuild_b = |nb: &Place| rebuild(&Place::Field(Box::new(nb.clone()), fname.clone()));
            simplify_place_exprs(base, oracle, &rebuild_b)
        }
        Place::TupleIdx(base, idx) => {
            let i = *idx;
            let rebuild_b = |nb: &Place| rebuild(&Place::TupleIdx(Box::new(nb.clone()), i));
            simplify_place_exprs(base, oracle, &rebuild_b)
        }
        Place::Index(base, idx) => {
            let mut changed = false;
            {
                let idx_snap = idx.clone();
                let rebuild_b =
                    |nb: &Place| rebuild(&Place::Index(Box::new(nb.clone()), idx_snap.clone()));
                if simplify_place_exprs(base, oracle, &rebuild_b)? {
                    changed = true;
                }
            }
            if !oracle.exhausted() {
                let base_snap = base.clone();
                let rebuild_i =
                    |ni: &Expr| rebuild(&Place::Index(base_snap.clone(), Box::new(ni.clone())));
                if simplify_expr(idx, oracle, &rebuild_i)? {
                    changed = true;
                }
            }
            Ok(changed)
        }
    }
}

fn simplify_call_args<P>(
    args: &mut [CallArg],
    oracle: &mut BudgetOracle<P>,
    rebuild_args: &dyn Fn(&[CallArg]) -> Program,
) -> Result<bool>
where
    P: FnMut(&Program) -> Result<bool>,
{
    let mut changed = false;
    for i in 0..args.len() {
        if oracle.exhausted() {
            break;
        }
        let snap = args.to_vec();
        let rebuild_i = |ne: &Expr| {
            let mut next = snap.clone();
            next[i].expr = ne.clone();
            rebuild_args(&next)
        };
        if simplify_expr(&mut args[i].expr, oracle, &rebuild_i)? {
            changed = true;
        }
    }
    Ok(changed)
}

fn simplify_expr_slice<P>(
    exprs: &mut [Expr],
    oracle: &mut BudgetOracle<P>,
    rebuild_slice: &dyn Fn(&[Expr]) -> Program,
) -> Result<bool>
where
    P: FnMut(&Program) -> Result<bool>,
{
    let mut changed = false;
    for i in 0..exprs.len() {
        if oracle.exhausted() {
            break;
        }
        let snap = exprs.to_vec();
        let rebuild_i = |ne: &Expr| {
            let mut next = snap.clone();
            next[i] = ne.clone();
            rebuild_slice(&next)
        };
        if simplify_expr(&mut exprs[i], oracle, &rebuild_i)? {
            changed = true;
        }
    }
    Ok(changed)
}

type NamedExprsRebuild<'a> = &'a dyn Fn(&[(String, Expr)]) -> Program;

fn simplify_named_exprs<P>(
    fields: &mut [(String, Expr)],
    oracle: &mut BudgetOracle<P>,
    rebuild_fields: NamedExprsRebuild<'_>,
) -> Result<bool>
where
    P: FnMut(&Program) -> Result<bool>,
{
    let mut changed = false;
    for i in 0..fields.len() {
        if oracle.exhausted() {
            break;
        }
        let snap = fields.to_vec();
        let rebuild_i = |ne: &Expr| {
            let mut next = snap.clone();
            next[i].1 = ne.clone();
            rebuild_fields(&next)
        };
        if simplify_expr(&mut fields[i].1, oracle, &rebuild_i)? {
            changed = true;
        }
    }
    Ok(changed)
}

fn simplify_expr<P>(
    expr: &mut Expr,
    oracle: &mut BudgetOracle<P>,
    rebuild: &dyn Fn(&Expr) -> Program,
) -> Result<bool>
where
    P: FnMut(&Program) -> Result<bool>,
{
    let mut changed = false;

    // Phase 1: Repeatedly apply strictly-shrinking top-level simplifications.
    loop {
        if oracle.exhausted() {
            break;
        }
        let cur_w = expr_weight(expr);
        let cands = expr_simplifications(expr);
        let mut replaced = false;
        for cand in cands {
            if oracle.exhausted() {
                break;
            }
            if expr_weight(&cand) >= cur_w {
                continue;
            }
            if oracle.test(&rebuild(&cand))? {
                *expr = cand;
                changed = true;
                replaced = true;
                break;
            }
        }
        if !replaced {
            break;
        }
    }

    if oracle.exhausted() {
        return Ok(changed);
    }

    // Phase 2: Recurse into immediate children of the surviving expression node.
    let child_changed = match expr {
        Expr::Lit(_) | Expr::ConstRef(_) | Expr::OptionNone(_) => false,
        Expr::Place(p) => {
            let rebuild_p = |np: &Place| rebuild(&Expr::Place(np.clone()));
            simplify_place_exprs(p, oracle, &rebuild_p)?
        }
        Expr::MovePlace(p) => {
            let rebuild_p = |np: &Place| rebuild(&Expr::MovePlace(np.clone()));
            simplify_place_exprs(p, oracle, &rebuild_p)?
        }
        Expr::Unary(op, inner) => {
            let o = *op;
            let rebuild_in = |ne: &Expr| rebuild(&Expr::Unary(o, Box::new(ne.clone())));
            simplify_expr(inner, oracle, &rebuild_in)?
        }
        Expr::Binary(op, l, r) => {
            let o = *op;
            let mut c = false;
            {
                let r_snap = r.clone();
                let rebuild_l =
                    |nl: &Expr| rebuild(&Expr::Binary(o, Box::new(nl.clone()), r_snap.clone()));
                if simplify_expr(l, oracle, &rebuild_l)? {
                    c = true;
                }
            }
            if !oracle.exhausted() {
                let l_snap = l.clone();
                let rebuild_r =
                    |nr: &Expr| rebuild(&Expr::Binary(o, l_snap.clone(), Box::new(nr.clone())));
                if simplify_expr(r, oracle, &rebuild_r)? {
                    c = true;
                }
            }
            c
        }
        Expr::SafeMath(op, ty, l, r) => {
            let o = *op;
            let t = *ty;
            let mut c = false;
            {
                let r_snap = r.clone();
                let rebuild_l = |nl: &Expr| {
                    rebuild(&Expr::SafeMath(o, t, Box::new(nl.clone()), r_snap.clone()))
                };
                if simplify_expr(l, oracle, &rebuild_l)? {
                    c = true;
                }
            }
            if !oracle.exhausted() {
                let l_snap = l.clone();
                let rebuild_r = |nr: &Expr| {
                    rebuild(&Expr::SafeMath(o, t, l_snap.clone(), Box::new(nr.clone())))
                };
                if simplify_expr(r, oracle, &rebuild_r)? {
                    c = true;
                }
            }
            c
        }
        Expr::SafeFloat(op, ty, l, r) => {
            let o = *op;
            let t = *ty;
            let mut c = false;
            {
                let r_snap = r.clone();
                let rebuild_l = |nl: &Expr| {
                    rebuild(&Expr::SafeFloat(o, t, Box::new(nl.clone()), r_snap.clone()))
                };
                if simplify_expr(l, oracle, &rebuild_l)? {
                    c = true;
                }
            }
            if !oracle.exhausted() {
                let l_snap = l.clone();
                let rebuild_r = |nr: &Expr| {
                    rebuild(&Expr::SafeFloat(o, t, l_snap.clone(), Box::new(nr.clone())))
                };
                if simplify_expr(r, oracle, &rebuild_r)? {
                    c = true;
                }
            }
            c
        }
        Expr::SafeIdx { idx, len } => {
            let l = *len;
            let rebuild_i = |ni: &Expr| {
                rebuild(&Expr::SafeIdx {
                    idx: Box::new(ni.clone()),
                    len: l,
                })
            };
            simplify_expr(idx, oracle, &rebuild_i)?
        }
        Expr::Cast { expr: inner, target } => {
            let t = *target;
            let rebuild_in = |ne: &Expr| {
                rebuild(&Expr::Cast {
                    expr: Box::new(ne.clone()),
                    target: t,
                })
            };
            simplify_expr(inner, oracle, &rebuild_in)?
        }
        Expr::UserCall {
            callee,
            args,
            try_q,
        } => {
            let cal = callee.clone();
            let tq = *try_q;
            let rebuild_a = |na: &[CallArg]| {
                rebuild(&Expr::UserCall {
                    callee: cal.clone(),
                    args: na.to_vec(),
                    try_q: tq,
                })
            };
            simplify_call_args(args, oracle, &rebuild_a)?
        }
        Expr::GenericCall {
            callee,
            type_args,
            args,
            try_q,
        } => {
            let cal = callee.clone();
            let ta = type_args.clone();
            let tq = *try_q;
            let rebuild_a = |na: &[CallArg]| {
                rebuild(&Expr::GenericCall {
                    callee: cal.clone(),
                    type_args: ta.clone(),
                    args: na.to_vec(),
                    try_q: tq,
                })
            };
            simplify_call_args(args, oracle, &rebuild_a)?
        }
        Expr::AssocCall {
            ty,
            method,
            type_args,
            args,
            try_q,
        } => {
            let t = ty.clone();
            let m = method.clone();
            let ta = type_args.clone();
            let tq = *try_q;
            let rebuild_a = |na: &[CallArg]| {
                rebuild(&Expr::AssocCall {
                    ty: t.clone(),
                    method: m.clone(),
                    type_args: ta.clone(),
                    args: na.to_vec(),
                    try_q: tq,
                })
            };
            simplify_call_args(args, oracle, &rebuild_a)?
        }
        Expr::BuiltinCall {
            path,
            is_service,
            args,
            try_q,
        } => {
            let p = path.clone();
            let svc = *is_service;
            let tq = *try_q;
            let rebuild_a = |na: &[CallArg]| {
                rebuild(&Expr::BuiltinCall {
                    path: p.clone(),
                    is_service: svc,
                    args: na.to_vec(),
                    try_q: tq,
                })
            };
            simplify_call_args(args, oracle, &rebuild_a)?
        }
        Expr::MethodCall {
            receiver,
            method,
            args,
            try_q,
        } => {
            let m = method.clone();
            let tq = *try_q;
            let mut c = false;
            {
                let a_snap = args.clone();
                let rebuild_r = |nr: &Expr| {
                    rebuild(&Expr::MethodCall {
                        receiver: Box::new(nr.clone()),
                        method: m.clone(),
                        args: a_snap.clone(),
                        try_q: tq,
                    })
                };
                if simplify_expr(receiver, oracle, &rebuild_r)? {
                    c = true;
                }
            }
            if !oracle.exhausted() {
                let r_snap = receiver.clone();
                let rebuild_a = |na: &[CallArg]| {
                    rebuild(&Expr::MethodCall {
                        receiver: r_snap.clone(),
                        method: m.clone(),
                        args: na.to_vec(),
                        try_q: tq,
                    })
                };
                if simplify_call_args(args, oracle, &rebuild_a)? {
                    c = true;
                }
            }
            c
        }
        Expr::StructLit {
            struct_id,
            fields,
            rest,
        } => {
            let sid = *struct_id;
            let mut c = false;
            {
                let r_snap = rest.clone();
                let rebuild_f = |nf: &[(String, Expr)]| {
                    rebuild(&Expr::StructLit {
                        struct_id: sid,
                        fields: nf.to_vec(),
                        rest: r_snap.clone(),
                    })
                };
                if simplify_named_exprs(fields, oracle, &rebuild_f)? {
                    c = true;
                }
            }
            if !oracle.exhausted() {
                if let Some(ref mut r) = rest {
                    let f_snap = fields.clone();
                    let rebuild_r = |nr: &Expr| {
                        rebuild(&Expr::StructLit {
                            struct_id: sid,
                            fields: f_snap.clone(),
                            rest: Some(Box::new(nr.clone())),
                        })
                    };
                    if simplify_expr(r, oracle, &rebuild_r)? {
                        c = true;
                    }
                }
            }
            c
        }
        Expr::GenericStructLit {
            struct_id,
            type_args,
            fields,
        } => {
            let sid = *struct_id;
            let ta = type_args.clone();
            let rebuild_f = |nf: &[(String, Expr)]| {
                rebuild(&Expr::GenericStructLit {
                    struct_id: sid,
                    type_args: ta.clone(),
                    fields: nf.to_vec(),
                })
            };
            simplify_named_exprs(fields, oracle, &rebuild_f)?
        }
        Expr::EnumLit {
            enum_id,
            variant,
            fields,
        } => {
            let eid = *enum_id;
            let var = variant.clone();
            let rebuild_f = |nf: &[(String, Expr)]| {
                rebuild(&Expr::EnumLit {
                    enum_id: eid,
                    variant: var.clone(),
                    fields: nf.to_vec(),
                })
            };
            simplify_named_exprs(fields, oracle, &rebuild_f)?
        }
        Expr::GenericEnumLit {
            enum_id,
            type_args,
            variant,
            fields,
        } => {
            let eid = *enum_id;
            let ta = type_args.clone();
            let var = variant.clone();
            let rebuild_f = |nf: &[(String, Expr)]| {
                rebuild(&Expr::GenericEnumLit {
                    enum_id: eid,
                    type_args: ta.clone(),
                    variant: var.clone(),
                    fields: nf.to_vec(),
                })
            };
            simplify_named_exprs(fields, oracle, &rebuild_f)?
        }
        Expr::TupleLit(xs) => {
            let rebuild_xs = |nx: &[Expr]| rebuild(&Expr::TupleLit(nx.to_vec()));
            simplify_expr_slice(xs, oracle, &rebuild_xs)?
        }
        Expr::ArrayLit(xs) => {
            let rebuild_xs = |nx: &[Expr]| rebuild(&Expr::ArrayLit(nx.to_vec()));
            simplify_expr_slice(xs, oracle, &rebuild_xs)?
        }
        Expr::VecLit { elem_ty, elems } => {
            let et = elem_ty.clone();
            let rebuild_xs = |nx: &[Expr]| {
                rebuild(&Expr::VecLit {
                    elem_ty: et.clone(),
                    elems: nx.to_vec(),
                })
            };
            simplify_expr_slice(elems, oracle, &rebuild_xs)?
        }
        Expr::All(xs) => {
            let rebuild_xs = |nx: &[Expr]| rebuild(&Expr::All(nx.to_vec()));
            simplify_expr_slice(xs, oracle, &rebuild_xs)?
        }
        Expr::OptionSome(inner) => {
            let rebuild_in = |ne: &Expr| rebuild(&Expr::OptionSome(Box::new(ne.clone())));
            simplify_expr(inner, oracle, &rebuild_in)?
        }
        Expr::IfExpr {
            cond,
            then_expr,
            else_expr,
        } => {
            let mut c = false;
            {
                let t = then_expr.clone();
                let e = else_expr.clone();
                let rebuild_c = |nc: &Expr| {
                    rebuild(&Expr::IfExpr {
                        cond: Box::new(nc.clone()),
                        then_expr: t.clone(),
                        else_expr: e.clone(),
                    })
                };
                if simplify_bool_expr(cond, oracle, &rebuild_c)? {
                    c = true;
                }
            }
            if !oracle.exhausted() {
                let cd = cond.clone();
                let e = else_expr.clone();
                let rebuild_t = |nt: &Expr| {
                    rebuild(&Expr::IfExpr {
                        cond: cd.clone(),
                        then_expr: Box::new(nt.clone()),
                        else_expr: e.clone(),
                    })
                };
                if simplify_expr(then_expr, oracle, &rebuild_t)? {
                    c = true;
                }
            }
            if !oracle.exhausted() {
                let cd = cond.clone();
                let t = then_expr.clone();
                let rebuild_e = |ne: &Expr| {
                    rebuild(&Expr::IfExpr {
                        cond: cd.clone(),
                        then_expr: t.clone(),
                        else_expr: Box::new(ne.clone()),
                    })
                };
                if simplify_expr(else_expr, oracle, &rebuild_e)? {
                    c = true;
                }
            }
            c
        }
        Expr::BlockExpr(blk) => {
            let rebuild_b = |nb: &Block| rebuild(&Expr::BlockExpr(Box::new(nb.clone())));
            simplify_block_exprs(blk, None, oracle, &rebuild_b)?
        }
        Expr::TryCatch {
            try_blk,
            catch_arms,
        } => {
            let mut c = false;
            {
                let arms_snap = catch_arms.clone();
                let rebuild_tb = |nb: &Block| {
                    rebuild(&Expr::TryCatch {
                        try_blk: Box::new(nb.clone()),
                        catch_arms: arms_snap.clone(),
                    })
                };
                if simplify_block_exprs(try_blk, None, oracle, &rebuild_tb)? {
                    c = true;
                }
            }
            for arm_idx in 0..catch_arms.len() {
                if oracle.exhausted() {
                    break;
                }
                let tb = try_blk.clone();
                let arms_snap = catch_arms.clone();
                let rebuild_arm = |nb: &Block| {
                    let mut next: Vec<MatchArm> = arms_snap.clone();
                    next[arm_idx].body = nb.clone();
                    rebuild(&Expr::TryCatch {
                        try_blk: tb.clone(),
                        catch_arms: next,
                    })
                };
                if simplify_block_exprs(&mut catch_arms[arm_idx].body, None, oracle, &rebuild_arm)? {
                    c = true;
                }
            }
            c
        }
        Expr::Coalesce { lhs, rhs } => {
            let mut c = false;
            {
                let r_snap = rhs.clone();
                let rebuild_l = |nl: &Expr| {
                    rebuild(&Expr::Coalesce {
                        lhs: Box::new(nl.clone()),
                        rhs: r_snap.clone(),
                    })
                };
                if simplify_expr(lhs, oracle, &rebuild_l)? {
                    c = true;
                }
            }
            if !oracle.exhausted() {
                let l_snap = lhs.clone();
                let rebuild_r = |nr: &Expr| {
                    rebuild(&Expr::Coalesce {
                        lhs: l_snap.clone(),
                        rhs: Box::new(nr.clone()),
                    })
                };
                if simplify_expr(rhs, oracle, &rebuild_r)? {
                    c = true;
                }
            }
            c
        }
        Expr::HashMix(h, v) => {
            let mut c = false;
            {
                let v_snap = v.clone();
                let rebuild_h = |nh: &Expr| rebuild(&Expr::HashMix(Box::new(nh.clone()), v_snap.clone()));
                if simplify_expr(h, oracle, &rebuild_h)? {
                    c = true;
                }
            }
            if !oracle.exhausted() {
                let h_snap = h.clone();
                let rebuild_v = |nv: &Expr| rebuild(&Expr::HashMix(h_snap.clone(), Box::new(nv.clone())));
                if simplify_expr(v, oracle, &rebuild_v)? {
                    c = true;
                }
            }
            c
        }
        Expr::BlackBox(ty, inner) => {
            let t = *ty;
            let rebuild_in = |ne: &Expr| rebuild(&Expr::BlackBox(t, Box::new(ne.clone())));
            simplify_expr(inner, oracle, &rebuild_in)?
        }
        Expr::StrSliceView { base, lo, hi } => {
            let mut c = false;
            {
                let l = lo.clone();
                let h = hi.clone();
                let rebuild_b = |nb: &Expr| {
                    rebuild(&Expr::StrSliceView {
                        base: Box::new(nb.clone()),
                        lo: l.clone(),
                        hi: h.clone(),
                    })
                };
                if simplify_expr(base, oracle, &rebuild_b)? {
                    c = true;
                }
            }
            if !oracle.exhausted() {
                let b = base.clone();
                let h = hi.clone();
                let rebuild_l = |nl: &Expr| {
                    rebuild(&Expr::StrSliceView {
                        base: b.clone(),
                        lo: Box::new(nl.clone()),
                        hi: h.clone(),
                    })
                };
                if simplify_expr(lo, oracle, &rebuild_l)? {
                    c = true;
                }
            }
            if !oracle.exhausted() {
                let b = base.clone();
                let l = lo.clone();
                let rebuild_h = |nh: &Expr| {
                    rebuild(&Expr::StrSliceView {
                        base: b.clone(),
                        lo: l.clone(),
                        hi: Box::new(nh.clone()),
                    })
                };
                if simplify_expr(hi, oracle, &rebuild_h)? {
                    c = true;
                }
            }
            c
        }
        Expr::Fork(blk) => {
            let rebuild_b = |nb: &Block| rebuild(&Expr::Fork(Box::new(nb.clone())));
            simplify_block_exprs(blk, None, oracle, &rebuild_b)?
        }
        Expr::ScopeExpr {
            max_concurrency,
            body,
        } => {
            let mc = *max_concurrency;
            let rebuild_b = |nb: &Block| {
                rebuild(&Expr::ScopeExpr {
                    max_concurrency: mc,
                    body: Box::new(nb.clone()),
                })
            };
            simplify_block_exprs(body, None, oracle, &rebuild_b)?
        }
        Expr::ProvideExpr { layer, body } => {
            let l = layer.clone();
            let rebuild_b = |nb: &Block| {
                rebuild(&Expr::ProvideExpr {
                    layer: l.clone(),
                    body: Box::new(nb.clone()),
                })
            };
            simplify_block_exprs(body, None, oracle, &rebuild_b)?
        }
        Expr::Closure { params, body } => {
            let ps = params.clone();
            let rebuild_b = |nb: &Block| {
                rebuild(&Expr::Closure {
                    params: ps.clone(),
                    body: Box::new(nb.clone()),
                })
            };
            simplify_block_exprs(body, None, oracle, &rebuild_b)?
        }
    };

    Ok(changed || child_changed)
}

// ============================================================================
// Pass 8: Strip unnecessary attributes and contracts
// ============================================================================

pub fn pass_simplify_attrs_and_contracts<P>(
    prog: &mut Program,
    oracle: &mut BudgetOracle<P>,
) -> Result<bool>
where
    P: FnMut(&Program) -> Result<bool>,
{
    if oracle.exhausted() {
        return Ok(false);
    }

    let strippable_count: usize = prog
        .types
        .structs
        .iter()
        .map(|s| usize::from(s.repr_c) + usize::from(s.align.is_some()))
        .sum::<usize>()
        + prog
            .functions
            .iter()
            .map(|f| {
                usize::from(f.attrs.inline)
                    + usize::from(f.attrs.overflow_wrap)
                    + usize::from(f.requires.is_some())
                    + usize::from(f.ensures.is_some())
            })
            .sum::<usize>();

    if strippable_count == 0 {
        return Ok(false);
    }

    // Fast path: if >= 2 strippable items exist, try stripping ALL at once in 1 oracle call.
    if strippable_count >= 2 {
        let mut batch = prog.clone();
        for s in &mut batch.types.structs {
            s.repr_c = false;
            s.align = None;
        }
        for f in &mut batch.functions {
            f.attrs.inline = false;
            f.attrs.overflow_wrap = false;
            f.requires = None;
            f.ensures = None;
        }
        if oracle.test(&batch)? {
            *prog = batch;
            return Ok(true);
        }
    }

    let mut changed = false;

    for i in 0..prog.types.structs.len() {
        if oracle.exhausted() {
            break;
        }
        if prog.types.structs[i].repr_c {
            let mut cand = prog.clone();
            cand.types.structs[i].repr_c = false;
            if oracle.test(&cand)? {
                prog.types.structs[i].repr_c = false;
                changed = true;
            }
        }
        if !oracle.exhausted() && prog.types.structs[i].align.is_some() {
            let mut cand = prog.clone();
            cand.types.structs[i].align = None;
            if oracle.test(&cand)? {
                prog.types.structs[i].align = None;
                changed = true;
            }
        }
    }

    for i in 0..prog.functions.len() {
        if oracle.exhausted() {
            break;
        }
        if prog.functions[i].attrs.inline {
            let mut cand = prog.clone();
            cand.functions[i].attrs.inline = false;
            if oracle.test(&cand)? {
                prog.functions[i].attrs.inline = false;
                changed = true;
            }
        }
        if !oracle.exhausted() && prog.functions[i].attrs.overflow_wrap {
            let mut cand = prog.clone();
            cand.functions[i].attrs.overflow_wrap = false;
            if oracle.test(&cand)? {
                prog.functions[i].attrs.overflow_wrap = false;
                changed = true;
            }
        }
        if !oracle.exhausted() && prog.functions[i].requires.is_some() {
            let mut cand = prog.clone();
            cand.functions[i].requires = None;
            if oracle.test(&cand)? {
                prog.functions[i].requires = None;
                changed = true;
            }
        }
        if !oracle.exhausted() && prog.functions[i].ensures.is_some() {
            let mut cand = prog.clone();
            cand.functions[i].ensures = None;
            if oracle.test(&cand)? {
                prog.functions[i].ensures = None;
                changed = true;
            }
        }
    }

    Ok(changed)
}

// ============================================================================
// Pass 9: Prune `services`, `layers`, and `extra_decls`
// ============================================================================

pub fn pass_prune_services_and_extras<P>(
    prog: &mut Program,
    oracle: &mut BudgetOracle<P>,
) -> Result<bool>
where
    P: FnMut(&Program) -> Result<bool>,
{
    let mut changed = false;

    // Step 9a: Co-prune `services` together with layers bound to removed services,
    // breaking the mutual `service ... default Layer` <-> `layer Layer: Service` cycle.
    if !prog.types.services.is_empty() && !oracle.exhausted() {
        let orig_svcs = prog.types.services.clone();
        let all_svc_names: BTreeSet<String> =
            orig_svcs.iter().map(|s| s.name.clone()).collect();
        let snap = prog.clone();
        let reduced_svcs = ddmin_vec(&orig_svcs, oracle, |sub| {
            let kept_names: BTreeSet<&str> = sub.iter().map(|s| s.name.as_str()).collect();
            let mut cand = snap.clone();
            cand.types.services = sub.to_vec();
            cand.types.layers = snap
                .types
                .layers
                .iter()
                .filter(|l| {
                    !all_svc_names.contains(&l.service_name)
                        || kept_names.contains(l.service_name.as_str())
                })
                .cloned()
                .collect();
            cand
        })?;
        if reduced_svcs.len() < prog.types.services.len() {
            let kept_names: BTreeSet<String> =
                reduced_svcs.iter().map(|s| s.name.clone()).collect();
            prog.types.services = reduced_svcs;
            prog.types.layers.retain(|l| {
                !all_svc_names.contains(&l.service_name) || kept_names.contains(&l.service_name)
            });
            changed = true;
        }
    }

    // Step 9b: Prune non-essential override/standalone layers independently.
    if !prog.types.layers.is_empty() && !oracle.exhausted() {
        let orig_layers = prog.types.layers.clone();
        let snap = prog.clone();
        let reduced_layers = ddmin_vec(&orig_layers, oracle, |sub| {
            let mut cand = snap.clone();
            cand.types.layers = sub.to_vec();
            cand
        })?;
        if reduced_layers.len() < prog.types.layers.len() {
            prog.types.layers = reduced_layers;
            changed = true;
        }
    }

    // Step 9c: Prune raw `extra_decls`.
    if !prog.extra_decls.is_empty() && !oracle.exhausted() {
        let orig_extras = prog.extra_decls.clone();
        let snap = prog.clone();
        let reduced_extras = ddmin_vec(&orig_extras, oracle, |sub| {
            let mut cand = snap.clone();
            cand.extra_decls = sub.to_vec();
            cand
        })?;
        if reduced_extras.len() < prog.extra_decls.len() {
            prog.extra_decls = reduced_extras;
            changed = true;
        }
    }

    Ok(changed)
}
