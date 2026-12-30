//! True Profiled EMI (Equivalence Modulo Inputs, Le et al. PLDI 2014) Engine for BloodSmith.
//!
//! Operates natively on `bs_ast::Program`:
//! 1. `instrument_for_emi_probe(&Program)` threads a `mut bs_emi_hits: u64` bitmask across
//!    `case_main` and non-const helper functions, recording which `if`/`else` branches execute.
//! 2. Running the probe once in Blood's VM yields the exact runtime execution bitmask `hits: u64`.
//! 3. `mutate_emi_variant(&Program, hits, variant_seed)` applies Orion (delete), Athena (insert
//!    live-variable-mutating AST blocks, loops, defers, matches inside proven-dead branches),
//!    and Hermes (opaque always-true control-flow splitting around live statements) mutations.
//! 4. Original and all EMI variants MUST compute the exact same 64-bit checksum across all
//!    backends (`vm`, `llvm-dev`, `llvm-rel`, `x64`).

use bs_ast::{
    AssignOp, BinOp, Block, CallArg, Expr, Literal, MatchArm, Param, ParamMode, Pattern, Place,
    PrimTy, Program, SafeOp, Stmt, Ty,
};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

const EMI_VAR: &str = "bs_emi_hits";
const MAX_EMI_SLOTS: usize = 32; // 32 `if`s = 64 half-branches (then + else) in one u64 mask.

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EmiMutationStats {
    pub profiled_if_stmts: usize,
    pub dead_branches_found: usize,
    pub branches_pruned: usize,
    pub branches_augmented: usize,
    pub live_stmts_wrapped: usize,
}

/// Produce a profiled probe version of `orig` that returns a 64-bit branch-execution bitmask.
///
/// Bit `2 * slot` = `then` branch of the `slot`-th `Stmt::If { emi_id: Some(_), .. }` executed.
/// Bit `2 * slot + 1` = `else` branch executed.
pub fn instrument_for_emi_probe(orig: &Program) -> (Program, usize) {
    let mut probe = orig.clone();
    // Const parity checks aren't needed during branch profiling.
    probe.const_checks.clear();

    // Identify non-const, non-entry helper functions eligible for `mut bs_emi_hits: u64` threading.
    let const_fns: BTreeSet<String> = probe
        .functions
        .iter()
        .filter(|f| f.is_const_eligible || f.name == "const_kernel")
        .map(|f| f.name.clone())
        .collect();
    // Thread `mut bs_emi_hits: u64` parameter into every non-const, non-generic helper.
    let threaded_fns: BTreeSet<String> = probe
        .functions
        .iter()
        .filter(|f| f.name != probe.entry_fn && !const_fns.contains(&f.name) && f.type_params.is_empty())
        .map(|f| f.name.clone())
        .collect();

    // Thread `mut bs_emi_hits: u64` parameter into every non-const helper.
    for f in &mut probe.functions {
        if threaded_fns.contains(&f.name) {
            f.params.push(Param {
                name: EMI_VAR.to_string(),
                ty: Ty::u64(),
                mode: ParamMode::Mut,
            });
            // Strip `requires`/`ensures` on probe if any might interfere? No, they only read original params.
        }
    }

    let mut next_slot: usize = 0;

    // Instrument non-const helper bodies + rewrite calls to threaded helpers.
    for f in &mut probe.functions {
        if threaded_fns.contains(&f.name) {
            instrument_block(&mut f.body, &threaded_fns, &mut next_slot);
        }
    }

    // Instrument `case_main`: declare `let bs_emi_hits: u64 = 0u64`, instrument its body,
    // and return `bs_emi_hits` as the final u64 value!
    let entry_name = probe.entry_fn.clone();
    if let Some(entry) = probe.functions.iter_mut().find(|f| f.name == entry_name) {
        instrument_block(&mut entry.body, &threaded_fns, &mut next_slot);
        entry.body.stmts.insert(
            0,
            Stmt::Let {
                name: EMI_VAR.to_string(),
                ty: Ty::u64(),
                init: Expr::Lit(Literal::U64(0)),
            },
        );
        entry.body.tail = Some(Box::new(Expr::Place(Place::var(EMI_VAR))));
    }

    (probe, next_slot)
}

fn make_hit_stmt(bit: usize) -> Stmt {
    let mask = 1u64 << (bit as u32);
    Stmt::Assign {
        place: Place::var(EMI_VAR),
        op: AssignOp::BitOrAssign,
        value: Expr::Lit(Literal::U64(mask)),
    }
}

fn instrument_block(blk: &mut Block, threaded: &BTreeSet<String>, next_slot: &mut usize) {
    for st in &mut blk.stmts {
        instrument_stmt(st, threaded, next_slot);
    }
    if let Some(ref mut tail) = blk.tail {
        instrument_expr(tail, threaded, next_slot);
    }
}

fn instrument_stmt(st: &mut Stmt, threaded: &BTreeSet<String>, next_slot: &mut usize) {
    match st {
        Stmt::Let { init, .. }
        | Stmt::LetTuple { init, .. }
        | Stmt::Assign { value: init, .. }
        | Stmt::Expr(init) => {
            instrument_expr(init, threaded, next_slot);
        }
        Stmt::If {
            emi_id,
            cond,
            then_blk,
            else_blk,
        } => {
            instrument_expr(cond, threaded, next_slot);
            let slot_opt = if emi_id.is_some() && *next_slot < MAX_EMI_SLOTS {
                let s = *next_slot;
                *next_slot += 1;
                Some(s)
            } else {
                None
            };
            instrument_block(then_blk, threaded, next_slot);
            if let Some(ref mut eb) = else_blk {
                instrument_block(eb, threaded, next_slot);
            }
            if let Some(slot) = slot_opt {
                then_blk.stmts.insert(0, make_hit_stmt(slot * 2));
                match else_blk {
                    Some(eb) => eb.stmts.insert(0, make_hit_stmt(slot * 2 + 1)),
                    None => {
                        *else_blk = Some(Block::from_stmts(vec![make_hit_stmt(slot * 2 + 1)]));
                    }
                }
            }
        }
        Stmt::While { cond, body, .. } => {
            instrument_expr(cond, threaded, next_slot);
            instrument_block(body, threaded, next_slot);
        }
        Stmt::ForRange {
            start, end, body, ..
        } => {
            instrument_expr(start, threaded, next_slot);
            instrument_expr(end, threaded, next_slot);
            instrument_block(body, threaded, next_slot);
        }
        Stmt::Loop { inits, body } => {
            for (_, _, e) in inits {
                instrument_expr(e, threaded, next_slot);
            }
            instrument_block(body, threaded, next_slot);
        }
        Stmt::Match { scrutinee, arms } => {
            instrument_expr(scrutinee, threaded, next_slot);
            for a in arms {
                if let Some(ref mut g) = a.guard {
                    instrument_expr(g, threaded, next_slot);
                }
                instrument_block(&mut a.body, threaded, next_slot);
            }
        }
        Stmt::Defer { body }
        | Stmt::ErrDefer { body }
        | Stmt::Provide { body, .. }
        | Stmt::Scope { body, .. } => {
            instrument_block(body, threaded, next_slot);
        }
        Stmt::Return(opt) | Stmt::Break(opt) => {
            if let Some(e) = opt {
                instrument_expr(e, threaded, next_slot);
            }
        }
        Stmt::Fail(e) | Stmt::Assert(e) => instrument_expr(e, threaded, next_slot),
        Stmt::AssertEq { lhs, rhs } => {
            instrument_expr(lhs, threaded, next_slot);
            instrument_expr(rhs, threaded, next_slot);
        }
        Stmt::Continue(args) => {
            for e in args {
                instrument_expr(e, threaded, next_slot);
            }
        }
    }
}

fn instrument_expr(e: &mut Expr, threaded: &BTreeSet<String>, next_slot: &mut usize) {
    match e {
        Expr::UserCall { callee, args, .. } => {
            for a in args.iter_mut() {
                instrument_expr(&mut a.expr, threaded, next_slot);
            }
            if threaded.contains(callee) {
                args.push(CallArg::by_mut(Expr::Place(Place::var(EMI_VAR))));
            }
        }
        Expr::GenericCall { args, .. } | Expr::AssocCall { args, .. } => {
            for a in args.iter_mut() {
                instrument_expr(&mut a.expr, threaded, next_slot);
            }
        }
        Expr::BuiltinCall { args, .. } => {
            for a in args {
                instrument_expr(&mut a.expr, threaded, next_slot);
            }
        }
        Expr::MethodCall { receiver, args, .. } => {
            instrument_expr(receiver, threaded, next_slot);
            for a in args {
                instrument_expr(&mut a.expr, threaded, next_slot);
            }
        }
        Expr::Unary(_, inner)
        | Expr::Cast { expr: inner, .. }
        | Expr::OptionSome(inner)
        | Expr::BlackBox(_, inner)
        | Expr::SafeIdx { idx: inner, .. } => instrument_expr(inner, threaded, next_slot),
        Expr::Binary(_, l, r)
        | Expr::SafeMath(_, _, l, r)
        | Expr::SafeFloat(_, _, l, r)
        | Expr::Coalesce { lhs: l, rhs: r }
        | Expr::HashMix(l, r) => {
            instrument_expr(l, threaded, next_slot);
            instrument_expr(r, threaded, next_slot);
        }
        Expr::StructLit { fields, rest, .. } => {
            for (_, v) in fields {
                instrument_expr(v, threaded, next_slot);
            }
            if let Some(r) = rest {
                instrument_expr(r, threaded, next_slot);
            }
        }
        Expr::EnumLit { fields, .. }
        | Expr::GenericStructLit { fields, .. }
        | Expr::GenericEnumLit { fields, .. } => {
            for (_, v) in fields {
                instrument_expr(v, threaded, next_slot);
            }
        }
        Expr::TupleLit(xs) | Expr::ArrayLit(xs) | Expr::VecLit { elems: xs, .. } => {
            for x in xs {
                instrument_expr(x, threaded, next_slot);
            }
        }
        Expr::IfExpr {
            cond,
            then_expr,
            else_expr,
        } => {
            instrument_expr(cond, threaded, next_slot);
            instrument_expr(then_expr, threaded, next_slot);
            instrument_expr(else_expr, threaded, next_slot);
        }
        Expr::BlockExpr(blk)
        | Expr::Fork(blk)
        | Expr::ScopeExpr { body: blk, .. }
        | Expr::ProvideExpr { body: blk, .. }
        | Expr::Closure { body: blk, .. } => instrument_block(blk, threaded, next_slot),
        Expr::All(xs) => {
            for x in xs {
                instrument_expr(x, threaded, next_slot);
            }
        }
        Expr::MovePlace(_) => {}
        Expr::TryCatch {
            try_blk,
            catch_arms,
        } => {
            instrument_block(try_blk, threaded, next_slot);
            for a in catch_arms {
                instrument_block(&mut a.body, threaded, next_slot);
            }
        }
        Expr::StrSliceView { base, lo, hi } => {
            instrument_expr(base, threaded, next_slot);
            instrument_expr(lo, threaded, next_slot);
            instrument_expr(hi, threaded, next_slot);
        }
        Expr::Lit(_) | Expr::Place(_) | Expr::OptionNone(_) | Expr::ConstRef(_) => {}
    }
}

/// Apply Orion (delete), Athena (dead-branch AST injection mutating live outer vars), and Hermes
/// (always-true opaque live wrapping) mutations to produce a semantically equivalent EMI variant.
pub fn mutate_emi_variant(
    orig: &Program,
    hits: u64,
    variant_seed: u64,
) -> (Program, EmiMutationStats) {
    let mut rng = ChaCha8Rng::seed_from_u64(variant_seed ^ 0xE110_CAFE_BABE_1337u64);
    let mut prog = orig.clone();
    prog.campaign = "emi".to_string();
    prog.tags.push(format!("emi-v{variant_seed}"));

    let const_fns: BTreeSet<String> = prog
        .functions
        .iter()
        .filter(|f| f.is_const_eligible || f.name == "const_kernel")
        .map(|f| f.name.clone())
        .collect();
    let entry_name = prog.entry_fn.clone();

    let mut stats = EmiMutationStats::default();
    let mut next_slot: usize = 0;
    let mut next_tmp: u32 = 0;

    // Walk in the EXACT same function & statement order as `instrument_for_emi_probe`!
    for f in &mut prog.functions {
        if f.name == entry_name || const_fns.contains(&f.name) || !f.type_params.is_empty() {
            continue;
        }
        let mut live_ints: Vec<(String, PrimTy, bool)> = f
            .params
            .iter()
            .filter_map(|p| {
                p.ty.prim_int()
                    .map(|pr| (p.name.clone(), pr, p.mode == ParamMode::Mut))
            })
            .collect();
        mutate_block(
            &mut f.body,
            &mut live_ints,
            hits,
            &mut next_slot,
            &mut next_tmp,
            &mut rng,
            &mut stats,
            false,
        );
    }

    if let Some(entry) = prog.functions.iter_mut().find(|f| f.name == entry_name) {
        let mut live_ints: Vec<(String, PrimTy, bool)> = Vec::new();
        mutate_block(
            &mut entry.body,
            &mut live_ints,
            hits,
            &mut next_slot,
            &mut next_tmp,
            &mut rng,
            &mut stats,
            true,
        );
    }

    stats.profiled_if_stmts = next_slot;
    (prog, stats)
}

#[allow(clippy::too_many_arguments)]
fn mutate_block(
    blk: &mut Block,
    live_ints: &mut Vec<(String, PrimTy, bool)>,
    hits: u64,
    next_slot: &mut usize,
    next_tmp: &mut u32,
    rng: &mut ChaCha8Rng,
    stats: &mut EmiMutationStats,
    allow_live_wrap: bool,
) {
    let saved_len = live_ints.len();
    for st in &mut blk.stmts {
        // Track mutable int locals declared before subsequent `if` statements so dead-branch
        // Athena mutations can legally read AND mutate real live outer variables!
        if let Stmt::Let { name, ty, .. } = st {
            if let Some(p) = ty.prim_int() {
                live_ints.push((name.clone(), p, true));
            }
        }
        mutate_stmt(st, live_ints, hits, next_slot, next_tmp, rng, stats);
    }

    // Hermes live-wrapping: wrap a few top-level non-decl assignment statements in an opaque
    // always-true runtime predicate (`std.u64.black_box(1u64) == 1u64`) to perturb CFG/SSA!
    if allow_live_wrap && !blk.stmts.is_empty() {
        for st in &mut blk.stmts {
            if matches!(st, Stmt::Assign { .. }) && rng.gen_bool(0.18) {
                let inner = st.clone();
                let k = rng.gen_range(1u64..1000);
                let opaque_true = Expr::Binary(
                    BinOp::Eq,
                    Box::new(Expr::BlackBox(PrimTy::U64, Box::new(Expr::Lit(Literal::U64(k))))),
                    Box::new(Expr::Lit(Literal::U64(k))),
                );
                // Also synthesize an always-dead else branch perturbing a live int!
                let else_stmts = synthesize_dead_stmts(live_ints, next_tmp, rng);
                *st = Stmt::If {
                    emi_id: None,
                    cond: opaque_true,
                    then_blk: Block::from_stmts(vec![inner]),
                    else_blk: if else_stmts.is_empty() {
                        None
                    } else {
                        Some(Block::from_stmts(else_stmts))
                    },
                };
                stats.live_stmts_wrapped += 1;
            }
        }
    }

    live_ints.truncate(saved_len);
}

fn mutate_stmt(
    st: &mut Stmt,
    live_ints: &mut Vec<(String, PrimTy, bool)>,
    hits: u64,
    next_slot: &mut usize,
    next_tmp: &mut u32,
    rng: &mut ChaCha8Rng,
    stats: &mut EmiMutationStats,
) {
    match st {
        Stmt::If {
            emi_id,
            then_blk,
            else_blk,
            ..
        } => {
            let slot_opt = if emi_id.is_some() && *next_slot < MAX_EMI_SLOTS {
                let s = *next_slot;
                *next_slot += 1;
                Some(s)
            } else {
                None
            };
            // Recurse first to keep exact pre-order slot numbering matching `instrument_stmt`!
            mutate_block(then_blk, live_ints, hits, next_slot, next_tmp, rng, stats, false);
            if let Some(ref mut eb) = else_blk {
                mutate_block(eb, live_ints, hits, next_slot, next_tmp, rng, stats, false);
            }
            if let Some(slot) = slot_opt {
                let then_dead = (hits & (1u64 << ((slot * 2) as u32))) == 0;
                let else_dead = (hits & (1u64 << ((slot * 2 + 1) as u32))) == 0;
                if then_dead {
                    stats.dead_branches_found += 1;
                    apply_dead_branch_mutation(then_blk, live_ints, next_tmp, rng, stats);
                }
                if else_dead {
                    stats.dead_branches_found += 1;
                    match else_blk {
                        Some(eb) => {
                            apply_dead_branch_mutation(eb, live_ints, next_tmp, rng, stats);
                        }
                        None => {
                            let injected = synthesize_dead_stmts(live_ints, next_tmp, rng);
                            if !injected.is_empty() {
                                *else_blk = Some(Block::from_stmts(injected));
                                stats.branches_augmented += 1;
                            }
                        }
                    }
                }
            }
        }
        Stmt::While { body, .. }
        | Stmt::ForRange { body, .. }
        | Stmt::Loop { body, .. }
        | Stmt::Defer { body }
        | Stmt::ErrDefer { body }
        | Stmt::Scope { body, .. } => {
            mutate_block(body, live_ints, hits, next_slot, next_tmp, rng, stats, false);
        }
        Stmt::Provide { body, .. } => {
            mutate_block(body, live_ints, hits, next_slot, next_tmp, rng, stats, true);
        }
        Stmt::Match { arms, .. } => {
            for a in arms {
                mutate_block(&mut a.body, live_ints, hits, next_slot, next_tmp, rng, stats, false);
            }
        }
        Stmt::Let { init, .. }
        | Stmt::LetTuple { init, .. }
        | Stmt::Assign { value: init, .. }
        | Stmt::Expr(init) => {
            mutate_expr_blocks(init, live_ints, hits, next_slot, next_tmp, rng, stats);
        }
        _ => {}
    }
}

fn mutate_expr_blocks(
    e: &mut Expr,
    live_ints: &mut Vec<(String, PrimTy, bool)>,
    hits: u64,
    next_slot: &mut usize,
    next_tmp: &mut u32,
    rng: &mut ChaCha8Rng,
    stats: &mut EmiMutationStats,
) {
    match e {
        Expr::BlockExpr(blk) => {
            mutate_block(blk, live_ints, hits, next_slot, next_tmp, rng, stats, false);
        }
        Expr::TryCatch {
            try_blk,
            catch_arms,
        } => {
            mutate_block(try_blk, live_ints, hits, next_slot, next_tmp, rng, stats, false);
            for a in catch_arms {
                mutate_block(&mut a.body, live_ints, hits, next_slot, next_tmp, rng, stats, false);
            }
        }
        _ => {}
    }
}

fn apply_dead_branch_mutation(
    blk: &mut Block,
    live_ints: &[(String, PrimTy, bool)],
    next_tmp: &mut u32,
    rng: &mut ChaCha8Rng,
    stats: &mut EmiMutationStats,
) {
    let roll = rng.gen_range(0..100);
    if roll < 35 && !blk.stmts.is_empty() {
        // Orion: prune random dead statements (never drop a `let` still referenced later in same block
        // -> safest & cleanest Orion prune removes a random suffix or clears the whole dead block!).
        let keep = rng.gen_range(0..blk.stmts.len());
        blk.stmts.truncate(keep);
        stats.branches_pruned += 1;
    } else {
        // Athena: inject complex live-variable-perturbing statements (loops, defers, matches, SafeMath)!
        let extra = synthesize_dead_stmts(live_ints, next_tmp, rng);
        if !extra.is_empty() {
            blk.stmts.extend(extra);
            stats.branches_augmented += 1;
        }
    }
}

/// Synthesize valid, type-checked, ownership-safe Blood statements for a proven-dead block
/// that read and write live outer integer variables (creating real SSA/phi/liveness pressure!).
fn synthesize_dead_stmts(
    live_ints: &[(String, PrimTy, bool)],
    next_tmp: &mut u32,
    rng: &mut ChaCha8Rng,
) -> Vec<Stmt> {
    let mutables: Vec<(String, PrimTy)> = live_ints
        .iter()
        .filter(|(_, _, is_mut)| *is_mut)
        .map(|(n, p, _)| (n.clone(), *p))
        .collect();
    if mutables.is_empty() {
        return Vec::new();
    }

    let mut out = Vec::new();
    let (vname, prim) = mutables[rng.gen_range(0..mutables.len())].clone();
    let tid = *next_tmp;
    *next_tmp += 1;
    let tmp_name = format!("emi_t_{tid}");

    // 1. Fresh local derived via SafeMath from a live outer variable
    let op = match rng.gen_range(0..5) {
        0 => SafeOp::Add,
        1 => SafeOp::Sub,
        2 => SafeOp::Mul,
        3 => SafeOp::Shl,
        _ => SafeOp::Shr,
    };
    let lit = small_const(prim, rng.gen_range(1..17));
    out.push(Stmt::Let {
        name: tmp_name.clone(),
        ty: Ty::Prim(prim),
        init: Expr::SafeMath(
            op,
            prim,
            Box::new(Expr::Place(Place::var(&vname))),
            Box::new(lit.clone()),
        ),
    });

    // 2. Choose an aggressive CFG pattern inside the dead branch!
    match rng.gen_range(0..4) {
        0 => {
            // Mutate live outer var inside a dead fuel-bounded `while` loop (forces loop phi nodes!).
            let fv = format!("emi_wf_{tid}");
            out.push(Stmt::While {
                fuel_var: fv,
                max_iters: rng.gen_range(2..=5),
                cond: Expr::Binary(
                    BinOp::Ne,
                    Box::new(Expr::Place(Place::var(&vname))),
                    Box::new(Expr::Place(Place::var(&tmp_name))),
                ),
                body: Block::from_stmts(vec![Stmt::Assign {
                    place: Place::var(&vname),
                    op: AssignOp::Assign,
                    value: Expr::SafeMath(
                        SafeOp::Add,
                        prim,
                        Box::new(Expr::Place(Place::var(&vname))),
                        Box::new(Expr::Place(Place::var(&tmp_name))),
                    ),
                }]),
            });
        }
        1 => {
            // Dead `defer` mutating the live outer variable (stresses drop/defer CFG lowering!).
            out.push(Stmt::Defer {
                body: Block::from_stmts(vec![Stmt::Assign {
                    place: Place::var(&vname),
                    op: AssignOp::BitXorAssign,
                    value: Expr::Place(Place::var(&tmp_name)),
                }]),
            });
            out.push(Stmt::Assign {
                place: Place::var(&vname),
                op: AssignOp::Assign,
                value: Expr::SafeMath(
                    SafeOp::Sub,
                    prim,
                    Box::new(Expr::Place(Place::var(&tmp_name))),
                    Box::new(lit),
                ),
            });
        }
        2 => {
            // Dead `for` loop with nested `match` mutating live outer variable!
            let iv = format!("emi_fi_{tid}");
            out.push(Stmt::ForRange {
                var: iv.clone(),
                start: Expr::Lit(Literal::U64(0)),
                end: Expr::Lit(Literal::U64(4)),
                inclusive: false,
                body: Block::from_stmts(vec![Stmt::Match {
                    scrutinee: Expr::Binary(
                        BinOp::BitAnd,
                        Box::new(Expr::Place(Place::var(&iv))),
                        Box::new(Expr::Lit(Literal::U64(1))),
                    ),
                    arms: vec![
                        MatchArm {
                            pat: Pattern::IntLit(0, PrimTy::U64),
                            guard: None,
                            body: Block::from_stmts(vec![Stmt::Assign {
                                place: Place::var(&vname),
                                op: AssignOp::BitXorAssign,
                                value: Expr::Place(Place::var(&tmp_name)),
                            }]),
                        },
                        MatchArm {
                            pat: Pattern::Wild,
                            guard: None,
                            body: Block::from_stmts(vec![Stmt::Assign {
                                place: Place::var(&vname),
                                op: AssignOp::Assign,
                                value: Expr::SafeMath(
                                    SafeOp::Mul,
                                    prim,
                                    Box::new(Expr::Place(Place::var(&vname))),
                                    Box::new(small_const(prim, 3)),
                                ),
                            }]),
                        },
                    ],
                }]),
            });
        }
        _ => {
            // Direct live-var overwrite inside dead branch (stresses dead-store / GVN / SSA merge).
            out.push(Stmt::Assign {
                place: Place::var(&vname),
                op: AssignOp::Assign,
                value: Expr::SafeMath(
                    SafeOp::Add,
                    prim,
                    Box::new(Expr::Place(Place::var(&tmp_name))),
                    Box::new(lit),
                ),
            });
        }
    }

    out
}

fn small_const(p: PrimTy, v: i64) -> Expr {
    match p {
        PrimTy::I8 => Expr::Lit(Literal::I8(v as i8)),
        PrimTy::I16 => Expr::Lit(Literal::I16(v as i16)),
        PrimTy::I32 => Expr::Lit(Literal::I32(v as i32)),
        PrimTy::I64 => Expr::Lit(Literal::I64(v)),
        PrimTy::U8 => Expr::Lit(Literal::U8(v as u8)),
        PrimTy::U16 => Expr::Lit(Literal::U16(v as u16)),
        PrimTy::U32 => Expr::Lit(Literal::U32(v as u32)),
        PrimTy::U64 => Expr::Lit(Literal::U64(v as u64)),
        _ => Expr::Lit(Literal::U64(v as u64)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csmith_ast::generate_csmith_program;
    use crate::ctx::GenConfig;

    #[test]
    fn emi_probe_and_mutation_preserve_valid_ast_structure() {
        let orig = generate_csmith_program(7, &GenConfig::default());
        let (probe, slots) = instrument_for_emi_probe(&orig);
        assert!(slots > 0, "expected profiled if-statements");
        assert!(probe.render_standalone().contains("bs_emi_hits"));

        // Pretend half the branches were dead (hits = 0x5555_5555_5555_5555).
        let (mutated, st) = mutate_emi_variant(&orig, 0x5555_5555_5555_5555u64, 99);
        assert!(st.dead_branches_found > 0);
        assert!(st.branches_pruned + st.branches_augmented + st.live_stmts_wrapped > 0);
        assert!(mutated.render_standalone().contains("fn case_0() -> u64"));
    }
}
