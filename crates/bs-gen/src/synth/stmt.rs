//! Recursive, CFG-depth-bounded Blood statement synthesizer (EMI path guards, loops, match with
//! guards, defer/errdefer, provide/Arena, try/catch, Box/view/disjoint sibling mutation, SIMD,
//! higher-order closures, and structured concurrency).

use crate::synth::config::{SynthConfig, SynthProfile};
use crate::synth::env::{BindingState, Env, Interval};
use crate::synth::expr::{mix_into, ExprSynth, FnKind, FnSigInfo};
use crate::synth::type_graph::{int_lit, ty_max_align, TypeGraph};
use bs_ast::{
    AssignOp, BinOp, Block, CallArg, Expr, Literal, MatchArm, ParamMode, Pattern, Place, PrimTy,
    Stmt, Ty, ALL_INT_TYS,
};
use rand::Rng;
use rand_chacha::ChaCha8Rng;

/// Recursive Blood statement synthesizer.
pub struct StmtSynth<'a> {
    pub tg: &'a TypeGraph,
    pub cfg: &'a SynthConfig,
    pub fns: &'a [FnSigInfo],
    pub consts: &'a [(String, Ty, Option<Interval>)],
    pub rng: &'a mut ChaCha8Rng,
}

impl<'a> StmtSynth<'a> {
    pub fn new(
        tg: &'a TypeGraph,
        cfg: &'a SynthConfig,
        fns: &'a [FnSigInfo],
        consts: &'a [(String, Ty, Option<Interval>)],
        rng: &'a mut ChaCha8Rng,
    ) -> Self {
        Self {
            tg,
            cfg,
            fns,
            consts,
            rng,
        }
    }

    fn expr_synth(&mut self) -> ExprSynth<'_> {
        ExprSynth::new(self.tg, self.cfg, self.fns, self.consts, self.rng)
    }

    /// Synthesize `count` statements at control-flow nesting depth `cfg_depth`.
    /// `acc_var` is an unlocked outer `u64` accumulator variable that side-effecting statements
    /// can mix results into so nothing is trivially dead.
    pub fn gen_stmts(
        &mut self,
        env: &mut Env,
        acc_var: &str,
        count: usize,
        cfg_depth: usize,
    ) -> Vec<Stmt> {
        let mut stmts = Vec::with_capacity(count + 2);
        for _ in 0..count {
            let emitted = self.gen_one_stmt(env, acc_var, cfg_depth);
            stmts.extend(emitted);
        }
        stmts
    }

    fn gen_one_stmt(&mut self, env: &mut Env, acc_var: &str, cfg_depth: usize) -> Vec<Stmt> {
        let at_max_cfg = cfg_depth >= self.cfg.max_cfg_depth;
        let can_loop = !at_max_cfg && env.loop_depth < 2;
        let roll = self.rng.gen_range(0..100);

        // Pure const-eligible functions only emit const-safe statements (no heap/float/services/fails).
        if env.in_const_fn {
            return if roll < 32 {
                self.gen_let_stmt(env)
            } else if roll < 58 {
                self.gen_assign_stmt(env, acc_var)
            } else if !at_max_cfg && roll < 76 {
                vec![self.gen_if_stmt(env, acc_var, cfg_depth)]
            } else if can_loop && roll < 90 {
                vec![self.gen_for_range_stmt(env, acc_var, cfg_depth)]
            } else if can_loop {
                vec![self.gen_stateful_loop_stmt(env, acc_var, cfg_depth)]
            } else {
                self.gen_assign_stmt(env, acc_var)
            };
        }

        // Profile-weighted dispatch across all Blood statement families.
        match self.cfg.profile {
            SynthProfile::ProverHeavy => {
                if roll < 22 {
                    self.gen_let_stmt(env)
                } else if roll < 38 {
                    self.gen_assign_stmt(env, acc_var)
                } else if !at_max_cfg && roll < 54 {
                    vec![self.gen_if_stmt(env, acc_var, cfg_depth)]
                } else if can_loop && roll < 66 {
                    vec![self.gen_for_range_stmt(env, acc_var, cfg_depth)]
                } else if can_loop && roll < 74 {
                    vec![self.gen_while_stmt(env, acc_var, cfg_depth)]
                } else if can_loop && roll < 81 {
                    vec![self.gen_stateful_loop_stmt(env, acc_var, cfg_depth)]
                } else if !at_max_cfg && roll < 88 {
                    self.gen_match_stmt(env, acc_var, cfg_depth)
                } else if roll < 93 {
                    self.gen_specialized_call_stmt(env, acc_var)
                } else {
                    self.gen_simd_or_box_stmt(env, acc_var)
                }
            }
            SynthProfile::GenericsHeavy => {
                if roll < 22 {
                    self.gen_let_stmt(env)
                } else if roll < 36 {
                    self.gen_assign_stmt(env, acc_var)
                } else if roll < 54 {
                    self.gen_specialized_call_stmt(env, acc_var)
                } else if !at_max_cfg && roll < 66 {
                    vec![self.gen_if_stmt(env, acc_var, cfg_depth)]
                } else if !at_max_cfg && roll < 76 {
                    self.gen_match_stmt(env, acc_var, cfg_depth)
                } else if can_loop && roll < 84 {
                    vec![self.gen_for_range_stmt(env, acc_var, cfg_depth)]
                } else if roll < 91 {
                    self.gen_simd_or_box_stmt(env, acc_var)
                } else {
                    self.gen_provide_or_try_stmt(env, acc_var, cfg_depth)
                }
            }
            SynthProfile::OwnershipHeavy => {
                if roll < 18 {
                    self.gen_let_stmt(env)
                } else if roll < 34 {
                    self.gen_str_view_sibling_mut_stmt(env, acc_var)
                } else if roll < 48 {
                    self.gen_simd_or_box_stmt(env, acc_var)
                } else if roll < 60 {
                    self.gen_assign_stmt(env, acc_var)
                } else if roll < 70 {
                    self.gen_specialized_call_stmt(env, acc_var)
                } else if !at_max_cfg && roll < 78 {
                    self.gen_defer_stmt(env, acc_var)
                } else if !at_max_cfg && roll < 86 {
                    self.gen_provide_or_try_stmt(env, acc_var, cfg_depth)
                } else if !at_max_cfg && roll < 93 {
                    vec![self.gen_if_stmt(env, acc_var, cfg_depth)]
                } else if !at_max_cfg {
                    self.gen_match_stmt(env, acc_var, cfg_depth)
                } else {
                    self.gen_assign_stmt(env, acc_var)
                }
            }
            SynthProfile::ConcurrencyPool => {
                if !at_max_cfg
                    && env.active_services.contains("std.tasks.Tasks")
                    && env.scope_blocks_emitted < 2
                    && roll < 18
                {
                    self.gen_concurrency_scope_stmt(env, acc_var)
                } else if roll < 38 {
                    self.gen_let_stmt(env)
                } else if roll < 52 {
                    self.gen_assign_stmt(env, acc_var)
                } else if !at_max_cfg && roll < 64 {
                    vec![self.gen_if_stmt(env, acc_var, cfg_depth)]
                } else if can_loop && roll < 74 {
                    vec![self.gen_for_range_stmt(env, acc_var, cfg_depth)]
                } else if roll < 83 {
                    self.gen_specialized_call_stmt(env, acc_var)
                } else if roll < 92 {
                    self.gen_str_view_sibling_mut_stmt(env, acc_var)
                } else {
                    self.gen_provide_or_try_stmt(env, acc_var, cfg_depth)
                }
            }
            SynthProfile::Full => {
                if roll < 20 {
                    self.gen_let_stmt(env)
                } else if roll < 33 {
                    self.gen_assign_stmt(env, acc_var)
                } else if !at_max_cfg && roll < 45 {
                    vec![self.gen_if_stmt(env, acc_var, cfg_depth)]
                } else if can_loop && roll < 54 {
                    vec![self.gen_for_range_stmt(env, acc_var, cfg_depth)]
                } else if can_loop && roll < 60 {
                    vec![self.gen_while_stmt(env, acc_var, cfg_depth)]
                } else if can_loop && roll < 66 {
                    vec![self.gen_stateful_loop_stmt(env, acc_var, cfg_depth)]
                } else if !at_max_cfg && roll < 74 {
                    self.gen_match_stmt(env, acc_var, cfg_depth)
                } else if roll < 81 {
                    self.gen_str_view_sibling_mut_stmt(env, acc_var)
                } else if roll < 87 {
                    self.gen_simd_or_box_stmt(env, acc_var)
                } else if roll < 93 {
                    self.gen_specialized_call_stmt(env, acc_var)
                } else if !at_max_cfg && roll < 97 {
                    self.gen_provide_or_try_stmt(env, acc_var, cfg_depth)
                } else if !at_max_cfg {
                    self.gen_defer_stmt(env, acc_var)
                } else {
                    self.gen_assign_stmt(env, acc_var)
                }
            }
        }
    }

    /// Synthesize a `let v: T = expr` binding across the full randomized type universe.
    fn gen_let_stmt(&mut self, env: &mut Env) -> Vec<Stmt> {
        let ty = self.sample_local_ty(env.in_const_fn);
        let depth = self.cfg.max_expr_depth.min(3);
        let te = self.expr_synth().gen_expr(env, &ty, None, depth);
        let name = env.fresh_var("v");
        env.declare(
            name.clone(),
            ty.clone(),
            BindingState::LiveOwned,
            te.interval,
            te.min_len,
        );
        vec![Stmt::Let {
            name,
            ty,
            init: te.expr,
        }]
    }

    /// Synthesize an assignment on an unlocked mutable place (var, struct field, or raw-indexed array).
    fn gen_assign_stmt(&mut self, env: &mut Env, acc_var: &str) -> Vec<Stmt> {
        // Collect all unlocked mutable integer places (prioritizing struct fields whose sibling is view-locked!).
        let mut candidates: Vec<(Place, PrimTy, Option<Interval>, bool)> = Vec::new();
        for v in env.all_vars() {
            if !matches!(v.state, BindingState::LiveOwned | BindingState::MutParam) {
                continue;
            }
            if let Some(p) = v.ty.prim_int() {
                let pl = Place::var(v.name.clone());
                if env.can_mutate(&pl) {
                    candidates.push((pl, p, v.interval, false));
                }
            } else if let Ty::Struct(sid) = v.ty {
                let sdef = &self.tg.tt.structs[sid];
                let root_has_locked_sibling = env.is_locked(&Place::var(v.name.clone()));
                for f in &sdef.fields {
                    if let Some(p) = f.ty.prim_int() {
                        let pl = Place::var(v.name.clone()).field(f.name.clone());
                        if env.can_mutate(&pl) {
                            candidates.push((pl, p, None, root_has_locked_sibling));
                        }
                    }
                }
            } else if let Ty::Array(inner, len) = &v.ty {
                if let Some(p) = inner.prim_int() {
                    if *len > 0 && env.can_mutate(&Place::var(v.name.clone())) {
                        let idx_i = self.rng.gen_range(0..*len) as u64;
                        let pl = Place::var(v.name.clone()).index(Expr::Lit(Literal::U64(idx_i)));
                        candidates.push((pl, p, None, false));
                    }
                }
            }
        }

        if candidates.is_empty() {
            let max_d = self.cfg.max_expr_depth.min(2);
            let te = self.expr_synth().gen_expr(env, &Ty::u64(), None, max_d);
            return vec![mix_into(acc_var, te.expr)];
        }

        // Strongly prioritize disjoint sibling fields of a view-locked struct!
        let sibling_cands: Vec<_> = candidates.iter().filter(|c| c.3).cloned().collect();
        let (place, prim, cur_iv, _) = if !sibling_cands.is_empty() && self.rng.gen_bool(0.70) {
            sibling_cands[self.rng.gen_range(0..sibling_cands.len())].clone()
        } else {
            candidates[self.rng.gen_range(0..candidates.len())].clone()
        };

        let max_d = self.cfg.max_expr_depth.min(2);
        let rhs = self
            .expr_synth()
            .gen_expr(env, &Ty::Prim(prim), None, max_d);
        let rhs_iv = rhs.interval.unwrap_or_else(|| Interval::top(prim));

        // Pick a sound assignment operator (`+=` / `-=` ONLY when proven non-overflowing or `@overflow(wrap)`!).
        let (op, new_iv) = match self.rng.gen_range(0..6) {
            0 => (AssignOp::Assign, Some(rhs_iv)),
            1 => {
                if let Some(cur) = cur_iv {
                    if let Some(sum_iv) = Interval::raw_add(prim, cur, rhs_iv) {
                        (AssignOp::AddAssign, Some(sum_iv))
                    } else if env.in_overflow_wrap {
                        (AssignOp::AddAssign, Some(Interval::top(prim)))
                    } else {
                        (
                            AssignOp::BitXorAssign,
                            Some(Interval::raw_bitxor(prim, cur, rhs_iv)),
                        )
                    }
                } else if env.in_overflow_wrap {
                    (AssignOp::AddAssign, Some(Interval::top(prim)))
                } else {
                    (AssignOp::BitXorAssign, Some(Interval::top(prim)))
                }
            }
            2 => {
                if let Some(cur) = cur_iv {
                    if let Some(diff_iv) = Interval::raw_sub(prim, cur, rhs_iv) {
                        (AssignOp::SubAssign, Some(diff_iv))
                    } else if env.in_overflow_wrap {
                        (AssignOp::SubAssign, Some(Interval::top(prim)))
                    } else {
                        (
                            AssignOp::BitOrAssign,
                            Some(Interval::raw_bitor(prim, cur, rhs_iv)),
                        )
                    }
                } else if env.in_overflow_wrap {
                    (AssignOp::SubAssign, Some(Interval::top(prim)))
                } else {
                    (AssignOp::BitOrAssign, Some(Interval::top(prim)))
                }
            }
            3 => {
                let iv = cur_iv
                    .map(|c| Interval::raw_bitxor(prim, c, rhs_iv))
                    .unwrap_or_else(|| Interval::top(prim));
                (AssignOp::BitXorAssign, Some(iv))
            }
            4 => {
                let iv = cur_iv
                    .map(|c| Interval::raw_bitand(prim, c, rhs_iv))
                    .unwrap_or_else(|| Interval::top(prim));
                (AssignOp::BitAndAssign, Some(iv))
            }
            _ => {
                let iv = cur_iv
                    .map(|c| Interval::raw_bitor(prim, c, rhs_iv))
                    .unwrap_or_else(|| Interval::top(prim));
                (AssignOp::BitOrAssign, Some(iv))
            }
        };

        if let Place::Var(ref name) = place {
            if name == acc_var {
                env.widen_var_interval(name);
            } else {
                env.update_interval(name, new_iv);
            }
        }

        vec![Stmt::Assign {
            place,
            op,
            value: rhs.expr,
        }]
    }

    /// Synthesize an EMI-tagged `If` with interval-narrowing path guards (`x < mid` / `x >= mid`).
    fn gen_if_stmt(&mut self, env: &mut Env, acc_var: &str, cfg_depth: usize) -> Stmt {
        let emi_id = Some(env.fresh_emi_id());

        // Search for a live integer var with a splittable interval (`lo < hi`) for path-sensitive narrowing!
        // Never narrow `acc_var` since `mix_into` / `defer` mutate it with full 64-bit hashes.
        let splittable: Vec<(String, PrimTy, Interval)> = env
            .all_vars()
            .filter_map(|v| {
                if matches!(v.state, BindingState::Moved) || v.name == acc_var {
                    return None;
                }
                let p = v.ty.prim_int()?;
                let iv = v.interval?;
                if iv.lo < iv.hi {
                    Some((v.name.clone(), p, iv))
                } else {
                    None
                }
            })
            .collect();

        let (cond, then_narrow, else_narrow) = if !splittable.is_empty() && self.rng.gen_bool(0.75)
        {
            let (vname, prim, iv) = splittable[self.rng.gen_range(0..splittable.len())].clone();
            // Compute a safe midpoint strictly inside `(iv.lo, iv.hi]` without overflowing `i128`.
            let mid = if iv.lo < -1000 && iv.hi > 1000 {
                self.rng.gen_range(-64i128..=64i128)
            } else {
                iv.lo + ((iv.hi - iv.lo) / 2) + 1
            };
            let mid = mid.clamp(iv.lo + 1, iv.hi);
            let cond = Expr::Binary(
                BinOp::Lt,
                Box::new(Expr::Place(Place::var(vname.clone()))),
                Box::new(Expr::Lit(int_lit(prim, mid))),
            );
            let t_iv = iv.narrow_lt(mid);
            let e_iv = iv.narrow_ge(mid);
            (cond, Some((vname.clone(), t_iv)), Some((vname, e_iv)))
        } else {
            let c = self.expr_synth().gen_expr(env, &Ty::bool(), None, 2);
            (c.expr, None, None)
        };

        let then_n = self.rng.gen_range(1..=3);
        let has_else = self.rng.gen_bool(0.80);

        let mut then_env = env.clone();
        then_env.enter_barrier();
        then_env.push_scope();
        if let Some((ref vn, Some(niv))) = then_narrow {
            then_env.update_interval(vn, Some(niv));
        }
        let then_stmts = self.gen_stmts(&mut then_env, acc_var, then_n, cfg_depth + 1);
        then_env.pop_scope();
        then_env.exit_barrier();

        let (else_blk, else_env) = if has_else {
            let else_n = self.rng.gen_range(1..=3);
            let mut e_env = env.clone();
            e_env.sync_counters(&then_env);
            e_env.enter_barrier();
            e_env.push_scope();
            if let Some((ref vn, Some(niv))) = else_narrow {
                e_env.update_interval(vn, Some(niv));
            }
            let else_stmts = self.gen_stmts(&mut e_env, acc_var, else_n, cfg_depth + 1);
            e_env.pop_scope();
            e_env.exit_barrier();
            (Some(Block::from_stmts(else_stmts)), e_env)
        } else {
            let mut fallthrough_env = env.clone();
            fallthrough_env.sync_counters(&then_env);
            (None, fallthrough_env)
        };

        env.merge_branch_envs(&[then_env, else_env]);

        Stmt::If {
            emi_id,
            cond,
            then_blk: Block::from_stmts(then_stmts),
            else_blk,
        }
    }

    /// Synthesize a fuel-bounded `while` loop with sound loop-entry interval widening/freezing.
    fn gen_while_stmt(&mut self, env: &mut Env, acc_var: &str, cfg_depth: usize) -> Stmt {
        let fuel_var = env.fresh_var("wf");
        let max_iters = self.rng.gen_range(2u64..=4u64);
        let cond = self.expr_synth().gen_expr(env, &Ty::bool(), None, 1).expr;

        let freeze_seed = self.rng.gen::<u64>();
        let restore = env.enter_loop_sound(freeze_seed);
        env.loop_depth += 1;
        env.push_scope();
        // `fuel_var` is incremented at the top of the body, so inside the body it is in `[1, max_iters]`.
        env.declare(
            fuel_var.clone(),
            Ty::u64(),
            BindingState::ReadOnly,
            Some(Interval::new(1, max_iters as i128)),
            None,
        );
        let n_stmts = self.rng.gen_range(1..=3);
        let body_stmts = self.gen_stmts(env, acc_var, n_stmts, cfg_depth + 1);
        env.pop_scope();
        env.loop_depth = env.loop_depth.saturating_sub(1);
        env.exit_loop_sound(restore);

        Stmt::While {
            fuel_var,
            max_iters,
            cond,
            body: Block::from_stmts(body_stmts),
        }
    }

    /// Synthesize a `for i in start..end` (or `..=`) loop giving `i` an EXACT induction interval!
    fn gen_for_range_stmt(&mut self, env: &mut Env, acc_var: &str, cfg_depth: usize) -> Stmt {
        let var = env.fresh_var("fi");
        let start = self.rng.gen_range(0u64..=2u64);
        let span = self.rng.gen_range(2u64..=4u64);
        let inclusive = self.rng.gen_bool(0.40);
        let end = start + span;
        let max_i = if inclusive { end } else { end - 1 };

        let freeze_seed = self.rng.gen::<u64>();
        let restore = env.enter_loop_sound(freeze_seed);
        env.loop_depth += 1;
        env.push_scope();
        env.declare(
            var.clone(),
            Ty::u64(),
            BindingState::ReadOnly,
            Some(Interval::new(start as i128, max_i as i128)),
            None,
        );
        let n_stmts = self.rng.gen_range(1..=3);
        let mut body_stmts = self.gen_stmts(env, acc_var, n_stmts, cfg_depth + 1);
        // Ensure induction var actively participates in checksum / raw math.
        let i_plus = Expr::Binary(
            BinOp::Add,
            Box::new(Expr::Place(Place::var(var.clone()))),
            Box::new(Expr::Lit(Literal::U64(1))),
        );
        body_stmts.push(mix_into(acc_var, i_plus));
        env.pop_scope();
        env.loop_depth = env.loop_depth.saturating_sub(1);
        env.exit_loop_sound(restore);

        Stmt::ForRange {
            var,
            start: Expr::Lit(Literal::U64(start)),
            end: Expr::Lit(Literal::U64(end)),
            inclusive,
            body: Block::from_stmts(body_stmts),
        }
    }

    /// Synthesize a stateful Blood `loop (k: u64 = 0, st: u64 = ...) { ... continue(...) }`.
    fn gen_stateful_loop_stmt(&mut self, env: &mut Env, acc_var: &str, cfg_depth: usize) -> Stmt {
        let k_var = env.fresh_var("lk");
        let st_var = env.fresh_var("ls");
        let bound = self.rng.gen_range(2u64..=4u64);
        let st_init = self.expr_synth().gen_expr(env, &Ty::u64(), None, 1).expr;

        let freeze_seed = self.rng.gen::<u64>();
        let restore = env.enter_loop_sound(freeze_seed);
        env.loop_depth += 1;
        env.push_scope();
        // After the exit guard `if k >= bound { break }`, `k` is proven in `[0, bound - 1]`!
        env.declare(
            k_var.clone(),
            Ty::u64(),
            BindingState::ReadOnly,
            Some(Interval::new(0, (bound - 1) as i128)),
            None,
        );
        env.declare(
            st_var.clone(),
            Ty::u64(),
            BindingState::ReadOnly,
            Some(Interval::top(PrimTy::U64)),
            None,
        );

        let mut body_stmts = vec![Stmt::If {
            emi_id: None,
            cond: Expr::Binary(
                BinOp::Ge,
                Box::new(Expr::Place(Place::var(k_var.clone()))),
                Box::new(Expr::Lit(Literal::U64(bound))),
            ),
            then_blk: Block::from_stmts(vec![
                mix_into(acc_var, Expr::Place(Place::var(st_var.clone()))),
                Stmt::Break(None),
            ]),
            else_blk: None,
        }];

        let inner_n = self.rng.gen_range(1..=2);
        body_stmts.extend(self.gen_stmts(env, acc_var, inner_n, cfg_depth + 1));

        let step_val = self.expr_synth().gen_expr(env, &Ty::u64(), None, 1).expr;
        let next_k = Expr::Binary(
            BinOp::Add,
            Box::new(Expr::Place(Place::var(k_var.clone()))),
            Box::new(Expr::Lit(Literal::U64(1))),
        );
        let next_st = Expr::HashMix(
            Box::new(Expr::Place(Place::var(st_var.clone()))),
            Box::new(Expr::Binary(
                BinOp::BitXor,
                Box::new(step_val),
                Box::new(Expr::Place(Place::var(k_var.clone()))),
            )),
        );
        body_stmts.push(Stmt::Continue(vec![next_k, next_st]));

        env.pop_scope();
        env.loop_depth = env.loop_depth.saturating_sub(1);
        env.exit_loop_sound(restore);

        Stmt::Loop {
            inits: vec![
                (k_var, Ty::u64(), Expr::Lit(Literal::U64(0))),
                (st_var, Ty::u64(), st_init),
            ],
            body: Block::from_stmts(body_stmts),
        }
    }

    /// Synthesize an exhaustive `match` statement with pure read-only pattern guards.
    fn gen_match_stmt(&mut self, env: &mut Env, acc_var: &str, cfg_depth: usize) -> Vec<Stmt> {
        // 1. Prefer matching on an unlocked live concrete Enum variable (or construct one fresh!).
        let live_enums: Vec<(String, usize)> = env
            .all_vars()
            .filter_map(|v| {
                if matches!(v.state, BindingState::Moved)
                    || env.is_locked(&Place::var(v.name.clone()))
                {
                    return None;
                }
                match v.ty {
                    Ty::Enum(eid) if !self.tg.tt.enums[eid].is_error => Some((v.name.clone(), eid)),
                    _ => None,
                }
            })
            .collect();

        if !live_enums.is_empty() && self.rng.gen_bool(0.65) {
            let (ename, eid) = live_enums[self.rng.gen_range(0..live_enums.len())].clone();
            return vec![self.build_enum_match(
                env,
                Expr::Place(Place::var(ename)),
                eid,
                acc_var,
                cfg_depth,
            )];
        }

        // 2. Match on an unlocked live `Option<T>` variable
        let live_opts: Vec<(String, Ty)> = env
            .all_vars()
            .filter_map(|v| {
                if matches!(v.state, BindingState::Moved)
                    || env.is_locked(&Place::var(v.name.clone()))
                {
                    return None;
                }
                match &v.ty {
                    Ty::Option(inner) => Some((v.name.clone(), (**inner).clone())),
                    _ => None,
                }
            })
            .collect();

        if !live_opts.is_empty() && self.rng.gen_bool(0.50) {
            let (oname, inner_ty) = live_opts[self.rng.gen_range(0..live_opts.len())].clone();
            return vec![self.build_option_match(
                env,
                Expr::Place(Place::var(oname)),
                &inner_ty,
                acc_var,
                cfg_depth,
            )];
        }

        // 3. Construct a fresh concrete enum and match on it, OR match on an integer with guard + wildcard!
        if !self.tg.concrete_enums.is_empty() && self.rng.gen_bool(0.60) {
            let eid = self.tg.concrete_enums[self.rng.gen_range(0..self.tg.concrete_enums.len())];
            let ev = self.expr_synth().gen_expr(env, &Ty::Enum(eid), None, 1);
            let local_e = env.fresh_var("me");
            env.declare(
                local_e.clone(),
                Ty::Enum(eid),
                BindingState::LiveOwned,
                None,
                None,
            );
            let mstmt = self.build_enum_match(
                env,
                Expr::Place(Place::var(local_e.clone())),
                eid,
                acc_var,
                cfg_depth,
            );
            return vec![
                Stmt::Let {
                    name: local_e,
                    ty: Ty::Enum(eid),
                    init: ev.expr,
                },
                mstmt,
            ];
        }

        // 4. Exhaustive integer match with literal/or-pattern + guarded ident arm + wildcard!
        let p = PrimTy::I32;
        let scrut = self.expr_synth().gen_expr(env, &Ty::Prim(p), None, 1).expr;
        let mut arm_envs = Vec::new();
        let mut arms = Vec::new();

        // Arm 0: Or-pattern `0i32 | 1i32 => ...`
        let mut e0 = env.clone();
        e0.enter_barrier();
        e0.push_scope();
        let s0 = self.gen_stmts(&mut e0, acc_var, 1, cfg_depth + 1);
        e0.pop_scope();
        e0.exit_barrier();
        arms.push(MatchArm {
            pat: Pattern::Or(vec![
                Pattern::IntLit(0, PrimTy::I32),
                Pattern::IntLit(1, PrimTy::I32),
            ]),
            guard: None,
            body: Block::from_stmts(s0),
        });
        arm_envs.push(e0);

        // Arm 1: Guarded ident arm `mv if mv > 0i32 => ...` (pure guard!)
        let mut e1 = env.clone();
        e1.sync_counters(&arm_envs[0]);
        e1.enter_barrier();
        e1.push_scope();
        let mv = e1.fresh_var("mv");
        e1.declare(
            mv.clone(),
            Ty::Prim(PrimTy::I32),
            BindingState::ReadOnly,
            Some(Interval::new(1, i32::MAX as i128)),
            None,
        );
        let guard = Expr::Binary(
            BinOp::Gt,
            Box::new(Expr::Place(Place::var(mv.clone()))),
            Box::new(Expr::Lit(Literal::I32(0))),
        );
        let mut s1 = self.gen_stmts(&mut e1, acc_var, 1, cfg_depth + 1);
        s1.push(mix_into(
            acc_var,
            Expr::Cast {
                expr: Box::new(Expr::Place(Place::var(mv.clone()))),
                target: PrimTy::U64,
            },
        ));
        e1.pop_scope();
        e1.exit_barrier();
        arms.push(MatchArm {
            pat: Pattern::Ident(mv),
            guard: Some(guard),
            body: Block::from_stmts(s1),
        });
        arm_envs.push(e1);

        // Arm 2: Wildcard `_ => ...` guaranteeing exhaustiveness!
        let mut e2 = env.clone();
        e2.sync_counters(&arm_envs[1]);
        e2.enter_barrier();
        e2.push_scope();
        let s2 = self.gen_stmts(&mut e2, acc_var, 1, cfg_depth + 1);
        e2.pop_scope();
        e2.exit_barrier();
        arms.push(MatchArm {
            pat: Pattern::Wild,
            guard: None,
            body: Block::from_stmts(s2),
        });
        arm_envs.push(e2);

        env.merge_branch_envs(&arm_envs);
        vec![Stmt::Match {
            scrutinee: scrut,
            arms,
        }]
    }

    fn build_enum_match(
        &mut self,
        env: &mut Env,
        scrutinee: Expr,
        eid: usize,
        acc_var: &str,
        cfg_depth: usize,
    ) -> Stmt {
        let edef = self.tg.tt.enums[eid].clone();
        let scrut_place = match &scrutinee {
            Expr::Place(p) => Some(p.clone()),
            _ => None,
        };
        let mut arms = Vec::new();
        let mut arm_envs: Vec<Env> = Vec::new();
        let mut guarded_emitted = false;

        for (vi, v) in edef.variants.iter().enumerate() {
            // Check if this variant has a scalar integer field we can put a pure pattern guard on!
            let guardable_field = v
                .fields
                .iter()
                .enumerate()
                .find_map(|(fi, f)| f.ty.prim_int().map(|p| (fi, p)));

            if let Some((g_fi, g_prim)) =
                guardable_field.filter(|_| !guarded_emitted && self.rng.gen_bool(0.70))
            {
                let mut g_env = env.clone();
                if let Some(prev) = arm_envs.last() {
                    g_env.sync_counters(prev);
                }
                g_env.enter_barrier();
                g_env.push_scope();
                if let Some(ref sp) = scrut_place {
                    g_env.push_lock(sp.clone());
                }
                let mut bindings = Vec::new();
                let mut guard_var = String::new();
                for (fi, f) in v.fields.iter().enumerate() {
                    let b = g_env.fresh_var("mb");
                    if fi == g_fi {
                        guard_var = b.clone();
                    }
                    bindings.push((f.name.clone(), b.clone()));
                    let bstate = match &scrut_place {
                        Some(sp) if !f.ty.is_copy(&self.tg.tt) => BindingState::LiveView {
                            origins: vec![sp.clone()],
                        },
                        _ => BindingState::ReadOnly,
                    };
                    g_env.declare(
                        b,
                        f.ty.clone(),
                        bstate,
                        f.ty.prim_int().map(Interval::top),
                        None,
                    );
                }
                let guard = Expr::Binary(
                    BinOp::Gt,
                    Box::new(Expr::Place(Place::var(guard_var))),
                    Box::new(Expr::Lit(int_lit(g_prim, 0))),
                );
                let mut body_stmts = self.gen_stmts(&mut g_env, acc_var, 1, cfg_depth + 1);
                body_stmts.push(mix_into(
                    acc_var,
                    Expr::Lit(Literal::U64((vi as u64 + 1) * 97)),
                ));
                if scrut_place.is_some() {
                    g_env.pop_locks(1);
                }
                g_env.pop_scope();
                g_env.exit_barrier();
                arms.push(MatchArm {
                    pat: Pattern::EnumVariant {
                        enum_id: eid,
                        variant: v.name.clone(),
                        bindings,
                    },
                    guard: Some(guard),
                    body: Block::from_stmts(body_stmts),
                });
                arm_envs.push(g_env);
                guarded_emitted = true;
            }

            // Always emit the unguarded arm for every variant so the match is 100% exhaustive!
            let mut a_env = env.clone();
            if let Some(prev) = arm_envs.last() {
                a_env.sync_counters(prev);
            }
            a_env.enter_barrier();
            a_env.push_scope();
            if let Some(ref sp) = scrut_place {
                a_env.push_lock(sp.clone());
            }
            let mut bindings = Vec::new();
            let mut bound_pairs = Vec::new();
            for f in &v.fields {
                let b = a_env.fresh_var("eb");
                bindings.push((f.name.clone(), b.clone()));
                bound_pairs.push((b.clone(), f.ty.clone()));
                let bstate = match &scrut_place {
                    Some(sp) if !f.ty.is_copy(&self.tg.tt) => BindingState::LiveView {
                        origins: vec![sp.clone()],
                    },
                    _ => BindingState::ReadOnly,
                };
                a_env.declare(
                    b,
                    f.ty.clone(),
                    bstate,
                    f.ty.prim_int().map(Interval::top),
                    None,
                );
            }
            let mut body_stmts = self.gen_stmts(&mut a_env, acc_var, 1, cfg_depth + 1);
            for (bname, bty) in bound_pairs {
                let h =
                    self.expr_synth()
                        .hash_expr(Expr::Place(Place::var(bname)), &bty, &mut a_env);
                body_stmts.push(mix_into(acc_var, h));
            }
            if scrut_place.is_some() {
                a_env.pop_locks(1);
            }
            a_env.pop_scope();
            a_env.exit_barrier();
            arms.push(MatchArm {
                pat: Pattern::EnumVariant {
                    enum_id: eid,
                    variant: v.name.clone(),
                    bindings,
                },
                guard: None,
                body: Block::from_stmts(body_stmts),
            });
            arm_envs.push(a_env);
        }

        env.merge_branch_envs(&arm_envs);
        Stmt::Match { scrutinee, arms }
    }

    fn build_option_match(
        &mut self,
        env: &mut Env,
        scrutinee: Expr,
        inner_ty: &Ty,
        acc_var: &str,
        cfg_depth: usize,
    ) -> Stmt {
        let scrut_place = match &scrutinee {
            Expr::Place(p) => Some(p.clone()),
            _ => None,
        };
        let mut s_env = env.clone();
        s_env.enter_barrier();
        s_env.push_scope();
        if let Some(ref sp) = scrut_place {
            s_env.push_lock(sp.clone());
        }
        let bind = s_env.fresh_var("ov");
        let bstate = match &scrut_place {
            Some(sp) if !inner_ty.is_copy(&self.tg.tt) => BindingState::LiveView {
                origins: vec![sp.clone()],
            },
            _ => BindingState::ReadOnly,
        };
        s_env.declare(
            bind.clone(),
            inner_ty.clone(),
            bstate,
            inner_ty.prim_int().map(Interval::top),
            None,
        );
        let mut s_stmts = self.gen_stmts(&mut s_env, acc_var, 1, cfg_depth + 1);
        let h = self.expr_synth().hash_expr(
            Expr::Place(Place::var(bind.clone())),
            inner_ty,
            &mut s_env,
        );
        s_stmts.push(mix_into(acc_var, h));
        if scrut_place.is_some() {
            s_env.pop_locks(1);
        }
        s_env.pop_scope();
        s_env.exit_barrier();

        let mut n_env = env.clone();
        n_env.sync_counters(&s_env);
        n_env.enter_barrier();
        n_env.push_scope();
        let mut n_stmts = self.gen_stmts(&mut n_env, acc_var, 1, cfg_depth + 1);
        n_stmts.push(mix_into(acc_var, Expr::Lit(Literal::U64(0xdeadbeefu64))));
        n_env.pop_scope();
        n_env.exit_barrier();

        env.merge_branch_envs(&[s_env, n_env]);
        Stmt::Match {
            scrutinee,
            arms: vec![
                MatchArm {
                    pat: Pattern::OptionSome(bind),
                    guard: None,
                    body: Block::from_stmts(s_stmts),
                },
                MatchArm {
                    pat: Pattern::OptionNone,
                    guard: None,
                    body: Block::from_stmts(n_stmts),
                },
            ],
        }
    }

    /// Synthesize `str` view borrow (`s[lo..hi]`) + disjoint sibling struct field mutation
    /// + optional `Vec<view str>` push (Rule 10: bind `let seg: view str = ...` before `push`!).
    fn gen_str_view_sibling_mut_stmt(&mut self, env: &mut Env, acc_var: &str) -> Vec<Stmt> {
        let candidates = self.tg.str_and_int_structs();
        let mut stmts = Vec::new();

        if !candidates.is_empty() {
            // Find an existing unlocked live local of one of these structs, or construct one fresh!
            let existing: Vec<(String, String, String, PrimTy)> = env
                .all_vars()
                .filter_map(|v| {
                    if !matches!(v.state, BindingState::LiveOwned | BindingState::MutParam) {
                        return None;
                    }
                    if let Ty::Struct(sid) = v.ty {
                        if let Some((_, sf, intf, ip)) =
                            candidates.iter().find(|(id, _, _, _)| *id == sid)
                        {
                            if !env.is_locked(&Place::var(v.name.clone())) {
                                return Some((v.name.clone(), sf.clone(), intf.clone(), *ip));
                            }
                        }
                    }
                    None
                })
                .collect();

            let (st_name, str_field, int_field, int_prim) =
                if !existing.is_empty() && self.rng.gen_bool(0.50) {
                    existing[self.rng.gen_range(0..existing.len())].clone()
                } else {
                    let (sid, sf, intf, ip) =
                        candidates[self.rng.gen_range(0..candidates.len())].clone();
                    let init = self.expr_synth().gen_expr(env, &Ty::Struct(sid), None, 1);
                    let name = env.fresh_var("sv_st");
                    env.declare(
                        name.clone(),
                        Ty::Struct(sid),
                        BindingState::LiveOwned,
                        None,
                        None,
                    );
                    stmts.push(Stmt::Let {
                        name: name.clone(),
                        ty: Ty::Struct(sid),
                        init: init.expr,
                    });
                    (name, sf, intf, ip)
                };

            // Slice `st.str_field[lo..hi]` inside a scoped block so the borrow ends cleanly afterwards!
            let lo = self.rng.gen_range(0u64..=2u64);
            let hi = self.rng.gen_range((lo + 1)..=6u64);
            let seg_name = env.fresh_var("seg");
            let str_origin = Place::var(st_name.clone()).field(str_field.clone());
            let int_sibling = Place::var(st_name.clone()).field(int_field.clone());

            env.push_scope();
            env.declare(
                seg_name.clone(),
                Ty::View(Box::new(Ty::str_ty())),
                BindingState::LiveView {
                    origins: vec![str_origin.clone()],
                },
                None,
                None,
            );
            debug_assert!(!env.can_mutate(&str_origin));
            debug_assert!(env.can_mutate(&int_sibling));

            let mut inner_stmts = vec![Stmt::Let {
                name: seg_name.clone(),
                ty: Ty::View(Box::new(Ty::str_ty())),
                init: Expr::StrSliceView {
                    base: Box::new(Expr::Place(str_origin)),
                    lo: Box::new(Expr::Lit(Literal::U64(lo))),
                    hi: Box::new(Expr::Lit(Literal::U64(hi))),
                },
            }];

            // Mutate disjoint sibling field while `seg` is live!
            let delta = self
                .expr_synth()
                .gen_expr(env, &Ty::Prim(int_prim), None, 1)
                .expr;
            inner_stmts.push(Stmt::Assign {
                place: int_sibling.clone(),
                op: AssignOp::BitXorAssign,
                value: delta,
            });

            // Rule 10: `seg` is already bound as `let seg: view str = ...`; optionally push into `Vec<view str>`!
            if self.rng.gen_bool(0.55) {
                let vec_name = env.fresh_var("vvs");
                inner_stmts.push(Stmt::Let {
                    name: vec_name.clone(),
                    ty: Ty::Vec(Box::new(Ty::View(Box::new(Ty::str_ty())))),
                    init: Expr::VecLit {
                        elem_ty: Ty::View(Box::new(Ty::str_ty())),
                        elems: vec![],
                    },
                });
                inner_stmts.push(Stmt::Expr(Expr::MethodCall {
                    receiver: Box::new(Expr::Place(Place::var(vec_name.clone()))),
                    method: "push".into(),
                    args: vec![CallArg::borrow(Expr::Place(Place::var(seg_name.clone())))],
                    try_q: false,
                }));
                inner_stmts.push(mix_into(
                    acc_var,
                    Expr::MethodCall {
                        receiver: Box::new(Expr::Place(Place::var(vec_name))),
                        method: "len".into(),
                        args: vec![],
                        try_q: false,
                    },
                ));
            }

            // Use `seg` via `bs_hash_view` AFTER mutating disjoint sibling `st.int_field`!
            inner_stmts.push(mix_into(
                acc_var,
                Expr::BuiltinCall {
                    path: "bs_hash_view".into(),
                    is_service: false,
                    args: vec![CallArg::borrow(Expr::Place(Place::var(seg_name)))],
                    try_q: false,
                },
            ));
            let sib_hash =
                self.expr_synth()
                    .hash_expr(Expr::Place(int_sibling), &Ty::Prim(int_prim), env);
            inner_stmts.push(mix_into(acc_var, sib_hash));

            env.pop_scope();
            stmts.push(Stmt::Expr(Expr::BlockExpr(Box::new(Block::with_tail(
                inner_stmts,
                Expr::Lit(Literal::Unit),
            )))));
            return stmts;
        }

        // Fallback when no struct has both `str` + int: create a standalone `str` + `view str` slice!
        let s_name = env.fresh_var("raws");
        let s_init = self.expr_synth().gen_expr(env, &Ty::str_ty(), None, 1);
        let seg_name = env.fresh_var("seg");
        stmts.push(Stmt::Let {
            name: s_name.clone(),
            ty: Ty::str_ty(),
            init: s_init.expr,
        });
        stmts.push(Stmt::Let {
            name: seg_name.clone(),
            ty: Ty::View(Box::new(Ty::str_ty())),
            init: Expr::StrSliceView {
                base: Box::new(Expr::Place(Place::var(s_name))),
                lo: Box::new(Expr::Lit(Literal::U64(0))),
                hi: Box::new(Expr::Lit(Literal::U64(5))),
            },
        });
        stmts.push(mix_into(
            acc_var,
            Expr::BuiltinCall {
                path: "bs_hash_view".into(),
                is_service: false,
                args: vec![CallArg::borrow(Expr::Place(Place::var(seg_name)))],
                try_q: false,
            },
        ));
        stmts
    }

    /// Synthesize `Box.new`/`.view()` ownership locking OR `simd<i32, 4>` operations.
    fn gen_simd_or_box_stmt(&mut self, env: &mut Env, acc_var: &str) -> Vec<Stmt> {
        if self.rng.gen_bool(0.50) {
            // `simd<i32, 4>` arithmetic & lane reduction (Rule 4: only valid i32x4 ops!)
            let vname = env.fresh_var("sv");
            let simd_e = self
                .expr_synth()
                .gen_expr(env, &Ty::Simd(PrimTy::I32, 4), None, 2);
            let h = self.expr_synth().hash_expr(
                Expr::Place(Place::var(vname.clone())),
                &Ty::Simd(PrimTy::I32, 4),
                env,
            );
            env.declare(
                vname.clone(),
                Ty::Simd(PrimTy::I32, 4),
                BindingState::LiveOwned,
                None,
                None,
            );
            vec![
                Stmt::Let {
                    name: vname,
                    ty: Ty::Simd(PrimTy::I32, 4),
                    init: simd_e.expr,
                },
                mix_into(acc_var, h),
            ]
        } else {
            // `Box.new(move ...)` + `.view()` locking the Box inside an inner block!
            let inner_ty = if !self.tg.concrete_structs.is_empty() && self.rng.gen_bool(0.65) {
                let sid =
                    self.tg.concrete_structs[self.rng.gen_range(0..self.tg.concrete_structs.len())];
                Ty::Struct(sid)
            } else {
                Ty::str_ty()
            };
            let src_name = env.fresh_var("bsrc");
            let src_e = self.expr_synth().gen_expr(env, &inner_ty, None, 1);
            let bx_name = env.fresh_var("bx");
            let view_name = env.fresh_var("bv");
            let view_ty = Ty::View(Box::new(inner_ty.clone()));

            // Declare `src_name`, move it into `Box.new(move src_name)`, mark `src_name` Moved!
            env.declare(
                src_name.clone(),
                inner_ty.clone(),
                BindingState::LiveOwned,
                None,
                src_e.min_len,
            );
            env.mark_moved(&src_name, &self.tg.tt);

            env.push_scope();
            env.declare(
                bx_name.clone(),
                Ty::Box(Box::new(inner_ty.clone())),
                BindingState::LiveOwned,
                None,
                None,
            );
            env.declare(
                view_name.clone(),
                view_ty.clone(),
                BindingState::LiveView {
                    origins: vec![Place::var(bx_name.clone())],
                },
                None,
                None,
            );
            let vh = self.expr_synth().hash_expr(
                Expr::Place(Place::var(view_name.clone())),
                &view_ty,
                env,
            );
            env.pop_scope();

            vec![
                Stmt::Let {
                    name: src_name.clone(),
                    ty: inner_ty.clone(),
                    init: src_e.expr,
                },
                Stmt::Expr(Expr::BlockExpr(Box::new(Block::with_tail(
                    vec![
                        Stmt::Let {
                            name: bx_name.clone(),
                            ty: Ty::Box(Box::new(inner_ty)),
                            init: Expr::BuiltinCall {
                                path: "Box.new".into(),
                                is_service: false,
                                args: vec![CallArg::by_move(Expr::Place(Place::var(src_name)))],
                                try_q: false,
                            },
                        },
                        Stmt::Let {
                            name: view_name,
                            ty: view_ty,
                            init: Expr::MethodCall {
                                receiver: Box::new(Expr::Place(Place::var(bx_name))),
                                method: "view".into(),
                                args: vec![],
                                try_q: false,
                            },
                        },
                        mix_into(acc_var, vh),
                    ],
                    Expr::Lit(Literal::Unit),
                )))),
            ]
        }
    }

    /// Synthesize `defer` (and `errdefer` inside failing functions) updating `acc_var`.
    fn gen_defer_stmt(&mut self, env: &mut Env, acc_var: &str) -> Vec<Stmt> {
        let prev_defer = env.in_defer;
        env.in_defer = true;
        let salt = self.rng.gen_range(1u64..10_000u64);
        let body = Block::from_stmts(vec![mix_into(acc_var, Expr::Lit(Literal::U64(salt)))]);
        env.in_defer = prev_defer;

        if !env.active_fails.is_empty() && self.rng.gen_bool(0.50) {
            vec![Stmt::ErrDefer { body }]
        } else {
            vec![Stmt::Defer { body }]
        }
    }

    /// Synthesize a `provide` block (local service layer override OR `std.mem.Arena` slice) or `TryCatch`.
    fn gen_provide_or_try_stmt(
        &mut self,
        env: &mut Env,
        acc_var: &str,
        cfg_depth: usize,
    ) -> Vec<Stmt> {
        let roll = self.rng.gen_range(0..3);
        if roll == 0 {
            if let Some(svc) = self.tg.service.clone() {
                let already_active = env.active_services.contains(&svc.name);
                env.active_services.insert(svc.name.clone());
                env.push_scope();
                let mut inner_stmts = self.gen_stmts(env, acc_var, 1, cfg_depth + 1);
                // Invoke every op on `Svc0` (hitting both overridden and `..`-delegated ops!).
                for op in &svc.ops {
                    let args: Vec<CallArg> = op
                        .params
                        .iter()
                        .map(|(_, pty)| {
                            let te = self.expr_synth().gen_expr(env, pty, None, 1);
                            CallArg::borrow(te.expr)
                        })
                        .collect();
                    inner_stmts.push(mix_into(
                        acc_var,
                        Expr::BuiltinCall {
                            path: format!("{}.{}", svc.name, op.name),
                            is_service: true,
                            args,
                            try_q: false,
                        },
                    ));
                }
                env.pop_scope();
                if !already_active {
                    env.active_services.remove(&svc.name);
                }

                let wrap_blk = Stmt::Provide {
                    layer: svc.wrap_layer,
                    body: Block::from_stmts(inner_stmts),
                };
                if already_active {
                    return vec![wrap_blk];
                } else {
                    return vec![Stmt::Provide {
                        layer: svc.default_layer,
                        body: Block::from_stmts(vec![wrap_blk]),
                    }];
                }
            }
        }

        if roll <= 1 {
            // `provide { std.mem.Arena } { let sl: [u64] = std.slice.new<u64>(len, val); ... }`
            let len = self.rng.gen_range(3u64..=6u64);
            let sl_name = env.fresh_var("asl");
            let idx_name = env.fresh_var("ai");
            let init_val = self.expr_synth().gen_expr(env, &Ty::u64(), None, 1).expr;
            return vec![Stmt::Provide {
                layer: "std.mem.Arena".into(),
                body: Block::from_stmts(vec![
                    Stmt::Let {
                        name: sl_name.clone(),
                        ty: Ty::Slice(Box::new(Ty::u64())),
                        init: Expr::BuiltinCall {
                            path: "std.slice.new<u64>".into(),
                            is_service: false,
                            args: vec![
                                CallArg::borrow(Expr::Lit(Literal::U64(len))),
                                CallArg::borrow(init_val),
                            ],
                            try_q: false,
                        },
                    },
                    Stmt::ForRange {
                        var: idx_name.clone(),
                        start: Expr::Lit(Literal::U64(0)),
                        end: Expr::Lit(Literal::U64(len)),
                        inclusive: false,
                        body: Block::from_stmts(vec![mix_into(
                            acc_var,
                            Expr::Place(
                                Place::var(sl_name.clone())
                                    .index(Expr::Place(Place::var(idx_name))),
                            ),
                        )]),
                    },
                    mix_into(
                        acc_var,
                        Expr::BuiltinCall {
                            path: "bs_hash_u64s".into(),
                            is_service: false,
                            args: vec![CallArg::borrow(Expr::Place(Place::var(sl_name)))],
                            try_q: false,
                        },
                    ),
                ]),
            }];
        }

        // `TryCatch` exercising conditional `fail` + exhaustive error recovery!
        if let Some(eid) = self.tg.error_enum {
            let cond = self.expr_synth().gen_expr(env, &Ty::bool(), None, 1).expr;
            let err_val = self
                .expr_synth()
                .gen_expr(env, &Ty::Enum(eid), None, 1)
                .expr;
            let ok_val = self.expr_synth().gen_expr(env, &Ty::u64(), None, 1).expr;
            let catch_arms = self.expr_synth().build_error_catch_arms(eid, &Ty::u64());
            let tc_expr = Expr::TryCatch {
                try_blk: Box::new(Block::with_tail(
                    vec![Stmt::If {
                        emi_id: None,
                        cond,
                        then_blk: Block::from_stmts(vec![Stmt::Fail(err_val)]),
                        else_blk: None,
                    }],
                    ok_val,
                )),
                catch_arms,
            };
            return vec![mix_into(acc_var, tc_expr)];
        }

        self.gen_assign_stmt(env, acc_var)
    }

    /// Synthesize calls to specialized DAG helpers: higher-order capturing closures, `view GenEnum`,
    /// generic trait helpers, Arena helpers, or general DAG helpers.
    pub fn gen_specialized_call_stmt(&mut self, env: &mut Env, acc_var: &str) -> Vec<Stmt> {
        // Avoid calling looping helper functions from inside loop bodies or past per-function cap.
        if env.loop_depth >= 1 || env.dag_calls_emitted >= env.max_dag_calls {
            return self.gen_assign_stmt(env, acc_var);
        }

        // 1. Higher-order capturing closure helper: `ho_k<T>(mut target, salt, { mut x, s => ... })`
        let ho_fns: Vec<FnSigInfo> = self
            .fns
            .iter()
            .filter(|f| f.kind == FnKind::HigherOrder)
            .cloned()
            .collect();
        if !ho_fns.is_empty() && !self.tg.generic_structs.is_empty() && self.rng.gen_bool(0.35) {
            let hf = &ho_fns[self.rng.gen_range(0..ho_fns.len())];
            env.dag_calls_emitted += 1;
            return self.build_ho_closure_call(env, hf, acc_var);
        }

        // 2. Non-nullable generic enum `view E` projection helper: `view_e_k<A>(e, salt)`
        let ve_fns: Vec<FnSigInfo> = self
            .fns
            .iter()
            .filter(|f| f.kind == FnKind::ViewEnum)
            .cloned()
            .collect();
        if !ve_fns.is_empty() && self.tg.generic_enum.is_some() && self.rng.gen_bool(0.40) {
            let vf = &ve_fns[self.rng.gen_range(0..ve_fns.len())];
            env.dag_calls_emitted += 1;
            return self.build_view_enum_call(env, vf, acc_var);
        }

        // 3. Any compatible DAG helper call (`Regular`, `GenericTrait`, `Arena`, `PureConst`, `Concurrency`)
        if let Some(te) = self.expr_synth().try_gen_dag_call(env, &Ty::u64(), 1) {
            return vec![mix_into(acc_var, te.expr)];
        }

        self.gen_assign_stmt(env, acc_var)
    }

    pub fn build_ho_closure_call(
        &mut self,
        env: &mut Env,
        hf: &FnSigInfo,
        acc_var: &str,
    ) -> Vec<Stmt> {
        // Choose a concrete target implementing `Trait0`: either `GenS0<u64>`, `GenS0<str>`, or `u64`!
        let gsid = self.tg.generic_structs[0];
        let gs_arity = self.tg.tt.structs[gsid].type_params.len();
        let (target_ty, is_struct_with_tag) = if gs_arity == 1 && self.rng.gen_bool(0.75) {
            let inner = if self.rng.gen_bool(0.6) {
                Ty::u64()
            } else {
                Ty::str_ty()
            };
            (Ty::GenericStruct(gsid, vec![inner]), true)
        } else {
            (Ty::u64(), false)
        };

        let tgt_name = env.fresh_var("hot");
        let cap_name = env.fresh_var("hoc");
        let tgt_init = self.expr_synth().gen_expr(env, &target_ty, None, 1).expr;
        let cap_init = self.expr_synth().gen_expr(env, &Ty::u64(), None, 1).expr;
        let salt_expr = self.expr_synth().gen_expr(env, &Ty::u64(), None, 1).expr;

        // Closure captures `cap_name` (immutable read) and mutates parameter `mut x`!
        let closure_body = if is_struct_with_tag {
            Block::with_tail(
                vec![Stmt::Assign {
                    place: Place::var("x").field("tag"),
                    op: AssignOp::Assign,
                    value: Expr::HashMix(
                        Box::new(Expr::Place(Place::var("x").field("tag"))),
                        Box::new(Expr::Binary(
                            BinOp::BitXor,
                            Box::new(Expr::Place(Place::var("s"))),
                            Box::new(Expr::Place(Place::var(cap_name.clone()))),
                        )),
                    ),
                }],
                Expr::Place(Place::var("x").field("tag")),
            )
        } else {
            Block::with_tail(
                vec![Stmt::Assign {
                    place: Place::var("x"),
                    op: AssignOp::Assign,
                    value: Expr::HashMix(
                        Box::new(Expr::Place(Place::var("x"))),
                        Box::new(Expr::Binary(
                            BinOp::BitXor,
                            Box::new(Expr::Place(Place::var("s"))),
                            Box::new(Expr::Place(Place::var(cap_name.clone()))),
                        )),
                    ),
                }],
                Expr::Place(Place::var("x")),
            )
        };

        let call = Expr::GenericCall {
            callee: hf.name.clone(),
            type_args: vec![target_ty.clone()],
            args: vec![
                CallArg::by_mut(Expr::Place(Place::var(tgt_name.clone()))),
                CallArg::borrow(salt_expr),
                CallArg::borrow(Expr::Closure {
                    params: vec![
                        (ParamMode::Mut, "x".into()),
                        (ParamMode::Borrow, "s".into()),
                    ],
                    body: Box::new(closure_body),
                }),
            ],
            try_q: false,
        };

        // Keep `tgt_name` and `cap_name` scoped cleanly in a block statement.
        vec![Stmt::Expr(Expr::BlockExpr(Box::new(Block::with_tail(
            vec![
                Stmt::Let {
                    name: cap_name,
                    ty: Ty::u64(),
                    init: cap_init,
                },
                Stmt::Let {
                    name: tgt_name,
                    ty: target_ty,
                    init: tgt_init,
                },
                mix_into(acc_var, call),
            ],
            Expr::Lit(Literal::Unit),
        ))))]
    }

    pub fn build_view_enum_call(
        &mut self,
        env: &mut Env,
        vf: &FnSigInfo,
        acc_var: &str,
    ) -> Vec<Stmt> {
        let geid = self.tg.generic_enum.unwrap();
        let mut a_cands = vec![Ty::u64()];
        if let Some(tm0) = self.tg.traits.first() {
            for &sid in &tm0.impl_structs {
                a_cands.push(Ty::Struct(sid));
            }
        }
        let a_ty = a_cands[self.rng.gen_range(0..a_cands.len())].clone();
        let enum_ty = Ty::GenericEnum(geid, vec![a_ty.clone(), Ty::str_ty()]);
        let ev_name = env.fresh_var("ge");
        let ev_init = self.expr_synth().gen_expr(env, &enum_ty, None, 1).expr;
        let salt = self.expr_synth().gen_expr(env, &Ty::u64(), None, 1).expr;

        let call = Expr::GenericCall {
            callee: vf.name.clone(),
            type_args: vec![a_ty],
            args: vec![
                CallArg::borrow(Expr::Place(Place::var(ev_name.clone()))),
                CallArg::borrow(salt),
            ],
            try_q: false,
        };

        env.declare(
            ev_name.clone(),
            enum_ty.clone(),
            BindingState::LiveOwned,
            None,
            None,
        );
        vec![
            Stmt::Let {
                name: ev_name,
                ty: enum_ty,
                init: ev_init,
            },
            mix_into(acc_var, call),
        ]
    }

    /// Synthesize a structured concurrency `scope { fork ... all { ... } Task.join_ok(move t) }`
    /// block passing aligned/generic values across tasks cleanly (100% deterministic for PoolTasks!).
    pub fn gen_concurrency_scope_stmt(&mut self, env: &mut Env, acc_var: &str) -> Vec<Stmt> {
        env.scope_blocks_emitted += 1;
        let max_conc = if self.rng.gen_bool(0.50) {
            Some(self.rng.gen_range(2u32..=4u32))
        } else {
            None
        };
        // Give each concurrent `fork` / `all` arm its own distinct captured `u64` seed so no
        // local is captured by multiple concurrent closures.
        let s1_name = env.fresh_var("cs");
        let s2_name = env.fresh_var("cs");
        let sa_name = env.fresh_var("cs");
        let sb_name = env.fresh_var("cs");
        let s1_val = self.expr_synth().gen_expr(env, &Ty::u64(), None, 1).expr;
        let s2_val = self.expr_synth().gen_expr(env, &Ty::u64(), None, 1).expr;
        let sa_val = self.expr_synth().gen_expr(env, &Ty::u64(), None, 1).expr;
        let sb_val = self.expr_synth().gen_expr(env, &Ty::u64(), None, 1).expr;

        let mut scope_stmts = Vec::new();
        let mut join_mixes = Vec::new();

        // Task 1: Pass a generic struct across `fork`/`join_ok`!
        // Respect Blood runtime's `task_box_open` max alignment <= 16:
        // - If `align <= 16`, return `GenS0<u64>` directly by value.
        // - If `align > 16` (`@align(32)` or `@align(64)`), return `Box<GenS0<u64>>` (exercising Box + @align + fork!).
        let t1_name = env.fresh_var("tk");
        if let Some(&gs0) = self.tg.generic_structs.first() {
            let gs_def = self.tg.tt.structs[gs0].clone();
            let gs_args: Vec<Ty> = gs_def.type_params.iter().map(|_| Ty::u64()).collect();
            let gs_ty = Ty::GenericStruct(gs0, gs_args.clone());
            let mut fork_env = Env::new();
            fork_env.declare(
                s1_name.clone(),
                Ty::u64(),
                BindingState::ReadOnly,
                Some(Interval::top(PrimTy::U64)),
                None,
            );
            let gs_init = self
                .expr_synth()
                .gen_expr(&mut fork_env, &gs_ty, None, 1)
                .expr;

            if ty_max_align(&gs_ty, &self.tg.tt) <= 16 {
                let res_name = env.fresh_var("gr");
                scope_stmts.push(Stmt::Let {
                    name: t1_name.clone(),
                    ty: Ty::Inferred,
                    init: Expr::Fork(Box::new(Block::with_tail(vec![], gs_init))),
                });
                let h = self.expr_synth().hash_expr(
                    Expr::Place(Place::var(res_name.clone())),
                    &gs_ty,
                    env,
                );
                join_mixes.push(Stmt::Let {
                    name: res_name,
                    ty: gs_ty,
                    init: Expr::BuiltinCall {
                        path: "std.tasks.Task.join_ok".into(),
                        is_service: false,
                        args: vec![CallArg::by_move(Expr::Place(Place::var(t1_name)))],
                        try_q: false,
                    },
                });
                join_mixes.push(mix_into(acc_var, h));
            } else {
                // Over-aligned (`@align(32|64)`) generic struct transferred via `Box.new(move g)`!
                let box_ty = Ty::Box(Box::new(gs_ty.clone()));
                let tmp_g = env.fresh_var("og");
                let res_name = env.fresh_var("gbr");
                scope_stmts.push(Stmt::Let {
                    name: t1_name.clone(),
                    ty: Ty::Inferred,
                    init: Expr::Fork(Box::new(Block::with_tail(
                        vec![Stmt::Let {
                            name: tmp_g.clone(),
                            ty: gs_ty,
                            init: gs_init,
                        }],
                        Expr::BuiltinCall {
                            path: "Box.new".into(),
                            is_service: false,
                            args: vec![CallArg::by_move(Expr::Place(Place::var(tmp_g)))],
                            try_q: false,
                        },
                    ))),
                });
                let h = self.expr_synth().hash_expr(
                    Expr::Place(Place::var(res_name.clone())),
                    &box_ty,
                    env,
                );
                join_mixes.push(Stmt::Let {
                    name: res_name,
                    ty: box_ty,
                    init: Expr::BuiltinCall {
                        path: "std.tasks.Task.join_ok".into(),
                        is_service: false,
                        args: vec![CallArg::by_move(Expr::Place(Place::var(t1_name)))],
                        try_q: false,
                    },
                });
                join_mixes.push(mix_into(acc_var, h));
            }
        }

        // Task 2: Concrete struct (wrapping in `Box.new` whenever transitive `ty_max_align > 16`)
        // or pure `u64` worker computation!
        let t2_name = env.fresh_var("tk");
        if !self.tg.concrete_structs.is_empty() && self.rng.gen_bool(0.55) {
            let sid =
                self.tg.concrete_structs[self.rng.gen_range(0..self.tg.concrete_structs.len())];
            let st_ty = Ty::Struct(sid);
            let mut fork_env = Env::new();
            fork_env.declare(
                s2_name.clone(),
                Ty::u64(),
                BindingState::ReadOnly,
                Some(Interval::top(PrimTy::U64)),
                None,
            );
            let s_init = self
                .expr_synth()
                .gen_expr(&mut fork_env, &st_ty, None, 1)
                .expr;
            if ty_max_align(&st_ty, &self.tg.tt) <= 16 {
                let res_name = env.fresh_var("sr");
                scope_stmts.push(Stmt::Let {
                    name: t2_name.clone(),
                    ty: Ty::Inferred,
                    init: Expr::Fork(Box::new(Block::with_tail(vec![], s_init))),
                });
                let h = self.expr_synth().hash_expr(
                    Expr::Place(Place::var(res_name.clone())),
                    &st_ty,
                    env,
                );
                join_mixes.push(Stmt::Let {
                    name: res_name,
                    ty: st_ty,
                    init: Expr::BuiltinCall {
                        path: "std.tasks.Task.join_ok".into(),
                        is_service: false,
                        args: vec![CallArg::by_move(Expr::Place(Place::var(t2_name)))],
                        try_q: false,
                    },
                });
                join_mixes.push(mix_into(acc_var, h));
            } else {
                let box_ty = Ty::Box(Box::new(st_ty.clone()));
                let tmp_s = env.fresh_var("os");
                let res_name = env.fresh_var("sbr");
                scope_stmts.push(Stmt::Let {
                    name: t2_name.clone(),
                    ty: Ty::Inferred,
                    init: Expr::Fork(Box::new(Block::with_tail(
                        vec![Stmt::Let {
                            name: tmp_s.clone(),
                            ty: st_ty,
                            init: s_init,
                        }],
                        Expr::BuiltinCall {
                            path: "Box.new".into(),
                            is_service: false,
                            args: vec![CallArg::by_move(Expr::Place(Place::var(tmp_s)))],
                            try_q: false,
                        },
                    ))),
                });
                let h = self.expr_synth().hash_expr(
                    Expr::Place(Place::var(res_name.clone())),
                    &box_ty,
                    env,
                );
                join_mixes.push(Stmt::Let {
                    name: res_name,
                    ty: box_ty,
                    init: Expr::BuiltinCall {
                        path: "std.tasks.Task.join_ok".into(),
                        is_service: false,
                        args: vec![CallArg::by_move(Expr::Place(Place::var(t2_name)))],
                        try_q: false,
                    },
                });
                join_mixes.push(mix_into(acc_var, h));
            }
        } else {
            let salt = self.rng.gen_range(1u64..1000u64);
            let res_name = env.fresh_var("ur");
            scope_stmts.push(Stmt::Let {
                name: t2_name.clone(),
                ty: Ty::Inferred,
                init: Expr::Fork(Box::new(Block::with_tail(
                    vec![],
                    Expr::HashMix(
                        Box::new(Expr::Place(Place::var(s2_name.clone()))),
                        Box::new(Expr::Lit(Literal::U64(salt))),
                    ),
                ))),
            });
            join_mixes.push(Stmt::Let {
                name: res_name.clone(),
                ty: Ty::u64(),
                init: Expr::BuiltinCall {
                    path: "std.tasks.Task.join_ok".into(),
                    is_service: false,
                    args: vec![CallArg::by_move(Expr::Place(Place::var(t2_name)))],
                    try_q: false,
                },
            });
            join_mixes.push(mix_into(acc_var, Expr::Place(Place::var(res_name))));
        }

        // Concurrent `all { e0, e1 }` tuple join!
        let a0 = env.fresh_var("aa");
        let a1 = env.fresh_var("ab");
        let c0 = self.rng.gen_range(10u64..500u64);
        let c1 = self.rng.gen_range(501u64..1000u64);
        scope_stmts.push(Stmt::LetTuple {
            names: vec![a0.clone(), a1.clone()],
            init: Expr::All(vec![
                Expr::HashMix(
                    Box::new(Expr::Place(Place::var(sa_name.clone()))),
                    Box::new(Expr::Lit(Literal::U64(c0))),
                ),
                Expr::HashMix(
                    Box::new(Expr::Place(Place::var(sb_name.clone()))),
                    Box::new(Expr::Lit(Literal::U64(c1))),
                ),
            ]),
        });

        scope_stmts.extend(join_mixes);
        scope_stmts.push(mix_into(acc_var, Expr::Place(Place::var(a0))));
        scope_stmts.push(mix_into(acc_var, Expr::Place(Place::var(a1))));

        vec![
            Stmt::Let {
                name: s1_name,
                ty: Ty::u64(),
                init: s1_val,
            },
            Stmt::Let {
                name: s2_name,
                ty: Ty::u64(),
                init: s2_val,
            },
            Stmt::Let {
                name: sa_name,
                ty: Ty::u64(),
                init: sa_val,
            },
            Stmt::Let {
                name: sb_name,
                ty: Ty::u64(),
                init: sb_val,
            },
            Stmt::Scope {
                max_concurrency: max_conc,
                body: Block::from_stmts(scope_stmts),
            },
        ]
    }

    /// Sample a randomized Blood type for a new local `let` binding.
    fn sample_local_ty(&mut self, const_only: bool) -> Ty {
        if const_only {
            let roll = self.rng.gen_range(0..100);
            if roll < 58 {
                return Ty::Prim(ALL_INT_TYS[self.rng.gen_range(0..ALL_INT_TYS.len())]);
            } else if roll < 68 {
                return Ty::bool();
            } else if roll < 80 && !self.tg.refined_meta.is_empty() {
                let rid =
                    self.tg.refined_meta[self.rng.gen_range(0..self.tg.refined_meta.len())].id;
                return Ty::Refined(rid);
            } else if roll < 90 {
                let p = ALL_INT_TYS[self.rng.gen_range(0..ALL_INT_TYS.len())];
                let len = self.rng.gen_range(2..=4);
                return Ty::Array(Box::new(Ty::Prim(p)), len);
            } else {
                let cs = self.tg.const_safe_structs();
                if !cs.is_empty() {
                    return Ty::Struct(cs[self.rng.gen_range(0..cs.len())]);
                }
                return Ty::u64();
            }
        }

        let roll = self.rng.gen_range(0..100);
        if roll < 30 {
            Ty::Prim(ALL_INT_TYS[self.rng.gen_range(0..ALL_INT_TYS.len())])
        } else if roll < 36 {
            Ty::bool()
        } else if roll < 44 && !self.tg.refined_meta.is_empty() {
            let rid = self.tg.refined_meta[self.rng.gen_range(0..self.tg.refined_meta.len())].id;
            Ty::Refined(rid)
        } else if roll < 50 {
            Ty::Prim(if self.rng.gen_bool(0.5) {
                PrimTy::F32
            } else {
                PrimTy::F64
            })
        } else if roll < 56 {
            Ty::str_ty()
        } else if roll < 62 {
            Ty::Simd(PrimTy::I32, 4)
        } else if roll < 69 && !self.tg.concrete_structs.is_empty() {
            Ty::Struct(
                self.tg.concrete_structs[self.rng.gen_range(0..self.tg.concrete_structs.len())],
            )
        } else if roll < 76 && !self.tg.generic_structs.is_empty() {
            let gsid =
                self.tg.generic_structs[self.rng.gen_range(0..self.tg.generic_structs.len())];
            let arity = self.tg.tt.structs[gsid].type_params.len();
            let args: Vec<Ty> = (0..arity)
                .map(|_| match self.rng.gen_range(0..3) {
                    0 => Ty::u64(),
                    1 => Ty::str_ty(),
                    _ => {
                        if let Some(&sid) =
                            self.tg.traits.first().and_then(|t| t.impl_structs.first())
                        {
                            Ty::Struct(sid)
                        } else {
                            Ty::u64()
                        }
                    }
                })
                .collect();
            Ty::GenericStruct(gsid, args)
        } else if roll < 82 && !self.tg.concrete_enums.is_empty() {
            Ty::Enum(self.tg.concrete_enums[self.rng.gen_range(0..self.tg.concrete_enums.len())])
        } else if roll < 88 {
            let p = ALL_INT_TYS[self.rng.gen_range(0..ALL_INT_TYS.len())];
            let len = self.rng.gen_range(3..=5);
            Ty::Array(Box::new(Ty::Prim(p)), len)
        } else if roll < 94 {
            let elem = if self.rng.gen_bool(0.65) {
                Ty::u64()
            } else {
                Ty::Prim(PrimTy::I32)
            };
            Ty::Vec(Box::new(elem))
        } else {
            let p = ALL_INT_TYS[self.rng.gen_range(0..ALL_INT_TYS.len())];
            Ty::Option(Box::new(Ty::Prim(p)))
        }
    }
}
