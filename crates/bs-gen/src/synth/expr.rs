//! Recursive, depth-bounded, interval- and ownership-aware Blood expression synthesizer.

use crate::synth::config::SynthConfig;
use crate::synth::env::{BindingState, Env, Interval};
use crate::synth::type_graph::{hash_value_expr, int_lit, safe_cast_int, subst_ty, TypeGraph};
use bs_ast::{
    BinOp, Block, CallArg, EnumId, Expr, Literal, MatchArm, ParamMode, Pattern, Place, PrimTy,
    SafeOp, Stmt, Ty, UnOp, ALL_INT_TYS,
};
use rand::Rng;
use rand_chacha::ChaCha8Rng;

/// Classification of synthesized helper functions in the acyclic call DAG.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FnKind {
    PureConst,
    Regular,
    GenericTrait,
    HigherOrder,
    ViewEnum,
    Arena,
    Concurrency,
}

/// Signature metadata of an earlier function in the acyclic call DAG.
#[derive(Debug, Clone)]
pub struct FnSigInfo {
    pub name: String,
    pub kind: FnKind,
    pub type_params: Vec<(String, Vec<String>)>,
    /// `(param_name, ty, mode, optional_requires_interval)`.
    pub params: Vec<(String, Ty, ParamMode, Option<Interval>)>,
    pub ret_ty: Ty,
    pub ret_interval: Option<Interval>,
    pub needs: Vec<String>,
    pub fails: Vec<EnumId>,
    pub is_const_eligible: bool,
}

/// Synthesized expression paired with its static Blood type, proven integer interval, and min length.
#[derive(Debug, Clone)]
pub struct TypedExpr {
    pub expr: Expr,
    pub ty: Ty,
    pub interval: Option<Interval>,
    pub min_len: Option<usize>,
}

impl TypedExpr {
    pub fn plain(expr: Expr, ty: Ty) -> Self {
        Self {
            expr,
            ty,
            interval: None,
            min_len: None,
        }
    }
}

/// Recursive Blood expression synthesizer enforcing Blood Rules 1-16 and sound integer intervals.
pub struct ExprSynth<'a> {
    pub tg: &'a TypeGraph,
    pub cfg: &'a SynthConfig,
    pub fns: &'a [FnSigInfo],
    pub consts: &'a [(String, Ty, Option<Interval>)],
    pub rng: &'a mut ChaCha8Rng,
}

impl<'a> ExprSynth<'a> {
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

    /// Synthesize a well-typed, trap-free expression of `target_ty` bounded by `depth`.
    /// If `req_iv` is `Some(iv)` and `target_ty` is an integer `PrimTy`, the result is
    /// guaranteed to have static interval `⊆ iv`.
    pub fn gen_expr(
        &mut self,
        env: &mut Env,
        target_ty: &Ty,
        req_iv: Option<Interval>,
        depth: usize,
    ) -> TypedExpr {
        match target_ty {
            Ty::Prim(p) if p.is_int() => self.gen_int_expr(env, *p, req_iv, depth),
            Ty::Prim(p) if p.is_float() => self.gen_float_expr(env, *p, depth),
            Ty::Prim(PrimTy::Bool) => self.gen_bool_expr(env, depth),
            Ty::Prim(PrimTy::Str) => self.gen_str_expr(env, depth),
            Ty::Prim(PrimTy::Unit) => TypedExpr::plain(Expr::Lit(Literal::Unit), Ty::unit()),
            Ty::Refined(rid) => self.gen_refined_expr(env, *rid, depth),
            Ty::Simd(PrimTy::I32, 4) => self.gen_simd_i32x4(env, depth),
            Ty::Array(inner, len) => self.gen_array_expr(env, inner, *len, depth),
            Ty::Tuple(elems) => self.gen_tuple_expr(env, elems, depth),
            Ty::Option(inner) => self.gen_option_expr(env, inner, depth),
            Ty::Vec(inner) => self.gen_vec_expr(env, inner, depth),
            Ty::Box(inner) => self.gen_box_expr(env, inner, depth),
            Ty::Struct(sid) => self.gen_struct_expr(env, *sid, depth),
            Ty::GenericStruct(sid, args) => self.gen_generic_struct_expr(env, *sid, args, depth),
            Ty::Enum(eid) => self.gen_enum_expr(env, *eid, depth),
            Ty::GenericEnum(eid, args) => self.gen_generic_enum_expr(env, *eid, args, depth),
            _ => TypedExpr::plain(Expr::Lit(Literal::Unit), target_ty.clone()),
        }
    }

    /// Synthesize a guaranteed-trap-free integer expression of type `p`.
    fn gen_int_expr(
        &mut self,
        env: &mut Env,
        p: PrimTy,
        req_iv: Option<Interval>,
        depth: usize,
    ) -> TypedExpr {
        if let Some(req) = req_iv {
            return self.gen_bounded_int_expr(env, p, req, depth);
        }

        // Leaf case or probabilistic early stop.
        if depth == 0 || self.rng.gen_bool(0.28) {
            return self.gen_int_leaf(env, p);
        }

        let roll = self.rng.gen_range(0..100);
        if roll < 38 {
            self.gen_int_arith(env, p, depth - 1)
        } else if roll < 50 {
            self.gen_int_bitwise(env, p, depth - 1)
        } else if roll < 58 {
            self.gen_int_unary(env, p, depth - 1)
        } else if roll < 66 {
            self.gen_int_cast(env, p, depth - 1)
        } else if roll < 74 {
            self.gen_int_if(env, p, None, depth - 1)
        } else if roll < 82 && p == PrimTy::U64 && !env.in_match_guard {
            if let Some(call) = self.try_gen_dag_call(env, &Ty::u64(), depth - 1) {
                call
            } else {
                self.gen_int_arith(env, p, depth - 1)
            }
        } else if roll < 89 && p == PrimTy::U64 && !env.in_const_fn && !env.in_match_guard {
            if let Some(tc) = self.try_gen_trait_or_service_call(env, depth - 1) {
                tc
            } else {
                self.gen_int_arith(env, p, depth - 1)
            }
        } else if roll < 95 {
            if let Some(idx_e) = self.try_gen_indexed_int_read(env, p) {
                idx_e
            } else {
                self.gen_int_arith(env, p, depth - 1)
            }
        } else {
            self.gen_int_leaf(env, p)
        }
    }

    /// Synthesize an integer expression of type `p` whose runtime value is 100% proven within `req`.
    fn gen_bounded_int_expr(
        &mut self,
        env: &mut Env,
        p: PrimTy,
        req: Interval,
        depth: usize,
    ) -> TypedExpr {
        // 1. Check live readable variables of type `p` whose interval is already a subset of `req`.
        let matching_vars: Vec<(String, Interval)> = env
            .all_vars()
            .filter(|v| {
                !matches!(v.state, BindingState::Moved)
                    && v.ty == Ty::Prim(p)
                    && v.interval.is_some_and(|iv| iv.is_subset_of(req))
            })
            .map(|v| (v.name.clone(), v.interval.unwrap()))
            .collect();

        if !matching_vars.is_empty() && self.rng.gen_bool(0.55) {
            let (name, iv) = &matching_vars[self.rng.gen_range(0..matching_vars.len())];
            return TypedExpr {
                expr: Expr::Place(Place::var(name.clone())),
                ty: Ty::Prim(p),
                interval: Some(*iv),
                min_len: None,
            };
        }

        // 2. Check live refined locals with matching base type and interval subset of `req`.
        let matching_refined: Vec<(String, Interval)> = env
            .all_vars()
            .filter_map(|v| {
                if matches!(v.state, BindingState::Moved) {
                    return None;
                }
                if let Ty::Refined(rid) = v.ty {
                    let rm = &self.tg.refined_meta[rid];
                    if rm.base_ty == p && rm.valid_iv.is_subset_of(req) {
                        return Some((v.name.clone(), rm.valid_iv));
                    }
                }
                None
            })
            .collect();
        if !matching_refined.is_empty() && self.rng.gen_bool(0.45) {
            let (name, iv) =
                matching_refined[self.rng.gen_range(0..matching_refined.len())].clone();
            let coerced = env.fresh_var("_rc");
            return TypedExpr {
                expr: Expr::BlockExpr(Box::new(Block::with_tail(
                    vec![Stmt::Let {
                        name: coerced.clone(),
                        ty: Ty::Prim(p),
                        init: Expr::Place(Place::var(name)),
                    }],
                    Expr::Place(Place::var(coerced)),
                ))),
                ty: Ty::Prim(p),
                interval: Some(iv),
                min_len: None,
            };
        }

        // 3. Dynamic modular clamping with RAW `%` and `+` when `req` is non-negative and fits.
        if depth > 0 && req.lo >= 0 && req.hi > req.lo {
            let span = req.hi - req.lo + 1;
            let (_, pmax) = Interval::prim_bounds(p).unwrap_or((0, 0));
            if span >= 2 && span <= pmax && p.is_unsigned() {
                let raw_src = self.gen_int_leaf(env, p);
                let span_iv = Interval::point(span);
                if let Some(rem_iv) = Interval::raw_rem(
                    p,
                    raw_src.interval.unwrap_or_else(|| Interval::top(p)),
                    span_iv,
                ) {
                    let rem_expr = Expr::Binary(
                        BinOp::Rem,
                        Box::new(raw_src.expr),
                        Box::new(Expr::Lit(int_lit(p, span))),
                    );
                    if req.lo == 0 {
                        return TypedExpr {
                            expr: rem_expr,
                            ty: Ty::Prim(p),
                            interval: Some(rem_iv),
                            min_len: None,
                        };
                    } else if let Some(add_iv) =
                        Interval::raw_add(p, rem_iv, Interval::point(req.lo))
                    {
                        if add_iv.is_subset_of(req) {
                            return TypedExpr {
                                expr: Expr::Binary(
                                    BinOp::Add,
                                    Box::new(rem_expr),
                                    Box::new(Expr::Lit(int_lit(p, req.lo))),
                                ),
                                ty: Ty::Prim(p),
                                interval: Some(add_iv),
                                min_len: None,
                            };
                        }
                    }
                }
            }
        }

        // 4. Conditional choice between two bounded sub-expressions.
        if depth > 0 && self.rng.gen_bool(0.30) {
            return self.gen_int_if(env, p, Some(req), depth - 1);
        }

        // 5. Fallback: pick an exact literal inside `[req.lo, req.hi]`.
        let val = self.sample_in_interval(req);
        TypedExpr {
            expr: Expr::Lit(int_lit(p, val)),
            ty: Ty::Prim(p),
            interval: Some(Interval::point(val)),
            min_len: None,
        }
    }

    fn gen_int_leaf(&mut self, env: &mut Env, p: PrimTy) -> TypedExpr {
        // 1. Live variable of exact type `p`
        let live: Vec<(String, Option<Interval>)> = env
            .all_vars()
            .filter(|v| !matches!(v.state, BindingState::Moved) && v.ty == Ty::Prim(p))
            .map(|v| (v.name.clone(), v.interval))
            .collect();
        if !live.is_empty() && self.rng.gen_bool(0.48) {
            let (name, iv) = &live[self.rng.gen_range(0..live.len())];
            return TypedExpr {
                expr: Expr::Place(Place::var(name.clone())),
                ty: Ty::Prim(p),
                interval: *iv,
                min_len: None,
            };
        }

        // 2. Live struct field or tuple element of type `p`
        let field_places = self.collect_int_subplaces(env, p);
        if !field_places.is_empty() && self.rng.gen_bool(0.35) {
            let place = field_places[self.rng.gen_range(0..field_places.len())].clone();
            return TypedExpr {
                expr: Expr::Place(place),
                ty: Ty::Prim(p),
                interval: Some(Interval::top(p)),
                min_len: None,
            };
        }

        // 3. Live refined local whose `base_ty == p` (zero identity cast!)
        let ref_vars: Vec<(String, Interval)> = env
            .all_vars()
            .filter_map(|v| {
                if matches!(v.state, BindingState::Moved) {
                    return None;
                }
                if let Ty::Refined(rid) = v.ty {
                    let rm = &self.tg.refined_meta[rid];
                    if rm.base_ty == p {
                        return Some((v.name.clone(), rm.valid_iv));
                    }
                }
                None
            })
            .collect();
        if !ref_vars.is_empty() && self.rng.gen_bool(0.35) {
            let (name, iv) = ref_vars[self.rng.gen_range(0..ref_vars.len())].clone();
            let coerced = env.fresh_var("_rc");
            return TypedExpr {
                expr: Expr::BlockExpr(Box::new(Block::with_tail(
                    vec![Stmt::Let {
                        name: coerced.clone(),
                        ty: Ty::Prim(p),
                        init: Expr::Place(Place::var(name)),
                    }],
                    Expr::Place(Place::var(coerced)),
                ))),
                ty: Ty::Prim(p),
                interval: Some(iv),
                min_len: None,
            };
        }

        // 4. Top-level const ref if matching `p`
        let matching_consts: Vec<&(String, Ty, Option<Interval>)> = self
            .consts
            .iter()
            .filter(|(_, ty, _)| *ty == Ty::Prim(p))
            .collect();
        if !matching_consts.is_empty() && !env.in_const_fn && self.rng.gen_bool(0.25) {
            let (cname, _, iv) = matching_consts[self.rng.gen_range(0..matching_consts.len())];
            return TypedExpr {
                expr: Expr::ConstRef(cname.clone()),
                ty: Ty::Prim(p),
                interval: iv.or_else(|| Some(Interval::top(p))),
                min_len: None,
            };
        }

        // 5. Raw/safe array or Vec element read
        if self.rng.gen_bool(0.25) {
            if let Some(idx_e) = self.try_gen_indexed_int_read(env, p) {
                return idx_e;
            }
        }

        // 6. Interesting integer literal (biased toward small bounded values so parent ops prove raw safety!)
        let v = self.sample_int_lit_value(p);
        TypedExpr {
            expr: Expr::Lit(int_lit(p, v)),
            ty: Ty::Prim(p),
            interval: Some(Interval::point(v)),
            min_len: None,
        }
    }

    /// Synthesize integer binary arithmetic, emitting RAW checked `Expr::Binary` whenever
    /// our closed interval transfer proves 100% trap-free execution!
    fn gen_int_arith(&mut self, env: &mut Env, p: PrimTy, depth: usize) -> TypedExpr {
        let ops = [
            (BinOp::Add, SafeOp::Add),
            (BinOp::Sub, SafeOp::Sub),
            (BinOp::Mul, SafeOp::Mul),
            (BinOp::Div, SafeOp::Div),
            (BinOp::Rem, SafeOp::Rem),
            (BinOp::Shl, SafeOp::Shl),
            (BinOp::Shr, SafeOp::Shr),
        ];
        let (bin_op, safe_op) = ops[self.rng.gen_range(0..ops.len())];
        let bits = p.bit_width() as i128;
        let (pmin, pmax) = Interval::prim_bounds(p).unwrap();

        // Bias sub-expression ranges when aiming for interval-proven raw checked ops.
        let aim_raw = self.rng.gen_bool(self.cfg.prefer_raw_checked_prob);
        let (lhs, rhs) = match bin_op {
            BinOp::Div | BinOp::Rem if aim_raw => {
                let l_req = if p.is_signed() {
                    Some(Interval::new((pmin + 1).max(-500), pmax.min(500)))
                } else {
                    Some(Interval::new(0, pmax.min(1000)))
                };
                let r_req = Some(Interval::new(1, pmax.min(29)));
                let l = self.gen_int_expr(env, p, l_req, depth);
                let r = self.gen_int_expr(env, p, r_req, depth);
                (l, r)
            }
            BinOp::Shl if aim_raw => {
                let max_sh = (bits - 1).min(3);
                let max_lhs = (pmax >> (max_sh as u32)).min(63);
                let l = self.gen_int_expr(env, p, Some(Interval::new(0, max_lhs.max(0))), depth);
                let r = self.gen_int_expr(env, p, Some(Interval::new(0, max_sh)), depth);
                (l, r)
            }
            BinOp::Shr if aim_raw => {
                let l = self.gen_int_expr(env, p, None, depth);
                let r = self.gen_int_expr(env, p, Some(Interval::new(0, bits - 1)), depth);
                (l, r)
            }
            BinOp::Mul if aim_raw => {
                let cap = match p {
                    PrimTy::I8 => 9,
                    PrimTy::U8 => 14,
                    PrimTy::I16 => 120,
                    PrimTy::U16 => 200,
                    _ => 1000,
                };
                let lo = if p.is_signed() { -cap } else { 0 };
                let l = self.gen_int_expr(env, p, Some(Interval::new(lo, cap)), depth);
                let r = self.gen_int_expr(env, p, Some(Interval::new(lo, cap)), depth);
                (l, r)
            }
            BinOp::Add | BinOp::Sub if aim_raw && self.rng.gen_bool(0.55) => {
                // Guide half the time into safe bounds; otherwise let naturally tracked intervals
                // from path guards, `for` loops, or refined types prove raw safety!
                let cap = match p {
                    PrimTy::I8 => 50,
                    PrimTy::U8 => 100,
                    PrimTy::I16 => 8000,
                    PrimTy::U16 => 20_000,
                    _ => 100_000,
                };
                let (lo_l, hi_l, lo_r, hi_r) = if p.is_signed() {
                    (-cap, cap, -cap, cap)
                } else if bin_op == BinOp::Sub {
                    (cap / 2, cap, 0, cap / 2)
                } else {
                    (0, cap, 0, cap)
                };
                let l = self.gen_int_expr(env, p, Some(Interval::new(lo_l, hi_l)), depth);
                let r = self.gen_int_expr(env, p, Some(Interval::new(lo_r, hi_r)), depth);
                (l, r)
            }
            _ => {
                let l = self.gen_int_expr(env, p, None, depth);
                let r = self.gen_int_expr(env, p, None, depth);
                (l, r)
            }
        };

        let iv_l = lhs.interval.unwrap_or_else(|| Interval::top(p));
        let iv_r = rhs.interval.unwrap_or_else(|| Interval::top(p));
        let proven = match bin_op {
            BinOp::Add => Interval::raw_add(p, iv_l, iv_r),
            BinOp::Sub => Interval::raw_sub(p, iv_l, iv_r),
            BinOp::Mul => Interval::raw_mul(p, iv_l, iv_r),
            BinOp::Div => Interval::raw_div(p, iv_l, iv_r),
            BinOp::Rem => Interval::raw_rem(p, iv_l, iv_r),
            BinOp::Shl => Interval::raw_shl(p, iv_l, iv_r),
            BinOp::Shr => Interval::raw_shr(p, iv_l, iv_r),
            _ => None,
        };

        if let Some(out_iv) = proven {
            if self.rng.gen_bool(self.cfg.prefer_raw_checked_prob) {
                return TypedExpr {
                    expr: Expr::Binary(bin_op, Box::new(lhs.expr), Box::new(rhs.expr)),
                    ty: Ty::Prim(p),
                    interval: Some(out_iv),
                    min_len: None,
                };
            }
        }

        // Inside `@overflow(wrap)`, `+`, `-`, `*`, `<<`, `>>` wrap/mask safely (`/` and `%` stay checked!).
        if env.in_overflow_wrap
            && matches!(
                bin_op,
                BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Shl | BinOp::Shr
            )
            && self.rng.gen_bool(0.75)
        {
            return TypedExpr {
                expr: Expr::Binary(bin_op, Box::new(lhs.expr), Box::new(rhs.expr)),
                ty: Ty::Prim(p),
                interval: Some(Interval::top(p)),
                min_len: None,
            };
        }

        // Unconstrained fallback: 100% trap-free SafeMath prelude helper.
        TypedExpr {
            expr: Expr::SafeMath(safe_op, p, Box::new(lhs.expr), Box::new(rhs.expr)),
            ty: Ty::Prim(p),
            interval: Some(Interval::top(p)),
            min_len: None,
        }
    }

    fn gen_int_bitwise(&mut self, env: &mut Env, p: PrimTy, depth: usize) -> TypedExpr {
        let op = match self.rng.gen_range(0..3) {
            0 => BinOp::BitAnd,
            1 => BinOp::BitOr,
            _ => BinOp::BitXor,
        };
        let l = self.gen_int_expr(env, p, None, depth);
        let r = self.gen_int_expr(env, p, None, depth);
        let iv_l = l.interval.unwrap_or_else(|| Interval::top(p));
        let iv_r = r.interval.unwrap_or_else(|| Interval::top(p));
        let out_iv = match op {
            BinOp::BitAnd => Interval::raw_bitand(p, iv_l, iv_r),
            BinOp::BitOr => Interval::raw_bitor(p, iv_l, iv_r),
            _ => Interval::raw_bitxor(p, iv_l, iv_r),
        };
        TypedExpr {
            expr: Expr::Binary(op, Box::new(l.expr), Box::new(r.expr)),
            ty: Ty::Prim(p),
            interval: Some(out_iv),
            min_len: None,
        }
    }

    fn gen_int_unary(&mut self, env: &mut Env, p: PrimTy, depth: usize) -> TypedExpr {
        let inner = self.gen_int_expr(env, p, None, depth);
        let op = if self.rng.gen_bool(0.50) {
            UnOp::BitNot
        } else {
            UnOp::SafeNeg(p)
        };
        TypedExpr {
            expr: Expr::Unary(op, Box::new(inner.expr)),
            ty: Ty::Prim(p),
            interval: Some(Interval::top(p)),
            min_len: None,
        }
    }

    /// Rule 1: Cast strictly from a DIFFERENT integer `PrimTy` (`src != dst`).
    fn gen_int_cast(&mut self, env: &mut Env, dst: PrimTy, depth: usize) -> TypedExpr {
        let others: Vec<PrimTy> = ALL_INT_TYS.iter().copied().filter(|&q| q != dst).collect();
        let src = others[self.rng.gen_range(0..others.len())];
        let inner = self.gen_int_expr(env, src, None, depth);
        let out_iv = Interval::cast(dst, inner.interval.unwrap_or_else(|| Interval::top(src)));
        TypedExpr {
            expr: Expr::Cast {
                expr: Box::new(inner.expr),
                target: dst,
            },
            ty: Ty::Prim(dst),
            interval: Some(out_iv),
            min_len: None,
        }
    }

    fn gen_int_if(
        &mut self,
        env: &mut Env,
        p: PrimTy,
        req_iv: Option<Interval>,
        depth: usize,
    ) -> TypedExpr {
        let cond = self.gen_bool_expr(env, depth.min(1));
        env.enter_barrier();
        let then_e = self.gen_int_expr(env, p, req_iv, depth);
        let else_e = self.gen_int_expr(env, p, req_iv, depth);
        env.exit_barrier();
        let iv = match (then_e.interval, else_e.interval) {
            (Some(a), Some(b)) => Some(a.join(b)),
            _ => Some(Interval::top(p)),
        };
        TypedExpr {
            expr: Expr::IfExpr {
                cond: Box::new(cond.expr),
                then_expr: Box::new(then_e.expr),
                else_expr: Box::new(else_e.expr),
            },
            ty: Ty::Prim(p),
            interval: iv,
            min_len: None,
        }
    }

    /// Attempt to read an element from a live `[Prim(p); N]` array or `Vec<Prim(p)>`,
    /// emitting RAW `Place::Index` whenever an index expression is proven `< len`!
    fn try_gen_indexed_int_read(&mut self, env: &mut Env, p: PrimTy) -> Option<TypedExpr> {
        let mut candidates: Vec<(String, usize)> = Vec::new();
        for v in env.all_vars() {
            if matches!(v.state, BindingState::Moved) {
                continue;
            }
            match &v.ty {
                Ty::Array(inner, len) if **inner == Ty::Prim(p) && *len > 0 => {
                    candidates.push((v.name.clone(), *len));
                }
                Ty::Vec(inner) | Ty::Slice(inner) if **inner == Ty::Prim(p) => {
                    if let Some(len) = v.min_len.filter(|&l| l > 0) {
                        candidates.push((v.name.clone(), len));
                    }
                }
                _ => {}
            }
        }
        if candidates.is_empty() {
            return None;
        }
        let (arr_name, len) = candidates[self.rng.gen_range(0..candidates.len())].clone();

        // Prefer a live `u64` variable whose interval proves `can_raw_index(len)`!
        let safe_idx_vars: Vec<String> = env
            .all_vars()
            .filter(|v| {
                !matches!(v.state, BindingState::Moved)
                    && v.ty == Ty::u64()
                    && v.interval.is_some_and(|iv| iv.can_raw_index(len))
            })
            .map(|v| v.name.clone())
            .collect();

        let idx_expr = if !safe_idx_vars.is_empty() && self.rng.gen_bool(0.80) {
            let ivar = &safe_idx_vars[self.rng.gen_range(0..safe_idx_vars.len())];
            Expr::Place(Place::var(ivar.clone()))
        } else if self.rng.gen_bool(0.55) {
            // Bounded raw index expression guaranteed in `0..len`
            let idx_te =
                self.gen_bounded_int_expr(env, PrimTy::U64, Interval::new(0, (len - 1) as i128), 1);
            idx_te.expr
        } else {
            // Fallback: `bs_safe_idx(expr, len)`
            let raw_idx = self.gen_int_leaf(env, PrimTy::U64);
            Expr::SafeIdx {
                idx: Box::new(raw_idx.expr),
                len,
            }
        };

        Some(TypedExpr {
            expr: Expr::Place(Place::var(arr_name).index(idx_expr)),
            ty: Ty::Prim(p),
            interval: Some(Interval::top(p)),
            min_len: None,
        })
    }

    /// Synthesize a call to a compatible helper in the acyclic DAG.
    pub fn try_gen_dag_call(
        &mut self,
        env: &mut Env,
        want_ret: &Ty,
        depth: usize,
    ) -> Option<TypedExpr> {
        // Avoid calling user helpers from inside loop bodies or past per-function budget so
        // nested loops x DAG fanout never exceed the Blood VM step budget.
        if env.in_match_guard || env.loop_depth >= 1 || env.dag_calls_emitted >= env.max_dag_calls {
            return None;
        }
        let compat: Vec<&FnSigInfo> = self
            .fns
            .iter()
            .filter(|f| {
                if f.ret_ty != *want_ret {
                    return false;
                }
                if matches!(f.kind, FnKind::HigherOrder | FnKind::ViewEnum) {
                    return false;
                }
                if env.in_const_fn && !f.is_const_eligible {
                    return false;
                }
                if env.in_defer && !f.fails.is_empty() {
                    return false;
                }
                if !f.needs.iter().all(|n| env.active_services.contains(n)) {
                    return false;
                }
                true
            })
            .collect();
        if compat.is_empty() {
            return None;
        }
        let f = compat[self.rng.gen_range(0..compat.len())].clone();

        if f.kind == FnKind::GenericTrait {
            let res = self.gen_generic_trait_call(env, &f, depth);
            if res.is_some() {
                env.dag_calls_emitted += 1;
            }
            return res;
        }

        // Build arguments while locking any `Mut`/`Move` places to prevent aliasing (Rule 6).
        let mut call_args = Vec::with_capacity(f.params.len());
        let mut locks_added = 0usize;
        let mut moved_vars: Vec<String> = Vec::new();

        for (_, pty, pmode, req_iv) in &f.params {
            match pmode {
                ParamMode::Borrow => {
                    let arg = self.gen_expr(env, pty, *req_iv, depth.min(1));
                    call_args.push(CallArg::borrow(arg.expr));
                }
                ParamMode::Mut => {
                    // Find an unlocked mutable local/param of exact type `pty` (satisfying `req_iv` if any).
                    let cand: Vec<String> = env
                        .all_vars()
                        .filter(|v| {
                            v.ty == *pty
                                && env.can_mutate(&Place::var(v.name.clone()))
                                && match req_iv {
                                    Some(req) => v.interval.is_some_and(|iv| iv.is_subset_of(*req)),
                                    None => true,
                                }
                        })
                        .map(|v| v.name.clone())
                        .collect();
                    if cand.is_empty() {
                        env.pop_locks(locks_added);
                        return None;
                    }
                    let vname = cand[self.rng.gen_range(0..cand.len())].clone();
                    env.push_lock(Place::var(vname.clone()));
                    locks_added += 1;
                    call_args.push(CallArg::by_mut(Expr::Place(Place::var(vname))));
                }
                ParamMode::Move => {
                    // Prefer moving an eligible local var if one satisfies `can_move` + `req_iv`;
                    // otherwise synthesize a fresh temporary expression!
                    let cand: Vec<String> = env
                        .all_vars()
                        .filter(|v| {
                            v.ty == *pty
                                && env.can_move(&Place::var(v.name.clone()), &self.tg.tt)
                                && match req_iv {
                                    Some(req) => v.interval.is_some_and(|iv| iv.is_subset_of(*req)),
                                    None => true,
                                }
                        })
                        .map(|v| v.name.clone())
                        .collect();
                    if !cand.is_empty() && self.rng.gen_bool(0.55) {
                        let vname = cand[self.rng.gen_range(0..cand.len())].clone();
                        env.push_lock(Place::var(vname.clone()));
                        locks_added += 1;
                        moved_vars.push(vname.clone());
                        call_args.push(CallArg::by_move(Expr::Place(Place::var(vname))));
                    } else {
                        let arg = self.gen_expr(env, pty, *req_iv, depth.min(1));
                        call_args.push(CallArg::by_move(arg.expr));
                    }
                }
            }
        }

        // Release temporary call locks, widen mutated vars, and mark moved affine locals dead.
        env.pop_locks(locks_added);
        for a in &call_args {
            if a.mode == ParamMode::Mut {
                if let Expr::Place(p) = &a.expr {
                    env.widen_var_interval(p.root_var());
                }
            }
        }
        for mv in moved_vars {
            env.mark_moved(&mv, &self.tg.tt);
        }
        env.dag_calls_emitted += 1;

        let can_propagate = !f.fails.is_empty()
            && f.fails.iter().all(|e| env.active_fails.contains(e))
            && !env.in_defer;

        if f.fails.is_empty() {
            Some(TypedExpr {
                expr: Expr::UserCall {
                    callee: f.name,
                    args: call_args,
                    try_q: false,
                },
                ty: f.ret_ty,
                interval: f.ret_interval,
                min_len: None,
            })
        } else if can_propagate && self.rng.gen_bool(0.45) {
            Some(TypedExpr {
                expr: Expr::UserCall {
                    callee: f.name,
                    args: call_args,
                    try_q: true,
                },
                ty: f.ret_ty,
                interval: f.ret_interval,
                min_len: None,
            })
        } else {
            // Wrap failing call in exhaustive `try { f(...)? } catch { ... }`!
            let eid = f.fails[0];
            let call_expr = Expr::UserCall {
                callee: f.name,
                args: call_args,
                try_q: true,
            };
            let catch_arms = self.build_error_catch_arms(eid, &f.ret_ty);
            Some(TypedExpr {
                expr: Expr::TryCatch {
                    try_blk: Box::new(Block::with_tail(vec![], call_expr)),
                    catch_arms,
                },
                ty: f.ret_ty.clone(),
                interval: f.ret_ty.prim_int().map(Interval::top),
                min_len: None,
            })
        }
    }

    fn gen_generic_trait_call(
        &mut self,
        env: &mut Env,
        f: &FnSigInfo,
        depth: usize,
    ) -> Option<TypedExpr> {
        if self.tg.traits.is_empty() {
            return None;
        }
        // Build concrete types satisfying `Trait0` (u64, str, concrete structs, blanket GenS0<u64>).
        let mut trait0_tys: Vec<Ty> = vec![Ty::u64(), Ty::str_ty()];
        for &sid in &self.tg.traits[0].impl_structs {
            trait0_tys.push(Ty::Struct(sid));
        }
        if let Some(&gs0) = self.tg.traits[0].blanket_structs.first() {
            let arity = self.tg.tt.structs[gs0].type_params.len();
            if arity == 1 {
                trait0_tys.push(Ty::GenericStruct(gs0, vec![Ty::u64()]));
                trait0_tys.push(Ty::GenericStruct(gs0, vec![Ty::str_ty()]));
            } else if arity == 2 {
                trait0_tys.push(Ty::GenericStruct(gs0, vec![Ty::u64(), Ty::str_ty()]));
            }
        }

        let mut type_args = Vec::with_capacity(f.type_params.len());
        let tp_names: Vec<String> = f.type_params.iter().map(|(n, _)| n.clone()).collect();
        for _ in &f.type_params {
            let ty = trait0_tys[self.rng.gen_range(0..trait0_tys.len())].clone();
            type_args.push(ty);
        }

        let mut args = Vec::with_capacity(f.params.len());
        for (_, pty, _, req_iv) in &f.params {
            let conc_ty = subst_ty(pty, &tp_names, &type_args);
            let te = self.gen_expr(env, &conc_ty, *req_iv, depth.min(1));
            args.push(CallArg::borrow(te.expr));
        }

        Some(TypedExpr {
            expr: Expr::GenericCall {
                callee: f.name.clone(),
                type_args,
                args,
                try_q: false,
            },
            ty: f.ret_ty.clone(),
            interval: Some(Interval::top(PrimTy::U64)),
            min_len: None,
        })
    }

    /// Build exhaustive catch arms for an error enum returning a safe value of `ret_ty`.
    pub fn build_error_catch_arms(&mut self, eid: EnumId, ret_ty: &Ty) -> Vec<MatchArm> {
        let edef = self.tg.tt.enums[eid].clone();
        let mut arms = Vec::with_capacity(edef.variants.len());
        for (vi, v) in edef.variants.iter().enumerate() {
            let mut bindings = Vec::new();
            let tail = if *ret_ty == Ty::u64() {
                let mut acc = Expr::Lit(Literal::U64(((vi as u64) + 1) * 0x1001));
                for (fi, f) in v.fields.iter().enumerate() {
                    let b = format!("_ce{vi}_{fi}");
                    bindings.push((f.name.clone(), b.clone()));
                    let mut tmp = vi * 10 + fi;
                    let h =
                        hash_value_expr(Expr::Place(Place::var(b)), &f.ty, &self.tg.tt, &mut tmp);
                    acc = Expr::HashMix(Box::new(acc), Box::new(h));
                }
                acc
            } else if let Some(p) = ret_ty.prim_int() {
                Expr::Lit(int_lit(p, (vi as i128) + 1))
            } else {
                Expr::Lit(Literal::Unit)
            };
            arms.push(MatchArm {
                pat: Pattern::EnumVariant {
                    enum_id: eid,
                    variant: v.name.clone(),
                    bindings,
                },
                guard: None,
                body: Block::with_tail(vec![], tail),
            });
        }
        arms
    }

    /// Call a trait method/associated function (Rule 3: NEVER on `view T`!) or active service op.
    fn try_gen_trait_or_service_call(&mut self, env: &mut Env, depth: usize) -> Option<TypedExpr> {
        // Prefer service op call if local service is currently active in `env.active_services`.
        if let Some(svc) = &self.tg.service {
            if env.active_services.contains(&svc.name) && self.rng.gen_bool(0.45) {
                let op = &svc.ops[self.rng.gen_range(0..svc.ops.len())];
                let mut args = Vec::with_capacity(op.params.len());
                for (_, pty) in &op.params {
                    let te = self.gen_expr(env, pty, None, depth.min(1));
                    args.push(CallArg::borrow(te.expr));
                }
                return Some(TypedExpr {
                    expr: Expr::BuiltinCall {
                        path: format!("{}.{}", svc.name, op.name),
                        is_service: true,
                        args,
                        try_q: false,
                    },
                    ty: Ty::u64(),
                    interval: Some(Interval::top(PrimTy::U64)),
                    min_len: None,
                });
            }
        }

        if self.tg.traits.is_empty() {
            return None;
        }
        let ti = self.rng.gen_range(0..self.tg.traits.len());
        let tm = &self.tg.traits[ti];

        // Find live NON-VIEW bindings implementing `Trait[ti]`.
        let receivers: Vec<(String, Ty)> = env
            .all_vars()
            .filter(|v| {
                !matches!(v.state, BindingState::Moved | BindingState::LiveView { .. })
                    && !v.ty.is_view_or_slice()
                    && self.tg.implements_trait(&v.ty, ti)
            })
            .map(|v| (v.name.clone(), v.ty.clone()))
            .collect();

        if !receivers.is_empty() && self.rng.gen_bool(0.70) {
            let (rname, rty) = receivers[self.rng.gen_range(0..receivers.len())].clone();
            // Qualify calls on primitive types (`u64`/`str`) as `Trait_k.score(x)` so multi-slot
            // batches (where `C0_Trait0..C3_Trait0` all impl on `u64`/`str`) stay unambiguous!
            if matches!(rty, Ty::Prim(_)) {
                return Some(TypedExpr {
                    expr: Expr::BuiltinCall {
                        path: format!("{}.{}", tm.name, tm.score_method),
                        is_service: true,
                        args: vec![CallArg::borrow(Expr::Place(Place::var(rname)))],
                        try_q: false,
                    },
                    ty: Ty::u64(),
                    interval: Some(Interval::top(PrimTy::U64)),
                    min_len: None,
                });
            }
            return Some(TypedExpr {
                expr: Expr::MethodCall {
                    receiver: Box::new(Expr::Place(Place::var(rname))),
                    method: tm.score_method.clone(),
                    args: vec![],
                    try_q: false,
                },
                ty: Ty::u64(),
                interval: Some(Interval::top(PrimTy::U64)),
                min_len: None,
            });
        }

        // Associated `Type.kind_tag()` call on user nominal types (Blood primitives `u64`/`str`
        // do not resolve user trait associated calls via `u64.kind_tag()`).
        let mut tag_tys: Vec<Ty> = Vec::new();
        for &sid in &tm.impl_structs {
            tag_tys.push(Ty::Struct(sid));
        }
        for &gsid in &tm.blanket_structs {
            let arity = self.tg.tt.structs[gsid].type_params.len();
            if arity == 1 {
                tag_tys.push(Ty::GenericStruct(gsid, vec![Ty::u64()]));
            } else if arity == 2 {
                tag_tys.push(Ty::GenericStruct(gsid, vec![Ty::u64(), Ty::str_ty()]));
            }
        }
        if tag_tys.is_empty() {
            return None;
        }
        let ty = tag_tys[self.rng.gen_range(0..tag_tys.len())].clone();
        Some(TypedExpr {
            expr: Expr::AssocCall {
                ty,
                method: tm.tag_method.clone(),
                type_args: vec![],
                args: vec![],
                try_q: false,
            },
            ty: Ty::u64(),
            interval: Some(Interval::top(PrimTy::U64)),
            min_len: None,
        })
    }

    fn gen_float_expr(&mut self, env: &mut Env, p: PrimTy, depth: usize) -> TypedExpr {
        if depth == 0 || self.rng.gen_bool(0.35) {
            let live: Vec<String> = env
                .all_vars()
                .filter(|v| !matches!(v.state, BindingState::Moved) && v.ty == Ty::Prim(p))
                .map(|v| v.name.clone())
                .collect();
            if !live.is_empty() && self.rng.gen_bool(0.55) {
                let n = live[self.rng.gen_range(0..live.len())].clone();
                return TypedExpr::plain(Expr::Place(Place::var(n)), Ty::Prim(p));
            }
            return TypedExpr::plain(Expr::Lit(self.sample_float_lit(p)), Ty::Prim(p));
        }
        match self.rng.gen_range(0..4) {
            0..=2 => {
                let op = match self.rng.gen_range(0..4) {
                    0 => SafeOp::Add,
                    1 => SafeOp::Sub,
                    2 => SafeOp::Mul,
                    _ => SafeOp::Div,
                };
                let l = self.gen_float_expr(env, p, depth - 1);
                let r = self.gen_float_expr(env, p, depth - 1);
                TypedExpr::plain(
                    Expr::SafeFloat(op, p, Box::new(l.expr), Box::new(r.expr)),
                    Ty::Prim(p),
                )
            }
            _ => {
                let inner = self.gen_float_expr(env, p, depth - 1);
                TypedExpr::plain(
                    Expr::Unary(UnOp::FloatNeg, Box::new(inner.expr)),
                    Ty::Prim(p),
                )
            }
        }
    }

    fn gen_bool_expr(&mut self, env: &mut Env, depth: usize) -> TypedExpr {
        if depth == 0 || self.rng.gen_bool(0.25) {
            let live: Vec<String> = env
                .all_vars()
                .filter(|v| !matches!(v.state, BindingState::Moved) && v.ty == Ty::bool())
                .map(|v| v.name.clone())
                .collect();
            if !live.is_empty() && self.rng.gen_bool(0.50) {
                let n = live[self.rng.gen_range(0..live.len())].clone();
                return TypedExpr::plain(Expr::Place(Place::var(n)), Ty::bool());
            }
            return TypedExpr::plain(Expr::Lit(Literal::Bool(self.rng.gen_bool(0.5))), Ty::bool());
        }

        match self.rng.gen_range(0..5) {
            0..=2 => {
                // Integer comparison on matching `PrimTy`
                let p = ALL_INT_TYS[self.rng.gen_range(0..ALL_INT_TYS.len())];
                let cmp = match self.rng.gen_range(0..6) {
                    0 => BinOp::Eq,
                    1 => BinOp::Ne,
                    2 => BinOp::Lt,
                    3 => BinOp::Le,
                    4 => BinOp::Gt,
                    _ => BinOp::Ge,
                };
                let l = self.gen_int_expr(env, p, None, depth - 1);
                let r = self.gen_int_expr(env, p, None, depth - 1);
                TypedExpr::plain(
                    Expr::Binary(cmp, Box::new(l.expr), Box::new(r.expr)),
                    Ty::bool(),
                )
            }
            3 => {
                let op = if self.rng.gen_bool(0.5) {
                    BinOp::LogAnd
                } else {
                    BinOp::LogOr
                };
                let l = self.gen_bool_expr(env, depth - 1);
                let r = self.gen_bool_expr(env, depth - 1);
                TypedExpr::plain(
                    Expr::Binary(op, Box::new(l.expr), Box::new(r.expr)),
                    Ty::bool(),
                )
            }
            _ => {
                let inner = self.gen_bool_expr(env, depth - 1);
                TypedExpr::plain(Expr::Unary(UnOp::Not, Box::new(inner.expr)), Ty::bool())
            }
        }
    }

    /// Generate a pure ASCII `str` of guaranteed length >= 8 (safe for UTF-8 slicing!).
    fn gen_str_expr(&mut self, env: &mut Env, depth: usize) -> TypedExpr {
        if depth > 0 && !env.in_const_fn && !env.in_match_guard && self.rng.gen_bool(0.45) {
            // Heap-backed string (>23B SSO boundary) via `bs_heap_str(tag)`
            let tag = self.gen_int_expr(env, PrimTy::U64, None, 0);
            return TypedExpr {
                expr: Expr::BuiltinCall {
                    path: "bs_heap_str".into(),
                    is_service: false,
                    args: vec![CallArg::borrow(tag.expr)],
                    try_q: false,
                },
                ty: Ty::str_ty(),
                interval: None,
                min_len: Some(27),
            };
        }
        // Pure ASCII inline SSO literal (length >= 10, <= 22 bytes)
        let n: u32 = self.rng.gen_range(1000..99999);
        let s = format!("bs_str_{n}");
        let len = s.len();
        TypedExpr {
            expr: Expr::Lit(Literal::Str(s)),
            ty: Ty::str_ty(),
            interval: None,
            min_len: Some(len),
        }
    }

    /// Rule 6: Refined construction via `(R_k.check(val) ?? R_k(fallback))` (batch-safe!).
    fn gen_refined_expr(&mut self, env: &mut Env, rid: usize, depth: usize) -> TypedExpr {
        let rm = self.tg.refined_meta[rid].clone();
        // Half the time pass an in-range expr (tests .Some path), half unconstrained (tests ?? fallback!).
        let arg = if self.rng.gen_bool(0.65) {
            self.gen_bounded_int_expr(env, rm.base_ty, rm.valid_iv, depth.min(1))
        } else {
            self.gen_int_expr(env, rm.base_ty, None, depth.min(1))
        };
        let check_call = Expr::AssocCall {
            ty: Ty::Refined(rid),
            method: "check".into(),
            type_args: vec![],
            args: vec![CallArg::borrow(arg.expr)],
            try_q: false,
        };
        let fallback_call = Expr::BuiltinCall {
            path: rm.name,
            is_service: true,
            args: vec![CallArg::borrow(Expr::Lit(rm.fallback))],
            try_q: false,
        };
        TypedExpr {
            expr: Expr::Coalesce {
                lhs: Box::new(check_call),
                rhs: Box::new(fallback_call),
            },
            ty: Ty::Refined(rid),
            interval: Some(rm.valid_iv),
            min_len: None,
        }
    }

    /// Rule 4: ONLY valid `std.simd.i32x4.{from_array, splat, wrapping_add, wrapping_sub, select}` ops!
    fn gen_simd_i32x4(&mut self, env: &mut Env, depth: usize) -> TypedExpr {
        if depth == 0 || self.rng.gen_bool(0.45) {
            if self.rng.gen_bool(0.55) {
                let lanes: Vec<Expr> = (0..4)
                    .map(|_| self.gen_int_expr(env, PrimTy::I32, None, 0).expr)
                    .collect();
                TypedExpr::plain(
                    Expr::BuiltinCall {
                        path: "std.simd.i32x4.from_array".into(),
                        is_service: false,
                        args: vec![CallArg::borrow(Expr::ArrayLit(lanes))],
                        try_q: false,
                    },
                    Ty::Simd(PrimTy::I32, 4),
                )
            } else {
                let x = self.gen_int_expr(env, PrimTy::I32, None, 0);
                TypedExpr::plain(
                    Expr::BuiltinCall {
                        path: "std.simd.i32x4.splat".into(),
                        is_service: false,
                        args: vec![CallArg::borrow(x.expr)],
                        try_q: false,
                    },
                    Ty::Simd(PrimTy::I32, 4),
                )
            }
        } else {
            let a = self.gen_simd_i32x4(env, depth - 1);
            let b = self.gen_simd_i32x4(env, depth - 1);
            match self.rng.gen_range(0..3) {
                0 => TypedExpr::plain(
                    Expr::BuiltinCall {
                        path: "std.simd.i32x4.wrapping_add".into(),
                        is_service: false,
                        args: vec![CallArg::borrow(a.expr), CallArg::borrow(b.expr)],
                        try_q: false,
                    },
                    Ty::Simd(PrimTy::I32, 4),
                ),
                1 => TypedExpr::plain(
                    Expr::BuiltinCall {
                        path: "std.simd.i32x4.wrapping_sub".into(),
                        is_service: false,
                        args: vec![CallArg::borrow(a.expr), CallArg::borrow(b.expr)],
                        try_q: false,
                    },
                    Ty::Simd(PrimTy::I32, 4),
                ),
                _ => {
                    let mask_lanes: Vec<Expr> = (0..4)
                        .map(|_| Expr::Lit(Literal::Bool(self.rng.gen_bool(0.5))))
                        .collect();
                    let mask = Expr::BuiltinCall {
                        path: "std.simd.boolx4.from_array".into(),
                        is_service: false,
                        args: vec![CallArg::borrow(Expr::ArrayLit(mask_lanes))],
                        try_q: false,
                    };
                    TypedExpr::plain(
                        Expr::BuiltinCall {
                            path: "std.simd.i32x4.select".into(),
                            is_service: false,
                            args: vec![
                                CallArg::borrow(mask),
                                CallArg::borrow(a.expr),
                                CallArg::borrow(b.expr),
                            ],
                            try_q: false,
                        },
                        Ty::Simd(PrimTy::I32, 4),
                    )
                }
            }
        }
    }

    fn gen_array_expr(&mut self, env: &mut Env, inner: &Ty, len: usize, depth: usize) -> TypedExpr {
        let mut elems = Vec::with_capacity(len);
        for _ in 0..len {
            elems.push(
                self.gen_expr(env, inner, None, depth.saturating_sub(1))
                    .expr,
            );
        }
        TypedExpr {
            expr: Expr::ArrayLit(elems),
            ty: Ty::Array(Box::new(inner.clone()), len),
            interval: None,
            min_len: Some(len),
        }
    }

    fn gen_tuple_expr(&mut self, env: &mut Env, elems: &[Ty], depth: usize) -> TypedExpr {
        let exprs = elems
            .iter()
            .map(|t| self.gen_expr(env, t, None, depth.saturating_sub(1)).expr)
            .collect();
        TypedExpr::plain(Expr::TupleLit(exprs), Ty::Tuple(elems.to_vec()))
    }

    fn gen_option_expr(&mut self, env: &mut Env, inner: &Ty, depth: usize) -> TypedExpr {
        if self.rng.gen_bool(0.70) {
            let v = self.gen_expr(env, inner, None, depth.saturating_sub(1));
            TypedExpr::plain(
                Expr::OptionSome(Box::new(v.expr)),
                Ty::Option(Box::new(inner.clone())),
            )
        } else {
            TypedExpr::plain(
                Expr::OptionNone(inner.clone()),
                Ty::Option(Box::new(inner.clone())),
            )
        }
    }

    fn gen_vec_expr(&mut self, env: &mut Env, inner: &Ty, depth: usize) -> TypedExpr {
        let len = self.rng.gen_range(2..=4);
        let elems = (0..len)
            .map(|_| {
                self.gen_expr(env, inner, None, depth.saturating_sub(1))
                    .expr
            })
            .collect();
        TypedExpr {
            expr: Expr::VecLit {
                elem_ty: inner.clone(),
                elems,
            },
            ty: Ty::Vec(Box::new(inner.clone())),
            interval: None,
            min_len: Some(len),
        }
    }

    fn gen_box_expr(&mut self, env: &mut Env, inner: &Ty, depth: usize) -> TypedExpr {
        let val = self.gen_expr(env, inner, None, depth.saturating_sub(1));
        TypedExpr::plain(
            Expr::BuiltinCall {
                path: "Box.new".into(),
                is_service: false,
                args: vec![CallArg::by_move(val.expr)],
                try_q: false,
            },
            Ty::Box(Box::new(inner.clone())),
        )
    }

    fn gen_struct_expr(&mut self, env: &mut Env, sid: usize, depth: usize) -> TypedExpr {
        let sdef = self.tg.tt.structs[sid].clone();
        // If Copy struct, optionally reuse an existing live Copy variable (or struct update `..base`!).
        if sdef.derive_copy {
            let live: Vec<String> = env
                .all_vars()
                .filter(|v| !matches!(v.state, BindingState::Moved) && v.ty == Ty::Struct(sid))
                .map(|v| v.name.clone())
                .collect();
            if !live.is_empty() {
                let roll = self.rng.gen_range(0..10);
                if roll < 3 {
                    let n = live[self.rng.gen_range(0..live.len())].clone();
                    return TypedExpr::plain(Expr::Place(Place::var(n)), Ty::Struct(sid));
                } else if roll < 6 && sdef.fields.len() >= 2 {
                    // Struct update syntax `S { f0: new_val, ..base }`
                    let n = live[self.rng.gen_range(0..live.len())].clone();
                    let fi = self.rng.gen_range(0..sdef.fields.len());
                    let f = &sdef.fields[fi];
                    let fv = self.gen_expr(env, &f.ty, None, depth.saturating_sub(1));
                    return TypedExpr::plain(
                        Expr::StructLit {
                            struct_id: sid,
                            fields: vec![(f.name.clone(), fv.expr)],
                            rest: Some(Box::new(Expr::Place(Place::var(n)))),
                        },
                        Ty::Struct(sid),
                    );
                }
            }
        }

        let mut field_exprs = Vec::with_capacity(sdef.fields.len());
        for f in &sdef.fields {
            let fv = self.gen_expr(env, &f.ty, None, depth.saturating_sub(1));
            field_exprs.push((f.name.clone(), fv.expr));
        }
        TypedExpr::plain(
            Expr::StructLit {
                struct_id: sid,
                fields: field_exprs,
                rest: None,
            },
            Ty::Struct(sid),
        )
    }

    fn gen_generic_struct_expr(
        &mut self,
        env: &mut Env,
        sid: usize,
        type_args: &[Ty],
        depth: usize,
    ) -> TypedExpr {
        let inst_fields = self.tg.instantiate_struct_fields(sid, type_args);
        let mut field_exprs = Vec::with_capacity(inst_fields.len());
        for (fname, fty) in inst_fields {
            let fv = self.gen_expr(env, &fty, None, depth.saturating_sub(1));
            field_exprs.push((fname, fv.expr));
        }
        TypedExpr::plain(
            Expr::GenericStructLit {
                struct_id: sid,
                type_args: type_args.to_vec(),
                fields: field_exprs,
            },
            Ty::GenericStruct(sid, type_args.to_vec()),
        )
    }

    fn gen_enum_expr(&mut self, env: &mut Env, eid: usize, depth: usize) -> TypedExpr {
        let edef = self.tg.tt.enums[eid].clone();
        let v = &edef.variants[self.rng.gen_range(0..edef.variants.len())];
        let mut fields = Vec::with_capacity(v.fields.len());
        for f in &v.fields {
            let fv = self.gen_expr(env, &f.ty, None, depth.saturating_sub(1));
            fields.push((f.name.clone(), fv.expr));
        }
        TypedExpr::plain(
            Expr::EnumLit {
                enum_id: eid,
                variant: v.name.clone(),
                fields,
            },
            Ty::Enum(eid),
        )
    }

    fn gen_generic_enum_expr(
        &mut self,
        env: &mut Env,
        eid: usize,
        type_args: &[Ty],
        depth: usize,
    ) -> TypedExpr {
        let variants = self.tg.instantiate_enum_variants(eid, type_args);
        let (vname, vfields) = &variants[self.rng.gen_range(0..variants.len())];
        let mut fields = Vec::with_capacity(vfields.len());
        for (fname, fty) in vfields {
            let fv = self.gen_expr(env, fty, None, depth.saturating_sub(1));
            fields.push((fname.clone(), fv.expr));
        }
        TypedExpr::plain(
            Expr::GenericEnumLit {
                enum_id: eid,
                type_args: type_args.to_vec(),
                variant: vname.clone(),
                fields,
            },
            Ty::GenericEnum(eid, type_args.to_vec()),
        )
    }

    /// Collect readable scalar struct-field and tuple-element places of type `PrimTy`.
    fn collect_int_subplaces(&self, env: &Env, p: PrimTy) -> Vec<Place> {
        let mut out = Vec::new();
        for v in env.all_vars() {
            if matches!(v.state, BindingState::Moved) {
                continue;
            }
            match &v.ty {
                Ty::Struct(sid) => {
                    for f in &self.tg.tt.structs[*sid].fields {
                        if f.ty == Ty::Prim(p) {
                            out.push(Place::var(v.name.clone()).field(f.name.clone()));
                        }
                    }
                }
                Ty::View(inner) => {
                    if let Ty::Struct(sid) = inner.as_ref() {
                        for f in &self.tg.tt.structs[*sid].fields {
                            if f.ty == Ty::Prim(p) {
                                out.push(Place::var(v.name.clone()).field(f.name.clone()));
                            }
                        }
                    }
                }
                Ty::Tuple(elems) => {
                    for (i, ety) in elems.iter().enumerate() {
                        if *ety == Ty::Prim(p) {
                            out.push(Place::var(v.name.clone()).tuple_idx(i));
                        }
                    }
                }
                _ => {}
            }
        }
        out
    }

    /// Sample an `i128` inside `[iv.lo, iv.hi]` without overflowing `rand` range arithmetic.
    fn sample_in_interval(&mut self, iv: Interval) -> i128 {
        if iv.lo == iv.hi {
            return iv.lo;
        }
        let span = iv.hi.saturating_sub(iv.lo);
        if span <= (u64::MAX as i128) {
            let off = self.rng.gen_range(0..=(span as u64)) as i128;
            iv.lo + off
        } else {
            // Very wide interval: pick endpoints or small values near 0 if contained.
            match self.rng.gen_range(0..4) {
                0 => iv.lo,
                1 => iv.hi,
                2 if iv.contains(0) => 0,
                _ => {
                    let lo_c = iv.lo.max(-1000);
                    let hi_c = iv.hi.min(1000);
                    if lo_c <= hi_c {
                        self.rng.gen_range(lo_c..=hi_c)
                    } else {
                        iv.lo
                    }
                }
            }
        }
    }

    /// Sample an interesting integer literal for `p` (heavily biased to tight values for raw ops,
    /// with occasional edge values like 0, 1, MIN, MAX).
    fn sample_int_lit_value(&mut self, p: PrimTy) -> i128 {
        let (pmin, pmax) = Interval::prim_bounds(p).unwrap();
        let roll = self.rng.gen_range(0..100);
        if roll < 65 {
            let cap = pmax.min(40);
            let lo = if p.is_signed() { pmin.max(-40) } else { 0 };
            self.rng.gen_range(lo..=cap)
        } else if roll < 85 {
            let cap = pmax.min(500);
            let lo = if p.is_signed() { pmin.max(-500) } else { 0 };
            self.rng.gen_range(lo..=cap)
        } else {
            match self.rng.gen_range(0..5) {
                0 => 0,
                1 => 1,
                2 => pmax,
                3 => pmin,
                _ => {
                    if p.is_signed() {
                        -1
                    } else {
                        pmax.min(255)
                    }
                }
            }
        }
    }

    fn sample_float_lit(&mut self, p: PrimTy) -> Literal {
        let vals = [
            "-12.5", "-3.25", "-0.5", "0.0", "0.25", "1.5", "7.75", "42.5",
        ];
        let s = vals[self.rng.gen_range(0..vals.len())].to_string();
        if p == PrimTy::F32 {
            Literal::F32(s)
        } else {
            Literal::F64(s)
        }
    }

    /// Helper to safely cast an integer/refined expression without identity cast (Rule 1).
    pub fn cast_to(&self, expr: Expr, from_ty: &Ty, target: PrimTy, env: &mut Env) -> Expr {
        let mut tmp = env.alloc_tmp_block(8);
        safe_cast_int(expr, from_ty, target, &self.tg.tt, &mut tmp)
    }

    /// Hash any expression into `u64` using unique temporary variable names derived from `env`.
    pub fn hash_expr(&self, expr: Expr, ty: &Ty, env: &mut Env) -> Expr {
        let mut tmp = env.alloc_tmp_block(64);
        hash_value_expr(expr, ty, &self.tg.tt, &mut tmp)
    }
}

/// Emit a raw or safe `u64` checksum update statement: `acc = bs_mix(acc, val_u64)`.
pub fn mix_into(acc_var: &str, val_u64: Expr) -> Stmt {
    Stmt::Assign {
        place: Place::var(acc_var),
        op: bs_ast::AssignOp::Assign,
        value: Expr::HashMix(
            Box::new(Expr::Place(Place::var(acc_var))),
            Box::new(val_u64),
        ),
    }
}
