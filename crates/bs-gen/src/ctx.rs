//! Static-analysis generation context (`GenCtx`) and Csmith probability/budget configuration.
//!
//! Tracks exact lexical scopes, variable types, Blood ownership/borrowing/view-lock states
//! (Rules 1–16), loop move barriers, `defer` restrictions, `const` purity, `needs` services,
//! `fails` error sets, and interprocedural function summaries during AST synthesis.

use bs_ast::{EnumId, Param, Place, PrimTy, Ty, TypeTable};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Closed integer interval `[lo, hi]` tracked statically during AST synthesis so the generator
/// can emit RAW checked arithmetic (`+ - * / % << >>`) and RAW array indexing (`arr[i]`) that
/// are mathematically proven trap-free — forcing Blood's BIR numeric prover and bounds-check
/// elimination passes to actually fire instead of hiding behind wrapping `SafeMath` wrappers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Interval {
    pub lo: i128,
    pub hi: i128,
}

impl Interval {
    pub fn point(v: i128) -> Self {
        Self { lo: v, hi: v }
    }

    pub fn range(lo: i128, hi: i128) -> Self {
        debug_assert!(lo <= hi);
        Self { lo, hi }
    }

    pub fn prim_bounds(p: PrimTy) -> (i128, i128) {
        match p {
            PrimTy::I8 => (i8::MIN as i128, i8::MAX as i128),
            PrimTy::I16 => (i16::MIN as i128, i16::MAX as i128),
            PrimTy::I32 => (i32::MIN as i128, i32::MAX as i128),
            PrimTy::I64 => (i64::MIN as i128, i64::MAX as i128),
            PrimTy::U8 => (0, u8::MAX as i128),
            PrimTy::U16 => (0, u16::MAX as i128),
            PrimTy::U32 => (0, u32::MAX as i128),
            PrimTy::U64 => (0, u64::MAX as i128),
            _ => (0, 0),
        }
    }

    pub fn of_prim(p: PrimTy) -> Self {
        let (lo, hi) = Self::prim_bounds(p);
        Self { lo, hi }
    }

    pub fn fits_prim(self, p: PrimTy) -> bool {
        let (min, max) = Self::prim_bounds(p);
        self.lo >= min && self.hi <= max
    }

    pub fn join(self, other: Self) -> Self {
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }

    pub fn raw_add(self, rhs: Self, p: PrimTy) -> Option<Self> {
        let lo = self.lo.checked_add(rhs.lo)?;
        let hi = self.hi.checked_add(rhs.hi)?;
        let res = Self { lo, hi };
        res.fits_prim(p).then_some(res)
    }

    pub fn raw_sub(self, rhs: Self, p: PrimTy) -> Option<Self> {
        let lo = self.lo.checked_sub(rhs.hi)?;
        let hi = self.hi.checked_sub(rhs.lo)?;
        let res = Self { lo, hi };
        res.fits_prim(p).then_some(res)
    }

    pub fn raw_mul(self, rhs: Self, p: PrimTy) -> Option<Self> {
        let c1 = self.lo.checked_mul(rhs.lo)?;
        let c2 = self.lo.checked_mul(rhs.hi)?;
        let c3 = self.hi.checked_mul(rhs.lo)?;
        let c4 = self.hi.checked_mul(rhs.hi)?;
        let lo = c1.min(c2).min(c3).min(c4);
        let hi = c1.max(c2).max(c3).max(c4);
        let res = Self { lo, hi };
        res.fits_prim(p).then_some(res)
    }

    pub fn raw_div(self, rhs: Self, p: PrimTy) -> Option<Self> {
        // Divisor must exclude 0.
        if rhs.lo <= 0 && rhs.hi >= 0 {
            return None;
        }
        // Signed MIN / -1 traps.
        if p.is_signed() {
            let (min_v, _) = Self::prim_bounds(p);
            if self.lo <= min_v && rhs.lo <= -1 && rhs.hi >= -1 {
                return None;
            }
        }
        let c1 = self.lo / rhs.lo;
        let c2 = self.lo / rhs.hi;
        let c3 = self.hi / rhs.lo;
        let c4 = self.hi / rhs.hi;
        let lo = c1.min(c2).min(c3).min(c4);
        let hi = c1.max(c2).max(c3).max(c4);
        let res = Self { lo, hi };
        res.fits_prim(p).then_some(res)
    }

    pub fn raw_rem(self, rhs: Self, p: PrimTy) -> Option<Self> {
        if rhs.lo <= 0 && rhs.hi >= 0 {
            return None;
        }
        if p.is_signed() {
            let (min_v, _) = Self::prim_bounds(p);
            if self.lo <= min_v && rhs.lo <= -1 && rhs.hi >= -1 {
                return None;
            }
        }
        let max_abs_div = rhs.lo.abs().max(rhs.hi.abs());
        let bound = max_abs_div.saturating_sub(1);
        let lo = if self.lo < 0 { -bound } else { 0 };
        let hi = if self.hi > 0 { bound } else { 0 };
        let res = Self { lo, hi };
        res.fits_prim(p).then_some(res)
    }

    pub fn raw_shl(self, rhs: Self, p: PrimTy) -> Option<Self> {
        let bits = p.bit_width() as i128;
        if rhs.lo < 0 || rhs.hi >= bits {
            return None;
        }
        // Shifting a non-negative bounded value safely without changing sign/overflowing,
        // or general safe bit-shift (Blood `<<` checks shift amount < bit_width).
        let (min_v, max_v) = Self::prim_bounds(p);
        if self.lo >= 0 && rhs.hi <= 30 {
            if let Some(hi) = self.hi.checked_shl(rhs.hi as u32) {
                if hi <= max_v {
                    let lo = self.lo.checked_shl(rhs.lo as u32).unwrap_or(0);
                    return Some(Self { lo, hi });
                }
            }
        }
        Some(Self { lo: min_v, hi: max_v })
    }

    pub fn raw_shr(self, rhs: Self, p: PrimTy) -> Option<Self> {
        let bits = p.bit_width() as i128;
        if rhs.lo < 0 || rhs.hi >= bits {
            return None;
        }
        let c1 = self.lo >> (rhs.lo as u32);
        let c2 = self.lo >> (rhs.hi as u32);
        let c3 = self.hi >> (rhs.lo as u32);
        let c4 = self.hi >> (rhs.hi as u32);
        let lo = c1.min(c2).min(c3).min(c4);
        let hi = c1.max(c2).max(c3).max(c4);
        let res = Self { lo, hi };
        res.fits_prim(p).then_some(res)
    }

    pub fn can_raw_index(self, len: usize) -> bool {
        self.lo >= 0 && self.hi < (len as i128)
    }
}

/// Csmith-style probability weights and structural complexity budgets.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenConfig {
    pub min_structs: usize,
    pub max_structs: usize,
    pub min_enums: usize,
    pub max_enums: usize,
    pub min_funcs: usize,
    pub max_funcs: usize,
    pub max_params: usize,
    pub max_cfg_depth: usize,
    pub max_expr_depth: usize,
    pub min_stmts_per_block: usize,
    pub max_stmts_per_block: usize,
    pub max_loop_iters: u64,
    pub enable_floats: bool,
    pub enable_fails: bool,
    pub enable_services: bool,
    pub enable_defer: bool,
    pub enable_views: bool,
    pub enable_const_parity: bool,
    pub enable_emi_ids: bool,
    pub enable_contracts: bool,
    pub enable_recursion: bool,
}

impl Default for GenConfig {
    fn default() -> Self {
        Self {
            min_structs: 2,
            max_structs: 4,
            min_enums: 1,
            max_enums: 2,
            min_funcs: 3,
            max_funcs: 6,
            max_params: 4,
            max_cfg_depth: 3,
            max_expr_depth: 4,
            min_stmts_per_block: 3,
            max_stmts_per_block: 6,
            max_loop_iters: 5,
            enable_floats: true,
            enable_fails: true,
            enable_services: true,
            enable_defer: true,
            enable_views: true,
            enable_const_parity: true,
            enable_emi_ids: true,
            enable_contracts: true,
            enable_recursion: true,
        }
    }
}

/// Ownership and mutability state of a live binding in `GenCtx`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VarState {
    /// Local variable owned by this scope: readable, mutable, and movable (when unlocked & not across loop barrier).
    LiveOwned,
    /// Immutable borrowed parameter (`x: T`): readable only; never mutated or moved (Rule 1).
    BorrowParam,
    /// Mutable parameter (`mut x: T`): readable and mutable; never left empty on exit (Rule 8).
    MutParam,
    /// Immutable loop induction or pattern binder: readable only.
    ReadOnlyLocal,
    /// Live `view` handle locking one or more origin places until this view's scope ends or it is retired (Rules 3, 4, 13, 16).
    LiveView { origins: Vec<Place> },
    /// Value has been moved out; unreadable and unusable until whole-variable reassignment (Rules 2, 9).
    Moved,
}

#[derive(Debug, Clone)]
pub struct VarInfo {
    pub name: String,
    pub ty: Ty,
    pub state: VarState,
    pub scope_depth: usize,
    pub reads: usize,
    pub writes: usize,
    pub interval: Option<Interval>,
}

#[derive(Debug, Clone, Default)]
struct Scope {
    vars: Vec<VarInfo>,
}

/// Interprocedural effect & signature summary for an already-generated helper function.
#[derive(Debug, Clone)]
pub struct FnSummary {
    pub name: String,
    pub params: Vec<Param>,
    pub ret_ty: Ty,
    pub needs: BTreeSet<String>,
    pub fails: BTreeSet<EnumId>,
    pub is_const_eligible: bool,
    pub has_fuel_recursion: bool,
}

/// Static-analysis context maintained throughout AST generation (Blood's equivalent of Csmith's `CGContext` + `FactMgr`).
#[derive(Debug, Clone)]
pub struct GenCtx {
    scopes: Vec<Scope>,
    next_var_id: u32,
    next_emi_id: u32,
    /// Minimum scope depth from which a non-Copy variable may be moved (raised inside loops/branches/defers).
    pub move_barrier_depth: usize,
    /// Active nesting depth of loops (`while` / `for` / `loop`).
    pub loop_depth: usize,
    /// True inside a `defer { ... }` block (forbids `return`/`fail`/`break`/`continue`/`?`).
    pub in_defer: bool,
    /// True inside a `const`-eligible pure function (restricts to pure Copy int/bool/struct/enum ops).
    pub in_const_fn: bool,
    /// True when early `return` is permitted in the current block.
    pub allow_early_return: bool,
    /// Current function's declared return type.
    pub ret_ty: Ty,
    /// Services currently available (via `needs` or enclosing `provide`).
    pub active_services: BTreeSet<String>,
    /// Error enums currently propagatable with `?` or `fail` (via `fails` or enclosing `try`).
    pub active_fails: BTreeSet<EnumId>,
    /// Variables temporarily locked from mutation (e.g., while building sibling call arguments per Rule 7).
    pub locked_roots: BTreeSet<String>,
    /// Functions already synthesized and safe to call (DAG order prevents unbounded mutual recursion).
    pub funcs: Vec<FnSummary>,
}

impl GenCtx {
    pub fn new(ret_ty: Ty) -> Self {
        Self {
            scopes: vec![Scope::default()],
            next_var_id: 0,
            next_emi_id: 0,
            move_barrier_depth: 0,
            loop_depth: 0,
            in_defer: false,
            in_const_fn: false,
            allow_early_return: true,
            ret_ty,
            active_services: BTreeSet::new(),
            active_fails: BTreeSet::new(),
            locked_roots: BTreeSet::new(),
            funcs: Vec::new(),
        }
    }

    pub fn scope_depth(&self) -> usize {
        self.scopes.len().saturating_sub(1)
    }

    pub fn push_scope(&mut self) {
        self.scopes.push(Scope::default());
    }

    pub fn pop_scope(&mut self) {
        if self.scopes.len() > 1 {
            self.scopes.pop();
        }
    }

    pub fn fresh_var(&mut self, prefix: &str) -> String {
        let id = self.next_var_id;
        self.next_var_id += 1;
        format!("{prefix}_{id}")
    }

    pub fn fresh_emi_id(&mut self) -> u32 {
        let id = self.next_emi_id;
        self.next_emi_id += 1;
        id
    }

    pub fn add_var(&mut self, name: String, ty: Ty, state: VarState) {
        self.add_var_with_interval(name, ty, state, None);
    }

    pub fn add_var_with_interval(
        &mut self,
        name: String,
        ty: Ty,
        state: VarState,
        interval: Option<Interval>,
    ) {
        let depth = self.scope_depth();
        if let Some(sc) = self.scopes.last_mut() {
            sc.vars.push(VarInfo {
                name,
                ty,
                state,
                scope_depth: depth,
                reads: 0,
                writes: 0,
                interval,
            });
        }
    }

    pub fn get_interval(&self, name: &str) -> Option<Interval> {
        self.lookup(name).and_then(|v| v.interval)
    }

    pub fn set_interval(&mut self, name: &str, iv: Option<Interval>) {
        if let Some(v) = self.lookup_mut(name) {
            v.interval = iv;
        }
    }

    pub fn lookup(&self, name: &str) -> Option<&VarInfo> {
        for sc in self.scopes.iter().rev() {
            for v in sc.vars.iter().rev() {
                if v.name == name {
                    return Some(v);
                }
            }
        }
        None
    }

    pub fn lookup_mut(&mut self, name: &str) -> Option<&mut VarInfo> {
        for sc in self.scopes.iter_mut().rev() {
            for v in sc.vars.iter_mut().rev() {
                if v.name == name {
                    return Some(v);
                }
            }
        }
        None
    }

    /// Return all currently visible variables across active scopes.
    pub fn all_vars(&self) -> Vec<&VarInfo> {
        let mut out = Vec::new();
        for sc in &self.scopes {
            for v in &sc.vars {
                out.push(v);
            }
        }
        out
    }

    /// Return true if any currently live `LiveView` locks a place overlapping `place` (Blood Rules 3, 4, 6).
    pub fn is_locked_by_view(&self, place: &Place) -> bool {
        for sc in &self.scopes {
            for v in &sc.vars {
                if let VarState::LiveView { ref origins } = v.state {
                    if origins.iter().any(|orig| orig.overlaps(place)) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Blood Rule 1 & 2: readable iff in scope and not `Moved`.
    pub fn can_read_var(&self, name: &str) -> bool {
        self.lookup(name)
            .map(|v| !matches!(v.state, VarState::Moved))
            .unwrap_or(false)
    }

    /// Blood Rules 1, 2, 3, 4, 6, 7: mutable iff root is `LiveOwned` or `MutParam`,
    /// not temporarily locked for a sibling call arg, and not overlapping any active `LiveView`.
    pub fn can_mutate_place(&self, place: &Place) -> bool {
        let root = place.root_var();
        if self.locked_roots.contains(root) {
            return false;
        }
        let Some(info) = self.lookup(root) else {
            return false;
        };
        if !matches!(info.state, VarState::LiveOwned | VarState::MutParam) {
            return false;
        }
        !self.is_locked_by_view(place)
    }

    /// Blood Rules 1, 2, 7, 8, 10: a variable may be moved into an owning position iff:
    /// - it is a `LiveOwned` local defined at or above `move_barrier_depth` (never moving across loop/branch/defer!)
    /// - not locked by a sibling call arg or any live view.
    pub fn can_move_var(&self, name: &str) -> bool {
        if self.in_defer || self.locked_roots.contains(name) {
            return false;
        }
        let Some(info) = self.lookup(name) else {
            return false;
        };
        if !matches!(info.state, VarState::LiveOwned) {
            return false;
        }
        if info.scope_depth < self.move_barrier_depth {
            return false;
        }
        !self.is_locked_by_view(&Place::var(name))
    }

    /// Mark a local variable as moved out (for non-Copy moves).
    pub fn mark_moved(&mut self, name: &str) {
        if let Some(info) = self.lookup_mut(name) {
            info.state = VarState::Moved;
        }
    }

    /// Record a read of `name` for coverage/liveness telemetry.
    pub fn note_read(&mut self, name: &str) {
        if let Some(info) = self.lookup_mut(name) {
            info.reads += 1;
        }
    }

    /// Record a write of `name` for telemetry.
    pub fn note_write(&mut self, name: &str) {
        if let Some(info) = self.lookup_mut(name) {
            info.writes += 1;
        }
    }

    /// Find all readable places (variables + 1-hop struct/tuple fields) matching exact type `ty`.
    pub fn readable_places_of_type(&self, ty: &Ty, tt: &TypeTable) -> Vec<Place> {
        let mut out = Vec::new();
        for v in self.all_vars() {
            if matches!(v.state, VarState::Moved) {
                continue;
            }
            if &v.ty == ty {
                out.push(Place::var(&v.name));
            }
            // Project 1-level struct fields & tuple fields for richer dataflow aliasing!
            match &v.ty {
                Ty::Struct(sid) => {
                    if let Some(sd) = tt.structs.get(*sid) {
                        for f in &sd.fields {
                            if &f.ty == ty {
                                out.push(Place::var(&v.name).field(&f.name));
                            }
                            if let Ty::Struct(nsid) = &f.ty {
                                if let Some(nsd) = tt.structs.get(*nsid) {
                                    for nf in &nsd.fields {
                                        if &nf.ty == ty {
                                            out.push(
                                                Place::var(&v.name).field(&f.name).field(&nf.name),
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                Ty::Tuple(elems) => {
                    for (idx, et) in elems.iter().enumerate() {
                        if et == ty {
                            out.push(Place::var(&v.name).tuple_idx(idx));
                        }
                    }
                }
                _ => {}
            }
        }
        out
    }

    /// Find all mutable places (variables + nested struct/tuple fields) of exact type `ty`
    /// that satisfy Blood's ownership & live-view conflict rules.
    pub fn mutable_places_of_type(&self, ty: &Ty, tt: &TypeTable) -> Vec<Place> {
        self.readable_places_of_type(ty, tt)
            .into_iter()
            .filter(|p| self.can_mutate_place(p))
            .collect()
    }

    /// Check if `f` can be safely called in the current context (respecting `in_const_fn`, `needs`, `fails`).
    pub fn can_call_fn(&self, f: &FnSummary, allow_try_catch: bool) -> bool {
        if self.in_const_fn && !f.is_const_eligible {
            return false;
        }
        if !f.needs.is_subset(&self.active_services) {
            return false;
        }
        if !f.fails.is_empty() {
            if self.in_defer {
                return false;
            }
            let propagatable = f.fails.is_subset(&self.active_fails);
            if !propagatable && !allow_try_catch {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bs_ast::PrimTy;

    #[test]
    fn live_view_locks_overlapping_place_but_allows_disjoint_sibling() {
        let mut ctx = GenCtx::new(Ty::u64());
        ctx.add_var("g".into(), Ty::u64(), VarState::LiveOwned);
        ctx.push_scope();
        ctx.add_var(
            "vw".into(),
            Ty::View(Box::new(Ty::str_ty())),
            VarState::LiveView {
                origins: vec![Place::var("g").field("name")],
            },
        );
        assert!(!ctx.can_mutate_place(&Place::var("g")));
        assert!(!ctx.can_mutate_place(&Place::var("g").field("name")));
        assert!(ctx.can_mutate_place(&Place::var("g").field("score")));
        ctx.pop_scope();
        // After view scope ends, `g.name` is mutable again!
        assert!(ctx.can_mutate_place(&Place::var("g").field("name")));
    }

    #[test]
    fn move_barrier_prevents_moving_outer_var_inside_loop() {
        let mut ctx = GenCtx::new(Ty::u64());
        ctx.add_var("outer_s".into(), Ty::str_ty(), VarState::LiveOwned);
        assert!(ctx.can_move_var("outer_s"));

        ctx.push_scope();
        ctx.move_barrier_depth = ctx.scope_depth();
        ctx.add_var("inner_s".into(), Ty::str_ty(), VarState::LiveOwned);
        assert!(!ctx.can_move_var("outer_s"));
        assert!(ctx.can_move_var("inner_s"));

        ctx.add_var("param_s".into(), Ty::str_ty(), VarState::BorrowParam);
        assert!(!ctx.can_move_var("param_s"));
        assert!(!ctx.can_mutate_place(&Place::var("param_s")));
        assert!(ctx.can_read_var("param_s"));

        ctx.add_var("mut_x".into(), Ty::Prim(PrimTy::I32), VarState::MutParam);
        assert!(ctx.can_mutate_place(&Place::var("mut_x")));
        assert!(!ctx.can_move_var("mut_x"));
    }

    #[test]
    fn interval_proves_safe_checked_ops_and_rejects_overflow_or_div_zero() {
        let a = Interval::range(-500, 500);
        let b = Interval::range(1, 32);
        assert_eq!(a.raw_add(b, PrimTy::I32), Some(Interval::range(-499, 532)));
        assert_eq!(a.raw_mul(b, PrimTy::I32), Some(Interval::range(-16000, 16000)));
        assert!(a.raw_div(b, PrimTy::I32).is_some());
        assert!(a.raw_div(Interval::range(-1, 5), PrimTy::I32).is_none());
        assert!(Interval::range(i8::MIN as i128, 0)
            .raw_div(Interval::point(-1), PrimTy::I8)
            .is_none());
        assert!(Interval::range(100, 120).raw_add(Interval::range(10, 20), PrimTy::I8).is_none());
        assert!(Interval::range(0, 3).can_raw_index(4));
        assert!(!Interval::range(0, 4).can_raw_index(4));
        assert!(Interval::range(0, 10).raw_shl(Interval::range(0, 31), PrimTy::I32).is_some());
        assert!(Interval::range(0, 10).raw_shl(Interval::range(0, 32), PrimTy::I32).is_none());
    }
}
