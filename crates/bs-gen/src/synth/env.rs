//! Clean-room static-analysis environment: closed integer interval lattice + Blood ownership state machine.

use bs_ast::{EnumId, Place, PrimTy, Ty, TypeTable};
use std::collections::BTreeSet;

/// Inclusive closed integer interval `[lo, hi]` with invariant `lo <= hi`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Interval {
    pub lo: i128,
    pub hi: i128,
}

impl Interval {
    /// Exact mathematical domain `[min, max]` for any of Blood's 8 integer primitive types.
    pub fn prim_bounds(p: PrimTy) -> Option<(i128, i128)> {
        match p {
            PrimTy::I8 => Some((i8::MIN as i128, i8::MAX as i128)),
            PrimTy::I16 => Some((i16::MIN as i128, i16::MAX as i128)),
            PrimTy::I32 => Some((i32::MIN as i128, i32::MAX as i128)),
            PrimTy::I64 => Some((i64::MIN as i128, i64::MAX as i128)),
            PrimTy::U8 => Some((0, u8::MAX as i128)),
            PrimTy::U16 => Some((0, u16::MAX as i128)),
            PrimTy::U32 => Some((0, u32::MAX as i128)),
            PrimTy::U64 => Some((0, u64::MAX as i128)),
            _ => None,
        }
    }

    pub fn new(lo: i128, hi: i128) -> Self {
        debug_assert!(lo <= hi, "invalid interval [{lo}, {hi}]");
        Self { lo, hi }
    }

    pub fn point(v: i128) -> Self {
        Self { lo: v, hi: v }
    }

    /// Full representable domain of integer type `p`.
    pub fn top(p: PrimTy) -> Self {
        let (lo, hi) = Self::prim_bounds(p).expect("Interval::top requires integer PrimTy");
        Self { lo, hi }
    }

    pub fn contains(self, v: i128) -> bool {
        self.lo <= v && v <= self.hi
    }

    pub fn within_prim(self, p: PrimTy) -> bool {
        match Self::prim_bounds(p) {
            Some((pmin, pmax)) => self.lo >= pmin && self.hi <= pmax,
            None => false,
        }
    }

    pub fn is_subset_of(self, other: Self) -> bool {
        self.lo >= other.lo && self.hi <= other.hi
    }

    pub fn is_strictly_tighter_than_top(self, p: PrimTy) -> bool {
        match Self::prim_bounds(p) {
            Some((pmin, pmax)) => self.lo > pmin || self.hi < pmax,
            None => false,
        }
    }

    /// Lattice least upper bound (sound merge across control-flow join).
    pub fn join(self, other: Self) -> Self {
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }

    /// Lattice greatest lower bound (intersection; `None` if empty).
    pub fn meet(self, other: Self) -> Option<Self> {
        let lo = self.lo.max(other.lo);
        let hi = self.hi.min(other.hi);
        if lo <= hi {
            Some(Self { lo, hi })
        } else {
            None
        }
    }

    pub fn narrow_lt(self, bound: i128) -> Option<Self> {
        let hi = self.hi.min(bound.checked_sub(1)?);
        if self.lo <= hi {
            Some(Self { lo: self.lo, hi })
        } else {
            None
        }
    }

    pub fn narrow_le(self, bound: i128) -> Option<Self> {
        let hi = self.hi.min(bound);
        if self.lo <= hi {
            Some(Self { lo: self.lo, hi })
        } else {
            None
        }
    }

    pub fn narrow_gt(self, bound: i128) -> Option<Self> {
        let lo = self.lo.max(bound.checked_add(1)?);
        if lo <= self.hi {
            Some(Self { lo, hi: self.hi })
        } else {
            None
        }
    }

    pub fn narrow_ge(self, bound: i128) -> Option<Self> {
        let lo = self.lo.max(bound);
        if lo <= self.hi {
            Some(Self { lo, hi: self.hi })
        } else {
            None
        }
    }

    /// Sound transfer for checked `+`: returns `Some(out)` iff no pair in `a x b` overflows `p`.
    pub fn raw_add(p: PrimTy, a: Self, b: Self) -> Option<Self> {
        if !a.within_prim(p) || !b.within_prim(p) {
            return None;
        }
        let lo = a.lo.checked_add(b.lo)?;
        let hi = a.hi.checked_add(b.hi)?;
        let res = Self::new(lo, hi);
        res.within_prim(p).then_some(res)
    }

    /// Sound transfer for checked `-`: returns `Some(out)` iff no pair in `a x b` overflows `p`.
    pub fn raw_sub(p: PrimTy, a: Self, b: Self) -> Option<Self> {
        if !a.within_prim(p) || !b.within_prim(p) {
            return None;
        }
        let lo = a.lo.checked_sub(b.hi)?;
        let hi = a.hi.checked_sub(b.lo)?;
        let res = Self::new(lo, hi);
        res.within_prim(p).then_some(res)
    }

    /// Sound transfer for checked `*`: returns `Some(out)` iff no pair in `a x b` overflows `p`.
    pub fn raw_mul(p: PrimTy, a: Self, b: Self) -> Option<Self> {
        if !a.within_prim(p) || !b.within_prim(p) {
            return None;
        }
        let c0 = a.lo.checked_mul(b.lo)?;
        let c1 = a.lo.checked_mul(b.hi)?;
        let c2 = a.hi.checked_mul(b.lo)?;
        let c3 = a.hi.checked_mul(b.hi)?;
        let lo = c0.min(c1).min(c2).min(c3);
        let hi = c0.max(c1).max(c2).max(c3);
        let res = Self::new(lo, hi);
        res.within_prim(p).then_some(res)
    }

    /// Sound transfer for checked `/` (truncating toward zero):
    /// forbids `0 in b` AND forbids signed `(MIN, -1)`.
    pub fn raw_div(p: PrimTy, a: Self, b: Self) -> Option<Self> {
        if !a.within_prim(p) || !b.within_prim(p) {
            return None;
        }
        if b.contains(0) {
            return None;
        }
        let (pmin, _) = Self::prim_bounds(p)?;
        if p.is_signed() && a.lo == pmin && b.contains(-1) {
            return None;
        }
        let c0 = a.lo / b.lo;
        let c1 = a.lo / b.hi;
        let c2 = a.hi / b.lo;
        let c3 = a.hi / b.hi;
        let lo = c0.min(c1).min(c2).min(c3);
        let hi = c0.max(c1).max(c2).max(c3);
        let res = Self::new(lo, hi);
        res.within_prim(p).then_some(res)
    }

    /// Sound transfer for checked `%` (sign follows dividend `a`):
    /// forbids `0 in b` AND forbids signed `(MIN, -1)`.
    pub fn raw_rem(p: PrimTy, a: Self, b: Self) -> Option<Self> {
        if !a.within_prim(p) || !b.within_prim(p) {
            return None;
        }
        if b.contains(0) {
            return None;
        }
        let (pmin, _) = Self::prim_bounds(p)?;
        if p.is_signed() && a.lo == pmin && b.contains(-1) {
            return None;
        }
        if a.lo == a.hi && b.lo == b.hi {
            let v = a.lo % b.lo;
            let res = Self::point(v);
            return res.within_prim(p).then_some(res);
        }
        let max_abs_b = b.lo.abs().max(b.hi.abs());
        let max_mag = max_abs_b - 1;
        let (lo, hi) = if a.lo >= 0 {
            (0, a.hi.min(max_mag))
        } else if a.hi <= 0 {
            (a.lo.max(-max_mag), 0)
        } else {
            (a.lo.max(-max_mag), a.hi.min(max_mag))
        };
        if lo <= hi {
            let res = Self::new(lo, hi);
            res.within_prim(p).then_some(res)
        } else {
            None
        }
    }

    /// Sound transfer for checked `<<`:
    /// requires `0 <= b < bit_width` AND non-overflowing non-negative LHS so result is exact
    /// and trap-free under both shift-count and value-overflow checking.
    pub fn raw_shl(p: PrimTy, a: Self, b: Self) -> Option<Self> {
        if !a.within_prim(p) || !b.within_prim(p) {
            return None;
        }
        let bits = p.bit_width() as i128;
        if b.lo < 0 || b.hi >= bits {
            return None;
        }
        if a.lo < 0 {
            return None;
        }
        let (_, pmax) = Self::prim_bounds(p)?;
        let lo = a.lo.checked_shl(b.lo as u32)?;
        let hi = a.hi.checked_shl(b.hi as u32)?;
        if hi <= pmax && lo <= hi {
            let res = Self::new(lo, hi);
            res.within_prim(p).then_some(res)
        } else {
            None
        }
    }

    /// Sound transfer for checked `>>` (arithmetic on signed, logical on unsigned):
    /// requires `0 <= b < bit_width`.
    pub fn raw_shr(p: PrimTy, a: Self, b: Self) -> Option<Self> {
        if !a.within_prim(p) || !b.within_prim(p) {
            return None;
        }
        let bits = p.bit_width() as i128;
        if b.lo < 0 || b.hi >= bits {
            return None;
        }
        let c0 = a.lo >> (b.lo as u32);
        let c1 = a.lo >> (b.hi as u32);
        let c2 = a.hi >> (b.lo as u32);
        let c3 = a.hi >> (b.hi as u32);
        let lo = c0.min(c1).min(c2).min(c3);
        let hi = c0.max(c1).max(c2).max(c3);
        let res = Self::new(lo, hi);
        res.within_prim(p).then_some(res)
    }

    /// Sound transfer for bitwise `&` (always trap-free in Blood).
    pub fn raw_bitand(p: PrimTy, a: Self, b: Self) -> Self {
        if a.lo == a.hi && b.lo == b.hi {
            let res = Self::point(a.lo & b.lo);
            if res.within_prim(p) {
                return res;
            }
        }
        if a.lo >= 0 && b.lo >= 0 {
            let res = Self::new(0, a.hi.min(b.hi));
            if res.within_prim(p) {
                return res;
            }
        }
        Self::top(p)
    }

    /// Sound transfer for bitwise `|` (always trap-free in Blood).
    pub fn raw_bitor(p: PrimTy, a: Self, b: Self) -> Self {
        if a.lo == a.hi && b.lo == b.hi {
            let res = Self::point(a.lo | b.lo);
            if res.within_prim(p) {
                return res;
            }
        }
        if a.lo >= 0 && b.lo >= 0 {
            let (_, pmax) = Self::prim_bounds(p).unwrap_or((0, 0));
            let hi = bit_cover(a.hi | b.hi).min(pmax);
            let lo = a.lo.max(b.lo).min(hi);
            let res = Self::new(lo, hi);
            if res.within_prim(p) {
                return res;
            }
        }
        Self::top(p)
    }

    /// Sound transfer for bitwise `^` (always trap-free in Blood).
    pub fn raw_bitxor(p: PrimTy, a: Self, b: Self) -> Self {
        if a.lo == a.hi && b.lo == b.hi {
            let res = Self::point(a.lo ^ b.lo);
            if res.within_prim(p) {
                return res;
            }
        }
        if a.lo >= 0 && b.lo >= 0 {
            let (_, pmax) = Self::prim_bounds(p).unwrap_or((0, 0));
            let hi = bit_cover(a.hi | b.hi).min(pmax);
            let res = Self::new(0, hi);
            if res.within_prim(p) {
                return res;
            }
        }
        Self::top(p)
    }

    /// Sound transfer for Blood integer-to-integer `.to_<dst>()` conversion.
    pub fn cast(dst: PrimTy, a: Self) -> Self {
        if a.within_prim(dst) {
            return a;
        }
        if a.lo == a.hi {
            let v = a.lo;
            let exact = match dst {
                PrimTy::I8 => (v as i8) as i128,
                PrimTy::I16 => (v as i16) as i128,
                PrimTy::I32 => (v as i32) as i128,
                PrimTy::I64 => (v as i64) as i128,
                PrimTy::U8 => (v as u8) as i128,
                PrimTy::U16 => (v as u16) as i128,
                PrimTy::U32 => (v as u32) as i128,
                PrimTy::U64 => (v as u64) as i128,
                _ => return Self::top(dst),
            };
            return Self::point(exact);
        }
        Self::top(dst)
    }

    /// True iff every index in `self` is guaranteed in-bounds for a container of length `len`.
    pub fn can_raw_index(self, len: usize) -> bool {
        len > 0 && self.lo >= 0 && self.hi < (len as i128)
    }
}

/// Smallest bitmask `2^k - 1 >= v` for non-negative `v`.
fn bit_cover(v: i128) -> i128 {
    if v <= 0 {
        return 0;
    }
    let u = v as u128;
    let bits = 128 - u.leading_zeros();
    if bits >= 127 {
        i128::MAX
    } else {
        (1i128 << bits) - 1
    }
}

/// Blood ownership state of an in-scope variable (Rules 1-16).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BindingState {
    /// Local owned binding (`let x: T = ...`): mutable, readable, view-borrowable, movable (when unlocked & same barrier).
    LiveOwned,
    /// Borrowed parameter (`x: T`): readable and view-borrowable, NEVER mutable or movable.
    BorrowParam,
    /// Mutable parameter (`mut x: T`): readable, mutable, view-borrowable, NEVER moved out of.
    MutParam,
    /// Immutable local (loop induction var, match binding, temporarily frozen outer var in a loop).
    ReadOnly,
    /// Active `view T` or `[T]` borrow locking all overlapping `origins` against mutation or move until scope exit.
    LiveView { origins: Vec<Place> },
    /// Affine binding already consumed by `move`; dead for all reads, mutations, borrows, and moves.
    Moved,
}

/// Metadata tracked per lexical binding in [`Env`].
#[derive(Debug, Clone)]
pub struct VarEntry {
    pub name: String,
    pub ty: Ty,
    pub state: BindingState,
    pub interval: Option<Interval>,
    /// Statically guaranteed minimum length for `str` (pure ASCII) or `Vec<T>` bindings.
    pub min_len: Option<usize>,
    pub scope_depth: usize,
    pub barrier_depth: usize,
}

/// Snapshot used to restore temporarily frozen outer bindings when exiting a loop.
#[derive(Debug, Clone)]
pub struct LoopRestore {
    saved_states: Vec<(usize, usize, BindingState)>,
}

/// Full clean-room static analysis environment for scope, ownership, borrows, and integer intervals.
#[derive(Debug, Clone)]
pub struct Env {
    scopes: Vec<Vec<VarEntry>>,
    pub move_barrier_depth: usize,
    /// Places temporarily locked by in-flight call args, `for` sources, or explicit guards.
    pub locked_roots: Vec<Place>,
    pub in_defer: bool,
    pub in_const_fn: bool,
    pub in_overflow_wrap: bool,
    pub in_match_guard: bool,
    /// Current loop nesting depth (`While`/`ForRange`/`Loop`).
    pub loop_depth: usize,
    pub active_services: BTreeSet<String>,
    pub active_fails: Vec<EnumId>,
    /// Number of structured concurrency `scope` blocks emitted in the current function.
    pub scope_blocks_emitted: usize,
    /// Number of user DAG helper calls emitted in the current function (prevents exponential VM blowup).
    pub dag_calls_emitted: usize,
    pub max_dag_calls: usize,
    next_var_id: usize,
    next_emi_id: u32,
}

impl Default for Env {
    fn default() -> Self {
        Self::new()
    }
}

impl Env {
    pub fn new() -> Self {
        Self {
            scopes: vec![Vec::new()],
            move_barrier_depth: 0,
            locked_roots: Vec::new(),
            in_defer: false,
            in_const_fn: false,
            in_overflow_wrap: false,
            in_match_guard: false,
            loop_depth: 0,
            active_services: BTreeSet::new(),
            active_fails: Vec::new(),
            scope_blocks_emitted: 0,
            dag_calls_emitted: 0,
            max_dag_calls: 3,
            next_var_id: 0,
            next_emi_id: 1,
        }
    }

    pub fn scope_depth(&self) -> usize {
        self.scopes.len().saturating_sub(1)
    }

    pub fn push_scope(&mut self) {
        self.scopes.push(Vec::new());
    }

    pub fn pop_scope(&mut self) {
        if self.scopes.len() > 1 {
            self.scopes.pop();
        }
    }

    pub fn fresh_var(&mut self, prefix: &str) -> String {
        let id = self.next_var_id;
        self.next_var_id += 1;
        format!("{prefix}{id}")
    }

    /// Reserve a contiguous block of `n` unique numeric IDs for temporary AST bindings.
    pub fn alloc_tmp_block(&mut self, n: usize) -> usize {
        let base = self.next_var_id;
        self.next_var_id += n;
        base
    }

    pub fn fresh_emi_id(&mut self) -> u32 {
        let id = self.next_emi_id;
        self.next_emi_id += 1;
        id
    }

    pub fn declare(
        &mut self,
        name: String,
        ty: Ty,
        state: BindingState,
        interval: Option<Interval>,
        min_len: Option<usize>,
    ) {
        let depth = self.scope_depth();
        let barrier_depth = self.move_barrier_depth;
        if let Some(top) = self.scopes.last_mut() {
            top.push(VarEntry {
                name,
                ty,
                state,
                interval,
                min_len,
                scope_depth: depth,
                barrier_depth,
            });
        }
    }

    pub fn lookup(&self, name: &str) -> Option<&VarEntry> {
        for scope in self.scopes.iter().rev() {
            for v in scope.iter().rev() {
                if v.name == name {
                    return Some(v);
                }
            }
        }
        None
    }

    pub fn lookup_mut(&mut self, name: &str) -> Option<&mut VarEntry> {
        for scope in self.scopes.iter_mut().rev() {
            for v in scope.iter_mut().rev() {
                if v.name == name {
                    return Some(v);
                }
            }
        }
        None
    }

    /// Iterate all visible bindings from innermost to outermost scope.
    pub fn all_vars(&self) -> impl Iterator<Item = &VarEntry> {
        self.scopes.iter().rev().flat_map(|s| s.iter().rev())
    }

    /// True if `place` overlaps any temporarily locked root OR any active `LiveView` origin in scope.
    pub fn is_locked(&self, place: &Place) -> bool {
        if self.locked_roots.iter().any(|l| l.overlaps(place)) {
            return true;
        }
        for scope in &self.scopes {
            for v in scope {
                if let BindingState::LiveView { origins } = &v.state {
                    if origins.iter().any(|o| o.overlaps(place)) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Blood ownership Rule: readable iff root binding exists and has not been moved.
    pub fn can_read(&self, place: &Place) -> bool {
        self.lookup(place.root_var())
            .is_some_and(|v| !matches!(v.state, BindingState::Moved))
    }

    /// Blood ownership Rules 4, 6, 8: mutable iff not in a pure guard, root is `LiveOwned` or
    /// `MutParam`, and no active `view` or call-arg lock overlaps `place` (disjoint fields allowed!).
    pub fn can_mutate(&self, place: &Place) -> bool {
        if self.in_match_guard {
            return false;
        }
        let Some(v) = self.lookup(place.root_var()) else {
            return false;
        };
        if !matches!(v.state, BindingState::LiveOwned | BindingState::MutParam) {
            return false;
        }
        !self.is_locked(place)
    }

    /// Blood ownership Rules 3, 5, 11, 14: an affine root binding may be moved iff not in a guard
    /// or defer, declared at the current `move_barrier_depth`, `LiveOwned`, and unlocked.
    /// `Copy` bindings may always be passed by `move` as long as they are readable.
    pub fn can_move(&self, place: &Place, tt: &TypeTable) -> bool {
        if self.in_match_guard || self.in_defer {
            return false;
        }
        let Some(v) = self.lookup(place.root_var()) else {
            return false;
        };
        if matches!(v.state, BindingState::Moved) {
            return false;
        }
        if v.ty.is_copy(tt) {
            return true;
        }
        if !matches!(place, Place::Var(_)) {
            return false;
        }
        matches!(v.state, BindingState::LiveOwned)
            && v.barrier_depth == self.move_barrier_depth
            && !self.is_locked(place)
    }

    /// Transition an affine local to `Moved` after a consuming `move` transfer.
    pub fn mark_moved(&mut self, name: &str, tt: &TypeTable) {
        if let Some(v) = self.lookup_mut(name) {
            if !v.ty.is_copy(tt) {
                v.state = BindingState::Moved;
                v.interval = None;
                v.min_len = None;
            }
        }
    }

    pub fn update_interval(&mut self, name: &str, iv: Option<Interval>) {
        if let Some(v) = self.lookup_mut(name) {
            v.interval = iv;
        }
    }

    pub fn widen_var_interval(&mut self, name: &str) {
        if let Some(v) = self.lookup_mut(name) {
            v.interval = v.ty.prim_int().map(Interval::top);
        }
    }

    pub fn update_min_len(&mut self, name: &str, min_len: Option<usize>) {
        if let Some(v) = self.lookup_mut(name) {
            v.min_len = min_len;
        }
    }

    pub fn push_lock(&mut self, place: Place) {
        self.locked_roots.push(place);
    }

    pub fn pop_locks(&mut self, count: usize) {
        let new_len = self.locked_roots.len().saturating_sub(count);
        self.locked_roots.truncate(new_len);
    }

    /// Enter a branch/loop barrier so outer affine locals cannot be partially moved.
    pub fn enter_barrier(&mut self) {
        self.move_barrier_depth += 1;
    }

    pub fn exit_barrier(&mut self) {
        self.move_barrier_depth = self.move_barrier_depth.saturating_sub(1);
    }

    /// Prepare `Env` before generating a loop body so intervals remain 100% sound across back-edges:
    /// - Increments `move_barrier_depth`
    /// - For outer mutable integer variables, either freezes half of them as `ReadOnly` (preserving
    ///   their tight intervals for raw arithmetic / raw indexing inside the loop) OR widens their
    ///   intervals to `Interval::top(prim)` so the loop body can freely mutate them without stale bounds!
    pub fn enter_loop_sound(&mut self, freeze_mask_seed: u64) -> LoopRestore {
        self.enter_barrier();
        let mut saved_states = Vec::new();
        let mut idx = 0u64;
        for (si, scope) in self.scopes.iter_mut().enumerate() {
            for (vi, v) in scope.iter_mut().enumerate() {
                if matches!(v.state, BindingState::LiveOwned | BindingState::MutParam) {
                    if let Some(p) = v.ty.prim_int() {
                        let has_tight = v
                            .interval
                            .is_some_and(|iv| iv.is_strictly_tighter_than_top(p));
                        // Freeze alternating tight-interval vars to keep raw checked ops inside loop,
                        // widen the rest so the loop body can still mutate accumulators safely.
                        if has_tight && ((freeze_mask_seed.wrapping_add(idx)) & 1) == 0 {
                            saved_states.push((si, vi, v.state.clone()));
                            v.state = BindingState::ReadOnly;
                        } else {
                            v.interval = Some(Interval::top(p));
                        }
                        idx += 1;
                    } else {
                        // Non-int outer mutables: keep min_len only if we never shrink Vecs/strs
                        // (our synthesizer only pushes/overwrites, never pops/clears).
                    }
                }
            }
        }
        LoopRestore { saved_states }
    }

    /// Restore temporarily frozen outer bindings upon exiting a loop.
    pub fn exit_loop_sound(&mut self, restore: LoopRestore) {
        for (si, vi, st) in restore.saved_states {
            if let Some(v) = self.scopes.get_mut(si).and_then(|s| s.get_mut(vi)) {
                v.state = st;
            }
        }
        self.exit_barrier();
    }

    /// Soundly merge two branch environments (e.g. `then` and `else` of `if`, or `match` arms)
    /// back into `self` for all outer scopes that existed before the branch.
    pub fn merge_branch_envs(&mut self, branches: &[Env]) {
        if branches.is_empty() {
            return;
        }
        // Keep monotonic ID counters ahead of all branches so variable/EMI names stay unique.
        for b in branches {
            self.next_var_id = self.next_var_id.max(b.next_var_id);
            self.next_emi_id = self.next_emi_id.max(b.next_emi_id);
            self.scope_blocks_emitted = self.scope_blocks_emitted.max(b.scope_blocks_emitted);
            self.dag_calls_emitted = self.dag_calls_emitted.max(b.dag_calls_emitted);
        }
        for (si, scope) in self.scopes.iter_mut().enumerate() {
            for (vi, v) in scope.iter_mut().enumerate() {
                let mut joined_iv: Option<Interval> = None;
                let mut iv_valid = true;
                let mut joined_len: Option<usize> = None;
                let mut len_valid = true;

                for b in branches {
                    if let Some(bv) = b.scopes.get(si).and_then(|s| s.get(vi)) {
                        match (joined_iv, bv.interval) {
                            (_, None) => iv_valid = false,
                            (None, Some(iv)) => joined_iv = Some(iv),
                            (Some(acc), Some(iv)) => joined_iv = Some(acc.join(iv)),
                        }
                        match (joined_len, bv.min_len) {
                            (_, None) => len_valid = false,
                            (None, Some(l)) => joined_len = Some(l),
                            (Some(acc), Some(l)) => joined_len = Some(acc.min(l)),
                        }
                    } else {
                        iv_valid = false;
                        len_valid = false;
                    }
                }
                v.interval = if iv_valid { joined_iv } else { None };
                v.min_len = if len_valid { joined_len } else { None };
            }
        }
    }

    /// Synchronize monotonic counters from a child env after exiting a scoped construct.
    pub fn sync_counters(&mut self, other: &Env) {
        self.next_var_id = self.next_var_id.max(other.next_var_id);
        self.next_emi_id = self.next_emi_id.max(other.next_emi_id);
        self.scope_blocks_emitted = self.scope_blocks_emitted.max(other.scope_blocks_emitted);
        self.dag_calls_emitted = self.dag_calls_emitted.max(other.dag_calls_emitted);
    }

    /// Check if `place`'s root variable is currently in scope and has a `PrimTy` interval.
    pub fn place_interval(&self, place: &Place) -> Option<Interval> {
        match place {
            Place::Var(name) => self.lookup(name).and_then(|v| v.interval),
            _ => None,
        }
    }
}
