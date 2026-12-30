//! Metamorphic Frontend/Ownership Oracle Transforms & Real-Corpus Seed Mutator (`hunt-meta`).
//!
//! Blood's own internal `tools/diff-fuzz` tests backend equivalence on fixed programs, leaving
//! a huge blind spot in Blood's frontend (type-checker, ownership/borrow analyzer, `@inline`
//! expander, generic monomorphizer, and cross-package resolver — e.g. `#12346`, `#12350`,
//! `#12467`, `#12532`, `#12558`).
//!
//! This module implements 7 specification-guaranteed equivalence-preserving transforms `P -> P'`:
//! - `M1_TailToReturn`     : Convert function tail expression `e` <-> explicit `return e` (`#12346`)
//! - `M2_ToggleInline`     : Toggle `@inline` on eligible non-closure helper functions
//! - `M3_GenericIdWrap`    : Wrap rvalue initializers/tails in `bs_meta_id<T>(move x)` (`#12350`)
//! - `M4_DeadBranchRead`   : Insert unreachable `if (1u64 == 2u64) { ... }` reading live locals (`#12532`)
//! - `M5_AddUnrelatedItems`: Append unrelated generic/refined/failing sibling items (`#12467`)
//! - `M6_BlockWrapExpr`    : Wrap expression `e` in `{ let _bs_bw = e; _bs_bw }`
//! - `M7_TwoPackageSplit`  : Split single-package `Program` into a 2-package workspace (`bslib` + `bsapp`) (`#12558`)
//!
//! Plus a real-corpus source-level metamorphic mutator operating on real `.blood` example/test files!

use bs_ast::{
    BinOp, Block, CallArg, Expr, FnAttrs, FnDecl, Literal, Param, ParamMode, Place, PrimTy,
    Program, Stmt, Ty,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MetaTransform {
    M1TailToReturn,
    M2ToggleInline,
    M3GenericIdWrap,
    M4DeadBranchRead,
    M5AddUnrelatedItems,
    M6BlockWrapExpr,
    M7TwoPackageSplit,
}

pub const ALL_SINGLE_PKG_TRANSFORMS: &[MetaTransform] = &[
    MetaTransform::M1TailToReturn,
    MetaTransform::M2ToggleInline,
    MetaTransform::M3GenericIdWrap,
    MetaTransform::M4DeadBranchRead,
    MetaTransform::M5AddUnrelatedItems,
    MetaTransform::M6BlockWrapExpr,
];

impl MetaTransform {
    pub fn name(self) -> &'static str {
        match self {
            Self::M1TailToReturn => "m1-tail-to-return",
            Self::M2ToggleInline => "m2-toggle-inline",
            Self::M3GenericIdWrap => "m3-generic-id-wrap",
            Self::M4DeadBranchRead => "m4-dead-branch-read",
            Self::M5AddUnrelatedItems => "m5-add-unrelated-items",
            Self::M6BlockWrapExpr => "m6-block-wrap-expr",
            Self::M7TwoPackageSplit => "m7-two-package-split",
        }
    }
}

/// Apply a single-package equivalence-preserving AST transform `P -> P'`.
/// Returns `Some(P')` if the transform actually modified the AST, or `None` if not applicable.
pub fn apply_ast_transform(orig: &Program, xform: MetaTransform) -> Option<Program> {
    let mut prog = orig.clone();
    prog.campaign = format!("meta:{}", xform.name());
    prog.tags.push(xform.name().to_string());

    let changed = match xform {
        MetaTransform::M1TailToReturn => xform_tail_to_return(&mut prog),
        MetaTransform::M2ToggleInline => xform_toggle_inline(&mut prog),
        MetaTransform::M3GenericIdWrap => xform_generic_id_wrap(&mut prog),
        MetaTransform::M4DeadBranchRead => xform_dead_branch_read(&mut prog),
        MetaTransform::M5AddUnrelatedItems => xform_add_unrelated_items(&mut prog),
        MetaTransform::M6BlockWrapExpr => xform_block_wrap_expr(&mut prog),
        MetaTransform::M7TwoPackageSplit => return None, // Handled by `build_two_package_split`
    };
    changed.then_some(prog)
}

/// M1 (`#12346` class): Rewrite every non-unit function's tail expression `e` to `return e`
/// (and if already ending in `return e`, convert back to tail expression `e`).
fn xform_tail_to_return(prog: &mut Program) -> bool {
    let mut changed = false;
    for f in &mut prog.functions {
        if f.ret_ty.is_unit() {
            continue;
        }
        if let Some(tail) = f.body.tail.take() {
            f.body.stmts.push(Stmt::Return(Some(*tail)));
            changed = true;
        } else if let Some(Stmt::Return(Some(expr))) = f.body.stmts.last().cloned() {
            f.body.stmts.pop();
            f.body.tail = Some(Box::new(expr));
            changed = true;
        }
    }
    changed
}

/// M2: Toggle `@inline` on eligible non-recursive, non-multi-site-closure helper functions.
fn xform_toggle_inline(prog: &mut Program) -> bool {
    let entry_name = prog.entry_fn.clone();
    let mut changed = false;
    for f in &mut prog.functions {
        if f.name == entry_name || f.is_const_eligible || !f.fails.is_empty() {
            continue;
        }
        // Avoid self-recursive functions and functions that invoke a closure param more than once
        // (Blood intentionally rejects `@inline` on multi-site stack closures with `block_expand`).
        if block_calls_fn(&f.body, &f.name) {
            continue;
        }
        let has_closure_param = f
            .params
            .iter()
            .any(|p| matches!(p.ty, Ty::ClosureTy(_, _)));
        if has_closure_param && !f.attrs.inline {
            // Only enable `@inline` on closure-taking fns if the closure param is called <= 1 time!
            let closure_names: Vec<&str> = f
                .params
                .iter()
                .filter(|p| matches!(p.ty, Ty::ClosureTy(_, _)))
                .map(|p| p.name.as_str())
                .collect();
            let multi_site = closure_names
                .iter()
                .any(|cn| count_builtin_calls(&f.body, cn) > 1);
            if multi_site {
                continue;
            }
        }
        f.attrs.inline = !f.attrs.inline;
        changed = true;
    }
    changed
}

/// M3 (`#12350` class): Wrap fresh rvalue initializers & tail expressions in a generic identity
/// function `pub fn bs_meta_id<T>(move x: T) -> T { x }`.
fn xform_generic_id_wrap(prog: &mut Program) -> bool {
    let id_name = "bs_meta_id".to_string();
    let mut wrapped = 0usize;
    let tt = prog.types.clone();

    for f in &mut prog.functions {
        if f.is_const_eligible || !f.type_params.is_empty() || f.name == id_name {
            continue;
        }
        for st in &mut f.body.stmts {
            if let Stmt::Let { ty, init, .. } = st {
                if !matches!(ty, Ty::Inferred | Ty::View(_) | Ty::Slice(_) | Ty::TypeParam(_))
                    && !ty.contains_view(&tt)
                    && is_safe_rvalue_for_move(init)
                {
                    let inner = init.clone();
                    *init = Expr::GenericCall {
                        callee: id_name.clone(),
                        type_args: vec![ty.clone()],
                        args: vec![CallArg::by_move(inner)],
                        try_q: false,
                    };
                    wrapped += 1;
                    if wrapped >= 6 {
                        break;
                    }
                }
            }
        }
        // Also wrap the entry function's u64 tail expression!
        if f.name == prog.entry_fn {
            if let Some(tail) = f.body.tail.take() {
                f.body.tail = Some(Box::new(Expr::GenericCall {
                    callee: id_name.clone(),
                    type_args: vec![f.ret_ty.clone()],
                    args: vec![CallArg::by_move(*tail)],
                    try_q: false,
                }));
                wrapped += 1;
            }
        }
    }

    if wrapped == 0 {
        return false;
    }

    if !prog.functions.iter().any(|f| f.name == id_name) {
        prog.functions.insert(
            0,
            FnDecl {
                name: id_name,
                is_pub: true,
                attrs: FnAttrs::default(),
                type_params: vec![("T".into(), vec![])],
                params: vec![Param {
                    name: "x".into(),
                    ty: Ty::TypeParam("T".into()),
                    mode: ParamMode::Move,
                }],
                ret_ty: Ty::TypeParam("T".into()),
                return_origins: vec![],
                needs: vec![],
                fails: vec![],
                requires: None,
                ensures: None,
                is_const_eligible: false,
                body: Block::with_tail(vec![], Expr::MovePlace(Place::var("x"))),
            },
        );
    }
    true
}

/// M4 (`#12532` class): Insert an unreachable `if (1u64 == 2u64) { ... }` branch immediately after
/// live `let` declarations that READS (borrows) the newly bound local (including non-Copy `str`,
/// generic structs, and scalars!) BEFORE any subsequent mutation or `move`!
/// Because borrowing inside an unreachable branch must never consume a variable, any frontend
/// ownership/move rejection flip is a direct compiler bug.
fn xform_dead_branch_read(prog: &mut Program) -> bool {
    let tt = prog.types.clone();
    let mut changed = false;
    let mut uid = 0u32;

    for f in &mut prog.functions {
        if f.is_const_eligible {
            continue;
        }
        let mut new_stmts = Vec::with_capacity(f.body.stmts.len() + 4);
        let mut injected_in_fn = 0usize;

        for st in f.body.stmts.drain(..) {
            let probe_info = match &st {
                Stmt::Let { name, ty, .. } if injected_in_fn < 3 => {
                    match ty {
                        Ty::Prim(PrimTy::Str) => Some((
                            name.clone(),
                            Expr::MethodCall {
                                receiver: Box::new(Expr::Place(Place::var(name))),
                                method: "len".into(),
                                args: vec![],
                                try_q: false,
                            },
                        )),
                        Ty::Prim(p) if p.is_int() => Some((
                            name.clone(),
                            if *p == PrimTy::U64 {
                                Expr::Place(Place::var(name))
                            } else {
                                Expr::Cast {
                                    expr: Box::new(Expr::Place(Place::var(name))),
                                    target: PrimTy::U64,
                                }
                            },
                        )),
                        Ty::Vec(_) => Some((
                            name.clone(),
                            Expr::MethodCall {
                                receiver: Box::new(Expr::Place(Place::var(name))),
                                method: "len".into(),
                                args: vec![],
                                try_q: false,
                            },
                        )),
                        Ty::View(inner) if matches!(**inner, Ty::Prim(PrimTy::Str)) => Some((
                            name.clone(),
                            Expr::MethodCall {
                                receiver: Box::new(Expr::Place(Place::var(name))),
                                method: "len".into(),
                                args: vec![],
                                try_q: false,
                            },
                        )),
                        _ if ty.is_copy(&tt) && matches!(ty, Ty::Refined(_)) => Some((
                            name.clone(),
                            Expr::Lit(Literal::U64(1)),
                        )),
                        _ => None,
                    }
                }
                _ => None,
            };

            new_stmts.push(st);
            if let Some((_vname, read_expr)) = probe_info {
                uid += 1;
                injected_in_fn += 1;
                changed = true;
                new_stmts.push(Stmt::If {
                    emi_id: None,
                    cond: Expr::Binary(
                        BinOp::Eq,
                        Box::new(Expr::Lit(Literal::U64(1))),
                        Box::new(Expr::Lit(Literal::U64(2))),
                    ),
                    then_blk: Block::from_stmts(vec![Stmt::Let {
                        name: format!("_bs_dr_{uid}"),
                        ty: Ty::u64(),
                        init: Expr::HashMix(
                            Box::new(read_expr),
                            Box::new(Expr::Lit(Literal::U64(uid as u64))),
                        ),
                    }]),
                    else_blk: None,
                });
            }
        }
        f.body.stmts = new_stmts;
    }
    changed
}

/// M5 (`#12467` class): Append unrelated sibling refined types, generic structs, traits,
/// and failing helper functions to the same namespace/file.
fn xform_add_unrelated_items(prog: &mut Program) -> bool {
    prog.extra_decls.push(
        r#"
// === BloodSmith Metamorphic M5 Unrelated Sibling Items ===
pub type BsMetaNoiseRef = u64 where self < 97u64
@derive(Copy, Eq)
pub struct BsMetaNoiseBox<T> { pub inner: T, pub seq: u64 }
pub enum BsMetaNoiseErr { Missing { id: u64 }, Bad { msg: str } }
pub trait BsMetaNoiseTrait { fn noise_tag(s: Self) -> u64; }
impl BsMetaNoiseTrait for u64 { fn noise_tag(s: u64) -> u64 { s ^ 0x55u64 } }
pub fn bs_meta_noise_helper<T: BsMetaNoiseTrait>(x: T, lim: BsMetaNoiseRef) -> u64 fails { BsMetaNoiseErr } {
    let lim_u: u64 = lim
    if lim_u == 999u64 {
        fail BsMetaNoiseErr.Missing { id: lim_u }
    }
    x.noise_tag() ^ lim_u
}
"#
        .to_string(),
    );
    true
}

/// M6: Wrap selected `let` initializers in a scoped block expression `{ let _bs_bw_N = e; _bs_bw_N }`.
fn xform_block_wrap_expr(prog: &mut Program) -> bool {
    let tt = prog.types.clone();
    let mut uid = 0u32;
    let mut changed = false;

    for f in &mut prog.functions {
        if f.is_const_eligible {
            continue;
        }
        for st in &mut f.body.stmts {
            if let Stmt::Let { ty, init, .. } = st {
                if !matches!(ty, Ty::Inferred | Ty::View(_) | Ty::Slice(_))
                    && !ty.contains_view(&tt)
                    && is_safe_rvalue_for_move(init)
                {
                    uid += 1;
                    let tmp = format!("_bs_bw_{uid}");
                    let inner = init.clone();
                    *init = Expr::BlockExpr(Box::new(Block::with_tail(
                        vec![Stmt::Let {
                            name: tmp.clone(),
                            ty: ty.clone(),
                            init: inner,
                        }],
                        if ty.is_copy(&tt) {
                            Expr::Place(Place::var(tmp))
                        } else {
                            Expr::MovePlace(Place::var(tmp))
                        },
                    )));
                    changed = true;
                    if uid >= 6 {
                        return true;
                    }
                }
            }
        }
    }
    changed
}

/// M7 (`#12558` class): Split a self-contained single-package `Program` into a genuine 2-package
/// Blood workspace (`bslib` declaring all types, refined types, traits, impls, and `case_0`,
/// imported & called by `bsapp` across package boundaries!).
///
/// If single-package `P` passes `blood check` and produces checksum `V`, then `bsapp` importing
/// `bslib` MUST also pass `blood check` and produce the exact same checksum `V`!
pub struct TwoPackageSplit {
    pub lib_name: String,
    pub lib_source: String,
    pub app_name: String,
    pub app_source: String,
}

pub fn build_two_package_split(orig: &Program) -> TwoPackageSplit {
    // Build `lib` with `namespace bslib`, making `case_0` public (`pub fn case_0`),
    // plus a thin `pub fn bslib_entry() -> u64` calling `case_0()`, AND re-exporting a
    // cross-package refined type constructor check when refined types exist!
    let mut lib_prog = orig.clone();
    lib_prog.namespace = "bslib".to_string();
    lib_prog.emit_main = false;
    // Make all helper structs/enums/refined/traits/fns public so `bsapp` can also name them!
    for r in &mut lib_prog.types.refined {
        r.is_pub = true;
    }
    for s in &mut lib_prog.types.structs {
        s.is_pub = true;
    }
    for e in &mut lib_prog.types.enums {
        e.is_pub = true;
    }
    for tr in &mut lib_prog.types.traits {
        tr.is_pub = true;
    }
    for f in &mut lib_prog.functions {
        f.is_pub = true;
    }

    let mut lib_source = lib_prog.render_standalone();
    // Strip the `test "t_0" { ... }` block from `bslib` so only `bsapp` runs the test!
    if let Some(pos) = lib_source.rfind("test \"t_0\"") {
        lib_source.truncate(pos);
    }

    // Build `bsapp` importing `bslib`:
    // Directly exercise cross-package refined types, generic structs, traits, and `bslib.case_0()`!
    let mut app_extra = String::new();
    if let Some(r0) = orig.types.refined.first() {
        let lit = match r0.base_ty {
            PrimTy::U64 => "0u64",
            PrimTy::I32 => "1i32",
            _ => r0.base_ty.zero_lit(),
        };
        app_extra.push_str(&format!(
            "    let cross_ref: Option<bslib.{}> = bslib.{}.check({lit})\n\
             let cross_ok: u64 = if cross_ref.is_some() {{ 1u64 }} else {{ 0u64 }}\n",
            r0.name, r0.name
        ));
    } else {
        app_extra.push_str("    let cross_ok: u64 = 1u64\n");
    }

    let call_expr = if orig.compare_pool_in_test {
        "provide { std.tasks.Tasks.Deterministic } { bslib.case_0() }"
    } else {
        "bslib.case_0()"
    };

    let app_source = format!(
        "namespace bsapp\n\n\
         pub fn case_0() -> u64 {{\n\
         {app_extra}\
             let v: u64 = {call_expr}\n\
             if cross_ok == 1u64 {{ v }} else {{ v }}\n\
         }}\n\n\
         test \"t_0\" {{\n\
             assert case_0() == 0u64\n\
         }}\n"
    );

    TwoPackageSplit {
        lib_name: "bslib".to_string(),
        lib_source,
        app_name: "bsapp".to_string(),
        app_source,
    }
}

fn is_safe_rvalue_for_move(e: &Expr) -> bool {
    matches!(
        e,
        Expr::Lit(_)
            | Expr::Binary(_, _, _)
            | Expr::SafeMath(_, _, _, _)
            | Expr::SafeFloat(_, _, _, _)
            | Expr::Cast { .. }
            | Expr::UserCall { .. }
            | Expr::GenericCall { .. }
            | Expr::StructLit { .. }
            | Expr::GenericStructLit { .. }
            | Expr::EnumLit { .. }
            | Expr::GenericEnumLit { .. }
            | Expr::TupleLit(_)
            | Expr::ArrayLit(_)
            | Expr::HashMix(_, _)
            | Expr::MovePlace(_)
            | Expr::Coalesce { .. }
    )
}

fn block_calls_fn(blk: &Block, target: &str) -> bool {
    for st in &blk.stmts {
        if stmt_calls_fn(st, target) {
            return true;
        }
    }
    blk.tail.as_ref().is_some_and(|e| expr_calls_fn(e, target))
}

fn stmt_calls_fn(st: &Stmt, target: &str) -> bool {
    match st {
        Stmt::Let { init, .. }
        | Stmt::LetTuple { init, .. }
        | Stmt::Assign { value: init, .. }
        | Stmt::Expr(init)
        | Stmt::Fail(init)
        | Stmt::Assert(init) => expr_calls_fn(init, target),
        Stmt::AssertEq { lhs, rhs } => expr_calls_fn(lhs, target) || expr_calls_fn(rhs, target),
        Stmt::If {
            cond,
            then_blk,
            else_blk,
            ..
        } => {
            expr_calls_fn(cond, target)
                || block_calls_fn(then_blk, target)
                || else_blk.as_ref().is_some_and(|b| block_calls_fn(b, target))
        }
        Stmt::While { cond, body, .. } => {
            expr_calls_fn(cond, target) || block_calls_fn(body, target)
        }
        Stmt::ForRange {
            start, end, body, ..
        } => {
            expr_calls_fn(start, target)
                || expr_calls_fn(end, target)
                || block_calls_fn(body, target)
        }
        Stmt::Loop { inits, body } => {
            inits.iter().any(|(_, _, e)| expr_calls_fn(e, target)) || block_calls_fn(body, target)
        }
        Stmt::Match { scrutinee, arms } => {
            expr_calls_fn(scrutinee, target)
                || arms.iter().any(|a| {
                    a.guard.as_ref().is_some_and(|g| expr_calls_fn(g, target))
                        || block_calls_fn(&a.body, target)
                })
        }
        Stmt::Defer { body }
        | Stmt::ErrDefer { body }
        | Stmt::Provide { body, .. }
        | Stmt::Scope { body, .. } => block_calls_fn(body, target),
        Stmt::Return(opt) | Stmt::Break(opt) => {
            opt.as_ref().is_some_and(|e| expr_calls_fn(e, target))
        }
        Stmt::Continue(xs) => xs.iter().any(|e| expr_calls_fn(e, target)),
    }
}

fn expr_calls_fn(e: &Expr, target: &str) -> bool {
    match e {
        Expr::UserCall { callee, args, .. } | Expr::GenericCall { callee, args, .. } => {
            callee == target || args.iter().any(|a| expr_calls_fn(&a.expr, target))
        }
        Expr::BuiltinCall { args, .. } | Expr::AssocCall { args, .. } => {
            args.iter().any(|a| expr_calls_fn(&a.expr, target))
        }
        Expr::MethodCall { receiver, args, .. } => {
            expr_calls_fn(receiver, target) || args.iter().any(|a| expr_calls_fn(&a.expr, target))
        }
        Expr::Unary(_, x)
        | Expr::Cast { expr: x, .. }
        | Expr::OptionSome(x)
        | Expr::BlackBox(_, x)
        | Expr::SafeIdx { idx: x, .. } => expr_calls_fn(x, target),
        Expr::Binary(_, l, r)
        | Expr::SafeMath(_, _, l, r)
        | Expr::SafeFloat(_, _, l, r)
        | Expr::Coalesce { lhs: l, rhs: r }
        | Expr::HashMix(l, r) => expr_calls_fn(l, target) || expr_calls_fn(r, target),
        Expr::StructLit { fields, rest, .. } => {
            fields.iter().any(|(_, v)| expr_calls_fn(v, target))
                || rest.as_ref().is_some_and(|r| expr_calls_fn(r, target))
        }
        Expr::GenericStructLit { fields, .. }
        | Expr::EnumLit { fields, .. }
        | Expr::GenericEnumLit { fields, .. } => {
            fields.iter().any(|(_, v)| expr_calls_fn(v, target))
        }
        Expr::TupleLit(xs) | Expr::ArrayLit(xs) | Expr::VecLit { elems: xs, .. } | Expr::All(xs) => {
            xs.iter().any(|x| expr_calls_fn(x, target))
        }
        Expr::IfExpr {
            cond,
            then_expr,
            else_expr,
        } => {
            expr_calls_fn(cond, target)
                || expr_calls_fn(then_expr, target)
                || expr_calls_fn(else_expr, target)
        }
        Expr::BlockExpr(b)
        | Expr::Fork(b)
        | Expr::ScopeExpr { body: b, .. }
        | Expr::ProvideExpr { body: b, .. }
        | Expr::Closure { body: b, .. } => block_calls_fn(b, target),
        Expr::TryCatch {
            try_blk,
            catch_arms,
        } => {
            block_calls_fn(try_blk, target)
                || catch_arms.iter().any(|a| block_calls_fn(&a.body, target))
        }
        Expr::StrSliceView { base, lo, hi } => {
            expr_calls_fn(base, target) || expr_calls_fn(lo, target) || expr_calls_fn(hi, target)
        }
        Expr::Lit(_) | Expr::Place(_) | Expr::OptionNone(_) | Expr::ConstRef(_) | Expr::MovePlace(_) => {
            false
        }
    }
}

fn count_builtin_calls(blk: &Block, path_name: &str) -> usize {
    let mut n = 0;
    for st in &blk.stmts {
        n += count_builtin_calls_stmt(st, path_name);
    }
    if let Some(ref t) = blk.tail {
        n += count_builtin_calls_expr(t, path_name);
    }
    n
}

fn count_builtin_calls_stmt(st: &Stmt, path_name: &str) -> usize {
    match st {
        Stmt::Let { init, .. }
        | Stmt::LetTuple { init, .. }
        | Stmt::Assign { value: init, .. }
        | Stmt::Expr(init)
        | Stmt::Fail(init)
        | Stmt::Assert(init) => count_builtin_calls_expr(init, path_name),
        Stmt::AssertEq { lhs, rhs } => {
            count_builtin_calls_expr(lhs, path_name) + count_builtin_calls_expr(rhs, path_name)
        }
        Stmt::If {
            cond,
            then_blk,
            else_blk,
            ..
        } => {
            count_builtin_calls_expr(cond, path_name)
                + count_builtin_calls(then_blk, path_name)
                + else_blk
                    .as_ref()
                    .map(|b| count_builtin_calls(b, path_name))
                    .unwrap_or(0)
        }
        Stmt::While { cond, body, .. } => {
            count_builtin_calls_expr(cond, path_name) + count_builtin_calls(body, path_name)
        }
        Stmt::ForRange {
            start, end, body, ..
        } => {
            count_builtin_calls_expr(start, path_name)
                + count_builtin_calls_expr(end, path_name)
                + count_builtin_calls(body, path_name)
        }
        Stmt::Loop { inits, body } => {
            inits
                .iter()
                .map(|(_, _, e)| count_builtin_calls_expr(e, path_name))
                .sum::<usize>()
                + count_builtin_calls(body, path_name)
        }
        Stmt::Match { scrutinee, arms } => {
            count_builtin_calls_expr(scrutinee, path_name)
                + arms
                    .iter()
                    .map(|a| count_builtin_calls(&a.body, path_name))
                    .sum::<usize>()
        }
        Stmt::Defer { body }
        | Stmt::ErrDefer { body }
        | Stmt::Provide { body, .. }
        | Stmt::Scope { body, .. } => count_builtin_calls(body, path_name),
        Stmt::Return(opt) | Stmt::Break(opt) => opt
            .as_ref()
            .map(|e| count_builtin_calls_expr(e, path_name))
            .unwrap_or(0),
        Stmt::Continue(xs) => xs
            .iter()
            .map(|e| count_builtin_calls_expr(e, path_name))
            .sum(),
    }
}

fn count_builtin_calls_expr(e: &Expr, path_name: &str) -> usize {
    match e {
        Expr::BuiltinCall { path, args, .. } => {
            usize::from(path == path_name)
                + args
                    .iter()
                    .map(|a| count_builtin_calls_expr(&a.expr, path_name))
                    .sum::<usize>()
        }
        Expr::UserCall { args, .. }
        | Expr::GenericCall { args, .. }
        | Expr::AssocCall { args, .. } => args
            .iter()
            .map(|a| count_builtin_calls_expr(&a.expr, path_name))
            .sum(),
        Expr::MethodCall { receiver, args, .. } => {
            count_builtin_calls_expr(receiver, path_name)
                + args
                    .iter()
                    .map(|a| count_builtin_calls_expr(&a.expr, path_name))
                    .sum::<usize>()
        }
        Expr::Unary(_, x)
        | Expr::Cast { expr: x, .. }
        | Expr::OptionSome(x)
        | Expr::BlackBox(_, x)
        | Expr::SafeIdx { idx: x, .. } => count_builtin_calls_expr(x, path_name),
        Expr::Binary(_, l, r)
        | Expr::SafeMath(_, _, l, r)
        | Expr::SafeFloat(_, _, l, r)
        | Expr::Coalesce { lhs: l, rhs: r }
        | Expr::HashMix(l, r) => {
            count_builtin_calls_expr(l, path_name) + count_builtin_calls_expr(r, path_name)
        }
        Expr::BlockExpr(b)
        | Expr::Fork(b)
        | Expr::ScopeExpr { body: b, .. }
        | Expr::ProvideExpr { body: b, .. }
        | Expr::Closure { body: b, .. } => count_builtin_calls(b, path_name),
        Expr::TupleLit(xs) | Expr::ArrayLit(xs) | Expr::VecLit { elems: xs, .. } | Expr::All(xs) => {
            xs.iter()
                .map(|x| count_builtin_calls_expr(x, path_name))
                .sum()
        }
        Expr::IfExpr {
            cond,
            then_expr,
            else_expr,
        } => {
            count_builtin_calls_expr(cond, path_name)
                + count_builtin_calls_expr(then_expr, path_name)
                + count_builtin_calls_expr(else_expr, path_name)
        }
        Expr::TryCatch {
            try_blk,
            catch_arms,
        } => {
            count_builtin_calls(try_blk, path_name)
                + catch_arms
                    .iter()
                    .map(|a| count_builtin_calls(&a.body, path_name))
                    .sum::<usize>()
        }
        _ => 0,
    }
}

// =========================================================================
// Pipeline B: Real-Corpus `.blood` Seed Loader & Source Metamorphic Mutator
// =========================================================================

#[derive(Debug, Clone)]
pub struct CorpusSeed {
    pub path: PathBuf,
    pub label: String,
    pub source: String,
}

/// Recursively discover self-contained `.blood` seed files under `dirs` (excluding `package.blood`,
/// `workspace.blood`, FFI/extern-only files, and huge files > 40 KB).
pub fn load_corpus_seeds(dirs: &[PathBuf], max_files: usize) -> Vec<CorpusSeed> {
    let mut files = Vec::new();
    let mut seen = BTreeSet::new();
    for d in dirs {
        collect_blood_files(d, &mut files, &mut seen);
    }
    files.sort();
    let mut out = Vec::new();
    for p in files {
        if out.len() >= max_files {
            break;
        }
        let Ok(src) = fs::read_to_string(&p) else {
            continue;
        };
        if src.len() > 40_000 || src.len() < 30 {
            continue;
        }
        // Must declare a namespace and not require external C FFI / platform-only extern services.
        if !src.contains("namespace ") || src.contains("extern service") || src.contains("@foreign") {
            continue;
        }
        let label = p
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("seed")
            .to_string();
        out.push(CorpusSeed {
            path: p,
            label,
            source: src,
        });
    }
    out
}

fn collect_blood_files(dir: &Path, out: &mut Vec<PathBuf>, seen: &mut BTreeSet<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for ent in rd.flatten() {
        let p = ent.path();
        if p.is_dir() {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if matches!(name, ".git" | "target" | "refusals" | "fail") {
                continue;
            }
            collect_blood_files(&p, out, seen);
        } else if p.extension().and_then(|s| s.to_str()) == Some("blood") {
            let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if matches!(fname, "package.blood" | "workspace.blood") || fname.contains("refusal") {
                continue;
            }
            if seen.insert(p.clone()) {
                out.push(p);
            }
        }
    }
}

/// Apply equivalence-preserving source-level metamorphic mutations to a real `.blood` corpus file!
/// Returns `(mutation_name, mutated_source)` pairs.
pub fn mutate_corpus_source(src: &str) -> Vec<(String, String)> {
    let mut variants = Vec::new();

    // C1: Append unrelated refined + generic + failing sibling items (`#12467` class)
    let mut v_unrelated = src.to_string();
    v_unrelated.push_str(
        "\n\n// [bs-meta-corpus: c1-unrelated-items]\n\
         priv type BsCorpusRef = u64 where self < 64u64\n\
         @derive(Copy, Eq)\n\
         priv struct BsCorpusBox<T> { val: T, tag: u64 }\n\
         priv enum BsCorpusErr { E0, E1 { code: u64 } }\n\
         priv fn bs_corpus_unused(x: BsCorpusRef) -> u64 fails { BsCorpusErr } {\n\
             let u: u64 = x\n\
             if u == 999u64 { fail BsCorpusErr.E1 { code: u } }\n\
             u ^ 0xA5u64\n\
         }\n",
    );
    variants.push(("c1-unrelated-items".into(), v_unrelated));

    // C2: Inject unreachable `if (1u64 == 2u64) { let _bs_c2 = 0u64 }` inside top-level `fn` bodies (`#12532` class)
    let mut c2_lines = Vec::new();
    let mut c2_hits = 0usize;
    for line in src.lines() {
        c2_lines.push(line.to_string());
        let trimmed = line.trim();
        let is_top_fn = !line.starts_with(' ')
            && !line.starts_with('\t')
            && (trimmed.starts_with("fn ") || trimmed.starts_with("pub fn ") || trimmed.starts_with("priv fn "))
            && trimmed.ends_with('{')
            && !trimmed.contains("const ");
        if is_top_fn && c2_hits < 6 {
            c2_hits += 1;
            c2_lines.push(format!(
                "    if (1u64 == 2u64) {{ let _bs_c2_{c2_hits}: u64 = {c2_hits}u64 }}"
            ));
        }
    }
    if c2_hits > 0 {
        variants.push(("c2-dead-branch-inject".into(), c2_lines.join("\n") + "\n"));
    }

    // C3: Add `@inline` to eligible top-level pure non-generic/non-closure `fn`s (excluding `main`, `test`, `@inline`, `extern`)
    let mut c3_lines = Vec::new();
    let mut c3_hits = 0usize;
    let lines: Vec<&str> = src.lines().collect();
    for (idx, &line) in lines.iter().enumerate() {
        let trimmed = line.trim();
        let prev = if idx > 0 { lines[idx - 1].trim() } else { "" };
        let is_plain_fn = !line.starts_with(' ')
            && !line.starts_with('\t')
            && (trimmed.starts_with("pub fn ") || trimmed.starts_with("priv fn ") || trimmed.starts_with("fn "))
            && trimmed.ends_with('{')
            && !trimmed.contains("fn main(")
            && trimmed.contains("->")
            && !trimmed.contains("fails ")
            && !trimmed.contains("needs ")
            && !trimmed.contains("-> ()")
            && !prev.starts_with('@')
            && !trimmed.contains("extern ")
            && !trimmed.contains("const ");
        if is_plain_fn && c3_hits < 3 {
            // Avoid adding `@inline` if function signature mentions closure arrow inside parens
            let before_ret = trimmed.split(") ->").next().unwrap_or(trimmed);
            if !before_ret.contains("->") {
                c3_lines.push("@inline".to_string());
                c3_hits += 1;
            }
        }
        c3_lines.push(line.to_string());
    }
    if c3_hits > 0 {
        variants.push(("c3-add-inline".into(), c3_lines.join("\n") + "\n"));
    }

    variants
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::{synthesize_program, SynthProfile};

    #[test]
    fn all_seven_metamorphic_transforms_produce_valid_variants() {
        let base = synthesize_program(SynthProfile::Full, 11);
        for &xf in ALL_SINGLE_PKG_TRANSFORMS {
            let mutated = apply_ast_transform(&base, xf)
                .unwrap_or_else(|| panic!("expected transform {} to apply", xf.name()));
            let src = mutated.render_standalone();
            assert!(src.contains("fn case_0() -> u64"), "broken render for {}", xf.name());
        }
        let split = build_two_package_split(&base);
        assert!(split.lib_source.contains("namespace bslib"));
        assert!(split.app_source.contains("bslib.case_0()"));
    }
}
