//! Structural AST complexity metrics and feature inventory (Csmith-grade telemetry).

use crate::ast::{Block, Expr, Program, Stmt};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AstStats {
    pub structs: usize,
    pub enums: usize,
    pub refined: usize,
    pub traits: usize,
    pub impls: usize,
    pub services: usize,
    pub layers: usize,
    pub consts: usize,
    pub functions: usize,
    pub stmts: usize,
    pub exprs: usize,
    pub max_cfg_depth: usize,
    pub max_expr_depth: usize,
    pub user_calls: usize,
    pub safe_math_ops: usize,
    pub raw_checked_ops: usize,
    pub emi_branches: usize,
    pub features: BTreeSet<String>,
}

impl Program {
    pub fn stats(&self) -> AstStats {
        let mut st = AstStats {
            structs: self.types.structs.len(),
            enums: self.types.enums.len(),
            refined: self.types.refined.len(),
            traits: self.types.traits.len(),
            impls: self.types.impls.len(),
            services: self.types.services.len(),
            layers: self.types.layers.len(),
            consts: self.consts.len(),
            functions: self.functions.len(),
            ..Default::default()
        };
        if !self.types.refined.is_empty() {
            st.features.insert("refined".into());
        }
        if !self.types.traits.is_empty() {
            st.features.insert("traits".into());
        }
        if !self.types.impls.is_empty() {
            st.features.insert("impls".into());
        }
        if self.types.structs.iter().any(|s| !s.type_params.is_empty())
            || self.types.enums.iter().any(|e| !e.type_params.is_empty())
            || self.functions.iter().any(|f| !f.type_params.is_empty())
        {
            st.features.insert("generics".into());
        }
        if !self.types.structs.is_empty() {
            st.features.insert("structs".into());
        }
        if !self.types.enums.is_empty() {
            st.features.insert("enums".into());
        }
        if !self.types.services.is_empty() {
            st.features.insert("services".into());
        }
        if !self.const_checks.is_empty() {
            st.features.insert("const_parity".into());
        }
        for c in &self.consts {
            walk_expr(&c.value, 1, &mut st);
        }
        for l in &self.types.layers {
            for op in &l.ops {
                walk_block(&op.body, 1, &mut st);
            }
        }
        for f in &self.functions {
            if f.attrs.inline {
                st.features.insert("inline".into());
            }
            if f.attrs.overflow_wrap {
                st.features.insert("overflow_wrap".into());
            }
            if !f.fails.is_empty() {
                st.features.insert("fails".into());
            }
            if !f.needs.is_empty() {
                st.features.insert("needs".into());
            }
            if f.requires.is_some() || f.ensures.is_some() {
                st.features.insert("contracts".into());
            }
            if let Some(ref r) = f.requires {
                walk_expr(r, 1, &mut st);
            }
            if let Some((_, ref e)) = f.ensures {
                walk_expr(e, 1, &mut st);
            }
            walk_block(&f.body, 1, &mut st);
        }
        st
    }
}

fn walk_block(blk: &Block, cfg_depth: usize, st: &mut AstStats) {
    if cfg_depth > st.max_cfg_depth {
        st.max_cfg_depth = cfg_depth;
    }
    for s in &blk.stmts {
        walk_stmt(s, cfg_depth, st);
    }
    if let Some(ref t) = blk.tail {
        walk_expr(t, 1, st);
    }
}

fn walk_stmt(s: &Stmt, cfg_depth: usize, st: &mut AstStats) {
    st.stmts += 1;
    match s {
        Stmt::Let { init, .. } | Stmt::LetTuple { init, .. } => walk_expr(init, 1, st),
        Stmt::Assign { value, .. } => walk_expr(value, 1, st),
        Stmt::Expr(e) | Stmt::Fail(e) | Stmt::Assert(e) => walk_expr(e, 1, st),
        Stmt::AssertEq { lhs, rhs } => {
            walk_expr(lhs, 1, st);
            walk_expr(rhs, 1, st);
        }
        Stmt::If {
            emi_id,
            cond,
            then_blk,
            else_blk,
        } => {
            if emi_id.is_some() {
                st.emi_branches += 1;
            }
            st.features.insert("if".into());
            walk_expr(cond, 1, st);
            walk_block(then_blk, cfg_depth + 1, st);
            if let Some(eb) = else_blk {
                walk_block(eb, cfg_depth + 1, st);
            }
        }
        Stmt::While { cond, body, .. } => {
            st.features.insert("while".into());
            walk_expr(cond, 1, st);
            walk_block(body, cfg_depth + 1, st);
        }
        Stmt::ForRange {
            start, end, body, ..
        } => {
            st.features.insert("for".into());
            walk_expr(start, 1, st);
            walk_expr(end, 1, st);
            walk_block(body, cfg_depth + 1, st);
        }
        Stmt::Loop { inits, body } => {
            st.features.insert("stateful_loop".into());
            for (_, _, e) in inits {
                walk_expr(e, 1, st);
            }
            walk_block(body, cfg_depth + 1, st);
        }
        Stmt::Match { scrutinee, arms } => {
            st.features.insert("match".into());
            walk_expr(scrutinee, 1, st);
            for a in arms {
                if let Some(ref g) = a.guard {
                    st.features.insert("match_guard".into());
                    walk_expr(g, 1, st);
                }
                walk_block(&a.body, cfg_depth + 1, st);
            }
        }
        Stmt::Defer { body } => {
            st.features.insert("defer".into());
            walk_block(body, cfg_depth + 1, st);
        }
        Stmt::ErrDefer { body } => {
            st.features.insert("errdefer".into());
            walk_block(body, cfg_depth + 1, st);
        }
        Stmt::Provide { layer, body } => {
            st.features.insert("provide".into());
            if layer.contains("Arena") {
                st.features.insert("arena".into());
            }
            if layer.contains("Tasks") || layer.contains("PoolTasks") {
                st.features.insert("concurrency".into());
            }
            walk_block(body, cfg_depth + 1, st);
        }
        Stmt::Scope { body, .. } => {
            st.features.insert("scope".into());
            st.features.insert("concurrency".into());
            walk_block(body, cfg_depth + 1, st);
        }
        Stmt::Return(opt) | Stmt::Break(opt) => {
            if let Some(e) = opt {
                walk_expr(e, 1, st);
            }
        }
        Stmt::Continue(args) => {
            for e in args {
                walk_expr(e, 1, st);
            }
        }
    }
}

fn walk_expr(e: &Expr, depth: usize, st: &mut AstStats) {
    st.exprs += 1;
    if depth > st.max_expr_depth {
        st.max_expr_depth = depth;
    }
    match e {
        Expr::Lit(_) | Expr::Place(_) | Expr::OptionNone(_) | Expr::ConstRef(_) => {}
        Expr::Unary(_, inner)
        | Expr::Cast { expr: inner, .. }
        | Expr::OptionSome(inner)
        | Expr::BlackBox(_, inner) => walk_expr(inner, depth + 1, st),
        Expr::Binary(op, l, r) => {
            if matches!(
                op,
                crate::ast::BinOp::Add
                    | crate::ast::BinOp::Sub
                    | crate::ast::BinOp::Mul
                    | crate::ast::BinOp::Div
                    | crate::ast::BinOp::Rem
                    | crate::ast::BinOp::Shl
                    | crate::ast::BinOp::Shr
            ) {
                st.raw_checked_ops += 1;
                st.features.insert("raw_checked_arith".into());
            }
            walk_expr(l, depth + 1, st);
            walk_expr(r, depth + 1, st);
        }
        Expr::Coalesce { lhs: l, rhs: r } | Expr::HashMix(l, r) => {
            walk_expr(l, depth + 1, st);
            walk_expr(r, depth + 1, st);
        }
        Expr::SafeMath(_, _, l, r) => {
            st.safe_math_ops += 1;
            walk_expr(l, depth + 1, st);
            walk_expr(r, depth + 1, st);
        }
        Expr::SafeFloat(_, _, l, r) => {
            st.safe_math_ops += 1;
            st.features.insert("floats".into());
            walk_expr(l, depth + 1, st);
            walk_expr(r, depth + 1, st);
        }
        Expr::SafeIdx { idx, .. } => walk_expr(idx, depth + 1, st),
        Expr::UserCall { args, .. } | Expr::GenericCall { args, .. } => {
            st.user_calls += 1;
            for a in args {
                walk_expr(&a.expr, depth + 1, st);
            }
        }
        Expr::AssocCall { args, .. } => {
            for a in args {
                walk_expr(&a.expr, depth + 1, st);
            }
        }
        Expr::BuiltinCall { args, .. } => {
            for a in args {
                walk_expr(&a.expr, depth + 1, st);
            }
        }
        Expr::MethodCall { receiver, args, .. } => {
            walk_expr(receiver, depth + 1, st);
            for a in args {
                walk_expr(&a.expr, depth + 1, st);
            }
        }
        Expr::StructLit { fields, rest, .. } => {
            if rest.is_some() {
                st.features.insert("struct_update".into());
            }
            for (_, v) in fields {
                walk_expr(v, depth + 1, st);
            }
            if let Some(r) = rest {
                walk_expr(r, depth + 1, st);
            }
        }
        Expr::GenericStructLit { fields, .. } | Expr::GenericEnumLit { fields, .. } => {
            st.features.insert("generics".into());
            for (_, v) in fields {
                walk_expr(v, depth + 1, st);
            }
        }
        Expr::EnumLit { fields, .. } => {
            for (_, v) in fields {
                walk_expr(v, depth + 1, st);
            }
        }
        Expr::TupleLit(xs) | Expr::ArrayLit(xs) | Expr::VecLit { elems: xs, .. } => {
            for x in xs {
                walk_expr(x, depth + 1, st);
            }
        }
        Expr::IfExpr {
            cond,
            then_expr,
            else_expr,
        } => {
            walk_expr(cond, depth + 1, st);
            walk_expr(then_expr, depth + 1, st);
            walk_expr(else_expr, depth + 1, st);
        }
        Expr::BlockExpr(blk) => walk_block(blk, 1, st),
        Expr::TryCatch {
            try_blk,
            catch_arms,
        } => {
            st.features.insert("try_catch".into());
            walk_block(try_blk, 1, st);
            for a in catch_arms {
                walk_block(&a.body, 1, st);
            }
        }
        Expr::StrSliceView { base, lo, hi } => {
            st.features.insert("str_view".into());
            walk_expr(base, depth + 1, st);
            walk_expr(lo, depth + 1, st);
            walk_expr(hi, depth + 1, st);
        }
        Expr::MovePlace(_) => {
            st.features.insert("move_place".into());
        }
        Expr::Fork(blk) => {
            st.features.insert("fork".into());
            st.features.insert("concurrency".into());
            walk_block(blk, 1, st);
        }
        Expr::All(xs) => {
            st.features.insert("all".into());
            st.features.insert("concurrency".into());
            for x in xs {
                walk_expr(x, depth + 1, st);
            }
        }
        Expr::ScopeExpr { body, .. } => {
            st.features.insert("scope".into());
            st.features.insert("concurrency".into());
            walk_block(body, 1, st);
        }
        Expr::ProvideExpr { layer, body } => {
            st.features.insert("provide".into());
            if layer.contains("Arena") {
                st.features.insert("arena".into());
            }
            walk_block(body, 1, st);
        }
        Expr::Closure { body, .. } => {
            st.features.insert("closure".into());
            walk_block(body, 1, st);
        }
    }
}
