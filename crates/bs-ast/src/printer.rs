//! Deterministic Blood AST Pretty-Printer supporting standalone files and slotted batches.

use crate::ast::{
    Block, CallArg, ConstDecl, Expr, FnDecl, Literal, MatchArm, ParamMode, Pattern, Place, Program,
    SafeOp, Stmt, UnOp,
};
use crate::safe_math::render_safe_math_prelude;
use crate::types::{
    EnumDef, ImplDef, LayerDef, PrimTy, RefinedDef, ServiceDef, StructDef, TraitDef, TypeTable,
};
use std::fmt::Write;

struct Printer<'a> {
    tt: &'a TypeTable,
    type_prefix: String,
    fn_prefix: String,
    const_prefix: String,
    out: String,
    indent: usize,
}

impl<'a> Printer<'a> {
    fn new(tt: &'a TypeTable, slot: Option<usize>) -> Self {
        let (type_prefix, fn_prefix, const_prefix) = match slot {
            Some(s) => (format!("C{s}_"), format!("c{s}_"), format!("K{s}_")),
            None => (String::new(), String::new(), String::new()),
        };
        Self {
            tt,
            type_prefix,
            fn_prefix,
            const_prefix,
            out: String::with_capacity(4096),
            indent: 0,
        }
    }

    fn pad(&mut self) {
        for _ in 0..self.indent {
            self.out.push_str("    ");
        }
    }

    fn line(&mut self, s: &str) {
        self.pad();
        self.out.push_str(s);
        self.out.push('\n');
    }

    fn fmt_trait_bound(&self, b: &str) -> String {
        if b.contains('.') || b.starts_with('?') {
            b.to_string()
        } else {
            format!("{}{b}", self.type_prefix)
        }
    }

    fn fmt_type_params_with_bounds(&self, tps: &[(String, Vec<String>)]) -> String {
        if tps.is_empty() {
            return String::new();
        }
        let parts: Vec<String> = tps
            .iter()
            .map(|(tp, bounds)| {
                if bounds.is_empty() {
                    tp.clone()
                } else {
                    let bs: Vec<String> = bounds.iter().map(|b| self.fmt_trait_bound(b)).collect();
                    format!("{tp}: {}", bs.join(" + "))
                }
            })
            .collect();
        format!("<{}>", parts.join(", "))
    }

    fn emit_refined(&mut self, r: &RefinedDef) {
        let vis = if r.is_pub { "pub " } else { "" };
        let pred_s = self.fmt_expr(&r.pred);
        self.line(&format!(
            "{vis}type {}{} = {} where {pred_s}",
            self.type_prefix,
            r.name,
            r.base_ty.name()
        ));
    }

    fn emit_trait(&mut self, tr: &TraitDef) {
        let vis = if tr.is_pub { "pub " } else { "" };
        let tps = if tr.type_params.is_empty() {
            String::new()
        } else {
            format!("<{}>", tr.type_params.join(", "))
        };
        self.line(&format!(
            "{vis}trait {}{}{tps} {{",
            self.type_prefix, tr.name
        ));
        self.indent += 1;
        for m in &tr.methods {
            let ps: Vec<String> = m
                .params
                .iter()
                .map(|p| {
                    let md = match p.mode {
                        ParamMode::Borrow => "",
                        ParamMode::Mut => "mut ",
                        ParamMode::Move => "move ",
                    };
                    format!(
                        "{md}{}: {}",
                        p.name,
                        p.ty.render(self.tt, &self.type_prefix)
                    )
                })
                .collect();
            let ret_s = if m.ret_ty.is_unit() {
                String::new()
            } else {
                format!(" -> {}", m.ret_ty.render(self.tt, &self.type_prefix))
            };
            if let Some(ref body) = m.default_body {
                self.line(&format!("fn {}({}){ret_s} {{", m.name, ps.join(", ")));
                self.indent += 1;
                self.emit_block_inner(body);
                self.indent -= 1;
                self.line("}");
            } else {
                self.line(&format!("fn {}({}){ret_s};", m.name, ps.join(", ")));
            }
        }
        self.indent -= 1;
        self.line("}");
    }

    fn emit_impl(&mut self, im: &ImplDef) {
        let tps = self.fmt_type_params_with_bounds(&im.type_params);
        let tr_name = self.fmt_trait_bound(&im.trait_name);
        let tgt = im.target_ty.render(self.tt, &self.type_prefix);
        self.line(&format!("impl{tps} {tr_name} for {tgt} {{"));
        self.indent += 1;
        for m in &im.methods {
            let ps: Vec<String> = m
                .params
                .iter()
                .map(|p| {
                    let md = match p.mode {
                        ParamMode::Borrow => "",
                        ParamMode::Mut => "mut ",
                        ParamMode::Move => "move ",
                    };
                    format!(
                        "{md}{}: {}",
                        p.name,
                        p.ty.render(self.tt, &self.type_prefix)
                    )
                })
                .collect();
            let ret_s = if m.ret_ty.is_unit() {
                String::new()
            } else {
                format!(" -> {}", m.ret_ty.render(self.tt, &self.type_prefix))
            };
            self.line(&format!("fn {}({}){ret_s} {{", m.name, ps.join(", ")));
            self.indent += 1;
            self.emit_block_inner(&m.body);
            self.indent -= 1;
            self.line("}");
        }
        self.indent -= 1;
        self.line("}");
    }

    fn emit_struct(&mut self, s: &StructDef) {
        let mut derives = Vec::new();
        if s.derive_copy {
            derives.push("Copy");
        }
        if s.derive_eq {
            derives.push("Eq");
        }
        if s.derive_show {
            derives.push("Show");
        }
        if !derives.is_empty() {
            self.line(&format!("@derive({})", derives.join(", ")));
        }
        if s.repr_c {
            self.line("@repr(C)");
        }
        if let Some(a) = s.align {
            self.line(&format!("@align({a})"));
        }
        let vis = if s.is_pub { "pub " } else { "" };
        let tps = if s.type_params.is_empty() {
            String::new()
        } else {
            format!("<{}>", s.type_params.join(", "))
        };
        self.line(&format!(
            "{vis}struct {}{}{tps} {{",
            self.type_prefix, s.name
        ));
        self.indent += 1;
        for f in &s.fields {
            let fvis = if f.is_pub { "pub " } else { "" };
            let ty_s = f.ty.render(self.tt, &self.type_prefix);
            if let Some(ref def) = f.default_expr {
                let d_s = self.fmt_expr(def);
                self.line(&format!("{fvis}{}: {ty_s} = {d_s},", f.name));
            } else {
                self.line(&format!("{fvis}{}: {ty_s},", f.name));
            }
        }
        self.indent -= 1;
        self.line("}");
    }

    fn emit_enum(&mut self, e: &EnumDef) {
        let mut derives = Vec::new();
        if e.derive_copy {
            derives.push("Copy");
        }
        if e.derive_eq {
            derives.push("Eq");
        }
        if e.derive_show {
            derives.push("Show");
        }
        if !derives.is_empty() {
            self.line(&format!("@derive({})", derives.join(", ")));
        }
        let vis = if e.is_pub { "pub " } else { "" };
        let tps = if e.type_params.is_empty() {
            String::new()
        } else {
            format!("<{}>", e.type_params.join(", "))
        };
        self.line(&format!("{vis}enum {}{}{tps} {{", self.type_prefix, e.name));
        self.indent += 1;
        for v in &e.variants {
            if v.fields.is_empty() {
                self.line(&format!("{},", v.name));
            } else {
                let fs: Vec<String> = v
                    .fields
                    .iter()
                    .map(|f| format!("{}: {}", f.name, f.ty.render(self.tt, &self.type_prefix)))
                    .collect();
                self.line(&format!("{} {{ {} }},", v.name, fs.join(", ")));
            }
        }
        self.indent -= 1;
        self.line("}");
    }

    fn emit_service(&mut self, svc: &ServiceDef) {
        let vis = if svc.is_pub { "pub " } else { "" };
        self.line(&format!(
            "{vis}service {}{} default {}{} {{",
            self.type_prefix, svc.name, self.type_prefix, svc.default_layer
        ));
        self.indent += 1;
        for op in &svc.ops {
            let ps: Vec<String> = op
                .params
                .iter()
                .map(|(n, t)| format!("{n}: {}", t.render(self.tt, &self.type_prefix)))
                .collect();
            self.line(&format!(
                "fn {}({}) -> {}",
                op.name,
                ps.join(", "),
                op.ret_ty.render(self.tt, &self.type_prefix)
            ));
        }
        self.indent -= 1;
        self.line("}");
    }

    fn emit_layer(&mut self, l: &LayerDef) {
        let vis = if l.is_pub { "pub " } else { "" };
        let needs_s = if l.needs.is_empty() {
            String::new()
        } else {
            let ns: Vec<String> = l
                .needs
                .iter()
                .map(|n| format!("{}{n}", self.type_prefix))
                .collect();
            format!(" needs {{ {} }}", ns.join(", "))
        };
        self.line(&format!(
            "{vis}layer {}{}: {}{}{needs_s} {{",
            self.type_prefix, l.name, self.type_prefix, l.service_name
        ));
        self.indent += 1;
        for op in &l.ops {
            let ps: Vec<String> = op
                .params
                .iter()
                .map(|(n, t)| format!("{n}: {}", t.render(self.tt, &self.type_prefix)))
                .collect();
            self.line(&format!(
                "fn {}({}) -> {} {{",
                op.name,
                ps.join(", "),
                op.ret_ty.render(self.tt, &self.type_prefix)
            ));
            self.indent += 1;
            self.emit_block_inner(&op.body);
            self.indent -= 1;
            self.line("}");
        }
        if l.delegate_rest {
            self.line("..");
        }
        self.indent -= 1;
        self.line("}");
    }

    fn emit_const(&mut self, c: &ConstDecl) {
        let vis = if c.is_pub { "pub " } else { "" };
        let ty_s = c.ty.render(self.tt, &self.type_prefix);
        let val_s = self.fmt_expr(&c.value);
        self.line(&format!(
            "{vis}const {}{}: {ty_s} = {val_s}",
            self.const_prefix, c.name
        ));
    }

    fn emit_fn(&mut self, f: &FnDecl, override_name: Option<&str>) {
        if f.attrs.inline {
            self.line("@inline");
        }
        if f.attrs.overflow_wrap {
            self.line("@overflow(wrap)");
        }
        let vis = if f.is_pub { "pub " } else { "" };
        let fname = match override_name {
            Some(n) => n.to_string(),
            None => format!("{}{}", self.fn_prefix, f.name),
        };
        let ps: Vec<String> = f
            .params
            .iter()
            .map(|p| {
                let m = match p.mode {
                    ParamMode::Borrow => "",
                    ParamMode::Mut => "mut ",
                    ParamMode::Move => "move ",
                };
                format!("{m}{}: {}", p.name, p.ty.render(self.tt, &self.type_prefix))
            })
            .collect();
        let ret_s = if f.ret_ty.is_unit() {
            String::new()
        } else {
            let orig_s = if f.return_origins.is_empty() {
                String::new()
            } else {
                format!(" from {{ {} }}", f.return_origins.join(", "))
            };
            format!(
                " -> {}{orig_s}",
                f.ret_ty.render(self.tt, &self.type_prefix)
            )
        };
        let req_s = match &f.requires {
            Some(e) => format!(" requires {}", self.fmt_expr(e)),
            None => String::new(),
        };
        let ens_s = match &f.ensures {
            Some((r, e)) => format!(" ensures {{ {r} => {} }}", self.fmt_expr(e)),
            None => String::new(),
        };
        let needs_s = if f.needs.is_empty() {
            String::new()
        } else {
            let ns: Vec<String> = f
                .needs
                .iter()
                .map(|n| {
                    if n.contains('.') {
                        n.clone()
                    } else {
                        format!("{}{n}", self.type_prefix)
                    }
                })
                .collect();
            format!(" needs {{ {} }}", ns.join(", "))
        };
        let fails_s = if f.fails.is_empty() {
            String::new()
        } else {
            let fs: Vec<String> = f
                .fails
                .iter()
                .map(|id| format!("{}{}", self.type_prefix, self.tt.enums[*id].name))
                .collect();
            format!(" fails {{ {} }}", fs.join(", "))
        };
        let tps = self.fmt_type_params_with_bounds(&f.type_params);
        self.line(&format!(
            "{vis}fn {fname}{tps}({}){ret_s}{needs_s}{fails_s}{req_s}{ens_s} {{",
            ps.join(", ")
        ));
        self.indent += 1;
        self.emit_block_inner(&f.body);
        self.indent -= 1;
        self.line("}");
    }

    fn emit_block_inner(&mut self, blk: &Block) {
        for st in &blk.stmts {
            self.emit_stmt(st);
        }
        if let Some(ref tail) = blk.tail {
            let s = self.fmt_expr(tail);
            self.line(&s);
        }
    }

    fn emit_stmt(&mut self, st: &Stmt) {
        match st {
            Stmt::Let { name, ty, init } => {
                let init_s = self.fmt_expr(init);
                if matches!(ty, crate::types::Ty::Inferred) {
                    self.line(&format!("let {name} = {init_s}"));
                } else {
                    let ty_s = ty.render(self.tt, &self.type_prefix);
                    self.line(&format!("let {name}: {ty_s} = {init_s}"));
                }
            }
            Stmt::LetTuple { names, init } => {
                let init_s = self.fmt_expr(init);
                self.line(&format!("let ({}) = {init_s}", names.join(", ")));
            }
            Stmt::Assign { place, op, value } => {
                let p = self.fmt_place(place);
                let v = self.fmt_expr(value);
                self.line(&format!("{p} {} {v}", op.sym()));
            }
            Stmt::Expr(e) => {
                let s = self.fmt_expr(e);
                self.line(&s);
            }
            Stmt::If {
                emi_id: _,
                cond,
                then_blk,
                else_blk,
            } => {
                let c = self.fmt_expr(cond);
                self.line(&format!("if {c} {{"));
                self.indent += 1;
                self.emit_block_inner(then_blk);
                self.indent -= 1;
                if let Some(eb) = else_blk {
                    self.line("} else {");
                    self.indent += 1;
                    self.emit_block_inner(eb);
                    self.indent -= 1;
                    self.line("}");
                } else {
                    self.line("}");
                }
            }
            Stmt::While {
                fuel_var,
                max_iters,
                cond,
                body,
            } => {
                self.line(&format!("let {fuel_var}: u64 = 0u64"));
                let c = self.fmt_expr(cond);
                self.line(&format!("while {fuel_var} < {max_iters}u64 && ({c}) {{"));
                self.indent += 1;
                self.line(&format!("{fuel_var} += 1u64"));
                self.emit_block_inner(body);
                self.indent -= 1;
                self.line("}");
            }
            Stmt::ForRange {
                var,
                start,
                end,
                inclusive,
                body,
            } => {
                let s = self.fmt_expr(start);
                let e = self.fmt_expr(end);
                let dots = if *inclusive { "..=" } else { ".." };
                self.line(&format!("for {var} in {s}{dots}{e} {{"));
                self.indent += 1;
                self.emit_block_inner(body);
                self.indent -= 1;
                self.line("}");
            }
            Stmt::Loop { inits, body } => {
                let hdr: Vec<String> = inits
                    .iter()
                    .map(|(n, ty, e)| {
                        format!(
                            "{n}: {} = {}",
                            ty.render(self.tt, &self.type_prefix),
                            self.fmt_expr(e)
                        )
                    })
                    .collect();
                self.line(&format!("loop ({}) {{", hdr.join(", ")));
                self.indent += 1;
                self.emit_block_inner(body);
                self.indent -= 1;
                self.line("}");
            }
            Stmt::Match { scrutinee, arms } => {
                let sc = self.fmt_expr(scrutinee);
                self.line(&format!("match {sc} {{"));
                self.indent += 1;
                for arm in arms {
                    self.emit_match_arm(arm);
                }
                self.indent -= 1;
                self.line("}");
            }
            Stmt::Defer { body } => {
                self.line("defer {");
                self.indent += 1;
                self.emit_block_inner(body);
                self.indent -= 1;
                self.line("}");
            }
            Stmt::ErrDefer { body } => {
                self.line("errdefer {");
                self.indent += 1;
                self.emit_block_inner(body);
                self.indent -= 1;
                self.line("}");
            }
            Stmt::Provide { layer, body } => {
                let prov_s = self.fmt_layer_name(layer);
                self.line(&format!("provide {{ {prov_s} }} {{"));
                self.indent += 1;
                self.emit_block_inner(body);
                self.indent -= 1;
                self.line("}");
            }
            Stmt::Scope {
                max_concurrency,
                body,
            } => {
                if let Some(mc) = max_concurrency {
                    self.line(&format!("scope(max_concurrency = {mc}) {{"));
                } else {
                    self.line("scope {");
                }
                self.indent += 1;
                self.emit_block_inner(body);
                self.indent -= 1;
                self.line("}");
            }
            Stmt::Return(opt) => match opt {
                Some(e) => {
                    let s = self.fmt_expr(e);
                    self.line(&format!("return {s}"));
                }
                None => self.line("return"),
            },
            Stmt::Fail(e) => {
                let s = self.fmt_expr(e);
                self.line(&format!("fail {s}"));
            }
            Stmt::Break(opt) => match opt {
                Some(e) => {
                    let s = self.fmt_expr(e);
                    self.line(&format!("break {s}"));
                }
                None => self.line("break"),
            },
            Stmt::Continue(args) => {
                if args.is_empty() {
                    self.line("continue");
                } else {
                    let xs: Vec<String> = args.iter().map(|e| self.fmt_expr(e)).collect();
                    self.line(&format!("continue({})", xs.join(", ")));
                }
            }
            Stmt::Assert(e) => {
                let s = self.fmt_expr(e);
                self.line(&format!("assert {s}"));
            }
            Stmt::AssertEq { lhs, rhs } => {
                let l = self.fmt_expr(lhs);
                let r = self.fmt_expr(rhs);
                self.line(&format!("assert {l} == {r}"));
            }
        }
    }

    fn emit_match_arm(&mut self, arm: &MatchArm) {
        let p = self.fmt_pattern(&arm.pat);
        let g = match &arm.guard {
            Some(e) => format!(" if {}", self.fmt_expr(e)),
            None => String::new(),
        };
        if arm.body.stmts.is_empty() {
            if let Some(ref tail) = arm.body.tail {
                let t = self.fmt_expr(tail);
                self.line(&format!("{p}{g} => {t}"));
                return;
            }
        }
        self.line(&format!("{p}{g} => {{"));
        self.indent += 1;
        self.emit_block_inner(&arm.body);
        self.indent -= 1;
        self.line("}");
    }

    fn fmt_pattern(&self, pat: &Pattern) -> String {
        match pat {
            Pattern::Wild => "_".to_string(),
            Pattern::Ident(s) => s.clone(),
            Pattern::IntLit(v, p) => {
                if *v < 0 {
                    format!("({v}{})", p.name())
                } else {
                    format!("{v}{}", p.name())
                }
            }
            Pattern::BoolLit(b) => b.to_string(),
            Pattern::Or(ps) => ps
                .iter()
                .map(|p| self.fmt_pattern(p))
                .collect::<Vec<_>>()
                .join(" | "),
            Pattern::EnumVariant {
                enum_id,
                variant,
                bindings,
            } => {
                let ename = format!("{}{}", self.type_prefix, self.tt.enums[*enum_id].name);
                if bindings.is_empty() {
                    format!("{ename}.{variant}")
                } else {
                    let bs: Vec<String> = bindings
                        .iter()
                        .map(|(f, b)| {
                            if f == b {
                                f.clone()
                            } else {
                                format!("{f}: {b}")
                            }
                        })
                        .collect();
                    format!("{ename}.{variant} {{ {} }}", bs.join(", "))
                }
            }
            Pattern::LeadingDotVariant { variant, bindings } => {
                if bindings.is_empty() {
                    format!(".{variant}")
                } else {
                    let bs: Vec<String> = bindings
                        .iter()
                        .map(|(f, b)| {
                            if f == b {
                                f.clone()
                            } else {
                                format!("{f}: {b}")
                            }
                        })
                        .collect();
                    format!(".{variant} {{ {} }}", bs.join(", "))
                }
            }
            Pattern::OptionSome(b) => format!("Option.Some({b})"),
            Pattern::OptionNone => "Option.None".to_string(),
        }
    }

    fn fmt_place(&self, p: &Place) -> String {
        match p {
            Place::Var(v) => v.clone(),
            Place::Field(base, f) => format!("{}.{f}", self.fmt_place(base)),
            Place::TupleIdx(base, i) => format!("{}.{i}", self.fmt_place(base)),
            Place::Index(base, idx) => {
                format!("{}[{}]", self.fmt_place(base), self.fmt_expr(idx))
            }
        }
    }

    fn fmt_call_arg(&self, a: &CallArg) -> String {
        let e = self.fmt_expr(&a.expr);
        match a.mode {
            ParamMode::Borrow => e,
            ParamMode::Mut => format!("mut {e}"),
            ParamMode::Move => format!("move {e}"),
        }
    }

    fn fmt_lit(&self, lit: &Literal) -> String {
        match lit {
            Literal::I8(v) => {
                if *v == i8::MIN {
                    "std.i8.MIN".to_string()
                } else if *v < 0 {
                    format!("({v}i8)")
                } else {
                    format!("{v}i8")
                }
            }
            Literal::I16(v) => {
                if *v == i16::MIN {
                    "std.i16.MIN".to_string()
                } else if *v < 0 {
                    format!("({v}i16)")
                } else {
                    format!("{v}i16")
                }
            }
            Literal::I32(v) => {
                if *v == i32::MIN {
                    "std.i32.MIN".to_string()
                } else if *v < 0 {
                    format!("({v}i32)")
                } else {
                    format!("{v}i32")
                }
            }
            Literal::I64(v) => {
                if *v == i64::MIN {
                    "std.i64.MIN".to_string()
                } else if *v < 0 {
                    format!("({v}i64)")
                } else {
                    format!("{v}i64")
                }
            }
            Literal::U8(v) => format!("{v}u8"),
            Literal::U16(v) => format!("{v}u16"),
            Literal::U32(v) => format!("{v}u32"),
            Literal::U64(v) => format!("{v}u64"),
            Literal::F32(s) => {
                if s.starts_with('-') {
                    format!("({s}f32)")
                } else {
                    format!("{s}f32")
                }
            }
            Literal::F64(s) => {
                if s.starts_with('-') {
                    format!("({s}f64)")
                } else {
                    format!("{s}f64")
                }
            }
            Literal::Bool(b) => b.to_string(),
            Literal::Str(s) => {
                let mut esc = String::with_capacity(s.len() + 2);
                esc.push('"');
                for ch in s.chars() {
                    match ch {
                        '\\' => esc.push_str("\\\\"),
                        '"' => esc.push_str("\\\""),
                        '$' => esc.push_str("\\$"),
                        '\n' => esc.push_str("\\n"),
                        '\t' => esc.push_str("\\t"),
                        c => esc.push(c),
                    }
                }
                esc.push('"');
                esc
            }
            Literal::Unit => "()".to_string(),
        }
    }

    fn fmt_expr(&self, e: &Expr) -> String {
        match e {
            Expr::Lit(l) => self.fmt_lit(l),
            Expr::Place(p) => self.fmt_place(p),
            Expr::Unary(op, inner) => {
                let s = self.fmt_expr(inner);
                match op {
                    UnOp::Not => format!("(!({s}))"),
                    UnOp::BitNot => format!("(~({s}))"),
                    UnOp::SafeNeg(p) => format!("bs_safe_neg_{}({s})", p.name()),
                    UnOp::FloatNeg => format!("(-({s}))"),
                }
            }
            Expr::Binary(op, l, r) => {
                format!("({} {} {})", self.fmt_expr(l), op.sym(), self.fmt_expr(r))
            }
            Expr::SafeMath(op, ty, l, r) => {
                format!(
                    "{}({}, {})",
                    op.fn_name(*ty),
                    self.fmt_expr(l),
                    self.fmt_expr(r)
                )
            }
            Expr::SafeFloat(op, ty, l, r) => {
                let tag = match op {
                    SafeOp::Add => "fadd",
                    SafeOp::Sub => "fsub",
                    SafeOp::Mul => "fmul",
                    SafeOp::Div => "fdiv",
                    _ => "fadd",
                };
                format!(
                    "bs_safe_{tag}_{}({}, {})",
                    ty.name(),
                    self.fmt_expr(l),
                    self.fmt_expr(r)
                )
            }
            Expr::SafeIdx { idx, len } => {
                format!("bs_safe_idx({}, {}u64)", self.fmt_expr(idx), len)
            }
            Expr::Cast { expr, target } => {
                format!("({}).{}()", self.fmt_expr(expr), target.cast_method())
            }
            Expr::UserCall {
                callee,
                args,
                try_q,
            } => {
                let xs: Vec<String> = args.iter().map(|a| self.fmt_call_arg(a)).collect();
                let q = if *try_q { "?" } else { "" };
                format!("{}{}({}){q}", self.fn_prefix, callee, xs.join(", "))
            }
            Expr::GenericCall {
                callee,
                type_args,
                args,
                try_q,
            } => {
                let ts: Vec<String> = type_args
                    .iter()
                    .map(|t| t.render(self.tt, &self.type_prefix))
                    .collect();
                let xs: Vec<String> = args.iter().map(|a| self.fmt_call_arg(a)).collect();
                let q = if *try_q { "?" } else { "" };
                format!(
                    "{}{}<{}>({}){q}",
                    self.fn_prefix,
                    callee,
                    ts.join(", "),
                    xs.join(", ")
                )
            }
            Expr::AssocCall {
                ty,
                method,
                type_args,
                args,
                try_q,
            } => {
                let ty_s = ty.render(self.tt, &self.type_prefix);
                let ts = if type_args.is_empty() {
                    String::new()
                } else {
                    let inner: Vec<String> = type_args
                        .iter()
                        .map(|t| t.render(self.tt, &self.type_prefix))
                        .collect();
                    format!("<{}>", inner.join(", "))
                };
                let xs: Vec<String> = args.iter().map(|a| self.fmt_call_arg(a)).collect();
                let q = if *try_q { "?" } else { "" };
                format!("{ty_s}.{method}{ts}({}){q}", xs.join(", "))
            }
            Expr::BuiltinCall {
                path,
                is_service,
                args,
                try_q,
            } => {
                let xs: Vec<String> = args.iter().map(|a| self.fmt_call_arg(a)).collect();
                let q = if *try_q { "?" } else { "" };
                let p = if *is_service {
                    format!("{}{path}", self.type_prefix)
                } else {
                    path.clone()
                };
                format!("{p}({}){q}", xs.join(", "))
            }
            Expr::MethodCall {
                receiver,
                method,
                args,
                try_q,
            } => {
                let xs: Vec<String> = args.iter().map(|a| self.fmt_call_arg(a)).collect();
                let q = if *try_q { "?" } else { "" };
                format!(
                    "({}).{method}({}){q}",
                    self.fmt_expr(receiver),
                    xs.join(", ")
                )
            }
            Expr::StructLit {
                struct_id,
                fields,
                rest,
            } => {
                let sname = format!("{}{}", self.type_prefix, self.tt.structs[*struct_id].name);
                let mut parts: Vec<String> = fields
                    .iter()
                    .map(|(f, v)| format!("{f}: {}", self.fmt_expr(v)))
                    .collect();
                if let Some(r) = rest {
                    parts.push(format!("..{}", self.fmt_expr(r)));
                }
                format!("{sname} {{ {} }}", parts.join(", "))
            }
            Expr::GenericStructLit {
                struct_id,
                type_args,
                fields,
            } => {
                let sname = format!("{}{}", self.type_prefix, self.tt.structs[*struct_id].name);
                let ts: Vec<String> = type_args
                    .iter()
                    .map(|t| t.render(self.tt, &self.type_prefix))
                    .collect();
                let parts: Vec<String> = fields
                    .iter()
                    .map(|(f, v)| format!("{f}: {}", self.fmt_expr(v)))
                    .collect();
                format!("{sname}<{}> {{ {} }}", ts.join(", "), parts.join(", "))
            }
            Expr::EnumLit {
                enum_id,
                variant,
                fields,
            } => {
                let ename = format!("{}{}", self.type_prefix, self.tt.enums[*enum_id].name);
                if fields.is_empty() {
                    format!("{ename}.{variant}")
                } else {
                    let fs: Vec<String> = fields
                        .iter()
                        .map(|(f, v)| format!("{f}: {}", self.fmt_expr(v)))
                        .collect();
                    format!("{ename}.{variant} {{ {} }}", fs.join(", "))
                }
            }
            Expr::GenericEnumLit {
                enum_id,
                type_args,
                variant,
                fields,
            } => {
                let ename = format!("{}{}", self.type_prefix, self.tt.enums[*enum_id].name);
                let ts: Vec<String> = type_args
                    .iter()
                    .map(|t| t.render(self.tt, &self.type_prefix))
                    .collect();
                if fields.is_empty() {
                    format!("{ename}<{}>.{variant}", ts.join(", "))
                } else {
                    let fs: Vec<String> = fields
                        .iter()
                        .map(|(f, v)| format!("{f}: {}", self.fmt_expr(v)))
                        .collect();
                    format!(
                        "{ename}<{}>.{variant} {{ {} }}",
                        ts.join(", "),
                        fs.join(", ")
                    )
                }
            }
            Expr::TupleLit(elems) => {
                if elems.is_empty() {
                    "()".to_string()
                } else {
                    let xs: Vec<String> = elems.iter().map(|e| self.fmt_expr(e)).collect();
                    format!("({})", xs.join(", "))
                }
            }
            Expr::ArrayLit(elems) => {
                let xs: Vec<String> = elems.iter().map(|e| self.fmt_expr(e)).collect();
                format!("[{}]", xs.join(", "))
            }
            Expr::VecLit { elem_ty, elems } => {
                if elems.is_empty() {
                    format!("Vec.new<{}>()", elem_ty.render(self.tt, &self.type_prefix))
                } else {
                    let xs: Vec<String> = elems.iter().map(|e| self.fmt_expr(e)).collect();
                    format!("[{}]", xs.join(", "))
                }
            }
            Expr::OptionSome(inner) => format!("Option.Some({})", self.fmt_expr(inner)),
            Expr::OptionNone(ty) => {
                let _ = ty;
                "Option.None".to_string()
            }
            Expr::IfExpr {
                cond,
                then_expr,
                else_expr,
            } => {
                format!(
                    "(if {} {{ {} }} else {{ {} }})",
                    self.fmt_expr(cond),
                    self.fmt_expr(then_expr),
                    self.fmt_expr(else_expr)
                )
            }
            Expr::BlockExpr(blk) => {
                let mut sub = Printer {
                    tt: self.tt,
                    type_prefix: self.type_prefix.clone(),
                    fn_prefix: self.fn_prefix.clone(),
                    const_prefix: self.const_prefix.clone(),
                    out: String::new(),
                    indent: self.indent + 1,
                };
                sub.out.push_str("{\n");
                sub.emit_block_inner(blk);
                for _ in 0..self.indent {
                    sub.out.push_str("    ");
                }
                sub.out.push('}');
                sub.out
            }
            Expr::TryCatch {
                try_blk,
                catch_arms,
            } => {
                let mut sub = Printer {
                    tt: self.tt,
                    type_prefix: self.type_prefix.clone(),
                    fn_prefix: self.fn_prefix.clone(),
                    const_prefix: self.const_prefix.clone(),
                    out: String::new(),
                    indent: self.indent + 1,
                };
                sub.out.push_str("try {\n");
                sub.emit_block_inner(try_blk);
                for _ in 0..self.indent {
                    sub.out.push_str("    ");
                }
                sub.out.push_str("} catch {\n");
                for arm in catch_arms {
                    sub.emit_match_arm(arm);
                }
                for _ in 0..self.indent {
                    sub.out.push_str("    ");
                }
                sub.out.push('}');
                sub.out
            }
            Expr::Coalesce { lhs, rhs } => {
                format!("({} ?? {})", self.fmt_expr(lhs), self.fmt_expr(rhs))
            }
            Expr::HashMix(h, v) => {
                format!("bs_mix({}, {})", self.fmt_expr(h), self.fmt_expr(v))
            }
            Expr::ConstRef(name) => format!("{}{name}", self.const_prefix),
            Expr::BlackBox(p, inner) => {
                let m = match p {
                    PrimTy::I8
                    | PrimTy::I16
                    | PrimTy::I32
                    | PrimTy::I64
                    | PrimTy::U8
                    | PrimTy::U16
                    | PrimTy::U32
                    | PrimTy::U64 => {
                        format!("std.{}.black_box({})", p.name(), self.fmt_expr(inner))
                    }
                    _ => self.fmt_expr(inner),
                };
                m
            }
            Expr::StrSliceView { base, lo, hi } => {
                format!(
                    "({})[{}..{}]",
                    self.fmt_expr(base),
                    self.fmt_expr(lo),
                    self.fmt_expr(hi)
                )
            }
            Expr::MovePlace(p) => format!("move {}", self.fmt_place(p)),
            Expr::Fork(blk) => self.fmt_block_with_header("fork", blk),
            Expr::All(exprs) => {
                let xs: Vec<String> = exprs.iter().map(|e| self.fmt_expr(e)).collect();
                format!("all {{ {} }}", xs.join(", "))
            }
            Expr::ScopeExpr {
                max_concurrency,
                body,
            } => {
                let hdr = match max_concurrency {
                    Some(mc) => format!("scope(max_concurrency = {mc})"),
                    None => "scope".to_string(),
                };
                self.fmt_block_with_header(&hdr, body)
            }
            Expr::ProvideExpr { layer, body } => {
                let hdr = format!("provide {{ {} }}", self.fmt_layer_name(layer));
                self.fmt_block_with_header(&hdr, body)
            }
            Expr::Closure { params, body } => {
                let ps: Vec<String> = params
                    .iter()
                    .map(|(m, n)| match m {
                        ParamMode::Borrow => n.clone(),
                        ParamMode::Mut => format!("mut {n}"),
                        ParamMode::Move => format!("move {n}"),
                    })
                    .collect();
                let mut sub = Printer {
                    tt: self.tt,
                    type_prefix: self.type_prefix.clone(),
                    fn_prefix: self.fn_prefix.clone(),
                    const_prefix: self.const_prefix.clone(),
                    out: String::new(),
                    indent: self.indent + 1,
                };
                if ps.is_empty() {
                    sub.out.push_str("{ =>\n");
                } else {
                    sub.out.push_str(&format!("{{ {} =>\n", ps.join(", ")));
                }
                sub.emit_block_inner(body);
                for _ in 0..self.indent {
                    sub.out.push_str("    ");
                }
                sub.out.push('}');
                sub.out
            }
        }
    }

    fn fmt_layer_name(&self, layer: &str) -> String {
        if layer.starts_with("std.") || layer.contains(',') || layer.contains('=') {
            layer.to_string()
        } else {
            format!("{}{layer}", self.type_prefix)
        }
    }

    fn fmt_block_with_header(&self, header: &str, blk: &Block) -> String {
        let mut sub = Printer {
            tt: self.tt,
            type_prefix: self.type_prefix.clone(),
            fn_prefix: self.fn_prefix.clone(),
            const_prefix: self.const_prefix.clone(),
            out: String::new(),
            indent: self.indent + 1,
        };
        sub.out.push_str(header);
        sub.out.push_str(" {\n");
        sub.emit_block_inner(blk);
        for _ in 0..self.indent {
            sub.out.push_str("    ");
        }
        sub.out.push('}');
        sub.out
    }
}

impl Program {
    /// Render this `Program` as a single self-contained Blood file with SafeMath prelude and `test "t_0"`.
    pub fn render_standalone(&self) -> String {
        let mut out = String::with_capacity(12288);
        let _ = writeln!(out, "namespace {}\n", self.namespace);
        out.push_str(&render_safe_math_prelude());
        out.push('\n');
        out.push_str(&self.render_body_only(None));
        out
    }

    /// Render this `Program` for slot `slot` inside a multi-slot batch file (no namespace/prelude header).
    pub fn render_for_slot(&self, slot: usize) -> String {
        self.render_body_only(Some(slot))
    }

    fn render_body_only(&self, slot: Option<usize>) -> String {
        let mut p = Printer::new(&self.types, slot);
        let _ = writeln!(
            p.out,
            "// seed: {} campaign: {} tags: [{}]",
            self.seed,
            self.campaign,
            self.tags.join(", ")
        );
        for r in &self.types.refined {
            p.emit_refined(r);
        }
        if !self.types.refined.is_empty() {
            p.out.push('\n');
        }
        for s in &self.types.structs {
            p.emit_struct(s);
            p.out.push('\n');
        }
        for e in &self.types.enums {
            p.emit_enum(e);
            p.out.push('\n');
        }
        for tr in &self.types.traits {
            p.emit_trait(tr);
            p.out.push('\n');
        }
        for im in &self.types.impls {
            p.emit_impl(im);
            p.out.push('\n');
        }
        for svc in &self.types.services {
            p.emit_service(svc);
            p.out.push('\n');
        }
        for l in &self.types.layers {
            p.emit_layer(l);
            p.out.push('\n');
        }
        for extra in &self.extra_decls {
            p.out.push_str(extra);
            if !extra.ends_with('\n') {
                p.out.push('\n');
            }
        }
        for f in &self.functions {
            if f.name == self.entry_fn {
                continue;
            }
            p.emit_fn(f, None);
            p.out.push('\n');
        }
        // Consts may reference helper pure functions, so emit consts after helpers.
        for c in &self.consts {
            p.emit_const(c);
        }
        if !self.consts.is_empty() {
            p.out.push('\n');
        }
        let slot_idx = slot.unwrap_or(0);
        let entry_name = format!("case_{slot_idx}");
        if let Some(entry) = self.functions.iter().find(|f| f.name == self.entry_fn) {
            p.emit_fn(entry, Some(&entry_name));
            p.out.push('\n');
        }
        // Emit test wrapper: run const parity checks first, then assert checksum == 0u64 so
        // Blood's assertion_failed diagnostic prints the exact 64-bit checksum!
        p.line(&format!("test \"t_{slot_idx}\" {{"));
        p.indent += 1;
        for (cname, rt_expr) in &self.const_checks {
            let lhs = format!("{}{cname}", p.const_prefix);
            let rhs = p.fmt_expr(rt_expr);
            p.line(&format!("assert {lhs} == {rhs}"));
        }
        if self.compare_pool_in_test {
            p.line(&format!(
                "let det_h: u64 = provide {{ std.tasks.Tasks.Deterministic }} {{ {entry_name}() }}"
            ));
            p.line(&format!(
                "let pool_h: u64 = provide {{ std.tasks.PoolTasks }} {{ {entry_name}() }}"
            ));
            p.line("assert det_h == pool_h");
            p.line("assert pool_h == 0u64");
        } else {
            p.line(&format!("assert {entry_name}() == 0u64"));
        }
        p.indent -= 1;
        p.line("}");
        if slot.is_none() && self.emit_main {
            p.out.push('\n');
            p.line("pub fn main() -> u8 {");
            p.indent += 1;
            if self.compare_pool_in_test {
                p.line(&format!(
                    "let h: u64 = provide {{ std.tasks.PoolTasks }} {{ {entry_name}() }}"
                ));
                p.line("if h == 0u64 { 0u8 } else { 1u8 }");
            } else {
                p.line(&format!(
                    "if {entry_name}() == 0u64 {{ 0u8 }} else {{ 1u8 }}"
                ));
            }
            p.indent -= 1;
            p.line("}");
        }
        p.out
    }
}
