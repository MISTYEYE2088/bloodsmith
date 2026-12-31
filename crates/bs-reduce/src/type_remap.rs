//! Complete AST type-ID collector and dense remapper for dead user-type elimination.
//!
//! When dead `StructDef`, `EnumDef`, or `RefinedDef` entries are pruned from `Program.types`,
//! every `StructId`, `EnumId`, and `RefinedId` across the entire AST must be densely re-indexed
//! so rendered Blood code and internal type-table lookups remain 100% consistent.

use bs_ast::{
    Block, CallArg, ConstDecl, EnumDef, EnumId, Expr, FieldDef, FnDecl, ImplDef, ImplMethodDef,
    LayerDef, LayerOp, MatchArm, Param, Pattern, Place, Program, RefinedDef, RefinedId, ServiceDef,
    ServiceOp, Stmt, StructDef, StructId, TraitDef, TraitMethodDef, Ty, VariantDef,
};
use std::collections::{BTreeSet, HashMap, VecDeque};

/// Reachable user-defined type IDs in a [`Program`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UsedTypeIds {
    pub structs: BTreeSet<StructId>,
    pub enums: BTreeSet<EnumId>,
    pub refined: BTreeSet<RefinedId>,
}

/// Old-to-new dense index mapping for surviving user-defined types.
#[derive(Debug, Clone, Default)]
pub struct TypeRemap {
    pub structs: HashMap<StructId, StructId>,
    pub enums: HashMap<EnumId, EnumId>,
    pub refined: HashMap<RefinedId, RefinedId>,
}

impl TypeRemap {
    fn map_struct(&self, id: StructId) -> Option<StructId> {
        self.structs.get(&id).copied()
    }

    fn map_enum(&self, id: EnumId) -> Option<EnumId> {
        self.enums.get(&id).copied()
    }

    fn map_refined(&self, id: RefinedId) -> Option<RefinedId> {
        self.refined.get(&id).copied()
    }
}

struct Collector {
    used: UsedTypeIds,
    struct_q: VecDeque<StructId>,
    enum_q: VecDeque<EnumId>,
    refined_q: VecDeque<RefinedId>,
}

impl Collector {
    fn new() -> Self {
        Self {
            used: UsedTypeIds::default(),
            struct_q: VecDeque::new(),
            enum_q: VecDeque::new(),
            refined_q: VecDeque::new(),
        }
    }

    fn mark_struct(&mut self, id: StructId) {
        if self.used.structs.insert(id) {
            self.struct_q.push_back(id);
        }
    }

    fn mark_enum(&mut self, id: EnumId) {
        if self.used.enums.insert(id) {
            self.enum_q.push_back(id);
        }
    }

    fn mark_refined(&mut self, id: RefinedId) {
        if self.used.refined.insert(id) {
            self.refined_q.push_back(id);
        }
    }

    fn visit_ty(&mut self, ty: &Ty) {
        match ty {
            Ty::Prim(_) | Ty::TypeParam(_) | Ty::Simd(_, _) | Ty::Inferred => {}
            Ty::Struct(id) => self.mark_struct(*id),
            Ty::Enum(id) => self.mark_enum(*id),
            Ty::GenericStruct(id, args) => {
                self.mark_struct(*id);
                for a in args {
                    self.visit_ty(a);
                }
            }
            Ty::GenericEnum(id, args) => {
                self.mark_enum(*id);
                for a in args {
                    self.visit_ty(a);
                }
            }
            Ty::Refined(id) => self.mark_refined(*id),
            Ty::Tuple(elems) => {
                for t in elems {
                    self.visit_ty(t);
                }
            }
            Ty::Array(inner, _)
            | Ty::Option(inner)
            | Ty::Vec(inner)
            | Ty::View(inner)
            | Ty::Slice(inner)
            | Ty::Box(inner) => self.visit_ty(inner),
            Ty::FnPtr(params, ret) => {
                for t in params {
                    self.visit_ty(t);
                }
                self.visit_ty(ret);
            }
            Ty::ClosureTy(params, ret) => {
                for (_, t) in params {
                    self.visit_ty(t);
                }
                self.visit_ty(ret);
            }
        }
    }

    fn visit_field(&mut self, f: &FieldDef) {
        self.visit_ty(&f.ty);
        if let Some(ref e) = f.default_expr {
            self.visit_expr(e);
        }
    }

    fn visit_param(&mut self, p: &Param) {
        self.visit_ty(&p.ty);
    }

    fn visit_trait(&mut self, tr: &TraitDef) {
        for m in &tr.methods {
            for p in &m.params {
                self.visit_param(p);
            }
            self.visit_ty(&m.ret_ty);
            if let Some(ref blk) = m.default_body {
                self.visit_block(blk);
            }
        }
    }

    fn visit_impl(&mut self, im: &ImplDef) {
        self.visit_ty(&im.target_ty);
        for m in &im.methods {
            for p in &m.params {
                self.visit_param(p);
            }
            self.visit_ty(&m.ret_ty);
            self.visit_block(&m.body);
        }
    }

    fn visit_service(&mut self, svc: &ServiceDef) {
        for op in &svc.ops {
            for (_, t) in &op.params {
                self.visit_ty(t);
            }
            self.visit_ty(&op.ret_ty);
        }
    }

    fn visit_layer(&mut self, layer: &LayerDef) {
        for op in &layer.ops {
            for (_, t) in &op.params {
                self.visit_ty(t);
            }
            self.visit_ty(&op.ret_ty);
            self.visit_block(&op.body);
        }
    }

    fn visit_const(&mut self, c: &ConstDecl) {
        self.visit_ty(&c.ty);
        self.visit_expr(&c.value);
    }

    fn visit_fn(&mut self, f: &FnDecl) {
        for p in &f.params {
            self.visit_param(p);
        }
        self.visit_ty(&f.ret_ty);
        for &eid in &f.fails {
            self.mark_enum(eid);
        }
        if let Some(ref r) = f.requires {
            self.visit_expr(r);
        }
        if let Some((_, ref e)) = f.ensures {
            self.visit_expr(e);
        }
        self.visit_block(&f.body);
    }

    fn visit_block(&mut self, blk: &Block) {
        for st in &blk.stmts {
            self.visit_stmt(st);
        }
        if let Some(ref tail) = blk.tail {
            self.visit_expr(tail);
        }
    }

    fn visit_stmt(&mut self, st: &Stmt) {
        match st {
            Stmt::Let { ty, init, .. } => {
                self.visit_ty(ty);
                self.visit_expr(init);
            }
            Stmt::LetTuple { init, .. } => self.visit_expr(init),
            Stmt::Assign { place, value, .. } => {
                self.visit_place(place);
                self.visit_expr(value);
            }
            Stmt::Expr(e) | Stmt::Fail(e) | Stmt::Assert(e) => self.visit_expr(e),
            Stmt::AssertEq { lhs, rhs } => {
                self.visit_expr(lhs);
                self.visit_expr(rhs);
            }
            Stmt::If {
                cond,
                then_blk,
                else_blk,
                ..
            } => {
                self.visit_expr(cond);
                self.visit_block(then_blk);
                if let Some(eb) = else_blk {
                    self.visit_block(eb);
                }
            }
            Stmt::While { cond, body, .. } => {
                self.visit_expr(cond);
                self.visit_block(body);
            }
            Stmt::ForRange {
                start, end, body, ..
            } => {
                self.visit_expr(start);
                self.visit_expr(end);
                self.visit_block(body);
            }
            Stmt::Loop { inits, body } => {
                for (_, ty, expr) in inits {
                    self.visit_ty(ty);
                    self.visit_expr(expr);
                }
                self.visit_block(body);
            }
            Stmt::Match { scrutinee, arms } => {
                self.visit_expr(scrutinee);
                for arm in arms {
                    self.visit_match_arm(arm);
                }
            }
            Stmt::Defer { body }
            | Stmt::ErrDefer { body }
            | Stmt::Provide { body, .. }
            | Stmt::Scope { body, .. } => self.visit_block(body),
            Stmt::Return(opt) | Stmt::Break(opt) => {
                if let Some(e) = opt {
                    self.visit_expr(e);
                }
            }
            Stmt::Continue(args) => {
                for e in args {
                    self.visit_expr(e);
                }
            }
        }
    }

    fn visit_match_arm(&mut self, arm: &MatchArm) {
        self.visit_pattern(&arm.pat);
        if let Some(ref g) = arm.guard {
            self.visit_expr(g);
        }
        self.visit_block(&arm.body);
    }

    fn visit_pattern(&mut self, pat: &Pattern) {
        match pat {
            Pattern::Wild
            | Pattern::Ident(_)
            | Pattern::IntLit(_, _)
            | Pattern::BoolLit(_)
            | Pattern::LeadingDotVariant { .. }
            | Pattern::OptionSome(_)
            | Pattern::OptionNone => {}
            Pattern::Or(pats) => {
                for p in pats {
                    self.visit_pattern(p);
                }
            }
            Pattern::EnumVariant { enum_id, .. } => self.mark_enum(*enum_id),
        }
    }

    fn visit_place(&mut self, p: &Place) {
        match p {
            Place::Var(_) => {}
            Place::Field(base, _) | Place::TupleIdx(base, _) => self.visit_place(base),
            Place::Index(base, idx) => {
                self.visit_place(base);
                self.visit_expr(idx);
            }
        }
    }

    fn visit_call_args(&mut self, args: &[CallArg]) {
        for a in args {
            self.visit_expr(&a.expr);
        }
    }

    fn visit_expr(&mut self, e: &Expr) {
        match e {
            Expr::Lit(_) | Expr::ConstRef(_) => {}
            Expr::Place(p) | Expr::MovePlace(p) => self.visit_place(p),
            Expr::Unary(_, inner)
            | Expr::Cast { expr: inner, .. }
            | Expr::OptionSome(inner)
            | Expr::BlackBox(_, inner)
            | Expr::SafeIdx { idx: inner, .. } => self.visit_expr(inner),
            Expr::Binary(_, l, r)
            | Expr::SafeMath(_, _, l, r)
            | Expr::SafeFloat(_, _, l, r)
            | Expr::Coalesce { lhs: l, rhs: r }
            | Expr::HashMix(l, r) => {
                self.visit_expr(l);
                self.visit_expr(r);
            }
            Expr::UserCall { args, .. } | Expr::BuiltinCall { args, .. } => {
                self.visit_call_args(args);
            }
            Expr::GenericCall {
                type_args, args, ..
            } => {
                for t in type_args {
                    self.visit_ty(t);
                }
                self.visit_call_args(args);
            }
            Expr::AssocCall {
                ty,
                type_args,
                args,
                ..
            } => {
                self.visit_ty(ty);
                for t in type_args {
                    self.visit_ty(t);
                }
                self.visit_call_args(args);
            }
            Expr::MethodCall { receiver, args, .. } => {
                self.visit_expr(receiver);
                self.visit_call_args(args);
            }
            Expr::StructLit {
                struct_id,
                fields,
                rest,
            } => {
                self.mark_struct(*struct_id);
                for (_, v) in fields {
                    self.visit_expr(v);
                }
                if let Some(r) = rest {
                    self.visit_expr(r);
                }
            }
            Expr::GenericStructLit {
                struct_id,
                type_args,
                fields,
            } => {
                self.mark_struct(*struct_id);
                for t in type_args {
                    self.visit_ty(t);
                }
                for (_, v) in fields {
                    self.visit_expr(v);
                }
            }
            Expr::EnumLit {
                enum_id, fields, ..
            } => {
                self.mark_enum(*enum_id);
                for (_, v) in fields {
                    self.visit_expr(v);
                }
            }
            Expr::GenericEnumLit {
                enum_id,
                type_args,
                fields,
                ..
            } => {
                self.mark_enum(*enum_id);
                for t in type_args {
                    self.visit_ty(t);
                }
                for (_, v) in fields {
                    self.visit_expr(v);
                }
            }
            Expr::TupleLit(xs) | Expr::ArrayLit(xs) | Expr::All(xs) => {
                for x in xs {
                    self.visit_expr(x);
                }
            }
            Expr::VecLit { elem_ty, elems } => {
                self.visit_ty(elem_ty);
                for x in elems {
                    self.visit_expr(x);
                }
            }
            Expr::OptionNone(ty) => self.visit_ty(ty),
            Expr::IfExpr {
                cond,
                then_expr,
                else_expr,
            } => {
                self.visit_expr(cond);
                self.visit_expr(then_expr);
                self.visit_expr(else_expr);
            }
            Expr::BlockExpr(blk)
            | Expr::Fork(blk)
            | Expr::ScopeExpr { body: blk, .. }
            | Expr::ProvideExpr { body: blk, .. }
            | Expr::Closure { body: blk, .. } => self.visit_block(blk),
            Expr::TryCatch {
                try_blk,
                catch_arms,
            } => {
                self.visit_block(try_blk);
                for arm in catch_arms {
                    self.visit_match_arm(arm);
                }
            }
            Expr::StrSliceView { base, lo, hi } => {
                self.visit_expr(base);
                self.visit_expr(lo);
                self.visit_expr(hi);
            }
        }
    }

    fn drain_transitive(&mut self, prog: &Program) {
        loop {
            let mut progressed = false;
            while let Some(sid) = self.struct_q.pop_front() {
                progressed = true;
                if let Some(s) = prog.types.structs.get(sid) {
                    for f in &s.fields {
                        self.visit_field(f);
                    }
                }
            }
            while let Some(eid) = self.enum_q.pop_front() {
                progressed = true;
                if let Some(e) = prog.types.enums.get(eid) {
                    for v in &e.variants {
                        for f in &v.fields {
                            self.visit_field(f);
                        }
                    }
                }
            }
            while let Some(rid) = self.refined_q.pop_front() {
                progressed = true;
                if let Some(r) = prog.types.refined.get(rid) {
                    self.visit_expr(&r.pred);
                }
            }
            if !progressed {
                break;
            }
        }
    }
}

fn contains_ident(haystack: &str, ident: &str) -> bool {
    if ident.is_empty() {
        return false;
    }
    let bytes = haystack.as_bytes();
    let mut start = 0;
    while let Some(pos) = haystack[start..].find(ident) {
        let abs = start + pos;
        let end = abs + ident.len();
        let before_ok = abs == 0 || !is_ident_byte(bytes[abs - 1]);
        let after_ok = end == bytes.len() || !is_ident_byte(bytes[end]);
        if before_ok && after_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Collect the transitive closure of all `StructId`, `EnumId`, and `RefinedId` referenced from
/// live roots (`functions`, `consts`, `const_checks`, `traits`, `impls`, `services`, `layers`,
/// and raw `extra_decls`).
pub fn collect_used_type_ids(prog: &Program) -> UsedTypeIds {
    let mut c = Collector::new();
    for f in &prog.functions {
        c.visit_fn(f);
    }
    for k in &prog.consts {
        c.visit_const(k);
    }
    for (_, expr) in &prog.const_checks {
        c.visit_expr(expr);
    }
    for tr in &prog.types.traits {
        c.visit_trait(tr);
    }
    for im in &prog.types.impls {
        c.visit_impl(im);
    }
    for svc in &prog.types.services {
        c.visit_service(svc);
    }
    for layer in &prog.types.layers {
        c.visit_layer(layer);
    }
    if !prog.extra_decls.is_empty() {
        for (sid, s) in prog.types.structs.iter().enumerate() {
            if prog.extra_decls.iter().any(|d| contains_ident(d, &s.name)) {
                c.mark_struct(sid);
            }
        }
        for (eid, e) in prog.types.enums.iter().enumerate() {
            if prog.extra_decls.iter().any(|d| contains_ident(d, &e.name)) {
                c.mark_enum(eid);
            }
        }
        for (rid, r) in prog.types.refined.iter().enumerate() {
            if prog.extra_decls.iter().any(|d| contains_ident(d, &r.name)) {
                c.mark_refined(rid);
            }
        }
    }
    c.drain_transitive(prog);
    c.used
}

/// Remap a [`Ty`] in place using `remap`. Returns `false` if any referenced ID is missing from `remap`.
pub fn remap_ty(ty: &mut Ty, remap: &TypeRemap) -> bool {
    match ty {
        Ty::Prim(_) | Ty::TypeParam(_) | Ty::Simd(_, _) | Ty::Inferred => true,
        Ty::Struct(id) => match remap.map_struct(*id) {
            Some(new_id) => {
                *id = new_id;
                true
            }
            None => false,
        },
        Ty::Enum(id) => match remap.map_enum(*id) {
            Some(new_id) => {
                *id = new_id;
                true
            }
            None => false,
        },
        Ty::GenericStruct(id, args) => match remap.map_struct(*id) {
            Some(new_id) => {
                *id = new_id;
                args.iter_mut().all(|a| remap_ty(a, remap))
            }
            None => false,
        },
        Ty::GenericEnum(id, args) => match remap.map_enum(*id) {
            Some(new_id) => {
                *id = new_id;
                args.iter_mut().all(|a| remap_ty(a, remap))
            }
            None => false,
        },
        Ty::Refined(id) => match remap.map_refined(*id) {
            Some(new_id) => {
                *id = new_id;
                true
            }
            None => false,
        },
        Ty::Tuple(elems) => elems.iter_mut().all(|t| remap_ty(t, remap)),
        Ty::Array(inner, _)
        | Ty::Option(inner)
        | Ty::Vec(inner)
        | Ty::View(inner)
        | Ty::Slice(inner)
        | Ty::Box(inner) => remap_ty(inner, remap),
        Ty::FnPtr(params, ret) => {
            params.iter_mut().all(|t| remap_ty(t, remap)) && remap_ty(ret, remap)
        }
        Ty::ClosureTy(params, ret) => {
            params.iter_mut().all(|(_, t)| remap_ty(t, remap)) && remap_ty(ret, remap)
        }
    }
}

pub fn remap_field(f: &mut FieldDef, remap: &TypeRemap) -> bool {
    remap_ty(&mut f.ty, remap)
        && match &mut f.default_expr {
            Some(e) => remap_expr(e, remap),
            None => true,
        }
}

pub fn remap_struct(s: &mut StructDef, remap: &TypeRemap) -> bool {
    s.fields.iter_mut().all(|f| remap_field(f, remap))
}

pub fn remap_variant(v: &mut VariantDef, remap: &TypeRemap) -> bool {
    v.fields.iter_mut().all(|f| remap_field(f, remap))
}

pub fn remap_enum(e: &mut EnumDef, remap: &TypeRemap) -> bool {
    e.variants.iter_mut().all(|v| remap_variant(v, remap))
}

pub fn remap_refined(r: &mut RefinedDef, remap: &TypeRemap) -> bool {
    remap_expr(&mut r.pred, remap)
}

fn remap_param(p: &mut Param, remap: &TypeRemap) -> bool {
    remap_ty(&mut p.ty, remap)
}

fn remap_trait_method(m: &mut TraitMethodDef, remap: &TypeRemap) -> bool {
    m.params.iter_mut().all(|p| remap_param(p, remap))
        && remap_ty(&mut m.ret_ty, remap)
        && match &mut m.default_body {
            Some(blk) => remap_block(blk, remap),
            None => true,
        }
}

pub fn remap_trait(tr: &mut TraitDef, remap: &TypeRemap) -> bool {
    tr.methods.iter_mut().all(|m| remap_trait_method(m, remap))
}

fn remap_impl_method(m: &mut ImplMethodDef, remap: &TypeRemap) -> bool {
    m.params.iter_mut().all(|p| remap_param(p, remap))
        && remap_ty(&mut m.ret_ty, remap)
        && remap_block(&mut m.body, remap)
}

pub fn remap_impl(im: &mut ImplDef, remap: &TypeRemap) -> bool {
    remap_ty(&mut im.target_ty, remap) && im.methods.iter_mut().all(|m| remap_impl_method(m, remap))
}

fn remap_service_op(op: &mut ServiceOp, remap: &TypeRemap) -> bool {
    op.params.iter_mut().all(|(_, t)| remap_ty(t, remap)) && remap_ty(&mut op.ret_ty, remap)
}

pub fn remap_service(svc: &mut ServiceDef, remap: &TypeRemap) -> bool {
    svc.ops.iter_mut().all(|op| remap_service_op(op, remap))
}

fn remap_layer_op(op: &mut LayerOp, remap: &TypeRemap) -> bool {
    op.params.iter_mut().all(|(_, t)| remap_ty(t, remap))
        && remap_ty(&mut op.ret_ty, remap)
        && remap_block(&mut op.body, remap)
}

pub fn remap_layer(layer: &mut LayerDef, remap: &TypeRemap) -> bool {
    layer.ops.iter_mut().all(|op| remap_layer_op(op, remap))
}

pub fn remap_const(c: &mut ConstDecl, remap: &TypeRemap) -> bool {
    remap_ty(&mut c.ty, remap) && remap_expr(&mut c.value, remap)
}

pub fn remap_fn(f: &mut FnDecl, remap: &TypeRemap) -> bool {
    if !f.params.iter_mut().all(|p| remap_param(p, remap)) {
        return false;
    }
    if !remap_ty(&mut f.ret_ty, remap) {
        return false;
    }
    for eid in &mut f.fails {
        match remap.map_enum(*eid) {
            Some(new_id) => *eid = new_id,
            None => return false,
        }
    }
    if let Some(ref mut r) = f.requires {
        if !remap_expr(r, remap) {
            return false;
        }
    }
    if let Some((_, ref mut e)) = f.ensures {
        if !remap_expr(e, remap) {
            return false;
        }
    }
    remap_block(&mut f.body, remap)
}

pub fn remap_block(blk: &mut Block, remap: &TypeRemap) -> bool {
    blk.stmts.iter_mut().all(|s| remap_stmt(s, remap))
        && match &mut blk.tail {
            Some(t) => remap_expr(t, remap),
            None => true,
        }
}

pub fn remap_stmt(st: &mut Stmt, remap: &TypeRemap) -> bool {
    match st {
        Stmt::Let { ty, init, .. } => remap_ty(ty, remap) && remap_expr(init, remap),
        Stmt::LetTuple { init, .. } => remap_expr(init, remap),
        Stmt::Assign { place, value, .. } => remap_place(place, remap) && remap_expr(value, remap),
        Stmt::Expr(e) | Stmt::Fail(e) | Stmt::Assert(e) => remap_expr(e, remap),
        Stmt::AssertEq { lhs, rhs } => remap_expr(lhs, remap) && remap_expr(rhs, remap),
        Stmt::If {
            cond,
            then_blk,
            else_blk,
            ..
        } => {
            remap_expr(cond, remap)
                && remap_block(then_blk, remap)
                && match else_blk {
                    Some(eb) => remap_block(eb, remap),
                    None => true,
                }
        }
        Stmt::While { cond, body, .. } => remap_expr(cond, remap) && remap_block(body, remap),
        Stmt::ForRange {
            start, end, body, ..
        } => remap_expr(start, remap) && remap_expr(end, remap) && remap_block(body, remap),
        Stmt::Loop { inits, body } => {
            inits
                .iter_mut()
                .all(|(_, ty, e)| remap_ty(ty, remap) && remap_expr(e, remap))
                && remap_block(body, remap)
        }
        Stmt::Match { scrutinee, arms } => {
            remap_expr(scrutinee, remap) && arms.iter_mut().all(|a| remap_match_arm(a, remap))
        }
        Stmt::Defer { body }
        | Stmt::ErrDefer { body }
        | Stmt::Provide { body, .. }
        | Stmt::Scope { body, .. } => remap_block(body, remap),
        Stmt::Return(opt) | Stmt::Break(opt) => match opt {
            Some(e) => remap_expr(e, remap),
            None => true,
        },
        Stmt::Continue(args) => args.iter_mut().all(|e| remap_expr(e, remap)),
    }
}

pub fn remap_match_arm(arm: &mut MatchArm, remap: &TypeRemap) -> bool {
    remap_pattern(&mut arm.pat, remap)
        && match &mut arm.guard {
            Some(g) => remap_expr(g, remap),
            None => true,
        }
        && remap_block(&mut arm.body, remap)
}

pub fn remap_pattern(pat: &mut Pattern, remap: &TypeRemap) -> bool {
    match pat {
        Pattern::Wild
        | Pattern::Ident(_)
        | Pattern::IntLit(_, _)
        | Pattern::BoolLit(_)
        | Pattern::LeadingDotVariant { .. }
        | Pattern::OptionSome(_)
        | Pattern::OptionNone => true,
        Pattern::Or(pats) => pats.iter_mut().all(|p| remap_pattern(p, remap)),
        Pattern::EnumVariant { enum_id, .. } => match remap.map_enum(*enum_id) {
            Some(new_id) => {
                *enum_id = new_id;
                true
            }
            None => false,
        },
    }
}

pub fn remap_place(p: &mut Place, remap: &TypeRemap) -> bool {
    match p {
        Place::Var(_) => true,
        Place::Field(base, _) | Place::TupleIdx(base, _) => remap_place(base, remap),
        Place::Index(base, idx) => remap_place(base, remap) && remap_expr(idx, remap),
    }
}

fn remap_call_args(args: &mut [CallArg], remap: &TypeRemap) -> bool {
    args.iter_mut().all(|a| remap_expr(&mut a.expr, remap))
}

pub fn remap_expr(e: &mut Expr, remap: &TypeRemap) -> bool {
    match e {
        Expr::Lit(_) | Expr::ConstRef(_) => true,
        Expr::Place(p) | Expr::MovePlace(p) => remap_place(p, remap),
        Expr::Unary(_, inner)
        | Expr::Cast { expr: inner, .. }
        | Expr::OptionSome(inner)
        | Expr::BlackBox(_, inner)
        | Expr::SafeIdx { idx: inner, .. } => remap_expr(inner, remap),
        Expr::Binary(_, l, r)
        | Expr::SafeMath(_, _, l, r)
        | Expr::SafeFloat(_, _, l, r)
        | Expr::Coalesce { lhs: l, rhs: r }
        | Expr::HashMix(l, r) => remap_expr(l, remap) && remap_expr(r, remap),
        Expr::UserCall { args, .. } | Expr::BuiltinCall { args, .. } => {
            remap_call_args(args, remap)
        }
        Expr::GenericCall {
            type_args, args, ..
        } => type_args.iter_mut().all(|t| remap_ty(t, remap)) && remap_call_args(args, remap),
        Expr::AssocCall {
            ty,
            type_args,
            args,
            ..
        } => {
            remap_ty(ty, remap)
                && type_args.iter_mut().all(|t| remap_ty(t, remap))
                && remap_call_args(args, remap)
        }
        Expr::MethodCall { receiver, args, .. } => {
            remap_expr(receiver, remap) && remap_call_args(args, remap)
        }
        Expr::StructLit {
            struct_id,
            fields,
            rest,
        } => {
            let Some(new_id) = remap.map_struct(*struct_id) else {
                return false;
            };
            *struct_id = new_id;
            fields.iter_mut().all(|(_, v)| remap_expr(v, remap))
                && match rest {
                    Some(r) => remap_expr(r, remap),
                    None => true,
                }
        }
        Expr::GenericStructLit {
            struct_id,
            type_args,
            fields,
        } => {
            let Some(new_id) = remap.map_struct(*struct_id) else {
                return false;
            };
            *struct_id = new_id;
            type_args.iter_mut().all(|t| remap_ty(t, remap))
                && fields.iter_mut().all(|(_, v)| remap_expr(v, remap))
        }
        Expr::EnumLit {
            enum_id, fields, ..
        } => {
            let Some(new_id) = remap.map_enum(*enum_id) else {
                return false;
            };
            *enum_id = new_id;
            fields.iter_mut().all(|(_, v)| remap_expr(v, remap))
        }
        Expr::GenericEnumLit {
            enum_id,
            type_args,
            fields,
            ..
        } => {
            let Some(new_id) = remap.map_enum(*enum_id) else {
                return false;
            };
            *enum_id = new_id;
            type_args.iter_mut().all(|t| remap_ty(t, remap))
                && fields.iter_mut().all(|(_, v)| remap_expr(v, remap))
        }
        Expr::TupleLit(xs) | Expr::ArrayLit(xs) | Expr::All(xs) => {
            xs.iter_mut().all(|x| remap_expr(x, remap))
        }
        Expr::VecLit { elem_ty, elems } => {
            remap_ty(elem_ty, remap) && elems.iter_mut().all(|x| remap_expr(x, remap))
        }
        Expr::OptionNone(ty) => remap_ty(ty, remap),
        Expr::IfExpr {
            cond,
            then_expr,
            else_expr,
        } => {
            remap_expr(cond, remap) && remap_expr(then_expr, remap) && remap_expr(else_expr, remap)
        }
        Expr::BlockExpr(blk)
        | Expr::Fork(blk)
        | Expr::ScopeExpr { body: blk, .. }
        | Expr::ProvideExpr { body: blk, .. }
        | Expr::Closure { body: blk, .. } => remap_block(blk, remap),
        Expr::TryCatch {
            try_blk,
            catch_arms,
        } => {
            remap_block(try_blk, remap) && catch_arms.iter_mut().all(|a| remap_match_arm(a, remap))
        }
        Expr::StrSliceView { base, lo, hi } => {
            remap_expr(base, remap) && remap_expr(lo, remap) && remap_expr(hi, remap)
        }
    }
}

/// Prune `prog.types.{structs, enums, refined}` down to the specified ID sets and densely remap
/// every type ID across the entire AST. Returns `None` if any surviving node still references a
/// pruned type ID.
pub fn prune_and_remap_types(
    prog: &Program,
    keep_structs: &BTreeSet<StructId>,
    keep_enums: &BTreeSet<EnumId>,
    keep_refined: &BTreeSet<RefinedId>,
) -> Option<Program> {
    let mut remap = TypeRemap::default();

    let mut new_structs = Vec::with_capacity(keep_structs.len());
    for (old_id, s) in prog.types.structs.iter().enumerate() {
        if keep_structs.contains(&old_id) {
            let new_id = new_structs.len();
            remap.structs.insert(old_id, new_id);
            let mut cloned = s.clone();
            cloned.id = new_id;
            new_structs.push(cloned);
        }
    }

    let mut new_enums = Vec::with_capacity(keep_enums.len());
    for (old_id, e) in prog.types.enums.iter().enumerate() {
        if keep_enums.contains(&old_id) {
            let new_id = new_enums.len();
            remap.enums.insert(old_id, new_id);
            let mut cloned = e.clone();
            cloned.id = new_id;
            new_enums.push(cloned);
        }
    }

    let mut new_refined = Vec::with_capacity(keep_refined.len());
    for (old_id, r) in prog.types.refined.iter().enumerate() {
        if keep_refined.contains(&old_id) {
            let new_id = new_refined.len();
            remap.refined.insert(old_id, new_id);
            let mut cloned = r.clone();
            cloned.id = new_id;
            new_refined.push(cloned);
        }
    }

    let mut out = prog.clone();
    out.types.structs = new_structs;
    out.types.enums = new_enums;
    out.types.refined = new_refined;

    let ok = out
        .types
        .refined
        .iter_mut()
        .all(|r| remap_refined(r, &remap))
        && out
            .types
            .structs
            .iter_mut()
            .all(|s| remap_struct(s, &remap))
        && out.types.enums.iter_mut().all(|e| remap_enum(e, &remap))
        && out.types.traits.iter_mut().all(|t| remap_trait(t, &remap))
        && out.types.impls.iter_mut().all(|i| remap_impl(i, &remap))
        && out
            .types
            .services
            .iter_mut()
            .all(|s| remap_service(s, &remap))
        && out.types.layers.iter_mut().all(|l| remap_layer(l, &remap))
        && out.consts.iter_mut().all(|c| remap_const(c, &remap))
        && out.functions.iter_mut().all(|f| remap_fn(f, &remap))
        && out
            .const_checks
            .iter_mut()
            .all(|(_, e)| remap_expr(e, &remap));

    ok.then_some(out)
}

/// Remove all unreferenced `structs`, `enums`, and `refined` definitions from `prog` and densely
/// remap all remaining IDs.
pub fn prune_unused_types(prog: &Program) -> Program {
    let used = collect_used_type_ids(prog);
    if used.structs.len() == prog.types.structs.len()
        && used.enums.len() == prog.types.enums.len()
        && used.refined.len() == prog.types.refined.len()
    {
        return prog.clone();
    }
    prune_and_remap_types(prog, &used.structs, &used.enums, &used.refined)
        .unwrap_or_else(|| prog.clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use bs_ast::{AssignOp, BinOp, FnAttrs, Literal, ParamMode, PrimTy, TypeTable, VariantDef};

    #[test]
    fn remaps_structs_enums_refined_across_all_ast_nodes() {
        let mut tt = TypeTable::default();
        // Dead refined 0, live refined 1
        let _dead_r = tt.add_refined(RefinedDef {
            id: 0,
            name: "DeadRef".into(),
            is_pub: false,
            base_ty: PrimTy::U64,
            pred: Expr::Lit(Literal::Bool(true)),
        });
        let live_r = tt.add_refined(RefinedDef {
            id: 0,
            name: "LiveRef".into(),
            is_pub: true,
            base_ty: PrimTy::U64,
            pred: Expr::Binary(
                BinOp::Lt,
                Box::new(Expr::Place(Place::var("self"))),
                Box::new(Expr::Lit(Literal::U64(8))),
            ),
        });
        // Dead struct 0, live transitive struct 1, live direct struct 2
        let _dead_s = tt.add_struct(StructDef {
            id: 0,
            name: "DeadS".into(),
            is_pub: false,
            type_params: vec![],
            repr_c: false,
            align: None,
            derive_copy: true,
            derive_eq: true,
            derive_show: false,
            fields: vec![FieldDef {
                name: "x".into(),
                ty: Ty::Prim(PrimTy::I32),
                is_pub: true,
                default_expr: None,
            }],
        });
        let trans_s = tt.add_struct(StructDef {
            id: 0,
            name: "TransS".into(),
            is_pub: false,
            type_params: vec![],
            repr_c: false,
            align: None,
            derive_copy: true,
            derive_eq: true,
            derive_show: false,
            fields: vec![FieldDef {
                name: "r".into(),
                ty: Ty::Refined(live_r),
                is_pub: true,
                default_expr: None,
            }],
        });
        let live_s = tt.add_struct(StructDef {
            id: 0,
            name: "LiveS".into(),
            is_pub: false,
            type_params: vec![],
            repr_c: false,
            align: None,
            derive_copy: true,
            derive_eq: true,
            derive_show: false,
            fields: vec![FieldDef {
                name: "inner".into(),
                ty: Ty::Struct(trans_s),
                is_pub: true,
                default_expr: None,
            }],
        });
        // Dead enum 0, live value enum 1, live error enum 2
        let _dead_e = tt.add_enum(EnumDef {
            id: 0,
            name: "DeadE".into(),
            is_pub: false,
            type_params: vec![],
            is_error: false,
            derive_copy: true,
            derive_eq: true,
            derive_show: false,
            variants: vec![VariantDef {
                name: "A".into(),
                fields: vec![],
            }],
        });
        let live_e = tt.add_enum(EnumDef {
            id: 0,
            name: "LiveE".into(),
            is_pub: false,
            type_params: vec![],
            is_error: false,
            derive_copy: true,
            derive_eq: true,
            derive_show: false,
            variants: vec![VariantDef {
                name: "Wrap".into(),
                fields: vec![FieldDef {
                    name: "s".into(),
                    ty: Ty::Struct(live_s),
                    is_pub: true,
                    default_expr: None,
                }],
            }],
        });
        let err_e = tt.add_enum(EnumDef {
            id: 0,
            name: "ErrE".into(),
            is_pub: false,
            type_params: vec![],
            is_error: true,
            derive_copy: true,
            derive_eq: true,
            derive_show: false,
            variants: vec![VariantDef {
                name: "Boom".into(),
                fields: vec![],
            }],
        });

        let helper = FnDecl {
            name: "helper".into(),
            is_pub: false,
            attrs: FnAttrs::default(),
            type_params: vec![],
            params: vec![Param {
                name: "e".into(),
                ty: Ty::Enum(live_e),
                mode: ParamMode::Borrow,
            }],
            ret_ty: Ty::u64(),
            return_origins: vec![],
            needs: vec![],
            fails: vec![err_e],
            requires: None,
            ensures: None,
            is_const_eligible: false,
            body: Block::with_tail(
                vec![
                    Stmt::Let {
                        name: "out".into(),
                        ty: Ty::u64(),
                        init: Expr::Lit(Literal::U64(0)),
                    },
                    Stmt::Match {
                        scrutinee: Expr::Place(Place::var("e")),
                        arms: vec![MatchArm {
                            pat: Pattern::EnumVariant {
                                enum_id: live_e,
                                variant: "Wrap".into(),
                                bindings: vec![("s".into(), "sv".into())],
                            },
                            guard: None,
                            body: Block::from_stmts(vec![Stmt::Assign {
                                place: Place::var("out"),
                                op: AssignOp::Assign,
                                value: Expr::Lit(Literal::U64(1)),
                            }]),
                        }],
                    },
                ],
                Expr::Place(Place::var("out")),
            ),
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
            is_const_eligible: false,
            body: Block::with_tail(
                vec![Stmt::Let {
                    name: "ev".into(),
                    ty: Ty::Enum(live_e),
                    init: Expr::EnumLit {
                        enum_id: live_e,
                        variant: "Wrap".into(),
                        fields: vec![(
                            "s".into(),
                            Expr::StructLit {
                                struct_id: live_s,
                                fields: vec![(
                                    "inner".into(),
                                    Expr::StructLit {
                                        struct_id: trans_s,
                                        fields: vec![(
                                            "r".into(),
                                            Expr::AssocCall {
                                                ty: Ty::Refined(live_r),
                                                method: "check".into(),
                                                type_args: vec![],
                                                args: vec![CallArg::borrow(Expr::Lit(
                                                    Literal::U64(1),
                                                ))],
                                                try_q: false,
                                            },
                                        )],
                                        rest: None,
                                    },
                                )],
                                rest: None,
                            },
                        )],
                    },
                }],
                Expr::Lit(Literal::U64(0)),
            ),
        };

        let prog = Program {
            seed: 1,
            campaign: "test".into(),
            tags: vec![],
            namespace: "bsfuzz".into(),
            types: tt,
            consts: vec![],
            functions: vec![helper, entry],
            entry_fn: "case_main".into(),
            const_checks: vec![],
            compare_pool_in_test: false,
            emit_main: false,
            extra_decls: vec![],
        };

        let pruned = prune_unused_types(&prog);
        assert_eq!(pruned.types.refined.len(), 1);
        assert_eq!(pruned.types.refined[0].name, "LiveRef");
        assert_eq!(pruned.types.refined[0].id, 0);

        assert_eq!(pruned.types.structs.len(), 2);
        assert_eq!(pruned.types.structs[0].name, "TransS");
        assert_eq!(pruned.types.structs[0].id, 0);
        assert_eq!(pruned.types.structs[1].name, "LiveS");
        assert_eq!(pruned.types.structs[1].id, 1);

        assert_eq!(pruned.types.enums.len(), 2);
        assert_eq!(pruned.types.enums[0].name, "LiveE");
        assert_eq!(pruned.types.enums[0].id, 0);
        assert_eq!(pruned.types.enums[1].name, "ErrE");
        assert_eq!(pruned.types.enums[1].id, 1);

        // Ensure `fails` and rendered Blood code are completely valid and contain no dead types.
        assert_eq!(pruned.functions[0].fails, vec![1]);
        let rendered = pruned.render_standalone();
        assert!(!rendered.contains("DeadRef"));
        assert!(!rendered.contains("DeadS"));
        assert!(!rendered.contains("DeadE"));
        assert!(rendered.contains("type LiveRef = u64"));
        assert!(rendered.contains("struct TransS"));
        assert!(rendered.contains("struct LiveS"));
        assert!(rendered.contains("enum LiveE"));
        assert!(rendered.contains("enum ErrE"));
        assert!(rendered.contains("fails { ErrE }"));
        assert!(rendered.contains("LiveRef.check(1u64)"));
        assert!(rendered.contains("LiveE.Wrap"));
    }

    #[test]
    fn handles_recursive_types_generics_and_extra_decls_word_boundaries() {
        let mut tt = TypeTable::default();
        // Dead struct 0 (`NodeExtra`), Live recursive struct 1 (`Node`), Live generic struct 2 (`Boxed<T>`).
        let _dead = tt.add_struct(StructDef {
            id: 0,
            name: "NodeExtra".into(),
            is_pub: false,
            type_params: vec![],
            repr_c: false,
            align: None,
            derive_copy: true,
            derive_eq: true,
            derive_show: false,
            fields: vec![],
        });
        let node_id = tt.add_struct(StructDef {
            id: 0,
            name: "Node".into(),
            is_pub: false,
            type_params: vec![],
            repr_c: false,
            align: None,
            derive_copy: false,
            derive_eq: false,
            derive_show: false,
            fields: vec![FieldDef {
                name: "next".into(),
                ty: Ty::Option(Box::new(Ty::Box(Box::new(Ty::Struct(1))))),
                is_pub: true,
                default_expr: None,
            }],
        });
        let gen_id = tt.add_struct(StructDef {
            id: 0,
            name: "Boxed".into(),
            is_pub: false,
            type_params: vec!["T".into()],
            repr_c: false,
            align: None,
            derive_copy: false,
            derive_eq: false,
            derive_show: false,
            fields: vec![FieldDef {
                name: "v".into(),
                ty: Ty::TypeParam("T".into()),
                is_pub: true,
                default_expr: None,
            }],
        });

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
            is_const_eligible: false,
            body: Block::with_tail(
                vec![Stmt::Let {
                    name: "b".into(),
                    ty: Ty::GenericStruct(gen_id, vec![Ty::Struct(node_id)]),
                    init: Expr::GenericStructLit {
                        struct_id: gen_id,
                        type_args: vec![Ty::Struct(node_id)],
                        fields: vec![(
                            "v".into(),
                            Expr::StructLit {
                                struct_id: node_id,
                                fields: vec![(
                                    "next".into(),
                                    Expr::OptionNone(Ty::Box(Box::new(Ty::Struct(node_id)))),
                                )],
                                rest: None,
                            },
                        )],
                    },
                }],
                Expr::Lit(Literal::U64(0)),
            ),
        };

        let prog = Program {
            seed: 2,
            campaign: "test".into(),
            tags: vec![],
            namespace: "bsfuzz".into(),
            types: tt,
            consts: vec![],
            functions: vec![entry],
            entry_fn: "case_main".into(),
            const_checks: vec![],
            compare_pool_in_test: false,
            emit_main: false,
            // Mentions `Node`, NOT `NodeExtra`
            extra_decls: vec!["// uses Node".into()],
        };

        let pruned = prune_unused_types(&prog);
        let names: Vec<&str> = pruned
            .types
            .structs
            .iter()
            .map(|s| s.name.as_str())
            .collect();
        assert_eq!(names, vec!["Node", "Boxed"]);
        assert_eq!(pruned.types.structs[0].id, 0);
        assert_eq!(pruned.types.structs[1].id, 1);
        // Self-recursive field remapped from Struct(1) -> Struct(0)!
        assert_eq!(
            pruned.types.structs[0].fields[0].ty,
            Ty::Option(Box::new(Ty::Box(Box::new(Ty::Struct(0)))))
        );
        let rendered = pruned.render_for_slot(0);
        assert!(!rendered.contains("NodeExtra"));
        assert!(rendered.contains("C0_Boxed<C0_Node>"));
    }
}
