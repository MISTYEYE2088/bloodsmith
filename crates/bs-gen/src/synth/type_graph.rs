//! Genuinely random per-seed Blood `TypeTable` synthesizer (refined types, concrete & generic
//! structs/enums, error enums, user traits + blanket generic impls, and service + layers).

use crate::synth::config::SynthConfig;
use crate::synth::env::Interval;
use bs_ast::{
    BinOp, Block, CallArg, EnumDef, EnumId, Expr, FieldDef, ImplDef, ImplMethodDef, LayerDef,
    LayerOp, Literal, MatchArm, Param, ParamMode, Pattern, Place, PrimTy, RefinedDef, RefinedId,
    ServiceDef, ServiceOp, Stmt, StructDef, StructId, TraitDef, TraitId, TraitMethodDef, Ty,
    TypeTable, VariantDef, ALL_INT_TYS,
};
use rand::Rng;
use rand_chacha::ChaCha8Rng;

/// Metadata for a synthesized refined type, including its proven valid interval and fallback literal.
#[derive(Debug, Clone)]
pub struct RefinedMeta {
    pub id: RefinedId,
    pub name: String,
    pub base_ty: PrimTy,
    pub valid_iv: Interval,
    pub fallback: Literal,
}

/// Metadata for a synthesized user trait and its concrete + blanket generic implementations.
#[derive(Debug, Clone)]
pub struct TraitMeta {
    pub id: TraitId,
    pub name: String,
    pub score_method: String,
    pub tag_method: String,
    /// Concrete structs implementing this trait.
    pub impl_structs: Vec<StructId>,
    /// Generic structs with blanket impls for this trait.
    pub blanket_structs: Vec<StructId>,
}

/// Metadata for a synthesized local service, its default layer, and its delegating wrapper layer.
#[derive(Debug, Clone)]
pub struct ServiceMeta {
    pub name: String,
    pub default_layer: String,
    pub wrap_layer: String,
    pub ops: Vec<ServiceOp>,
}

/// Complete randomized type universe generated for one seed.
#[derive(Debug, Clone)]
pub struct TypeGraph {
    pub tt: TypeTable,
    pub refined_meta: Vec<RefinedMeta>,
    pub concrete_structs: Vec<StructId>,
    pub generic_structs: Vec<StructId>,
    pub concrete_enums: Vec<EnumId>,
    /// Non-nullable generic enum `GenE0<A, B>` (all variants carry payloads).
    pub generic_enum: Option<EnumId>,
    pub error_enum: Option<EnumId>,
    pub traits: Vec<TraitMeta>,
    pub service: Option<ServiceMeta>,
}

impl TypeGraph {
    /// True iff `ty` can safely be a field of a `@derive(Copy)` struct or enum.
    pub fn ty_supports_copy(&self, ty: &Ty) -> bool {
        ty_supports_copy(&self.tt, ty)
    }

    /// True iff `ty` can safely be a field of a `@derive(Eq)` struct or enum (Rule 5).
    pub fn ty_supports_eq(&self, ty: &Ty) -> bool {
        ty_supports_eq(&self.tt, ty)
    }

    /// Concrete structs that are `@derive(Copy)` and pure const-safe (no floats/heap/simd).
    pub fn const_safe_structs(&self) -> Vec<StructId> {
        self.concrete_structs
            .iter()
            .copied()
            .filter(|&id| Ty::Struct(id).is_const_safe(&self.tt) && self.tt.structs[id].derive_copy)
            .collect()
    }

    /// Concrete structs that contain at least one `str` field and one mutable scalar int field
    /// (ideal for `view str` slice borrow + disjoint sibling field mutation).
    pub fn str_and_int_structs(&self) -> Vec<(StructId, String, String, PrimTy)> {
        let mut out = Vec::new();
        for &sid in &self.concrete_structs {
            let s = &self.tt.structs[sid];
            let str_f = s
                .fields
                .iter()
                .find(|f| matches!(f.ty, Ty::Prim(PrimTy::Str)));
            let int_f = s
                .fields
                .iter()
                .find_map(|f| f.ty.prim_int().map(|p| (f.name.clone(), p)));
            if let (Some(sf), Some((iname, ip))) = (str_f, int_f) {
                out.push((sid, sf.name.clone(), iname, ip));
            }
        }
        out
    }

    /// Concrete structs with transitive alignment `<= max_align`.
    pub fn structs_with_max_align(&self, max_align: u32) -> Vec<StructId> {
        self.concrete_structs
            .iter()
            .copied()
            .filter(|&id| ty_max_align(&Ty::Struct(id), &self.tt) <= max_align)
            .collect()
    }

    /// Check whether a concrete or generic struct/primitive implements trait `trait_idx`.
    pub fn implements_trait(&self, ty: &Ty, trait_idx: usize) -> bool {
        let Some(tm) = self.traits.get(trait_idx) else {
            return false;
        };
        match ty {
            Ty::Prim(PrimTy::U64 | PrimTy::Str) => true,
            Ty::Struct(sid) => tm.impl_structs.contains(sid),
            Ty::GenericStruct(sid, args) => {
                tm.blanket_structs.contains(sid)
                    && args.iter().all(|a| self.implements_trait(a, trait_idx))
            }
            _ => false,
        }
    }

    /// Instantiate a generic struct's field types with concrete `type_args`.
    pub fn instantiate_struct_fields(&self, sid: StructId, type_args: &[Ty]) -> Vec<(String, Ty)> {
        let s = &self.tt.structs[sid];
        s.fields
            .iter()
            .map(|f| (f.name.clone(), subst_ty(&f.ty, &s.type_params, type_args)))
            .collect()
    }

    /// Instantiate a generic enum's variants with concrete `type_args`.
    pub fn instantiate_enum_variants(
        &self,
        eid: EnumId,
        type_args: &[Ty],
    ) -> Vec<(String, Vec<(String, Ty)>)> {
        let e = &self.tt.enums[eid];
        e.variants
            .iter()
            .map(|v| {
                let fs = v
                    .fields
                    .iter()
                    .map(|f| (f.name.clone(), subst_ty(&f.ty, &e.type_params, type_args)))
                    .collect();
                (v.name.clone(), fs)
            })
            .collect()
    }
}

/// Substitute `Ty::TypeParam` according to `(type_params, type_args)`.
pub fn subst_ty(ty: &Ty, params: &[String], args: &[Ty]) -> Ty {
    match ty {
        Ty::TypeParam(name) => params
            .iter()
            .position(|p| p == name)
            .and_then(|i| args.get(i))
            .cloned()
            .unwrap_or_else(|| ty.clone()),
        Ty::Tuple(ts) => Ty::Tuple(ts.iter().map(|t| subst_ty(t, params, args)).collect()),
        Ty::Array(inner, n) => Ty::Array(Box::new(subst_ty(inner, params, args)), *n),
        Ty::Option(inner) => Ty::Option(Box::new(subst_ty(inner, params, args))),
        Ty::Vec(inner) => Ty::Vec(Box::new(subst_ty(inner, params, args))),
        Ty::View(inner) => Ty::View(Box::new(subst_ty(inner, params, args))),
        Ty::Slice(inner) => Ty::Slice(Box::new(subst_ty(inner, params, args))),
        Ty::Box(inner) => Ty::Box(Box::new(subst_ty(inner, params, args))),
        Ty::GenericStruct(id, inner_args) => Ty::GenericStruct(
            *id,
            inner_args
                .iter()
                .map(|t| subst_ty(t, params, args))
                .collect(),
        ),
        Ty::GenericEnum(id, inner_args) => Ty::GenericEnum(
            *id,
            inner_args
                .iter()
                .map(|t| subst_ty(t, params, args))
                .collect(),
        ),
        _ => ty.clone(),
    }
}

/// Compute the transitive maximum alignment (in bytes) of a Blood type, inspecting `@align(N)`,
/// nested struct fields, generic instantiations, enum variants, tuples, arrays, options, and SIMD.
/// Heap-indirected handles (`Box`, `Vec`, `View`, `Slice`) have 8-byte header alignment.
pub fn ty_max_align(ty: &Ty, tt: &TypeTable) -> u32 {
    match ty {
        Ty::Prim(p) => match p {
            PrimTy::Unit | PrimTy::Bool | PrimTy::I8 | PrimTy::U8 => 1,
            PrimTy::I16 | PrimTy::U16 => 2,
            PrimTy::I32 | PrimTy::U32 | PrimTy::F32 => 4,
            PrimTy::I64 | PrimTy::U64 | PrimTy::F64 | PrimTy::Str => 8,
        },
        Ty::Refined(id) => tt
            .refined
            .get(*id)
            .map(|r| ty_max_align(&Ty::Prim(r.base_ty), tt))
            .unwrap_or(8),
        Ty::Simd(p, lanes) => (p.byte_size().saturating_mul(*lanes)).max(1) as u32,
        Ty::Box(_)
        | Ty::Vec(_)
        | Ty::View(_)
        | Ty::Slice(_)
        | Ty::FnPtr(_, _)
        | Ty::ClosureTy(_, _)
        | Ty::TypeParam(_)
        | Ty::Inferred => 8,
        Ty::Array(inner, _) | Ty::Option(inner) => ty_max_align(inner, tt),
        Ty::Tuple(elems) => elems.iter().map(|t| ty_max_align(t, tt)).max().unwrap_or(1),
        Ty::Struct(sid) => tt
            .structs
            .get(*sid)
            .map(|s| {
                let own = s.align.unwrap_or(1);
                let fields_max = s
                    .fields
                    .iter()
                    .map(|f| ty_max_align(&f.ty, tt))
                    .max()
                    .unwrap_or(1);
                own.max(fields_max)
            })
            .unwrap_or(8),
        Ty::GenericStruct(sid, args) => tt
            .structs
            .get(*sid)
            .map(|s| {
                let own = s.align.unwrap_or(1);
                let fields_max = s
                    .fields
                    .iter()
                    .map(|f| {
                        let conc = subst_ty(&f.ty, &s.type_params, args);
                        ty_max_align(&conc, tt)
                    })
                    .max()
                    .unwrap_or(1);
                own.max(fields_max)
            })
            .unwrap_or(8),
        Ty::Enum(eid) => tt
            .enums
            .get(*eid)
            .map(|e| {
                e.variants
                    .iter()
                    .flat_map(|v| v.fields.iter())
                    .map(|f| ty_max_align(&f.ty, tt))
                    .max()
                    .unwrap_or(1)
            })
            .unwrap_or(8),
        Ty::GenericEnum(eid, args) => tt
            .enums
            .get(*eid)
            .map(|e| {
                e.variants
                    .iter()
                    .flat_map(|v| v.fields.iter())
                    .map(|f| {
                        let conc = subst_ty(&f.ty, &e.type_params, args);
                        ty_max_align(&conc, tt)
                    })
                    .max()
                    .unwrap_or(1)
            })
            .unwrap_or(8),
    }
}

pub fn ty_supports_copy(tt: &TypeTable, ty: &Ty) -> bool {
    match ty {
        Ty::Prim(p) => !matches!(p, PrimTy::Str),
        Ty::Refined(_) | Ty::Simd(_, _) => true,
        Ty::Array(inner, _) | Ty::Option(inner) => ty_supports_copy(tt, inner),
        Ty::Tuple(elems) => elems.iter().all(|t| ty_supports_copy(tt, t)),
        Ty::Struct(id) => tt.structs.get(*id).is_some_and(|s| s.derive_copy),
        Ty::Enum(id) => tt.enums.get(*id).is_some_and(|e| e.derive_copy),
        _ => false,
    }
}

/// Rule 5: NEVER set `derive_eq: true` on types containing `f32`, `f64`, `simd`, `view`, `Box`,
/// or non-Eq nested structs/enums.
pub fn ty_supports_eq(tt: &TypeTable, ty: &Ty) -> bool {
    match ty {
        Ty::Prim(p) => p.is_int() || matches!(p, PrimTy::Bool | PrimTy::Str | PrimTy::Unit),
        Ty::Refined(_) => true,
        Ty::Array(inner, _) | Ty::Option(inner) | Ty::Vec(inner) => ty_supports_eq(tt, inner),
        Ty::Tuple(elems) => elems.iter().all(|t| ty_supports_eq(tt, t)),
        Ty::Struct(id) => tt.structs.get(*id).is_some_and(|s| s.derive_eq),
        Ty::Enum(id) => tt.enums.get(*id).is_some_and(|e| e.derive_eq),
        Ty::Simd(_, _)
        | Ty::View(_)
        | Ty::Slice(_)
        | Ty::Box(_)
        | Ty::GenericStruct(_, _)
        | Ty::GenericEnum(_, _)
        | Ty::TypeParam(_)
        | Ty::FnPtr(_, _)
        | Ty::ClosureTy(_, _)
        | Ty::Inferred => false,
    }
}

/// Build an integer literal for `PrimTy` from an `i128` value guaranteed within bounds.
pub fn int_lit(p: PrimTy, v: i128) -> Literal {
    match p {
        PrimTy::I8 => Literal::I8(v as i8),
        PrimTy::I16 => Literal::I16(v as i16),
        PrimTy::I32 => Literal::I32(v as i32),
        PrimTy::I64 => Literal::I64(v as i64),
        PrimTy::U8 => Literal::U8(v as u8),
        PrimTy::U16 => Literal::U16(v as u16),
        PrimTy::U32 => Literal::U32(v as u32),
        PrimTy::U64 => Literal::U64(v as u64),
        _ => panic!("int_lit requires integer PrimTy, got {p:?}"),
    }
}

/// Safely cast an integer or refined expression to `target` without EVER emitting an identity cast (Rule 1).
pub fn safe_cast_int(
    expr: Expr,
    from_ty: &Ty,
    target: PrimTy,
    tt: &TypeTable,
    tmp_id: &mut usize,
) -> Expr {
    match from_ty {
        Ty::Prim(p) if *p == target => expr,
        Ty::Prim(p) if p.is_int() => Expr::Cast {
            expr: Box::new(expr),
            target,
        },
        Ty::Refined(id) => {
            let base = tt.refined[*id].base_ty;
            // Always coerce refined value through an explicit typed `let` binding so tuple/expr
            // contexts never see `Refined(R)` where `PrimTy` is expected (and never identity-cast!).
            let raw_name = format!("_rf{}", *tmp_id);
            *tmp_id += 1;
            let tail = if base == target {
                Expr::Place(Place::var(raw_name.clone()))
            } else {
                Expr::Cast {
                    expr: Box::new(Expr::Place(Place::var(raw_name.clone()))),
                    target,
                }
            };
            Expr::BlockExpr(Box::new(Block::with_tail(
                vec![Stmt::Let {
                    name: raw_name,
                    ty: Ty::Prim(base),
                    init: expr,
                }],
                tail,
            )))
        }
        _ => Expr::Lit(int_lit(target, 0)),
    }
}

/// Hash any typed Blood expression into a deterministic `u64` (never violates Rules 1, 3, 4).
pub fn hash_value_expr(expr: Expr, ty: &Ty, tt: &TypeTable, tmp_id: &mut usize) -> Expr {
    match ty {
        Ty::Prim(PrimTy::U64) => expr,
        Ty::Prim(p) if p.is_int() => Expr::Cast {
            expr: Box::new(expr),
            target: PrimTy::U64,
        },
        Ty::Prim(PrimTy::Bool) => Expr::IfExpr {
            cond: Box::new(expr),
            then_expr: Box::new(Expr::Lit(Literal::U64(1))),
            else_expr: Box::new(Expr::Lit(Literal::U64(0))),
        },
        Ty::Prim(PrimTy::F32) => Expr::BuiltinCall {
            path: "bs_hash_f32".into(),
            is_service: false,
            args: vec![CallArg::borrow(expr)],
            try_q: false,
        },
        Ty::Prim(PrimTy::F64) => Expr::BuiltinCall {
            path: "bs_hash_f64".into(),
            is_service: false,
            args: vec![CallArg::borrow(expr)],
            try_q: false,
        },
        Ty::Prim(PrimTy::Str) => Expr::BuiltinCall {
            path: "bs_hash_str".into(),
            is_service: false,
            args: vec![CallArg::borrow(expr)],
            try_q: false,
        },
        Ty::Prim(PrimTy::Unit) => Expr::Lit(Literal::U64(0)),
        Ty::Refined(_) => safe_cast_int(expr, ty, PrimTy::U64, tt, tmp_id),
        Ty::Simd(PrimTy::I32, 4) => {
            let arr_name = format!("_sa{}", *tmp_id);
            *tmp_id += 1;
            let p = Place::var(arr_name.clone());
            let lane = |i: u64| Expr::Cast {
                expr: Box::new(Expr::Place(p.clone().index(Expr::Lit(Literal::U64(i))))),
                target: PrimTy::U64,
            };
            let h01 = Expr::HashMix(Box::new(lane(0)), Box::new(lane(1)));
            let h23 = Expr::HashMix(Box::new(lane(2)), Box::new(lane(3)));
            Expr::BlockExpr(Box::new(Block::with_tail(
                vec![Stmt::Let {
                    name: arr_name,
                    ty: Ty::Array(Box::new(Ty::Prim(PrimTy::I32)), 4),
                    init: Expr::BuiltinCall {
                        path: "std.simd.i32x4.to_array".into(),
                        is_service: false,
                        args: vec![CallArg::borrow(expr)],
                        try_q: false,
                    },
                }],
                Expr::HashMix(Box::new(h01), Box::new(h23)),
            )))
        }
        Ty::Array(inner, len) => {
            if let Expr::Place(p) = expr {
                let mut acc = Expr::Lit(Literal::U64(*len as u64));
                for i in 0..*len {
                    let elem = Expr::Place(p.clone().index(Expr::Lit(Literal::U64(i as u64))));
                    let eh = hash_value_expr(elem, inner, tt, tmp_id);
                    acc = Expr::HashMix(Box::new(acc), Box::new(eh));
                }
                acc
            } else {
                let arr_name = format!("_ar{}", *tmp_id);
                *tmp_id += 1;
                let p = Place::var(arr_name.clone());
                let mut acc = Expr::Lit(Literal::U64(*len as u64));
                for i in 0..*len {
                    let elem = Expr::Place(p.clone().index(Expr::Lit(Literal::U64(i as u64))));
                    let eh = hash_value_expr(elem, inner, tt, tmp_id);
                    acc = Expr::HashMix(Box::new(acc), Box::new(eh));
                }
                Expr::BlockExpr(Box::new(Block::with_tail(
                    vec![Stmt::Let {
                        name: arr_name,
                        ty: ty.clone(),
                        init: expr,
                    }],
                    acc,
                )))
            }
        }
        Ty::Tuple(elems) => {
            if elems.is_empty() {
                return Expr::Lit(Literal::U64(0));
            }
            if let Expr::Place(p) = expr {
                let mut acc = Expr::Lit(Literal::U64(elems.len() as u64));
                for (i, elem_ty) in elems.iter().enumerate() {
                    let elem = Expr::Place(p.clone().tuple_idx(i));
                    let eh = hash_value_expr(elem, elem_ty, tt, tmp_id);
                    acc = Expr::HashMix(Box::new(acc), Box::new(eh));
                }
                acc
            } else {
                let tup_name = format!("_tp{}", *tmp_id);
                *tmp_id += 1;
                let p = Place::var(tup_name.clone());
                let mut acc = Expr::Lit(Literal::U64(elems.len() as u64));
                for (i, elem_ty) in elems.iter().enumerate() {
                    let elem = Expr::Place(p.clone().tuple_idx(i));
                    let eh = hash_value_expr(elem, elem_ty, tt, tmp_id);
                    acc = Expr::HashMix(Box::new(acc), Box::new(eh));
                }
                Expr::BlockExpr(Box::new(Block::with_tail(
                    vec![Stmt::Let {
                        name: tup_name,
                        ty: ty.clone(),
                        init: expr,
                    }],
                    acc,
                )))
            }
        }
        Ty::Option(inner) => {
            let acc_name = format!("_oh{}", *tmp_id);
            let bind_name = format!("_ov{}", *tmp_id);
            *tmp_id += 1;
            let some_h = hash_value_expr(
                Expr::Place(Place::var(bind_name.clone())),
                inner,
                tt,
                tmp_id,
            );
            Expr::BlockExpr(Box::new(Block::with_tail(
                vec![
                    Stmt::Let {
                        name: acc_name.clone(),
                        ty: Ty::u64(),
                        init: Expr::Lit(Literal::U64(0x9e3779b9u64)),
                    },
                    Stmt::Match {
                        scrutinee: expr,
                        arms: vec![
                            MatchArm {
                                pat: Pattern::OptionSome(bind_name),
                                guard: None,
                                body: Block::from_stmts(vec![Stmt::Assign {
                                    place: Place::var(acc_name.clone()),
                                    op: bs_ast::AssignOp::Assign,
                                    value: some_h,
                                }]),
                            },
                            MatchArm {
                                pat: Pattern::OptionNone,
                                guard: None,
                                body: Block::from_stmts(vec![Stmt::Assign {
                                    place: Place::var(acc_name.clone()),
                                    op: bs_ast::AssignOp::Assign,
                                    value: Expr::Lit(Literal::U64(0x517cc1b7u64)),
                                }]),
                            },
                        ],
                    },
                ],
                Expr::Place(Place::var(acc_name)),
            )))
        }
        Ty::Vec(inner) => match inner.as_ref() {
            Ty::Prim(PrimTy::U64) => Expr::BuiltinCall {
                path: "bs_hash_u64s".into(),
                is_service: false,
                args: vec![CallArg::borrow(expr)],
                try_q: false,
            },
            Ty::Prim(PrimTy::Str) => Expr::BuiltinCall {
                path: "bs_hash_strs".into(),
                is_service: false,
                args: vec![CallArg::borrow(expr)],
                try_q: false,
            },
            _ => Expr::MethodCall {
                receiver: Box::new(expr),
                method: "len".into(),
                args: vec![],
                try_q: false,
            },
        },
        Ty::Slice(inner) => match inner.as_ref() {
            Ty::Prim(PrimTy::U64) => Expr::BuiltinCall {
                path: "bs_hash_u64s".into(),
                is_service: false,
                args: vec![CallArg::borrow(expr)],
                try_q: false,
            },
            Ty::Prim(PrimTy::Str) => Expr::BuiltinCall {
                path: "bs_hash_strs".into(),
                is_service: false,
                args: vec![CallArg::borrow(expr)],
                try_q: false,
            },
            _ => Expr::MethodCall {
                receiver: Box::new(expr),
                method: "len".into(),
                args: vec![],
                try_q: false,
            },
        },
        Ty::View(inner) => match inner.as_ref() {
            Ty::Prim(PrimTy::Str) => Expr::BuiltinCall {
                path: "bs_hash_view".into(),
                is_service: false,
                args: vec![CallArg::borrow(expr)],
                try_q: false,
            },
            Ty::Struct(sid) => {
                if let Expr::Place(p) = expr {
                    hash_struct_view_fields(&p, *sid, tt, tmp_id)
                } else {
                    Expr::Lit(Literal::U64(0x27d4eb2fu64))
                }
            }
            Ty::GenericStruct(sid, args) => {
                if let Expr::Place(p) = expr {
                    hash_generic_struct_view_fields(&p, *sid, args, tt, tmp_id)
                } else {
                    Expr::Lit(Literal::U64(0x31415926u64))
                }
            }
            _ => Expr::Lit(Literal::U64(0x165667b1u64)),
        },
        Ty::Box(inner) => {
            let vname = format!("_bv{}", *tmp_id);
            *tmp_id += 1;
            let view_ty = Ty::View(inner.clone());
            let vh = hash_value_expr(Expr::Place(Place::var(vname.clone())), &view_ty, tt, tmp_id);
            Expr::BlockExpr(Box::new(Block::with_tail(
                vec![Stmt::Let {
                    name: vname,
                    ty: view_ty,
                    init: Expr::MethodCall {
                        receiver: Box::new(expr),
                        method: "view".into(),
                        args: vec![],
                        try_q: false,
                    },
                }],
                vh,
            )))
        }
        Ty::Struct(sid) => {
            let sdef = &tt.structs[*sid];
            if let Expr::Place(p) = expr {
                let mut acc = Expr::Lit(Literal::U64((*sid as u64).wrapping_add(11)));
                for f in &sdef.fields {
                    let fh = hash_value_expr(
                        Expr::Place(p.clone().field(f.name.clone())),
                        &f.ty,
                        tt,
                        tmp_id,
                    );
                    acc = Expr::HashMix(Box::new(acc), Box::new(fh));
                }
                acc
            } else {
                let st_name = format!("_st{}", *tmp_id);
                *tmp_id += 1;
                let p = Place::var(st_name.clone());
                let mut acc = Expr::Lit(Literal::U64((*sid as u64).wrapping_add(11)));
                for f in &sdef.fields {
                    let fh = hash_value_expr(
                        Expr::Place(p.clone().field(f.name.clone())),
                        &f.ty,
                        tt,
                        tmp_id,
                    );
                    acc = Expr::HashMix(Box::new(acc), Box::new(fh));
                }
                Expr::BlockExpr(Box::new(Block::with_tail(
                    vec![Stmt::Let {
                        name: st_name,
                        ty: ty.clone(),
                        init: expr,
                    }],
                    acc,
                )))
            }
        }
        Ty::GenericStruct(sid, args) => {
            let sdef = &tt.structs[*sid];
            if let Expr::Place(p) = expr {
                let mut acc = Expr::Lit(Literal::U64((*sid as u64).wrapping_add(101)));
                for f in &sdef.fields {
                    let conc_ty = subst_ty(&f.ty, &sdef.type_params, args);
                    let fh = hash_value_expr(
                        Expr::Place(p.clone().field(f.name.clone())),
                        &conc_ty,
                        tt,
                        tmp_id,
                    );
                    acc = Expr::HashMix(Box::new(acc), Box::new(fh));
                }
                acc
            } else {
                let st_name = format!("_gs{}", *tmp_id);
                *tmp_id += 1;
                let p = Place::var(st_name.clone());
                let mut acc = Expr::Lit(Literal::U64((*sid as u64).wrapping_add(101)));
                for f in &sdef.fields {
                    let conc_ty = subst_ty(&f.ty, &sdef.type_params, args);
                    let fh = hash_value_expr(
                        Expr::Place(p.clone().field(f.name.clone())),
                        &conc_ty,
                        tt,
                        tmp_id,
                    );
                    acc = Expr::HashMix(Box::new(acc), Box::new(fh));
                }
                Expr::BlockExpr(Box::new(Block::with_tail(
                    vec![Stmt::Let {
                        name: st_name,
                        ty: ty.clone(),
                        init: expr,
                    }],
                    acc,
                )))
            }
        }
        Ty::Enum(eid) => {
            let edef = &tt.enums[*eid];
            let acc_name = format!("_eh{}", *tmp_id);
            *tmp_id += 1;
            let mut arms = Vec::with_capacity(edef.variants.len());
            for (vi, v) in edef.variants.iter().enumerate() {
                let mut bindings = Vec::new();
                let mut arm_h =
                    Expr::Lit(Literal::U64((vi as u64).wrapping_add(1).wrapping_mul(37)));
                for f in &v.fields {
                    let bname = format!("_eb{}", *tmp_id);
                    *tmp_id += 1;
                    bindings.push((f.name.clone(), bname.clone()));
                    let fh = hash_value_expr(Expr::Place(Place::var(bname)), &f.ty, tt, tmp_id);
                    arm_h = Expr::HashMix(Box::new(arm_h), Box::new(fh));
                }
                arms.push(MatchArm {
                    pat: Pattern::EnumVariant {
                        enum_id: *eid,
                        variant: v.name.clone(),
                        bindings,
                    },
                    guard: None,
                    body: Block::from_stmts(vec![Stmt::Assign {
                        place: Place::var(acc_name.clone()),
                        op: bs_ast::AssignOp::Assign,
                        value: arm_h,
                    }]),
                });
            }
            Expr::BlockExpr(Box::new(Block::with_tail(
                vec![
                    Stmt::Let {
                        name: acc_name.clone(),
                        ty: Ty::u64(),
                        init: Expr::Lit(Literal::U64(0)),
                    },
                    Stmt::Match {
                        scrutinee: expr,
                        arms,
                    },
                ],
                Expr::Place(Place::var(acc_name)),
            )))
        }
        Ty::GenericEnum(eid, args) => {
            let edef = &tt.enums[*eid];
            let acc_name = format!("_gh{}", *tmp_id);
            *tmp_id += 1;
            let mut arms = Vec::with_capacity(edef.variants.len());
            for (vi, v) in edef.variants.iter().enumerate() {
                let mut bindings = Vec::new();
                let mut arm_h =
                    Expr::Lit(Literal::U64((vi as u64).wrapping_add(1).wrapping_mul(53)));
                for f in &v.fields {
                    let bname = format!("_gb{}", *tmp_id);
                    *tmp_id += 1;
                    bindings.push((f.name.clone(), bname.clone()));
                    let conc_ty = subst_ty(&f.ty, &edef.type_params, args);
                    let fh = hash_value_expr(Expr::Place(Place::var(bname)), &conc_ty, tt, tmp_id);
                    arm_h = Expr::HashMix(Box::new(arm_h), Box::new(fh));
                }
                arms.push(MatchArm {
                    pat: Pattern::LeadingDotVariant {
                        variant: v.name.clone(),
                        bindings,
                    },
                    guard: None,
                    body: Block::from_stmts(vec![Stmt::Assign {
                        place: Place::var(acc_name.clone()),
                        op: bs_ast::AssignOp::Assign,
                        value: arm_h,
                    }]),
                });
            }
            Expr::BlockExpr(Box::new(Block::with_tail(
                vec![
                    Stmt::Let {
                        name: acc_name.clone(),
                        ty: Ty::u64(),
                        init: Expr::Lit(Literal::U64(0)),
                    },
                    Stmt::Match {
                        scrutinee: expr,
                        arms,
                    },
                ],
                Expr::Place(Place::var(acc_name)),
            )))
        }
        _ => Expr::Lit(Literal::U64(0)),
    }
}

/// Hash scalar/Copy fields through a `view Struct` without violating Rule 3 (no trait calls on views).
fn hash_struct_view_fields(p: &Place, sid: StructId, tt: &TypeTable, tmp_id: &mut usize) -> Expr {
    let sdef = &tt.structs[sid];
    let mut acc = Expr::Lit(Literal::U64((sid as u64).wrapping_add(29)));
    for f in &sdef.fields {
        let fplace = p.clone().field(f.name.clone());
        let fh = match &f.ty {
            Ty::Prim(PrimTy::Str) => Expr::MethodCall {
                receiver: Box::new(Expr::Place(fplace)),
                method: "len".into(),
                args: vec![],
                try_q: false,
            },
            Ty::Prim(prim) if prim.is_int() || prim.is_float() || matches!(prim, PrimTy::Bool) => {
                hash_value_expr(Expr::Place(fplace), &f.ty, tt, tmp_id)
            }
            Ty::Refined(_) => safe_cast_int(Expr::Place(fplace), &f.ty, PrimTy::U64, tt, tmp_id),
            _ => continue,
        };
        acc = Expr::HashMix(Box::new(acc), Box::new(fh));
    }
    acc
}

/// Hash scalar fields through a `view GenS<...>` without calling trait methods on views (Rule 3).
fn hash_generic_struct_view_fields(
    p: &Place,
    sid: StructId,
    args: &[Ty],
    tt: &TypeTable,
    tmp_id: &mut usize,
) -> Expr {
    let sdef = &tt.structs[sid];
    let mut acc = Expr::Lit(Literal::U64((sid as u64).wrapping_add(73)));
    for f in &sdef.fields {
        let conc_ty = subst_ty(&f.ty, &sdef.type_params, args);
        let fplace = p.clone().field(f.name.clone());
        let fh = match &conc_ty {
            Ty::Prim(PrimTy::Str) => Expr::MethodCall {
                receiver: Box::new(Expr::Place(fplace)),
                method: "len".into(),
                args: vec![],
                try_q: false,
            },
            Ty::Prim(prim) if prim.is_int() || prim.is_float() || matches!(prim, PrimTy::Bool) => {
                hash_value_expr(Expr::Place(fplace), &conc_ty, tt, tmp_id)
            }
            _ => continue,
        };
        acc = Expr::HashMix(Box::new(acc), Box::new(fh));
    }
    acc
}

/// Synthesize a completely random `TypeGraph` for `(cfg, rng)` with zero fixed skeleton.
pub fn synthesize_type_graph(cfg: &SynthConfig, rng: &mut ChaCha8Rng) -> TypeGraph {
    let mut tt = TypeTable::default();
    let mut refined_meta = Vec::new();
    let mut concrete_structs = Vec::new();
    let mut generic_structs = Vec::new();
    let mut concrete_enums = Vec::new();
    let mut tmp_id = 0usize;

    // 1. Random 0..=3 refined types with randomized base types and predicate shapes.
    let refined_bases = [
        PrimTy::U64,
        PrimTy::I32,
        PrimTy::U16,
        PrimTy::U32,
        PrimTy::I16,
        PrimTy::U8,
    ];
    for k in 0..cfg.num_refined {
        let base_ty = refined_bases[rng.gen_range(0..refined_bases.len())];
        let name = format!("R{k}");
        let (pred, valid_iv, fallback) = if base_ty.is_unsigned() {
            let max_cap: i128 = match base_ty {
                PrimTy::U8 => 120,
                PrimTy::U16 => 4000,
                _ => 10_000,
            };
            if rng.gen_bool(0.55) {
                // Upper-bound predicate: `self < hi`
                let hi = rng.gen_range(4..=max_cap.min(256));
                let pred = Expr::Binary(
                    BinOp::Lt,
                    Box::new(Expr::Place(Place::var("self"))),
                    Box::new(Expr::Lit(int_lit(base_ty, hi))),
                );
                let fb = rng.gen_range(0..hi);
                (pred, Interval::new(0, hi - 1), int_lit(base_ty, fb))
            } else {
                // Positive bounded range: `self >= lo && self <= hi`
                let lo = rng.gen_range(1..=8);
                let hi = rng.gen_range((lo + 3)..=(lo + 64).min(max_cap));
                let pred = Expr::Binary(
                    BinOp::LogAnd,
                    Box::new(Expr::Binary(
                        BinOp::Ge,
                        Box::new(Expr::Place(Place::var("self"))),
                        Box::new(Expr::Lit(int_lit(base_ty, lo))),
                    )),
                    Box::new(Expr::Binary(
                        BinOp::Le,
                        Box::new(Expr::Place(Place::var("self"))),
                        Box::new(Expr::Lit(int_lit(base_ty, hi))),
                    )),
                );
                let fb = rng.gen_range(lo..=hi);
                (pred, Interval::new(lo, hi), int_lit(base_ty, fb))
            }
        } else {
            // Signed bounded range: `self >= lo && self <= hi`
            let lo = -rng.gen_range(4..=64);
            let hi = rng.gen_range(4..=64);
            let pred = Expr::Binary(
                BinOp::LogAnd,
                Box::new(Expr::Binary(
                    BinOp::Ge,
                    Box::new(Expr::Place(Place::var("self"))),
                    Box::new(Expr::Lit(int_lit(base_ty, lo))),
                )),
                Box::new(Expr::Binary(
                    BinOp::Le,
                    Box::new(Expr::Place(Place::var("self"))),
                    Box::new(Expr::Lit(int_lit(base_ty, hi))),
                )),
            );
            let fb = rng.gen_range(lo..=hi);
            (pred, Interval::new(lo, hi), int_lit(base_ty, fb))
        };
        let id = tt.add_refined(RefinedDef {
            id: 0,
            name: name.clone(),
            is_pub: false,
            base_ty,
            pred,
        });
        refined_meta.push(RefinedMeta {
            id,
            name,
            base_ty,
            valid_iv,
            fallback,
        });
    }

    // 2. Random concrete structs (1..=4).
    for k in 0..cfg.num_concrete_structs {
        let name = format!("S{k}");
        // First struct is Copy+const-safe when const parity is enabled; otherwise completely random flavor!
        let want_const_safe = k == 0 && cfg.emit_const_parity;
        // Second struct (when >= 2) often has `str` + int for `view str` + disjoint sibling mutation!
        let want_str_sibling = k == 1 && rng.gen_bool(0.85);

        let allow_affine = !want_const_safe && (want_str_sibling || rng.gen_bool(0.55));
        let allow_float_or_simd = !want_const_safe && rng.gen_bool(0.55);

        let n_fields = rng.gen_range(2..=5);
        let mut fields = Vec::with_capacity(n_fields);
        let mut has_str = false;
        let mut has_int = false;

        for fi in 0..n_fields {
            let fname = format!("f{fi}");
            let ty = if want_str_sibling && !has_str && fi == 0 {
                has_str = true;
                Ty::Prim(PrimTy::Str)
            } else if want_str_sibling && !has_int && fi == 1 {
                has_int = true;
                Ty::Prim(if rng.gen_bool(0.6) {
                    PrimTy::U64
                } else {
                    PrimTy::I32
                })
            } else {
                sample_struct_field_ty(
                    &tt,
                    &refined_meta,
                    &concrete_structs,
                    allow_affine,
                    allow_float_or_simd,
                    want_const_safe,
                    rng,
                )
            };
            if matches!(ty, Ty::Prim(PrimTy::Str)) {
                has_str = true;
            }
            if ty.is_int() {
                has_int = true;
            }
            fields.push(FieldDef {
                name: fname,
                ty,
                is_pub: true,
                default_expr: None,
            });
        }

        let all_copy = fields.iter().all(|f| ty_supports_copy(&tt, &f.ty));
        let all_eq = fields.iter().all(|f| ty_supports_eq(&tt, &f.ty));
        let derive_copy = all_copy && (want_const_safe || rng.gen_bool(0.80));
        // Rule 5: strictly forbid derive_eq if any field is non-Eq!
        let derive_eq = all_eq && rng.gen_bool(0.75);
        let repr_c = rng.gen_bool(0.35);
        let align = match rng.gen_range(0..10) {
            0..=1 => Some(16),
            2 => Some(32),
            3 => Some(64),
            _ => None,
        };

        let sid = tt.add_struct(StructDef {
            id: 0,
            name,
            is_pub: false,
            type_params: vec![],
            repr_c,
            align,
            derive_copy,
            derive_eq,
            derive_show: false,
            fields,
        });
        concrete_structs.push(sid);
    }

    // 3. Random generic structs (1..=2): `GenS0<T>` and optionally `GenS1<A, B>`.
    for gk in 0..cfg.num_generic_structs {
        let is_two_param = gk == 1 && rng.gen_bool(0.75);
        let (name, type_params, mut fields) = if is_two_param {
            (
                format!("GenS{gk}"),
                vec!["A".to_string(), "B".to_string()],
                vec![
                    FieldDef {
                        name: "first".into(),
                        ty: Ty::TypeParam("A".into()),
                        is_pub: true,
                        default_expr: None,
                    },
                    FieldDef {
                        name: "second".into(),
                        ty: Ty::TypeParam("B".into()),
                        is_pub: true,
                        default_expr: None,
                    },
                    FieldDef {
                        name: "tag".into(),
                        ty: Ty::u64(),
                        is_pub: true,
                        default_expr: None,
                    },
                ],
            )
        } else {
            (
                format!("GenS{gk}"),
                vec!["T".to_string()],
                vec![
                    FieldDef {
                        name: "val".into(),
                        ty: Ty::TypeParam("T".into()),
                        is_pub: true,
                        default_expr: None,
                    },
                    FieldDef {
                        name: "tag".into(),
                        ty: Ty::u64(),
                        is_pub: true,
                        default_expr: None,
                    },
                ],
            )
        };

        // Add 0..=2 extra randomized concrete scalar fields to avoid any fixed layout!
        let extra_cnt = rng.gen_range(0..=2);
        for ei in 0..extra_cnt {
            let ety = match rng.gen_range(0..6) {
                0 => Ty::Prim(PrimTy::I32),
                1 => Ty::Prim(PrimTy::U16),
                2 => Ty::Prim(PrimTy::Bool),
                3 => Ty::Prim(PrimTy::I64),
                4 => Ty::Array(Box::new(Ty::Prim(PrimTy::I32)), 2),
                _ => Ty::Prim(PrimTy::U32),
            };
            fields.push(FieldDef {
                name: format!("x{ei}"),
                ty: ety,
                is_pub: true,
                default_expr: None,
            });
        }

        let align = match rng.gen_range(0..6) {
            0..=1 => Some(16),
            2 => Some(32),
            3 => Some(64),
            _ => None,
        };

        let sid = tt.add_struct(StructDef {
            id: 0,
            name,
            is_pub: false,
            type_params,
            repr_c: false,
            align,
            derive_copy: false,
            derive_eq: false,
            derive_show: false,
            fields,
        });
        generic_structs.push(sid);
    }

    // 4. Random concrete value enums (1..=2) with unit + small + wide (>24B sret!) variants.
    for ek in 0..cfg.num_concrete_enums {
        let name = format!("E{ek}");
        let mut variants = Vec::new();

        // Unit variant
        if rng.gen_bool(0.85) {
            variants.push(VariantDef {
                name: "Unit".into(),
                fields: vec![],
            });
        }

        // Small scalar payload variant (1..=2 fields)
        let small_n = rng.gen_range(1..=2);
        let mut small_fields = Vec::with_capacity(small_n);
        for si in 0..small_n {
            let p = ALL_INT_TYS[rng.gen_range(0..ALL_INT_TYS.len())];
            small_fields.push(FieldDef {
                name: format!("s{si}"),
                ty: Ty::Prim(p),
                is_pub: true,
                default_expr: None,
            });
        }
        variants.push(VariantDef {
            name: "Small".into(),
            fields: small_fields,
        });

        // Wide (>24B sret) payload variant
        let wide_fields = match rng.gen_range(0..3) {
            0 => vec![
                FieldDef {
                    name: "w0".into(),
                    ty: Ty::u64(),
                    is_pub: true,
                    default_expr: None,
                },
                FieldDef {
                    name: "w1".into(),
                    ty: Ty::i64(),
                    is_pub: true,
                    default_expr: None,
                },
                FieldDef {
                    name: "w2".into(),
                    ty: Ty::u64(),
                    is_pub: true,
                    default_expr: None,
                },
                FieldDef {
                    name: "w3".into(),
                    ty: Ty::u64(),
                    is_pub: true,
                    default_expr: None,
                },
            ],
            1 => vec![
                FieldDef {
                    name: "buf".into(),
                    ty: Ty::Array(Box::new(Ty::u64()), 4),
                    is_pub: true,
                    default_expr: None,
                },
                FieldDef {
                    name: "flag".into(),
                    ty: Ty::bool(),
                    is_pub: true,
                    default_expr: None,
                },
            ],
            _ => vec![
                FieldDef {
                    name: "label".into(),
                    ty: Ty::str_ty(),
                    is_pub: true,
                    default_expr: None,
                },
                FieldDef {
                    name: "a".into(),
                    ty: Ty::u64(),
                    is_pub: true,
                    default_expr: None,
                },
                FieldDef {
                    name: "b".into(),
                    ty: Ty::i64(),
                    is_pub: true,
                    default_expr: None,
                },
            ],
        };
        variants.push(VariantDef {
            name: "Wide".into(),
            fields: wide_fields,
        });

        // Optional 4th variant mixing float/simd/struct for extra diversity
        if rng.gen_bool(0.45) {
            let extra_ty = match rng.gen_range(0..3) {
                0 => Ty::Prim(PrimTy::F64),
                1 => Ty::Simd(PrimTy::I32, 4),
                _ => Ty::Struct(concrete_structs[rng.gen_range(0..concrete_structs.len())]),
            };
            variants.push(VariantDef {
                name: "Extra".into(),
                fields: vec![FieldDef {
                    name: "payload".into(),
                    ty: extra_ty,
                    is_pub: true,
                    default_expr: None,
                }],
            });
        }

        let all_copy = variants
            .iter()
            .all(|v| v.fields.iter().all(|f| ty_supports_copy(&tt, &f.ty)));
        let all_eq = variants
            .iter()
            .all(|v| v.fields.iter().all(|f| ty_supports_eq(&tt, &f.ty)));
        let derive_copy = all_copy && rng.gen_bool(0.80);
        let derive_eq = all_eq && rng.gen_bool(0.75);

        let eid = tt.add_enum(EnumDef {
            id: 0,
            name,
            is_pub: false,
            type_params: vec![],
            is_error: false,
            derive_copy,
            derive_eq,
            derive_show: false,
            variants,
        });
        concrete_enums.push(eid);
    }

    // 5. Optional non-nullable generic enum `GenE0<A, B>` (all variants carry payloads, for `view E`).
    let generic_enum = if cfg.emit_generic_enum {
        let mut variants = vec![
            VariantDef {
                name: "Left".into(),
                fields: vec![
                    FieldDef {
                        name: "item".into(),
                        ty: Ty::TypeParam("A".into()),
                        is_pub: true,
                        default_expr: None,
                    },
                    FieldDef {
                        name: "weight".into(),
                        ty: Ty::u64(),
                        is_pub: true,
                        default_expr: None,
                    },
                ],
            },
            VariantDef {
                name: "Right".into(),
                fields: vec![
                    FieldDef {
                        name: "label".into(),
                        ty: Ty::TypeParam("B".into()),
                        is_pub: true,
                        default_expr: None,
                    },
                    FieldDef {
                        name: "score".into(),
                        ty: Ty::u64(),
                        is_pub: true,
                        default_expr: None,
                    },
                ],
            },
        ];
        if rng.gen_bool(0.50) {
            variants.push(VariantDef {
                name: "Both".into(),
                fields: vec![
                    FieldDef {
                        name: "a".into(),
                        ty: Ty::TypeParam("A".into()),
                        is_pub: true,
                        default_expr: None,
                    },
                    FieldDef {
                        name: "b".into(),
                        ty: Ty::TypeParam("B".into()),
                        is_pub: true,
                        default_expr: None,
                    },
                    FieldDef {
                        name: "code".into(),
                        ty: Ty::Prim(PrimTy::I32),
                        is_pub: true,
                        default_expr: None,
                    },
                ],
            });
        }
        let eid = tt.add_enum(EnumDef {
            id: 0,
            name: "GenE0".into(),
            is_pub: false,
            type_params: vec!["A".into(), "B".into()],
            is_error: false,
            derive_copy: false,
            derive_eq: false,
            derive_show: false,
            variants,
        });
        Some(eid)
    } else {
        None
    };

    // 6. Optional error enum (`is_error: true`, Copy + Eq so `fails { Err0 }` always satisfies Discard).
    let error_enum = if cfg.emit_error_enum {
        let mut variants = vec![
            VariantDef {
                name: "Bad".into(),
                fields: vec![FieldDef {
                    name: "code".into(),
                    ty: Ty::u64(),
                    is_pub: true,
                    default_expr: None,
                }],
            },
            VariantDef {
                name: "Range".into(),
                fields: vec![FieldDef {
                    name: "delta".into(),
                    ty: Ty::Prim(PrimTy::I32),
                    is_pub: true,
                    default_expr: None,
                }],
            },
        ];
        if rng.gen_bool(0.60) {
            variants.push(VariantDef {
                name: "Empty".into(),
                fields: vec![],
            });
        }
        let eid = tt.add_enum(EnumDef {
            id: 0,
            name: "Err0".into(),
            is_pub: false,
            type_params: vec![],
            is_error: true,
            derive_copy: true,
            derive_eq: true,
            derive_show: false,
            variants,
        });
        Some(eid)
    } else {
        None
    };

    // 7. Random 1..=2 user traits + concrete impls (u64, str, selected concrete structs)
    //    + blanket generic impls for generic structs!
    let mut traits = Vec::new();
    for tk in 0..cfg.num_traits {
        let name = format!("Trait{tk}");
        // Distinct method names across traits prevent ambiguity when a type implements both.
        let (score_method, tag_method) = if tk == 0 {
            ("score".to_string(), "kind_tag".to_string())
        } else {
            (format!("score_{tk}"), format!("kind_tag_{tk}"))
        };
        let tid = tt.add_trait(TraitDef {
            id: 0,
            name: name.clone(),
            is_pub: false,
            type_params: vec![],
            methods: vec![
                TraitMethodDef {
                    name: score_method.clone(),
                    params: vec![Param {
                        name: "s".into(),
                        ty: Ty::TypeParam("Self".into()),
                        mode: ParamMode::Borrow,
                    }],
                    ret_ty: Ty::u64(),
                    default_body: None,
                },
                TraitMethodDef {
                    name: tag_method.clone(),
                    params: vec![],
                    ret_ty: Ty::u64(),
                    default_body: None,
                },
            ],
        });

        let salt_u64 = rng.gen_range(1u64..10_000u64);
        let tag_u64 = rng.gen_range(1u64..99u64) + (tk as u64) * 100;
        tt.add_impl(ImplDef {
            type_params: vec![],
            trait_name: name.clone(),
            target_ty: Ty::u64(),
            methods: vec![
                ImplMethodDef {
                    name: score_method.clone(),
                    params: vec![Param {
                        name: "s".into(),
                        ty: Ty::u64(),
                        mode: ParamMode::Borrow,
                    }],
                    ret_ty: Ty::u64(),
                    body: Block::with_tail(
                        vec![],
                        Expr::HashMix(
                            Box::new(Expr::Place(Place::var("s"))),
                            Box::new(Expr::Lit(Literal::U64(salt_u64))),
                        ),
                    ),
                },
                ImplMethodDef {
                    name: tag_method.clone(),
                    params: vec![],
                    ret_ty: Ty::u64(),
                    body: Block::with_tail(vec![], Expr::Lit(Literal::U64(tag_u64))),
                },
            ],
        });

        let salt_str = rng.gen_range(1u64..10_000u64);
        let tag_str = rng.gen_range(100u64..199u64) + (tk as u64) * 100;
        tt.add_impl(ImplDef {
            type_params: vec![],
            trait_name: name.clone(),
            target_ty: Ty::str_ty(),
            methods: vec![
                ImplMethodDef {
                    name: score_method.clone(),
                    params: vec![Param {
                        name: "s".into(),
                        ty: Ty::str_ty(),
                        mode: ParamMode::Borrow,
                    }],
                    ret_ty: Ty::u64(),
                    body: Block::with_tail(
                        vec![],
                        Expr::HashMix(
                            Box::new(Expr::BuiltinCall {
                                path: "bs_hash_str".into(),
                                is_service: false,
                                args: vec![CallArg::borrow(Expr::Place(Place::var("s")))],
                                try_q: false,
                            }),
                            Box::new(Expr::Lit(Literal::U64(salt_str))),
                        ),
                    ),
                },
                ImplMethodDef {
                    name: tag_method.clone(),
                    params: vec![],
                    ret_ty: Ty::u64(),
                    body: Block::with_tail(vec![], Expr::Lit(Literal::U64(tag_str))),
                },
            ],
        });

        // Implement trait for a random non-empty subset of concrete structs.
        let mut impl_structs = Vec::new();
        for (idx, &sid) in concrete_structs.iter().enumerate() {
            if idx == 0 || rng.gen_bool(0.70) {
                let body_expr = hash_value_expr(
                    Expr::Place(Place::var("s")),
                    &Ty::Struct(sid),
                    &tt,
                    &mut tmp_id,
                );
                let tag_s = rng.gen_range(200u64..999u64) + (sid as u64) * 13 + (tk as u64) * 1000;
                tt.add_impl(ImplDef {
                    type_params: vec![],
                    trait_name: name.clone(),
                    target_ty: Ty::Struct(sid),
                    methods: vec![
                        ImplMethodDef {
                            name: score_method.clone(),
                            params: vec![Param {
                                name: "s".into(),
                                ty: Ty::Struct(sid),
                                mode: ParamMode::Borrow,
                            }],
                            ret_ty: Ty::u64(),
                            body: Block::with_tail(vec![], body_expr),
                        },
                        ImplMethodDef {
                            name: tag_method.clone(),
                            params: vec![],
                            ret_ty: Ty::u64(),
                            body: Block::with_tail(vec![], Expr::Lit(Literal::U64(tag_s))),
                        },
                    ],
                });
                impl_structs.push(sid);
            }
        }

        // Blanket generic impls: `impl<T: Trait_k> Trait_k for GenS_j<T>` (and `<A: Trait_k, B: Trait_k>`).
        let mut blanket_structs = Vec::new();
        for &gsid in &generic_structs {
            let gs = tt.structs[gsid].clone();
            let tps: Vec<(String, Vec<String>)> = gs
                .type_params
                .iter()
                .map(|tp| (tp.clone(), vec![name.clone()]))
                .collect();
            let target_args: Vec<Ty> = gs
                .type_params
                .iter()
                .map(|tp| Ty::TypeParam(tp.clone()))
                .collect();
            let target_ty = Ty::GenericStruct(gsid, target_args);

            let mut score_acc = Expr::Place(Place::var("s").field("tag"));
            let mut tag_acc = Expr::Lit(Literal::U64(rng.gen_range(10u64..90u64)));
            for f in &gs.fields {
                if let Ty::TypeParam(tp) = &f.ty {
                    let call_score = Expr::MethodCall {
                        receiver: Box::new(Expr::Place(Place::var("s").field(f.name.clone()))),
                        method: score_method.clone(),
                        args: vec![],
                        try_q: false,
                    };
                    score_acc = Expr::HashMix(Box::new(score_acc), Box::new(call_score));
                    let call_tag = Expr::AssocCall {
                        ty: Ty::TypeParam(tp.clone()),
                        method: tag_method.clone(),
                        type_args: vec![],
                        args: vec![],
                        try_q: false,
                    };
                    tag_acc = Expr::HashMix(Box::new(tag_acc), Box::new(call_tag));
                }
            }

            tt.add_impl(ImplDef {
                type_params: tps,
                trait_name: name.clone(),
                target_ty: target_ty.clone(),
                methods: vec![
                    ImplMethodDef {
                        name: score_method.clone(),
                        params: vec![Param {
                            name: "s".into(),
                            ty: target_ty,
                            mode: ParamMode::Borrow,
                        }],
                        ret_ty: Ty::u64(),
                        body: Block::with_tail(vec![], score_acc),
                    },
                    ImplMethodDef {
                        name: tag_method.clone(),
                        params: vec![],
                        ret_ty: Ty::u64(),
                        body: Block::with_tail(vec![], tag_acc),
                    },
                ],
            });
            blanket_structs.push(gsid);
        }

        traits.push(TraitMeta {
            id: tid,
            name,
            score_method,
            tag_method,
            impl_structs,
            blanket_structs,
        });
    }

    // 8. Random 0..=1 local service + default layer + delegating wrapper layer (`..`).
    let service = if cfg.emit_service {
        let svc_name = "Svc0".to_string();
        let def_layer = "Svc0_Def".to_string();
        let wrap_layer = "Svc0_Wrap".to_string();
        let num_ops = rng.gen_range(2..=3);
        let mut ops = Vec::with_capacity(num_ops);
        let mut def_ops = Vec::with_capacity(num_ops);
        let mut wrap_ops = Vec::new();
        // Override at least 1 op and strictly fewer than `num_ops` so `..` genuinely delegates!
        let override_count = rng.gen_range(1..num_ops);

        for oi in 0..num_ops {
            let op_name = format!("op{oi}");
            let two_params = rng.gen_bool(0.50);
            let params = if two_params {
                vec![("a".into(), Ty::u64()), ("b".into(), Ty::Prim(PrimTy::I32))]
            } else {
                vec![("a".into(), Ty::u64())]
            };
            ops.push(ServiceOp {
                name: op_name.clone(),
                params: params.clone(),
                ret_ty: Ty::u64(),
            });

            let c_def = rng.gen_range(1u64..1000u64);
            let def_body_expr = if two_params {
                Expr::HashMix(
                    Box::new(Expr::HashMix(
                        Box::new(Expr::Place(Place::var("a"))),
                        Box::new(Expr::Cast {
                            expr: Box::new(Expr::Place(Place::var("b"))),
                            target: PrimTy::U64,
                        }),
                    )),
                    Box::new(Expr::Lit(Literal::U64(c_def))),
                )
            } else {
                Expr::HashMix(
                    Box::new(Expr::Place(Place::var("a"))),
                    Box::new(Expr::Lit(Literal::U64(c_def))),
                )
            };
            def_ops.push(LayerOp {
                name: op_name.clone(),
                params: params.clone(),
                ret_ty: Ty::u64(),
                body: Block::with_tail(vec![], def_body_expr),
            });

            if oi < override_count {
                let c_wrap = rng.gen_range(1001u64..9999u64);
                let fwd_args: Vec<CallArg> = params
                    .iter()
                    .map(|(pn, _)| CallArg::borrow(Expr::Place(Place::var(pn.clone()))))
                    .collect();
                let outer_call = Expr::BuiltinCall {
                    path: format!("{svc_name}.{op_name}"),
                    is_service: true,
                    args: fwd_args,
                    try_q: false,
                };
                wrap_ops.push(LayerOp {
                    name: op_name,
                    params,
                    ret_ty: Ty::u64(),
                    body: Block::with_tail(
                        vec![],
                        Expr::HashMix(
                            Box::new(outer_call),
                            Box::new(Expr::Lit(Literal::U64(c_wrap))),
                        ),
                    ),
                });
            }
        }

        tt.services.push(ServiceDef {
            name: svc_name.clone(),
            is_pub: false,
            default_layer: def_layer.clone(),
            ops: ops.clone(),
        });
        tt.layers.push(LayerDef {
            name: def_layer.clone(),
            service_name: svc_name.clone(),
            is_pub: false,
            needs: vec![],
            delegate_rest: false,
            ops: def_ops,
        });
        tt.layers.push(LayerDef {
            name: wrap_layer.clone(),
            service_name: svc_name.clone(),
            is_pub: false,
            needs: vec![svc_name.clone()],
            delegate_rest: true,
            ops: wrap_ops,
        });

        Some(ServiceMeta {
            name: svc_name,
            default_layer: def_layer,
            wrap_layer,
            ops,
        })
    } else {
        None
    };

    TypeGraph {
        tt,
        refined_meta,
        concrete_structs,
        generic_structs,
        concrete_enums,
        generic_enum,
        error_enum,
        traits,
        service,
    }
}

fn sample_struct_field_ty(
    tt: &TypeTable,
    refined: &[RefinedMeta],
    prior_structs: &[StructId],
    allow_affine: bool,
    allow_float_or_simd: bool,
    const_safe_only: bool,
    rng: &mut ChaCha8Rng,
) -> Ty {
    let roll = rng.gen_range(0..100);
    if roll < 36 {
        let p = ALL_INT_TYS[rng.gen_range(0..ALL_INT_TYS.len())];
        Ty::Prim(p)
    } else if roll < 44 {
        Ty::bool()
    } else if roll < 52 && !refined.is_empty() {
        let r = &refined[rng.gen_range(0..refined.len())];
        Ty::Refined(r.id)
    } else if roll < 62 && allow_float_or_simd && !const_safe_only {
        match rng.gen_range(0..3) {
            0 => Ty::Prim(PrimTy::F32),
            1 => Ty::Prim(PrimTy::F64),
            _ => Ty::Simd(PrimTy::I32, 4),
        }
    } else if roll < 72 && allow_affine && !const_safe_only {
        if rng.gen_bool(0.65) {
            Ty::str_ty()
        } else {
            let elem = if rng.gen_bool(0.75) {
                Ty::u64()
            } else {
                Ty::Prim(PrimTy::I32)
            };
            Ty::Vec(Box::new(elem))
        }
    } else if roll < 80 {
        let p = ALL_INT_TYS[rng.gen_range(0..ALL_INT_TYS.len())];
        let len = rng.gen_range(2..=4);
        Ty::Array(Box::new(Ty::Prim(p)), len)
    } else if roll < 88 {
        let p1 = ALL_INT_TYS[rng.gen_range(0..ALL_INT_TYS.len())];
        let p2 = if rng.gen_bool(0.3) {
            PrimTy::Bool
        } else {
            ALL_INT_TYS[rng.gen_range(0..ALL_INT_TYS.len())]
        };
        Ty::Tuple(vec![Ty::Prim(p1), Ty::Prim(p2)])
    } else if roll < 94 {
        let p = ALL_INT_TYS[rng.gen_range(0..ALL_INT_TYS.len())];
        Ty::Option(Box::new(Ty::Prim(p)))
    } else if !prior_structs.is_empty() {
        let cand: Vec<StructId> = prior_structs
            .iter()
            .copied()
            .filter(|&id| {
                (!const_safe_only || Ty::Struct(id).is_const_safe(tt))
                    && (allow_affine || tt.structs[id].derive_copy)
            })
            .collect();
        if let Some(&sid) = cand.get(rng.gen_range(0..cand.len().max(1))) {
            Ty::Struct(sid)
        } else {
            Ty::Prim(ALL_INT_TYS[rng.gen_range(0..ALL_INT_TYS.len())])
        }
    } else {
        Ty::Prim(ALL_INT_TYS[rng.gen_range(0..ALL_INT_TYS.len())])
    }
}
