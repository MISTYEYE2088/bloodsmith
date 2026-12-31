//! Blood type system representation and user-defined type table for BloodSmith AST.

use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Primitive scalar & built-in types in Blood.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum PrimTy {
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    F32,
    F64,
    Bool,
    Str,
    Unit,
}

pub const ALL_INT_TYS: &[PrimTy] = &[
    PrimTy::I8,
    PrimTy::I16,
    PrimTy::I32,
    PrimTy::I64,
    PrimTy::U8,
    PrimTy::U16,
    PrimTy::U32,
    PrimTy::U64,
];

pub const SIGNED_INT_TYS: &[PrimTy] = &[PrimTy::I8, PrimTy::I16, PrimTy::I32, PrimTy::I64];
pub const UNSIGNED_INT_TYS: &[PrimTy] = &[PrimTy::U8, PrimTy::U16, PrimTy::U32, PrimTy::U64];
pub const FLOAT_TYS: &[PrimTy] = &[PrimTy::F32, PrimTy::F64];

impl PrimTy {
    pub fn name(self) -> &'static str {
        match self {
            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::U8 => "u8",
            Self::U16 => "u16",
            Self::U32 => "u32",
            Self::U64 => "u64",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::Bool => "bool",
            Self::Str => "str",
            Self::Unit => "()",
        }
    }

    pub fn is_int(self) -> bool {
        matches!(
            self,
            Self::I8
                | Self::I16
                | Self::I32
                | Self::I64
                | Self::U8
                | Self::U16
                | Self::U32
                | Self::U64
        )
    }

    pub fn is_signed(self) -> bool {
        matches!(self, Self::I8 | Self::I16 | Self::I32 | Self::I64)
    }

    pub fn is_unsigned(self) -> bool {
        matches!(self, Self::U8 | Self::U16 | Self::U32 | Self::U64)
    }

    pub fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }

    pub fn is_copy(self) -> bool {
        !matches!(self, Self::Str)
    }

    pub fn bit_width(self) -> u32 {
        match self {
            Self::I8 | Self::U8 | Self::Bool => 8,
            Self::I16 | Self::U16 => 16,
            Self::I32 | Self::U32 | Self::F32 => 32,
            Self::I64 | Self::U64 | Self::F64 => 64,
            Self::Str => 192, // 24-byte SSO header
            Self::Unit => 0,
        }
    }

    pub fn byte_size(self) -> usize {
        (self.bit_width() as usize) / 8
    }

    pub fn cast_method(self) -> &'static str {
        match self {
            Self::I8 => "to_i8",
            Self::I16 => "to_i16",
            Self::I32 => "to_i32",
            Self::I64 => "to_i64",
            Self::U8 => "to_u8",
            Self::U16 => "to_u16",
            Self::U32 => "to_u32",
            Self::U64 => "to_u64",
            Self::F32 => "to_f32",
            Self::F64 => "to_f64",
            Self::Bool | Self::Str | Self::Unit => panic!("no numeric cast method for {self:?}"),
        }
    }

    /// Zero / canonical default literal in Blood syntax.
    pub fn zero_lit(self) -> &'static str {
        match self {
            Self::I8 => "0i8",
            Self::I16 => "0i16",
            Self::I32 => "0i32",
            Self::I64 => "0i64",
            Self::U8 => "0u8",
            Self::U16 => "0u16",
            Self::U32 => "0u32",
            Self::U64 => "0u64",
            Self::F32 => "0.0f32",
            Self::F64 => "0.0f64",
            Self::Bool => "false",
            Self::Str => "\"\"",
            Self::Unit => "()",
        }
    }
}

pub type StructId = usize;
pub type EnumId = usize;
pub type TraitId = usize;
pub type RefinedId = usize;

/// First-class Blood type node.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Ty {
    Prim(PrimTy),
    Struct(StructId),
    Enum(EnumId),
    GenericStruct(StructId, Vec<Ty>),
    GenericEnum(EnumId, Vec<Ty>),
    Refined(RefinedId),
    TypeParam(String),
    Tuple(Vec<Ty>),
    Array(Box<Ty>, usize),
    Option(Box<Ty>),
    Vec(Box<Ty>),
    View(Box<Ty>),
    Slice(Box<Ty>),
    Box(Box<Ty>),
    Simd(PrimTy, usize),
    FnPtr(Vec<Ty>, Box<Ty>),
    ClosureTy(Vec<(crate::ast::ParamMode, Ty)>, Box<Ty>),
    /// Let Blood infer the local binding's type (used for `Task<T, E>`, `Shared`, `Channel`, etc.).
    Inferred,
}

impl Ty {
    pub fn unit() -> Self {
        Self::Prim(PrimTy::Unit)
    }

    pub fn bool() -> Self {
        Self::Prim(PrimTy::Bool)
    }

    pub fn u64() -> Self {
        Self::Prim(PrimTy::U64)
    }

    pub fn i64() -> Self {
        Self::Prim(PrimTy::I64)
    }

    pub fn str_ty() -> Self {
        Self::Prim(PrimTy::Str)
    }

    pub fn prim_int(&self) -> Option<PrimTy> {
        match self {
            Self::Prim(p) if p.is_int() => Some(*p),
            _ => None,
        }
    }

    pub fn is_int(&self) -> bool {
        self.prim_int().is_some()
    }

    pub fn is_float(&self) -> bool {
        matches!(self, Self::Prim(p) if p.is_float())
    }

    pub fn is_bool(&self) -> bool {
        matches!(self, Self::Prim(PrimTy::Bool))
    }

    pub fn is_unit(&self) -> bool {
        matches!(self, Self::Prim(PrimTy::Unit))
    }

    pub fn is_view_or_slice(&self) -> bool {
        matches!(self, Self::View(_) | Self::Slice(_))
    }

    /// True if this type contains any `view T` or `[T]` slice inside it.
    pub fn contains_view(&self, tt: &TypeTable) -> bool {
        match self {
            Self::Prim(_)
            | Self::Simd(_, _)
            | Self::Inferred
            | Self::Refined(_)
            | Self::TypeParam(_)
            | Self::FnPtr(_, _) => false,
            Self::View(_) | Self::Slice(_) => true,
            Self::ClosureTy(params, ret) => {
                params.iter().any(|(_, t)| t.contains_view(tt)) || ret.contains_view(tt)
            }
            Self::Option(inner) | Self::Vec(inner) | Self::Array(inner, _) | Self::Box(inner) => {
                inner.contains_view(tt)
            }
            Self::Tuple(elems) => elems.iter().any(|t| t.contains_view(tt)),
            Self::GenericStruct(id, args) => {
                args.iter().any(|t| t.contains_view(tt))
                    || tt
                        .structs
                        .get(*id)
                        .map(|s| s.fields.iter().any(|f| f.ty.contains_view(tt)))
                        .unwrap_or(false)
            }
            Self::GenericEnum(id, args) => {
                args.iter().any(|t| t.contains_view(tt))
                    || tt
                        .enums
                        .get(*id)
                        .map(|e| {
                            e.variants
                                .iter()
                                .any(|v| v.fields.iter().any(|f| f.ty.contains_view(tt)))
                        })
                        .unwrap_or(false)
            }
            Self::Struct(id) => tt
                .structs
                .get(*id)
                .map(|s| s.fields.iter().any(|f| f.ty.contains_view(tt)))
                .unwrap_or(false),
            Self::Enum(id) => tt
                .enums
                .get(*id)
                .map(|e| {
                    e.variants
                        .iter()
                        .any(|v| v.fields.iter().any(|f| f.ty.contains_view(tt)))
                })
                .unwrap_or(false),
        }
    }

    /// True if values of this type are trivially Copy (no heap ownership, no `@derive(Copy)` omitted).
    pub fn is_copy(&self, tt: &TypeTable) -> bool {
        match self {
            Self::Prim(p) => p.is_copy(),
            Self::Simd(_, _) | Self::FnPtr(_, _) => true,
            Self::Refined(id) => tt
                .refined
                .get(*id)
                .map(|r| r.base_ty.is_copy())
                .unwrap_or(true),
            Self::Vec(_)
            | Self::Box(_)
            | Self::Inferred
            | Self::TypeParam(_)
            | Self::ClosureTy(_, _) => false,
            Self::View(_) | Self::Slice(_) => true, // views copy the borrow handle
            Self::Option(inner) => inner.is_copy(tt),
            Self::Array(inner, _) => inner.is_copy(tt),
            Self::Tuple(elems) => elems.iter().all(|t| t.is_copy(tt)),
            Self::GenericStruct(id, args) => {
                args.iter().all(|t| t.is_copy(tt))
                    && tt.structs.get(*id).map(|s| s.derive_copy).unwrap_or(false)
            }
            Self::GenericEnum(id, args) => {
                args.iter().all(|t| t.is_copy(tt))
                    && tt.enums.get(*id).map(|e| e.derive_copy).unwrap_or(false)
            }
            Self::Struct(id) => tt
                .structs
                .get(*id)
                .map(|s| s.derive_copy && s.fields.iter().all(|f| f.ty.is_copy(tt)))
                .unwrap_or(false),
            Self::Enum(id) => tt
                .enums
                .get(*id)
                .map(|e| {
                    e.derive_copy
                        && e.variants
                            .iter()
                            .all(|v| v.fields.iter().all(|f| f.ty.is_copy(tt)))
                })
                .unwrap_or(false),
        }
    }

    /// True if this type can be evaluated in `const` context (pure scalar/copy aggregate, no float/heap/view).
    pub fn is_const_safe(&self, tt: &TypeTable) -> bool {
        match self {
            Self::Prim(p) => p.is_int() || matches!(p, PrimTy::Bool),
            Self::Refined(id) => tt
                .refined
                .get(*id)
                .map(|r| r.base_ty.is_int())
                .unwrap_or(false),
            Self::Tuple(elems) => elems.iter().all(|t| t.is_const_safe(tt)),
            Self::Array(inner, _) => inner.is_const_safe(tt),
            Self::Option(inner) => inner.is_const_safe(tt),
            Self::Struct(id) => tt
                .structs
                .get(*id)
                .map(|s| {
                    s.type_params.is_empty() && s.fields.iter().all(|f| f.ty.is_const_safe(tt))
                })
                .unwrap_or(false),
            Self::Enum(id) => tt
                .enums
                .get(*id)
                .map(|e| {
                    e.type_params.is_empty()
                        && e.variants
                            .iter()
                            .all(|v| v.fields.iter().all(|f| f.ty.is_const_safe(tt)))
                })
                .unwrap_or(false),
            Self::GenericStruct(_, _)
            | Self::GenericEnum(_, _)
            | Self::TypeParam(_)
            | Self::FnPtr(_, _)
            | Self::ClosureTy(_, _)
            | Self::Vec(_)
            | Self::View(_)
            | Self::Slice(_)
            | Self::Box(_)
            | Self::Simd(_, _)
            | Self::Inferred => false,
        }
    }

    /// Approximate byte size for ABI register-vs-sret class targeting.
    pub fn approx_bytes(&self, tt: &TypeTable) -> usize {
        match self {
            Self::Prim(p) => p.byte_size(),
            Self::Refined(id) => tt
                .refined
                .get(*id)
                .map(|r| r.base_ty.byte_size())
                .unwrap_or(8),
            Self::TypeParam(_) | Self::FnPtr(_, _) | Self::ClosureTy(_, _) => 8,
            Self::View(_) | Self::Slice(_) => 16,
            Self::Box(_) => 8,
            Self::Vec(_) => 24,
            Self::Inferred => 8,
            Self::Simd(p, lanes) => p.byte_size() * lanes,
            Self::Array(inner, len) => inner.approx_bytes(tt).saturating_mul(*len),
            Self::Tuple(elems) => elems.iter().map(|t| t.approx_bytes(tt)).sum(),
            Self::Option(inner) => inner.approx_bytes(tt) + 8,
            Self::GenericStruct(_, args) => args
                .iter()
                .map(|t| t.approx_bytes(tt))
                .sum::<usize>()
                .max(8),
            Self::GenericEnum(_, args) => {
                args.iter().map(|t| t.approx_bytes(tt)).max().unwrap_or(0) + 8
            }
            Self::Struct(id) => tt
                .structs
                .get(*id)
                .map(|s| s.fields.iter().map(|f| f.ty.approx_bytes(tt)).sum())
                .unwrap_or(8),
            Self::Enum(id) => tt
                .enums
                .get(*id)
                .map(|e| {
                    let max_v = e
                        .variants
                        .iter()
                        .map(|v| {
                            v.fields
                                .iter()
                                .map(|f| f.ty.approx_bytes(tt))
                                .sum::<usize>()
                        })
                        .max()
                        .unwrap_or(0);
                    max_v + 8
                })
                .unwrap_or(8),
        }
    }

    /// Render this type in Blood surface syntax, optionally prefixing user type names.
    pub fn render(&self, tt: &TypeTable, type_prefix: &str) -> String {
        match self {
            Self::Prim(p) => p.name().to_string(),
            Self::Struct(id) => format!("{type_prefix}{}", tt.structs[*id].name),
            Self::Enum(id) => format!("{type_prefix}{}", tt.enums[*id].name),
            Self::GenericStruct(id, args) => {
                let ts: Vec<String> = args.iter().map(|t| t.render(tt, type_prefix)).collect();
                format!("{type_prefix}{}<{}>", tt.structs[*id].name, ts.join(", "))
            }
            Self::GenericEnum(id, args) => {
                let ts: Vec<String> = args.iter().map(|t| t.render(tt, type_prefix)).collect();
                format!("{type_prefix}{}<{}>", tt.enums[*id].name, ts.join(", "))
            }
            Self::Refined(id) => format!("{type_prefix}{}", tt.refined[*id].name),
            Self::TypeParam(name) => name.clone(),
            Self::Tuple(elems) => {
                if elems.is_empty() {
                    "()".to_string()
                } else {
                    let inner: Vec<String> =
                        elems.iter().map(|t| t.render(tt, type_prefix)).collect();
                    format!("({})", inner.join(", "))
                }
            }
            Self::Array(inner, n) => format!("[{}; {}]", inner.render(tt, type_prefix), n),
            Self::Option(inner) => format!("Option<{}>", inner.render(tt, type_prefix)),
            Self::Vec(inner) => format!("Vec<{}>", inner.render(tt, type_prefix)),
            Self::View(inner) => format!("view {}", inner.render(tt, type_prefix)),
            Self::Slice(inner) => format!("[{}]", inner.render(tt, type_prefix)),
            Self::Box(inner) => format!("Box<{}>", inner.render(tt, type_prefix)),
            Self::Simd(p, lanes) => format!("simd<{}, {}>", p.name(), lanes),
            Self::FnPtr(params, ret) => {
                let ps: Vec<String> = params.iter().map(|t| t.render(tt, type_prefix)).collect();
                format!("fn({}) -> {}", ps.join(", "), ret.render(tt, type_prefix))
            }
            Self::ClosureTy(params, ret) => {
                let ps: Vec<String> = params
                    .iter()
                    .map(|(m, t)| {
                        let pfx = match m {
                            crate::ast::ParamMode::Borrow => "",
                            crate::ast::ParamMode::Mut => "mut ",
                            crate::ast::ParamMode::Move => "move ",
                        };
                        format!("{pfx}{}", t.render(tt, type_prefix))
                    })
                    .collect();
                format!("({}) -> {}", ps.join(", "), ret.render(tt, type_prefix))
            }
            Self::Inferred => "_".to_string(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FieldDef {
    pub name: String,
    pub ty: Ty,
    pub is_pub: bool,
    /// Optional rendered default expression string (validated during generation).
    pub default_expr: Option<crate::ast::Expr>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructDef {
    pub id: StructId,
    pub name: String,
    pub is_pub: bool,
    #[serde(default)]
    pub type_params: Vec<String>,
    pub repr_c: bool,
    pub align: Option<u32>,
    pub derive_copy: bool,
    pub derive_eq: bool,
    pub derive_show: bool,
    pub fields: Vec<FieldDef>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VariantDef {
    pub name: String,
    pub fields: Vec<FieldDef>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnumDef {
    pub id: EnumId,
    pub name: String,
    pub is_pub: bool,
    #[serde(default)]
    pub type_params: Vec<String>,
    pub is_error: bool,
    pub derive_copy: bool,
    pub derive_eq: bool,
    pub derive_show: bool,
    pub variants: Vec<VariantDef>,
}

/// Refined type declaration (`pub type SmallIdx = u64 where self < 4u64`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RefinedDef {
    pub id: RefinedId,
    pub name: String,
    pub is_pub: bool,
    pub base_ty: PrimTy,
    pub pred: crate::ast::Expr,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraitMethodDef {
    pub name: String,
    pub params: Vec<crate::ast::Param>,
    pub ret_ty: Ty,
    pub default_body: Option<crate::ast::Block>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraitDef {
    pub id: TraitId,
    pub name: String,
    pub is_pub: bool,
    #[serde(default)]
    pub type_params: Vec<String>,
    pub methods: Vec<TraitMethodDef>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImplMethodDef {
    pub name: String,
    pub params: Vec<crate::ast::Param>,
    pub ret_ty: Ty,
    pub body: crate::ast::Block,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImplDef {
    #[serde(default)]
    pub type_params: Vec<(String, Vec<String>)>,
    pub trait_name: String,
    pub target_ty: Ty,
    pub methods: Vec<ImplMethodDef>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServiceOp {
    pub name: String,
    pub params: Vec<(String, Ty)>,
    pub ret_ty: Ty,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServiceDef {
    pub name: String,
    pub is_pub: bool,
    pub default_layer: String,
    pub ops: Vec<ServiceOp>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerOp {
    pub name: String,
    pub params: Vec<(String, Ty)>,
    pub ret_ty: Ty,
    pub body: crate::ast::Block,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerDef {
    pub name: String,
    pub service_name: String,
    pub is_pub: bool,
    pub needs: Vec<String>,
    pub delegate_rest: bool,
    pub ops: Vec<LayerOp>,
}

/// Complete registry of user-defined types, traits, impls, refined types, services, and layers in a `Program`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TypeTable {
    #[serde(default)]
    pub refined: Vec<RefinedDef>,
    pub structs: Vec<StructDef>,
    pub enums: Vec<EnumDef>,
    #[serde(default)]
    pub traits: Vec<TraitDef>,
    #[serde(default)]
    pub impls: Vec<ImplDef>,
    pub services: Vec<ServiceDef>,
    pub layers: Vec<LayerDef>,
}

impl TypeTable {
    pub fn add_refined(&mut self, mut def: RefinedDef) -> RefinedId {
        let id = self.refined.len();
        def.id = id;
        self.refined.push(def);
        id
    }

    pub fn add_struct(&mut self, mut def: StructDef) -> StructId {
        let id = self.structs.len();
        def.id = id;
        self.structs.push(def);
        id
    }

    pub fn add_enum(&mut self, mut def: EnumDef) -> EnumId {
        let id = self.enums.len();
        def.id = id;
        self.enums.push(def);
        id
    }

    pub fn add_trait(&mut self, mut def: TraitDef) -> TraitId {
        let id = self.traits.len();
        def.id = id;
        self.traits.push(def);
        id
    }

    pub fn add_impl(&mut self, def: ImplDef) {
        self.impls.push(def);
    }

    pub fn error_enums(&self) -> Vec<EnumId> {
        self.enums
            .iter()
            .filter(|e| e.is_error)
            .map(|e| e.id)
            .collect()
    }

    pub fn value_enums(&self) -> Vec<EnumId> {
        self.enums
            .iter()
            .filter(|e| !e.is_error)
            .map(|e| e.id)
            .collect()
    }

    /// Collect all user struct & enum IDs referenced by `ty` (for dead-type elimination in reducer).
    pub fn collect_referenced_types(
        &self,
        ty: &Ty,
        structs: &mut BTreeSet<StructId>,
        enums: &mut BTreeSet<EnumId>,
    ) {
        match ty {
            Ty::Prim(_) | Ty::Simd(_, _) | Ty::Inferred | Ty::Refined(_) | Ty::TypeParam(_) => {}
            Ty::Option(t)
            | Ty::Vec(t)
            | Ty::View(t)
            | Ty::Slice(t)
            | Ty::Box(t)
            | Ty::Array(t, _) => {
                self.collect_referenced_types(t, structs, enums);
            }
            Ty::Tuple(ts) => {
                for t in ts {
                    self.collect_referenced_types(t, structs, enums);
                }
            }
            Ty::FnPtr(ps, ret) => {
                for t in ps {
                    self.collect_referenced_types(t, structs, enums);
                }
                self.collect_referenced_types(ret, structs, enums);
            }
            Ty::ClosureTy(ps, ret) => {
                for (_, t) in ps {
                    self.collect_referenced_types(t, structs, enums);
                }
                self.collect_referenced_types(ret, structs, enums);
            }
            Ty::GenericStruct(id, args) => {
                for t in args {
                    self.collect_referenced_types(t, structs, enums);
                }
                if structs.insert(*id) {
                    if let Some(s) = self.structs.get(*id) {
                        for f in &s.fields {
                            self.collect_referenced_types(&f.ty, structs, enums);
                        }
                    }
                }
            }
            Ty::GenericEnum(id, args) => {
                for t in args {
                    self.collect_referenced_types(t, structs, enums);
                }
                if enums.insert(*id) {
                    if let Some(e) = self.enums.get(*id) {
                        for v in &e.variants {
                            for f in &v.fields {
                                self.collect_referenced_types(&f.ty, structs, enums);
                            }
                        }
                    }
                }
            }
            Ty::Struct(id) => {
                if structs.insert(*id) {
                    if let Some(s) = self.structs.get(*id) {
                        for f in &s.fields {
                            self.collect_referenced_types(&f.ty, structs, enums);
                        }
                    }
                }
            }
            Ty::Enum(id) => {
                if enums.insert(*id) {
                    if let Some(e) = self.enums.get(*id) {
                        for v in &e.variants {
                            for f in &v.fields {
                                self.collect_referenced_types(&f.ty, structs, enums);
                            }
                        }
                    }
                }
            }
        }
    }
}
