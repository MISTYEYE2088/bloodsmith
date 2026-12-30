//! Strongly-typed Blood AST nodes for synthesis, EMI mutation, and AST-aware reduction.

use crate::types::{EnumId, PrimTy, StructId, Ty, TypeTable};
use serde::{Deserialize, Serialize};

/// Top-level Blood program produced by Csmith/EMI/Ownership generators.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Program {
    pub seed: u64,
    pub campaign: String,
    pub tags: Vec<String>,
    pub namespace: String,
    pub types: TypeTable,
    pub consts: Vec<ConstDecl>,
    pub functions: Vec<FnDecl>,
    /// Name of the main entry function returning `u64` checksum (e.g. `"case_main"`).
    pub entry_fn: String,
    /// Optional expected `const` parity pairs `(const_name, runtime_call_expr)` asserted before returning.
    pub const_checks: Vec<(String, Expr)>,
    /// When true, `entry_fn` needs `{ std.tasks.Tasks }` and `test` compares `Tasks.Deterministic` vs `PoolTasks`.
    #[serde(default)]
    pub compare_pool_in_test: bool,
    /// When true, standalone output also emits `pub fn main() -> u8` so `blood build --emit ir` works directly.
    #[serde(default)]
    pub emit_main: bool,
    /// Optional raw extra declarations (escape hatch for specialized campaigns).
    pub extra_decls: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConstDecl {
    pub name: String,
    pub is_pub: bool,
    pub ty: Ty,
    pub value: Expr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ParamMode {
    Borrow,
    Mut,
    Move,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Param {
    pub name: String,
    pub ty: Ty,
    pub mode: ParamMode,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FnAttrs {
    pub inline: bool,
    pub overflow_wrap: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FnDecl {
    pub name: String,
    pub is_pub: bool,
    pub attrs: FnAttrs,
    /// Generic type parameters and their trait bounds, e.g. `[("T", vec!["Scoreable", "std.Copy"])]`.
    #[serde(default)]
    pub type_params: Vec<(String, Vec<String>)>,
    pub params: Vec<Param>,
    pub ret_ty: Ty,
    /// Optional explicit view origin list (`-> view str from { a, b }`).
    #[serde(default)]
    pub return_origins: Vec<String>,
    pub needs: Vec<String>,
    pub fails: Vec<EnumId>,
    pub requires: Option<Expr>,
    pub ensures: Option<(String, Expr)>,
    pub body: Block,
    /// True if this function is pure/const-evaluable (no services, no fails, no floats, no heap).
    pub is_const_eligible: bool,
}

/// A Blood place expression (root variable + optional field / tuple / index projections).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Place {
    Var(String),
    Field(Box<Place>, String),
    TupleIdx(Box<Place>, usize),
    Index(Box<Place>, Box<Expr>),
}

impl Place {
    pub fn var(name: impl Into<String>) -> Self {
        Self::Var(name.into())
    }

    pub fn field(self, field: impl Into<String>) -> Self {
        Self::Field(Box::new(self), field.into())
    }

    pub fn tuple_idx(self, idx: usize) -> Self {
        Self::TupleIdx(Box::new(self), idx)
    }

    pub fn index(self, idx: Expr) -> Self {
        Self::Index(Box::new(self), Box::new(idx))
    }

    /// Root local/parameter variable name of this place.
    pub fn root_var(&self) -> &str {
        match self {
            Self::Var(v) => v,
            Self::Field(base, _) | Self::TupleIdx(base, _) | Self::Index(base, _) => {
                base.root_var()
            }
        }
    }

    /// Projection path segments (`Var` -> `[]`, `a.b.c` -> `["b", "c"]`, `a[i]` -> `["*"]`).
    pub fn path_segments(&self) -> Vec<String> {
        let mut out = Vec::new();
        self.collect_segments(&mut out);
        out
    }

    fn collect_segments(&self, out: &mut Vec<String>) {
        match self {
            Self::Var(_) => {}
            Self::Field(base, f) => {
                base.collect_segments(out);
                out.push(format!(".{f}"));
            }
            Self::TupleIdx(base, i) => {
                base.collect_segments(out);
                out.push(format!(".{i}"));
            }
            Self::Index(base, _) => {
                base.collect_segments(out);
                out.push("[*]".to_string());
            }
        }
    }

    /// Blood ownership Rules 4 & 6: two places conflict iff they share the same root and
    /// one path is a prefix of the other (or either hits an index wildcard `[*]`).
    pub fn overlaps(&self, other: &Place) -> bool {
        if self.root_var() != other.root_var() {
            return false;
        }
        let a = self.path_segments();
        let b = other.path_segments();
        for (sa, sb) in a.iter().zip(b.iter()) {
            if sa == "[*]" || sb == "[*]" {
                return true;
            }
            if sa != sb {
                return false;
            }
        }
        true
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Block {
    pub stmts: Vec<Stmt>,
    pub tail: Option<Box<Expr>>,
}

impl Block {
    pub fn empty() -> Self {
        Self {
            stmts: Vec::new(),
            tail: None,
        }
    }

    pub fn from_stmts(stmts: Vec<Stmt>) -> Self {
        Self { stmts, tail: None }
    }

    pub fn with_tail(stmts: Vec<Stmt>, tail: Expr) -> Self {
        Self {
            stmts,
            tail: Some(Box::new(tail)),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AssignOp {
    Assign,
    AddAssign,
    SubAssign,
    BitXorAssign,
    BitAndAssign,
    BitOrAssign,
}

impl AssignOp {
    pub fn sym(self) -> &'static str {
        match self {
            Self::Assign => "=",
            Self::AddAssign => "+=",
            Self::SubAssign => "-=",
            Self::BitXorAssign => "^=",
            Self::BitAndAssign => "&=",
            Self::BitOrAssign => "|=",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Stmt {
    Let {
        name: String,
        ty: Ty,
        init: Expr,
    },
    /// Tuple destructuring binding `let (a, b, ...) = expr` (used for `all { ... }` etc.).
    LetTuple {
        names: Vec<String>,
        init: Expr,
    },
    Assign {
        place: Place,
        op: AssignOp,
        value: Expr,
    },
    Expr(Expr),
    If {
        /// Optional EMI branch probe ID for profiled EMI equivalence fuzzing.
        emi_id: Option<u32>,
        cond: Expr,
        then_blk: Block,
        else_blk: Option<Block>,
    },
    /// Fuel-bounded `while` loop guaranteed to terminate cleanly without infinite loops.
    While {
        fuel_var: String,
        max_iters: u64,
        cond: Expr,
        body: Block,
    },
    ForRange {
        var: String,
        start: Expr,
        end: Expr,
        inclusive: bool,
        body: Block,
    },
    /// Stateful Blood `loop (v1: T1 = e1, ...) { ... continue(...) }` with guaranteed fuel bound.
    Loop {
        inits: Vec<(String, Ty, Expr)>,
        body: Block,
    },
    Match {
        scrutinee: Expr,
        arms: Vec<MatchArm>,
    },
    Defer {
        body: Block,
    },
    ErrDefer {
        body: Block,
    },
    Provide {
        layer: String,
        body: Block,
    },
    /// Structured concurrency `scope { ... }` or `scope(max_concurrency = N) { ... }`.
    Scope {
        max_concurrency: Option<u32>,
        body: Block,
    },
    Return(Option<Expr>),
    Fail(Expr),
    Break(Option<Expr>),
    Continue(Vec<Expr>),
    Assert(Expr),
    AssertEq {
        lhs: Expr,
        rhs: Expr,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MatchArm {
    pub pat: Pattern,
    pub guard: Option<Expr>,
    pub body: Block,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Pattern {
    Wild,
    Ident(String),
    IntLit(i64, PrimTy),
    BoolLit(bool),
    Or(Vec<Pattern>),
    EnumVariant {
        enum_id: EnumId,
        variant: String,
        bindings: Vec<(String, String)>, // (field_name, local_binding)
    },
    /// Leading-dot variant pattern `.Variant` or `.Variant { f: b }` (works on both generic and concrete enums).
    LeadingDotVariant {
        variant: String,
        bindings: Vec<(String, String)>,
    },
    OptionSome(String),
    OptionNone,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Literal {
    I8(i8),
    I16(i16),
    I32(i32),
    I64(i64),
    U8(u8),
    U16(u16),
    U32(u32),
    U64(u64),
    /// Stored as exact decimal string so `Eq`/`Hash`/`Serialize` are deterministic.
    F32(String),
    F64(String),
    Bool(bool),
    Str(String),
    Unit,
}

impl Literal {
    pub fn zero_of(p: PrimTy) -> Self {
        match p {
            PrimTy::I8 => Self::I8(0),
            PrimTy::I16 => Self::I16(0),
            PrimTy::I32 => Self::I32(0),
            PrimTy::I64 => Self::I64(0),
            PrimTy::U8 => Self::U8(0),
            PrimTy::U16 => Self::U16(0),
            PrimTy::U32 => Self::U32(0),
            PrimTy::U64 => Self::U64(0),
            PrimTy::F32 => Self::F32("0.0".to_string()),
            PrimTy::F64 => Self::F64("0.0".to_string()),
            PrimTy::Bool => Self::Bool(false),
            PrimTy::Str => Self::Str(String::new()),
            PrimTy::Unit => Self::Unit,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum UnOp {
    Not,
    BitNot,
    SafeNeg(PrimTy),
    FloatNeg,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BinOp {
    // Bitwise & logical (always trap-free in Blood)
    BitAnd,
    BitOr,
    BitXor,
    LogAnd,
    LogOr,
    // Comparisons
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    // Raw arithmetic (used inside `@overflow(wrap)` OR interval-proven safe checked ops!)
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Shl,
    Shr,
    // Finite float arithmetic
    FAdd,
    FSub,
    FMul,
}

impl BinOp {
    pub fn sym(self) -> &'static str {
        match self {
            Self::BitAnd => "&",
            Self::BitOr => "|",
            Self::BitXor => "^",
            Self::LogAnd => "&&",
            Self::LogOr => "||",
            Self::Eq => "==",
            Self::Ne => "!=",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",
            Self::Add | Self::FAdd => "+",
            Self::Sub | Self::FSub => "-",
            Self::Mul | Self::FMul => "*",
            Self::Div => "/",
            Self::Rem => "%",
            Self::Shl => "<<",
            Self::Shr => ">>",
        }
    }
}

/// Csmith-style SafeMath operators: 100% trap-free across all 8 integer widths in Blood.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SafeOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Shl,
    Shr,
}

impl SafeOp {
    pub fn fn_name(self, ty: PrimTy) -> String {
        let op = match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Div => "div",
            Self::Rem => "rem",
            Self::Shl => "shl",
            Self::Shr => "shr",
        };
        format!("bs_safe_{op}_{}", ty.name())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CallArg {
    pub mode: ParamMode,
    pub expr: Expr,
}

impl CallArg {
    pub fn borrow(expr: Expr) -> Self {
        Self {
            mode: ParamMode::Borrow,
            expr,
        }
    }
    pub fn by_mut(expr: Expr) -> Self {
        Self {
            mode: ParamMode::Mut,
            expr,
        }
    }
    pub fn by_move(expr: Expr) -> Self {
        Self {
            mode: ParamMode::Move,
            expr,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Expr {
    Lit(Literal),
    Place(Place),
    Unary(UnOp, Box<Expr>),
    Binary(BinOp, Box<Expr>, Box<Expr>),
    SafeMath(SafeOp, PrimTy, Box<Expr>, Box<Expr>),
    /// Finite-clamped float binary op (`bs_safe_fadd_f64` etc.) preventing Inf/NaN cross-backend drift.
    SafeFloat(SafeOp, PrimTy, Box<Expr>, Box<Expr>),
    /// Safe modulo index expression `bs_safe_idx(idx, len)`.
    SafeIdx {
        idx: Box<Expr>,
        len: usize,
    },
    Cast {
        expr: Box<Expr>,
        target: PrimTy,
    },
    /// Call to a user-defined function in the program (automatically slot-prefixed in batch mode).
    UserCall {
        callee: String,
        args: Vec<CallArg>,
        try_q: bool,
    },
    /// Call to a generic user-defined function (`foo<T1, T2>(args)`).
    GenericCall {
        callee: String,
        type_args: Vec<Ty>,
        args: Vec<CallArg>,
        try_q: bool,
    },
    /// Type-associated call (`Type.method(args)` or `T.tag()` or `SmallIdx.check(x)`).
    AssocCall {
        ty: Ty,
        method: String,
        type_args: Vec<Ty>,
        args: Vec<CallArg>,
        try_q: bool,
    },
    /// Call to a prelude/std/service function (NOT slot-prefixed, except service name when `is_service`).
    BuiltinCall {
        path: String,
        is_service: bool,
        args: Vec<CallArg>,
        try_q: bool,
    },
    MethodCall {
        receiver: Box<Expr>,
        method: String,
        args: Vec<CallArg>,
        try_q: bool,
    },
    StructLit {
        struct_id: StructId,
        fields: Vec<(String, Expr)>,
        rest: Option<Box<Expr>>,
    },
    GenericStructLit {
        struct_id: StructId,
        type_args: Vec<Ty>,
        fields: Vec<(String, Expr)>,
    },
    EnumLit {
        enum_id: EnumId,
        variant: String,
        fields: Vec<(String, Expr)>,
    },
    GenericEnumLit {
        enum_id: EnumId,
        type_args: Vec<Ty>,
        variant: String,
        fields: Vec<(String, Expr)>,
    },
    TupleLit(Vec<Expr>),
    ArrayLit(Vec<Expr>),
    VecLit {
        elem_ty: Ty,
        elems: Vec<Expr>,
    },
    OptionSome(Box<Expr>),
    OptionNone(Ty),
    IfExpr {
        cond: Box<Expr>,
        then_expr: Box<Expr>,
        else_expr: Box<Expr>,
    },
    BlockExpr(Box<Block>),
    TryCatch {
        try_blk: Box<Block>,
        catch_arms: Vec<MatchArm>,
    },
    Coalesce {
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    /// `bs_mix(h, v)` checksum accumulator helper.
    HashMix(Box<Expr>, Box<Expr>),
    /// Reference to a top-level `const` declared in this program (slot-prefixed in batch mode).
    ConstRef(String),
    /// Reference to `std.<prim>.black_box(expr)` to prevent trivial folding in EMI/const-parity tests.
    BlackBox(PrimTy, Box<Expr>),
    /// Reference to a `view` slice of a string or Vec (`expr.view_of()` or `s[lo..hi]`).
    StrSliceView {
        base: Box<Expr>,
        lo: Box<Expr>,
        hi: Box<Expr>,
    },
    /// Explicit `move place` expression.
    MovePlace(Place),
    /// Structured concurrency `fork { ... }` task spawn expression.
    Fork(Box<Block>),
    /// Structured concurrency `all { e1, e2, ... }` concurrent tuple join expression.
    All(Vec<Expr>),
    /// `scope { ... }` in expression position returning tail value.
    ScopeExpr {
        max_concurrency: Option<u32>,
        body: Box<Block>,
    },
    /// `provide { Layer } { ... }` in expression position returning tail value.
    ProvideExpr {
        layer: String,
        body: Box<Block>,
    },
    /// Blood closure literal `{ p1, mut p2 => body }`.
    Closure {
        params: Vec<(ParamMode, String)>,
        body: Box<Block>,
    },
}

/// Multi-file Blood package AST representation for AST-driven incremental cache fuzzing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultiFileStep {
    pub label: String,
    pub files: Vec<(String, String)>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultiFileScenario {
    pub seed: u64,
    pub summary: String,
    pub steps: Vec<MultiFileStep>,
}
