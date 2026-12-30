//! Unified Orthogonal Blood AST Generator + Interval-Tracked Checked Arithmetic (`ortho-ast`).
//!
//! Instead of siloed single-feature templates hiding behind wrapping `SafeMath` wrappers,
//! `ortho_ast` synthesizes ONE interconnected `bs_ast::Program` where Blood's deepest
//! compiler passes interact directly:
//! - Refined types (`where self < N`, `where self >= 1 && self <= M`) inside generic structs,
//!   over-aligned `@repr(C)` structs, and RAW array indices / divisors
//! - Generic structs (`Wrap<T>`, `PairBox<A, B>`) + generic non-nullable enum (`Choice<A, B>`)
//!   with `view Choice<A, str>` payload projection (`#12318` surface)
//! - User traits (`Hashable`) with both value-form (`x.score()`) and type-form (`T.tag_id()`)
//!   methods + blanket/generic impls (`impl<T: Hashable> Hashable for Wrap<T>`)
//! - `@align(32/64)` `@repr(C)` structs carrying `simd<i32, 4>` + refined types passed through
//!   generics, closures, and `Box<T>`
//! - Generic higher-order capturing closures with `mut` re-passing (`#12350` surface)
//! - `provide { std.mem.Arena }` combined with generic `view T` and arena-allocated slices
//! - Static `Interval`-tracked **RAW checked `+ - * / % << >>`** and **RAW `arr[i]`** across
//!   signed/unsigned narrow and wide integer types, forcing Blood's BIR numeric prover and
//!   bounds-check elimination passes to fire on every generated program!

use crate::ctx::{GenCtx, Interval, VarState};
use bs_ast::{
    AssignOp, BinOp, Block, CallArg, CaseUnit, EnumDef, EnumId, Expr, FieldDef, FnAttrs, FnDecl,
    ImplDef, ImplMethodDef, Literal, MatchArm, Param, ParamMode, Pattern, Place, PrimTy, Program,
    RefinedDef, RefinedId, Stmt, StructDef, StructId, TraitDef, TraitMethodDef, Ty, TypeTable,
    VariantDef,
};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Entry point for `Campaign::OrthoAst` (runs across ALL backends: VM, LLVM, x64, LLVM-IR, WASM32, ASan).
pub fn generate_ortho_ast_case(seed: u64) -> CaseUnit {
    CaseUnit::from_program(generate_ortho_ast_program_opts(seed, false))
}

/// Entry point for `Campaign::OrthoConc` (same unified orthogonal AST + `@align(32/64)` & generic `Wrap<AlignedBlock>`
/// inside `scope`/`fork`/`all`, comparing `Tasks.Deterministic == PoolTasks` — `#12046` surface).
pub fn generate_ortho_conc_case(seed: u64) -> CaseUnit {
    CaseUnit::from_program(generate_ortho_ast_program_opts(seed, true))
}

/// Deterministically synthesize a unified orthogonal Blood `Program` AST.
pub fn generate_ortho_ast_program(seed: u64) -> Program {
    generate_ortho_ast_program_opts(seed, false)
}

pub fn generate_ortho_ast_program_opts(seed: u64, with_concurrency: bool) -> Program {
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x0A74_0A57_9E37_79B9u64);
    let mut tt = TypeTable::default();
    let mut tags = vec![
        "ortho-ast".to_string(),
        "generics".to_string(),
        "traits".to_string(),
        "refined".to_string(),
        "interval-prover".to_string(),
        "simd".to_string(),
        "arena".to_string(),
        "closure-mut".to_string(),
        "view-enum".to_string(),
    ];

    let arr_len: usize = rng.gen_range(4..=7);
    let span_hi: i32 = rng.gen_range(32..=96);
    let align_val: u32 = if rng.gen_bool(0.5) { 32 } else { 64 };
    let inline_fold = rng.gen_bool(0.5);
    let inline_mut_ho = rng.gen_bool(0.5);
    let use_simd_select = rng.gen_bool(0.6);
    tags.push(format!("align-{align_val}"));
    tags.push(format!("arr-{arr_len}"));

    // =========================================================================
    // 1. Refined Types: SmallIdx (0..arr_len), PosSpan (1..=span_hi)
    // =========================================================================
    let small_idx_id: RefinedId = tt.add_refined(RefinedDef {
        id: 0,
        name: "SmallIdx".into(),
        is_pub: true,
        base_ty: PrimTy::U64,
        pred: Expr::Binary(
            BinOp::Lt,
            Box::new(Expr::Place(Place::var("self"))),
            Box::new(Expr::Lit(Literal::U64(arr_len as u64))),
        ),
    });

    let pos_span_id: RefinedId = tt.add_refined(RefinedDef {
        id: 0,
        name: "PosSpan".into(),
        is_pub: true,
        base_ty: PrimTy::I32,
        pred: Expr::Binary(
            BinOp::LogAnd,
            Box::new(Expr::Binary(
                BinOp::Ge,
                Box::new(Expr::Place(Place::var("self"))),
                Box::new(Expr::Lit(Literal::I32(1))),
            )),
            Box::new(Expr::Binary(
                BinOp::Le,
                Box::new(Expr::Place(Place::var("self"))),
                Box::new(Expr::Lit(Literal::I32(span_hi))),
            )),
        ),
    });

    // =========================================================================
    // 2. Unified Type Graph: AlignedBlock (@align + @repr(C) + simd + refined),
    //    Wrap<T>, PairBox<A, B>, non-nullable Choice<A, B>, OrthoErr
    // =========================================================================
    let aligned_id: StructId = tt.add_struct(StructDef {
        id: 0,
        name: "AlignedBlock".into(),
        is_pub: true,
        type_params: vec![],
        repr_c: true,
        align: Some(align_val),
        derive_copy: true,
        derive_eq: false,
        derive_show: false,
        fields: vec![
            FieldDef {
                name: "lane".into(),
                ty: Ty::Simd(PrimTy::I32, 4),
                is_pub: true,
                default_expr: None,
            },
            FieldDef {
                name: "tag".into(),
                ty: Ty::u64(),
                is_pub: true,
                default_expr: None,
            },
            FieldDef {
                name: "off".into(),
                ty: Ty::Prim(PrimTy::I32),
                is_pub: true,
                default_expr: None,
            },
            FieldDef {
                name: "idx".into(),
                ty: Ty::Refined(small_idx_id),
                is_pub: true,
                default_expr: None,
            },
        ],
    });

    let wrap_id: StructId = tt.add_struct(StructDef {
        id: 0,
        name: "Wrap".into(),
        is_pub: true,
        type_params: vec!["T".into()],
        repr_c: false,
        align: None,
        derive_copy: false,
        derive_eq: false,
        derive_show: false,
        fields: vec![
            FieldDef {
                name: "val".into(),
                ty: Ty::TypeParam("T".into()),
                is_pub: true,
                default_expr: None,
            },
            FieldDef {
                name: "salt".into(),
                ty: Ty::u64(),
                is_pub: true,
                default_expr: None,
            },
            FieldDef {
                name: "idx".into(),
                ty: Ty::Refined(small_idx_id),
                is_pub: true,
                default_expr: None,
            },
        ],
    });

    let pair_id: StructId = tt.add_struct(StructDef {
        id: 0,
        name: "PairBox".into(),
        is_pub: true,
        type_params: vec!["A".into(), "B".into()],
        repr_c: false,
        align: None,
        derive_copy: false,
        derive_eq: false,
        derive_show: false,
        fields: vec![
            FieldDef {
                name: "left".into(),
                ty: Ty::TypeParam("A".into()),
                is_pub: true,
                default_expr: None,
            },
            FieldDef {
                name: "right".into(),
                ty: Ty::TypeParam("B".into()),
                is_pub: true,
                default_expr: None,
            },
            FieldDef {
                name: "code".into(),
                ty: Ty::Prim(PrimTy::U32),
                is_pub: true,
                default_expr: None,
            },
        ],
    });

    // Non-nullable generic enum (BOTH variants carry payloads -> exercises view E niche/payload IR!)
    let choice_id: EnumId = tt.add_enum(EnumDef {
        id: 0,
        name: "Choice".into(),
        is_pub: true,
        type_params: vec!["A".into(), "B".into()],
        is_error: false,
        derive_copy: false,
        derive_eq: false,
        derive_show: false,
        variants: vec![
            VariantDef {
                name: "Left".into(),
                fields: vec![
                    FieldDef {
                        name: "val".into(),
                        ty: Ty::TypeParam("A".into()),
                        is_pub: true,
                        default_expr: None,
                    },
                    FieldDef {
                        name: "bias".into(),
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
                        name: "val".into(),
                        ty: Ty::TypeParam("B".into()),
                        is_pub: true,
                        default_expr: None,
                    },
                    FieldDef {
                        name: "label".into(),
                        ty: Ty::str_ty(),
                        is_pub: true,
                        default_expr: None,
                    },
                    FieldDef {
                        name: "span".into(),
                        ty: Ty::Refined(pos_span_id),
                        is_pub: true,
                        default_expr: None,
                    },
                ],
            },
        ],
    });

    let err_id: EnumId = tt.add_enum(EnumDef {
        id: 0,
        name: "OrthoErr".into(),
        is_pub: true,
        type_params: vec![],
        is_error: true,
        derive_copy: false,
        derive_eq: false,
        derive_show: false,
        variants: vec![
            VariantDef {
                name: "Tiny".into(),
                fields: vec![FieldDef {
                    name: "code".into(),
                    ty: Ty::u64(),
                    is_pub: true,
                    default_expr: None,
                }],
            },
            VariantDef {
                name: "Wide".into(),
                fields: vec![
                    FieldDef {
                        name: "msg".into(),
                        ty: Ty::str_ty(),
                        is_pub: true,
                        default_expr: None,
                    },
                    FieldDef {
                        name: "hi".into(),
                        ty: Ty::u64(),
                        is_pub: true,
                        default_expr: None,
                    },
                    FieldDef {
                        name: "span".into(),
                        ty: Ty::Refined(pos_span_id),
                        is_pub: true,
                        default_expr: None,
                    },
                ],
            },
        ],
    });

    // =========================================================================
    // 3. User Trait `Hashable` + Concrete & Generic Blanket Impls
    // =========================================================================
    tt.add_trait(TraitDef {
        id: 0,
        name: "Hashable".into(),
        is_pub: true,
        type_params: vec![],
        methods: vec![
            TraitMethodDef {
                name: "score".into(),
                params: vec![Param {
                    name: "s".into(),
                    ty: Ty::TypeParam("Self".into()),
                    mode: ParamMode::Borrow,
                }],
                ret_ty: Ty::u64(),
                default_body: None,
            },
            TraitMethodDef {
                name: "tag_id".into(),
                params: vec![],
                ret_ty: Ty::u64(),
                default_body: None,
            },
        ],
    });

    // impl Hashable for u64
    tt.add_impl(ImplDef {
        type_params: vec![],
        trait_name: "Hashable".into(),
        target_ty: Ty::u64(),
        methods: vec![
            ImplMethodDef {
                name: "score".into(),
                params: vec![Param {
                    name: "s".into(),
                    ty: Ty::u64(),
                    mode: ParamMode::Borrow,
                }],
                ret_ty: Ty::u64(),
                body: Block::with_tail(
                    vec![],
                    Expr::HashMix(
                        Box::new(Expr::Lit(Literal::U64(0x1111_2222u64))),
                        Box::new(Expr::Place(Place::var("s"))),
                    ),
                ),
            },
            ImplMethodDef {
                name: "tag_id".into(),
                params: vec![],
                ret_ty: Ty::u64(),
                body: Block::with_tail(vec![], Expr::Lit(Literal::U64(101))),
            },
        ],
    });

    // impl Hashable for str
    tt.add_impl(ImplDef {
        type_params: vec![],
        trait_name: "Hashable".into(),
        target_ty: Ty::str_ty(),
        methods: vec![
            ImplMethodDef {
                name: "score".into(),
                params: vec![Param {
                    name: "s".into(),
                    ty: Ty::str_ty(),
                    mode: ParamMode::Borrow,
                }],
                ret_ty: Ty::u64(),
                body: Block::with_tail(
                    vec![],
                    Expr::BuiltinCall {
                        path: "bs_hash_str".into(),
                        is_service: false,
                        args: vec![CallArg::borrow(Expr::Place(Place::var("s")))],
                        try_q: false,
                    },
                ),
            },
            ImplMethodDef {
                name: "tag_id".into(),
                params: vec![],
                ret_ty: Ty::u64(),
                body: Block::with_tail(vec![], Expr::Lit(Literal::U64(202))),
            },
        ],
    });

    // impl Hashable for AlignedBlock (hashes simd lanes + tag + off + refined idx)
    tt.add_impl(ImplDef {
        type_params: vec![],
        trait_name: "Hashable".into(),
        target_ty: Ty::Struct(aligned_id),
        methods: vec![
            ImplMethodDef {
                name: "score".into(),
                params: vec![Param {
                    name: "s".into(),
                    ty: Ty::Struct(aligned_id),
                    mode: ParamMode::Borrow,
                }],
                ret_ty: Ty::u64(),
                body: Block::with_tail(
                    vec![
                        Stmt::Let {
                            name: "lanes".into(),
                            ty: Ty::Array(Box::new(Ty::Prim(PrimTy::I32)), 4),
                            init: Expr::BuiltinCall {
                                path: "std.simd.i32x4.to_array".into(),
                                is_service: false,
                                args: vec![CallArg::borrow(Expr::Place(
                                    Place::var("s").field("lane"),
                                ))],
                                try_q: false,
                            },
                        },
                        Stmt::Let {
                            name: "h".into(),
                            ty: Ty::u64(),
                            init: Expr::HashMix(
                                Box::new(Expr::Place(Place::var("s").field("tag"))),
                                Box::new(Expr::Cast {
                                    expr: Box::new(Expr::Place(Place::var("s").field("off"))),
                                    target: PrimTy::U64,
                                }),
                            ),
                        },
                        Stmt::ForRange {
                            var: "k".into(),
                            start: Expr::Lit(Literal::U64(0)),
                            end: Expr::Lit(Literal::U64(4)),
                            inclusive: false,
                            body: Block::from_stmts(vec![Stmt::Assign {
                                place: Place::var("h"),
                                op: AssignOp::Assign,
                                value: Expr::HashMix(
                                    Box::new(Expr::Place(Place::var("h"))),
                                    Box::new(Expr::Cast {
                                        expr: Box::new(Expr::Place(
                                            Place::var("lanes")
                                                .index(Expr::Place(Place::var("k"))),
                                        )),
                                        target: PrimTy::U64,
                                    }),
                                ),
                            }]),
                        },
                        Stmt::Let {
                            name: "raw_idx".into(),
                            ty: Ty::u64(),
                            init: Expr::Place(Place::var("s").field("idx")),
                        },
                    ],
                    Expr::HashMix(
                        Box::new(Expr::Place(Place::var("h"))),
                        Box::new(Expr::Place(Place::var("raw_idx"))),
                    ),
                ),
            },
            ImplMethodDef {
                name: "tag_id".into(),
                params: vec![],
                ret_ty: Ty::u64(),
                body: Block::with_tail(vec![], Expr::Lit(Literal::U64(303))),
            },
        ],
    });

    // impl<T: Hashable> Hashable for Wrap<T>
    tt.add_impl(ImplDef {
        type_params: vec![("T".into(), vec!["Hashable".into()])],
        trait_name: "Hashable".into(),
        target_ty: Ty::GenericStruct(wrap_id, vec![Ty::TypeParam("T".into())]),
        methods: vec![
            ImplMethodDef {
                name: "score".into(),
                params: vec![Param {
                    name: "s".into(),
                    ty: Ty::GenericStruct(wrap_id, vec![Ty::TypeParam("T".into())]),
                    mode: ParamMode::Borrow,
                }],
                ret_ty: Ty::u64(),
                body: Block::with_tail(
                    vec![
                        Stmt::Let {
                            name: "iv".into(),
                            ty: Ty::u64(),
                            init: Expr::MethodCall {
                                receiver: Box::new(Expr::Place(Place::var("s").field("val"))),
                                method: "score".into(),
                                args: vec![],
                                try_q: false,
                            },
                        },
                        Stmt::Let {
                            name: "ti".into(),
                            ty: Ty::u64(),
                            init: Expr::AssocCall {
                                ty: Ty::TypeParam("T".into()),
                                method: "tag_id".into(),
                                type_args: vec![],
                                args: vec![],
                                try_q: false,
                            },
                        },
                        Stmt::Let {
                            name: "raw_i".into(),
                            ty: Ty::u64(),
                            init: Expr::Place(Place::var("s").field("idx")),
                        },
                    ],
                    Expr::HashMix(
                        Box::new(Expr::HashMix(
                            Box::new(Expr::Place(Place::var("iv"))),
                            Box::new(Expr::Place(Place::var("ti"))),
                        )),
                        Box::new(Expr::Binary(
                            BinOp::BitXor,
                            Box::new(Expr::Place(Place::var("s").field("salt"))),
                            Box::new(Expr::Place(Place::var("raw_i"))),
                        )),
                    ),
                ),
            },
            ImplMethodDef {
                name: "tag_id".into(),
                params: vec![],
                ret_ty: Ty::u64(),
                body: Block::with_tail(
                    vec![],
                    Expr::HashMix(
                        Box::new(Expr::Lit(Literal::U64(404))),
                        Box::new(Expr::AssocCall {
                            ty: Ty::TypeParam("T".into()),
                            method: "tag_id".into(),
                            type_args: vec![],
                            args: vec![],
                            try_q: false,
                        }),
                    ),
                ),
            },
        ],
    });

    // impl<A: Hashable, B: Hashable> Hashable for PairBox<A, B>
    tt.add_impl(ImplDef {
        type_params: vec![
            ("A".into(), vec!["Hashable".into()]),
            ("B".into(), vec!["Hashable".into()]),
        ],
        trait_name: "Hashable".into(),
        target_ty: Ty::GenericStruct(
            pair_id,
            vec![Ty::TypeParam("A".into()), Ty::TypeParam("B".into())],
        ),
        methods: vec![
            ImplMethodDef {
                name: "score".into(),
                params: vec![Param {
                    name: "s".into(),
                    ty: Ty::GenericStruct(
                        pair_id,
                        vec![Ty::TypeParam("A".into()), Ty::TypeParam("B".into())],
                    ),
                    mode: ParamMode::Borrow,
                }],
                ret_ty: Ty::u64(),
                body: Block::with_tail(
                    vec![
                        Stmt::Let {
                            name: "hl".into(),
                            ty: Ty::u64(),
                            init: Expr::MethodCall {
                                receiver: Box::new(Expr::Place(Place::var("s").field("left"))),
                                method: "score".into(),
                                args: vec![],
                                try_q: false,
                            },
                        },
                        Stmt::Let {
                            name: "hr".into(),
                            ty: Ty::u64(),
                            init: Expr::MethodCall {
                                receiver: Box::new(Expr::Place(Place::var("s").field("right"))),
                                method: "score".into(),
                                args: vec![],
                                try_q: false,
                            },
                        },
                    ],
                    Expr::HashMix(
                        Box::new(Expr::HashMix(
                            Box::new(Expr::Place(Place::var("hl"))),
                            Box::new(Expr::Place(Place::var("hr"))),
                        )),
                        Box::new(Expr::Cast {
                            expr: Box::new(Expr::Place(Place::var("s").field("code"))),
                            target: PrimTy::U64,
                        }),
                    ),
                ),
            },
            ImplMethodDef {
                name: "tag_id".into(),
                params: vec![],
                ret_ty: Ty::u64(),
                body: Block::with_tail(
                    vec![],
                    Expr::HashMix(
                        Box::new(Expr::AssocCall {
                            ty: Ty::TypeParam("A".into()),
                            method: "tag_id".into(),
                            type_args: vec![],
                            args: vec![],
                            try_q: false,
                        }),
                        Box::new(Expr::AssocCall {
                            ty: Ty::TypeParam("B".into()),
                            method: "tag_id".into(),
                            type_args: vec![],
                            args: vec![],
                            try_q: false,
                        }),
                    ),
                ),
            },
        ],
    });

    // =========================================================================
    // 4. Interconnected Generic, Prover, View-Enum, Closure, & Arena Functions
    // =========================================================================
    let mut functions = Vec::with_capacity(8);

    // Fn 1: fold_generic<A: Hashable, B: Hashable>
    functions.push(FnDecl {
        name: "fold_generic".into(),
        is_pub: true,
        attrs: FnAttrs {
            inline: inline_fold,
            overflow_wrap: false,
        },
        type_params: vec![
            ("A".into(), vec!["Hashable".into()]),
            ("B".into(), vec!["Hashable".into()]),
        ],
        params: vec![
            Param {
                name: "a".into(),
                ty: Ty::TypeParam("A".into()),
                mode: ParamMode::Borrow,
            },
            Param {
                name: "b".into(),
                ty: Ty::TypeParam("B".into()),
                mode: ParamMode::Borrow,
            },
            Param {
                name: "salt".into(),
                ty: Ty::u64(),
                mode: ParamMode::Borrow,
            },
        ],
        ret_ty: Ty::u64(),
        return_origins: vec![],
        needs: vec![],
        fails: vec![],
        requires: None,
        ensures: None,
        is_const_eligible: false,
        body: Block::with_tail(
            vec![
                Stmt::Let {
                    name: "h".into(),
                    ty: Ty::u64(),
                    init: Expr::HashMix(
                        Box::new(Expr::Place(Place::var("salt"))),
                        Box::new(Expr::MethodCall {
                            receiver: Box::new(Expr::Place(Place::var("a"))),
                            method: "score".into(),
                            args: vec![],
                            try_q: false,
                        }),
                    ),
                },
                Stmt::Assign {
                    place: Place::var("h"),
                    op: AssignOp::Assign,
                    value: Expr::HashMix(
                        Box::new(Expr::Place(Place::var("h"))),
                        Box::new(Expr::MethodCall {
                            receiver: Box::new(Expr::Place(Place::var("b"))),
                            method: "score".into(),
                            args: vec![],
                            try_q: false,
                        }),
                    ),
                },
                Stmt::Assign {
                    place: Place::var("h"),
                    op: AssignOp::Assign,
                    value: Expr::HashMix(
                        Box::new(Expr::Place(Place::var("h"))),
                        Box::new(Expr::Binary(
                            BinOp::BitXor,
                            Box::new(Expr::AssocCall {
                                ty: Ty::TypeParam("A".into()),
                                method: "tag_id".into(),
                                type_args: vec![],
                                args: vec![],
                                try_q: false,
                            }),
                            Box::new(Expr::AssocCall {
                                ty: Ty::TypeParam("B".into()),
                                method: "tag_id".into(),
                                type_args: vec![],
                                args: vec![],
                                try_q: false,
                            }),
                        )),
                    ),
                },
            ],
            Expr::Place(Place::var("h")),
        ),
    });

    // Fn 2: peek_choice<A: Hashable>(c: view Choice<A, str>, extra: u64) -> u64
    // Exercises `view E` projection on a non-nullable generic enum (#12318 class)!
    functions.push(FnDecl {
        name: "peek_choice".into(),
        is_pub: true,
        attrs: FnAttrs::default(),
        type_params: vec![("A".into(), vec!["Hashable".into()])],
        params: vec![
            Param {
                name: "c".into(),
                ty: Ty::View(Box::new(Ty::GenericEnum(
                    choice_id,
                    vec![Ty::TypeParam("A".into()), Ty::str_ty()],
                ))),
                mode: ParamMode::Borrow,
            },
            Param {
                name: "extra".into(),
                ty: Ty::u64(),
                mode: ParamMode::Borrow,
            },
        ],
        ret_ty: Ty::u64(),
        return_origins: vec![],
        needs: vec![],
        fails: vec![],
        requires: None,
        ensures: None,
        is_const_eligible: false,
        body: Block::with_tail(
            vec![
                Stmt::Let {
                    name: "out".into(),
                    ty: Ty::u64(),
                    init: Expr::Place(Place::var("extra")),
                },
                Stmt::Match {
                    scrutinee: Expr::Place(Place::var("c")),
                    arms: vec![
                        MatchArm {
                            pat: Pattern::LeadingDotVariant {
                                variant: "Left".into(),
                                bindings: vec![
                                    ("val".into(), "lv".into()),
                                    ("bias".into(), "lb".into()),
                                ],
                            },
                            guard: None,
                            body: Block::from_stmts(vec![Stmt::Assign {
                                place: Place::var("out"),
                                op: AssignOp::Assign,
                                value: Expr::HashMix(
                                    Box::new(Expr::HashMix(
                                        Box::new(Expr::Place(Place::var("out"))),
                                        Box::new(Expr::MethodCall {
                                            receiver: Box::new(Expr::Place(Place::var("lv"))),
                                            method: "score".into(),
                                            args: vec![],
                                            try_q: false,
                                        }),
                                    )),
                                    Box::new(Expr::Place(Place::var("lb"))),
                                ),
                            }]),
                        },
                        MatchArm {
                            pat: Pattern::LeadingDotVariant {
                                variant: "Right".into(),
                                bindings: vec![
                                    ("val".into(), "rv".into()),
                                    ("label".into(), "rl".into()),
                                    ("span".into(), "rs".into()),
                                ],
                            },
                            guard: None,
                            body: Block::from_stmts(vec![
                                Stmt::Let {
                                    name: "sp_i32".into(),
                                    ty: Ty::Prim(PrimTy::I32),
                                    init: Expr::Place(Place::var("rs")),
                                },
                                Stmt::Assign {
                                    place: Place::var("out"),
                                    op: AssignOp::Assign,
                                    value: Expr::HashMix(
                                        Box::new(Expr::HashMix(
                                            Box::new(Expr::BuiltinCall {
                                                path: "bs_hash_view".into(),
                                                is_service: false,
                                                args: vec![CallArg::borrow(Expr::Place(
                                                    Place::var("rv"),
                                                ))],
                                                try_q: false,
                                            }),
                                            Box::new(Expr::BuiltinCall {
                                                path: "bs_hash_view".into(),
                                                is_service: false,
                                                args: vec![CallArg::borrow(Expr::Place(
                                                    Place::var("rl"),
                                                ))],
                                                try_q: false,
                                            }),
                                        )),
                                        Box::new(Expr::Cast {
                                            expr: Box::new(Expr::Place(Place::var("sp_i32"))),
                                            target: PrimTy::U64,
                                        }),
                                    ),
                                },
                            ]),
                        },
                    ],
                },
            ],
            Expr::Place(Place::var("out")),
        ),
    });

    // Fn 3a: mutate_in_place<T: Hashable>(mut target: T, salt: u64, f: (mut T, u64) -> u64) -> u64
    // Exercises generic higher-order capturing closures with `mut` re-passing (#12350 surface)!
    // Note: Blood forbids `@inline` on a function invoking a stack closure at multiple call sites.
    functions.push(FnDecl {
        name: "mutate_in_place".into(),
        is_pub: true,
        attrs: FnAttrs {
            inline: false,
            overflow_wrap: false,
        },
        type_params: vec![("T".into(), vec!["Hashable".into()])],
        params: vec![
            Param {
                name: "target".into(),
                ty: Ty::TypeParam("T".into()),
                mode: ParamMode::Mut,
            },
            Param {
                name: "salt".into(),
                ty: Ty::u64(),
                mode: ParamMode::Borrow,
            },
            Param {
                name: "f".into(),
                ty: Ty::ClosureTy(
                    vec![
                        (ParamMode::Mut, Ty::TypeParam("T".into())),
                        (ParamMode::Borrow, Ty::u64()),
                    ],
                    Box::new(Ty::u64()),
                ),
                mode: ParamMode::Borrow,
            },
        ],
        ret_ty: Ty::u64(),
        return_origins: vec![],
        needs: vec![],
        fails: vec![],
        requires: None,
        ensures: None,
        is_const_eligible: false,
        body: Block::with_tail(
            vec![
                Stmt::Let {
                    name: "r1".into(),
                    ty: Ty::u64(),
                    init: Expr::BuiltinCall {
                        path: "f".into(),
                        is_service: false,
                        args: vec![
                            CallArg::by_mut(Expr::Place(Place::var("target"))),
                            CallArg::borrow(Expr::Place(Place::var("salt"))),
                        ],
                        try_q: false,
                    },
                },
                Stmt::Let {
                    name: "mid".into(),
                    ty: Ty::u64(),
                    init: Expr::MethodCall {
                        receiver: Box::new(Expr::Place(Place::var("target"))),
                        method: "score".into(),
                        args: vec![],
                        try_q: false,
                    },
                },
                Stmt::Let {
                    name: "r2".into(),
                    ty: Ty::u64(),
                    init: Expr::BuiltinCall {
                        path: "f".into(),
                        is_service: false,
                        args: vec![
                            CallArg::by_mut(Expr::Place(Place::var("target"))),
                            CallArg::borrow(Expr::HashMix(
                                Box::new(Expr::Place(Place::var("r1"))),
                                Box::new(Expr::Place(Place::var("mid"))),
                            )),
                        ],
                        try_q: false,
                    },
                },
            ],
            Expr::HashMix(
                Box::new(Expr::Place(Place::var("r1"))),
                Box::new(Expr::Place(Place::var("r2"))),
            ),
        ),
    });

    // Fn 3b: transform_owned<T: Hashable>(move target: T, salt: u64, f: (mut T, u64) -> u64) -> (T, u64)
    functions.push(FnDecl {
        name: "transform_owned".into(),
        is_pub: true,
        attrs: FnAttrs {
            inline: !inline_mut_ho,
            overflow_wrap: false,
        },
        type_params: vec![("T".into(), vec!["Hashable".into()])],
        params: vec![
            Param {
                name: "target".into(),
                ty: Ty::TypeParam("T".into()),
                mode: ParamMode::Move,
            },
            Param {
                name: "salt".into(),
                ty: Ty::u64(),
                mode: ParamMode::Borrow,
            },
            Param {
                name: "f".into(),
                ty: Ty::ClosureTy(
                    vec![
                        (ParamMode::Mut, Ty::TypeParam("T".into())),
                        (ParamMode::Borrow, Ty::u64()),
                    ],
                    Box::new(Ty::u64()),
                ),
                mode: ParamMode::Borrow,
            },
        ],
        ret_ty: Ty::Tuple(vec![Ty::TypeParam("T".into()), Ty::u64()]),
        return_origins: vec![],
        needs: vec![],
        fails: vec![],
        requires: None,
        ensures: None,
        is_const_eligible: false,
        body: Block::with_tail(
            vec![Stmt::Let {
                name: "res".into(),
                ty: Ty::u64(),
                init: Expr::BuiltinCall {
                    path: "f".into(),
                    is_service: false,
                    args: vec![
                        CallArg::by_mut(Expr::Place(Place::var("target"))),
                        CallArg::borrow(Expr::Place(Place::var("salt"))),
                    ],
                    try_q: false,
                },
            }],
            Expr::TupleLit(vec![
                Expr::MovePlace(Place::var("target")),
                Expr::Place(Place::var("res")),
            ]),
        ),
    });

    // Fn 4: arena_view_generic<T: Hashable>(x: T, label: view str, n: u64, salt: u64) -> u64
    // Combines `provide { std.mem.Arena }` with generic borrow `T`, `view str`, and raw checked indexing!
    functions.push(FnDecl {
        name: "arena_view_generic".into(),
        is_pub: true,
        attrs: FnAttrs::default(),
        type_params: vec![("T".into(), vec!["Hashable".into()])],
        params: vec![
            Param {
                name: "x".into(),
                ty: Ty::TypeParam("T".into()),
                mode: ParamMode::Borrow,
            },
            Param {
                name: "label".into(),
                ty: Ty::View(Box::new(Ty::str_ty())),
                mode: ParamMode::Borrow,
            },
            Param {
                name: "n".into(),
                ty: Ty::u64(),
                mode: ParamMode::Borrow,
            },
            Param {
                name: "salt".into(),
                ty: Ty::u64(),
                mode: ParamMode::Borrow,
            },
        ],
        ret_ty: Ty::u64(),
        return_origins: vec![],
        needs: vec![],
        fails: vec![],
        requires: Some(Expr::Binary(
            BinOp::LogAnd,
            Box::new(Expr::Binary(
                BinOp::Ge,
                Box::new(Expr::Place(Place::var("n"))),
                Box::new(Expr::Lit(Literal::U64(1))),
            )),
            Box::new(Expr::Binary(
                BinOp::Le,
                Box::new(Expr::Place(Place::var("n"))),
                Box::new(Expr::Lit(Literal::U64(16))),
            )),
        )),
        ensures: None,
        is_const_eligible: false,
        body: Block::with_tail(
            vec![],
            Expr::ProvideExpr {
                layer: "std.mem.Arena".into(),
                body: Box::new(Block::with_tail(
                    vec![
                        Stmt::Let {
                            name: "base".into(),
                            ty: Ty::u64(),
                            init: Expr::HashMix(
                                Box::new(Expr::MethodCall {
                                    receiver: Box::new(Expr::Place(Place::var("x"))),
                                    method: "score".into(),
                                    args: vec![],
                                    try_q: false,
                                }),
                                Box::new(Expr::BuiltinCall {
                                    path: "bs_hash_view".into(),
                                    is_service: false,
                                    args: vec![CallArg::borrow(Expr::Place(Place::var("label")))],
                                    try_q: false,
                                }),
                            ),
                        },
                        Stmt::Let {
                            name: "xs".into(),
                            ty: Ty::Inferred,
                            init: Expr::BuiltinCall {
                                path: "std.slice.new<u64>".into(),
                                is_service: false,
                                args: vec![
                                    CallArg::borrow(Expr::Place(Place::var("n"))),
                                    CallArg::borrow(Expr::HashMix(
                                        Box::new(Expr::Place(Place::var("base"))),
                                        Box::new(Expr::Place(Place::var("salt"))),
                                    )),
                                ],
                                try_q: false,
                            },
                        },
                        Stmt::Let {
                            name: "acc".into(),
                            ty: Ty::u64(),
                            init: Expr::Place(Place::var("base")),
                        },
                        Stmt::ForRange {
                            var: "i".into(),
                            start: Expr::Lit(Literal::U64(0)),
                            end: Expr::Place(Place::var("n")),
                            inclusive: false,
                            body: Block::from_stmts(vec![Stmt::Assign {
                                place: Place::var("acc"),
                                op: AssignOp::Assign,
                                value: Expr::HashMix(
                                    Box::new(Expr::Place(Place::var("acc"))),
                                    Box::new(Expr::Binary(
                                        BinOp::BitXor,
                                        Box::new(Expr::Place(
                                            Place::var("xs").index(Expr::Place(Place::var("i"))),
                                        )),
                                        Box::new(Expr::Place(Place::var("i"))),
                                    )),
                                ),
                            }]),
                        },
                    ],
                    Expr::Place(Place::var("acc")),
                )),
            },
        ),
    });

    // Fn 5: prover_checked_kernel — INTERVAL-TRACKED RAW CHECKED ARITHMETIC & BOUNDS!
    // Uses GenCtx's `Interval` lattice to emit raw `+ - * / % << >>` and raw `arr[idx]`
    // across i32, u64, and narrow signed/unsigned i16/i8/u8/u16 widths!
    functions.push(build_interval_prover_kernel(
        &mut rng,
        arr_len,
        span_hi,
        small_idx_id,
        pos_span_id,
    ));

    // Fn 6: fallible_ortho — errdefer + defer + fail OrthoErr + generic Wrap<AlignedBlock>
    functions.push(FnDecl {
        name: "fallible_ortho".into(),
        is_pub: true,
        attrs: FnAttrs::default(),
        type_params: vec![],
        params: vec![
            Param {
                name: "w".into(),
                ty: Ty::GenericStruct(wrap_id, vec![Ty::Struct(aligned_id)]),
                mode: ParamMode::Borrow,
            },
            Param {
                name: "sp".into(),
                ty: Ty::Refined(pos_span_id),
                mode: ParamMode::Borrow,
            },
            Param {
                name: "should_fail".into(),
                ty: Ty::bool(),
                mode: ParamMode::Borrow,
            },
        ],
        ret_ty: Ty::u64(),
        return_origins: vec![],
        needs: vec![],
        fails: vec![err_id],
        requires: None,
        ensures: None,
        is_const_eligible: false,
        body: Block::with_tail(
            vec![
                Stmt::Let {
                    name: "h".into(),
                    ty: Ty::u64(),
                    init: Expr::MethodCall {
                        receiver: Box::new(Expr::Place(Place::var("w"))),
                        method: "score".into(),
                        args: vec![],
                        try_q: false,
                    },
                },
                Stmt::Defer {
                    body: Block::from_stmts(vec![Stmt::Assign {
                        place: Place::var("h"),
                        op: AssignOp::BitXorAssign,
                        value: Expr::Lit(Literal::U64(0x55AA_55AAu64)),
                    }]),
                },
                Stmt::ErrDefer {
                    body: Block::from_stmts(vec![Stmt::Assign {
                        place: Place::var("h"),
                        op: AssignOp::BitXorAssign,
                        value: Expr::Lit(Literal::U64(0xBEEF_CAFEu64)),
                    }]),
                },
                Stmt::If {
                    emi_id: Some(0),
                    cond: Expr::Place(Place::var("should_fail")),
                    then_blk: Block::from_stmts(vec![Stmt::Fail(Expr::EnumLit {
                        enum_id: err_id,
                        variant: "Wide".into(),
                        fields: vec![
                            (
                                "msg".into(),
                                Expr::BuiltinCall {
                                    path: "bs_heap_str".into(),
                                    is_service: false,
                                    args: vec![CallArg::borrow(Expr::Place(Place::var("h")))],
                                    try_q: false,
                                },
                            ),
                            ("hi".into(), Expr::Place(Place::var("h"))),
                            ("span".into(), Expr::Place(Place::var("sp"))),
                        ],
                    })]),
                    else_blk: None,
                },
            ],
            Expr::Place(Place::var("h")),
        ),
    });

    // =========================================================================
    // 5. Entry Driver `case_main`: Composes Every Orthogonal Axis Together!
    // =========================================================================
    let entry = build_ortho_entry(
        &mut rng,
        arr_len,
        span_hi,
        use_simd_select,
        with_concurrency,
        small_idx_id,
        pos_span_id,
        aligned_id,
        wrap_id,
        pair_id,
        choice_id,
        err_id,
    );
    functions.push(entry);

    if with_concurrency {
        tags.push("ortho-conc".to_string());
        tags.push("align-fork".to_string());
    }

    Program {
        seed,
        campaign: if with_concurrency {
            "ortho-conc".to_string()
        } else {
            "ortho-ast".to_string()
        },
        tags,
        namespace: "bsfuzz".to_string(),
        types: tt,
        consts: vec![],
        functions,
        entry_fn: "case_main".to_string(),
        const_checks: vec![],
        compare_pool_in_test: with_concurrency,
        emit_main: true,
        extra_decls: vec![],
    }
}

/// Synthesize `prover_checked_kernel` using `GenCtx`'s static `Interval` lattice to emit
/// randomized RAW checked `+`, `-`, `*`, `/`, `%`, `<<`, `>>` and RAW `arr[i]` expressions!
fn build_interval_prover_kernel(
    rng: &mut ChaCha8Rng,
    arr_len: usize,
    span_hi: i32,
    small_idx_id: RefinedId,
    pos_span_id: RefinedId,
) -> FnDecl {
    let mut ctx = GenCtx::new(Ty::u64());
    ctx.add_var_with_interval(
        "a".into(),
        Ty::Prim(PrimTy::I32),
        VarState::BorrowParam,
        Some(Interval::range(-500, 500)),
    );
    ctx.add_var_with_interval(
        "b".into(),
        Ty::Prim(PrimTy::I32),
        VarState::BorrowParam,
        Some(Interval::range(1, 32)),
    );

    let mut stmts = Vec::new();
    // Extract base ints from refined params (with exact known intervals!)
    stmts.push(Stmt::Let {
        name: "idx_u".into(),
        ty: Ty::u64(),
        init: Expr::Place(Place::var("idx")),
    });
    ctx.add_var_with_interval(
        "idx_u".into(),
        Ty::u64(),
        VarState::LiveOwned,
        Some(Interval::range(0, (arr_len as i128) - 1)),
    );

    stmts.push(Stmt::Let {
        name: "sp_i".into(),
        ty: Ty::Prim(PrimTy::I32),
        init: Expr::Place(Place::var("span")),
    });
    ctx.add_var_with_interval(
        "sp_i".into(),
        Ty::Prim(PrimTy::I32),
        VarState::LiveOwned,
        Some(Interval::range(1, span_hi as i128)),
    );

    // RAW array read indexed directly by refined `SmallIdx` AND bitmask-bounded index!
    stmts.push(Stmt::Let {
        name: "acc".into(),
        ty: Ty::u64(),
        init: Expr::Place(Place::var("arr").index(Expr::Place(Place::var("idx")))),
    });

    // Synthesize 5..=8 interval-tracked RAW checked i32 statements (`+ - * / % << >>`)
    let n_steps = rng.gen_range(5..=8);
    let mut i32_vars: Vec<(String, Interval)> = vec![
        ("a".into(), Interval::range(-500, 500)),
        ("b".into(), Interval::range(1, 32)),
        ("sp_i".into(), Interval::range(1, span_hi as i128)),
    ];

    for step in 0..n_steps {
        let vname = format!("iv_{step}");
        let (expr, iv) = gen_interval_i32_expr(rng, &i32_vars, 3);
        stmts.push(Stmt::Let {
            name: vname.clone(),
            ty: Ty::Prim(PrimTy::I32),
            init: expr,
        });
        i32_vars.push((vname.clone(), iv));
        ctx.add_var_with_interval(vname.clone(), Ty::Prim(PrimTy::I32), VarState::LiveOwned, Some(iv));

        // Guarded path-condition interval narrowing (`if iv >= 1 && iv <= 25`) + RAW checked div/rem/shl!
        if step % 2 == 1 {
            let cap = rng.gen_range(8i32..=24);
            let guard = Expr::Binary(
                BinOp::LogAnd,
                Box::new(Expr::Binary(
                    BinOp::Ge,
                    Box::new(Expr::Place(Place::var(&vname))),
                    Box::new(Expr::Lit(Literal::I32(1))),
                )),
                Box::new(Expr::Binary(
                    BinOp::Le,
                    Box::new(Expr::Place(Place::var(&vname))),
                    Box::new(Expr::Lit(Literal::I32(cap))),
                )),
            );
            let sh = rng.gen_range(1i32..=5);
            let then_stmts = vec![
                Stmt::Let {
                    name: format!("q_{step}"),
                    ty: Ty::Prim(PrimTy::I32),
                    init: Expr::Binary(
                        BinOp::Div,
                        Box::new(Expr::Place(Place::var("a"))),
                        Box::new(Expr::Place(Place::var(&vname))),
                    ),
                },
                Stmt::Let {
                    name: format!("r_{step}"),
                    ty: Ty::Prim(PrimTy::I32),
                    init: Expr::Binary(
                        BinOp::Rem,
                        Box::new(Expr::Binary(
                            BinOp::Mul,
                            Box::new(Expr::Place(Place::var("b"))),
                            Box::new(Expr::Lit(Literal::I32(7))),
                        )),
                        Box::new(Expr::Place(Place::var(&vname))),
                    ),
                },
                Stmt::Let {
                    name: format!("s_{step}"),
                    ty: Ty::Prim(PrimTy::I32),
                    init: Expr::Binary(
                        BinOp::Shl,
                        Box::new(Expr::Place(Place::var(&vname))),
                        Box::new(Expr::Lit(Literal::I32(sh))),
                    ),
                },
                Stmt::Assign {
                    place: Place::var("acc"),
                    op: AssignOp::Assign,
                    value: Expr::HashMix(
                        Box::new(Expr::Place(Place::var("acc"))),
                        Box::new(Expr::Cast {
                            expr: Box::new(Expr::Binary(
                                BinOp::Add,
                                Box::new(Expr::Binary(
                                    BinOp::Add,
                                    Box::new(Expr::Place(Place::var(format!("q_{step}")))),
                                    Box::new(Expr::Place(Place::var(format!("r_{step}")))),
                                )),
                                Box::new(Expr::Place(Place::var(format!("s_{step}")))),
                            )),
                            target: PrimTy::U64,
                        }),
                    ),
                },
            ];
            stmts.push(Stmt::If {
                emi_id: Some(1 + step as u32),
                cond: guard,
                then_blk: Block::from_stmts(then_stmts),
                else_blk: Some(Block::from_stmts(vec![Stmt::Assign {
                    place: Place::var("acc"),
                    op: AssignOp::Assign,
                    value: Expr::HashMix(
                        Box::new(Expr::Place(Place::var("acc"))),
                        Box::new(Expr::Cast {
                            expr: Box::new(Expr::Place(Place::var(&vname))),
                            target: PrimTy::U64,
                        }),
                    ),
                }])),
            });
        } else {
            stmts.push(Stmt::Assign {
                place: Place::var("acc"),
                op: AssignOp::Assign,
                value: Expr::HashMix(
                    Box::new(Expr::Place(Place::var("acc"))),
                    Box::new(Expr::Cast {
                        expr: Box::new(Expr::Place(Place::var(&vname))),
                        target: PrimTy::U64,
                    }),
                ),
            });
        }
    }

    // Narrow-width (`i8`, `u8`, `i16`, `u16`) interval-proven RAW checked arithmetic block!
    let n_a = rng.gen_range(-20i8..=20);
    let n_b = rng.gen_range(1i8..=5);
    stmts.push(Stmt::Let {
        name: "na".into(),
        ty: Ty::Prim(PrimTy::I8),
        init: Expr::Lit(Literal::I8(n_a)),
    });
    stmts.push(Stmt::Let {
        name: "nb".into(),
        ty: Ty::Prim(PrimTy::I8),
        init: Expr::Lit(Literal::I8(n_b)),
    });
    stmts.push(Stmt::Let {
        name: "nc".into(),
        ty: Ty::Prim(PrimTy::I8),
        // |na| <= 20, nb in [1, 5] => na * nb in [-100, 100], + nb in [-99, 105] -> fits i8 [-128, 127]!
        init: Expr::Binary(
            BinOp::Add,
            Box::new(Expr::Binary(
                BinOp::Mul,
                Box::new(Expr::Place(Place::var("na"))),
                Box::new(Expr::Place(Place::var("nb"))),
            )),
            Box::new(Expr::Binary(
                BinOp::Div,
                Box::new(Expr::Place(Place::var("na"))),
                Box::new(Expr::Place(Place::var("nb"))),
            )),
        ),
    });
    stmts.push(Stmt::Let {
        name: "u16_x".into(),
        ty: Ty::Prim(PrimTy::U16),
        init: Expr::Binary(
            BinOp::Add,
            Box::new(Expr::Lit(Literal::U16(rng.gen_range(100..=500)))),
            Box::new(Expr::Binary(
                BinOp::Shl,
                Box::new(Expr::Cast {
                    expr: Box::new(Expr::Place(Place::var("idx_u"))),
                    target: PrimTy::U16,
                }),
                Box::new(Expr::Lit(Literal::U16(rng.gen_range(1..=4)))),
            )),
        ),
    });
    stmts.push(Stmt::Assign {
        place: Place::var("acc"),
        op: AssignOp::Assign,
        value: Expr::HashMix(
            Box::new(Expr::Place(Place::var("acc"))),
            Box::new(Expr::Binary(
                BinOp::BitXor,
                Box::new(Expr::Cast {
                    expr: Box::new(Expr::Place(Place::var("nc"))),
                    target: PrimTy::U64,
                }),
                Box::new(Expr::Cast {
                    expr: Box::new(Expr::Place(Place::var("u16_x"))),
                    target: PrimTy::U64,
                }),
            )),
        ),
    });

    // Interval-proven RAW array indexing loop (`0..arr_len`) + `% arr_len` raw index!
    stmts.push(Stmt::ForRange {
        var: "fi".into(),
        start: Expr::Lit(Literal::U64(0)),
        end: Expr::Lit(Literal::U64(arr_len as u64)),
        inclusive: false,
        body: Block::from_stmts(vec![
            Stmt::Let {
                name: "rot".into(),
                ty: Ty::u64(),
                init: Expr::Binary(
                    BinOp::Rem,
                    Box::new(Expr::Binary(
                        BinOp::Add,
                        Box::new(Expr::Place(Place::var("fi"))),
                        Box::new(Expr::Place(Place::var("idx_u"))),
                    )),
                    Box::new(Expr::Lit(Literal::U64(arr_len as u64))),
                ),
            },
            Stmt::Assign {
                place: Place::var("acc"),
                op: AssignOp::Assign,
                value: Expr::HashMix(
                    Box::new(Expr::Place(Place::var("acc"))),
                    Box::new(Expr::Binary(
                        BinOp::BitXor,
                        Box::new(Expr::Place(
                            Place::var("arr").index(Expr::Place(Place::var("fi"))),
                        )),
                        Box::new(Expr::Place(
                            Place::var("arr").index(Expr::Place(Place::var("rot"))),
                        )),
                    )),
                ),
            },
        ]),
    });

    FnDecl {
        name: "prover_checked_kernel".into(),
        is_pub: true,
        attrs: FnAttrs::default(),
        type_params: vec![],
        params: vec![
            Param {
                name: "a".into(),
                ty: Ty::Prim(PrimTy::I32),
                mode: ParamMode::Borrow,
            },
            Param {
                name: "b".into(),
                ty: Ty::Prim(PrimTy::I32),
                mode: ParamMode::Borrow,
            },
            Param {
                name: "idx".into(),
                ty: Ty::Refined(small_idx_id),
                mode: ParamMode::Borrow,
            },
            Param {
                name: "span".into(),
                ty: Ty::Refined(pos_span_id),
                mode: ParamMode::Borrow,
            },
            Param {
                name: "arr".into(),
                ty: Ty::Array(Box::new(Ty::u64()), arr_len),
                mode: ParamMode::Borrow,
            },
        ],
        ret_ty: Ty::u64(),
        return_origins: vec![],
        needs: vec![],
        fails: vec![],
        requires: Some(Expr::Binary(
            BinOp::LogAnd,
            Box::new(Expr::Binary(
                BinOp::LogAnd,
                Box::new(Expr::Binary(
                    BinOp::Ge,
                    Box::new(Expr::Place(Place::var("a"))),
                    Box::new(Expr::Lit(Literal::I32(-500))),
                )),
                Box::new(Expr::Binary(
                    BinOp::Le,
                    Box::new(Expr::Place(Place::var("a"))),
                    Box::new(Expr::Lit(Literal::I32(500))),
                )),
            )),
            Box::new(Expr::Binary(
                BinOp::LogAnd,
                Box::new(Expr::Binary(
                    BinOp::Ge,
                    Box::new(Expr::Place(Place::var("b"))),
                    Box::new(Expr::Lit(Literal::I32(1))),
                )),
                Box::new(Expr::Binary(
                    BinOp::Le,
                    Box::new(Expr::Place(Place::var("b"))),
                    Box::new(Expr::Lit(Literal::I32(32))),
                )),
            )),
        )),
        ensures: Some((
            "r".into(),
            Expr::Binary(
                BinOp::Ge,
                Box::new(Expr::Place(Place::var("r"))),
                Box::new(Expr::Lit(Literal::U64(0))),
            ),
        )),
        is_const_eligible: false,
        body: Block::with_tail(stmts, Expr::Place(Place::var("acc"))),
    }
}

/// Recursively synthesize a random `i32` expression whose static `Interval` is proven
/// 100% overflow-free, div-by-zero-free, and shift-OOB-free — emitting RAW checked ops!
fn gen_interval_i32_expr(
    rng: &mut ChaCha8Rng,
    vars: &[(String, Interval)],
    depth: usize,
) -> (Expr, Interval) {
    if depth == 0 || rng.gen_bool(0.3) {
        if !vars.is_empty() && rng.gen_bool(0.75) {
            let (name, iv) = &vars[rng.gen_range(0..vars.len())];
            return (Expr::Place(Place::var(name)), *iv);
        }
        let c = rng.gen_range(-64i32..=64);
        return (Expr::Lit(Literal::I32(c)), Interval::point(c as i128));
    }

    let (lhs, liv) = gen_interval_i32_expr(rng, vars, depth - 1);
    let (rhs, riv) = gen_interval_i32_expr(rng, vars, depth - 1);

    // Try candidate raw checked ops in randomized order; accept ONLY if `Interval` proves safety!
    let mut ops = [
        BinOp::Add,
        BinOp::Sub,
        BinOp::Mul,
        BinOp::Div,
        BinOp::Rem,
        BinOp::Shr,
        BinOp::Shl,
    ];
    // Fisher-Yates shuffle
    for i in (1..ops.len()).rev() {
        let j = rng.gen_range(0..=i);
        ops.swap(i, j);
    }

    for op in ops {
        let out_iv = match op {
            BinOp::Add => liv.raw_add(riv, PrimTy::I32),
            BinOp::Sub => liv.raw_sub(riv, PrimTy::I32),
            BinOp::Mul => liv.raw_mul(riv, PrimTy::I32),
            BinOp::Div => liv.raw_div(riv, PrimTy::I32),
            BinOp::Rem => liv.raw_rem(riv, PrimTy::I32),
            BinOp::Shr => liv.raw_shr(riv, PrimTy::I32),
            BinOp::Shl => {
                // Keep shifts conservative so downstream multiplies stay in-range
                if liv.lo >= 0 && liv.hi <= 1024 && riv.lo >= 0 && riv.hi <= 5 {
                    liv.raw_shl(riv, PrimTy::I32)
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(iv) = out_iv {
            // Keep intermediate intervals moderate so deeper ops can also stay raw!
            if iv.lo >= -100_000 && iv.hi <= 100_000 {
                return (Expr::Binary(op, Box::new(lhs), Box::new(rhs)), iv);
            }
        }
    }

    // Fallback: guaranteed safe small shift-right or addition with a small literal.
    let c = rng.gen_range(1i32..=7);
    if let Some(iv) = liv.raw_add(Interval::point(c as i128), PrimTy::I32) {
        return (
            Expr::Binary(BinOp::Add, Box::new(lhs), Box::new(Expr::Lit(Literal::I32(c)))),
            iv,
        );
    }
    (lhs, liv)
}

#[allow(clippy::too_many_arguments)]
fn build_ortho_entry(
    rng: &mut ChaCha8Rng,
    arr_len: usize,
    span_hi: i32,
    use_simd_select: bool,
    with_concurrency: bool,
    small_idx_id: RefinedId,
    pos_span_id: RefinedId,
    aligned_id: StructId,
    wrap_id: StructId,
    pair_id: StructId,
    choice_id: EnumId,
    err_id: EnumId,
) -> FnDecl {
    let mut stmts = Vec::new();
    let init_salt: u64 = rng.gen::<u64>() | 1;
    let raw_idx_cand: u64 = rng.gen_range(0..(arr_len as u64 + 2));
    let fallback_idx: u64 = rng.gen_range(0..(arr_len as u64));
    let raw_span_cand: i32 = rng.gen_range(0..=(span_hi + 5));
    let fallback_span: i32 = rng.gen_range(1..=span_hi);

    // 1. Construct refined types via `.check(v) ?? Default(...)`
    stmts.push(Stmt::Let {
        name: "idx0".into(),
        ty: Ty::Refined(small_idx_id),
        init: Expr::Coalesce {
            lhs: Box::new(Expr::AssocCall {
                ty: Ty::Refined(small_idx_id),
                method: "check".into(),
                type_args: vec![],
                args: vec![CallArg::borrow(Expr::Lit(Literal::U64(raw_idx_cand)))],
                try_q: false,
            }),
            rhs: Box::new(Expr::BuiltinCall {
                path: "SmallIdx".into(),
                is_service: true,
                args: vec![CallArg::borrow(Expr::Lit(Literal::U64(fallback_idx)))],
                try_q: false,
            }),
        },
    });
    stmts.push(Stmt::Let {
        name: "span0".into(),
        ty: Ty::Refined(pos_span_id),
        init: Expr::Coalesce {
            lhs: Box::new(Expr::AssocCall {
                ty: Ty::Refined(pos_span_id),
                method: "check".into(),
                type_args: vec![],
                args: vec![CallArg::borrow(Expr::Lit(Literal::I32(raw_span_cand)))],
                try_q: false,
            }),
            rhs: Box::new(Expr::BuiltinCall {
                path: "PosSpan".into(),
                is_service: true,
                args: vec![CallArg::borrow(Expr::Lit(Literal::I32(fallback_span)))],
                try_q: false,
            }),
        },
    });

    // 2. Build SIMD vectors + `@align(32/64)` `@repr(C)` `AlignedBlock`
    let v_a = Expr::BuiltinCall {
        path: "std.simd.i32x4.from_array".into(),
        is_service: false,
        args: vec![CallArg::borrow(Expr::ArrayLit(
            (0..4)
                .map(|_| Expr::Lit(Literal::I32(rng.gen_range(-2000..=2000))))
                .collect(),
        ))],
        try_q: false,
    };
    let v_b = Expr::BuiltinCall {
        path: "std.simd.i32x4.splat".into(),
        is_service: false,
        args: vec![CallArg::borrow(Expr::Lit(Literal::I32(
            rng.gen_range(-50..=50),
        )))],
        try_q: false,
    };
    stmts.push(Stmt::Let {
        name: "va".into(),
        ty: Ty::Simd(PrimTy::I32, 4),
        init: v_a,
    });
    stmts.push(Stmt::Let {
        name: "vb".into(),
        ty: Ty::Simd(PrimTy::I32, 4),
        init: v_b,
    });
    let combined_simd = if use_simd_select {
        Expr::BuiltinCall {
            path: "std.simd.i32x4.select".into(),
            is_service: false,
            args: vec![
                CallArg::borrow(Expr::Binary(
                    BinOp::Gt,
                    Box::new(Expr::Place(Place::var("va"))),
                    Box::new(Expr::Place(Place::var("vb"))),
                )),
                CallArg::borrow(Expr::BuiltinCall {
                    path: "std.simd.i32x4.wrapping_add".into(),
                    is_service: false,
                    args: vec![
                        CallArg::borrow(Expr::Place(Place::var("va"))),
                        CallArg::borrow(Expr::Place(Place::var("vb"))),
                    ],
                    try_q: false,
                }),
                CallArg::borrow(Expr::BuiltinCall {
                    path: "std.simd.i32x4.wrapping_sub".into(),
                    is_service: false,
                    args: vec![
                        CallArg::borrow(Expr::Place(Place::var("va"))),
                        CallArg::borrow(Expr::Place(Place::var("vb"))),
                    ],
                    try_q: false,
                }),
            ],
            try_q: false,
        }
    } else {
        Expr::BuiltinCall {
            path: "std.simd.i32x4.wrapping_add".into(),
            is_service: false,
            args: vec![
                CallArg::borrow(Expr::Place(Place::var("va"))),
                CallArg::borrow(Expr::Place(Place::var("vb"))),
            ],
            try_q: false,
        }
    };

    stmts.push(Stmt::Let {
        name: "blk".into(),
        ty: Ty::Struct(aligned_id),
        init: Expr::StructLit {
            struct_id: aligned_id,
            fields: vec![
                ("lane".into(), combined_simd),
                ("tag".into(), Expr::Lit(Literal::U64(init_salt))),
                ("off".into(), Expr::Lit(Literal::I32(rng.gen_range(-300..=300)))),
                ("idx".into(), Expr::Place(Place::var("idx0"))),
            ],
            rest: None,
        },
    });

    // 3. Nest AlignedBlock inside generic `Wrap<AlignedBlock>` and `Box<Wrap<AlignedBlock>>`
    stmts.push(Stmt::Let {
        name: "w0".into(),
        ty: Ty::GenericStruct(wrap_id, vec![Ty::Struct(aligned_id)]),
        init: Expr::GenericStructLit {
            struct_id: wrap_id,
            type_args: vec![Ty::Struct(aligned_id)],
            fields: vec![
                ("val".into(), Expr::Place(Place::var("blk"))),
                ("salt".into(), Expr::Lit(Literal::U64(init_salt ^ 0xA5A5u64))),
                ("idx".into(), Expr::Place(Place::var("idx0"))),
            ],
        },
    });
    stmts.push(Stmt::Let {
        name: "outer_str".into(),
        ty: Ty::str_ty(),
        init: Expr::BuiltinCall {
            path: "bs_heap_str".into(),
            is_service: false,
            args: vec![CallArg::borrow(Expr::Lit(Literal::U64(rng.gen_range(1..9999))))],
            try_q: false,
        },
    });
    stmts.push(Stmt::Let {
        name: "acc".into(),
        ty: Ty::u64(),
        init: Expr::Lit(Literal::U64(init_salt)),
    });

    // 4. Generic higher-order capturing closure + `mut` re-passing (`#12350` pattern!)
    let mut_delta = rng.gen_range(3u64..97);
    stmts.push(Stmt::Let {
        name: "m1".into(),
        ty: Ty::u64(),
        init: Expr::GenericCall {
            callee: "mutate_in_place".into(),
            type_args: vec![Ty::GenericStruct(wrap_id, vec![Ty::Struct(aligned_id)])],
            args: vec![
                CallArg::by_mut(Expr::Place(Place::var("w0"))),
                CallArg::borrow(Expr::Place(Place::var("acc"))),
                CallArg::borrow(Expr::Closure {
                    params: vec![
                        (ParamMode::Mut, "cur".into()),
                        (ParamMode::Borrow, "s".into()),
                    ],
                    body: Box::new(Block::with_tail(
                        vec![
                            Stmt::Assign {
                                place: Place::var("cur").field("salt"),
                                op: AssignOp::Assign,
                                value: Expr::HashMix(
                                    Box::new(Expr::Place(Place::var("cur").field("salt"))),
                                    Box::new(Expr::Binary(
                                        BinOp::BitXor,
                                        Box::new(Expr::Place(Place::var("s"))),
                                        Box::new(Expr::MethodCall {
                                            receiver: Box::new(Expr::Place(Place::var(
                                                "outer_str",
                                            ))),
                                            method: "len".into(),
                                            args: vec![],
                                            try_q: false,
                                        }),
                                    )),
                                ),
                            },
                            Stmt::Assign {
                                place: Place::var("cur").field("val").field("tag"),
                                op: AssignOp::BitXorAssign,
                                value: Expr::Lit(Literal::U64(mut_delta)),
                            },
                        ],
                        Expr::MethodCall {
                            receiver: Box::new(Expr::Place(Place::var("cur"))),
                            method: "score".into(),
                            args: vec![],
                            try_q: false,
                        },
                    )),
                }),
            ],
            try_q: false,
        },
    });
    // Immediately re-pass `w0` by `move` into `transform_owned`, destructure, and mutate returned value!
    stmts.push(Stmt::LetTuple {
        names: vec!["w1".into(), "m2".into()],
        init: Expr::GenericCall {
            callee: "transform_owned".into(),
            type_args: vec![Ty::GenericStruct(wrap_id, vec![Ty::Struct(aligned_id)])],
            args: vec![
                CallArg::by_move(Expr::Place(Place::var("w0"))),
                CallArg::borrow(Expr::Place(Place::var("m1"))),
                CallArg::borrow(Expr::Closure {
                    params: vec![
                        (ParamMode::Mut, "cur".into()),
                        (ParamMode::Borrow, "s".into()),
                    ],
                    body: Box::new(Block::with_tail(
                        vec![Stmt::Assign {
                            place: Place::var("cur").field("salt"),
                            op: AssignOp::BitXorAssign,
                            value: Expr::Place(Place::var("s")),
                        }],
                        Expr::Place(Place::var("cur").field("salt")),
                    )),
                }),
            ],
            try_q: false,
        },
    });
    stmts.push(Stmt::Assign {
        place: Place::var("w1").field("val").field("tag"),
        op: AssignOp::BitXorAssign,
        value: Expr::Place(Place::var("m2")),
    });
    stmts.push(Stmt::Assign {
        place: Place::var("acc"),
        op: AssignOp::Assign,
        value: Expr::HashMix(
            Box::new(Expr::Place(Place::var("acc"))),
            Box::new(Expr::HashMix(
                Box::new(Expr::Place(Place::var("m1"))),
                Box::new(Expr::Place(Place::var("m2"))),
            )),
        ),
    });

    // 5. Generic non-nullable `Choice<A, str>` + `view Choice<...>` projection (`#12318` surface)!
    let pick_left = rng.gen_bool(0.5);
    stmts.push(Stmt::Let {
        name: "ch_a".into(),
        ty: Ty::GenericEnum(choice_id, vec![Ty::Struct(aligned_id), Ty::str_ty()]),
        init: if pick_left {
            Expr::GenericEnumLit {
                enum_id: choice_id,
                type_args: vec![Ty::Struct(aligned_id), Ty::str_ty()],
                variant: "Left".into(),
                fields: vec![
                    ("val".into(), Expr::Place(Place::var("w1").field("val"))),
                    ("bias".into(), Expr::Place(Place::var("acc"))),
                ],
            }
        } else {
            Expr::GenericEnumLit {
                enum_id: choice_id,
                type_args: vec![Ty::Struct(aligned_id), Ty::str_ty()],
                variant: "Right".into(),
                fields: vec![
                    (
                        "val".into(),
                        Expr::MethodCall {
                            receiver: Box::new(Expr::Place(Place::var("outer_str"))),
                            method: "clone".into(),
                            args: vec![],
                            try_q: false,
                        },
                    ),
                    (
                        "label".into(),
                        Expr::BuiltinCall {
                            path: "bs_heap_str".into(),
                            is_service: false,
                            args: vec![CallArg::borrow(Expr::Lit(Literal::U64(77)))],
                            try_q: false,
                        },
                    ),
                    ("span".into(), Expr::Place(Place::var("span0"))),
                ],
            }
        },
    });
    stmts.push(Stmt::Let {
        name: "ch_b".into(),
        ty: Ty::GenericEnum(choice_id, vec![Ty::u64(), Ty::str_ty()]),
        init: if !pick_left {
            Expr::GenericEnumLit {
                enum_id: choice_id,
                type_args: vec![Ty::u64(), Ty::str_ty()],
                variant: "Left".into(),
                fields: vec![
                    ("val".into(), Expr::Place(Place::var("acc"))),
                    ("bias".into(), Expr::Lit(Literal::U64(99))),
                ],
            }
        } else {
            Expr::GenericEnumLit {
                enum_id: choice_id,
                type_args: vec![Ty::u64(), Ty::str_ty()],
                variant: "Right".into(),
                fields: vec![
                    (
                        "val".into(),
                        Expr::BuiltinCall {
                            path: "bs_heap_str".into(),
                            is_service: false,
                            args: vec![CallArg::borrow(Expr::Lit(Literal::U64(88)))],
                            try_q: false,
                        },
                    ),
                    (
                        "label".into(),
                        Expr::MethodCall {
                            receiver: Box::new(Expr::Place(Place::var("outer_str"))),
                            method: "clone".into(),
                            args: vec![],
                            try_q: false,
                        },
                    ),
                    ("span".into(), Expr::Place(Place::var("span0"))),
                ],
            }
        },
    });
    stmts.push(Stmt::Assign {
        place: Place::var("acc"),
        op: AssignOp::Assign,
        value: Expr::HashMix(
            Box::new(Expr::GenericCall {
                callee: "peek_choice".into(),
                type_args: vec![Ty::Struct(aligned_id)],
                args: vec![
                    CallArg::borrow(Expr::Place(Place::var("ch_a"))),
                    CallArg::borrow(Expr::Place(Place::var("acc"))),
                ],
                try_q: false,
            }),
            Box::new(Expr::GenericCall {
                callee: "peek_choice".into(),
                type_args: vec![Ty::u64()],
                args: vec![
                    CallArg::borrow(Expr::Place(Place::var("ch_b"))),
                    CallArg::borrow(Expr::Place(Place::var("acc"))),
                ],
                try_q: false,
            }),
        ),
    });

    // 6. Nested generic `PairBox<Wrap<AlignedBlock>, str>` + blanket trait impl + `fold_generic`!
    stmts.push(Stmt::Let {
        name: "w_copy".into(),
        ty: Ty::GenericStruct(wrap_id, vec![Ty::Struct(aligned_id)]),
        init: Expr::GenericStructLit {
            struct_id: wrap_id,
            type_args: vec![Ty::Struct(aligned_id)],
            fields: vec![
                ("val".into(), Expr::Place(Place::var("w1").field("val"))),
                ("salt".into(), Expr::Place(Place::var("w1").field("salt"))),
                ("idx".into(), Expr::Place(Place::var("idx0"))),
            ],
        },
    });
    stmts.push(Stmt::Let {
        name: "pb".into(),
        ty: Ty::GenericStruct(
            pair_id,
            vec![
                Ty::GenericStruct(wrap_id, vec![Ty::Struct(aligned_id)]),
                Ty::str_ty(),
            ],
        ),
        init: Expr::GenericStructLit {
            struct_id: pair_id,
            type_args: vec![
                Ty::GenericStruct(wrap_id, vec![Ty::Struct(aligned_id)]),
                Ty::str_ty(),
            ],
            fields: vec![
                ("left".into(), Expr::MovePlace(Place::var("w_copy"))),
                (
                    "right".into(),
                    Expr::MethodCall {
                        receiver: Box::new(Expr::Place(Place::var("outer_str"))),
                        method: "clone".into(),
                        args: vec![],
                        try_q: false,
                    },
                ),
                ("code".into(), Expr::Lit(Literal::U32(rng.gen_range(1..10000)))),
            ],
        },
    });
    stmts.push(Stmt::Assign {
        place: Place::var("acc"),
        op: AssignOp::Assign,
        value: Expr::GenericCall {
            callee: "fold_generic".into(),
            type_args: vec![
                Ty::GenericStruct(wrap_id, vec![Ty::Struct(aligned_id)]),
                Ty::GenericStruct(
                    pair_id,
                    vec![
                        Ty::GenericStruct(wrap_id, vec![Ty::Struct(aligned_id)]),
                        Ty::str_ty(),
                    ],
                ),
            ],
            args: vec![
                CallArg::borrow(Expr::Place(Place::var("w1"))),
                CallArg::borrow(Expr::Place(Place::var("pb"))),
                CallArg::borrow(Expr::Place(Place::var("acc"))),
            ],
            try_q: false,
        },
    });

    // 7. `provide { std.mem.Arena }` × generic `view T` + Box<Wrap<AlignedBlock>>!
    stmts.push(Stmt::Let {
        name: "boxed".into(),
        ty: Ty::Box(Box::new(Ty::GenericStruct(
            wrap_id,
            vec![Ty::Struct(aligned_id)],
        ))),
        init: Expr::BuiltinCall {
            path: "Box.new".into(),
            is_service: false,
            args: vec![CallArg::by_move(Expr::GenericStructLit {
                struct_id: wrap_id,
                type_args: vec![Ty::Struct(aligned_id)],
                fields: vec![
                    ("val".into(), Expr::Place(Place::var("w1").field("val"))),
                    ("salt".into(), Expr::Place(Place::var("acc"))),
                    ("idx".into(), Expr::Place(Place::var("idx0"))),
                ],
            })],
            try_q: false,
        },
    });
    stmts.push(Stmt::Assign {
        place: Place::var("acc"),
        op: AssignOp::Assign,
        value: Expr::GenericCall {
            callee: "arena_view_generic".into(),
            type_args: vec![Ty::GenericStruct(wrap_id, vec![Ty::Struct(aligned_id)])],
            args: vec![
                CallArg::borrow(Expr::MethodCall {
                    receiver: Box::new(Expr::Place(Place::var("boxed"))),
                    method: "view".into(),
                    args: vec![],
                    try_q: false,
                }),
                CallArg::borrow(Expr::StrSliceView {
                    base: Box::new(Expr::Place(Place::var("outer_str"))),
                    lo: Box::new(Expr::Lit(Literal::U64(0))),
                    hi: Box::new(Expr::Lit(Literal::U64(8))),
                }),
                CallArg::borrow(Expr::Lit(Literal::U64(rng.gen_range(2..=8)))),
                CallArg::borrow(Expr::Place(Place::var("acc"))),
            ],
            try_q: false,
        },
    });

    // 8. Invoke interval-tracked RAW checked arithmetic & bounds prover kernel!
    let arr_elems: Vec<Expr> = (0..arr_len)
        .map(|i| Expr::Lit(Literal::U64((rng.gen::<u64>() & 0xFFFF_FFFF) ^ (i as u64))))
        .collect();
    stmts.push(Stmt::Let {
        name: "arr".into(),
        ty: Ty::Array(Box::new(Ty::u64()), arr_len),
        init: Expr::ArrayLit(arr_elems),
    });
    let pa = rng.gen_range(-400i32..=400);
    let pb = rng.gen_range(1i32..=28);
    stmts.push(Stmt::Assign {
        place: Place::var("acc"),
        op: AssignOp::Assign,
        value: Expr::HashMix(
            Box::new(Expr::Place(Place::var("acc"))),
            Box::new(Expr::UserCall {
                callee: "prover_checked_kernel".into(),
                args: vec![
                    CallArg::borrow(Expr::Lit(Literal::I32(pa))),
                    CallArg::borrow(Expr::Lit(Literal::I32(pb))),
                    CallArg::borrow(Expr::Place(Place::var("idx0"))),
                    CallArg::borrow(Expr::Place(Place::var("span0"))),
                    CallArg::borrow(Expr::Place(Place::var("arr"))),
                ],
                try_q: false,
            }),
        ),
    });

    // 9. Fallible ortho call inside `try { ... } catch { ... }` (exercises errdefer + defer + Wide error!)
    let should_fail = rng.gen_bool(0.5);
    stmts.push(Stmt::Let {
        name: "f_res".into(),
        ty: Ty::u64(),
        init: Expr::TryCatch {
            try_blk: Box::new(Block::with_tail(
                vec![],
                Expr::UserCall {
                    callee: "fallible_ortho".into(),
                    args: vec![
                        CallArg::borrow(Expr::Place(Place::var("w1"))),
                        CallArg::borrow(Expr::Place(Place::var("span0"))),
                        CallArg::borrow(Expr::Lit(Literal::Bool(should_fail))),
                    ],
                    try_q: true,
                },
            )),
            catch_arms: vec![
                MatchArm {
                    pat: Pattern::EnumVariant {
                        enum_id: err_id,
                        variant: "Tiny".into(),
                        bindings: vec![("code".into(), "ec".into())],
                    },
                    guard: None,
                    body: Block::with_tail(vec![], Expr::Place(Place::var("ec"))),
                },
                MatchArm {
                    pat: Pattern::EnumVariant {
                        enum_id: err_id,
                        variant: "Wide".into(),
                        bindings: vec![
                            ("msg".into(), "em".into()),
                            ("hi".into(), "eh".into()),
                            ("span".into(), "es".into()),
                        ],
                    },
                    guard: None,
                    body: Block::with_tail(
                        vec![Stmt::Let {
                            name: "es_i".into(),
                            ty: Ty::Prim(PrimTy::I32),
                            init: Expr::Place(Place::var("es")),
                        }],
                        Expr::HashMix(
                            Box::new(Expr::HashMix(
                                Box::new(Expr::BuiltinCall {
                                    path: "bs_hash_str".into(),
                                    is_service: false,
                                    args: vec![CallArg::borrow(Expr::Place(Place::var("em")))],
                                    try_q: false,
                                }),
                                Box::new(Expr::Place(Place::var("eh"))),
                            )),
                            Box::new(Expr::Cast {
                                expr: Box::new(Expr::Place(Place::var("es_i"))),
                                target: PrimTy::U64,
                            }),
                        ),
                    ),
                },
            ],
        },
    });
    stmts.push(Stmt::Assign {
        place: Place::var("acc"),
        op: AssignOp::Assign,
        value: Expr::HashMix(
            Box::new(Expr::Place(Place::var("acc"))),
            Box::new(Expr::Place(Place::var("f_res"))),
        ),
    });

    // 10. EMI-tagged conditional branch so `hunt-emi` and `hunt-meta` also mutate ortho-ast cleanly!
    stmts.push(Stmt::If {
        emi_id: Some(15),
        cond: Expr::Binary(
            BinOp::Eq,
            Box::new(Expr::Binary(
                BinOp::BitAnd,
                Box::new(Expr::Place(Place::var("acc"))),
                Box::new(Expr::Lit(Literal::U64(1))),
            )),
            Box::new(Expr::Lit(Literal::U64(0))),
        ),
        then_blk: Block::from_stmts(vec![Stmt::Assign {
            place: Place::var("acc"),
            op: AssignOp::BitXorAssign,
            value: Expr::Lit(Literal::U64(0x1234_5678u64)),
        }]),
        else_blk: Some(Block::from_stmts(vec![Stmt::Assign {
            place: Place::var("acc"),
            op: AssignOp::BitXorAssign,
            value: Expr::Lit(Literal::U64(0x8765_4321u64)),
        }])),
    });

    // 10b. Optional `@align(32/64)` + generic `Wrap<AlignedBlock>` across `scope`/`fork`/`all` (`#12046` surface!)
    if with_concurrency {
        stmts.push(Stmt::Let {
            name: "conc_h".into(),
            ty: Ty::u64(),
            init: Expr::ScopeExpr {
                max_concurrency: Some(2),
                body: Box::new(Block::with_tail(
                    vec![
                        Stmt::Let {
                            name: "t1".into(),
                            ty: Ty::Inferred,
                            init: Expr::Fork(Box::new(Block::with_tail(
                                vec![Stmt::Let {
                                    name: "fb".into(),
                                    ty: Ty::Struct(aligned_id),
                                    init: Expr::Place(Place::var("w1").field("val")),
                                }],
                                Expr::MethodCall {
                                    receiver: Box::new(Expr::Place(Place::var("fb"))),
                                    method: "score".into(),
                                    args: vec![],
                                    try_q: false,
                                },
                            ))),
                        },
                        Stmt::Let {
                            name: "t2".into(),
                            ty: Ty::Inferred,
                            init: Expr::Fork(Box::new(Block::with_tail(
                                vec![Stmt::Let {
                                    name: "fw".into(),
                                    ty: Ty::GenericStruct(wrap_id, vec![Ty::Struct(aligned_id)]),
                                    init: Expr::GenericStructLit {
                                        struct_id: wrap_id,
                                        type_args: vec![Ty::Struct(aligned_id)],
                                        fields: vec![
                                            ("val".into(), Expr::Place(Place::var("w1").field("val"))),
                                            ("salt".into(), Expr::Place(Place::var("acc"))),
                                            ("idx".into(), Expr::Place(Place::var("idx0"))),
                                        ],
                                    },
                                }],
                                Expr::MethodCall {
                                    receiver: Box::new(Expr::Place(Place::var("fw"))),
                                    method: "score".into(),
                                    args: vec![],
                                    try_q: false,
                                },
                            ))),
                        },
                        Stmt::LetTuple {
                            names: vec!["a1".into(), "a2".into()],
                            init: Expr::All(vec![
                                Expr::MethodCall {
                                    receiver: Box::new(Expr::Place(Place::var("w1").field("val"))),
                                    method: "score".into(),
                                    args: vec![],
                                    try_q: false,
                                },
                                Expr::MethodCall {
                                    receiver: Box::new(Expr::Place(Place::var("pb"))),
                                    method: "score".into(),
                                    args: vec![],
                                    try_q: false,
                                },
                            ]),
                        },
                        Stmt::Let {
                            name: "r1".into(),
                            ty: Ty::u64(),
                            init: Expr::BuiltinCall {
                                path: "std.tasks.Task.join_ok".into(),
                                is_service: false,
                                args: vec![CallArg::by_move(Expr::Place(Place::var("t1")))],
                                try_q: false,
                            },
                        },
                        Stmt::Let {
                            name: "r2".into(),
                            ty: Ty::u64(),
                            init: Expr::BuiltinCall {
                                path: "std.tasks.Task.join_ok".into(),
                                is_service: false,
                                args: vec![CallArg::by_move(Expr::Place(Place::var("t2")))],
                                try_q: false,
                            },
                        },
                    ],
                    Expr::HashMix(
                        Box::new(Expr::HashMix(
                            Box::new(Expr::Place(Place::var("r1"))),
                            Box::new(Expr::Place(Place::var("r2"))),
                        )),
                        Box::new(Expr::HashMix(
                            Box::new(Expr::Place(Place::var("a1"))),
                            Box::new(Expr::Place(Place::var("a2"))),
                        )),
                    ),
                )),
            },
        });
        stmts.push(Stmt::Assign {
            place: Place::var("acc"),
            op: AssignOp::Assign,
            value: Expr::HashMix(
                Box::new(Expr::Place(Place::var("acc"))),
                Box::new(Expr::Place(Place::var("conc_h"))),
            ),
        });
    }

    FnDecl {
        name: "case_main".into(),
        is_pub: true,
        attrs: FnAttrs::default(),
        type_params: vec![],
        params: vec![],
        ret_ty: Ty::u64(),
        return_origins: vec![],
        needs: if with_concurrency {
            vec!["std.tasks.Tasks".into()]
        } else {
            vec![]
        },
        fails: vec![],
        requires: None,
        ensures: None,
        is_const_eligible: false,
        body: Block::with_tail(stmts, Expr::Place(Place::var("acc"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_unified_orthogonal_ast_with_raw_checked_ops_and_generics() {
        let p = generate_ortho_ast_program(42);
        let st = p.stats();
        assert!(st.refined >= 2);
        assert!(st.traits >= 1);
        assert!(st.impls >= 4);
        assert!(st.raw_checked_ops >= 8, "expected raw checked ops, got {}", st.raw_checked_ops);
        assert!(st.features.contains("generics"));
        assert!(st.features.contains("refined"));
        assert!(st.features.contains("traits"));
        assert!(st.features.contains("raw_checked_arith"));
        let src = p.render_standalone();
        assert!(src.contains("type SmallIdx = u64 where"));
        assert!(src.contains("impl<T: Hashable> Hashable for Wrap<T>"));
        assert!(src.contains("pub fn main() -> u8"));
    }
}
