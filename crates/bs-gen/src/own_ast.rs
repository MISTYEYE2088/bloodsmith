//! Typed-AST Ownership & Borrow-Graph Synthesizer (`own_ast`).
//!
//! Targets Blood's unique no-lifetime ownership system (Rules 1–16) using strongly-typed
//! `bs_ast::Program` ASTs with 100% static validity and zero unintended traps:
//! - Rule 3: NLL last-use loan termination followed immediately by owner mutation + heap churn
//! - Rule 4 & 5: Interprocedural disjoint sibling field mutation while a `view str` / `ViewHolder` is live
//! - Rule 8: Temporarily empty `mut` struct field across heap churn & `errdefer` / `try-catch` failure paths
//! - Rule 11: Multi-hop inferred & explicit (`from { a, b }`) cross-function view return summaries
//! - Rule 12: `provide { std.mem.Arena }` region-scoped slice allocations with nested `defer` & `try-catch`
//! - Rule 13: Struct fields holding `view str` and `view Struct` (`ViewHolder`, `PlaceView`)
//! - Rule 14: `Vec<view str>` aggregating views from multiple live owners across loops & churn
//! - `Box<Leaf>` + `std.mem.replace` / `.take()` / `.view()` / `.set()` + `std.mem.swap`

use bs_ast::{
    AssignOp, BinOp, Block, CallArg, CaseUnit, EnumDef, EnumId, Expr, FieldDef, FnAttrs, FnDecl,
    Literal, MatchArm, Param, ParamMode, Pattern, Place, PrimTy, Program, SafeOp, Stmt, StructDef,
    StructId, Ty, TypeTable, VariantDef,
};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::collections::BTreeSet;

/// Entry point for the `own-ast` campaign returning a typed `CaseUnit` carrying its `Program` AST.
pub fn generate_own_ast_case(seed: u64) -> CaseUnit {
    CaseUnit::from_program(generate_own_ast_program(seed))
}

/// Deterministically synthesize a typed Blood ownership-graph `Program` AST for `seed`.
pub fn generate_own_ast_program(seed: u64) -> Program {
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x0A11_BEEF_9E37_79B9u64);
    let mut tags: BTreeSet<String> = BTreeSet::new();
    tags.insert("own-ast".into());

    let mut tt = TypeTable::default();

    // Struct 0: Leaf (owned heap strings + scalars)
    let leaf_id: StructId = tt.add_struct(StructDef {
                type_params: vec![],
        id: 0,
        name: "Leaf".into(),
        is_pub: true,
        repr_c: false,
        align: None,
        derive_copy: false,
        derive_eq: true,
        derive_show: false,
        fields: vec![
            FieldDef {
                name: "tag".into(),
                ty: Ty::str_ty(),
                is_pub: true,
                default_expr: None,
            },
            FieldDef {
                name: "alt".into(),
                ty: Ty::str_ty(),
                is_pub: true,
                default_expr: None,
            },
            FieldDef {
                name: "val".into(),
                ty: Ty::u64(),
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
    });

    // Struct 1: Node (nested Leaf, Box<Leaf>, Vec<str>, owned str, disjoint Copy i64 score)
    let node_id: StructId = tt.add_struct(StructDef {
                type_params: vec![],
        id: 0,
        name: "Node".into(),
        is_pub: true,
        repr_c: false,
        align: None,
        derive_copy: false,
        derive_eq: false,
        derive_show: false,
        fields: vec![
            FieldDef {
                name: "label".into(),
                ty: Ty::str_ty(),
                is_pub: true,
                default_expr: None,
            },
            FieldDef {
                name: "leaf".into(),
                ty: Ty::Struct(leaf_id),
                is_pub: true,
                default_expr: None,
            },
            FieldDef {
                name: "boxed".into(),
                ty: Ty::Box(Box::new(Ty::Struct(leaf_id))),
                is_pub: true,
                default_expr: None,
            },
            FieldDef {
                name: "items".into(),
                ty: Ty::Vec(Box::new(Ty::str_ty())),
                is_pub: true,
                default_expr: None,
            },
            FieldDef {
                name: "score".into(),
                ty: Ty::i64(),
                is_pub: true,
                default_expr: None,
            },
        ],
    });

    // Struct 2: ViewHolder (Rule 13: struct fields holding `view str`)
    let holder_id: StructId = tt.add_struct(StructDef {
                type_params: vec![],
        id: 0,
        name: "ViewHolder".into(),
        is_pub: true,
        repr_c: false,
        align: None,
        derive_copy: false,
        derive_eq: false,
        derive_show: false,
        fields: vec![
            FieldDef {
                name: "head".into(),
                ty: Ty::View(Box::new(Ty::str_ty())),
                is_pub: true,
                default_expr: None,
            },
            FieldDef {
                name: "tail".into(),
                ty: Ty::View(Box::new(Ty::str_ty())),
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
    });

    // Struct 3: PlaceView (Rule 13: struct field holding `view Node`)
    let pview_id: StructId = tt.add_struct(StructDef {
                type_params: vec![],
        id: 0,
        name: "PlaceView".into(),
        is_pub: true,
        repr_c: false,
        align: None,
        derive_copy: false,
        derive_eq: false,
        derive_show: false,
        fields: vec![
            FieldDef {
                name: "node".into(),
                ty: Ty::View(Box::new(Ty::Struct(node_id))),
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
    });

    // Enum 0: OwnErr (heap-owning error enum for fails + errdefer)
    let err_id: EnumId = tt.add_enum(EnumDef {
                type_params: vec![],
        id: 0,
        name: "OwnErr".into(),
        is_pub: true,
        is_error: true,
        derive_copy: false,
        derive_eq: true,
        derive_show: false,
        variants: vec![
            VariantDef {
                name: "Empty".into(),
                fields: vec![],
            },
            VariantDef {
                name: "Bad".into(),
                fields: vec![
                    FieldDef {
                        name: "code".into(),
                        ty: Ty::u64(),
                        is_pub: true,
                        default_expr: None,
                    },
                    FieldDef {
                        name: "msg".into(),
                        ty: Ty::str_ty(),
                        is_pub: true,
                        default_expr: None,
                    },
                ],
            },
        ],
    });

    // Enum 1: OwnState (owned payload enum for match + overwrite)
    let state_id: EnumId = tt.add_enum(EnumDef {
                type_params: vec![],
        id: 0,
        name: "OwnState".into(),
        is_pub: true,
        is_error: false,
        derive_copy: false,
        derive_eq: false,
        derive_show: false,
        variants: vec![
            VariantDef {
                name: "Idle".into(),
                fields: vec![],
            },
            VariantDef {
                name: "Carrying".into(),
                fields: vec![
                    FieldDef {
                        name: "s".into(),
                        ty: Ty::str_ty(),
                        is_pub: true,
                        default_expr: None,
                    },
                    FieldDef {
                        name: "b".into(),
                        ty: Ty::Box(Box::new(Ty::Struct(leaf_id))),
                        is_pub: true,
                        default_expr: None,
                    },
                    FieldDef {
                        name: "k".into(),
                        ty: Ty::u64(),
                        is_pub: true,
                        default_expr: None,
                    },
                ],
            },
            VariantDef {
                name: "Pair".into(),
                fields: vec![
                    FieldDef {
                        name: "a".into(),
                        ty: Ty::str_ty(),
                        is_pub: true,
                        default_expr: None,
                    },
                    FieldDef {
                        name: "b".into(),
                        ty: Ty::str_ty(),
                        is_pub: true,
                        default_expr: None,
                    },
                ],
            },
        ],
    });

    let mut functions = Vec::with_capacity(12);

    // Helper 1: mk_leaf(seed) -> Leaf
    functions.push(FnDecl {
            type_params: vec![],
        name: "mk_leaf".into(),
        is_pub: false,
        attrs: FnAttrs {
            inline: rng.gen_bool(0.4),
            overflow_wrap: false,
        },
        params: vec![Param {
            name: "k".into(),
            ty: Ty::u64(),
            mode: ParamMode::Borrow,
        }],
        ret_ty: Ty::Struct(leaf_id),
        return_origins: vec![],
        needs: vec![],
        fails: vec![],
        requires: None,
        ensures: None,
        is_const_eligible: false,
        body: Block::with_tail(
            vec![],
            Expr::StructLit {
                struct_id: leaf_id,
                fields: vec![
                    ("tag".into(), heap_str_expr(Expr::Place(Place::var("k")))),
                    (
                        "alt".into(),
                        heap_str_expr(Expr::SafeMath(
                            SafeOp::Add,
                            PrimTy::U64,
                            Box::new(Expr::Place(Place::var("k"))),
                            Box::new(Expr::Lit(Literal::U64(101))),
                        )),
                    ),
                    ("val".into(), Expr::Place(Place::var("k"))),
                    (
                        "flag".into(),
                        Expr::Binary(
                            BinOp::Eq,
                            Box::new(Expr::Binary(
                                BinOp::BitAnd,
                                Box::new(Expr::Place(Place::var("k"))),
                                Box::new(Expr::Lit(Literal::U64(1))),
                            )),
                            Box::new(Expr::Lit(Literal::U64(0))),
                        ),
                    ),
                ],
                rest: None,
            },
        ),
    });

    // Helper 2: mk_node(seed) -> Node
    functions.push(FnDecl {
            type_params: vec![],
        name: "mk_node".into(),
        is_pub: false,
        attrs: FnAttrs::default(),
        params: vec![Param {
            name: "k".into(),
            ty: Ty::u64(),
            mode: ParamMode::Borrow,
        }],
        ret_ty: Ty::Struct(node_id),
        return_origins: vec![],
        needs: vec![],
        fails: vec![],
        requires: None,
        ensures: None,
        is_const_eligible: false,
        body: Block::with_tail(
            vec![],
            Expr::StructLit {
                struct_id: node_id,
                fields: vec![
                    (
                        "label".into(),
                        heap_str_expr(Expr::SafeMath(
                            SafeOp::Add,
                            PrimTy::U64,
                            Box::new(Expr::Place(Place::var("k"))),
                            Box::new(Expr::Lit(Literal::U64(7))),
                        )),
                    ),
                    (
                        "leaf".into(),
                        Expr::UserCall {
                            callee: "mk_leaf".into(),
                            args: vec![CallArg::borrow(Expr::SafeMath(
                                SafeOp::Add,
                                PrimTy::U64,
                                Box::new(Expr::Place(Place::var("k"))),
                                Box::new(Expr::Lit(Literal::U64(13))),
                            ))],
                            try_q: false,
                        },
                    ),
                    (
                        "boxed".into(),
                        Expr::BuiltinCall {
                            path: "Box.new".into(),
                            is_service: false,
                            args: vec![CallArg::borrow(Expr::UserCall {
                                callee: "mk_leaf".into(),
                                args: vec![CallArg::borrow(Expr::SafeMath(
                                    SafeOp::Add,
                                    PrimTy::U64,
                                    Box::new(Expr::Place(Place::var("k"))),
                                    Box::new(Expr::Lit(Literal::U64(29))),
                                ))],
                                try_q: false,
                            })],
                            try_q: false,
                        },
                    ),
                    (
                        "items".into(),
                        Expr::VecLit {
                            elem_ty: Ty::str_ty(),
                            elems: vec![
                                heap_str_expr(Expr::SafeMath(
                                    SafeOp::Add,
                                    PrimTy::U64,
                                    Box::new(Expr::Place(Place::var("k"))),
                                    Box::new(Expr::Lit(Literal::U64(41))),
                                )),
                                heap_str_expr(Expr::SafeMath(
                                    SafeOp::Add,
                                    PrimTy::U64,
                                    Box::new(Expr::Place(Place::var("k"))),
                                    Box::new(Expr::Lit(Literal::U64(42))),
                                )),
                            ],
                        },
                    ),
                    (
                        "score".into(),
                        Expr::Cast {
                            expr: Box::new(Expr::Place(Place::var("k"))),
                            target: PrimTy::I64,
                        },
                    ),
                ],
                rest: None,
            },
        ),
    });

    // Helper 3: eat_str(move s: str) -> u64 and eat_leaf(move l: Leaf) -> u64
    functions.push(FnDecl {
            type_params: vec![],
        name: "eat_str".into(),
        is_pub: false,
        attrs: FnAttrs {
            inline: rng.gen_bool(0.5),
            overflow_wrap: false,
        },
        params: vec![Param {
            name: "s".into(),
            ty: Ty::str_ty(),
            mode: ParamMode::Move,
        }],
        ret_ty: Ty::u64(),
        return_origins: vec![],
        needs: vec![],
        fails: vec![],
        requires: None,
        ensures: None,
        is_const_eligible: false,
        body: Block::with_tail(
            vec![],
            Expr::BuiltinCall {
                path: "bs_hash_str".into(),
                is_service: false,
                args: vec![CallArg::borrow(Expr::Place(Place::var("s")))],
                try_q: false,
            },
        ),
    });

    functions.push(FnDecl {
            type_params: vec![],
        name: "eat_leaf".into(),
        is_pub: false,
        attrs: FnAttrs::default(),
        params: vec![Param {
            name: "l".into(),
            ty: Ty::Struct(leaf_id),
            mode: ParamMode::Move,
        }],
        ret_ty: Ty::u64(),
        return_origins: vec![],
        needs: vec![],
        fails: vec![],
        requires: None,
        ensures: None,
        is_const_eligible: false,
        body: Block::with_tail(
            vec![],
            Expr::HashMix(
                Box::new(Expr::HashMix(
                    Box::new(hash_str_expr(Expr::Place(Place::var("l").field("tag")))),
                    Box::new(hash_str_expr(Expr::Place(Place::var("l").field("alt")))),
                )),
                Box::new(Expr::Place(Place::var("l").field("val"))),
            ),
        ),
    });

    // Helper 4 (Rule 11): pick_view(a: view str, b: view str, first: bool) -> view str [from { a, b }]
    let explicit_origins = rng.gen_bool(0.5);
    if explicit_origins {
        tags.insert("explicit-origins".into());
    }
    functions.push(FnDecl {
            type_params: vec![],
        name: "pick_view".into(),
        is_pub: false,
        attrs: FnAttrs {
            inline: rng.gen_bool(0.45),
            overflow_wrap: false,
        },
        params: vec![
            Param {
                name: "a".into(),
                ty: Ty::View(Box::new(Ty::str_ty())),
                mode: ParamMode::Borrow,
            },
            Param {
                name: "b".into(),
                ty: Ty::View(Box::new(Ty::str_ty())),
                mode: ParamMode::Borrow,
            },
            Param {
                name: "first".into(),
                ty: Ty::bool(),
                mode: ParamMode::Borrow,
            },
        ],
        ret_ty: Ty::View(Box::new(Ty::str_ty())),
        return_origins: if explicit_origins {
            vec!["a".into(), "b".into()]
        } else {
            vec![]
        },
        needs: vec![],
        fails: vec![],
        requires: None,
        ensures: None,
        is_const_eligible: false,
        body: Block::with_tail(
            vec![],
            Expr::IfExpr {
                cond: Box::new(Expr::Place(Place::var("first"))),
                then_expr: Box::new(Expr::Place(Place::var("a"))),
                else_expr: Box::new(Expr::Place(Place::var("b"))),
            },
        ),
    });

    // Helper 5 (Rule 11 multi-hop): chain_view(x: Node, y: Node, pick_x: bool) -> view str
    functions.push(FnDecl {
            type_params: vec![],
        name: "chain_view".into(),
        is_pub: false,
        attrs: FnAttrs {
            inline: rng.gen_bool(0.4),
            overflow_wrap: false,
        },
        params: vec![
            Param {
                name: "x".into(),
                ty: Ty::Struct(node_id),
                mode: ParamMode::Borrow,
            },
            Param {
                name: "y".into(),
                ty: Ty::Struct(node_id),
                mode: ParamMode::Borrow,
            },
            Param {
                name: "pick_x".into(),
                ty: Ty::bool(),
                mode: ParamMode::Borrow,
            },
        ],
        ret_ty: Ty::View(Box::new(Ty::str_ty())),
        return_origins: vec![],
        needs: vec![],
        fails: vec![],
        requires: None,
        ensures: None,
        is_const_eligible: false,
        body: Block::with_tail(
            vec![
                Stmt::Let {
                    name: "vx".into(),
                    ty: Ty::View(Box::new(Ty::str_ty())),
                    init: Expr::StrSliceView {
                        base: Box::new(Expr::Place(Place::var("x").field("label"))),
                        lo: Box::new(Expr::Lit(Literal::U64(1))),
                        hi: Box::new(Expr::Lit(Literal::U64(15))),
                    },
                },
                Stmt::Let {
                    name: "vy".into(),
                    ty: Ty::View(Box::new(Ty::str_ty())),
                    init: Expr::StrSliceView {
                        base: Box::new(Expr::Place(Place::var("y").field("leaf").field("tag"))),
                        lo: Box::new(Expr::Lit(Literal::U64(2))),
                        hi: Box::new(Expr::Lit(Literal::U64(14))),
                    },
                },
            ],
            Expr::UserCall {
                callee: "pick_view".into(),
                args: vec![
                    CallArg::borrow(Expr::Place(Place::var("vx"))),
                    CallArg::borrow(Expr::Place(Place::var("vy"))),
                    CallArg::borrow(Expr::Place(Place::var("pick_x"))),
                ],
                try_q: false,
            },
        ),
    });

    // Helper 6 (Rule 5 interprocedural disjoint field mutation!): mutates ONLY `n.score`!
    functions.push(FnDecl {
            type_params: vec![],
        name: "advance_score".into(),
        is_pub: false,
        attrs: FnAttrs {
            inline: rng.gen_bool(0.4),
            overflow_wrap: false,
        },
        params: vec![
            Param {
                name: "n".into(),
                ty: Ty::Struct(node_id),
                mode: ParamMode::Mut,
            },
            Param {
                name: "delta".into(),
                ty: Ty::i64(),
                mode: ParamMode::Borrow,
            },
        ],
        ret_ty: Ty::i64(),
        return_origins: vec![],
        needs: vec![],
        fails: vec![],
        requires: None,
        ensures: None,
        is_const_eligible: false,
        body: Block::with_tail(
            vec![Stmt::Assign {
                place: Place::var("n").field("score"),
                op: AssignOp::Assign,
                value: Expr::SafeMath(
                    SafeOp::Add,
                    PrimTy::I64,
                    Box::new(Expr::Place(Place::var("n").field("score"))),
                    Box::new(Expr::Place(Place::var("delta"))),
                ),
            }],
            Expr::Place(Place::var("n").field("score")),
        ),
    });

    // Helper 7 (Rule 8 temporarily empty `mut` field + `errdefer` + `fail`):
    // Moves `l.tag` out, runs heap churn, restores `l.tag` before BOTH normal return AND fail!
    functions.push(FnDecl {
            type_params: vec![],
        name: "swap_empty_field".into(),
        is_pub: false,
        attrs: FnAttrs::default(),
        params: vec![
            Param {
                name: "l".into(),
                ty: Ty::Struct(leaf_id),
                mode: ParamMode::Mut,
            },
            Param {
                name: "fresh".into(),
                ty: Ty::str_ty(),
                mode: ParamMode::Move,
            },
            Param {
                name: "trip".into(),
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
                    name: "old_h".into(),
                    ty: Ty::u64(),
                    init: Expr::UserCall {
                        callee: "eat_str".into(),
                        args: vec![CallArg::by_move(Expr::Place(Place::var("l").field("tag")))],
                        try_q: false,
                    },
                },
                Stmt::Let {
                    name: "ch".into(),
                    ty: Ty::u64(),
                    init: Expr::BuiltinCall {
                        path: "bs_churn".into(),
                        is_service: false,
                        args: vec![CallArg::borrow(Expr::Place(Place::var("old_h")))],
                        try_q: false,
                    },
                },
                // Restore `l.tag` BEFORE potential `fail` so Rule 8 is satisfied on EVERY exit!
                Stmt::Assign {
                    place: Place::var("l").field("tag"),
                    op: AssignOp::Assign,
                    value: Expr::MovePlace(Place::var("fresh")),
                },
                Stmt::ErrDefer {
                    body: Block::from_stmts(vec![Stmt::Assign {
                        place: Place::var("l").field("val"),
                        op: AssignOp::BitXorAssign,
                        value: Expr::Lit(Literal::U64(0x55AA)),
                    }]),
                },
                Stmt::If {
                    emi_id: None,
                    cond: Expr::Place(Place::var("trip")),
                    then_blk: Block::from_stmts(vec![Stmt::Fail(Expr::EnumLit {
                        enum_id: err_id,
                        variant: "Bad".into(),
                        fields: vec![
                            ("code".into(), Expr::Place(Place::var("old_h"))),
                            ("msg".into(), heap_str_expr(Expr::Place(Place::var("ch")))),
                        ],
                    })]),
                    else_blk: None,
                },
            ],
            Expr::HashMix(
                Box::new(Expr::Place(Place::var("old_h"))),
                Box::new(Expr::Place(Place::var("ch"))),
            ),
        ),
    });

    // Helper 8 (Rule 12): `provide { std.mem.Arena }` region-scoped slices + defer + loop
    functions.push(FnDecl {
            type_params: vec![],
        name: "arena_transform".into(),
        is_pub: false,
        attrs: FnAttrs::default(),
        params: vec![
            Param {
                name: "seed_v".into(),
                ty: Ty::u64(),
                mode: ParamMode::Borrow,
            },
            Param {
                name: "n".into(),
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
            vec![],
            Expr::ProvideExpr {
                layer: "std.mem.Arena".into(),
                body: Box::new(Block::with_tail(
                    vec![
                        Stmt::Let {
                            name: "xs".into(),
                            ty: Ty::Slice(Box::new(Ty::u64())),
                            init: Expr::BuiltinCall {
                                path: "std.slice.new".into(),
                                is_service: false,
                                args: vec![
                                    CallArg::borrow(Expr::Place(Place::var("n"))),
                                    CallArg::borrow(Expr::Place(Place::var("seed_v"))),
                                ],
                                try_q: false,
                            },
                        },
                        Stmt::Let {
                            name: "acc".into(),
                            ty: Ty::u64(),
                            init: Expr::Place(Place::var("seed_v")),
                        },
                        Stmt::Defer {
                            body: Block::from_stmts(vec![Stmt::Assign {
                                place: Place::var("acc"),
                                op: AssignOp::BitXorAssign,
                                value: Expr::Lit(Literal::U64(0xCAFE)),
                            }]),
                        },
                        Stmt::ForRange {
                            var: "i".into(),
                            start: Expr::Lit(Literal::U64(0)),
                            end: Expr::MethodCall {
                                receiver: Box::new(Expr::Place(Place::var("xs"))),
                                method: "len".into(),
                                args: vec![],
                                try_q: false,
                            },
                            inclusive: false,
                            body: Block::from_stmts(vec![Stmt::Assign {
                                place: Place::var("acc"),
                                op: AssignOp::Assign,
                                value: Expr::HashMix(
                                    Box::new(Expr::Place(Place::var("acc"))),
                                    Box::new(Expr::SafeMath(
                                        SafeOp::Add,
                                        PrimTy::U64,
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

    // Helper 9 (Rule 14): `Vec<view str>` holding views from 3 distinct owners
    functions.push(FnDecl {
            type_params: vec![],
        name: "vec_of_views".into(),
        is_pub: false,
        attrs: FnAttrs::default(),
        params: vec![
            Param {
                name: "a".into(),
                ty: Ty::str_ty(),
                mode: ParamMode::Borrow,
            },
            Param {
                name: "b".into(),
                ty: Ty::str_ty(),
                mode: ParamMode::Borrow,
            },
            Param {
                name: "c".into(),
                ty: Ty::str_ty(),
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
                    name: "vs".into(),
                    ty: Ty::Vec(Box::new(Ty::View(Box::new(Ty::str_ty())))),
                    init: Expr::VecLit {
                        elem_ty: Ty::View(Box::new(Ty::str_ty())),
                        elems: vec![],
                    },
                },
                Stmt::Let {
                    name: "sa".into(),
                    ty: Ty::View(Box::new(Ty::str_ty())),
                    init: Expr::StrSliceView {
                        base: Box::new(Expr::Place(Place::var("a"))),
                        lo: Box::new(Expr::Lit(Literal::U64(0))),
                        hi: Box::new(Expr::Lit(Literal::U64(12))),
                    },
                },
                Stmt::Expr(Expr::MethodCall {
                    receiver: Box::new(Expr::Place(Place::var("vs"))),
                    method: "push".into(),
                    args: vec![CallArg::borrow(Expr::Place(Place::var("sa")))],
                    try_q: false,
                }),
                Stmt::Let {
                    name: "sb".into(),
                    ty: Ty::View(Box::new(Ty::str_ty())),
                    init: Expr::StrSliceView {
                        base: Box::new(Expr::Place(Place::var("b"))),
                        lo: Box::new(Expr::Lit(Literal::U64(3))),
                        hi: Box::new(Expr::Lit(Literal::U64(18))),
                    },
                },
                Stmt::Expr(Expr::MethodCall {
                    receiver: Box::new(Expr::Place(Place::var("vs"))),
                    method: "push".into(),
                    args: vec![CallArg::borrow(Expr::Place(Place::var("sb")))],
                    try_q: false,
                }),
                Stmt::Let {
                    name: "sc".into(),
                    ty: Ty::View(Box::new(Ty::str_ty())),
                    init: Expr::StrSliceView {
                        base: Box::new(Expr::Place(Place::var("c"))),
                        lo: Box::new(Expr::Lit(Literal::U64(1))),
                        hi: Box::new(Expr::Lit(Literal::U64(16))),
                    },
                },
                Stmt::Expr(Expr::MethodCall {
                    receiver: Box::new(Expr::Place(Place::var("vs"))),
                    method: "push".into(),
                    args: vec![CallArg::borrow(Expr::Place(Place::var("sc")))],
                    try_q: false,
                }),
                Stmt::Let {
                    name: "h".into(),
                    ty: Ty::u64(),
                    init: Expr::Lit(Literal::U64(19)),
                },
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::Lit(Literal::U64(0)),
                    end: Expr::MethodCall {
                        receiver: Box::new(Expr::Place(Place::var("vs"))),
                        method: "len".into(),
                        args: vec![],
                        try_q: false,
                    },
                    inclusive: false,
                    body: Block::from_stmts(vec![Stmt::Assign {
                        place: Place::var("h"),
                        op: AssignOp::Assign,
                        value: Expr::HashMix(
                            Box::new(Expr::Place(Place::var("h"))),
                            Box::new(hash_view_expr(Expr::Place(
                                Place::var("vs").index(Expr::Place(Place::var("i"))),
                            ))),
                        ),
                    }]),
                },
            ],
            Expr::Place(Place::var("h")),
        ),
    });

    // Helper 10: hash_node(n: Node) -> u64 (deeply reads every owned buffer in Node)
    functions.push(FnDecl {
            type_params: vec![],
        name: "hash_node".into(),
        is_pub: false,
        attrs: FnAttrs::default(),
        params: vec![Param {
            name: "n".into(),
            ty: Ty::Struct(node_id),
            mode: ParamMode::Borrow,
        }],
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
                    init: hash_str_expr(Expr::Place(Place::var("n").field("label"))),
                },
                Stmt::Assign {
                    place: Place::var("h"),
                    op: AssignOp::Assign,
                    value: Expr::HashMix(
                        Box::new(Expr::Place(Place::var("h"))),
                        Box::new(hash_str_expr(Expr::Place(
                            Place::var("n").field("leaf").field("tag"),
                        ))),
                    ),
                },
                Stmt::Assign {
                    place: Place::var("h"),
                    op: AssignOp::Assign,
                    value: Expr::HashMix(
                        Box::new(Expr::Place(Place::var("h"))),
                        Box::new(hash_str_expr(Expr::Place(
                            Place::var("n").field("leaf").field("alt"),
                        ))),
                    ),
                },
                Stmt::Let {
                    name: "bv".into(),
                    ty: Ty::View(Box::new(Ty::Struct(leaf_id))),
                    init: Expr::MethodCall {
                        receiver: Box::new(Expr::Place(Place::var("n").field("boxed"))),
                        method: "view".into(),
                        args: vec![],
                        try_q: false,
                    },
                },
                Stmt::Assign {
                    place: Place::var("h"),
                    op: AssignOp::Assign,
                    value: Expr::HashMix(
                        Box::new(Expr::Place(Place::var("h"))),
                        Box::new(hash_str_expr(Expr::Place(Place::var("bv").field("tag")))),
                    ),
                },
                Stmt::Assign {
                    place: Place::var("h"),
                    op: AssignOp::Assign,
                    value: Expr::HashMix(
                        Box::new(Expr::Place(Place::var("h"))),
                        Box::new(Expr::BuiltinCall {
                            path: "bs_hash_strs".into(),
                            is_service: false,
                            args: vec![CallArg::borrow(Expr::MethodCall {
                                receiver: Box::new(Expr::Place(Place::var("n").field("items"))),
                                method: "view_of".into(),
                                args: vec![],
                                try_q: false,
                            })],
                            try_q: false,
                        }),
                    ),
                },
                Stmt::Assign {
                    place: Place::var("h"),
                    op: AssignOp::Assign,
                    value: Expr::HashMix(
                        Box::new(Expr::Place(Place::var("h"))),
                        Box::new(Expr::Cast {
                            expr: Box::new(Expr::Place(Place::var("n").field("score"))),
                            target: PrimTy::U64,
                        }),
                    ),
                },
            ],
            Expr::Place(Place::var("h")),
        ),
    });

    // === Synthesize randomized compositional ownership-graph `case_main` ===
    let mut stmts = Vec::with_capacity(64);
    stmts.push(Stmt::Let {
        name: "acc".into(),
        ty: Ty::u64(),
        init: Expr::Lit(Literal::U64(seed ^ 0x517C_C1B7_2722_0A95u64)),
    });
    stmts.push(Stmt::Let {
        name: "n1".into(),
        ty: Ty::Struct(node_id),
        init: Expr::UserCall {
            callee: "mk_node".into(),
            args: vec![CallArg::borrow(Expr::Lit(Literal::U64(
                rng.gen_range(1..500),
            )))],
            try_q: false,
        },
    });
    stmts.push(Stmt::Let {
        name: "n2".into(),
        ty: Ty::Struct(node_id),
        init: Expr::UserCall {
            callee: "mk_node".into(),
            args: vec![CallArg::borrow(Expr::Lit(Literal::U64(
                rng.gen_range(501..1000),
            )))],
            try_q: false,
        },
    });
    stmts.push(Stmt::Let {
        name: "st".into(),
        ty: Ty::Enum(state_id),
        init: Expr::EnumLit {
            enum_id: state_id,
            variant: "Carrying".into(),
            fields: vec![
                ("s".into(), heap_str_expr(Expr::Lit(Literal::U64(rng.gen_range(1000..2000))))),
                (
                    "b".into(),
                    Expr::BuiltinCall {
                        path: "Box.new".into(),
                        is_service: false,
                        args: vec![CallArg::borrow(Expr::UserCall {
                            callee: "mk_leaf".into(),
                            args: vec![CallArg::borrow(Expr::Lit(Literal::U64(
                                rng.gen_range(2000..3000),
                            )))],
                            try_q: false,
                        })],
                        try_q: false,
                    },
                ),
                ("k".into(), Expr::Lit(Literal::U64(rng.gen_range(1..100)))),
            ],
        },
    });

    let n_steps = rng.gen_range(6..=10);
    for step_i in 0..n_steps {
        let tag_v = rng.gen_range(3000u64..99999u64);
        match rng.gen_range(0..8) {
            0 => {
                // Rule 3 + Rule 4 + Rule 5 + Rule 13:
                // Hold ViewHolder viewing n1.label & n2.leaf.tag, call `advance_score(mut n1)` (disjoint!),
                // hash ViewHolder, then mutate n1.label & n2.leaf.tag AFTER ViewHolder's last use!
                tags.insert("rule4-rule5-viewholder".into());
                let vh = format!("vh_{step_i}");
                let sc = format!("sc_{step_i}");
                let delta = rng.gen_range(-50i64..=50i64);
                stmts.push(Stmt::Let {
                    name: vh.clone(),
                    ty: Ty::Struct(holder_id),
                    init: Expr::StructLit {
                        struct_id: holder_id,
                        fields: vec![
                            (
                                "head".into(),
                                Expr::StrSliceView {
                                    base: Box::new(Expr::Place(Place::var("n1").field("label"))),
                                    lo: Box::new(Expr::Lit(Literal::U64(2))),
                                    hi: Box::new(Expr::Lit(Literal::U64(16))),
                                },
                            ),
                            (
                                "tail".into(),
                                Expr::StrSliceView {
                                    base: Box::new(Expr::Place(
                                        Place::var("n2").field("leaf").field("tag"),
                                    )),
                                    lo: Box::new(Expr::Lit(Literal::U64(1))),
                                    hi: Box::new(Expr::Lit(Literal::U64(15))),
                                },
                            ),
                            ("tag".into(), Expr::Lit(Literal::U64(tag_v))),
                        ],
                        rest: None,
                    },
                });
                // Rule 5: interprocedural `mut n1` modifying ONLY disjoint `n1.score` while `vh` is live!
                stmts.push(Stmt::Let {
                    name: sc.clone(),
                    ty: Ty::i64(),
                    init: Expr::UserCall {
                        callee: "advance_score".into(),
                        args: vec![
                            CallArg::by_mut(Expr::Place(Place::var("n1"))),
                            CallArg::borrow(Expr::Lit(Literal::I64(delta))),
                        ],
                        try_q: false,
                    },
                });
                // Final use of `vh`: hash both views!
                stmts.push(mix_acc(Expr::HashMix(
                    Box::new(hash_view_expr(Expr::Place(Place::var(&vh).field("head")))),
                    Box::new(hash_view_expr(Expr::Place(Place::var(&vh).field("tail")))),
                )));
                stmts.push(mix_acc(Expr::Cast {
                    expr: Box::new(Expr::Place(Place::var(&sc))),
                    target: PrimTy::U64,
                }));
                // Rule 3 NLL: now that `vh` is dead, mutate BOTH owners + churn heap!
                stmts.push(Stmt::Expr(Expr::MethodCall {
                    receiver: Box::new(Expr::Place(Place::var("n1").field("label"))),
                    method: "push".into(),
                    args: vec![CallArg::borrow(Expr::Lit(Literal::Str("-after-vh".into())))],
                    try_q: false,
                }));
                stmts.push(Stmt::Assign {
                    place: Place::var("n2").field("leaf").field("tag"),
                    op: AssignOp::Assign,
                    value: heap_str_expr(Expr::Lit(Literal::U64(tag_v + 1))),
                });
            }
            1 => {
                // Rule 11: Multi-hop chained view summary + disjoint mutation + NLL release!
                tags.insert("rule11-chain-view".into());
                let cv = format!("cv_{step_i}");
                let pv = format!("pv_{step_i}");
                let c1 = rng.gen_bool(0.5);
                let c2 = rng.gen_bool(0.5);
                stmts.push(Stmt::Let {
                    name: cv.clone(),
                    ty: Ty::View(Box::new(Ty::str_ty())),
                    init: Expr::UserCall {
                        callee: "chain_view".into(),
                        args: vec![
                            CallArg::borrow(Expr::Place(Place::var("n1"))),
                            CallArg::borrow(Expr::Place(Place::var("n2"))),
                            CallArg::borrow(Expr::Lit(Literal::Bool(c1))),
                        ],
                        try_q: false,
                    },
                });
                stmts.push(Stmt::Let {
                    name: pv.clone(),
                    ty: Ty::View(Box::new(Ty::str_ty())),
                    init: Expr::UserCall {
                        callee: "pick_view".into(),
                        args: vec![
                            CallArg::borrow(Expr::Place(Place::var(&cv))),
                            CallArg::borrow(Expr::StrSliceView {
                                base: Box::new(Expr::Place(
                                    Place::var("n1").field("leaf").field("alt"),
                                )),
                                lo: Box::new(Expr::Lit(Literal::U64(0))),
                                hi: Box::new(Expr::Lit(Literal::U64(12))),
                            }),
                            CallArg::borrow(Expr::Lit(Literal::Bool(c2))),
                        ],
                        try_q: false,
                    },
                });
                // Hash chained view `pv` (Rule 11 multi-origin loan ends at this last use!),
                // then immediately mutate both `n2.score` and `n1.leaf.alt` (Rule 3 NLL)!
                stmts.push(mix_acc(hash_view_expr(Expr::Place(Place::var(&pv)))));
                stmts.push(Stmt::Assign {
                    place: Place::var("n2").field("score"),
                    op: AssignOp::Assign,
                    value: Expr::SafeMath(
                        SafeOp::Add,
                        PrimTy::I64,
                        Box::new(Expr::Place(Place::var("n2").field("score"))),
                        Box::new(Expr::Lit(Literal::I64(11))),
                    ),
                });
                stmts.push(Stmt::Assign {
                    place: Place::var("n1").field("leaf").field("alt"),
                    op: AssignOp::Assign,
                    value: heap_str_expr(Expr::Lit(Literal::U64(tag_v + 2))),
                });
            }
            2 => {
                // Rule 8: Temporarily empty `mut` field + `errdefer` + `try/catch`!
                tags.insert("rule8-empty-mut-errdefer".into());
                let trip = rng.gen_bool(0.5);
                let target_node = if rng.gen_bool(0.5) { "n1" } else { "n2" };
                let res_v = format!("sw_{step_i}");
                stmts.push(Stmt::Let {
                    name: res_v.clone(),
                    ty: Ty::u64(),
                    init: Expr::TryCatch {
                        try_blk: Box::new(Block::with_tail(
                            vec![],
                            Expr::UserCall {
                                callee: "swap_empty_field".into(),
                                args: vec![
                                    CallArg::by_mut(Expr::Place(
                                        Place::var(target_node).field("leaf"),
                                    )),
                                    CallArg::by_move(heap_str_expr(Expr::Lit(Literal::U64(tag_v)))),
                                    CallArg::borrow(Expr::Lit(Literal::Bool(trip))),
                                ],
                                try_q: true,
                            },
                        )),
                        catch_arms: vec![
                            MatchArm {
                                pat: Pattern::EnumVariant {
                                    enum_id: err_id,
                                    variant: "Empty".into(),
                                    bindings: vec![],
                                },
                                guard: None,
                                body: Block::with_tail(vec![], Expr::Lit(Literal::U64(77))),
                            },
                            MatchArm {
                                pat: Pattern::EnumVariant {
                                    enum_id: err_id,
                                    variant: "Bad".into(),
                                    bindings: vec![
                                        ("code".into(), format!("ec_{step_i}")),
                                        ("msg".into(), format!("em_{step_i}")),
                                    ],
                                },
                                guard: None,
                                body: Block::with_tail(
                                    vec![],
                                    Expr::HashMix(
                                        Box::new(Expr::Place(Place::var(format!("ec_{step_i}")))),
                                        Box::new(hash_str_expr(Expr::Place(Place::var(format!(
                                            "em_{step_i}"
                                        ))))),
                                    ),
                                ),
                            },
                        ],
                    },
                });
                stmts.push(mix_acc(Expr::Place(Place::var(&res_v))));
            }
            3 => {
                // Rule 13: `PlaceView { node: n1, bias: acc }` struct holding `view Node`!
                tags.insert("rule13-place-view".into());
                let pv = format!("pvw_{step_i}");
                stmts.push(Stmt::Let {
                    name: pv.clone(),
                    ty: Ty::Struct(pview_id),
                    init: Expr::StructLit {
                        struct_id: pview_id,
                        fields: vec![
                            ("node".into(), Expr::Place(Place::var("n1"))),
                            ("bias".into(), Expr::Place(Place::var("acc"))),
                        ],
                        rest: None,
                    },
                });
                stmts.push(mix_acc(Expr::HashMix(
                    Box::new(hash_str_expr(Expr::Place(
                        Place::var(&pv).field("node").field("label"),
                    ))),
                    Box::new(hash_str_expr(Expr::Place(
                        Place::var(&pv).field("node").field("leaf").field("tag"),
                    ))),
                )));
                // Mutate `n1` after `pvw` ends!
                stmts.push(Stmt::Assign {
                    place: Place::var("n1").field("label"),
                    op: AssignOp::Assign,
                    value: heap_str_expr(Expr::Lit(Literal::U64(tag_v + 3))),
                });
            }
            4 => {
                // Rule 14: `Vec<view str>` across 3 live owners + subsequent mutation + churn!
                tags.insert("rule14-vec-views".into());
                stmts.push(mix_acc(Expr::UserCall {
                    callee: "vec_of_views".into(),
                    args: vec![
                        CallArg::borrow(Expr::Place(Place::var("n1").field("label"))),
                        CallArg::borrow(Expr::Place(Place::var("n1").field("leaf").field("tag"))),
                        CallArg::borrow(Expr::Place(Place::var("n2").field("label"))),
                    ],
                    try_q: false,
                }));
                stmts.push(Stmt::Expr(Expr::MethodCall {
                    receiver: Box::new(Expr::Place(Place::var("n2").field("label"))),
                    method: "push".into(),
                    args: vec![CallArg::borrow(Expr::Lit(Literal::Str("-post-vv".into())))],
                    try_q: false,
                }));
            }
            5 => {
                // Rule 12: `provide { std.mem.Arena }` region-scoped slices!
                tags.insert("rule12-arena".into());
                let n_elems = rng.gen_range(4u64..16u64);
                stmts.push(mix_acc(Expr::UserCall {
                    callee: "arena_transform".into(),
                    args: vec![
                        CallArg::borrow(Expr::Place(Place::var("acc"))),
                        CallArg::borrow(Expr::Lit(Literal::U64(n_elems))),
                    ],
                    try_q: false,
                }));
            }
            6 => {
                // `Box<Leaf>`: view -> replace -> take -> eat -> churn -> set!
                tags.insert("box-replace-take".into());
                let bv = format!("bxv_{step_i}");
                let old_b = format!("oldb_{step_i}");
                stmts.push(Stmt::Let {
                    name: bv.clone(),
                    ty: Ty::View(Box::new(Ty::Struct(leaf_id))),
                    init: Expr::MethodCall {
                        receiver: Box::new(Expr::Place(Place::var("n1").field("boxed"))),
                        method: "view".into(),
                        args: vec![],
                        try_q: false,
                    },
                });
                stmts.push(mix_acc(hash_str_expr(Expr::Place(
                    Place::var(&bv).field("tag"),
                ))));
                stmts.push(Stmt::Let {
                    name: old_b.clone(),
                    ty: Ty::Box(Box::new(Ty::Struct(leaf_id))),
                    init: Expr::BuiltinCall {
                        path: "std.mem.replace".into(),
                        is_service: false,
                        args: vec![
                            CallArg::by_mut(Expr::Place(Place::var("n1").field("boxed"))),
                            CallArg::borrow(Expr::BuiltinCall {
                                path: "Box.new".into(),
                                is_service: false,
                                args: vec![CallArg::borrow(Expr::UserCall {
                                    callee: "mk_leaf".into(),
                                    args: vec![CallArg::borrow(Expr::Lit(Literal::U64(tag_v)))],
                                    try_q: false,
                                })],
                                try_q: false,
                            }),
                        ],
                        try_q: false,
                    },
                });
                stmts.push(mix_acc(Expr::UserCall {
                    callee: "eat_leaf".into(),
                    args: vec![CallArg::by_move(Expr::MethodCall {
                        receiver: Box::new(Expr::Place(Place::var(&old_b))),
                        method: "take".into(),
                        args: vec![],
                        try_q: false,
                    })],
                    try_q: false,
                }));
                stmts.push(Stmt::Expr(Expr::MethodCall {
                    receiver: Box::new(Expr::Place(Place::var("n2").field("boxed"))),
                    method: "set".into(),
                    args: vec![CallArg::borrow(Expr::UserCall {
                        callee: "mk_leaf".into(),
                        args: vec![CallArg::borrow(Expr::Lit(Literal::U64(tag_v + 5)))],
                        try_q: false,
                    })],
                    try_q: false,
                }));
            }
            _ => {
                // `std.mem.swap` + `Vec<str>` push + `OwnState` match & overwrite!
                tags.insert("swap-enum-churn".into());
                stmts.push(Stmt::Expr(Expr::BuiltinCall {
                    path: "std.mem.swap".into(),
                    is_service: false,
                    args: vec![
                        CallArg::by_mut(Expr::Place(Place::var("n1").field("label"))),
                        CallArg::by_mut(Expr::Place(Place::var("n2").field("leaf").field("alt"))),
                    ],
                    try_q: false,
                }));
                stmts.push(Stmt::Expr(Expr::MethodCall {
                    receiver: Box::new(Expr::Place(Place::var("n1").field("items"))),
                    method: "push".into(),
                    args: vec![CallArg::borrow(heap_str_expr(Expr::Lit(Literal::U64(tag_v))))],
                    try_q: false,
                }));
                stmts.push(Stmt::Match {
                    scrutinee: Expr::Place(Place::var("st")),
                    arms: vec![
                        MatchArm {
                            pat: Pattern::EnumVariant {
                                enum_id: state_id,
                                variant: "Idle".into(),
                                bindings: vec![],
                            },
                            guard: None,
                            body: Block::from_stmts(vec![mix_acc(Expr::Lit(Literal::U64(1)))]),
                        },
                        MatchArm {
                            pat: Pattern::EnumVariant {
                                enum_id: state_id,
                                variant: "Carrying".into(),
                                bindings: vec![
                                    ("s".into(), format!("cs_{step_i}")),
                                    ("b".into(), format!("cb_{step_i}")),
                                    ("k".into(), format!("ck_{step_i}")),
                                ],
                            },
                            guard: None,
                            body: Block::from_stmts(vec![
                                mix_acc(hash_str_expr(Expr::Place(Place::var(format!(
                                    "cs_{step_i}"
                                ))))),
                                mix_acc(Expr::Place(Place::var(format!("ck_{step_i}")))),
                            ]),
                        },
                        MatchArm {
                            pat: Pattern::EnumVariant {
                                enum_id: state_id,
                                variant: "Pair".into(),
                                bindings: vec![
                                    ("a".into(), format!("pa_{step_i}")),
                                    ("b".into(), format!("pb_{step_i}")),
                                ],
                            },
                            guard: None,
                            body: Block::from_stmts(vec![mix_acc(Expr::HashMix(
                                Box::new(hash_str_expr(Expr::Place(Place::var(format!(
                                    "pa_{step_i}"
                                ))))),
                                Box::new(hash_str_expr(Expr::Place(Place::var(format!(
                                    "pb_{step_i}"
                                ))))),
                            ))]),
                        },
                    ],
                });
                stmts.push(Stmt::Assign {
                    place: Place::var("st"),
                    op: AssignOp::Assign,
                    value: Expr::EnumLit {
                        enum_id: state_id,
                        variant: "Pair".into(),
                        fields: vec![
                            ("a".into(), heap_str_expr(Expr::Lit(Literal::U64(tag_v + 10)))),
                            ("b".into(), heap_str_expr(Expr::Lit(Literal::U64(tag_v + 11)))),
                        ],
                    },
                });
            }
        }
        // Interleave aggressive heap churn after every ownership step so any premature drop / UAF
        // immediately gets overwritten with 0xDD / fresh allocations!
        stmts.push(mix_acc(Expr::BuiltinCall {
            path: "bs_churn".into(),
            is_service: false,
            args: vec![CallArg::borrow(Expr::Place(Place::var("acc")))],
            try_q: false,
        }));
    }

    // Final deep hash of BOTH live nodes so every surviving heap buffer is dereferenced byte-by-byte!
    stmts.push(mix_acc(Expr::UserCall {
        callee: "hash_node".into(),
        args: vec![CallArg::borrow(Expr::Place(Place::var("n1")))],
        try_q: false,
    }));
    stmts.push(mix_acc(Expr::UserCall {
        callee: "hash_node".into(),
        args: vec![CallArg::borrow(Expr::Place(Place::var("n2")))],
        try_q: false,
    }));

    functions.push(FnDecl {
            type_params: vec![],
        name: "case_main".into(),
        is_pub: false,
        attrs: FnAttrs::default(),
        params: vec![],
        ret_ty: Ty::u64(),
        return_origins: vec![],
        needs: vec![],
        fails: vec![],
        requires: None,
        ensures: None,
        is_const_eligible: false,
        body: Block::with_tail(stmts, Expr::Place(Place::var("acc"))),
    });

    Program {
        seed,
        campaign: "own-ast".to_string(),
        tags: tags.into_iter().collect(),
        namespace: "bsfuzz".to_string(),
        types: tt,
        consts: vec![],
        functions,
        entry_fn: "case_main".to_string(),
        const_checks: vec![],
        compare_pool_in_test: false,
            emit_main: false,
        extra_decls: vec![],
    }
}

fn heap_str_expr(tag: Expr) -> Expr {
    Expr::BuiltinCall {
        path: "bs_heap_str".into(),
        is_service: false,
        args: vec![CallArg::borrow(tag)],
        try_q: false,
    }
}

fn hash_str_expr(e: Expr) -> Expr {
    Expr::BuiltinCall {
        path: "bs_hash_str".into(),
        is_service: false,
        args: vec![CallArg::borrow(e)],
        try_q: false,
    }
}

fn hash_view_expr(e: Expr) -> Expr {
    Expr::BuiltinCall {
        path: "bs_hash_view".into(),
        is_service: false,
        args: vec![CallArg::borrow(e)],
        try_q: false,
    }
}

fn mix_acc(val: Expr) -> Stmt {
    Stmt::Assign {
        place: Place::var("acc"),
        op: AssignOp::Assign,
        value: Expr::HashMix(Box::new(Expr::Place(Place::var("acc"))), Box::new(val)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_deterministic_own_ast_with_all_rules() {
        let p1 = generate_own_ast_program(17);
        let p2 = generate_own_ast_program(17);
        assert_eq!(p1, p2);
        let src = p1.render_standalone();
        assert!(src.contains("struct ViewHolder"));
        assert!(src.contains("struct PlaceView"));
        assert!(src.contains("std.mem.Arena"));
        assert!(src.contains("errdefer"));
        assert!(src.contains("Vec<view str>"));
    }
}
