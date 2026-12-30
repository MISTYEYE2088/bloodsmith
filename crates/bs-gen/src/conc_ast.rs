//! Typed-AST Structured Concurrency Differential Synthesizer (`conc_ast`).
//!
//! Synthesizes race-free, 100%-deterministic concurrent Blood programs as strongly-typed
//! `bs_ast::Program` ASTs exercising:
//! - `scope { ... }` and `scope(max_concurrency = N) { ... }`
//! - `fork { ... }` + `Task.join_ok(move t)` & fallible `Task.join(move t)`
//! - `all { e1, e2, e3 }` (both infallible tuple joins AND fallible sibling cancellation + heap drop!)
//! - `std.sync.Atomic<u64>` commutative `fetch_add` across concurrent forks
//! - `std.sync.Shared<std.sync.Mutex<AccState>>` linear atomic-RC (`new_mutex`, `share`, `with_mutex`, `release_mutex`)
//! - `std.sync.Channel<u64>` + `Sink` MPMC producer/consumer with commutative reduction & linear `release`
//! - `std.tasks.par_map` parallel map over owned slices
//! - `provide { std.mem.Arena }` inside concurrent worker functions
//!
//! Two campaign modes share the exact same concurrent AST kernel `conc_work() -> u64 needs { std.tasks.Tasks }`:
//! 1. `conc-ast` (`Tasks.Deterministic`): 100% compatible with VM + LLVM-dev + LLVM-rel + x64 + ASan + Guard!
//! 2. `conc-pool` (`Deterministic == PoolTasks` differential): runs `conc_work()` under BOTH
//!    `provide { std.tasks.Tasks.Deterministic }` AND `provide { std.tasks.PoolTasks }` (real OS thread pool)
//!    and asserts exact bit-for-bit equality `assert det == pool`!

use bs_ast::{
    AssignOp, Block, CallArg, CaseUnit, EnumDef, EnumId, Expr, FieldDef, FnAttrs, FnDecl,
    Literal, MatchArm, Param, ParamMode, Pattern, Place, PrimTy, Program, SafeOp, Stmt, StructDef,
    StructId, Ty, TypeTable, VariantDef,
};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::collections::BTreeSet;

/// Entry point for `conc-ast` (deterministic scheduler: runs cleanly on VM, LLVM-dev, LLVM-rel, x64, ASan, Guard).
pub fn generate_conc_ast_case(seed: u64) -> CaseUnit {
    CaseUnit::from_program(generate_conc_ast_program(seed, false))
}

/// Entry point for `conc-pool` (native differential: runs same concurrent kernel on BOTH `Tasks.Deterministic`
/// and multi-threaded OS `PoolTasks` and asserts exact checksum equality!).
pub fn generate_conc_pool_case(seed: u64) -> CaseUnit {
    CaseUnit::from_program(generate_conc_ast_program(seed, true))
}

/// Deterministically synthesize a typed concurrent Blood `Program` AST.
pub fn generate_conc_ast_program(seed: u64, compare_with_pool: bool) -> Program {
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xC0CC_A570_9E37_79B9u64);
    let mut tags: BTreeSet<String> = BTreeSet::new();
    tags.insert(if compare_with_pool {
        "conc-pool".into()
    } else {
        "conc-ast".into()
    });

    let mut tt = TypeTable::default();

    // Struct 0: AccState (held inside `Shared<Mutex<AccState>>`; commutative sum + xor + count!)
    let acc_state_id: StructId = tt.add_struct(StructDef {
                type_params: vec![],
        id: 0,
        name: "AccState".into(),
        is_pub: true,
        repr_c: false,
        align: None,
        derive_copy: true,
        derive_eq: true,
        derive_show: false,
        fields: vec![
            FieldDef {
                name: "sum".into(),
                ty: Ty::u64(),
                is_pub: true,
                default_expr: Some(Expr::Lit(Literal::U64(0))),
            },
            FieldDef {
                name: "xor_acc".into(),
                ty: Ty::u64(),
                is_pub: true,
                default_expr: Some(Expr::Lit(Literal::U64(0))),
            },
            FieldDef {
                name: "cnt".into(),
                ty: Ty::u64(),
                is_pub: true,
                default_expr: Some(Expr::Lit(Literal::U64(0))),
            },
        ],
    });

    // Enum 0: ConcErr (heap-owning error for fallible `all { ... }` cancellation cleanup!)
    let err_id: EnumId = tt.add_enum(EnumDef {
                type_params: vec![],
        id: 0,
        name: "ConcErr".into(),
        is_pub: true,
        is_error: true,
        derive_copy: false,
        derive_eq: true,
        derive_show: false,
        variants: vec![
            VariantDef {
                name: "Trip".into(),
                fields: vec![
                    FieldDef {
                        name: "id".into(),
                        ty: Ty::u64(),
                        is_pub: true,
                        default_expr: None,
                    },
                    FieldDef {
                        name: "note".into(),
                        ty: Ty::str_ty(),
                        is_pub: true,
                        default_expr: None,
                    },
                ],
            },
            VariantDef {
                name: "Cancelled".into(),
                fields: vec![],
            },
        ],
    });

    let mut functions = Vec::with_capacity(6);

    // Helper 1: worker_compute(id: u64, rounds: u64) -> u64
    // Pure CPU + heap string + optional Arena work executed inside forked tasks and par_map!
    let use_arena_in_worker = rng.gen_bool(0.6);
    if use_arena_in_worker {
        tags.insert("conc-arena".into());
    }
    let worker_body = {
        let mut stmts = vec![
            Stmt::Let {
                name: "h".into(),
                ty: Ty::u64(),
                init: Expr::HashMix(
                    Box::new(Expr::Place(Place::var("id"))),
                    Box::new(Expr::Place(Place::var("rounds"))),
                ),
            },
            Stmt::Let {
                name: "s".into(),
                ty: Ty::str_ty(),
                init: Expr::BuiltinCall {
                    path: "bs_heap_str".into(),
                    is_service: false,
                    args: vec![CallArg::borrow(Expr::Place(Place::var("id")))],
                    try_q: false,
                },
            },
            Stmt::Assign {
                place: Place::var("h"),
                op: AssignOp::Assign,
                value: Expr::HashMix(
                    Box::new(Expr::Place(Place::var("h"))),
                    Box::new(Expr::BuiltinCall {
                        path: "bs_hash_str".into(),
                        is_service: false,
                        args: vec![CallArg::borrow(Expr::Place(Place::var("s")))],
                        try_q: false,
                    }),
                ),
            },
            Stmt::ForRange {
                var: "i".into(),
                start: Expr::Lit(Literal::U64(0)),
                end: Expr::Place(Place::var("rounds")),
                inclusive: false,
                body: Block::from_stmts(vec![Stmt::Assign {
                    place: Place::var("h"),
                    op: AssignOp::Assign,
                    value: Expr::HashMix(
                        Box::new(Expr::Place(Place::var("h"))),
                        Box::new(Expr::SafeMath(
                            SafeOp::Mul,
                            PrimTy::U64,
                            Box::new(Expr::SafeMath(
                                SafeOp::Add,
                                PrimTy::U64,
                                Box::new(Expr::Place(Place::var("i"))),
                                Box::new(Expr::Lit(Literal::U64(1))),
                            )),
                            Box::new(Expr::SafeMath(
                                SafeOp::Add,
                                PrimTy::U64,
                                Box::new(Expr::Place(Place::var("id"))),
                                Box::new(Expr::Lit(Literal::U64(7))),
                            )),
                        )),
                    ),
                }]),
            },
        ];
        if use_arena_in_worker {
            stmts.push(Stmt::Let {
                name: "ar".into(),
                ty: Ty::u64(),
                init: Expr::ProvideExpr {
                    layer: "std.mem.Arena".into(),
                    body: Box::new(Block::with_tail(
                        vec![Stmt::Let {
                            name: "sl".into(),
                            ty: Ty::Slice(Box::new(Ty::u64())),
                            init: Expr::BuiltinCall {
                                path: "std.slice.new".into(),
                                is_service: false,
                                args: vec![
                                    CallArg::borrow(Expr::Lit(Literal::U64(6))),
                                    CallArg::borrow(Expr::Place(Place::var("h"))),
                                ],
                                try_q: false,
                            },
                        }],
                        Expr::HashMix(
                            Box::new(Expr::Place(
                                Place::var("sl").index(Expr::Lit(Literal::U64(0))),
                            )),
                            Box::new(Expr::MethodCall {
                                receiver: Box::new(Expr::Place(Place::var("sl"))),
                                method: "len".into(),
                                args: vec![],
                                try_q: false,
                            }),
                        ),
                    )),
                },
            });
            stmts.push(Stmt::Assign {
                place: Place::var("h"),
                op: AssignOp::Assign,
                value: Expr::HashMix(
                    Box::new(Expr::Place(Place::var("h"))),
                    Box::new(Expr::Place(Place::var("ar"))),
                ),
            });
        }
        Block::with_tail(stmts, Expr::Place(Place::var("h")))
    };

    functions.push(FnDecl {
            type_params: vec![],
        name: "worker_compute".into(),
        is_pub: false,
        attrs: FnAttrs {
            inline: rng.gen_bool(0.35),
            overflow_wrap: false,
        },
        params: vec![
            Param {
                name: "id".into(),
                ty: Ty::u64(),
                mode: ParamMode::Borrow,
            },
            Param {
                name: "rounds".into(),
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
        body: worker_body,
    });

    // Helper 2: fallible_branch(id: u64, should_fail: bool) -> u64 fails { ConcErr }
    // Exercises heap string + defer cleanup during sibling cancellation in `all { ... }`!
    functions.push(FnDecl {
            type_params: vec![],
        name: "fallible_branch".into(),
        is_pub: false,
        attrs: FnAttrs::default(),
        params: vec![
            Param {
                name: "id".into(),
                ty: Ty::u64(),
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
                    name: "w".into(),
                    ty: Ty::u64(),
                    init: Expr::UserCall {
                        callee: "worker_compute".into(),
                        args: vec![
                            CallArg::borrow(Expr::Place(Place::var("id"))),
                            CallArg::borrow(Expr::Lit(Literal::U64(4))),
                        ],
                        try_q: false,
                    },
                },
                Stmt::Defer {
                    body: Block::from_stmts(vec![Stmt::Assign {
                        place: Place::var("w"),
                        op: AssignOp::BitXorAssign,
                        value: Expr::Lit(Literal::U64(0x1337)),
                    }]),
                },
                Stmt::If {
                    emi_id: None,
                    cond: Expr::Place(Place::var("should_fail")),
                    then_blk: Block::from_stmts(vec![Stmt::Fail(Expr::EnumLit {
                        enum_id: err_id,
                        variant: "Trip".into(),
                        fields: vec![
                            ("id".into(), Expr::Place(Place::var("id"))),
                            (
                                "note".into(),
                                Expr::BuiltinCall {
                                    path: "bs_heap_str".into(),
                                    is_service: false,
                                    args: vec![CallArg::borrow(Expr::Place(Place::var("w")))],
                                    try_q: false,
                                },
                            ),
                        ],
                    })]),
                    else_blk: None,
                },
            ],
            Expr::Place(Place::var("w")),
        ),
    });

    // Helper 3: par_item(x: u64) -> u64 (passed as named fn to `std.tasks.par_map`)
    functions.push(FnDecl {
            type_params: vec![],
        name: "par_item".into(),
        is_pub: false,
        attrs: FnAttrs::default(),
        params: vec![Param {
            name: "x".into(),
            ty: Ty::u64(),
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
            vec![],
            Expr::UserCall {
                callee: "worker_compute".into(),
                args: vec![
                    CallArg::borrow(Expr::Place(Place::var("x"))),
                    CallArg::borrow(Expr::Lit(Literal::U64(3))),
                ],
                try_q: false,
            },
        ),
    });

    // Helper 4: `conc_work() -> u64 needs { std.tasks.Tasks }`
    // Composes 4–6 randomized concurrent sub-patterns whose outputs are 100% schedule-invariant!
    let mut work_stmts = Vec::with_capacity(32);
    work_stmts.push(Stmt::Let {
        name: "acc".into(),
        ty: Ty::u64(),
        init: Expr::Lit(Literal::U64(seed ^ 0xA5A5_5A5A_1234_5678u64)),
    });

    let n_stages = rng.gen_range(4..=6);
    for st_i in 0..n_stages {
        let base_id = rng.gen_range(1u64..500u64);
        let rounds = rng.gen_range(2u64..=6u64);
        match (st_i + rng.gen_range(0..5)) % 5 {
            0 => {
                // Pattern A: `scope` / `scope(max_concurrency = N)` + 3 `fork`s + `Atomic<u64>` commutative fetch_add!
                tags.insert("scope-fork-atomic".into());
                let max_c = if rng.gen_bool(0.5) { Some(2u32) } else { None };
                let at_var = format!("at_{st_i}");
                let sres = format!("sr_{st_i}");
                work_stmts.push(Stmt::Let {
                    name: at_var.clone(),
                    ty: Ty::Inferred,
                    init: Expr::BuiltinCall {
                        path: "std.sync.Atomic.new<u64>".into(),
                        is_service: false,
                        args: vec![CallArg::borrow(Expr::Lit(Literal::U64(0)))],
                        try_q: false,
                    },
                });
                let mut sc_stmts = Vec::new();
                for fi in 0..3u64 {
                    let tname = format!("t_{st_i}_{fi}");
                    let tid = base_id + fi * 17;
                    sc_stmts.push(Stmt::Let {
                        name: tname,
                        ty: Ty::Inferred,
                        init: Expr::Fork(Box::new(Block::with_tail(
                            vec![
                                Stmt::Let {
                                    name: "v".into(),
                                    ty: Ty::u64(),
                                    init: Expr::UserCall {
                                        callee: "worker_compute".into(),
                                        args: vec![
                                            CallArg::borrow(Expr::Lit(Literal::U64(tid))),
                                            CallArg::borrow(Expr::Lit(Literal::U64(rounds))),
                                        ],
                                        try_q: false,
                                    },
                                },
                                Stmt::Let {
                                    name: "_prev".into(),
                                    ty: Ty::u64(),
                                    init: Expr::MethodCall {
                                        receiver: Box::new(Expr::Place(Place::var(&at_var))),
                                        method: "fetch_add".into(),
                                        args: vec![
                                            CallArg::borrow(Expr::Place(Place::var("v"))),
                                            CallArg::borrow(Expr::Place(Place::var(
                                                "std.sync.Ordering.AcqRel",
                                            ))),
                                        ],
                                        try_q: false,
                                    },
                                },
                            ],
                            Expr::Place(Place::var("v")),
                        ))),
                    });
                }
                // Join all 3 forks deterministically in fixed order `t_0`, `t_1`, `t_2`!
                for fi in 0..3u64 {
                    let tname = format!("t_{st_i}_{fi}");
                    let jv = format!("j_{st_i}_{fi}");
                    sc_stmts.push(Stmt::Let {
                        name: jv,
                        ty: Ty::u64(),
                        init: Expr::BuiltinCall {
                            path: "std.tasks.Task.join_ok".into(),
                            is_service: false,
                            args: vec![CallArg::by_move(Expr::Place(Place::var(tname)))],
                            try_q: false,
                        },
                    });
                }
                let join_hash = Expr::HashMix(
                    Box::new(Expr::HashMix(
                        Box::new(Expr::Place(Place::var(format!("j_{st_i}_0")))),
                        Box::new(Expr::Place(Place::var(format!("j_{st_i}_1")))),
                    )),
                    Box::new(Expr::Place(Place::var(format!("j_{st_i}_2")))),
                );
                work_stmts.push(Stmt::Let {
                    name: sres.clone(),
                    ty: Ty::u64(),
                    init: Expr::ScopeExpr {
                        max_concurrency: max_c,
                        body: Box::new(Block::with_tail(sc_stmts, join_hash)),
                    },
                });
                let at_fin = format!("af_{st_i}");
                work_stmts.push(Stmt::Let {
                    name: at_fin.clone(),
                    ty: Ty::u64(),
                    init: Expr::BuiltinCall {
                        path: "std.sync.Atomic.into_inner<u64>".into(),
                        is_service: false,
                        args: vec![CallArg::by_move(Expr::Place(Place::var(&at_var)))],
                        try_q: false,
                    },
                });
                work_stmts.push(mix_acc(Expr::HashMix(
                    Box::new(Expr::Place(Place::var(&sres))),
                    Box::new(Expr::Place(Place::var(&at_fin))),
                )));
            }
            1 => {
                // Pattern B: Linear `Shared<Mutex<AccState>>` shared across 3 `fork`s + commutative updates + `release_mutex`!
                tags.insert("shared-mutex-linear".into());
                let sh_var = format!("sh_{st_i}");
                work_stmts.push(Stmt::Let {
                    name: sh_var.clone(),
                    ty: Ty::Inferred,
                    init: Expr::BuiltinCall {
                        path: "std.sync.Shared.new_mutex".into(),
                        is_service: false,
                        args: vec![CallArg::borrow(Expr::StructLit {
                            struct_id: acc_state_id,
                            fields: vec![
                                ("sum".into(), Expr::Lit(Literal::U64(0))),
                                ("xor_acc".into(), Expr::Lit(Literal::U64(0))),
                                ("cnt".into(), Expr::Lit(Literal::U64(0))),
                            ],
                            rest: None,
                        })],
                        try_q: false,
                    },
                });
                let mut sc_stmts = Vec::new();
                for fi in 0..3u64 {
                    let tname = format!("mt_{st_i}_{fi}");
                    let tid = base_id + fi * 31;
                    sc_stmts.push(Stmt::Let {
                        name: tname,
                        ty: Ty::Inferred,
                        init: Expr::Fork(Box::new(Block::with_tail(
                            vec![
                                Stmt::Let {
                                    name: "local_sh".into(),
                                    ty: Ty::Inferred,
                                    init: Expr::MethodCall {
                                        receiver: Box::new(Expr::Place(Place::var(&sh_var))),
                                        method: "share".into(),
                                        args: vec![],
                                        try_q: false,
                                    },
                                },
                                Stmt::Let {
                                    name: "v".into(),
                                    ty: Ty::u64(),
                                    init: Expr::UserCall {
                                        callee: "worker_compute".into(),
                                        args: vec![
                                            CallArg::borrow(Expr::Lit(Literal::U64(tid))),
                                            CallArg::borrow(Expr::Lit(Literal::U64(rounds))),
                                        ],
                                        try_q: false,
                                    },
                                },
                                Stmt::Expr(Expr::BuiltinCall {
                                    path: "std.sync.Shared.with_mutex".into(),
                                    is_service: false,
                                    args: vec![
                                        CallArg::borrow(Expr::Place(Place::var("local_sh"))),
                                        CallArg::borrow(Expr::Closure {
                                            params: vec![(ParamMode::Mut, "s".into())],
                                            body: Box::new(Block::from_stmts(vec![
                                                Stmt::Assign {
                                                    place: Place::var("s").field("sum"),
                                                    op: AssignOp::Assign,
                                                    value: Expr::SafeMath(
                                                        SafeOp::Add,
                                                        PrimTy::U64,
                                                        Box::new(Expr::Place(
                                                            Place::var("s").field("sum"),
                                                        )),
                                                        Box::new(Expr::Place(Place::var("v"))),
                                                    ),
                                                },
                                                Stmt::Assign {
                                                    place: Place::var("s").field("xor_acc"),
                                                    op: AssignOp::BitXorAssign,
                                                    value: Expr::Place(Place::var("v")),
                                                },
                                                Stmt::Assign {
                                                    place: Place::var("s").field("cnt"),
                                                    op: AssignOp::Assign,
                                                    value: Expr::SafeMath(
                                                        SafeOp::Add,
                                                        PrimTy::U64,
                                                        Box::new(Expr::Place(
                                                            Place::var("s").field("cnt"),
                                                        )),
                                                        Box::new(Expr::Lit(Literal::U64(1))),
                                                    ),
                                                },
                                            ])),
                                        }),
                                    ],
                                    try_q: false,
                                }),
                                Stmt::Expr(Expr::BuiltinCall {
                                    path: "std.sync.Shared.release_mutex".into(),
                                    is_service: false,
                                    args: vec![CallArg::by_move(Expr::Place(Place::var(
                                        "local_sh",
                                    )))],
                                    try_q: false,
                                }),
                            ],
                            Expr::Place(Place::var("v")),
                        ))),
                    });
                }
                for fi in 0..3u64 {
                    let tname = format!("mt_{st_i}_{fi}");
                    sc_stmts.push(Stmt::Let {
                        name: format!("_mj_{st_i}_{fi}"),
                        ty: Ty::u64(),
                        init: Expr::BuiltinCall {
                            path: "std.tasks.Task.join_ok".into(),
                            is_service: false,
                            args: vec![CallArg::by_move(Expr::Place(Place::var(tname)))],
                            try_q: false,
                        },
                    });
                }
                work_stmts.push(Stmt::Scope {
                    max_concurrency: None,
                    body: Block::from_stmts(sc_stmts),
                });
                let snap = format!("snap_{st_i}");
                work_stmts.push(Stmt::Let {
                    name: snap.clone(),
                    ty: Ty::u64(),
                    init: Expr::BuiltinCall {
                        path: "std.sync.Shared.with_mutex".into(),
                        is_service: false,
                        args: vec![
                            CallArg::borrow(Expr::Place(Place::var(&sh_var))),
                            CallArg::borrow(Expr::Closure {
                                params: vec![(ParamMode::Mut, "s".into())],
                                body: Box::new(Block::with_tail(
                                    vec![],
                                    Expr::HashMix(
                                        Box::new(Expr::HashMix(
                                            Box::new(Expr::Place(Place::var("s").field("sum"))),
                                            Box::new(Expr::Place(Place::var("s").field("xor_acc"))),
                                        )),
                                        Box::new(Expr::Place(Place::var("s").field("cnt"))),
                                    ),
                                )),
                            }),
                        ],
                        try_q: false,
                    },
                });
                work_stmts.push(Stmt::Expr(Expr::BuiltinCall {
                    path: "std.sync.Shared.release_mutex".into(),
                    is_service: false,
                    args: vec![CallArg::by_move(Expr::Place(Place::var(&sh_var)))],
                    try_q: false,
                }));
                work_stmts.push(mix_acc(Expr::Place(Place::var(&snap))));
            }
            2 => {
                // Pattern C: `all { e1, e2, e3 }` infallible + fallible `try { all { ... } } catch { ... }`!
                tags.insert("all-combinator".into());
                let a = format!("aa_{st_i}");
                let b = format!("ab_{st_i}");
                let c = format!("ac_{st_i}");
                work_stmts.push(Stmt::LetTuple {
                    names: vec![a.clone(), b.clone(), c.clone()],
                    init: Expr::All(vec![
                        Expr::UserCall {
                            callee: "worker_compute".into(),
                            args: vec![
                                CallArg::borrow(Expr::Lit(Literal::U64(base_id))),
                                CallArg::borrow(Expr::Lit(Literal::U64(rounds))),
                            ],
                            try_q: false,
                        },
                        Expr::UserCall {
                            callee: "worker_compute".into(),
                            args: vec![
                                CallArg::borrow(Expr::Lit(Literal::U64(base_id + 1))),
                                CallArg::borrow(Expr::Lit(Literal::U64(rounds + 1))),
                            ],
                            try_q: false,
                        },
                        Expr::UserCall {
                            callee: "worker_compute".into(),
                            args: vec![
                                CallArg::borrow(Expr::Lit(Literal::U64(base_id + 2))),
                                CallArg::borrow(Expr::Lit(Literal::U64(rounds))),
                            ],
                            try_q: false,
                        },
                    ]),
                });
                work_stmts.push(mix_acc(Expr::HashMix(
                    Box::new(Expr::HashMix(
                        Box::new(Expr::Place(Place::var(&a))),
                        Box::new(Expr::Place(Place::var(&b))),
                    )),
                    Box::new(Expr::Place(Place::var(&c))),
                )));

                // Fallible `all { ... }` where exactly ONE known arm fails -> deterministic error value,
                // verifying clean cancellation + heap drop across BOTH Deterministic & PoolTasks!
                let fail_idx = rng.gen_range(0..2);
                let fc = format!("fc_{st_i}");
                work_stmts.push(Stmt::Let {
                    name: fc.clone(),
                    ty: Ty::u64(),
                    init: Expr::TryCatch {
                        try_blk: Box::new(Block::with_tail(
                            vec![Stmt::LetTuple {
                                names: vec![format!("fa_{st_i}"), format!("fb_{st_i}")],
                                init: Expr::All(vec![
                                    Expr::UserCall {
                                        callee: "fallible_branch".into(),
                                        args: vec![
                                            CallArg::borrow(Expr::Lit(Literal::U64(base_id + 10))),
                                            CallArg::borrow(Expr::Lit(Literal::Bool(fail_idx == 0))),
                                        ],
                                        try_q: true,
                                    },
                                    Expr::UserCall {
                                        callee: "fallible_branch".into(),
                                        args: vec![
                                            CallArg::borrow(Expr::Lit(Literal::U64(base_id + 20))),
                                            CallArg::borrow(Expr::Lit(Literal::Bool(fail_idx == 1))),
                                        ],
                                        try_q: true,
                                    },
                                ]),
                            }],
                            Expr::HashMix(
                                Box::new(Expr::Place(Place::var(format!("fa_{st_i}")))),
                                Box::new(Expr::Place(Place::var(format!("fb_{st_i}")))),
                            ),
                        )),
                        catch_arms: vec![
                            MatchArm {
                                pat: Pattern::EnumVariant {
                                    enum_id: err_id,
                                    variant: "Trip".into(),
                                    bindings: vec![
                                        ("id".into(), format!("eid_{st_i}")),
                                        ("note".into(), format!("enote_{st_i}")),
                                    ],
                                },
                                guard: None,
                                body: Block::with_tail(
                                    vec![],
                                    Expr::HashMix(
                                        Box::new(Expr::Place(Place::var(format!("eid_{st_i}")))),
                                        Box::new(Expr::BuiltinCall {
                                            path: "bs_hash_str".into(),
                                            is_service: false,
                                            args: vec![CallArg::borrow(Expr::Place(Place::var(
                                                format!("enote_{st_i}"),
                                            )))],
                                            try_q: false,
                                        }),
                                    ),
                                ),
                            },
                            MatchArm {
                                pat: Pattern::EnumVariant {
                                    enum_id: err_id,
                                    variant: "Cancelled".into(),
                                    bindings: vec![],
                                },
                                guard: None,
                                body: Block::with_tail(vec![], Expr::Lit(Literal::U64(999))),
                            },
                        ],
                    },
                });
                work_stmts.push(mix_acc(Expr::Place(Place::var(&fc))));
            }
            3 => {
                // Pattern D: Linear `Channel<u64>` + `Sink` producer/consumer (commutative sum+xor reduction)!
                tags.insert("channel-sink-linear".into());
                let ch = format!("ch_{st_i}");
                let sk = format!("sk_{st_i}");
                let csum = format!("csum_{st_i}");
                let cxor = format!("cxor_{st_i}");
                work_stmts.push(Stmt::Let {
                    name: ch.clone(),
                    ty: Ty::Inferred,
                    init: Expr::BuiltinCall {
                        path: "std.sync.Channel.new<u64>".into(),
                        is_service: false,
                        args: vec![CallArg::borrow(Expr::Lit(Literal::U64(8)))],
                        try_q: false,
                    },
                });
                work_stmts.push(Stmt::Let {
                    name: sk.clone(),
                    ty: Ty::Inferred,
                    init: Expr::MethodCall {
                        receiver: Box::new(Expr::Place(Place::var(&ch))),
                        method: "sink".into(),
                        args: vec![],
                        try_q: false,
                    },
                });
                work_stmts.push(Stmt::Let {
                    name: csum.clone(),
                    ty: Ty::u64(),
                    init: Expr::Lit(Literal::U64(0)),
                });
                work_stmts.push(Stmt::Let {
                    name: cxor.clone(),
                    ty: Ty::u64(),
                    init: Expr::Lit(Literal::U64(0)),
                });
                // Two producers send 2 items each via cloned `Sink`, then release sinks -> channel closes cleanly!
                let mut sc_stmts = Vec::new();
                for pi in 0..2u64 {
                    let pname = format!("pt_{st_i}_{pi}");
                    let tid = base_id + pi * 53;
                    sc_stmts.push(Stmt::Let {
                        name: pname,
                        ty: Ty::Inferred,
                        init: Expr::Fork(Box::new(Block::with_tail(
                            vec![
                                Stmt::Let {
                                    name: "s_loc".into(),
                                    ty: Ty::Inferred,
                                    init: Expr::BuiltinCall {
                                        path: "std.sync.Sink.share".into(),
                                        is_service: false,
                                        args: vec![CallArg::borrow(Expr::Place(Place::var(&sk)))],
                                        try_q: false,
                                    },
                                },
                                Stmt::ForRange {
                                    var: "k".into(),
                                    start: Expr::Lit(Literal::U64(0)),
                                    end: Expr::Lit(Literal::U64(3)),
                                    inclusive: false,
                                    body: Block::from_stmts(vec![
                                        Stmt::Let {
                                            name: "item".into(),
                                            ty: Ty::u64(),
                                            init: Expr::UserCall {
                                                callee: "worker_compute".into(),
                                                args: vec![
                                                    CallArg::borrow(Expr::SafeMath(
                                                        SafeOp::Add,
                                                        PrimTy::U64,
                                                        Box::new(Expr::Lit(Literal::U64(tid))),
                                                        Box::new(Expr::Place(Place::var("k"))),
                                                    )),
                                                    CallArg::borrow(Expr::Lit(Literal::U64(2))),
                                                ],
                                                try_q: false,
                                            },
                                        },
                                        Stmt::Let {
                                            name: "_sent".into(),
                                            ty: Ty::Inferred,
                                            init: Expr::MethodCall {
                                                receiver: Box::new(Expr::Place(Place::var(
                                                    "s_loc",
                                                ))),
                                                method: "try_send".into(),
                                                args: vec![CallArg::by_move(Expr::Place(
                                                    Place::var("item"),
                                                ))],
                                                try_q: false,
                                            },
                                        },
                                    ]),
                                },
                                Stmt::Expr(Expr::BuiltinCall {
                                    path: "std.sync.Sink.release".into(),
                                    is_service: false,
                                    args: vec![CallArg::by_move(Expr::Place(Place::var("s_loc")))],
                                    try_q: false,
                                }),
                            ],
                            Expr::Lit(Literal::U64(1)),
                        ))),
                    });
                }
                for pi in 0..2u64 {
                    let pname = format!("pt_{st_i}_{pi}");
                    sc_stmts.push(Stmt::Let {
                        name: format!("_pj_{st_i}_{pi}"),
                        ty: Ty::u64(),
                        init: Expr::BuiltinCall {
                            path: "std.tasks.Task.join_ok".into(),
                            is_service: false,
                            args: vec![CallArg::by_move(Expr::Place(Place::var(pname)))],
                            try_q: false,
                        },
                    });
                }
                work_stmts.push(Stmt::Scope {
                    max_concurrency: None,
                    body: Block::from_stmts(sc_stmts),
                });
                // Release original sink -> closes channel; drain all 6 items commutatively!
                work_stmts.push(Stmt::Expr(Expr::BuiltinCall {
                    path: "std.sync.Sink.release".into(),
                    is_service: false,
                    args: vec![CallArg::by_move(Expr::Place(Place::var(&sk)))],
                    try_q: false,
                }));
                work_stmts.push(Stmt::ForRange {
                    var: format!("ri_{st_i}"),
                    start: Expr::Lit(Literal::U64(0)),
                    end: Expr::Lit(Literal::U64(6)),
                    inclusive: false,
                    body: Block::from_stmts(vec![
                        Stmt::Let {
                            name: "got".into(),
                            ty: Ty::u64(),
                            init: Expr::TryCatch {
                                try_blk: Box::new(Block::with_tail(
                                    vec![],
                                    Expr::MethodCall {
                                        receiver: Box::new(Expr::Place(Place::var(&ch))),
                                        method: "recv".into(),
                                        args: vec![],
                                        try_q: true,
                                    },
                                )),
                                catch_arms: vec![MatchArm {
                                    pat: Pattern::Wild,
                                    guard: None,
                                    body: Block::with_tail(vec![], Expr::Lit(Literal::U64(0))),
                                }],
                            },
                        },
                        Stmt::Assign {
                            place: Place::var(&csum),
                            op: AssignOp::Assign,
                            value: Expr::SafeMath(
                                SafeOp::Add,
                                PrimTy::U64,
                                Box::new(Expr::Place(Place::var(&csum))),
                                Box::new(Expr::Place(Place::var("got"))),
                            ),
                        },
                        Stmt::Assign {
                            place: Place::var(&cxor),
                            op: AssignOp::BitXorAssign,
                            value: Expr::Place(Place::var("got")),
                        },
                    ]),
                });
                work_stmts.push(Stmt::Expr(Expr::BuiltinCall {
                    path: "std.sync.Channel.release".into(),
                    is_service: false,
                    args: vec![CallArg::by_move(Expr::Place(Place::var(&ch)))],
                    try_q: false,
                }));
                work_stmts.push(mix_acc(Expr::HashMix(
                    Box::new(Expr::Place(Place::var(&csum))),
                    Box::new(Expr::Place(Place::var(&cxor))),
                )));
            }
            _ => {
                // Pattern E: `std.tasks.par_map` (order-preserving parallel CPU map!)
                tags.insert("par-map".into());
                let items_var = format!("items_{st_i}");
                let mapped_var = format!("mapped_{st_i}");
                let elems: Vec<Expr> = (0..8u64)
                    .map(|k| Expr::Lit(Literal::U64(base_id + k * 11)))
                    .collect();
                work_stmts.push(Stmt::Let {
                    name: items_var.clone(),
                    ty: Ty::Vec(Box::new(Ty::u64())),
                    init: Expr::VecLit {
                        elem_ty: Ty::u64(),
                        elems,
                    },
                });
                work_stmts.push(Stmt::Let {
                    name: mapped_var.clone(),
                    ty: Ty::Vec(Box::new(Ty::u64())),
                    init: Expr::BuiltinCall {
                        path: "std.tasks.par_map".into(),
                        is_service: false,
                        args: vec![
                            CallArg::borrow(Expr::MethodCall {
                                receiver: Box::new(Expr::Place(Place::var(&items_var))),
                                method: "view_of".into(),
                                args: vec![],
                                try_q: false,
                            }),
                            CallArg::borrow(Expr::Closure {
                                params: vec![(ParamMode::Borrow, "x".into())],
                                body: Box::new(Block::with_tail(
                                    vec![],
                                    Expr::UserCall {
                                        callee: "par_item".into(),
                                        args: vec![CallArg::borrow(Expr::Place(Place::var("x")))],
                                        try_q: false,
                                    },
                                )),
                            }),
                        ],
                        try_q: false,
                    },
                });
                work_stmts.push(mix_acc(Expr::BuiltinCall {
                    path: "bs_hash_u64s".into(),
                    is_service: false,
                    args: vec![CallArg::borrow(Expr::MethodCall {
                        receiver: Box::new(Expr::Place(Place::var(&mapped_var))),
                        method: "view_of".into(),
                        args: vec![],
                        try_q: false,
                    })],
                    try_q: false,
                }));
            }
        }
    }

    functions.push(FnDecl {
            type_params: vec![],
        name: "conc_work".into(),
        is_pub: false,
        attrs: FnAttrs::default(),
        params: vec![],
        ret_ty: Ty::u64(),
        return_origins: vec![],
        needs: vec!["std.tasks.Tasks".into()],
        fails: vec![],
        requires: None,
        ensures: None,
        is_const_eligible: false,
        body: Block::with_tail(work_stmts, Expr::Place(Place::var("acc"))),
    });

    // Entry driver `case_main`:
    // - In `conc-ast`: runs under `provide { std.tasks.Tasks.Deterministic }` (VM + native + ASan + x64!).
    // - In `conc-pool`: declares `needs { std.tasks.Tasks }` and `printer.rs` wires BOTH
    //   `provide { std.tasks.Tasks.Deterministic }` AND `provide { std.tasks.PoolTasks }` directly
    //   at the `test "t_0"` entry point (as Blood's service-wiring rule requires!), asserting `det_h == pool_h`!
    let (entry_needs, entry_body) = if compare_with_pool {
        (
            vec!["std.tasks.Tasks".into()],
            Block::with_tail(
                vec![],
                Expr::UserCall {
                    callee: "conc_work".into(),
                    args: vec![],
                    try_q: false,
                },
            ),
        )
    } else {
        (
            vec![],
            Block::with_tail(
                vec![],
                Expr::ProvideExpr {
                    layer: "std.tasks.Tasks.Deterministic".into(),
                    body: Box::new(Block::with_tail(
                        vec![],
                        Expr::UserCall {
                            callee: "conc_work".into(),
                            args: vec![],
                            try_q: false,
                        },
                    )),
                },
            ),
        )
    };

    functions.push(FnDecl {
            type_params: vec![],
        name: "case_main".into(),
        is_pub: false,
        attrs: FnAttrs::default(),
        params: vec![],
        ret_ty: Ty::u64(),
        return_origins: vec![],
        needs: entry_needs,
        fails: vec![],
        requires: None,
        ensures: None,
        is_const_eligible: false,
        body: entry_body,
    });

    Program {
        seed,
        campaign: if compare_with_pool {
            "conc-pool".to_string()
        } else {
            "conc-ast".to_string()
        },
        tags: tags.into_iter().collect(),
        namespace: "bsfuzz".to_string(),
        types: tt,
        consts: vec![],
        functions,
        entry_fn: "case_main".to_string(),
        const_checks: vec![],
        compare_pool_in_test: compare_with_pool,
            emit_main: false,
        extra_decls: vec![],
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
    fn generates_deterministic_conc_ast_and_pool_programs() {
        let p_det = generate_conc_ast_program(11, false);
        let p_pool = generate_conc_ast_program(11, true);
        let s_det = p_det.render_standalone();
        let s_pool = p_pool.render_standalone();
        assert!(s_det.contains("needs { std.tasks.Tasks }"));
        assert!(s_det.contains("std.tasks.Tasks.Deterministic"));
        assert!(s_pool.contains("std.tasks.PoolTasks"));
        assert!(s_pool.contains("assert det_h == pool_h"));
    }
}
