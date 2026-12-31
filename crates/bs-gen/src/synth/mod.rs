//! Unified clean-room, random-topology Blood AST synthesizer.
//!
//! Generates genuinely varied Blood programs across all language axes (refined types,
//! concrete & generic structs/enums, user traits + blanket impls, services + delegating layers,
//! interval-proven raw checked arithmetic & indexing, ownership/borrows/disjoint sibling mutation,
//! `defer`/`errdefer`, `Arena`, `Box`, `simd<i32, 4>`, higher-order closures, `const` parity,
//! and deterministic structured concurrency) with zero fixed skeletons.

pub mod config;
pub mod env;
pub mod expr;
pub mod stmt;
pub mod type_graph;

pub use config::{SynthConfig, SynthProfile};

use crate::synth::env::{BindingState, Env, Interval};
use crate::synth::expr::{mix_into, ExprSynth, FnKind, FnSigInfo};
use crate::synth::stmt::StmtSynth;
use crate::synth::type_graph::{int_lit, synthesize_type_graph, TypeGraph};
use bs_ast::{
    AssignOp, BinOp, Block, CallArg, CaseUnit, ConstDecl, Expr, FnAttrs, FnDecl, Literal, MatchArm,
    Param, ParamMode, Pattern, Place, PrimTy, Program, Stmt, Ty, ALL_INT_TYS,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Synthesize a deterministic, random-topology Blood [`Program`] for `(profile, seed)`.
pub fn synthesize_program(profile: SynthProfile, seed: u64) -> Program {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let cfg = SynthConfig::sample(profile, &mut rng);
    synthesize_program_inner(&cfg, seed, &mut rng)
}

/// Synthesize a Blood [`Program`] using an explicit [`SynthConfig`] and deterministic `seed`.
pub fn synthesize_program_with_config(cfg: &SynthConfig, seed: u64) -> Program {
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x9e37_79b9_7f4a_7c15);
    synthesize_program_inner(cfg, seed, &mut rng)
}

/// Synthesize a [`CaseUnit`] wrapping the typed Blood [`Program`] for execution/batching/reduction.
pub fn synthesize_case(profile: SynthProfile, seed: u64) -> CaseUnit {
    CaseUnit::from_program(synthesize_program(profile, seed))
}

/// Synthesize a [`CaseUnit`] with an explicit [`SynthConfig`].
pub fn synthesize_case_with_config(cfg: &SynthConfig, seed: u64) -> CaseUnit {
    CaseUnit::from_program(synthesize_program_with_config(cfg, seed))
}

fn synthesize_program_inner(cfg: &SynthConfig, seed: u64, rng: &mut ChaCha8Rng) -> Program {
    let tg = synthesize_type_graph(cfg, rng);
    let mut functions: Vec<FnDecl> = Vec::new();
    let mut fn_sigs: Vec<FnSigInfo> = Vec::new();
    let mut consts: Vec<ConstDecl> = Vec::new();
    let mut const_meta: Vec<(String, Ty, Option<Interval>)> = Vec::new();
    let mut const_checks: Vec<(String, Expr)> = Vec::new();

    // Build randomized helper plan of `cfg.num_helpers` (`3..=7`) distinct DAG functions.
    let mut helper_plan: Vec<FnKind> = Vec::new();
    if cfg.emit_const_parity {
        helper_plan.push(FnKind::PureConst);
    }
    if !tg.traits.is_empty() {
        helper_plan.push(FnKind::GenericTrait);
    }
    if cfg.emit_ho_closure_helper && !tg.traits.is_empty() {
        helper_plan.push(FnKind::HigherOrder);
    }
    if cfg.emit_view_enum_helper && tg.generic_enum.is_some() && !tg.traits.is_empty() {
        helper_plan.push(FnKind::ViewEnum);
    }
    if cfg.emit_arena_helper {
        helper_plan.push(FnKind::Arena);
    }
    if cfg.profile == SynthProfile::ConcurrencyPool {
        helper_plan.push(FnKind::Concurrency);
    }
    while helper_plan.len() < cfg.num_helpers {
        helper_plan.push(FnKind::Regular);
    }
    // Trim only optional tail slots if profile pushed more than `num_helpers`, keeping at least 1 Regular.
    if helper_plan.len() > cfg.num_helpers && cfg.num_helpers >= 3 {
        helper_plan.truncate(cfg.num_helpers);
    }

    // Synthesize helpers strictly in topological order so later functions can call earlier ones!
    for (idx, kind) in helper_plan.into_iter().enumerate() {
        match kind {
            FnKind::PureConst => {
                let (fdecl, sig, cdecls, cchecks) =
                    build_pure_const_helper(idx, &tg, cfg, &fn_sigs, &const_meta, rng);
                for cd in cdecls {
                    const_meta.push((
                        cd.name.clone(),
                        cd.ty.clone(),
                        Some(Interval::top(PrimTy::U64)),
                    ));
                    consts.push(cd);
                }
                const_checks.extend(cchecks);
                functions.push(fdecl);
                fn_sigs.push(sig);
            }
            FnKind::GenericTrait => {
                let (fdecl, sig) =
                    build_generic_trait_helper(idx, &tg, cfg, &fn_sigs, &const_meta, rng);
                functions.push(fdecl);
                fn_sigs.push(sig);
            }
            FnKind::HigherOrder => {
                let (fdecl, sig) =
                    build_higher_order_helper(idx, &tg, cfg, &fn_sigs, &const_meta, rng);
                functions.push(fdecl);
                fn_sigs.push(sig);
            }
            FnKind::ViewEnum => {
                let (fdecl, sig) =
                    build_view_enum_helper(idx, &tg, cfg, &fn_sigs, &const_meta, rng);
                functions.push(fdecl);
                fn_sigs.push(sig);
            }
            FnKind::Arena => {
                let (fdecl, sig) = build_arena_helper(idx, &tg, cfg, &fn_sigs, &const_meta, rng);
                functions.push(fdecl);
                fn_sigs.push(sig);
            }
            FnKind::Concurrency => {
                let (fdecl, sig) =
                    build_concurrency_helper(idx, &tg, cfg, &fn_sigs, &const_meta, rng);
                functions.push(fdecl);
                fn_sigs.push(sig);
            }
            FnKind::Regular => {
                let (fdecl, sig) = build_regular_helper(idx, &tg, cfg, &fn_sigs, &const_meta, rng);
                functions.push(fdecl);
                fn_sigs.push(sig);
            }
        }
    }

    // Synthesize entry function `case_main() -> u64`.
    let entry_fn = build_entry_fn(&tg, cfg, &fn_sigs, &const_meta, rng);
    functions.push(entry_fn);

    let mut tags = vec!["synth".to_string(), cfg.profile.name().to_string()];
    if !tg.refined_meta.is_empty() {
        tags.push("refined".to_string());
    }
    if tg.generic_enum.is_some() {
        tags.push("view_enum".to_string());
    }
    if tg.service.is_some() {
        tags.push("service".to_string());
    }
    if cfg.profile == SynthProfile::ConcurrencyPool {
        tags.push("pool_tasks".to_string());
    }

    Program {
        seed,
        campaign: cfg.profile.campaign_name().to_string(),
        tags,
        namespace: "bsfuzz".to_string(),
        types: tg.tt,
        consts,
        functions,
        entry_fn: "case_main".to_string(),
        const_checks,
        compare_pool_in_test: cfg.profile == SynthProfile::ConcurrencyPool,
        emit_main: cfg.emit_main,
        extra_decls: vec![],
    }
}

/// Pure `const`-eligible helper + `pub const` parity checks (Rule 9: 100% pure Copy int/bool/Copy-struct ops).
fn build_pure_const_helper(
    idx: usize,
    tg: &TypeGraph,
    cfg: &SynthConfig,
    prior_fns: &[FnSigInfo],
    const_meta: &[(String, Ty, Option<Interval>)],
    rng: &mut ChaCha8Rng,
) -> (FnDecl, FnSigInfo, Vec<ConstDecl>, Vec<(String, Expr)>) {
    let name = format!("pure_h{idx}");
    let n_params = rng.gen_range(2..=3);
    let mut params = Vec::with_capacity(n_params);
    let mut sig_params = Vec::with_capacity(n_params);
    let mut env = Env::new();
    env.in_const_fn = true;

    for pi in 0..n_params {
        let p = ALL_INT_TYS[rng.gen_range(0..ALL_INT_TYS.len())];
        let pname = format!("p{pi}");
        let iv = Interval::top(p);
        env.declare(
            pname.clone(),
            Ty::Prim(p),
            BindingState::BorrowParam,
            Some(iv),
            None,
        );
        params.push(Param {
            name: pname.clone(),
            ty: Ty::Prim(p),
            mode: ParamMode::Borrow,
        });
        sig_params.push((pname, Ty::Prim(p), ParamMode::Borrow, None));
    }

    let acc_name = "acc".to_string();
    let seed_c = rng.gen_range(1u64..100_000u64);
    let mut stmts = vec![Stmt::Let {
        name: acc_name.clone(),
        ty: Ty::u64(),
        init: Expr::Lit(Literal::U64(seed_c)),
    }];
    env.declare(
        acc_name.clone(),
        Ty::u64(),
        BindingState::LiveOwned,
        Some(Interval::top(PrimTy::U64)),
        None,
    );

    let n_stmts =
        rng.gen_range(cfg.helper_stmts_min..=cfg.helper_stmts_max.max(cfg.helper_stmts_min));
    {
        let mut ss = StmtSynth::new(tg, cfg, prior_fns, const_meta, rng);
        stmts.extend(ss.gen_stmts(&mut env, &acc_name, n_stmts, 0));
    }

    // Fold all live parameters and locals into `acc`.
    let tail = fold_live_vars_into_tail(&env, &acc_name, tg, cfg, prior_fns, const_meta, rng);

    let fdecl = FnDecl {
        name: name.clone(),
        is_pub: false,
        attrs: FnAttrs {
            inline: rng.gen_bool(0.35),
            overflow_wrap: false,
        },
        type_params: vec![],
        params: params.clone(),
        ret_ty: Ty::u64(),
        return_origins: vec![],
        needs: vec![],
        fails: vec![],
        requires: None,
        ensures: None,
        body: Block::with_tail(stmts, tail),
        is_const_eligible: true,
    };

    let sig = FnSigInfo {
        name: name.clone(),
        kind: FnKind::PureConst,
        type_params: vec![],
        params: sig_params,
        ret_ty: Ty::u64(),
        ret_interval: Some(Interval::top(PrimTy::U64)),
        needs: vec![],
        fails: vec![],
        is_const_eligible: true,
    };

    // Emit 1..=2 `pub const` declarations + matching runtime `black_box` parity assertions!
    let n_checks = rng.gen_range(1..=2);
    let mut cdecls = Vec::with_capacity(n_checks);
    let mut cchecks = Vec::with_capacity(n_checks);
    for ci in 0..n_checks {
        let cname = format!("K_PARITY_{ci}");
        let mut const_args = Vec::with_capacity(params.len());
        let mut rt_args = Vec::with_capacity(params.len());
        for p in &params {
            let prim = p.ty.prim_int().unwrap();
            let (pmin, pmax) = Interval::prim_bounds(prim).unwrap();
            let lo = if prim.is_signed() { pmin.max(-64) } else { 0 };
            let hi = pmax.min(64);
            let v = rng.gen_range(lo..=hi);
            let lit = Expr::Lit(int_lit(prim, v));
            const_args.push(CallArg::borrow(lit.clone()));
            rt_args.push(CallArg::borrow(Expr::BlackBox(prim, Box::new(lit))));
        }
        cdecls.push(ConstDecl {
            name: cname.clone(),
            is_pub: true,
            ty: Ty::u64(),
            value: Expr::UserCall {
                callee: name.clone(),
                args: const_args,
                try_q: false,
            },
        });
        cchecks.push((
            cname,
            Expr::UserCall {
                callee: name.clone(),
                args: rt_args,
                try_q: false,
            },
        ));
    }

    (fdecl, sig, cdecls, cchecks)
}

/// Generic trait-bounded helper (`fn g_k<A: Trait0, B: Trait0>(...) -> u64`).
fn build_generic_trait_helper(
    idx: usize,
    tg: &TypeGraph,
    cfg: &SynthConfig,
    prior_fns: &[FnSigInfo],
    const_meta: &[(String, Ty, Option<Interval>)],
    rng: &mut ChaCha8Rng,
) -> (FnDecl, FnSigInfo) {
    let name = format!("gen_h{idx}");
    let tm0 = &tg.traits[0];
    let two_tp = rng.gen_bool(0.65);

    let (type_params, params, sig_params) = if two_tp {
        (
            vec![
                ("A".to_string(), vec![tm0.name.clone()]),
                ("B".to_string(), vec![tm0.name.clone()]),
            ],
            vec![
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
            vec![
                (
                    "a".into(),
                    Ty::TypeParam("A".into()),
                    ParamMode::Borrow,
                    None,
                ),
                (
                    "b".into(),
                    Ty::TypeParam("B".into()),
                    ParamMode::Borrow,
                    None,
                ),
                ("salt".into(), Ty::u64(), ParamMode::Borrow, None),
            ],
        )
    } else {
        (
            vec![("A".to_string(), vec![tm0.name.clone()])],
            vec![
                Param {
                    name: "a".into(),
                    ty: Ty::TypeParam("A".into()),
                    mode: ParamMode::Borrow,
                },
                Param {
                    name: "salt".into(),
                    ty: Ty::u64(),
                    mode: ParamMode::Borrow,
                },
            ],
            vec![
                (
                    "a".into(),
                    Ty::TypeParam("A".into()),
                    ParamMode::Borrow,
                    None,
                ),
                ("salt".into(), Ty::u64(), ParamMode::Borrow, None),
            ],
        )
    };

    let mut env = Env::new();
    env.declare(
        "salt".into(),
        Ty::u64(),
        BindingState::BorrowParam,
        Some(Interval::top(PrimTy::U64)),
        None,
    );

    let acc_name = "acc".to_string();
    let score_a = Expr::MethodCall {
        receiver: Box::new(Expr::Place(Place::var("a"))),
        method: tm0.score_method.clone(),
        args: vec![],
        try_q: false,
    };
    let tag_a = Expr::AssocCall {
        ty: Ty::TypeParam("A".into()),
        method: tm0.tag_method.clone(),
        type_args: vec![],
        args: vec![],
        try_q: false,
    };

    let mut init_acc = Expr::HashMix(
        Box::new(Expr::HashMix(Box::new(score_a), Box::new(tag_a))),
        Box::new(Expr::Place(Place::var("salt"))),
    );
    if two_tp {
        let score_b = Expr::MethodCall {
            receiver: Box::new(Expr::Place(Place::var("b"))),
            method: tm0.score_method.clone(),
            args: vec![],
            try_q: false,
        };
        let tag_b = Expr::AssocCall {
            ty: Ty::TypeParam("B".into()),
            method: tm0.tag_method.clone(),
            type_args: vec![],
            args: vec![],
            try_q: false,
        };
        init_acc = Expr::HashMix(
            Box::new(init_acc),
            Box::new(Expr::HashMix(Box::new(score_b), Box::new(tag_b))),
        );
    }

    let mut stmts = vec![Stmt::Let {
        name: acc_name.clone(),
        ty: Ty::u64(),
        init: init_acc,
    }];
    env.declare(
        acc_name.clone(),
        Ty::u64(),
        BindingState::LiveOwned,
        Some(Interval::top(PrimTy::U64)),
        None,
    );

    // Also exercise blanket `impl<T: Trait0> Trait0 for GenS0<T>` associated tag call!
    if let Some(&gs0) = tg.generic_structs.first() {
        let gs_arity = tg.tt.structs[gs0].type_params.len();
        let gs_ty = if gs_arity == 1 {
            Ty::GenericStruct(gs0, vec![Ty::TypeParam("A".into())])
        } else if two_tp {
            Ty::GenericStruct(
                gs0,
                vec![Ty::TypeParam("A".into()), Ty::TypeParam("B".into())],
            )
        } else {
            Ty::GenericStruct(gs0, vec![Ty::TypeParam("A".into()), Ty::u64()])
        };
        stmts.push(mix_into(
            &acc_name,
            Expr::AssocCall {
                ty: gs_ty,
                method: tm0.tag_method.clone(),
                type_args: vec![],
                args: vec![],
                try_q: false,
            },
        ));
    }

    let n_stmts = rng.gen_range(2..=4);
    {
        let mut ss = StmtSynth::new(tg, cfg, prior_fns, const_meta, rng);
        stmts.extend(ss.gen_stmts(&mut env, &acc_name, n_stmts, 0));
    }
    let tail = fold_live_vars_into_tail(&env, &acc_name, tg, cfg, prior_fns, const_meta, rng);

    let fdecl = FnDecl {
        name: name.clone(),
        is_pub: false,
        attrs: FnAttrs::default(),
        type_params: type_params.clone(),
        params,
        ret_ty: Ty::u64(),
        return_origins: vec![],
        needs: vec![],
        fails: vec![],
        requires: None,
        ensures: None,
        body: Block::with_tail(stmts, tail),
        is_const_eligible: false,
    };
    let sig = FnSigInfo {
        name,
        kind: FnKind::GenericTrait,
        type_params,
        params: sig_params,
        ret_ty: Ty::u64(),
        ret_interval: Some(Interval::top(PrimTy::U64)),
        needs: vec![],
        fails: vec![],
        is_const_eligible: false,
    };
    (fdecl, sig)
}

/// Higher-order capturing closure helper:
/// `fn ho_k<T: Trait0>(mut target: T, salt: u64, f: (mut T, u64) -> u64) -> u64`.
///
/// Rule 2: NEVER marked `@inline` because it calls `f` at 2 call sites!
fn build_higher_order_helper(
    idx: usize,
    tg: &TypeGraph,
    cfg: &SynthConfig,
    prior_fns: &[FnSigInfo],
    const_meta: &[(String, Ty, Option<Interval>)],
    rng: &mut ChaCha8Rng,
) -> (FnDecl, FnSigInfo) {
    let name = format!("ho_h{idx}");
    let tm0 = &tg.traits[0];
    let t_ty = Ty::TypeParam("T".into());
    let closure_ty = Ty::ClosureTy(
        vec![
            (ParamMode::Mut, t_ty.clone()),
            (ParamMode::Borrow, Ty::u64()),
        ],
        Box::new(Ty::u64()),
    );
    let type_params = vec![("T".to_string(), vec![tm0.name.clone()])];
    let params = vec![
        Param {
            name: "target".into(),
            ty: t_ty.clone(),
            mode: ParamMode::Mut,
        },
        Param {
            name: "salt".into(),
            ty: Ty::u64(),
            mode: ParamMode::Borrow,
        },
        Param {
            name: "f".into(),
            ty: closure_ty.clone(),
            mode: ParamMode::Borrow,
        },
    ];

    let mut env = Env::new();
    env.declare(
        "salt".into(),
        Ty::u64(),
        BindingState::BorrowParam,
        Some(Interval::top(PrimTy::U64)),
        None,
    );

    // Call `f` twice on `mut target`!
    let mut stmts = vec![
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
            name: "r2".into(),
            ty: Ty::u64(),
            init: Expr::BuiltinCall {
                path: "f".into(),
                is_service: false,
                args: vec![
                    CallArg::by_mut(Expr::Place(Place::var("target"))),
                    CallArg::borrow(Expr::Place(Place::var("r1"))),
                ],
                try_q: false,
            },
        },
        Stmt::Let {
            name: "acc".into(),
            ty: Ty::u64(),
            init: Expr::HashMix(
                Box::new(Expr::Place(Place::var("r1"))),
                Box::new(Expr::Place(Place::var("r2"))),
            ),
        },
    ];
    env.declare(
        "r1".into(),
        Ty::u64(),
        BindingState::LiveOwned,
        Some(Interval::top(PrimTy::U64)),
        None,
    );
    env.declare(
        "r2".into(),
        Ty::u64(),
        BindingState::LiveOwned,
        Some(Interval::top(PrimTy::U64)),
        None,
    );
    env.declare(
        "acc".into(),
        Ty::u64(),
        BindingState::LiveOwned,
        Some(Interval::top(PrimTy::U64)),
        None,
    );

    let n_stmts = rng.gen_range(1..=3);
    {
        let mut ss = StmtSynth::new(tg, cfg, prior_fns, const_meta, rng);
        stmts.extend(ss.gen_stmts(&mut env, "acc", n_stmts, 0));
    }

    let final_score = Expr::MethodCall {
        receiver: Box::new(Expr::Place(Place::var("target"))),
        method: tm0.score_method.clone(),
        args: vec![],
        try_q: false,
    };
    let tail = Expr::HashMix(
        Box::new(Expr::Place(Place::var("acc"))),
        Box::new(final_score),
    );

    let fdecl = FnDecl {
        name: name.clone(),
        is_pub: false,
        // Rule 2: MUST NOT be `@inline` when invoking closure parameter > 1 time!
        attrs: FnAttrs {
            inline: false,
            overflow_wrap: false,
        },
        type_params: type_params.clone(),
        params,
        ret_ty: Ty::u64(),
        return_origins: vec![],
        needs: vec![],
        fails: vec![],
        requires: None,
        ensures: None,
        body: Block::with_tail(stmts, tail),
        is_const_eligible: false,
    };
    let sig = FnSigInfo {
        name,
        kind: FnKind::HigherOrder,
        type_params,
        params: vec![
            ("target".into(), t_ty, ParamMode::Mut, None),
            ("salt".into(), Ty::u64(), ParamMode::Borrow, None),
            ("f".into(), closure_ty, ParamMode::Borrow, None),
        ],
        ret_ty: Ty::u64(),
        ret_interval: Some(Interval::top(PrimTy::U64)),
        needs: vec![],
        fails: vec![],
        is_const_eligible: false,
    };
    (fdecl, sig)
}

/// Non-nullable generic enum `view E` projection helper matching `view GenE0<A, str>` with
/// `Pattern::LeadingDotVariant`. Rule 3: NEVER calls a trait method on `view A`!
fn build_view_enum_helper(
    idx: usize,
    tg: &TypeGraph,
    cfg: &SynthConfig,
    prior_fns: &[FnSigInfo],
    const_meta: &[(String, Ty, Option<Interval>)],
    rng: &mut ChaCha8Rng,
) -> (FnDecl, FnSigInfo) {
    let name = format!("view_e_h{idx}");
    let tm0 = &tg.traits[0];
    let geid = tg.generic_enum.unwrap();
    let edef = tg.tt.enums[geid].clone();

    let view_ty = Ty::View(Box::new(Ty::GenericEnum(
        geid,
        vec![Ty::TypeParam("A".into()), Ty::str_ty()],
    )));
    let type_params = vec![("A".to_string(), vec![tm0.name.clone()])];
    let params = vec![
        Param {
            name: "e".into(),
            ty: view_ty.clone(),
            mode: ParamMode::Borrow,
        },
        Param {
            name: "salt".into(),
            ty: Ty::u64(),
            mode: ParamMode::Borrow,
        },
    ];

    let mut env = Env::new();
    env.declare(
        "salt".into(),
        Ty::u64(),
        BindingState::BorrowParam,
        Some(Interval::top(PrimTy::U64)),
        None,
    );
    env.declare(
        "acc".into(),
        Ty::u64(),
        BindingState::LiveOwned,
        Some(Interval::top(PrimTy::U64)),
        None,
    );

    let mut arms = Vec::with_capacity(edef.variants.len());
    for (vi, v) in edef.variants.iter().enumerate() {
        let mut bindings = Vec::new();
        let mut arm_val = Expr::Lit(Literal::U64((vi as u64 + 1) * 0x1337));
        for (fi, f) in v.fields.iter().enumerate() {
            let bname = format!("vb{vi}_{fi}");
            bindings.push((f.name.clone(), bname.clone()));
            let contrib = match &f.ty {
                // Rule 3: `view A` — use associated `A.kind_tag()`, NEVER `(a).score()`!
                Ty::TypeParam(tp) if tp == "A" => Expr::AssocCall {
                    ty: Ty::TypeParam("A".into()),
                    method: tm0.tag_method.clone(),
                    type_args: vec![],
                    args: vec![],
                    try_q: false,
                },
                // Rule 3: `view str` — hash via `bs_hash_view`!
                Ty::TypeParam(tp) if tp == "B" => Expr::BuiltinCall {
                    path: "bs_hash_view".into(),
                    is_service: false,
                    args: vec![CallArg::borrow(Expr::Place(Place::var(bname)))],
                    try_q: false,
                },
                Ty::Prim(PrimTy::U64) => Expr::Place(Place::var(bname)),
                Ty::Prim(p) if p.is_int() => Expr::Cast {
                    expr: Box::new(Expr::Place(Place::var(bname))),
                    target: PrimTy::U64,
                },
                _ => Expr::Lit(Literal::U64(17)),
            };
            arm_val = Expr::HashMix(Box::new(arm_val), Box::new(contrib));
        }
        arms.push(MatchArm {
            pat: Pattern::LeadingDotVariant {
                variant: v.name.clone(),
                bindings,
            },
            guard: None,
            body: Block::from_stmts(vec![mix_into("acc", arm_val)]),
        });
    }

    let mut stmts = vec![
        Stmt::Let {
            name: "acc".into(),
            ty: Ty::u64(),
            init: Expr::Place(Place::var("salt")),
        },
        Stmt::Match {
            scrutinee: Expr::Place(Place::var("e")),
            arms,
        },
    ];
    let extra_n = rng.gen_range(1..=2);
    {
        let mut ss = StmtSynth::new(tg, cfg, prior_fns, const_meta, rng);
        stmts.extend(ss.gen_stmts(&mut env, "acc", extra_n, 0));
    }

    let fdecl = FnDecl {
        name: name.clone(),
        is_pub: false,
        attrs: FnAttrs::default(),
        type_params: type_params.clone(),
        params,
        ret_ty: Ty::u64(),
        return_origins: vec![],
        needs: vec![],
        fails: vec![],
        requires: None,
        ensures: None,
        body: Block::with_tail(stmts, Expr::Place(Place::var("acc"))),
        is_const_eligible: false,
    };
    let sig = FnSigInfo {
        name,
        kind: FnKind::ViewEnum,
        type_params,
        params: vec![
            ("e".into(), view_ty, ParamMode::Borrow, None),
            ("salt".into(), Ty::u64(), ParamMode::Borrow, None),
        ],
        ret_ty: Ty::u64(),
        ret_interval: Some(Interval::top(PrimTy::U64)),
        needs: vec![],
        fails: vec![],
        is_const_eligible: false,
    };
    (fdecl, sig)
}

/// `provide { std.mem.Arena }` helper allocating `std.slice.new<u64>(...)` and raw-indexing it.
fn build_arena_helper(
    idx: usize,
    tg: &TypeGraph,
    cfg: &SynthConfig,
    prior_fns: &[FnSigInfo],
    const_meta: &[(String, Ty, Option<Interval>)],
    rng: &mut ChaCha8Rng,
) -> (FnDecl, FnSigInfo) {
    let name = format!("arena_h{idx}");
    let len = rng.gen_range(4u64..=8u64);
    let mut env = Env::new();
    env.declare(
        "seed".into(),
        Ty::u64(),
        BindingState::BorrowParam,
        Some(Interval::top(PrimTy::U64)),
        None,
    );
    env.declare(
        "acc".into(),
        Ty::u64(),
        BindingState::LiveOwned,
        Some(Interval::top(PrimTy::U64)),
        None,
    );

    let mut stmts = vec![
        Stmt::Let {
            name: "acc".into(),
            ty: Ty::u64(),
            init: Expr::Place(Place::var("seed")),
        },
        Stmt::Provide {
            layer: "std.mem.Arena".into(),
            body: Block::from_stmts(vec![
                Stmt::Let {
                    name: "sl".into(),
                    ty: Ty::Slice(Box::new(Ty::u64())),
                    init: Expr::BuiltinCall {
                        path: "std.slice.new<u64>".into(),
                        is_service: false,
                        args: vec![
                            CallArg::borrow(Expr::Lit(Literal::U64(len))),
                            CallArg::borrow(Expr::Place(Place::var("seed"))),
                        ],
                        try_q: false,
                    },
                },
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::Lit(Literal::U64(0)),
                    end: Expr::Lit(Literal::U64(len)),
                    inclusive: false,
                    body: Block::from_stmts(vec![mix_into(
                        "acc",
                        Expr::Binary(
                            BinOp::Add,
                            Box::new(Expr::Place(
                                Place::var("sl").index(Expr::Place(Place::var("i"))),
                            )),
                            Box::new(Expr::Lit(Literal::U64(0))),
                        ),
                    )]),
                },
                mix_into(
                    "acc",
                    Expr::BuiltinCall {
                        path: "bs_hash_u64s".into(),
                        is_service: false,
                        args: vec![CallArg::borrow(Expr::Place(Place::var("sl")))],
                        try_q: false,
                    },
                ),
            ]),
        },
    ];
    let n_stmts = rng.gen_range(1..=3);
    {
        let mut ss = StmtSynth::new(tg, cfg, prior_fns, const_meta, rng);
        stmts.extend(ss.gen_stmts(&mut env, "acc", n_stmts, 0));
    }

    let fdecl = FnDecl {
        name: name.clone(),
        is_pub: false,
        attrs: FnAttrs {
            inline: rng.gen_bool(0.30),
            overflow_wrap: false,
        },
        type_params: vec![],
        params: vec![Param {
            name: "seed".into(),
            ty: Ty::u64(),
            mode: ParamMode::Borrow,
        }],
        ret_ty: Ty::u64(),
        return_origins: vec![],
        needs: vec![],
        fails: vec![],
        requires: None,
        ensures: None,
        body: Block::with_tail(stmts, Expr::Place(Place::var("acc"))),
        is_const_eligible: false,
    };
    let sig = FnSigInfo {
        name,
        kind: FnKind::Arena,
        type_params: vec![],
        params: vec![("seed".into(), Ty::u64(), ParamMode::Borrow, None)],
        ret_ty: Ty::u64(),
        ret_interval: Some(Interval::top(PrimTy::U64)),
        needs: vec![],
        fails: vec![],
        is_const_eligible: false,
    };
    (fdecl, sig)
}

/// Structured concurrency helper (`needs { std.tasks.Tasks }`) using `scope`/`fork`/`all`/`join_ok`.
fn build_concurrency_helper(
    idx: usize,
    tg: &TypeGraph,
    cfg: &SynthConfig,
    prior_fns: &[FnSigInfo],
    const_meta: &[(String, Ty, Option<Interval>)],
    rng: &mut ChaCha8Rng,
) -> (FnDecl, FnSigInfo) {
    let name = format!("conc_h{idx}");
    let mut env = Env::new();
    env.active_services.insert("std.tasks.Tasks".into());
    env.declare(
        "seed".into(),
        Ty::u64(),
        BindingState::BorrowParam,
        Some(Interval::top(PrimTy::U64)),
        None,
    );
    env.declare(
        "acc".into(),
        Ty::u64(),
        BindingState::LiveOwned,
        Some(Interval::top(PrimTy::U64)),
        None,
    );

    let mut stmts = vec![Stmt::Let {
        name: "acc".into(),
        ty: Ty::u64(),
        init: Expr::Place(Place::var("seed")),
    }];
    {
        let mut ss = StmtSynth::new(tg, cfg, prior_fns, const_meta, rng);
        stmts.extend(ss.gen_concurrency_scope_stmt(&mut env, "acc"));
        let extra = ss.rng.gen_range(1..=3);
        stmts.extend(ss.gen_stmts(&mut env, "acc", extra, 0));
    }

    let fdecl = FnDecl {
        name: name.clone(),
        is_pub: false,
        attrs: FnAttrs::default(),
        type_params: vec![],
        params: vec![Param {
            name: "seed".into(),
            ty: Ty::u64(),
            mode: ParamMode::Borrow,
        }],
        ret_ty: Ty::u64(),
        return_origins: vec![],
        needs: vec!["std.tasks.Tasks".into()],
        fails: vec![],
        requires: None,
        ensures: None,
        body: Block::with_tail(stmts, Expr::Place(Place::var("acc"))),
        is_const_eligible: false,
    };
    let sig = FnSigInfo {
        name,
        kind: FnKind::Concurrency,
        type_params: vec![],
        params: vec![("seed".into(), Ty::u64(), ParamMode::Borrow, None)],
        ret_ty: Ty::u64(),
        ret_interval: Some(Interval::top(PrimTy::U64)),
        needs: vec!["std.tasks.Tasks".into()],
        fails: vec![],
        is_const_eligible: false,
    };
    (fdecl, sig)
}

/// Regular multi-CFG helper with random Borrow/Mut/Move params, `@inline`, `@overflow(wrap)`,
/// `needs`, `fails`, and interval-proven `requires`/`ensures` contracts (Rule 8).
fn build_regular_helper(
    idx: usize,
    tg: &TypeGraph,
    cfg: &SynthConfig,
    prior_fns: &[FnSigInfo],
    const_meta: &[(String, Ty, Option<Interval>)],
    rng: &mut ChaCha8Rng,
) -> (FnDecl, FnSigInfo) {
    let name = format!("h{idx}");
    let n_params = rng.gen_range(1..=4);
    let mut params = Vec::with_capacity(n_params);
    let mut sig_params = Vec::with_capacity(n_params);
    let mut env = Env::new();

    let inline = rng.gen_bool(0.35);
    let overflow_wrap = rng.gen_bool(0.28);
    env.in_overflow_wrap = overflow_wrap;

    let mut needs = Vec::new();
    if let Some(svc) = &tg.service {
        if rng.gen_bool(0.45) {
            needs.push(svc.name.clone());
            env.active_services.insert(svc.name.clone());
        }
    }

    let mut fails = Vec::new();
    if let Some(eid) = tg.error_enum {
        if rng.gen_bool(0.45) {
            fails.push(eid);
            env.active_fails.push(eid);
        }
    }

    let mut requires: Option<Expr> = None;

    for pi in 0..n_params {
        let pname = format!("p{pi}");
        let pty = sample_param_ty(tg, rng);
        let mode = match rng.gen_range(0..10) {
            0..=5 => ParamMode::Borrow,
            6..=7 => ParamMode::Mut,
            _ => ParamMode::Move,
        };

        // Attach a statically provable `requires` contract on the first suitable Borrow integer param!
        let mut req_iv: Option<Interval> = None;
        if requires.is_none() && mode == ParamMode::Borrow {
            if let Some(prim) = pty.prim_int() {
                let want_req = cfg.profile == SynthProfile::ProverHeavy || rng.gen_bool(0.55);
                if want_req {
                    if prim.is_unsigned() {
                        let (_, pmax) = Interval::prim_bounds(prim).unwrap();
                        let bound = rng.gen_range(32i128..=pmax.min(4096));
                        requires = Some(Expr::Binary(
                            BinOp::Lt,
                            Box::new(Expr::Place(Place::var(pname.clone()))),
                            Box::new(Expr::Lit(int_lit(prim, bound))),
                        ));
                        req_iv = Some(Interval::new(0, bound - 1));
                    } else {
                        let (pmin, pmax) = Interval::prim_bounds(prim).unwrap();
                        let lo = -rng.gen_range(16i128..=(-pmin).min(256));
                        let hi = rng.gen_range(16i128..=pmax.min(256));
                        requires = Some(Expr::Binary(
                            BinOp::LogAnd,
                            Box::new(Expr::Binary(
                                BinOp::Ge,
                                Box::new(Expr::Place(Place::var(pname.clone()))),
                                Box::new(Expr::Lit(int_lit(prim, lo))),
                            )),
                            Box::new(Expr::Binary(
                                BinOp::Le,
                                Box::new(Expr::Place(Place::var(pname.clone()))),
                                Box::new(Expr::Lit(int_lit(prim, hi))),
                            )),
                        ));
                        req_iv = Some(Interval::new(lo, hi));
                    }
                }
            }
        }

        let bstate = match mode {
            ParamMode::Borrow => BindingState::BorrowParam,
            ParamMode::Mut => BindingState::MutParam,
            ParamMode::Move => BindingState::LiveOwned,
        };
        let iv = req_iv.or_else(|| pty.prim_int().map(Interval::top));
        env.declare(pname.clone(), pty.clone(), bstate, iv, None);
        params.push(Param {
            name: pname.clone(),
            ty: pty.clone(),
            mode,
        });
        sig_params.push((pname, pty, mode, req_iv));
    }

    let acc_name = "acc".to_string();
    let init_c = rng.gen_range(1u64..100_000u64);
    let mut stmts = vec![Stmt::Let {
        name: acc_name.clone(),
        ty: Ty::u64(),
        init: Expr::Lit(Literal::U64(init_c)),
    }];
    env.declare(
        acc_name.clone(),
        Ty::u64(),
        BindingState::LiveOwned,
        Some(Interval::top(PrimTy::U64)),
        None,
    );

    // If failing function, optionally register an `errdefer` and conditional `fail` path!
    if let Some(&eid) = fails.first() {
        let salt = rng.gen_range(1u64..1000u64);
        stmts.push(Stmt::ErrDefer {
            body: Block::from_stmts(vec![mix_into(&acc_name, Expr::Lit(Literal::U64(salt)))]),
        });
        if rng.gen_bool(0.55) {
            let mut es = ExprSynth::new(tg, cfg, prior_fns, const_meta, rng);
            let err_val = es.gen_expr(&mut env, &Ty::Enum(eid), None, 1).expr;
            let trigger_val = es.rng.gen_range(0u64..8u64);
            let cond = Expr::Binary(
                BinOp::Eq,
                Box::new(Expr::Binary(
                    BinOp::Rem,
                    Box::new(Expr::Place(Place::var(acc_name.clone()))),
                    Box::new(Expr::Lit(Literal::U64(13))),
                )),
                Box::new(Expr::Lit(Literal::U64(trigger_val))),
            );
            stmts.push(Stmt::If {
                emi_id: None,
                cond,
                then_blk: Block::from_stmts(vec![Stmt::Fail(err_val)]),
                else_blk: None,
            });
        }
    }

    let n_stmts =
        rng.gen_range(cfg.helper_stmts_min..=cfg.helper_stmts_max.max(cfg.helper_stmts_min));
    {
        let mut ss = StmtSynth::new(tg, cfg, prior_fns, const_meta, rng);
        stmts.extend(ss.gen_stmts(&mut env, &acc_name, n_stmts, 0));
    }

    let raw_tail = fold_live_vars_into_tail(&env, &acc_name, tg, cfg, prior_fns, const_meta, rng);

    // Optionally attach a mathematically proven non-trivial `ensures` contract!
    let want_ens = cfg.profile == SynthProfile::ProverHeavy || rng.gen_bool(0.45);
    let (tail, ensures, ret_interval) = if want_ens {
        let modulus = rng.gen_range(10_000u64..=1_000_000_007u64);
        let bounded_tail = Expr::Binary(
            BinOp::Rem,
            Box::new(raw_tail),
            Box::new(Expr::Lit(Literal::U64(modulus))),
        );
        let ens_pred = Expr::Binary(
            BinOp::Lt,
            Box::new(Expr::Place(Place::var("r"))),
            Box::new(Expr::Lit(Literal::U64(modulus))),
        );
        (
            bounded_tail,
            Some(("r".to_string(), ens_pred)),
            Some(Interval::new(0, (modulus - 1) as i128)),
        )
    } else {
        (raw_tail, None, Some(Interval::top(PrimTy::U64)))
    };

    let fdecl = FnDecl {
        name: name.clone(),
        is_pub: false,
        attrs: FnAttrs {
            inline,
            overflow_wrap,
        },
        type_params: vec![],
        params,
        ret_ty: Ty::u64(),
        return_origins: vec![],
        needs: needs.clone(),
        fails: fails.clone(),
        requires,
        ensures,
        body: Block::with_tail(stmts, tail),
        is_const_eligible: false,
    };
    let sig = FnSigInfo {
        name,
        kind: FnKind::Regular,
        type_params: vec![],
        params: sig_params,
        ret_ty: Ty::u64(),
        ret_interval,
        needs,
        fails,
        is_const_eligible: false,
    };
    (fdecl, sig)
}

/// Entry `case_main() -> u64` exercising the entire generated universe and hashing all live state.
fn build_entry_fn(
    tg: &TypeGraph,
    cfg: &SynthConfig,
    fn_sigs: &[FnSigInfo],
    const_meta: &[(String, Ty, Option<Interval>)],
    rng: &mut ChaCha8Rng,
) -> FnDecl {
    let mut env = Env::new();
    env.max_dag_calls = 8;
    let mut needs = Vec::new();
    if cfg.profile == SynthProfile::ConcurrencyPool {
        needs.push("std.tasks.Tasks".to_string());
        env.active_services.insert("std.tasks.Tasks".to_string());
    }

    let acc_name = "acc".to_string();
    let init_seed = rng.gen_range(1u64..1_000_000u64);
    let mut stmts = vec![Stmt::Let {
        name: acc_name.clone(),
        ty: Ty::u64(),
        init: Expr::Lit(Literal::U64(init_seed)),
    }];
    env.declare(
        acc_name.clone(),
        Ty::u64(),
        BindingState::LiveOwned,
        Some(Interval::top(PrimTy::U64)),
        None,
    );

    // Seed `case_main` with a small random initial cohort of live typed locals so subsequent
    // statements immediately have rich variables to mutate, borrow, index, match, and pass.
    let seed_locals = rng.gen_range(2..=4);
    for _ in 0..seed_locals {
        let p = ALL_INT_TYS[rng.gen_range(0..ALL_INT_TYS.len())];
        let (pmin, pmax) = Interval::prim_bounds(p).unwrap();
        let lo = if p.is_signed() { pmin.max(-32) } else { 0 };
        let hi = pmax.min(32);
        let v = rng.gen_range(lo..=hi);
        let vname = env.fresh_var("init");
        env.declare(
            vname.clone(),
            Ty::Prim(p),
            BindingState::LiveOwned,
            Some(Interval::point(v)),
            None,
        );
        stmts.push(Stmt::Let {
            name: vname,
            ty: Ty::Prim(p),
            init: Expr::Lit(int_lit(p, v)),
        });
    }

    // Generate randomized recursive statements in `case_main`.
    let n_stmts = rng.gen_range(cfg.entry_stmts_min..=cfg.entry_stmts_max.max(cfg.entry_stmts_min));
    {
        let mut ss = StmtSynth::new(tg, cfg, fn_sigs, const_meta, rng);
        stmts.extend(ss.gen_stmts(&mut env, &acc_name, n_stmts, 0));

        // Guarantee key synthesized capabilities are reached at least once from `case_main`!
        for sig in fn_sigs {
            match sig.kind {
                FnKind::HigherOrder if !tg.generic_structs.is_empty() => {
                    stmts.extend(ss.build_ho_closure_call(&mut env, sig, &acc_name));
                }
                FnKind::ViewEnum if tg.generic_enum.is_some() => {
                    stmts.extend(ss.build_view_enum_call(&mut env, sig, &acc_name));
                }
                FnKind::Concurrency if env.active_services.contains("std.tasks.Tasks") => {
                    let arg = ExprSynth::new(tg, cfg, fn_sigs, const_meta, ss.rng)
                        .gen_expr(&mut env, &Ty::u64(), None, 1)
                        .expr;
                    stmts.push(mix_into(
                        &acc_name,
                        Expr::UserCall {
                            callee: sig.name.clone(),
                            args: vec![CallArg::borrow(arg)],
                            try_q: false,
                        },
                    ));
                }
                FnKind::Arena => {
                    let arg = ExprSynth::new(tg, cfg, fn_sigs, const_meta, ss.rng)
                        .gen_expr(&mut env, &Ty::u64(), None, 1)
                        .expr;
                    stmts.push(mix_into(
                        &acc_name,
                        Expr::UserCall {
                            callee: sig.name.clone(),
                            args: vec![CallArg::borrow(arg)],
                            try_q: false,
                        },
                    ));
                }
                _ => {}
            }
        }

        // If ConcurrencyPool profile, guarantee at least one direct `scope` in `case_main`!
        if cfg.profile == SynthProfile::ConcurrencyPool && env.scope_blocks_emitted == 0 {
            stmts.extend(ss.gen_concurrency_scope_stmt(&mut env, &acc_name));
        }

        // If local service exists, invoke it inside `provide { Svc0_Def } { provide { Svc0_Wrap } { ... } }`!
        if let Some(svc) = tg.service.clone() {
            let mut inner = Vec::new();
            for op in &svc.ops {
                let mut args = Vec::with_capacity(op.params.len());
                for (_, pty) in &op.params {
                    let e = ExprSynth::new(tg, cfg, fn_sigs, const_meta, ss.rng)
                        .gen_expr(&mut env, pty, None, 1)
                        .expr;
                    args.push(CallArg::borrow(e));
                }
                inner.push(mix_into(
                    &acc_name,
                    Expr::BuiltinCall {
                        path: format!("{}.{}", svc.name, op.name),
                        is_service: true,
                        args,
                        try_q: false,
                    },
                ));
            }
            stmts.push(Stmt::Provide {
                layer: svc.default_layer,
                body: Block::from_stmts(vec![Stmt::Provide {
                    layer: svc.wrap_layer,
                    body: Block::from_stmts(inner),
                }]),
            });
        }
    }

    // Mix all top-level const refs into `acc` so const values flow into runtime checksum too.
    for (cname, _, _) in const_meta {
        stmts.push(mix_into(&acc_name, Expr::ConstRef(cname.clone())));
    }

    // Hash all live top-scope variables into `acc` and return `acc`.
    let live_vars: Vec<(String, Ty)> = env
        .all_vars()
        .filter(|v| !matches!(v.state, BindingState::Moved) && v.name != acc_name)
        .map(|v| (v.name.clone(), v.ty.clone()))
        .collect();
    for (vname, vty) in live_vars {
        let h = ExprSynth::new(tg, cfg, fn_sigs, const_meta, rng).hash_expr(
            Expr::Place(Place::var(vname)),
            &vty,
            &mut env,
        );
        stmts.push(Stmt::Assign {
            place: Place::var(acc_name.clone()),
            op: AssignOp::Assign,
            value: Expr::HashMix(
                Box::new(Expr::Place(Place::var(acc_name.clone()))),
                Box::new(h),
            ),
        });
    }

    FnDecl {
        name: "case_main".to_string(),
        is_pub: false,
        attrs: FnAttrs::default(),
        type_params: vec![],
        params: vec![],
        ret_ty: Ty::u64(),
        return_origins: vec![],
        needs,
        fails: vec![],
        requires: None,
        ensures: None,
        body: Block::with_tail(stmts, Expr::Place(Place::var(acc_name))),
        is_const_eligible: false,
    }
}

/// Fold all live readable variables in `env` into a final `u64` tail expression anchored at `acc_var`.
fn fold_live_vars_into_tail(
    env: &Env,
    acc_var: &str,
    tg: &TypeGraph,
    cfg: &SynthConfig,
    prior_fns: &[FnSigInfo],
    const_meta: &[(String, Ty, Option<Interval>)],
    rng: &mut ChaCha8Rng,
) -> Expr {
    let mut env_copy = env.clone();
    let live: Vec<(String, Ty)> = env
        .all_vars()
        .filter(|v| !matches!(v.state, BindingState::Moved) && v.name != acc_var)
        .map(|v| (v.name.clone(), v.ty.clone()))
        .collect();
    let mut expr = Expr::Place(Place::var(acc_var));
    for (vname, vty) in live {
        let h = ExprSynth::new(tg, cfg, prior_fns, const_meta, rng).hash_expr(
            Expr::Place(Place::var(vname)),
            &vty,
            &mut env_copy,
        );
        expr = Expr::HashMix(Box::new(expr), Box::new(h));
    }
    expr
}

fn sample_param_ty(tg: &TypeGraph, rng: &mut ChaCha8Rng) -> Ty {
    let roll = rng.gen_range(0..100);
    if roll < 45 {
        Ty::Prim(ALL_INT_TYS[rng.gen_range(0..ALL_INT_TYS.len())])
    } else if roll < 54 {
        Ty::bool()
    } else if roll < 64 && !tg.refined_meta.is_empty() {
        Ty::Refined(tg.refined_meta[rng.gen_range(0..tg.refined_meta.len())].id)
    } else if roll < 72 {
        Ty::Prim(if rng.gen_bool(0.5) {
            PrimTy::F32
        } else {
            PrimTy::F64
        })
    } else if roll < 80 {
        Ty::str_ty()
    } else if roll < 90 && !tg.concrete_structs.is_empty() {
        Ty::Struct(tg.concrete_structs[rng.gen_range(0..tg.concrete_structs.len())])
    } else if !tg.concrete_enums.is_empty() {
        Ty::Enum(tg.concrete_enums[rng.gen_range(0..tg.concrete_enums.len())])
    } else {
        Ty::u64()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bs_ast::render_batch;
    use std::collections::BTreeSet;

    #[test]
    fn synth_is_deterministic_across_all_profiles() {
        for &profile in SynthProfile::ALL {
            for seed in [0u64, 1, 42, 9999] {
                let p1 = synthesize_program(profile, seed);
                let p2 = synthesize_program(profile, seed);
                assert_eq!(p1, p2, "AST mismatch for {profile:?} seed {seed}");
                assert_eq!(
                    p1.render_standalone(),
                    p2.render_standalone(),
                    "rendered source mismatch for {profile:?} seed {seed}"
                );
            }
        }
    }

    #[test]
    fn interval_lattice_soundness_exhaustive_small_and_corners() {
        // 1. Exhaustive verification over representative sub-intervals of `i8` and `u8`!
        let i8_ranges = [
            (-128i128, -128i128),
            (-128, -1),
            (-10, 10),
            (-5, -1),
            (0, 0),
            (0, 7),
            (1, 7),
            (1, 15),
            (20, 40),
            (100, 127),
        ];
        for &(alo, ahi) in &i8_ranges {
            let a = Interval::new(alo, ahi);
            for &(blo, bhi) in &i8_ranges {
                let b = Interval::new(blo, bhi);

                if let Some(out) = Interval::raw_add(PrimTy::I8, a, b) {
                    for x in alo..=ahi {
                        for y in blo..=bhi {
                            let exact =
                                (x as i8).checked_add(y as i8).expect("raw_add overflowed!");
                            assert!(out.contains(exact as i128));
                        }
                    }
                }
                if let Some(out) = Interval::raw_sub(PrimTy::I8, a, b) {
                    for x in alo..=ahi {
                        for y in blo..=bhi {
                            let exact =
                                (x as i8).checked_sub(y as i8).expect("raw_sub overflowed!");
                            assert!(out.contains(exact as i128));
                        }
                    }
                }
                if let Some(out) = Interval::raw_mul(PrimTy::I8, a, b) {
                    for x in alo..=ahi {
                        for y in blo..=bhi {
                            let exact =
                                (x as i8).checked_mul(y as i8).expect("raw_mul overflowed!");
                            assert!(out.contains(exact as i128));
                        }
                    }
                }
                if let Some(out) = Interval::raw_div(PrimTy::I8, a, b) {
                    for x in alo..=ahi {
                        for y in blo..=bhi {
                            let exact = (x as i8).checked_div(y as i8).expect("raw_div trapped!");
                            assert!(out.contains(exact as i128));
                        }
                    }
                }
                if let Some(out) = Interval::raw_rem(PrimTy::I8, a, b) {
                    for x in alo..=ahi {
                        for y in blo..=bhi {
                            let exact = (x as i8).checked_rem(y as i8).expect("raw_rem trapped!");
                            assert!(out.contains(exact as i128));
                        }
                    }
                }
                if let Some(out) = Interval::raw_shl(PrimTy::I8, a, b) {
                    for x in alo..=ahi {
                        for y in blo..=bhi {
                            assert!((0..8).contains(&y));
                            let exact = (x as i8).checked_shl(y as u32).expect("raw_shl trapped!");
                            assert_eq!(exact as i128, x << y);
                            assert!(out.contains(exact as i128));
                        }
                    }
                }
                if let Some(out) = Interval::raw_shr(PrimTy::I8, a, b) {
                    for x in alo..=ahi {
                        for y in blo..=bhi {
                            assert!((0..8).contains(&y));
                            let exact = (x as i8).checked_shr(y as u32).expect("raw_shr trapped!");
                            assert!(out.contains(exact as i128));
                        }
                    }
                }
            }
        }

        // 2. Corner traps MUST be rejected (`None`)!
        assert!(
            Interval::raw_div(PrimTy::I8, Interval::point(-128), Interval::point(-1)).is_none()
        );
        assert!(
            Interval::raw_rem(PrimTy::I8, Interval::point(-128), Interval::point(-1)).is_none()
        );
        assert!(Interval::raw_div(
            PrimTy::I64,
            Interval::new(i64::MIN as i128, 0),
            Interval::new(-2, -1)
        )
        .is_none());
        assert!(
            Interval::raw_div(PrimTy::U64, Interval::new(0, 10), Interval::new(0, 5)).is_none()
        );
        assert!(
            Interval::raw_shl(PrimTy::U32, Interval::new(0, 1), Interval::new(0, 32)).is_none()
        );
        assert!(
            Interval::raw_shr(PrimTy::I32, Interval::new(-5, 5), Interval::new(-1, 3)).is_none()
        );
        assert!(Interval::raw_add(
            PrimTy::U64,
            Interval::point(u64::MAX as i128),
            Interval::point(1)
        )
        .is_none());
        assert!(Interval::raw_sub(PrimTy::U8, Interval::new(0, 5), Interval::new(1, 2)).is_none());

        // 3. Indexing & narrowing checks
        assert!(Interval::new(0, 3).can_raw_index(4));
        assert!(!Interval::new(0, 4).can_raw_index(4));
        assert!(!Interval::new(-1, 2).can_raw_index(4));
        assert!(!Interval::new(0, 0).can_raw_index(0));
        assert_eq!(Interval::new(0, 10).narrow_lt(5), Some(Interval::new(0, 4)));
        assert_eq!(
            Interval::new(0, 10).narrow_ge(5),
            Some(Interval::new(5, 10))
        );
        assert_eq!(
            Interval::new(0, 4).join(Interval::new(6, 10)),
            Interval::new(0, 10)
        );
    }

    #[test]
    fn ownership_lock_and_barrier_rules() {
        let mut tt = bs_ast::TypeTable::default();
        let sid = tt.add_struct(bs_ast::StructDef {
            id: 0,
            name: "Pair".into(),
            is_pub: false,
            type_params: vec![],
            repr_c: false,
            align: None,
            derive_copy: false,
            derive_eq: false,
            derive_show: false,
            fields: vec![
                bs_ast::FieldDef {
                    name: "name".into(),
                    ty: Ty::str_ty(),
                    is_pub: true,
                    default_expr: None,
                },
                bs_ast::FieldDef {
                    name: "count".into(),
                    ty: Ty::u64(),
                    is_pub: true,
                    default_expr: None,
                },
            ],
        });

        let mut env = Env::new();
        env.declare(
            "st".into(),
            Ty::Struct(sid),
            BindingState::LiveOwned,
            None,
            None,
        );
        env.declare(
            "bp".into(),
            Ty::u64(),
            BindingState::BorrowParam,
            Some(Interval::top(PrimTy::U64)),
            None,
        );
        env.declare(
            "mp".into(),
            Ty::u64(),
            BindingState::MutParam,
            Some(Interval::top(PrimTy::U64)),
            None,
        );

        // BorrowParam cannot mutate; MutParam can mutate; affine LiveOwned can move at depth 0.
        assert!(!env.can_mutate(&Place::var("bp")));
        assert!(env.can_mutate(&Place::var("mp")));
        assert!(env.can_move(&Place::var("st"), &tt));

        // Create a `LiveView` locking ONLY `st.name`:
        env.push_scope();
        env.declare(
            "sv".into(),
            Ty::View(Box::new(Ty::str_ty())),
            BindingState::LiveView {
                origins: vec![Place::var("st").field("name")],
            },
            None,
            None,
        );
        // Overlapping `st.name` and root `st` are locked; disjoint sibling `st.count` stays mutable!
        assert!(!env.can_mutate(&Place::var("st").field("name")));
        assert!(!env.can_mutate(&Place::var("st")));
        assert!(!env.can_move(&Place::var("st"), &tt));
        assert!(env.can_mutate(&Place::var("st").field("count")));
        assert!(env.can_read(&Place::var("st").field("name")));

        // Pop scope releases the `LiveView` lock!
        env.pop_scope();
        assert!(env.can_mutate(&Place::var("st").field("name")));
        assert!(env.can_move(&Place::var("st"), &tt));

        // Move barrier prevents moving outer affine local inside a branch/loop!
        env.enter_barrier();
        assert!(!env.can_move(&Place::var("st"), &tt));
        env.declare(
            "inner".into(),
            Ty::str_ty(),
            BindingState::LiveOwned,
            None,
            None,
        );
        assert!(env.can_move(&Place::var("inner"), &tt));
        env.exit_barrier();
        assert!(env.can_move(&Place::var("st"), &tt));

        // Moving `st` transitions it to `Moved`, forbidding all subsequent reads/mutations/moves!
        env.mark_moved("st", &tt);
        assert!(!env.can_read(&Place::var("st")));
        assert!(!env.can_mutate(&Place::var("st").field("count")));
        assert!(!env.can_move(&Place::var("st"), &tt));
    }

    #[test]
    fn structural_variance_across_32_seeds() {
        for &profile in SynthProfile::ALL {
            let mut struct_counts = BTreeSet::new();
            let mut enum_counts = BTreeSet::new();
            let mut refined_counts = BTreeSet::new();
            let mut fn_counts = BTreeSet::new();
            let mut stmt_counts = BTreeSet::new();
            let mut raw_ops_counts = BTreeSet::new();
            let mut features = BTreeSet::new();

            for seed in 0u64..32u64 {
                let prog = synthesize_program(profile, seed + 100);
                let st = prog.stats();
                struct_counts.insert(st.structs);
                enum_counts.insert(st.enums);
                refined_counts.insert(st.refined);
                fn_counts.insert(st.functions);
                stmt_counts.insert(st.stmts);
                raw_ops_counts.insert(st.raw_checked_ops);
                features.extend(st.features);
                assert!(
                    st.raw_checked_ops > 0,
                    "{profile:?} seed {seed} emitted 0 raw_checked_ops"
                );
            }

            eprintln!(
                "VARIANCE {:<16}: structs={:?} enums={:?} refined={:?} fns={:?} stmts={}..{} ({} distinct) raw_ops={}..{} ({} distinct) features={}",
                profile.name(),
                struct_counts,
                enum_counts,
                refined_counts,
                fn_counts,
                stmt_counts.iter().next().unwrap(),
                stmt_counts.iter().next_back().unwrap(),
                stmt_counts.len(),
                raw_ops_counts.iter().next().unwrap(),
                raw_ops_counts.iter().next_back().unwrap(),
                raw_ops_counts.len(),
                features.len()
            );

            assert!(
                struct_counts.len() >= 2,
                "{profile:?} no struct variance: {struct_counts:?}"
            );
            assert!(
                enum_counts.len() >= 2,
                "{profile:?} no enum variance: {enum_counts:?}"
            );
            assert!(
                refined_counts.len() >= 2,
                "{profile:?} no refined variance: {refined_counts:?}"
            );
            assert!(
                fn_counts.len() >= 2,
                "{profile:?} no function variance: {fn_counts:?}"
            );
            assert!(
                stmt_counts.len() >= 4,
                "{profile:?} no stmt variance: {stmt_counts:?}"
            );
            assert!(
                raw_ops_counts.len() >= 4,
                "{profile:?} no raw_checked_ops variance: {raw_ops_counts:?}"
            );
        }
    }

    #[test]
    fn transitive_alignment_and_refined_coercion() {
        use crate::synth::type_graph::{safe_cast_int, ty_max_align};

        let mut tt = bs_ast::TypeTable::default();
        let rid = tt.add_refined(bs_ast::RefinedDef {
            id: 0,
            name: "R0".into(),
            is_pub: false,
            base_ty: PrimTy::U16,
            pred: Expr::Binary(
                BinOp::Lt,
                Box::new(Expr::Place(Place::var("self"))),
                Box::new(Expr::Lit(Literal::U16(32))),
            ),
        });
        let s0 = tt.add_struct(bs_ast::StructDef {
            id: 0,
            name: "S0".into(),
            is_pub: false,
            type_params: vec![],
            repr_c: false,
            align: Some(64),
            derive_copy: true,
            derive_eq: true,
            derive_show: false,
            fields: vec![bs_ast::FieldDef {
                name: "x".into(),
                ty: Ty::u64(),
                is_pub: true,
                default_expr: None,
            }],
        });
        let s1 = tt.add_struct(bs_ast::StructDef {
            id: 0,
            name: "S1".into(),
            is_pub: false,
            type_params: vec![],
            repr_c: false,
            align: None,
            derive_copy: true,
            derive_eq: true,
            derive_show: false,
            fields: vec![bs_ast::FieldDef {
                name: "inner".into(),
                ty: Ty::Struct(s0),
                is_pub: true,
                default_expr: None,
            }],
        });
        let gs0 = tt.add_struct(bs_ast::StructDef {
            id: 0,
            name: "GenS0".into(),
            is_pub: false,
            type_params: vec!["T".into()],
            repr_c: false,
            align: None,
            derive_copy: false,
            derive_eq: false,
            derive_show: false,
            fields: vec![bs_ast::FieldDef {
                name: "val".into(),
                ty: Ty::TypeParam("T".into()),
                is_pub: true,
                default_expr: None,
            }],
        });

        assert_eq!(ty_max_align(&Ty::Struct(s0), &tt), 64);
        assert_eq!(ty_max_align(&Ty::Struct(s1), &tt), 64);
        assert_eq!(
            ty_max_align(&Ty::GenericStruct(gs0, vec![Ty::Struct(s1)]), &tt),
            64
        );
        assert_eq!(ty_max_align(&Ty::Box(Box::new(Ty::Struct(s1))), &tt), 8);
        assert_eq!(ty_max_align(&Ty::Simd(PrimTy::I32, 4), &tt), 16);

        let mut tmp = 0usize;
        let same_base = safe_cast_int(
            Expr::Place(Place::var("r")),
            &Ty::Refined(rid),
            PrimTy::U16,
            &tt,
            &mut tmp,
        );
        assert!(matches!(same_base, Expr::BlockExpr(_)));
    }

    #[test]
    fn multi_slot_batch_rendering_is_prefixed() {
        let units: Vec<CaseUnit> = (0..4)
            .map(|i| synthesize_case(SynthProfile::Full, 700 + i))
            .collect();
        let batch = render_batch(&units);
        assert!(batch.contains("fn case_0() -> u64"));
        assert!(batch.contains("fn case_1() -> u64"));
        assert!(batch.contains("fn case_2() -> u64"));
        assert!(batch.contains("fn case_3() -> u64"));
        assert!(batch.contains("C0_S0"));
        assert!(batch.contains("C3_S0"));
    }

    /// Live Blood compiler verification gate:
    /// - 20 random seeds across all 5 `SynthProfile`s (4 seeds per profile) standalone
    /// - Plus 5 multi-slot 4-seed `render_batch` files (1 per profile = 20 more batched seeds)
    ///
    /// Marked `#[ignore]` so plain `cargo test` never silently fake-passes on machines without a
    /// live Blood compiler. Run explicitly with:
    ///   `cargo test -p bs-gen live_blood_verification_gate -- --ignored --nocapture`
    ///
    /// Verifies >= 98% `blood check` acceptance and >= 95% trap-free VM/native execution, with
    /// full exit-status / signal / timeout diagnostics on every failure.
    #[test]
    #[ignore = "requires live Blood dev toolchain; run with -- --ignored"]
    fn live_blood_verification_gate() {
        use std::path::{Path, PathBuf};
        use std::process::Command;

        fn extract_json_str_field(json: &str, key: &str) -> Option<String> {
            let pat = format!("\"{key}\"");
            let idx = json.find(&pat)?;
            let after_key = &json[idx + pat.len()..];
            let colon = after_key.find(':')?;
            let after_colon = after_key[colon + 1..].trim_start();
            let rest = after_colon.strip_prefix('"')?;
            let end = rest.find('"')?;
            Some(rest[..end].to_string())
        }

        fn resolve_live_blood() -> (PathBuf, PathBuf) {
            if let (Ok(bin), Ok(store)) =
                (std::env::var("BLOOD_BIN"), std::env::var("BLOOD_STD_STORE"))
            {
                let b = PathBuf::from(bin);
                let s = PathBuf::from(store);
                assert!(
                    b.is_file() && s.exists(),
                    "BLOOD_BIN ({}) or BLOOD_STD_STORE ({}) does not exist",
                    b.display(),
                    s.display()
                );
                return (b, s);
            }
            if let Ok(home) = std::env::var("HOME") {
                let latest = PathBuf::from(&home)
                    .join(".cache")
                    .join("bloodsmith")
                    .join("toolchains")
                    .join("latest.json");
                if let Ok(raw) = std::fs::read_to_string(&latest) {
                    if let (Some(b), Some(s)) = (
                        extract_json_str_field(&raw, "compiler_bin"),
                        extract_json_str_field(&raw, "std_store"),
                    ) {
                        let bp = PathBuf::from(b);
                        let sp = PathBuf::from(s);
                        if bp.is_file() && sp.exists() {
                            return (bp, sp);
                        }
                    }
                }
            }
            let legacy_bin = PathBuf::from("/tmp/blood-dev-rel");
            let legacy_store = PathBuf::from("/tmp/blood-dev-rel-std-store");
            if legacy_bin.exists() && legacy_store.exists() {
                return (legacy_bin, legacy_store);
            }
            panic!(
                "live_blood_verification_gate requires a live Blood compiler; set BLOOD_BIN and \
                 BLOOD_STD_STORE or build a cached toolchain via `bloodsmith toolchain build-dev`"
            );
        }

        let (blood_bin, std_store) = resolve_live_blood();
        eprintln!(
            "live_blood_verification_gate using compiler={} std_store={}",
            blood_bin.display(),
            std_store.display()
        );

        let work_root = std::env::var("HOME")
            .map(|h| {
                PathBuf::from(h)
                    .join(".cache")
                    .join("bloodsmith")
                    .join("work")
                    .join(format!("bs-synth-live-gate-{}", std::process::id()))
            })
            .unwrap_or_else(|_| {
                std::env::temp_dir().join(format!("bs-synth-live-gate-{}", std::process::id()))
            });
        let _ = std::fs::remove_dir_all(&work_root);
        std::fs::create_dir_all(&work_root).unwrap();

        let run_blood = |dir: &Path, db: &Path, args: &[&str]| -> (bool, String, String) {
            let t0 = std::time::Instant::now();
            let out = Command::new("timeout")
                .arg("60")
                .arg(&blood_bin)
                .arg("--db")
                .arg(db)
                .args(args)
                .current_dir(dir)
                .env("BLOOD_STD_STORE", &std_store)
                .env("BLOOD_JOBS", "1")
                .output()
                .expect("failed to spawn blood");
            let elapsed_ms = t0.elapsed().as_millis();
            #[cfg(unix)]
            let sig_str = {
                use std::os::unix::process::ExitStatusExt;
                out.status
                    .signal()
                    .map(|s| format!(" signal={s}"))
                    .unwrap_or_default()
            };
            #[cfg(not(unix))]
            let sig_str = String::new();
            let code = out.status.code();
            let kind = match code {
                Some(124) => "TIMEOUT(60s)",
                Some(137) => "KILLED/OOM(137)",
                Some(0) => "OK(0)",
                Some(c) => {
                    if c > 128 {
                        "SIGNAL_EXIT"
                    } else {
                        "NONZERO_EXIT"
                    }
                }
                None => "TERMINATED_BY_SIGNAL",
            };
            let diag_hdr =
                format!("status={kind} exit_code={code:?}{sig_str} elapsed_ms={elapsed_ms}");
            let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
            text.push_str(&String::from_utf8_lossy(&out.stderr));
            (out.status.success(), diag_hdr, text)
        };

        let is_trap_free_test_output = |src: &str,
                                        diag_hdr: &str,
                                        out: &str,
                                        expected_tests: usize|
         -> (bool, String) {
            if out.contains("blood trap:")
                || out.contains("trap:")
                || out.contains("integer_overflow")
                || out.contains("division_by_zero")
                || out.contains("SIGSEGV")
                || out.contains("SIGABRT")
                || out.contains("requires_violation")
                || out.contains("ensures_violation")
                || out.contains("bounds_check")
                || out.contains("utf8_boundary")
                || (out.contains("refused=") && !out.contains("refused=0"))
            {
                return (
                    false,
                    format!("{diag_hdr}\n{}", out.chars().take(1200).collect::<String>()),
                );
            }
            let executed_needle = format!("executed={expected_tests}");
            if !out.contains(&executed_needle) {
                return (
                    false,
                    format!(
                        "{diag_hdr} missing {executed_needle}:\n{}",
                        &out[..out.len().min(1200)]
                    ),
                );
            }
            // Verify every `assert failed` line points strictly to the intentional checksum
            // probe (`assert case_N() == 0u64` or `assert pool_h == 0u64`), never to a const
            // parity check or `assert det_h == pool_h` concurrency check!
            let src_lines: Vec<&str> = src.lines().collect();
            for line in out.lines() {
                if line.contains("assert failed") {
                    if let Some(lparen) = line.rfind('(') {
                        let loc = &line[lparen + 1..];
                        if let Some(colon) = loc.find(':') {
                            let num_str: String = loc[colon + 1..]
                                .chars()
                                .take_while(|c| c.is_ascii_digit())
                                .collect();
                            if let Ok(lineno) = num_str.parse::<usize>() {
                                let src_line = src_lines
                                    .get(lineno.saturating_sub(1))
                                    .copied()
                                    .unwrap_or("");
                                if !src_line.contains("== 0u64") {
                                    return (
                                            false,
                                            format!(
                                                "{diag_hdr} unexpected assertion failure at line {lineno} (`{src_line}`):\n{}",
                                                &out[..out.len().min(1200)]
                                            ),
                                        );
                                }
                            }
                        }
                    }
                }
            }
            (true, String::new())
        };

        let mut total_checked = 0usize;
        let mut check_ok = 0usize;
        let mut total_exec = 0usize;
        let mut exec_trap_free = 0usize;
        let mut failures: Vec<String> = Vec::new();

        // Part 1: 20 standalone seeds (4 per profile across all 5 SynthProfiles).
        for (pi, &profile) in SynthProfile::ALL.iter().enumerate() {
            for si in 0..4u64 {
                let seed = 1000 + (pi as u64) * 100 + si;
                let prog = synthesize_program(profile, seed);
                let src = prog.render_standalone();

                let case_dir = work_root.join(format!("s_{}_{}", profile.name(), seed));
                let db_dir = case_dir.join("db");
                std::fs::create_dir_all(&case_dir).unwrap();
                std::fs::write(
                    case_dir.join("package.blood"),
                    format!("Package {{ name: \"p_{pi}_{si}\" }}\n"),
                )
                .unwrap();
                std::fs::write(case_dir.join("main.blood"), &src).unwrap();

                total_checked += 1;
                let (ok_chk, diag_hdr, chk_out) =
                    run_blood(&case_dir, &db_dir, &["check", "main.blood"]);
                if ok_chk && chk_out.contains("ok: check") {
                    check_ok += 1;
                } else {
                    failures.push(format!(
                        "[CHECK FAIL] {profile:?} seed={seed} ({diag_hdr}):\n{}",
                        &chk_out[..chk_out.len().min(1200)]
                    ));
                    continue;
                }

                // Execute on VM (for non-PoolTasks) and Native (for ConcurrencyPool + 1 native spot check per profile).
                let engines: &[&str] = if profile == SynthProfile::ConcurrencyPool {
                    &["native"]
                } else if si == 0 {
                    &["vm", "native"]
                } else {
                    &["vm"]
                };

                for &eng in engines {
                    total_exec += 1;
                    let (_, exec_hdr, test_out) =
                        run_blood(&case_dir, &db_dir, &["test", "--engine", eng, "main.blood"]);
                    let (ok_exec, detail) = is_trap_free_test_output(&src, &exec_hdr, &test_out, 1);
                    if ok_exec {
                        exec_trap_free += 1;
                    } else {
                        failures.push(format!(
                            "[EXEC FAIL {eng}] {profile:?} seed={seed}:\n{detail}"
                        ));
                    }
                }
            }
        }

        // Part 2: Multi-slot `render_batch` of 4 seeds across profiles (both non-pool VM and pool native).
        for (pi, &profile) in SynthProfile::ALL.iter().enumerate() {
            let units: Vec<CaseUnit> = (0..4u64)
                .map(|slot| synthesize_case(profile, 5000 + (pi as u64) * 50 + slot))
                .collect();
            let batch_src = render_batch(&units);

            let batch_dir = work_root.join(format!("b_{}", profile.name()));
            let db_dir = batch_dir.join("db");
            std::fs::create_dir_all(&batch_dir).unwrap();
            std::fs::write(
                batch_dir.join("package.blood"),
                format!("Package {{ name: \"b_{pi}\" }}\n"),
            )
            .unwrap();
            std::fs::write(batch_dir.join("batch.blood"), &batch_src).unwrap();

            total_checked += 1;
            let (ok_chk, diag_hdr, chk_out) =
                run_blood(&batch_dir, &db_dir, &["check", "batch.blood"]);
            if ok_chk && chk_out.contains("ok: check") {
                check_ok += 1;
            } else {
                failures.push(format!(
                    "[BATCH CHECK FAIL] {profile:?} ({diag_hdr}):\n{}",
                    &chk_out[..chk_out.len().min(1200)]
                ));
                continue;
            }

            let eng = if profile == SynthProfile::ConcurrencyPool {
                "native"
            } else {
                "vm"
            };
            total_exec += 1;
            let (_, exec_hdr, test_out) = run_blood(
                &batch_dir,
                &db_dir,
                &["test", "--engine", eng, "batch.blood"],
            );
            let (ok_exec, detail) = is_trap_free_test_output(&batch_src, &exec_hdr, &test_out, 4);
            if ok_exec {
                exec_trap_free += 1;
            } else {
                failures.push(format!("[BATCH EXEC FAIL {eng}] {profile:?}:\n{detail}"));
            }
        }

        let check_pct = (check_ok as f64) * 100.0 / (total_checked as f64);
        let exec_pct = (exec_trap_free as f64) * 100.0 / (total_exec.max(1) as f64);
        eprintln!(
            "LIVE BLOOD GATE: check={check_ok}/{total_checked} ({check_pct:.1}%), exec_trap_free={exec_trap_free}/{total_exec} ({exec_pct:.1}%)"
        );
        for f in &failures {
            eprintln!("{f}\n---");
        }
        let _ = std::fs::remove_dir_all(&work_root);
        assert!(
            check_pct >= 98.0,
            "blood check acceptance {check_pct:.1}% < 98% ({check_ok}/{total_checked})"
        );
        assert!(
            exec_pct >= 95.0,
            "trap-free execution {exec_pct:.1}% < 95% ({exec_trap_free}/{total_exec})"
        );
    }
}
