//! C-Reduce-grade 9-pass AST/Type/Decl, Metamorphic, and Incremental Reducer for BloodSmith.

pub mod ddmin;
pub mod incremental;
pub mod metamorphic;
pub mod passes;
pub mod type_remap;

pub use incremental::reduce_inc_scenario;
pub use metamorphic::{reduce_metamorphic, reduce_metamorphic_with_artifact};

use anyhow::Result;
use bs_ast::{CaseUnit, Program};
use bs_exec::{analyze_slot, FindingKind, OracleMode, Runner};
use ddmin::{ddmin_vec, BudgetOracle};
use serde::{Deserialize, Serialize};

/// Telemetry summarizing a single reduction run.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReduceStats {
    pub original_lines: usize,
    pub reduced_lines: usize,
    pub original_stmts: usize,
    pub reduced_stmts: usize,
    pub oracle_calls: usize,
    pub rounds: usize,
}

/// Output artifact of AST, legacy `CaseUnit`, or metamorphic reduction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReduceOutput {
    pub source: String,
    pub program: Option<Program>,
    pub stats: ReduceStats,
}

/// Run the 9-pass fixed-point AST reducer on `initial` under an arbitrary interestingness oracle.
pub fn reduce_program_with_oracle<F>(
    initial: &Program,
    max_oracle_calls: usize,
    pred: F,
) -> Result<ReduceOutput>
where
    F: FnMut(&Program) -> Result<bool>,
{
    let original_lines = initial.render_standalone().lines().count();
    let original_stmts = initial.stats().stmts;

    let mut cur = initial.clone();
    let mut oracle = BudgetOracle::new(pred, max_oracle_calls);
    let mut rounds = 0usize;

    while !oracle.exhausted() {
        rounds += 1;
        let changed = passes::run_all_passes(&mut cur, &mut oracle)?;
        if !changed {
            break;
        }
    }

    let source = cur.render_standalone();
    let reduced_lines = source.lines().count();
    let reduced_stmts = cur.stats().stmts;

    Ok(ReduceOutput {
        source,
        program: Some(cur),
        stats: ReduceStats {
            original_lines,
            reduced_lines,
            original_stmts,
            reduced_stmts,
            oracle_calls: oracle.calls(),
            rounds,
        },
    })
}

/// Reduce a `CaseUnit` against the Blood compiler `runner`, preserving `(target_kind, target_sig)`.
///
/// Uses the full 9-pass typed AST reducer when `unit.program` is `Some(_)`, and falls back to
/// flat `stmts`/`decls` delta debugging for legacy string-templated units (`unit.program: None`).
pub fn reduce_case(
    runner: &Runner,
    unit: &CaseUnit,
    modes: &[OracleMode],
    target_kind: &FindingKind,
    target_sig: &str,
    max_oracle_calls: usize,
) -> Result<ReduceOutput> {
    if let Some(ref prog) = unit.program {
        return reduce_program_with_oracle(prog, max_oracle_calls, |cand| {
            let src = cand.render_standalone();
            eval_source_matches(runner, &src, modes, target_kind, target_sig)
        });
    }

    reduce_legacy_unit(
        runner,
        unit,
        modes,
        target_kind,
        target_sig,
        max_oracle_calls,
    )
}

fn reduce_legacy_unit(
    runner: &Runner,
    unit: &CaseUnit,
    modes: &[OracleMode],
    target_kind: &FindingKind,
    target_sig: &str,
    max_oracle_calls: usize,
) -> Result<ReduceOutput> {
    let original_lines = unit.render_standalone().lines().count();
    let original_stmts = unit.stmts.len();

    let mut cur = unit.clone();
    let mut oracle = BudgetOracle::new(
        |cand: &CaseUnit| {
            let src = cand.render_standalone();
            eval_source_matches(runner, &src, modes, target_kind, target_sig)
        },
        max_oracle_calls,
    );
    let mut rounds = 0usize;

    while !oracle.exhausted() {
        rounds += 1;
        let mut changed = false;

        if !cur.stmts.is_empty() && !oracle.exhausted() {
            let orig = cur.stmts.clone();
            let snap = cur.clone();
            let reduced = ddmin_vec(&orig, &mut oracle, |sub| {
                let mut cand = snap.clone();
                cand.stmts = sub.to_vec();
                cand
            })?;
            if reduced.len() < cur.stmts.len() {
                cur.stmts = reduced;
                changed = true;
            }
        }

        if !cur.decls.is_empty() && !oracle.exhausted() {
            let orig = cur.decls.clone();
            let snap = cur.clone();
            let reduced = ddmin_vec(&orig, &mut oracle, |sub| {
                let mut cand = snap.clone();
                cand.decls = sub.to_vec();
                cand
            })?;
            if reduced.len() < cur.decls.len() {
                cur.decls = reduced;
                changed = true;
            }
        }

        if !oracle.exhausted() && cur.ret_expr.trim() != "0u64" {
            let mut cand = cur.clone();
            cand.ret_expr = "0u64".to_string();
            if oracle.test(&cand)? {
                cur.ret_expr = "0u64".to_string();
                changed = true;
            }
        }

        if !changed {
            break;
        }
    }

    let source = cur.render_standalone();
    let reduced_lines = source.lines().count();
    let reduced_stmts = cur.stmts.len();

    Ok(ReduceOutput {
        source,
        program: None,
        stats: ReduceStats {
            original_lines,
            reduced_lines,
            original_stmts,
            reduced_stmts,
            oracle_calls: oracle.calls(),
            rounds,
        },
    })
}

fn eval_source_matches(
    runner: &Runner,
    source: &str,
    modes: &[OracleMode],
    target_kind: &FindingKind,
    target_sig: &str,
) -> Result<bool> {
    let (check, runs) = runner.evaluate_single(source, modes)?;
    if !check.ok {
        return Ok(match target_kind {
            FindingKind::CompilerCrash => check.crashed,
            FindingKind::Timeout => check.timed_out,
            _ => false,
        });
    }
    match analyze_slot(&runs, 0) {
        Some((kind, sig)) => Ok(finding_matches(target_kind, target_sig, &kind, &sig)),
        None => Ok(false),
    }
}

fn finding_matches(
    target_kind: &FindingKind,
    target_sig: &str,
    cand_kind: &FindingKind,
    cand_sig: &str,
) -> bool {
    if cand_kind != target_kind {
        return false;
    }
    if target_sig.is_empty() {
        return true;
    }
    match target_kind {
        FindingKind::BackendMismatch
        | FindingKind::Timeout
        | FindingKind::SoundnessMemorySafety => cand_sig == target_sig,
        FindingKind::InvalidLlvmIr
        | FindingKind::CompilerCrash
        | FindingKind::PropertyAssertionFailed => {
            // Compare `<category>:<mode>` prefix so line-number or shard-name drift during
            // shrinking never causes false negatives.
            match (sig_prefix_2(target_sig), sig_prefix_2(cand_sig)) {
                (Some(tp), Some(cp)) => tp == cp,
                _ => true,
            }
        }
        FindingKind::MetamorphicCheckFlip
        | FindingKind::MetamorphicValueFlip
        | FindingKind::ComplexityBlowup => true,
    }
}

fn sig_prefix_2(sig: &str) -> Option<&str> {
    let mut colons = sig.match_indices(':');
    let _ = colons.next()?;
    let (second_idx, _) = colons.next()?;
    Some(&sig[..second_idx])
}

#[cfg(test)]
mod tests {
    use super::*;
    use bs_ast::{
        AssignOp, BinOp, Block, CallArg, ConstDecl, EnumDef, Expr, FieldDef, FnAttrs, FnDecl,
        ImplDef, ImplMethodDef, LayerDef, LayerOp, Literal, MatchArm, Param, ParamMode, Pattern,
        Place, PrimTy, RefinedDef, SafeOp, ServiceDef, ServiceOp, Stmt, StructDef, TraitDef,
        TraitMethodDef, Ty, TypeTable, UnOp, VariantDef,
    };

    fn build_rich_program() -> Program {
        let mut tt = TypeTable::default();

        // Dead refined 0, live refined 1
        let _dead_ref = tt.add_refined(RefinedDef {
            id: 0,
            name: "UnusedIdx".into(),
            is_pub: false,
            base_ty: PrimTy::U64,
            pred: Expr::Lit(Literal::Bool(true)),
        });
        let live_ref = tt.add_refined(RefinedDef {
            id: 0,
            name: "SmallIdx".into(),
            is_pub: true,
            base_ty: PrimTy::U64,
            pred: Expr::Binary(
                BinOp::Lt,
                Box::new(Expr::Place(Place::var("self"))),
                Box::new(Expr::Lit(Literal::U64(4))),
            ),
        });

        // Dead struct 0 (with @repr(C) and @align), live struct 1 (with @repr(C) and @align)
        let dead_struct = tt.add_struct(StructDef {
            id: 0,
            name: "DeadBox".into(),
            is_pub: false,
            type_params: vec![],
            repr_c: true,
            align: Some(16),
            derive_copy: true,
            derive_eq: true,
            derive_show: false,
            fields: vec![FieldDef {
                name: "junk".into(),
                ty: Ty::Prim(PrimTy::I64),
                is_pub: true,
                default_expr: None,
            }],
        });
        let live_struct = tt.add_struct(StructDef {
            id: 0,
            name: "TriggerRec".into(),
            is_pub: false,
            type_params: vec![],
            repr_c: true,
            align: Some(32),
            derive_copy: true,
            derive_eq: true,
            derive_show: false,
            fields: vec![
                FieldDef {
                    name: "idx".into(),
                    ty: Ty::Refined(live_ref),
                    is_pub: true,
                    default_expr: None,
                },
                FieldDef {
                    name: "val".into(),
                    ty: Ty::u64(),
                    is_pub: true,
                    default_expr: None,
                },
            ],
        });

        // Dead enum 0, live enum 1
        let _dead_enum = tt.add_enum(EnumDef {
            id: 0,
            name: "DeadTag".into(),
            is_pub: false,
            type_params: vec![],
            is_error: false,
            derive_copy: true,
            derive_eq: true,
            derive_show: false,
            variants: vec![VariantDef {
                name: "Nope".into(),
                fields: vec![],
            }],
        });
        let live_enum = tt.add_enum(EnumDef {
            id: 0,
            name: "KeepTag".into(),
            is_pub: false,
            type_params: vec![],
            is_error: false,
            derive_copy: true,
            derive_eq: true,
            derive_show: false,
            variants: vec![
                VariantDef {
                    name: "Zero".into(),
                    fields: vec![],
                },
                VariantDef {
                    name: "Hit".into(),
                    fields: vec![FieldDef {
                        name: "r".into(),
                        ty: Ty::Struct(live_struct),
                        is_pub: true,
                        default_expr: None,
                    }],
                },
            ],
        });

        // Dead trait & impl referencing `dead_struct`
        tt.add_trait(TraitDef {
            id: 0,
            name: "DeadTrait".into(),
            is_pub: false,
            type_params: vec![],
            methods: vec![TraitMethodDef {
                name: "score".into(),
                params: vec![Param {
                    name: "self".into(),
                    ty: Ty::TypeParam("Self".into()),
                    mode: ParamMode::Borrow,
                }],
                ret_ty: Ty::u64(),
                default_body: None,
            }],
        });
        tt.add_impl(ImplDef {
            type_params: vec![],
            trait_name: "DeadTrait".into(),
            target_ty: Ty::Struct(dead_struct),
            methods: vec![ImplMethodDef {
                name: "score".into(),
                params: vec![Param {
                    name: "self".into(),
                    ty: Ty::Struct(dead_struct),
                    mode: ParamMode::Borrow,
                }],
                ret_ty: Ty::u64(),
                body: Block::with_tail(vec![], Expr::Lit(Literal::U64(0))),
            }],
        });

        // Unused service + default layer + extra override layer
        tt.services.push(ServiceDef {
            name: "DeadSvc".into(),
            is_pub: false,
            default_layer: "DeadLayer".into(),
            ops: vec![ServiceOp {
                name: "ping".into(),
                params: vec![],
                ret_ty: Ty::u64(),
            }],
        });
        tt.layers.push(LayerDef {
            name: "DeadLayer".into(),
            service_name: "DeadSvc".into(),
            is_pub: false,
            needs: vec![],
            delegate_rest: false,
            ops: vec![LayerOp {
                name: "ping".into(),
                params: vec![],
                ret_ty: Ty::u64(),
                body: Block::with_tail(vec![], Expr::Lit(Literal::U64(1))),
            }],
        });
        tt.layers.push(LayerDef {
            name: "DeadOverride".into(),
            service_name: "DeadSvc".into(),
            is_pub: false,
            needs: vec![],
            delegate_rest: true,
            ops: vec![],
        });

        let dead_const = ConstDecl {
            name: "K_DEAD".into(),
            is_pub: false,
            ty: Ty::u64(),
            value: Expr::Lit(Literal::U64(999)),
        };

        let dead_fn = FnDecl {
            name: "dead_helper".into(),
            is_pub: false,
            attrs: FnAttrs {
                inline: true,
                overflow_wrap: true,
            },
            type_params: vec![],
            params: vec![Param {
                name: "b".into(),
                ty: Ty::Struct(dead_struct),
                mode: ParamMode::Borrow,
            }],
            ret_ty: Ty::u64(),
            return_origins: vec![],
            needs: vec![],
            fails: vec![],
            requires: Some(Expr::Lit(Literal::Bool(true))),
            ensures: Some(("res".into(), Expr::Lit(Literal::Bool(true)))),
            is_const_eligible: true,
            body: Block::with_tail(vec![], Expr::Lit(Literal::U64(7))),
        };

        // Entry function containing nested control flow, complex expressions, attrs, contracts,
        // and ONE live trigger statement using `TriggerRec` + `KeepTag` + `SmallIdx`.
        let trigger_stmt = Stmt::Let {
            name: "bug_val".into(),
            ty: Ty::Enum(live_enum),
            init: Expr::EnumLit {
                enum_id: live_enum,
                variant: "Hit".into(),
                fields: vec![(
                    "r".into(),
                    Expr::StructLit {
                        struct_id: live_struct,
                        fields: vec![
                            (
                                "idx".into(),
                                Expr::AssocCall {
                                    ty: Ty::Refined(live_ref),
                                    method: "check".into(),
                                    type_args: vec![],
                                    args: vec![CallArg::borrow(Expr::Lit(Literal::U64(1)))],
                                    try_q: false,
                                },
                            ),
                            (
                                "val".into(),
                                Expr::SafeMath(
                                    SafeOp::Add,
                                    PrimTy::U64,
                                    Box::new(Expr::BlackBox(
                                        PrimTy::U64,
                                        Box::new(Expr::Lit(Literal::U64(1337))),
                                    )),
                                    Box::new(Expr::Unary(
                                        UnOp::BitNot,
                                        Box::new(Expr::Lit(Literal::U64(5))),
                                    )),
                                ),
                            ),
                        ],
                        rest: None,
                    },
                )],
            },
        };

        let entry_fn = FnDecl {
            name: "case_main".into(),
            is_pub: false,
            attrs: FnAttrs {
                inline: true,
                overflow_wrap: true,
            },
            type_params: vec![],
            params: vec![],
            ret_ty: Ty::u64(),
            return_origins: vec![],
            needs: vec![],
            fails: vec![],
            requires: Some(Expr::Lit(Literal::Bool(true))),
            ensures: Some((
                "r".into(),
                Expr::Binary(
                    BinOp::Ge,
                    Box::new(Expr::Place(Place::var("r"))),
                    Box::new(Expr::Lit(Literal::U64(0))),
                ),
            )),
            is_const_eligible: false,
            body: Block::with_tail(
                vec![
                    Stmt::Let {
                        name: "noise".into(),
                        ty: Ty::u64(),
                        init: Expr::Binary(
                            BinOp::Add,
                            Box::new(Expr::Lit(Literal::U64(10))),
                            Box::new(Expr::Lit(Literal::U64(20))),
                        ),
                    },
                    Stmt::If {
                        emi_id: Some(1),
                        cond: Expr::Lit(Literal::Bool(true)),
                        then_blk: Block::from_stmts(vec![
                            Stmt::Assign {
                                place: Place::var("noise"),
                                op: AssignOp::AddAssign,
                                value: Expr::Lit(Literal::U64(1)),
                            },
                            Stmt::While {
                                fuel_var: "fuel0".into(),
                                max_iters: 4,
                                cond: Expr::Lit(Literal::Bool(true)),
                                body: Block::from_stmts(vec![Stmt::Provide {
                                    layer: "DeadLayer".into(),
                                    body: Block::from_stmts(vec![Stmt::Match {
                                        scrutinee: Expr::Lit(Literal::U64(0)),
                                        arms: vec![
                                            MatchArm {
                                                pat: Pattern::IntLit(99, PrimTy::U64),
                                                guard: None,
                                                body: Block::from_stmts(vec![Stmt::Assign {
                                                    place: Place::var("noise"),
                                                    op: AssignOp::Assign,
                                                    value: Expr::Lit(Literal::U64(2)),
                                                }]),
                                            },
                                            MatchArm {
                                                pat: Pattern::Wild,
                                                guard: None,
                                                body: Block::from_stmts(vec![trigger_stmt]),
                                            },
                                        ],
                                    }]),
                                }]),
                            },
                        ]),
                        else_blk: Some(Block::from_stmts(vec![Stmt::Assign {
                            place: Place::var("noise"),
                            op: AssignOp::Assign,
                            value: Expr::Lit(Literal::U64(3)),
                        }])),
                    },
                    Stmt::Let {
                        name: "keep_prim".into(),
                        ty: Ty::u64(),
                        init: Expr::IfExpr {
                            cond: Box::new(Expr::Lit(Literal::Bool(true))),
                            then_expr: Box::new(Expr::Coalesce {
                                lhs: Box::new(Expr::OptionSome(Box::new(Expr::Lit(Literal::U64(
                                    42,
                                ))))),
                                rhs: Box::new(Expr::Lit(Literal::U64(7))),
                            }),
                            else_expr: Box::new(Expr::Lit(Literal::U64(9))),
                        },
                    },
                ],
                Expr::HashMix(
                    Box::new(Expr::Place(Place::var("keep_prim"))),
                    Box::new(Expr::Lit(Literal::U64(1))),
                ),
            ),
        };

        Program {
            seed: 42,
            campaign: "csmith".into(),
            tags: vec!["test".into()],
            namespace: "bsfuzz".into(),
            types: tt,
            consts: vec![dead_const],
            functions: vec![dead_fn, entry_fn],
            entry_fn: "case_main".into(),
            const_checks: vec![("K_DEAD".into(), Expr::Lit(Literal::U64(999)))],
            compare_pool_in_test: false,
            emit_main: false,
            extra_decls: vec!["// dead extra decl".into()],
        }
    }

    #[test]
    fn nine_pass_reducer_prunes_dead_decls_types_cfg_exprs_and_attrs() {
        let initial = build_rich_program();

        // Synthetic oracle: bug reproduces iff rendered Blood code still contains:
        // - valid `KeepTag.Hit` + `TriggerRec` + `SmallIdx.check` + `1337u64`
        // - `let keep_prim: u64 = ` (testing Let primitive zeroing!)
        // - AND `@align(32)` is NOT required, `@inline`/`requires`/`ensures` NOT required,
        //   while all type IDs must stay valid so `render_standalone()` never panics!
        let out = reduce_program_with_oracle(&initial, 500, |cand| {
            let src = cand.render_standalone();
            // Reject dangling service/layer pairs just like `blood check` would.
            let has_dead_svc = cand.types.services.iter().any(|s| s.name == "DeadSvc");
            let has_dead_layer = cand.types.layers.iter().any(|l| l.name == "DeadLayer");
            if has_dead_svc != has_dead_layer {
                return Ok(false);
            }
            Ok(src.contains("KeepTag.Hit")
                && src.contains("TriggerRec")
                && src.contains("SmallIdx.check")
                && src.contains("1337u64")
                && src.contains("let keep_prim: u64 = "))
        })
        .unwrap();

        let prog = out.program.as_ref().expect("AST program retained");
        let body_src = prog.render_for_slot(0);

        // Pass 1: dead const_checks and consts pruned
        assert!(prog.const_checks.is_empty());
        assert!(prog.consts.is_empty());

        // Pass 2: dead helper function pruned, entry_fn kept
        assert_eq!(prog.functions.len(), 1);
        assert_eq!(prog.functions[0].name, "case_main");

        // Pass 3: dead impls & traits pruned
        assert!(prog.types.impls.is_empty());
        assert!(prog.types.traits.is_empty());

        // Pass 4: dead refined/struct/enum pruned & surviving IDs remapped cleanly to 0!
        assert_eq!(prog.types.refined.len(), 1);
        assert_eq!(prog.types.refined[0].name, "SmallIdx");
        assert_eq!(prog.types.refined[0].id, 0);

        assert_eq!(prog.types.structs.len(), 1);
        assert_eq!(prog.types.structs[0].name, "TriggerRec");
        assert_eq!(prog.types.structs[0].id, 0);

        assert_eq!(prog.types.enums.len(), 1);
        assert_eq!(prog.types.enums[0].name, "KeepTag");
        assert_eq!(prog.types.enums[0].id, 0);

        // Pass 5 & 6: nested If/While/Provide/Match flattened to straight-line statements!
        assert!(
            !body_src.contains("while "),
            "while should be flattened:\n{body_src}"
        );
        assert!(
            !body_src.contains("provide {"),
            "provide should be flattened:\n{body_src}"
        );
        assert!(
            !body_src.contains("match "),
            "match should be flattened:\n{body_src}"
        );
        assert!(
            !body_src.contains("if true"),
            "if should be flattened:\n{body_src}"
        );

        // Pass 7: expression simplifications + Let primitive zeroing + tail zeroing!
        assert!(
            body_src.contains("let keep_prim: u64 = 0u64"),
            "keep_prim should be zeroed:\n{body_src}"
        );
        assert!(
            !body_src.contains("bs_safe_add_u64"),
            "SafeMath around 1337u64 should simplify to 1337u64:\n{body_src}"
        );
        assert!(
            !body_src.contains("black_box"),
            "BlackBox around 1337u64 should unwrap:\n{body_src}"
        );
        assert!(
            !body_src.contains("bs_mix("),
            "tail HashMix should simplify to 0u64:\n{body_src}"
        );

        // Pass 8: attrs & contracts stripped!
        assert!(!prog.types.structs[0].repr_c);
        assert_eq!(prog.types.structs[0].align, None);
        assert!(!prog.functions[0].attrs.inline);
        assert!(!prog.functions[0].attrs.overflow_wrap);
        assert!(prog.functions[0].requires.is_none());
        assert!(prog.functions[0].ensures.is_none());
        assert!(!body_src.contains("@inline"));
        assert!(!body_src.contains("@overflow(wrap)"));
        assert!(!body_src.contains("@repr(C)"));
        assert!(!body_src.contains("@align"));
        assert!(!body_src.contains("requires "));
        assert!(!body_src.contains("ensures "));

        // Pass 9: unused services, layers, and extra_decls co-pruned!
        assert!(prog.types.services.is_empty());
        assert!(prog.types.layers.is_empty());
        assert!(prog.extra_decls.is_empty());

        // Standalone output still includes namespace & SafeMath prelude.
        assert!(out.source.contains("namespace bsfuzz"));
        assert!(out.source.contains("KeepTag.Hit"));

        // Stats reflect genuine shrinking!
        assert!(out.stats.reduced_lines < out.stats.original_lines);
        assert!(out.stats.reduced_stmts < out.stats.original_stmts);
        assert!(out.stats.rounds >= 2);
        assert!(out.stats.oracle_calls > 0);
    }

    #[test]
    fn pass4_fallback_preserves_required_unreferenced_type_and_its_dependency() {
        let mut tt = TypeTable::default();
        let dep_s = tt.add_struct(StructDef {
            id: 0,
            name: "DepDead".into(),
            is_pub: false,
            type_params: vec![],
            repr_c: false,
            align: None,
            derive_copy: true,
            derive_eq: true,
            derive_show: false,
            fields: vec![FieldDef {
                name: "a".into(),
                ty: Ty::u64(),
                is_pub: true,
                default_expr: None,
            }],
        });
        let _junk_s = tt.add_struct(StructDef {
            id: 0,
            name: "TrulyJunk".into(),
            is_pub: false,
            type_params: vec![],
            repr_c: false,
            align: None,
            derive_copy: true,
            derive_eq: true,
            derive_show: false,
            fields: vec![FieldDef {
                name: "b".into(),
                ty: Ty::u64(),
                is_pub: true,
                default_expr: None,
            }],
        });
        let _trigger_s = tt.add_struct(StructDef {
            id: 0,
            name: "IceStruct".into(),
            is_pub: false,
            type_params: vec![],
            repr_c: false,
            align: None,
            derive_copy: true,
            derive_eq: true,
            derive_show: false,
            fields: vec![FieldDef {
                name: "d".into(),
                ty: Ty::Struct(dep_s),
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
            body: Block::with_tail(vec![], Expr::Lit(Literal::U64(0))),
        };
        let prog = Program {
            seed: 9,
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
            extra_decls: vec![],
        };

        // Bug triggers whenever unreferenced `IceStruct` is declared!
        let out = reduce_program_with_oracle(&prog, 100, |cand| {
            let s = cand.render_for_slot(0);
            Ok(s.contains("struct C0_IceStruct") && s.contains("d: C0_DepDead"))
        })
        .unwrap();

        let p = out.program.unwrap();
        let names: Vec<&str> = p.types.structs.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, vec!["DepDead", "IceStruct"]);
        assert_eq!(p.types.structs[0].id, 0);
        assert_eq!(p.types.structs[1].id, 1);
    }

    #[test]
    fn pass6_flattens_for_defer_errdefer_scope_and_respects_bare_break() {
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
                vec![
                    Stmt::ForRange {
                        var: "idx".into(),
                        start: Expr::Lit(Literal::U64(3)),
                        end: Expr::Lit(Literal::U64(10)),
                        inclusive: false,
                        body: Block::from_stmts(vec![Stmt::Defer {
                            body: Block::from_stmts(vec![Stmt::ErrDefer {
                                body: Block::from_stmts(vec![Stmt::Scope {
                                    max_concurrency: Some(2),
                                    body: Block::from_stmts(vec![Stmt::Let {
                                        name: "keep_idx".into(),
                                        ty: Ty::u64(),
                                        init: Expr::Place(Place::var("idx")),
                                    }]),
                                }]),
                            }]),
                        }]),
                    },
                    // Loop containing bare `break` must NOT be flattened into outer block!
                    Stmt::While {
                        fuel_var: "f1".into(),
                        max_iters: 3,
                        cond: Expr::Lit(Literal::Bool(true)),
                        body: Block::from_stmts(vec![Stmt::Break(None)]),
                    },
                ],
                Expr::Lit(Literal::U64(0)),
            ),
        };
        let prog = Program {
            seed: 10,
            campaign: "test".into(),
            tags: vec![],
            namespace: "bsfuzz".into(),
            types: TypeTable::default(),
            consts: vec![],
            functions: vec![entry],
            entry_fn: "case_main".into(),
            const_checks: vec![],
            compare_pool_in_test: false,
            emit_main: false,
            extra_decls: vec![],
        };

        let out = reduce_program_with_oracle(&prog, 200, |cand| {
            let s = cand.render_for_slot(0);
            // Require `keep_idx` referencing in-scope `idx`, and require `break` inside a loop.
            let idx_in_scope = s.contains("for idx in") || s.contains("let idx =");
            Ok(idx_in_scope && s.contains("let keep_idx: u64 = idx") && s.contains("break"))
        })
        .unwrap();

        let body_src = out.program.as_ref().unwrap().render_for_slot(0);
        assert!(
            !body_src.contains("for idx in"),
            "ForRange should flatten:\n{body_src}"
        );
        assert!(
            !body_src.contains("defer {"),
            "Defer should flatten:\n{body_src}"
        );
        assert!(
            !body_src.contains("errdefer {"),
            "ErrDefer should flatten:\n{body_src}"
        );
        assert!(
            !body_src.contains("scope("),
            "Scope should flatten:\n{body_src}"
        );
        assert!(
            body_src.contains("let idx = 3u64") && body_src.contains("let keep_idx: u64 = idx"),
            "ForRange var should bind to start:\n{body_src}"
        );
        assert!(
            body_src.contains("while f1") && body_src.contains("break"),
            "While with bare break must remain wrapped:\n{body_src}"
        );
    }

    #[test]
    fn pass7_simplifies_safefloat_blockexpr_trycatch_coalesce_and_pass8_partial_attrs() {
        let mut tt = TypeTable::default();
        let sid = tt.add_struct(StructDef {
            id: 0,
            name: "Pinned".into(),
            is_pub: false,
            type_params: vec![],
            repr_c: true,
            align: Some(64),
            derive_copy: true,
            derive_eq: true,
            derive_show: false,
            fields: vec![FieldDef {
                name: "x".into(),
                ty: Ty::Prim(PrimTy::F64),
                is_pub: true,
                default_expr: None,
            }],
        });

        let entry = FnDecl {
            name: "case_main".into(),
            is_pub: false,
            attrs: FnAttrs {
                inline: true,
                overflow_wrap: true,
            },
            type_params: vec![],
            params: vec![],
            ret_ty: Ty::u64(),
            return_origins: vec![],
            needs: vec![],
            fails: vec![],
            requires: Some(Expr::Lit(Literal::Bool(true))),
            ensures: Some(("r".into(), Expr::Lit(Literal::Bool(true)))),
            is_const_eligible: false,
            body: Block::with_tail(
                vec![Stmt::Let {
                    name: "p".into(),
                    ty: Ty::Struct(sid),
                    init: Expr::StructLit {
                        struct_id: sid,
                        fields: vec![(
                            "x".into(),
                            Expr::TryCatch {
                                try_blk: Box::new(Block::with_tail(
                                    vec![],
                                    Expr::BlockExpr(Box::new(Block::with_tail(
                                        vec![],
                                        Expr::SafeFloat(
                                            SafeOp::Add,
                                            PrimTy::F64,
                                            Box::new(Expr::Lit(Literal::F64("3.5".into()))),
                                            Box::new(Expr::Lit(Literal::F64("1.25".into()))),
                                        ),
                                    ))),
                                )),
                                catch_arms: vec![MatchArm {
                                    pat: Pattern::Wild,
                                    guard: None,
                                    body: Block::with_tail(
                                        vec![],
                                        Expr::Lit(Literal::F64("0.0".into())),
                                    ),
                                }],
                            },
                        )],
                        rest: None,
                    },
                }],
                Expr::Lit(Literal::U64(0)),
            ),
        };
        let prog = Program {
            seed: 11,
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
            extra_decls: vec![],
        };

        // Bug requires `@repr(C)` on `Pinned` AND `3.5f64`, nothing else!
        let out = reduce_program_with_oracle(&prog, 200, |cand| {
            let s = cand.render_for_slot(0);
            Ok(s.contains("@repr(C)") && s.contains("3.5f64"))
        })
        .unwrap();

        let p = out.program.as_ref().unwrap();
        let body_src = p.render_for_slot(0);
        // Batch attr strip fails because `@repr(C)` is required, so individual fallback strips everything else!
        assert!(p.types.structs[0].repr_c);
        assert_eq!(p.types.structs[0].align, None);
        assert!(!p.functions[0].attrs.inline);
        assert!(!p.functions[0].attrs.overflow_wrap);
        assert!(p.functions[0].requires.is_none());
        assert!(p.functions[0].ensures.is_none());
        // TryCatch -> BlockExpr -> SafeFloat -> 3.5f64!
        assert!(
            !body_src.contains("try {"),
            "TryCatch should unwrap:\n{body_src}"
        );
        assert!(
            !body_src.contains("bs_safe_fadd_f64"),
            "SafeFloat should simplify:\n{body_src}"
        );
        assert!(
            body_src.contains("x: 3.5f64"),
            "inner float should remain:\n{body_src}"
        );
    }

    #[test]
    fn zero_budget_returns_initial_with_zero_oracle_calls() {
        let initial = build_rich_program();
        let out = reduce_program_with_oracle(&initial, 0, |_| Ok(true)).unwrap();
        assert_eq!(out.stats.oracle_calls, 0);
        assert_eq!(out.stats.rounds, 0);
        assert_eq!(out.stats.original_lines, out.stats.reduced_lines);
        assert_eq!(out.program.unwrap(), initial);
    }

    #[test]
    fn reduce_metamorphic_preserves_simulated_divergence() {
        let initial = build_rich_program();

        // Simulated metamorphic transform: toggle `attrs.inline` on entry_fn if present,
        // otherwise duplicate a marker tag; fails (`None`) if `entry_fn` has no `overflow_wrap`!
        let transform = |orig: &Program| -> Option<Program> {
            let entry = orig.functions.iter().find(|f| f.name == orig.entry_fn)?;
            if !entry.attrs.overflow_wrap {
                return None;
            }
            let mut mutated = orig.clone();
            if let Some(f) = mutated
                .functions
                .iter_mut()
                .find(|f| f.name == mutated.entry_fn)
            {
                f.attrs.overflow_wrap = false;
            }
            Some(mutated)
        };

        // Simulated metamorphic divergence: original has `@overflow(wrap)` AND `1337u64`,
        // mutated does NOT have `@overflow(wrap)` AND still has `1337u64`.
        let out = reduce_metamorphic(&initial, 400, transform, |orig, mutated| {
            let s1 = orig.render_standalone();
            let s2 = mutated.render_standalone();
            Ok(s1.contains("@overflow(wrap)")
                && !s2.contains("@overflow(wrap)")
                && s1.contains("1337u64")
                && s2.contains("1337u64"))
        })
        .unwrap();

        let prog = out.program.as_ref().unwrap();
        assert!(prog.consts.is_empty());
        assert_eq!(prog.functions.len(), 1);
        assert!(prog.functions[0].attrs.overflow_wrap);
        assert!(!prog.functions[0].attrs.inline);
        assert!(prog.types.traits.is_empty());
        assert!(prog.types.impls.is_empty());
        assert!(prog.types.services.is_empty());
        assert!(prog.types.layers.is_empty());
        assert!(out.source.contains("1337u64"));
        assert!(out.stats.reduced_lines < out.stats.original_lines);
    }

    #[test]
    fn reduce_metamorphic_with_artifact_supports_two_package_split() {
        let initial = build_rich_program();

        // Artifact = (lib_source, app_source)
        let out = reduce_metamorphic_with_artifact(
            &initial,
            300,
            |prog| {
                if prog.types.structs.is_empty() {
                    return None;
                }
                let full = prog.render_standalone();
                Some((
                    format!("// lib structs: {}", prog.types.structs.len()),
                    full,
                ))
            },
            |_orig, (lib_hdr, app_src)| {
                Ok(lib_hdr.contains("lib structs: ") && app_src.contains("TriggerRec"))
            },
        )
        .unwrap();

        let prog = out.program.as_ref().unwrap();
        assert_eq!(prog.types.structs.len(), 1);
        assert_eq!(prog.types.structs[0].name, "TriggerRec");
        assert!(prog.types.enums.is_empty() || prog.types.enums.len() <= 1);
        assert!(out.stats.reduced_lines < out.stats.original_lines);
    }

    #[test]
    fn finding_matches_tolerates_line_drift_in_prop_fail_and_ir_verify() {
        assert!(finding_matches(
            &FindingKind::PropertyAssertionFailed,
            "prop_fail:vm:assertion_failed at main.blood:142",
            &FindingKind::PropertyAssertionFailed,
            "prop_fail:vm:assertion_failed at main.blood:12",
        ));
        assert!(!finding_matches(
            &FindingKind::PropertyAssertionFailed,
            "prop_fail:vm:assertion_failed at main.blood:142",
            &FindingKind::PropertyAssertionFailed,
            "prop_fail:llvm-dev:assertion_failed at main.blood:12",
        ));
        assert!(finding_matches(
            &FindingKind::InvalidLlvmIr,
            "invalid_ir:wasm32:opt failed on shard_3.ll",
            &FindingKind::InvalidLlvmIr,
            "invalid_ir:wasm32:opt failed on shard_0.ll",
        ));
        assert!(finding_matches(
            &FindingKind::BackendMismatch,
            "vm_vs_llvm-rel:value_vs_value",
            &FindingKind::BackendMismatch,
            "vm_vs_llvm-rel:value_vs_value",
        ));
        assert!(!finding_matches(
            &FindingKind::BackendMismatch,
            "vm_vs_llvm-rel:value_vs_value",
            &FindingKind::BackendMismatch,
            "vm_vs_llvm-rel:value_vs_trap",
        ));
    }
}
