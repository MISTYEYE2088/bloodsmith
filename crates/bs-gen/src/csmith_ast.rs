//! True Csmith-Grade Recursive AST Program Synthesizer for Blood.
//!
//! Architecture closely follows Csmith (Yang et al., PLDI 2011) extended for Blood's unique
//! type, ownership, effect, contract, and const-evaluation systems:
//! 1. **Random Type Graph (`TypeTable`)**: nested structs (`@repr(C)`, `@align`, defaults, arrays,
//!    tuples, `Option`, owned `str`/`Vec`), value enums (register + sret payloads), error enums,
//!    and `service` / delegating `layer` definitions.
//! 2. **Pure `const`-Eval Parity Kernel**: synthesizes a non-trivial pure function evaluated both
//!    at compile time (`pub const`) and at runtime behind `black_box`, catching const-eval vs
//!    VM/LLVM/x64 divergence.
//! 3. **Interprocedural Call Graph (DAG + Fuel-Bounded Recursion)**: multi-function DAG mixing
//!    `Borrow`, `Mut`, and `Move` params, `@inline`, `@overflow(wrap)`, `needs`, `fails`, and
//!    statically satisfied `requires`/`ensures` contracts.
//! 4. **Static-Analysis-Guided CFG & Expression Synthesis (`GenCtx`)**: deep expression trees
//!    with 100% trap-free SafeMath across all 8 integer widths + finite `f32`/`f64`, nested
//!    `if/else` (tagged with EMI IDs), fuel-bounded `while`, `for`, stateful `loop/continue`,
//!    exhaustive `match` with guards, `defer`, `provide`, `try/catch`, and Blood-safe `view str`
//!    borrows with disjoint sibling field mutation (Rule 4) + last-use loan release (Rule 3).
//! 5. **Full Live-State Checksum**: Csmith `transparent_crc`-style recursive hashing of every
//!    live local variable, field, array element, enum variant, string, and Vec into a 64-bit hash.

use crate::ctx::{FnSummary, GenConfig, GenCtx, VarState};
use bs_ast::{
    AssignOp, BinOp, Block, CallArg, CaseUnit, ConstDecl, EnumDef, EnumId, Expr, FieldDef, FnAttrs,
    FnDecl, LayerDef, LayerOp, Literal, MatchArm, Param, ParamMode, Pattern, Place, PrimTy,
    Program, SafeOp, ServiceDef, ServiceOp, Stmt, StructDef, StructId, Ty, TypeTable, UnOp,
    VariantDef, ALL_INT_TYS,
};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::collections::BTreeSet;

/// Entry point for the `csmith` campaign returning a typed `CaseUnit` carrying its full `Program` AST.
pub fn generate_csmith_ast_case(seed: u64) -> CaseUnit {
    let prog = generate_csmith_program(seed, &GenConfig::default());
    CaseUnit::from_program(prog)
}

/// Deterministically synthesize a complete typed Blood `Program` AST from `(seed, cfg)`.
pub fn generate_csmith_program(seed: u64, cfg: &GenConfig) -> Program {
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xC517_0001_9E37_79B9u64);
    let mut syn = Synthesizer::new(&mut rng, cfg.clone(), seed);
    syn.synthesize()
}

struct Synthesizer<'a> {
    rng: &'a mut ChaCha8Rng,
    cfg: GenConfig,
    seed: u64,
    tt: TypeTable,
    consts: Vec<ConstDecl>,
    const_checks: Vec<(String, Expr)>,
    functions: Vec<FnDecl>,
    summaries: Vec<FnSummary>,
    tags: BTreeSet<String>,
    err_enum_id: Option<EnumId>,
    svc_name: Option<String>,
    alt_layer_name: Option<String>,
}

impl<'a> Synthesizer<'a> {
    fn new(rng: &'a mut ChaCha8Rng, cfg: GenConfig, seed: u64) -> Self {
        Self {
            rng,
            cfg,
            seed,
            tt: TypeTable::default(),
            consts: Vec::new(),
            const_checks: Vec::new(),
            functions: Vec::new(),
            summaries: Vec::new(),
            tags: BTreeSet::new(),
            err_enum_id: None,
            svc_name: None,
            alt_layer_name: None,
        }
    }

    fn synthesize(&mut self) -> Program {
        self.tags.insert("csmith-ast".into());
        self.gen_type_table();

        // Optional pure const-eval parity kernel + pub const check.
        if self.cfg.enable_const_parity {
            self.gen_const_parity_kernel();
        }

        // Synthesize interprocedural helper DAG (leaves first, callers later).
        let n_funcs = self.rng.gen_range(self.cfg.min_funcs..=self.cfg.max_funcs);
        for i in 0..n_funcs {
            let f = self.gen_helper_fn(i);
            let sum = FnSummary {
                name: f.name.clone(),
                params: f.params.clone(),
                ret_ty: f.ret_ty.clone(),
                needs: f.needs.iter().cloned().collect(),
                fails: f.fails.iter().copied().collect(),
                is_const_eligible: f.is_const_eligible,
                has_fuel_recursion: false,
            };
            self.summaries.push(sum);
            self.functions.push(f);
        }

        // Synthesize main entry driver (`case_main`) with full live-state checksum.
        let entry = self.gen_entry_fn();
        self.functions.push(entry);

        Program {
            seed: self.seed,
            campaign: "csmith".to_string(),
            tags: self.tags.iter().cloned().collect(),
            namespace: "bsfuzz".to_string(),
            types: self.tt.clone(),
            consts: self.consts.clone(),
            functions: self.functions.clone(),
            entry_fn: "case_main".to_string(),
            const_checks: self.const_checks.clone(),
            compare_pool_in_test: false,
            emit_main: false,
            extra_decls: Vec::new(),
        }
    }

    // =========================================================================
    // Phase 1: Random Type Graph (`TypeTable`)
    // =========================================================================

    fn gen_type_table(&mut self) {
        let n_structs = self.rng.gen_range(self.cfg.min_structs..=self.cfg.max_structs);
        for i in 0..n_structs {
            // Make struct 0 always Copy & pure-int/bool (usable in const-eval & nesting),
            // struct 1 optionally include owned `str` + scalar fields (for Rule 4 disjoint view tests!),
            // later structs nest earlier structs, arrays, tuples, Options, floats, Vec.
            let is_view_carrier = i == 1 && self.cfg.enable_views;
            let force_copy = i == 0 || (!is_view_carrier && self.rng.gen_bool(0.7));
            let n_fields = if is_view_carrier {
                self.rng.gen_range(3..=4)
            } else {
                self.rng.gen_range(2..=5)
            };

            let mut fields = Vec::with_capacity(n_fields);
            let mut all_copy = true;
            let mut all_eq = true;

            if is_view_carrier {
                // Dedicated owned `str` field + Copy sibling fields for Blood Rule 3/4 view tests.
                fields.push(FieldDef {
                    name: "label".into(),
                    ty: Ty::str_ty(),
                    is_pub: true,
                    default_expr: None,
                });
                all_copy = false;
            }

            let start_idx = fields.len();
            for fi in start_idx..n_fields {
                let ty = if i == 0 {
                    // Pure Copy int/bool fields for const-eval + nesting.
                    if self.rng.gen_bool(0.8) {
                        Ty::Prim(self.pick_int_ty())
                    } else {
                        Ty::bool()
                    }
                } else {
                    self.pick_field_ty(force_copy, i)
                };
                if !ty.is_copy(&self.tt) {
                    all_copy = false;
                }
                if !self.ty_supports_eq(&ty) {
                    all_eq = false;
                }
                let default_expr = if fi > 0 && self.rng.gen_bool(0.25) && ty.is_int() {
                    Some(self.gen_literal_expr(&ty))
                } else {
                    None
                };
                fields.push(FieldDef {
                    name: format!("f{fi}"),
                    ty,
                    is_pub: true,
                    default_expr,
                });
            }

            let repr_c = all_copy && self.rng.gen_bool(0.3);
            let align = if repr_c && self.rng.gen_bool(0.35) {
                Some(*[16u32, 32u32].get(self.rng.gen_range(0..2)).unwrap())
            } else {
                None
            };
            if repr_c {
                self.tags.insert("repr-c".into());
            }
            if align.is_some() {
                self.tags.insert("aligned".into());
            }

            self.tt.add_struct(StructDef {
                type_params: vec![],
                id: 0,
                name: format!("S{i}"),
                is_pub: true,
                repr_c,
                align,
                derive_copy: all_copy,
                derive_eq: all_eq,
                derive_show: false,
                fields,
            });
        }

        // Value enums (mixing small register-passed and large >24B sret payloads).
        let n_enums = self.rng.gen_range(self.cfg.min_enums..=self.cfg.max_enums);
        for i in 0..n_enums {
            let force_copy = i == 0 || self.rng.gen_bool(0.65);
            let mut all_copy = true;
            let mut all_eq = true;
            let mut variants = Vec::new();

            // Variant 0: unit variant
            variants.push(VariantDef {
                name: "Unit".into(),
                fields: vec![],
            });
            // Variant 1: small payload
            let t1 = Ty::Prim(self.pick_int_ty());
            let t2 = if self.rng.gen_bool(0.5) {
                Ty::bool()
            } else {
                Ty::Prim(self.pick_int_ty())
            };
            variants.push(VariantDef {
                name: "Small".into(),
                fields: vec![
                    FieldDef {
                        name: "a".into(),
                        ty: t1,
                        is_pub: true,
                        default_expr: None,
                    },
                    FieldDef {
                        name: "b".into(),
                        ty: t2,
                        is_pub: true,
                        default_expr: None,
                    },
                ],
            });
            // Variant 2: wide payload (often >24B to cross ABI sret boundary!)
            let mut wide_fields = Vec::new();
            let wide_n = self.rng.gen_range(3..=5);
            for wi in 0..wide_n {
                let wt = if !force_copy && wi == 0 {
                    all_copy = false;
                    Ty::str_ty()
                } else if wi == 1 && !self.tt.structs.is_empty() && self.tt.structs[0].derive_copy {
                    Ty::Struct(0)
                } else {
                    Ty::Prim(self.pick_int_ty())
                };
                if !wt.is_copy(&self.tt) {
                    all_copy = false;
                }
                if !self.ty_supports_eq(&wt) {
                    all_eq = false;
                }
                wide_fields.push(FieldDef {
                    name: format!("w{wi}"),
                    ty: wt,
                    is_pub: true,
                    default_expr: None,
                });
            }
            variants.push(VariantDef {
                name: "Wide".into(),
                fields: wide_fields,
            });

            self.tt.add_enum(EnumDef {
                type_params: vec![],
                id: 0,
                name: format!("E{i}"),
                is_pub: true,
                is_error: false,
                derive_copy: all_copy,
                derive_eq: all_eq,
                derive_show: false,
                variants,
            });
        }

        // Error enum for `fails { ... }` / `try { ... } catch { ... }`
        if self.cfg.enable_fails {
            let wide_err = self.rng.gen_bool(0.5);
            let mut variants = vec![
                VariantDef {
                    name: "Empty".into(),
                    fields: vec![],
                },
                VariantDef {
                    name: "Code".into(),
                    fields: vec![
                        FieldDef {
                            name: "code".into(),
                            ty: Ty::Prim(PrimTy::U32),
                            is_pub: true,
                            default_expr: None,
                        },
                        FieldDef {
                            name: "tag".into(),
                            ty: Ty::Prim(PrimTy::I64),
                            is_pub: true,
                            default_expr: None,
                        },
                    ],
                },
            ];
            if wide_err {
                variants.push(VariantDef {
                    name: "Detail".into(),
                    fields: vec![
                        FieldDef {
                            name: "a".into(),
                            ty: Ty::u64(),
                            is_pub: true,
                            default_expr: None,
                        },
                        FieldDef {
                            name: "b".into(),
                            ty: Ty::u64(),
                            is_pub: true,
                            default_expr: None,
                        },
                        FieldDef {
                            name: "c".into(),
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
                });
            }
            let eid = self.tt.add_enum(EnumDef {
                type_params: vec![],
                id: 0,
                name: "FailErr".into(),
                is_pub: true,
                is_error: true,
                derive_copy: !wide_err,
                derive_eq: true,
                derive_show: false,
                variants,
            });
            self.err_enum_id = Some(eid);
            self.tags.insert("fails".into());
        }

        // Service + Default Layer + Delegating Override Layer (`needs` / `provide`)
        if self.cfg.enable_services {
            let k1 = self.rng.gen_range(1u64..100);
            let k2 = self.rng.gen_range(3u64..37);
            let k3 = self.rng.gen_range(5u64..97);
            self.tt.services.push(ServiceDef {
                name: "CalcSvc".into(),
                is_pub: true,
                default_layer: "CalcSvc.Base".into(),
                ops: vec![
                    ServiceOp {
                        name: "bias".into(),
                        params: vec![],
                        ret_ty: Ty::u64(),
                    },
                    ServiceOp {
                        name: "mix".into(),
                        params: vec![("x".into(), Ty::u64())],
                        ret_ty: Ty::u64(),
                    },
                ],
            });
            self.tt.layers.push(LayerDef {
                name: "CalcSvc.Base".into(),
                service_name: "CalcSvc".into(),
                is_pub: true,
                needs: vec![],
                delegate_rest: false,
                ops: vec![
                    LayerOp {
                        name: "bias".into(),
                        params: vec![],
                        ret_ty: Ty::u64(),
                        body: Block::with_tail(vec![], Expr::Lit(Literal::U64(k1))),
                    },
                    LayerOp {
                        name: "mix".into(),
                        params: vec![("x".into(), Ty::u64())],
                        ret_ty: Ty::u64(),
                        body: Block::with_tail(
                            vec![],
                            Expr::SafeMath(
                                SafeOp::Add,
                                PrimTy::U64,
                                Box::new(Expr::SafeMath(
                                    SafeOp::Mul,
                                    PrimTy::U64,
                                    Box::new(Expr::Place(Place::var("x"))),
                                    Box::new(Expr::Lit(Literal::U64(k2))),
                                )),
                                Box::new(Expr::Lit(Literal::U64(k1))),
                            ),
                        ),
                    },
                ],
            });
            self.tt.layers.push(LayerDef {
                name: "CalcSvc.Wrap".into(),
                service_name: "CalcSvc".into(),
                is_pub: true,
                needs: vec!["CalcSvc".into()],
                delegate_rest: true,
                ops: vec![LayerOp {
                    name: "bias".into(),
                    params: vec![],
                    ret_ty: Ty::u64(),
                    body: Block::with_tail(
                        vec![],
                        Expr::SafeMath(
                            SafeOp::Add,
                            PrimTy::U64,
                            Box::new(Expr::BuiltinCall {
                                path: "CalcSvc.bias".into(),
                                is_service: true,
                                args: vec![],
                                try_q: false,
                            }),
                            Box::new(Expr::Lit(Literal::U64(k3))),
                        ),
                    ),
                }],
            });
            self.svc_name = Some("CalcSvc".into());
            self.alt_layer_name = Some("CalcSvc.Wrap".into());
            self.tags.insert("services".into());
        }
    }

    fn ty_supports_eq(&self, ty: &Ty) -> bool {
        match ty {
            Ty::Prim(p) => !p.is_float(),
            Ty::Struct(id) => self.tt.structs.get(*id).map(|s| s.derive_eq).unwrap_or(false),
            Ty::Enum(id) => self.tt.enums.get(*id).map(|e| e.derive_eq).unwrap_or(false),
            Ty::Option(inner) | Ty::Vec(inner) | Ty::Array(inner, _) => self.ty_supports_eq(inner),
            Ty::Tuple(ts) => ts.iter().all(|t| self.ty_supports_eq(t)),
            Ty::View(_)
            | Ty::Slice(_)
            | Ty::Box(_)
            | Ty::Simd(_, _)
            | Ty::Inferred
            | Ty::GenericStruct(_, _)
            | Ty::GenericEnum(_, _)
            | Ty::Refined(_)
            | Ty::TypeParam(_)
            | Ty::FnPtr(_, _)
            | Ty::ClosureTy(_, _) => false,
        }
    }

    fn pick_int_ty(&mut self) -> PrimTy {
        ALL_INT_TYS[self.rng.gen_range(0..ALL_INT_TYS.len())]
    }

    fn pick_scalar_ty(&mut self, allow_float: bool) -> Ty {
        let roll = self.rng.gen_range(0..100);
        if allow_float && self.cfg.enable_floats && roll < 14 {
            if self.rng.gen_bool(0.5) {
                Ty::Prim(PrimTy::F32)
            } else {
                Ty::Prim(PrimTy::F64)
            }
        } else if roll < 26 {
            Ty::bool()
        } else {
            Ty::Prim(self.pick_int_ty())
        }
    }

    fn pick_field_ty(&mut self, force_copy: bool, existing_structs: usize) -> Ty {
        let roll = self.rng.gen_range(0..100);
        if roll < 45 {
            self.pick_scalar_ty(true)
        } else if roll < 60 && existing_structs > 0 {
            // Embed an earlier struct (guaranteed acyclic!)
            let candidates: Vec<StructId> = (0..existing_structs)
                .filter(|&sid| !force_copy || self.tt.structs[sid].derive_copy)
                .collect();
            if !candidates.is_empty() {
                Ty::Struct(candidates[self.rng.gen_range(0..candidates.len())])
            } else {
                Ty::Prim(self.pick_int_ty())
            }
        } else if roll < 72 {
            // Fixed-size array of scalar
            let len = self.rng.gen_range(2..=4);
            Ty::Array(Box::new(Ty::Prim(self.pick_int_ty())), len)
        } else if roll < 82 {
            // Tuple of two scalars
            Ty::Tuple(vec![
                Ty::Prim(self.pick_int_ty()),
                if self.rng.gen_bool(0.5) {
                    Ty::bool()
                } else {
                    Ty::Prim(self.pick_int_ty())
                },
            ])
        } else if roll < 92 {
            // Option<int>
            Ty::Option(Box::new(Ty::Prim(self.pick_int_ty())))
        } else if !force_copy {
            if self.rng.gen_bool(0.55) {
                Ty::str_ty()
            } else {
                Ty::Vec(Box::new(Ty::u64()))
            }
        } else {
            Ty::Prim(self.pick_int_ty())
        }
    }

    fn pick_any_copy_ty(&mut self, allow_float: bool) -> Ty {
        let roll = self.rng.gen_range(0..100);
        if roll < 55 {
            self.pick_scalar_ty(allow_float)
        } else if roll < 72 {
            let copy_structs: Vec<StructId> = self
                .tt
                .structs
                .iter()
                .filter(|s| s.derive_copy && (allow_float || self.struct_const_safe(s.id)))
                .map(|s| s.id)
                .collect();
            if !copy_structs.is_empty() {
                Ty::Struct(copy_structs[self.rng.gen_range(0..copy_structs.len())])
            } else {
                Ty::Prim(self.pick_int_ty())
            }
        } else if roll < 85 {
            let copy_enums: Vec<EnumId> = self
                .tt
                .enums
                .iter()
                .filter(|e| !e.is_error && e.derive_copy && (allow_float || self.enum_const_safe(e.id)))
                .map(|e| e.id)
                .collect();
            if !copy_enums.is_empty() {
                Ty::Enum(copy_enums[self.rng.gen_range(0..copy_enums.len())])
            } else {
                Ty::Prim(self.pick_int_ty())
            }
        } else if roll < 93 {
            Ty::Option(Box::new(Ty::Prim(self.pick_int_ty())))
        } else {
            Ty::Tuple(vec![
                Ty::Prim(self.pick_int_ty()),
                Ty::Prim(self.pick_int_ty()),
            ])
        }
    }

    fn struct_const_safe(&self, sid: StructId) -> bool {
        Ty::Struct(sid).is_const_safe(&self.tt)
    }

    fn enum_const_safe(&self, eid: EnumId) -> bool {
        Ty::Enum(eid).is_const_safe(&self.tt)
    }

    // =========================================================================
    // Phase 2: Pure `const`-Eval Parity Kernel
    // =========================================================================

    fn gen_const_parity_kernel(&mut self) {
        self.tags.insert("const-parity".into());
        let mut ctx = GenCtx::new(Ty::u64());
        ctx.in_const_fn = true;
        ctx.allow_early_return = true;

        let params = vec![
            Param {
                name: "ca".into(),
                ty: Ty::Prim(PrimTy::I64),
                mode: ParamMode::Borrow,
            },
            Param {
                name: "cb".into(),
                ty: Ty::Prim(PrimTy::U64),
                mode: ParamMode::Borrow,
            },
            Param {
                name: "cc".into(),
                ty: Ty::Prim(PrimTy::I32),
                mode: ParamMode::Borrow,
            },
        ];
        for p in &params {
            ctx.add_var(p.name.clone(), p.ty.clone(), VarState::BorrowParam);
        }

        let mut stmts = Vec::new();
        // Seed pure locals including struct 0 (always Copy & const-safe) + array + scalar accumulator.
        let acc_name = ctx.fresh_var("cacc");
        stmts.push(Stmt::Let {
            name: acc_name.clone(),
            ty: Ty::u64(),
            init: Expr::Lit(Literal::U64(self.rng.gen_range(1..10000))),
        });
        ctx.add_var(acc_name.clone(), Ty::u64(), VarState::LiveOwned);

        if !self.tt.structs.is_empty() && self.struct_const_safe(0) {
            let sname = ctx.fresh_var("cs");
            let init = self.gen_expr(&mut ctx, &Ty::Struct(0), 2);
            stmts.push(Stmt::Let {
                name: sname.clone(),
                ty: Ty::Struct(0),
                init,
            });
            ctx.add_var(sname, Ty::Struct(0), VarState::LiveOwned);
        }

        let blk = self.gen_block(&mut ctx, 1, 3, 5);
        stmts.extend(blk.stmts);

        // Checksum all live locals in the const kernel.
        self.emit_live_checksum(&mut ctx, &acc_name, &mut stmts);
        let body = Block::with_tail(stmts, Expr::Place(Place::var(&acc_name)));

        let fn_name = "const_kernel".to_string();
        self.functions.push(FnDecl {
            type_params: vec![],
            name: fn_name.clone(),
            is_pub: false,
            attrs: FnAttrs {
                inline: false,
                overflow_wrap: self.rng.gen_bool(0.4),
            },
            params: params.clone(),
            ret_ty: Ty::u64(),
            return_origins: vec![],
            needs: vec![],
            fails: vec![],
            requires: None,
            ensures: None,
            body,
            is_const_eligible: true,
        });
        self.summaries.push(FnSummary {
            name: fn_name.clone(),
            params,
            ret_ty: Ty::u64(),
            needs: BTreeSet::new(),
            fails: BTreeSet::new(),
            is_const_eligible: true,
            has_fuel_recursion: false,
        });

        let a_val: i64 = self.rng.gen_range(-500..=500);
        let b_val: u64 = self.rng.gen_range(1..=1000);
        let c_val: i32 = self.rng.gen_range(-200..=200);

        let const_name = "CONST_PARITY".to_string();
        self.consts.push(ConstDecl {
            name: const_name.clone(),
            is_pub: false,
            ty: Ty::u64(),
            value: Expr::UserCall {
                callee: fn_name.clone(),
                args: vec![
                    CallArg::borrow(Expr::Lit(Literal::I64(a_val))),
                    CallArg::borrow(Expr::Lit(Literal::U64(b_val))),
                    CallArg::borrow(Expr::Lit(Literal::I32(c_val))),
                ],
                try_q: false,
            },
        });
        // Runtime call goes through black_box so LLVM cannot constant-fold away the parity check!
        let rt_call = Expr::UserCall {
            callee: fn_name,
            args: vec![
                CallArg::borrow(Expr::BlackBox(
                    PrimTy::I64,
                    Box::new(Expr::Lit(Literal::I64(a_val))),
                )),
                CallArg::borrow(Expr::BlackBox(
                    PrimTy::U64,
                    Box::new(Expr::Lit(Literal::U64(b_val))),
                )),
                CallArg::borrow(Expr::BlackBox(
                    PrimTy::I32,
                    Box::new(Expr::Lit(Literal::I32(c_val))),
                )),
            ],
            try_q: false,
        };
        self.const_checks.push((const_name, rt_call));
    }

    // =========================================================================
    // Phase 3: Interprocedural Helper Function Synthesis (DAG + Fuel Recursion)
    // =========================================================================

    fn gen_helper_fn(&mut self, idx: usize) -> FnDecl {
        let name = format!("f_{idx}");
        let use_service = self.svc_name.is_some() && self.rng.gen_bool(0.45);
        let use_fails = self.err_enum_id.is_some() && self.rng.gen_bool(0.45);
        let is_recursive = self.cfg.enable_recursion && idx >= 1 && self.rng.gen_bool(0.25);

        let ret_ty = if self.rng.gen_bool(0.75) {
            self.pick_any_copy_ty(true)
        } else {
            // Also return owned structs or non-Copy enums across function boundaries!
            if !self.tt.structs.is_empty() && self.rng.gen_bool(0.6) {
                Ty::Struct(self.rng.gen_range(0..self.tt.structs.len()))
            } else {
                Ty::Prim(self.pick_int_ty())
            }
        };

        let mut ctx = GenCtx::new(ret_ty.clone());
        ctx.funcs = self.summaries.clone();
        if use_service {
            if let Some(ref s) = self.svc_name {
                ctx.active_services.insert(s.clone());
            }
        }
        if use_fails {
            if let Some(eid) = self.err_enum_id {
                ctx.active_fails.insert(eid);
            }
        }

        let mut params = Vec::new();
        let fuel_param_name = if is_recursive {
            let fnm = "fuel".to_string();
            params.push(Param {
                name: fnm.clone(),
                ty: Ty::u64(),
                mode: ParamMode::Borrow,
            });
            ctx.add_var(fnm.clone(), Ty::u64(), VarState::BorrowParam);
            self.tags.insert("recursion".into());
            Some(fnm)
        } else {
            None
        };

        let n_extra = self
            .rng
            .gen_range(1..=self.cfg.max_params.saturating_sub(params.len()).max(1));
        for pi in 0..n_extra {
            let pname = format!("p{pi}");
            let (ty, mode) = self.pick_param_ty_and_mode();
            let state = match mode {
                ParamMode::Borrow => VarState::BorrowParam,
                ParamMode::Mut => VarState::MutParam,
                ParamMode::Move => VarState::LiveOwned,
            };
            ctx.add_var(pname.clone(), ty.clone(), state);
            params.push(Param {
                name: pname,
                ty,
                mode,
            });
        }

        // Optional statically satisfied `requires` contract on a Copy scalar borrow param.
        let requires = if self.cfg.enable_contracts && !is_recursive && self.rng.gen_bool(0.25) {
            params.first().and_then(|p| match p.ty {
                Ty::Prim(PrimTy::U64) => {
                    self.tags.insert("contracts".into());
                    Some(Expr::Binary(
                        BinOp::Ge,
                        Box::new(Expr::Place(Place::var(&p.name))),
                        Box::new(Expr::Lit(Literal::U64(0))),
                    ))
                }
                Ty::Prim(PrimTy::I64) => {
                    self.tags.insert("contracts".into());
                    Some(Expr::Binary(
                        BinOp::LogOr,
                        Box::new(Expr::Binary(
                            BinOp::Ge,
                            Box::new(Expr::Place(Place::var(&p.name))),
                            Box::new(Expr::Lit(Literal::I64(0))),
                        )),
                        Box::new(Expr::Binary(
                            BinOp::Lt,
                            Box::new(Expr::Place(Place::var(&p.name))),
                            Box::new(Expr::Lit(Literal::I64(0))),
                        )),
                    ))
                }
                _ => None,
            })
        } else {
            None
        };
        let ensures = if self.cfg.enable_contracts && ret_ty == Ty::u64() && self.rng.gen_bool(0.25)
        {
            self.tags.insert("contracts".into());
            Some((
                "r".to_string(),
                Expr::Binary(
                    BinOp::Ge,
                    Box::new(Expr::Place(Place::var("r"))),
                    Box::new(Expr::Lit(Literal::U64(0))),
                ),
            ))
        } else {
            None
        };

        let mut stmts = Vec::new();

        // If recursive, emit guaranteed-terminating fuel guard first!
        if let Some(ref fvar) = fuel_param_name {
            let base_ret = self.gen_expr(&mut ctx, &ret_ty, 2);
            stmts.push(Stmt::If {
                emi_id: None,
                cond: Expr::Binary(
                    BinOp::Eq,
                    Box::new(Expr::Place(Place::var(fvar))),
                    Box::new(Expr::Lit(Literal::U64(0))),
                ),
                then_blk: Block::from_stmts(vec![Stmt::Return(Some(base_ret))]),
                else_blk: None,
            });
        }

        // Introduce 2..3 typed local variables so expressions & mutations have rich state.
        let n_locals = self.rng.gen_range(2..=3);
        for _ in 0..n_locals {
            let lty = self.pick_any_copy_ty(true);
            let lname = ctx.fresh_var("loc");
            let init = self.gen_expr(&mut ctx, &lty, 2);
            stmts.push(Stmt::Let {
                name: lname.clone(),
                ty: lty.clone(),
                init,
            });
            ctx.add_var(lname, lty, VarState::LiveOwned);
        }

        // Generate nested CFG statements inside the helper.
        let body_blk = self.gen_block(
            &mut ctx,
            1,
            self.cfg.min_stmts_per_block,
            self.cfg.max_stmts_per_block,
        );
        stmts.extend(body_blk.stmts);

        // If recursive, perform one fuel-decremented self-call when all params can be safely supplied.
        if let Some(ref fvar) = fuel_param_name {
            if let Some(rec_args) = self.build_recursive_args(&mut ctx, fvar, &params) {
                let rec_var = ctx.fresh_var("rec");
                let call = Expr::UserCall {
                    callee: name.clone(),
                    args: rec_args,
                    try_q: use_fails,
                };
                stmts.push(Stmt::Let {
                    name: rec_var.clone(),
                    ty: ret_ty.clone(),
                    init: call,
                });
                ctx.add_var(rec_var, ret_ty.clone(), VarState::LiveOwned);
            }
        }

        // Final return value of exact type `ret_ty`.
        let tail = self.gen_expr(&mut ctx, &ret_ty, 2);
        let needs: Vec<String> = ctx.active_services.iter().cloned().collect();
        let fails: Vec<EnumId> = ctx.active_fails.iter().copied().collect();
        let is_const_eligible =
            needs.is_empty() && fails.is_empty() && !is_recursive && ret_ty.is_const_safe(&self.tt)
                && params
                    .iter()
                    .all(|p| p.mode == ParamMode::Borrow && p.ty.is_const_safe(&self.tt));

        FnDecl {
            type_params: vec![],
            name,
            is_pub: false,
            attrs: FnAttrs {
                inline: !is_recursive && self.rng.gen_bool(0.35),
                overflow_wrap: self.rng.gen_bool(0.3),
            },
            params,
            ret_ty,
            return_origins: vec![],
            needs,
            fails,
            requires,
            ensures,
            body: Block::with_tail(stmts, tail),
            is_const_eligible,
        }
    }

    fn pick_param_ty_and_mode(&mut self) -> (Ty, ParamMode) {
        let roll = self.rng.gen_range(0..100);
        if roll < 38 {
            // Mutable Copy scalar or Copy struct (interprocedural state mutation!)
            let ty = self.pick_any_copy_ty(true);
            (ty, ParamMode::Mut)
        } else if roll < 75 {
            // Borrowed Copy scalar / struct / enum
            let ty = self.pick_any_copy_ty(true);
            (ty, ParamMode::Borrow)
        } else if roll < 90 {
            // Borrowed owned `str` or non-Copy struct
            let non_copy_structs: Vec<StructId> = self
                .tt
                .structs
                .iter()
                .filter(|s| !s.derive_copy)
                .map(|s| s.id)
                .collect();
            if !non_copy_structs.is_empty() && self.rng.gen_bool(0.6) {
                (
                    Ty::Struct(non_copy_structs[self.rng.gen_range(0..non_copy_structs.len())]),
                    ParamMode::Borrow,
                )
            } else {
                (Ty::str_ty(), ParamMode::Borrow)
            }
        } else {
            // Owned `move` parameter (exercises ownership transfer across ABI!)
            (Ty::str_ty(), ParamMode::Move)
        }
    }

    fn build_recursive_args(
        &mut self,
        ctx: &mut GenCtx,
        fuel_var: &str,
        params: &[Param],
    ) -> Option<Vec<CallArg>> {
        let mut args = Vec::with_capacity(params.len());
        let saved_locks = ctx.locked_roots.clone();
        for p in params {
            if p.name == fuel_var {
                args.push(CallArg::borrow(Expr::SafeMath(
                    SafeOp::Sub,
                    PrimTy::U64,
                    Box::new(Expr::Place(Place::var(fuel_var))),
                    Box::new(Expr::Lit(Literal::U64(1))),
                )));
                continue;
            }
            match p.mode {
                ParamMode::Borrow => {
                    let e = self.gen_expr(ctx, &p.ty, 1);
                    args.push(CallArg::borrow(e));
                }
                ParamMode::Mut => {
                    let muts = ctx.mutable_places_of_type(&p.ty, &self.tt);
                    let chosen = muts
                        .into_iter()
                        .find(|pl| !ctx.locked_roots.contains(pl.root_var()));
                    if let Some(pl) = chosen {
                        ctx.locked_roots.insert(pl.root_var().to_string());
                        args.push(CallArg::by_mut(Expr::Place(pl)));
                    } else {
                        ctx.locked_roots = saved_locks;
                        return None;
                    }
                }
                ParamMode::Move => {
                    let e = self.gen_fresh_owned_expr(ctx, &p.ty, 1);
                    args.push(CallArg::by_move(e));
                }
            }
        }
        ctx.locked_roots = saved_locks;
        Some(args)
    }

    // =========================================================================
    // Phase 4: Entry Driver (`case_main`) + Full Live-State Checksum
    // =========================================================================

    fn gen_entry_fn(&mut self) -> FnDecl {
        let mut ctx = GenCtx::new(Ty::u64());
        ctx.funcs = self.summaries.clone();
        ctx.allow_early_return = false; // Always reach the final checksum!
        if let Some(ref svc) = self.svc_name {
            ctx.active_services.insert(svc.clone());
        }

        let mut stmts = Vec::new();
        let acc_name = "bs_acc".to_string();
        stmts.push(Stmt::Let {
            name: acc_name.clone(),
            ty: Ty::u64(),
            init: Expr::Lit(Literal::U64(self.seed ^ 0x9E37_79B9_7F4A_7C15u64)),
        });
        ctx.add_var(acc_name.clone(), Ty::u64(), VarState::LiveOwned);

        // Instantiate one live variable for EVERY user-defined struct and value enum!
        for sid in 0..self.tt.structs.len() {
            let vname = ctx.fresh_var("st");
            let ty = Ty::Struct(sid);
            let init = self.gen_fresh_owned_expr(&mut ctx, &ty, 2);
            stmts.push(Stmt::Let {
                name: vname.clone(),
                ty: ty.clone(),
                init,
            });
            ctx.add_var(vname, ty, VarState::LiveOwned);
        }
        for eid in 0..self.tt.enums.len() {
            if self.tt.enums[eid].is_error {
                continue;
            }
            let vname = ctx.fresh_var("en");
            let ty = Ty::Enum(eid);
            let init = self.gen_fresh_owned_expr(&mut ctx, &ty, 2);
            stmts.push(Stmt::Let {
                name: vname.clone(),
                ty: ty.clone(),
                init,
            });
            ctx.add_var(vname, ty, VarState::LiveOwned);
        }

        // Instantiate a representative mix of integer widths, floats, fixed array, Option, Vec, str.
        for &p in &[PrimTy::I8, PrimTy::I16, PrimTy::I32, PrimTy::I64, PrimTy::U8, PrimTy::U32, PrimTy::U64] {
            let vname = ctx.fresh_var("n");
            let ty = Ty::Prim(p);
            let init = self.gen_literal_expr(&ty);
            stmts.push(Stmt::Let {
                name: vname.clone(),
                ty: ty.clone(),
                init,
            });
            ctx.add_var(vname, ty, VarState::LiveOwned);
        }
        if self.cfg.enable_floats {
            for &fp in &[PrimTy::F32, PrimTy::F64] {
                let vname = ctx.fresh_var("fl");
                let ty = Ty::Prim(fp);
                let init = self.gen_literal_expr(&ty);
                stmts.push(Stmt::Let {
                    name: vname.clone(),
                    ty: ty.clone(),
                    init,
                });
                ctx.add_var(vname, ty, VarState::LiveOwned);
            }
        }
        let arr_ty = Ty::Array(Box::new(Ty::Prim(PrimTy::I32)), 4);
        let arr_name = ctx.fresh_var("arr");
        let arr_init = self.gen_fresh_owned_expr(&mut ctx, &arr_ty, 1);
        stmts.push(Stmt::Let {
            name: arr_name.clone(),
            ty: arr_ty.clone(),
            init: arr_init,
        });
        ctx.add_var(arr_name, arr_ty, VarState::LiveOwned);

        let vec_ty = Ty::Vec(Box::new(Ty::u64()));
        let vec_name = ctx.fresh_var("vec");
        let vec_init = self.gen_fresh_owned_expr(&mut ctx, &vec_ty, 1);
        stmts.push(Stmt::Let {
            name: vec_name.clone(),
            ty: vec_ty.clone(),
            init: vec_init,
        });
        ctx.add_var(vec_name, vec_ty, VarState::LiveOwned);

        // Explicitly exercise Blood ownership Rules 3 & 4 (`view str` + disjoint sibling field write + loan release).
        if self.cfg.enable_views {
            self.emit_disjoint_view_exercise(&mut ctx, &acc_name, &mut stmts);
        }

        // Synthesize main body statements (calling the generated helper DAG, nested CFG, provide, defer, etc.).
        let body_blk = self.gen_block(&mut ctx, 0, 5, 9);
        stmts.extend(body_blk.stmts);

        // Optionally wrap an extra round of helper calls inside `provide { CalcSvc.Wrap }`.
        if let Some(ref alt_layer) = self.alt_layer_name.clone() {
            ctx.push_scope();
            let saved_barrier = ctx.move_barrier_depth;
            ctx.move_barrier_depth = ctx.scope_depth();
            let prov_blk = self.gen_block(&mut ctx, 1, 2, 4);
            ctx.move_barrier_depth = saved_barrier;
            ctx.pop_scope();
            stmts.push(Stmt::Provide {
                layer: alt_layer.clone(),
                body: prov_blk,
            });
        }

        // Full Csmith-style recursive live-state checksum across EVERY live variable!
        self.emit_live_checksum(&mut ctx, &acc_name, &mut stmts);

        let needs: Vec<String> = ctx.active_services.iter().cloned().collect();
        // Wrap in `provide { CalcSvc.Base }` so `case_main` has zero external `needs` requirements!
        let final_body = if let Some(ref _svc) = self.svc_name {
            let inner_ret = ctx.fresh_var("res");
            let mut outer_stmts = vec![Stmt::Let {
                name: inner_ret.clone(),
                ty: Ty::u64(),
                init: Expr::Lit(Literal::U64(0)),
            }];
            stmts.push(Stmt::Assign {
                place: Place::var(&inner_ret),
                op: AssignOp::Assign,
                value: Expr::Place(Place::var(&acc_name)),
            });
            outer_stmts.push(Stmt::Provide {
                layer: "CalcSvc.Base".into(),
                body: Block::from_stmts(stmts),
            });
            Block::with_tail(outer_stmts, Expr::Place(Place::var(&inner_ret)))
        } else {
            let _ = needs;
            Block::with_tail(stmts, Expr::Place(Place::var(&acc_name)))
        };

        FnDecl {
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
            body: final_body,
            is_const_eligible: false,
        }
    }

    /// Synthesize a guaranteed-valid Blood Rules 3 & 4 sequence:
    /// create a `view str` into `st.label`, mutate disjoint sibling field `st.f1`, consume the view,
    /// and after the view's last use mutate `st.label` itself!
    fn emit_disjoint_view_exercise(&mut self, ctx: &mut GenCtx, acc_name: &str, out: &mut Vec<Stmt>) {
        // Locate a live struct variable with `label: str` and a Copy int sibling field.
        let candidate = ctx.all_vars().into_iter().find_map(|v| {
            if !matches!(v.state, VarState::LiveOwned) {
                return None;
            }
            if let Ty::Struct(sid) = v.ty {
                let sd = &self.tt.structs[sid];
                let has_label = sd.fields.iter().any(|f| f.name == "label" && f.ty == Ty::str_ty());
                let sibling = sd
                    .fields
                    .iter()
                    .find(|f| f.name != "label" && f.ty.prim_int().is_some())
                    .map(|f| (f.name.clone(), f.ty.prim_int().unwrap()));
                if has_label {
                    return sibling.map(|(fname, p)| (v.name.clone(), fname, p));
                }
            }
            None
        });

        let Some((st_var, sib_field, sib_prim)) = candidate else {
            return;
        };
        self.tags.insert("disjoint-view".into());

        // Enter sub-scope for the view loan.
        ctx.push_scope();
        let vw_name = ctx.fresh_var("vw");
        let label_place = Place::var(&st_var).field("label");
        let sib_place = Place::var(&st_var).field(&sib_field);

        // `bs_heap_str(...)` is always pure ASCII >= 40 bytes, so `[2u64..14u64]` is always valid UTF-8!
        let mut inner = Vec::new();
        inner.push(Stmt::Let {
            name: vw_name.clone(),
            ty: Ty::View(Box::new(Ty::str_ty())),
            init: Expr::StrSliceView {
                base: Box::new(Expr::Place(label_place.clone())),
                lo: Box::new(Expr::Lit(Literal::U64(2))),
                hi: Box::new(Expr::Lit(Literal::U64(14))),
            },
        });
        ctx.add_var(
            vw_name.clone(),
            Ty::View(Box::new(Ty::str_ty())),
            VarState::LiveView {
                origins: vec![label_place.clone()],
            },
        );

        // Sanity assert inside our own generator: sibling IS mutable, label is NOT!
        debug_assert!(ctx.can_mutate_place(&sib_place));
        debug_assert!(!ctx.can_mutate_place(&label_place));

        // Mutate disjoint sibling field while `vw` is live (Blood Rule 4!).
        let delta = self.gen_literal_expr(&Ty::Prim(sib_prim));
        inner.push(Stmt::Assign {
            place: sib_place,
            op: AssignOp::Assign,
            value: Expr::SafeMath(
                SafeOp::Add,
                sib_prim,
                Box::new(Expr::Place(Place::var(&st_var).field(&sib_field))),
                Box::new(delta),
            ),
        });

        // Final use of `vw` (hashes every byte of the view!).
        inner.push(Stmt::Assign {
            place: Place::var(acc_name),
            op: AssignOp::Assign,
            value: Expr::HashMix(
                Box::new(Expr::Place(Place::var(acc_name))),
                Box::new(Expr::BuiltinCall {
                    path: "bs_hash_view".into(),
                    is_service: false,
                    args: vec![CallArg::borrow(Expr::Place(Place::var(&vw_name)))],
                    try_q: false,
                }),
            ),
        });
        ctx.pop_scope();

        // Execute view block via `if true { ... }`? Even cleaner: direct statements in scope,
        // and Blood's NLL Rule 3 releases `vw` right after `bs_hash_view(vw)`!
        out.extend(inner);

        // Now mutate `st.label` AFTER `vw`'s last use (exercises Rule 3 NLL loan end!).
        out.push(Stmt::Expr(Expr::MethodCall {
            receiver: Box::new(Expr::Place(label_place)),
            method: "push".into(),
            args: vec![CallArg::borrow(Expr::Lit(Literal::Str("-ok".into())))],
            try_q: false,
        }));
    }

    // =========================================================================
    // Recursive CFG Statement Synthesis (`gen_block` / `gen_stmt`)
    // =========================================================================

    fn gen_block(&mut self, ctx: &mut GenCtx, depth: usize, min_s: usize, max_s: usize) -> Block {
        let n = self.rng.gen_range(min_s..=max_s);
        let mut stmts = Vec::with_capacity(n);
        for _ in 0..n {
            if let Some(st) = self.gen_stmt(ctx, depth) {
                stmts.push(st);
            }
        }
        Block::from_stmts(stmts)
    }

    fn gen_stmt(&mut self, ctx: &mut GenCtx, depth: usize) -> Option<Stmt> {
        let can_nest = depth < self.cfg.max_cfg_depth;
        let roll = self.rng.gen_range(0..100);

        if roll < 26 {
            // Mutate an existing live mutable scalar / struct-field / array element!
            self.gen_mutation_stmt(ctx)
        } else if roll < 40 {
            // Introduce a new typed local variable (with deep expression RHS).
            self.gen_let_stmt(ctx)
        } else if roll < 54 && !ctx.funcs.is_empty() {
            // Interprocedural function call statement (mutating args and/or binding result).
            self.gen_call_stmt(ctx)
        } else if can_nest && roll < 67 {
            // Nested `if / else` tagged with EMI branch probe ID!
            self.gen_if_stmt(ctx, depth)
        } else if can_nest && roll < 76 {
            // Fuel-bounded `while` loop or `for i in 0u64..k` loop.
            if self.rng.gen_bool(0.5) {
                self.gen_while_stmt(ctx, depth)
            } else {
                self.gen_for_stmt(ctx, depth)
            }
        } else if can_nest && roll < 84 {
            // Exhaustive `match` on enum, Option, or integer (with guards!).
            self.gen_match_stmt(ctx, depth)
        } else if can_nest && roll < 90 && !ctx.in_const_fn {
            // Stateful Blood `loop (i: u64 = 0u64, acc: i64 = ...) { ... continue(...) }`!
            self.gen_stateful_loop_stmt(ctx)
        } else if can_nest && roll < 95 && self.cfg.enable_defer && !ctx.in_defer && !ctx.in_const_fn {
            // `defer { ... }` modifying a live unlocked scalar variable!
            self.gen_defer_stmt(ctx, depth)
        } else if can_nest && !ctx.in_defer && !ctx.in_const_fn && !ctx.active_fails.is_empty() && self.rng.gen_bool(0.45) {
            // Conditional deterministic `fail Err...` inside a `fails` helper!
            self.gen_conditional_fail_stmt(ctx)
        } else {
            self.gen_mutation_stmt(ctx)
        }
    }

    fn gen_mutation_stmt(&mut self, ctx: &mut GenCtx) -> Option<Stmt> {
        // Collect all mutable scalar/array/Vec targets.
        let mut int_targets = Vec::new();
        for &p in ALL_INT_TYS {
            for pl in ctx.mutable_places_of_type(&Ty::Prim(p), &self.tt) {
                int_targets.push((pl, p));
            }
        }
        // Also check mutable fixed arrays `[int; N]` for indexed element writes!
        let array_targets: Vec<(Place, PrimTy, usize)> = ctx
            .all_vars()
            .into_iter()
            .filter_map(|v| {
                if !ctx.can_mutate_place(&Place::var(&v.name)) {
                    return None;
                }
                if let Ty::Array(ref inner, len) = v.ty {
                    if let Some(p) = inner.prim_int() {
                        return Some((Place::var(&v.name), p, len));
                    }
                }
                None
            })
            .collect();

        if !array_targets.is_empty() && self.rng.gen_bool(0.22) {
            let (arr_pl, elem_p, len) =
                array_targets[self.rng.gen_range(0..array_targets.len())].clone();
            let raw_idx = self.gen_expr(ctx, &Ty::u64(), 1);
            let safe_idx = Expr::SafeIdx {
                idx: Box::new(raw_idx),
                len,
            };
            let val = self.gen_expr(ctx, &Ty::Prim(elem_p), 2);
            ctx.note_write(arr_pl.root_var());
            return Some(Stmt::Assign {
                place: arr_pl.index(safe_idx),
                op: AssignOp::Assign,
                value: val,
            });
        }

        // Also occasionally push to a live mutable `Vec<u64>` (bounded to keep memory small).
        if !ctx.in_const_fn && self.rng.gen_bool(0.12) {
            let vec_targets: Vec<String> = ctx
                .all_vars()
                .into_iter()
                .filter(|v| {
                    v.ty == Ty::Vec(Box::new(Ty::u64()))
                        && ctx.can_mutate_place(&Place::var(&v.name))
                })
                .map(|v| v.name.clone())
                .collect();
            if !vec_targets.is_empty() {
                let vn = vec_targets[self.rng.gen_range(0..vec_targets.len())].clone();
                let elem = self.gen_expr(ctx, &Ty::u64(), 2);
                ctx.note_write(&vn);
                // Guard push by `v.len() < 16u64` so loops never explode memory!
                return Some(Stmt::If {
                    emi_id: None,
                    cond: Expr::Binary(
                        BinOp::Lt,
                        Box::new(Expr::MethodCall {
                            receiver: Box::new(Expr::Place(Place::var(&vn))),
                            method: "len".into(),
                            args: vec![],
                            try_q: false,
                        }),
                        Box::new(Expr::Lit(Literal::U64(16))),
                    ),
                    then_blk: Block::from_stmts(vec![Stmt::Expr(Expr::MethodCall {
                        receiver: Box::new(Expr::Place(Place::var(&vn))),
                        method: "push".into(),
                        args: vec![CallArg::borrow(elem)],
                        try_q: false,
                    })]),
                    else_blk: None,
                });
            }
        }

        if int_targets.is_empty() {
            return None;
        }
        let (place, prim) = int_targets[self.rng.gen_range(0..int_targets.len())].clone();
        let rhs = self.gen_expr(ctx, &Ty::Prim(prim), self.cfg.max_expr_depth.min(3));
        ctx.note_write(place.root_var());
        // Use bitwise compound assign or SafeMath assign (never raw `+=` which could trap overflow!).
        let roll = self.rng.gen_range(0..4);
        match roll {
            0 => Some(Stmt::Assign {
                place,
                op: AssignOp::BitXorAssign,
                value: rhs,
            }),
            1 => Some(Stmt::Assign {
                place: place.clone(),
                op: AssignOp::Assign,
                value: Expr::SafeMath(
                    SafeOp::Add,
                    prim,
                    Box::new(Expr::Place(place)),
                    Box::new(rhs),
                ),
            }),
            _ => Some(Stmt::Assign {
                place,
                op: AssignOp::Assign,
                value: rhs,
            }),
        }
    }

    fn gen_let_stmt(&mut self, ctx: &mut GenCtx) -> Option<Stmt> {
        let ty = if ctx.in_const_fn {
            self.pick_any_copy_ty(false)
        } else {
            self.pick_any_copy_ty(true)
        };
        let init = self.gen_expr(ctx, &ty, self.cfg.max_expr_depth.min(3));
        let name = ctx.fresh_var("t");
        ctx.add_var(name.clone(), ty.clone(), VarState::LiveOwned);
        Some(Stmt::Let { name, ty, init })
    }

    fn gen_call_stmt(&mut self, ctx: &mut GenCtx) -> Option<Stmt> {
        let eligible: Vec<FnSummary> = ctx
            .funcs
            .iter()
            .filter(|f| ctx.can_call_fn(f, true))
            .cloned()
            .collect();
        if eligible.is_empty() {
            return None;
        }
        let target = eligible[self.rng.gen_range(0..eligible.len())].clone();
        let call_expr = self.build_call_expr(ctx, &target)?;

        let needs_catch = !target.fails.is_empty() && !target.fails.is_subset(&ctx.active_fails);
        let final_expr = if needs_catch {
            let eid = *target.fails.iter().next()?;
            let arms = self.gen_catch_arms(ctx, eid, &target.ret_ty);
            Expr::TryCatch {
                try_blk: Box::new(Block::with_tail(vec![], call_expr)),
                catch_arms: arms,
            }
        } else {
            call_expr
        };

        let name = ctx.fresh_var("r");
        ctx.add_var(name.clone(), target.ret_ty.clone(), VarState::LiveOwned);
        Some(Stmt::Let {
            name,
            ty: target.ret_ty,
            init: final_expr,
        })
    }

    fn build_call_expr(&mut self, ctx: &mut GenCtx, f: &FnSummary) -> Option<Expr> {
        let saved_locks = ctx.locked_roots.clone();
        let mut args = Vec::with_capacity(f.params.len());
        for p in &f.params {
            if p.name == "fuel" && p.ty == Ty::u64() {
                args.push(CallArg::borrow(Expr::Lit(Literal::U64(
                    self.rng.gen_range(1..=3),
                ))));
                continue;
            }
            match p.mode {
                ParamMode::Borrow => {
                    let e = self.gen_expr(ctx, &p.ty, 2);
                    // Lock root if it's a Place so a later `mut` arg won't alias it (Rule 7)!
                    if let Expr::Place(ref pl) = e {
                        ctx.locked_roots.insert(pl.root_var().to_string());
                    }
                    args.push(CallArg::borrow(e));
                }
                ParamMode::Mut => {
                    let muts = ctx.mutable_places_of_type(&p.ty, &self.tt);
                    let candidates: Vec<Place> = muts
                        .into_iter()
                        .filter(|pl| !ctx.locked_roots.contains(pl.root_var()))
                        .collect();
                    if candidates.is_empty() {
                        ctx.locked_roots = saved_locks;
                        return None;
                    }
                    let pl = candidates[self.rng.gen_range(0..candidates.len())].clone();
                    ctx.locked_roots.insert(pl.root_var().to_string());
                    ctx.note_write(pl.root_var());
                    args.push(CallArg::by_mut(Expr::Place(pl)));
                }
                ParamMode::Move => {
                    // Always pass a fresh owned value so caller locals stay intact and non-moved!
                    let e = self.gen_fresh_owned_expr(ctx, &p.ty, 1);
                    args.push(CallArg::by_move(e));
                }
            }
        }
        ctx.locked_roots = saved_locks;
        Some(Expr::UserCall {
            callee: f.name.clone(),
            args,
            try_q: !f.fails.is_empty(),
        })
    }

    fn gen_catch_arms(&mut self, ctx: &mut GenCtx, eid: EnumId, ret_ty: &Ty) -> Vec<MatchArm> {
        let variants = self.tt.enums[eid].variants.clone();
        let mut arms = Vec::with_capacity(variants.len());
        for v in variants {
            ctx.push_scope();
            let mut bindings = Vec::new();
            for f in &v.fields {
                let bname = ctx.fresh_var("ef");
                ctx.add_var(bname.clone(), f.ty.clone(), VarState::ReadOnlyLocal);
                bindings.push((f.name.clone(), bname));
            }
            let val = self.gen_expr(ctx, ret_ty, 1);
            ctx.pop_scope();
            arms.push(MatchArm {
                pat: Pattern::EnumVariant {
                    enum_id: eid,
                    variant: v.name,
                    bindings,
                },
                guard: None,
                body: Block::with_tail(vec![], val),
            });
        }
        arms
    }

    fn gen_if_stmt(&mut self, ctx: &mut GenCtx, depth: usize) -> Option<Stmt> {
        let cond = self.gen_expr(ctx, &Ty::bool(), 2);
        let emi_id = if self.cfg.enable_emi_ids && !ctx.in_const_fn && !ctx.in_defer {
            Some(ctx.fresh_emi_id())
        } else {
            None
        };

        let saved_barrier = ctx.move_barrier_depth;
        ctx.push_scope();
        ctx.move_barrier_depth = ctx.scope_depth();
        let then_blk = self.gen_block(ctx, depth + 1, 1, 3);
        ctx.pop_scope();

        let else_blk = if self.rng.gen_bool(0.75) {
            ctx.push_scope();
            ctx.move_barrier_depth = ctx.scope_depth();
            let eb = self.gen_block(ctx, depth + 1, 1, 3);
            ctx.pop_scope();
            Some(eb)
        } else {
            None
        };
        ctx.move_barrier_depth = saved_barrier;

        Some(Stmt::If {
            emi_id,
            cond,
            then_blk,
            else_blk,
        })
    }

    fn gen_while_stmt(&mut self, ctx: &mut GenCtx, depth: usize) -> Option<Stmt> {
        let fuel_var = ctx.fresh_var("wf");
        let max_iters = self.rng.gen_range(2..=self.cfg.max_loop_iters);
        let cond = self.gen_expr(ctx, &Ty::bool(), 2);

        let saved_barrier = ctx.move_barrier_depth;
        ctx.loop_depth += 1;
        ctx.push_scope();
        ctx.move_barrier_depth = ctx.scope_depth();
        let mut body = self.gen_block(ctx, depth + 1, 1, 3);
        // Optional conditional early break!
        if self.rng.gen_bool(0.35) {
            let bcond = self.gen_expr(ctx, &Ty::bool(), 1);
            body.stmts.push(Stmt::If {
                emi_id: None,
                cond: bcond,
                then_blk: Block::from_stmts(vec![Stmt::Break(None)]),
                else_blk: None,
            });
        }
        ctx.pop_scope();
        ctx.loop_depth -= 1;
        ctx.move_barrier_depth = saved_barrier;

        Some(Stmt::While {
            fuel_var,
            max_iters,
            cond,
            body,
        })
    }

    fn gen_for_stmt(&mut self, ctx: &mut GenCtx, depth: usize) -> Option<Stmt> {
        let var = ctx.fresh_var("fi");
        let start = self.rng.gen_range(0u64..=2);
        let end = start + self.rng.gen_range(2..=self.cfg.max_loop_iters);
        let inclusive = self.rng.gen_bool(0.4);

        let saved_barrier = ctx.move_barrier_depth;
        ctx.loop_depth += 1;
        ctx.push_scope();
        ctx.move_barrier_depth = ctx.scope_depth();
        ctx.add_var(var.clone(), Ty::u64(), VarState::ReadOnlyLocal);
        let body = self.gen_block(ctx, depth + 1, 1, 3);
        ctx.pop_scope();
        ctx.loop_depth -= 1;
        ctx.move_barrier_depth = saved_barrier;

        Some(Stmt::ForRange {
            var,
            start: Expr::Lit(Literal::U64(start)),
            end: Expr::Lit(Literal::U64(end)),
            inclusive,
            body,
        })
    }

    fn gen_stateful_loop_stmt(&mut self, ctx: &mut GenCtx) -> Option<Stmt> {
        self.tags.insert("stateful-loop".into());
        let ivar = ctx.fresh_var("li");
        let avar = ctx.fresh_var("la");
        let out_var = ctx.fresh_var("lres");
        let limit = self.rng.gen_range(3u64..=self.cfg.max_loop_iters + 1);
        let init_a = self.gen_expr(ctx, &Ty::u64(), 1);

        // `let lres: u64 = { let out = 0u64; loop (li: u64 = 0u64, la: u64 = init) { if li >= limit { out = la; break }; continue(li + 1u64, bs_mix(la, li)) }; out }`
        // Even cleaner: Blood's `loop` breaks with a value directly as a statement target!
        let mut loop_stmts = Vec::new();
        loop_stmts.push(Stmt::If {
            emi_id: None,
            cond: Expr::Binary(
                BinOp::Ge,
                Box::new(Expr::Place(Place::var(&ivar))),
                Box::new(Expr::Lit(Literal::U64(limit))),
            ),
            then_blk: Block::from_stmts(vec![
                Stmt::Assign {
                    place: Place::var(&out_var),
                    op: AssignOp::Assign,
                    value: Expr::Place(Place::var(&avar)),
                },
                Stmt::Break(None),
            ]),
            else_blk: None,
        });
        let next_i = Expr::SafeMath(
            SafeOp::Add,
            PrimTy::U64,
            Box::new(Expr::Place(Place::var(&ivar))),
            Box::new(Expr::Lit(Literal::U64(1))),
        );
        let next_a = Expr::HashMix(
            Box::new(Expr::Place(Place::var(&avar))),
            Box::new(Expr::SafeMath(
                SafeOp::Add,
                PrimTy::U64,
                Box::new(Expr::Place(Place::var(&ivar))),
                Box::new(Expr::Lit(Literal::U64(self.rng.gen_range(1..97)))),
            )),
        );
        loop_stmts.push(Stmt::Continue(vec![next_i, next_a]));

        let blk = Block::with_tail(
            vec![
                Stmt::Let {
                    name: out_var.clone(),
                    ty: Ty::u64(),
                    init: Expr::Lit(Literal::U64(0)),
                },
                Stmt::Loop {
                    inits: vec![
                        (ivar, Ty::u64(), Expr::Lit(Literal::U64(0))),
                        (avar, Ty::u64(), init_a),
                    ],
                    body: Block::from_stmts(loop_stmts),
                },
            ],
            Expr::Place(Place::var(&out_var)),
        );

        let res_var = ctx.fresh_var("loop_out");
        ctx.add_var(res_var.clone(), Ty::u64(), VarState::LiveOwned);
        Some(Stmt::Let {
            name: res_var,
            ty: Ty::u64(),
            init: Expr::BlockExpr(Box::new(blk)),
        })
    }

    fn gen_match_stmt(&mut self, ctx: &mut GenCtx, depth: usize) -> Option<Stmt> {
        // Prefer matching a live value enum if one is in scope!
        let enum_vars: Vec<(String, EnumId)> = ctx
            .all_vars()
            .into_iter()
            .filter_map(|v| {
                if matches!(v.state, VarState::Moved) {
                    return None;
                }
                if let Ty::Enum(eid) = v.ty {
                    if !self.tt.enums[eid].is_error {
                        return Some((v.name.clone(), eid));
                    }
                }
                None
            })
            .collect();

        let saved_barrier = ctx.move_barrier_depth;
        if !enum_vars.is_empty() && self.rng.gen_bool(0.65) {
            let (ev, eid) = enum_vars[self.rng.gen_range(0..enum_vars.len())].clone();
            ctx.note_read(&ev);
            let variants = self.tt.enums[eid].variants.clone();
            let mut arms = Vec::with_capacity(variants.len());
            for v in variants {
                ctx.push_scope();
                ctx.move_barrier_depth = ctx.scope_depth();
                let mut bindings = Vec::new();
                for f in &v.fields {
                    let bn = ctx.fresh_var("mv");
                    ctx.add_var(bn.clone(), f.ty.clone(), VarState::ReadOnlyLocal);
                    bindings.push((f.name.clone(), bn));
                }
                let body = self.gen_block(ctx, depth + 1, 1, 2);
                ctx.pop_scope();
                arms.push(MatchArm {
                    pat: Pattern::EnumVariant {
                        enum_id: eid,
                        variant: v.name,
                        bindings,
                    },
                    guard: None,
                    body,
                });
            }
            ctx.move_barrier_depth = saved_barrier;
            return Some(Stmt::Match {
                scrutinee: Expr::Place(Place::var(ev)),
                arms,
            });
        }

        // Otherwise match an integer modulo 4 with Or-pattern + Guard + Wildcard!
        let raw = self.gen_expr(ctx, &Ty::Prim(PrimTy::I32), 2);
        let scrut = Expr::Binary(
            BinOp::BitAnd,
            Box::new(raw),
            Box::new(Expr::Lit(Literal::I32(3))),
        );
        let mut arms = Vec::new();
        // Arm 0: `0i32 | 1i32 => ...`
        ctx.push_scope();
        ctx.move_barrier_depth = ctx.scope_depth();
        let b0 = self.gen_block(ctx, depth + 1, 1, 2);
        ctx.pop_scope();
        arms.push(MatchArm {
            pat: Pattern::Or(vec![
                Pattern::IntLit(0, PrimTy::I32),
                Pattern::IntLit(1, PrimTy::I32),
            ]),
            guard: None,
            body: b0,
        });
        // Arm 1: `k if k > 1i32 => ...`
        let guard_var = ctx.fresh_var("mk");
        ctx.push_scope();
        ctx.move_barrier_depth = ctx.scope_depth();
        ctx.add_var(
            guard_var.clone(),
            Ty::Prim(PrimTy::I32),
            VarState::ReadOnlyLocal,
        );
        let b1 = self.gen_block(ctx, depth + 1, 1, 2);
        ctx.pop_scope();
        arms.push(MatchArm {
            pat: Pattern::Ident(guard_var.clone()),
            guard: Some(Expr::Binary(
                BinOp::Gt,
                Box::new(Expr::Place(Place::var(guard_var))),
                Box::new(Expr::Lit(Literal::I32(1))),
            )),
            body: b1,
        });
        // Arm 2: `_ => ...`
        ctx.push_scope();
        ctx.move_barrier_depth = ctx.scope_depth();
        let b2 = self.gen_block(ctx, depth + 1, 1, 2);
        ctx.pop_scope();
        arms.push(MatchArm {
            pat: Pattern::Wild,
            guard: None,
            body: b2,
        });
        ctx.move_barrier_depth = saved_barrier;

        Some(Stmt::Match {
            scrutinee: scrut,
            arms,
        })
    }

    fn gen_defer_stmt(&mut self, ctx: &mut GenCtx, depth: usize) -> Option<Stmt> {
        self.tags.insert("defer".into());
        let saved_defer = ctx.in_defer;
        let saved_ret = ctx.allow_early_return;
        let saved_barrier = ctx.move_barrier_depth;
        ctx.in_defer = true;
        ctx.allow_early_return = false;
        ctx.push_scope();
        ctx.move_barrier_depth = ctx.scope_depth();
        let body = self.gen_block(ctx, (depth + 1).max(self.cfg.max_cfg_depth), 1, 2);
        ctx.pop_scope();
        ctx.in_defer = saved_defer;
        ctx.allow_early_return = saved_ret;
        ctx.move_barrier_depth = saved_barrier;
        if body.stmts.is_empty() {
            return None;
        }
        Some(Stmt::Defer { body })
    }

    fn gen_conditional_fail_stmt(&mut self, ctx: &mut GenCtx) -> Option<Stmt> {
        let eid = *ctx.active_fails.iter().next()?;
        let cond = self.gen_expr(ctx, &Ty::bool(), 2);
        let err_val = self.gen_enum_lit(ctx, eid, 1);
        Some(Stmt::If {
            emi_id: None,
            cond,
            then_blk: Block::from_stmts(vec![Stmt::Fail(err_val)]),
            else_blk: None,
        })
    }

    // =========================================================================
    // Deep Recursive Typed Expression Synthesis (`gen_expr`)
    // =========================================================================

    fn gen_expr(&mut self, ctx: &mut GenCtx, ty: &Ty, depth: usize) -> Expr {
        // Leaf fallback at depth 0 (or with leaf probability).
        if depth == 0 || self.rng.gen_bool(0.28) {
            // Try reading a live variable/field of matching Copy type!
            if ty.is_copy(&self.tt) {
                let places = ctx.readable_places_of_type(ty, &self.tt);
                if !places.is_empty() && self.rng.gen_bool(0.68) {
                    let pl = places[self.rng.gen_range(0..places.len())].clone();
                    ctx.note_read(pl.root_var());
                    return Expr::Place(pl);
                }
            }
            return self.gen_fresh_owned_expr(ctx, ty, 0);
        }

        match ty {
            Ty::Prim(p) if p.is_int() => self.gen_int_expr(ctx, *p, depth),
            Ty::Prim(p) if p.is_float() => self.gen_float_expr(ctx, *p, depth),
            Ty::Prim(PrimTy::Bool) => self.gen_bool_expr(ctx, depth),
            Ty::Prim(PrimTy::Str) => self.gen_str_expr(ctx, depth),
            Ty::Prim(PrimTy::Unit) => Expr::Lit(Literal::Unit),
            Ty::Prim(_) => self.gen_literal_expr(ty),
            Ty::Struct(sid) => self.gen_struct_expr(ctx, *sid, depth),
            Ty::Enum(eid) => self.gen_enum_lit(ctx, *eid, depth),
            Ty::Tuple(elems) => {
                let xs = elems
                    .iter()
                    .map(|et| self.gen_expr(ctx, et, depth - 1))
                    .collect();
                Expr::TupleLit(xs)
            }
            Ty::Array(inner, len) => {
                let xs = (0..*len)
                    .map(|_| self.gen_expr(ctx, inner, depth - 1))
                    .collect();
                Expr::ArrayLit(xs)
            }
            Ty::Option(inner) => {
                if self.rng.gen_bool(0.7) {
                    Expr::OptionSome(Box::new(self.gen_expr(ctx, inner, depth - 1)))
                } else {
                    Expr::OptionNone((**inner).clone())
                }
            }
            Ty::Vec(inner) => {
                let n = self.rng.gen_range(1..=3);
                let xs = (0..n)
                    .map(|_| self.gen_expr(ctx, inner, depth - 1))
                    .collect();
                Expr::VecLit {
                    elem_ty: (**inner).clone(),
                    elems: xs,
                }
            }
            Ty::View(_)
            | Ty::Slice(_)
            | Ty::Box(_)
            | Ty::Simd(_, _)
            | Ty::Inferred
            | Ty::GenericStruct(_, _)
            | Ty::GenericEnum(_, _)
            | Ty::Refined(_)
            | Ty::TypeParam(_)
            | Ty::FnPtr(_, _)
            | Ty::ClosureTy(_, _) => {
                self.gen_fresh_owned_expr(ctx, ty, 0)
            }
        }
    }

    fn gen_fresh_owned_expr(&mut self, ctx: &mut GenCtx, ty: &Ty, depth: usize) -> Expr {
        match ty {
            Ty::Prim(PrimTy::Str) => {
                let tag = self.rng.gen_range(1u64..10000);
                Expr::BuiltinCall {
                    path: "bs_heap_str".into(),
                    is_service: false,
                    args: vec![CallArg::borrow(Expr::Lit(Literal::U64(tag)))],
                    try_q: false,
                }
            }
            Ty::Prim(_) => self.gen_literal_expr(ty),
            Ty::Struct(sid) => {
                let fields_def = self.tt.structs[*sid].fields.clone();
                let mut fields = Vec::with_capacity(fields_def.len());
                for f in fields_def {
                    let v = if depth > 0 {
                        self.gen_fresh_owned_expr(ctx, &f.ty, depth - 1)
                    } else {
                        self.gen_fresh_owned_expr(ctx, &f.ty, 0)
                    };
                    fields.push((f.name, v));
                }
                Expr::StructLit {
                    struct_id: *sid,
                    fields,
                    rest: None,
                }
            }
            Ty::Enum(eid) => self.gen_enum_lit(ctx, *eid, depth),
            Ty::Tuple(elems) => Expr::TupleLit(
                elems
                    .iter()
                    .map(|t| self.gen_fresh_owned_expr(ctx, t, depth.saturating_sub(1)))
                    .collect(),
            ),
            Ty::Array(inner, len) => Expr::ArrayLit(
                (0..*len)
                    .map(|_| self.gen_fresh_owned_expr(ctx, inner, depth.saturating_sub(1)))
                    .collect(),
            ),
            Ty::Option(inner) => {
                if self.rng.gen_bool(0.75) {
                    Expr::OptionSome(Box::new(self.gen_fresh_owned_expr(
                        ctx,
                        inner,
                        depth.saturating_sub(1),
                    )))
                } else {
                    Expr::OptionNone((**inner).clone())
                }
            }
            Ty::Vec(inner) => {
                let n = self.rng.gen_range(2..=4);
                Expr::VecLit {
                    elem_ty: (**inner).clone(),
                    elems: (0..n)
                        .map(|_| self.gen_fresh_owned_expr(ctx, inner, depth.saturating_sub(1)))
                        .collect(),
                }
            }
            Ty::View(_)
            | Ty::Slice(_)
            | Ty::Box(_)
            | Ty::Simd(_, _)
            | Ty::Inferred
            | Ty::GenericStruct(_, _)
            | Ty::GenericEnum(_, _)
            | Ty::Refined(_)
            | Ty::TypeParam(_)
            | Ty::FnPtr(_, _)
            | Ty::ClosureTy(_, _) => Expr::Lit(Literal::U64(0)),
        }
    }

    fn gen_int_expr(&mut self, ctx: &mut GenCtx, p: PrimTy, depth: usize) -> Expr {
        let roll = self.rng.gen_range(0..100);
        if roll < 42 {
            // SafeMath binary operation (add, sub, mul, div, rem, shl, shr) — 100% trap-free!
            let op = match self.rng.gen_range(0..7) {
                0 => SafeOp::Add,
                1 => SafeOp::Sub,
                2 => SafeOp::Mul,
                3 => SafeOp::Div,
                4 => SafeOp::Rem,
                5 => SafeOp::Shl,
                _ => SafeOp::Shr,
            };
            let lhs = self.gen_expr(ctx, &Ty::Prim(p), depth - 1);
            let rhs = self.gen_expr(ctx, &Ty::Prim(p), depth - 1);
            Expr::SafeMath(op, p, Box::new(lhs), Box::new(rhs))
        } else if roll < 58 {
            // Bitwise binary op (&, |, ^)
            let op = match self.rng.gen_range(0..3) {
                0 => BinOp::BitAnd,
                1 => BinOp::BitOr,
                _ => BinOp::BitXor,
            };
            let lhs = self.gen_expr(ctx, &Ty::Prim(p), depth - 1);
            let rhs = self.gen_expr(ctx, &Ty::Prim(p), depth - 1);
            Expr::Binary(op, Box::new(lhs), Box::new(rhs))
        } else if roll < 68 {
            // Unary SafeNeg or BitNot
            let inner = self.gen_expr(ctx, &Ty::Prim(p), depth - 1);
            let uop = if self.rng.gen_bool(0.5) {
                UnOp::SafeNeg(p)
            } else {
                UnOp::BitNot
            };
            Expr::Unary(uop, Box::new(inner))
        } else if roll < 78 {
            // Cross-width cast from a strictly different int type (Blood forbids identity `.to_T()` on `T`).
            let others: Vec<PrimTy> = ALL_INT_TYS.iter().copied().filter(|&x| x != p).collect();
            let src_p = others[self.rng.gen_range(0..others.len())];
            let inner = self.gen_expr(ctx, &Ty::Prim(src_p), depth - 1);
            Expr::Cast {
                expr: Box::new(inner),
                target: p,
            }
        } else if roll < 86 {
            // Conditional expression `if cond { a } else { b }`
            let cond = self.gen_expr(ctx, &Ty::bool(), depth - 1);
            let a = self.gen_expr(ctx, &Ty::Prim(p), depth - 1);
            let b = self.gen_expr(ctx, &Ty::Prim(p), depth - 1);
            Expr::IfExpr {
                cond: Box::new(cond),
                then_expr: Box::new(a),
                else_expr: Box::new(b),
            }
        } else if roll < 92 {
            // Coalesce `opt ?? fallback` if an `Option<p>` is in scope!
            let opts = ctx.readable_places_of_type(&Ty::Option(Box::new(Ty::Prim(p))), &self.tt);
            if !opts.is_empty() {
                let opl = opts[self.rng.gen_range(0..opts.len())].clone();
                ctx.note_read(opl.root_var());
                let fb = self.gen_expr(ctx, &Ty::Prim(p), depth - 1);
                Expr::Coalesce {
                    lhs: Box::new(Expr::Place(opl)),
                    rhs: Box::new(fb),
                }
            } else {
                self.gen_literal_expr(&Ty::Prim(p))
            }
        } else if p == PrimTy::U64 && !ctx.in_const_fn && ctx.active_services.contains("CalcSvc") {
            // Service call (`CalcSvc.bias()` or `CalcSvc.mix(...)`)!
            if self.rng.gen_bool(0.4) {
                Expr::BuiltinCall {
                    path: "CalcSvc.bias".into(),
                    is_service: true,
                    args: vec![],
                    try_q: false,
                }
            } else {
                let arg = self.gen_expr(ctx, &Ty::u64(), depth - 1);
                Expr::BuiltinCall {
                    path: "CalcSvc.mix".into(),
                    is_service: true,
                    args: vec![CallArg::borrow(arg)],
                    try_q: false,
                }
            }
        } else if p == PrimTy::U64 && !self.consts.is_empty() && !ctx.in_const_fn {
            // Reference a `const` item in runtime arithmetic!
            Expr::ConstRef(self.consts[0].name.clone())
        } else {
            // Safe indexed read from a live fixed array `[p; N]` if available!
            let arr_hit = ctx.all_vars().into_iter().find_map(|v| {
                if matches!(v.state, VarState::Moved) {
                    return None;
                }
                if let Ty::Array(ref inner, len) = v.ty {
                    if **inner == Ty::Prim(p) {
                        return Some((v.name.clone(), len));
                    }
                }
                None
            });
            if let Some((aname, len)) = arr_hit {
                ctx.note_read(&aname);
                let idx = self.gen_expr(ctx, &Ty::u64(), depth - 1);
                Expr::Place(Place::var(aname).index(Expr::SafeIdx {
                    idx: Box::new(idx),
                    len,
                }))
            } else {
                self.gen_literal_expr(&Ty::Prim(p))
            }
        }
    }

    fn gen_float_expr(&mut self, ctx: &mut GenCtx, p: PrimTy, depth: usize) -> Expr {
        let roll = self.rng.gen_range(0..100);
        if roll < 55 {
            let op = match self.rng.gen_range(0..4) {
                0 => SafeOp::Add,
                1 => SafeOp::Sub,
                2 => SafeOp::Mul,
                _ => SafeOp::Div,
            };
            let lhs = self.gen_expr(ctx, &Ty::Prim(p), depth - 1);
            let rhs = self.gen_expr(ctx, &Ty::Prim(p), depth - 1);
            Expr::SafeFloat(op, p, Box::new(lhs), Box::new(rhs))
        } else if roll < 75 {
            let inner = self.gen_expr(ctx, &Ty::Prim(p), depth - 1);
            Expr::Unary(UnOp::FloatNeg, Box::new(inner))
        } else if roll < 88 {
            // Safe small-int to float conversion!
            let src = self.gen_expr(ctx, &Ty::Prim(PrimTy::I16), depth - 1);
            Expr::Cast {
                expr: Box::new(src),
                target: p,
            }
        } else {
            self.gen_literal_expr(&Ty::Prim(p))
        }
    }

    fn gen_bool_expr(&mut self, ctx: &mut GenCtx, depth: usize) -> Expr {
        let roll = self.rng.gen_range(0..100);
        if roll < 55 {
            // Comparison on a random integer width!
            let p = self.pick_int_ty();
            let lhs = self.gen_expr(ctx, &Ty::Prim(p), depth - 1);
            let rhs = self.gen_expr(ctx, &Ty::Prim(p), depth - 1);
            let op = match self.rng.gen_range(0..6) {
                0 => BinOp::Eq,
                1 => BinOp::Ne,
                2 => BinOp::Lt,
                3 => BinOp::Le,
                4 => BinOp::Gt,
                _ => BinOp::Ge,
            };
            Expr::Binary(op, Box::new(lhs), Box::new(rhs))
        } else if roll < 80 {
            let lhs = self.gen_expr(ctx, &Ty::bool(), depth - 1);
            let rhs = self.gen_expr(ctx, &Ty::bool(), depth - 1);
            let op = if self.rng.gen_bool(0.5) {
                BinOp::LogAnd
            } else {
                BinOp::LogOr
            };
            Expr::Binary(op, Box::new(lhs), Box::new(rhs))
        } else {
            let inner = self.gen_expr(ctx, &Ty::bool(), depth - 1);
            Expr::Unary(UnOp::Not, Box::new(inner))
        }
    }

    fn gen_str_expr(&mut self, _ctx: &mut GenCtx, _depth: usize) -> Expr {
        let tag = self.rng.gen_range(1u64..10000);
        Expr::BuiltinCall {
            path: "bs_heap_str".into(),
            is_service: false,
            args: vec![CallArg::borrow(Expr::Lit(Literal::U64(tag)))],
            try_q: false,
        }
    }

    fn gen_struct_expr(&mut self, ctx: &mut GenCtx, sid: StructId, depth: usize) -> Expr {
        let sd = self.tt.structs[sid].clone();
        // If Copy struct and a live base exists, occasionally emit struct-update syntax `S { f0: e, ..base }`!
        if sd.derive_copy && self.rng.gen_bool(0.35) {
            let bases = ctx.readable_places_of_type(&Ty::Struct(sid), &self.tt);
            if !bases.is_empty() && !sd.fields.is_empty() {
                let base = bases[self.rng.gen_range(0..bases.len())].clone();
                ctx.note_read(base.root_var());
                let f = &sd.fields[self.rng.gen_range(0..sd.fields.len())];
                let val = self.gen_expr(ctx, &f.ty, depth - 1);
                return Expr::StructLit {
                    struct_id: sid,
                    fields: vec![(f.name.clone(), val)],
                    rest: Some(Box::new(Expr::Place(base))),
                };
            }
        }
        let mut fields = Vec::with_capacity(sd.fields.len());
        for f in &sd.fields {
            // Occasionally omit a field that has a declared default value!
            if f.default_expr.is_some() && self.rng.gen_bool(0.35) {
                continue;
            }
            let val = if f.ty.is_copy(&self.tt) {
                self.gen_expr(ctx, &f.ty, depth.saturating_sub(1))
            } else {
                self.gen_fresh_owned_expr(ctx, &f.ty, depth.saturating_sub(1))
            };
            fields.push((f.name.clone(), val));
        }
        Expr::StructLit {
            struct_id: sid,
            fields,
            rest: None,
        }
    }

    fn gen_enum_lit(&mut self, ctx: &mut GenCtx, eid: EnumId, depth: usize) -> Expr {
        let variants = self.tt.enums[eid].variants.clone();
        let v = &variants[self.rng.gen_range(0..variants.len())];
        let mut fields = Vec::with_capacity(v.fields.len());
        for f in &v.fields {
            let val = if f.ty.is_copy(&self.tt) {
                self.gen_expr(ctx, &f.ty, depth.saturating_sub(1))
            } else {
                self.gen_fresh_owned_expr(ctx, &f.ty, depth.saturating_sub(1))
            };
            fields.push((f.name.clone(), val));
        }
        Expr::EnumLit {
            enum_id: eid,
            variant: v.name.clone(),
            fields,
        }
    }

    fn gen_literal_expr(&mut self, ty: &Ty) -> Expr {
        match ty {
            Ty::Prim(PrimTy::I8) => {
                let v = if self.rng.gen_bool(0.3) {
                    [i8::MIN, -1, 0, 1, 7, i8::MAX][self.rng.gen_range(0..6)]
                } else {
                    self.rng.gen_range(-60i8..=60)
                };
                Expr::Lit(Literal::I8(v))
            }
            Ty::Prim(PrimTy::I16) => {
                let v = if self.rng.gen_bool(0.3) {
                    [i16::MIN, -1, 0, 1, 15, i16::MAX][self.rng.gen_range(0..6)]
                } else {
                    self.rng.gen_range(-500i16..=500)
                };
                Expr::Lit(Literal::I16(v))
            }
            Ty::Prim(PrimTy::I32) => {
                let v = if self.rng.gen_bool(0.3) {
                    [i32::MIN, -1, 0, 1, 31, i32::MAX][self.rng.gen_range(0..6)]
                } else {
                    self.rng.gen_range(-5000i32..=5000)
                };
                Expr::Lit(Literal::I32(v))
            }
            Ty::Prim(PrimTy::I64) => {
                let v = if self.rng.gen_bool(0.3) {
                    [i64::MIN, -1, 0, 1, 63, i64::MAX][self.rng.gen_range(0..6)]
                } else {
                    self.rng.gen_range(-50000i64..=50000)
                };
                Expr::Lit(Literal::I64(v))
            }
            Ty::Prim(PrimTy::U8) => {
                let v = if self.rng.gen_bool(0.3) {
                    [0u8, 1, 7, 128, u8::MAX][self.rng.gen_range(0..5)]
                } else {
                    self.rng.gen_range(0u8..=200)
                };
                Expr::Lit(Literal::U8(v))
            }
            Ty::Prim(PrimTy::U16) => {
                let v = if self.rng.gen_bool(0.3) {
                    [0u16, 1, 15, 32768, u16::MAX][self.rng.gen_range(0..5)]
                } else {
                    self.rng.gen_range(0u16..=4000)
                };
                Expr::Lit(Literal::U16(v))
            }
            Ty::Prim(PrimTy::U32) => {
                let v = if self.rng.gen_bool(0.3) {
                    [0u32, 1, 31, 0x8000_0000, u32::MAX][self.rng.gen_range(0..5)]
                } else {
                    self.rng.gen_range(0u32..=50000)
                };
                Expr::Lit(Literal::U32(v))
            }
            Ty::Prim(PrimTy::U64) => {
                let v = if self.rng.gen_bool(0.3) {
                    [0u64, 1, 63, 1u64 << 63, u64::MAX][self.rng.gen_range(0..5)]
                } else {
                    self.rng.gen_range(0u64..=100000)
                };
                Expr::Lit(Literal::U64(v))
            }
            Ty::Prim(PrimTy::F32) => {
                let choices = ["-12.5", "-0.5", "0.0", "0.25", "1.5", "42.75", "1024.0"];
                Expr::Lit(Literal::F32(
                    choices[self.rng.gen_range(0..choices.len())].to_string(),
                ))
            }
            Ty::Prim(PrimTy::F64) => {
                let choices = ["-123.25", "-0.125", "0.0", "0.5", "3.25", "100.5", "8192.0"];
                Expr::Lit(Literal::F64(
                    choices[self.rng.gen_range(0..choices.len())].to_string(),
                ))
            }
            Ty::Prim(PrimTy::Bool) => Expr::Lit(Literal::Bool(self.rng.gen_bool(0.5))),
            Ty::Prim(PrimTy::Str) => Expr::Lit(Literal::Str("lit".into())),
            Ty::Prim(PrimTy::Unit) => Expr::Lit(Literal::Unit),
            _ => Expr::Lit(Literal::U64(0)),
        }
    }

    // =========================================================================
    // Phase 5: Csmith-Style Full Live-State Checksum (`transparent_crc`)
    // =========================================================================

    fn emit_live_checksum(&mut self, ctx: &mut GenCtx, acc_name: &str, out: &mut Vec<Stmt>) {
        let live: Vec<(String, Ty)> = ctx
            .all_vars()
            .into_iter()
            .filter(|v| {
                v.name != acc_name
                    && !matches!(v.state, VarState::Moved | VarState::LiveView { .. })
            })
            .map(|v| (v.name.clone(), v.ty.clone()))
            .collect();

        for (vname, vty) in live {
            self.emit_hash_place(ctx, acc_name, &Place::var(vname), &vty, out);
        }
    }

    fn emit_hash_place(
        &mut self,
        ctx: &mut GenCtx,
        acc_name: &str,
        place: &Place,
        ty: &Ty,
        out: &mut Vec<Stmt>,
    ) {
        let mix_val = |v_expr: Expr| Stmt::Assign {
            place: Place::var(acc_name),
            op: AssignOp::Assign,
            value: Expr::HashMix(Box::new(Expr::Place(Place::var(acc_name))), Box::new(v_expr)),
        };

        match ty {
            Ty::Prim(p) if p.is_int() => {
                let as_u64 = if *p == PrimTy::U64 {
                    Expr::Place(place.clone())
                } else {
                    Expr::Cast {
                        expr: Box::new(Expr::Place(place.clone())),
                        target: PrimTy::U64,
                    }
                };
                out.push(mix_val(as_u64));
            }
            Ty::Prim(PrimTy::Bool) => {
                out.push(mix_val(Expr::IfExpr {
                    cond: Box::new(Expr::Place(place.clone())),
                    then_expr: Box::new(Expr::Lit(Literal::U64(1))),
                    else_expr: Box::new(Expr::Lit(Literal::U64(0))),
                }));
            }
            Ty::Prim(PrimTy::F32) => {
                out.push(mix_val(Expr::BuiltinCall {
                    path: "bs_hash_f32".into(),
                    is_service: false,
                    args: vec![CallArg::borrow(Expr::Place(place.clone()))],
                    try_q: false,
                }));
            }
            Ty::Prim(PrimTy::F64) => {
                out.push(mix_val(Expr::BuiltinCall {
                    path: "bs_hash_f64".into(),
                    is_service: false,
                    args: vec![CallArg::borrow(Expr::Place(place.clone()))],
                    try_q: false,
                }));
            }
            Ty::Prim(PrimTy::Str) => {
                out.push(mix_val(Expr::BuiltinCall {
                    path: "bs_hash_str".into(),
                    is_service: false,
                    args: vec![CallArg::borrow(Expr::Place(place.clone()))],
                    try_q: false,
                }));
            }
            Ty::Prim(PrimTy::Unit) => {}
            Ty::Struct(sid) => {
                let fields = self.tt.structs[*sid].fields.clone();
                for f in fields {
                    self.emit_hash_place(ctx, acc_name, &place.clone().field(f.name), &f.ty, out);
                }
            }
            Ty::Tuple(elems) => {
                for (i, et) in elems.iter().enumerate() {
                    self.emit_hash_place(ctx, acc_name, &place.clone().tuple_idx(i), et, out);
                }
            }
            Ty::Array(inner, len) => {
                for i in 0..*len {
                    self.emit_hash_place(
                        ctx,
                        acc_name,
                        &place.clone().index(Expr::Lit(Literal::U64(i as u64))),
                        inner,
                        out,
                    );
                }
            }
            Ty::Option(inner) => {
                let bv = ctx.fresh_var("ov");
                let mut some_stmts = Vec::new();
                self.emit_hash_place(ctx, acc_name, &Place::var(&bv), inner, &mut some_stmts);
                out.push(Stmt::Match {
                    scrutinee: Expr::Place(place.clone()),
                    arms: vec![
                        MatchArm {
                            pat: Pattern::OptionSome(bv),
                            guard: None,
                            body: Block::from_stmts(some_stmts),
                        },
                        MatchArm {
                            pat: Pattern::OptionNone,
                            guard: None,
                            body: Block::from_stmts(vec![mix_val(Expr::Lit(Literal::U64(
                                0x5A5Au64,
                            )))]),
                        },
                    ],
                });
            }
            Ty::Enum(eid) => {
                let variants = self.tt.enums[*eid].variants.clone();
                let mut arms = Vec::with_capacity(variants.len());
                for (vi, v) in variants.into_iter().enumerate() {
                    let mut bindings = Vec::new();
                    let mut body_stmts = vec![mix_val(Expr::Lit(Literal::U64(
                        (vi as u64 + 1).wrapping_mul(0x10001u64),
                    )))];
                    for f in &v.fields {
                        let bn = ctx.fresh_var("ev");
                        bindings.push((f.name.clone(), bn.clone()));
                        self.emit_hash_place(ctx, acc_name, &Place::var(bn), &f.ty, &mut body_stmts);
                    }
                    arms.push(MatchArm {
                        pat: Pattern::EnumVariant {
                            enum_id: *eid,
                            variant: v.name,
                            bindings,
                        },
                        guard: None,
                        body: Block::from_stmts(body_stmts),
                    });
                }
                out.push(Stmt::Match {
                    scrutinee: Expr::Place(place.clone()),
                    arms,
                });
            }
            Ty::Vec(inner) if **inner == Ty::u64() => {
                out.push(mix_val(Expr::BuiltinCall {
                    path: "bs_hash_u64s".into(),
                    is_service: false,
                    args: vec![CallArg::borrow(Expr::MethodCall {
                        receiver: Box::new(Expr::Place(place.clone())),
                        method: "view_of".into(),
                        args: vec![],
                        try_q: false,
                    })],
                    try_q: false,
                }));
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_rich_deterministic_programs() {
        let p1 = generate_csmith_program(42, &GenConfig::default());
        let p2 = generate_csmith_program(42, &GenConfig::default());
        assert_eq!(p1, p2);
        let st = p1.stats();
        assert!(st.structs >= 2);
        assert!(st.functions >= 4);
        assert!(st.stmts >= 20);
        assert!(st.safe_math_ops >= 5);
        let rendered = p1.render_standalone();
        assert!(rendered.contains("fn case_0() -> u64"));
        assert!(rendered.contains("CONST_PARITY"));
    }
}
