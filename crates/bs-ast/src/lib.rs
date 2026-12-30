//! Strongly-typed Blood AST, SafeMath runtime prelude, Pretty-Printer, Metrics, and Batch Assembly.

pub mod ast;
pub mod printer;
pub mod safe_math;
pub mod stats;
pub mod types;

pub use ast::{
    AssignOp, BinOp, Block, CallArg, ConstDecl, Expr, FnAttrs, FnDecl, Literal, MatchArm,
    MultiFileScenario, MultiFileStep, Param, ParamMode, Pattern, Place, Program, SafeOp, Stmt,
    UnOp,
};
pub use safe_math::render_safe_math_prelude;
pub use stats::AstStats;
pub use types::{
    EnumDef, EnumId, FieldDef, ImplDef, ImplMethodDef, LayerDef, LayerOp, PrimTy, RefinedDef,
    RefinedId, ServiceDef, ServiceOp, StructDef, StructId, TraitDef, TraitId, TraitMethodDef, Ty,
    TypeTable, VariantDef, ALL_INT_TYS, FLOAT_TYS, SIGNED_INT_TYS, UNSIGNED_INT_TYS,
};

use serde::{Deserialize, Serialize};

/// A single self-contained test case that can be rendered standalone or packed into a batch.
///
/// Modern Csmith-grade campaigns populate `program: Some(Program)` so the full typed AST is
/// preserved for pretty-printing, EMI mutation, AST-aware reduction (`bs-reduce`), and metrics.
/// Legacy template campaigns continue to work via `(decls, case_sig, stmts, ret_expr, test_body)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaseUnit {
    pub seed: u64,
    pub campaign: String,
    pub tags: Vec<String>,
    /// Optional full typed Blood AST (used by Csmith, EMI, and AST-based ownership generators).
    #[serde(default)]
    pub program: Option<Program>,
    /// Top-level helper types/functions/services/layers/consts using `{TP}` and `{FP}` slot prefixes.
    pub decls: Vec<String>,
    /// Function header lines for `case_{SLOT}` (excluding opening `{`).
    pub case_sig: String,
    /// Ordered top-level statements inside `case_{SLOT}` (each removable/shrinkable).
    pub stmts: Vec<String>,
    /// Final return expression of `case_{SLOT}` (must evaluate to `u64`).
    pub ret_expr: String,
    /// Test wrapper body invoking `case_{SLOT}()` (typically `assert case_{SLOT}() == 0u64`).
    pub test_body: String,
}

impl CaseUnit {
    /// Wrap a typed `Program` AST as a `CaseUnit` for unified execution, batching, and reduction.
    pub fn from_program(program: Program) -> Self {
        Self {
            seed: program.seed,
            campaign: program.campaign.clone(),
            tags: program.tags.clone(),
            program: Some(program),
            decls: Vec::new(),
            case_sig: String::new(),
            stmts: Vec::new(),
            ret_expr: String::new(),
            test_body: String::new(),
        }
    }

    /// Instantiate slot placeholders (`{SLOT}`, `{TP}`, `{FP}`) for a concrete batch slot.
    pub fn render_for_slot(&self, slot: usize) -> String {
        if let Some(ref prog) = self.program {
            return prog.render_for_slot(slot);
        }
        let tp = format!("C{slot}");
        let fp = format!("c{slot}");
        let slot_s = slot.to_string();
        let subst = |s: &str| {
            s.replace("{SLOT}", &slot_s)
                .replace("{TP}", &tp)
                .replace("{FP}", &fp)
        };

        let mut out = String::new();
        out.push_str(&format!(
            "// seed: {} campaign: {} tags: [{}]\n",
            self.seed,
            self.campaign,
            self.tags.join(", ")
        ));
        for decl in &self.decls {
            out.push_str(&subst(decl));
            if !decl.ends_with('\n') {
                out.push('\n');
            }
        }
        out.push_str(&subst(&self.case_sig));
        out.push_str(" {\n");
        for st in &self.stmts {
            for line in subst(st).lines() {
                out.push_str("    ");
                out.push_str(line);
                out.push('\n');
            }
        }
        out.push_str("    ");
        out.push_str(&subst(&self.ret_expr));
        out.push_str("\n}\n\n");
        out.push_str(&format!("test \"t_{slot}\" {{\n"));
        for line in subst(&self.test_body).lines() {
            out.push_str("    ");
            out.push_str(line);
            out.push('\n');
        }
        out.push_str("}\n");
        out
    }

    /// Render a single `CaseUnit` as a complete standalone `.blood` file with SafeMath prelude.
    pub fn render_standalone(&self) -> String {
        if let Some(ref prog) = self.program {
            return prog.render_standalone();
        }
        let mut out = String::from("namespace bsfuzz\n\n");
        out.push_str(&render_safe_math_prelude());
        out.push('\n');
        out.push_str(&self.render_for_slot(0));
        out
    }

    /// Compute AST statistics when backed by a typed `Program`.
    pub fn ast_stats(&self) -> Option<AstStats> {
        self.program.as_ref().map(Program::stats)
    }
}

/// Pack multiple `CaseUnit`s into a single `.blood` source file for amortized compilation.
pub fn render_batch(units: &[CaseUnit]) -> String {
    let mut out = String::from("namespace bsfuzz\n\n");
    out.push_str(&render_safe_math_prelude());
    out.push('\n');
    for (slot, u) in units.iter().enumerate() {
        out.push_str(&u.render_for_slot(slot));
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn place_overlap_respects_disjoint_fields() {
        let a = Place::var("g").field("name");
        let b = Place::var("g").field("score");
        let c = Place::var("g");
        let d = Place::var("g").field("name").field("len");
        let idx1 = Place::var("v").index(Expr::Lit(Literal::U64(0)));
        let idx2 = Place::var("v").index(Expr::Lit(Literal::U64(1)));
        assert!(!a.overlaps(&b));
        assert!(a.overlaps(&c));
        assert!(c.overlaps(&a));
        assert!(a.overlaps(&d));
        assert!(idx1.overlaps(&idx2));
        assert!(!a.overlaps(&Place::var("h").field("name")));
    }

    #[test]
    fn program_renders_standalone_and_slotted() {
        let mut tt = TypeTable::default();
        let sid = tt.add_struct(StructDef {
            id: 0,
            name: "Pair".into(),
            is_pub: false,
            type_params: vec![],
            repr_c: false,
            align: None,
            derive_copy: true,
            derive_eq: true,
            derive_show: false,
            fields: vec![
                FieldDef {
                    name: "a".into(),
                    ty: Ty::Prim(PrimTy::I32),
                    is_pub: true,
                    default_expr: None,
                },
                FieldDef {
                    name: "b".into(),
                    ty: Ty::Prim(PrimTy::U64),
                    is_pub: true,
                    default_expr: None,
                },
            ],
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
                    name: "p".into(),
                    ty: Ty::Struct(sid),
                    init: Expr::StructLit {
                        struct_id: sid,
                        fields: vec![
                            ("a".into(), Expr::Lit(Literal::I32(-7))),
                            ("b".into(), Expr::Lit(Literal::U64(42))),
                        ],
                        rest: None,
                    },
                }],
                Expr::HashMix(
                    Box::new(Expr::Cast {
                        expr: Box::new(Expr::Place(Place::var("p").field("a"))),
                        target: PrimTy::U64,
                    }),
                    Box::new(Expr::Place(Place::var("p").field("b"))),
                ),
            ),
        };
        let prog = Program {
            seed: 7,
            campaign: "csmith".into(),
            tags: vec!["ast".into()],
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
        let standalone = prog.render_standalone();
        assert!(standalone.contains("struct Pair {"));
        assert!(standalone.contains("bs_safe_add_i32"));
        assert!(standalone.contains("test \"t_0\""));

        let slotted = prog.render_for_slot(3);
        assert!(slotted.contains("struct C3_Pair {"));
        assert!(slotted.contains("fn case_3() -> u64"));
        assert!(slotted.contains("test \"t_3\""));
    }
}
