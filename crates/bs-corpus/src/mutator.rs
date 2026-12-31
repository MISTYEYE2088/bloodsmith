//! 14-operator structure-aware CST mutator and cross-file subtree splicer for Blood.

use crate::corpus::DonorPool;
use crate::parser::{walk_tree, NodeSpan, ParsedBlood, TOP_LEVEL_ITEM_KINDS};
use anyhow::{Context, Result};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::fmt;
use tree_sitter::Node;

/// Structure-aware CST mutation operators backed by `tree-sitter-blood`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AstMutOp {
    /// Replace an expression CST node with a donor snippet of the exact same CST kind.
    SpliceSameKindExpr,
    /// Insert a donor `let_statement`, `defer_statement`, `if_expr`, or `assert_expr` inside a `block`.
    SpliceSameKindStmt,
    /// Swap an operator token inside a `binary_expr` within its operator family.
    SwapBinaryOp,
    /// Replace a `number` CST node with a boundary/edge literal while preserving its Blood type suffix.
    MutateNumberLiteral,
    /// Flip `defer` <-> `errdefer` in a `defer_statement`, or inject a `defer`/`errdefer` block.
    ToggleDeferErrdefer,
    /// Wrap an expression CST node in `{ <expr> }`, `if true { <expr> } else { <expr> }`, or `std.u64.black_box(<expr>)`.
    WrapExpr,
    /// For an `if_expr` with an `else` branch, negate its condition `!(<cond>)` and swap `then`/`else`.
    SwapIfBranches,
    /// Inside a `block` with >=2 statements, duplicate a statement, delete a non-decl, or swap two adjacent non-decls.
    MutateBlockStmts,
    /// Inside a `match_expr` with >=2 arms, reorder non-wildcard arms, duplicate an arm with `if false`, or prune a non-wildcard arm.
    MutateMatchArms,
    /// Prepend `@inline`/`@noinline`/`@cold` to `fn_item`, `@repr(C)`/`@align(...)` to `struct_item`, or strip an existing `attribute`.
    MutateAttributes,
    /// Toggle `pub`/`priv` visibility, toggle `mut` on a `parameter`/`let_statement`, or add/remove `move` on a `call_expr` argument.
    MutateQualifiers,
    /// Inject `if false { break }` or `defer { ... } + if false { return }` early-exit patterns in loops or blocks.
    InjectEarlyExitInDeferOrLoop,
    /// Splice a renamed donor `fn_item`, `struct_item`, or `enum_item` from [`DonorPool`] into the file.
    GraftTopLevelItem,
    /// Apply 2..=5 random single CST operators sequentially, rolling back any step that causes a parse error.
    HavocStack,
}

impl AstMutOp {
    /// All 13 single-step (non-havoc) CST mutation operators.
    pub const SINGLE_OPS: [Self; 13] = [
        Self::SpliceSameKindExpr,
        Self::SpliceSameKindStmt,
        Self::SwapBinaryOp,
        Self::MutateNumberLiteral,
        Self::ToggleDeferErrdefer,
        Self::WrapExpr,
        Self::SwapIfBranches,
        Self::MutateBlockStmts,
        Self::MutateMatchArms,
        Self::MutateAttributes,
        Self::MutateQualifiers,
        Self::InjectEarlyExitInDeferOrLoop,
        Self::GraftTopLevelItem,
    ];

    /// All 14 CST mutation operators including [`Self::HavocStack`].
    pub const ALL: [Self; 14] = [
        Self::SpliceSameKindExpr,
        Self::SpliceSameKindStmt,
        Self::SwapBinaryOp,
        Self::MutateNumberLiteral,
        Self::ToggleDeferErrdefer,
        Self::WrapExpr,
        Self::SwapIfBranches,
        Self::MutateBlockStmts,
        Self::MutateMatchArms,
        Self::MutateAttributes,
        Self::MutateQualifiers,
        Self::InjectEarlyExitInDeferOrLoop,
        Self::GraftTopLevelItem,
        Self::HavocStack,
    ];

    /// Stable machine-readable operator name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::SpliceSameKindExpr => "SpliceSameKindExpr",
            Self::SpliceSameKindStmt => "SpliceSameKindStmt",
            Self::SwapBinaryOp => "SwapBinaryOp",
            Self::MutateNumberLiteral => "MutateNumberLiteral",
            Self::ToggleDeferErrdefer => "ToggleDeferErrdefer",
            Self::WrapExpr => "WrapExpr",
            Self::SwapIfBranches => "SwapIfBranches",
            Self::MutateBlockStmts => "MutateBlockStmts",
            Self::MutateMatchArms => "MutateMatchArms",
            Self::MutateAttributes => "MutateAttributes",
            Self::MutateQualifiers => "MutateQualifiers",
            Self::InjectEarlyExitInDeferOrLoop => "InjectEarlyExitInDeferOrLoop",
            Self::GraftTopLevelItem => "GraftTopLevelItem",
            Self::HavocStack => "HavocStack",
        }
    }
}

impl fmt::Display for AstMutOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Output of multi-step structure-aware Blood CST mutation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MutatedOutput {
    /// Resulting Blood source code.
    pub source: String,
    /// Ordered list of CST mutation operator names applied.
    pub ops: Vec<String>,
    /// Whether `source` parses cleanly under `tree-sitter-blood` (`!has_error()`).
    pub valid_cst: bool,
}

const SPLICE_EXPR_KINDS: &[&str] = &[
    "binary_expr",
    "unary_expr",
    "call_expr",
    "generic_call_expr",
    "if_expr",
    "match_expr",
    "number",
    "boolean",
    "closure",
    "try_expr",
    "catch_expr",
    "scope_expr",
    "fork_expr",
    "return_expr",
    "break_expr",
    "fail_expr",
    "assignment_expr",
];

const SPLICE_STMT_KINDS: &[&str] = &["let_statement", "defer_statement", "if_expr", "assert_expr"];

const WRAP_EXPR_KINDS: &[&str] = &[
    "binary_expr",
    "unary_expr",
    "call_expr",
    "generic_call_expr",
    "if_expr",
    "match_expr",
    "number",
    "boolean",
    "member_expr",
    "index_expr",
    "cast_expr",
];

const ARITH_OPS: &[&str] = &["+", "-", "*", "/", "%"];
const BITWISE_OPS: &[&str] = &["&", "|", "^", "<<", ">>"];
const COMPARE_OPS: &[&str] = &["==", "!=", "<", "<=", ">", ">="];
const LOGICAL_OPS: &[&str] = &["&&", "||"];

const EDGE_NUMBERS: &[u64] = &[
    0,
    1,
    2,
    7,
    15,
    31,
    63,
    64,
    127,
    128,
    255,
    32767,
    65535,
    2_147_483_647,
];

const INT_SUFFIXES: &[(&str, u64)] = &[
    ("u8", u8::MAX as u64),
    ("u16", u16::MAX as u64),
    ("u32", u32::MAX as u64),
    ("u64", u64::MAX),
    ("i8", i8::MAX as u64),
    ("i16", i16::MAX as u64),
    ("i32", i32::MAX as u64),
    ("i64", i64::MAX as u64),
];

const FN_ATTRS: &[&str] = &["@inline", "@noinline", "@cold"];
const STRUCT_ATTRS: &[&str] = &["@repr(C)", "@align(16)", "@align(32)", "@align(64)"];
const GRAFT_ITEM_KINDS: &[&str] = &["fn_item", "struct_item", "enum_item"];

const MAX_CANDIDATE_ATTEMPTS: usize = 24;

/// Applies a single [`AstMutOp`] to `source`, returning `Some(new_source)` only if the source
/// changed and the mutated code parses with zero `tree-sitter-blood` errors (`!has_error()`).
#[must_use]
pub fn mutate_blood_ast_op(
    source: &str,
    donors: &DonorPool,
    op: AstMutOp,
    seed: u64,
) -> Option<String> {
    let parsed = ParsedBlood::parse(source).ok()?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    if op == AstMutOp::HavocStack {
        return op_havoc_stack(source, donors, &mut rng);
    }

    match op {
        AstMutOp::SpliceSameKindExpr => op_splice_same_kind_expr(&parsed, donors, &mut rng),
        AstMutOp::SpliceSameKindStmt => op_splice_same_kind_stmt(&parsed, donors, &mut rng),
        AstMutOp::SwapBinaryOp => op_swap_binary_op(&parsed, &mut rng),
        AstMutOp::MutateNumberLiteral => op_mutate_number_literal(&parsed, &mut rng),
        AstMutOp::ToggleDeferErrdefer => op_toggle_defer_errdefer(&parsed, &mut rng),
        AstMutOp::WrapExpr => op_wrap_expr(&parsed, &mut rng),
        AstMutOp::SwapIfBranches => op_swap_if_branches(&parsed, &mut rng),
        AstMutOp::MutateBlockStmts => op_mutate_block_stmts(&parsed, &mut rng),
        AstMutOp::MutateMatchArms => op_mutate_match_arms(&parsed, &mut rng),
        AstMutOp::MutateAttributes => op_mutate_attributes(&parsed, &mut rng),
        AstMutOp::MutateQualifiers => op_mutate_qualifiers(&parsed, &mut rng),
        AstMutOp::InjectEarlyExitInDeferOrLoop => op_inject_early_exit(&parsed, &mut rng),
        AstMutOp::GraftTopLevelItem => op_graft_top_level_item(&parsed, donors, &mut rng),
        AstMutOp::HavocStack => unreachable!(),
    }
}

/// Applies `havoc_steps` structure-aware CST mutations (or 2..=5 random steps when `havoc_steps == 0`),
/// rolling back any individual step that produces a `tree-sitter-blood` syntax error.
pub fn mutate_blood_ast(
    source: &str,
    donors: &DonorPool,
    seed: u64,
    havoc_steps: usize,
) -> Result<MutatedOutput> {
    let initial = ParsedBlood::parse(source).context("failed to parse initial Blood source")?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let steps = if havoc_steps == 0 {
        2 + rng_usize(&mut rng, 4)
    } else {
        havoc_steps
    };

    let mut current = source.to_string();
    let mut ops = Vec::with_capacity(steps);

    for _ in 0..steps {
        let mut order = AstMutOp::SINGLE_OPS;
        shuffle(&mut order, &mut rng);

        for op in order.into_iter().take(6) {
            let step_seed = rng.next_u64();
            if let Some(next) = mutate_blood_ast_op(&current, donors, op, step_seed) {
                current = next;
                ops.push(op.name().to_string());
                break;
            }
        }
    }

    let valid_cst = if ops.is_empty() {
        !initial.has_error()
    } else {
        ParsedBlood::parse(&current).is_ok_and(|p| !p.has_error())
    };

    Ok(MutatedOutput {
        source: current,
        ops,
        valid_cst,
    })
}

/// Ensures `source` contains a runnable entrypoint or test harness.
///
/// If `source` has neither a `test "..."` item nor a `fn main(` item, appends a minimal
/// `test "bs_corpus_smoke" { assert true }`; otherwise preserves `source` intact.
#[must_use]
pub fn ensure_standalone_test_harness(source: &str) -> String {
    let has_entry = if let Ok(parsed) = ParsedBlood::parse(source) {
        if !parsed.has_error() {
            parsed.has_test_item() || parsed.has_main_fn()
        } else {
            source.contains("test \"") || source.contains("fn main(")
        }
    } else {
        source.contains("test \"") || source.contains("fn main(")
    };

    if has_entry {
        source.to_string()
    } else if source.ends_with('\n') {
        format!("{source}\ntest \"bs_corpus_smoke\" {{\n    assert true\n}}\n")
    } else {
        format!("{source}\n\ntest \"bs_corpus_smoke\" {{\n    assert true\n}}\n")
    }
}

fn op_havoc_stack(source: &str, donors: &DonorPool, rng: &mut ChaCha8Rng) -> Option<String> {
    let target_steps = 2 + rng_usize(rng, 4); // 2..=5
    let mut current = source.to_string();
    let mut applied = 0usize;

    for _ in 0..target_steps {
        let mut order = AstMutOp::SINGLE_OPS;
        shuffle(&mut order, rng);

        for op in order {
            let step_seed = rng.next_u64();
            if let Some(next) = mutate_blood_ast_op(&current, donors, op, step_seed) {
                current = next;
                applied += 1;
                break;
            }
        }
    }

    if applied > 0 {
        accept_valid_mutation(source, current)
    } else {
        None
    }
}

fn op_splice_same_kind_expr(
    parsed: &ParsedBlood,
    donors: &DonorPool,
    rng: &mut ChaCha8Rng,
) -> Option<String> {
    let mut candidates = Vec::new();
    walk_tree(parsed.tree().root_node(), |node| {
        if !node.is_named() || !SPLICE_EXPR_KINDS.contains(&node.kind()) {
            return;
        }
        if is_in_non_value_position(node) {
            return;
        }
        if donors.snippets_for(node.kind()).is_empty() {
            return;
        }
        candidates.push(NodeSpan::from_node(node));
    });

    shuffle(&mut candidates, rng);
    let source = parsed.source();

    for span in candidates.into_iter().take(MAX_CANDIDATE_ATTEMPTS) {
        let orig = parsed.slice(&span);
        let pool = donors.snippets_for(&span.kind);
        let start_idx = rng_usize(rng, pool.len());

        for offset in 0..pool.len().min(6) {
            let donor = &pool[(start_idx + offset) % pool.len()];
            if donor == orig {
                continue;
            }
            let bare = replace_span(source, span.start_byte, span.end_byte, donor);
            if let Some(ok) = accept_valid_mutation(source, bare) {
                return Some(ok);
            }
            let wrapped = replace_span(
                source,
                span.start_byte,
                span.end_byte,
                &format!("({donor})"),
            );
            if let Some(ok) = accept_valid_mutation(source, wrapped) {
                return Some(ok);
            }
        }
    }

    None
}

fn op_splice_same_kind_stmt(
    parsed: &ParsedBlood,
    donors: &DonorPool,
    rng: &mut ChaCha8Rng,
) -> Option<String> {
    let mut available_kinds: Vec<&str> = SPLICE_STMT_KINDS
        .iter()
        .copied()
        .filter(|k| !donors.snippets_for(k).is_empty())
        .collect();
    if available_kinds.is_empty() {
        return None;
    }

    let mut insert_offsets = collect_block_insert_offsets(parsed, rng);
    shuffle(&mut insert_offsets, rng);
    let source = parsed.source();

    for offset in insert_offsets.into_iter().take(MAX_CANDIDATE_ATTEMPTS) {
        shuffle(&mut available_kinds, rng);
        for &kind in &available_kinds {
            if let Some(donor) = donors.pick(kind, rng) {
                let candidate = insert_statement_at(source, offset, donor);
                if let Some(ok) = accept_valid_mutation(source, candidate) {
                    return Some(ok);
                }
            }
        }
    }

    None
}

fn op_swap_binary_op(parsed: &ParsedBlood, rng: &mut ChaCha8Rng) -> Option<String> {
    struct BinOpSite {
        start: usize,
        end: usize,
        op: &'static str,
        family: &'static [&'static str],
    }

    let mut sites = Vec::new();
    walk_tree(parsed.tree().root_node(), |node| {
        if !node.is_named() || node.kind() != "binary_expr" {
            return;
        }
        let Some(left) = node.child_by_field_name("left") else {
            return;
        };
        let Some(right) = node.child_by_field_name("right") else {
            return;
        };
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            if child.is_named() {
                continue;
            }
            if child.start_byte() >= left.end_byte() && child.end_byte() <= right.start_byte() {
                let kind = child.kind();
                if let Some((op, family)) = classify_binary_op(kind) {
                    sites.push(BinOpSite {
                        start: child.start_byte(),
                        end: child.end_byte(),
                        op,
                        family,
                    });
                    break;
                }
            }
        }
    });

    shuffle(&mut sites, rng);
    let source = parsed.source();

    for site in sites.into_iter().take(MAX_CANDIDATE_ATTEMPTS) {
        let mut alts: Vec<&str> = site
            .family
            .iter()
            .copied()
            .filter(|&candidate_op| candidate_op != site.op)
            .collect();
        shuffle(&mut alts, rng);
        for new_op in alts {
            let candidate = replace_span(source, site.start, site.end, &format!(" {new_op} "));
            if let Some(ok) = accept_valid_mutation(source, candidate) {
                return Some(ok);
            }
        }
    }

    None
}

fn classify_binary_op(op: &str) -> Option<(&'static str, &'static [&'static str])> {
    for family in [ARITH_OPS, BITWISE_OPS, COMPARE_OPS, LOGICAL_OPS] {
        if let Some(&matched) = family.iter().find(|&&candidate| candidate == op) {
            return Some((matched, family));
        }
    }
    None
}

fn op_mutate_number_literal(parsed: &ParsedBlood, rng: &mut ChaCha8Rng) -> Option<String> {
    let mut spans = parsed.collect_spans(&["number"]);
    shuffle(&mut spans, rng);
    let source = parsed.source();

    for span in spans.into_iter().take(MAX_CANDIDATE_ATTEMPTS) {
        let orig = parsed.slice(&span);
        let mut replacements = number_edge_candidates(orig);
        shuffle(&mut replacements, rng);
        for replacement in replacements {
            if replacement == orig {
                continue;
            }
            let candidate = replace_span(source, span.start_byte, span.end_byte, &replacement);
            if let Some(ok) = accept_valid_mutation(source, candidate) {
                return Some(ok);
            }
        }
    }

    None
}

fn number_edge_candidates(orig: &str) -> Vec<String> {
    if let Some(suffix) = ["f32", "f64"].into_iter().find(|s| orig.ends_with(s)) {
        return EDGE_NUMBERS
            .iter()
            .map(|val| format!("{val}.0{suffix}"))
            .collect();
    }

    for &(suffix, max_val) in INT_SUFFIXES {
        if orig.ends_with(suffix) {
            return EDGE_NUMBERS
                .iter()
                .copied()
                .filter(|&val| val <= max_val)
                .map(|val| format!("{val}{suffix}"))
                .collect();
        }
    }

    let is_hex = orig.starts_with("0x") || orig.starts_with("0X");
    let is_float = !is_hex && (orig.contains('.') || orig.contains('e') || orig.contains('E'));
    if is_float {
        EDGE_NUMBERS.iter().map(|val| format!("{val}.0")).collect()
    } else {
        EDGE_NUMBERS.iter().map(u64::to_string).collect()
    }
}

fn op_toggle_defer_errdefer(parsed: &ParsedBlood, rng: &mut ChaCha8Rng) -> Option<String> {
    let mut defer_kw_spans = Vec::new();
    walk_tree(parsed.tree().root_node(), |node| {
        if node.is_named() && node.kind() == "defer_statement" {
            if let Some(kw) = node.child(0) {
                let kind = kw.kind();
                if kind == "defer" || kind == "errdefer" {
                    defer_kw_spans.push((kw.start_byte(), kw.end_byte(), kind));
                }
            }
        }
    });

    let try_flip_first = !defer_kw_spans.is_empty() && rng_usize(rng, 10) < 7;
    if try_flip_first {
        if let Some(ok) = try_flip_defer_keywords(parsed.source(), &mut defer_kw_spans, rng) {
            return Some(ok);
        }
        return try_inject_defer(parsed, rng);
    }

    if let Some(ok) = try_inject_defer(parsed, rng) {
        return Some(ok);
    }
    try_flip_defer_keywords(parsed.source(), &mut defer_kw_spans, rng)
}

fn try_flip_defer_keywords(
    source: &str,
    spans: &mut [(usize, usize, &str)],
    rng: &mut ChaCha8Rng,
) -> Option<String> {
    shuffle(spans, rng);
    for &(start, end, kind) in spans.iter().take(MAX_CANDIDATE_ATTEMPTS) {
        let flipped = if kind == "defer" { "errdefer" } else { "defer" };
        let candidate = replace_span(source, start, end, flipped);
        if let Some(ok) = accept_valid_mutation(source, candidate) {
            return Some(ok);
        }
    }
    None
}

fn try_inject_defer(parsed: &ParsedBlood, rng: &mut ChaCha8Rng) -> Option<String> {
    let mut offsets = collect_block_insert_offsets(parsed, rng);
    shuffle(&mut offsets, rng);
    let source = parsed.source();

    let snippets = [
        "defer { let _bs_d: u64 = 1u64 }",
        "errdefer { let _bs_e: u64 = 2u64 }",
    ];

    for offset in offsets.into_iter().take(MAX_CANDIDATE_ATTEMPTS) {
        let snippet = snippets[rng_usize(rng, snippets.len())];
        let candidate = insert_statement_at(source, offset, snippet);
        if let Some(ok) = accept_valid_mutation(source, candidate) {
            return Some(ok);
        }
    }
    None
}

fn op_wrap_expr(parsed: &ParsedBlood, rng: &mut ChaCha8Rng) -> Option<String> {
    struct WrapTarget {
        start: usize,
        end: usize,
        is_numeric: bool,
    }

    let mut targets = Vec::new();
    walk_tree(parsed.tree().root_node(), |node| {
        if !node.is_named() || !WRAP_EXPR_KINDS.contains(&node.kind()) {
            return;
        }
        if is_in_non_value_position(node) {
            return;
        }
        let is_numeric = is_numeric_expr(node);
        targets.push(WrapTarget {
            start: node.start_byte(),
            end: node.end_byte(),
            is_numeric,
        });
    });

    shuffle(&mut targets, rng);
    let source = parsed.source();

    for target in targets.into_iter().take(MAX_CANDIDATE_ATTEMPTS) {
        let expr_text = &source[target.start..target.end];
        let mut wrappers = vec![
            format!("{{ {expr_text} }}"),
            format!("if true {{ {expr_text} }} else {{ {expr_text} }}"),
        ];
        if target.is_numeric {
            wrappers.push(format!("std.u64.black_box({expr_text})"));
        }
        shuffle(&mut wrappers, rng);

        for wrapped in wrappers {
            let direct = replace_span(source, target.start, target.end, &wrapped);
            if let Some(ok) = accept_valid_mutation(source, direct) {
                return Some(ok);
            }
            let paren = replace_span(source, target.start, target.end, &format!("({wrapped})"));
            if let Some(ok) = accept_valid_mutation(source, paren) {
                return Some(ok);
            }
        }
    }

    None
}

fn is_numeric_expr(node: Node<'_>) -> bool {
    if node.kind() == "number" {
        return true;
    }
    if node.kind() == "binary_expr" {
        let (Some(left), Some(right)) = (
            node.child_by_field_name("left"),
            node.child_by_field_name("right"),
        ) else {
            return false;
        };
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            if !child.is_named()
                && child.start_byte() >= left.end_byte()
                && child.end_byte() <= right.start_byte()
            {
                let op = child.kind();
                return ARITH_OPS.contains(&op) || BITWISE_OPS.contains(&op);
            }
        }
    }
    false
}

fn op_swap_if_branches(parsed: &ParsedBlood, rng: &mut ChaCha8Rng) -> Option<String> {
    struct IfSite {
        if_start: usize,
        if_end: usize,
        cond_start: usize,
        cond_end: usize,
        then_start: usize,
        then_end: usize,
        else_start: usize,
        else_end: usize,
        else_is_block: bool,
    }

    let mut sites = Vec::new();
    walk_tree(parsed.tree().root_node(), |node| {
        if !node.is_named() || node.kind() != "if_expr" {
            return;
        }
        let (Some(cond), Some(then_blk)) = (
            node.child_by_field_name("condition"),
            node.child_by_field_name("then"),
        ) else {
            return;
        };

        let else_node = node.child_by_field_name("else").or_else(|| {
            let mut cursor = node.walk();
            let found = node.named_children(&mut cursor).find(|child| {
                child.kind() == "if_expr" && child.start_byte() >= then_blk.end_byte()
            });
            found
        });
        let Some(else_node) = else_node else {
            return;
        };

        sites.push(IfSite {
            if_start: node.start_byte(),
            if_end: node.end_byte(),
            cond_start: cond.start_byte(),
            cond_end: cond.end_byte(),
            then_start: then_blk.start_byte(),
            then_end: then_blk.end_byte(),
            else_start: else_node.start_byte(),
            else_end: else_node.end_byte(),
            else_is_block: else_node.kind() == "block",
        });
    });

    shuffle(&mut sites, rng);
    let source = parsed.source();

    for site in sites.into_iter().take(MAX_CANDIDATE_ATTEMPTS) {
        let cond = &source[site.cond_start..site.cond_end];
        let then_src = &source[site.then_start..site.then_end];
        let else_src = &source[site.else_start..site.else_end];
        let swapped = if site.else_is_block {
            format!("if !({cond}) {else_src} else {then_src}")
        } else {
            format!("if !({cond}) {{ {else_src} }} else {then_src}")
        };
        let candidate = replace_span(source, site.if_start, site.if_end, &swapped);
        if let Some(ok) = accept_valid_mutation(source, candidate) {
            return Some(ok);
        }
    }

    None
}

fn op_mutate_block_stmts(parsed: &ParsedBlood, rng: &mut ChaCha8Rng) -> Option<String> {
    struct StmtInfo {
        start: usize,
        end: usize,
        is_decl: bool,
    }

    let mut blocks: Vec<Vec<StmtInfo>> = Vec::new();
    walk_tree(parsed.tree().root_node(), |node| {
        if !node.is_named() || node.kind() != "block" {
            return;
        }
        let mut cursor = node.walk();
        let mut stmts = Vec::new();
        for child in node.named_children(&mut cursor) {
            if child.kind() == "statement" {
                let is_decl = child
                    .named_child(0)
                    .is_some_and(|inner| inner.kind() == "let_statement");
                stmts.push(StmtInfo {
                    start: child.start_byte(),
                    end: child.end_byte(),
                    is_decl,
                });
            }
        }
        if stmts.len() >= 2 {
            blocks.push(stmts);
        }
    });

    shuffle(&mut blocks, rng);
    let source = parsed.source();

    for stmts in blocks.into_iter().take(MAX_CANDIDATE_ATTEMPTS) {
        let mut modes = [0u8, 1u8, 2u8]; // 0 = dup, 1 = delete non-decl, 2 = swap adjacent non-decl
        shuffle(&mut modes, rng);

        for mode in modes {
            match mode {
                0 => {
                    let mut idxs: Vec<usize> = (0..stmts.len()).collect();
                    // Prefer duplicating non-decl statements first.
                    shuffle(&mut idxs, rng);
                    idxs.sort_by_key(|&i| stmts[i].is_decl);
                    for i in idxs.into_iter().take(4) {
                        let text = &source[stmts[i].start..stmts[i].end];
                        let candidate = insert_statement_at(source, stmts[i].end, text);
                        if let Some(ok) = accept_valid_mutation(source, candidate) {
                            return Some(ok);
                        }
                    }
                }
                1 => {
                    let mut non_decls: Vec<usize> =
                        (0..stmts.len()).filter(|&i| !stmts[i].is_decl).collect();
                    shuffle(&mut non_decls, rng);
                    for i in non_decls.into_iter().take(4) {
                        let candidate = replace_span(source, stmts[i].start, stmts[i].end, "");
                        if let Some(ok) = accept_valid_mutation(source, candidate) {
                            return Some(ok);
                        }
                    }
                }
                2 => {
                    let mut pairs: Vec<usize> = (0..stmts.len() - 1)
                        .filter(|&i| !stmts[i].is_decl && !stmts[i + 1].is_decl)
                        .collect();
                    shuffle(&mut pairs, rng);
                    for i in pairs.into_iter().take(4) {
                        if let Some(candidate) = swap_disjoint_spans(
                            source,
                            (stmts[i].start, stmts[i].end),
                            (stmts[i + 1].start, stmts[i + 1].end),
                        ) {
                            if let Some(ok) = accept_valid_mutation(source, candidate) {
                                return Some(ok);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    None
}

fn op_mutate_match_arms(parsed: &ParsedBlood, rng: &mut ChaCha8Rng) -> Option<String> {
    struct ArmInfo {
        start: usize,
        end: usize,
        end_with_comma: usize,
        is_wildcard: bool,
        pat_span: Option<(usize, usize)>,
        val_span: Option<(usize, usize)>,
        has_guard: bool,
    }

    let mut matches: Vec<Vec<ArmInfo>> = Vec::new();
    walk_tree(parsed.tree().root_node(), |node| {
        if !node.is_named() || node.kind() != "match_expr" {
            return;
        }
        let mut cursor = node.walk();
        let mut arms = Vec::new();
        for child in node.named_children(&mut cursor) {
            if child.kind() != "match_arm" {
                continue;
            }
            let pat = child.child_by_field_name("pattern");
            let val = child.child_by_field_name("value");
            let has_guard = child.child_by_field_name("guard").is_some();
            let is_wildcard = match pat {
                None => true,
                Some(p) => {
                    let txt = parsed.node_text(p).trim();
                    txt == "_" || txt == ".." || p.kind() == "spread"
                }
            };
            let end_with_comma = match child.next_sibling() {
                Some(sib) if !sib.is_named() && sib.kind() == "," => sib.end_byte(),
                _ => child.end_byte(),
            };
            arms.push(ArmInfo {
                start: child.start_byte(),
                end: child.end_byte(),
                end_with_comma,
                is_wildcard,
                pat_span: pat.map(|p| (p.start_byte(), p.end_byte())),
                val_span: val.map(|v| (v.start_byte(), v.end_byte())),
                has_guard,
            });
        }
        if arms.len() >= 2 {
            matches.push(arms);
        }
    });

    shuffle(&mut matches, rng);
    let source = parsed.source();

    for arms in matches.into_iter().take(MAX_CANDIDATE_ATTEMPTS) {
        let mut modes = [0u8, 1u8, 2u8]; // 0 = reorder non-wildcards, 1 = dup with `if false`, 2 = prune non-wildcard
        shuffle(&mut modes, rng);

        for mode in modes {
            match mode {
                0 => {
                    let mut non_wild: Vec<usize> =
                        (0..arms.len()).filter(|&i| !arms[i].is_wildcard).collect();
                    if non_wild.len() < 2 {
                        continue;
                    }
                    shuffle(&mut non_wild, rng);
                    let a = &arms[non_wild[0]];
                    let b = &arms[non_wild[1]];
                    if let Some(candidate) =
                        swap_disjoint_spans(source, (a.start, a.end), (b.start, b.end))
                    {
                        if let Some(ok) = accept_valid_mutation(source, candidate) {
                            return Some(ok);
                        }
                    }
                }
                1 => {
                    let mut guardable: Vec<usize> = (0..arms.len())
                        .filter(|&i| {
                            !arms[i].has_guard
                                && arms[i].pat_span.is_some()
                                && arms[i].val_span.is_some()
                        })
                        .collect();
                    shuffle(&mut guardable, rng);
                    for i in guardable.into_iter().take(4) {
                        let (ps, pe) = arms[i].pat_span.expect("checked");
                        let (vs, ve) = arms[i].val_span.expect("checked");
                        let pat = &source[ps..pe];
                        let val = &source[vs..ve];
                        let guarded = format!("{pat} if false => {val},\n    ");
                        let candidate =
                            replace_span(source, arms[i].start, arms[i].start, &guarded);
                        if let Some(ok) = accept_valid_mutation(source, candidate) {
                            return Some(ok);
                        }
                    }
                }
                2 => {
                    let mut non_wild: Vec<usize> =
                        (0..arms.len()).filter(|&i| !arms[i].is_wildcard).collect();
                    shuffle(&mut non_wild, rng);
                    for i in non_wild.into_iter().take(4) {
                        let candidate =
                            replace_span(source, arms[i].start, arms[i].end_with_comma, "");
                        if let Some(ok) = accept_valid_mutation(source, candidate) {
                            return Some(ok);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    None
}

fn op_mutate_attributes(parsed: &ParsedBlood, rng: &mut ChaCha8Rng) -> Option<String> {
    enum AttrEdit {
        PrependFn(usize),
        PrependStruct(usize),
        StripAttr(usize, usize),
    }

    let mut edits = Vec::new();
    walk_tree(parsed.tree().root_node(), |node| {
        if !node.is_named() {
            return;
        }
        match node.kind() {
            "fn_item" => edits.push(AttrEdit::PrependFn(node.start_byte())),
            "struct_item" => edits.push(AttrEdit::PrependStruct(node.start_byte())),
            "attribute" => edits.push(AttrEdit::StripAttr(node.start_byte(), node.end_byte())),
            _ => {}
        }
    });

    shuffle(&mut edits, rng);
    let source = parsed.source();

    for edit in edits.into_iter().take(MAX_CANDIDATE_ATTEMPTS) {
        let candidate = match edit {
            AttrEdit::PrependFn(pos) => {
                let attr = FN_ATTRS[rng_usize(rng, FN_ATTRS.len())];
                replace_span(source, pos, pos, &format!("{attr}\n"))
            }
            AttrEdit::PrependStruct(pos) => {
                let attr = STRUCT_ATTRS[rng_usize(rng, STRUCT_ATTRS.len())];
                replace_span(source, pos, pos, &format!("{attr}\n"))
            }
            AttrEdit::StripAttr(start, end) => replace_span(source, start, end, ""),
        };
        if let Some(ok) = accept_valid_mutation(source, candidate) {
            return Some(ok);
        }
    }

    None
}

fn op_mutate_qualifiers(parsed: &ParsedBlood, rng: &mut ChaCha8Rng) -> Option<String> {
    struct QualEdit {
        start: usize,
        end: usize,
        replacement: String,
    }

    let mut edits = Vec::new();
    let source = parsed.source();

    walk_tree(parsed.tree().root_node(), |node| {
        if !node.is_named() {
            return;
        }
        match node.kind() {
            "visibility" => {
                let cur = parsed.node_text(node);
                let next = if cur == "pub" { "priv" } else { "pub" };
                edits.push(QualEdit {
                    start: node.start_byte(),
                    end: node.end_byte(),
                    replacement: next.to_string(),
                });
            }
            kind if TOP_LEVEL_ITEM_KINDS.contains(&kind)
                && kind != "impl_item"
                && kind != "test_item" =>
            {
                let mut cursor = node.walk();
                let mut has_vis = false;
                let mut insert_at = node.start_byte();
                for child in node.children(&mut cursor) {
                    if child.kind() == "visibility" {
                        has_vis = true;
                        break;
                    }
                    if child.kind() == "attribute" || child.kind() == "pin" {
                        insert_at = child.end_byte();
                    } else if !child.is_named()
                        || (child.kind() != "line_comment" && child.kind() != "doc_comment")
                    {
                        if insert_at < child.start_byte() {
                            insert_at = child.start_byte();
                        }
                        break;
                    }
                }
                if !has_vis {
                    edits.push(QualEdit {
                        start: insert_at,
                        end: insert_at,
                        replacement: "pub ".to_string(),
                    });
                    edits.push(QualEdit {
                        start: insert_at,
                        end: insert_at,
                        replacement: "priv ".to_string(),
                    });
                }
            }
            "parameter" => {
                let Some(name_node) = node.child_by_field_name("name") else {
                    return;
                };
                let mut cursor = node.walk();
                let mut binder = None;
                for child in node.children(&mut cursor) {
                    if child.end_byte() > name_node.start_byte() {
                        break;
                    }
                    if !child.is_named() && matches!(child.kind(), "mut" | "move" | "view") {
                        binder = Some(child);
                        break;
                    }
                }
                match binder {
                    Some(b) if b.kind() == "mut" => {
                        let end = eat_single_space(source, b.end_byte());
                        edits.push(QualEdit {
                            start: b.start_byte(),
                            end,
                            replacement: String::new(),
                        });
                    }
                    Some(b) => {
                        edits.push(QualEdit {
                            start: b.start_byte(),
                            end: b.end_byte(),
                            replacement: "mut".to_string(),
                        });
                    }
                    None => {
                        edits.push(QualEdit {
                            start: name_node.start_byte(),
                            end: name_node.start_byte(),
                            replacement: "mut ".to_string(),
                        });
                    }
                }
            }
            "let_statement" => {
                // Attempt toggling `mut` on `let_statement`; grammar validation filters cleanly.
                if let Some(pat) = node.child_by_field_name("pattern") {
                    let prefix = source
                        .get(node.start_byte()..pat.start_byte())
                        .unwrap_or("");
                    if let Some(rel) = prefix.find("mut ") {
                        let abs = node.start_byte() + rel;
                        edits.push(QualEdit {
                            start: abs,
                            end: abs + 4,
                            replacement: String::new(),
                        });
                    } else {
                        edits.push(QualEdit {
                            start: pat.start_byte(),
                            end: pat.start_byte(),
                            replacement: "mut ".to_string(),
                        });
                    }
                }
            }
            "argument" => {
                let is_call_arg = node
                    .parent()
                    .is_some_and(|p| matches!(p.kind(), "call_expr" | "generic_call_expr"));
                if !is_call_arg {
                    return;
                }
                if node.named_child(0).is_some_and(|c| c.kind() == "spread") {
                    return;
                }
                let first = node.child(0);
                match first {
                    Some(b) if !b.is_named() && b.kind() == "move" => {
                        let end = eat_single_space(source, b.end_byte());
                        edits.push(QualEdit {
                            start: b.start_byte(),
                            end,
                            replacement: String::new(),
                        });
                    }
                    Some(b) if !b.is_named() && matches!(b.kind(), "mut" | "view") => {
                        edits.push(QualEdit {
                            start: b.start_byte(),
                            end: b.end_byte(),
                            replacement: "move".to_string(),
                        });
                    }
                    _ => {
                        edits.push(QualEdit {
                            start: node.start_byte(),
                            end: node.start_byte(),
                            replacement: "move ".to_string(),
                        });
                    }
                }
            }
            _ => {}
        }
    });

    shuffle(&mut edits, rng);
    for edit in edits.into_iter().take(MAX_CANDIDATE_ATTEMPTS) {
        let candidate = replace_span(source, edit.start, edit.end, &edit.replacement);
        if let Some(ok) = accept_valid_mutation(source, candidate) {
            return Some(ok);
        }
    }

    None
}

fn op_inject_early_exit(parsed: &ParsedBlood, rng: &mut ChaCha8Rng) -> Option<String> {
    struct TargetBlock {
        offset: usize,
        in_loop: bool,
    }

    let mut targets = Vec::new();
    walk_tree(parsed.tree().root_node(), |node| {
        if !node.is_named() {
            return;
        }
        match node.kind() {
            "while_expr" | "for_expr" | "loop_expr" => {
                if let Some(body) = node.child_by_field_name("body") {
                    if let Some(offset) = block_insert_offset(body, rng) {
                        targets.push(TargetBlock {
                            offset,
                            in_loop: true,
                        });
                    }
                }
            }
            "block" => {
                let parent_is_loop = node
                    .parent()
                    .is_some_and(|p| matches!(p.kind(), "while_expr" | "for_expr" | "loop_expr"));
                if !parent_is_loop {
                    if let Some(offset) = block_insert_offset(node, rng) {
                        targets.push(TargetBlock {
                            offset,
                            in_loop: false,
                        });
                    }
                }
            }
            _ => {}
        }
    });

    shuffle(&mut targets, rng);
    // Prioritize loop bodies when present to stress loop+defer CFG exits.
    targets.sort_by_key(|t| !t.in_loop);
    let source = parsed.source();

    let loop_snippets = [
        "if false { break }",
        "defer { let _bs_x: u64 = 0u64 }\n    if false { break }",
        "defer { let _bs_x: u64 = 0u64 }\n    if false { return }",
    ];
    let block_snippets = [
        "defer { let _bs_x: u64 = 0u64 }\n    if false { return }",
        "errdefer { let _bs_x: u64 = 0u64 }\n    if false { return }",
    ];

    for target in targets.into_iter().take(MAX_CANDIDATE_ATTEMPTS) {
        let choices: &[&str] = if target.in_loop {
            &loop_snippets
        } else {
            &block_snippets
        };
        let snippet = choices[rng_usize(rng, choices.len())];
        let candidate = insert_statement_at(source, target.offset, snippet);
        if let Some(ok) = accept_valid_mutation(source, candidate) {
            return Some(ok);
        }
    }

    None
}

fn op_graft_top_level_item(
    parsed: &ParsedBlood,
    donors: &DonorPool,
    rng: &mut ChaCha8Rng,
) -> Option<String> {
    let mut kinds: Vec<&str> = GRAFT_ITEM_KINDS
        .iter()
        .copied()
        .filter(|k| !donors.snippets_for(k).is_empty())
        .collect();
    if kinds.is_empty() {
        return None;
    }

    shuffle(&mut kinds, rng);
    let source = parsed.source();

    for kind in kinds {
        let pool = donors.snippets_for(kind);
        let start_idx = rng_usize(rng, pool.len());
        for offset in 0..pool.len().min(8) {
            let donor = &pool[(start_idx + offset) % pool.len()];
            let tag = rng.next_u64() % 100_000;
            let Some(renamed) = rename_donor_item(donor, kind, tag) else {
                continue;
            };
            let candidate = if source.ends_with('\n') {
                format!("{source}\n{renamed}\n")
            } else {
                format!("{source}\n\n{renamed}\n")
            };
            if let Some(ok) = accept_valid_mutation(source, candidate) {
                return Some(ok);
            }
        }
    }

    None
}

fn rename_donor_item(donor: &str, expected_kind: &str, tag: u64) -> Option<String> {
    let parsed = ParsedBlood::parse(donor).ok()?;
    if parsed.has_error() {
        return None;
    }
    let root = parsed.tree().root_node();
    let mut cursor = root.walk();
    let item = root
        .named_children(&mut cursor)
        .find(|child| child.kind() == expected_kind)?;

    let mut name_cursor = item.walk();
    let name_node = item
        .children_by_field_name("name", &mut name_cursor)
        .last()?;
    let orig_name = parsed.node_text(name_node).trim_start_matches("r#");
    if orig_name.is_empty() {
        return None;
    }
    let renamed = format!("{orig_name}_bs_graft_{tag}");
    Some(replace_span(
        donor,
        name_node.start_byte(),
        name_node.end_byte(),
        &renamed,
    ))
}

fn collect_block_insert_offsets(parsed: &ParsedBlood, rng: &mut ChaCha8Rng) -> Vec<usize> {
    let mut offsets = Vec::new();
    walk_tree(parsed.tree().root_node(), |node| {
        if node.is_named() && node.kind() == "block" {
            if let Some(offset) = block_insert_offset(node, rng) {
                offsets.push(offset);
            }
        }
    });
    offsets
}

fn block_insert_offset(block: Node<'_>, rng: &mut ChaCha8Rng) -> Option<usize> {
    let mut cursor = block.walk();
    let mut stmt_starts = Vec::new();
    let mut arrow_end = None;
    let mut lbrace_end = None;

    for child in block.children(&mut cursor) {
        if child.is_named() && child.kind() == "statement" {
            stmt_starts.push(child.start_byte());
        } else if !child.is_named() {
            match child.kind() {
                "{" if lbrace_end.is_none() => lbrace_end = Some(child.end_byte()),
                "=>" => arrow_end = Some(child.end_byte()),
                _ => {}
            }
        }
    }

    if !stmt_starts.is_empty() {
        let idx = rng_usize(rng, stmt_starts.len());
        Some(stmt_starts[idx])
    } else {
        arrow_end.or(lbrace_end)
    }
}

fn insert_statement_at(source: &str, offset: usize, stmt: &str) -> String {
    let mut out = String::with_capacity(source.len() + stmt.len() + 12);
    out.push_str(&source[..offset]);
    out.push_str("\n    ");
    out.push_str(stmt);
    out.push_str("\n    ");
    out.push_str(&source[offset..]);
    out
}

fn is_in_non_value_position(node: Node<'_>) -> bool {
    let Some(parent) = node.parent() else {
        return false;
    };
    let check_field = |field: &str| {
        parent
            .child_by_field_name(field)
            .is_some_and(|child| child.id() == node.id())
    };
    match parent.kind() {
        "let_statement" | "match_arm" | "catch_arm" | "for_expr" | "comprehension" => {
            check_field("pattern")
        }
        "assignment_expr" => check_field("left"),
        "call_expr" | "generic_call_expr" | "call_block_expr" => check_field("function"),
        _ => false,
    }
}

fn eat_single_space(source: &str, pos: usize) -> usize {
    if source.as_bytes().get(pos) == Some(&b' ') {
        pos + 1
    } else {
        pos
    }
}

fn accept_valid_mutation(original: &str, candidate: String) -> Option<String> {
    if candidate == original {
        return None;
    }
    match ParsedBlood::parse(&candidate) {
        Ok(parsed) if !parsed.has_error() => Some(candidate),
        _ => None,
    }
}

fn replace_span(source: &str, start: usize, end: usize, replacement: &str) -> String {
    let mut out = String::with_capacity(source.len() + replacement.len());
    out.push_str(&source[..start]);
    out.push_str(replacement);
    out.push_str(&source[end..]);
    out
}

fn swap_disjoint_spans(source: &str, a: (usize, usize), b: (usize, usize)) -> Option<String> {
    let ((s1, e1), (s2, e2)) = if a.0 <= b.0 { (a, b) } else { (b, a) };
    if e1 > s2 || e2 > source.len() {
        return None;
    }
    let mut out = String::with_capacity(source.len());
    out.push_str(&source[..s1]);
    out.push_str(&source[s2..e2]);
    out.push_str(&source[e1..s2]);
    out.push_str(&source[s1..e1]);
    out.push_str(&source[e2..]);
    Some(out)
}

fn rng_usize(rng: &mut ChaCha8Rng, upper: usize) -> usize {
    debug_assert!(upper > 0);
    (rng.next_u64() as usize) % upper
}

fn shuffle<T>(slice: &mut [T], rng: &mut ChaCha8Rng) {
    for i in (1..slice.len()).rev() {
        let j = rng_usize(rng, i + 1);
        slice.swap(i, j);
    }
}
