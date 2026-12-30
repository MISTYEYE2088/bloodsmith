//! CST-aware structural delta reducer for Blood source programs.

use crate::corpus::sha256_hex;
use crate::parser::{walk_tree, NodeSpan, ParsedBlood};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use tree_sitter::Node;

/// Telemetry summary produced by [`reduce_blood_cst`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CstReduceStats {
    /// Input program size in UTF-8 bytes.
    pub original_bytes: usize,
    /// Output program size in UTF-8 bytes.
    pub reduced_bytes: usize,
    /// Input program line count.
    pub original_lines: usize,
    /// Output program line count.
    pub reduced_lines: usize,
    /// Number of oracle predicate evaluations consumed (always `<= max_calls`).
    pub oracle_calls: usize,
    /// Names of reduction passes that successfully shrank the program.
    pub passes_applied: Vec<String>,
}

const PRUNABLE_CLAUSE_KINDS: &[&str] = &[
    "attribute",
    "requires_clause",
    "ensures_clause",
    "defer_statement",
    "match_arm",
];

/// Shrinks a Blood program using a fixed-point CST-aware structural delta reducer within a strict
/// `max_calls` oracle budget.
///
/// Reduction runs in five passes:
/// 1. DDMin deletion over `top_level_items` (verifying valid CST before invoking `predicate`).
/// 2. DDMin deletion over statements inside each `block` CST node (largest blocks first, re-parsing between blocks).
/// 3. Pruning optional clauses and modifiers (`attribute`, `requires_clause`, `ensures_clause`, `defer_statement`, non-wildcard `match_arm`).
/// 4. Simplifying `if_expr` -> `then`/`else` body and `binary_expr` -> LHS/RHS.
/// 5. Final line-level DDMin fallback if oracle budget remains.
pub fn reduce_blood_cst<F>(
    source: &str,
    max_calls: usize,
    predicate: F,
) -> Result<(String, CstReduceStats)>
where
    F: FnMut(&str) -> Result<bool>,
{
    let original_bytes = source.len();
    let original_lines = source.lines().count();

    let mut reducer = CstReducer {
        current: source.to_string(),
        max_calls,
        oracle_calls: 0,
        predicate,
        tested_hashes: HashSet::new(),
        passes_applied: Vec::new(),
    };
    reducer.tested_hashes.insert(sha256_hex(source.as_bytes()));

    if max_calls > 0 {
        loop {
            let before = reducer.current.len();

            if reducer.budget_remaining() && reducer.pass_ddmin_top_level_items()? {
                reducer.record_pass("ddmin_top_level_items");
            }
            if reducer.budget_remaining() && reducer.pass_ddmin_block_statements()? {
                reducer.record_pass("ddmin_block_statements");
            }
            if reducer.budget_remaining() && reducer.pass_prune_optional_clauses()? {
                reducer.record_pass("prune_optional_clauses");
            }
            if reducer.budget_remaining() && reducer.pass_simplify_exprs()? {
                reducer.record_pass("simplify_exprs");
            }

            if reducer.current.len() >= before || !reducer.budget_remaining() {
                break;
            }
        }

        if reducer.budget_remaining() && reducer.pass_ddmin_lines()? {
            reducer.record_pass("ddmin_lines");
        }
    }

    let stats = CstReduceStats {
        original_bytes,
        reduced_bytes: reducer.current.len(),
        original_lines,
        reduced_lines: reducer.current.lines().count(),
        oracle_calls: reducer.oracle_calls,
        passes_applied: reducer.passes_applied,
    };

    Ok((reducer.current, stats))
}

struct CstReducer<F> {
    current: String,
    max_calls: usize,
    oracle_calls: usize,
    predicate: F,
    tested_hashes: HashSet<String>,
    passes_applied: Vec<String>,
}

impl<F> CstReducer<F>
where
    F: FnMut(&str) -> Result<bool>,
{
    fn budget_remaining(&self) -> bool {
        self.oracle_calls < self.max_calls
    }

    fn record_pass(&mut self, name: &str) {
        if !self.passes_applied.iter().any(|existing| existing == name) {
            self.passes_applied.push(name.to_string());
        }
    }

    fn try_candidate(&mut self, candidate: String, require_valid_cst: bool) -> Result<bool> {
        if !self.budget_remaining() || candidate.len() >= self.current.len() {
            return Ok(false);
        }
        if require_valid_cst {
            let Ok(parsed) = ParsedBlood::parse(&candidate) else {
                return Ok(false);
            };
            if parsed.has_error() {
                return Ok(false);
            }
        }
        let hash = sha256_hex(candidate.as_bytes());
        if !self.tested_hashes.insert(hash) {
            return Ok(false);
        }
        self.oracle_calls += 1;
        if (self.predicate)(&candidate)? {
            self.current = candidate;
            return Ok(true);
        }
        Ok(false)
    }

    /// Pass 1: DDMin deletion over top-level items in `source_file`.
    fn pass_ddmin_top_level_items(&mut self) -> Result<bool> {
        let mut any_reduced = false;
        let mut granularity = 2usize;

        while self.budget_remaining() {
            let Ok(parsed) = ParsedBlood::parse(&self.current) else {
                break;
            };
            let items = parsed.top_level_items();
            let n = items.len();
            if n == 0 {
                break;
            }
            if n == 1 {
                let candidate = remove_spans(&self.current, &[(items[0].start_byte, items[0].end_byte)]);
                if self.try_candidate(candidate, true)? {
                    any_reduced = true;
                }
                break;
            }

            let ranges = chunk_ranges(n, granularity.min(n));
            let mut reduced_this_round = false;

            // Phase A: keep only one chunk (delete all other top-level items).
            for &(start_idx, end_idx) in &ranges {
                if !self.budget_remaining() {
                    break;
                }
                let to_remove: Vec<(usize, usize)> = items
                    .iter()
                    .enumerate()
                    .filter(|(idx, _)| *idx < start_idx || *idx >= end_idx)
                    .map(|(_, span)| (span.start_byte, span.end_byte))
                    .collect();
                let candidate = remove_spans(&self.current, &to_remove);
                if self.try_candidate(candidate, true)? {
                    any_reduced = true;
                    reduced_this_round = true;
                    granularity = 2;
                    break;
                }
            }
            if reduced_this_round {
                continue;
            }

            // Phase B: delete one chunk (only needed when granularity > 2).
            if ranges.len() > 2 {
                for &(start_idx, end_idx) in &ranges {
                    if !self.budget_remaining() {
                        break;
                    }
                    let to_remove: Vec<(usize, usize)> = items[start_idx..end_idx]
                        .iter()
                        .map(|span| (span.start_byte, span.end_byte))
                        .collect();
                    let candidate = remove_spans(&self.current, &to_remove);
                    if self.try_candidate(candidate, true)? {
                        any_reduced = true;
                        reduced_this_round = true;
                        granularity = (granularity.saturating_sub(1)).max(2);
                        break;
                    }
                }
            }
            if reduced_this_round {
                continue;
            }

            if granularity < n {
                granularity = (granularity * 2).min(n);
            } else {
                break;
            }
        }

        Ok(any_reduced)
    }

    /// Pass 2: DDMin deletion over statements inside each `block` CST node (largest blocks first).
    fn pass_ddmin_block_statements(&mut self) -> Result<bool> {
        let mut any_reduced = false;
        let mut exhausted_blocks: HashSet<String> = HashSet::new();

        while self.budget_remaining() {
            let Ok(parsed) = ParsedBlood::parse(&self.current) else {
                break;
            };
            let mut blocks: Vec<(NodeSpan, Vec<NodeSpan>)> = parsed
                .block_statement_spans()
                .into_iter()
                .filter(|(blk, stmts)| {
                    !stmts.is_empty() && !exhausted_blocks.contains(parsed.slice(blk))
                })
                .collect();

            if blocks.is_empty() {
                break;
            }
            // Process largest blocks first.
            blocks.sort_by_key(|b| std::cmp::Reverse(b.0.byte_len()));
            let target_start = blocks[0].0.start_byte;

            if self.ddmin_single_block(target_start)? {
                any_reduced = true;
            }

            // Record the resulting text of this block so we advance to the next largest block.
            if let Ok(reparsed) = ParsedBlood::parse(&self.current) {
                if let Some((blk, _)) = reparsed
                    .block_statement_spans()
                    .into_iter()
                    .find(|(blk, _)| blk.start_byte == target_start)
                {
                    exhausted_blocks.insert(reparsed.slice(&blk).to_string());
                } else {
                    break;
                }
            } else {
                break;
            }
        }

        Ok(any_reduced)
    }

    fn ddmin_single_block(&mut self, block_start_byte: usize) -> Result<bool> {
        let mut any_reduced = false;
        let mut granularity = 2usize;

        while self.budget_remaining() {
            let Ok(parsed) = ParsedBlood::parse(&self.current) else {
                break;
            };
            let Some((_, stmts)) = parsed
                .block_statement_spans()
                .into_iter()
                .find(|(blk, _)| blk.start_byte == block_start_byte)
            else {
                break;
            };
            let n = stmts.len();
            if n == 0 {
                break;
            }
            if n == 1 {
                let candidate =
                    remove_spans(&self.current, &[(stmts[0].start_byte, stmts[0].end_byte)]);
                if self.try_candidate(candidate, true)? {
                    any_reduced = true;
                }
                break;
            }

            let ranges = chunk_ranges(n, granularity.min(n));
            let mut reduced_this_round = false;

            // Phase A: keep only one statement chunk inside this block.
            for &(start_idx, end_idx) in &ranges {
                if !self.budget_remaining() {
                    break;
                }
                let to_remove: Vec<(usize, usize)> = stmts
                    .iter()
                    .enumerate()
                    .filter(|(idx, _)| *idx < start_idx || *idx >= end_idx)
                    .map(|(_, span)| (span.start_byte, span.end_byte))
                    .collect();
                let candidate = remove_spans(&self.current, &to_remove);
                if self.try_candidate(candidate, true)? {
                    any_reduced = true;
                    reduced_this_round = true;
                    granularity = 2;
                    break;
                }
            }
            if reduced_this_round {
                continue;
            }

            // Phase B: delete one statement chunk inside this block.
            if ranges.len() > 2 {
                for &(start_idx, end_idx) in &ranges {
                    if !self.budget_remaining() {
                        break;
                    }
                    let to_remove: Vec<(usize, usize)> = stmts[start_idx..end_idx]
                        .iter()
                        .map(|span| (span.start_byte, span.end_byte))
                        .collect();
                    let candidate = remove_spans(&self.current, &to_remove);
                    if self.try_candidate(candidate, true)? {
                        any_reduced = true;
                        reduced_this_round = true;
                        granularity = (granularity.saturating_sub(1)).max(2);
                        break;
                    }
                }
            }
            if reduced_this_round {
                continue;
            }

            if granularity < n {
                granularity = (granularity * 2).min(n);
            } else {
                break;
            }
        }

        Ok(any_reduced)
    }

    /// Pass 3: Prune optional clauses and modifiers.
    fn pass_prune_optional_clauses(&mut self) -> Result<bool> {
        let mut any_reduced = false;

        while self.budget_remaining() {
            let Ok(parsed) = ParsedBlood::parse(&self.current) else {
                break;
            };
            let mut spans: Vec<(usize, usize)> = Vec::new();
            walk_tree(parsed.tree().root_node(), |node| {
                if !node.is_named() || !PRUNABLE_CLAUSE_KINDS.contains(&node.kind()) {
                    return;
                }
                if node.kind() == "match_arm" {
                    if is_wildcard_match_arm(&parsed, node) {
                        return;
                    }
                    let end = match node.next_sibling() {
                        Some(sib) if !sib.is_named() && sib.kind() == "," => sib.end_byte(),
                        _ => node.end_byte(),
                    };
                    spans.push((node.start_byte(), end));
                } else {
                    spans.push((node.start_byte(), node.end_byte()));
                }
            });

            if spans.is_empty() {
                break;
            }
            // Try largest optional clauses first.
            spans.sort_by_key(|b| std::cmp::Reverse(b.1 - b.0));

            let mut reduced_this_round = false;
            for span in spans {
                if !self.budget_remaining() {
                    break;
                }
                let candidate = remove_spans(&self.current, &[span]);
                if self.try_candidate(candidate, true)? {
                    any_reduced = true;
                    reduced_this_round = true;
                    break;
                }
            }
            if !reduced_this_round {
                break;
            }
        }

        Ok(any_reduced)
    }

    /// Pass 4: Simplify `if_expr` -> `then`/`else` body and `binary_expr` -> LHS/RHS.
    fn pass_simplify_exprs(&mut self) -> Result<bool> {
        let mut any_reduced = false;

        while self.budget_remaining() {
            let Ok(parsed) = ParsedBlood::parse(&self.current) else {
                break;
            };
            let mut replacements: Vec<(usize, usize, Vec<String>)> = Vec::new();

            walk_tree(parsed.tree().root_node(), |node| {
                if !node.is_named() {
                    return;
                }
                match node.kind() {
                    "if_expr" => {
                        let in_stmt_pos = node
                            .parent()
                            .is_some_and(|p| p.kind() == "statement");
                        let mut opts = Vec::new();
                        if let Some(then_blk) = node.child_by_field_name("then") {
                            push_block_simplifications(&parsed, then_blk, in_stmt_pos, &mut opts);
                        }
                        let else_node = node.child_by_field_name("else").or_else(|| {
                            let then_end = node
                                .child_by_field_name("then")
                                .map_or(node.start_byte(), |t| t.end_byte());
                            let mut cursor = node.walk();
                            let found = node.named_children(&mut cursor).find(|child| {
                                child.kind() == "if_expr" && child.start_byte() >= then_end
                            });
                            found
                        });
                        if let Some(else_node) = else_node {
                            if else_node.kind() == "block" {
                                push_block_simplifications(
                                    &parsed,
                                    else_node,
                                    in_stmt_pos,
                                    &mut opts,
                                );
                            } else {
                                let txt = parsed.node_text(else_node).trim();
                                if !txt.is_empty() {
                                    opts.push(txt.to_string());
                                }
                            }
                        }
                        if !opts.is_empty() {
                            replacements.push((node.start_byte(), node.end_byte(), opts));
                        }
                    }
                    "binary_expr" => {
                        let mut opts = Vec::new();
                        if let Some(left) = node.child_by_field_name("left") {
                            let txt = parsed.node_text(left).trim();
                            if !txt.is_empty() {
                                opts.push(txt.to_string());
                            }
                        }
                        if let Some(right) = node.child_by_field_name("right") {
                            let txt = parsed.node_text(right).trim();
                            if !txt.is_empty() {
                                opts.push(txt.to_string());
                            }
                        }
                        if !opts.is_empty() {
                            replacements.push((node.start_byte(), node.end_byte(), opts));
                        }
                    }
                    _ => {}
                }
            });

            if replacements.is_empty() {
                break;
            }
            // Largest enclosing expressions first.
            replacements.sort_by_key(|b| std::cmp::Reverse(b.1 - b.0));

            let mut reduced_this_round = false;
            'outer: for (start, end, opts) in replacements {
                for replacement in opts {
                    if !self.budget_remaining() {
                        break 'outer;
                    }
                    let mut candidate = String::with_capacity(self.current.len());
                    candidate.push_str(&self.current[..start]);
                    candidate.push_str(&replacement);
                    candidate.push_str(&self.current[end..]);
                    if self.try_candidate(candidate, true)? {
                        any_reduced = true;
                        reduced_this_round = true;
                        break 'outer;
                    }
                }
            }
            if !reduced_this_round {
                break;
            }
        }

        Ok(any_reduced)
    }

    /// Pass 5: Final line-level DDMin fallback while maintaining valid Blood CST.
    fn pass_ddmin_lines(&mut self) -> Result<bool> {
        let mut any_reduced = false;

        // First collapse blank / whitespace-only lines in one shot if valid.
        let non_blank: Vec<&str> = self
            .current
            .lines()
            .filter(|line| !line.trim().is_empty())
            .collect();
        if non_blank.len() < self.current.lines().count() {
            let candidate = join_lines(&non_blank);
            if self.try_candidate(candidate, true)? {
                any_reduced = true;
            }
        }

        let mut granularity = 2usize;
        while self.budget_remaining() {
            let snapshot = self.current.clone();
            let lines: Vec<&str> = snapshot.lines().collect();
            let n = lines.len();
            if n <= 1 {
                break;
            }

            let ranges = chunk_ranges(n, granularity.min(n));
            let mut reduced_this_round = false;

            // Phase A: keep only one chunk of lines.
            for &(start_idx, end_idx) in &ranges {
                if !self.budget_remaining() {
                    break;
                }
                let candidate = join_lines(&lines[start_idx..end_idx]);
                if self.try_candidate(candidate, true)? {
                    any_reduced = true;
                    reduced_this_round = true;
                    granularity = 2;
                    break;
                }
            }
            if reduced_this_round {
                continue;
            }

            // Phase B: delete one chunk of lines.
            if ranges.len() > 2 {
                for &(start_idx, end_idx) in &ranges {
                    if !self.budget_remaining() {
                        break;
                    }
                    let kept: Vec<&str> = lines[..start_idx]
                        .iter()
                        .chain(&lines[end_idx..])
                        .copied()
                        .collect();
                    let candidate = join_lines(&kept);
                    if self.try_candidate(candidate, true)? {
                        any_reduced = true;
                        reduced_this_round = true;
                        granularity = (granularity.saturating_sub(1)).max(2);
                        break;
                    }
                }
            }
            if reduced_this_round {
                continue;
            }

            if granularity < n {
                granularity = (granularity * 2).min(n);
            } else {
                break;
            }
        }

        Ok(any_reduced)
    }
}

fn is_wildcard_match_arm(parsed: &ParsedBlood, arm: Node<'_>) -> bool {
    let Some(pat) = arm.child_by_field_name("pattern") else {
        return true;
    };
    let text = parsed.node_text(pat).trim();
    text == "_" || text == ".." || pat.kind() == "spread"
}

fn push_block_simplifications(
    parsed: &ParsedBlood,
    block: Node<'_>,
    allow_stmt_unwrap: bool,
    out: &mut Vec<String>,
) {
    let can_unwrap = allow_stmt_unwrap || is_single_expr_block(block);
    let block_text = parsed.node_text(block);
    if can_unwrap {
        if let (Some(open), Some(close)) = (block_text.find('{'), block_text.rfind('}')) {
            if open < close {
                let inner = block_text[open + 1..close].trim();
                if !inner.is_empty() {
                    out.push(inner.to_string());
                }
            }
        }
    }
    let trimmed = block_text.trim();
    if !trimmed.is_empty() {
        out.push(trimmed.to_string());
    }
}

fn is_single_expr_block(block: Node<'_>) -> bool {
    let mut cursor = block.walk();
    let mut stmts = block
        .named_children(&mut cursor)
        .filter(|child| child.kind() == "statement");
    let Some(first) = stmts.next() else {
        return false;
    };
    if stmts.next().is_some() {
        return false;
    }
    !first
        .named_child(0)
        .is_some_and(|inner| matches!(inner.kind(), "let_statement" | "defer_statement"))
}

fn chunk_ranges(len: usize, chunks: usize) -> Vec<(usize, usize)> {
    let chunks = chunks.clamp(1, len);
    let base = len / chunks;
    let rem = len % chunks;
    let mut out = Vec::with_capacity(chunks);
    let mut start = 0usize;
    for i in 0..chunks {
        let size = base + usize::from(i < rem);
        let end = start + size;
        out.push((start, end));
        start = end;
    }
    out
}

fn remove_spans(source: &str, spans: &[(usize, usize)]) -> String {
    if spans.is_empty() {
        return source.to_string();
    }

    let mut expanded: Vec<(usize, usize)> = spans
        .iter()
        .map(|&(s, e)| expand_full_line_span(source, s, e))
        .collect();
    expanded.sort_by_key(|&(s, e)| (s, e));

    // Merge overlapping or adjacent spans.
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(expanded.len());
    for (s, e) in expanded {
        if let Some(last) = merged.last_mut() {
            if s <= last.1 {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged.push((s, e));
    }

    let mut out = String::with_capacity(source.len());
    let mut cursor = 0usize;
    for (s, e) in merged {
        let s = s.min(source.len());
        let e = e.min(source.len());
        if cursor < s {
            out.push_str(&source[cursor..s]);
        }
        cursor = cursor.max(e);
    }
    if cursor < source.len() {
        out.push_str(&source[cursor..]);
    }
    out
}

fn expand_full_line_span(source: &str, start: usize, end: usize) -> (usize, usize) {
    let bytes = source.as_bytes();
    let mut line_start = start;
    while line_start > 0 && matches!(bytes[line_start - 1], b' ' | b'\t') {
        line_start -= 1;
    }
    let starts_at_line_boundary = line_start == 0 || bytes[line_start - 1] == b'\n';

    let mut line_end = end;
    while line_end < bytes.len() && matches!(bytes[line_end], b' ' | b'\t' | b'\r') {
        line_end += 1;
    }
    let ends_at_line_boundary = line_end == bytes.len() || bytes[line_end] == b'\n';

    if starts_at_line_boundary && ends_at_line_boundary {
        if line_end < bytes.len() && bytes[line_end] == b'\n' {
            line_end += 1;
        }
        (line_start, line_end)
    } else {
        (start, end)
    }
}

fn join_lines(lines: &[&str]) -> String {
    if lines.is_empty() {
        return String::new();
    }
    let mut out = lines.join("\n");
    out.push('\n');
    out
}
