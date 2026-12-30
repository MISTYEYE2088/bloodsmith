//! Two-stage test-case reducer (typed AST reduction + line-level ddmin).

/// Summary statistics from reducing a failing reproducer.
#[derive(Debug, Clone, Default)]
pub struct ReduceStats {
    pub original_lines: usize,
    pub reduced_lines: usize,
    pub oracle_calls: usize,
}
