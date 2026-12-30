//! Multi-backend Blood compiler runner, batch packer, and oracle comparator.

/// Execution channel used for differential and sanitizer checking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OracleMode {
    Vm,
    LlvmDev,
    LlvmRel,
    X64,
    AsanDev,
    AsanRel,
    GuardScrub,
    Tsan,
}
