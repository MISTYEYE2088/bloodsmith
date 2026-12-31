use crate::{
    ensure_standalone_test_harness, load_corpus, mutate_blood_ast, mutate_blood_ast_op,
    reduce_blood_cst, AstMutOp, DonorPool, ParsedBlood,
};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::fs;
use std::path::PathBuf;
use tempfile::tempdir;

const RICH_BLOOD_PROGRAM: &str = r#"namespace demo

const LIMIT: u64 = 1024u64
type Score = u64
bundle CoreServices = { Logger }

@repr(C)
pub struct Point {
    pub x: u64,
    pub y: u64,
}

pub enum Shape {
    Unit,
    Pair(u64, u64),
    Rect { w: u64, h: u64 },
}

pub trait Measurable<T> {
    fn measure(item: T) -> u64
}

impl Measurable<Point> for Point {
    fn measure(item: Point) -> u64 {
        item.x + item.y
    }
}

pub service Logger {
    fn log(code: u64) -> u64
}

pub layer StdLogger: Logger {
    fn log(code: u64) -> u64 {
        code + 1u64
    }
}

@inline
pub fn helper<T>(mut acc: u64, delta: u64) -> u64
    requires delta < 1000u64
    ensures acc <= 2000u64
{
    acc + delta
}

pub fn workflow(mut x: u64, flag: bool) -> u64 {
    defer { let cleanup: u64 = 1u64 }
    errdefer { let on_err: u64 = 2u64 }
    let bump = |v: u64| -> u64 v + 1u64
    let m = match x {
        0u64 => 10u64,
        1u64 => 20u64,
        2u64 => 30u64,
        _ => bump(x),
    }
    let direct = helper<u64>(x, 7u64) catch {
        _ => 0u64,
    }
    let r = try {
        let branched = if flag && (m > 5u64) {
            m + direct
        } else {
            m ^ 3u64
        }
        branched
    } catch {
        _ => 42u64,
    }
    let i = 0u64
    while i < 3u64 {
        let step = i + 1u64
        assert step > 0u64
        break
    }
    scope {
        let h = fork {
            r + 1u64
        }
        h
    }
}

test "rich_smoke" {
    assert true
}
"#;

const DONOR_BLOOD_SOURCE: &str = r#"namespace donors

pub struct DonorBox {
    val: u64,
}

pub enum DonorKind {
    Empty,
    Full(u64),
}

pub fn donor_calc(a: u64, b: u64) -> u64 {
    defer { let _d: u64 = 3u64 }
    let z = a + b
    let ok = z == 10u64
    let neg = !ok
    assert neg || ok
    if ok {
        z * 2u64
    } else {
        z - 1u64
    }
}

pub fn donor_match(k: u64) -> u64 {
    let f = |n: u64| -> u64 n + 5u64
    match k {
        0u64 => f(1u64),
        1u64 => 99u64,
        _ => k,
    }
}
"#;

fn seeded_donors() -> DonorPool {
    let mut pool = DonorPool::new();
    let p1 = ParsedBlood::parse(DONOR_BLOOD_SOURCE).expect("donor source should parse");
    assert!(!p1.has_error(), "donor source had parse errors");
    let p2 = ParsedBlood::parse(RICH_BLOOD_PROGRAM).expect("rich source should parse");
    assert!(!p2.has_error(), "rich source had parse errors");
    pool.ingest_parsed(&p1);
    pool.ingest_parsed(&p2);
    pool
}

#[test]
fn parse_rich_blood_program_covers_all_major_constructs() {
    let parsed = ParsedBlood::parse(RICH_BLOOD_PROGRAM).expect("parse should succeed");
    assert!(
        !parsed.has_error(),
        "rich Blood program had {} CST errors",
        parsed.error_count()
    );
    assert_eq!(parsed.error_count(), 0);
    assert_eq!(parsed.source(), RICH_BLOOD_PROGRAM);

    let items = parsed.top_level_items();
    assert_eq!(items.len(), 12, "expected 12 top-level items");

    let stats = parsed.node_stats();
    for required_kind in [
        "struct_item",
        "enum_item",
        "trait_item",
        "impl_item",
        "service_item",
        "layer_item",
        "const_item",
        "type_item",
        "bundle_item",
        "fn_item",
        "test_item",
        "defer_statement",
        "match_expr",
        "match_arm",
        "scope_expr",
        "fork_expr",
        "try_expr",
        "catch_expr",
        "requires_clause",
        "ensures_clause",
        "closure",
        "type_parameters",
        "generic_call_expr",
        "attribute",
    ] {
        assert!(
            stats.get(required_kind).copied().unwrap_or(0) >= 1,
            "expected at least 1 CST node of kind `{required_kind}`, got stats: {stats:?}"
        );
    }

    let blocks = parsed.block_statement_spans();
    assert!(
        blocks.len() >= 8,
        "expected >= 8 block nodes, got {}",
        blocks.len()
    );
    assert!(
        blocks.iter().any(|(_, stmts)| stmts.len() >= 5),
        "expected workflow block to expose >= 5 direct statements"
    );

    let defers = parsed.collect_spans(&["defer_statement"]);
    assert_eq!(defers.len(), 2);
    assert!(parsed.slice(&defers[0]).starts_with("defer"));
    assert!(parsed.slice(&defers[1]).starts_with("errdefer"));
}

#[test]
fn parse_invalid_blood_reports_errors() {
    let broken = "pub fn broken(a: u64 -> { let = ;;; }";
    let parsed = ParsedBlood::parse(broken).expect("tree-sitter returns recovery tree");
    assert!(parsed.has_error());
    assert!(parsed.error_count() >= 1);
}

#[test]
fn load_corpus_dedup_skip_and_limits() {
    let dir = tempdir().expect("create tempdir");
    let root = dir.path();

    let valid_a = "pub fn alpha() -> u64 {\n    1u64\n}\n";
    let valid_b = "pub fn main() -> u64 {\n    2u64\n}\n";
    let valid_c = "test \"unit_c\" {\n    assert true\n}\n";
    let broken = "pub fn bad( { ??? }";
    let empty_comment = "// only a comment\n";

    fs::write(root.join("a.blood"), valid_a).unwrap();
    fs::write(root.join("a_dup.blood"), valid_a).unwrap(); // duplicate SHA-256
    fs::write(root.join("b.blood"), valid_b).unwrap();
    fs::write(root.join("c.blood"), valid_c).unwrap();
    fs::write(root.join("broken.blood"), broken).unwrap();
    fs::write(root.join("comment_only.blood"), empty_comment).unwrap();
    fs::write(root.join("package.blood"), "Package { name: \"x\" }\n").unwrap();
    fs::write(root.join("workspace.blood"), "Workspace { members: [] }\n").unwrap();
    fs::write(
        root.join("oversized.blood"),
        format!("pub fn big() -> u64 {{ {} }}", "1".repeat(400)),
    )
    .unwrap();

    fs::create_dir_all(root.join(".git")).unwrap();
    fs::write(
        root.join(".git/ignored.blood"),
        "pub fn g() -> u64 { 0u64 }\n",
    )
    .unwrap();
    fs::create_dir_all(root.join("target")).unwrap();
    fs::write(
        root.join("target/ignored.blood"),
        "pub fn t() -> u64 { 0u64 }\n",
    )
    .unwrap();

    let (seeds, donors) = load_corpus(&[root.to_path_buf()], 0, 256).expect("load_corpus");
    assert_eq!(
        seeds.len(),
        3,
        "should keep a, b, c and skip dup/manifests/ignored/broken/big"
    );
    assert_eq!(seeds[0].name, "a");
    assert_eq!(seeds[1].name, "b");
    assert_eq!(seeds[2].name, "c");
    assert!(!seeds[0].has_main && !seeds[0].has_test && seeds[0].item_count == 1);
    assert!(seeds[1].has_main && !seeds[1].has_test);
    assert!(!seeds[2].has_main && seeds[2].has_test);
    assert!(donors.total_snippets() >= 3);

    // Verify max_files cap stops deterministically.
    let (capped, _) = load_corpus(&[root.to_path_buf()], 2, 256).expect("capped load");
    assert_eq!(capped.len(), 2);
    assert_eq!(capped[0].name, "a");
    assert_eq!(capped[1].name, "b");
}

#[test]
#[ignore = "requires local Blood checkout at BLOOD_REPO or /root/projects/blood; run with -- --ignored"]
fn load_live_blood_examples_corpus() {
    let repo = std::env::var("BLOOD_REPO")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/root/projects/blood"));
    let examples_dir = repo.join("examples");
    assert!(
        examples_dir.is_dir(),
        "expected live Blood examples directory at {} (set BLOOD_REPO to override)",
        examples_dir.display()
    );

    let (seeds, donors) =
        load_corpus(&[examples_dir], 0, 512 * 1024).expect("load live blood examples");
    assert!(
        seeds.len() >= 10,
        "expected >= 10 error-free live Blood example seeds, got {}",
        seeds.len()
    );
    assert!(
        donors.total_snippets() >= 50,
        "expected >= 50 donor snippets from live corpus, got {}",
        donors.total_snippets()
    );

    for seed in &seeds {
        let reparsed = ParsedBlood::parse(&seed.source).expect("reparse seed");
        assert!(
            !reparsed.has_error(),
            "seed {} had parse error count {}",
            seed.path.display(),
            reparsed.error_count()
        );
    }

    // Smoke-mutate a real corpus seed with the live donor pool.
    let out = mutate_blood_ast(&seeds[0].source, &donors, 42, 3).expect("mutate live seed");
    assert!(out.valid_cst, "mutated live seed must preserve valid CST");
    assert!(
        !out.ops.is_empty(),
        "expected at least one applied CST mutation"
    );

    let total_items: usize = seeds.iter().map(|s| s.item_count).sum();
    let test_files = seeds.iter().filter(|s| s.has_test).count();
    let main_files = seeds.iter().filter(|s| s.has_main).count();
    eprintln!(
        "[live-corpus] seeds={}, total_items={}, test_files={}, main_files={}, donor_snippets={}, donor_kinds={}",
        seeds.len(),
        total_items,
        test_files,
        main_files,
        donors.total_snippets(),
        donors.kind_count(),
    );
}

#[test]
fn donor_pool_deduplicates_and_picks_deterministically() {
    let mut pool = DonorPool::new();
    let parsed = ParsedBlood::parse(DONOR_BLOOD_SOURCE).expect("parse donor");
    pool.ingest_parsed(&parsed);
    let count_once = pool.total_snippets();
    assert!(count_once > 10);

    // Re-ingesting the same parsed tree must not add duplicates.
    pool.ingest_parsed(&parsed);
    assert_eq!(pool.total_snippets(), count_once);

    let mut rng_a = ChaCha8Rng::seed_from_u64(1234);
    let mut rng_b = ChaCha8Rng::seed_from_u64(1234);
    assert_eq!(
        pool.pick("binary_expr", &mut rng_a),
        pool.pick("binary_expr", &mut rng_b)
    );
    assert!(pool.pick("nonexistent_kind", &mut rng_a).is_none());
}

#[test]
fn mutator_splice_same_kind_expr_and_stmt() {
    let donors = seeded_donors();
    let expr_mut = mutate_blood_ast_op(
        RICH_BLOOD_PROGRAM,
        &donors,
        AstMutOp::SpliceSameKindExpr,
        11,
    )
    .expect("SpliceSameKindExpr should succeed");
    assert_ne!(expr_mut, RICH_BLOOD_PROGRAM);
    assert!(!ParsedBlood::parse(&expr_mut).unwrap().has_error());

    let stmt_mut = mutate_blood_ast_op(
        RICH_BLOOD_PROGRAM,
        &donors,
        AstMutOp::SpliceSameKindStmt,
        12,
    )
    .expect("SpliceSameKindStmt should succeed");
    assert_ne!(stmt_mut, RICH_BLOOD_PROGRAM);
    assert!(!ParsedBlood::parse(&stmt_mut).unwrap().has_error());
}

#[test]
fn mutator_swap_binary_op_all_families() {
    let empty_donors = DonorPool::new();
    let samples = [
        "pub fn f(a: u64, b: u64) -> u64 { a + b }\n",
        "pub fn f(a: u64, b: u64) -> u64 { a & b }\n",
        "pub fn f(a: u64, b: u64) -> bool { a == b }\n",
        "pub fn f(a: bool, b: bool) -> bool { a && b }\n",
    ];

    for (idx, src) in samples.iter().enumerate() {
        let mutated =
            mutate_blood_ast_op(src, &empty_donors, AstMutOp::SwapBinaryOp, idx as u64 + 1)
                .expect("SwapBinaryOp should mutate every operator family");
        assert_ne!(&mutated, src);
        assert!(!ParsedBlood::parse(&mutated).unwrap().has_error());
    }
}

#[test]
fn mutator_number_literal_preserves_suffixes() {
    let empty_donors = DonorPool::new();
    let cases = [
        ("pub fn f() -> u8 { 42u8 }\n", "u8"),
        ("pub fn f() -> u64 { 12345u64 }\n", "u64"),
        ("pub fn f() -> i32 { 999i32 }\n", "i32"),
        ("pub fn f() -> f64 { 3.5f64 }\n", "f64"),
    ];

    for (idx, (src, suffix)) in cases.iter().enumerate() {
        let mutated = mutate_blood_ast_op(
            src,
            &empty_donors,
            AstMutOp::MutateNumberLiteral,
            idx as u64 + 7,
        )
        .expect("MutateNumberLiteral should succeed");
        assert_ne!(&mutated, src);
        let parsed = ParsedBlood::parse(&mutated).unwrap();
        assert!(!parsed.has_error());
        let nums = parsed.collect_spans(&["number"]);
        assert_eq!(nums.len(), 1);
        assert!(
            parsed.slice(&nums[0]).ends_with(suffix),
            "expected suffix `{suffix}` to be preserved in `{}`",
            parsed.slice(&nums[0])
        );
    }
}

#[test]
fn mutator_toggle_defer_errdefer_flip_and_inject() {
    let empty_donors = DonorPool::new();

    // Inject into a function without any existing defer_statement.
    let no_defer = "pub fn f(x: u64) -> u64 {\n    x + 1u64\n}\n";
    let injected = mutate_blood_ast_op(no_defer, &empty_donors, AstMutOp::ToggleDeferErrdefer, 5)
        .expect("should inject defer/errdefer");
    assert!(injected.contains("defer {") || injected.contains("errdefer {"));
    assert!(!ParsedBlood::parse(&injected).unwrap().has_error());

    // Flip an existing defer_statement keyword.
    let with_defer = "pub fn f(x: u64) -> u64 {\n    defer { let a: u64 = 1u64 }\n    x\n}\n";
    let mut flipped = false;
    for seed in 0..16 {
        let out = mutate_blood_ast_op(
            with_defer,
            &empty_donors,
            AstMutOp::ToggleDeferErrdefer,
            seed,
        )
        .expect("toggle defer");
        assert!(!ParsedBlood::parse(&out).unwrap().has_error());
        if out.contains("errdefer { let a: u64 = 1u64 }") {
            flipped = true;
            break;
        }
    }
    assert!(flipped, "expected defer -> errdefer flip across seeds");
}

#[test]
fn mutator_wrap_expr_and_swap_if_branches() {
    let empty_donors = DonorPool::new();

    let numeric_src = "pub fn f(a: u64) -> u64 {\n    a + 9u64\n}\n";
    let wrapped = mutate_blood_ast_op(numeric_src, &empty_donors, AstMutOp::WrapExpr, 3)
        .expect("WrapExpr should succeed");
    assert_ne!(wrapped, numeric_src);
    assert!(!ParsedBlood::parse(&wrapped).unwrap().has_error());

    let if_src = "pub fn f(c: bool) -> u64 {\n    if c {\n        1u64\n    } else {\n        2u64\n    }\n}\n";
    let swapped = mutate_blood_ast_op(if_src, &empty_donors, AstMutOp::SwapIfBranches, 4)
        .expect("SwapIfBranches should succeed");
    assert!(swapped.contains("if !(c)"));
    assert!(!ParsedBlood::parse(&swapped).unwrap().has_error());
}

#[test]
fn mutator_block_stmts_and_match_arms() {
    let empty_donors = DonorPool::new();

    let blk_src = r#"pub fn f(x: u64) -> u64 {
    let a = x + 1u64
    assert a > 0u64
    assert a < 999u64
    a
}
"#;
    for seed in 0..6 {
        let mutated = mutate_blood_ast_op(blk_src, &empty_donors, AstMutOp::MutateBlockStmts, seed)
            .expect("MutateBlockStmts should succeed");
        assert_ne!(mutated, blk_src);
        assert!(!ParsedBlood::parse(&mutated).unwrap().has_error());
    }

    let match_src = r#"pub fn m(x: u64) -> u64 {
    match x {
        0u64 => 10u64,
        1u64 => 20u64,
        2u64 => 30u64,
        _ => 40u64,
    }
}
"#;
    for seed in 0..6 {
        let mutated =
            mutate_blood_ast_op(match_src, &empty_donors, AstMutOp::MutateMatchArms, seed)
                .expect("MutateMatchArms should succeed");
        assert_ne!(mutated, match_src);
        assert!(!ParsedBlood::parse(&mutated).unwrap().has_error());
    }
}

#[test]
fn mutator_attributes_and_qualifiers() {
    let empty_donors = DonorPool::new();

    let attr_src =
        "@inline\npub struct Pair {\n    a: u64,\n}\npub fn run(x: u64) -> u64 {\n    x\n}\n";
    for seed in 0..6 {
        let mutated =
            mutate_blood_ast_op(attr_src, &empty_donors, AstMutOp::MutateAttributes, seed)
                .expect("MutateAttributes should succeed");
        assert_ne!(mutated, attr_src);
        assert!(!ParsedBlood::parse(&mutated).unwrap().has_error());
    }

    let qual_src = "pub fn call_it(x: u64, mut y: u64) -> u64 {\n    helper(x, move y)\n}\n";
    for seed in 0..6 {
        let mutated =
            mutate_blood_ast_op(qual_src, &empty_donors, AstMutOp::MutateQualifiers, seed)
                .expect("MutateQualifiers should succeed");
        assert_ne!(mutated, qual_src);
        assert!(!ParsedBlood::parse(&mutated).unwrap().has_error());
    }
}

#[test]
fn mutator_early_exit_and_graft_top_level_item() {
    let donors = seeded_donors();

    let loop_src = "pub fn spin(n: u64) -> u64 {\n    while n > 0u64 {\n        assert n > 0u64\n    }\n    n\n}\n";
    let exited = mutate_blood_ast_op(loop_src, &donors, AstMutOp::InjectEarlyExitInDeferOrLoop, 9)
        .expect("InjectEarlyExitInDeferOrLoop should succeed");
    assert!(exited.contains("if false"));
    assert!(!ParsedBlood::parse(&exited).unwrap().has_error());

    let grafted = mutate_blood_ast_op(loop_src, &donors, AstMutOp::GraftTopLevelItem, 10)
        .expect("GraftTopLevelItem should succeed");
    assert!(grafted.contains("_bs_graft_"));
    let parsed = ParsedBlood::parse(&grafted).unwrap();
    assert!(!parsed.has_error());
    assert_eq!(parsed.top_level_items().len(), 2);
}

#[test]
fn mutator_all_14_ops_produce_valid_cst_and_havoc_works() {
    let donors = seeded_donors();
    assert_eq!(AstMutOp::ALL.len(), 14);

    for (idx, op) in AstMutOp::ALL.into_iter().enumerate() {
        let mutated = mutate_blood_ast_op(RICH_BLOOD_PROGRAM, &donors, op, 100 + idx as u64)
            .unwrap_or_else(|| panic!("operator {op} returned None on RICH_BLOOD_PROGRAM"));
        assert_ne!(mutated, RICH_BLOOD_PROGRAM, "operator {op} made no change");
        let parsed = ParsedBlood::parse(&mutated)
            .unwrap_or_else(|e| panic!("operator {op} failed parse: {e}"));
        assert!(
            !parsed.has_error(),
            "operator {op} produced invalid CST with {} errors:\n{mutated}",
            parsed.error_count()
        );
    }

    let havoc = mutate_blood_ast(RICH_BLOOD_PROGRAM, &donors, 2026, 5)
        .expect("mutate_blood_ast should succeed");
    assert!(havoc.valid_cst);
    assert_eq!(havoc.ops.len(), 5);
    assert!(!ParsedBlood::parse(&havoc.source).unwrap().has_error());
}

#[test]
fn ensure_standalone_test_harness_preserves_or_appends_cleanly() {
    let lib_only = "pub fn add(a: u64, b: u64) -> u64 {\n    a + b\n}\n";
    let with_harness = ensure_standalone_test_harness(lib_only);
    assert!(with_harness.contains("test \"bs_corpus_smoke\""));
    assert!(!ParsedBlood::parse(&with_harness).unwrap().has_error());

    let has_test = "test \"existing\" {\n    assert true\n}\n";
    assert_eq!(ensure_standalone_test_harness(has_test), has_test);

    let has_main = "pub fn main() -> u64 {\n    0u64\n}\n";
    assert_eq!(ensure_standalone_test_harness(has_main), has_main);
}

#[test]
fn reduce_blood_cst_shrinks_40_plus_line_program() {
    let big_program = r#"namespace shrink_demo

@repr(C)
pub struct UnusedA {
    x: u64,
    y: u64,
}

pub enum UnusedB {
    First,
    Second(u64),
}

pub fn unused_one(a: u64) -> u64 {
    let v1 = a + 1u64
    let v2 = v1 * 2u64
    let v3 = v2 + 3u64
    v3
}

pub fn unused_two(b: u64) -> u64 {
    defer { let d: u64 = 1u64 }
    let x = if b > 10u64 {
        b + 5u64
    } else {
        b + 1u64
    }
    x
}

@inline
pub fn target_bug(n: u64, flag: bool) -> u64
    requires n < 1000u64
    ensures n < 2000u64
{
    defer { let drop_me: u64 = 9u64 }
    let pre1 = n + 1u64
    let pre2 = pre1 + 2u64
    let pre3 = pre2 + 3u64
    let pick = match n {
        0u64 => 10u64,
        1u64 => 20u64,
        _ => pre3,
    }
    let branch = if flag {
        let sentinel_bug_999 = 999u64
        sentinel_bug_999 + pick
    } else {
        0u64
    }
    let post1 = branch + 4u64
    let post2 = post1 + 5u64
    post2
}

pub fn unused_three(c: u64) -> u64 {
    let k1 = c + 1u64
    let k2 = k1 + 2u64
    k2
}
"#;
    assert!(
        big_program.lines().count() >= 45,
        "fixture must be 40+ lines, got {}",
        big_program.lines().count()
    );
    assert!(!ParsedBlood::parse(big_program).unwrap().has_error());

    let (reduced, stats) =
        reduce_blood_cst(big_program, 250, |src| Ok(src.contains("sentinel_bug_999")))
            .expect("reduce_blood_cst should succeed");

    assert!(
        reduced.contains("sentinel_bug_999"),
        "reduced output lost marker:\n{reduced}"
    );
    assert!(
        reduced.lines().count() <= 8,
        "expected reduced program <= 8 lines, got {} lines:\n{reduced}",
        reduced.lines().count()
    );
    let parsed = ParsedBlood::parse(&reduced).expect("reparse reduced");
    assert!(
        !parsed.has_error(),
        "reduced program must keep valid Blood CST, got {} errors:\n{reduced}",
        parsed.error_count()
    );
    assert!(stats.oracle_calls <= 250);
    assert!(stats.reduced_bytes < stats.original_bytes);
    assert_eq!(stats.reduced_lines, reduced.lines().count());
    assert!(!stats.passes_applied.is_empty());
    eprintln!(
        "[reduce-40plus] lines {} -> {}, bytes {} -> {}, calls={}, passes={:?}\n---\n{}---",
        stats.original_lines,
        stats.reduced_lines,
        stats.original_bytes,
        stats.reduced_bytes,
        stats.oracle_calls,
        stats.passes_applied,
        reduced
    );
}

#[test]
fn reduce_blood_cst_respects_budget_and_simplifies_binary_expr() {
    let src = "pub fn f(x: u64) -> u64 {\n    (x + 1u64) + (42u64 + 99u64)\n}\n";

    // Zero budget performs zero oracle calls and returns input unchanged.
    let (unchanged, zero_stats) = reduce_blood_cst(src, 0, |_| Ok(true)).unwrap();
    assert_eq!(unchanged, src);
    assert_eq!(zero_stats.oracle_calls, 0);

    // Small budget strictly caps oracle calls.
    let (_, small_stats) = reduce_blood_cst(src, 2, |_| Ok(false)).unwrap();
    assert!(small_stats.oracle_calls <= 2);

    // Simplifies binary_expr down to keep only the `42u64` branch.
    let (simplified, simp_stats) = reduce_blood_cst(src, 100, |s| Ok(s.contains("42u64"))).unwrap();
    assert!(simplified.contains("42u64"));
    assert!(!simplified.contains("99u64"));
    assert!(!ParsedBlood::parse(&simplified).unwrap().has_error());
    assert!(simp_stats.reduced_bytes < simp_stats.original_bytes);
}

#[test]
fn mutator_wrap_expr_covers_all_three_numeric_wrappers() {
    let empty_donors = DonorPool::new();
    let numeric_src = "pub fn f(a: u64) -> u64 {\n    a + 9u64\n}\n";
    let mut saw_block = false;
    let mut saw_if_true = false;
    let mut saw_black_box = false;

    for seed in 0..40 {
        let out = mutate_blood_ast_op(numeric_src, &empty_donors, AstMutOp::WrapExpr, seed)
            .expect("WrapExpr should succeed");
        assert!(!ParsedBlood::parse(&out).unwrap().has_error());
        if out.contains("std.u64.black_box(") {
            saw_black_box = true;
        } else if out.contains("if true {") {
            saw_if_true = true;
        } else if out.contains("{ a + 9u64 }") || out.contains("{ 9u64 }") {
            saw_block = true;
        }
    }

    assert!(saw_block, "expected block wrapper across seeds");
    assert!(saw_if_true, "expected `if true` wrapper across seeds");
    assert!(
        saw_black_box,
        "expected `std.u64.black_box` wrapper across seeds"
    );
}

#[test]
fn utf8_multibyte_comments_and_strings_are_safe_in_mutator_and_reducer() {
    let unicode_src = r#"/// Loopback scenarios 1–9 — 中文注释
namespace utf8_demo

pub fn keep_me(x: u64) -> u64 {
    let label = "αβγ—marker_utf8"
    let n = x + 1u64
    let m = n + 2u64
    m
}

pub fn drop_me(y: u64) -> u64 {
    let s = "unused—日本語"
    y + 10u64
}
"#;
    let parsed = ParsedBlood::parse(unicode_src).expect("parse utf8");
    assert!(!parsed.has_error());

    let mut donors = DonorPool::new();
    donors.ingest_parsed(&parsed);
    let mutated = mutate_blood_ast(unicode_src, &donors, 77, 3).expect("mutate utf8");
    assert!(mutated.valid_cst);

    let (reduced, stats) =
        reduce_blood_cst(unicode_src, 100, |s| Ok(s.contains("marker_utf8"))).expect("reduce utf8");
    assert!(reduced.contains("marker_utf8"));
    assert!(!reduced.contains("drop_me"));
    assert!(!ParsedBlood::parse(&reduced).unwrap().has_error());
    assert!(stats.reduced_bytes < stats.original_bytes);
}

#[test]
fn reduce_blood_cst_exercises_clause_pruning_and_if_simplification() {
    let src = r#"@inline
pub fn check(x: u64, cond: bool) -> u64
    requires x < 100u64
    ensures x < 200u64
{
    defer { let _d: u64 = 1u64 }
    let m = match x {
        0u64 => 1u64,
        1u64 => 2u64,
        _ => x,
    }
    if cond {
        let keep_marker = m + 7u64
        keep_marker
    } else {
        0u64
    }
}
"#;
    assert!(!ParsedBlood::parse(src).unwrap().has_error());

    let (reduced, stats) =
        reduce_blood_cst(src, 200, |s| Ok(s.contains("keep_marker"))).expect("reduce");
    assert!(reduced.contains("keep_marker"));
    assert!(!reduced.contains("requires"));
    assert!(!reduced.contains("ensures"));
    assert!(!reduced.contains("@inline"));
    assert!(!reduced.contains("defer"));
    assert!(!reduced.contains("if cond"));
    assert!(!ParsedBlood::parse(&reduced).unwrap().has_error());
    assert!(
        stats
            .passes_applied
            .iter()
            .any(|p| p == "prune_optional_clauses"),
        "expected prune_optional_clauses in {:?}",
        stats.passes_applied
    );
    assert!(
        stats.passes_applied.iter().any(|p| p == "simplify_exprs"),
        "expected simplify_exprs in {:?}",
        stats.passes_applied
    );
}
