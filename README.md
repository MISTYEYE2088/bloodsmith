# BloodSmith

A **clean-room, coverage-guided, Csmith / YARPGen / EMI / AFLFast / C-Reduce-grade** automated compiler bug-finding platform for the [Blood](https://github.com/anomalyco/blood) programming language.

BloodSmith pairs a **unified random-topology AST synthesizer** (with static closed-interval integer analysis emitting raw checked arithmetic & raw indexing, Blood ownership Rules 1–16, generics, traits/blanket impls, refined types, `std.mem.Arena`, `service`/`layer` effects, and `Tasks.Deterministic == PoolTasks` structured concurrency) with **real compiler-side LLVM SanitizerCoverage (`trace-pc-guard`) feedback**, **AFLFast / UCB1 power scheduling**, **real `tree-sitter-blood` parser-AST corpus mutation & cross-file subtree splicing**, **Profiled EMI**, **Metamorphic `M1..M7` transforms**, **4-file AST incremental cache soundness testing**, **linear-size compiler complexity/memory blowup probing**, and **9-pass AST + 5-pass CST structural reducers**.

## Architecture (v4 Clean-Room 8-Crate Workspace)

```text
crates/
├── bs-toolchain/ Git-SHA-keyed disk-cached Blood dev compiler builder
│                 (`~/.cache/bloodsmith/toolchains/<sha12>/`), `--coverage` builder
│                 injecting LLVM SanitizerCoverage (`trace-pc-guard`) + lock-free
│                 `BSCOV001` bitset runtime (`blood-cov`) with zero upstream patches,
│                 disk-backed `work_root` (never `/tmp` tmpfs), and automatic mixed-case
│                 host Clang triple wrapper (`bloodsmith-clang`) for ASan/UBSan
├── bs-cov/       Compiler-side `BSCOV001` coverage snapshot reader, global edge-frequency
│                 bitmap (`GlobalCoverage`, resumable `BSGCOV01` checkpoint), AFLFast
│                 rare-edge evolutionary `CorpusQueue`, and UCB1 multi-arm bandit
│                 `CampaignPowerSchedule` for marathon energy allocation
├── bs-corpus/    Official upstream `tree-sitter-blood` C parser compiled into Rust,
│                 real-corpus loader & typed CST `DonorPool` (28 node kinds), 14-operator
│                 structure-aware CST mutator & cross-file subtree splicer (validating
│                 `!has_error()` after every edit), and 5-pass CST structural delta reducer
├── bs-ast/       Strongly-typed Blood AST (Program, TypeTable, RefinedDef, StructDef,
│                 EnumDef, TraitDef, ImplDef, ServiceDef, LayerDef, FnDecl, Place, Block,
│                 Stmt, Expr, Pattern, Box<T>, view T, from { origins }, errdefer, scope,
│                 fork, all, Closure, raw checked ops + SafeMath), standalone & slotted
│                 batch pretty-printer, AST complexity & structural diversity metrics
├── bs-gen/       Unified clean-room random-topology synthesizer (`synth/` — 5 profiles:
│                 `synth-full`, `synth-prover`, `synth-generics`, `synth-ownership`,
│                 `synth-concurrency`) with static integer `Interval` lattice & Blood
│                 ownership Rules 1–16 state machine; lockstep Profiled EMI (`emi.rs`);
│                 Metamorphic M1..M7 (`metamorphic.rs`); 4-file AST incremental mutator
│                 (`inc_ast.rs`); negative soundness probes (`soundness.rs`)
├── bs-exec/      16-oracle runner (`vm`, `llvm-dev`, `llvm-rel`, `x64`, `asan-dev`,
│                 `asan-rel`, `ubsan`, `guard`, `guard-underflow`, `scrub-dev`, `scrub-rel`,
│                 `llvm-ir`, `llvm-ir-rel`, `wasm32`, `lto-thin`, `lint`), `opt -passes=verify`,
│                 `run_check_with_coverage` & `run_mode_with_coverage` (`blood-cov`),
│                 `/proc/<pid>/status` VmHWM + JSON `peak_rss_bytes`, batch bisector
├── bs-reduce/    9-pass fixed-point AST reducer (dead `refined`/`struct`/`enum` type
│                 pruning with full `StructId`/`EnumId`/`RefinedId` AST remapping, trait/
│                 impl/service+layer pruning, recursive block DDMin, CFG flattening,
│                 expression simplification, attr/contract stripping) + metamorphic
│                 (including M7 2-package split) and incremental edit-chain minimizers
└── bs-cli/       Modular `bloodsmith` CLI (`toolchain`, `verify-gen`, `hunt`, `hunt-emi`,
                  `hunt-meta`, `hunt-inc`, `hunt-corpus`, `hunt-blowup`, `marathon`,
                  `reduce`, `emit`) + crash-safe atomic `RunStore` (`io.rs`)
```

## Crash-Safe Per-Finding & Coverage Output Layout

Every hunting command writes to `--out <run_dir>` with crash-safe atomic checkpoints (`--resume`) and drops **one standalone file per unique finding immediately upon detection**:

```text
<run_dir>/
├── config.json           # Resolved run configuration & Blood compiler version
├── state.json            # Atomically updated checkpoint (`next_seed`, dedup set, counters)
├── summary.json          # Atomically updated cumulative telemetry snapshot
├── coverage_state.bin    # Resumable global compiler edge-frequency bitmap (`BSGCOV01`)
├── coverage_summary.json # Live covered/total compiler edges, rarity counts, discovery rate
├── power_schedule.json   # UCB1 per-weapon adaptive energy multipliers & yield history
├── corpus_queue.json     # Evolutionary AFLFast real-corpus + cross-pollinated synth queue
├── events.jsonl          # Line-buffered append-only event stream
└── findings/             # Immediately populated: ONE standalone file per unique bug
    ├── BUG-0001-<fp8>-<campaign>-seed<S>.blood   # Minimized standalone Blood repro
    ├── BUG-0001-<fp8>-<campaign>-seed<S>.json    # Outcomes, diagnostics, typed AST / CST info
    ├── BUG-0002-<fp8>-inc-seed<S>-step<K>.md     # Multi-file incremental Markdown repro
    └── BUG-0002-<fp8>-inc-seed<S>-step<K>.json   # Full & minimized multi-file snapshots
```

## Upstream Issues Discovered

- [anomalyco/blood#12378](https://github.com/anomalyco/blood/issues/12378) — Mixed-case Linux vendor triple (`x86_64-openEuler-linux-gnu`) breaks `--asan`/`--ubsan`/`--tsan`/`--pgo=generate` and is rejected by `--target`
- [anomalyco/blood#12600](https://github.com/anomalyco/blood/issues/12600) — `blood check` memory and time blow up as $O(D^2 \cdot E^2)$ for `defer`/`errdefer` with explicit `return`, `fail`, or `break` exits (2.17 GiB RSS at 288 LOC vs. 59 MiB for `defer + ?`)

## Usage

```bash
# Build & verify (0 warnings under clippy -D warnings, 107/107 tests)
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --release

# 0. Build fast dev Blood + LLVM SanitizerCoverage-instrumented `blood-cov` on disk
./target/release/bloodsmith toolchain build-dev \
  --blood-repo /path/to/blood --seed-compiler blood --jobs 2
./target/release/bloodsmith toolchain build-dev \
  --blood-repo /path/to/blood --seed-compiler blood --jobs 2 --coverage
./target/release/bloodsmith toolchain status

# 1. Coverage-guided evolutionary `tree-sitter-blood` real-corpus AST hunt
./target/release/bloodsmith hunt-corpus \
  --toolchain ~/.cache/bloodsmith/toolchains/latest.json \
  --corpus-dir /path/to/blood/examples,/path/to/blood/apps \
  --seed-from-synth 16 --duration 600 --workers 4 \
  --modes vm,llvm-dev,x64,llvm-ir,wasm32,lint \
  --out ./runs/corpus-01 --resume

# 2. Unified coverage-guided + UCB1-scheduled 6-weapon marathon
./target/release/bloodsmith marathon \
  --toolchain ~/.cache/bloodsmith/toolchains/latest.json \
  --corpus-dir /path/to/blood/examples,/path/to/blood/apps \
  --duration 3600 --workers 4 --batch 8 \
  --modes vm,llvm-dev,llvm-rel,x64,llvm-ir,lto-thin,lint \
  --native-modes llvm-dev,llvm-rel,x64,asan-dev,llvm-ir \
  --meta-modes vm,llvm-ir,wasm32 \
  --inc-modes vm,llvm-dev,x64 \
  --out ./runs/marathon-01 --resume

# 3. Generator quality & structural diversity gate
./target/release/bloodsmith verify-gen \
  --campaign synth-prover --toolchain ~/.cache/bloodsmith/toolchains/latest.json \
  --seed 100 --count 32 --workers 4

# 4. Offline 9-pass AST reduction on any dropped BUG-*.json artifact
./target/release/bloodsmith reduce \
  --program ./runs/marathon-01/findings/BUG-0001-*.json \
  --toolchain ~/.cache/bloodsmith/toolchains/latest.json \
  --modes vm,llvm-dev,llvm-rel,x64 --max-calls 200 --out ./reduced-repro
```

## Responsible Disclosure

Any safe-Blood memory safety or ownership soundness bug discovered by BloodSmith MUST be reported privately via [Blood's GitHub Security Advisories](https://github.com/anomalyco/blood/security/advisories/new) and never committed to public repositories before upstream resolution.
