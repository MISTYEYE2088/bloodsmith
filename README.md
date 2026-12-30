# BloodSmith

A **Csmith-grade** strongly-typed AST fuzzer, **Blood Ownership-Graph & Structured-Concurrency synthesizer**, **Profiled EMI** (Equivalence Modulo Inputs) differential engine, **multi-file AST incremental compilation soundness fuzzer**, **multi-pass AST reducer**, and **resumable marathon runner** for the [Blood](https://github.com/anomalyco/blood) programming language.

## Architecture

BloodSmith mirrors the architecture of **Csmith** (Yang et al., PLDI 2011), **Orion/Athena/Hermes EMI** (Le et al., PLDI 2014), and **C-Reduce**, extended for Blood's unique no-lifetime ownership rules (Rules 1–16), `std.mem.Arena`, `service`/`layer` effects, structured concurrency (`scope`/`fork`/`all`/`Atomic`/`Shared`/`Channel`/`par_map`), `requires`/`ensures` contracts, compile-time `const` evaluation, and incremental build cache.

```text
crates/
├── bs-ast/      Strongly-typed Blood AST (Program, TypeTable, StructDef, EnumDef,
│                ServiceDef, LayerDef, FnDecl, Place, Block, Stmt, Expr, Pattern,
│                Box<T>, view T, from { origins }, errdefer, scope, fork, all, Closure),
│                trap-free SafeMath prelude (all 8 int widths + finite f32/f64),
│                standalone & slotted-batch pretty-printer, AST complexity metrics
├── bs-gen/      Static-analysis generation context (GenCtx: scope stack, ownership/
│                view-lock/mut-aliasing rules 1–16, loop move barriers, defer/const/
│                needs/fails tracking), recursive Csmith AST synthesizer (csmith_ast),
│                Blood ownership-graph synthesizer (own_ast), structured concurrency
│                differential synthesizer (conc_ast & conc_pool), Profiled EMI engine
│                (emi), 4-file 16-axis incremental AST mutator (inc_ast), plus targeted
│                ABI/prover/SIMD/ownership-collection/derive/soundness campaigns
├── bs-exec/     Multi-backend differential oracle runner (vm, llvm-dev, llvm-rel, x64,
│                asan-dev, asan-rel, guard, guard-underflow, scrub-dev, scrub-rel, ubsan),
│                batch bisector, EMI branch-hit profiler, `blood run --dev` oracle
├── bs-reduce/   C-Reduce-style multi-pass AST reducer (Zeller DDMin over consts, helpers,
│                and arbitrarily nested blocks; control-flow flattening; expression
│                simplification; unused service pruning) + incremental edit-chain minimizer
└── bs-cli/      `bloodsmith` CLI (verify-gen, hunt, hunt-emi, hunt-inc, marathon,
                 reduce, emit) + crash-safe RunStore (`io.rs`) with atomic per-finding drops
```

## Redesigned Long-Run Input / Output Layout

Every hunting command (`hunt`, `hunt-emi`, `hunt-inc`, `marathon`) writes to a single self-contained run directory `--out <run_dir>` with crash-safe atomic checkpoints (`--resume`) and **drops one standalone file per unique finding immediately upon detection**:

```text
<run_dir>/
├── config.json          # Resolved run configuration & Blood compiler version
├── state.json           # Atomically updated checkpoint (`next_seed`, dedup set, counters)
├── summary.json         # Atomically updated cumulative telemetry snapshot
├── events.jsonl         # Line-buffered append-only event stream (`round`, `finding`, `finished`)
└── findings/            # Immediately populated: ONE standalone file per unique bug!
    ├── BUG-0001-<fp8>-<campaign>-seed<S>.blood   # Standalone Blood repro with full header comments
    ├── BUG-0001-<fp8>-<campaign>-seed<S>.json    # Outcomes, raw details, typed Program AST (for `reduce`)
    ├── BUG-0002-<fp8>-inc-seed<S>-step<K>.md     # Multi-file incremental standalone Markdown repro
    └── BUG-0002-<fp8>-inc-seed<S>-step<K>.json   # Full & minimized 2-step multi-file snapshots
```

## Verified Generator Quality Gate

Measured via `bloodsmith verify-gen` against `blood 0.0.26` (`--min-accept-pct 98 --min-non-trap-pct 95`):

| Campaign | Focus | `blood check` | Trap-Free | Avg LOC | Gate |
|---|---|---:|---:|---:|:---:|
| `csmith` | Typed-AST recursive Csmith + SafeMath + `const` parity | **100.0%** | **100.0%** | ~680 | PASS |
| `own-ast` | Blood Rules 3/4/5/8/11/12/13/14, `ViewHolder`, `Vec<view str>`, `Arena`, `Box`, `errdefer` | **100.0%** | **100.0%** | ~410 | PASS |
| `conc-ast` | `scope`/`fork`/`all`/`Atomic`/`Shared<Mutex>`/`Channel`/`par_map` (`Tasks.Deterministic`) | **100.0%** | **100.0%** | ~388 | PASS |
| `conc-pool` | Native differential: `Tasks.Deterministic == PoolTasks` (OS thread pool) | **100.0%** | **100.0%** | ~388 | PASS |
| `abi-diff` | Layout, `@repr(C)`, niche enums, `f16`/`f64`, ABI register/sret boundaries | **100.0%** | **100.0%** | ~331 | PASS |
| `prover` | BIR numeric prover & checked arithmetic / bounds elimination | **100.0%** | **100.0%** | ~272 | PASS |
| `simd-closure` | `std.simd.*`, `f16` edge bits, `@inline` closures + `fails E` | **100.0%** | **100.0%** | ~290 | PASS |
| `own-graph` | Folded sub-place ownership & `Map`/`OrderedMap`/`SoA`/`Bytes` churn | **100.0%** | **100.0%** | ~280 | PASS |
| `derive-roundtrip` | `@derive(std.Json, bind.Pack, Eq, Ord, Hash, Default, Show)` roundtrip laws | **100.0%** | **100.0%** | ~309 | PASS |

*(The `soundness` campaign additionally mixes intentionally adversarial ownership-violation probes with valid compositional cases.)*

## Usage

```bash
# Build & test (0 warnings under clippy -D warnings)
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --release

# 1. Generator quality gate
./target/release/bloodsmith verify-gen \
  --campaign csmith --compiler blood --seed 1 --count 64 --workers 4

# 2. Long-running resumable marathon (rotates all campaigns + EMI + Incremental + PoolTasks)
./target/release/bloodsmith marathon \
  --compiler blood \
  --duration 3600 --workers 4 --batch 8 \
  --modes vm,llvm-dev,llvm-rel,x64 \
  --native-modes llvm-dev,x64,asan-dev \
  --out ./runs/marathon-01 --resume

# 3. Targeted single-campaign hunt (also resumable, drops per-finding files into <out>/findings/)
./target/release/bloodsmith hunt \
  --campaign own-ast --compiler blood \
  --seed 1 --count 512 --batch 8 --workers 4 \
  --modes vm,asan-dev,guard-underflow,x64 --out ./runs/own-hunt --resume

# 4. Profiled EMI differential hunt
./target/release/bloodsmith hunt-emi \
  --compiler blood --seed 1 --count 64 --variants 3 --workers 4 \
  --modes vm,llvm-dev,llvm-rel,x64 --out ./runs/emi-hunt --resume

# 5. 4-file warm-vs-cold incremental cache soundness hunt (+ blood run --dev)
./target/release/bloodsmith hunt-inc \
  --compiler blood --seed 1 --count 64 --edits 5 --workers 4 \
  --modes vm,llvm-dev,x64 --check-dev-run --out ./runs/inc-hunt --resume

# 6. Offline AST reduction of any dropped BUG-*.json finding
./target/release/bloodsmith reduce \
  --program ./runs/marathon-01/findings/BUG-0001-*.json \
  --compiler blood --modes vm,llvm-dev,llvm-rel,x64 \
  --max-calls 200 --out ./reduced-repro
```

## Responsible Disclosure

Any safe-Blood memory safety or ownership soundness bug discovered by BloodSmith MUST be reported privately via [Blood's GitHub Security Advisories](https://github.com/anomalyco/blood/security/advisories/new) and never committed to public repositories before upstream resolution.
