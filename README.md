# BloodSmith

A **clean-room, Csmith / YARPGen / EMI / C-Reduce-grade** automated compiler bug-finding platform for the [Blood](https://github.com/anomalyco/blood) programming language.

BloodSmith combines a **unified random-topology AST synthesizer** with static closed-interval integer analysis (emitting raw checked arithmetic and raw indexing alongside Blood's ownership Rules 1–16, generics, traits/blanket impls, refined types, `std.mem.Arena`, `service`/`layer` effects, and `Tasks.Deterministic == PoolTasks` structured concurrency), **Profiled EMI**, **Metamorphic `M1..M7` transforms + real-corpus mutation**, **4-file AST incremental cache soundness testing**, **linear-size compiler complexity/memory blowup probing**, a **9-pass AST/type-remapping reducer**, and a **git-SHA-cached disk-backed dev toolchain manager**.

## Architecture (v3 Clean-Room Workspace)

```text
crates/
├── bs-toolchain/ Git-SHA-keyed disk-cached Blood dev compiler builder
│                 (`~/.cache/bloodsmith/toolchains/<sha12>/`), manifest.json loader,
│                 disk-backed scratch `work_root` (never `/tmp` tmpfs), and automatic
│                 mixed-case host Clang triple wrapper (`bloodsmith-clang`) for ASan/UBSan
├── bs-ast/       Strongly-typed Blood AST (Program, TypeTable, RefinedDef, StructDef,
│                 EnumDef, TraitDef, ImplDef, ServiceDef, LayerDef, FnDecl, Place, Block,
│                 Stmt, Expr, Pattern, Box<T>, view T, from { origins }, errdefer, scope,
│                 fork, all, Closure, raw checked ops + SafeMath), standalone & slotted
│                 batch pretty-printer, AST complexity & structural diversity metrics
├── bs-gen/       Unified clean-room random-topology synthesizer (`synth/` — 5 profiles:
│                 `synth-full`, `synth-prover`, `synth-generics`, `synth-ownership`,
│                 `synth-concurrency`) with static integer `Interval` lattice & Blood
│                 ownership Rules 1–16 state machine; lockstep Profiled EMI (`emi.rs`);
│                 Metamorphic M1..M7 + real-corpus mutator (`metamorphic.rs`); 4-file AST
│                 incremental mutator (`inc_ast.rs`); negative soundness probes (`soundness.rs`)
├── bs-exec/      Multi-oracle runner (`vm`, `llvm-dev`, `llvm-rel`, `x64`, `asan-dev`,
│                 `asan-rel`, `ubsan`, `guard`, `guard-underflow`, `scrub-dev`, `scrub-rel`,
│                 `llvm-ir`, `llvm-ir-rel`, `wasm32`, `lto-thin`, `lint`), `opt -passes=verify`
│                 IR verifier, `/proc/<pid>/status` VmHWM + JSON `peak_rss_bytes` reader,
│                 batch bisector, EMI branch-hit profiler, `blood run --dev` oracle
├── bs-reduce/    9-pass fixed-point AST reducer (dead `refined`/`struct`/`enum` type
│                 pruning with full `StructId`/`EnumId`/`RefinedId` AST remapping, trait/
│                 impl/service+layer pruning, recursive block DDMin, CFG flattening,
│                 expression simplification, attr/contract stripping) + metamorphic
│                 (including M7 2-package split) and incremental edit-chain minimizers
└── bs-cli/       Modular `bloodsmith` CLI (`toolchain`, `verify-gen`, `hunt`, `hunt-emi`,
                  `hunt-meta`, `hunt-inc`, `hunt-blowup`, `marathon`, `reduce`, `emit`)
                  + crash-safe atomic `RunStore` (`io.rs`) with per-finding file drops
```

## Crash-Safe Per-Finding Output Layout

Every hunting command (`hunt`, `hunt-emi`, `hunt-meta`, `hunt-inc`, `hunt-blowup`, `marathon`) writes to `--out <run_dir>` with crash-safe atomic checkpoints (`--resume`) and drops **one standalone file per unique finding immediately upon detection**:

```text
<run_dir>/
├── config.json          # Resolved run configuration & Blood compiler version
├── state.json           # Atomically updated checkpoint (`next_seed`, dedup set, counters)
├── summary.json         # Atomically updated cumulative telemetry snapshot
├── events.jsonl         # Line-buffered append-only event stream
└── findings/            # Immediately populated: ONE standalone file per unique bug
    ├── BUG-0001-<fp8>-<campaign>-seed<S>.blood   # Minimized standalone Blood repro
    ├── BUG-0001-<fp8>-<campaign>-seed<S>.json    # Outcomes, diagnostics, typed Program AST
    ├── BUG-0002-<fp8>-inc-seed<S>-step<K>.md     # Multi-file incremental Markdown repro
    └── BUG-0002-<fp8>-inc-seed<S>-step<K>.json   # Full & minimized multi-file snapshots
```

## Verified Generator Quality Gate (`blood 0.0.28 #d3ba5c94`)

Measured via `bloodsmith verify-gen` (`seeds 100..115`, 16 seeds per profile, 80 programs total):

| Profile | Focus | `blood check` | Trap-Free | Avg Stmts | Avg Raw Checked Ops | Structural Diversity (uniq shapes/16) |
|---|---|---:|---:|---:|---:|---|
| `synth-full` | Full random-topology matrix across all features | **100.0%** | **100.0%** | 382 | 80.2 | stmt=16/16, raw_op=15/16 |
| `synth-prover` | Dense closed-interval raw `+ - * / % << >>` & `arr[i]` | **100.0%** | **100.0%** | 469 | 210.1 | stmt=15/16, raw_op=16/16 |
| `synth-generics` | Generic structs/enums, traits, blanket impls, closures | **100.0%** | **100.0%** | 231 | 56.0 | stmt=16/16, raw_op=14/16 |
| `synth-ownership` | Rules 1–16, `view`, `Arena`, `Box`, `errdefer`, slices | **100.0%** | **100.0%** | 223 | 41.7 | stmt=16/16, raw_op=14/16 |
| `synth-concurrency` | `Tasks.Deterministic == PoolTasks` (`scope`/`fork`/`all`) | **100.0%** | **100.0%** | 196 | 56.4 | stmt=15/16, raw_op=16/16 |

## Upstream Issues Discovered

- [anomalyco/blood#12378](https://github.com/anomalyco/blood/issues/12378) — Mixed-case Linux vendor triple (`x86_64-openEuler-linux-gnu`) breaks `--asan`/`--ubsan`/`--tsan`/`--pgo=generate` and is rejected by `--target`
- [anomalyco/blood#12600](https://github.com/anomalyco/blood/issues/12600) — `blood check` memory and time blow up as $O(D^2 \cdot E^2)$ for `defer`/`errdefer` with explicit `return`, `fail`, or `break` exits (2.17 GiB RSS at 288 LOC vs. 59 MiB for `defer + ?`)

## Usage

```bash
# Build & verify (0 warnings under clippy -D warnings)
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --release

# 0. Build & cache an optimized dev Blood toolchain on disk (never touches /tmp tmpfs)
./target/release/bloodsmith toolchain build-dev \
  --blood-repo /path/to/blood --seed-compiler blood --jobs 2
./target/release/bloodsmith toolchain status

# 1. Generator quality & structural diversity gate
./target/release/bloodsmith verify-gen \
  --campaign synth-prover --toolchain ~/.cache/bloodsmith/toolchains/latest.json \
  --seed 100 --count 32 --workers 4

# 2. Unified resumable multi-weapon marathon (synth + concurrency/ASan + EMI + M1..M7/wasm32 + incremental)
./target/release/bloodsmith marathon \
  --toolchain ~/.cache/bloodsmith/toolchains/latest.json \
  --duration 3600 --workers 4 --batch 8 \
  --modes vm,llvm-dev,llvm-rel,x64,llvm-ir,lto-thin,lint \
  --native-modes llvm-dev,llvm-rel,x64,asan-dev,llvm-ir \
  --meta-modes vm,llvm-ir,wasm32 \
  --inc-modes vm,llvm-dev,x64 \
  --out ./runs/marathon-01 --resume

# 3. Targeted single-weapon hunts
./target/release/bloodsmith hunt --campaign synth-full --toolchain ~/.cache/bloodsmith/toolchains/latest.json --count 256 --out ./runs/hunt-01
./target/release/bloodsmith hunt-emi --toolchain ~/.cache/bloodsmith/toolchains/latest.json --count 64 --variants 2 --out ./runs/emi-01
./target/release/bloodsmith hunt-meta --toolchain ~/.cache/bloodsmith/toolchains/latest.json --count 64 --modes vm,llvm-ir,wasm32 --out ./runs/meta-01
./target/release/bloodsmith hunt-inc --toolchain ~/.cache/bloodsmith/toolchains/latest.json --count 64 --edits 8 --check-dev-run --out ./runs/inc-01
./target/release/bloodsmith hunt-blowup --toolchain ~/.cache/bloodsmith/toolchains/latest.json --out ./runs/blowup-01

# 4. Offline 9-pass AST/type-remapping reduction on any dropped BUG-*.json artifact
./target/release/bloodsmith reduce \
  --program ./runs/marathon-01/findings/BUG-0001-*.json \
  --toolchain ~/.cache/bloodsmith/toolchains/latest.json \
  --modes vm,llvm-dev,llvm-rel,x64 --max-calls 200 --out ./reduced-repro
```

## Responsible Disclosure

Any safe-Blood memory safety or ownership soundness bug discovered by BloodSmith MUST be reported privately via [Blood's GitHub Security Advisories](https://github.com/anomalyco/blood/security/advisories/new) and never committed to public repositories before upstream resolution.
