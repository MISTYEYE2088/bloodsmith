# BloodSmith

A **Csmith-grade** strongly-typed AST fuzzer, **Profiled EMI** (Equivalence Modulo Inputs) differential engine, **multi-file AST incremental compilation soundness fuzzer**, and **multi-pass AST reducer** for the [Blood](https://github.com/anomalyco/blood) programming language.

## Architecture

BloodSmith mirrors the architecture of **Csmith** (Yang et al., PLDI 2011), **Orion/Athena/Hermes EMI** (Le et al., PLDI 2014), and **C-Reduce**, extended for Blood's unique no-lifetime ownership system, `service`/`layer` effects, `requires`/`ensures` contracts, compile-time `const` evaluation, and incremental build cache.

```text
crates/
├── bs-ast/      Strongly-typed Blood AST (Program, TypeTable, StructDef, EnumDef,
│                ServiceDef, LayerDef, FnDecl, Place, Block, Stmt, Expr, Pattern),
│                trap-free SafeMath prelude (all 8 int widths + finite f32/f64),
│                standalone & slotted-batch pretty-printer, AST complexity metrics
├── bs-gen/      Static-analysis generation context (GenCtx: scope stack, ownership/
│                view-lock/mut-aliasing rules 1–16, loop move barriers, defer/const/
│                needs/fails tracking), recursive Csmith AST synthesizer (csmith_ast),
│                Profiled EMI probe + Orion/Athena/Hermes mutator (emi), 4-file 16-axis
│                incremental AST mutator (inc_ast), plus targeted ABI/prover/SIMD/
│                ownership-graph/derive campaigns
├── bs-exec/     Multi-backend differential oracle runner (vm, llvm-dev, llvm-rel, x64,
│                asan-dev, asan-rel, guard, guard-underflow, scrub-dev, scrub-rel, ubsan),
│                batch bisector, EMI branch-hit profiler, `blood run --dev` oracle
├── bs-reduce/   C-Reduce-style multi-pass AST reducer (Zeller DDMin over consts, helpers,
│                and arbitrarily nested blocks; control-flow flattening; expression
│                simplification; unused service pruning) + incremental edit-chain minimizer
└── bs-cli/      `bloodsmith` CLI: verify-gen, hunt, hunt-emi, hunt-inc, reduce, emit
```

## Key Capabilities

1. **Strongly-Typed AST & Trap-Free SafeMath (`bs-ast`)**
   - Full `Program` IR with serializable JSON (`program.json`) shared across synthesis, EMI mutation, and AST reduction.
   - Pure Blood SafeMath prelude (`bs_safe_add_*` .. `bs_safe_shr_*` for `i8..i64` & `u8..u64`, `MIN / -1` & shift-mask guards, finite-clamped `f32`/`f64`, `bs_safe_idx`) verified directly against `blood test` in CI tests.
   - Slotted batch rendering packs multiple ASTs into one compilation unit to amortize native/x64 compile latency.

2. **Static-Analysis-Guided Csmith Synthesizer (`csmith_ast` + `ctx`)**
   - Generates acyclic random `TypeTable`s (nested structs with `@repr(C)`/`@align`/defaults, register- and sret-sized enums, error enums, `service`/`layer` delegation).
   - Synthesizes a pure `const`-eval parity kernel (`pub const CONST_PARITY == const_kernel(black_box(...))`) alongside a multi-function call DAG (`Borrow`, `Mut`, `Move`, `@inline`, `@overflow(wrap)`, fuel-bounded recursion, `needs`, `fails`, `requires`/`ensures`).
   - Enforces Blood ownership Rules 1–16 during generation (`Place::overlaps` disjoint-field view locking, Rule 3 NLL loan release, Rule 7 call non-aliasing, loop/defer move barriers).
   - Computes a Csmith `transparent_crc`-style recursive 64-bit checksum over every live variable, field, array element, enum variant, `Option`, `str`, and `Vec`.

3. **True Profiled EMI Differential Engine (`hunt-emi`)**
   - Instruments every `if`/`else` across `case_main` and non-const helper functions with a threaded `mut bs_emi_hits: u64` bitmask and profiles exact runtime execution in Blood's VM.
   - Applies **Orion** (dead-branch pruning), **Athena** (injecting live-variable-perturbing `while`/`for`/`match`/`defer`/SafeMath AST blocks into proven-dead branches), and **Hermes** (always-true opaque runtime control-flow splitting around live statements).
   - Batches `[orig, v0, ..., vK]` into one package and checks exact checksum equivalence across `vm`, `llvm-dev`, `llvm-rel`, and `x64`.

4. **4-File AST Incremental Soundness Fuzzer (`hunt-inc`)**
   - Applies 16 cross-file semantic and ABI-layout mutations (growing nested structs inside error enums across register/sret thresholds, `@repr(C)`/`@align(32)`, field reordering, transitive `const`-backed defaults, trait default method edits, layer delegation, cross-file function relocation).
   - Gives every backend mode its own isolated persistent warm store and compares against a cold oracle across both `blood test` and `blood run --dev`.
   - Automatically minimizes failing multi-step edit chains down to a minimal 2-step `(before -> after)` repro.

5. **Multi-Pass AST Reducer (`bs-reduce` / `bloodsmith reduce`)**
   - Fixed-point Zeller DDMin over declarations and arbitrarily nested blocks, control-flow flattening, expression simplification, and offline re-reduction of saved `program.json` repros.

## Verified Generator Quality Gate

Measured via `bloodsmith verify-gen` against `blood 0.0.26` (`--min-accept-pct 98 --min-non-trap-pct 95`):

| Campaign | `blood check` Acceptance | Trap-Free Runtime Values | Avg LOC | Quality Gate |
|---|---:|---:|---:|:---:|
| `csmith` (typed AST) | **100.0%** | **100.0%** | ~680 | PASS |
| `abi-diff` | **100.0%** | **100.0%** | ~331 | PASS |
| `prover` | **100.0%** | **100.0%** | ~272 | PASS |
| `simd-closure` | **100.0%** | **100.0%** | ~290 | PASS |
| `own-graph` | **100.0%** | **100.0%** | ~280 | PASS |
| `derive-roundtrip` | **100.0%** | **100.0%** | ~309 | PASS |

*(The `soundness` campaign additionally mixes intentionally adversarial ownership-violation probes with valid compositional cases.)*

## Usage

```bash
# Build & test (including SafeMath prelude verification on real Blood compiler)
cargo test --workspace
cargo build --release

# 1. Generator quality gate (Csmith test_csmith equivalent)
./target/release/bloodsmith verify-gen \
  --campaign csmith --compiler blood --seed 1 --count 64 --workers 4

# 2. Multi-backend Csmith differential hunt
./target/release/bloodsmith hunt \
  --campaign csmith --compiler blood \
  --seed 1 --count 512 --batch 8 --workers 4 \
  --modes vm,llvm-dev,llvm-rel,x64 --out ./repros-csmith

# 3. Profiled EMI differential hunt
./target/release/bloodsmith hunt-emi \
  --compiler blood --seed 1 --count 64 --variants 3 --workers 4 \
  --modes vm,llvm-dev,llvm-rel,x64 --out ./repros-emi

# 4. 4-file warm-vs-cold incremental cache soundness hunt (+ blood run --dev)
./target/release/bloodsmith hunt-inc \
  --compiler blood --seed 1 --count 64 --edits 5 --workers 4 \
  --modes vm,llvm-dev,x64 --check-dev-run --out ./repros-inc

# 5. Offline AST reduction of a saved repro
./target/release/bloodsmith reduce \
  --program ./repros-csmith/.../program.json \
  --compiler blood --modes vm,llvm-dev,llvm-rel,x64 \
  --max-calls 200 --out ./reduced-repro

# 6. Inspect a generated program or its typed AST JSON
./target/release/bloodsmith emit --campaign csmith --seed 42
./target/release/bloodsmith emit --campaign csmith --seed 42 --json-ast
```

## Responsible Disclosure

Any safe-Blood memory safety or ownership soundness bug discovered by BloodSmith MUST be reported privately via [Blood's GitHub Security Advisories](https://github.com/anomalyco/blood/security/advisories/new) and never committed to public repositories before upstream resolution.
