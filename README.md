# BloodSmith

An automated compiler fuzzing, differential testing, and bug-minimization toolkit for the [Blood](https://github.com/anomalyco/blood) programming language.

BloodSmith combines a strongly-typed random AST synthesizer, compiler-side LLVM SanitizerCoverage (`trace-pc-guard`) feedback, a `tree-sitter-blood` CST corpus mutator, Profiled EMI, Metamorphic `M1..M7` transforms, 4-file incremental compilation testing, linear-size complexity/RSS blowup probing, and multi-pass AST/CST reducers across an 8-crate Rust workspace.

## Architecture (8-Crate Workspace)

```text
crates/
├── bs-toolchain/ Git-SHA-keyed disk-cached Blood dev compiler builder
│                 (`~/.cache/bloodsmith/toolchains/<sha12>/`), `--coverage` builder
│                 injecting LLVM SanitizerCoverage (`trace-pc-guard`) + lock-free
│                 `BSCOV001` bitset runtime (`blood-cov`), disk-backed `work_root`,
│                 process-group timeout isolation, and mixed-case Clang triple wrapper
├── bs-cov/       Compiler-side `BSCOV001` snapshot reader, resumable `BSGCOV01` global
│                 edge-frequency bitmap (`GlobalCoverage`), rare-edge evolutionary
│                 `CorpusQueue`, and UCB1 `CampaignPowerSchedule`
├── bs-corpus/    Upstream `tree-sitter-blood` grammar parser (compiled via `cc` with
│                 pinned `tree-sitter-cli@0.25.10` or offline `BLOODSMITH_TS_BLOOD_PARSER_DIR`),
│                 real-corpus loader & 28-kind CST `DonorPool`, 14-operator CST mutator
│                 enforcing `!has_error()`, and 5-pass CST structural delta reducer
├── bs-ast/       Strongly-typed Blood AST (`Program`, `TypeTable`, refined/generic/trait/
│                 impl/service/layer/closure/scope/fork/all, raw checked ops + SafeMath),
│                 standalone & slotted batch pretty-printer, AST complexity/diversity stats
├── bs-gen/       Unified random-topology synthesizer (`synth/` — 5 profiles: `synth-full`,
│                 `synth-prover`, `synth-generics`, `synth-ownership`, `synth-concurrency`)
│                 with static closed-interval integer analysis & ownership tracking;
│                 Profiled EMI (`emi.rs`); Metamorphic `M1..M7` (`metamorphic.rs`);
│                 4-file incremental AST generator (`inc_ast.rs`); negative probes (`soundness.rs`)
├── bs-exec/      16-oracle runner (`vm`, `llvm-dev`, `llvm-rel`, `x64`, `asan-dev`, `asan-rel`,
│                 `ubsan`, `guard`, `guard-underflow`, `scrub-dev`, `scrub-rel`, `llvm-ir`,
│                 `llvm-ir-rel`, `wasm32`, `lto-thin`, `lint`), `opt -passes=verify`,
│                 coverage-traced execution, bounded capture & POSIX process-group timeouts
├── bs-reduce/    9-pass fixed-point AST reducer (dead type pruning with full ID remapping,
│                 trait/impl/service pruning, recursive block DDMin, CFG flattening,
│                 expression simplification, contract/attr stripping) + metamorphic &
│                 incremental minimizers
└── bs-cli/       CLI (`toolchain`, `verify-gen`, `hunt`, `hunt-emi`, `hunt-meta`,
                  `hunt-inc`, `hunt-corpus`, `hunt-blowup`, `marathon`, `reduce`, `emit`)
                  + crash-consistent atomic `RunStore` (`io.rs`)
```

## Crash-Consistent Output & Resume Layout

Every hunting command writes to `--out <run_dir>` and drops one standalone file per unique finding immediately upon detection:

```text
<run_dir>/
├── config.json           # Immutable initial run configuration (never silently overwritten on --resume)
├── state.json            # Atomic checkpoint (`next_seed` watermark committed only after chunk findings drop)
├── summary.json          # Atomic cumulative telemetry snapshot
├── coverage_state.bin    # Resumable global compiler edge-frequency bitmap (`BSGCOV01`)
├── coverage_summary.json # Covered/total compiler edges, rarity counts, discovery rate
├── power_schedule.json   # Per-weapon UCB1 energy multipliers & yield history
├── corpus_queue.json     # Evolutionary real-corpus + cross-pollinated synth queue
├── events.jsonl          # Append-only event stream (including `resume_session` audit records)
└── findings/             # One standalone repro + JSON artifact per unique finding
```

**Resume guarantees**:
- `--resume` refuses to start if `state.json`, `config.json`, `coverage_state.bin`, `power_schedule.json`, or `corpus_queue.json` is corrupt (never silently overwriting damaged history).
- `--resume` verifies compiler version and run mode match the checkpoint, preserves the original `config.json`, and logs each resume into `events.jsonl`.
- `next_seed` advances only after all findings in the current chunk are written to disk; mid-chunk crashes replay safely with fingerprint deduplication.

## Building & Testing

### Offline / Reproducible `bs-corpus` Build
`crates/bs-corpus/build.rs` compiles `tree-sitter-blood` from the vendored grammar (`vendor/tree-sitter-blood/`) using:
1. `BLOODSMITH_TS_BLOOD_PARSER_DIR` (optional offline directory containing pre-generated `parser.c` and `tree_sitter/parser.h`, requiring no Node.js), else
2. Atomic SHA-256 cache under `~/.cache/bloodsmith/ts-blood-cache/<sha12>/` (generated once via pinned `npx --yes tree-sitter-cli@0.25.10 generate`).

### Verification Commands

```bash
# 1. Deterministic offline checks (CI gate — zero external Blood binary dependency)
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked

# 2. Live Blood compiler integration tests (fail loudly if Blood toolchain is missing)
cargo test --workspace --locked -- --ignored --nocapture

# 3. Release binary
cargo build --release --locked --bin bloodsmith
```

## Resource Guidelines (16 GiB / WSL Hosts)

Building Blood from source or running high-concurrency fuzzing can exhaust memory on 16 GiB hosts:
- Use `--jobs 1` when building toolchains with `bloodsmith toolchain build-dev --coverage` (SanitizerCoverage LLVM IR compilation peaks at ~5–6 GiB per job).
- Use `--workers 2 --jobs 1` (optionally under `nice -n 15`) for sustained fuzzing runs on 16 GiB machines to keep peak RAM under ~3 GiB and keep the host responsive.

## Usage Examples

```bash
# Build and cache a dev Blood compiler (add `--coverage` for SanitizerCoverage `blood-cov`)
./target/release/bloodsmith toolchain build-dev \
  --blood-repo /path/to/blood --seed-compiler blood --jobs 1
./target/release/bloodsmith toolchain status

# Low-footprint resumable multi-weapon marathon
nice -n 15 ./target/release/bloodsmith marathon \
  --toolchain ~/.cache/bloodsmith/toolchains/latest.json \
  --corpus-dir /path/to/blood/examples \
  --duration 1800 --workers 2 --jobs 1 --round-size 12 --batch 4 \
  --modes vm,llvm-dev,x64,llvm-ir,wasm32,lint \
  --native-modes llvm-dev,x64,asan-dev \
  --inc-every 6 --emi-every 4 --meta-every 3 --conc-every 3 --corpus-every 2 \
  --out ./runs/marathon-01 --resume

# Dedicated coverage-guided CST corpus hunt
nice -n 15 ./target/release/bloodsmith hunt-corpus \
  --toolchain ~/.cache/bloodsmith/toolchains/latest.json \
  --corpus-dir /path/to/blood/examples \
  --seed-from-synth 48 --duration 1800 --workers 2 --jobs 1 \
  --modes vm,llvm-dev,x64,llvm-ir,wasm32,lint \
  --out ./runs/corpus-01 --resume
```

## Upstream Issues Discovered

- [anomalyco/blood#12378](https://github.com/anomalyco/blood/issues/12378) — Mixed-case Linux vendor triple (`x86_64-openEuler-linux-gnu`) breaks `--asan`/`--ubsan`/`--tsan`/`--pgo=generate` and is rejected by `--target`
- [anomalyco/blood#12600](https://github.com/anomalyco/blood/issues/12600) — `blood check` memory and time blow up as $O(D^2 \cdot E^2)$ for `defer`/`errdefer` with explicit `return`, `fail`, or `break` exits
- [anomalyco/blood#13432](https://github.com/anomalyco/blood/issues/13432) — Self-referential struct or enum field default via `fn` or `const` fails `[check]` with self-contradictory `expected T, found T`
- [anomalyco/blood#13433](https://github.com/anomalyco/blood/issues/13433) — Mutually recursive structs with a helper `fn` or `const` field default fail `[contract]` with misleading `unsupported_type`
- [anomalyco/blood#13438](https://github.com/anomalyco/blood/issues/13438) — C FFI `sret` calls (`extern service` and `@indirect` callbacks returning `>16`-byte structs) emit LLVM 18's `writable` attribute, breaking builds with Clang 16/17
- [anomalyco/blood#13501](https://github.com/anomalyco/blood/issues/13501) — `@derive(std.JsonSchema)` with `@std.Json(flatten: true)` silently compiles and exposes `priv` fields of structs from another package
- [anomalyco/blood#13502](https://github.com/anomalyco/blood/issues/13502) — Guarded `match move` on a multi-payload enum fails `[access]` with `view_escapes`
- [anomalyco/blood#13616](https://github.com/anomalyco/blood/issues/13616) — `@derive(std.JsonSchema)` silently drops `"default"` on refined fields with literal defaults

## Roadmap

See [docs/ROADMAP_V5.md](docs/ROADMAP_V5.md) for the v5 plan (cross-declaration SCC graph synthesis, C-header/lint-fix/derive multi-stage oracles, stateful cross-function coupling, and high-edge-case corpus domains).

## Responsible Disclosure

Any safe-Blood memory safety or ownership soundness bug discovered by BloodSmith must be reported privately via [Blood's GitHub Security Advisories](https://github.com/anomalyco/blood/security/advisories/new) and never committed publicly before upstream resolution.
