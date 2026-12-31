# BloodSmith v5 Roadmap — Coupled Declaration Graphs & Multi-Stage Oracles

This document records empirical lessons from our `blood 0.0.28` (`363cc03982c7`) fuzzing and real-world dogfooding sessions, along with the concrete next-stage improvements for BloodSmith.

---

## 1. Empirical Postmortem: Why v4 Missed `#13432` and `#13433`

During a 30-minute low-footprint `marathon` on `blood 0.0.28 @ 363cc03982c7`, BloodSmith v4 generated 584 differential programs with **0 compiler bugs**. Immediately afterward, writing real, mutually coupled Blood programs (`pingpong_net`, `audio_dsp`, `vfx_sdf`, `mini_opencv`, plus targeted cross-declaration probes) uncovered **2 brand-new, minimal upstream compiler bugs** within minutes:

- **[anomalyco/blood#13432](https://github.com/anomalyco/blood/issues/13432)**: Self-referential `struct`/`enum` field default calling a helper `fn`, inherent method, or `const` fails `[check]` with self-contradictory `type_mismatch: expected T, found T`.
- **[anomalyco/blood#13433](https://github.com/anomalyco/blood/issues/13433)**: Mutually recursive `struct`/`enum` family whose field default calls a helper `fn` or `const` fails `[contract]` with misleading `unsupported_type` on every member of the SCC.
- **[anomalyco/blood#13438](https://github.com/anomalyco/blood/issues/13438)**: C FFI `sret` calls (`extern service` and `@indirect` C callbacks returning `>16`-byte `@repr(C)` structs) emit LLVM 18's `writable` attribute (`ptr noalias nonnull writable sret(...)`), breaking builds on Clang 16/17 despite Blood's documented Clang 16+ support.
- **[anomalyco/blood#13501](https://github.com/anomalyco/blood/issues/13501)**: `@derive(std.JsonSchema)` with `@std.Json(flatten: true)` silently compiles across packages and leaks inaccessible `priv` field names/types into the emitted JSON schema (discovered via multi-package `workspace.blood` porting).
- **[anomalyco/blood#13502](https://github.com/anomalyco/blood/issues/13502)**: Guarded `match move` on a multi-payload enum (`Either { A(Boxed), B(Boxed) }`) is rejected by `[access]` with false `view_escapes`, while unguarded or single-payload guarded forms pass.
- **[anomalyco/blood#13616](https://github.com/anomalyco/blood/issues/13616)**: `@derive(std.JsonSchema)` silently drops `"default"` on refined fields with literal defaults (e.g. `pub ref_u64: WindMm = 80u64`), while emitting `"default"` on plain base-type fields and decoding them to `80` in `std.Json`.

**Root cause in BloodSmith v4**:
1. `bs-gen/src/synth` still composes mostly **intra-function sequential islands** (`acc = bs_mix(acc, <feature>)`) over acyclic, topologically-sorted declarations. It never builds mixed-kind declaration cycles (`struct`/`enum` ↔ field default `fn`/`const` ↔ mutually recursive sibling types).
2. `bs-exec` focuses on compile/execute/IR oracles and does not yet validate Blood's **multi-stage ecosystem protocols** (`--emit-header` + C/C++ compiler oracle, `blood lint --fix` / `blood rewrite` semantic preservation, `@derive` algebraic & JSON roundtrip laws, or incremental multi-file edits across SCC boundaries).

---

## 2. Planned Improvements for BloodSmith v5

### P0 — Cross-Declaration SCC Graph Generator (`crates/bs-gen/src/synth/decl_graph.rs`)
Replace purely acyclic type/function ordering with a randomized **declaration dependency graph** that deliberately constructs non-trivial strongly connected components (SCCs):
- **Mixed-kind SCCs**: Combine `struct`, `enum`, refined `type ... where`, `const`, free `fn`, inherent methods (`fn T.m`), `trait`, `impl`, `service`, and `layer` inside 2–5 node dependency cycles.
- **Field & generic default wiring**: Attach field defaults (`= helper()`, `= CONST`, `= Type.empty()`, `= .Variant`), parameter defaults, and default generic type arguments (`<T = ...>`) that point across SCC edges and back to `Self`.
- **Self/mutual recursion through containers**: Exercise `Vec<Self>`, `Option<Box<Self>>`, `(i32, Vec<Self>)`, `Map<str, Self>`, and mutually recursive `A -> Vec<B> -> Option<Box<A>>` graphs across both `[contract]` and `[check]`.
- **Diagnostic sanity oracle**: Flag any self-contradictory diagnostic (e.g., `expected X, found X` where both formatted types are identical) or blank/misleading `unsupported_type` cascade as an automatic finding even without a crash.

### P0 — Multi-Stage Compiler Protocol Oracles (`crates/bs-exec`)
Extend `bs-exec` beyond single-binary checksum comparison with four high-yield oracles:
1. **C/C++ FFI Header & ABI Harness Oracle**:
   - Generate `@repr(C)`, `@repr(C, u8)`, `@repr(C, union)`, `@align(N)`, and `@export("...")` items (including tricky identifiers, nested arrays/structs, `f16`/`simd`/large `sret` structs, and 10+ argument ABI spill boundaries).
   - Compile with `--emit cdylib --emit-header` and verify the emitted header under `clang -std=c99/c11 -Wall -Wextra -Werror` and `clang++ -std=c++17/c++20 -Werror`.
   - Link and run a tiny generated C driver calling the exported symbols to differentially check ABI layout, `sizeof`/`alignof`, and return values against Blood's native call result.
2. **`blood lint --fix` & `blood rewrite` Semantic Roundtrip Oracle**:
   - Run `blood lint --fix` (and `blood rewrite`) on valid generated/corpus programs.
   - Verify the rewritten program still passes `blood check` and produces a bit-exact execution result compared to the original program.
3. **Derive Algebraic & Serialization Roundtrip Oracle**:
   - Attach `@derive(Eq, Ord, Hash, Show, Default, std.Json, std.JsonSchema)` to generic, recursive, defaulted, and `r#keyword`-fielded types.
   - Assert generated properties at runtime: `Eq` reflexivity/symmetry, `Ord` antisymmetry/transitivity, `a == b => hash(a) == hash(b)`, and `Json.decode(Json.encode(v)) == v` (especially with field defaults and `omit_empty`).
4. **Incremental SCC-Perturbation Oracle (`inc_ast.rs` upgrade)**:
   - Place mutually recursive types, `impl`s, `const`s, and `service` layers across 4 files, then mutate one member inside an SCC (body edit, default edit, refinement edit, visibility/attribute edit) and compare incremental rebuild results/diagnostics against a clean build.

### P1 — Stateful Cross-Function Coupling (Moving Past `bs_mix` Islands)
- Generate small **coupled state machines** where multiple functions, closures, and tasks share and mutate structured state via `mut` views, `linear` tokens, `Shared<Mutex<T>>`, `Cell`, `Channel`/`Sink` across `fork`/`race`/`all`, `Arena` scopes, `defer`/`errdefer` rollbacks, and nested `provide` layer overrides.
- Compare deterministic trace checksums across `vm`, `llvm-dev`, `x64`, `llvm-rel`, `asan-dev`, `-Oz`, `--lto=thin`, and `wasm32`.

### P1 — Synth Generator Hygiene Fix
- Fix the rare `aliased_call_arguments` rejection observed in `crates/bs-gen/src/synth/stmt.rs` (`synth-prover`, `seed=2213`), where a generated call passed the same local both by view and by `mut` (`h5(v, ..., mut v)`).

### P2 — Coupled Domain Corpus Seeding (`bs-corpus`)
- Feed non-trivial dogfooding programs (protocol codecs, DSP/SIMD pipelines, SDF/FFI renderers, generic matrix kernels, AST interpreters, linear-resource state machines) into `bs-corpus`'s `tree-sitter-blood` `DonorPool` so CST structural splicing combines real coupled idioms rather than trivial single-function snippets.

---

## 3. Target High-Edge-Case Dogfooding Domains

When hand-writing new Blood programs to probe compiler edges and expand the `bs-corpus` donor pool, prioritize domains that force **orthogonal compiler subsystems to interact simultaneously**:
1. **Linear-resource transaction / state-machine engine** (`linear` tokens + `fails` + `errdefer` + `match` destructuring + loops) — stresses `compiler/own` linearity, CFG join paths, and partial-move unwinding.
2. **Typed query/expression optimizer with `where`-refined invariants** (`where` refinements + `Switch`/range narrowing + views/slices + generic `trait` passes + recursive `Box`/`Vec` AST) — stresses `compiler/prove`, `compiler/own` view lifetimes (`from { ... }`), and monomorphization.
3. **Hot-reload / plugin C-ABI bridge** (`@export` + `extern "C"` callbacks + `@repr(C, union)` + `std.Unsafe` + `--emit cdylib --emit-header` + ASan/UBSan) — stresses `compiler/check/foreign`, `compiler/emit` ABI lowering (`dev_x64` vs `llvm`), and header generation.
4. **Effectful actor/scheduler runtime with nested `service`/`layer` overrides** (nested `provide`, `fork`/`race`/`race_ok`, `Channel`, cancellation, `defer`, fallible service ops with default params) — stresses capability/evidence wiring, closure lifting, and async/task lowering.
5. **Streaming binary format / compression + JSON/Schema roundtrip codec** (`std.compress`, `std.crypto`, `std.bytes`, `@derive(std.Json, std.JsonSchema)`, raw `r#` fields, zero-copy `view [u8]` slices, `comptime`/const lookup tables) — stresses `compiler/derive`, `compiler/comptime`, slice views, and `vm` vs native parity.
6. **Custom `blood` `@deriver` / `quote` / `blood rewrite` metaprogramming tool** — stresses `compiler/derive`, `compiler/comptime`, `compiler/rewrite`, and macro hygiene across incremental cache boundaries.
