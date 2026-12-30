# BloodSmith

A Csmith-inspired random program generator, differential fuzzer, ownership-soundness hunter, and AST-level test-case reducer for the [Blood](https://github.com/anomalyco/blood) programming language.

## Why BloodSmith?

Blood is a self-hosting systems language featuring:
- Zero-RC compile-time ownership checking without explicit lifetime annotations (`compiler/own`),
- A certificate-checking BIR numeric verifier/prover (`compiler/prove`),
- Multiple independent execution backends (`--engine vm`, `BLOOD_DEV_BACKEND=x64`, `llvm --dev`, `llvm --release`, compile-time `const` evaluation, and Wasm32),
- Built-in memory-safety probes (`--asan`, `--tsan`, `--ubsan`, `--guard[=underflow]`, `BLOOD_RT_SCRUB=1`, `BLOOD_RT_NOCACHE=1`),
- Content-addressed incremental compilation (`store_v2`).

BloodSmith targets compiler bugs beyond fixed-template fuzzing across five dedicated campaigns:

1. **Campaign A — Ownership Soundness (`soundness`)**: Generates type-valid, `std.Unsafe`-free programs exercising views, slices, reborrows, partial field moves/refills, `match move`, `defer`/`errdefer`, `Arena`, `linear` types, and capturing closures, then executes every compiler-accepted program under `--asan`, `--guard=underflow`, `BLOOD_RT_SCRUB=1 BLOOD_RT_NOCACHE=1`, and `--engine vm`.
2. **Campaign B — BIR Prover & Checked Arithmetic (`prover`)**: Stresses default checked arithmetic, shifts, division, bounds checks, `requires`/`ensures`, refined `where` types, and loop induction guards across `vm` vs `llvm-rel` vs `x64`.
3. **Campaign C — Layout, Niche Packing, ABI & `const` Parity (`abi-diff`)**: Generates arbitrary recursive type DAGs (ZSTs, mixed-alignment structs, `@repr(C|transparent|uN)`, nested `Option` niches, `f16`, `simd<T, N>`, wide parameter lists) with Csmith-style state checksums compared across `vm`, `llvm-dev`, `llvm-rel`, `x64`, and compile-time `const` evaluation.
4. **Campaign D — Generics, Closures, Services/Layers & Concurrency (`effects-conc`)**: Stresses `?Discard` generics, `fails E` callbacks, stateful/forwarding `layer`s, `@derive` algebraic laws, and `scope`/`fork`/`all`/`race` (`Tasks.Deterministic` vs `PoolTasks` + `--tsan`).
5. **Campaign E — EMI & Incremental Soundness (`emi-inc`)**: Equivalence Modulo Inputs (dead-branch mutation & semantics-preserving transforms) plus multi-file warm-vs-cold cache checks.

## Architecture

```text
bloodsmith/
└── crates/
    ├── bs-ast/     # Typed Blood AST, type graph, and canonical pretty-printer
    ├── bs-gen/     # Deterministic scope/ownership-aware program generators
    ├── bs-exec/    # Batch packing, binary-search isolation, multi-oracle runner
    ├── bs-reduce/  # Two-stage reducer: typed AST reduction + line-level ddmin
    └── bs-cli/     # Parallel campaign runner, deduplication, and repro exporter
```

## Responsible Disclosure

- **Memory-safety / ownership soundness bugs in safe Blood code** (UAF, double-free, OOB, memory corruption without `std.Unsafe`) are reported **privately** via [GitHub Security Advisories](https://github.com/anomalyco/blood/security/advisories/new) per Blood's `SECURITY.md`.
- **Non-security miscompiles, ICEs, prover mismatches, and incremental cache bugs** are verified against the latest Blood `dev` & release, minimized to self-contained reproducers, deduplicated against existing issues, and reported cleanly without unsolicited patch dumps.

## Trophy Case

*(Coming soon — verified upstream issues & advisories discovered by BloodSmith will be tracked here after fix/disclosure.)*

## License

[MIT](LICENSE)
