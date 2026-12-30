//! Native LLVM SanitizerCoverage (`trace-pc-guard`) runtime and Clang wrapper.
//!
//! Generates a thread-safe C coverage runtime (`bs_sancov_rt.c` -> `bs_sancov_rt.o`)
//! and an executable POSIX `clang` wrapper (`bloodsmith-sancov-cc`) that injects
//! `-fsanitize-coverage=trace-pc-guard` when compiling LLVM IR (`.ll`/`.bc`) and
//! links `bs_sancov_rt.o` into coverage-instrumented Blood compiler binaries.

use crate::fs_util::{absolutize, atomic_write_file, next_tmp_seq};
use crate::process::{format_failure_diagnostics, run_command_with_timeout};
use crate::wrapper::{
    is_wrapper_up_to_date, needs_vendor_lowercase_triple, probe_clang_dumpmachine,
    shell_single_quote, vendor_unknown_triple, vendorless_triple, WRAPPER_DIR_NAME,
};
use anyhow::{bail, Context, Result};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

/// Environment variable specifying the output file path for `BSCOV001` coverage dumps.
pub const COV_OUT_ENV: &str = "BLOODSMITH_COV_OUT";

/// 8-byte binary header magic identifying a BloodSmith SanitizerCoverage bitset file.
pub const COV_MAGIC: &[u8; 8] = b"BSCOV001";

const SANCOV_RT_C_NAME: &str = "bs_sancov_rt.c";
const SANCOV_RT_O_NAME: &str = "bs_sancov_rt.o";
const SANCOV_WRAPPER_BIN_NAME: &str = "bloodsmith-sancov-cc";
pub(crate) const SANCOV_COMPILE_TIMEOUT: Duration = Duration::from_secs(60);

const SANCOV_RT_C: &str = r#"/* BloodSmith SanitizerCoverage (trace-pc-guard) runtime.
 * Thread-safe edge hit recording with atomic BSCOV001 bitset dump on exit.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <unistd.h>

#define MAX_EDGES (1u << 22)

static uint8_t g_hits[MAX_EDGES];
static uint32_t g_total_edges = 0u;

void __sanitizer_cov_trace_pc_guard_init(uint32_t *start, uint32_t *stop) {
    if (start == stop || *start) {
        return;
    }
    for (uint32_t *x = start; x < stop; x++) {
        uint32_t id = __sync_add_and_fetch(&g_total_edges, 1u);
        *x = (id < MAX_EDGES) ? id : 0u;
    }
}

void __sanitizer_cov_trace_pc_guard(uint32_t *guard) {
    uint32_t id = *guard;
    if (id && id < MAX_EDGES) {
        if (!__atomic_load_n(&g_hits[id], __ATOMIC_RELAXED)) {
            __atomic_store_n(&g_hits[id], 1u, __ATOMIC_RELAXED);
        }
    }
}

static void bs_write_le32(uint8_t dst[4], uint32_t v) {
    dst[0] = (uint8_t)(v & 0xffu);
    dst[1] = (uint8_t)((v >> 8) & 0xffu);
    dst[2] = (uint8_t)((v >> 16) & 0xffu);
    dst[3] = (uint8_t)((v >> 24) & 0xffu);
}

__attribute__((destructor))
static void bs_sancov_dump(void) {
    const char *out_path = getenv("BLOODSMITH_COV_OUT");
    if (!out_path || out_path[0] == '\0') {
        return;
    }

    uint32_t n = __atomic_load_n(&g_total_edges, __ATOMIC_ACQUIRE);
    if (n >= MAX_EDGES) {
        n = MAX_EDGES - 1u;
    }

    size_t bitset_len = ((size_t)n + 8u) / 8u;
    uint8_t *bits = (uint8_t *)calloc(bitset_len, 1u);
    if (!bits) {
        return;
    }

    uint32_t hit_count = 0u;
    for (uint32_t i = 1u; i <= n; i++) {
        if (__atomic_load_n(&g_hits[i], __ATOMIC_RELAXED)) {
            bits[i >> 3] |= (uint8_t)(1u << (i & 7u));
            hit_count++;
        }
    }

    size_t path_len = strlen(out_path);
    size_t tmp_cap = path_len + 32u;
    char *tmp_path = (char *)malloc(tmp_cap);
    if (!tmp_path) {
        free(bits);
        return;
    }

    int written = snprintf(tmp_path, tmp_cap, "%s.tmp.%lu", out_path, (unsigned long)getpid());
    if (written < 0 || (size_t)written >= tmp_cap) {
        free(tmp_path);
        free(bits);
        return;
    }

    FILE *f = fopen(tmp_path, "wb");
    if (!f) {
        free(tmp_path);
        free(bits);
        return;
    }

    uint8_t hdr[16];
    memcpy(hdr, "BSCOV001", 8u);
    bs_write_le32(hdr + 8, n);
    bs_write_le32(hdr + 12, hit_count);

    int ok = (fwrite(hdr, 1u, sizeof(hdr), f) == sizeof(hdr)) &&
             (fwrite(bits, 1u, bitset_len, f) == bitset_len);
    if (fclose(f) != 0) {
        ok = 0;
    }

    if (ok) {
        if (rename(tmp_path, out_path) != 0) {
            unlink(tmp_path);
        }
    } else {
        unlink(tmp_path);
    }

    free(tmp_path);
    free(bits);
}
"#;

const SANCOV_WRAPPER_BODY: &str = r#"
if [ "$#" -eq 0 ]; then
    exec clang
fi

is_compile=0
has_ir=0
has_sanitize=0

for arg in "$@"; do
    case "$arg" in
        '-###'|--version|-dumpmachine|-print-*|-E|-M|-MM)
            exec clang "$@"
            ;;
        -c)
            is_compile=1
            ;;
        *.ll|*.bc)
            has_ir=1
            ;;
        -fsanitize=*)
            has_sanitize=1
            ;;
    esac
done

if [ -n "$HOST_TRIPLE" ] && [ "$has_sanitize" -eq 1 ]; then
    count=$#
    i=0
    next_is_target=0
    while [ "$i" -lt "$count" ]; do
        arg=$1
        shift
        i=$((i + 1))
        if [ "$next_is_target" -eq 1 ]; then
            next_is_target=0
            case "$arg" in
                "$LOWER_TRIPLE"|"$UNKNOWN_TRIPLE"|"$SHORT_TRIPLE")
                    if [ -n "$arg" ]; then
                        arg="$HOST_TRIPLE"
                    fi
                    ;;
            esac
            set -- "$@" "$arg"
        elif [ "$arg" = "-target" ] || [ "$arg" = "--target" ]; then
            next_is_target=1
            set -- "$@" "$arg"
        else
            case "$arg" in
                --target=*)
                    val=${arg#--target=}
                    case "$val" in
                        "$LOWER_TRIPLE"|"$UNKNOWN_TRIPLE"|"$SHORT_TRIPLE")
                            if [ -n "$val" ]; then
                                arg="--target=$HOST_TRIPLE"
                            fi
                            ;;
                    esac
                    ;;
                -target=*)
                    val=${arg#-target=}
                    case "$val" in
                        "$LOWER_TRIPLE"|"$UNKNOWN_TRIPLE"|"$SHORT_TRIPLE")
                            if [ -n "$val" ]; then
                                arg="-target=$HOST_TRIPLE"
                            fi
                            ;;
                    esac
                    ;;
            esac
            set -- "$@" "$arg"
        fi
    done
fi

if [ "$is_compile" -eq 1 ]; then
    if [ "$has_ir" -eq 1 ]; then
        exec clang -fsanitize-coverage=trace-pc-guard "$@"
    fi
    exec clang "$@"
fi

exec clang "$@" "$RT_OBJ"
"#;

/// Ensures the SanitizerCoverage C runtime object (`<cache_root>/wrappers/bs_sancov_rt.o`)
/// and executable `0o755` POSIX shell wrapper (`<cache_root>/wrappers/bloodsmith-sancov-cc`)
/// exist and are up to date.
///
/// Recompilation of `bs_sancov_rt.o` is skipped when `bs_sancov_rt.c` already
/// matches the embedded source and `bs_sancov_rt.o` is present and non-empty.
pub fn ensure_sancov_cc_wrapper(cache_root: &Path) -> Result<PathBuf> {
    ensure_sancov_cc_wrapper_with_timeout(cache_root, SANCOV_COMPILE_TIMEOUT)
}

pub(crate) fn ensure_sancov_cc_wrapper_with_timeout(
    cache_root: &Path,
    timeout: Duration,
) -> Result<PathBuf> {
    let cache_root = absolutize(cache_root)?;
    let wrappers_dir = cache_root.join(WRAPPER_DIR_NAME);
    let rt_src = wrappers_dir.join(SANCOV_RT_C_NAME);
    let rt_obj = wrappers_dir.join(SANCOV_RT_O_NAME);
    let wrapper_path = wrappers_dir.join(SANCOV_WRAPPER_BIN_NAME);

    fs::create_dir_all(&wrappers_dir).with_context(|| {
        format!(
            "failed to create wrappers directory {}",
            wrappers_dir.display()
        )
    })?;

    let src_matches =
        fs::read(&rt_src).is_ok_and(|existing| existing == SANCOV_RT_C.as_bytes());
    let obj_ready = fs::metadata(&rt_obj).is_ok_and(|meta| meta.is_file() && meta.len() > 0);

    if !src_matches {
        atomic_write_file(&rt_src, SANCOV_RT_C.as_bytes(), None).with_context(|| {
            format!(
                "failed to write SanitizerCoverage runtime source {}",
                rt_src.display()
            )
        })?;
    }

    if !src_matches || !obj_ready {
        compile_sancov_runtime(&rt_src, &rt_obj, timeout)?;
    }

    let host_triple = probe_clang_dumpmachine().ok();
    let script = render_sancov_wrapper_script(&rt_obj, host_triple.as_deref());

    if !is_wrapper_up_to_date(&wrapper_path, script.as_bytes()) {
        atomic_write_file(&wrapper_path, script.as_bytes(), Some(0o755)).with_context(|| {
            format!(
                "failed to install SanitizerCoverage clang wrapper at {}",
                wrapper_path.display()
            )
        })?;
    }

    Ok(wrapper_path)
}

fn compile_sancov_runtime(rt_src: &Path, rt_obj: &Path, timeout: Duration) -> Result<()> {
    let parent = rt_obj
        .parent()
        .context("bs_sancov_rt.o path is missing parent directory")?;
    let pid = std::process::id();
    let seq = next_tmp_seq();
    let tmp_obj = parent.join(format!(".bs_sancov_rt.tmp.{pid}.{seq}.o"));

    let mut cmd = Command::new("clang");
    cmd.args(["-O2", "-fPIC", "-c"])
        .arg(rt_src)
        .arg("-o")
        .arg(&tmp_obj);

    let out = match run_command_with_timeout(&mut cmd, timeout, "compile bs_sancov_rt.c") {
        Ok(out) => out,
        Err(err) => {
            let _ = fs::remove_file(&tmp_obj);
            return Err(err);
        }
    };

    if !out.status.success() {
        let _ = fs::remove_file(&tmp_obj);
        bail!(
            "clang failed to compile {} with {}: {}",
            rt_src.display(),
            out.status,
            format_failure_diagnostics(&out)
        );
    }

    if !fs::metadata(&tmp_obj).is_ok_and(|meta| meta.is_file() && meta.len() > 0) {
        let _ = fs::remove_file(&tmp_obj);
        bail!(
            "clang succeeded but produced missing or empty object file {}",
            tmp_obj.display()
        );
    }

    if let Err(err) = fs::rename(&tmp_obj, rt_obj) {
        let _ = fs::remove_file(&tmp_obj);
        return Err(err).with_context(|| {
            format!(
                "failed to atomically move {} into {}",
                tmp_obj.display(),
                rt_obj.display()
            )
        });
    }

    Ok(())
}

pub(crate) fn render_sancov_wrapper_script(rt_obj: &Path, host_triple: Option<&str>) -> String {
    let (host, lower, unknown, short) = match host_triple.map(str::trim) {
        Some(triple) => match needs_vendor_lowercase_triple(triple) {
            Some(lower) => (
                triple.to_string(),
                lower,
                vendor_unknown_triple(triple),
                vendorless_triple(triple),
            ),
            None => (String::new(), String::new(), String::new(), String::new()),
        },
        None => (String::new(), String::new(), String::new(), String::new()),
    };

    let rt_obj_q = shell_single_quote(&rt_obj.to_string_lossy());
    let host_q = shell_single_quote(&host);
    let lower_q = shell_single_quote(&lower);
    let unknown_q = shell_single_quote(&unknown);
    let short_q = shell_single_quote(&short);

    format!(
        "#!/bin/sh\n\
set -eu\n\
# Generated by bloodsmith (bs-toolchain).\n\
# Injects -fsanitize-coverage=trace-pc-guard when compiling LLVM IR (.ll/.bc),\n\
# links bs_sancov_rt.o on link steps, and normalizes mixed-case host triples\n\
# when -fsanitize= is also present.\n\
RT_OBJ={rt_obj_q}\n\
HOST_TRIPLE={host_q}\n\
LOWER_TRIPLE={lower_q}\n\
UNKNOWN_TRIPLE={unknown_q}\n\
SHORT_TRIPLE={short_q}\n\
{SANCOV_WRAPPER_BODY}"
    )
}
