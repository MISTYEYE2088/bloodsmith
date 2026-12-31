//! Host Clang triple normalization wrapper for sanitizer builds.

use crate::fs_util::atomic_write_file;
use crate::process::{format_failure_diagnostics, run_command_with_timeout};
use anyhow::{bail, Context, Result};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;

const CLANG_PROBE_TIMEOUT: Duration = Duration::from_secs(15);
pub(crate) const WRAPPER_DIR_NAME: &str = "wrappers";
const WRAPPER_BIN_NAME: &str = "bloodsmith-clang";

/// Returns a vendor-lowercased target triple when the vendor segment (index 1
/// of `arch-vendor-os-...`) contains any ASCII uppercase letter.
///
/// For example:
/// - `"x86_64-openEuler-linux-gnu"` -> `Some("x86_64-openeuler-linux-gnu")`
/// - `"x86_64-unknown-linux-gnu"` -> `None`
/// - `"aarch64-apple-darwin"` -> `None`
pub fn needs_vendor_lowercase_triple(triple: &str) -> Option<String> {
    let trimmed = triple.trim();
    let mut parts: Vec<&str> = trimmed.split('-').collect();
    if parts.len() < 3 || parts[0].is_empty() || parts[1].is_empty() || parts[2].is_empty() {
        return None;
    }

    let vendor = parts[1];
    if !vendor.bytes().any(|b| b.is_ascii_uppercase()) {
        return None;
    }

    let lower_vendor = vendor.to_ascii_lowercase();
    parts[1] = &lower_vendor;
    Some(parts.join("-"))
}

/// Probes the host `clang -dumpmachine` triple and, when its vendor segment
/// contains uppercase ASCII characters, atomically installs an executable
/// (`0o755`) wrapper at `<cache_root>/wrappers/bloodsmith-clang`.
///
/// When `-fsanitize=` is passed to the wrapper, host-equivalent target triples
/// (such as `x86_64-unknown-linux-gnu`, `x86_64-openeuler-linux-gnu`, or
/// `x86_64-linux-gnu`) are rewritten to the host's mixed-case triple so Clang
/// locates `/usr/lib64/clang/*/lib/<HOST_TRIPLE>/libclang_rt.{asan,ubsan}*.a`.
///
/// Returns `Ok(None)` when the host triple does not require a wrapper.
pub fn ensure_asan_clang_wrapper(cache_root: &Path) -> Result<Option<PathBuf>> {
    let triple = probe_clang_dumpmachine()?;
    ensure_asan_clang_wrapper_for_triple(cache_root, &triple)
}

pub(crate) fn probe_clang_dumpmachine() -> Result<String> {
    let mut cmd = Command::new("clang");
    cmd.arg("-dumpmachine");
    let out = run_command_with_timeout(&mut cmd, CLANG_PROBE_TIMEOUT, "clang -dumpmachine")
        .context("failed to probe host clang triple")?;
    if !out.status.success() {
        bail!(
            "clang -dumpmachine exited with {}: {}",
            out.status,
            format_failure_diagnostics(&out)
        );
    }
    let triple = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if triple.is_empty() {
        bail!("clang -dumpmachine returned an empty target triple");
    }
    Ok(triple)
}

pub(crate) fn ensure_asan_clang_wrapper_for_triple(
    cache_root: &Path,
    triple: &str,
) -> Result<Option<PathBuf>> {
    let host_triple = triple.trim();
    let Some(lower) = needs_vendor_lowercase_triple(host_triple) else {
        return Ok(None);
    };

    let wrapper_path = cache_root.join(WRAPPER_DIR_NAME).join(WRAPPER_BIN_NAME);
    let script = render_clang_wrapper_script(host_triple, &lower);

    if is_wrapper_up_to_date(&wrapper_path, script.as_bytes()) {
        return Ok(Some(wrapper_path));
    }

    atomic_write_file(&wrapper_path, script.as_bytes(), Some(0o755)).with_context(|| {
        format!(
            "failed to install clang wrapper at {}",
            wrapper_path.display()
        )
    })?;

    Ok(Some(wrapper_path))
}

pub(crate) fn is_wrapper_up_to_date(path: &Path, expected_bytes: &[u8]) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    if meta.permissions().mode() & 0o777 != 0o755 {
        return false;
    }
    fs::read(path).is_ok_and(|existing| existing == expected_bytes)
}

pub(crate) fn shell_single_quote(value: &str) -> String {
    format!("'{}'", value.replace('\'', "'\"'\"'"))
}

pub(crate) fn vendor_unknown_triple(host_triple: &str) -> String {
    let mut parts: Vec<&str> = host_triple.split('-').collect();
    if parts.len() >= 3 {
        parts[1] = "unknown";
        parts.join("-")
    } else {
        String::new()
    }
}

pub(crate) fn vendorless_triple(host_triple: &str) -> String {
    let parts: Vec<&str> = host_triple.split('-').collect();
    if parts.len() >= 4 {
        let mut short = Vec::with_capacity(parts.len() - 1);
        short.push(parts[0]);
        short.extend_from_slice(&parts[2..]);
        short.join("-")
    } else {
        String::new()
    }
}

const WRAPPER_BODY: &str = r#"
has_sanitize=0
for arg in "$@"; do
    case "$arg" in
        -fsanitize=*)
            has_sanitize=1
            break
            ;;
    esac
done

if [ "$has_sanitize" -eq 0 ]; then
    exec clang "$@"
fi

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

exec clang "$@"
"#;

pub(crate) fn render_clang_wrapper_script(host_triple: &str, lower_triple: &str) -> String {
    let unknown_triple = vendor_unknown_triple(host_triple);
    let short_triple = vendorless_triple(host_triple);

    let host_q = shell_single_quote(host_triple);
    let lower_q = shell_single_quote(lower_triple);
    let unknown_q = shell_single_quote(&unknown_triple);
    let short_q = shell_single_quote(&short_triple);

    format!(
        "#!/bin/sh\n\
set -eu\n\
# Generated by bloodsmith (bs-toolchain).\n\
# On hosts with a mixed-case vendor triple (e.g. x86_64-openEuler-linux-gnu),\n\
# Clang stores sanitizer runtimes under lib/<HOST_TRIPLE>/. When -fsanitize=\n\
# is present, rewrite host-equivalent target triples to HOST_TRIPLE so ASan\n\
# and UBSan link cleanly.\n\
HOST_TRIPLE={host_q}\n\
LOWER_TRIPLE={lower_q}\n\
UNKNOWN_TRIPLE={unknown_q}\n\
SHORT_TRIPLE={short_q}\n\
{WRAPPER_BODY}"
    )
}
