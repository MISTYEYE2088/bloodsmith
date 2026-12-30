//! Disk-backed path resolution and atomic filesystem helpers.

use anyhow::{bail, Context, Result};
use std::ffi::OsStr;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;

static TMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Returns a process-unique monotonic sequence number for temporary filenames.
pub(crate) fn next_tmp_seq() -> u64 {
    TMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed)
}

/// Returns `true` when `path` is `/tmp` or resides underneath `/tmp`.
pub(crate) fn is_tmp_path(path: &Path) -> bool {
    path.starts_with(Path::new("/tmp"))
}

/// Resolves the disk-backed BloodSmith cache base directory without ever
/// defaulting to `/tmp` tmpfs.
///
/// Order of preference:
/// 1. `<home>/.cache/bloodsmith` when `home` is non-empty and not under `/tmp`
/// 2. `<cwd>/.cache/bloodsmith` when `cwd` is available and not under `/tmp`
/// 3. `/var/tmp/bloodsmith` (FHS persistent disk fallback)
pub(crate) fn resolve_cache_base_from(home: Option<&OsStr>, cwd: Option<&Path>) -> PathBuf {
    if let Some(home_os) = home.filter(|v| !v.is_empty()) {
        let home_path = PathBuf::from(home_os);
        if !is_tmp_path(&home_path) {
            return home_path.join(".cache").join("bloodsmith");
        }
    }

    if let Some(cwd_path) = cwd {
        if !cwd_path.as_os_str().is_empty() && !is_tmp_path(cwd_path) {
            return cwd_path.join(".cache").join("bloodsmith");
        }
    }

    PathBuf::from("/var/tmp").join("bloodsmith")
}

fn resolve_cache_base() -> PathBuf {
    let home = std::env::var_os("HOME");
    let cwd = std::env::current_dir().ok();
    resolve_cache_base_from(home.as_deref(), cwd.as_deref())
}

/// Returns the default disk-backed toolchain cache root:
/// `$HOME/.cache/bloodsmith/toolchains` (never `/tmp`).
pub fn default_cache_root() -> PathBuf {
    resolve_cache_base().join("toolchains")
}

/// Ensures and returns a disk-backed scratch root directory.
///
/// Uses `custom` if provided; otherwise defaults to `$HOME/.cache/bloodsmith/work`
/// and never defaults to `/tmp` tmpfs.
pub fn disk_work_root(custom: Option<&Path>) -> Result<PathBuf> {
    let root = match custom {
        Some(dir) => {
            if dir.as_os_str().is_empty() {
                bail!("custom work root path must not be empty");
            }
            dir.to_path_buf()
        }
        None => {
            let default_dir = resolve_cache_base().join("work");
            if is_tmp_path(&default_dir) {
                bail!(
                    "resolved default work root unexpectedly points to /tmp: {}",
                    default_dir.display()
                );
            }
            default_dir
        }
    };

    fs::create_dir_all(&root)
        .with_context(|| format!("failed to create work root directory {}", root.display()))?;
    Ok(root)
}

/// Converts a possibly-relative path into an absolute path without resolving symlinks.
pub(crate) fn absolutize(path: &Path) -> Result<PathBuf> {
    if path.is_absolute() {
        return Ok(path.to_path_buf());
    }
    let cwd = std::env::current_dir().context("failed to determine current working directory")?;
    Ok(cwd.join(path))
}

/// Returns `true` if `path` exists (following symlinks), is a regular file,
/// and has at least one executable permission bit set on Unix.
pub(crate) fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Atomically writes `bytes` to `path` via a unique sibling temp file and rename.
///
/// On Unix, when `unix_mode` is `Some(mode)`, permissions are applied to the
/// temporary file before renaming into place so readers never observe partial
/// content or incorrect permissions.
pub(crate) fn atomic_write_file(path: &Path, bytes: &[u8], unix_mode: Option<u32>) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)
        .with_context(|| format!("failed to create parent directory {}", parent.display()))?;

    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("file");
    let pid = std::process::id();

    let mut tmp_path = None;
    let mut tmp_file = None;
    for _ in 0..64 {
        let seq = TMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".{file_name}.tmp.{pid}.{seq}"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => {
                tmp_path = Some(candidate);
                tmp_file = Some(file);
                break;
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(err).with_context(|| {
                    format!("failed to create temporary file {}", candidate.display())
                });
            }
        }
    }

    let tmp_path = tmp_path.context("failed to allocate unique temporary filename after 64 attempts")?;
    let mut file = tmp_file.context("missing temporary file handle")?;

    let write_result = (|| -> Result<()> {
        file.write_all(bytes)
            .with_context(|| format!("failed to write temporary file {}", tmp_path.display()))?;
        file.sync_all()
            .with_context(|| format!("failed to sync temporary file {}", tmp_path.display()))?;
        drop(file);

        #[cfg(unix)]
        if let Some(mode) = unix_mode {
            fs::set_permissions(&tmp_path, fs::Permissions::from_mode(mode)).with_context(
                || {
                    format!(
                        "failed to set mode {:o} on temporary file {}",
                        mode,
                        tmp_path.display()
                    )
                },
            )?;
        }

        #[cfg(not(unix))]
        let _ = unix_mode;

        fs::rename(&tmp_path, path).with_context(|| {
            format!(
                "failed to atomically rename {} to {}",
                tmp_path.display(),
                path.display()
            )
        })?;
        Ok(())
    })();

    if write_result.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }

    write_result
}

/// Removes a directory tree if it exists, restoring owner-write bits on
/// read-only subdirectories first so Blood `std-store` trees can be cleaned.
pub(crate) fn remove_dir_all_writable(dir: &Path) -> Result<()> {
    if !dir.exists() {
        return Ok(());
    }
    #[cfg(unix)]
    make_tree_owner_writable(dir);
    fs::remove_dir_all(dir)
        .with_context(|| format!("failed to remove directory {}", dir.display()))
}

#[cfg(unix)]
fn make_tree_owner_writable(path: &Path) {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return;
    };
    if meta.file_type().is_symlink() {
        return;
    }
    if meta.is_dir() {
        let mode = meta.permissions().mode();
        if mode & 0o200 == 0 {
            let _ = fs::set_permissions(path, fs::Permissions::from_mode(mode | 0o700));
        }
        if let Ok(entries) = fs::read_dir(path) {
            for entry in entries.flatten() {
                make_tree_owner_writable(&entry.path());
            }
        }
    }
}
