//! BloodSmith toolchain build, caching, discovery, and disk-isolation crate.
//!
//! Responsibilities:
//! - Automate version-pinned Blood compiler + `std-store` builds under a
//!   disk-backed cache root (never `/tmp` tmpfs).
//! - Atomically persist and discover [`ToolchainManifest`] records (including
//!   legacy `blood` + `std-store` directories).
//! - Detect mixed-case host Clang vendor triples (such as
//!   `x86_64-openEuler-linux-gnu`) and install a `0o755` normalization wrapper.

mod builder;
mod fs_util;
mod manifest;
mod process;
mod wrapper;

pub use builder::{build_dev_toolchain, BuildDevOptions};
pub use fs_util::{default_cache_root, disk_work_root};
pub use manifest::{
    list_cached_toolchains, load_manifest, probe_blood_version, save_manifest, ToolchainManifest,
};
pub use wrapper::{ensure_asan_clang_wrapper, needs_vendor_lowercase_triple};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fs_util::{is_executable_file, is_tmp_path, resolve_cache_base_from};
    use crate::process::run_command_with_timeout;
    use crate::wrapper::ensure_asan_clang_wrapper_for_triple;
    use std::ffi::OsStr;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::time::{Duration, Instant};
    use tempfile::TempDir;

    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;

    fn write_executable_script(path: &Path, body: &str) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create script parent dir");
        }
        fs::write(path, body).expect("write script");
        #[cfg(unix)]
        fs::set_permissions(path, fs::Permissions::from_mode(0o755))
            .expect("chmod script 0755");
    }

    #[test]
    fn needs_vendor_lowercase_triple_cases() {
        assert_eq!(
            needs_vendor_lowercase_triple("x86_64-openEuler-linux-gnu"),
            Some("x86_64-openeuler-linux-gnu".to_string())
        );
        assert_eq!(
            needs_vendor_lowercase_triple("  x86_64-openEuler-linux-gnu\n"),
            Some("x86_64-openeuler-linux-gnu".to_string())
        );
        assert_eq!(
            needs_vendor_lowercase_triple("aarch64-RedHat-linux"),
            Some("aarch64-redhat-linux".to_string())
        );
        assert_eq!(
            needs_vendor_lowercase_triple("x86_64-unknown-linux-gnu"),
            None
        );
        assert_eq!(needs_vendor_lowercase_triple("aarch64-apple-darwin"), None);
        assert_eq!(
            needs_vendor_lowercase_triple("x86_64-pc-windows-msvc"),
            None
        );
        assert_eq!(needs_vendor_lowercase_triple(""), None);
        assert_eq!(needs_vendor_lowercase_triple("x86_64"), None);
        assert_eq!(needs_vendor_lowercase_triple("x86_64-OpenEuler"), None);
        assert_eq!(needs_vendor_lowercase_triple("-OpenEuler-linux"), None);
    }

    #[test]
    fn manifest_atomic_save_and_load_from_file_and_dir() {
        let tmp = TempDir::new().expect("tempdir");
        let tc_dir = tmp.path().join("abcdef012345");
        let manifest_path = tc_dir.join("manifest.json");

        let original = ToolchainManifest {
            git_sha: "abcdef0123456789abcdef0123456789abcdef01".to_string(),
            git_short: "abcdef012345".to_string(),
            blood_version: "blood 0.0.27".to_string(),
            built_unix_sec: 1_750_000_000,
            compiler_bin: tc_dir.join("blood"),
            std_store: Some(tc_dir.join("std-store")),
            blood_cc: Some(tmp.path().join("wrappers/bloodsmith-clang")),
            db_dir: tc_dir.join("db"),
            profile: "release-opt2-lto-off".to_string(),
        };

        save_manifest(&manifest_path, &original).expect("save manifest atomically");
        assert!(manifest_path.is_file());

        // Verify no leftover temp files remain in tc_dir.
        let names: Vec<String> = fs::read_dir(&tc_dir)
            .expect("read tc_dir")
            .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, vec!["manifest.json".to_string()]);

        let loaded_from_file = load_manifest(&manifest_path).expect("load from file");
        assert_eq!(loaded_from_file, original);

        let loaded_from_dir = load_manifest(&tc_dir).expect("load from dir");
        assert_eq!(loaded_from_dir, original);
    }

    #[test]
    fn load_manifest_from_legacy_dir_and_nested_bin() {
        let tmp = TempDir::new().expect("tempdir");
        let legacy_dir = tmp.path().join("legacy-blood");
        let std_store = legacy_dir.join("std-store");
        fs::create_dir_all(&std_store).expect("create std-store");

        let mock_blood = legacy_dir.join("blood");
        write_executable_script(
            &mock_blood,
            r#"#!/bin/sh
set -eu
if [ "${1:-}" != "--version" ]; then
    echo "unexpected args: $*" >&2
    exit 1
fi
if [ -z "${BLOOD_STD_STORE:-}" ]; then
    echo "missing BLOOD_STD_STORE" >&2
    exit 1
fi
echo "blood 0.0.27-legacy (store=$BLOOD_STD_STORE)"
"#,
        );

        let manifest = load_manifest(&legacy_dir).expect("load legacy dir");
        assert_eq!(manifest.git_sha, "unknown");
        assert_eq!(manifest.git_short, "legacy");
        assert_eq!(manifest.profile, "legacy");
        assert_eq!(manifest.compiler_bin, mock_blood);
        assert_eq!(manifest.std_store, Some(std_store.clone()));
        assert_eq!(manifest.blood_cc, None);
        assert_eq!(manifest.db_dir, legacy_dir.join("db"));
        assert!(
            manifest
                .blood_version
                .starts_with("blood 0.0.27-legacy (store="),
            "unexpected version: {}",
            manifest.blood_version
        );
        assert!(manifest.built_unix_sec > 0);

        // Also test nested bin/blood + std-store installer layout.
        let installer_dir = tmp.path().join("installer-blood");
        let installer_std = installer_dir.join("std-store");
        fs::create_dir_all(&installer_std).expect("create installer std-store");
        let nested_blood = installer_dir.join("bin").join("blood");
        write_executable_script(
            &nested_blood,
            "#!/bin/sh\necho 'blood 0.0.27-installer'\n",
        );

        let installer_manifest = load_manifest(&installer_dir).expect("load installer dir");
        assert_eq!(installer_manifest.compiler_bin, nested_blood);
        assert_eq!(installer_manifest.blood_version, "blood 0.0.27-installer");

        // Error cases: nonexistent path and empty directory.
        assert!(load_manifest(&tmp.path().join("does-not-exist")).is_err());
        let empty_dir = tmp.path().join("empty");
        fs::create_dir_all(&empty_dir).expect("create empty dir");
        assert!(load_manifest(&empty_dir).is_err());
    }

    #[test]
    fn list_cached_toolchains_discovery_and_sorting() {
        let tmp = TempDir::new().expect("tempdir");
        let cache_root = tmp.path().join("toolchains");

        // Nonexistent cache root returns empty list.
        assert!(list_cached_toolchains(&cache_root)
            .expect("empty nonexistent cache")
            .is_empty());

        let m_old = ToolchainManifest {
            git_sha: "1111111111111111111111111111111111111111".to_string(),
            git_short: "111111111111".to_string(),
            blood_version: "blood 0.0.26".to_string(),
            built_unix_sec: 1000,
            compiler_bin: cache_root.join("111111111111/blood"),
            std_store: Some(cache_root.join("111111111111/std-store")),
            blood_cc: None,
            db_dir: cache_root.join("111111111111/db"),
            profile: "release-opt2-lto-off".to_string(),
        };
        let m_new = ToolchainManifest {
            git_sha: "2222222222222222222222222222222222222222".to_string(),
            git_short: "222222222222".to_string(),
            blood_version: "blood 0.0.27".to_string(),
            built_unix_sec: 2000,
            compiler_bin: cache_root.join("222222222222/blood"),
            std_store: Some(cache_root.join("222222222222/std-store")),
            blood_cc: None,
            db_dir: cache_root.join("222222222222/db"),
            profile: "release-opt2-lto-off".to_string(),
        };

        save_manifest(&cache_root.join("111111111111/manifest.json"), &m_old).expect("save old");
        save_manifest(&cache_root.join("222222222222/manifest.json"), &m_new).expect("save new");
        save_manifest(&cache_root.join("latest.json"), &m_new).expect("save latest pointer");

        // Ignored entries: wrappers dir, hidden dir, partial dir, corrupt manifest dir.
        fs::create_dir_all(cache_root.join("wrappers")).expect("wrappers dir");
        fs::create_dir_all(cache_root.join(".hidden")).expect("hidden dir");
        fs::create_dir_all(cache_root.join("incomplete")).expect("incomplete dir");
        let corrupt_dir = cache_root.join("corrupt");
        fs::create_dir_all(&corrupt_dir).expect("corrupt dir");
        fs::write(corrupt_dir.join("manifest.json"), "{not-valid-json").expect("corrupt json");

        let listed = list_cached_toolchains(&cache_root).expect("list toolchains");
        assert_eq!(listed, vec![m_new, m_old]);
    }

    #[test]
    fn disk_work_root_and_default_cache_root_never_use_tmp() {
        let default_cache = default_cache_root();
        assert!(
            !is_tmp_path(&default_cache),
            "default_cache_root must never reside under /tmp: {}",
            default_cache.display()
        );
        assert!(default_cache.ends_with(Path::new(".cache/bloodsmith/toolchains")));

        // Verify pure fallback logic never resolves into /tmp.
        assert_eq!(
            resolve_cache_base_from(Some(OsStr::new("/home/alice")), Some(Path::new("/tmp/a"))),
            PathBuf::from("/home/alice/.cache/bloodsmith")
        );
        assert_eq!(
            resolve_cache_base_from(Some(OsStr::new("/tmp/ephemeral")), Some(Path::new("/srv/ws"))),
            PathBuf::from("/srv/ws/.cache/bloodsmith")
        );
        assert_eq!(
            resolve_cache_base_from(Some(OsStr::new("/tmp/ephemeral")), Some(Path::new("/tmp/ws"))),
            PathBuf::from("/var/tmp/bloodsmith")
        );
        assert_eq!(
            resolve_cache_base_from(None, None),
            PathBuf::from("/var/tmp/bloodsmith")
        );

        let default_work = disk_work_root(None).expect("default disk_work_root");
        assert!(default_work.is_dir());
        assert!(
            !is_tmp_path(&default_work),
            "default disk_work_root must never reside under /tmp: {}",
            default_work.display()
        );
        assert!(default_work.ends_with(Path::new(".cache/bloodsmith/work")));

        let tmp = TempDir::new().expect("tempdir");
        let custom = tmp.path().join("nested").join("work-dir");
        let created = disk_work_root(Some(&custom)).expect("custom disk_work_root");
        assert_eq!(created, custom);
        assert!(created.is_dir());

        assert!(disk_work_root(Some(Path::new(""))).is_err());
    }

    #[test]
    fn ensure_asan_clang_wrapper_synthetic_and_arg_rewriting() {
        let tmp = TempDir::new().expect("tempdir");
        let cache_root = tmp.path().join("cache");

        // Lowercase vendor does not create a wrapper.
        let none_res =
            ensure_asan_clang_wrapper_for_triple(&cache_root, "x86_64-unknown-linux-gnu")
                .expect("lowercase triple check");
        assert_eq!(none_res, None);
        assert!(!cache_root.join("wrappers/bloodsmith-clang").exists());

        // Mixed-case openEuler vendor creates executable wrapper.
        let wrapper = ensure_asan_clang_wrapper_for_triple(
            &cache_root,
            "x86_64-openEuler-linux-gnu",
        )
        .expect("mixed-case triple wrapper")
        .expect("expected Some wrapper path");
        assert_eq!(wrapper, cache_root.join("wrappers/bloodsmith-clang"));
        assert!(is_executable_file(&wrapper));

        #[cfg(unix)]
        {
            let mode = fs::metadata(&wrapper)
                .expect("wrapper metadata")
                .permissions()
                .mode();
            assert_eq!(mode & 0o777, 0o755);
        }

        // Idempotent second call returns identical path cleanly.
        let wrapper_again = ensure_asan_clang_wrapper_for_triple(
            &cache_root,
            "x86_64-openEuler-linux-gnu",
        )
        .expect("second call")
        .expect("wrapper path");
        assert_eq!(wrapper_again, wrapper);

        // Execute the wrapper against a fake `clang` in PATH to verify exact arg rewriting.
        let fake_bin_dir = tmp.path().join("fake-bin");
        let fake_clang = fake_bin_dir.join("clang");
        write_executable_script(
            &fake_clang,
            r#"#!/bin/sh
for a in "$@"; do
    printf '[%s]\n' "$a"
done
"#,
        );

        let orig_path = std::env::var("PATH").unwrap_or_default();
        let test_path = format!("{}:{orig_path}", fake_bin_dir.display());

        // 1) With -fsanitize=address: host-equivalent triples rewrite to mixed-case HOST_TRIPLE.
        let out_asan = Command::new(&wrapper)
            .env("PATH", &test_path)
            .args([
                "--target=x86_64-unknown-linux-gnu",
                "--target=x86_64-openeuler-linux-gnu",
                "--target=x86_64-linux-gnu",
                "-target",
                "x86_64-unknown-linux-gnu",
                "-target",
                "x86_64-openeuler-linux-gnu",
                "--target=aarch64-apple-darwin",
                "-target",
                "aarch64-unknown-linux-gnu",
                "-fsanitize=address",
                "arg with spaces",
                "",
            ])
            .output()
            .expect("run clang wrapper with -fsanitize=address");

        assert!(
            out_asan.status.success(),
            "wrapper failed: {}",
            String::from_utf8_lossy(&out_asan.stderr)
        );
        let got_asan = String::from_utf8_lossy(&out_asan.stdout);
        let expected_asan = "\
[--target=x86_64-openEuler-linux-gnu]
[--target=x86_64-openEuler-linux-gnu]
[--target=x86_64-openEuler-linux-gnu]
[-target]
[x86_64-openEuler-linux-gnu]
[-target]
[x86_64-openEuler-linux-gnu]
[--target=aarch64-apple-darwin]
[-target]
[aarch64-unknown-linux-gnu]
[-fsanitize=address]
[arg with spaces]
[]
";
        assert_eq!(got_asan, expected_asan);

        // 2) Without -fsanitize=: arguments pass through untouched.
        let out_plain = Command::new(&wrapper)
            .env("PATH", &test_path)
            .args([
                "--target=x86_64-unknown-linux-gnu",
                "-target",
                "x86_64-openeuler-linux-gnu",
                "-O2",
                "arg with spaces",
            ])
            .output()
            .expect("run clang wrapper without -fsanitize=");
        assert!(out_plain.status.success());
        let got_plain = String::from_utf8_lossy(&out_plain.stdout);
        let expected_plain = "\
[--target=x86_64-unknown-linux-gnu]
[-target]
[x86_64-openeuler-linux-gnu]
[-O2]
[arg with spaces]
";
        assert_eq!(got_plain, expected_plain);
    }

    #[test]
    fn ensure_asan_clang_wrapper_live_host_probe_and_asan_link() {
        let Ok(host_probe) = Command::new("clang").arg("-dumpmachine").output() else {
            return;
        };
        if !host_probe.status.success() {
            return;
        }
        let host_triple = String::from_utf8_lossy(&host_probe.stdout)
            .trim()
            .to_string();

        let tmp = TempDir::new().expect("tempdir");
        let cache_root = tmp.path().join("host-cache");
        let result = ensure_asan_clang_wrapper(&cache_root).expect("ensure_asan_clang_wrapper");

        match needs_vendor_lowercase_triple(&host_triple) {
            Some(expected_lower) => {
                let wrapper =
                    result.expect("host triple with uppercase vendor must produce wrapper");
                assert_eq!(wrapper, cache_root.join("wrappers/bloodsmith-clang"));
                assert!(is_executable_file(&wrapper));
                #[cfg(unix)]
                {
                    let mode = fs::metadata(&wrapper).expect("meta").permissions().mode();
                    assert_eq!(mode & 0o777, 0o755);
                }
                let content = fs::read_to_string(&wrapper).expect("read wrapper");
                assert!(content.contains(&host_triple));
                assert!(content.contains(&expected_lower));

                // Verify the generated wrapper genuinely links & runs a 3-line C program
                // with --target=x86_64-unknown-linux-gnu -fsanitize=address and with UBSan!
                let c_src = tmp.path().join("smoke.c");
                fs::write(
                    &c_src,
                    "int main(void) {\n    volatile int x = 42;\n    return x - 42;\n}\n",
                )
                .expect("write smoke.c");

                let asan_bin = tmp.path().join("smoke_asan");
                let mut parts: Vec<&str> = host_triple.split('-').collect();
                parts[1] = "unknown";
                let unknown_triple = parts.join("-");

                let asan_compile = Command::new(&wrapper)
                    .arg(format!("--target={unknown_triple}"))
                    .arg("-fsanitize=address")
                    .arg(&c_src)
                    .arg("-o")
                    .arg(&asan_bin)
                    .output()
                    .expect("compile ASan smoke binary through wrapper");
                assert!(
                    asan_compile.status.success(),
                    "wrapper ASan link failed with --target={unknown_triple}:\nstderr:\n{}",
                    String::from_utf8_lossy(&asan_compile.stderr)
                );
                let asan_run = Command::new(&asan_bin)
                    .env("ASAN_OPTIONS", "detect_leaks=0")
                    .output()
                    .expect("run ASan smoke binary");
                assert!(
                    asan_run.status.success(),
                    "ASan smoke binary failed: {}",
                    String::from_utf8_lossy(&asan_run.stderr)
                );

                let ubsan_bin = tmp.path().join("smoke_ubsan");
                let ubsan_compile = Command::new(&wrapper)
                    .arg(format!("--target={expected_lower}"))
                    .arg("-fsanitize=undefined")
                    .arg(&c_src)
                    .arg("-o")
                    .arg(&ubsan_bin)
                    .output()
                    .expect("compile UBSan smoke binary through wrapper");
                assert!(
                    ubsan_compile.status.success(),
                    "wrapper UBSan link failed with --target={expected_lower}:\nstderr:\n{}",
                    String::from_utf8_lossy(&ubsan_compile.stderr)
                );
                let ubsan_run = Command::new(&ubsan_bin)
                    .output()
                    .expect("run UBSan smoke binary");
                assert!(ubsan_run.status.success());
            }
            None => {
                assert_eq!(result, None);
            }
        }
    }

    #[test]
    fn build_dev_toolchain_end_to_end_cache_hit_and_force_rebuild() {
        let tmp = TempDir::new().expect("tempdir");
        let repo_dir = tmp.path().join("blood-repo");
        fs::create_dir_all(&repo_dir).expect("create repo dir");

        // Initialize a real minimal git repository so `git rev-parse HEAD` runs genuinely.
        let run_git = |args: &[&str]| {
            let out = Command::new("git")
                .arg("-C")
                .arg(&repo_dir)
                .args(args)
                .output()
                .expect("run git");
            assert!(
                out.status.success(),
                "git {:?} failed: {}",
                args,
                String::from_utf8_lossy(&out.stderr)
            );
            String::from_utf8_lossy(&out.stdout).trim().to_string()
        };
        run_git(&["init", "-q"]);
        run_git(&["config", "user.name", "BloodSmith Test"]);
        run_git(&["config", "user.email", "test@bloodsmith.local"]);
        run_git(&["commit", "--allow-empty", "-q", "-m", "initial commit"]);
        let head_sha = run_git(&["rev-parse", "HEAD"]);
        assert!(head_sha.len() >= 40);
        let head_short = &head_sha[..12];

        let count_file = tmp.path().join("seed-invocations.txt");
        let seed_compiler = tmp.path().join("mock-seed-blood");

        // Mock seed compiler verifying flags, env, and producing a mock target blood binary.
        let seed_script = format!(
            r#"#!/bin/sh
set -eu
echo "1" >> '{count_file}'
if [ "${{BLOOD_JOBS:-}}" != "2" ]; then
    echo "expected BLOOD_JOBS=2, got ${{BLOOD_JOBS:-unset}}" >&2
    exit 1
fi

out_bin=""
saw_release=0
saw_lto=0
saw_opt=0
saw_entry=0
while [ $# -gt 0 ]; do
    case "$1" in
        --release) saw_release=1 ;;
        --lto=off) saw_lto=1 ;;
        --opt=2) saw_opt=1 ;;
        blood.drive.main) saw_entry=1 ;;
        -o) shift; out_bin="$1" ;;
    esac
    shift
done

if [ "$saw_release" -ne 1 ] || [ "$saw_lto" -ne 1 ] || [ "$saw_opt" -ne 1 ] || [ "$saw_entry" -ne 1 ] || [ -z "$out_bin" ]; then
    echo "missing expected compiler build args" >&2
    exit 1
fi

cat > "$out_bin" <<'EOF'
#!/bin/sh
set -eu
if [ "${{1:-}}" = "--version" ]; then
    if [ -z "${{BLOOD_STD_STORE:-}}" ]; then
        echo "missing BLOOD_STD_STORE on --version" >&2
        exit 1
    fi
    echo "blood 0.0.27-dev (mock)"
    exit 0
fi
if [ "${{BLOOD_JOBS:-}}" != "2" ]; then
    echo "expected BLOOD_JOBS=2 during std-store build" >&2
    exit 1
fi
std_dir=""
while [ $# -gt 0 ]; do
    if [ "$1" = "--std-store" ]; then
        shift
        std_dir="$1"
    fi
    shift
done
if [ -z "$std_dir" ]; then
    echo "missing --std-store flag" >&2
    exit 1
fi
mkdir -p "$std_dir/ro-sub"
echo "sysroot" > "$std_dir/sysroot.k2"
chmod 555 "$std_dir/ro-sub"
EOF
chmod 755 "$out_bin"
"#,
            count_file = count_file.display()
        );
        write_executable_script(&seed_compiler, &seed_script);

        let cache_root = tmp.path().join("toolchains");
        let mut opts = BuildDevOptions::new(&repo_dir, &seed_compiler);
        opts.cache_root = cache_root.clone();
        opts.timeout_sec = 60;

        // First build: compiles binary, std-store, probes version, writes manifest + latest.json.
        let m1 = build_dev_toolchain(&opts).expect("first build_dev_toolchain");
        assert_eq!(m1.git_sha, head_sha);
        assert_eq!(m1.git_short, head_short);
        assert_eq!(m1.blood_version, "blood 0.0.27-dev (mock)");
        assert_eq!(m1.profile, "release-opt2-lto-off");
        assert_eq!(m1.compiler_bin, cache_root.join(head_short).join("blood"));
        assert_eq!(
            m1.std_store,
            Some(cache_root.join(head_short).join("std-store"))
        );
        assert_eq!(m1.db_dir, cache_root.join(head_short).join("db"));
        assert!(is_executable_file(&m1.compiler_bin));
        assert!(cache_root.join(head_short).join("manifest.json").is_file());
        assert!(cache_root.join("latest.json").is_file());

        let latest_loaded = load_manifest(&cache_root.join("latest.json")).expect("load latest");
        assert_eq!(latest_loaded, m1);

        let listed = list_cached_toolchains(&cache_root).expect("list cached");
        assert_eq!(listed, vec![m1.clone()]);

        let count_after_first = fs::read_to_string(&count_file)
            .expect("read count")
            .lines()
            .count();
        assert_eq!(count_after_first, 1);

        // Second build with force_rebuild=false: immediate cache hit without invoking seed_compiler.
        let m2 = build_dev_toolchain(&opts).expect("cached build_dev_toolchain");
        assert_eq!(m2, m1);
        let count_after_second = fs::read_to_string(&count_file)
            .expect("read count")
            .lines()
            .count();
        assert_eq!(count_after_second, 1);

        // Third build with force_rebuild=true: cleans read-only std-store and rebuilds.
        opts.force_rebuild = true;
        let m3 = build_dev_toolchain(&opts).expect("forced rebuild");
        assert_eq!(m3.git_sha, head_sha);
        assert_eq!(m3.blood_version, "blood 0.0.27-dev (mock)");
        let count_after_third = fs::read_to_string(&count_file)
            .expect("read count")
            .lines()
            .count();
        assert_eq!(count_after_third, 2);

        // Removing std-store invalidates cache even when force_rebuild=false.
        opts.force_rebuild = false;
        let std_store_path = m3.std_store.as_ref().expect("std_store path");
        #[cfg(unix)]
        {
            let ro_sub = std_store_path.join("ro-sub");
            if ro_sub.exists() {
                fs::set_permissions(&ro_sub, fs::Permissions::from_mode(0o755))
                    .expect("chmod ro-sub");
            }
        }
        fs::remove_dir_all(std_store_path).expect("delete std-store");
        let m4 = build_dev_toolchain(&opts).expect("rebuild after deleted std-store");
        assert_eq!(m4.git_sha, head_sha);
        let count_after_fourth = fs::read_to_string(&count_file)
            .expect("read count")
            .lines()
            .count();
        assert_eq!(count_after_fourth, 3);
    }

    #[test]
    fn probe_blood_version_with_and_without_std_store_and_errors() {
        let tmp = TempDir::new().expect("tempdir");
        let mock_bin = tmp.path().join("blood");
        write_executable_script(
            &mock_bin,
            r#"#!/bin/sh
echo "blood 0.0.27 (${BLOOD_STD_STORE:-none})"
echo "second line ignored"
"#,
        );

        let v_none = probe_blood_version(&mock_bin, None).expect("probe without std_store");
        assert_eq!(v_none, "blood 0.0.27 (none)");

        let store = tmp.path().join("my-store");
        let v_some = probe_blood_version(&mock_bin, Some(&store)).expect("probe with std_store");
        assert_eq!(v_some, format!("blood 0.0.27 ({})", store.display()));

        let failing_bin = tmp.path().join("blood-fail");
        write_executable_script(&failing_bin, "#!/bin/sh\necho boom >&2\nexit 2\n");
        let err = probe_blood_version(&failing_bin, None).expect_err("failing binary must error");
        assert!(err.to_string().contains("boom"));

        let empty_bin = tmp.path().join("blood-empty");
        write_executable_script(&empty_bin, "#!/bin/sh\nexit 0\n");
        assert!(probe_blood_version(&empty_bin, None).is_err());

        assert!(probe_blood_version(&tmp.path().join("missing"), None).is_err());
    }

    #[test]
    fn subprocess_timeout_and_large_pipe_output_handled_cleanly() {
        // Timeout enforcement test.
        let start = Instant::now();
        let mut sleep_cmd = Command::new("sh");
        sleep_cmd.args(["-c", "sleep 30"]);
        let err = run_command_with_timeout(&mut sleep_cmd, Duration::from_millis(150), "sleep test")
            .expect_err("sleep must time out");
        let elapsed = start.elapsed();
        assert!(
            err.to_string().contains("timed out"),
            "expected timeout error, got: {err}"
        );
        assert!(
            elapsed < Duration::from_secs(5),
            "timeout took unexpectedly long: {elapsed:?}"
        );

        // Large output (> pipe buffer 64 KiB and > 256 KiB cap) must not deadlock.
        let mut loud_cmd = Command::new("sh");
        loud_cmd.args([
            "-c",
            "dd if=/dev/zero bs=4096 count=128 2>/dev/null | tr '\\0' 'A'",
        ]);
        let out = run_command_with_timeout(&mut loud_cmd, Duration::from_secs(10), "loud test")
            .expect("large output should complete without deadlock");
        assert!(out.status.success());
        assert_eq!(out.stdout.len(), 256 * 1024);
        assert!(out.stdout.iter().all(|&b| b == b'A'));
    }
}
