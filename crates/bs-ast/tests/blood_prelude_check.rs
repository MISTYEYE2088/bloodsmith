//! Integration check: verify SafeMath prelude & rendered AST pass `blood check` and `blood test`.

use bs_ast::*;
use std::path::PathBuf;
use std::process::Command;

fn find_blood() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("BLOOD_BIN") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let pb = PathBuf::from(home).join(".blood/bin/blood");
        if pb.is_file() {
            return Some(pb);
        }
    }
    None
}

#[test]
#[ignore = "requires live Blood compiler (set BLOOD_BIN or install ~/.blood/bin/blood); run with -- --ignored"]
fn safe_math_prelude_compiles_and_is_trap_free_on_extremes() {
    let blood = find_blood().expect(
        "live Blood compiler not found; set BLOOD_BIN or install ~/.blood/bin/blood before running --ignored tests",
    );
    let tmp = std::env::temp_dir().join(format!("bs_ast_prelude_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let src_dir = tmp.join("src");
    std::fs::create_dir_all(&src_dir).unwrap();
    std::fs::write(tmp.join("package.blood"), "Package { name: \"bsfuzz\" }\n").unwrap();

    // Exercise every SafeMath helper on MIN, MAX, 0, -1, 255, NaN, Inf.
    let mut code = String::from("namespace bsfuzz\n\n");
    code.push_str(&render_safe_math_prelude());
    code.push_str(
        r#"
test "safe_math_extremes" {
    let h: u64 = 1u64
    h = bs_mix(h, bs_safe_add_i8(std.i8.MAX, 1i8).to_u64())
    h = bs_mix(h, bs_safe_sub_i8(std.i8.MIN, 1i8).to_u64())
    h = bs_mix(h, bs_safe_mul_i8(std.i8.MIN, (-1i8)).to_u64())
    h = bs_mix(h, bs_safe_div_i8(std.i8.MIN, (-1i8)).to_u64())
    h = bs_mix(h, bs_safe_div_i8(10i8, 0i8).to_u64())
    h = bs_mix(h, bs_safe_rem_i8(std.i8.MIN, (-1i8)).to_u64())
    h = bs_mix(h, bs_safe_shl_i8(std.i8.MIN, (-3i8)).to_u64())
    h = bs_mix(h, bs_safe_shr_i8(std.i8.MIN, 100i8).to_u64())
    h = bs_mix(h, bs_safe_neg_i8(std.i8.MIN).to_u64())

    h = bs_mix(h, bs_safe_div_i64(std.i64.MIN, (-1i64)).to_u64())
    h = bs_mix(h, bs_safe_rem_i64(std.i64.MIN, (-1i64)).to_u64())
    h = bs_mix(h, bs_safe_shl_i64(std.i64.MIN, (-999i64)).to_u64())
    h = bs_mix(h, bs_safe_shr_i64(std.i64.MIN, 999i64).to_u64())
    h = bs_mix(h, bs_safe_neg_i64(std.i64.MIN).to_u64())

    h = bs_mix(h, bs_safe_div_u64(42u64, 0u64))
    h = bs_mix(h, bs_safe_rem_u64(42u64, 0u64))
    h = bs_mix(h, bs_safe_shl_u64(1u64, 999u64))
    h = bs_mix(h, bs_safe_shr_u64(std.u64.MAX, 999u64))

    h = bs_mix(h, bs_hash_f32(bs_safe_fdiv_f32(1.0f32, 0.0f32)))
    h = bs_mix(h, bs_hash_f64(bs_safe_fdiv_f64(1.0f64, 0.0f64)))
    h = bs_mix(h, bs_hash_f64(bs_safe_fmul_f64(1000000000.0f64, 1000000000.0f64)))
    h = bs_mix(h, bs_safe_idx(999u64, 0u64))
    assert h != 0u64
}
"#,
    );
    std::fs::write(src_dir.join("main.blood"), &code).unwrap();

    let db = tmp.join("db");
    let out = Command::new(&blood)
        .arg("--db")
        .arg(&db)
        .arg("test")
        .arg("--engine")
        .arg("vm")
        .current_dir(&tmp)
        .output()
        .expect("run blood test");

    let _ = std::fs::remove_dir_all(&tmp);
    assert!(
        out.status.success(),
        "prelude failed blood test:\nSTDOUT:\n{}\nSTDERR:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}
