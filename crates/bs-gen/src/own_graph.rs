//! Campaign F (`own-graph`): Deep Folded Sub-Place Ownership, Collection (`Map`/`OrderedMap`/
//! `Bytes`/`Box`/`Vec`/`@derive(std.SoA)`) View/Reborrow/Drop-Glue Soundness Fuzzer.
//!
//! Specifically targets Blood's highest-density historical ownership & drop-glue bug areas:
//! - Deeply nested heap aggregates (`depth 3..4` folded sub-places, `cut_slots`, `Prefix collapse`)
//! - `Map<u64, str>`, `OrderedMap<u64, str>`, `std.bytes.Bytes`, `@derive(std.SoA)` view/mutation churn
//! - Partial moves & refills inside loops, `if`/`match`, `try`/`catch`, `defer`/`errdefer`, `Box`
//! - Executed across `vm`, `asan-dev`, `asan-rel`, `guard-underflow`, and `x64`.

use bs_ast::CaseUnit;
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

pub fn generate_own_graph_case(seed: u64) -> CaseUnit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xF0u64.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let flavor = (seed % 4) as usize;
    let mut tags = vec!["own_graph".to_string(), format!("og_f{flavor}")];

    let mut decls = vec![
        "struct {TP}_Leaf { a: str, b: str, n: u64 }".to_string(),
        "struct {TP}_Mid { leaf: {TP}_Leaf, box_leaf: Box<{TP}_Leaf>, tag: str }".to_string(),
        "struct {TP}_Top { mid: {TP}_Mid, items: Vec<str>, opt: Option<{TP}_Leaf> }".to_string(),
        "@derive(std.SoA)\nstruct {TP}_Rec { id: u64, name: str, score: i64 }".to_string(),
        "struct {TP}_Err { code: u64, msg: str }".to_string(),
        "fn {FP}_eat_str(move s: str) -> u64 { bs_hash_str(s) }".to_string(),
        "fn {FP}_eat_leaf(move l: {TP}_Leaf) -> u64 { bs_mix(bs_hash_str(l.a), bs_hash_str(l.b) ^ l.n) }".to_string(),
        "fn {FP}_mk_leaf(k: u64) -> {TP}_Leaf {\n    {TP}_Leaf { a: bs_heap_str(k), b: bs_heap_str(k + 1u64), n: k }\n}".to_string(),
        "fn {FP}_mk_top(k: u64) -> {TP}_Top {\n    {TP}_Top {\n        mid: {TP}_Mid {\n            leaf: {FP}_mk_leaf(k),\n            box_leaf: Box.new({FP}_mk_leaf(k + 10u64)),\n            tag: bs_heap_str(k + 20u64),\n        },\n        items: [bs_heap_str(k + 30u64), bs_heap_str(k + 31u64), bs_heap_str(k + 32u64)],\n        opt: .Some({FP}_mk_leaf(k + 40u64)),\n    }\n}".to_string(),
        "fn {FP}_hash_top(t: {TP}_Top) -> u64 {\n    let h: u64 = bs_mix(bs_hash_str(t.mid.leaf.a), bs_hash_str(t.mid.leaf.b))\n    h = bs_mix(h, bs_hash_str(t.mid.tag))\n    let bv: view {TP}_Leaf = t.mid.box_leaf.view()\n    h = bs_mix(h, bs_hash_str(bv.a) ^ bs_hash_str(bv.b))\n    h = bs_mix(h, bs_hash_strs(t.items.view_of()))\n    if t.opt is .Some(ol) { h = bs_mix(h, bs_hash_str(ol.a) ^ bs_hash_str(ol.b)) }\n    h\n}".to_string(),
    ];

    let mut stmts = Vec::new();
    stmts.push(format!("let acc: u64 = {}u64", rng.gen::<u64>() | 1));
    stmts.push(format!("let top: {{TP}}_Top = {{FP}}_mk_top({}u64)", rng.gen_range(1u64..500)));
    stmts.push(format!("let flag: bool = {}", rng.gen_bool(0.5)));

    match flavor {
        0 => {
            // Deep folded sub-place moves, refills, swaps, and views at depth 3..4 (`top.mid.leaf.a`)!
            tags.push("folded_depth4".to_string());
            let n_ops = rng.gen_range(6..12);
            for k in 0..n_ops {
                let tag: u64 = rng.gen_range(1000..9000);
                let st = match rng.gen_range(0..10) {
                    0 => format!(
                        "let _v{k}: view str = top.mid.leaf.a[0u64..24u64]\n\
                         acc = bs_mix(acc, bs_hash_view(_v{k}))\n\
                         top.mid.leaf.b = bs_heap_str({tag}u64)"
                    ),
                    1 => format!(
                        "let _m{k} = {{FP}}_eat_str(move top.mid.leaf.a)\n\
                         acc = bs_mix(acc, _m{k})\n\
                         top.mid.leaf.a = bs_heap_str({tag}u64)"
                    ),
                    2 => format!(
                        "if flag {{\n\
                             let _ml{k} = {{FP}}_eat_leaf(move top.mid.leaf)\n\
                             acc = bs_mix(acc, _ml{k})\n\
                             top.mid.leaf = {{FP}}_mk_leaf({tag}u64)\n\
                         }}"
                    ),
                    3 => format!(
                        "std.mem.swap(mut top.mid.leaf.a, mut top.mid.tag)\n\
                         top.mid.tag.push(\"-swapped-depth4-0123456789abcdef\")"
                    ),
                    4 => format!(
                        "let _old{k} = std.mem.replace(mut top.mid.box_leaf, Box.new({{FP}}_mk_leaf({tag}u64)))\n\
                         acc = bs_mix(acc, {{FP}}_eat_leaf(Box.into_inner(move _old{k})))"
                    ),
                    5 => format!(
                        "let _bv{k}: view {{TP}}_Leaf = top.mid.box_leaf.view()\n\
                         acc = bs_mix(acc, bs_hash_str(_bv{k}.a) ^ bs_hash_str(_bv{k}.b))\n\
                         top.mid.box_leaf.set({{FP}}_mk_leaf({tag}u64))"
                    ),
                    6 => format!(
                        "let _old_opt{k} = std.mem.replace(mut top.opt, .Some({{FP}}_mk_leaf({tag}u64)))\n\
                         match move _old_opt{k} {{\n\
                             .Some(_ol) => {{ acc = bs_mix(acc, {{FP}}_eat_leaf(move _ol)) }}\n\
                             .None => ()\n\
                         }}"
                    ),
                    7 => format!(
                        "for _it{k} in mut top.items {{\n\
                             _it{k}.push(\"-mut-top-0123456789abcdef\")\n\
                         }}\n\
                         top.items.push(bs_heap_str({tag}u64))"
                    ),
                    8 => format!(
                        "let _n{k}: u64 = 0u64\n\
                         while _n{k} < 3u64 {{\n\
                             let _t{k} = {{FP}}_eat_str(move top.mid.leaf.b)\n\
                             acc = bs_mix(acc, _t{k})\n\
                             top.mid.leaf.b = bs_heap_str({tag}u64 + _n{k})\n\
                             _n{k} += 1u64\n\
                         }}"
                    ),
                    _ => format!(
                        "let _sl{k}: [str] = top.items.items.slice_mut(0u64, 2u64)\n\
                         _sl{k}[0u64] = bs_heap_str({tag}u64)\n\
                         acc = bs_mix(acc, bs_hash_strs(_sl{k}))"
                    ),
                };
                stmts.push(st);
            }
            stmts.push("acc = bs_mix(acc, bs_churn(acc))".to_string());
            stmts.push("acc = bs_mix(acc, {FP}_hash_top(top))".to_string());
        }
        1 => {
            // `Map<u64, str>` + `OrderedMap<u64, str>` insert / remove / shift_remove / get_view / for_each churn!
            tags.push("map_ordered_churn".to_string());
            stmts.push("let m: Map<u64, str> = Map.new()".to_string());
            stmts.push("let om: std.OrderedMap<u64, str> = std.OrderedMap.new()".to_string());
            let n_ops = rng.gen_range(12..24);
            for k in 0..n_ops {
                let key = rng.gen_range(0u64..12u64);
                let tag = rng.gen_range(100u64..9999u64);
                let st = match rng.gen_range(0..6) {
                    0 => format!("m.insert({key}u64, bs_heap_str({tag}u64))\nom.insert({key}u64, bs_heap_str({tag}u64))"),
                    1 => format!("if m.remove({key}u64) is .Some(_rm{k}) {{ acc = bs_mix(acc, bs_hash_str(_rm{k})) }}"),
                    2 => format!("if m.shift_remove({key}u64) is .Some(_sr{k}) {{ acc = bs_mix(acc, bs_hash_str(_sr{k})) }}"),
                    3 => format!("if om.remove({key}u64) is .Some(_or{k}) {{ acc = bs_mix(acc, bs_hash_str(_or{k})) }}"),
                    4 => format!(
                        "if m.get_view({key}u64) is .Some(_mv{k}) {{ acc = bs_mix(acc, bs_hash_str(_mv{k})) }}\n\
                         if om.get_view({key}u64) is .Some(_ov{k}) {{ acc = bs_mix(acc, bs_hash_str(_ov{k})) }}"
                    ),
                    _ => format!(
                        "m.for_each() {{ _mk{k}, _ms{k} => acc = bs_mix(acc, _mk{k} ^ bs_hash_str(_ms{k})) }}\n\
                         om.for_each() {{ _ok{k}, _os{k} => acc = bs_mix(acc, _ok{k} ^ bs_hash_str(_os{k})) }}"
                    ),
                };
                stmts.push(st);
            }
            stmts.push("acc = bs_mix(acc, bs_churn(acc))".to_string());
            stmts.push("acc = bs_mix(acc, m.len() ^ om.len())".to_string());
        }
        2 => {
            // `@derive(std.SoA)` push / pop / swap_remove / set / get_view / view_of / view_of_mut / truncate churn!
            tags.push("soa_churn".to_string());
            stmts.push("let soa: {TP}_Rec.SoA = {TP}_Rec.SoA.new()".to_string());
            let n_ops = rng.gen_range(10..20);
            for k in 0..n_ops {
                let tag = rng.gen_range(100u64..9999u64);
                let st = match rng.gen_range(0..6) {
                    0 | 1 => format!("soa.push({{TP}}_Rec {{ id: {tag}u64, name: bs_heap_str({tag}u64), score: ({}i64) }})", (tag as i64) - 5000),
                    2 => format!("if soa.pop() is .Some(_sp{k}) {{ acc = bs_mix(acc, _sp{k}.id ^ bs_hash_str(_sp{k}.name)) }}"),
                    3 => format!(
                        "if soa.len() > 0u64 {{\n\
                             let _si{k}: u64 = acc % soa.len()\n\
                             if (try soa.swap_remove(_si{k})) is .Ok(_sr{k}) {{ acc = bs_mix(acc, _sr{k}.id ^ bs_hash_str(_sr{k}.name)) }}\n\
                         }}"
                    ),
                    4 => format!(
                        "if soa.len() > 0u64 {{\n\
                             let _si{k}: u64 = acc % soa.len()\n\
                             let _ = try soa.set(_si{k}, {{TP}}_Rec {{ id: {tag}u64, name: bs_heap_str({tag}u64), score: 7i64 }})\n\
                         }}"
                    ),
                    _ => format!(
                        "if soa.len() > 0u64 {{\n\
                             let _sv{k} = soa.view_of()\n\
                             acc = bs_mix(acc, _sv{k}.id[0u64] ^ bs_hash_str(_sv{k}.name[0u64]))\n\
                         }}"
                    ),
                };
                stmts.push(st);
            }
            stmts.push("acc = bs_mix(acc, bs_churn(acc))".to_string());
            stmts.push("acc = bs_mix(acc, soa.len())".to_string());
        }
        _ => {
            // `std.bytes.Bytes` + `defer`/`errdefer` + `try`/`catch` + partial-move unwind stress!
            tags.push("bytes_unwind_churn".to_string());
            decls.push(
                "fn {FP}_fallible_churn(mut top: {TP}_Top, fail_at: u64) -> u64 fails { {TP}_Err } {\n\
                     let b: std.bytes.Bytes = std.bytes.Bytes.new()\n\
                     let h: u64 = 1u64\n\
                     defer { h = bs_mix(h, b.len()) }\n\
                     errdefer { top.mid.tag = bs_heap_str(7777u64) }\n\
                     for i in 0u64..8u64 {\n\
                         b.push_str(top.mid.leaf.a)\n\
                         b.push_u64(i)\n\
                         let _old = std.mem.replace(mut top.mid.leaf.a, bs_heap_str(8000u64 + i))\n\
                         h = bs_mix(h, {FP}_eat_str(move _old))\n\
                         if i == fail_at { fail {TP}_Err { code: i, msg: bs_heap_str(9000u64 + i) } }\n\
                     }\n\
                     let s = (try b.to_str()).ok() ?? \"\"\n\
                     bs_mix(h, bs_hash_str(s))\n\
                 }"
                .to_string(),
            );
            let fail_at = rng.gen_range(0u64..10u64);
            stmts.push(format!(
                "acc = bs_mix(acc, try {{\n\
                     {{FP}}_fallible_churn(mut top, {fail_at}u64)?\n\
                 }} catch {{\n\
                     {{TP}}_Err {{ code, msg }} => bs_mix(code, bs_hash_str(msg))\n\
                 }})\n\
                 acc = bs_mix(acc, bs_churn(acc))\n\
                 acc = bs_mix(acc, {{FP}}_hash_top(top))"
            ));
        }
    }

    CaseUnit {
        seed,
        campaign: "own-graph".to_string(),
        tags,
        decls,
        case_sig: "pub fn case_{SLOT}() -> u64".to_string(),
        stmts,
        ret_expr: "acc".to_string(),
        test_body: "assert case_{SLOT}() == 0u64".to_string(),
    }
}
