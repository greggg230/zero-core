//! A memory network's key / value cache (zero-core docs/az.md 88, `memcache`): a session's answers with the cache are
//! its answers without it (every memory token new, `ZERO_WORKER_MEM_CACHE_MB=0`) and torch's (forward_static), on
//! batches of growing histories - each game's rows repeat its memory tokens of the batch before and add some, rows
//! without memory, value rows, a batch of more than one piece -, for each of the four graphs on the CPU.
//!
//! Needs an ONNX Runtime library and a case (the toy memory network's graphs and batches with torch's answers: written
//! by `python tools/mem_kv_case.py <dir>`): `ZERO_WORKER_TEST_ORT=<onnxruntime library>
//! ZERO_WORKER_TEST_MEM_CASE=<dir> cargo test -p zero_worker --test memcache -- --ignored`.

use std::path::{Path, PathBuf};

use serde_json::Value;
use zero_search::driver::Batch;
use zero_worker::eval::Evaluator;
use zero_worker::session::{runtime, try_one, ProviderKind, SessionSpec, Tried};

fn vec_of<T>(v: &Value, k: &str, f: impl Fn(&Value) -> T) -> Vec<T> {
    v[k].as_array().unwrap_or_else(|| panic!("case: no {k}")).iter().map(f).collect()
}

fn batch(v: &Value, id: u64) -> Batch {
    let mut b = Batch::default();
    b.id = id;
    b.b = v["b"].as_u64().unwrap() as usize;
    let i = |x: &Value| x.as_i64().unwrap();
    let f = |x: &Value| x.as_f64().unwrap() as f32;
    b.xs_off = vec_of(v, "xs_off", i);
    b.xs_idx = vec_of(v, "xs_idx", |x| i(x) as u32);
    b.xs_val = vec_of(v, "xs_val", f);
    b.n_players = vec_of(v, "n_players", |x| i(x) as i32);
    b.opt_off = vec_of(v, "opt_off", |x| i(x) as i32);
    b.opt_action = vec_of(v, "opt_action", |x| i(x) as i32);
    b.extra = vec_of(v, "extra", |x| i(x) as u8);
    b.player = vec![0; b.b];
    b.gid = (0..b.b as i64).collect();
    b.t_off = vec_of(v, "t_off", i);
    b.t_seg = vec_of(v, "t_seg", |x| i(x) as u16);
    b.t_slot = vec_of(v, "t_slot", |x| i(x) as u32);
    b.t_val = vec_of(v, "t_val", f);
    b.ov_off = vec_of(v, "ov_off", i);
    b.ov_opt = vec_of(v, "ov_opt", |x| i(x) as i32);
    b.ov_tok = vec_of(v, "ov_tok", i);
    b
}

/// The case's tail segments (tests/test_onnx_memory.py `WIDTHS`; 2 and 3 the memory ones, each row's last tokens).
static SEGS: [zero_search::TailSeg; 4] = [
    zero_search::TailSeg { seg: 0, name: "items", width: 16, head: 0 },
    zero_search::TailSeg { seg: 1, name: "marks", width: 4, head: 0 },
    zero_search::TailSeg { seg: 2, name: "hist", width: 4, head: 0 },
    zero_search::TailSeg { seg: 3, name: "pre", width: 6, head: 0 },
];

/// `b` with its memory tokens sparse (`Batch::ts_*`, zero-core docs/az.md 88.6): the driver's batch of a game whose
/// `SPARSE_SEGS` are the memory segments.
fn sparse(b: &Batch) -> Batch {
    let mut s = b.clone();
    let w = |seg: u16| SEGS.iter().find(|t| t.seg == seg).unwrap().width;
    s.t_segs = &SEGS;
    s.t_sparse = &[2, 3];
    s.t_val.clear();
    s.ts_row = vec![0];
    s.ts_off = vec![0];
    let mut vo = 0usize;
    for r in 0..b.b {
        let mut n = 0i64;
        for j in b.t_off[r] as usize..b.t_off[r + 1] as usize {
            let (seg, v) = (b.t_seg[j], &b.t_val[vo..vo + w(b.t_seg[j])]);
            vo += v.len();
            if seg >= 2 {
                n += 1;
                for (c, &x) in v.iter().enumerate() {
                    if x.to_bits() != 0 {
                        s.ts_col.push(c as u16);
                        s.ts_val.push(x);
                    }
                }
                s.ts_off.push(s.ts_col.len() as i64);
            } else {
                assert_eq!(n, 0, "a memory token before a trunk token");
                s.t_val.extend_from_slice(v);
            }
        }
        s.ts_row.push(s.ts_row.last().unwrap() + n);
    }
    assert_eq!(s.dense_t_val(), b.t_val);
    s
}

fn max_diff(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).abs()).fold(0.0, f64::max)
}

/// Every batch's answers (priors, value) from a CPU session of `model` with the cache of `mb` MB (0: none).
fn answers(dylib: &Path, model: &Path, batches: &[Batch], mb: &str) -> Vec<(Vec<f32>, Vec<f32>)> {
    std::env::set_var("ZERO_WORKER_MEM_CACHE_MB", mb);
    let rt = runtime(dylib).expect("ONNX Runtime");
    let spec = SessionSpec { model, reference: None, providers: &[], device: None, intra_threads: 2, runtime: dylib, spinning: false, expect: None, games: &[] };
    let mut s = match try_one(rt, &spec, None, ProviderKind::Cpu, None, &[]) {
        Tried::Ok(s) => s,
        Tried::Skip(a) => panic!("{}: skipped: {}", model.display(), a.why),
        Tried::Fatal(e) => panic!("{}: {e}", model.display()),
    };
    std::env::remove_var("ZERO_WORKER_MEM_CACHE_MB");
    batches.iter().map(|b| s.evaluate(b).map(|a| (a.priors, a.value)).unwrap_or_else(|e| panic!("{}: {e}", model.display()))).collect()
}

#[test]
#[ignore = "needs ZERO_WORKER_TEST_ORT and ZERO_WORKER_TEST_MEM_CASE"]
fn a_memory_networks_answers_are_the_same_with_the_cache_and_without() {
    let (Ok(dylib), Ok(dir)) = (std::env::var("ZERO_WORKER_TEST_ORT"), std::env::var("ZERO_WORKER_TEST_MEM_CASE")) else {
        panic!("set ZERO_WORKER_TEST_ORT and ZERO_WORKER_TEST_MEM_CASE");
    };
    let (dylib, dir) = (PathBuf::from(dylib), PathBuf::from(dir));
    let case: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("batches.json")).expect("batches.json")).expect("json");
    let raw = case["batches"].as_array().expect("batches");
    let batches: Vec<Batch> = raw.iter().enumerate().map(|(k, v)| batch(v, k as u64)).collect();
    assert!(batches.iter().any(|b| b.b > zero_worker::eval::CHUNK), "a batch of more than one piece");
    for g in ["default", "fast", "fixed", "static"] {
        let model = dir.join(format!("{g}.onnx"));
        let c = zero_worker::memcache::counters();
        let hits0 = c.hits.load(std::sync::atomic::Ordering::Relaxed);
        let on = answers(&dylib, &model, &batches, "256");
        let hits = c.hits.load(std::sync::atomic::Ordering::Relaxed) - hits0;
        let off = answers(&dylib, &model, &batches, "0");
        assert_eq!(c.hits.load(std::sync::atomic::Ordering::Relaxed) - hits0, hits, "{g}: hits without a cache");
        assert!(hits > 100, "{g}: {hits} cache hits");
        // (the same batches with their memory tokens sparse: bit for bit the dense batches' answers, with the cache and
        // without)
        let sp: Vec<Batch> = batches.iter().map(sparse).collect();
        let bits = |x: &[(Vec<f32>, Vec<f32>)]| x.iter().map(|(p, v)| (p.iter().map(|f| f.to_bits()).collect::<Vec<_>>(), v.iter().map(|f| f.to_bits()).collect::<Vec<_>>())).collect::<Vec<_>>();
        let hits1 = c.hits.load(std::sync::atomic::Ordering::Relaxed);
        assert!(bits(&answers(&dylib, &model, &sp, "256")) == bits(&on), "{g}: the sparse batches' answers with the cache");
        assert_eq!(c.hits.load(std::sync::atomic::Ordering::Relaxed) - hits1, hits, "{g}: the sparse batches' cache hits");
        assert!(bits(&answers(&dylib, &model, &sp, "0")) == bits(&off), "{g}: the sparse batches' answers without a cache");
        for (k, (((p1, v1), (p0, v0)), r)) in on.iter().zip(&off).zip(raw).enumerate() {
            let tp: Vec<f32> = vec_of(r, "priors", |x| x.as_f64().unwrap() as f32);
            let tv: Vec<f32> = vec_of(r, "value", |x| x.as_f64().unwrap() as f32);
            let (dp, dv) = (max_diff(p1, p0), max_diff(v1, v0));
            assert!(dp <= 2e-6 && dv <= 2e-6, "{g} batch {k}: with the cache vs without: priors {dp}, value {dv}");
            let (tp1, tv1) = (max_diff(p1, &tp), max_diff(v1, &tv));
            assert!(tp1 <= 2e-5 && tv1 <= 2e-5, "{g} batch {k}: vs torch: priors {tp1}, value {tv1}");
        }
        eprintln!("{g}: {hits} hits; every batch's answers the same with the cache and without, torch's within 2e-5");
    }
}
