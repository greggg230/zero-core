//! The self-play job on `toy_tail` (variable-length rows: tail tokens, a tail-only segment, pointer overrides; zero-core
//! docs/search.md 2.15, docs/az.md 46) with the uniform evaluator (no ONNX Runtime): the shards are format v2 (x_version 2,
//! the meta's t_segs / option_pointers / max_row_tokens, the members t_ptr .. ov_tok after aux) and hold every row's
//! tail tokens and overrides; the records replay into exactly those rows; games aborted at the row limit are recorded
//! (abort_reason) and replay as aborted, with no samples; dense shards are refused for such a game. `toy_tail_wide` (20
//! more gated tail-only segments, indices 2 .. 21: past MTG Zero's v7) needs no worker change (docs/az.md 46.7).
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use serde_json::{json, Map, Value};
use zero_search::toy_tail::{TailGame, TailHistGame, TailWideGame};
use zero_search::SearchGame;
use zero_worker::job::{run_job, Control, EvalKind, Job, Progress, Sink};
use zero_worker::npz::read_npz;
use zero_worker::records::Output;
use zero_worker::settings::Settings;
use zero_worker::GameEntry;

static TAIL: GameEntry = GameEntry::of::<TailGame>("toy_tail");
static WIDE: GameEntry = GameEntry::of::<TailWideGame>("toy_tail_wide");
static HIST: GameEntry = GameEntry::of::<TailHistGame>("toy_tail_hist");

#[derive(Default)]
struct Events(Mutex<Vec<Value>>);

impl Sink for Events {
    fn event(&self, v: Value) {
        self.0.lock().unwrap().push(v);
    }
    fn log(&self, _msg: &str) {}
}

fn job(dir: &Path, spec: &str, games: u64, sparse: bool) -> Job {
    job_of("toy_tail", dir, spec, games, sparse)
}

fn job_of(game: &str, dir: &Path, spec: &str, games: u64, sparse: bool) -> Job {
    let settings = Settings::from_value(&json!({
        "game": game, "spec": spec, "players": [2], "conc": 6, "threads": 2, "groups": 2, "max_steps": 10000,
        "sims": 12, "sims_fast": 4, "p_full": 0.5, "c_puct": 1.0, "alpha": 0.3, "eps": 0.25, "temp_moves": 10,
        "chance_k": 0, "margin_w": 0.0, "redet": 1, "shard_rows": 120, "shard_sparse": sparse as i32, "sparse": 0,
        "selfplay_view_samples": 0.5
    }))
    .unwrap();
    Job {
        lease_id: "t".into(),
        settings,
        eval: EvalKind::Uniform,
        games,
        gid_base: 0,
        seed: 41,
        net: 3,
        search_threads: Some(2),
        conc: None,
        groups: None,
        out_dir: dir.to_path_buf(),
        prefix: "f".into(),
        meta: Map::new(),
        record_batches: None,
        status_s: 0.0,
        output: Output::Both,
        rolling: None,
    }
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("zero-worker-tail-test-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

fn run(j: &Job) -> Result<zero_worker::job::Outcome, String> {
    run_of(&TAIL, j)
}

fn run_of(g: &GameEntry, j: &Job) -> Result<zero_worker::job::Outcome, String> {
    let ctl = Control::default();
    let ev = Events::default();
    run_job(g, j, &ctl, &ev, Arc::new(Mutex::new(Progress::default())), &|_| {})
}

fn read_records(p: &Path) -> (Value, Vec<String>) {
    use std::io::Read;
    let mut text = String::new();
    flate2::read::GzDecoder::new(std::fs::File::open(p).unwrap()).read_to_string(&mut text).unwrap();
    let mut lines = text.lines();
    let h: Value = serde_json::from_str(lines.next().unwrap()).unwrap();
    (h, lines.map(String::from).collect())
}

#[test]
fn tail_shards_are_format_v2_and_records_replay_to_them() {
    let d = tmp("v2");
    let j = job(&d, r#"{"items0": 9}"#, 24, true);
    let o = run(&j).unwrap();
    assert_eq!(o.reason, "done");
    assert!(!o.shards.is_empty() && o.records.len() == o.shards.len());
    let fmt = zero_worker::shard::RowsFmt::of(&(TAIL.info)()).unwrap();
    let (mut tails, mut ovs) = (0usize, 0usize);
    for (rw, sw) in o.records.iter().zip(&o.shards) {
        let z = read_npz(&sw.path).unwrap();
        let meta: Value = serde_json::from_str(&z["meta"].text().unwrap()).unwrap();
        assert_eq!(meta["x_version"], json!(2));
        assert_eq!(meta["x_format"], json!("sparse"));
        assert_eq!(meta["t_segs"], json!([[0, "items", 16, 4], [1, "marks", 4, 0]]));
        assert_eq!((meta["option_pointers"].clone(), meta["max_row_tokens"].clone()), (json!(true), json!(TailGame::MAX_ROW_TOKENS)));
        let names: Vec<&str> = ["t_ptr", "t_seg", "t_slot", "t_val", "ov_ptr", "ov_opt", "ov_tok"].to_vec();
        for n in &names {
            assert!(z.contains_key(*n), "{n}");
        }
        assert_eq!((z["t_seg"].descr.as_str(), z["t_slot"].descr.as_str(), z["t_val"].descr.as_str()), ("<u2", "<u4", "<f2"));
        tails += z["t_seg"].shape[0];
        ovs += z["ov_opt"].shape[0];
        // the records' rows, rebuilt and written by the same function, are the shard's arrays byte for byte
        let (h, lines) = read_records(&rw.path);
        let games: Vec<zero_worker::shard::GameSamples> = lines
            .iter()
            .map(|l| {
                let rp = zero_search::record::replay_json::<TailGame>(h["spec"].as_str().unwrap(), l, false).unwrap();
                zero_worker::shard::GameSamples { gid: rp.gid, records: rp.records }
            })
            .filter(|g| !g.records.is_empty())
            .collect();
        let (arrays, _, probs) = zero_worker::shard::shard_arrays(&games, TailGame::NUM_FEATURES, true, Some(&fmt)).unwrap();
        assert!(probs.is_empty());
        assert_eq!(z.len() - 1, arrays.len());
        for (name, a) in &arrays {
            assert_eq!(z[*name].data, a.data, "{name}: rebuilt rows == the shard's");
        }
    }
    assert!(tails > 20 && ovs > 20, "tail tokens {tails}, overrides {ovs}");
}

#[test]
fn games_aborted_at_the_row_limit_are_recorded_and_replay() {
    // 70 items: every row is past the game's 64 tokens - every game aborted at its first row, no samples
    let d = tmp("abort");
    let j = job(&d, r#"{"items0": 70}"#, 6, true);
    let o = run(&j).unwrap();
    assert_eq!(o.reason, "done");
    assert!(o.shards.is_empty(), "no samples, no shard");
    let mut n = 0;
    for rw in &o.records {
        let (h, lines) = read_records(&rw.path);
        for l in &lines {
            let rec: Value = serde_json::from_str(l).unwrap();
            assert_eq!(rec["abort_reason"], json!("max_row_tokens"));
            let rp = zero_search::record::replay_json::<TailGame>(h["spec"].as_str().unwrap(), l, false).unwrap();
            assert!(rp.aborted && !rp.over && rp.records.is_empty() && rp.abort_reason == Some("max_row_tokens"));
            n += 1;
        }
    }
    assert_eq!(n, 6, "every game recorded");
}

#[test]
fn dense_shards_are_refused_for_a_game_with_tails() {
    let d = tmp("dense");
    let mut j = job(&d, r#"{"items0": 9}"#, 2, false);
    j.output = Output::Shards;
    let e = run(&j).err().expect("a dense shard of tail rows");
    assert!(e.contains("sparse"), "{e}");
}

#[test]
fn new_tail_segments_need_no_worker_change() {
    // toy_tail_wide: 22 tail segments (items, marks, x02 .. x21 - indices past MTG Zero's v7): the shards are format v2
    // with the game's 22 segments in their meta, tokens of every extra segment among the rows, and the records replay to
    // exactly the shards' arrays - no worker code knows the segments (all from the game's GameInfo / TAILS)
    let d = tmp("wide");
    let j = job_of("toy_tail_wide", &d, r#"{"items0": 12}"#, 16, true);
    let o = run_of(&WIDE, &j).unwrap();
    assert_eq!(o.reason, "done");
    assert!(!o.shards.is_empty() && o.records.len() == o.shards.len());
    let fmt = zero_worker::shard::RowsFmt::of(&(WIDE.info)()).unwrap();
    let mut segs = std::collections::BTreeSet::new();
    for (rw, sw) in o.records.iter().zip(&o.shards) {
        let z = read_npz(&sw.path).unwrap();
        let meta: Value = serde_json::from_str(&z["meta"].text().unwrap()).unwrap();
        let ts = meta["t_segs"].as_array().unwrap();
        assert_eq!(ts.len(), 22);
        assert_eq!((ts[2].clone(), ts[21].clone()), (json!([2, "x02", 4, 0]), json!([21, "x21", 4, 0])));
        assert_eq!(meta["max_row_tokens"], json!(TailWideGame::MAX_ROW_TOKENS));
        segs.extend(z["t_seg"].data.chunks(2).map(|b| u16::from_le_bytes([b[0], b[1]])));
        let (h, lines) = read_records(&rw.path);
        let games: Vec<zero_worker::shard::GameSamples> = lines
            .iter()
            .map(|l| {
                let rp = zero_search::record::replay_json::<TailWideGame>(h["spec"].as_str().unwrap(), l, false).unwrap();
                zero_worker::shard::GameSamples { gid: rp.gid, records: rp.records }
            })
            .filter(|g| !g.records.is_empty())
            .collect();
        let (arrays, _, probs) = zero_worker::shard::shard_arrays(&games, TailWideGame::NUM_FEATURES, true, Some(&fmt)).unwrap();
        assert!(probs.is_empty());
        assert_eq!(z.len() - 1, arrays.len());
        for (name, a) in &arrays {
            assert_eq!(z[*name].data, a.data, "{name}: rebuilt rows == the shard's");
        }
    }
    assert_eq!(segs, (0u16..22).collect(), "tokens of every segment among the rows");
}

#[test]
fn prefix_shards_are_format_v3_and_rebuild_every_row() {
    // toy_tail_hist (prefix segments `moves`, `markh`; docs/az.md 88): format v3 (meta p_segs, the members p_store ..
    // ps_val after ov_tok, the own tokens' floats sparse: t_nnz / t_col / t_val, docs/az.md 88.2), each row rebuilt from
    // its own tokens and its store's = its replayed row (float16) bit for bit, each history token stored once per
    // seat's store, and the records replay to the shards' arrays byte for byte
    let d = tmp("hist");
    let j = job_of("toy_tail_hist", &d, r#"{"items0": 5}"#, 12, true);
    let o = run_of(&HIST, &j).unwrap();
    assert_eq!(o.reason, "done");
    assert!(!o.shards.is_empty() && o.records.len() == o.shards.len());
    let fmt = zero_worker::shard::RowsFmt::of(&(HIST.info)()).unwrap();
    let width = |s: u16| TailHistGame::TAILS.iter().find(|t| t.seg == s).unwrap().width;
    let (mut rows, mut pre_tokens, mut stored) = (0usize, 0usize, 0usize);
    for (rw, sw) in o.records.iter().zip(&o.shards) {
        let z = read_npz(&sw.path).unwrap();
        let meta: Value = serde_json::from_str(&z["meta"].text().unwrap()).unwrap();
        assert_eq!(meta["x_version"], json!(3));
        assert_eq!(meta["p_segs"], json!([2, 3]));
        let names = ["t_ptr", "t_seg", "t_slot", "t_nnz", "t_col", "t_val", "ov_ptr", "ov_opt", "ov_tok", "p_store", "p_len", "ps_off", "ps_slot", "ps_nnz", "ps_col", "ps_val"];
        let descr: Vec<&str> = names.iter().map(|n| z[*n].descr.as_str()).collect();
        assert_eq!(descr, ["<i8", "<u2", "<u4", "<u2", "<u2", "<f2", "<i8", "<i4", "<i8", "<i4", "<u4", "<i8", "<u4", "<u2", "<u2", "<f2"]);
        let (h, lines) = read_records(&rw.path);
        let games: Vec<zero_worker::shard::GameSamples> = lines
            .iter()
            .map(|l| {
                let rp = zero_search::record::replay_json::<TailHistGame>(h["spec"].as_str().unwrap(), l, false).unwrap();
                zero_worker::shard::GameSamples { gid: rp.gid, records: rp.records }
            })
            .filter(|g| !g.records.is_empty())
            .collect();
        let (arrays, _, probs) = zero_worker::shard::shard_arrays(&games, TailHistGame::NUM_FEATURES, true, Some(&fmt)).unwrap();
        assert!(probs.is_empty());
        assert_eq!(z.len() - 1, arrays.len());
        for (name, a) in &arrays {
            assert_eq!(z[*name].data, a.data, "{name}: rebuilt rows == the shard's");
        }
        // every row rebuilt from the shard = its replayed full row (float16)
        let (tp, ts, tl, tn, tc, tv) = (z["t_ptr"].i64s().unwrap(), z["t_seg"].i64s().unwrap(), z["t_slot"].i64s().unwrap(), z["t_nnz"].i64s().unwrap(), z["t_col"].i64s().unwrap(), z["t_val"].u16s().unwrap());
        let (st, pl, po, psl, pnn, pc, pv) = (z["p_store"].i64s().unwrap(), z["p_len"].i64s().unwrap(), z["ps_off"].i64s().unwrap(), z["ps_slot"].i64s().unwrap(), z["ps_nnz"].i64s().unwrap(), z["ps_col"].i64s().unwrap(), z["ps_val"].u16s().unwrap());
        let pnz: Vec<i64> = std::iter::once(0).chain(pnn.iter().scan(0i64, |a, &c| {
            *a += c;
            Some(*a)
        })).collect();
        assert!(tv.iter().chain(pv.iter()).all(|&h| h != 0), "a stored +0");
        stored += psl.len();
        let recs: Vec<&zero_search::driver::Record> = games.iter().flat_map(|g| g.records.iter()).collect();
        let mut fo = 0usize;
        for (r, rec) in recs.iter().enumerate() {
            let full = rec.tail.full();
            pre_tokens += rec.tail.pre.as_ref().map_or(0, |p| p.tokens());
            let mut seg = Vec::new();
            let mut slot = Vec::new();
            let mut val: Vec<u16> = Vec::new();
            for t in tp[r] as usize..tp[r + 1] as usize {
                let w = width(ts[t] as u16);
                seg.push(ts[t] as u16);
                slot.push(tl[t] as u32);
                let o = val.len();
                val.resize(o + w, 0);
                for _ in 0..tn[t] {
                    val[o + tc[fo] as usize] = tv[fo];
                    fo += 1;
                }
            }
            if st[r] >= 0 {
                let s = st[r] as usize;
                for k in 0..2 {
                    let w = width(fmt.prefix[k]);
                    for tok in po[s * 2 + k] as usize..po[s * 2 + k] as usize + pl[r * 2 + k] as usize {
                        seg.push(fmt.prefix[k]);
                        slot.push(psl[tok] as u32);
                        let o = val.len();
                        val.resize(o + w, 0);
                        for q in pnz[tok] as usize..pnz[tok + 1] as usize {
                            val[o + pc[q] as usize] = pv[q];
                        }
                    }
                }
            }
            assert_eq!((seg, slot), (full.seg.clone(), full.slot.clone()), "row {r}");
            assert_eq!(val, full.val.iter().map(|&x| half::f16::from_f32(x).to_bits()).collect::<Vec<_>>(), "row {r}");
            rows += 1;
        }
    }
    assert!(rows > 50 && stored * 4 < pre_tokens, "{rows} rows: {stored} stored history tokens for {pre_tokens}");
}
