//! Prefix segments (docs/az.md 88): `toy_tail_hist`'s history tokens are kept once per seat and game (the seat's
//! stores) and the records reference them - every record's full row equals the row the game encodes at that point,
//! bit for bit (rebuilt here by stepping each traced game), the sample arrays rebuild the same rows, a divergence
//! (a marked item taken: its `markh` token changes) starts a new store, and a record's replay gives the same arrays.
use super::*;
use crate::record::{game_json, replay, TraceStep};
use crate::toy_tail::{TailHistGame as H, SEG_MOVES};
use std::collections::{HashMap, HashSet};

const NF: usize = H::NUM_FEATURES;

fn cfg(spec: &str, sparse: bool) -> DriverCfg {
    let mut s = NnSeat::eval(0, 12);
    s.selfplay = true;
    s.temp_moves = 30;
    s.record = true;
    s.view_samples = 0.5;
    DriverCfg {
        spec: spec.into(),
        seats: vec![SeatCfg::Nn(s)],
        games: vec![vec![0, 0]],
        keys: vec![("m".into(), KeyKind::Nn)],
        concurrency: 6,
        seed: 7,
        record: true,
        threads: 2,
        groups: 2,
        max_steps: 10_000,
        rolling: true,
        net: 0,
        queue_only: false,
        move_log: 0,
        aux: false,
        paired: false,
        sparse,
        branch: None,
        starts: None,
        max_row_tokens: None,
    }
}

/// A traced rolling driver's finished games, each with its samples (uniform priors, values from the rows' tails).
fn traced(c: DriverCfg, quota: u64) -> Vec<(GameResult, Vec<Record>)> {
    let mut d = Driver::<H>::new(c).unwrap();
    d.set_trace(true).unwrap();
    d.resume(quota, 0).unwrap();
    let mut out = Vec::new();
    let take = |d: &mut Driver<H>, out: &mut Vec<(GameResult, Vec<Record>)>| {
        let rows = d.take_results();
        let mut s = d.take_samples().into_iter();
        for r in rows {
            let mine: Vec<Record> = s.by_ref().take(r.samples as usize).collect();
            out.push((r, mine));
        }
        assert!(s.next().is_none());
    };
    while let Some(b) = d.next_batch(true).unwrap() {
        let mut pri = Vec::new();
        let mut v = vec![0.0; b.b * MAX_SEATS];
        for r in 0..b.b {
            let k = (b.opt_off[r + 1] - b.opt_off[r]) as usize;
            pri.extend(std::iter::repeat_n(1.0 / k as f32, k));
            let w = 1.0 / (1.0 + (-((b.t_off[r + 1] - b.t_off[r]) as f32 * 0.05 - 1.0)).exp());
            v[r * MAX_SEATS] = w;
            v[r * MAX_SEATS + 1] = 1.0 - w;
        }
        d.submit(b.id, &pri, &v, &vec![0.0; b.b * MAX_SEATS]).unwrap();
        take(&mut d, &mut out);
    }
    take(&mut d, &mut out);
    out
}

fn width(seg: u16) -> usize {
    H::TAILS.iter().find(|s| s.seg == seg).unwrap().width
}

/// Row `r`'s full tail rebuilt from sample arrays (its own tokens, then its prefix tokens densified).
fn rebuild(a: &SampleArrays, r: usize) -> TailRow {
    let k = a.p_segs.len();
    let fo: usize = a.t_seg[..a.t_off[r] as usize].iter().map(|&s| width(s)).sum();
    let (lo, hi) = (a.t_off[r] as usize, a.t_off[r + 1] as usize);
    let fw: usize = a.t_seg[lo..hi].iter().map(|&s| width(s)).sum();
    let mut t = TailRow { seg: a.t_seg[lo..hi].to_vec(), slot: a.t_slot[lo..hi].to_vec(), val: a.t_val[fo..fo + fw].to_vec(), pre: None };
    if k > 0 && a.p_store[r] >= 0 {
        let s = a.p_store[r] as usize;
        for kk in 0..k {
            let base = a.ps_off[s * k + kk] as usize;
            let n = a.p_len[r * k + kk] as usize;
            assert!(base + n <= a.ps_off[s * k + kk + 1] as usize, "row {r} takes past its store's list");
            for tok in base..base + n {
                t.seg.push(a.p_segs[kk]);
                t.slot.push(a.ps_slot[tok]);
                let o = t.val.len();
                t.val.resize(o + width(a.p_segs[kk]), 0.0);
                for q in a.ps_nz[tok] as usize..a.ps_nz[tok + 1] as usize {
                    assert!(a.ps_val[q].to_bits() != 0, "a stored zero");
                    t.val[o + a.ps_col[q] as usize] = a.ps_val[q];
                }
            }
        }
    } else if k > 0 {
        assert!(a.p_len[r * k..(r + 1) * k].iter().all(|&n| n == 0));
    }
    t
}

fn bits(t: &TailRow) -> (Vec<u16>, Vec<u32>, Vec<u32>) {
    (t.seg.clone(), t.slot.clone(), t.val.iter().map(|v| v.to_bits()).collect())
}

#[test]
fn prefix_rows_rebuild_the_games_rows_bit_for_bit() {
    let spec = r#"{"items0": 5, "max_moves": 40}"#;
    let sp = H::parse_spec(spec).unwrap();
    for sparse in [false, true] {
        let games = traced(cfg(spec, sparse), 16);
        assert!(games.len() >= 16);
        let (mut rows, mut pre_tokens, mut diverged) = (0usize, 0usize, 0usize);
        for (r, s) in &games {
            let t = r.trace.as_ref().unwrap();
            let mut g = H::new_game(&sp, 2, t.seed).unwrap().clone();
            let mut k = 0usize;
            let mut stores: HashMap<u8, Vec<usize>> = HashMap::new();
            for rec in s {
                while k < rec.step as usize {
                    match &t.steps[k] {
                        TraceStep::Act(a) => g.step(*a, &mut Vec::new()).unwrap(),
                        x => panic!("step {x:?}"),
                    }
                    k += 1;
                }
                let mut x = vec![0.0; NF];
                let (raw, _) = worker::record_row(&g, rec.player as usize, &rec.opts, &mut x);
                assert!(raw.pre.is_none());
                assert_eq!(bits(&rec.tail.full()), bits(&raw), "game {} step {}", r.gid, rec.step);
                assert_eq!(rec.tail.len(), raw.len());
                assert!(rec.tail.seg.iter().all(|&sg| sg < SEG_MOVES), "a prefix token among the row's own");
                if let Some(p) = &rec.tail.pre {
                    pre_tokens += p.tokens();
                    let v = stores.entry(rec.player).or_default();
                    if v.last() != Some(&p.store.id()) {
                        assert!(!v.contains(&p.store.id()), "a seat back on an older store");
                        v.push(p.store.id());
                    }
                }
                rows += 1;
            }
            diverged += stores.values().map(|v| v.len() - 1).sum::<usize>();
        }
        assert!(rows > 200 && pre_tokens > 2000, "{rows} rows, {pre_tokens} prefix tokens");
        assert!(diverged > 0, "no divergence (a marked item taken) in {} games", games.len());
        // the arrays: each row rebuilt from them = the record's full row; each prefix token stored far fewer times
        let all: Vec<Record> = games.iter().flat_map(|(_, s)| s.iter().cloned()).collect();
        let a = sample_arrays_prefix(&all, NF, true, true, H::PREFIX_SEGS);
        assert_eq!(a.p_store.len(), all.len());
        assert_eq!(a.p_len.len(), all.len() * 2);
        let ns = a.ps_slot.len();
        assert_eq!(a.ps_off.len(), (a.p_store.iter().copied().max().unwrap() as usize + 1) * 2 + 1);
        assert_eq!((*a.ps_off.last().unwrap() as usize, a.ps_nz.len()), (ns, ns + 1));
        assert!(ns * 4 < pre_tokens, "{ns} stored prefix tokens for {pre_tokens}");
        for (r, rec) in all.iter().enumerate() {
            assert_eq!(bits(&rebuild(&a, r)), bits(&rec.tail.full()), "row {r}");
        }
        // stores in the order of their first row
        let mut seen = -1;
        for &s in &a.p_store {
            assert!(s <= seen + 1);
            seen = seen.max(s);
        }
        // without the prefix segments apart: every row's full tail in t_*
        let d = sample_arrays_rows(&all, NF, true, true);
        assert!(d.p_store.is_empty());
        for (r, rec) in all.iter().enumerate() {
            assert_eq!(bits(&rebuild(&d, r)), bits(&rec.tail.full()));
        }
        // a game's record replays to the same arrays (its own stores, the same split)
        for (r, s) in &games {
            let rec: serde_json::Value = serde_json::from_str(&game_json(r, s).unwrap().to_string()).unwrap();
            let rp = replay::<H>(&sp, &rec, false).unwrap();
            let (x, y) = (sample_arrays_prefix(&rp.records, NF, true, true, H::PREFIX_SEGS), sample_arrays_prefix(s, NF, true, true, H::PREFIX_SEGS));
            assert_eq!((&x.t_off, &x.t_seg, &x.t_slot), (&y.t_off, &y.t_seg, &y.t_slot));
            assert_eq!((&x.p_store, &x.p_len, &x.ps_off, &x.ps_slot, &x.ps_nz, &x.ps_col), (&y.p_store, &y.p_len, &y.ps_off, &y.ps_slot, &y.ps_nz, &y.ps_col));
            assert!(x.ps_val.iter().map(|v| v.to_bits()).eq(y.ps_val.iter().map(|v| v.to_bits())));
        }
        let _: HashSet<u8> = HashSet::new();
    }
}

#[test]
fn a_seat_store_diverges_and_appends() {
    use crate::tail::{PrefixDedup, TailBuf};
    let mut pd = PrefixDedup::new(H::TAILS, H::PREFIX_SEGS);
    let row = |moves: &[f32], markh: &[[f32; 3]], own: bool| {
        let mut tb = TailBuf::new(H::TAILS);
        if own {
            tb.token(1, 3)[0] = 1.0;
        }
        for (j, &a) in moves.iter().enumerate() {
            let t = tb.token(2, j as u32);
            t[0] = 1.0;
            t[1] = a;
            t[3] = -0.0;
        }
        for (j, m) in markh.iter().enumerate() {
            tb.token(3, j as u32).copy_from_slice(m);
        }
        tb.seal();
        tb.to_row()
    };
    let r1 = row(&[0.25], &[], true);
    let a = pd.split(0, r1.clone());
    assert_eq!((a.seg.len(), a.pre.as_ref().unwrap().len.clone()), (1, vec![1, 0]));
    assert_eq!(a, r1);
    let r2 = row(&[0.25, 0.5], &[[1.0, 0.0, 0.0]], false);
    let b = pd.split(0, r2.clone());
    assert_eq!(b.pre.as_ref().unwrap().store.id(), a.pre.as_ref().unwrap().store.id());
    assert_eq!((b.clone(), a.clone()), (r2.clone(), r1.clone()), "an earlier row unchanged by the store's appends");
    // a shorter row (the store's first tokens) stays on the store; another seat has its own
    let c = pd.split(0, row(&[0.25], &[], false));
    assert_eq!(c.pre.as_ref().unwrap().store.id(), a.pre.as_ref().unwrap().store.id());
    let e = pd.split(1, r2.clone());
    assert_ne!(e.pre.as_ref().unwrap().store.id(), a.pre.as_ref().unwrap().store.id());
    // divergence: a token the store holds changed -> a new store, the seat's current one
    let r3 = row(&[0.25, 0.5, 0.75], &[[1.0, 0.0, 1.0]], false);
    let f = pd.split(0, r3.clone());
    assert_ne!(f.pre.as_ref().unwrap().store.id(), a.pre.as_ref().unwrap().store.id());
    assert_eq!(f, r3);
    let r4 = row(&[0.25, 0.5, 0.75, 1.0], &[[1.0, 0.0, 1.0]], true);
    let g = pd.split(0, r4.clone());
    assert_eq!(g.pre.as_ref().unwrap().store.id(), f.pre.as_ref().unwrap().store.id());
    assert_eq!(g, r4);
    // -0.0 kept (bits), a row without prefix tokens has none
    assert_eq!(g.full().val.iter().filter(|v| v.to_bits() == 0x8000_0000).count(), 4);
    let h = pd.split(0, row(&[], &[], true));
    assert!(h.pre.is_none());
    // the arrays of these rows: stores by first appearance, lists cut to the longest use
    let rows = [a, b, c, e, f, g, h];
    let pa = crate::tail::prefix_arrays(rows.iter(), 2, |v| v, |_| false);
    assert_eq!(pa.store, vec![0, 0, 0, 1, 2, 2, -1]);
    assert_eq!(pa.off, vec![0, 2, 3, 5, 6, 10, 11]);
}
