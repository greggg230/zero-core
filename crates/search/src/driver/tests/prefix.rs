//! Prefix segments (docs/az.md 88): `toy_tail_hist`'s history tokens are kept once per seat and game (the seat's
//! store, one list per prefix segment) and the records reference them as runs - every record's full row equals the
//! row the game encodes at that point, bit for bit (rebuilt here by stepping each traced game), the sample arrays
//! rebuild the same rows, a divergence (a marked item taken: its `markh` token changes) appends only the changed
//! token to that segment's list, and a record's replay gives the same arrays. A mutable segment's tokens that
//! change, return to an earlier value, reorder or go away are matched token by token (`PrefixDedup` directly).
use super::*;
use crate::record::{game_json, replay, TraceStep};
use crate::toy_tail::{TailHistGame as H, SEG_MOVES};
use std::collections::HashMap;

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
            for q in a.pr_off[r * k + kk] as usize..a.pr_off[r * k + kk + 1] as usize {
                let (st, n) = (a.pr_start[q] as usize, a.pr_len[q] as usize);
                assert!(n > 0 && base + st + n <= a.ps_off[s * k + kk + 1] as usize, "row {r}'s run past its store's list");
                for tok in base + st..base + st + n {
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
        }
    } else if k > 0 {
        assert!(a.pr_off[r * k] == a.pr_off[(r + 1) * k], "a row without a store has runs");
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
                        v.push(p.store.id());
                    }
                    if p.nrun.iter().any(|&n| n > 1) {
                        diverged += 1;
                    }
                }
                rows += 1;
            }
            assert!(stores.values().all(|v| v.len() == 1), "a seat on two stores in one game");
        }
        assert!(rows > 200 && pre_tokens > 2000, "{rows} rows, {pre_tokens} prefix tokens");
        assert!(diverged > 0, "no divergence (a marked item taken: a row of two runs) in {} games", games.len());
        // the arrays: each row rebuilt from them = the record's full row; each prefix token stored far fewer times
        let all: Vec<Record> = games.iter().flat_map(|(_, s)| s.iter().cloned()).collect();
        let a = sample_arrays_prefix(&all, NF, true, true, H::PREFIX_SEGS);
        assert_eq!(a.p_store.len(), all.len());
        assert_eq!(a.pr_off.len(), all.len() * 2 + 1);
        assert_eq!((a.pr_start.len(), a.pr_len.len()), (*a.pr_off.last().unwrap() as usize, *a.pr_off.last().unwrap() as usize));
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
            assert_eq!((&x.p_store, &x.pr_off, &x.pr_start, &x.pr_len), (&y.p_store, &y.pr_off, &y.pr_start, &y.pr_len));
            assert_eq!((&x.ps_off, &x.ps_slot, &x.ps_nz, &x.ps_col), (&y.ps_off, &y.ps_slot, &y.ps_nz, &y.ps_col));
            assert!(x.ps_val.iter().map(|v| v.to_bits()).eq(y.ps_val.iter().map(|v| v.to_bits())));
        }
    }
}

/// `prefix_arrays`' rows rebuilt (own tokens none): (seg, slot, dense floats' bits) per token.
fn pa_row(pa: &crate::tail::PrefixArrays<f32>, segs: &[u16], r: usize) -> Vec<(u16, u32, Vec<u32>)> {
    let k = segs.len();
    let mut out = Vec::new();
    if pa.store[r] < 0 {
        return out;
    }
    let s = pa.store[r] as usize;
    for kk in 0..k {
        let base = pa.off[s * k + kk] as usize;
        for q in pa.roff[r * k + kk] as usize..pa.roff[r * k + kk + 1] as usize {
            for tok in base + pa.rstart[q] as usize..base + (pa.rstart[q] + pa.rlen[q]) as usize {
                assert!(tok < pa.off[s * k + kk + 1] as usize);
                let mut v = vec![0u32; width(segs[kk])];
                for q in pa.nz[tok] as usize..pa.nz[tok + 1] as usize {
                    v[pa.col[q] as usize] = pa.val[q].to_bits();
                }
                out.push((segs[kk], pa.slot[tok], v));
            }
        }
    }
    out
}

fn pre_tokens_of(t: &TailRow) -> Vec<(u16, u32, Vec<u32>)> {
    let f = t.full();
    let mut out = Vec::new();
    let mut o = 0usize;
    for (&sg, &sl) in f.seg.iter().zip(&f.slot) {
        let w = width(sg);
        if H::PREFIX_SEGS.contains(&sg) {
            out.push((sg, sl, f.val[o..o + w].iter().map(|v| v.to_bits()).collect()));
        }
        o += w;
    }
    out
}

#[test]
fn seat_stores_match_each_segment_token_by_token() {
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
    let runs = |t: &TailRow| {
        let p = t.pre.as_ref().unwrap();
        (p.runs_of(0).to_vec(), p.runs_of(1).to_vec())
    };
    let lens = |t: &TailRow| {
        let st = t.pre.as_ref().unwrap().store.lock();
        (st.segs[0].len(), st.segs[1].len())
    };
    let (m0, m1) = ([1.0, 0.0, 0.0], [1.0, 0.0, 1.0]);
    let mut got = Vec::new();
    let mut check = |pd: &mut PrefixDedup, seat: usize, r: TailRow| {
        let s = pd.split(seat, r.clone());
        assert_eq!(s, r, "the row rebuilt");
        assert!(s.seg.iter().all(|&g| g < SEG_MOVES));
        got.push((r, s.clone()));
        s
    };
    let a = check(&mut pd, 0, row(&[0.25], &[], true));
    assert_eq!((a.seg.len(), runs(&a)), (1, (vec![(0, 1)], vec![])));
    let b = check(&mut pd, 0, row(&[0.25, 0.5], &[m0], false));
    assert_eq!((runs(&b), lens(&b)), ((vec![(0, 2)], vec![(0, 1)]), (2, 1)));
    assert_eq!(b.pre.as_ref().unwrap().store.id(), a.pre.as_ref().unwrap().store.id());
    assert_eq!(a, row(&[0.25], &[], true), "an earlier row unchanged by the store's appends");
    // a shorter row: the list's first tokens; another seat has its own store
    let c = check(&mut pd, 0, row(&[0.25], &[], false));
    assert_eq!(runs(&c), (vec![(0, 1)], vec![]));
    let e = check(&mut pd, 1, row(&[0.25, 0.5], &[m0], false));
    assert_ne!(e.pre.as_ref().unwrap().store.id(), a.pre.as_ref().unwrap().store.id());
    // a changed markh token (a marked item taken): only it is appended, to markh's list; moves still one run
    let f = check(&mut pd, 0, row(&[0.25, 0.5, 0.75], &[m1], false));
    assert_eq!((runs(&f), lens(&f)), ((vec![(0, 3)], vec![(1, 1)]), (3, 2)));
    assert_eq!(f.pre.as_ref().unwrap().store.id(), a.pre.as_ref().unwrap().store.id());
    let g = check(&mut pd, 0, row(&[0.25, 0.5, 0.75, 1.0], &[m1], true));
    assert_eq!((runs(&g), lens(&g)), ((vec![(0, 4)], vec![(1, 1)]), (4, 2)));
    // back to an earlier value: found, nothing appended
    let h = check(&mut pd, 0, row(&[0.25, 0.5, 0.75, 1.0], &[m0], false));
    assert_eq!((runs(&h), lens(&h)), ((vec![(0, 4)], vec![(0, 1)]), (4, 2)));
    // shrinks (tokens gone) and grows (a slot is part of a token: m0 at slot 1 is a new one)
    let i = check(&mut pd, 0, row(&[0.25, 0.5], &[m1, m0], false));
    assert_eq!((runs(&i), lens(&i)), ((vec![(0, 2)], vec![(1, 2)]), (4, 3)));
    let j = check(&mut pd, 0, row(&[0.25, 0.5], &[m0, m1], false));
    assert_eq!((runs(&j), lens(&j)), ((vec![(0, 2)], vec![(0, 1), (3, 1)]), (4, 4)));
    // a token in the middle changes: before it one run, it appended, after it the list's tokens again
    let k = check(&mut pd, 0, row(&[0.25, 0.9, 0.75, 1.0], &[m0], false));
    assert_eq!((runs(&k), lens(&k)), ((vec![(0, 1), (4, 1), (2, 2)], vec![(0, 1)]), (5, 4)));
    // -0.0 kept (bits), a row without prefix tokens has none
    assert_eq!(g.full().val.iter().filter(|v| v.to_bits() == 0x8000_0000).count(), 4);
    let l = check(&mut pd, 0, row(&[], &[], true));
    assert!(l.pre.is_none());
    // the arrays of all these rows rebuild them; stores by first appearance
    let rows: Vec<TailRow> = got.iter().map(|(_, s)| s.clone()).collect();
    let pa = crate::tail::prefix_arrays(rows.iter(), 2, |v| v, |_| false);
    assert_eq!(pa.store, vec![0, 0, 0, 1, 0, 0, 0, 0, 0, 0, -1]);
    assert_eq!(pa.off, vec![0, 5, 9, 11, 12]);
    for (r, (raw, _)) in got.iter().enumerate() {
        assert_eq!(pa_row(&pa, H::PREFIX_SEGS, r), pre_tokens_of(raw), "row {r}");
    }
    // a subset: each list cut to the tokens its rows take (renumbered), runs made adjacent by the cut merged
    let sub = [k.clone(), e.clone()];
    let ps = crate::tail::prefix_arrays(sub.iter(), 2, |v| v, |_| false);
    assert_eq!(ps.store, vec![0, 1]);
    assert_eq!(ps.off, vec![0, 4, 5, 7, 8]);
    assert_eq!((ps.roff.clone(), ps.rstart.clone(), ps.rlen.clone()), (vec![0, 3, 4, 5, 6], vec![0, 3, 1, 0, 0, 0], vec![1, 1, 2, 1, 2, 1]));
    for (r, t) in sub.iter().enumerate() {
        assert_eq!(pa_row(&ps, H::PREFIX_SEGS, r), pre_tokens_of(t), "subset row {r}");
    }
    let ab = [b.clone(), k.clone()];
    let pm = crate::tail::prefix_arrays(ab.iter(), 2, |v| v, |_| false);
    // (b takes moves 0, 1; k takes 0, 4, 2, 3: kept 0..=4, k's runs (0,1) (4,1) (2,2) -> no merge)
    assert_eq!((pm.rstart.clone(), pm.rlen.clone()), (vec![0, 0, 0, 4, 2, 0], vec![2, 1, 1, 1, 2, 1]));
    let only_k = [k.clone()];
    let pk = crate::tail::prefix_arrays(only_k.iter(), 2, |v| v, |_| false);
    // (k alone: moves 0, 2, 3, 4 kept -> runs (0,1) (3,1) (1,2))
    assert_eq!((pk.rstart.clone(), pk.rlen.clone(), pk.off.clone()), (vec![0, 3, 1, 0], vec![1, 1, 2, 1], vec![0, 4, 5]));
}

#[test]
fn runs_made_adjacent_by_a_cut_merge() {
    use crate::tail::{PrefixDedup, TailBuf};
    let mut pd = PrefixDedup::new(H::TAILS, H::PREFIX_SEGS);
    let row = |moves: &[f32]| {
        let mut tb = TailBuf::new(H::TAILS);
        for (j, &a) in moves.iter().enumerate() {
            tb.token(2, j as u32)[1] = a;
        }
        tb.seal();
        tb.to_row()
    };
    let _ = pd.split(0, row(&[0.5, 0.25]));
    let x = pd.split(0, row(&[0.5, 0.75]));
    assert_eq!(x.pre.as_ref().unwrap().runs_of(0), &[(0, 1), (2, 1)]);
    let only = [x.clone()];
    let p = crate::tail::prefix_arrays(only.iter(), 2, |v| v, |_| false);
    assert_eq!((p.rstart.clone(), p.rlen.clone(), p.off.clone()), (vec![0], vec![2], vec![0, 2, 2]));
    assert_eq!(pa_row(&p, H::PREFIX_SEGS, 0), pre_tokens_of(&x));
}

/// A driver of `G` played to its quota with answers from every row's full tail (its dense floats' bits): each batch
/// densified (`Batch::densify_tail`), the samples' full rows, the results.
#[allow(clippy::type_complexity)]
fn echo_run<G: SearchGame>(c: DriverCfg, quota: u64) -> (Vec<Batch>, Vec<(Vec<u16>, Vec<u32>, Vec<u32>, Vec<f32>)>, Vec<(i64, Vec<f32>)>, usize) {
    let mut d = Driver::<G>::new(c).unwrap();
    d.resume(quota, 0).unwrap();
    let (mut batches, mut samples, mut results, mut sparse_tokens) = (Vec::new(), Vec::new(), Vec::new(), 0usize);
    while let Some(mut b) = d.next_batch(true).unwrap() {
        sparse_tokens += b.ts_off.len().saturating_sub(1);
        if b.has_sparse() {
            // (the sparse arrays' shape: each row's sparse tokens its last, of the sparse segments, columns ascending)
            assert_eq!(b.ts_row.len(), b.b + 1);
            for r in 0..b.b {
                for j in b.t_off[r] as usize..b.t_off[r + 1] as usize {
                    let sp = b.sparse_tok(r, j);
                    assert_eq!(sp.is_some(), b.t_sparse.contains(&b.t_seg[j]), "row {r} token {j}");
                    if let Some(k) = sp {
                        let (c, v) = b.sparse_nz(k);
                        assert!(c.windows(2).all(|w| w[0] < w[1]) && v.iter().all(|x| x.to_bits() != 0));
                    }
                }
            }
        }
        b.densify_tail();
        let w = |s: u16| G::TAILS.iter().find(|t| t.seg == s).unwrap().width;
        let mut pri = Vec::new();
        let mut v = vec![0.0; b.b * MAX_SEATS];
        let mut vo: usize = 0;
        for r in 0..b.b {
            let k = (b.opt_off[r + 1] - b.opt_off[r]) as usize;
            pri.extend(std::iter::repeat_n(1.0 / k as f32, k));
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for j in b.t_off[r] as usize..b.t_off[r + 1] as usize {
                let ww = w(b.t_seg[j]);
                for x in &b.t_val[vo..vo + ww] {
                    h = (h ^ x.to_bits() as u64).wrapping_mul(0x0100_0000_01b3);
                }
                h = (h ^ b.t_slot[j] as u64).wrapping_mul(0x0100_0000_01b3);
                vo += ww;
            }
            let x = (h >> 40) as f32 / (1u64 << 24) as f32;
            v[r * MAX_SEATS] = 0.1 + 0.8 * x;
            v[r * MAX_SEATS + 1] = 0.9 - 0.8 * x;
        }
        assert_eq!(vo, b.t_val.len());
        d.submit(b.id, &pri, &v, &vec![0.0; b.b * MAX_SEATS]).unwrap();
        b.id = 0;
        batches.push(b);
        for s in d.take_samples() {
            let f = s.tail.full();
            samples.push((f.seg, f.slot, f.val.iter().map(|x| x.to_bits()).collect(), s.pi));
        }
        results.extend(d.take_results().into_iter().map(|r| (r.gid as i64, r.result.clone())));
    }
    (batches, samples, results, sparse_tokens)
}

#[test]
fn sparse_batches_are_the_dense_batches() {
    // (docs/az.md 88.6) toy_tail_hist's history tokens travel sparse in the batches; the same game with them dense
    // (`TailHistDenseGame`) is the reference: the same batches densified, the same keys (so the same cache hits and
    // batches), samples and results - for dense and sparse heads, through the merged tree's shared encodings too
    use crate::toy_tail::TailHistDenseGame as HD;
    let spec = r#"{"items0": 5, "max_moves": 40}"#;
    for sparse in [false, true] {
        let (ba, sa, ra, na) = echo_run::<H>(cfg(spec, sparse), 12);
        let (bb, sb, rb, nb) = echo_run::<HD>(cfg(spec, sparse), 12);
        assert!(na > 0 && nb == 0, "sparse tokens {na} / {nb}");
        assert_eq!(ba.len(), bb.len());
        for (i, (a, b)) in ba.iter().zip(&bb).enumerate() {
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
            assert_eq!((a.b, &a.player, &a.gid, &a.extra, &a.opt_off, &a.opt_action), (b.b, &b.player, &b.gid, &b.extra, &b.opt_off, &b.opt_action), "batch {i}");
            assert_eq!((bits(&a.x), &a.xs_off, &a.xs_idx, bits(&a.xs_val)), (bits(&b.x), &b.xs_off, &b.xs_idx, bits(&b.xs_val)), "batch {i}");
            assert_eq!((&a.t_off, &a.t_seg, &a.t_slot, bits(&a.t_val)), (&b.t_off, &b.t_seg, &b.t_slot, bits(&b.t_val)), "batch {i}");
            assert_eq!((&a.ov_off, &a.ov_opt, &a.ov_tok), (&b.ov_off, &b.ov_opt, &b.ov_tok), "batch {i}");
        }
        assert!(sa == sb && !sa.is_empty());
        assert!(ra == rb && !ra.is_empty());
    }
}
