//! Full searches at chosen decision classes (`NnSeat::full_tags`, docs/search.md 3.24) and the escalation trigger
//! (`NnSeat::escalate`, docs/search.md 3.25).
//!
//! full_tags on `PickGame` with its decision classes: every decision of a listed class searched full and recorded, the
//! coin's elsewhere; a class the game never has plays the games of before bit for bit; the settings refused.
//!
//! The trigger on keep-or-mulligan (`Mull`, `mull_eval`: KEEP 0.999 whatever the hand; a mulligan is worth ~0.16 more
//! than keeping a bad hand, ~0.14 less than keeping a good one): fast searches never visit MULL; at delta 0 exactly the
//! bad hands' decisions escalate, each recorded and flagged; a delta of 0.2 takes the good hands too; a trigger that
//! never fires decides as without it; MULL's move meets chance (`samples` probe walks); the counters by class, the
//! thread / group layout, the settings refused.
use super::*;
use crate::mull_game::{Mull, MULL};
use crate::pick_game::PickGame;

// ---------------------------------------------------------------- full searches at chosen classes (3.24)

fn pick_cfg(games: usize, full_tags: Vec<u16>) -> DriverCfg {
    let mut s = NnSeat::eval(0, 16);
    s.selfplay = true;
    s.sims_fast = Some(4);
    s.p_full = 0.25;
    s.temp_moves = 4;
    s.full_tags = full_tags;
    let mut c = cfg(vec![SeatCfg::Nn(s)], vec![vec![0, 0]; games], &[("m", KeyKind::Nn)]);
    c.seed = 47;
    c.spec = r#"{"turns": 8, "keys": true, "tags": true}"#.into();
    c.move_log = 1000;
    c
}

fn pick_run(c: DriverCfg) -> (Vec<(GameResult, Vec<Record>)>, DriverStats) {
    let mut d = Driver::<PickGame>::new(c).unwrap();
    let rows = run_split(&mut d, true);
    let st = d.stats();
    (rows, st)
}

/// A record's turn (`PickGame::encode`: x[0] = turn / 8).
fn turn(x: &Record) -> u32 {
    (x.x[0] * 8.0).round() as u32
}

#[test]
fn full_tags_search_every_decision_of_a_listed_class_fully() {
    let (on, st) = pick_run(pick_cfg(40, vec![1]));
    let (off, st0) = pick_run(pick_cfg(40, vec![]));
    // class 1 = each seat's first pick (turns 0, 1): every one recorded; the other turns by the coin (p_full 0.25)
    let first = on.iter().flat_map(|(_, s)| s.iter()).filter(|x| turn(x) < 2).count();
    assert_eq!(first, 80, "both first picks of every game recorded");
    let first0 = off.iter().flat_map(|(_, s)| s.iter()).filter(|x| turn(x) < 2).count();
    assert!(first0 < 60, "the coin alone records about a quarter of them: {first0}");
    assert_eq!(st.cap_decisions, st0.cap_decisions, "every pick is a capped decision either way");
    assert!(st.cap_forced > 0 && st.cap_forced <= 80 && st.cap_full >= 80, "{} forced, {} full", st.cap_forced, st.cap_full);
    assert_eq!(st0.cap_forced, 0);
    // a forced full search is a full search: the full budget, root noise, a visits target
    for (_, s) in &on {
        for x in s.iter().filter(|x| turn(x) < 2) {
            assert_eq!(x.pi.len(), 3);
            assert!((x.pi.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        }
    }
    // reproducible at another thread / group layout
    let mut c = pick_cfg(40, vec![1]);
    (c.threads, c.groups) = (1, 1);
    let (on1, _) = pick_run(c);
    let key = |v: &[(GameResult, Vec<Record>)]| v.iter().map(|(r, s)| (r.gid, r.moves.clone(), records_digest(s))).collect::<Vec<_>>();
    assert_eq!(key(&on), key(&on1));
}

#[test]
fn full_tags_of_a_class_the_game_never_has_change_nothing() {
    // the coin is drawn all the same: the games, their records and the counters are those without the setting
    let (a, sa) = pick_run(pick_cfg(30, vec![7]));
    let (b, sb) = pick_run(pick_cfg(30, vec![]));
    let key = |v: &[(GameResult, Vec<Record>)]| v.iter().map(|(r, s)| (r.gid, r.moves.clone(), r.samples, records_digest(s))).collect::<Vec<_>>();
    assert_eq!(key(&a), key(&b));
    assert_eq!((sa.sims, sa.leaves, sa.recorded, sa.cap_full, sa.cap_sims, sa.cap_forced), (sb.sims, sb.leaves, sb.recorded, sb.cap_full, sb.cap_sims, sb.cap_forced));
}

#[test]
fn full_tags_are_checked() {
    let bad = |f: &dyn Fn(&mut NnSeat)| {
        let mut c = pick_cfg(2, vec![1]);
        if let SeatCfg::Nn(s) = &mut c.seats[0] {
            f(s);
        }
        Driver::<PickGame>::new(c).err().unwrap_or_default()
    };
    assert!(bad(&|_| {}).is_empty());
    assert!(bad(&|s| s.full_tags = vec![2, 1]).contains("sorted"));
    assert!(bad(&|s| s.full_tags = vec![1, 1]).contains("sorted"));
    assert!(bad(&|s| s.sims_fast = None).contains("playout-cap self-play seat"));
    assert!(bad(&|s| s.selfplay = false).contains("playout-cap self-play seat"));
}

// ---------------------------------------------------------------- the escalation trigger (3.25)

/// A keep-or-mulligan self-play seat: 64 simulations full, 16 fast, the coin never full (p_full 0: a full search only
/// by the trigger), root noise, moves sampled by visits; the trigger `esc`.
fn esc_seat(esc: Option<Escalate>) -> SeatCfg {
    let mut s = NnSeat::eval(0, 64);
    s.selfplay = true;
    s.sims_fast = Some(16);
    s.p_full = 0.0;
    s.temp_moves = 10;
    s.escalate = esc;
    SeatCfg::Nn(s)
}

fn esc(delta: f64, samples: u32) -> Option<Escalate> {
    Some(Escalate { neglect: 1, share: 0.0, delta, samples })
}

/// `games` keep-or-mulligan games of `seat` on both sides -> (rows with their samples, stats, the dealt hands).
fn esc_run(seat: SeatCfg, games: usize, threads: usize) -> (Vec<(GameResult, Vec<Record>)>, DriverStats, Vec<[u8; 2]>) {
    let mut c = cfg(vec![seat], vec![vec![0, 0]; games], &[("m", KeyKind::Nn)]);
    c.seed = 31;
    c.move_log = 4;
    (c.threads, c.groups) = (threads, threads);
    let seed = c.seed;
    let mut d = Driver::<Mull>::new(c).unwrap();
    let mut rows = Vec::new();
    let take = |d: &mut Driver<Mull>, rows: &mut Vec<(GameResult, Vec<Record>)>| {
        let rs = d.take_results();
        let smp = d.take_samples();
        let mut a = 0;
        for r in rs {
            let k = r.samples as usize;
            rows.push((r, smp[a..a + k].to_vec()));
            a += k;
        }
        assert_eq!(a, smp.len());
    };
    while let Some(b) = d.next_batch(true).unwrap() {
        answer_mull(&mut d, &b);
        take(&mut d, &mut rows);
    }
    take(&mut d, &mut rows);
    rows.sort_by_key(|(r, _)| r.gid);
    let hands = (0..games as u64)
        .map(|gid| {
            let mut base = Rng::new(split64(seed ^ split64(gid + 1)));
            Mull::new_game(&(), 2, base.next_u64()).unwrap().hand
        })
        .collect();
    let st = d.stats();
    (rows, st, hands)
}

#[test]
fn the_trigger_escalates_the_decisions_where_the_value_contradicts_the_prior() {
    let (rows, st, hands) = esc_run(esc_seat(esc(0.0, 4)), 120, 2);
    let bad: usize = hands.iter().map(|h| h.iter().filter(|&&x| x == 0).count()).sum();
    assert!(bad > 60 && bad < 180, "{bad} bad hands of 240");
    // every decision checked (each a fast search: the coin is never full), MULL never visited by the fast search: its
    // move meets chance (a new hand), so 4 probe walks each
    assert_eq!(st.esc_checked, 240);
    assert_eq!(st.esc_walks, 4 * 240);
    // escalated: exactly the bad hands (a mulligan worth ~0.16 more), never a good one (~0.14 less)
    assert_eq!(st.esc_triggered as usize, bad);
    assert_eq!((st.cap_decisions, st.cap_full), (240, bad as u64));
    assert_eq!(st.cap_sims, 240 * 16 + bad as u64 * (64 - 16), "the budget: probe walks are not in it");
    assert_eq!(st.esc_tags, vec![(0, 240, bad as u64)], "Mull's decisions are all of class 0");
    assert!(st.esc_dropped_sims >= bad as u64 * (16 + 4));
    let (mut flagged, mut visited) = (0, 0);
    for (r, s) in &rows {
        // every record an escalated search's (p_full 0), each flagged; a record per bad hand of the game
        assert_eq!(r.escalated, (0..r.samples).collect::<Vec<_>>(), "game {}", r.gid);
        let h = hands[r.gid as usize];
        assert_eq!(s.len(), h.iter().filter(|&&x| x == 0).count(), "game {}: {h:?}", r.gid);
        for x in s {
            assert_eq!(x.x[0], 0.0, "a bad hand's decision (its decider's quality 0)");
            assert_eq!(x.pi.len(), 2);
            // a full search's: its 64 simulations with root noise (most put visits on MULL)
            visited += (x.pi[MULL as usize] > 0.0) as usize;
        }
        flagged += r.escalated.len();
    }
    assert_eq!(flagged, bad);
    assert!(visited * 2 > bad, "{visited} of {bad} full searches visit MULL");
    // reproducible at another thread / group layout
    let (rows1, st1, _) = esc_run(esc_seat(esc(0.0, 4)), 120, 1);
    let key = |v: &[(GameResult, Vec<Record>)]| v.iter().map(|(r, s)| (r.gid, r.moves.clone(), r.escalated.clone(), records_digest(s))).collect::<Vec<_>>();
    assert_eq!(key(&rows), key(&rows1));
    assert_eq!((st.esc_triggered, st.esc_walks, st.sims), (st1.esc_triggered, st1.esc_walks, st1.sims));
}

#[test]
fn the_trigger_margin_and_samples() {
    // delta 0.35 > the good hand's 0.3 at worst (four bad draws): every decision escalates
    let (_, st, _) = esc_run(esc_seat(esc(0.35, 4)), 40, 2);
    assert_eq!((st.esc_checked, st.esc_triggered), (80, 80));
    // samples 1: one probe walk per decision
    let (_, st, hands) = esc_run(esc_seat(esc(0.0, 1)), 40, 2);
    assert_eq!(st.esc_walks, 80);
    let bad: u64 = hands.iter().map(|h| h.iter().filter(|&&x| x == 0).count() as u64).sum();
    // (one draw: a bad hand again 1 in 4 - then MULL is no better than KEEP; a good one escalates)
    assert!(st.esc_triggered <= bad && st.esc_triggered * 2 > bad, "{} of {bad}", st.esc_triggered);
}

#[test]
fn a_trigger_that_never_fires_decides_as_without_it() {
    // delta -1: nothing escalates; the probe walks are forced walks, left out of the move and of the budget
    let (on, st, _) = esc_run(esc_seat(esc(-1.0, 4)), 60, 2);
    let (off, st0, _) = esc_run(esc_seat(None), 60, 2);
    assert_eq!((st.esc_checked, st.esc_triggered, st.esc_walks), (120, 0, 480));
    assert_eq!((st0.esc_checked, st0.esc_walks), (0, 0));
    assert!(st0.esc_tags.is_empty());
    let key = |v: &[(GameResult, Vec<Record>)]| v.iter().map(|(r, s)| (r.gid, r.moves.clone(), r.samples, r.escalated.clone(), records_digest(s))).collect::<Vec<_>>();
    assert_eq!(key(&on), key(&off));
    assert_eq!((st.cap_decisions, st.cap_full, st.cap_sims), (st0.cap_decisions, st0.cap_full, st0.cap_sims));
    assert_eq!(st.sims, st0.sims + 480, "the probe walks are the only extra simulations");
}

#[test]
fn escalate_settings_are_checked() {
    let bad = |f: &dyn Fn(&mut NnSeat)| {
        let mut c = cfg(vec![esc_seat(esc(0.0, 4))], vec![vec![0, 0]], &[("m", KeyKind::Nn)]);
        if let SeatCfg::Nn(s) = &mut c.seats[0] {
            f(s);
        }
        Driver::<Mull>::new(c).err().unwrap_or_default()
    };
    assert!(bad(&|_| {}).is_empty());
    assert!(bad(&|s| s.sims_fast = None).contains("playout-cap self-play seat"));
    assert!(bad(&|s| s.selfplay = false).contains("playout-cap self-play seat"));
    assert!(bad(&|s| s.escalate = esc(0.0, 0)).contains("samples"));
    assert!(bad(&|s| s.escalate = esc(f64::NAN, 4)).contains("delta"));
    assert!(bad(&|s| s.escalate = Some(Escalate { neglect: 1, share: 1.5, delta: 0.0, samples: 4 })).contains("neglect_share"));
    assert!(bad(&|s| s.root_search = RootSearch::Gumbel { m: 2, scale: 1.0, c_visit: 50.0, c_scale: 1.0 }).contains("Gumbel"));
}

#[test]
fn escalate_settings_parse() {
    let mut keys = Vec::new();
    let s = crate::settings::parse_seat(&serde_json::json!({"key": "m", "sims": 64, "selfplay": true, "sims_fast": 16, "escalate": {"delta": 0.05}}), &mut keys).unwrap();
    let SeatCfg::Nn(s) = s else { panic!() };
    assert_eq!(s.escalate, Some(Escalate { neglect: 1, share: 0.0, delta: 0.05, samples: 4 }));
    let s = crate::settings::parse_seat(&serde_json::json!({"key": "m", "sims": 64, "escalate": null}), &mut keys).unwrap();
    let SeatCfg::Nn(s) = s else { panic!() };
    assert_eq!(s.escalate, None);
    let e = |v: serde_json::Value| crate::settings::parse_seat(&serde_json::json!({"key": "m", "escalate": v}), &mut Vec::new()).err().unwrap_or_default();
    assert!(e(serde_json::json!({})).contains("delta is required"));
    assert!(e(serde_json::json!({"delta": 0.0, "neglet": 1})).contains("unknown key"));
    assert!(e(serde_json::json!({"delta": 0.0, "samples": 0})).contains("samples"));
    let s = crate::settings::parse_seat(&serde_json::json!({"key": "m", "full_tags": [2, 1]}), &mut Vec::new()).unwrap();
    let SeatCfg::Nn(s) = s else { panic!() };
    assert_eq!(s.full_tags, vec![1, 2]);
    assert!(crate::settings::parse_seat(&serde_json::json!({"key": "m", "full_tags": [2, 2]}), &mut Vec::new()).is_err());
}

