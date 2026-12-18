//! Kind branches (`BranchRule::Kind`, docs/search.md 2.11.2) and outcome-weighted value targets (`NnSeat::value_q_tags`,
//! docs/search.md 3.23) on `PickGame` with its decision classes (`tags`: 1 for each seat's first pick, 2 after): a
//! branch only at a listed class, its one deviation another option than the game's (both others drawn), nothing
//! recorded at the deviation, its own outcome, no merge even with merge keys, the games untouched, rolling quotas,
//! reproducibility, the settings refused; the value target at the listed classes only, every other record byte for
//! byte, z always the outcome and q pulled to it (v 0 / 0.5 / 1), a branch's later rows at a listed class.
use super::*;
use crate::pick_game::PickGame;

const SPEC: &str = r#"{"turns": 8, "keys": true, "tags": true}"#;

fn kind_cfg(games: usize, p: f64, tags: Vec<u16>) -> DriverCfg {
    let mut c = cfg(vec![nn_full(12)], vec![vec![0, 0]; games], &[("m", KeyKind::Nn)]);
    c.seed = 43;
    c.spec = SPEC.into();
    c.move_log = 1000;
    c.branch = Some(BranchCfg { p, moves: 1, temp: 2.0, differ: false, rule: BranchRule::Kind(tags) });
    c
}

type Rows = Vec<(GameResult, Vec<Record>)>;

fn key(v: &Rows) -> Vec<(u32, u64, Vec<f32>, Option<BranchInfo>, u64)> {
    v.iter().map(|(r, s)| (r.gid, r.steps, r.result.clone(), r.branch.clone(), records_digest(s))).collect()
}

fn off_twin(mut c: DriverCfg) -> Rows {
    c.branch = None;
    run_split(&mut Driver::<PickGame>::new(c).unwrap(), true)
}

#[test]
fn a_kind_branch_plays_another_option_at_a_listed_class_and_leaves_its_game_alone() {
    let mut d = Driver::<PickGame>::new(kind_cfg(60, 1.0, vec![1])).unwrap();
    let on = run_split(&mut d, true);
    let st = d.stats();
    let off = off_twin(kind_cfg(60, 1.0, vec![1]));
    // the games: move for move and record for record the games without branching
    let main: Vec<_> = on.iter().filter(|(r, _)| r.branch.is_none()).collect();
    assert_eq!(main.len(), 60);
    for ((r, s), (r0, s0)) in main.iter().zip(&off) {
        assert_eq!((r.gid, r.steps, &r.scores, r.decisions, r.samples, &r.moves), (r0.gid, r0.steps, &r0.scores, r0.decisions, r0.samples, &r0.moves));
        assert_eq!(records_digest(s), records_digest(s0), "game {}: its records changed", r.gid);
        assert!(r.neartie.is_none());
    }
    // p 1: every game branches once (each has two eligible decisions, turns 0 and 1)
    let br: Vec<_> = on.iter().filter(|(r, _)| r.branch.is_some()).collect();
    assert_eq!(br.len(), 60);
    assert_eq!((st.branches, st.dev_moves), (60, 60), "exactly one deviation a branch");
    assert_eq!((st.merges, st.merge_decisions, st.neartie_seen), (0, 0, 0), "a kind branch never merges");
    let mut at = [0u32; 2];
    let mut offset = [0u32; 3];
    for (r, s) in &br {
        let b = r.branch.as_ref().unwrap();
        let (g, _) = &off[r.gid as usize];
        let alt = b.alt.expect("a kind branch names its deviation");
        assert!(b.of == 2 && b.at < 2 && b.tag == 1 && b.gap == 0.0 && b.merged.is_none(), "{b:?}");
        assert!(alt != b.action && alt <= 2 && b.moves == 1 && b.played == 1 && !b.same_first, "{b:?}");
        at[b.at as usize] += 1;
        offset[((alt + 3 - b.action) % 3) as usize] += 1;
        // the branch point is the at-th first pick: turn at, before it the game's moves
        let k = b.step as usize;
        assert_eq!((k, b.decision), (b.at as usize, b.at), "{b:?}");
        assert_eq!(r.moves[..k], g.moves[..k]);
        assert_eq!((g.moves[k].1, r.moves[k].1), (b.action, alt), "game {}: the branch's first move is its deviation", r.gid);
        // nothing recorded at the deviation; every search after it is (every search full); it plays to its own end
        // although its states have merge keys
        assert_eq!(r.samples, r.decisions - b.decision - 1, "{b:?}");
        assert_eq!(s.len(), r.samples as usize);
        assert!(r.over && r.steps == 8);
        for x in s.iter() {
            for j in 0..2 {
                assert_eq!(x.z[j], r.result[(x.player as usize + j) % 2], "a kind branch: its own outcome");
            }
        }
    }
    assert!(at[0] > 0 && at[1] > 0, "both first picks drawn as branch points: {at:?}");
    assert!(offset[0] == 0 && offset[1] > 0 && offset[2] > 0, "both other options drawn, never the game's: {offset:?}");
    // reproducible from the seed, and the same at another thread / group layout
    let mut c = kind_cfg(60, 1.0, vec![1]);
    c.threads = 1;
    c.groups = 1;
    assert_eq!(key(&on), key(&run_split(&mut Driver::<PickGame>::new(c).unwrap(), true)));
}

#[test]
fn only_the_listed_classes_branch() {
    // class 2 (every pick after the first two): branch points at turns 2..8 only
    let rows = run_split(&mut Driver::<PickGame>::new(kind_cfg(40, 1.0, vec![2])).unwrap(), true);
    let br: Vec<_> = rows.iter().filter_map(|(r, _)| r.branch.as_ref()).collect();
    assert_eq!(br.len(), 40);
    assert!(br.iter().all(|b| b.tag == 2 && b.of == 6 && b.step >= 2 && b.step < 8), "{br:?}");
    // a class the game never has: nothing branches, the games are their twins'
    let c = kind_cfg(20, 1.0, vec![7]);
    let mut d = Driver::<PickGame>::new(c.clone()).unwrap();
    let none = run_split(&mut d, true);
    assert_eq!(none.len(), 20);
    assert!(none.iter().all(|(r, _)| r.branch.is_none() && !r.branched));
    assert_eq!((d.stats().branches, d.stats().dev_moves), (0, 0));
    assert_eq!(key(&none), key(&off_twin(c)));
    // without the game's classes (spec tags false: every decision tag 0) class 1 never branches, class 0 everywhere
    let mut c = kind_cfg(20, 1.0, vec![1]);
    c.spec = r#"{"turns": 8, "keys": true}"#.into();
    assert!(run_split(&mut Driver::<PickGame>::new(c.clone()).unwrap(), true).iter().all(|(r, _)| r.branch.is_none()));
    c.branch = Some(BranchCfg { p: 1.0, moves: 1, temp: 2.0, differ: false, rule: BranchRule::Kind(vec![0]) });
    let all = run_split(&mut Driver::<PickGame>::new(c).unwrap(), true);
    assert!(all.iter().filter_map(|(r, _)| r.branch.as_ref()).all(|b| b.of == 8 && b.tag == 0));
    // p 0.5: about half the games branch, one branch a game at most
    let half = run_split(&mut Driver::<PickGame>::new(kind_cfg(40, 0.5, vec![1, 2])).unwrap(), true);
    let nb = half.iter().filter(|(r, _)| r.branch.is_some()).count();
    assert!((10..=30).contains(&nb), "{nb} branches of 40 games at p 0.5");
    assert!(half.iter().filter_map(|(r, _)| r.branch.as_ref()).all(|b| b.of == 8));
}

#[test]
fn kind_branches_count_in_rolling_quotas() {
    let mut c = kind_cfg(1, 0.5, vec![1]);
    c.rolling = true;
    c.concurrency = 10;
    let mut d = Driver::<PickGame>::new(c).unwrap();
    let mut rows = Vec::new();
    for phase in 0..4u32 {
        d.resume(12, phase).unwrap();
        let mut fin = 0;
        while let Some(b) = d.next_batch(true).unwrap() {
            answer(&mut d, &b);
            let r = d.take_results();
            fin += r.len();
            rows.extend(r);
            d.take_samples();
        }
        let r = d.take_results();
        fin += r.len();
        rows.extend(r);
        assert!(fin >= 12, "phase {phase}: {fin} games (branches count)");
    }
    let nb = rows.iter().filter(|r| r.branch.is_some()).count();
    assert!(nb > 0);
    assert!(d.stats().branches as usize >= nb, "branches started (some may still be in flight at the last phase's end)");
    for (i, r) in rows.iter().enumerate().filter(|(_, r)| r.branch.is_some()) {
        assert!(rows[..i].iter().any(|q| q.gid == r.gid && q.branch.is_none()), "branch of game {} before its game", r.gid);
        assert_eq!(r.branch.as_ref().unwrap().tag, 1);
    }
}

#[test]
fn kind_settings_are_checked() {
    let bad = |b: BranchCfg| {
        let mut c = kind_cfg(2, 0.5, vec![1]);
        c.branch = Some(b);
        Driver::<PickGame>::new(c).err().unwrap_or_default()
    };
    let base = BranchCfg { p: 0.5, moves: 1, temp: 2.0, differ: false, rule: BranchRule::Kind(vec![1, 2]) };
    assert!(bad(base.clone()).is_empty(), "the defaults are accepted");
    assert!(bad(BranchCfg { rule: BranchRule::Kind(vec![]), ..base.clone() }).contains("empty"));
    assert!(bad(BranchCfg { rule: BranchRule::Kind(vec![2, 1]), ..base.clone() }).contains("sorted"));
    assert!(bad(BranchCfg { rule: BranchRule::Kind(vec![1, 1]), ..base.clone() }).contains("sorted"));
    assert!(bad(BranchCfg { moves: 2, ..base.clone() }).contains("one deviation move"));
    assert!(bad(BranchCfg { temp: 1.0, ..base.clone() }).contains("one deviation move"));
    assert!(bad(BranchCfg { differ: true, ..base.clone() }).contains("one deviation move"));
}

// ---------------------------------------------------------------- outcome-weighted value targets (3.22)

fn vq_cfg(games: usize, tags: Vec<(u16, f32)>) -> DriverCfg {
    let mut c = kind_cfg(games, 1.0, vec![1]);
    c.branch = None;
    if let SeatCfg::Nn(s) = &mut c.seats[0] {
        s.value_q_tags = tags;
        // (value-only rows of the same state too: the other seat's view, q its next search's)
        s.view_samples = 1.0;
    }
    c
}

/// A record's turn (`PickGame::encode`: x[0] = turn / 8).
fn turn_of(x: &Record) -> u32 {
    (x.x[0] * 8.0).round() as u32
}

#[test]
fn value_q_tags_set_the_value_target_at_the_listed_classes_only() {
    let off = run_split(&mut Driver::<PickGame>::new(vq_cfg(30, vec![])).unwrap(), true);
    assert!(off.iter().flat_map(|(_, s)| s).any(|x| x.q != x.z), "the search's q differs from z somewhere");
    for v in [0.0f32, 0.5, 1.0] {
        let on = run_split(&mut Driver::<PickGame>::new(vq_cfg(30, vec![(1, v)])).unwrap(), true);
        assert_eq!(on.len(), off.len());
        let (mut tagged, mut views) = (0, 0);
        for ((r, s), (r0, s0)) in on.iter().zip(&off) {
            // the games are the same (the setting changes no move), and so is every record but its targets
            assert_eq!((r.gid, &r.moves, &r.result, r.samples), (r0.gid, &r0.moves, &r0.result, r0.samples));
            for (x, x0) in s.iter().zip(s0) {
                assert_eq!((&x.x, x.player, &x.opts, &x.pi, x.sc), (&x0.x, x0.player, &x0.opts, &x0.pi, x0.sc));
                if turn_of(x) < 2 {
                    tagged += 1;
                    views += x.opts.is_empty() as u32;
                    for j in 0..2 {
                        let t = if v == 0.0 {
                            x0.z[j]
                        } else if v == 1.0 {
                            x0.q[j]
                        } else {
                            (1.0 - v) * x0.z[j] + v * x0.q[j]
                        };
                        assert_eq!((x.z[j], x.q[j]), (x0.z[j], t), "v {v}: game {} turn {}: z the outcome, q pulled to it", r.gid, turn_of(x));
                    }
                } else {
                    assert_eq!((x.z, x.q), (x0.z, x0.q), "v {v}: an unlisted class keeps its targets");
                }
            }
        }
        assert!(tagged > 60 && views > 0, "v {v}: {tagged} records at class 1, {views} value-only");
    }
    // an empty list is the setting off, byte for byte
    let again = run_split(&mut Driver::<PickGame>::new(vq_cfg(30, vec![])).unwrap(), true);
    assert_eq!(key(&off), key(&again));
}

#[test]
fn a_kind_branchs_later_rows_at_a_listed_class_take_the_outcome() {
    // branches at turn 0 or 1 (class 1); with value_q_tags [(1, 0)] a branch from turn 0 records its turn-1 decision
    // with q = z = its own outcome
    let mut c = kind_cfg(40, 1.0, vec![1]);
    if let SeatCfg::Nn(s) = &mut c.seats[0] {
        s.value_q_tags = vec![(1, 0.0)];
    }
    let rows = run_split(&mut Driver::<PickGame>::new(c).unwrap(), true);
    let mut seen = 0;
    for (r, s) in rows.iter().filter(|(r, _)| r.branch.is_some()) {
        for x in s.iter() {
            for j in 0..2 {
                assert_eq!(x.z[j], r.result[(x.player as usize + j) % 2]);
            }
            if turn_of(x) == 1 {
                assert_eq!(x.q, x.z, "a branch's first-pick row: the outcome");
                seen += 1;
            }
        }
    }
    assert!(seen > 0, "branches from turn 0 record turn 1");
}

#[test]
fn value_q_tags_are_checked() {
    let bad = |t: Vec<(u16, f32)>, selfplay: bool| {
        let mut c = vq_cfg(2, t);
        if let SeatCfg::Nn(s) = &mut c.seats[0] {
            s.selfplay = selfplay;
            s.view_samples = 0.0;
        }
        Driver::<PickGame>::new(c).err().unwrap_or_default()
    };
    assert!(bad(vec![(1, 0.0), (2, 1.0)], true).is_empty());
    assert!(bad(vec![(1, 1.5)], true).contains("[0, 1]"));
    assert!(bad(vec![(1, f32::NAN)], true).contains("[0, 1]"));
    assert!(bad(vec![(2, 0.0), (1, 0.0)], true).contains("once"));
    assert!(bad(vec![(1, 0.0), (1, 0.5)], true).contains("once"));
    assert!(bad(vec![(1, 0.0)], false).contains("recording self-play seat"));
    // a driver that records nothing
    let mut c = vq_cfg(2, vec![(1, 0.0)]);
    c.record = false;
    assert!(Driver::<PickGame>::new(c).err().unwrap_or_default().contains("recording self-play seat"));
}
