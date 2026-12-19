//! The driver's worker threads: advancing games (search, bots, external requests), batch
//! assembly, finished games and training records.
use super::*;
use crate::lookahead::{Answers, Outcome, RowSink, Step as LookStep};
use crate::tree::{leaf_values_team, tag_of, transition_each, Scratch as SimScratch, Sim, Walk};

struct WScratch<G: SearchGame> {
    game: Option<G>,
    sim: SimScratch,
    /// A teacher decision's policy (docs/search.md 3.19).
    teach: Vec<f32>,
}

/// Queue-job flag: fill job of chunk `c & !FILL` (else: search job of chunk c).
const FILL: usize = 1 << 30;

pub(super) fn panic_msg(p: Box<dyn std::any::Any + Send>) -> String {
    p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "?".into())
}

pub(super) fn worker<G: SearchGame>(sh: Arc<Shared<G>>) {
    let mut scratch = WScratch { game: None, sim: SimScratch::default(), teach: Vec::new() };
    loop {
        let job = {
            let mut q = lock(&sh.queue);
            loop {
                if sh.stop.load(Ordering::SeqCst) {
                    return;
                }
                if let Some(j) = q.pop_front() {
                    break j;
                }
                q = sh.queue_cv.wait(q).unwrap_or_else(PoisonError::into_inner);
            }
        };
        let (g, c) = (job.0 as usize, job.1 as usize);
        if c & FILL != 0 {
            let t = Instant::now();
            if let Err(p) = catch_unwind(AssertUnwindSafe(|| fill_chunk(&sh, g, c & !FILL))) {
                sh.fail(format!("batch assembly panicked: {}", panic_msg(p)));
            }
            sh.counters.assemble_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            if sh.groups[g].fill_remaining.fetch_sub(1, Ordering::SeqCst) == 1 {
                finish_assembly(&sh, g);
            }
            continue;
        }
        let t = Instant::now();
        // a game's panic is caught per game inside (`run_chunk`): this catches the rest
        match catch_unwind(AssertUnwindSafe(|| run_chunk(&sh, g, c, &mut scratch))) {
            Ok(Ok(())) => {}
            Ok(Err(e)) => sh.fail(e),
            Err(p) => {
                sh.fail(format!("search worker panicked: {}", panic_msg(p)));
                scratch.game = None;
            }
        }
        sh.counters.busy_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let grp = &sh.groups[g];
        if grp.remaining.fetch_sub(1, Ordering::SeqCst) == 1 {
            // the group's last chunk: lay out its batches, then fill them in parallel (fill
            // jobs go to the front of the queue: the caller is waiting for this group)
            let t = Instant::now();
            let n = if sh.failed.load(Ordering::SeqCst) {
                0
            } else {
                catch_unwind(AssertUnwindSafe(|| plan_assembly(&sh, g))).unwrap_or_else(|p| {
                    sh.fail(format!("batch assembly panicked: {}", panic_msg(p)));
                    0
                })
            };
            sh.counters.assemble_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            if n == 0 {
                finish_assembly(&sh, g);
            } else {
                grp.fill_remaining.store(n, Ordering::SeqCst);
                let mut q = lock(&sh.queue);
                for c in (0..n).rev() {
                    q.push_front((g as u32, (c | FILL) as u32));
                }
                drop(q);
                sh.queue_cv.notify_all();
            }
        }
    }
}

#[derive(Default)]
struct Tally {
    sims: u64,
    leaves: u64,
    ext: u64,
    lost: u64,
    restarts: u64,
    recorded: u64,
    minor: u64,
    view_rows: u64,
    view_recorded: u64,
    belief_rows: u64,
    /// Branching and archive starts (docs/search.md 2.11).
    branches: u64,
    dev_moves: u64,
    starts: u64,
    /// Near-tie branches (docs/search.md 2.11.1).
    neartie_seen: u64,
    merges: u64,
    merge_decisions: u64,
    cache_hits: u64,
    cache_leaves: u64,
    cache_partial: u64,
    cache_clears: u64,
    /// Information-set merging (docs/search.md 3.16): the merged trees' counters, summed over simulations, and the
    /// leaf rows of the viewer taken from a merged tree's encoding.
    merge: crate::tree::MergeStats,
    merge_shared: u64,
    /// Value choices (docs/search.md 3.17) and their lookaheads' rows.
    value_choices: u64,
    value_choice_rows: u64,
    /// Teacher decisions played (docs/search.md 3.19).
    teacher: u64,
    /// Value-only decisions recorded without their policy target (docs/search.md 3.20).
    value_only: u64,
    /// Games aborted by the row limit (docs/search.md 2.15).
    row_aborts: u64,
    /// The playout cap (docs/search.md 3.21; `DriverStats::cap_decisions` ...).
    cap_decisions: u64,
    cap_full: u64,
    cap_sims: u64,
    cap_g_e6: u64,
    cap_f_e6: u64,
    cap_changed: u64,
    cap_targets: u64,
    cap_forced: u64,
    /// The escalation trigger (docs/search.md 3.25; `DriverStats::esc_checked` ...): per decision class (tag, checked,
    /// escalated).
    esc_checked: u64,
    esc_triggered: u64,
    esc_walks: u64,
    esc_dropped_sims: u64,
    esc_tags: Vec<(u16, u64, u64)>,
}

impl Tally {
    fn esc_tag(&mut self, tag: u16, triggered: bool) {
        let i = match self.esc_tags.iter().position(|t| t.0 == tag) {
            Some(i) => i,
            None => {
                self.esc_tags.push((tag, 0, 0));
                self.esc_tags.len() - 1
            }
        };
        if triggered {
            self.esc_tags[i].2 += 1;
        } else {
            self.esc_tags[i].1 += 1;
        }
    }
}

/// The escalation trigger's check of the current decision (`NnSeat::escalate`, docs/search.md 3.25): not begun (`Off`),
/// probing its neglected root options (`Probe`: the fast search's move, the options to value, the probe walks left), or
/// over for this decision (`Done`).
#[derive(Debug, Default)]
pub(super) enum Esc {
    #[default]
    Off,
    Probe { best: usize, cands: Vec<usize>, left: u32 },
    Done,
}

fn run_chunk<G: SearchGame>(sh: &Shared<G>, g: usize, c: usize, scratch: &mut WScratch<G>) -> Result<(), String> {
    let cfg = &sh.cfg;
    let grp = &sh.groups[g];
    let mut ch = lock(&grp.chunks[c]);
    let ch = &mut *ch;
    for b in ch.bufs.iter_mut() {
        b.clear();
    }
    let evals = read(&grp.evals);
    let epoch = sh.epoch.load(Ordering::SeqCst);
    let net = sh.net.load(Ordering::SeqCst);
    let mut n = Tally::default();
    for slot in ch.slots.iter_mut() {
        let gid = slot.start.or(Some(slot.gid)).filter(|&x| x != NO_GAME);
        let t0 = Instant::now();
        // what this step adds to the chunk's rows and outputs, taken back if the game panics (docs/search.md 2.18)
        let snaps: Vec<[usize; 22]> = ch.bufs.iter().map(|b| b.snap()).collect();
        let outs = (ch.results.len(), ch.samples.len(), ch.parked.len());
        // a panic inside the game (an engine bug) is caught here, per game, so the message
        // names the game to replay and the chunk's lock is never poisoned
        let r = catch_unwind(AssertUnwindSafe(|| -> Result<(), String> {
            if let Some(gid) = slot.start.take() {
                init_slot(sh, slot, gid, &mut n)?;
                slot.epoch = epoch;
                slot.net = net;
            }
            if slot.game.is_none() {
                return Ok(());
            }
            if slot.epoch != epoch {
                n.restarts += slot.target.is_some() as u64;
                n.lost += restart_search(cfg, slot)?;
                slot.epoch = epoch;
                slot.net = net;
            }
            match slot.pending.take() {
                Some(Pending::Leaf { key, local, seat, node, vrow, brow, part: Some(pt) }) => {
                    // the evaluation cache on (docs/search.md 3.12): the rows sent, the others cached
                    let Some(Eval::Nn { opt_off, priors, value, margin, bases, aux, aux_row }) = evals[key as usize].as_ref() else {
                        return Err("internal: missing network evaluation".into());
                    };
                    let LeafPart { lkey, leaf, vkey, view } = *pt;
                    let mut r = (bases[c] + local) as usize;
                    let leaf = match leaf {
                        Some(l) => l,
                        None => {
                            let l = row_answer(opt_off, priors, value, margin, r);
                            r += 1;
                            l
                        }
                    };
                    let view = match (vrow, view) {
                        (false, _) => None,
                        (true, Some(v)) => Some(v),
                        (true, None) => {
                            let v = row_answer(opt_off, priors, value, margin, r);
                            r += 1;
                            Some(v)
                        }
                    };
                    let (v, m) = view.as_ref().map_or((&leaf.value, &leaf.margin), |w| (&w.value, &w.margin));
                    apply_eval(cfg, slot, seat, node, vrow, &leaf.priors, v, m)?;
                    n.sims += 1;
                    let cap = nn_seat(cfg, slot.gid, seat).map_or(0, |s| s.eval_cache);
                    if let Some(k) = lkey {
                        cache_put(slot, cap, key, k, leaf, &mut n);
                    }
                    if let (Some(k), Some(w)) = (vkey, view) {
                        cache_put(slot, cap, key, k, w, &mut n);
                    }
                    if brow {
                        set_belief(cfg, slot, seat, belief_of(aux, aux_row, r, G::aux_width())?)?;
                    }
                }
                Some(Pending::Leaf { key, local, seat, node, vrow, brow, part: None }) => {
                    let Some(Eval::Nn { opt_off, priors, value, margin, bases, aux, aux_row }) = evals[key as usize].as_ref() else {
                        return Err("internal: missing network evaluation".into());
                    };
                    let b = (bases[c] + local) as usize;
                    let lo = opt_off[b] as usize;
                    let hi = opt_off[b + 1] as usize;
                    // the priors from the leaf's row; its value from the value-only row after it
                    // (`LeafView::Root` at another seat's leaf, docs/search.md 3.6), else its own
                    let v = if vrow { b + 1 } else { b };
                    apply_eval(cfg, slot, seat, node, vrow, &priors[lo..hi], &value[v * MAX_SEATS..(v + 1) * MAX_SEATS], &margin[v * MAX_SEATS..(v + 1) * MAX_SEATS])?;
                    n.sims += 1;
                    if brow {
                        // the fresh root's belief row after it (docs/search.md 3.8)
                        set_belief(cfg, slot, seat, belief_of(aux, aux_row, b + 1 + vrow as usize, G::aux_width())?)?;
                    }
                }
                Some(Pending::Belief { key, local, seat }) => {
                    let Some(Eval::Nn { bases, aux, aux_row, .. }) = evals[key as usize].as_ref() else {
                        return Err("internal: missing network evaluation".into());
                    };
                    set_belief(cfg, slot, seat, belief_of(aux, aux_row, (bases[c] + local) as usize, G::aux_width())?)?;
                }
                Some(Pending::Ext { key, local }) => {
                    let Some(Eval::Ext { payloads, bases }) = evals[key as usize].as_ref() else {
                        return Err("internal: missing external answer".into());
                    };
                    slot.ext_payload = Some(payloads[(bases[c] + local) as usize].clone());
                }
                Some(Pending::Look { key, local }) => {
                    // a lookahead's round (docs/search.md 3.9): its rows' answers
                    let Some(Eval::Nn { opt_off, priors, value, bases, aux, aux_row, .. }) = evals[key as usize].as_ref() else {
                        return Err("internal: missing network evaluation".into());
                    };
                    let ans = Answers { base: (bases[c] + local) as usize, opt_off, priors, value, aux, aux_row, aux_width: G::aux_width() };
                    slot.look.as_mut().ok_or("internal: a lookahead answer without a lookahead")?.answer(&ans)?;
                }
                None => {}
            }
            advance_slot(sh, slot, &mut ch.bufs, &mut ch.results, &mut ch.samples, &mut ch.parked, scratch, &mut n)
        }))
        .unwrap_or_else(|p| {
            // the scratch world may be mid-transition
            scratch.game = None;
            let msg = panic_msg(p);
            // (where: the hook's note of this thread's last panic - this one; crate::panic_site)
            let site = crate::panic_site::take();
            let Some(gid) = gid else {
                return Err(format!("search worker panicked: {msg}"));
            };
            // the game panicked (docs/search.md 2.18): what it sent this step is taken back, it is dropped (an aborted
            // result row, reason "panic", no samples) and its failure kept for replay; the run goes on
            for (b, s) in ch.bufs.iter_mut().zip(&snaps) {
                b.rollback(s);
            }
            ch.results.truncate(outs.0);
            ch.samples.truncate(outs.1);
            ch.parked.truncate(outs.2);
            drop_game(sh, slot, gid, msg, site, &mut ch.results);
            Ok(())
        });
        if let Some(gid) = gid {
            let ns = t0.elapsed().as_nanos() as u64;
            let k = &sh.counters;
            if ns > k.step_max_ns.load(Ordering::Relaxed) && k.step_max_ns.fetch_max(ns, Ordering::Relaxed) < ns {
                k.step_max_gid.store(gid as u64, Ordering::Relaxed);
            }
            if ns > SLOW_STEP_NS {
                k.slow_steps.fetch_add(1, Ordering::Relaxed);
            }
        }
        if let Err(e) = r {
            let tag = slot.tag.as_ref().or(slot.setup.as_ref().map(|s| &s.tag)).map(|t| format!(" (queued setup {t:?})")).unwrap_or_default();
            return Err(format!("game {}{tag} (driver seed {}): {e}", gid.map(|x| x as i64).unwrap_or(-1), cfg.seed));
        }
    }
    let k = &sh.counters;
    k.sims.fetch_add(n.sims, Ordering::Relaxed);
    k.leaves.fetch_add(n.leaves, Ordering::Relaxed);
    k.ext_requests.fetch_add(n.ext, Ordering::Relaxed);
    k.restart_sims.fetch_add(n.lost, Ordering::Relaxed);
    k.restarts.fetch_add(n.restarts, Ordering::Relaxed);
    k.recorded.fetch_add(n.recorded, Ordering::Relaxed);
    k.minor.fetch_add(n.minor, Ordering::Relaxed);
    if n.view_rows > 0 || n.view_recorded > 0 {
        k.view_rows.fetch_add(n.view_rows, Ordering::Relaxed);
        k.view_recorded.fetch_add(n.view_recorded, Ordering::Relaxed);
    }
    if n.belief_rows > 0 {
        k.belief_rows.fetch_add(n.belief_rows, Ordering::Relaxed);
    }
    if n.row_aborts > 0 {
        k.aborted_row_tokens.fetch_add(n.row_aborts, Ordering::Relaxed);
    }
    if n.value_choices > 0 {
        k.value_choices.fetch_add(n.value_choices, Ordering::Relaxed);
        k.value_choice_rows.fetch_add(n.value_choice_rows, Ordering::Relaxed);
    }
    if n.teacher > 0 {
        k.teacher_decisions.fetch_add(n.teacher, Ordering::Relaxed);
    }
    if n.cap_decisions > 0 {
        k.cap_decisions.fetch_add(n.cap_decisions, Ordering::Relaxed);
        k.cap_full.fetch_add(n.cap_full, Ordering::Relaxed);
        k.cap_sims.fetch_add(n.cap_sims, Ordering::Relaxed);
        k.cap_g_e6.fetch_add(n.cap_g_e6, Ordering::Relaxed);
        k.cap_f_e6.fetch_add(n.cap_f_e6, Ordering::Relaxed);
        k.cap_changed.fetch_add(n.cap_changed, Ordering::Relaxed);
        k.cap_targets.fetch_add(n.cap_targets, Ordering::Relaxed);
        k.cap_forced.fetch_add(n.cap_forced, Ordering::Relaxed);
    }
    if n.esc_checked > 0 || n.esc_walks > 0 || n.esc_triggered > 0 || !n.esc_tags.is_empty() {
        k.esc_checked.fetch_add(n.esc_checked, Ordering::Relaxed);
        k.esc_triggered.fetch_add(n.esc_triggered, Ordering::Relaxed);
        k.esc_walks.fetch_add(n.esc_walks, Ordering::Relaxed);
        k.esc_dropped_sims.fetch_add(n.esc_dropped_sims, Ordering::Relaxed);
        let mut t = lock(&k.esc_tags);
        for &(tag, a, b) in &n.esc_tags {
            let e = t.entry(tag).or_default();
            e.0 += a;
            e.1 += b;
        }
    }
    if n.value_only > 0 {
        k.value_only_decisions.fetch_add(n.value_only, Ordering::Relaxed);
    }
    if n.branches > 0 || n.dev_moves > 0 || n.starts > 0 {
        k.branches.fetch_add(n.branches, Ordering::Relaxed);
        k.dev_moves.fetch_add(n.dev_moves, Ordering::Relaxed);
        k.starts.fetch_add(n.starts, Ordering::Relaxed);
    }
    if n.neartie_seen > 0 || n.merges > 0 {
        k.neartie_seen.fetch_add(n.neartie_seen, Ordering::Relaxed);
        k.merges.fetch_add(n.merges, Ordering::Relaxed);
        k.merge_decisions.fetch_add(n.merge_decisions, Ordering::Relaxed);
    }
    if n.cache_hits > 0 || n.cache_clears > 0 {
        k.cache_hits.fetch_add(n.cache_hits, Ordering::Relaxed);
        k.cache_leaves.fetch_add(n.cache_leaves, Ordering::Relaxed);
        k.cache_partial.fetch_add(n.cache_partial, Ordering::Relaxed);
        k.cache_clears.fetch_add(n.cache_clears, Ordering::Relaxed);
    }
    // (every counter: a chunk's walks may alias through known links without making a link)
    if n.merge != crate::tree::MergeStats::default() || n.merge_shared > 0 {
        k.merge_links.fetch_add(n.merge.links, Ordering::Relaxed);
        k.merge_merged.fetch_add(n.merge.merged, Ordering::Relaxed);
        k.merge_aliases.fetch_add(n.merge.aliases, Ordering::Relaxed);
        k.merge_growths.fetch_add(n.merge.growths, Ordering::Relaxed);
        k.merge_shared.fetch_add(n.merge_shared, Ordering::Relaxed);
    }
    Ok(())
}

/// Row `r`'s auxiliary output (a root belief row's) in an evaluation.
fn belief_of<'a>(aux: &'a [f32], aux_row: &[u32], r: usize, w: usize) -> Result<&'a [f32], String> {
    let k = aux_row.get(r).copied().unwrap_or(NO_AUX);
    if k == NO_AUX {
        return Err(format!("internal: row {r} is not a root belief row"));
    }
    Ok(&aux[k as usize * w..(k as usize + 1) * w])
}

/// Row `r`'s answer in an evaluation (its options' priors, value and margin per seat) as a cache entry.
fn row_answer(opt_off: &[i32], priors: &[f32], value: &[f32], margin: &[f32], r: usize) -> Cached {
    let mut v = [0.0; MAX_SEATS];
    let mut m = [0.0; MAX_SEATS];
    v.copy_from_slice(&value[r * MAX_SEATS..(r + 1) * MAX_SEATS]);
    m.copy_from_slice(&margin[r * MAX_SEATS..(r + 1) * MAX_SEATS]);
    Cached { priors: priors[opt_off[r] as usize..opt_off[r + 1] as usize].into(), value: v, margin: m }
}

/// A row's answer into the game's evaluation cache (at most `cap` entries: emptied first when full).
fn cache_put<G: SearchGame>(slot: &mut Slot<G>, cap: u32, key: u16, k: u128, c: Cached, n: &mut Tally) {
    let net = slot.net;
    if cap == 0 {
        return;
    }
    if slot.cache.len() >= cap as usize {
        slot.cache.clear();
        n.cache_clears += 1;
    }
    slot.cache.insert(key, net, k, &c, slot.n);
}

/// The search of seat `seat` takes its root's belief `pred` (the network's auxiliary output for the
/// root's features, docs/search.md 3.8): every simulation from now on deals its world by it.
fn set_belief<G: SearchGame>(cfg: &DriverCfg, slot: &mut Slot<G>, seat: usize, pred: &[f32]) -> Result<(), String> {
    let s = nn_seat(cfg, slot.gid, seat).ok_or("internal: a belief for a non-network seat")?;
    let live = slot.game.as_ref().ok_or("internal: a belief without a game")?;
    let tree = slot.trees[seat].as_mut().ok_or("internal: a belief without a tree")?;
    let b = Belief { pred: pred.to_vec(), tilt: s.belief_tilt, clip: s.belief_clip, tilts: s.target_tilts(G::AUX) };
    tree.set_belief(Some(b), s.belief_mix, live, &mut slot.search_rng);
    Ok(())
}

fn game_seats(cfg: &DriverCfg, gid: u32) -> &[u16] {
    &cfg.games[gid as usize % cfg.games.len()]
}

fn seat_cfg(cfg: &DriverCfg, gid: u32, p: usize) -> &SeatCfg {
    &cfg.seats[game_seats(cfg, gid)[p] as usize]
}

fn nn_seat(cfg: &DriverCfg, gid: u32, p: usize) -> Option<&NnSeat> {
    match seat_cfg(cfg, gid, p) {
        SeatCfg::Nn(s) => Some(s),
        _ => None,
    }
}

fn is_external(cfg: &DriverCfg, gid: u32, p: usize) -> bool {
    matches!(seat_cfg(cfg, gid, p), SeatCfg::External(_))
}

/// Game `gid`'s resignation counter as it starts (docs/search.md 3.14): None unless a seat of it resigns
/// (`NnSeat::resign_t` > 0; `Driver::new` made its resigning seats agree), its no-resign draw by (seed, gid).
fn resign_state(cfg: &DriverCfg, gid: u32) -> Option<ResignState> {
    let s = game_seats(cfg, gid).iter().find_map(|&i| match &cfg.seats[i as usize] {
        SeatCfg::Nn(s) if s.resign_t > 0.0 => Some(s),
        _ => None,
    })?;
    Some(ResignState { t: s.resign_t, k: s.resign_k, noresign: noresign_pick(cfg.seed, gid, s.resign_noresign), run: 0, lead: 0, fired: None, resigned: false })
}

/// A new search epoch began (`Driver::resume` with another network): drop the slot's trees
/// and pending leaf and restart the search of its current decision from an empty tree,
/// keeping that decision's playout-cap draw. -> simulations thrown away.
fn restart_search<G: SearchGame>(cfg: &DriverCfg, slot: &mut Slot<G>) -> Result<u64, String> {
    let leaf = matches!(slot.pending, Some(Pending::Leaf { .. }));
    let lost = slot.sims as u64 + leaf as u64;
    // (a root belief asked of the old network is asked again of the new one: the reset tree has none)
    if leaf || matches!(slot.pending, Some(Pending::Belief { .. })) {
        slot.pending = None;
    }
    // (a lookahead begins again with the new network: docs/search.md 3.9)
    if matches!(slot.pending, Some(Pending::Look { .. })) {
        slot.pending = None;
    }
    slot.look = None;
    slot.drop_trees();
    // (no answer of the old network is reused: docs/search.md 3.12)
    slot.cache.clear();
    slot.sims = 0;
    if slot.target.is_some() {
        slot.ensure_legal();
        let game = slot.game.as_ref().unwrap();
        let p = game.to_move().ok_or("internal: search target set on a finished game")?;
        let seat = nn_seat(cfg, slot.gid, p).ok_or("internal: search target set for a non-network seat")?;
        let mut t = slot.spare.pop().unwrap_or_default();
        t.reset(game, p, &slot.legal, seat.redet, &mut slot.search_rng);
        // (information-set merging, docs/search.md 3.16: a fresh tree takes the seat's setting)
        t.set_merge(seat.infoset_merge)?;
        if slot.dev_now {
            slot.target = Some(1);                 // (the deviation's root evaluation again)
        }
        t.set_root_min(root_floor(seat.root_min_visits, seat.root_min_visits_max_actions, slot.full, slot.legal.len(), slot.target.unwrap()));
        // (a branch's deviation search is the root's evaluation alone: no Gumbel schedule)
        if let (RootSearch::Gumbel { m, c_visit, c_scale, .. }, false) = (seat.root_search, slot.dev_now) {
            // the decision's Gumbel search again, its noise kept (as its playout-cap draw)
            t.set_gumbel(m, slot.target.unwrap(), &slot.gnoise, c_visit, c_scale);
        }
        slot.trees[p] = Some(t);
    }
    Ok(lost)
}

/// Start game `gid` in `slot` (with the spec of its queued setup, if any): every random
/// stream derives from (driver seed, gid) - with `DriverCfg::paired`, from (driver seed, gid / 2):
/// the two games of a pair share them.
fn init_slot<G: SearchGame>(sh: &Shared<G>, slot: &mut Slot<G>, gid: u32, n_: &mut Tally) -> Result<(), String> {
    let cfg = &sh.cfg;
    let setup = slot.setup.take();
    let spec_now = lock(&sh.spec).clone();
    // (the specs per seat-table row, docs/search.md 2.24: empty unless `set_row_specs`)
    let rows = lock(&sh.row_specs).clone();
    let row = (!rows.is_empty()).then(|| &rows[gid as usize % rows.len()]);
    let mut spec = setup.as_ref().map_or_else(|| row.map_or(&*spec_now, |r| &r.0), |s| &s.spec);
    let stream = if cfg.paired { gid / 2 } else { gid };
    // (the spec's JSON, for a dropped game's failure record: docs/search.md 2.18)
    slot.spec_json = setup.as_ref().map_or_else(|| row.map_or_else(|| lock(&sh.spec_json).clone(), |r| r.1.clone()), |s| s.json.clone());
    // archive starts (docs/search.md 2.11): the game's own start stream, never `base`
    slot.start_ix = None;
    if let Some(sc) = &cfg.starts {
        let mut r = Rng::new(split64(cfg.seed ^ split64(stream as u64 + 1) ^ START_SALT));
        if r.unit() < sc.p {
            let j = r.below(sh.starts.len() as u32) as usize;
            spec = &sh.starts[j];
            slot.start_ix = Some(j as u32);
            n_.starts += 1;
        }
    }
    // branched games (docs/search.md 2.11): the game's own branch stream, never `base`; only a game
    // that draws a branch keeps one
    slot.fork = None;
    slot.branch = None;
    slot.dev_left = 0;
    slot.dev_now = false;
    slot.neartie_seen = 0;
    slot.key_step = u64::MAX;
    slot.merge = None;
    slot.merged = None;
    slot.prefix = Vec::new();
    if let Some(bc) = &cfg.branch {
        let mut r = Rng::new(split64(cfg.seed ^ split64(stream as u64 + 1) ^ BRANCH_SALT));
        if r.unit() < bc.p {
            slot.fork = Some(Box::new(Fork { rng: r, seen: 0, point: None, keys: Vec::new() }));
        }
    }
    let mut base = Rng::new(split64(cfg.seed ^ split64(stream as u64 + 1)));
    let seats = game_seats(cfg, gid);
    let n = seats.len();
    slot.tag = setup.as_ref().map(|s| s.tag.clone());
    let game_seed = base.next_u64();
    let game = G::new_game(spec, n, game_seed)?;
    let team = game.team_size();
    #[allow(clippy::manual_is_multiple_of)] // (rustc < 1.87 on other machines)
    let divides = team != 0 && n % team == 0;
    if !divides {
        return Err(format!("{}: team_size {team} does not divide {n} players", G::NAME));
    }
    slot.resign = resign_state(cfg, gid);
    if slot.resign.is_some() && team != 1 {
        return Err(format!("resign_t: {} plays teams (team_size {team}): resignation is for two-player games of two sides", G::NAME));
    }
    // chained episodes (docs/search.md 2.14): the contest's accumulator; branched games are refused with them
    slot.chain = None;
    if game.chained() {
        if cfg.branch.is_some() {
            return Err(format!("branch: {} chains its episodes (a contest of several, docs/search.md 2.14): branched games are not built for chained episodes", G::NAME));
        }
        slot.chain = Some(Box::default());
    }
    slot.gid = gid;
    slot.n = n;
    slot.rng = Rng::new(base.next_u64());
    slot.noise_rng = Rng::new(base.next_u64());
    slot.search_rng = Rng::new(base.next_u64());
    // one seed per seat whatever its kind, so a bot's stream does not depend on the other seats
    let seeds: Vec<u64> = seats.iter().map(|_| base.next_u64()).collect();
    slot.bots = seats
        .iter()
        .zip(seeds)
        .map(|(&s, seed)| match &cfg.seats[s as usize] {
            SeatCfg::Bot(name) => make_bot::<G>(spec, name, seed),
            _ => None,
        })
        .collect();
    slot.drop_trees();
    slot.game = Some(game);
    slot.legal_ok = false;
    slot.sims = 0;
    slot.target = None;
    slot.full = true;
    slot.budget_pending = false;
    slot.minor = false;
    slot.belief = false;
    slot.decisions = 0;
    slot.ext_moves = 0;
    slot.steps = 0;
    slot.records.clear();
    slot.pdedup.reset();
    slot.rq.clear();
    slot.rv.clear();
    slot.esc_rows.clear();
    slot.view_wait.clear();
    slot.pending = None;
    slot.ext_payload = None;
    slot.moves.clear();
    slot.look = None;
    slot.look_mcts = false;
    slot.look_guard = None;
    slot.cache.clear();
    // (the game's trace, docs/search.md 2.17: its seed and real moves)
    slot.game_seed = game_seed;
    slot.trace = sh.trace.load(Ordering::Relaxed).then(Vec::new);
    slot.trace_setups.clear();
    slot.fail_log.clear();
    slot.in_move = None;
    Ok(())
}

/// Drop the slot's game `gid` after a panic inside it (docs/search.md 2.18): its failure (seed, spec, real moves, the
/// message) is kept for `Driver::take_failures`, counted (`game_panics`) and logged (one stderr line); its result row
/// is an aborted row (reason `"panic"`, not over, no samples - a chained contest's finished episodes' samples go too);
/// the slot is free for the next game. The game itself is never touched again (it may be mid-transition).
fn drop_game<G: SearchGame>(sh: &Shared<G>, slot: &mut Slot<G>, gid: u32, msg: String, site: Option<String>, results: &mut Vec<GameResult>) {
    let cfg = &sh.cfg;
    // inside a real move: the chosen action itself when nothing of it reached the log, else a single-option step after it
    let (phase, panic_move) = match slot.in_move.take() {
        Some((a, len)) if slot.fail_log.len() == len => ("move", Some(a)),
        Some(_) => ("move", None),
        None => ("search", None),
    };
    let n = slot.n.max(cfg.games[gid as usize % cfg.games.len()].len());
    eprintln!("game panic: game {gid} (driver seed {}) dropped after {} real moves: {msg}", cfg.seed, slot.fail_log.len());
    let spec = if slot.spec_json.is_empty() { lock(&sh.spec_json).to_string() } else { slot.spec_json.to_string() };
    lock(&sh.failures).push(GameFailure {
        gid,
        driver_seed: cfg.seed,
        game_seed: slot.game_seed,
        players: n,
        spec,
        tag: slot.tag.clone(),
        start: slot.start_ix,
        branch: slot.branch.clone(),
        steps: std::mem::take(&mut slot.fail_log),
        message: msg,
        site,
        phase,
        panic_move,
    });
    sh.counters.game_panics.fetch_add(1, Ordering::Relaxed);
    let mut draw = vec![0.0; n];
    draw.fill(1.0 / n as f32);
    results.push(GameResult {
        gid,
        n,
        over: false,
        aborted: true,
        result: draw,
        scores: vec![0.0; n],
        steps: slot.steps,
        decisions: slot.decisions,
        ext_moves: slot.ext_moves,
        rounds: 0,
        samples: 0,
        tag: slot.tag.take(),
        moves: std::mem::take(&mut slot.moves),
        branch: slot.branch.take(),
        start: slot.start_ix.take(),
        neartie: None,
        escalated: Vec::new(),
        branched: false,
        resign: None,
        abort_reason: Some("panic"),
        episodes: Vec::new(),
        trace: None,
        log: None,
    });
    slot.game = None;
    slot.start = None;
    slot.setup = None;
    slot.chain = None;
    slot.resign = None;
    slot.fork = None;
    slot.merge = None;
    slot.merged = None;
    slot.row_abort = false;
    slot.dev_left = 0;
    slot.dev_now = false;
    slot.records.clear();
    slot.pdedup.reset();
    slot.rq.clear();
    slot.rv.clear();
    slot.esc_rows.clear();
    slot.view_wait.clear();
    slot.drop_trees();
    slot.look = None;
    slot.look_mcts = false;
    slot.look_guard = None;
    slot.pending = None;
    slot.ext_payload = None;
    slot.legal_ok = false;
    slot.target = None;
    slot.sims = 0;
    slot.cache.clear();
    slot.trace = None;
    slot.trace_setups.clear();
    slot.spec_json = Arc::new(String::new());
    slot.gid = NO_GAME;
}

/// Expand the slot's pending leaf with its evaluation and back it up. `vrow`: `value` / `margin`
/// are relative to the tree's viewer (a value-only row, `LeafView::Root`), else to the leaf's
/// decider.
#[allow(clippy::too_many_arguments)]
fn apply_eval<G: SearchGame>(cfg: &DriverCfg, slot: &mut Slot<G>, seat: usize, node: u32, vrow: bool, priors: &[f32], value: &[f32], margin: &[f32]) -> Result<(), String> {
    let s = nn_seat(cfg, slot.gid, seat).ok_or("internal: pending leaf of a non-network seat")?;
    let tree = slot.trees[seat].as_mut().ok_or("internal: pending leaf without a tree")?;
    // (a merged tree's growth leaf is evaluated with its world's options: docs/search.md 3.16)
    if priors.len() != tree.leaf_acts(node).len() {
        return Err("internal: evaluation option count mismatch".into());
    }
    let vp = if vrow { tree.viewer } else { tree.player(node) };
    let (util, win) = leaf_values_team(value, margin, vp, slot.n, s.margin_w, tree.team);
    tree.expand_leaf(node, priors, &util, &win);
    tree.backup(&slot.path, &util, &win);
    // (root Dirichlet noise: PUCT's; a Gumbel search has its Gumbel noise instead, docs/search.md 3.7)
    if node == tree.root && s.selfplay && slot.full && s.root_search == RootSearch::Puct {
        let r = tree.root;
        tree.add_noise(r, s.alpha, s.eps, &mut slot.noise_rng);
    }
    slot.sims += 1;
    Ok(())
}

/// Play the slot's game until its search needs a network evaluation, an external seat is to
/// move, or the game ends (or parks at a deferred terminal).
#[allow(clippy::too_many_arguments)]
fn advance_slot<G: SearchGame>(sh: &Shared<G>, slot: &mut Slot<G>, bufs: &mut [LeafBuf], results: &mut Vec<GameResult>, samples: &mut Vec<Record>, parked: &mut Vec<Parked<G>>, scratch: &mut WScratch<G>, n: &mut Tally) -> Result<(), String> {
    let cfg = &sh.cfg;
    loop {
        // (a game that resigned at its last decision ends here: docs/search.md 3.14)
        let resigned = slot.resign.as_ref().is_some_and(|r| r.resigned);
        let g = slot.game.as_ref().unwrap();
        // (a near-tie branch that merged back into its game ends here too: docs/search.md 2.11.1)
        let Some(p) = g.to_move().filter(|_| slot.steps < cfg.max_steps && !resigned && !slot.row_abort && slot.merged.is_none()) else {
            finish(sh, slot, results, samples, parked, n)?;
            if slot.game.is_some() {
                // the game drew a branch (docs/search.md 2.11): its slot plays it now
                continue;
            }
            return Ok(());
        };
        if let SeatCfg::External(key) = seat_cfg(cfg, slot.gid, p) {
            if let Some(pl) = slot.ext_payload.take() {
                apply_external(slot, &pl, &mut scratch.sim.key)?;
                continue;
            }
            let buf = &mut bufs[*key as usize];
            let local = buf.len() as u32;
            buf.states.push(g.export_state());
            buf.player.push(p as i32);
            buf.n_players.push(slot.n as i32);
            buf.gid.push(slot.gid as i64);
            slot.pending = Some(Pending::Ext { key: *key, local });
            n.ext += 1;
            return Ok(());
        }
        slot.ensure_legal();
        if slot.legal.is_empty() {
            return Err(format!("seat {p} to move without legal actions"));
        }
        if slot.legal.len() == 1 {
            let a = slot.legal[0];
            apply(cfg, slot, a, &mut scratch.sim.key)?;
            continue;
        }
        if let Some(bot) = slot.bots[p].as_mut() {
            let a = bot.choose(slot.game.as_ref().unwrap(), &slot.legal);
            apply(cfg, slot, a, &mut scratch.sim.key)?;
            continue;
        }
        let seat = nn_seat(cfg, slot.gid, p).ok_or("internal: a seat without a player")?;
        if slot.key_step != slot.steps && cfg.branch.as_ref().is_some_and(|b| b.one_alt()) {
            // near-tie branches (docs/search.md 2.11.1), once per network decision state: a game holding a branch point
            // keeps the state's merge key; a branch after its deviation checks it against its game's - a merge ends it
            // (the loop's top) - and plays its deviation, the runner-up, at its first decision without a search. A kind
            // branch (2.11.2) plays its deviation the same way and never merges.
            slot.key_step = slot.steps;
            if cfg.branch.as_ref().is_some_and(|b| b.neartie().is_some()) && merge_point(slot) {
                continue;
            }
            if slot.dev_left > 0 {
                play_alt(cfg, slot, &mut scratch.sim.key, n)?;
                continue;
            }
        }
        if slot.target.is_none() {
            // a teacher decision (docs/search.md 3.19): the game names the move; no search
            scratch.teach.clear();
            if slot.game.as_ref().unwrap().teacher_policy(&slot.legal, &mut scratch.teach) {
                teacher_step(cfg, slot, seat, p, &scratch.teach, &mut scratch.sim.key, n)?;
                continue;
            }
        }
        if seat.value_choice_worlds > 0 && slot.target.is_none() && slot.game.as_ref().unwrap().value_choice() {
            // a value choice (docs/search.md 3.17): a one-ply lookahead values the options, the seat
            // chooses by the values; never recorded
            if value_choice_step(slot, seat, p, bufs, &mut scratch.sim.key, n, cfg)? {
                return Ok(());
            }
            continue;
        }
        if let Some(lc) = seat.look.as_deref() {
            // a lookahead seat (docs/search.md 3.9): the lookahead decides, unless it fell back to the
            // seat's MCTS search for this decision
            if !slot.look_mcts {
                if look_step(sh, slot, seat, lc, p, bufs, &mut scratch.sim.key)? {
                    return Ok(());
                }
                continue;
            }
        }
        if slot.target.is_none() {
            if slot.dev_left > 0 && !slot.game.as_ref().unwrap().minor_decision() {
                // a branch's deviation move (docs/search.md 2.11): the network's priors alone
                start_dev(slot, seat, p);
            } else {
                start(slot, seat, p);
            }
        }
        if slot.budget_pending && slot.sims >= slot.target.unwrap() {
            // (docs/search.md 3.21: the fresh root is evaluated; its priors choose the budget)
            choose_budget(slot, seat, p);
        }
        if slot.sims >= slot.target.unwrap() && seat.escalate.is_some() && escalate(slot, seat, p, n) {
            // (the escalation trigger, docs/search.md 3.25: a probe walk to make, or the decision searched again as full)
            continue;
        }
        if slot.sims >= slot.target.unwrap() {
            n.minor += slot.minor as u64;
            decide(cfg, slot, seat, p, &mut scratch.sim.key, n, &sh.counters.look)?;
            continue;
        }
        let walk = Walk { c_puct: seat.c_puct, chance_k: seat.chance_k, margin_w: seat.margin_w };
        let live = slot.game.as_ref().unwrap();
        let sg = scratch.game.get_or_insert_with(|| live.clone());
        let tree = slot.trees[p].as_mut().unwrap();
        // the root's belief (docs/search.md 3.8): asked once per search, from the root's features
        // (the live decision, the decider's own view: the same in every world). A fresh root's first
        // simulation is its own leaf (nothing dealt is read) and the belief row goes with it; a
        // reused root's simulations wait for the row alone.
        let brow = slot.belief && tree.belief().is_none();
        if brow && tree.expanded(tree.root) {
            let buf = &mut bufs[seat.key as usize];
            let local = buf.len() as u32;
            if let Some(cap) = push_belief_row(buf, live, p, slot.n, slot.gid) {
                row_over(cfg, slot, buf, local, "belief", cap);
                continue;
            }
            n.belief_rows += 1;
            slot.pending = Some(Pending::Belief { key: seat.key, local, seat: p });
            return Ok(());
        }
        std::mem::swap(&mut slot.path, &mut scratch.sim.path);
        let m0 = tree.merge_stats();
        let r = tree.simulate(live, sg, &mut slot.search_rng, &walk, &mut scratch.sim);
        std::mem::swap(&mut slot.path, &mut scratch.sim.path);
        if let (Some(a), Some(b)) = (m0, tree.merge_stats()) {
            // (information-set merging, docs/search.md 3.16: this walk's links, merges, aliases, growth leaf)
            n.merge.links += b.links - a.links;
            n.merge.merged += b.merged - a.merged;
            n.merge.aliases += b.aliases - a.aliases;
            n.merge.growths += b.growths - a.growths;
        }
        match r? {
            Sim::Terminal => {
                slot.sims += 1;
                n.sims += 1;
            }
            Sim::Leaf { node, player } if seat.eval_cache > 0 => {
                // the game's evaluation cache (docs/search.md 3.12): each row is looked up by the hash
                // of its features and options; a cached row is not sent
                let buf = &mut bufs[seat.key as usize];
                let local = buf.len() as u32;
                let acts = tree.leaf_acts(node);
                // (information-set merging, docs/search.md 3.16: the leaf's row of the viewer - its own row at a
                // viewer's leaf, the value-only row at another seat's - as the merged tree encoded it, not again)
                let shared = leaf_obs(sh, tree, node);
                if let Some(cap) = encode_leaf_row(buf, sg, player, shared.filter(|_| player == tree.viewer), n) {
                    row_over(cfg, slot, buf, local, "leaf", cap);
                    continue;
                }
                buf.overrides(sg, player, acts);
                let lkey = cache_key(buf.row_hash(G::NUM_FEATURES), acts);
                let leaf = slot.cache.get(seat.key, slot.net, lkey, slot.n);
                if leaf.is_some() {
                    buf.unrow(G::NUM_FEATURES);
                } else {
                    buf.seal();
                    buf.nopt.push(acts.len() as i32);
                    buf.opt_action.extend(acts.iter().map(|&a| a as i32));
                    buf.player.push(player as i32);
                    buf.n_players.push(slot.n as i32);
                    buf.gid.push(slot.gid as i64);
                    buf.extra.push(ROW_LEAF);
                }
                let vrow = seat.leaf_value_view == LeafView::Root && player != tree.viewer;
                let (mut vkey, mut view) = (None, None);
                if vrow {
                    if let Some(cap) = encode_leaf_row(buf, sg, tree.viewer, shared, n) {
                        row_over(cfg, slot, buf, local, "value", cap);
                        continue;
                    }
                    let k = cache_key(buf.row_hash(G::NUM_FEATURES), &[]);
                    view = slot.cache.get(seat.key, slot.net, k, slot.n);
                    if view.is_some() {
                        buf.unrow(G::NUM_FEATURES);
                    } else {
                        buf.seal();
                        buf.nopt.push(0);
                        buf.player.push(tree.viewer as i32);
                        buf.n_players.push(slot.n as i32);
                        buf.gid.push(slot.gid as i64);
                        buf.extra.push(ROW_VALUE);
                        n.view_rows += 1;
                        vkey = Some(k);
                    }
                }
                n.cache_hits += leaf.is_some() as u64 + view.is_some() as u64;
                if let Some(l) = leaf.as_ref().filter(|_| !vrow || view.is_some()) {
                    // every row cached: the leaf is expanded now and the search goes on (a fresh root's
                    // belief row is then sent alone, as a reused root's, above)
                    let (v, m) = view.as_ref().map_or((&l.value, &l.margin), |w| (&w.value, &w.margin));
                    apply_eval(cfg, slot, p, node, vrow, &l.priors, v, m)?;
                    n.sims += 1;
                    n.cache_leaves += 1;
                    continue;
                }
                n.cache_partial += (leaf.is_some() || view.is_some()) as u64;
                if brow {
                    // (an unexpanded root: this leaf is the root itself)
                    if node != tree.root {
                        return Err("internal: a fresh root's first leaf is not the root".into());
                    }
                    if let Some(cap) = push_belief_row(buf, live, p, slot.n, slot.gid) {
                        row_over(cfg, slot, buf, local, "belief", cap);
                        continue;
                    }
                    n.belief_rows += 1;
                }
                let lkey = leaf.is_none().then_some(lkey);
                slot.pending = Some(Pending::Leaf { key: seat.key, local, seat: p, node, vrow, brow, part: Some(Box::new(LeafPart { lkey, leaf, vkey, view })) });
                n.leaves += 1;
                return Ok(());
            }
            Sim::Leaf { node, player } => {
                let buf = &mut bufs[seat.key as usize];
                let local = buf.len() as u32;
                // (the leaf's row of the viewer from the merged tree's encoding: as with the eval cache, above)
                let shared = leaf_obs(sh, tree, node);
                if let Some(cap) = encode_leaf_row(buf, sg, player, shared.filter(|_| player == tree.viewer), n) {
                    row_over(cfg, slot, buf, local, "leaf", cap);
                    continue;
                }
                let acts = tree.leaf_acts(node);
                buf.overrides(sg, player, acts);
                buf.seal();
                buf.nopt.push(acts.len() as i32);
                buf.opt_action.extend(acts.iter().map(|&a| a as i32));
                buf.player.push(player as i32);
                buf.n_players.push(slot.n as i32);
                buf.gid.push(slot.gid as i64);
                buf.extra.push(ROW_LEAF);
                // root-view leaf values (docs/search.md 3.6): another seat's leaf also sends a
                // value-only row (no options) of the tree's viewer, the root decider, right after it
                let vrow = seat.leaf_value_view == LeafView::Root && player != tree.viewer;
                if vrow {
                    if let Some(cap) = encode_leaf_row(buf, sg, tree.viewer, shared, n) {
                        row_over(cfg, slot, buf, local, "value", cap);
                        continue;
                    }
                    buf.seal();
                    buf.nopt.push(0);
                    buf.player.push(tree.viewer as i32);
                    buf.n_players.push(slot.n as i32);
                    buf.gid.push(slot.gid as i64);
                    buf.extra.push(ROW_VALUE);
                    n.view_rows += 1;
                }
                if brow {
                    // (an unexpanded root: this leaf is the root itself)
                    if node != tree.root {
                        return Err("internal: a fresh root's first leaf is not the root".into());
                    }
                    if let Some(cap) = push_belief_row(buf, live, p, slot.n, slot.gid) {
                        row_over(cfg, slot, buf, local, "belief", cap);
                        continue;
                    }
                    n.belief_rows += 1;
                }
                slot.pending = Some(Pending::Leaf { key: seat.key, local, seat: p, node, vrow, brow, part: None });
                n.leaves += 1;
                return Ok(());
            }
        }
    }
}

/// A lookahead's rows into a key's leaf buffer (docs/search.md 3.9): one row each, `encode(viewer)`
/// with its options (none: value-only), kind as given; a game with tails / pointer overrides: each row's tail and
/// overrides (`row_tail`, docs/search.md 2.15), a row past the row limit dropped and its capacity kept in `over`
/// (the caller aborts the game).
struct LeafSink<'a> {
    buf: &'a mut LeafBuf,
    gid: u32,
    n: usize,
    /// The last row's features may still be written (sealed at the next row, or on drop).
    open: bool,
    /// A row passed the row limit: its capacity (the lookahead's step then failed; `look_over`).
    over: Option<usize>,
}

impl Drop for LeafSink<'_> {
    fn drop(&mut self) {
        if self.open {
            self.buf.seal();
        }
    }
}

impl<G: SearchGame> RowSink<G> for LeafSink<'_> {
    fn push_row(&mut self, viewer: usize, opts: &[u16], kind: u8) -> &mut [f32] {
        if self.open {
            self.buf.seal();
        }
        self.open = true;
        let b = &mut *self.buf;
        b.nopt.push(opts.len() as i32);
        b.opt_action.extend(opts.iter().map(|&a| a as i32));
        b.player.push(viewer as i32);
        b.n_players.push(self.n as i32);
        b.gid.push(self.gid as i64);
        b.extra.push(kind);
        b.row_x(G::NUM_FEATURES)
    }
    fn pop_row(&mut self) {
        // (only the row just pushed: the lookahead pops a duplicate observation's row at once)
        debug_assert!(self.open, "pop_row without an open row");
        self.open = false;
        let b = &mut *self.buf;
        let k = b.nopt.pop().unwrap_or(0) as usize;
        b.opt_action.truncate(b.opt_action.len() - k);
        b.player.pop();
        b.n_players.pop();
        b.gid.pop();
        b.extra.pop();
        b.unrow(G::NUM_FEATURES);
    }
    fn row_tail(&mut self, tail: &TailBuf, ov: &[(u32, i64)]) -> Result<(), String> {
        let b = &mut *self.buf;
        if b.tails {
            b.tb.copy_from(tail);
            if let Some(cap) = b.over() {
                RowSink::<G>::pop_row(self);
                self.over = Some(cap);
                return Err(format!("max_row_tokens: a lookahead row of capacity {cap}"));
            }
        }
        if b.pointers {
            b.ov_open.clear();
            b.ov_open.extend_from_slice(ov);
        }
        Ok(())
    }
}

/// A lookahead's or value choice's row past the row limit (`LeafSink::over`, docs/search.md 2.15): the rows the
/// game sent this step (from `local`) are taken back, the lookahead dropped and the game aborted.
fn look_over<G: SearchGame>(cfg: &DriverCfg, slot: &mut Slot<G>, buf: &mut LeafBuf, local: u32, kind: &str, cap: usize) {
    buf.truncate_rows(local as usize, G::NUM_FEATURES);
    slot.look = None;
    abort_game::<G>(cfg, slot, kind, cap);
}

/// The lookahead of seat `p`'s pending decision (docs/search.md 3.9): created at the decision's first
/// step (its belief from the seat's settings, its worlds dealt from the slot's search stream), stepped
/// until it needs rows (-> true: the slot waits for the batch) or decides: its move is played, or
/// (every stage over the budget, `Last::Mcts`) the decision goes to the seat's MCTS search (-> false
/// either way: the slot goes on). Its counters go to the driver's `LookTotals`.
#[allow(clippy::too_many_arguments)]
fn look_step<G: SearchGame>(sh: &Shared<G>, slot: &mut Slot<G>, seat: &NnSeat, lc: &LookCfg, p: usize, bufs: &mut [LeafBuf], key: &mut Vec<u64>) -> Result<bool, String> {
    let t0 = Instant::now();
    if lc.guard > 0.0 && slot.look.is_none() && slot.game.as_ref().is_some_and(|g| g.minor_decision()) {
        // (the guarded player: a minor decision is the MCTS search's alone)
        slot.look_mcts = true;
        return Ok(false);
    }
    if slot.look.is_none() {
        let live = slot.game.as_ref().ok_or("internal: a lookahead without a game")?;
        let belief = (seat.belief_tilt > 0.0).then_some((seat.belief_tilt, seat.belief_clip, seat.belief_mix));
        slot.look = Some(Box::new(Look::new(lc.clone(), live, p, belief, Vec::new(), Vec::new(), false)?));
    }
    let buf = &mut bufs[seat.key as usize];
    let local = buf.len() as u32;
    let mut sink = LeafSink { buf, gid: slot.gid, n: slot.n, open: false, over: None };
    let look = slot.look.as_mut().unwrap();
    let r = look.step(&mut sink, &mut slot.search_rng);
    let over = sink.over;
    drop(sink);
    let busy = t0.elapsed().as_secs_f64();
    if let Some(cap) = over {
        look_over(&sh.cfg, slot, &mut bufs[seat.key as usize], local, "lookahead", cap);
        return Ok(false);
    }
    let r = r?;
    if let LookStep::Rows(_) = r {
        lock(&sh.counters.look).busy_s += busy;
        slot.pending = Some(Pending::Look { key: seat.key, local });
        return Ok(true);
    }
    let look = slot.look.take().unwrap();
    let outcome = look.outcome().ok_or("internal: a lookahead done without an outcome")?;
    {
        let mut t = lock(&sh.counters.look);
        t.busy_s += busy;
        t.add(look.stats(), outcome == Outcome::Mcts);
    }
    match outcome {
        Outcome::Act(_) if lc.guard > 0.0 => {
            // the guarded player: the MCTS search decides, against the lookahead's values (`decide`)
            let mut l = look;
            let means = l.options()?.into_iter().map(|o| (o.act, o.mean)).collect();
            slot.look_guard = Some((means, lc.guard));
            slot.look_mcts = true;
        }
        Outcome::Act(a) => {
            slot.decisions += 1;
            apply(&sh.cfg, slot, a, key)?;
        }
        Outcome::Mcts => slot.look_mcts = true,
    }
    Ok(false)
}

/// A value choice of seat `p` (docs/search.md 3.17): a one-ply `Look` of the decision - `value_choice_worlds`
/// worlds dealt from the slot's search stream by `determinize`, each option played in each, the state one
/// decision on valued by the network from `p`'s view (a value-only row; terminal states by their result;
/// rows shared by observation) - created at the decision's first step and stepped until it needs rows (->
/// true: the slot waits for the batch) or has its values: the move is `value_choice_pick` over the options'
/// means at the seat's temperature (from the slot's noise stream), played without a record (-> false).
#[allow(clippy::too_many_arguments)]
fn value_choice_step<G: SearchGame>(slot: &mut Slot<G>, seat: &NnSeat, p: usize, bufs: &mut [LeafBuf], key: &mut Vec<u64>, n: &mut Tally, cfg: &DriverCfg) -> Result<bool, String> {
    if slot.look.is_none() {
        let live = slot.game.as_ref().ok_or("internal: a value choice without a game")?;
        let lc = LookCfg { plies: 1, worlds: seat.value_choice_worlds, ..LookCfg::default() };
        slot.look = Some(Box::new(Look::new(lc, live, p, None, Vec::new(), Vec::new(), false)?));
    }
    let buf = &mut bufs[seat.key as usize];
    let local = buf.len() as u32;
    let mut sink = LeafSink { buf, gid: slot.gid, n: slot.n, open: false, over: None };
    let look = slot.look.as_mut().unwrap();
    let r = look.step(&mut sink, &mut slot.search_rng);
    let over = sink.over;
    drop(sink);
    if let Some(cap) = over {
        look_over(cfg, slot, &mut bufs[seat.key as usize], local, "value choice", cap);
        return Ok(false);
    }
    if let LookStep::Rows(_) = r? {
        slot.pending = Some(Pending::Look { key: seat.key, local });
        return Ok(true);
    }
    let mut look = slot.look.take().unwrap();
    if !matches!(look.outcome(), Some(Outcome::Act(_))) {
        return Err("internal: a value choice's lookahead fell back (it has no budget)".into());
    }
    let rows = look.stats().rows;
    let mut opts: Vec<(u16, f64)> = look.options()?.into_iter().map(|o| (o.act, o.mean)).collect();
    // (the decision's option order: the first best on a tie, the draw's order)
    slot.ensure_legal();
    let pos = |a: u16| slot.legal.iter().position(|&x| x == a).unwrap_or(usize::MAX);
    opts.sort_by_key(|o| pos(o.0));
    if opts.len() != slot.legal.len() {
        return Err(format!("internal: a value choice valued {} of {} options", opts.len(), slot.legal.len()));
    }
    let a = value_choice_pick(&opts, seat.value_choice_temp, &mut slot.noise_rng)?;
    n.value_choices += 1;
    n.value_choice_rows += rows;
    slot.decisions += 1;
    apply(cfg, slot, a, key)?;
    Ok(false)
}

/// The guarded player's move (`LookCfg::guard`): the MCTS move `a`, unless the lookahead's best root
/// option (the first best mean) has a mean over the MCTS move's above the margin -> (the move, whether
/// the lookahead's). An MCTS move the lookahead did not expand (a capped root) stays.
/// A teacher decision of seat `p` (docs/search.md 3.19): `pi` is the game's policy over `slot.legal`. Checked (one
/// weight per option, finite, >= 0, a positive sum; anything else an error naming the game's policy, never a
/// fallback to the search), normalised; the move is its first largest weight. A recording self-play seat records
/// the decision as a search's would be (the decider's row, its auxiliary targets, the options) with this policy as
/// its target and no root value (`q` = the outcome); no branch reservoir, no resignation count. The decision counts
/// toward `temp_moves` as any decision.
fn teacher_step<G: SearchGame>(cfg: &DriverCfg, slot: &mut Slot<G>, seat: &NnSeat, p: usize, pi: &[f32], key: &mut Vec<u64>, n: &mut Tally) -> Result<(), String> {
    let legal = &slot.legal;
    if pi.len() != legal.len() || pi.iter().any(|w| !w.is_finite() || *w < 0.0) {
        return Err(format!("{}: a teacher policy {pi:?} over {} options (one finite weight >= 0 per legal action)", G::NAME, legal.len()));
    }
    let tot: f64 = pi.iter().map(|&w| w as f64).sum();
    if tot <= 0.0 {
        return Err(format!("{}: a teacher policy of total weight {tot} (it must be positive)", G::NAME));
    }
    let mut i = 0;
    for (k, &w) in pi.iter().enumerate() {
        if w > pi[i] {
            i = k;
        }
    }
    let a = legal[i];
    // (every teacher decision of a recording seat: no search, so no fast / full draw)
    let rec = cfg.record && seat.selfplay && seat.record && slot.dev_left == 0;
    if rec {
        let target: Vec<f32> = pi.iter().map(|&w| (w as f64 / tot) as f32).collect();
        let g = slot.game.as_ref().unwrap();
        let opts = legal.clone();
        let mut x = vec![0.0f32; G::NUM_FEATURES];
        let (tail, ov) = record_row(g, p, &opts, &mut x);
        if let Some(cap) = record_over::<G>(cfg, &tail) {
            abort_game::<G>(cfg, slot, "record", cap);
            return Ok(());
        }
        let tail = slot.pdedup.split(p, tail);
        let mut aux = Vec::new();
        if cfg.aux {
            aux.resize(G::aux_width(), 0.0);
            g.aux_target(p, &mut aux);
        }
        let step = slot.trace.as_ref().map_or(0, |t| t.len() as u32);
        slot.records.push(Held::pack(Record { x, player: p as u8, n_players: slot.n as u8, opts, pi: target, z: [0.0; MAX_SEATS], q: [0.0; MAX_SEATS], sc: [0.0; MAX_SEATS], net: slot.net, aux, step, tail, ov }));
        slot.rq.push(None);
        note_value_q(slot.game.as_ref().unwrap(), seat, slot.records.len() - 1..slot.records.len(), &mut slot.rv);
        n.recorded += 1;
    }
    n.teacher += 1;
    slot.decisions += 1;
    apply(cfg, slot, a, key)
}

fn guard_move(means: &[(u16, f64)], margin: f64, a: u16) -> (u16, bool) {
    let Some(&(_, m)) = means.iter().find(|x| x.0 == a) else { return (a, false) };
    let mut best = means[0];
    for &x in means {
        if x.1 > best.1 {
            best = x;
        }
    }
    if best.0 != a && best.1 - m > margin {
        (best.0, true)
    } else {
        (a, false)
    }
}

/// The merged tree's encoding of the walk's leaf from its viewer (`Tree::leaf_obs`; None when off, when the walk did
/// not encode its leaf, or when a test turned the reuse off).
fn leaf_obs<'t, G: SearchGame>(sh: &Shared<G>, tree: &'t Tree<G>, node: u32) -> Option<ObsRow<'t>> {
    #[cfg(test)]
    if sh.counters.share_off.load(Ordering::Relaxed) {
        return None;
    }
    let _ = sh;
    let (idx, val) = tree.leaf_obs(node)?;
    let tail = if G::TAILS.is_empty() { None } else { Some(tree.leaf_obs_tail(node)?) };
    Some(ObsRow { idx, val, tail })
}

/// A merged tree's encoding of a leaf (`leaf_obs`): the head's non-zero pairs and, for a game with tails, the
/// sealed tail of the same encoding (docs/search.md 2.15).
#[derive(Clone, Copy)]
struct ObsRow<'t> {
    idx: &'t [u32],
    val: &'t [f32],
    tail: Option<&'t TailBuf>,
}

/// A row of the slot's game passed the row limit (docs/search.md 2.15, 6): the open row and every row the game
/// sent this step (from `local`) are taken back and the game is aborted.
fn row_over<G: SearchGame>(cfg: &DriverCfg, slot: &mut Slot<G>, buf: &mut LeafBuf, local: u32, kind: &str, cap: usize) {
    buf.unrow(G::NUM_FEATURES);
    buf.truncate_rows(local as usize, G::NUM_FEATURES);
    abort_game::<G>(cfg, slot, kind, cap);
}

/// Abort the slot's game for the row limit: it ends at the advance loop's top as aborted (`GameResult::aborted`,
/// reason `max_row_tokens`, no samples), counted (`aborted_row_tokens`) and logged (one stderr line).
fn abort_game<G: SearchGame>(cfg: &DriverCfg, slot: &mut Slot<G>, kind: &str, cap: usize) {
    let limit = cfg.max_row_tokens.unwrap_or(G::MAX_ROW_TOKENS);
    eprintln!("max_row_tokens: game {} (driver seed {}) aborted: its {kind} row has capacity {cap} > {limit}", slot.gid, cfg.seed);
    slot.row_abort = true;
    slot.pending = None;
}

/// A record's row (docs/search.md 2.15): `encode(viewer)` into `x` (zeroed) for a game without tails or pointer
/// overrides; else `encode_row` with its sealed tail and the overrides against `opts` (a row with options).
/// Also a replayed record's (`record::replay`, docs/search.md 2.17): the same row bit for bit.
pub(crate) fn record_row<G: SearchGame>(g: &G, viewer: usize, opts: &[u16], x: &mut [f32]) -> (TailRow, Vec<(u32, i64)>) {
    if G::TAILS.is_empty() && !G::OPTION_POINTERS {
        g.encode(viewer, x);
        return (TailRow::default(), Vec::new());
    }
    let mut tb = crate::tail::TailBuf::new(G::TAILS);
    g.encode_row(viewer, x, &mut tb);
    tb.seal();
    let mut ov = Vec::new();
    if G::OPTION_POINTERS && !opts.is_empty() {
        g.option_overrides(viewer, opts, &mut ov);
        check_overrides(&ov, opts.len());
    }
    (tb.to_row(), ov)
}

/// The capacity of a record's row when it passes the row limit (docs/search.md 2.15).
fn record_over<G: SearchGame>(cfg: &DriverCfg, tail: &TailRow) -> Option<usize> {
    if G::TAILS.is_empty() {
        return None;
    }
    let cap = G::HEAD_TOKENS + tail.len();
    (cap > cfg.max_row_tokens.unwrap_or(G::MAX_ROW_TOKENS)).then_some(cap)
}

/// A leaf's row of `viewer` into `buf` (sealed by the caller): `encode(viewer)` of `g`, or `shared` - the merged
/// tree's `encode_sparse(viewer)` of the same state (docs/search.md 3.16), the same row bit for bit by that
/// contract, one encode fewer.
/// -> the row's capacity when it passes the row limit (`LeafBuf::encode_row`; the row is still open).
fn encode_leaf_row<G: SearchGame>(buf: &mut LeafBuf, g: &G, viewer: usize, shared: Option<ObsRow>, n: &mut Tally) -> Option<usize> {
    match shared {
        Some(o) => {
            n.merge_shared += 1;
            buf.push_pairs(o.idx, o.val, G::NUM_FEATURES, o.tail)
        }
        None => buf.encode_row(g, viewer),
    }
}

/// A root belief row (`ROW_BELIEF`, docs/search.md 3.8): `encode(p)` of the live game, no options.
/// -> the row's capacity when it passes the row limit (the row taken back: nothing pushed).
fn push_belief_row<G: SearchGame>(buf: &mut LeafBuf, live: &G, p: usize, n: usize, gid: u32) -> Option<usize> {
    if let Some(cap) = buf.encode_row(live, p) {
        return Some(cap);
    }
    buf.seal();
    buf.nopt.push(0);
    buf.player.push(p as i32);
    buf.n_players.push(n as i32);
    buf.gid.push(gid as i64);
    buf.extra.push(ROW_BELIEF);
    None
}

/// Start the search for the pending decision of seat `p` (legal actions in `slot.legal`).
fn start<G: SearchGame>(slot: &mut Slot<G>, seat: &NnSeat, p: usize) {
    // the playout cap's rule by the prior's uncertainty (docs/search.md 3.21): the coin is drawn here, where the
    // random rule draws it (the same stream position), and compared once the root's priors are known (`choose_budget`)
    let adaptive = seat.p_full_rule != FullRule::Random && seat.sims_fast.is_some();
    if adaptive {
        slot.cap_draw = slot.rng.unit();
        slot.full = false;
        slot.target = Some(1);
    } else {
        slot.full = seat.sims_fast.is_none() || slot.rng.unit() < seat.p_full;
        slot.target = Some(if slot.full { seat.sims } else { seat.sims_fast.unwrap() });
        slot.cap_f = seat.p_full;
    }
    let game = slot.game.as_ref().unwrap();
    // full searches at chosen decision classes (docs/search.md 3.24): the coin above was drawn all the same (the
    // streams do not move); a decision of a listed class takes the full budget whatever it said
    slot.forced = false;
    if seat.selfplay && seat.sims_fast.is_some() && seat.full_forced(game.decision_tag()) {
        slot.forced = adaptive || !slot.full;
        slot.full = true;
        slot.target = Some(seat.sims);
        slot.cap_f = 1.0;
    }
    // a minor decision (self-play seats with sims_minor): its own budget, never recorded (the
    // playout-cap draw above is made all the same, so the streams do not depend on it)
    slot.minor = seat.selfplay && seat.sims_minor.is_some() && game.minor_decision();
    if slot.minor {
        slot.full = false;
        slot.target = seat.sims_minor;
    }
    slot.budget_pending = adaptive && !slot.minor && !slot.full;
    // (the escalation trigger checks the decision once its search is done, docs/search.md 3.25)
    slot.esc = Esc::Off;
    slot.escalated = false;
    slot.esc_extra = 0;
    // a lighter decision class (`SearchGame::sims_divisor`): the drawn budget divided
    let div = game.sims_divisor();
    if div > 1 {
        slot.target = slot.target.map(|t| (t / div).max(1));
    }
    // the root's belief (docs/search.md 3.8): full searches, or every one with belief_fast; a
    // reused tree's belief was its last decision's (`Tree::advance` cleared it)
    slot.belief = seat.takes_belief(slot.full);
    match slot.trees[p].as_mut() {
        None => {
            let mut t = slot.spare.pop().unwrap_or_default();
            t.reset(game, p, &slot.legal, seat.redet, &mut slot.search_rng);
            // (information-set merging, docs/search.md 3.16: a fresh tree takes the seat's setting)
            t.set_merge(seat.infoset_merge).expect("internal: set_merge right after reset");
            slot.trees[p] = Some(t);
        }
        Some(t) => {
            t.set_base(game, &mut slot.search_rng);
            if seat.selfplay && slot.full && t.expanded(t.root) && seat.root_search == RootSearch::Puct {
                let r = t.root;
                t.add_noise(r, seat.alpha, seat.eps, &mut slot.noise_rng);
            }
        }
    }
    if slot.budget_pending {
        // (docs/search.md 3.21: a reused root's priors are known now; a fresh root's after its own evaluation, the
        // search's one simulation until then - no noise, root floor or full search's belief before the budget)
        let t = slot.trees[p].as_mut().unwrap();
        if t.expanded(t.root) {
            choose_budget(slot, seat, p);
        } else {
            t.set_root_min(0);
        }
        return;
    }
    // the root minimum visits of this search (docs/search.md 3.5; 0 = off: the tree's walks
    // are PUCT's alone; a reused root's visits count toward the floor)
    let k = root_floor(seat.root_min_visits, seat.root_min_visits_max_actions, slot.full, slot.legal.len(), slot.target.unwrap());
    let t = slot.trees[p].as_mut().unwrap();
    t.set_root_min(k);
    // the Gumbel root search (docs/search.md 3.7): every search of the seat (full, fast, minor). Its
    // noise replaces the root Dirichlet noise and the temperature: a self-play seat's first
    // `temp_moves` searched decisions are searched with it, later ones (and an evaluation seat's
    // with scale 0) without. The schedule is that of the search's simulations (a fresh root's own
    // evaluation takes its first one: its walks are the schedule's first target - 1); a reused root's
    // earlier visits are not in it.
    if let RootSearch::Gumbel { m, scale, c_visit, c_scale } = seat.root_search {
        let s = if seat.selfplay && slot.decisions >= seat.temp_moves { 0.0 } else { scale };
        slot.gnoise.clear();
        if s > 0.0 {
            for _ in 0..slot.legal.len() {
                slot.gnoise.push(s * crate::noise::gumbel(&mut slot.noise_rng));
            }
        }
        t.set_gumbel(m, slot.target.unwrap(), &slot.gnoise, c_visit, c_scale);
    }
}

/// The escalation trigger (`NnSeat::escalate`, docs/search.md 3.25), seat `p`'s search done: true when the search goes
/// on - a probe walk set up, or the decision escalated to a full search from a fresh root - false when the decision is
/// to be decided now. A playout-cap self-play seat's fast search (not minor, not a branch's deviation) is checked once:
/// its move (argmax of the visits without forced walks, then P0) and its neglected root options (visits <= neglect, or
/// a share below `share`); each neglected option is valued one step from the root - Q from its visits when it has
/// them, else one probe walk (`Tree::probe_root`: counted as forced, so the decision's visit-based outputs leave it
/// out), `samples` walks when its move meets chance (an outcome key under it). The search escalates when a neglected
/// option's value is at least the move's Q - delta.
fn escalate<G: SearchGame>(slot: &mut Slot<G>, seat: &NnSeat, p: usize, n: &mut Tally) -> bool {
    let e = seat.escalate.expect("internal: escalate without its settings");
    if matches!(slot.esc, Esc::Done) {
        return false;
    }
    let tree = slot.trees[p].as_mut().unwrap();
    let root = tree.root;
    if matches!(slot.esc, Esc::Off) {
        if slot.full || slot.minor || slot.dev_now || !seat.selfplay || seat.sims_fast.is_none() || !tree.expanded(root) {
            slot.esc = Esc::Done;
            return false;
        }
        let n0 = tree.root_visits_pruned();
        if n0.len() < 2 {
            slot.esc = Esc::Done;
            return false;
        }
        let tot: u64 = n0.iter().map(|&x| x as u64).sum();
        let best = argmax_visits(&n0, &tree.priors0(root));
        let cands: Vec<usize> = (0..n0.len()).filter(|&i| i != best && (n0[i] <= e.neglect || (n0[i] as f64) < e.share * tot as f64)).collect();
        n.esc_checked += 1;
        let left = cands.len() as u32 * e.samples;
        slot.esc = Esc::Probe { best, cands, left };
    }
    let Esc::Probe { best, cands, left } = &mut slot.esc else { unreachable!() };
    // the next probe walk: the first neglected option short of its walks (a bound on them all, `left`: a walk that is
    // lost - a restart - is not waited for)
    if *left > 0 {
        for &i in cands.iter() {
            let need = if tree.nouts(root, i) > 0 { e.samples } else { 1 };
            if tree.n_of(root, i) < need {
                *left -= 1;
                tree.probe_root(i);
                slot.target = Some(slot.target.unwrap() + 1);
                slot.esc_extra += 1;
                n.esc_walks += 1;
                return true;
            }
        }
    }
    let q = |i: usize| {
        let k = tree.n_of(root, i);
        (k > 0).then(|| tree.w_of(root, i) / k as f64)
    };
    let Some(qb) = q(*best) else {
        slot.esc = Esc::Done;
        return false;
    };
    let fire = cands.iter().any(|&i| q(i).is_some_and(|x| x >= qb - e.delta));
    let tag = slot.game.as_ref().unwrap().decision_tag();
    n.esc_tag(tag, false);
    slot.esc = Esc::Done;
    if !fire {
        return false;
    }
    // escalated: the fast search is dropped, the decision searched as a full one from a fresh root - the full budget
    // (the game's divisor applied), the root noise at the root's evaluation (`apply_eval`), the full search's belief
    // and root floor; recorded, its rows flagged
    n.esc_triggered += 1;
    n.esc_tag(tag, true);
    n.esc_dropped_sims += slot.sims as u64;
    let game = slot.game.as_ref().unwrap();
    let t = slot.trees[p].as_mut().unwrap();
    t.reset(game, p, &slot.legal, seat.redet, &mut slot.search_rng);
    t.set_merge(seat.infoset_merge).expect("internal: set_merge right after reset");
    slot.full = true;
    slot.escalated = true;
    slot.esc_extra = 0;
    let div = game.sims_divisor();
    let target = if div > 1 { (seat.sims / div).max(1) } else { seat.sims };
    slot.target = Some(target);
    slot.sims = 0;
    slot.belief = seat.takes_belief(true);
    t.set_root_min(root_floor(seat.root_min_visits, seat.root_min_visits_max_actions, true, slot.legal.len(), target));
    true
}

/// The budget of a decision under `FullRule::PriorUncertainty` (docs/search.md 3.21), its root expanded: full when
/// the coin drawn at `start` is below the chance `full_share` of the root's priors P0 (before any noise); then what
/// `start` sets by the draw - the budget (the game's divisor applied), the belief, the root noise of a full search
/// (after the root's evaluation, as `start` adds it to a reused root), the root floor.
fn choose_budget<G: SearchGame>(slot: &mut Slot<G>, seat: &NnSeat, p: usize) {
    slot.budget_pending = false;
    let t = slot.trees[p].as_mut().unwrap();
    let r = t.root;
    slot.cap_f = seat.p_full_rule.full_share(seat.p_full, &t.priors0(r));
    slot.full = slot.cap_draw < slot.cap_f;
    let mut target = if slot.full { seat.sims } else { seat.sims_fast.unwrap() };
    let div = slot.game.as_ref().unwrap().sims_divisor();
    if div > 1 {
        target = (target / div).max(1);
    }
    slot.target = Some(target);
    slot.belief = seat.takes_belief(slot.full);
    if seat.selfplay && slot.full && seat.root_search == RootSearch::Puct {
        t.add_noise(r, seat.alpha, seat.eps, &mut slot.noise_rng);
    }
    t.set_root_min(root_floor(seat.root_min_visits, seat.root_min_visits_max_actions, slot.full, slot.legal.len(), target));
}

/// Start a branch's deviation search of seat `p`'s decision (docs/search.md 2.11): the root's own
/// evaluation alone (one simulation; none when a reused root is expanded already) for the network's
/// priors - no noise, floor, Gumbel schedule or belief, never recorded.
fn start_dev<G: SearchGame>(slot: &mut Slot<G>, seat: &NnSeat, p: usize) {
    slot.full = false;
    slot.budget_pending = false;
    slot.minor = false;
    slot.belief = false;
    slot.dev_now = true;
    slot.esc = Esc::Done;
    slot.escalated = false;
    slot.esc_extra = 0;
    let game = slot.game.as_ref().unwrap();
    match slot.trees[p].as_mut() {
        None => {
            let mut t = slot.spare.pop().unwrap_or_default();
            t.reset(game, p, &slot.legal, seat.redet, &mut slot.search_rng);
            t.set_merge(seat.infoset_merge).expect("internal: set_merge right after reset");
            slot.trees[p] = Some(t);
        }
        Some(t) => t.set_base(game, &mut slot.search_rng),
    }
    let t = slot.trees[p].as_mut().unwrap();
    t.set_root_min(0);
    t.clear_gumbel();
    slot.target = Some(if t.expanded(t.root) { 0 } else { 1 });
}

/// A branch's deviation move (docs/search.md 2.11): sampled from the root's priors P0 (the network's
/// policy, before any noise) raised to 1 / temp, from the branch's own stream; nothing recorded.
fn deviate<G: SearchGame>(cfg: &DriverCfg, slot: &mut Slot<G>, p: usize, key: &mut Vec<u64>, n: &mut Tally) -> Result<(), String> {
    let temp = cfg.branch.as_ref().ok_or("internal: a deviation without branch settings")?.temp;
    let tree = slot.trees[p].as_ref().unwrap();
    let root = tree.root;
    let p0 = tree.priors0(root);
    let acts = tree.acts(root);
    if p0.len() != acts.len() || acts.len() < 2 {
        return Err("internal: a deviation search without the root's priors".into());
    }
    let differ = cfg.branch.as_ref().is_some_and(|b| b.differ);
    // (BranchCfg::differ: the first deviation leaves the game's own move out)
    let own = slot.branch.as_ref().filter(|b| differ && b.played == 0).map(|b| b.action);
    let w: Vec<f64> = p0.iter().zip(acts).map(|(&x, &a)| if Some(a) == own { 0.0 } else { (x.max(0.0) as f64).powf(1.0 / temp) }).collect();
    let tot: f64 = w.iter().sum();
    let i = if tot > 0.0 && tot.is_finite() {
        let mut r = slot.rng.unit() * tot;
        let mut i = w.len() - 1;
        for (k, &x) in w.iter().enumerate() {
            r -= x;
            if r < 0.0 {
                i = k;
                break;
            }
        }
        i
    } else {
        slot.rng.below(acts.len() as u32) as usize
    };
    let a = acts[i];
    if let Some(b) = slot.branch.as_mut() {
        if b.played == 0 {
            b.same_first = a == b.action;
        }
        b.played += 1;
    }
    slot.dev_left -= 1;
    slot.dev_now = false;
    slot.decisions += 1;
    n.dev_moves += 1;
    apply(cfg, slot, a, key)
}

/// A near-tie network decision state (docs/search.md 2.11.1; `advance_slot`, once per state): a game holding a branch
/// point keeps its merge key; a branch watching for a merge, after its deviation, compares its key with its game's
/// -> true when it merged (`Slot::merged`: the branch ends at the loop's top with its game's outcome).
fn merge_point<G: SearchGame>(slot: &mut Slot<G>) -> bool {
    let g = slot.game.as_ref().unwrap();
    if let Some(f) = slot.fork.as_mut().filter(|f| f.point.is_some()) {
        if let Some(k) = g.merge_key() {
            f.keys.push((slot.steps, k));
        }
        return false;
    }
    if slot.dev_left > 0 {
        return false;
    }
    let Some(m) = slot.merge.as_ref() else {
        return false;
    };
    if g.merge_key().is_some_and(|k| m.keys.contains(&k)) {
        slot.merged = Some(slot.decisions.saturating_sub(m.dev_decisions));
        return true;
    }
    false
}

/// Outcome-weighted value targets (docs/search.md 3.23): the records `records` - made at the pending decision of the
/// live game `g` - take the seat's `value_q_tags` v of the decision's class (`SearchGame::decision_tag`), if listed.
fn note_value_q<G: SearchGame>(g: &G, seat: &NnSeat, records: std::ops::Range<usize>, rv: &mut Vec<(u32, f32)>) {
    if seat.value_q_tags.is_empty() {
        return;
    }
    if let Some(v) = seat.value_q_of(g.decision_tag()) {
        rv.extend(records.map(|i| (i as u32, v)));
    }
}

/// A one-deviation branch's deviation: a near-tie branch's (docs/search.md 2.11.1) - the runner-up its game's search
/// could not separate from the game's move - or a kind branch's (2.11.2) - another option drawn at its branch point;
/// played at the branch's first network decision (the branch point) without a search; nothing recorded.
fn play_alt<G: SearchGame>(cfg: &DriverCfg, slot: &mut Slot<G>, key: &mut Vec<u64>, n: &mut Tally) -> Result<(), String> {
    let alt = slot.branch.as_ref().and_then(|b| b.alt).ok_or("internal: a one-deviation branch without its deviation")?;
    slot.ensure_legal();
    if !slot.legal.contains(&alt) {
        return Err(format!("internal: a branch's deviation {alt} is not legal at its branch point"));
    }
    if let Some(b) = slot.branch.as_mut() {
        b.played += 1;
    }
    slot.dev_left = 0;
    slot.dev_now = false;
    slot.decisions += 1;
    n.dev_moves += 1;
    apply(cfg, slot, alt, key)
}

/// Choose the move after the search; the training record (`n.recorded`) and value-only records
/// (`n.view_recorded`) it makes.
#[allow(clippy::too_many_arguments)]
fn decide<G: SearchGame>(cfg: &DriverCfg, slot: &mut Slot<G>, seat: &NnSeat, p: usize, key: &mut Vec<u64>, n: &mut Tally, look: &Mutex<LookTotals>) -> Result<(), String> {
    if slot.dev_now {
        return deviate(cfg, slot, p, key, n);
    }
    let tree = slot.trees[p].as_ref().unwrap();
    let root = tree.root;
    // value-only records waiting for this seat's next search (`ViewTarget::NextQ`, docs/search.md
    // 3.6) take its root value (without forced walks, as a record's q); a minor search is too small
    let gumbel = tree.gumbel_on();
    if !slot.view_wait.is_empty() && !slot.minor && slot.view_wait.iter().any(|w| w.1 as usize == p) {
        let w = if gumbel {
            tree.gumbel_q()
        } else if tree.pruning() {
            tree.root_win_pruned()
        } else {
            tree.win(root)
        };
        let rq = &mut slot.rq;
        slot.view_wait.retain(|&(i, o)| {
            if o as usize != p {
                return true;
            }
            rq[i as usize] = w;
            false
        });
    }
    let nv_all = tree.visits(root);
    // with the root minimum visits (docs/search.md 3.5) the visit-based outputs - temperature
    // sampling, the 'visits' rule, the 'visits' target, the root value q - leave the forced walks
    // out; the 'cq' rule and target read Q from every visit
    let pruned = if tree.pruning() { Some(tree.root_visits_pruned()) } else { None };
    let nv: &[u32] = pruned.as_deref().unwrap_or(&nv_all);
    let p0 = tree.priors0(root);
    let acts = tree.acts(root);
    let tot: u64 = nv.iter().map(|&x| x as u64).sum();
    // the playout cap's counters (docs/search.md 3.21): every capped decision (sims_fast, not minor)
    let capped = seat.sims_fast.is_some() && !slot.minor;
    if capped {
        n.cap_decisions += 1;
        n.cap_full += slot.full as u64;
        // (the search's budget: the escalation trigger's probe walks of a fast search are not, docs/search.md 3.25)
        n.cap_sims += slot.target.unwrap_or(0).saturating_sub(slot.esc_extra) as u64;
        n.cap_g_e6 += (seat.p_full_rule.g_of(&p0) * 1e6).round() as u64;
        n.cap_f_e6 += (slot.cap_f.clamp(0.0, 1.0) * 1e6).round() as u64;
        n.cap_forced += (slot.full && slot.forced) as u64;
    }
    let i = if nv.is_empty() {
        0
    } else if let Some(i) = tree.gumbel_choose() {
        // the Gumbel search's move (docs/search.md 3.7): its noise did the sampling
        i
    } else if seat.selfplay && slot.decisions < seat.temp_moves && tot > 0 {
        let mut r = slot.rng.unit() * tot as f64;
        let mut i = nv.len() - 1;
        for (k, &c) in nv.iter().enumerate() {
            r -= c as f64;
            if r < 0.0 {
                i = k;
                break;
            }
        }
        i
    } else {
        // the seat's rule (docs/search.md 3.3): argmax (N, P0) by default, or the completed-Q
        // logits' argmax (Select::choose, the code SearchTree.root_select runs)
        match seat.select {
            Select::Visits => argmax_visits(nv, &p0),
            sel => sel.choose(&p0, &nv_all, &tree.values(root), tree.value0(root)),
        }
    };
    let mut a = acts[i];
    if let Some((means, margin)) = slot.look_guard.take() {
        // the guarded lookahead player (docs/search.md 3.9): this search's move unless the lookahead's
        // margin over it exceeds the guard
        let (b, over) = guard_move(&means, margin, a);
        a = b;
        let mut t = lock(look);
        t.guard_decisions += 1;
        t.guard_overrides += over as u64;
    }
    // (a seat with `record` false - a league opponent - records nothing; the move is the same)
    // (a branch records nothing before its deviation moves are played: docs/search.md 2.11)
    let rec = cfg.record && seat.selfplay && seat.record && slot.full && slot.dev_left == 0;
    if rec {
        let r0 = slot.records.len();
        let g = slot.game.as_ref().unwrap();
        // a value-only decision (docs/search.md 3.20, opt-in by the game): the decider's row without its options and
        // policy target - a value-only row of the seat to move; its q, auxiliary targets and everything else as below
        let vonly = g.value_only_decision();
        let (opts, pi): (&[u16], Vec<f32>) = if vonly {
            (&[], Vec::new())
        } else {
            let pi = match seat.policy_target {
                PolicyTarget::Visits if tot > 0 => nv.iter().map(|&c| (c as f64 / tot as f64) as f32).collect(),
                PolicyTarget::Visits => p0.clone(),
                PolicyTarget::CompletedQ { c_visit, c_scale, prior_w } => tree.cq_target_w(root, c_visit, c_scale, prior_w),
            };
            if capped && !pi.is_empty() && pi.len() == p0.len() {
                // (did the search move the target's argmax off the prior's? the first maximum of each)
                let am = |v: &[f32]| (0..v.len()).fold(0, |b, k| if v[k] > v[b] { k } else { b });
                n.cap_targets += 1;
                n.cap_changed += (am(&pi) != am(&p0)) as u64;
            }
            (acts, pi)
        };
        let mut x = vec![0.0f32; G::NUM_FEATURES];
        let (tail, ov) = record_row(g, p, opts, &mut x);
        if let Some(cap) = record_over::<G>(cfg, &tail) {
            abort_game::<G>(cfg, slot, "record", cap);
            return Ok(());
        }
        let tail = slot.pdedup.split(p, tail);
        // the decider's auxiliary targets from the true state (a label only: never in `x`)
        let mut aux = Vec::new();
        if cfg.aux {
            aux.resize(G::aux_width(), 0.0);
            g.aux_target(p, &mut aux);
        }
        let step = slot.trace.as_ref().map_or(0, |t| t.len() as u32);
        slot.records.push(Held::pack(Record { x, player: p as u8, n_players: slot.n as u8, opts: opts.to_vec(), pi, z: [0.0; MAX_SEATS], q: [0.0; MAX_SEATS], sc: [0.0; MAX_SEATS], net: slot.net, aux, step, tail, ov }));
        slot.rq.push(if gumbel {
            tree.gumbel_q()
        } else if pruned.is_some() {
            tree.root_win_pruned()
        } else {
            tree.win(root)
        });
        n.recorded += 1;
        n.value_only += vonly as u64;
        // value-only samples (docs/search.md 3.6): the real state from every other recording
        // seat's view, in its perspective, no options; q per the seat's view_target
        if seat.view_samples > 0.0 && view_pick(cfg.seed, slot.gid, slot.decisions, seat.view_samples) {
            let g = slot.game.as_ref().unwrap();
            for o in 0..slot.n {
                if o == p || !nn_seat(cfg, slot.gid, o).is_some_and(|s| s.selfplay && s.record) {
                    continue;
                }
                let mut x = vec![0.0f32; G::NUM_FEATURES];
                let (tail, _) = record_row(g, o, &[], &mut x);
                if let Some(cap) = record_over::<G>(cfg, &tail) {
                    abort_game::<G>(cfg, slot, "record", cap);
                    return Ok(());
                }
                let tail = slot.pdedup.split(o, tail);
                // (with auxiliary targets: the observer's, as a decider's are the decider's)
                let mut aux = Vec::new();
                if cfg.aux {
                    aux.resize(G::aux_width(), 0.0);
                    g.aux_target(o, &mut aux);
                }
                if seat.view_target == ViewTarget::NextQ {
                    slot.view_wait.push((slot.records.len() as u32, o as u8));
                }
                slot.records.push(Held::pack(Record { x, player: o as u8, n_players: slot.n as u8, opts: Vec::new(), pi: Vec::new(), z: [0.0; MAX_SEATS], q: [0.0; MAX_SEATS], sc: [0.0; MAX_SEATS], net: slot.net, aux, step, tail, ov: Vec::new() }));
                slot.rq.push(None);
                n.view_recorded += 1;
            }
        }
        // (the records of this state - the decider's and its value-only rows - at a listed decision class: their value
        // target, docs/search.md 3.23)
        note_value_q(slot.game.as_ref().unwrap(), seat, r0..slot.records.len(), &mut slot.rv);
        if slot.escalated {
            // (the rows of an escalated search - the decider's and its value-only rows: GameResult::escalated)
            slot.esc_rows.extend(r0 as u32..slot.records.len() as u32);
        }
    }
    // branching (docs/search.md 2.11): the reservoir over the game's eligible decisions - a
    // recording self-play seat's search of a decision (>= 2 options) that is not minor - keeps a copy
    // of the state at a uniformly drawn one, from the game's branch stream
    if let Some(nt) = cfg.branch.as_ref().and_then(|b| b.neartie()) {
        // the near-tie rule (docs/search.md 2.11.1): a game's (never a branch's) recording full searches of a decision
        // that is not minor, the gate on the root's statistics (every visit) - the eligible ones are counted in every
        // game and are the reservoir's of a game that drew a branch; nothing of it changes the game
        let g = slot.game.as_ref().unwrap();
        if slot.branch.is_none() && cfg.record && seat.selfplay && seat.record && slot.full && !g.minor_decision() {
            let ia = acts.iter().position(|&x| x == a).ok_or("internal: the move is not a root option")?;
            if let Some((alt, gap)) = nt.alt(acts, &nv_all, &tree.values(root), &p0, ia, |b| g.branch_alt_ok(a, b)) {
                slot.neartie_seen += 1;
                n.neartie_seen += 1;
                if let Some(f) = slot.fork.as_mut() {
                    f.seen += 1;
                    if f.rng.unit() * (f.seen as f64) < 1.0 {
                        let tag = g.decision_tag();
                        f.point = Some(ForkPoint { game: g.clone(), decisions: slot.decisions, steps: slot.steps, moves: slot.moves.clone(), at: f.seen - 1, action: a, prefix: slot.fail_log.clone(), alt: Some(alt), gap, tag });
                    }
                }
            }
        }
    } else if let Some(tags) = cfg.branch.as_ref().and_then(|b| b.kinds()) {
        // the kind rule (docs/search.md 2.11.2): a game's (never a branch's) recording self-play seat's searched decision
        // that is not minor, of a listed class, with another option `branch_alt_ok` accepts - the reservoir of a game
        // that drew a branch keeps it with its deviation, drawn uniformly among those options from the branch stream
        if let Some(f) = slot.fork.as_mut() {
            let g = slot.game.as_ref().unwrap();
            if cfg.record && seat.selfplay && seat.record && !g.minor_decision() {
                let tag = g.decision_tag();
                if tags.binary_search(&tag).is_ok() {
                    let alts: Vec<u16> = acts.iter().copied().filter(|&b| b != a && g.branch_alt_ok(a, b)).collect();
                    if !alts.is_empty() {
                        f.seen += 1;
                        if f.rng.unit() * (f.seen as f64) < 1.0 {
                            let alt = alts[f.rng.below(alts.len() as u32) as usize];
                            f.point = Some(ForkPoint { game: g.clone(), decisions: slot.decisions, steps: slot.steps, moves: slot.moves.clone(), at: f.seen - 1, action: a, prefix: slot.fail_log.clone(), alt: Some(alt), gap: 0.0, tag });
                        }
                    }
                }
            }
        }
    } else if let Some(f) = slot.fork.as_mut() {
        let g = slot.game.as_ref().unwrap();
        if cfg.record && seat.selfplay && seat.record && !g.minor_decision() {
            f.seen += 1;
            if f.rng.unit() * (f.seen as f64) < 1.0 {
                f.point = Some(ForkPoint { game: g.clone(), decisions: slot.decisions, steps: slot.steps, moves: slot.moves.clone(), at: f.seen - 1, action: a, prefix: slot.fail_log.clone(), alt: None, gap: 0.0, tag: 0 });
            }
        }
    }
    slot.decisions += 1;
    // self-play resignation (docs/search.md 3.14): a resigning seat's full search - exactly the searches that
    // make its records - counts with its root win vector (a record's q); when the rule fires the game ends
    // here, before the move, every record kept (a no-resign game only notes where it would have). A decision
    // the game marks `can_concede` false (a chained game between its episodes, docs/search.md 2.14) is not counted.
    let concedable = slot.resign.is_some() && slot.game.as_ref().unwrap().can_concede();
    if let Some(rs) = slot.resign.as_mut().filter(|_| seat.resign_t > 0.0 && slot.full && slot.dev_left == 0 && concedable) {
        let w = if gumbel {
            tree.gumbel_q()
        } else if pruned.is_some() {
            tree.root_win_pruned()
        } else {
            tree.win(root)
        };
        if rs.count(w, slot.n, slot.decisions, slot.steps, slot.records.len()) && !rs.noresign {
            rs.resigned = true;
            return Ok(());
        }
    }
    apply(cfg, slot, a, key)?;
    Ok(())
}

/// Apply a real move: the transition (single-option decisions of non-external seats are
/// auto-stepped, as in the search), then tree reuse.
fn apply<G: SearchGame>(cfg: &DriverCfg, slot: &mut Slot<G>, a: u16, key: &mut Vec<u64>) -> Result<(), String> {
    let gid = slot.gid;
    let g = slot.game.as_mut().unwrap();
    let p = g.to_move().ok_or("internal: move in a finished game")?;
    if (slot.moves.len() as u32) < cfg.move_log {
        // (the move log, a diagnostic: every caller has the decision's legal actions in slot.legal)
        slot.moves.push((p as u8, a, slot.legal.clone()));
    }
    // (observable answers, docs/search.md 3.18: the mover's decision class, and the seats the transition stepped
    // through single options itself - no key records those; the trace of a live game's real moves, 2.17)
    let tag = tag_of(&*g);
    let stepped = std::cell::Cell::new(0u32);
    let trace = &mut slot.trace;
    // (a panic inside this transition is a "move" panic: GameFailure::phase, docs/search.md 2.18)
    slot.in_move = Some((a, slot.fail_log.len()));
    let fail_log = &mut slot.fail_log;
    transition_each(
        g,
        a,
        None,
        key,
        &mut slot.legal,
        |q| {
            let auto = !is_external(cfg, gid, q);
            if auto {
                stepped.set(stepped.get() | 1 << q);
            }
            auto
        },
        |s| {
            if let Some(t) = trace.as_mut() {
                t.push(TraceStep::Act(s));
            }
            fail_log.push(TraceStep::Act(s));
        },
    )
    .map_err(|e| format!("move {a} failed: {e}"))?;
    slot.in_move = None;
    let stepped = stepped.get();
    slot.legal_ok = true;
    slot.steps += 1;
    slot.look_mcts = false;
    slot.look_guard = None;
    let nxt = g.to_move();
    for q in 0..slot.n {
        // (a merged tree finds the next root by the real observation too: `Tree::advance_in`, docs/search.md 3.16; a
        // game with observable answers follows each tree's real line, 3.18: `Tree::follow`)
        let keep = match (slot.trees[q].as_mut(), nxt) {
            (Some(t), Some(_)) => t.follow(p, a, tag, key, stepped, slot.game.as_ref().unwrap(), &slot.legal),
            _ => false,
        };
        if !keep {
            slot.drop_tree(q);
        }
    }
    slot.sims = 0;
    slot.target = None;
    Ok(())
}

/// Apply an external seat's answer: the game may have changed in any way, so every tree goes.
fn apply_external<G: SearchGame>(slot: &mut Slot<G>, payload: &str, key: &mut Vec<u64>) -> Result<(), String> {
    key.clear();
    let g = slot.game.as_mut().unwrap();
    g.apply_external(payload, key).map_err(|e| format!("external move failed: {e} (payload {payload:?})"))?;
    if let Some(t) = slot.trace.as_mut() {
        t.push(TraceStep::Ext(payload.to_string()));
    }
    slot.fail_log.push(TraceStep::Ext(payload.to_string()));
    slot.ext_moves += 1;
    slot.steps += 1;
    slot.legal_ok = false;
    slot.look = None;
    slot.look_mcts = false;
    slot.look_guard = None;
    slot.drop_trees();
    slot.sims = 0;
    slot.target = None;
    Ok(())
}

/// The game ended (or hit max_steps): result row and training samples; a game over at a
/// deferred terminal is parked instead (its records, root values and payload; `Driver::resolve`
/// emits them later).
fn finish<G: SearchGame>(sh: &Shared<G>, slot: &mut Slot<G>, results: &mut Vec<GameResult>, samples: &mut Vec<Record>, parked: &mut Vec<Parked<G>>, n_: &mut Tally) -> Result<(), String> {
    let cfg = &sh.cfg;
    if slot.chain.is_some() {
        return finish_episode(sh, slot, results, samples, n_);
    }
    let g = slot.game.take().unwrap();
    // (a resigned game is over: its result is the resignation's, docs/search.md 3.14; an aborted
    // game has no result: not over, so it emits no samples, `SearchGame::aborted`)
    let resign = slot.resign.take();
    // (a game aborted by the row limit has no result either: docs/search.md 2.15)
    let row_abort = std::mem::take(&mut slot.row_abort);
    n_.row_aborts += row_abort as u64;
    // (a near-tie branch that merged is over: its outcome is its game's, docs/search.md 2.11.1)
    let merged = slot.merged.take();
    let merge = slot.merge.take();
    let outcome = merged.and(merge.map(|m| m.out));
    let over = !row_abort && ((g.to_move().is_none() && !g.aborted()) || resign.as_ref().is_some_and(|r| r.resigned) || outcome.is_some());
    let gid = slot.gid;
    let start = slot.start_ix.take();
    let fork = slot.fork.take();
    if let (Some(b), Some(k)) = (slot.branch.as_mut(), merged) {
        b.merged = Some(k);
        n_.merges += 1;
        n_.merge_decisions += k as u64;
    }
    let neartie = (slot.branch.is_none() && cfg.branch.as_ref().is_some_and(|b| b.neartie().is_some())).then_some(slot.neartie_seen);
    // the game's trace (docs/search.md 2.17): its seed, real moves, setup record and - over - its margins
    // (a merged near-tie branch: its margins are its game's, as its records' sc - docs/search.md 2.11.1)
    let margins_of = |g: &G| -> Vec<f32> {
        match &outcome {
            Some(o) => o.margins.clone(),
            None if over && !g.deferred() => (0..slot.n).map(|i| g.margin(i)).collect(),
            None => Vec::new(),
        }
    };
    let trace = slot.trace.take().map(|steps| Box::new(GameTrace { seed: slot.game_seed, steps, setup: g.record_setup(), margins: margins_of(&g), episode_setups: Vec::new() }));
    // the game's log (docs/search.md 2.20): its real moves as the failure log kept them (not a branch's: refused)
    let log = game_log(sh, slot, &g, &slot.records);
    let done = Done { gid, tag: slot.tag.take(), n: slot.n, steps: slot.steps, decisions: slot.decisions, ext_moves: slot.ext_moves, moves: std::mem::take(&mut slot.moves), branch: slot.branch.take(), start, resign: resign.as_ref().map(|r| r.info()), trace, abort: row_abort.then_some("max_row_tokens"), log, neartie, outcome };
    slot.dev_left = 0;
    slot.dev_now = false;
    let records = std::mem::take(&mut slot.records);
    slot.pdedup.reset();
    let rq = std::mem::take(&mut slot.rq);
    let rv = std::mem::take(&mut slot.rv);
    let esc = std::mem::take(&mut slot.esc_rows);
    slot.view_wait.clear();
    slot.drop_trees();
    slot.look = None;
    slot.look_mcts = false;
    slot.look_guard = None;
    slot.gid = NO_GAME;
    slot.pending = None;
    slot.ext_payload = None;
    slot.legal_ok = false;
    if over && done.outcome.is_none() && g.deferred() {
        if fork.as_ref().is_some_and(|f| f.point.is_some()) {
            return Err("branch: a game at a deferred terminal cannot branch (docs/search.md 2.11)".into());
        }
        if resign.is_some() {
            return Err("resign_t: a game with deferred terminals cannot resign (its outcome comes from outside: docs/search.md 3.14)".into());
        }
        if done.trace.is_some() {
            return Err("set_trace: a game at a deferred terminal can't be traced (its result comes from outside: docs/search.md 2.17)".into());
        }
        let payload = g.deferred_payload().map_err(|e| format!("deferred_payload: {e}"))?;
        let records: Vec<ParkedRecord> = if cfg.record { records.into_iter().map(|h| ParkedRecord::park(h.unpack())).collect() } else { Vec::new() };
        let bytes = records.iter().map(|r| r.bytes()).sum::<usize>() as u64;
        let Done { gid, tag, n, steps, decisions, ext_moves, .. } = done;
        parked.push(Parked { gid, tag, game: g, n, records, rq, rv, esc, steps, decisions, ext_moves, payload, bytes, start });
        return Ok(());
    }
    // (a near-tie branch point's game: its outcome as its records get it, for the branch's merge - only a game with a
    // result: one cut at max_steps or aborted gives its branch nothing to merge with, docs/search.md 2.11.1)
    let main_out = if over && cfg.branch.as_ref().is_some_and(|b| b.neartie().is_some()) && fork.as_ref().is_some_and(|f| f.point.as_ref().is_some_and(|p| p.alt.is_some())) {
        Some(GameOutcome { res: result_of(&g, over, done.resign.as_ref(), done.n), margins: (0..done.n).map(|i| g.margin(i)).collect(), scores: (0..done.n).map(|i| g.score(i)).collect() })
    } else {
        None
    };
    let mut row = emit(cfg.record, sh.sample_rows.load(Ordering::Relaxed), &g, over, done, records, rq, &rv, &esc, samples);
    // (its branch's row follows from this slot: a records writer keeps the two in one file, docs/search.md 2.17)
    row.branched = fork.as_ref().is_some_and(|f| f.point.is_some());
    results.push(row);
    if let Some(mut f) = fork {
        if let Some(fp) = f.point.take() {
            spawn_branch(sh, slot, gid, f, fp, start, main_out)?;
            n_.branches += 1;
        }
    }
    Ok(())
}

/// A chained game's episode ended (docs/search.md 2.14), by the rules, by a resignation, at `max_steps` or aborted: its
/// records labelled with its outcome (`emit`'s z, q, sc) into the contest's samples, its row into the contest's
/// episodes. An episode that ended (over) continues the contest from `next_episode`'s state in the same slot - the
/// same gid, seats, bots and random streams; fresh trees, records, evaluation cache, resignation counter; searched
/// decisions and real moves counted from 0 again; the move log goes on -; otherwise (the contest over, or an episode
/// cut or aborted) the contest's one result row goes out with every episode's samples behind it. An episode aborted by
/// the row limit (docs/search.md 2.15) is an aborted episode: no samples of its own, the contest unfinished, the
/// contest's row `aborted` with the reason.
fn finish_episode<G: SearchGame>(sh: &Shared<G>, slot: &mut Slot<G>, results: &mut Vec<GameResult>, samples: &mut Vec<Record>, n_: &mut Tally) -> Result<(), String> {
    let cfg = &sh.cfg;
    let g = slot.game.take().unwrap();
    let resign = slot.resign.take();
    let resigned = resign.as_ref().is_some_and(|r| r.resigned);
    let row_abort = std::mem::take(&mut slot.row_abort);
    n_.row_aborts += row_abort as u64;
    let abort = row_abort.then_some("max_row_tokens");
    let over = !row_abort && ((g.to_move().is_none() && !g.aborted()) || resigned);
    if over && !resigned && g.deferred() {
        return Err(format!("{}: a chained game at a deferred terminal (chained episodes take their outcome from the game, docs/search.md 2.14)", G::NAME));
    }
    let mut ch = slot.chain.take().ok_or("internal: a chained episode without its contest")?;
    let n = slot.n;
    let records = std::mem::take(&mut slot.records);
    slot.pdedup.reset();
    let rq = std::mem::take(&mut slot.rq);
    let rv = std::mem::take(&mut slot.rv);
    let esc = std::mem::take(&mut slot.esc_rows);
    let rs = resign.as_ref().map(|r| r.info());
    let loser = match rs.as_ref().filter(|_| resigned).map(|r| r.winner) {
        Some(Some(w)) => Some(1 - w as usize),
        Some(None) => return Err("internal: a resignation without a favoured seat".into()),
        None => None,
    };
    let done = Done { gid: slot.gid, tag: None, n, steps: slot.steps, decisions: slot.decisions, ext_moves: slot.ext_moves, moves: Vec::new(), branch: None, start: None, resign: rs, trace: None, abort, log: None, neartie: None, outcome: None };
    // (a traced contest, docs/search.md 2.17: each ended episode's setup record)
    if slot.trace.is_some() {
        slot.trace_setups.push(g.record_setup());
    }
    // (the contest's escalated samples: this episode's, after the earlier episodes' samples)
    let base = ch.samples.len() as u32;
    let row = emit(cfg.record, true, &g, over, done, records, rq, &rv, &esc, &mut ch.samples);
    ch.esc.extend(row.escalated.iter().map(|&i| base + i));
    // (an aborted episode's margin is never asked: `SearchGame::aborted`)
    let margins: Vec<f32> = if over { (0..n).map(|i| g.margin(i)).collect() } else { vec![0.0; n] };
    ch.steps += row.steps;
    ch.decisions += row.decisions;
    ch.ext_moves += row.ext_moves;
    ch.episodes.push(EpisodeRow { over: row.over, aborted: row.aborted, result: row.result, margins, steps: row.steps, decisions: row.decisions, ext_moves: row.ext_moves, rounds: row.rounds, samples: row.samples, resign: row.resign });
    slot.view_wait.clear();
    slot.drop_trees();
    slot.look = None;
    slot.look_mcts = false;
    slot.look_guard = None;
    slot.pending = None;
    slot.ext_payload = None;
    slot.legal_ok = false;
    slot.sims = 0;
    slot.target = None;
    let next = if over { Some(g.next_episode(loser).map_err(|e| format!("next_episode: {e}"))?) } else { None };
    match next {
        Some(Next::Continue(ng)) => {
            if ng.num_players() != n {
                return Err(format!("next_episode: {} players, the contest has {n}", ng.num_players()));
            }
            // (the trace's episode boundary: what replays `next_episode`, the loser if a seat conceded)
            if let Some(t) = slot.trace.as_mut() {
                t.push(TraceStep::Next(loser.map(|l| l as u8)));
            }
            slot.fail_log.push(TraceStep::Next(loser.map(|l| l as u8)));
            slot.game = Some(ng);
            slot.full = true;
            slot.budget_pending = false;
            slot.minor = false;
            slot.belief = false;
            slot.decisions = 0;
            slot.ext_moves = 0;
            slot.steps = 0;
            // (a new episode is a new game for the evaluation cache, docs/search.md 3.12, and for the resign rule,
            // whose no-resign draw is the contest's: by gid)
            slot.cache.clear();
            slot.resign = resign_state(cfg, slot.gid);
            slot.chain = Some(ch);
        }
        other => {
            let contest = match other {
                Some(Next::Over(r)) => Some(r),
                _ => None,
            };
            let row = GameResult {
                gid: slot.gid,
                n,
                over: contest.is_some(),
                aborted: row_abort || (!resigned && g.to_move().is_none() && g.aborted()),
                result: contest.map_or_else(|| vec![1.0 / n as f32; n], |r| r[..n].to_vec()),
                scores: (0..n).map(|i| g.score(i)).collect(),
                steps: ch.steps,
                decisions: ch.decisions,
                ext_moves: ch.ext_moves,
                rounds: g.rounds(),
                samples: ch.samples.len() as u32,
                tag: slot.tag.take(),
                moves: std::mem::take(&mut slot.moves),
                branch: None,
                start: slot.start_ix.take(),
                neartie: None,
                escalated: std::mem::take(&mut ch.esc),
                branched: false,
                resign: None,
                abort_reason: abort,
                episodes: std::mem::take(&mut ch.episodes),
                // the contest's trace: its seed, every real move and episode boundary, each episode's setup record
                // (the last one's is the contest's)
                trace: slot.trace.take().map(|steps| {
                    let eps = std::mem::take(&mut slot.trace_setups);
                    Box::new(GameTrace { seed: slot.game_seed, steps, setup: eps.last().cloned().unwrap_or_default(), margins: Vec::new(), episode_setups: eps })
                }),
                // the contest's log (docs/search.md 2.20): every episode's real moves and boundaries, its samples' networks
                log: game_log(sh, slot, &g, &ch.samples),
            };
            results.push(row);
            // (the contest's samples go out here: dense, or without their rows - `Driver::set_sample_rows`)
            let rows = sh.sample_rows.load(Ordering::Relaxed);
            samples.extend(std::mem::take(&mut ch.samples).into_iter().map(|h| h.out(rows)));
            slot.fork = None;
            slot.branch = None;
            slot.dev_left = 0;
            slot.dev_now = false;
            slot.gid = NO_GAME;
        }
    }
    Ok(())
}

/// The finished game `gid`'s branch into its slot (docs/search.md 2.11): the state at its branch
/// point, the game's searched decisions, real moves and move log before it; streams of its own (from
/// the game's branch stream), fresh trees and records; its deviation moves drawn (1..=moves).
///
/// A near-tie branch (docs/search.md 2.11.1): its one deviation is the runner-up `fp.alt`; with its game's outcome
/// (`main_out`: None for a game without a result) and the game's merge keys after the branch point, it watches for a
/// merge.
fn spawn_branch<G: SearchGame>(sh: &Shared<G>, slot: &mut Slot<G>, gid: u32, mut f: Box<Fork<G>>, fp: ForkPoint<G>, start: Option<u32>, main_out: Option<GameOutcome>) -> Result<(), String> {
    let cfg = &sh.cfg;
    let bc = cfg.branch.as_ref().ok_or("internal: a branch without branch settings")?;
    let moves = 1 + f.rng.below(bc.moves);
    let mut base = Rng::new(f.rng.next_u64());
    let seats = game_seats(cfg, gid);
    // (bots of a branch: from the driver's spec, or the archive entry's the game started from)
    let spec_now = lock(&sh.spec).clone();
    let spec = start.map_or(&*spec_now, |j| &sh.starts[j as usize]);
    slot.gid = gid;
    slot.n = seats.len();
    slot.rng = Rng::new(base.next_u64());
    slot.noise_rng = Rng::new(base.next_u64());
    slot.search_rng = Rng::new(base.next_u64());
    let seeds: Vec<u64> = seats.iter().map(|_| base.next_u64()).collect();
    slot.bots = seats
        .iter()
        .zip(seeds)
        .map(|(&s, seed)| match &cfg.seats[s as usize] {
            SeatCfg::Bot(name) => make_bot::<G>(spec, name, seed),
            _ => None,
        })
        .collect();
    slot.drop_trees();
    slot.game = Some(fp.game);
    slot.tag = None;
    slot.legal_ok = false;
    slot.sims = 0;
    slot.target = None;
    slot.full = true;
    slot.budget_pending = false;
    slot.minor = false;
    slot.belief = false;
    slot.decisions = fp.decisions;
    slot.ext_moves = 0;
    slot.steps = fp.steps;
    slot.records.clear();
    slot.pdedup.reset();
    slot.rq.clear();
    slot.rv.clear();
    slot.esc_rows.clear();
    slot.view_wait.clear();
    slot.pending = None;
    slot.ext_payload = None;
    slot.moves = fp.moves;
    slot.look = None;
    slot.look_mcts = false;
    slot.look_guard = None;
    slot.fork = None;
    slot.start_ix = None;
    // (a branch is a game of its own: its evaluation cache starts empty, docs/search.md 3.12)
    slot.cache.clear();
    slot.branch = Some(BranchInfo { at: fp.at, of: f.seen, decision: fp.decisions, step: fp.steps, action: fp.action, moves, played: 0, same_first: false, start, alt: fp.alt, gap: fp.gap, tag: fp.tag, merged: None, trace_from: fp.prefix.len() as u32 });
    // near-tie merge detection: the game's keys strictly after the branch point (none, or no outcome: never merges)
    slot.neartie_seen = 0;
    slot.key_step = u64::MAX;
    slot.merged = None;
    slot.merge = None;
    if let (Some(out), true) = (main_out, fp.alt.is_some()) {
        let keys: std::collections::HashSet<u128> = f.keys.iter().filter(|k| k.0 > fp.steps).map(|k| k.1).collect();
        if !keys.is_empty() {
            slot.merge = Some(Box::new(MergeState { keys, out, dev_decisions: fp.decisions + 1 }));
        }
    }
    // (a branch counts its own searches from its start; its no-resign draw is its game's: docs/search.md 3.14)
    slot.resign = resign_state(cfg, gid);
    slot.dev_left = moves;
    slot.dev_now = false;
    // (a traced branch's trace: its game's moves to the branch point, then its own - replayable from the game's seed,
    // its records' steps counted from the game's start; docs/search.md 2.17)
    slot.trace = sh.trace.load(Ordering::Relaxed).then(|| fp.prefix.clone());
    slot.prefix = fp.prefix;
    // (a branch's failure log: its moves since its branch point, docs/search.md 2.18)
    slot.fail_log.clear();
    slot.in_move = None;
    Ok(())
}

/// What a finished game's result row needs besides the game.
pub(super) struct Done {
    pub gid: u32,
    pub tag: Option<String>,
    pub n: usize,
    pub steps: u64,
    pub decisions: u32,
    pub ext_moves: u32,
    pub moves: Vec<(u8, u16, Vec<u16>)>,
    pub branch: Option<BranchInfo>,
    pub start: Option<u32>,
    /// Self-play resignation (docs/search.md 3.14): `resigned` = the game ended by the rule (over, its
    /// result the winner's).
    pub resign: Option<ResignInfo>,
    /// The game's trace (`Driver::set_trace`, docs/search.md 2.17).
    pub trace: Option<Box<GameTrace>>,
    /// The driver aborted the game (`GameResult::abort_reason`; docs/search.md 2.15).
    pub abort: Option<&'static str>,
    /// The game's log (`Driver::set_game_log`, docs/search.md 2.20).
    pub log: Option<Box<GameLog>>,
    /// Near-tie branches (docs/search.md 2.11.1): the game's eligible decisions (`GameResult::neartie`), and a merged
    /// branch's outcome - its game's, which its row and records take instead of the state's.
    pub neartie: Option<u32>,
    pub outcome: Option<GameOutcome>,
}

/// A finishing game's log (`Driver::set_game_log`, docs/search.md 2.20) while the driver logs games, else None: its
/// seed, its real moves (`fail_log`: kept for every game, docs/search.md 2.18), `record_setup` now, the spec it started
/// from and the network ids of its records (`records`: the game's or contest's samples).
fn game_log<G: SearchGame>(sh: &Shared<G>, slot: &Slot<G>, g: &G, records: &[Held]) -> Option<Box<GameLog>> {
    if !sh.game_log.load(Ordering::Relaxed) {
        return None;
    }
    let spec = if slot.spec_json.is_empty() { lock(&sh.spec_json).clone() } else { slot.spec_json.clone() };
    let nets = records.iter().map(|r| r.rec.net).fold(None, |a: Option<(u32, u32)>, n| Some(a.map_or((n, n), |(lo, hi)| (lo.min(n), hi.max(n)))));
    // (a branch's: its game's moves to the branch point, then its own - docs/search.md 2.20)
    let (steps, branch_from) = match &slot.branch {
        Some(b) => (slot.prefix.iter().chain(&slot.fail_log).cloned().collect(), Some(b.trace_from)),
        None => (slot.fail_log.clone(), None),
    };
    Some(Box::new(GameLog { seed: slot.game_seed, steps, setup: g.record_setup(), spec, nets, branch_from }))
}

/// A finished (or resolved) game's result row; its records become samples (`record`, the game
/// over and records made): `z` = `result()`, `q` = the root search's win estimate (`z` without
/// one), `sc` = `margin()`, each relative to the record's decider. A game cut at max_steps
/// (`over` false) is a draw and emits nothing.
///
/// A merged near-tie branch (`Done::outcome`, docs/search.md 2.11.1): its row's result and scores and its records' z
/// and sc are its game's.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit<G: SearchGame, S: FromHeld>(record: bool, rows: bool, g: &G, over: bool, mut d: Done, records: Vec<Held>, rq: Vec<Option<[f64; MAX_SEATS]>>, rv: &[(u32, f32)], esc: &[u32], samples: &mut Vec<S>) -> GameResult {
    let n = d.n;
    let out = d.outcome.take();
    let res: [f32; MAX_SEATS] = match &out {
        Some(o) => o.res,
        None => result_of(g, over, d.resign.as_ref(), n),
    };
    let emit = record && over && !records.is_empty();
    let row = GameResult {
        gid: d.gid,
        n,
        over,
        aborted: d.abort.is_some() || (g.to_move().is_none() && g.aborted()),
        result: res[..n].to_vec(),
        scores: match &out {
            Some(o) => o.scores.clone(),
            None => (0..n).map(|i| g.score(i)).collect(),
        },
        steps: d.steps,
        decisions: d.decisions,
        ext_moves: d.ext_moves,
        rounds: g.rounds(),
        samples: if emit { records.len() as u32 } else { 0 },
        tag: d.tag,
        moves: d.moves,
        branch: d.branch,
        start: d.start,
        neartie: d.neartie,
        escalated: if emit { esc.to_vec() } else { Vec::new() },
        branched: false,
        resign: d.resign,
        trace: d.trace,
        log: d.log,
        abort_reason: d.abort,
        episodes: Vec::new(),
    };
    if emit {
        let margins: Vec<f32> = match out {
            Some(o) => o.margins,
            None => (0..n).map(|i| g.margin(i)).collect(),
        };
        let mut rv = rv.iter().peekable();
        for (i, (mut h, rq)) in records.into_iter().zip(rq).enumerate() {
            let r = &mut h.rec;
            for j in 0..n {
                let s = (r.player as usize + j) % n;
                r.z[j] = res[s];
                r.q[j] = match rq {
                    Some(w) => w[s] as f32,
                    None => res[s],
                };
                r.sc[j] = margins[s];
            }
            // an outcome-weighted value target (docs/search.md 3.23, `NnSeat::value_q_tags`): q pulled to the outcome,
            // (1 - v) z + v q (v 0: z exactly; v 1: q unchanged) - z stays the outcome, so a game record replays it
            if let Some(&(_, v)) = rv.next_if(|x| x.0 as usize == i) {
                for j in 0..n {
                    r.q[j] = if v == 0.0 {
                        r.z[j]
                    } else if v == 1.0 {
                        r.q[j]
                    } else {
                        (1.0 - v) * r.z[j] + v * r.q[j]
                    };
                }
            }
            samples.push(S::from_held(h, rows));
        }
    }
    row
}

/// A finished game's result vector as its records' z get it: a resignation's (the favoured seat wins, docs/search.md
/// 3.14), the game's own when over, else a draw.
pub(super) fn result_of<G: SearchGame>(g: &G, over: bool, resign: Option<&ResignInfo>, n: usize) -> [f32; MAX_SEATS] {
    if let Some(w) = resign.filter(|r| r.resigned).and_then(|r| r.winner) {
        let mut r = [0.0; MAX_SEATS];
        r[w as usize] = 1.0;
        r
    } else if over {
        g.result()
    } else {
        let mut r = [0.0; MAX_SEATS];
        r[..n].fill(1.0 / n as f32);
        r
    }
}

/// Lay out the group's batches (one per key with rows): external batches are complete here,
/// network batches get their final sizes and every chunk's row / option offsets. Returns the
/// number of fill jobs (0: nothing to fill).
fn plan_assembly<G: SearchGame>(sh: &Shared<G>, g: usize) -> usize {
    let grp = &sh.groups[g];
    let f = G::NUM_FEATURES;
    let mut chunks: Vec<_> = grp.chunks.iter().map(lock).collect();
    let mut asm = Asm::default();
    let mut bases_all = lock(&grp.bases);
    for (k, (_, kind)) in sh.cfg.keys.iter().enumerate() {
        let (mut b, mut nopt, mut nz) = (0usize, 0usize, 0usize);
        let mut row_base = Vec::with_capacity(chunks.len());
        let mut opt_base = Vec::with_capacity(chunks.len());
        let mut nz_base = Vec::with_capacity(chunks.len());
        for ch in chunks.iter() {
            row_base.push(b);
            opt_base.push(nopt);
            nz_base.push(nz);
            b += ch.bufs[k].len();
            nopt += ch.bufs[k].opt_action.len();
            nz += ch.bufs[k].xs_idx.len();
        }
        bases_all[k] = row_base.iter().map(|&r| r as u32).collect();
        if b == 0 {
            continue;
        }
        let mut bt = Batch { key: k as u16, external: *kind == KeyKind::External, group: g, b, ..Default::default() };
        if bt.external {
            for ch in chunks.iter_mut() {
                let x = &mut ch.bufs[k];
                bt.states.append(&mut x.states);
                bt.player.extend_from_slice(&x.player);
                bt.n_players.extend_from_slice(&x.n_players);
                bt.gid.extend_from_slice(&x.gid);
            }
            asm.batches.push(bt);
            continue;
        }
        if sh.cfg.sparse {
            bt.xs_off = vec![0; b + 1];
            bt.xs_idx = vec![0; nz];
            bt.xs_val = vec![0.0; nz];
        } else {
            bt.x = vec![0.0; b * f];
        }
        bt.player = vec![0; b];
        bt.n_players = vec![0; b];
        bt.gid = vec![0; b];
        bt.opt_off = vec![0; b + 1];
        bt.opt_action = vec![0; nopt];
        bt.extra = vec![ROW_LEAF; b];
        if !G::TAILS.is_empty() || G::OPTION_POINTERS {
            // variable-length rows (docs/search.md 2.15): the tail and override CSRs, assembled here (they are
            // short: most rows have none); B + 1 offsets even if every row's are empty
            tail_csr::<G>(&sh.counters, &chunks, k, b, &mut bt);
        }
        let dest = Dest {
            x: bt.x.as_mut_ptr(),
            player: bt.player.as_mut_ptr(),
            n_players: bt.n_players.as_mut_ptr(),
            gid: bt.gid.as_mut_ptr(),
            opt_off: bt.opt_off.as_mut_ptr(),
            opt_action: bt.opt_action.as_mut_ptr(),
            extra: bt.extra.as_mut_ptr(),
            xs_off: bt.xs_off.as_mut_ptr(),
            xs_idx: bt.xs_idx.as_mut_ptr(),
            xs_val: bt.xs_val.as_mut_ptr(),
        };
        asm.keys.push(AsmKey { key: k, dest, row_base, opt_base, nz_base });
        asm.batches.push(bt);
    }
    drop(bases_all);
    let n = if asm.keys.is_empty() { 0 } else { chunks.len() };
    drop(chunks);
    *lock(&grp.asm) = Some(asm);
    n
}

/// A network batch's tail (`G::TAILS`) and override (`G::OPTION_POINTERS`) arrays from the chunks' buffers of key
/// `k` in chunk order (the rows' order); the tail counters.
fn tail_csr<G: SearchGame>(c: &Counters, chunks: &[MutexGuard<'_, Chunk<G>>], k: usize, b: usize, bt: &mut Batch) {
    if !G::TAILS.is_empty() {
        let (mut rows, mut toks, mut most) = (0u64, 0u64, 0u64);
        bt.t_off.reserve(b + 1);
        bt.t_off.push(0);
        bt.t_segs = G::TAILS;
        bt.t_sparse = G::SPARSE_SEGS;
        if !G::SPARSE_SEGS.is_empty() {
            bt.ts_row.reserve(b + 1);
            bt.ts_row.push(0);
            bt.ts_off.push(0);
        }
        for ch in chunks {
            let x = &ch.bufs[k];
            assert_eq!(x.t_nt.len(), x.len(), "internal: a network row without its tail count");
            bt.t_seg.extend_from_slice(&x.t_seg);
            bt.t_slot.extend_from_slice(&x.t_slot);
            bt.t_val.extend_from_slice(&x.t_val);
            if !G::SPARSE_SEGS.is_empty() {
                assert_eq!(x.ts_n.len(), x.len(), "internal: a network row without its sparse token count");
                for &ns in &x.ts_n {
                    bt.ts_row.push(*bt.ts_row.last().unwrap() + ns as i64);
                }
                for &nz in &x.ts_nnz {
                    bt.ts_off.push(*bt.ts_off.last().unwrap() + nz as i64);
                }
                bt.ts_col.extend_from_slice(&x.ts_col);
                bt.ts_val.extend_from_slice(&x.ts_val);
            }
            for &nt in &x.t_nt {
                bt.t_off.push(*bt.t_off.last().unwrap() + nt as i64);
                rows += (nt > 0) as u64;
                toks += nt as u64;
                most = most.max(nt as u64);
            }
        }
        if rows > 0 {
            c.tail_rows.fetch_add(rows, Ordering::Relaxed);
            c.tail_tokens.fetch_add(toks, Ordering::Relaxed);
            c.tail_max.fetch_max(most, Ordering::Relaxed);
        }
    }
    if G::OPTION_POINTERS {
        bt.ov_off.reserve(b + 1);
        bt.ov_off.push(0);
        for ch in chunks {
            let x = &ch.bufs[k];
            assert_eq!(x.ov_n.len(), x.len(), "internal: a network row without its override count");
            bt.ov_opt.extend_from_slice(&x.ov_opt);
            bt.ov_tok.extend_from_slice(&x.ov_tok);
            for &no in &x.ov_n {
                bt.ov_off.push(*bt.ov_off.last().unwrap() + no as i64);
            }
        }
    }
}

/// Fill job: copy chunk `c`'s rows of every network key into the group's batches.
fn fill_chunk<G: SearchGame>(sh: &Shared<G>, g: usize, c: usize) {
    let grp = &sh.groups[g];
    let f = G::NUM_FEATURES;
    let sparse = sh.cfg.sparse;
    let parts: Vec<(usize, Dest, usize, usize, usize)> = {
        let a = lock(&grp.asm);
        a.as_ref().map(|a| a.keys.iter().map(|k| (k.key, k.dest, k.row_base[c], k.opt_base[c], k.nz_base[c])).collect()).unwrap_or_default()
    };
    let ch = lock(&grp.chunks[c]);
    for (k, d, rb, ob, zb) in parts {
        let x = &ch.bufs[k];
        let n = x.len();
        if n == 0 {
            continue;
        }
        let no = x.opt_action.len();
        // SAFETY: rows rb..rb + n and options ob..ob + no belong to this chunk alone (the plan's
        // prefix sums) and lie inside the batch's buffers (sized for all rows / options); see Dest.
        unsafe {
            if sparse {
                // (rows rb..rb + n's non-zeros zb..zb + nz: this chunk's alone, the plan's prefix sums)
                let nz = x.xs_idx.len();
                std::slice::from_raw_parts_mut(d.xs_idx.add(zb), nz).copy_from_slice(&x.xs_idx);
                std::slice::from_raw_parts_mut(d.xs_val.add(zb), nz).copy_from_slice(&x.xs_val);
                let xo = std::slice::from_raw_parts_mut(d.xs_off.add(rb + 1), n);
                let mut z = zb;
                for l in 0..n {
                    z += x.xs_nnz[l] as usize;
                    xo[l] = z as i64;
                }
            } else {
                std::slice::from_raw_parts_mut(d.x.add(rb * f), n * f).copy_from_slice(&x.x);
            }
            std::slice::from_raw_parts_mut(d.player.add(rb), n).copy_from_slice(&x.player);
            std::slice::from_raw_parts_mut(d.n_players.add(rb), n).copy_from_slice(&x.n_players);
            std::slice::from_raw_parts_mut(d.gid.add(rb), n).copy_from_slice(&x.gid);
            std::slice::from_raw_parts_mut(d.opt_action.add(ob), no).copy_from_slice(&x.opt_action);
            std::slice::from_raw_parts_mut(d.extra.add(rb), n).copy_from_slice(&x.extra);
            let oo = std::slice::from_raw_parts_mut(d.opt_off.add(rb + 1), n);
            let mut o = ob;
            for l in 0..n {
                o += x.nopt[l] as usize;
                oo[l] = o as i32;
            }
        }
    }
}

/// After the last fill job (or with nothing to fill): publish the group's batches, results and
/// samples and wake `next_batch`. Never panics on a poisoned lock (the group is always marked
/// done: a caller waiting for it must wake up, to see the driver's error if there is one).
fn finish_assembly<G: SearchGame>(sh: &Shared<G>, g: usize) {
    let grp = &sh.groups[g];
    let asm = lock(&grp.asm).take().unwrap_or_default();
    let mut out = GroupOut { batches: asm.batches, ..Default::default() };
    for c in &grp.chunks {
        let mut c = lock(c);
        out.results.append(&mut c.results);
        out.samples.append(&mut c.samples);
        out.parked.append(&mut c.parked);
    }
    *lock(&grp.out) = Some(out);
    lock(&sh.done)[g] = true;
    sh.done_cv.notify_all();
}
