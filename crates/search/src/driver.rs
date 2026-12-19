//! Batched multi-threaded self-play / evaluation driver (docs/search.md 2), generic over
//! `SearchGame`. A port of Dominion Zero's `engine/src/search/driver.rs` without the
//! Dominion-only parts (token observations, staging buffers, exploration games, loop guard),
//! plus **external seats**.
//!
//! The driver runs `concurrency` games at once, split into `groups` groups; each group is
//! split into chunks of slots that the worker threads advance in parallel. Advancing a slot =
//! play its game (bots and single-option decisions inline, network seats through their search
//! tree) until its search needs one network evaluation - or an external seat is to move -,
//! exactly one leaf / request per game per batch (no virtual loss, no in-tree batching).
//! When every chunk of a group is done, its leaves are assembled into one batch per evaluator
//! key (network keys: a [B, F] feature matrix + legal-action lists; external keys: the
//! games' exported states). The caller takes batches with `next_batch` (groups in fixed
//! round-robin order, so a run is reproducible from its seed and the evaluator outputs; a
//! `queue_only` driver serves whichever group is ready first, so a slow game holds up its own
//! group only) and
//! answers with `submit` (priors / values / margins) or `submit_external` (one payload per
//! request, applied to the game by `SearchGame::apply_external`); once all batches of a group
//! are answered the group is dispatched again (finished games are replaced then). With
//! `groups >= 2` the CPU searches group B while the caller evaluates group A.
//!
//! Per decision (docs/search.md 3.4): playout-cap randomisation, root Dirichlet noise,
//! temperature sampling for the first `temp_moves` searched decisions, training records of
//! full searches (policy target: visits or completed Q, `PolicyTarget`), tree reuse, and the
//! opt-in root minimum visits of full searches (`NnSeat::root_min_visits`, `root_floor`,
//! docs/search.md 3.5), the opt-in root's belief (`NnSeat::belief_tilt`, docs/search.md 3.8: one
//! flagged `ROW_BELIEF` row per searched decision, whose auxiliary output `submit_aux` returns; the
//! search's worlds are then dealt by it).
//! docs/search.md 3.5), and the opt-in Gumbel root search (`NnSeat::root_search`, docs/search.md
//! 3.7: Gumbel noise and sequential halving at the root instead of PUCT, Dirichlet noise and
//! temperature; its move and root value from the tree's `gumbel_choose` / `gumbel_q`).
//!
//! **Rolling mode** (`DriverCfg::rolling`): games never run out - game `gid` takes the seats
//! `games[gid % games.len()]` - and play is divided into phases. `resume(quota, net)` runs
//! until `quota` more games have finished, then the driver pauses (no group is dispatched
//! again; `next_batch` returns None once every group is paused). The games in progress keep
//! their state. A `resume` with a new network id starts a new search epoch: every slot drops
//! its trees and pending leaf and searches its current decision again from an empty tree
//! (keeping that decision's playout-cap draw), so no search mixes two networks.
//!
//! **Deferred results** (`SearchGame::deferred`, docs/search.md 2.8): a game that ends at a
//! deferred terminal is **parked** with its training records (features as float16) and root
//! values; its slot starts the next game. `take_deferred()` hands out `(gid, payload)` once per
//! parked game, `resolve(gid, results)` gives the game its outcome and emits its result row and
//! samples exactly as a finished game's (`z` from `result()`, `q` from the root values, `sc`
//! from `margin()`); `pending()` counts parked games. Rolling quotas count finished and
//! resolved games, never parked ones.
//!
//! **Queued setups** (docs/search.md 2.9): `enqueue(tag, spec)` makes the next game a free slot
//! starts use that spec instead of the driver's (the seats stay the driver's); with
//! `DriverCfg::queue_only` (rolling drivers) slots only start queued games and stay idle while
//! the queue is empty (`next_batch` returns None when nothing is left to play; `enqueue` wakes
//! the idle groups). A game started from the queue carries its tag into its result row. The
//! groups share the queued setups (`queue_share`): each starts its part of everything in flight
//! or queued, never leaving a free slot idle while the other groups are full.
//!
//! **Resignation** (`NnSeat::resign_t`, docs/search.md 3.14): a self-play game of two players ends when
//! `resign_k` consecutive full searches of its resigning seats call it decided for one seat (its root win
//! estimate >= 1 - t), scored as that seat's win, every record kept (`GameResult::resign`); a share
//! `resign_noresign` of the games (`noresign_pick`) never resigns and reports where it would have.
use std::collections::{HashMap, VecDeque};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::thread::JoinHandle;
use std::time::Instant;

use crate::game::{make_bot, Belief, Bot, Next, SearchGame, MAX_SEATS};
use crate::lookahead::{Look, LookCfg};
pub use crate::record::{GameTrace, TraceStep};
use crate::rng::{split64, Rng};
use crate::tail::{TailBuf, TailRow};
use crate::tree::Tree;

mod worker;
pub(crate) use worker::record_row;
use worker::worker;

const NO_GAME: u32 = u32::MAX;

// The driver's locks are taken poison-tolerant: a panic is recorded as the driver's error
// (`Shared::fail`) and the group it hit must still be wound up (`finish_assembly`), so a
// poisoned lock must neither kill a worker thread nor the caller.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn read<T>(m: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    m.read().unwrap_or_else(PoisonError::into_inner)
}

fn write<T>(m: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    m.write().unwrap_or_else(PoisonError::into_inner)
}

/// Policy target of a recorded decision (docs/search.md 3.1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PolicyTarget {
    /// The root visit distribution N / sum N (P0 if nothing was visited).
    Visits,
    /// Gumbel AlphaZero's completed-Q target `softmax(ln P0 + (c_visit + max N) c_scale
    /// completedQ)` (`tree::completed_q_policy`; Danihelka et al. 2022: c_visit 50, c_scale 1).
    /// `prior_w` = beta, the prior's exponent in the recorded target, `softmax(beta ln P0 + ...)`
    /// (`tree::completed_q_policy_w`, docs/search.md 3.13; 1.0 = the target of before, bit for
    /// bit): the target only, never the 'cq' move rule, the Gumbel root or v_mix.
    CompletedQ { c_visit: f64, c_scale: f64, prior_w: f64 },
}

impl PolicyTarget {
    /// From the seat settings `policy_target` ('visits' | 'cq'), `cq_c_visit`, `cq_c_scale`.
    pub fn parse(name: &str, c_visit: f64, c_scale: f64) -> Result<PolicyTarget, String> {
        match name {
            "visits" => Ok(PolicyTarget::Visits),
            "cq" => {
                if !(c_visit.is_finite() && c_visit >= 0.0 && c_scale.is_finite() && c_scale >= 0.0) {
                    return Err(format!("policy_target 'cq' needs finite cq_c_visit >= 0 and cq_c_scale >= 0 (got {c_visit}, {c_scale})"));
                }
                Ok(PolicyTarget::CompletedQ { c_visit, c_scale, prior_w: 1.0 })
            }
            _ => Err(format!("policy_target {name:?}: 'visits' or 'cq'")),
        }
    }

    /// The target with the prior exponent `prior_w` (seat key `cq_prior_w`, docs/search.md 3.13):
    /// beta in (0, 1] for 'cq' (1.0 = the target of before); 'visits' has none (only 1.0 is
    /// accepted, so a beta never goes unread).
    pub fn with_prior_w(self, prior_w: f64) -> Result<PolicyTarget, String> {
        match self {
            PolicyTarget::CompletedQ { c_visit, c_scale, .. } => {
                if !(prior_w > 0.0 && prior_w <= 1.0) {
                    return Err(format!("cq_prior_w {prior_w}: the prior's exponent in the 'cq' target, in (0, 1] (1 = off)"));
                }
                Ok(PolicyTarget::CompletedQ { c_visit, c_scale, prior_w })
            }
            PolicyTarget::Visits if prior_w == 1.0 => Ok(self),
            PolicyTarget::Visits => Err(format!("cq_prior_w {prior_w}: a setting of policy_target 'cq' ('visits' has no prior term)")),
        }
    }
}

/// How a network seat chooses a move it does not sample (docs/search.md 3.3): every move of an
/// evaluation seat, and a self-play seat's after its first `temp_moves` searched decisions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Select {
    /// argmax (N, P0), the first maximum on exact ties: AlphaZero's rule, the default.
    Visits,
    /// argmax of the completed-Q improved policy's logits `ln max(P0, PRIOR_FLOOR) + (c_visit +
    /// max N) c_scale completedQ` (`tree::completed_q_logits`, the logits of the 'cq' training
    /// target; Gumbel AlphaZero's final-move rule) among the options with at least `min_visits`
    /// visits (0: every option, an unvisited one at v_mix; when no option has that many, the
    /// most visited ones), the first maximum on exact ties.
    Cq { c_visit: f64, c_scale: f64, min_visits: u32 },
}

impl Select {
    /// From the seat settings `select` ('visits' | 'cq'), `select_min_visits` (of 'cq' only) and
    /// the completed-Q transform `select_c_visit`, `select_c_scale` (absent: the seat's
    /// `cq_c_visit`, `cq_c_scale`, the 'cq' target's; the target never reads these two).
    pub fn parse(name: &str, min_visits: u32, c_visit: f64, c_scale: f64) -> Result<Select, String> {
        match name {
            "visits" if min_visits == 0 => Ok(Select::Visits),
            "visits" => Err(format!("select_min_visits {min_visits}: a guard of select 'cq' (select 'visits' has none)")),
            "cq" => {
                if !(c_visit.is_finite() && c_visit >= 0.0 && c_scale.is_finite() && c_scale >= 0.0) {
                    return Err(format!("select 'cq' needs a finite completed-Q transform c_visit >= 0, c_scale >= 0 (select_c_visit / select_c_scale, default cq_c_visit / cq_c_scale; got {c_visit}, {c_scale})"));
                }
                Ok(Select::Cq { c_visit, c_scale, min_visits })
            }
            _ => Err(format!("select {name:?}: 'visits' or 'cq'")),
        }
    }

    /// The chosen option of a searched decision from its root statistics: priors before noise
    /// `p0`, visits `n`, value sums `w` (the decider's utility), the network's utility `v` of
    /// the root for its decider. 0 for a decision without options. The driver's moves and
    /// `SearchTree.root_select` (the Python parity tests) both come from here.
    pub fn choose(&self, p0: &[f32], n: &[u32], w: &[f64], v: f64) -> usize {
        match *self {
            Select::Visits => argmax_visits(n, p0),
            Select::Cq { c_visit, c_scale, min_visits } => {
                if n.is_empty() {
                    return 0;
                }
                let lg = crate::tree::completed_q_logits(p0, n, w, v, c_visit, c_scale);
                let m = min_visits.min(n.iter().copied().max().unwrap_or(0));
                let mut best: Option<usize> = None;
                for k in 0..lg.len() {
                    if n[k] >= m && best.is_none_or(|b| lg[k] > lg[b]) {
                        best = Some(k);
                    }
                }
                best.unwrap_or(0)
            }
        }
    }
}

/// How a network seat's searches choose their root walks and their move (docs/search.md 3.7, seat
/// key `root_search`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RootSearch {
    /// PUCT at the root, root Dirichlet noise on full self-play searches, temperature sampling for
    /// the first `temp_moves` decisions, then the seat's move rule (`select`): the default, the
    /// search of before bit for bit.
    Puct,
    /// Gumbel AlphaZero's root (Danihelka et al. 2022; `Tree::set_gumbel`): Gumbel noise of scale
    /// `scale` per root option (a self-play seat's: on its first `temp_moves` searched decisions
    /// only, later ones without; an evaluation seat's: on every decision), sequential halving over
    /// `min(m, options)` options, sigma's transform `c_visit`, `c_scale`; the move is the halving's
    /// winner (`Tree::gumbel_choose`: no Dirichlet noise, no temperature, `select` unused), the root
    /// value `Tree::gumbel_q`. Every search of the seat - full, fast and minor - is one. PUCT below
    /// the root.
    Gumbel { m: u32, scale: f64, c_visit: f64, c_scale: f64 },
}

impl RootSearch {
    /// From the seat settings `root_search` ('puct' | 'gumbel'), `gumbel_m`, `gumbel_scale`,
    /// `gumbel_c_visit`, `gumbel_c_scale` (the last four: Gumbel's only).
    pub fn parse(name: &str, m: u32, scale: f64, c_visit: f64, c_scale: f64) -> Result<RootSearch, String> {
        match name {
            "puct" => Ok(RootSearch::Puct),
            "gumbel" => {
                let r = RootSearch::Gumbel { m, scale, c_visit, c_scale };
                r.check()?;
                Ok(r)
            }
            _ => Err(format!("root_search {name:?}: 'puct' or 'gumbel'")),
        }
    }

    fn check(&self) -> Result<(), String> {
        if let RootSearch::Gumbel { m, scale, c_visit, c_scale } = *self {
            if m < 1 {
                return Err(format!("gumbel_m {m}: at least 1 (the options sequential halving considers)"));
            }
            for (k, x) in [("gumbel_scale", scale), ("gumbel_c_visit", c_visit), ("gumbel_c_scale", c_scale)] {
                if !(x.is_finite() && x >= 0.0) {
                    return Err(format!("{k} {x}: a finite number >= 0"));
                }
            }
        }
        Ok(())
    }
}

/// How a seat's playout cap picks its full searches (docs/search.md 3.21, seat key `p_full_rule`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FullRule {
    /// A coin per decision: full with probability `p_full` (the default, the playout cap of before bit for bit).
    Random,
    /// By the root prior's uncertainty u = 1 - max P0 (the network's policy at the root, before any noise): full
    /// with probability `full_share` = min(1, floor + (p_full - floor) * g(u) / u_mean): `p_full` in expectation
    /// when `u_mean` is the mean of g(u) over the seat's capped decisions (up to the cap at 1, which only lowers the
    /// share), and at least `floor` for every decision. The decision's coin is drawn
    /// where the random rule draws it (the same stream position); its threshold waits for the root's priors.
    PriorUncertainty { floor: f64, shape: UShape, u_mean: f64 },
}

/// The transform g of the prior's uncertainty u (`FullRule::PriorUncertainty`): correctly rounded IEEE operations
/// only (no `powf`), so every platform draws the same full searches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UShape {
    Linear,
    Sqrt,
    Square,
}

impl UShape {
    pub fn parse(name: &str) -> Result<UShape, String> {
        match name {
            "linear" => Ok(UShape::Linear),
            "sqrt" => Ok(UShape::Sqrt),
            "square" => Ok(UShape::Square),
            _ => Err(format!("p_full_shape {name:?}: 'linear', 'sqrt' or 'square'")),
        }
    }

    pub fn apply(self, u: f64) -> f64 {
        match self {
            UShape::Linear => u,
            UShape::Sqrt => u.sqrt(),
            UShape::Square => u * u,
        }
    }
}

/// The prior's uncertainty u = 1 - max P0 of a root's priors (0 without options).
pub fn prior_uncertainty(p0: &[f32]) -> f64 {
    let Some(m) = p0.iter().copied().reduce(f32::max) else { return 0.0 };
    (1.0 - m as f64).clamp(0.0, 1.0)
}

impl FullRule {
    /// From the seat settings `p_full_rule` ('random' | 'prior_uncertainty'), `p_full_floor`, `p_full_shape`,
    /// `p_full_u_mean` (None: unset).
    pub fn parse(name: &str, floor: f64, shape: &str, u_mean: Option<f64>) -> Result<FullRule, String> {
        match name {
            "random" => Ok(FullRule::Random),
            "prior_uncertainty" => {
                let u_mean = u_mean.ok_or("p_full_rule 'prior_uncertainty': needs p_full_u_mean (the mean of g(u) over the seat's capped decisions; docs/search.md 3.21)")?;
                Ok(FullRule::PriorUncertainty { floor, shape: UShape::parse(shape)?, u_mean })
            }
            _ => Err(format!("p_full_rule {name:?}: 'random' or 'prior_uncertainty'")),
        }
    }

    /// The rule's check against the seat's `p_full` (`Driver::new`; the bindings' messages).
    pub fn check(&self, p_full: f64) -> Result<(), String> {
        if let FullRule::PriorUncertainty { floor, u_mean, .. } = *self {
            if !(p_full.is_finite() && p_full > 0.0 && p_full <= 1.0) {
                return Err(format!("p_full {p_full}: in (0, 1] with p_full_rule 'prior_uncertainty'"));
            }
            if !(floor.is_finite() && (0.0..=p_full).contains(&floor)) {
                return Err(format!("p_full_floor {floor}: a share in [0, p_full {p_full}] (every decision's least chance of a full search)"));
            }
            if !(u_mean.is_finite() && u_mean > 0.0) {
                return Err(format!("p_full_u_mean {u_mean}: a finite mean > 0 of g(u) over the seat's capped decisions"));
            }
        }
        Ok(())
    }

    /// A decision's chance of a full search, from its root priors `p0` (`Random`: `p_full`).
    pub fn full_share(&self, p_full: f64, p0: &[f32]) -> f64 {
        match *self {
            FullRule::Random => p_full,
            FullRule::PriorUncertainty { floor, shape, u_mean } => (floor + (p_full - floor) * (shape.apply(prior_uncertainty(p0)) / u_mean)).min(1.0),
        }
    }

    /// g(u) of a root's priors (`Random`: u itself), for the playout cap's counters.
    pub fn g_of(&self, p0: &[f32]) -> f64 {
        let u = prior_uncertainty(p0);
        match *self {
            FullRule::Random => u,
            FullRule::PriorUncertainty { shape, .. } => shape.apply(u),
        }
    }
}

/// Whose information a search leaf's VALUE comes from (docs/search.md 3.6, seat key
/// `leaf_value_view`). The priors always come from the leaf's decider's own view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeafView {
    /// `encode(decider)` gives the leaf's priors and its value: one row (the default, the search
    /// of before bit for bit).
    Mover,
    /// A leaf decided by another seat than the tree's root decider is evaluated twice, in the same
    /// batch: its priors from `encode(decider)` and its value and margin from a value-only row
    /// `encode(viewer)` (the root decider's information: its own hidden cards as they are, the
    /// other seats' unknown; no options). A leaf of the root decider is one row as before.
    Root,
}

impl LeafView {
    /// From the seat setting `leaf_value_view` ('mover' | 'root').
    pub fn parse(name: &str) -> Result<LeafView, String> {
        match name {
            "mover" => Ok(LeafView::Mover),
            "root" => Ok(LeafView::Root),
            _ => Err(format!("leaf_value_view {name:?}: 'mover' or 'root'")),
        }
    }
}

/// The value target `q` of a value-only training sample (`NnSeat::view_samples`, docs/search.md
/// 3.6): its `z` is the game's result for the sample's observer either way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewTarget {
    /// The root win estimate of the observer's own next search (full or fast, not minor) after the
    /// sample; `z` when it never searches again in the game. The observer only learns more until
    /// then, so its next search's value is an unbiased estimate of the outcome given what it knows
    /// at the sample (as a decider's sample's q is its own search's).
    NextQ,
    /// `q` = `z`: the outcome only.
    Z,
}

impl ViewTarget {
    /// From the seat setting `view_sample_target` ('next_q' | 'z').
    pub fn parse(name: &str) -> Result<ViewTarget, String> {
        match name {
            "next_q" => Ok(ViewTarget::NextQ),
            "z" => Ok(ViewTarget::Z),
            _ => Err(format!("view_sample_target {name:?}: 'next_q' or 'z'")),
        }
    }
}

/// Whether recorded decision `decision` (the game's searched decisions before it) of game `gid` of
/// a driver seeded `seed` also records the value-only samples of a seat that records a share
/// `share` of its decisions' (`NnSeat::view_samples`): a hash of (seed, gid, decision), so no
/// random stream changes (the Python reference's `play.view_pick` is the same arithmetic).
pub fn view_pick(seed: u64, gid: u32, decision: u32, share: f64) -> bool {
    if share >= 1.0 {
        return true;
    }
    if share <= 0.0 {
        return false;
    }
    let h = split64(seed ^ split64((((gid as u64) << 32) | decision as u64) ^ 0x7669_6577));
    ((h >> 11) as f64 * (1.0 / (1u64 << 53) as f64)) < share
}

/// Whether game `gid` of a driver seeded `seed` is one of the share `share` of games that never resign
/// (`NnSeat::resign_noresign`, docs/search.md 3.14): a hash of (seed, gid), so no random stream changes; a
/// branch (2.11) shares its game's gid and draw.
pub fn noresign_pick(seed: u64, gid: u32, share: f64) -> bool {
    if share >= 1.0 {
        return true;
    }
    if share <= 0.0 {
        return false;
    }
    let h = split64(seed ^ split64(((gid as u64) << 32) ^ RESIGN_SALT));
    ((h >> 11) as f64 * (1.0 / (1u64 << 53) as f64)) < share
}

/// The no-resign draw's salt (`noresign_pick`).
const RESIGN_SALT: u64 = 0x7265_7369_676e_2d31;

/// A game's self-play resignation (docs/search.md 3.14; `GameResult::resign`, None when its seats do not
/// resign): whether it ended by resignation, whether it is a no-resign game, and the point where the rule
/// fired - resigned there, or in a no-resign game would have (`winner` None: it never fired).
#[derive(Clone, Debug, PartialEq)]
pub struct ResignInfo {
    pub resigned: bool,
    pub noresign: bool,
    /// The favoured seat (its root win estimate >= 1 - t in the `resign_k` searches that fired the rule).
    pub winner: Option<u8>,
    /// At the firing search: the game's searched decisions (the firing one included), real moves before it,
    /// training records made (the firing decision's included). 0 when the rule never fired.
    pub decision: u32,
    pub step: u64,
    pub records: u32,
}

/// A game's resignation counter (`Slot::resign`): its settings (the resigning seats'), its no-resign draw,
/// the run of consecutive decided counted searches for one seat, the first firing.
struct ResignState {
    t: f64,
    k: u32,
    noresign: bool,
    run: u32,
    lead: usize,
    fired: Option<(u8, u32, u64, u32)>,
    resigned: bool,
}

impl ResignState {
    /// One counted search (a resigning seat's full search) with its root win vector `w` (absolute seats; None:
    /// no value): decided iff the favoured seat's (the first maximum's) estimate is >= 1 - t; the run grows
    /// while the searches are decided for the same seat, starts again at 1 for the other seat, drops to 0 when
    /// one is not decided. -> whether the rule fires now (the game's first time it reaches k).
    fn count(&mut self, w: Option<[f64; MAX_SEATS]>, n: usize, decision: u32, step: u64, records: usize) -> bool {
        let fav = w.and_then(|w| {
            let f = (0..n).fold(0, |b, s| if w[s] > w[b] { s } else { b });
            (w[f] >= 1.0 - self.t).then_some(f)
        });
        match fav {
            Some(f) if self.run > 0 && self.lead == f => self.run += 1,
            Some(f) => {
                self.run = 1;
                self.lead = f;
            }
            None => self.run = 0,
        }
        if self.run >= self.k && self.fired.is_none() {
            self.fired = Some((self.lead as u8, decision, step, records as u32));
            return true;
        }
        false
    }

    fn info(&self) -> ResignInfo {
        let (winner, decision, step, records) = match self.fired {
            Some((w, d, s, r)) => (Some(w), d, s, r),
            None => (None, 0, 0, 0),
        };
        ResignInfo { resigned: self.resigned, noresign: self.noresign, winner, decision, step, records }
    }
}

/// The root minimum visits a search takes (docs/search.md 3.5): the seat's `k`
/// (`NnSeat::root_min_visits`) for a full search (`full`: a self-play seat's recorded searches,
/// every search of an evaluation seat; never a fast or minor one, like root noise) of `m` options
/// with `2 <= m <= max_actions` and the budget for it (`2 m k <= target`, the search's simulations:
/// the floor takes at most half of them); else 0 (the search of before, bit for bit).
pub fn root_floor(k: u32, max_actions: u32, full: bool, m: usize, target: u32) -> u32 {
    let m = m as u64;
    if k == 0 || !full || m < 2 || m > max_actions as u64 || 2 * m * k as u64 > target as u64 {
        return 0;
    }
    k
}

/// max by (N, P0), the first maximum on exact ties (`Select::Visits`); 0 without options.
pub fn argmax_visits(n: &[u32], p0: &[f32]) -> usize {
    let mut best = 0;
    for k in 1..n.len() {
        if (n[k], p0[k]) > (n[best], p0[best]) {
            best = k;
        }
    }
    best
}

/// Search settings of a network seat.
#[derive(Clone, Debug, PartialEq)]
pub struct NnSeat {
    /// Evaluator key index (`DriverCfg::keys`, a network key).
    pub key: u16,
    pub sims: u32,
    pub c_puct: f64,
    pub selfplay: bool,
    pub alpha: f64,
    pub eps: f64,
    pub temp_moves: u32,
    pub sims_fast: Option<u32>,
    pub p_full: f64,
    /// Simulations of a minor decision (`SearchGame::minor_decision`; never recorded). None:
    /// minor decisions are searched like the others.
    pub sims_minor: Option<u32>,
    pub chance_k: u32,
    pub margin_w: f64,
    pub redet: bool,
    /// Training target of the seat's recorded decisions (self-play, full searches).
    pub policy_target: PolicyTarget,
    /// How a move that is not sampled is chosen (`Select`; default `Select::Visits`).
    pub select: Select,
    /// Whether the seat's full searches become training records (with `DriverCfg::record` and
    /// `selfplay`; default true). False: a self-play seat that searches, samples and draws its
    /// playout cap exactly as a recorded one but records nothing - a league opponent, a past
    /// checkpoint playing the current network (zero's run setting `selfplay_league`, docs/az.md 14).
    pub record: bool,
    /// Root minimum visits (docs/search.md 3.5; 0 = off, the default): a full search whose root
    /// has 2..=`root_min_visits_max_actions` options gives each at least this many visits, when
    /// its budget allows (`root_floor`). The forced walks are left out of the visit counts the
    /// targets, temperature sampling and the 'visits' rule read, and out of the root value `q`;
    /// Q, the 'cq' target and the 'cq' rule use them.
    pub root_min_visits: u32,
    /// The largest root (number of options) the floor applies to (default 4).
    pub root_min_visits_max_actions: u32,
    /// Whose view a leaf's value comes from (docs/search.md 3.6; default `LeafView::Mover`).
    pub leaf_value_view: LeafView,
    /// Value-only samples (docs/search.md 3.6; 0 = off, the default): a recorded decision of this
    /// seat also records, with this probability (`view_pick`), one sample per other seat of the
    /// game that records too (a self-play network seat with `record`): `encode(other)` of the real
    /// state, in that seat's perspective, no options (no policy target), `q` per `view_target`.
    pub view_samples: f64,
    pub view_target: ViewTarget,
    /// The root's belief (docs/search.md 3.8; 0 = off, the default): a search that takes it asks
    /// the network for the root's auxiliary output once (one `ROW_BELIEF` row) and deals every
    /// simulation's world with `SearchGame::determinize_with` at this tilt (alpha > 0).
    pub belief_tilt: f64,
    /// The belief's clip R >= 1 (default 20): every weight of the deal in [1/R, R].
    pub belief_clip: f64,
    /// The share of a belief search's simulations dealt uniformly all the same (in [0, 1); default 0).
    pub belief_mix: f64,
    /// Whether fast (`sims_fast`) and minor (`sims_minor`) searches take the belief too (default
    /// false: full searches only - every search of an evaluation seat, a self-play seat's recorded
    /// ones).
    pub belief_fast: bool,
    /// Per-target tilts of the root's belief (docs/search.md 3.8.1; empty, the default: none): (an
    /// `SearchGame::AUX` target's name, its alpha >= 0), sorted by name. A seat with one > 0 takes
    /// the belief (one `ROW_BELIEF` row, as `belief_tilt`) even with `belief_tilt` 0; the game's
    /// `determinize_with` reads them as `Belief::tilts` (in `AUX` order). `belief_clip`,
    /// `belief_mix` and `belief_fast` apply to them too.
    pub belief_tilts: Vec<(String, f64)>,
    /// The root search (docs/search.md 3.7; default `RootSearch::Puct`).
    pub root_search: RootSearch,
    /// The exhaustive lookahead (docs/search.md 3.9; None, the default: the seat searches with MCTS):
    /// every decision of the seat is decided by `lookahead::Look` with these settings, its rows in the
    /// driver's batches; the seat's MCTS settings serve its final fallback (`Last::Mcts`). An
    /// evaluation seat (no records).
    pub look: Option<Box<LookCfg>>,
    /// The game's evaluation cache (docs/search.md 3.12; 0 = off, the default): the answers to the rows a
    /// game sent this seat's network, kept by a 128-bit hash of each row's features and options, at most
    /// this many per game (emptied when full); a leaf whose rows are all cached is expanded at once and
    /// its search goes on, a row of it that is cached is not sent.
    pub eval_cache: u32,
    /// Self-play resignation (docs/search.md 3.14; 0 = off, the default): the threshold t in (0, 0.5) - a
    /// game ends when `resign_k` consecutive full searches of its resigning seats found one seat's root
    /// win estimate >= 1 - t (the same seat each time), scored as that seat's win; a share
    /// `resign_noresign` of the games (`noresign_pick`) never resigns and only reports where it would have.
    /// A recording self-play seat of a two-player game; every resigning seat of a game the same settings.
    pub resign_t: f64,
    pub resign_k: u32,
    pub resign_noresign: f64,
    /// Information-set merging (docs/search.md 3.16; false, the default: the tree of before): the seat's trees
    /// merge their nodes by the root decider's observation (`Tree::set_merge`) - every search of the seat (full,
    /// fast, minor; evaluation or self-play). Needs root-view leaf values (`LeafView::Root`).
    pub infoset_merge: bool,
    /// Value choices (docs/search.md 3.17; 0 = off, the default: a value-choice decision is searched as
    /// any other): at a decision the game marks (`SearchGame::value_choice`), each option is valued by the
    /// network's value from the decider's view of the state one decision on, averaged over this many
    /// worlds (a one-ply `lookahead::Look`, its rows in the driver's batches), and the seat chooses by
    /// `value_choice_temp`. Never recorded; self-play or evaluation.
    pub value_choice_worlds: u32,
    /// The value choice's temperature tau >= 0 (default 0): 0 takes the option of the best mean value (the
    /// first on a tie); tau > 0 draws an option with probability proportional to exp(mean / tau).
    pub value_choice_temp: f64,
    /// How the playout cap picks its full searches (docs/search.md 3.21; `FullRule::Random`, the default: a coin of
    /// probability `p_full`). Only with `sims_fast`.
    pub p_full_rule: FullRule,
    /// Outcome-weighted value targets at chosen decision classes (docs/search.md 3.23; empty, the default: none):
    /// (a `SearchGame::decision_tag`, v in [0, 1]), sorted by tag, each tag once. Every record this seat makes at a
    /// decision of a listed class (its own row, a teacher decision's, the value-only rows of the same state) gets
    /// `q` = (1 - v) z + v q at the game's end (z, the outcome, unchanged), so the trainer's (1 - value_q) z +
    /// value_q q is (1 - value_q v) z + value_q v q there: v scales value_q. v 0: q = z, the outcome alone; v 1: as
    /// without. A recording self-play seat's setting.
    pub value_q_tags: Vec<(u16, f32)>,
    /// Full searches at chosen decision classes (docs/search.md 3.24; empty, the default: none): `SearchGame::decision_tag`
    /// values, sorted, each once. A playout-cap self-play seat (`sims_fast`) searches every decision of a listed class
    /// with its full budget - `sims`, the root noise, recorded - instead of the coin's draw (the coin is drawn all the
    /// same, so the random streams do not move); every other decision keeps the coin. A minor decision keeps its own
    /// budget. Search budget only: the move and its target come from the search as at any full search.
    pub full_tags: Vec<u16>,
    /// The escalation trigger (docs/search.md 3.25; None, the default: off). A playout-cap self-play seat's fast search
    /// (the coin's draw, not minor) is checked once it is done: every neglected root option - visits <= `neglect`, or a
    /// visit share below `share` - other than the search's move (argmax N, P0) is valued one step from the root (its Q
    /// when visited, else one walk; `samples` walks when its move meets chance), and when one's value is at least the
    /// move's Q - `delta` the fast search is dropped and the decision searched again as a full one (`sims`, the root
    /// noise, recorded, its rows flagged `GameResult::escalated`).
    pub escalate: Option<Escalate>,
}

/// The escalation trigger's settings (`NnSeat::escalate`, docs/search.md 3.25).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Escalate {
    /// A root option is neglected with at most this many visits of the fast search (its forced walks left out) ...
    pub neglect: u32,
    /// ... or a share of its visits below this (0: the count alone).
    pub share: f64,
    /// The trigger: a neglected option's one-step value >= the move's Q - delta (the decider's utility).
    pub delta: f64,
    /// Walks valuing a neglected option whose move meets chance (an outcome key under it); 1 otherwise.
    pub samples: u32,
}

impl Escalate {
    /// The settings' check (`parse_seat`, `Driver::new`).
    pub fn check(&self) -> Result<(), String> {
        if !(self.share.is_finite() && (0.0..=1.0).contains(&self.share)) {
            return Err(format!("escalate: neglect_share {} is not in [0, 1]", self.share));
        }
        if !self.delta.is_finite() {
            return Err(format!("escalate: delta {} is not finite", self.delta));
        }
        if self.samples == 0 || self.samples > 64 {
            return Err(format!("escalate: samples {} is not in 1..=64", self.samples));
        }
        Ok(())
    }
}

impl NnSeat {
    /// Evaluation seat defaults.
    pub fn eval(key: u16, sims: u32) -> NnSeat {
        NnSeat { key, sims, c_puct: 1.0, selfplay: false, alpha: 0.3, eps: 0.25, temp_moves: 30, sims_fast: None, p_full: 1.0, sims_minor: None, chance_k: 0, margin_w: 0.0, redet: true, policy_target: PolicyTarget::Visits, select: Select::Visits, record: true, root_min_visits: 0, root_min_visits_max_actions: 4, leaf_value_view: LeafView::Mover, view_samples: 0.0, view_target: ViewTarget::NextQ, belief_tilt: 0.0, belief_clip: BELIEF_CLIP, belief_mix: 0.0, belief_fast: false, belief_tilts: Vec::new(), root_search: RootSearch::Puct, look: None, eval_cache: 0, resign_t: 0.0, resign_k: 5, resign_noresign: 0.1, infoset_merge: false, value_choice_worlds: 0, value_choice_temp: 0.0, p_full_rule: FullRule::Random, value_q_tags: Vec::new(), full_tags: Vec::new(), escalate: None }
    }

    /// The value target's v of a record at a decision of class `tag` (`value_q_tags`), None for a class not listed.
    pub fn value_q_of(&self, tag: u16) -> Option<f32> {
        self.value_q_tags.binary_search_by_key(&tag, |t| t.0).ok().map(|i| self.value_q_tags[i].1)
    }

    /// Whether a decision of class `tag` gets the full search whatever the playout cap's coin says (`full_tags`).
    pub fn full_forced(&self, tag: u16) -> bool {
        !self.full_tags.is_empty() && self.full_tags.binary_search(&tag).is_ok()
    }

    /// `full_tags`' check (`parse_seat`, `Driver::new`): sorted, each tag once.
    pub fn check_full_tags(t: &[u16]) -> Result<(), String> {
        if t.windows(2).any(|w| w[0] >= w[1]) {
            return Err("full_tags: a tag listed twice or out of order (each tag once, sorted)".into());
        }
        Ok(())
    }

    /// `value_q_tags`' check (`parse_seat`, `Driver::new`): sorted by tag, each once, every v finite in [0, 1].
    pub fn check_value_q_tags(t: &[(u16, f32)]) -> Result<(), String> {
        for (k, &(tag, v)) in t.iter().enumerate() {
            if !(v.is_finite() && (0.0..=1.0).contains(&v)) {
                return Err(format!("value_q_tags: tag {tag}'s value_q {v} is not in [0, 1]"));
            }
            if k > 0 && t[k - 1].0 >= tag {
                return Err(format!("value_q_tags: tag {tag} listed twice or out of order (each tag once, sorted)"));
            }
        }
        Ok(())
    }

    /// The value choice's settings' check (`Driver::new`; the bindings' messages): worlds at most
    /// `VALUE_CHOICE_MAX_WORLDS`, the temperature finite >= 0.
    pub fn check_value_choice(worlds: u32, temp: f64) -> Result<(), String> {
        if worlds > VALUE_CHOICE_MAX_WORLDS {
            return Err(format!("value_choice_worlds {worlds}: at most {VALUE_CHOICE_MAX_WORLDS} (0 = off)"));
        }
        if !(temp.is_finite() && temp >= 0.0) {
            return Err(format!("value_choice_temp {temp}: a temperature >= 0 (0: the best mean value)"));
        }
        Ok(())
    }

    /// The resignation settings' check (`Driver::new`; the bindings' messages): t finite in [0, 0.5) (0 =
    /// off; at 0.5 every search would be decided), k >= 1, the no-resign share in [0, 1] (1: no game
    /// resigns, every one reports where it would have - a dry run of the rule).
    pub fn check_resign(t: f64, k: u32, noresign: f64) -> Result<(), String> {
        if !(t.is_finite() && (0.0..0.5).contains(&t)) {
            return Err(format!("resign_t {t}: a threshold in [0, 0.5) (0 = off; a search is decided when a seat's root win estimate is >= 1 - t)"));
        }
        if k == 0 {
            return Err("resign_k 0: at least 1 decided search before a game resigns".into());
        }
        if !(noresign.is_finite() && (0.0..=1.0).contains(&noresign)) {
            return Err(format!("resign_noresign {noresign}: a share in [0, 1] of the games that never resign"));
        }
        Ok(())
    }

    /// The belief settings' check (`Driver::new`; the bindings' messages): tilt finite >= 0, clip
    /// finite >= 1, mix in [0, 1) (1 would deal every world uniformly: the tilt a silent no-op).
    pub fn check_belief(tilt: f64, clip: f64, mix: f64) -> Result<(), String> {
        if !(tilt.is_finite() && tilt >= 0.0) {
            return Err(format!("belief_tilt {tilt}: a finite number >= 0 (0 = off)"));
        }
        if !(clip.is_finite() && clip >= 1.0) {
            return Err(format!("belief_clip {clip}: a finite number >= 1 (every weight in [1/clip, clip])"));
        }
        if !(mix.is_finite() && (0.0..1.0).contains(&mix)) {
            return Err(format!("belief_mix {mix}: a share in [0, 1) of the simulations dealt uniformly (1 would make belief_tilt a no-op: set it to 0 instead)"));
        }
        Ok(())
    }

    /// Whether this seat's search of a decision takes the root's belief (`full`: a full search;
    /// docs/search.md 3.8).
    pub fn takes_belief(&self, full: bool) -> bool {
        self.belief_on() && (full || self.belief_fast)
    }

    /// Whether the seat's root belief is on at all: `belief_tilt` > 0 or a per-target tilt > 0.
    pub fn belief_on(&self) -> bool {
        self.belief_tilt > 0.0 || self.belief_tilts.iter().any(|t| t.1 > 0.0)
    }

    /// The per-target tilts' check against the game's targets `aux` (`Driver::new`; docs/search.md
    /// 3.8.1): every name one of `aux`'s, once, its alpha finite >= 0.
    pub fn check_belief_tilts(tilts: &[(String, f64)], aux: &[(&str, usize)]) -> Result<(), String> {
        for (i, (name, t)) in tilts.iter().enumerate() {
            if !aux.iter().any(|a| a.0 == name) {
                let names: Vec<&str> = aux.iter().map(|a| a.0).collect();
                return Err(format!("belief_tilts: {name:?} is not an auxiliary target of the game ({names:?})"));
            }
            if tilts[..i].iter().any(|o| &o.0 == name) {
                return Err(format!("belief_tilts: {name:?} twice"));
            }
            if !(t.is_finite() && *t >= 0.0) {
                return Err(format!("belief_tilts {name:?} {t}: a finite number >= 0 (0 = off)"));
            }
        }
        Ok(())
    }

    /// The per-target tilts in the order of the game's targets `aux` (`Belief::tilts`; empty when
    /// the seat names none).
    pub fn target_tilts(&self, aux: &[(&str, usize)]) -> Vec<f64> {
        if self.belief_tilts.is_empty() {
            return Vec::new();
        }
        aux.iter().map(|a| self.belief_tilts.iter().find(|t| t.0 == a.0).map_or(0.0, |t| t.1)).collect()
    }
}

/// The default belief clip R (`NnSeat::belief_clip`).
pub const BELIEF_CLIP: f64 = 20.0;

/// The most worlds a value choice takes (`NnSeat::value_choice_worlds`, docs/search.md 3.17).
pub const VALUE_CHOICE_MAX_WORLDS: u32 = 1024;

/// A value choice's move (docs/search.md 3.17): among `opts` (each option's mean value over the worlds, in
/// the decision's option order), temperature 0 takes the first best mean; tau > 0 draws an option with
/// probability proportional to exp((mean - best) / tau) from one uniform of `rng`.
pub fn value_choice_pick(opts: &[(u16, f64)], tau: f64, rng: &mut Rng) -> Result<u16, String> {
    let mut best = *opts.first().ok_or("internal: a value choice without options")?;
    for &o in &opts[1..] {
        if o.1 > best.1 {
            best = o;
        }
    }
    if tau <= 0.0 {
        return Ok(best.0);
    }
    let w: Vec<f64> = opts.iter().map(|o| ((o.1 - best.1) / tau).exp()).collect();
    let mut x = rng.unit() * w.iter().sum::<f64>();
    for (o, &q) in opts.iter().zip(&w) {
        if x < q {
            return Ok(o.0);
        }
        x -= q;
    }
    Ok(opts.last().expect("options").0)
}

/// Branched games (docs/search.md 2.11, KataGo's side games; `DriverCfg::branch`): a share `p` of the
/// games a self-play driver starts (never a branch itself) each spawn one **branch game** from a copy
/// of their state at a uniformly drawn decision of theirs - a recording self-play network seat's
/// searched decision with at least two options that is not minor (`SearchGame::minor_decision`), the
/// draw a reservoir sample over the game's such decisions from the game's own branch stream. When the
/// game ends, its slot plays the branch: its first `1..=moves` (uniform) non-minor network decisions
/// are **deviation moves**, sampled from the network's priors (the root's evaluation alone, one
/// simulation, no noise) at temperature `temp` and recorded nowhere; then normal self-play to the
/// end, its records' z the branch's own outcome. The game itself plays and records exactly as without
/// it (its streams untouched); the branch's records start after its deviation moves, so no state of
/// the game before the branch point is recorded twice. A branch is a finished game of its own (its
/// result row, counted by rolling quotas) with the game's gid and `GameResult::branch`.
///
/// `rule` picks the branch point and the deviation: `BranchRule::Uniform` (the above, the default) or
/// `BranchRule::NearTie` (docs/search.md 2.11.1): only decisions where the search could not separate the move
/// played from a credible runner-up are eligible, the branch plays that runner-up as its one deviation move, and a
/// branch that reaches a state equivalent to one of its game's after the branch point (`SearchGame::merge_key`)
/// ends there with the game's outcome.
#[derive(Clone, Debug, PartialEq)]
pub struct BranchCfg {
    /// The share of games that spawn a branch, in (0, 1].
    pub p: f64,
    /// A branch's deviation moves: uniform in 1..=moves (>= 1).
    pub moves: u32,
    /// The deviation moves' temperature on the network's priors (P0^(1/temp), > 0).
    pub temp: f64,
    /// The first deviation move is never the game's own move at the branch point (its option left out
    /// of the sampling): every branch leaves its game's line at once. False: sampled from all options
    /// (the game's own move among them - a branch may then re-play its game's line from there).
    pub differ: bool,
    /// How the branch point and the deviation are chosen (`BranchRule::Uniform`: as described above).
    pub rule: BranchRule,
}

/// A branch rule (`BranchCfg::rule`, docs/search.md 2.11 / 2.11.1 / 2.11.2).
#[derive(Clone, Debug, PartialEq)]
pub enum BranchRule {
    /// A uniformly drawn eligible decision, 1..=moves deviation moves sampled from the priors (2.11).
    Uniform,
    /// Near-tie decisions only, exactly one deviation: the runner-up (2.11.1, `NearTie`).
    NearTie(NearTie),
    /// Decisions of the listed classes only (`SearchGame::decision_tag`; sorted, each once, at least one), exactly
    /// one deviation: an option other than the game's move, drawn uniformly among those `SearchGame::branch_alt_ok`
    /// accepts (2.11.2; MTG Zero: the mulligan, so that self-play sees what a mulligan's hand is worth).
    Kind(Vec<u16>),
}

/// The near-tie gate (`BranchRule::NearTie`, docs/search.md 2.11.1). At a recording self-play seat's full
/// search of a decision that is not minor, with `a` the move it chose: the candidates are the other root options
/// with visits >= `n_min`, pre-noise prior P0 >= `p_min` and `SearchGame::branch_alt_ok(a, b)`; `b` is the one with
/// the highest root Q (the decider's mean backed-up utility through it, `W / N` from every visit of the root
/// option: P(win) in [0, 1] - the gate refuses seats with a margin term). The decision is eligible when
/// `|Q(a) - Q(b)| <= eps` and `q_lo <= Q(a) <= q_hi` (and `a` has a visit).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NearTie {
    pub eps: f64,
    pub n_min: u32,
    pub p_min: f64,
    pub q_lo: f64,
    pub q_hi: f64,
}

impl Default for NearTie {
    /// The run settings' defaults (`selfplay_branch_eps` 0.02, `_n_min` 4, `_p_min` 0.02, `_q_lo` 0.1, `_q_hi` 0.9).
    fn default() -> NearTie {
        NearTie { eps: 0.02, n_min: 4, p_min: 0.02, q_lo: 0.1, q_hi: 0.9 }
    }
}

impl NearTie {
    pub fn check(&self) -> Result<(), String> {
        if !(self.eps.is_finite() && self.eps >= 0.0) {
            return Err(format!("branch eps {}: a Q gap >= 0", self.eps));
        }
        if self.n_min == 0 {
            return Err("branch n_min 0: a runner-up needs at least 1 visit (its Q is the mean of its visits)".into());
        }
        if !(self.p_min.is_finite() && (0.0..=1.0).contains(&self.p_min)) {
            return Err(format!("branch p_min {}: a prior in [0, 1]", self.p_min));
        }
        if !(self.q_lo.is_finite() && self.q_hi.is_finite() && 0.0 <= self.q_lo && self.q_lo <= self.q_hi && self.q_hi <= 1.0) {
            return Err(format!("branch q_lo {} / q_hi {}: 0 <= q_lo <= q_hi <= 1 (the played move's win estimate)", self.q_lo, self.q_hi));
        }
        Ok(())
    }

    /// The gate at one root (docs/search.md 2.11.1): `acts`, `n` (every visit), `w` (value sums, the decider's
    /// utility), `p0` per root option, `ia` the chosen move's index; `ok(b)` = `SearchGame::branch_alt_ok(a, b)`,
    /// asked only for candidates that pass the other tests, best Q first, until one is ok. -> (b, |Q(a) - Q(b)|)
    /// when the decision is eligible.
    pub fn alt(&self, acts: &[u16], n: &[u32], w: &[f64], p0: &[f32], ia: usize, mut ok: impl FnMut(u16) -> bool) -> Option<(u16, f64)> {
        if acts.len() < 2 || n.len() != acts.len() || w.len() != acts.len() || p0.len() != acts.len() || ia >= acts.len() || n[ia] == 0 {
            return None;
        }
        let qa = w[ia] / n[ia] as f64;
        if !(self.q_lo <= qa && qa <= self.q_hi) {
            return None;
        }
        let mut cand: Vec<(usize, f64)> = (0..acts.len()).filter(|&i| i != ia && n[i] >= self.n_min && p0[i] as f64 >= self.p_min).map(|i| (i, w[i] / n[i] as f64)).collect();
        // (best Q first; the first option on exact ties)
        cand.sort_by(|x, y| y.1.total_cmp(&x.1).then(x.0.cmp(&y.0)));
        let (ib, qb) = cand.into_iter().find(|&(i, _)| ok(acts[i]))?;
        let gap = (qa - qb).abs();
        (gap <= self.eps).then_some((acts[ib], gap))
    }
}

impl BranchCfg {
    /// The settings' check (`Driver::new`; the bindings' messages).
    pub fn check(&self) -> Result<(), String> {
        if !(self.p.is_finite() && self.p > 0.0 && self.p <= 1.0) {
            return Err(format!("branch p {}: a share in (0, 1] of the games (no branching: no branch setting)", self.p));
        }
        if self.moves == 0 {
            return Err("branch moves 0: at least 1 deviation move (a branch that never deviates is a replay)".into());
        }
        if !(self.temp.is_finite() && self.temp > 0.0) {
            return Err(format!("branch temp {}: a temperature > 0", self.temp));
        }
        if let BranchRule::Kind(tags) = &self.rule {
            if tags.is_empty() {
                return Err("branch rule kind: tags (the decision classes that branch) is empty".into());
            }
            if tags.windows(2).any(|w| w[0] >= w[1]) {
                return Err(format!("branch rule kind: tags {tags:?} - each tag once, sorted"));
            }
            if self.moves != 1 || self.temp != 2.0 || self.differ {
                return Err(format!(
                    "branch rule kind: one deviation move, another option drawn uniformly (moves {}, temp {}, differ {} - leave moves 1, temp 2, differ off; they are the uniform rule's)",
                    self.moves, self.temp, self.differ
                ));
            }
        }
        if let BranchRule::NearTie(nt) = &self.rule {
            nt.check()?;
            // (a near-tie branch plays exactly one deviation, the runner-up: the uniform rule's settings do nothing)
            if self.moves != 1 || self.temp != 2.0 || self.differ {
                return Err(format!(
                    "branch rule neartie: one deviation move, the runner-up (moves {}, temp {}, differ {} - leave moves 1, temp 2, differ off; they are the uniform rule's)",
                    self.moves, self.temp, self.differ
                ));
            }
        }
        Ok(())
    }

    /// The near-tie gate, None for the other rules.
    pub fn neartie(&self) -> Option<&NearTie> {
        match &self.rule {
            BranchRule::NearTie(nt) => Some(nt),
            BranchRule::Uniform | BranchRule::Kind(_) => None,
        }
    }

    /// The kind rule's decision classes (docs/search.md 2.11.2), None for the other rules.
    pub fn kinds(&self) -> Option<&[u16]> {
        match &self.rule {
            BranchRule::Kind(t) => Some(t),
            BranchRule::Uniform | BranchRule::NearTie(_) => None,
        }
    }

    /// A rule whose branch plays one deviation named at its branch point (`BranchInfo::alt`): near-tie and kind.
    pub fn one_alt(&self) -> bool {
        !matches!(self.rule, BranchRule::Uniform)
    }
}

/// Archive starts (docs/search.md 2.11; `DriverCfg::starts`): a share `p` of the games a driver starts
/// (never a branch) begin from an archived position instead - the spec of an entry drawn uniformly
/// (`specs`: (id, spec JSON) - a game's own way to start from a position, e.g. MTG Zero's `start`
/// block), from the game's own start stream; the game's seed is drawn as for any other game (the
/// spec decides what it seeds). Every entry is parsed and started once when the driver is made (an
/// entry the game refuses is an error then). It replaces the spec the game would start with (the
/// driver's, or its queued setup's: a self-play driver's setups are its spec). `GameResult::start`
/// is the entry's index.
#[derive(Clone, Debug, PartialEq)]
pub struct StartsCfg {
    /// The share of games that start from an archive entry, in (0, 1].
    pub p: f64,
    pub specs: Vec<(String, String)>,
}

impl StartsCfg {
    pub fn check(&self) -> Result<(), String> {
        if !(self.p.is_finite() && self.p > 0.0 && self.p <= 1.0) {
            return Err(format!("starts p {}: a share in (0, 1] of the games (no archive: no starts setting)", self.p));
        }
        if self.specs.is_empty() {
            return Err("starts: no entries (an archive that starts nothing is refused)".into());
        }
        Ok(())
    }
}

/// A branch game's origin (`GameResult::branch`, docs/search.md 2.11).
#[derive(Clone, Debug, PartialEq)]
pub struct BranchInfo {
    /// The branch point: its index among the game's eligible decisions (`BranchCfg`) and their count,
    /// the game's searched decisions and real moves before it, the game's own move there.
    pub at: u32,
    pub of: u32,
    pub decision: u32,
    pub step: u64,
    pub action: u16,
    /// The deviation moves drawn and played (fewer if the branch ended first), and whether the first
    /// of them was the game's own move at the branch point.
    pub moves: u32,
    pub played: u32,
    pub same_first: bool,
    /// The archive entry the game started from (`StartsCfg`), if any.
    pub start: Option<u32>,
    /// A near-tie branch (`BranchRule::NearTie`, docs/search.md 2.11.1; all None / 0 for the uniform rule): the
    /// runner-up it played (`alt`), the Q gap |Q(a) - Q(alt)| at the branch point, the branch point's
    /// `SearchGame::decision_tag`, and - when it merged back into its game - the branch's searched decisions after
    /// its deviation before the merge (`merged`; its records then carry the game's outcome). A kind branch
    /// (`BranchRule::Kind`, 2.11.2): `alt` the option it played, `tag` the branch point's class, `gap` 0, `merged`
    /// None (it never merges).
    pub alt: Option<u16>,
    pub gap: f64,
    pub tag: u16,
    pub merged: Option<u32>,
    /// The game's real moves before the branch point, as its trace counts them (`TraceStep`s: a branch's trace and
    /// game log start with them, docs/search.md 2.17 / 2.20; a record's `branch.from`).
    pub trace_from: u32,
}

/// The branch stream's and the start stream's salts (docs/search.md 2.11): their own streams from
/// (driver seed, the game's stream id), never a draw from the game's other streams.
const BRANCH_SALT: u64 = 0x6272_616e_6368_2d31;
const START_SALT: u64 = 0x7374_6172_7473_2d31;

#[derive(Clone, Debug, PartialEq)]
pub enum SeatCfg {
    /// A built-in bot by name (`random`, or one of the game's `bot_names`).
    Bot(String),
    /// A seat played from outside (evaluator key index of an external key).
    External(u16),
    Nn(NnSeat),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyKind {
    Nn,
    External,
}

#[derive(Clone, Debug)]
pub struct DriverCfg {
    /// The game's spec (JSON, `SearchGame::parse_spec`).
    pub spec: String,
    /// Distinct seats; `games[g][p]` indexes this table.
    pub seats: Vec<SeatCfg>,
    /// Seats per game (players = its length). Rolling mode: a cyclic table.
    pub games: Vec<Vec<u16>>,
    /// Evaluator keys ('m', 'o', 'ext:jsbot', ...) and their kinds.
    pub keys: Vec<(String, KeyKind)>,
    pub concurrency: usize,
    pub seed: u64,
    pub record: bool,
    pub threads: usize,
    pub groups: usize,
    /// Real moves after which a game is abandoned (result: a draw; `over` false).
    pub max_steps: u64,
    pub rolling: bool,
    /// Network id stored with the samples until a `resume` sets another.
    pub net: u32,
    /// Rolling mode: slots start only queued setups (`Driver::enqueue`), idle while the queue
    /// is empty.
    pub queue_only: bool,
    /// Log the first `move_log` real moves of every game (seat, action, legal actions) into
    /// its result row (`GameResult::moves`, a diagnostic: zero.h2h's `--move-log`); 0 = off
    /// (nothing changes).
    pub move_log: u32,
    /// Record the game's auxiliary targets (`SearchGame::aux_target`, the decider's at each
    /// recorded decision) with every sample (`Record::aux`, `take_samples()['aux']`; docs/search.md
    /// 1.2); the game must have some (`SearchGame::AUX`). Off: nothing changes.
    pub aux: bool,
    /// Paired games (docs/search.md 2.10, docs/az.md 20.3): games `2k` and `2k + 1` draw every random
    /// stream from the pair's id `k` instead of their own gid - the same deal, shuffles and chance
    /// stream (the game's seed), the same driver streams - so a match whose table swaps the seats
    /// between the two games of a pair (zero.h2h, the Elo matches) plays each deal once from each
    /// seat. Off (the default): every game's streams derive from its gid (nothing changes).
    pub paired: bool,
    /// Sparse network batches (docs/search.md 2.2): every row's features as its non-zero (index,
    /// value) pairs (`Batch::xs_off`, `xs_idx`, `xs_val`; `x` empty) instead of `NUM_FEATURES` floats -
    /// an MTG row is ~150 non-zeros of 37,620: the host's copies of the dense rows bound the
    /// lookahead's big batches (docs/search.md 3.9). The same features, the same games. Off (the
    /// default): dense rows (nothing changes).
    pub sparse: bool,
    /// Branched games (docs/search.md 2.11, `BranchCfg`): self-play drivers that record only. None
    /// (the default): nothing changes.
    pub branch: Option<BranchCfg>,
    /// Archive starts (docs/search.md 2.11, `StartsCfg`). None (the default): nothing changes.
    pub starts: Option<StartsCfg>,
    /// The resource limit of a row (docs/search.md 2.15): None = the game's `SearchGame::MAX_ROW_TOKENS`; tests may
    /// set it lower, never higher (refused). A row whose capacity `1 + Σ head slots + tail tokens` passes it aborts
    /// its game. Without `TAILS` no row has a tail and nothing changes.
    pub max_row_tokens: Option<usize>,
}

/// A finished game (docs/search.md 2.5).
#[derive(Clone, Debug)]
pub struct GameResult {
    pub gid: u32,
    pub n: usize,
    pub over: bool,
    /// The game ended without a result (`SearchGame::aborted`): `over` is false and it emitted
    /// no samples.
    pub aborted: bool,
    pub result: Vec<f32>,
    pub scores: Vec<f32>,
    pub steps: u64,
    /// Searched decisions (network seats).
    pub decisions: u32,
    /// Answers applied for external seats.
    pub ext_moves: u32,
    pub rounds: u32,
    /// Training samples this game emitted.
    pub samples: u32,
    /// The tag of the queued setup the game was started from (`Driver::enqueue`).
    pub tag: Option<String>,
    /// `DriverCfg::move_log`: the game's first real moves (seat, action, legal
    /// actions), the external seats' answers excluded; empty when off.
    pub moves: Vec<(u8, u16, Vec<u16>)>,
    /// A branch game (`DriverCfg::branch`): its branch point and deviation moves; None otherwise.
    pub branch: Option<BranchInfo>,
    /// A game started from an archive entry (`DriverCfg::starts`): the entry's index; None otherwise.
    pub start: Option<u32>,
    /// Near-tie branches (`BranchRule::NearTie`, docs/search.md 2.11.1): the game's eligible decisions (whether or
    /// not it drew a branch); None for a branch and for every game of a driver without the near-tie rule.
    pub neartie: Option<u32>,
    /// The escalation trigger (`NnSeat::escalate`, docs/search.md 3.25): the indices among the game's samples (its row's
    /// `samples`, in order) of those recorded by an escalated search - the full searches the trigger chose, not the
    /// coin; empty for every other game.
    pub escalated: Vec<u32>,
    /// The game spawned a branch (`DriverCfg::branch`): its branch's row follows from the same slot (a records
    /// writer keeps the two together, docs/search.md 2.17). False for every other game.
    pub branched: bool,
    /// Self-play resignation (`NnSeat::resign_t`, docs/search.md 3.14): None unless the game's seats resign.
    /// A chained contest's row: None (each episode's is in `episodes`).
    pub resign: Option<ResignInfo>,
    /// Why the driver aborted the game (`aborted` true): `"max_row_tokens"` - a row passed the limit
    /// (docs/search.md 2.15; a chained contest's: its last episode's). None otherwise (a game's own
    /// `SearchGame::aborted` included).
    pub abort_reason: Option<&'static str>,
    /// A chained game's contest (`SearchGame::chained`, docs/search.md 2.14): its episodes in order; empty for
    /// every other game. The row itself is the contest's (`result` its result, the counts summed).
    pub episodes: Vec<EpisodeRow>,
    /// The game's trace (`Driver::set_trace`, docs/search.md 2.17): its seed, real moves (a contest's episode
    /// boundaries included) and setup record - what replays it (`record::replay`). None while tracing is off (the
    /// default).
    pub trace: Option<Box<GameTrace>>,
    /// The game's log (`Driver::set_game_log`, docs/search.md 2.20): its seed, every real move, its setup record, the
    /// spec it started from and the networks its samples were searched with - what a game database replays. None
    /// while the log is off (the default).
    pub log: Option<Box<GameLog>>,
}

/// A finished game's log (`Driver::set_game_log`, docs/search.md 2.20): what replays it, for a record of every game
/// (MTG Zero's game database). Read from the game's real moves the driver keeps anyway (its failure log, 2.18):
/// nothing about the game, its search or its samples changes.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GameLog {
    /// The game's seed (`SearchGame::new_game`'s).
    pub seed: u64,
    /// Every real move in order (single-option steps and external answers included; a chained contest's episode
    /// boundaries), as a trace's.
    pub steps: Vec<TraceStep>,
    /// `SearchGame::record_setup` at the game's end.
    pub setup: String,
    /// The JSON of the spec the game started from (its queued setup's, else the driver's at its start).
    pub spec: Arc<String>,
    /// The smallest and largest network id of the game's emitted samples (None: it emitted none).
    pub nets: Option<(u32, u32)>,
    /// A branch game (`DriverCfg::branch`): `steps` start with its game's real moves before the branch point, this
    /// many (`BranchInfo::trace_from`); None for every other game.
    pub branch_from: Option<u32>,
}

/// A game the driver dropped after a panic inside it (docs/search.md 2.18): an engine bug costs that game, not the
/// run. Its result row is an aborted row (`GameResult::abort_reason` `"panic"`, no samples); this is what replays it up
/// to the panic: the game's seed and spec, its real moves in order (`steps`, as a trace's - a chained contest's episode
/// boundaries among them), the driver's seed and the game's id.
#[derive(Clone, Debug)]
pub struct GameFailure {
    pub gid: u32,
    /// The driver's seed (`DriverCfg::seed`) and the game's (`SearchGame::new_game`'s).
    pub driver_seed: u64,
    pub game_seed: u64,
    pub players: usize,
    /// The JSON of the spec it started from (its queued setup's, else the driver's), and the setup's tag.
    pub spec: String,
    pub tag: Option<String>,
    /// The archive entry it started from (`DriverCfg::starts`), if any: its spec is that entry's.
    pub start: Option<u32>,
    /// A branch game (`DriverCfg::branch`): its branch point; `steps` are its moves since that point.
    pub branch: Option<BranchInfo>,
    /// The real moves played before the panic (`TraceStep`s, as `GameTrace::steps`).
    pub steps: Vec<TraceStep>,
    /// The panic's message.
    pub message: String,
    /// Where it panicked: the panic's `file:line:col` (`panic_site`'s hook), None when another panic hook replaced it.
    pub site: Option<String>,
    /// `"move"`: inside one of the game's real moves (the action played and the single-option decisions stepped after
    /// it); `"search"`: anywhere else in the game's step (its search's simulations, encoding, the game's start).
    pub phase: &'static str,
    /// A `"move"` panic inside the chosen action itself (not a single-option decision after it): that action, the
    /// next one after `steps` (`record::replay_failure` plays it).
    pub panic_move: Option<u16>,
}

impl GameFailure {
    /// One JSON object: `{"gid", "driver_seed", "game_seed", "players", "spec", "tag", "start", "branch", "steps",
    /// "message", "site", "phase", "panic_move"}`, the steps as a trace record's (`record::steps_json`).
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "gid": self.gid,
            "driver_seed": self.driver_seed,
            "game_seed": self.game_seed,
            "players": self.players,
            "spec": self.spec,
            "tag": self.tag,
            "start": self.start,
            "branch": self.branch.as_ref().map(|b| serde_json::json!({"at": b.at, "of": b.of, "decision": b.decision, "step": b.step, "action": b.action})),
            "steps": crate::record::steps_json(&self.steps),
            "message": self.message,
            "site": self.site,
            "phase": self.phase,
            "panic_move": self.panic_move,
        })
    }
}

/// One episode of a chained contest (`GameResult::episodes`, docs/search.md 2.14): its outcome and counts.
#[derive(Clone, Debug)]
pub struct EpisodeRow {
    /// Ended by the rules or by a resignation (else cut at `max_steps`, or aborted: the contest's last episode).
    pub over: bool,
    pub aborted: bool,
    /// Its result per seat (its records' z; a draw when not over) and `margin(seat)` at its end (their sc).
    pub result: Vec<f32>,
    pub margins: Vec<f32>,
    pub steps: u64,
    pub decisions: u32,
    pub ext_moves: u32,
    pub rounds: u32,
    pub samples: u32,
    pub resign: Option<ResignInfo>,
}

/// One recorded root decision with its targets.
#[derive(Clone, Debug)]
pub struct Record {
    pub x: Vec<f32>,
    pub player: u8,
    pub n_players: u8,
    pub opts: Vec<u16>,
    /// Policy target over `opts` (the seat's `PolicyTarget`).
    pub pi: Vec<f32>,
    pub z: [f32; MAX_SEATS],
    pub q: [f32; MAX_SEATS],
    pub sc: [f32; MAX_SEATS],
    pub net: u32,
    /// The decider's auxiliary targets at this decision (`DriverCfg::aux`), else empty.
    pub aux: Vec<f32>,
    /// The real moves of its game played before this decision (`GameResult::trace`'s steps; docs/search.md
    /// 2.17) while the driver traces its games (`Driver::set_trace`), else 0.
    pub step: u32,
    /// The row's tail tokens (docs/search.md 2.15; empty without `SearchGame::TAILS`).
    pub tail: TailRow,
    /// The row's pointer overrides against `opts` (docs/search.md 2.15; empty without
    /// `SearchGame::OPTION_POINTERS`).
    pub ov: Vec<(u32, i64)>,
}

/// The kind of a network batch row (`Batch::extra`, docs/search.md 2.2): a leaf's own row (or a
/// deferred terminal's).
pub const ROW_LEAF: u8 = 0;
/// An extra row of the leaf row before it: its tree viewer's value-only row (no options;
/// `LeafView::Root`, docs/search.md 3.6). Extra rows are flagged by kind so that other features can
/// add their own (a kind > 0 always belongs to the closest leaf row before it, of the same game).
pub const ROW_VALUE: u8 = 1;
/// A search's root belief row (docs/search.md 3.8): `encode(viewer)` of the root (the live game's
/// decision, the tree viewer's own view), no options, `player` the viewer. The driver reads only
/// its auxiliary output (`Driver::submit_aux`: the network's predictions of the game's `AUX`
/// targets); its value and margin are ignored. It follows the root's own leaf row when the root
/// was fresh (the decision's first leaf), else it is the game's only row of the batch (a reused
/// root: the search waits for it) - the one kind that may stand without a leaf row before it.
pub const ROW_BELIEF: u8 = 2;

/// A batch for one evaluator key (docs/search.md 2.2).
#[derive(Clone, Debug, Default)]
pub struct Batch {
    pub id: u64,
    pub key: u16,
    pub external: bool,
    group: usize,
    pub b: usize,
    /// Network batches: features [b * F], legal actions as segments of `opt_action`.
    pub x: Vec<f32>,
    pub opt_off: Vec<i32>,
    pub opt_action: Vec<i32>,
    /// Deciding seat (absolute), players, game id per row.
    pub player: Vec<i32>,
    pub n_players: Vec<i32>,
    pub gid: Vec<i64>,
    /// Network batches: the kind of every row (`ROW_LEAF`, or an extra row's kind: `ROW_VALUE`,
    /// `ROW_BELIEF`).
    pub extra: Vec<u8>,
    /// Sparse network batches (`DriverCfg::sparse`; else empty): row b's non-zero features are
    /// `xs_idx[xs_off[b]..xs_off[b + 1]]` (feature indexes, ascending) with values `xs_val[..]`.
    pub xs_off: Vec<i64>,
    pub xs_idx: Vec<u32>,
    pub xs_val: Vec<f32>,
    /// External batches: the exported state per row.
    pub states: Vec<String>,
    /// Network batches of a game with `SearchGame::TAILS` (docs/search.md 2.15; else all empty): row b's tail
    /// tokens are `[t_off[b], t_off[b + 1])` of `t_seg` / `t_slot` (B + 1 offsets even if every row's tail is
    /// empty), their floats consecutive in `t_val` (`width(seg)` each).
    ///
    /// A game with `SearchGame::SPARSE_SEGS` (docs/az.md 88.6): the tokens of those segments have no floats in `t_val`
    /// (it holds the other tokens' only) but their non-zeros in `ts_*`: row b's sparse tokens are its last
    /// `ts_row[b + 1] - ts_row[b]` tokens, sparse tokens `ts_row[b]..ts_row[b + 1]`; sparse token k's non-zero floats
    /// are `ts_val[ts_off[k]..ts_off[k + 1]]` at columns `ts_col[..]` (ascending; non-zero by their bits). `t_segs` /
    /// `t_sparse` the game's `TAILS` / `SPARSE_SEGS` (`dense_t_val` gives the dense floats). All empty otherwise.
    pub t_off: Vec<i64>,
    pub t_seg: Vec<u16>,
    pub t_slot: Vec<u32>,
    pub t_val: Vec<f32>,
    pub t_segs: &'static [crate::tail::TailSeg],
    pub t_sparse: &'static [u16],
    pub ts_row: Vec<i64>,
    pub ts_off: Vec<i64>,
    pub ts_col: Vec<u16>,
    pub ts_val: Vec<f32>,
    /// With `SearchGame::OPTION_POINTERS` (else empty): row b's overrides are `[ov_off[b], ov_off[b + 1])` of
    /// `ov_opt` (the option's index in the row) / `ov_tok` (`tail::pack_tok`, or -1: the generic logit).
    pub ov_off: Vec<i64>,
    pub ov_opt: Vec<i32>,
    pub ov_tok: Vec<i64>,
}

impl Batch {
    /// Whether the tail has sparse tokens' arrays (`ts_*`, docs/az.md 88.6).
    pub fn has_sparse(&self) -> bool {
        !self.ts_row.is_empty()
    }

    /// Token j of row r (j in `t_off[r]..t_off[r + 1]`): its sparse token index (`ts_*`), None for a dense one.
    #[inline]
    pub fn sparse_tok(&self, r: usize, j: usize) -> Option<usize> {
        if self.ts_row.is_empty() {
            return None;
        }
        let (k0, k1) = (self.ts_row[r] as usize, self.ts_row[r + 1] as usize);
        let first = self.t_off[r + 1] as usize - (k1 - k0);
        (j >= first).then(|| k0 + (j - first))
    }

    /// Sparse token k's non-zeros (columns, values).
    #[inline]
    pub fn sparse_nz(&self, k: usize) -> (&[u16], &[f32]) {
        let (a, b) = (self.ts_off[k] as usize, self.ts_off[k + 1] as usize);
        (&self.ts_col[a..b], &self.ts_val[a..b])
    }

    /// The tail's floats with every token dense (`width(seg)` each, in token order): `t_val` itself for a batch without
    /// sparse tokens.
    pub fn dense_t_val(&self) -> Vec<f32> {
        if !self.has_sparse() {
            return self.t_val.clone();
        }
        let width = |s: u16| self.t_segs.iter().find(|t| t.seg == s).map_or(0, |t| t.width);
        let mut out = Vec::with_capacity(self.t_val.len());
        let mut vo = 0usize;
        for r in 0..self.b {
            for j in self.t_off[r] as usize..self.t_off[r + 1] as usize {
                let w = width(self.t_seg[j]);
                let o = out.len();
                match self.sparse_tok(r, j) {
                    Some(k) => {
                        out.resize(o + w, 0.0);
                        let (c, v) = self.sparse_nz(k);
                        for (&c, &v) in c.iter().zip(v) {
                            out[o + c as usize] = v;
                        }
                    }
                    None => {
                        out.extend_from_slice(&self.t_val[vo..vo + w]);
                        vo += w;
                    }
                }
            }
        }
        out
    }

    /// The batch with its sparse tokens dense (`dense_t_val`; `ts_*` emptied): what a consumer of dense tail floats
    /// takes (the Python boundary, recorded batches).
    pub fn densify_tail(&mut self) {
        if !self.has_sparse() {
            return;
        }
        self.t_val = self.dense_t_val();
        self.t_sparse = &[];
        self.ts_row = Vec::new();
        self.ts_off = Vec::new();
        self.ts_col = Vec::new();
        self.ts_val = Vec::new();
    }
}

/// Rows of one chunk for one key.
#[derive(Default)]
struct LeafBuf {
    x: Vec<f32>,
    player: Vec<i32>,
    n_players: Vec<i32>,
    gid: Vec<i64>,
    nopt: Vec<i32>,
    opt_action: Vec<i32>,
    extra: Vec<u8>,
    states: Vec<String>,
    /// Sparse rows (`DriverCfg::sparse`): per row its non-zeros' count, their indexes and values; a
    /// row is encoded into `scratch` (zeroed) and sealed into these (`seal`), or its non-zeros appended
    /// at once (`encode_row`, docs/search.md 2.12).
    sparse: bool,
    xs_nnz: Vec<u32>,
    xs_idx: Vec<u32>,
    xs_val: Vec<f32>,
    scratch: Vec<f32>,
    /// A sparse buffer's open row from `encode_row`: its first non-zero in `xs_idx` (None: the open row,
    /// if any, is in `scratch`).
    open: Option<usize>,
    /// Variable-length rows (docs/search.md 2.15). `tails`: the game declares `TAILS` - every sealed row
    /// pushes its tail tokens (`t_nt` their count, `t_seg` / `t_slot` / `t_val`); the open row's are in `tb`,
    /// and an encoded row with more than `max_tail` tokens is over the limit (`encode_row` returns its
    /// capacity). `pointers`: `OPTION_POINTERS` - every sealed row pushes its overrides (`ov_n` their count),
    /// the open row's in `ov_open`. Both off: nothing here is touched (the rows of before).
    tails: bool,
    pointers: bool,
    head_tokens: usize,
    max_tail: usize,
    tb: TailBuf,
    ov_open: Vec<(u32, i64)>,
    t_nt: Vec<u32>,
    t_seg: Vec<u16>,
    t_slot: Vec<u32>,
    t_val: Vec<f32>,
    /// sparse tokens (docs/az.md 88.6): per row their count, per token its non-zeros' count, the non-zeros
    ts_n: Vec<u32>,
    ts_nnz: Vec<u32>,
    ts_col: Vec<u16>,
    ts_val: Vec<f32>,
    ov_n: Vec<u32>,
    ov_opt: Vec<i32>,
    ov_tok: Vec<i64>,
}

impl LeafBuf {
    /// A key's buffer for game `G` (`sparse` rows or dense; the tail and override arrays when `G` has them,
    /// `limit` the driver's `max_row_tokens`).
    fn new<G: SearchGame>(sparse: bool, limit: usize) -> LeafBuf {
        let tails = !G::TAILS.is_empty();
        LeafBuf {
            sparse,
            tails,
            pointers: G::OPTION_POINTERS,
            head_tokens: G::HEAD_TOKENS,
            max_tail: limit.saturating_sub(G::HEAD_TOKENS),
            tb: if tails { TailBuf::with_sparse(G::TAILS, G::SPARSE_SEGS) } else { TailBuf::default() },
            ..Default::default()
        }
    }
    fn clear(&mut self) {
        self.x.clear();
        self.player.clear();
        self.n_players.clear();
        self.gid.clear();
        self.nopt.clear();
        self.opt_action.clear();
        self.extra.clear();
        self.states.clear();
        self.xs_nnz.clear();
        self.xs_idx.clear();
        self.xs_val.clear();
        self.open = None;
        self.tb.clear();
        self.ov_open.clear();
        self.t_nt.clear();
        self.t_seg.clear();
        self.t_slot.clear();
        self.t_val.clear();
        self.ts_n.clear();
        self.ts_nnz.clear();
        self.ts_col.clear();
        self.ts_val.clear();
        self.ov_n.clear();
        self.ov_opt.clear();
        self.ov_tok.clear();
    }
    fn len(&self) -> usize {
        self.player.len()
    }
    /// A new row: `g.encode(viewer)` (dense: into `x`; sparse: `encode_sparse`, its non-zeros appended
    /// without a scan of the whole row, docs/search.md 2.12); a game with tails: `encode_row` into `x` or the
    /// scratch row, then (sparse) the scratch row's non-zeros appended at once by `game::sparse_scan`, its tail
    /// sealed into `tb` (docs/search.md 2.15). `seal` or `unrow` it afterwards. -> the row's
    /// capacity when it passes the limit (`1 + Σ head + tail` > `max_row_tokens`: the caller unrows it and aborts
    /// the game), else None.
    fn encode_row<G: SearchGame>(&mut self, g: &G, viewer: usize) -> Option<usize> {
        if self.tails {
            let f = G::NUM_FEATURES;
            self.tb.clear();
            self.open = None;
            if self.sparse {
                // the head's non-zeros appended at once, as `encode_sparse`'s are (docs/search.md 2.12, 2.15): the
                // scratch row is scanned (and zeroed again) here, so the row's key reads its pairs
                // (`obs_state_sparse`: the dense key), a cached row is truncated instead of the scratch zeroed, and
                // `seal` only counts
                self.zeroed_scratch(f);
                g.encode_row(viewer, &mut self.scratch, &mut self.tb);
                self.open = Some(self.xs_idx.len());
                crate::game::sparse_scan(&mut self.scratch, &mut self.xs_idx, &mut self.xs_val);
            } else {
                let off = self.x.len();
                self.x.resize(off + f, 0.0);
                g.encode_row(viewer, &mut self.x[off..], &mut self.tb);
            }
            self.tb.seal();
            return self.over();
        }
        if self.sparse {
            self.zeroed_scratch(G::NUM_FEATURES);
            self.open = Some(self.xs_idx.len());
            g.encode_sparse(viewer, &mut self.scratch, &mut self.xs_idx, &mut self.xs_val);
        } else {
            g.encode(viewer, self.row_x(G::NUM_FEATURES));
        }
        None
    }
    /// The open row's capacity if it passes the limit.
    fn over(&self) -> Option<usize> {
        (self.tails && self.tb.len() > self.max_tail).then(|| self.head_tokens + self.tb.len())
    }
    /// A new row from the non-zero features of `encode(viewer)` (`encode_sparse`'s pairs of it, computed
    /// elsewhere: a merged tree's encoding of the leaf, docs/search.md 3.16) - by `encode_sparse`'s contract the row
    /// `encode_row` makes, bit for bit (sparse: the pairs appended as its open row; dense: scattered into zeros) -
    /// and, for a game with tails, that encoding's sealed tail. -> as `encode_row`.
    fn push_pairs(&mut self, idx: &[u32], val: &[f32], f: usize, tail: Option<&TailBuf>) -> Option<usize> {
        if self.sparse {
            self.open = Some(self.xs_idx.len());
            self.xs_idx.extend_from_slice(idx);
            self.xs_val.extend_from_slice(val);
        } else {
            let x = self.row_x(f);
            for (&i, &v) in idx.iter().zip(val) {
                x[i as usize] = v;
            }
        }
        if self.tails {
            let t = tail.expect("internal: a shared row of a game with tails without its tail");
            self.tb.copy_from(t);
            return self.over();
        }
        None
    }
    /// The open row's pointer overrides (docs/search.md 2.15): `g.option_overrides(viewer, opts)` for a row with
    /// options of a game with `OPTION_POINTERS` (else nothing), checked: option indexes ascending and in range,
    /// tokens -1 or a packed token (an engine bug panics: the game is named by the worker).
    fn overrides<G: SearchGame>(&mut self, g: &G, viewer: usize, opts: &[u16]) {
        if !self.pointers {
            return;
        }
        self.ov_open.clear();
        if opts.is_empty() {
            return;
        }
        g.option_overrides(viewer, opts, &mut self.ov_open);
        check_overrides(&self.ov_open, opts.len());
    }
    /// `obs_hash` of the open row of `f` features (the evaluation cache's key, docs/search.md 3.12): of the
    /// dense row, or of an `encode_row` row's non-zeros (`obs_hash_sparse`: the same key); with its tail and
    /// overrides mixed in (docs/search.md 2.15: none = the key of before).
    fn row_hash(&self, f: usize) -> u128 {
        let head = match self.open {
            Some(lo) => crate::lookahead::obs_state_sparse(&self.xs_idx[lo..], &self.xs_val[lo..]),
            None if self.sparse => crate::lookahead::obs_state(&self.scratch),
            None => crate::lookahead::obs_state(&self.x[self.x.len() - f..]),
        };
        crate::lookahead::obs_hash_tail(head, f, &self.tb, &self.ov_open)
    }
    fn zeroed_scratch(&mut self, f: usize) {
        if self.scratch.len() != f {
            self.scratch.clear();
            self.scratch.resize(f, 0.0);
        }
    }
    /// The features of a new row, zeroed, for the caller to encode into: a slice of `x` (dense), or the
    /// scratch row (sparse: `seal` it afterwards). Head only: a row made this way has no tail tokens (the
    /// lookahead's rows, `lookahead::look_encode`).
    fn row_x(&mut self, f: usize) -> &mut [f32] {
        if self.tails {
            self.tb.clear();
        }
        if self.sparse {
            self.zeroed_scratch(f);
            &mut self.scratch
        } else {
            let off = self.x.len();
            self.x.resize(off + f, 0.0);
            &mut self.x[off..]
        }
    }
    /// A sparse buffer's open row into its sparse arrays: an `encode_row` row's non-zeros counted, or the
    /// scratch row's non-zero floats (-0.0 included; `game::sparse_scan`, the scratch zeroed again);
    /// nothing for a dense one. The open row's tail and overrides into theirs (a game with them).
    fn seal(&mut self) {
        if self.sparse {
            if let Some(lo) = self.open.take() {
                self.xs_nnz.push((self.xs_idx.len() - lo) as u32);
            } else {
                let k = crate::game::sparse_scan(&mut self.scratch, &mut self.xs_idx, &mut self.xs_val);
                self.xs_nnz.push(k);
            }
        }
        if self.tails {
            self.t_nt.push(self.tb.len() as u32);
            self.t_seg.extend_from_slice(self.tb.seg());
            self.t_slot.extend_from_slice(self.tb.slot());
            self.t_val.extend_from_slice(self.tb.val());
            if !self.tb.sparse_segs().is_empty() {
                self.ts_n.push(self.tb.n_sparse() as u32);
                self.ts_nnz.extend(self.tb.sparse_nz().windows(2).map(|w| w[1] - w[0]));
                self.ts_col.extend_from_slice(self.tb.sparse_col());
                self.ts_val.extend_from_slice(self.tb.sparse_val());
            }
            self.tb.clear();
        }
        if self.pointers {
            self.ov_n.push(self.ov_open.len() as u32);
            for &(o, t) in &self.ov_open {
                self.ov_opt.push(o as i32);
                self.ov_tok.push(t);
            }
            self.ov_open.clear();
        }
    }
    /// Drop the open row's features (dense: the last row of `x`; sparse: an `encode_row` row's non-zeros,
    /// or the scratch row, zeroed), its tail and overrides.
    fn unrow(&mut self, f: usize) {
        self.tb.clear();
        self.ov_open.clear();
        if self.sparse {
            if let Some(lo) = self.open.take() {
                self.xs_idx.truncate(lo);
                self.xs_val.truncate(lo);
                return;
            }
            self.scratch.iter_mut().for_each(|v| *v = 0.0);
        } else {
            self.x.truncate(self.x.len() - f);
        }
    }
    /// Every array's length now: what `rollback` returns the buffer to (docs/search.md 2.18).
    fn snap(&self) -> [usize; 22] {
        [
            self.x.len(),
            self.player.len(),
            self.n_players.len(),
            self.gid.len(),
            self.nopt.len(),
            self.opt_action.len(),
            self.extra.len(),
            self.states.len(),
            self.xs_nnz.len(),
            self.xs_idx.len(),
            self.xs_val.len(),
            self.t_nt.len(),
            self.t_seg.len(),
            self.t_slot.len(),
            self.t_val.len(),
            self.ov_n.len(),
            self.ov_opt.len(),
            self.ov_tok.len(),
            self.ts_n.len(),
            self.ts_nnz.len(),
            self.ts_col.len(),
            self.ts_val.len(),
        ]
    }
    /// Back to a `snap`: every row (sealed or open, of any kind) added since is dropped - a game that panicked takes
    /// back what it sent this step, whatever it was doing (docs/search.md 2.18). The rows before are untouched.
    fn rollback(&mut self, s: &[usize; 22]) {
        self.x.truncate(s[0]);
        self.player.truncate(s[1]);
        self.n_players.truncate(s[2]);
        self.gid.truncate(s[3]);
        self.nopt.truncate(s[4]);
        self.opt_action.truncate(s[5]);
        self.extra.truncate(s[6]);
        self.states.truncate(s[7]);
        self.xs_nnz.truncate(s[8]);
        self.xs_idx.truncate(s[9]);
        self.xs_val.truncate(s[10]);
        self.t_nt.truncate(s[11]);
        self.t_seg.truncate(s[12]);
        self.t_slot.truncate(s[13]);
        self.t_val.truncate(s[14]);
        self.ov_n.truncate(s[15]);
        self.ov_opt.truncate(s[16]);
        self.ov_tok.truncate(s[17]);
        self.ts_n.truncate(s[18]);
        self.ts_nnz.truncate(s[19]);
        self.ts_col.truncate(s[20]);
        self.ts_val.truncate(s[21]);
        // (an open row: its tail, overrides and the sparse scratch row)
        self.open = None;
        self.tb.clear();
        self.ov_open.clear();
        self.scratch.iter_mut().for_each(|v| *v = 0.0);
    }
    /// Drop every sealed row from `local` on (a game aborted by the row limit takes back the rows it sent this
    /// step, docs/search.md 2.15); no row may be open.
    fn truncate_rows(&mut self, local: usize, f: usize) {
        let n = self.len();
        if local >= n {
            return;
        }
        if self.sparse {
            let nz: usize = self.xs_nnz[local..].iter().map(|&k| k as usize).sum();
            self.xs_idx.truncate(self.xs_idx.len() - nz);
            self.xs_val.truncate(self.xs_val.len() - nz);
            self.xs_nnz.truncate(local);
        } else {
            self.x.truncate(local * f);
        }
        let no: usize = self.nopt[local..].iter().map(|&k| k as usize).sum();
        self.opt_action.truncate(self.opt_action.len() - no);
        self.nopt.truncate(local);
        self.player.truncate(local);
        self.n_players.truncate(local);
        self.gid.truncate(local);
        self.extra.truncate(local);
        if self.tails {
            let nt: usize = self.t_nt[local..].iter().map(|&k| k as usize).sum();
            let k = self.t_seg.len() - nt;
            let w: usize = self.t_seg[k..].iter().filter(|&&s| !self.tb.is_sparse_seg(s)).map(|&s| self.tb.seg_info(s).map_or(0, |i| i.width)).sum();
            self.t_seg.truncate(k);
            self.t_slot.truncate(k);
            self.t_val.truncate(self.t_val.len() - w);
            self.t_nt.truncate(local);
            if !self.ts_n.is_empty() {
                let ns: usize = self.ts_n[local..].iter().map(|&k| k as usize).sum();
                let kk = self.ts_nnz.len() - ns;
                let nz: usize = self.ts_nnz[kk..].iter().map(|&k| k as usize).sum();
                self.ts_col.truncate(self.ts_col.len() - nz);
                self.ts_val.truncate(self.ts_val.len() - nz);
                self.ts_nnz.truncate(kk);
                self.ts_n.truncate(local);
            }
        }
        if self.pointers {
            let no: usize = self.ov_n[local..].iter().map(|&k| k as usize).sum();
            self.ov_opt.truncate(self.ov_opt.len() - no);
            self.ov_tok.truncate(self.ov_tok.len() - no);
            self.ov_n.truncate(local);
        }
    }
}

/// A row's pointer overrides checked (docs/search.md 2.15): option indexes ascending, unique and below `nopt`,
/// tokens -1 or a packed token (>= 0). A violation is an engine bug: panic (the worker names the game).
pub fn check_overrides(ov: &[(u32, i64)], nopt: usize) {
    let mut last: i64 = -1;
    for &(o, t) in ov {
        if (o as i64) <= last || o as usize >= nopt {
            panic!("option_overrides: option index {o} not ascending or out of the row's {nopt} options ({ov:?})");
        }
        if t < -1 {
            panic!("option_overrides: token {t} is neither -1 nor a packed token");
        }
        last = o as i64;
    }
}

/// A queued game setup (`Driver::enqueue`): the spec of the next game a free slot starts.
struct Setup<G: SearchGame> {
    tag: String,
    spec: G::Spec,
    /// The spec's JSON as queued (a dropped game's failure record names it: `GameFailure::spec`).
    json: Arc<String>,
}

/// f32 -> IEEE half precision bits, rounding to nearest even (numpy's `astype(float16)`); NaN
/// stays NaN, overflow becomes inf.
pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 | (man >> 13) as u16 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let rem = m & ((1u32 << shift) - 1);
        let mut r = m >> shift;
        if rem > half || (rem == half && r & 1 == 1) {
            r += 1;
        }
        return sign | r as u16;
    }
    let mut r = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && r & 1 == 1) {
        r += 1;
    }
    sign | r as u16
}

/// IEEE half precision bits -> f32 (exact).
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            let mut e = 127 - 15 + 1;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (man << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

/// A parked game's training record: the features as float16 (what the sample shards store
/// anyway: the round trip changes nothing written).
struct ParkedRecord {
    x: Vec<u16>,
    player: u8,
    n_players: u8,
    opts: Vec<u16>,
    pi: Vec<f32>,
    net: u32,
    aux: Vec<f32>,
    step: u32,
    tail: TailRow,
    ov: Vec<(u32, i64)>,
}

impl ParkedRecord {
    fn park(r: Record) -> ParkedRecord {
        ParkedRecord { x: r.x.iter().map(|&v| f32_to_f16(v)).collect(), player: r.player, n_players: r.n_players, opts: r.opts, pi: r.pi, net: r.net, aux: r.aux, step: r.step, tail: r.tail, ov: r.ov }
    }
    fn unpark(self) -> Record {
        Record { x: self.x.iter().map(|&h| f16_to_f32(h)).collect(), player: self.player, n_players: self.n_players, opts: self.opts, pi: self.pi, z: [0.0; MAX_SEATS], q: [0.0; MAX_SEATS], sc: [0.0; MAX_SEATS], net: self.net, aux: self.aux, step: self.step, tail: self.tail, ov: self.ov }
    }
    fn bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.x.len() * 2 + self.opts.len() * 2 + self.pi.len() * 4 + self.aux.len() * 4
            + self.tail.seg.len() * 6 + self.tail.val.len() * 4 + self.ov.len() * 16
    }
}

/// A training record a game holds until it hands it out (`Slot::records`, a contest's finished episodes' samples
/// `Chain::samples`; docs/search.md 2.21): the `Record` with its row `x` and its auxiliary targets `aux` kept sparse -
/// the positions and values of their floats whose bits are not 0 (a -0.0 or a NaN is kept as it is) - and `unpack`
/// giving the `Record` back bit for bit. A row is mostly zeros (MTG Zero's layout v7: a few hundred non-zero floats
/// of 56,384, 220 KB dense), so dense the records of the games in flight were most of a self-play process's memory.
pub(crate) struct Held {
    /// The record, its `x` and `aux` empty (their floats in `x_at` / `x_val`, `aux_at` / `aux_val`).
    pub(crate) rec: Record,
    x_len: u32,
    x_at: Vec<u32>,
    x_val: Vec<f32>,
    aux_len: u32,
    aux_at: Vec<u32>,
    aux_val: Vec<f32>,
}

/// The positions and values of the floats of `v` whose bits are not 0 (`Held`).
fn sparse_of(v: &[f32]) -> (Vec<u32>, Vec<f32>) {
    let nz = v.iter().filter(|x| x.to_bits() != 0).count();
    let mut at = Vec::with_capacity(nz);
    let mut val = Vec::with_capacity(nz);
    for (i, &x) in v.iter().enumerate() {
        if x.to_bits() != 0 {
            at.push(i as u32);
            val.push(x);
        }
    }
    (at, val)
}

/// The dense floats of `sparse_of`'s positions and values (`len` of them).
fn dense_of(len: u32, at: &[u32], val: &[f32]) -> Vec<f32> {
    let mut v = vec![0.0f32; len as usize];
    for (&i, &x) in at.iter().zip(val) {
        v[i as usize] = x;
    }
    v
}

impl Held {
    pub(crate) fn pack(mut rec: Record) -> Held {
        let (x_at, x_val) = sparse_of(&rec.x);
        let (aux_at, aux_val) = sparse_of(&rec.aux);
        let (x_len, aux_len) = (rec.x.len() as u32, rec.aux.len() as u32);
        rec.x = Vec::new();
        rec.aux = Vec::new();
        Held { rec, x_len, x_at, x_val, aux_len, aux_at, aux_val }
    }
    pub(crate) fn unpack(self) -> Record {
        let mut rec = self.rec;
        rec.x = dense_of(self.x_len, &self.x_at, &self.x_val);
        rec.aux = dense_of(self.aux_len, &self.aux_at, &self.aux_val);
        rec
    }
    /// The record without its row: `x` and `aux` left empty (`Driver::set_sample_rows(false)`, docs/search.md 2.22).
    pub(crate) fn bare(self) -> Record {
        self.rec
    }
    /// `unpack` (`rows`) or `bare`.
    pub(crate) fn out(self, rows: bool) -> Record {
        if rows {
            self.unpack()
        } else {
            self.bare()
        }
    }
}

/// What `worker::emit` hands a game's labelled records out as: dense `Record`s (the driver's samples) or still `Held`
/// (a contest's finished episodes, handed out with the contest).
pub(crate) trait FromHeld {
    /// `rows`: the dense row with it (`Driver::set_sample_rows`; a `Held` keeps its row either way).
    fn from_held(h: Held, rows: bool) -> Self;
}

impl FromHeld for Record {
    fn from_held(h: Held, rows: bool) -> Record {
        h.out(rows)
    }
}

impl FromHeld for Held {
    fn from_held(h: Held, _rows: bool) -> Held {
        h
    }
}

/// A game waiting at its deferred terminal for `Driver::resolve`.
struct Parked<G: SearchGame> {
    gid: u32,
    tag: Option<String>,
    game: G,
    n: usize,
    records: Vec<ParkedRecord>,
    rq: Vec<Option<[f64; MAX_SEATS]>>,
    rv: Vec<(u32, f32)>,
    esc: Vec<u32>,
    steps: u64,
    decisions: u32,
    ext_moves: u32,
    payload: String,
    /// Memory held by the records (`DriverStats::parked_bytes`).
    bytes: u64,
    /// The archive entry the game started from (`GameResult::start`).
    start: Option<u32>,
}

/// A game's branching (docs/search.md 2.11; `DriverCfg::branch`): a game that drew a branch keeps a
/// copy of its state at the reservoir's current pick of its eligible decisions.
struct Fork<G: SearchGame> {
    /// Its own stream, from (driver seed, the game's stream id): the spawn draw, one draw per eligible
    /// decision, the branch's moves and streams.
    rng: Rng,
    /// Eligible decisions so far.
    seen: u32,
    point: Option<ForkPoint<G>>,
    /// Near-tie branches' merge detection (docs/search.md 2.11.1): (real moves before the decision, its
    /// `SearchGame::merge_key`) at each network decision of the game while it holds a branch point (keys only where
    /// the game gives one); the branch keeps those after its branch point.
    keys: Vec<(u64, u128)>,
}

/// The branch point: the game's state at the decision (before its move), its searched decisions,
/// real moves and move log before it, the index among its eligible decisions, the move it played.
struct ForkPoint<G: SearchGame> {
    game: G,
    decisions: u32,
    steps: u64,
    moves: Vec<(u8, u16, Vec<u16>)>,
    at: u32,
    action: u16,
    /// The game's real moves before the branch point (its failure log then: what a branch's trace and game log start
    /// with, docs/search.md 2.17 / 2.20).
    prefix: Vec<TraceStep>,
    /// A near-tie branch point (docs/search.md 2.11.1): the runner-up the branch plays, the Q gap, the decision's tag.
    alt: Option<u16>,
    gap: f64,
    tag: u16,
}

/// A near-tie branch's merge detection (docs/search.md 2.11.1; `Slot::merge`): its game's merge keys after the branch
/// point, the game's outcome (what the branch's records take at a merge: the game's records' z, sc and its row's
/// scores) and the branch's searched decisions when its deviation was played.
struct MergeState {
    keys: std::collections::HashSet<u128>,
    out: GameOutcome,
    dev_decisions: u32,
}

/// A finished game's outcome as its records got it (`worker::emit`): the result vector (a resignation's, or the
/// game's), each seat's margin and score.
#[derive(Clone, Debug)]
pub(crate) struct GameOutcome {
    pub(crate) res: [f32; MAX_SEATS],
    pub(crate) margins: Vec<f32>,
    pub(crate) scores: Vec<f32>,
}

enum Eval {
    /// `aux`: the `ROW_BELIEF` rows' auxiliary outputs in row order (`aux_width()` each), `aux_row`
    /// per batch row its index there (`NO_AUX`: not a belief row; empty: no belief rows).
    Nn { opt_off: Vec<i32>, priors: Vec<f32>, value: Vec<f32>, margin: Vec<f32>, bases: Vec<u32>, aux: Vec<f32>, aux_row: Vec<u32> },
    Ext { payloads: Vec<String>, bases: Vec<u32> },
}

/// `Eval::Nn::aux_row` of a row that is not a belief row.
const NO_AUX: u32 = u32::MAX;

enum Pending {
    /// `vrow`: the value comes from the next row, a value-only row of the tree's viewer
    /// (`LeafView::Root` at another seat's leaf). `brow`: the row after it (and after the value
    /// row) is the search's root belief row (`ROW_BELIEF`, with a fresh root's first leaf).
    /// `part`: with the seat's evaluation cache on (`NnSeat::eval_cache`), what the leaf takes from the
    /// game's cache and the keys of the rows it sent (None: the cache is off, the rows as above).
    Leaf { key: u16, local: u32, seat: usize, node: u32, vrow: bool, brow: bool, part: Option<Box<LeafPart>> },
    /// A reused root's belief row alone: the search waits for it (docs/search.md 3.8).
    Belief { key: u16, local: u32, seat: usize },
    /// A lookahead's round of rows from `local` (docs/search.md 3.9).
    Look { key: u16, local: u32 },
    Ext { key: u16, local: u32 },
}

/// A cached answer to one network row (docs/search.md 3.12): the priors of its options (none for a
/// value-only row), its value and margin per seat.
#[derive(Clone)]
struct Cached {
    priors: Box<[f32]>,
    value: [f32; MAX_SEATS],
    margin: [f32; MAX_SEATS],
}

/// A game's evaluation cache (`NnSeat::eval_cache`, docs/search.md 3.12) as docs/search.md 2.21 keeps it: by (evaluator
/// key, network id, row key), every answer's floats in one buffer - its options' priors, then the value and the
/// margin of the game's `n` seats only (a cached answer is read for nothing else: `leaf_values_team`). One entry
/// costs its key and offsets in the map plus `4 * (options + 2n)` bytes, not a `Cached` (112 bytes a bucket and a
/// heap block of its own).
#[derive(Default)]
struct EvalCache {
    /// (row key low, high, evaluator key << 32 | network id) -> (start in `vals`, options).
    at: HashMap<[u64; 3], (u32, u32)>,
    vals: Vec<f32>,
}

impl EvalCache {
    fn key(key: u16, net: u32, k: u128) -> [u64; 3] {
        [k as u64, (k >> 64) as u64, ((key as u64) << 32) | net as u64]
    }
    fn len(&self) -> usize {
        self.at.len()
    }
    /// The network id of every entry (the tests).
    #[cfg(test)]
    fn nets(&self) -> impl Iterator<Item = u32> + '_ {
        self.at.keys().map(|k| k[2] as u32)
    }
    fn clear(&mut self) {
        self.at.clear();
        self.vals.clear();
    }
    /// The cached answer of a game of `n` seats (its value and margin past seat `n` are 0: never read).
    fn get(&self, key: u16, net: u32, k: u128, n: usize) -> Option<Cached> {
        let &(s, p) = self.at.get(&EvalCache::key(key, net, k))?;
        let (s, p) = (s as usize, p as usize);
        let mut value = [0.0; MAX_SEATS];
        let mut margin = [0.0; MAX_SEATS];
        value[..n].copy_from_slice(&self.vals[s + p..s + p + n]);
        margin[..n].copy_from_slice(&self.vals[s + p + n..s + p + 2 * n]);
        Some(Cached { priors: self.vals[s..s + p].into(), value, margin })
    }
    fn insert(&mut self, key: u16, net: u32, k: u128, c: &Cached, n: usize) {
        let s = u32::try_from(self.vals.len()).expect("an evaluation cache under 2^32 floats");
        self.vals.extend_from_slice(&c.priors);
        self.vals.extend_from_slice(&c.value[..n]);
        self.vals.extend_from_slice(&c.margin[..n]);
        self.at.insert(EvalCache::key(key, net, k), (s, c.priors.len() as u32));
    }
}

/// A pending leaf's rows with the evaluation cache on (`Pending::Leaf::part`): the leaf row is sent
/// (`lkey`: its cache key) or cached (`leaf`), and so is the value-only row of `LeafView::Root` (`vkey` /
/// `view`; neither without one). The rows sent are consecutive from the leaf's `local`, in that order,
/// the root belief row after them.
struct LeafPart {
    lkey: Option<u128>,
    leaf: Option<Cached>,
    vkey: Option<u128>,
    view: Option<Cached>,
}

/// The evaluation cache's key of a row (docs/search.md 3.12): the hash of its features (`obs_hash`) and
/// its options in order (none: a value-only row).
fn cache_key(x: u128, acts: &[u16]) -> u128 {
    let mut a = split64(0x6576_616c_6361_6368 ^ acts.len() as u64);
    for &o in acts {
        a = split64(a ^ o as u64);
    }
    x ^ (((a as u128) << 64) | split64(a ^ 0x5bd1_e995) as u128)
}

struct Slot<G: SearchGame> {
    gid: u32,
    start: Option<u32>,
    /// The queued setup of the game `start` begins.
    setup: Option<Setup<G>>,
    /// The tag of the game's queued setup.
    tag: Option<String>,
    game: Option<G>,
    n: usize,
    rng: Rng,
    noise_rng: Rng,
    search_rng: Rng,
    bots: Vec<Option<Box<dyn Bot<G>>>>,
    trees: [Option<Box<Tree<G>>>; MAX_SEATS],
    spare: Vec<Box<Tree<G>>>,
    sims: u32,
    target: Option<u32>,
    full: bool,
    /// `FullRule::PriorUncertainty` (docs/search.md 3.21): the current decision's playout-cap coin, drawn where the
    /// random rule draws it, and whether its budget still waits for the root's priors (the search's target is then
    /// the root's evaluation alone); `cap_f` the chance of a full search it was given.
    cap_draw: f64,
    budget_pending: bool,
    cap_f: f64,
    /// This search's full budget was forced by the seat's `full_tags` (docs/search.md 3.24) where the coin drew a fast
    /// one (under `FullRule::PriorUncertainty`, whose chance needs the root's priors: every forced one).
    forced: bool,
    /// The escalation trigger's check of the current decision (docs/search.md 3.25), and whether its search is an
    /// escalated one.
    esc: worker::Esc,
    escalated: bool,
    /// The probe walks of the current search (added to its target; not its budget: `cap_sims` leaves them out).
    esc_extra: u32,
    /// The game's records made by escalated searches (their indices, `GameResult::escalated`).
    esc_rows: Vec<u32>,
    /// The current decision is minor (searched with `sims_minor`).
    minor: bool,
    /// The current search takes the root's belief (`NnSeat::takes_belief`, docs/search.md 3.8).
    belief: bool,
    decisions: u32,
    ext_moves: u32,
    steps: u64,
    records: Vec<Held>,
    /// The seats' prefix stores of the records (docs/az.md 88; nothing without `SearchGame::PREFIX_SEGS`): reset with
    /// `records`.
    pub(crate) pdedup: crate::tail::PrefixDedup,
    rq: Vec<Option<[f64; MAX_SEATS]>>,
    /// The records at a decision of a class the seat lists in `NnSeat::value_q_tags` (docs/search.md 3.23): (record
    /// index, v), in record order; empty without the setting.
    rv: Vec<(u32, f32)>,
    /// Value-only records waiting for their observer's next search (`ViewTarget::NextQ`):
    /// (record index, observer seat).
    view_wait: Vec<(u32, u8)>,
    pending: Option<Pending>,
    ext_payload: Option<String>,
    /// Path of the pending leaf's simulation (kept until its evaluation is backed up).
    path: Vec<(u32, u32)>,
    /// Legal actions of the live game's pending decision (valid iff `legal_ok`).
    legal: Vec<u16>,
    legal_ok: bool,
    epoch: u32,
    net: u32,
    /// The logged real moves (`DriverCfg::move_log`).
    moves: Vec<(u8, u16, Vec<u16>)>,
    /// The current decision's Gumbel noise per root option (`RootSearch::Gumbel`; empty: none),
    /// kept for a restarted search of the same decision.
    gnoise: Vec<f64>,
    /// The lookahead of the current decision (a lookahead seat, docs/search.md 3.9), and whether the
    /// decision fell back to the seat's MCTS search (every stage over its budget).
    look: Option<Box<Look<G>>>,
    look_mcts: bool,
    /// The guarded player (`LookCfg::guard`): the lookahead's mean per root option and the margin, for
    /// the MCTS search's decision of the same decision.
    look_guard: Option<(Vec<(u16, f64)>, f64)>,
    /// Branching (docs/search.md 2.11): a game that drew a branch (None: it did not, the driver does
    /// not branch, or it is a branch).
    fork: Option<Box<Fork<G>>>,
    /// A branch game's origin (None: not a branch), its deviation moves left, and whether the
    /// current search is one's (a root evaluation for its priors).
    branch: Option<BranchInfo>,
    dev_left: u32,
    dev_now: bool,
    /// The archive entry the game started from (`DriverCfg::starts`).
    start_ix: Option<u32>,
    /// The game's evaluation cache (`NnSeat::eval_cache`, docs/search.md 3.12): by (evaluator key,
    /// network id, row key); emptied as a game starts, as a new search epoch begins (another network)
    /// and when full.
    cache: EvalCache,
    /// Self-play resignation (docs/search.md 3.14): the game's counter, None unless its seats resign.
    resign: Option<ResignState>,
    /// The game's real moves so far (`Driver::set_trace`, docs/search.md 2.17; None: not traced) and its seed; a
    /// chained contest's episode boundaries among them (`TraceStep::Next`) and each ended episode's setup record.
    trace: Option<Vec<TraceStep>>,
    trace_setups: Vec<String>,
    game_seed: u64,
    /// A row of the game passed `max_row_tokens` (docs/search.md 2.15): the game ends as aborted at the
    /// advance loop's top (`GameResult::aborted`, no samples).
    row_abort: bool,
    /// A chained game's contest in progress (`SearchGame::chained`, docs/search.md 2.14); None for every other game.
    chain: Option<Box<Chain>>,
    /// The game's real moves so far, kept whether or not the driver traces (docs/search.md 2.18): what a game dropped
    /// after a panic is replayed from (`GameFailure::steps`); never handed out otherwise. A branch's: its moves since
    /// its branch point.
    fail_log: Vec<TraceStep>,
    /// While a real move is applied (docs/search.md 2.18): its action and `fail_log`'s length before it - a panic then
    /// is a `"move"` panic (`GameFailure::phase`, `panic_move`).
    in_move: Option<(u16, usize)>,
    /// The JSON of the spec the game started from (its queued setup's, else the driver's): `GameFailure::spec`.
    spec_json: Arc<String>,
    /// Near-tie branches (docs/search.md 2.11.1): the game's eligible decisions (`GameResult::neartie`); the real-move
    /// count of the last decision state whose merge key was taken (u64::MAX: none yet); a branch's merge detection
    /// (None: not a near-tie branch, or nothing to merge with) and, once it merged, its decisions after the deviation.
    neartie_seen: u32,
    key_step: u64,
    merge: Option<Box<MergeState>>,
    merged: Option<u32>,
    /// A branch game: its game's real moves before the branch point (`ForkPoint::prefix`; its game log's first steps).
    prefix: Vec<TraceStep>,
}

/// A chained game's contest in progress (`Slot::chain`, docs/search.md 2.14): its finished episodes, their samples
/// (labelled with each episode's outcome, handed out behind the contest's one row) and its counts so far.
#[derive(Default)]
struct Chain {
    episodes: Vec<EpisodeRow>,
    samples: Vec<Held>,
    /// The escalated samples' indices among `samples` (`GameResult::escalated`).
    esc: Vec<u32>,
    steps: u64,
    decisions: u32,
    ext_moves: u32,
}

impl<G: SearchGame> Slot<G> {
    fn empty() -> Slot<G> {
        Slot {
            gid: NO_GAME,
            start: None,
            setup: None,
            tag: None,
            game: None,
            n: 0,
            rng: Rng::new(0),
            noise_rng: Rng::new(0),
            search_rng: Rng::new(0),
            bots: Vec::new(),
            trees: Default::default(),
            spare: Vec::new(),
            sims: 0,
            target: None,
            full: true,
            cap_draw: 0.0,
            budget_pending: false,
            cap_f: 0.0,
            forced: false,
            esc: worker::Esc::Off,
            escalated: false,
            esc_extra: 0,
            esc_rows: Vec::new(),
            minor: false,
            belief: false,
            decisions: 0,
            ext_moves: 0,
            steps: 0,
            records: Vec::new(),
            pdedup: crate::tail::PrefixDedup::new(G::TAILS, G::PREFIX_SEGS),
            rq: Vec::new(),
            rv: Vec::new(),
            view_wait: Vec::new(),
            pending: None,
            ext_payload: None,
            path: Vec::new(),
            legal: Vec::new(),
            legal_ok: false,
            epoch: 0,
            net: 0,
            moves: Vec::new(),
            gnoise: Vec::new(),
            look: None,
            look_mcts: false,
            look_guard: None,
            fork: None,
            branch: None,
            dev_left: 0,
            dev_now: false,
            start_ix: None,
            cache: EvalCache::default(),
            resign: None,
            trace: None,
            trace_setups: Vec::new(),
            game_seed: 0,
            row_abort: false,
            chain: None,
            fail_log: Vec::new(),
            in_move: None,
            spec_json: Arc::new(String::new()),
            neartie_seen: 0,
            key_step: u64::MAX,
            merge: None,
            merged: None,
            prefix: Vec::new(),
        }
    }
    fn drop_tree(&mut self, q: usize) {
        if let Some(t) = self.trees[q].take() {
            self.spare.push(t);
        }
    }
    fn drop_trees(&mut self) {
        for q in 0..MAX_SEATS {
            self.drop_tree(q);
        }
    }
    fn ensure_legal(&mut self) {
        if !self.legal_ok {
            self.legal.clear();
            self.game.as_ref().unwrap().legal_actions(&mut self.legal);
            self.legal_ok = true;
        }
    }
}

struct Chunk<G: SearchGame> {
    slots: Vec<Slot<G>>,
    bufs: Vec<LeafBuf>,
    results: Vec<GameResult>,
    samples: Vec<Record>,
    parked: Vec<Parked<G>>,
}

struct GroupOut<G: SearchGame> {
    batches: Vec<Batch>,
    results: Vec<GameResult>,
    samples: Vec<Record>,
    parked: Vec<Parked<G>>,
}

impl<G: SearchGame> Default for GroupOut<G> {
    fn default() -> Self {
        GroupOut { batches: Vec::new(), results: Vec::new(), samples: Vec::new(), parked: Vec::new() }
    }
}

/// Raw destination of one network batch (its Vecs' heap buffers), written by the group's
/// fill jobs, each its own rows / options.
#[derive(Clone, Copy)]
struct Dest {
    x: *mut f32,
    player: *mut i32,
    n_players: *mut i32,
    gid: *mut i64,
    opt_off: *mut i32,
    opt_action: *mut i32,
    extra: *mut u8,
    /// Sparse batches: their non-zeros' offsets, indexes, values.
    xs_off: *mut i64,
    xs_idx: *mut u32,
    xs_val: *mut f32,
}

// SAFETY: a Dest points into the heap buffers of a batch owned by the group's `Asm`, which
// keeps them alive and unresized until the last fill job finished; fill jobs write disjoint
// rows / option ranges.
unsafe impl Send for Dest {}
unsafe impl Sync for Dest {}

/// A network batch being filled by the group's fill jobs.
struct AsmKey {
    key: usize,
    dest: Dest,
    row_base: Vec<usize>,
    opt_base: Vec<usize>,
    /// Sparse batches: every chunk's first non-zero in the batch.
    nz_base: Vec<usize>,
}

#[derive(Default)]
struct Asm {
    batches: Vec<Batch>,
    keys: Vec<AsmKey>,
}

struct Group<G: SearchGame> {
    chunks: Vec<Mutex<Chunk<G>>>,
    remaining: AtomicUsize,
    asm: Mutex<Option<Asm>>,
    fill_remaining: AtomicUsize,
    evals: RwLock<Vec<Option<Eval>>>,
    out: Mutex<Option<GroupOut<G>>>,
    /// Per key: row offset of every chunk in the last assembled batch.
    bases: Mutex<Vec<Vec<u32>>>,
}

#[derive(Default)]
struct Counters {
    sims: AtomicU64,
    leaves: AtomicU64,
    ext_requests: AtomicU64,
    busy_ns: AtomicU64,
    assemble_ns: AtomicU64,
    restart_sims: AtomicU64,
    restarts: AtomicU64,
    recorded: AtomicU64,
    minor: AtomicU64,
    /// Value-only rows sent with leaves (`LeafView::Root`) and value-only samples recorded.
    view_rows: AtomicU64,
    view_recorded: AtomicU64,
    /// Root belief rows sent (`ROW_BELIEF`, docs/search.md 3.8).
    belief_rows: AtomicU64,
    /// The playout cap (docs/search.md 3.21): capped decisions, their full searches, their budgets, the sums of
    /// g(u) and of the full-search chance (fixed point, 1e-6), full searches whose recorded target's argmax is not
    /// the prior's, of the recorded targets compared.
    cap_decisions: AtomicU64,
    cap_full: AtomicU64,
    cap_sims: AtomicU64,
    cap_g_e6: AtomicU64,
    cap_f_e6: AtomicU64,
    cap_changed: AtomicU64,
    cap_targets: AtomicU64,
    /// Full searches forced by `full_tags` (docs/search.md 3.24) where the coin drew a fast one.
    cap_forced: AtomicU64,
    /// The escalation trigger (docs/search.md 3.25): checked fast searches, escalated ones, probe walks, the dropped fast
    /// searches' simulations; per decision class (`SearchGame::decision_tag`, by tag) the checked and escalated ones.
    esc_checked: AtomicU64,
    esc_triggered: AtomicU64,
    esc_walks: AtomicU64,
    esc_dropped_sims: AtomicU64,
    esc_tags: Mutex<std::collections::BTreeMap<u16, (u64, u64)>>,
    /// Value choices made (docs/search.md 3.17) and their lookaheads' rows.
    value_choices: AtomicU64,
    value_choice_rows: AtomicU64,
    /// Teacher decisions played (docs/search.md 3.19).
    teacher_decisions: AtomicU64,
    /// Value-only decisions recorded (docs/search.md 3.20).
    value_only_decisions: AtomicU64,
    /// Variable-length rows (docs/search.md 2.15): rows sent with a tail, their tokens, the most in one row,
    /// games aborted by the row limit.
    tail_rows: AtomicU64,
    tail_tokens: AtomicU64,
    tail_max: AtomicU64,
    aborted_row_tokens: AtomicU64,
    /// The evaluation cache (docs/search.md 3.12): rows answered from it (not sent), leaves wholly
    /// answered from it (expanded at once), leaves answered from it in part, caches emptied because full.
    cache_hits: AtomicU64,
    cache_leaves: AtomicU64,
    cache_partial: AtomicU64,
    cache_clears: AtomicU64,
    /// Information-set merging (docs/search.md 3.16): links made, merges, aliases, growth leaves, leaf rows of the
    /// viewer taken from the tree's encoding (not encoded again).
    merge_links: AtomicU64,
    merge_merged: AtomicU64,
    merge_aliases: AtomicU64,
    merge_growths: AtomicU64,
    merge_shared: AtomicU64,
    /// (the tests: the leaf rows are encoded as before, never taken from a merged tree's encoding - the batches
    /// must be the same bytes either way)
    #[cfg(test)]
    share_off: AtomicBool,
    /// The longest a game's step took (one slot's advance between two of its leaves: its search
    /// and moves, ns), that game's gid, and the steps over SLOW_STEP_NS.
    step_max_ns: AtomicU64,
    step_max_gid: AtomicU64,
    slow_steps: AtomicU64,
    /// The lookahead seats' decisions and their counters (docs/search.md 3.9; `LookTotals`).
    look: Mutex<LookTotals>,
    /// Branching and archive starts (docs/search.md 2.11): branch games started, deviation moves
    /// played, games started from an archive entry.
    branches: AtomicU64,
    dev_moves: AtomicU64,
    starts: AtomicU64,
    /// Near-tie branches (docs/search.md 2.11.1): eligible decisions, branches that merged, their decisions to merge.
    neartie_seen: AtomicU64,
    merges: AtomicU64,
    merge_decisions: AtomicU64,
    /// Games dropped after a panic inside them (docs/search.md 2.18).
    game_panics: AtomicU64,
}

/// The lookahead seats' counters summed over their decisions (`DriverStats::look`, docs/search.md
/// 3.9): decisions, the lookahead's nodes / leaves / rows / rounds of the stage that decided, the
/// decisions that needed a fallback stage, the final fallback, a minor root's top prior, aborted
/// stages' nodes, the most live member games of one decision, the rows of every round.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LookTotals {
    pub decisions: u64,
    pub nodes: u64,
    pub leaves: u64,
    pub prior_rows: u64,
    pub value_rows: u64,
    pub value_dups: u64,
    pub minor_steps: u64,
    pub groups: u64,
    pub cut: u64,
    pub rounds: u64,
    pub rows: u64,
    /// Decisions a fallback stage decided, decisions the final fallback decided (and of those, the
    /// MCTS searches), minor roots (the network's top prior, no lookahead).
    pub fallback_stage: u64,
    pub fallback_last: u64,
    pub fallback_mcts: u64,
    pub minor_root: u64,
    pub aborted_nodes: u64,
    pub peak_games: u64,
    /// Decisions per stage that decided (index = `LookStats::stage`; the last = the final fallback).
    pub by_stage: Vec<u64>,
    /// Wall time of the lookahead's own work on the search threads (s, summed over threads).
    pub busy_s: f64,
    /// The guarded player (`LookCfg::guard`): its decisions compared and those where the lookahead's
    /// move was played (its margin over the MCTS move above the guard).
    pub guard_decisions: u64,
    pub guard_overrides: u64,
}

impl LookTotals {
    pub fn add(&mut self, s: &crate::lookahead::LookStats, mcts: bool) {
        self.decisions += 1;
        self.nodes += s.nodes;
        self.leaves += s.leaves;
        self.prior_rows += s.prior_rows;
        self.value_rows += s.value_rows;
        self.value_dups += s.value_dups;
        self.minor_steps += s.minor_steps;
        self.groups += s.groups;
        self.cut += s.cut;
        self.rounds += s.rounds;
        self.rows += s.rows;
        self.fallback_stage += (s.stage > 0 && !s.last) as u64;
        self.fallback_last += s.last as u64;
        self.fallback_mcts += mcts as u64;
        self.minor_root += s.minor_root as u64;
        self.aborted_nodes += s.aborted_nodes;
        self.peak_games = self.peak_games.max(s.peak_games);
        let k = s.stage as usize;
        if self.by_stage.len() <= k {
            self.by_stage.resize(k + 1, 0);
        }
        self.by_stage[k] += 1;
    }
}

/// A game's step longer than this counts as slow (`DriverStats::slow_steps`): an engine's slow
/// path holds up every game of its group (and the caller) that long.
pub const SLOW_STEP_NS: u64 = 10_000_000_000;

struct Shared<G: SearchGame> {
    cfg: DriverCfg,
    /// The spec of the games the driver starts (`DriverCfg::spec`; a rolling driver's `set_spec`
    /// replaces it between phases: docs/search.md 2.13).
    spec: Mutex<Arc<G::Spec>>,
    /// The archive entries' parsed specs (`DriverCfg::starts`; empty without).
    starts: Vec<G::Spec>,
    groups: Vec<Group<G>>,
    queue: Mutex<VecDeque<(u32, u32)>>,
    queue_cv: Condvar,
    done: Mutex<Vec<bool>>,
    done_cv: Condvar,
    error: Mutex<Option<String>>,
    /// `error` is set (read under the `done` lock by `next_batch`'s wait).
    failed: AtomicBool,
    stop: AtomicBool,
    counters: Counters,
    epoch: AtomicU32,
    net: AtomicU32,
    /// Games started from now on are traced (`Driver::set_trace`).
    trace: AtomicBool,
    /// A finished game's samples come out with their rows (`Driver::set_sample_rows`; true unless turned off).
    sample_rows: AtomicBool,
    /// Games finishing from now on carry their log (`Driver::set_game_log`, docs/search.md 2.20).
    game_log: AtomicBool,
    /// A rolling driver's specs per row of its seat table (`set_row_specs`, docs/search.md 2.24): game gid plays entry
    /// gid % len, parsed and as JSON; empty (the default): every game `spec`.
    #[allow(clippy::type_complexity)]
    row_specs: Mutex<Arc<Vec<(G::Spec, Arc<String>)>>>,
    /// The JSON of `spec` (`DriverCfg::spec`, or the last `set_spec`'s): `GameFailure::spec`.
    spec_json: Mutex<Arc<String>>,
    /// The games dropped after a panic and not taken yet (`Driver::take_failures`, docs/search.md 2.18).
    failures: Mutex<Vec<GameFailure>>,
}

impl<G: SearchGame> Shared<G> {
    /// Record the driver's error (the first one sticks) and wake a caller waiting in
    /// `next_batch`: it returns the error at once, whatever the state of the groups.
    fn fail(&self, msg: String) {
        {
            let mut e = lock(&self.error);
            if e.is_none() {
                *e = Some(msg);
            }
        }
        self.failed.store(true, Ordering::SeqCst);
        // the waiter checks `failed` under the `done` lock: taking it here orders this notify
        // after its check (no lost wakeup)
        drop(lock(&self.done));
        self.done_cv.notify_all();
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum GState {
    Working,
    Outstanding(usize),
    Idle,
    Paused,
}

/// Throughput counters (`SearchDriver.stats()`).
#[derive(Clone, Debug, Default)]
pub struct DriverStats {
    pub sims: u64,
    pub leaves: u64,
    pub ext_requests: u64,
    pub batches: u64,
    pub busy_s: f64,
    pub assemble_s: f64,
    pub wait_s: f64,
    pub wall_s: f64,
    pub threads: usize,
    pub groups: usize,
    pub games_started: u64,
    pub games_finished: u64,
    pub phase_games: u64,
    pub quota: u64,
    pub dropped_leaves: u64,
    pub restart_sims: u64,
    pub restarts: u64,
    pub recorded: u64,
    /// Minor decisions decided by network seats with `sims_minor`.
    pub minor: u64,
    /// Value-only rows of the network batches (`LeafView::Root`: one per leaf of a seat other
    /// than its tree's root decider; `leaves` counts the leaves) and value-only samples recorded
    /// (`NnSeat::view_samples`; `recorded` counts the decisions).
    pub view_rows: u64,
    pub view_recorded: u64,
    /// Root belief rows of the network batches (`ROW_BELIEF`: one per search that takes the belief,
    /// docs/search.md 3.8).
    pub belief_rows: u64,
    /// The evaluation cache (`NnSeat::eval_cache`, docs/search.md 3.12): network rows answered from a
    /// game's cache instead of sent, leaves expanded at once (every row of theirs cached; not in
    /// `leaves`, which counts the leaves that sent rows), leaves that sent one row and took the other
    /// from the cache (`LeafView::Root`: the leaf's own row and the value-only row), caches emptied
    /// because full.
    pub cache_hits: u64,
    pub cache_leaves: u64,
    pub cache_partial: u64,
    pub cache_clears: u64,
    /// Information-set merging (`NnSeat::infoset_merge`, docs/search.md 3.16): the merged trees' new child
    /// signatures (links), those that found an existing node by its observation (merges), the walks given a
    /// fresh node because that node was on their path (aliases), and the growth leaves (a world with an option
    /// outside another seat's union; they are in `leaves` too). `merge_shared`: the leaf rows of the tree's viewer
    /// (a viewer's leaf's own row, another seat's leaf's root-view value-only row) whose features were the merged
    /// tree's encoding of the leaf, not encoded again (sent or looked up in the evaluation cache).
    pub merge_links: u64,
    pub merge_merged: u64,
    pub merge_aliases: u64,
    pub merge_growths: u64,
    pub merge_shared: u64,
    pub emitted: u64,
    pub epoch: u32,
    pub net: u32,
    /// Games parked at a deferred terminal now, the memory their records hold, games parked
    /// so far, games resolved so far, setups queued now.
    pub parked: u64,
    pub parked_bytes: u64,
    pub deferred: u64,
    pub resolved: u64,
    pub queued: u64,
    /// The longest step of a game so far (s) and that game's gid; steps over `SLOW_STEP_NS`.
    pub step_max_s: f64,
    pub step_max_gid: u64,
    pub slow_steps: u64,
    /// The lookahead seats' counters (docs/search.md 3.9; all 0 without one).
    pub look: LookTotals,
    /// Branch games started, their deviation moves played, games started from an archive entry
    /// (docs/search.md 2.11; all 0 without).
    pub branches: u64,
    pub dev_moves: u64,
    pub starts: u64,
    /// Near-tie branches (`BranchRule::NearTie`, docs/search.md 2.11.1; all 0 without): eligible decisions seen
    /// (every game's), branches that merged back into their game, the sum of their searched decisions after the
    /// deviation before the merge.
    pub neartie_seen: u64,
    pub merges: u64,
    pub merge_decisions: u64,
    /// Value choices made by network seats (`NnSeat::value_choice_worlds`, docs/search.md 3.17) and the
    /// network rows their one-ply lookaheads sent (all 0 without).
    pub value_choices: u64,
    pub value_choice_rows: u64,
    /// Teacher decisions played by network seats (`SearchGame::teacher_policy`, docs/search.md 3.19; 0 without).
    pub teacher_decisions: u64,
    /// Searched decisions a recording self-play seat recorded without their policy target, as value-only rows of
    /// the decider (`SearchGame::value_only_decision`, docs/search.md 3.20; 0 without).
    pub value_only_decisions: u64,
    /// Variable-length rows (docs/search.md 2.15; all 0 without `SearchGame::TAILS`): network rows sent with at
    /// least one tail token, their tail tokens, the most in one row, games aborted by `max_row_tokens`.
    pub tail_rows: u64,
    pub tail_tokens: u64,
    pub tail_max: u64,
    pub aborted_row_tokens: u64,
    /// Games dropped after a panic inside them (docs/search.md 2.18): each one an aborted result row (reason
    /// `"panic"`, no samples) and a `GameFailure` (`Driver::take_failures`).
    pub game_panics: u64,
    /// The playout cap (docs/search.md 3.21; all 0 without `sims_fast`): searched decisions it applies to (not
    /// minor, not a branch's deviation), their full searches, their simulation budgets, the sums of g(u) (the
    /// rule's transform of the prior's uncertainty; u itself for the random rule) and of the chance of a full
    /// search, both in millionths, recorded full searches whose policy target's argmax is not the prior's argmax,
    /// and the recorded targets compared.
    pub cap_decisions: u64,
    pub cap_full: u64,
    pub cap_sims: u64,
    pub cap_g_e6: u64,
    pub cap_f_e6: u64,
    pub cap_changed: u64,
    pub cap_targets: u64,
    /// Of `cap_full`, the full searches `full_tags` forced where the coin drew a fast one (docs/search.md 3.24): the
    /// extra full-search share is cap_forced / cap_decisions.
    pub cap_forced: u64,
    /// The escalation trigger (docs/search.md 3.25): fast searches checked, escalated (each then a full search, in
    /// `cap_full`: the extra full-search share is esc_triggered / cap_decisions), the probe walks (one network row each,
    /// two with root-view value rows) and the dropped fast searches' simulations (probe walks included); per decision
    /// class (tag, checked, escalated).
    pub esc_checked: u64,
    pub esc_triggered: u64,
    pub esc_walks: u64,
    pub esc_dropped_sims: u64,
    pub esc_tags: Vec<(u16, u64, u64)>,
}

/// The games in progress.
#[derive(Clone, Debug, Default)]
pub struct InFlight {
    pub games: u64,
    pub oldest_age_games: u64,
    pub max_steps: u64,
    pub max_rounds: u32,
}

/// An answered-to-be batch (`Driver::outstanding`): group, key, rows, opt_off, belief rows.
type Outstanding = (usize, u16, usize, Vec<i32>, Vec<u32>);

pub struct Driver<G: SearchGame> {
    sh: Arc<Shared<G>>,
    workers: Vec<JoinHandle<()>>,
    gstate: Vec<GState>,
    cursor: usize,
    ready: VecDeque<Batch>,
    /// batch id -> (group, key, rows, opt_off of a network batch, its root belief rows' indexes)
    outstanding: HashMap<u64, Outstanding>,
    next_bid: u64,
    next_gid: u32,
    /// A rolling driver's first `resume` happened (`set_first_gid` only before it).
    resumed: bool,
    results: Vec<GameResult>,
    samples: Vec<Record>,
    wait_ns: u64,
    batches: u64,
    t0: Instant,
    finished_games: u64,
    phase_games: u64,
    quota: u64,
    dropped_leaves: u64,
    emitted: u64,
    /// Games at a deferred terminal waiting for `resolve`, by gid.
    parked: HashMap<u32, Parked<G>>,
    parked_bytes: u64,
    /// (gid, payload) of games parked since the last `take_deferred`.
    deferred_out: Vec<(u32, String)>,
    deferred: u64,
    resolved: u64,
    queue: VecDeque<Setup<G>>,
    /// Per group: its slots, and its slots with a game as of its last dispatch (`queue_share`);
    /// per group and chunk: the latter (`in_flight` of a chunk being searched).
    gslots: Vec<usize>,
    gbusy: Vec<usize>,
    cbusy: Vec<Vec<usize>>,
}

impl<G: SearchGame> Driver<G> {
    pub fn new(cfg: DriverCfg) -> Result<Driver<G>, String> {
        // (a dropped game's failure names where it panicked: docs/search.md 2.18)
        crate::panic_site::install();
        // R3 (docs/search.md 2.15): a game with tail segments declares a finite row limit
        const { assert!(crate::tail::prefix_segs_ok(G::TAILS, G::PREFIX_SEGS), "PREFIX_SEGS must be the last TAILS segments, ascending (docs/az.md 88)") };
        const { assert!(crate::tail::prefix_segs_ok(G::TAILS, G::SPARSE_SEGS), "SPARSE_SEGS must be the last TAILS segments, ascending (docs/az.md 88.6)") };
        const { assert!(G::TAILS.is_empty() || (G::MAX_ROW_TOKENS != usize::MAX && G::HEAD_TOKENS > 0 && G::HEAD_TOKENS <= G::MAX_ROW_TOKENS), "a game with TAILS must set a finite MAX_ROW_TOKENS and its HEAD_TOKENS (1 + every segment's head slots, at most MAX_ROW_TOKENS)") };
        if let Some(m) = cfg.max_row_tokens {
            if m > G::MAX_ROW_TOKENS {
                return Err(format!("max_row_tokens {m} is above the game's {} (it may only lower it)", G::MAX_ROW_TOKENS));
            }
        }
        let row_limit = cfg.max_row_tokens.unwrap_or(G::MAX_ROW_TOKENS);
        if !G::TAILS.is_empty() && row_limit < G::HEAD_TOKENS {
            return Err(format!("max_row_tokens {row_limit} is below the game's head tokens {} (no row would fit)", G::HEAD_TOKENS));
        }
        let spec = G::parse_spec(&cfg.spec)?;
        let spec_json = cfg.spec.clone();
        for (g, s) in cfg.games.iter().enumerate() {
            if !(G::MIN_PLAYERS..=G::MAX_PLAYERS.min(MAX_SEATS)).contains(&s.len()) {
                return Err(format!("game {g}: {} seats ({} supports {}..{})", s.len(), G::NAME, G::MIN_PLAYERS, G::MAX_PLAYERS));
            }
            if s.iter().any(|&i| i as usize >= cfg.seats.len()) {
                return Err(format!("game {g}: bad seat index"));
            }
        }
        for s in &cfg.seats {
            match s {
                SeatCfg::Nn(n) => {
                    if n.sims == 0 || n.sims_fast == Some(0) || n.sims_minor == Some(0) {
                        return Err("network seats need sims >= 1".into());
                    }
                    if cfg.keys.get(n.key as usize).map(|k| k.1) != Some(KeyKind::Nn) {
                        return Err("network seat: bad evaluator key".into());
                    }
                    if let PolicyTarget::CompletedQ { c_visit, c_scale, prior_w } = n.policy_target {
                        PolicyTarget::parse("cq", c_visit, c_scale)?.with_prior_w(prior_w)?;
                    }
                    if !(n.view_samples.is_finite() && (0.0..=1.0).contains(&n.view_samples)) {
                        return Err(format!("view_samples {}: a share in [0, 1] (0 = off)", n.view_samples));
                    }
                    if n.root_min_visits > 0 && n.root_min_visits_max_actions < 2 {
                        return Err(format!("root_min_visits_max_actions {}: at least 2 (a root of one option is not searched)", n.root_min_visits_max_actions));
                    }
                    NnSeat::check_belief(n.belief_tilt, n.belief_clip, n.belief_mix)?;
                    if n.belief_tilt > 0.0 && G::aux_width() == 0 {
                        return Err(format!("belief_tilt {}: {} has no auxiliary targets (SearchGame::AUX) for a belief to predict", n.belief_tilt, G::NAME));
                    }
                    NnSeat::check_belief_tilts(&n.belief_tilts, G::AUX)?;
                    if n.look.is_some() && !n.belief_tilts.is_empty() {
                        return Err("belief_tilts: not built for a lookahead seat (its belief is belief_tilt's)".into());
                    }
                    n.root_search.check()?;
                    if G::ROOT_VIEW_ONLY && n.leaf_value_view != LeafView::Root {
                        // (docs/az.md 93: a hidden-information game whose searches must value other seats' leaves on
                        // the root decider's view; every seat, self-play and evaluation, lookahead included)
                        return Err(crate::dynapi::root_view_refusal(G::NAME, "a network seat with leaf_value_view 'mover'"));
                    }
                    if n.infoset_merge {
                        // (docs/search.md 3.16: an other seat's merged node is valued from the root decider's view,
                        // the same in every world of its observation - the mover's view would be one world's)
                        // (self-play too: the records, the root value, resignation and the move read the root only,
                        // whose statistics are the same kind merged or not)
                        if n.leaf_value_view != LeafView::Root {
                            return Err("infoset_merge: needs leaf_value_view 'root' (a merged node of another seat is valued from the root decider's view)".into());
                        }
                    }
                    n.p_full_rule.check(n.p_full)?;
                    if n.p_full_rule != FullRule::Random {
                        // (docs/search.md 3.21: the rule picks between the full and the fast budget)
                        if n.sims_fast.is_none() {
                            return Err("p_full_rule 'prior_uncertainty': a playout-cap seat's (sims_fast)".into());
                        }
                        if matches!(n.root_search, RootSearch::Gumbel { .. }) {
                            return Err("p_full_rule 'prior_uncertainty': not built for root_search 'gumbel' (its schedule is set before the root's evaluation)".into());
                        }
                    }
                    NnSeat::check_value_choice(n.value_choice_worlds, n.value_choice_temp)?;
                    // outcome-weighted value targets (docs/search.md 3.23): a recording self-play seat's (a setting that
                    // does nothing is an error)
                    NnSeat::check_value_q_tags(&n.value_q_tags)?;
                    if !n.value_q_tags.is_empty() && !(cfg.record && n.selfplay && n.record) {
                        return Err("value_q_tags: a recording self-play seat's setting (this seat records nothing)".into());
                    }
                    // full searches at chosen decision classes (docs/search.md 3.24): a playout-cap self-play seat's
                    NnSeat::check_full_tags(&n.full_tags)?;
                    if !n.full_tags.is_empty() && !(n.selfplay && n.sims_fast.is_some()) {
                        return Err("full_tags: a playout-cap self-play seat's setting (sims_fast; without it every search is full)".into());
                    }
                    // the escalation trigger (docs/search.md 3.25): a playout-cap self-play seat's, PUCT at the root
                    if let Some(e) = &n.escalate {
                        e.check()?;
                        if !(n.selfplay && n.sims_fast.is_some()) {
                            return Err("escalate: a playout-cap self-play seat's setting (sims_fast; without it every search is full)".into());
                        }
                        if n.root_search != RootSearch::Puct {
                            return Err("escalate: not built for the Gumbel root search (its schedule picks the root walks)".into());
                        }
                        if n.look.is_some() {
                            return Err("escalate: not built for a lookahead seat (the lookahead decides every decision)".into());
                        }
                    }
                    if n.value_choice_worlds > 0 && n.look.is_some() {
                        return Err("value_choice_worlds: not built for a lookahead seat (the lookahead decides every decision)".into());
                    }
                    if let Some(lc) = &n.look {
                        // (docs/search.md 3.9: an evaluation seat; its rows are batched like leaves)
                        lc.check()?;
                        if n.selfplay {
                            return Err("lookahead: an evaluation seat (selfplay false): it records no training samples yet".into());
                        }
                    }
                    if matches!(n.root_search, RootSearch::Gumbel { .. }) {
                        // (docs/search.md 3.7: sequential halving already visits every considered option)
                        if n.root_min_visits > 0 {
                            return Err(format!("root_min_visits {} with root_search 'gumbel': exclusive (sequential halving already gives every considered option its visits)", n.root_min_visits));
                        }
                        if cfg.record && n.selfplay && n.record && n.policy_target == PolicyTarget::Visits {
                            return Err("root_search 'gumbel' records the policy_target 'cq' (its visit counts are sequential halving's schedule, not a policy)".into());
                        }
                    }
                }
                SeatCfg::External(k) => {
                    if cfg.keys.get(*k as usize).map(|k| k.1) != Some(KeyKind::External) {
                        return Err("external seat: bad evaluator key".into());
                    }
                }
                SeatCfg::Bot(name) => {
                    if make_bot::<G>(&spec, name, 0).is_none() {
                        return Err(format!("unknown bot {name:?} for {} ({:?})", G::NAME, crate::game::bot_names::<G>()));
                    }
                }
            }
        }
        if cfg.rolling && cfg.games.is_empty() {
            return Err("rolling mode needs at least one game's seats".into());
        }
        if cfg.queue_only && !cfg.rolling {
            return Err("queue_only needs a rolling driver".into());
        }
        if cfg.aux && G::aux_width() == 0 {
            return Err(format!("aux: {} has no auxiliary targets (SearchGame::AUX)", G::NAME));
        }
        // branched games and archive starts (docs/search.md 2.11): self-play drivers that record; a
        // setting that does nothing is an error, never a silent no-op
        let selfplay_seat = cfg.seats.iter().any(|s| matches!(s, SeatCfg::Nn(n) if n.selfplay && n.record));
        if let Some(b) = &cfg.branch {
            b.check()?;
            if !cfg.record || !selfplay_seat {
                return Err("branch: a driver that records no self-play seat never branches (an evaluation, a match)".into());
            }
            if b.neartie().is_some() {
                // (the near-tie gate reads a root option's Q as a win estimate: W / N of the decider's utility, which a
                // margin term turns into something else - refused, never a silently different gate)
                if let Some(m) = cfg.seats.iter().find_map(|s| match s {
                    SeatCfg::Nn(n) if n.selfplay && n.record && n.margin_w != 0.0 => Some(n.margin_w),
                    _ => None,
                }) {
                    return Err(format!("branch rule neartie: a recording self-play seat with margin_w {m} (the gate's Q is P(win) only without a margin term)"));
                }
            }
        }
        let mut starts = Vec::new();
        if let Some(sc) = &cfg.starts {
            sc.check()?;
            if !cfg.record || !selfplay_seat {
                return Err("starts: a driver that records no self-play seat starts no archive games (an evaluation, a match)".into());
            }
            let n = cfg.games.first().map_or(2, |g| g.len());
            for (id, js) in &sc.specs {
                let s = G::parse_spec(js).map_err(|e| format!("starts: entry {id:?}: {e}"))?;
                // (each entry started once: one the game refuses - an action its replay does not offer -
                // fails here, never in the middle of a run)
                G::new_game(&s, n, 0).map_err(|e| format!("starts: entry {id:?} does not start: {e}"))?;
                starts.push(s);
            }
        }
        // self-play resignation (docs/search.md 3.14): a recording self-play seat of two-player games, every
        // resigning seat of a game the same settings (one counter per game); a setting that does nothing
        // is an error, never a silent no-op
        for s in &cfg.seats {
            if let SeatCfg::Nn(n) = s {
                NnSeat::check_resign(n.resign_t, n.resign_k, n.resign_noresign)?;
                if n.resign_t > 0.0 && !(cfg.record && n.selfplay && n.record) {
                    return Err(format!("resign_t {}: a seat that records no self-play never resigns (evaluations, matches and league opponents play their games out)", n.resign_t));
                }
            }
        }
        for (g, s) in cfg.games.iter().enumerate() {
            let rs: Vec<(f64, u32, f64)> = s
                .iter()
                .filter_map(|&i| match &cfg.seats[i as usize] {
                    SeatCfg::Nn(n) if n.resign_t > 0.0 => Some((n.resign_t, n.resign_k, n.resign_noresign)),
                    _ => None,
                })
                .collect();
            if let Some(a) = rs.first() {
                if s.len() != 2 {
                    return Err(format!("game {g}: resign_t with {} seats: two-player games only (the winner of a resignation is the one favoured seat)", s.len()));
                }
                if rs.iter().any(|b| b != a) {
                    return Err(format!("game {g}: its resigning seats' resign_t / resign_k / resign_noresign differ (one counter per game)"));
                }
            }
        }
        let conc = if cfg.rolling { cfg.concurrency.max(1) } else { cfg.concurrency.max(1).min(cfg.games.len().max(1)) };
        let groups = cfg.groups.max(1).min(conc);
        let threads = cfg.threads.max(1);
        let nkeys = cfg.keys.len();
        let mut gv = Vec::new();
        for g in 0..groups {
            let ns = (g + 1) * conc / groups - g * conc / groups;
            let nchunks = ns.min(threads * 4).max(1);
            let mut chunks = Vec::new();
            for c in 0..nchunks {
                let a = c * ns / nchunks;
                let b = (c + 1) * ns / nchunks;
                let bufs = (0..nkeys).map(|_| LeafBuf::new::<G>(cfg.sparse, row_limit)).collect();
                chunks.push(Mutex::new(Chunk { slots: (a..b).map(|_| Slot::empty()).collect(), bufs, results: Vec::new(), samples: Vec::new(), parked: Vec::new() }));
            }
            gv.push(Group {
                chunks,
                remaining: AtomicUsize::new(0),
                asm: Mutex::new(None),
                fill_remaining: AtomicUsize::new(0),
                evals: RwLock::new((0..nkeys).map(|_| None).collect()),
                out: Mutex::new(None),
                bases: Mutex::new(vec![Vec::new(); nkeys]),
            });
        }
        let rolling = cfg.rolling;
        let net = cfg.net;
        let cfg = DriverCfg { threads, groups, ..cfg };
        let sh = Arc::new(Shared {
            cfg,
            spec: Mutex::new(Arc::new(spec)),
            starts,
            groups: gv,
            queue: Mutex::new(VecDeque::new()),
            queue_cv: Condvar::new(),
            done: Mutex::new(vec![false; groups]),
            done_cv: Condvar::new(),
            error: Mutex::new(None),
            failed: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            counters: Counters::default(),
            epoch: AtomicU32::new(0),
            net: AtomicU32::new(net),
            trace: AtomicBool::new(false),
            sample_rows: AtomicBool::new(true),
            game_log: AtomicBool::new(false),
            spec_json: Mutex::new(Arc::new(spec_json)),
            row_specs: Mutex::new(Arc::new(Vec::new())),
            failures: Mutex::new(Vec::new()),
        });
        let mut workers = Vec::new();
        for k in 0..threads {
            let sh2 = sh.clone();
            let h = std::thread::Builder::new().name(format!("zero-search-{k}")).spawn(move || worker(sh2)).map_err(|e| format!("spawn: {e}"))?;
            workers.push(h);
        }
        let mut d = Driver {
            sh,
            workers,
            gstate: vec![GState::Idle; groups],
            cursor: 0,
            ready: VecDeque::new(),
            outstanding: HashMap::new(),
            next_bid: 0,
            next_gid: 0,
            resumed: false,
            results: Vec::new(),
            samples: Vec::new(),
            wait_ns: 0,
            batches: 0,
            t0: Instant::now(),
            finished_games: 0,
            phase_games: 0,
            quota: 0,
            dropped_leaves: 0,
            emitted: 0,
            parked: HashMap::new(),
            parked_bytes: 0,
            deferred_out: Vec::new(),
            deferred: 0,
            resolved: 0,
            queue: VecDeque::new(),
            gslots: Vec::new(),
            gbusy: vec![0; groups],
            cbusy: Vec::new(),
        };
        d.cbusy = d.sh.groups.iter().map(|grp| vec![0; grp.chunks.len()]).collect();
        d.gslots = d.sh.groups.iter().map(|grp| grp.chunks.iter().map(|c| lock(c).slots.len()).sum()).collect();
        for g in 0..groups {
            if rolling {
                d.gstate[g] = GState::Paused;
            } else {
                d.dispatch(g);
            }
        }
        Ok(d)
    }

    pub fn cfg(&self) -> &DriverCfg {
        &self.sh.cfg
    }

    fn pausing(&self) -> bool {
        self.sh.cfg.rolling && self.phase_games >= self.quota
    }

    fn dispatch(&mut self, g: usize) {
        let grp = &self.sh.groups[g];
        let n_games = if self.sh.cfg.rolling { u32::MAX } else { self.sh.cfg.games.len() as u32 };
        let queue_only = self.sh.cfg.queue_only;
        // queue_only: this group's share of the queued setups (`queue_share`), so that the groups'
        // batches pipeline; any other driver fills every free slot
        let mut take = if queue_only { self.queue_share(g) } else { usize::MAX };
        let mut busy = false;
        let mut nbusy = 0;
        for (c, ch) in grp.chunks.iter().enumerate() {
            let mut ch = lock(ch);
            let mut cb = 0;
            for s in ch.slots.iter_mut() {
                if s.game.is_none() && s.start.is_none() && self.next_gid < n_games && !(queue_only && (self.queue.is_empty() || take == 0)) {
                    s.start = Some(self.next_gid);
                    s.setup = self.queue.pop_front();
                    self.next_gid += 1;
                    take = take.saturating_sub(1);
                }
                let b = s.game.is_some() || s.start.is_some();
                busy |= b;
                cb += b as usize;
            }
            self.cbusy[g][c] = cb;
            nbusy += cb;
        }
        self.gbusy[g] = nbusy;
        if !busy {
            self.gstate[g] = GState::Idle;
            return;
        }
        self.gstate[g] = GState::Working;
        lock(&self.sh.done)[g] = false;
        grp.remaining.store(grp.chunks.len(), Ordering::SeqCst);
        let mut q = lock(&self.sh.queue);
        for c in 0..grp.chunks.len() {
            q.push_back((g as u32, c as u32));
        }
        drop(q);
        self.sh.queue_cv.notify_all();
    }

    /// How many queued setups group `g` starts now (a `queue_only` driver): its share of every
    /// game in flight or queued (the groups' games as of their last dispatch), but never fewer than
    /// the queue holds beyond the other groups' free slots - so the groups stay balanced (each has
    /// games to search while the caller evaluates another's batch) and no free slot idles while
    /// the others are full. Without it the first group re-dispatched took the whole queue: an
    /// evaluation's 384 matches started 383 / 1, one group's search and inference in turn.
    fn queue_share(&self, g: usize) -> usize {
        let grp = &self.sh.groups[g];
        let mut busy = 0;
        for ch in &grp.chunks {
            busy += lock(ch).slots.iter().filter(|s| s.game.is_some() || s.start.is_some()).count();
        }
        let ng = self.gstate.len();
        let others_busy: usize = (0..ng).filter(|&h| h != g).map(|h| self.gbusy[h]).sum();
        let others_room: usize = (0..ng).filter(|&h| h != g).map(|h| self.gslots[h].saturating_sub(self.gbusy[h])).sum();
        let q = self.queue.len();
        let target = (others_busy + busy + q).div_ceil(ng);
        target.saturating_sub(busy).max(q.saturating_sub(others_room))
    }

    fn check_error(&self) -> Result<(), String> {
        match &*lock(&self.sh.error) {
            Some(e) => Err(e.clone()),
            None => Ok(()),
        }
    }

    /// Rolling mode: end the current phase now (as if its quota had been reached).
    pub fn end_phase(&mut self) {
        if self.sh.cfg.rolling {
            self.quota = self.phase_games;
        }
    }

    /// Every game finished (or resolved) and every batch answered (never for a rolling driver).
    pub fn finished(&self) -> bool {
        self.ready.is_empty() && self.outstanding.is_empty() && self.gstate.iter().all(|s| *s == GState::Idle) && self.parked.is_empty()
    }

    /// Rolling mode: the phase ended (or none began).
    pub fn paused(&self) -> bool {
        self.sh.cfg.rolling && self.ready.is_empty() && self.outstanding.is_empty() && self.gstate.iter().all(|s| matches!(s, GState::Paused | GState::Idle))
    }

    /// Rolling mode: play until `quota` more games have finished; `net` = the network id of
    /// the searches from now on (another id restarts every search in progress).
    pub fn resume(&mut self, quota: u64, net: u32) -> Result<(), String> {
        self.check_error()?;
        if !self.sh.cfg.rolling {
            return Err("resume: not a rolling driver".into());
        }
        if !self.paused() {
            return Err("resume: the current phase has not ended (take and answer its batches until next_batch returns None)".into());
        }
        if quota == 0 {
            return Err("resume: quota must be >= 1".into());
        }
        self.quota = quota;
        self.phase_games = 0;
        self.resumed = true;
        if self.sh.net.swap(net, Ordering::SeqCst) != net {
            self.sh.epoch.fetch_add(1, Ordering::SeqCst);
        }
        for g in 0..self.gstate.len() {
            self.dispatch(g);
        }
        Ok(())
    }

    /// A rolling driver's first game id (before its first `resume`; default 0): its games are `gid`,
    /// `gid + 1`, ... - each game's random streams derive from (seed, gid) as ever, so a block of game
    /// ids played by one driver plays exactly those games of a driver started at 0 (a native worker's
    /// job of games `gid_base..`, zero-farm; docs/search.md 2.16). Nothing changes when never called.
    pub fn set_first_gid(&mut self, gid: u32) -> Result<(), String> {
        if !self.sh.cfg.rolling {
            return Err("set_first_gid: a rolling driver's (a fixed table's games are 0..games)".into());
        }
        if self.resumed {
            return Err("set_first_gid: before the first resume (games have started)".into());
        }
        self.next_gid = gid;
        Ok(())
    }

    /// Trace every game (docs/search.md 2.17, zero-farm's self-play records): each finished game's result row
    /// carries its seed, its real moves (single-option steps and external answers included) and the game's
    /// setup record (`GameResult::trace`), and each training record the moves played before its decision
    /// (`Record::step`) - what `record::replay` rebuilds the rows from. A rolling driver's, before its first
    /// resume. Not with
    /// branched games or archive starts (their games don't start from a seed alone) nor deferred results
    /// (a parked game's trace: not kept). Never called: nothing changes.
    pub fn set_trace(&mut self, on: bool) -> Result<(), String> {
        if !self.sh.cfg.rolling {
            return Err("set_trace: a rolling driver's (a fixed table's games start with the driver)".into());
        }
        if self.resumed {
            return Err("set_trace: before the first resume (games have started)".into());
        }
        // (a branch game's trace starts with its game's moves to the branch point: replayable from the seed, its
        // record's `branch` block says where it leaves its game; an archive start's game is not its seed's)
        if on && self.sh.cfg.starts.is_some() {
            return Err("set_trace: archive starts are not replayable from a seed (docs/search.md 2.17)".into());
        }
        self.sh.trace.store(on, Ordering::SeqCst);
        Ok(())
    }

    /// Samples without their rows (docs/search.md 2.22): with `on` false, the samples of every game that finishes
    /// come out (`take_samples`) with `x` and `aux` empty - everything else of a `Record` as before (its decider,
    /// options, policy, z / q / sc, network, step, tail and overrides). For a driver whose samples only become game
    /// records (`record::game_json` reads no row: the reader replays the rows from the record): a finished game's
    /// rows are then never made dense (MTG Zero: 220 KB a row, ~200 MB a finished best-of-three). Before the first
    /// resume. Nothing about the games, their results or their traces changes. Never called (or `true`): nothing
    /// changes.
    pub fn set_sample_rows(&mut self, on: bool) -> Result<(), String> {
        if self.resumed {
            return Err("set_sample_rows: before the first resume (games have started)".into());
        }
        self.sh.sample_rows.store(on, Ordering::SeqCst);
        Ok(())
    }

    /// Whether samples come out with their rows (`set_sample_rows`; true by default).
    pub fn sample_rows(&self) -> bool {
        self.sh.sample_rows.load(Ordering::SeqCst)
    }

    /// Log every game (docs/search.md 2.20, MTG Zero's game database): each game that finishes from now on carries
    /// its seed, every real move, its setup record, its spec and its samples' networks (`GameResult::log`) - read from
    /// the real moves the driver keeps for every game anyway (its failure log), so nothing about the games, their
    /// search or their samples changes, and it may be turned on or off at any time. Not with branched games or archive
    /// starts (a branch's moves begin at its branch point). Never called: nothing changes.
    pub fn set_game_log(&mut self, on: bool) -> Result<(), String> {
        if on && self.sh.cfg.starts.is_some() {
            return Err("set_game_log: archive starts are not replayable from a seed (docs/search.md 2.20)".into());
        }
        self.sh.game_log.store(on, Ordering::SeqCst);
        Ok(())
    }

    /// The next batch, or None when every game has finished (rolling: the phase ended).
    /// `block = false`: None also when the next batch is not ready yet.
    pub fn next_batch(&mut self, block: bool) -> Result<Option<Batch>, String> {
        loop {
            self.check_error()?;
            if let Some(b) = self.ready.pop_front() {
                let brows: Vec<u32> = b.extra.iter().enumerate().filter(|(_, &e)| e == ROW_BELIEF).map(|(r, _)| r as u32).collect();
                self.outstanding.insert(b.id, (b.group, b.key, b.b, b.opt_off.clone(), brows));
                self.batches += 1;
                return Ok(Some(b));
            }
            if self.gstate.iter().all(|s| matches!(s, GState::Idle | GState::Paused)) {
                return Ok(None);
            }
            let ng = self.gstate.len();
            let order: Vec<usize> = (0..ng).map(|k| (self.cursor + k) % ng).filter(|&g| self.gstate[g] == GState::Working).collect();
            if order.is_empty() {
                if !block {
                    return Ok(None);
                }
                return Err("submit the outstanding batches before asking for more".into());
            }
            // the group served next: the next one in round-robin order (a run reproducible from
            // its seed); a queue_only driver serves the first of its working groups that is ready,
            // so a game whose step takes long (an engine's slow path) holds up its own group only,
            // never every game of the driver (docs/search.md 2.3)
            let any = self.sh.cfg.queue_only;
            let t = Instant::now();
            let g = {
                let failed = || self.sh.failed.load(Ordering::SeqCst);
                let mut done = lock(&self.sh.done);
                loop {
                    let ready = if any { order.iter().copied().find(|&g| done[g]) } else { Some(order[0]).filter(|&g| done[g]) };
                    if let Some(g) = ready {
                        break g;
                    }
                    if failed() {
                        break order[0];
                    }
                    if !block {
                        return Ok(None);
                    }
                    done = self.sh.done_cv.wait(done).unwrap_or_else(PoisonError::into_inner);
                }
            };
            self.wait_ns += t.elapsed().as_nanos() as u64;
            self.check_error()?;
            let out = lock(&self.sh.groups[g].out).take().unwrap_or_default();
            let nfin = out.results.len() as u64;
            self.finished_games += nfin;
            self.phase_games += nfin;
            self.results.extend(out.results);
            self.samples.extend(out.samples);
            for mut p in out.parked {
                self.deferred += 1;
                self.parked_bytes += p.bytes;
                self.deferred_out.push((p.gid, std::mem::take(&mut p.payload)));
                self.parked.insert(p.gid, p);
            }
            self.cursor = (g + 1) % ng;
            if self.pausing() {
                // the phase is over: this group's leaves are not evaluated (nothing was backed
                // up yet, the next phase walks again)
                for b in &out.batches {
                    // (leaves: a leaf's extra rows are not leaves of their own)
                    self.dropped_leaves += if b.external { b.b } else { b.extra.iter().filter(|&&e| e == ROW_LEAF).count() } as u64;
                }
                if !out.batches.is_empty() {
                    for ch in &self.sh.groups[g].chunks {
                        for s in lock(ch).slots.iter_mut() {
                            // (a lookahead's unanswered round: its decision is looked at again)
                            if matches!(s.pending, Some(Pending::Look { .. })) {
                                s.look = None;
                            }
                            s.pending = None;
                        }
                    }
                }
                self.gstate[g] = GState::Paused;
                continue;
            }
            if out.batches.is_empty() {
                self.dispatch(g);
                continue;
            }
            self.gstate[g] = GState::Outstanding(out.batches.len());
            for mut b in out.batches {
                b.id = self.next_bid;
                self.next_bid += 1;
                self.ready.push_back(b);
            }
        }
    }

    fn answered(&mut self, g: usize) -> Result<(), String> {
        match self.gstate[g] {
            GState::Outstanding(1) if self.pausing() => self.gstate[g] = GState::Paused,
            GState::Outstanding(1) => self.dispatch(g),
            GState::Outstanding(k) => self.gstate[g] = GState::Outstanding(k - 1),
            s => return Err(format!("internal: group {g} in state {s:?} got an answer")),
        }
        Ok(())
    }

    /// Network evaluation of batch `id`: priors [options], value / margin [B * MAX_SEATS]
    /// (relative to the decider: column j = seat (player + j) % n_players). A batch with root
    /// belief rows needs `submit_aux`.
    pub fn submit(&mut self, id: u64, priors: &[f32], value: &[f32], margin: &[f32]) -> Result<(), String> {
        self.submit_aux(id, priors, value, margin, &[])
    }

    /// `submit` with the auxiliary outputs of the batch's root belief rows (`ROW_BELIEF`,
    /// docs/search.md 3.8): `aux` = [belief rows x aux_width()] in row order, the network's
    /// predictions of the game's `AUX` targets for those rows (empty when the batch has none). A
    /// batch with belief rows and no (or a wrongly sized) `aux` is an error: an evaluator that
    /// cannot compute the belief never leaves the search dealing uniformly in silence.
    pub fn submit_aux(&mut self, id: u64, priors: &[f32], value: &[f32], margin: &[f32], aux: &[f32]) -> Result<(), String> {
        let Some((g, key, b, opt_off, brows)) = self.outstanding.get(&id).map(|o| (o.0, o.1, o.2, &o.3, &o.4)) else {
            return Err(format!("unknown or already answered batch id {id}"));
        };
        let w = G::aux_width();
        if aux.len() != brows.len() * w {
            return Err(if brows.is_empty() {
                format!("batch {id} has no root belief rows: {} auxiliary values given", aux.len())
            } else {
                format!(
                    "batch {id} has {} root belief rows (ROW_BELIEF: a seat's belief_tilt > 0): its evaluator must answer their auxiliary outputs ({} x {w} values, got {}; a network without the auxiliary head cannot serve belief_tilt)",
                    brows.len(),
                    brows.len(),
                    aux.len()
                )
            });
        }
        if let Some(x) = aux.iter().find(|x| !x.is_finite() || **x < 0.0) {
            return Err(format!("batch {id}: a root belief row's auxiliary output {x} (predictions are finite and >= 0)"));
        }
        let mut aux_row = Vec::new();
        if !brows.is_empty() {
            aux_row = vec![NO_AUX; b];
            for (k, &r) in brows.iter().enumerate() {
                aux_row[r as usize] = k as u32;
            }
        }
        if self.sh.cfg.keys[key as usize].1 != KeyKind::Nn {
            return Err(format!("batch {id} is an external batch: use submit_external"));
        }
        let nopt = *opt_off.last().unwrap_or(&0) as usize;
        if priors.len() != nopt || value.len() != b * MAX_SEATS || margin.len() != b * MAX_SEATS {
            return Err(format!("evaluation shapes: priors {} (want {nopt}), value {} / margin {} (want {})", priors.len(), value.len(), margin.len(), b * MAX_SEATS));
        }
        let (_, _, _, opt_off, _) = self.outstanding.remove(&id).unwrap();
        let grp = &self.sh.groups[g];
        let bases = std::mem::take(&mut lock(&grp.bases)[key as usize]);
        write(&grp.evals)[key as usize] = Some(Eval::Nn { opt_off, priors: priors.to_vec(), value: value.to_vec(), margin: margin.to_vec(), bases, aux: aux.to_vec(), aux_row });
        self.answered(g)
    }

    /// Answers of external batch `id`: one payload per request, in order.
    pub fn submit_external(&mut self, id: u64, payloads: Vec<String>) -> Result<(), String> {
        let Some((g, key, b)) = self.outstanding.get(&id).map(|o| (o.0, o.1, o.2)) else {
            return Err(format!("unknown or already answered batch id {id}"));
        };
        if self.sh.cfg.keys[key as usize].1 != KeyKind::External {
            return Err(format!("batch {id} is a network batch: use submit"));
        }
        if payloads.len() != b {
            return Err(format!("external answers: {} payloads for {b} requests", payloads.len()));
        }
        self.outstanding.remove(&id);
        let grp = &self.sh.groups[g];
        let bases = std::mem::take(&mut lock(&grp.bases)[key as usize]);
        write(&grp.evals)[key as usize] = Some(Eval::Ext { payloads, bases });
        self.answered(g)
    }

    pub fn take_results(&mut self) -> Vec<GameResult> {
        std::mem::take(&mut self.results)
    }

    /// Games parked at a deferred terminal since the last call: (gid, `deferred_payload()`).
    pub fn take_deferred(&mut self) -> Vec<(u32, String)> {
        std::mem::take(&mut self.deferred_out)
    }

    /// Games parked at a deferred terminal, waiting for `resolve`.
    pub fn pending(&self) -> usize {
        self.parked.len()
    }

    /// A parked game (tests, analysis).
    pub fn parked_game(&self, gid: u32) -> Option<&G> {
        self.parked.get(&gid).map(|p| &p.game)
    }

    /// The outcome of parked game `gid` (`SearchGame::resolve(results)`, JSON): its result row
    /// and training samples are emitted as a finished game's, and it counts toward the rolling
    /// quota. An unknown game, a result the game refuses or a game still deferred afterwards is
    /// an error (the game stays parked when it refused the result).
    pub fn resolve(&mut self, gid: u32, results: &str) -> Result<(), String> {
        self.check_error()?;
        let seed = self.sh.cfg.seed;
        let Some(mut p) = self.parked.remove(&gid) else {
            return Err(format!("resolve: game {gid} is not waiting for a deferred result ({} parked)", self.parked.len()));
        };
        let short = |s: &str| if s.len() > 300 { format!("{}...", &s[..s.char_indices().nth(300).map_or(s.len(), |(i, _)| i)]) } else { s.to_string() };
        match catch_unwind(AssertUnwindSafe(|| p.game.resolve(results))) {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                let msg = format!("game {gid} (driver seed {seed}): resolve refused {}: {e}", short(results));
                self.parked.insert(gid, p);
                return Err(msg);
            }
            Err(pn) => {
                self.parked_bytes -= p.bytes;
                return Err(format!("game {gid} (driver seed {seed}): resolve panicked: {}", worker::panic_msg(pn)));
            }
        }
        self.parked_bytes -= p.bytes;
        if p.game.deferred() || p.game.to_move().is_some() {
            return Err(format!("game {gid} (driver seed {seed}): still deferred (or not over) after resolve({})", short(results)));
        }
        let done = worker::Done { gid, tag: p.tag.take(), n: p.n, steps: p.steps, decisions: p.decisions, ext_moves: p.ext_moves, moves: Vec::new(), branch: None, start: p.start, resign: None, trace: None, abort: None, log: None, neartie: None, outcome: None };
        let records: Vec<Held> = p.records.into_iter().map(|r| Held::pack(r.unpark())).collect();
        let cfg = &self.sh.cfg;
        let mut samples = Vec::new();
        let row = catch_unwind(AssertUnwindSafe(|| worker::emit(cfg.record, self.sh.sample_rows.load(Ordering::Relaxed), &p.game, true, done, records, p.rq, &p.rv, &p.esc, &mut samples)))
            .map_err(|pn| format!("game {gid} (driver seed {seed}): its outcome after resolve panicked: {}", worker::panic_msg(pn)))?;
        self.results.push(row);
        self.samples.append(&mut samples);
        self.finished_games += 1;
        self.phase_games += 1;
        self.resolved += 1;
        Ok(())
    }

    /// Rolling mode, between phases (`paused`): the games the driver starts from now on - every
    /// game a slot starts, its archive starts and queued setups aside - play `spec` (JSON, the
    /// game's `parse_spec`; an error here, the spec of before kept) instead of the driver's; games
    /// in flight keep theirs (docs/search.md 2.13). The bots of the driver's seats must exist for
    /// it. Not a rolling driver, or a phase running: an error.
    pub fn set_spec(&mut self, spec: &str) -> Result<(), String> {
        self.check_error()?;
        if !self.sh.cfg.rolling {
            return Err("set_spec: not a rolling driver (a phase's driver is made with its spec)".into());
        }
        if !self.paused() {
            return Err("set_spec: the current phase has not ended".into());
        }
        let s = G::parse_spec(spec).map_err(|e| format!("set_spec: {e}"))?;
        for seat in &self.sh.cfg.seats {
            if let SeatCfg::Bot(name) = seat {
                if make_bot::<G>(&s, name, 0).is_none() {
                    return Err(format!("set_spec: unknown bot {name:?} for {} with this spec", G::NAME));
                }
            }
        }
        *lock(&self.sh.spec) = Arc::new(s);
        *lock(&self.sh.spec_json) = Arc::new(spec.to_string());
        Ok(())
    }

    /// Rolling mode, between phases (`paused`): the games the driver starts from now on play their seat-table row's
    /// spec (docs/search.md 2.24) - game gid, whose seats are `DriverCfg::games[gid % len]`, plays `specs[gid % len]`
    /// (JSON, the game's `parse_spec`), so a spec can follow which seat plays which role (a league whose opponent
    /// changes seats). One spec per row, in the table's order; a queued setup's spec still comes first; games in flight
    /// keep theirs. An empty list: the driver's one spec again (`set_spec`'s). An error keeps the specs of before: not
    /// a rolling driver, a phase running, another number of specs, one that does not parse, a bot it does not know,
    /// branched games or archive starts (each names its games' specs itself).
    pub fn set_row_specs(&mut self, specs: &[String]) -> Result<(), String> {
        self.check_error()?;
        if !self.sh.cfg.rolling {
            return Err("set_row_specs: not a rolling driver".into());
        }
        if !self.paused() {
            return Err("set_row_specs: the current phase has not ended".into());
        }
        if self.sh.cfg.branch.is_some() || self.sh.cfg.starts.is_some() {
            return Err("set_row_specs: not with branched games or archive starts".into());
        }
        if !specs.is_empty() && specs.len() != self.sh.cfg.games.len() {
            return Err(format!("set_row_specs: {} specs for a seat table of {} rows", specs.len(), self.sh.cfg.games.len()));
        }
        let mut out = Vec::with_capacity(specs.len());
        for (i, js) in specs.iter().enumerate() {
            let s = G::parse_spec(js).map_err(|e| format!("set_row_specs: row {i}: {e}"))?;
            for &k in &self.sh.cfg.games[i] {
                if let SeatCfg::Bot(name) = &self.sh.cfg.seats[k as usize] {
                    if make_bot::<G>(&s, name, 0).is_none() {
                        return Err(format!("set_row_specs: row {i}: unknown bot {name:?} for {} with this spec", G::NAME));
                    }
                }
            }
            out.push((s, Arc::new(js.clone())));
        }
        *lock(&self.sh.row_specs) = Arc::new(out);
        Ok(())
    }

    /// Queue a game setup: the next game a free slot starts uses `spec` (JSON, the game's
    /// `parse_spec`; an error here) instead of the driver's, and its result row carries `tag`.
    /// Idle groups (a `queue_only` driver whose queue ran dry) start again unless the phase
    /// ended.
    pub fn enqueue(&mut self, tag: &str, spec: &str) -> Result<(), String> {
        self.check_error()?;
        let s = G::parse_spec(spec).map_err(|e| format!("enqueue {tag:?}: {e}"))?;
        self.queue.push_back(Setup { tag: tag.to_string(), spec: s, json: Arc::new(spec.to_string()) });
        if !self.pausing() {
            for g in 0..self.gstate.len() {
                if self.gstate[g] == GState::Idle {
                    self.dispatch(g);
                }
            }
        }
        Ok(())
    }

    /// Setups queued and not started yet.
    pub fn queued(&self) -> usize {
        self.queue.len()
    }

    /// Drop every queued setup not started yet -> how many (docs/search.md 2.16: a native worker's eval job
    /// asked to finish starts no new game; the games in flight play on). Nothing else changes.
    pub fn clear_queue(&mut self) -> usize {
        let n = self.queue.len();
        self.queue.clear();
        n
    }

    pub fn take_samples(&mut self) -> Vec<Record> {
        self.emitted += self.samples.len() as u64;
        std::mem::take(&mut self.samples)
    }

    pub fn stats(&self) -> DriverStats {
        let c = &self.sh.counters;
        DriverStats {
            sims: c.sims.load(Ordering::Relaxed),
            leaves: c.leaves.load(Ordering::Relaxed),
            ext_requests: c.ext_requests.load(Ordering::Relaxed),
            batches: self.batches,
            busy_s: c.busy_ns.load(Ordering::Relaxed) as f64 * 1e-9,
            assemble_s: c.assemble_ns.load(Ordering::Relaxed) as f64 * 1e-9,
            wait_s: self.wait_ns as f64 * 1e-9,
            wall_s: self.t0.elapsed().as_secs_f64(),
            threads: self.sh.cfg.threads,
            groups: self.sh.cfg.groups,
            games_started: self.next_gid as u64,
            games_finished: self.finished_games,
            phase_games: self.phase_games,
            quota: self.quota,
            dropped_leaves: self.dropped_leaves,
            restart_sims: c.restart_sims.load(Ordering::Relaxed),
            restarts: c.restarts.load(Ordering::Relaxed),
            recorded: c.recorded.load(Ordering::Relaxed),
            minor: c.minor.load(Ordering::Relaxed),
            view_rows: c.view_rows.load(Ordering::Relaxed),
            view_recorded: c.view_recorded.load(Ordering::Relaxed),
            belief_rows: c.belief_rows.load(Ordering::Relaxed),
            cache_hits: c.cache_hits.load(Ordering::Relaxed),
            cache_leaves: c.cache_leaves.load(Ordering::Relaxed),
            cache_partial: c.cache_partial.load(Ordering::Relaxed),
            cache_clears: c.cache_clears.load(Ordering::Relaxed),
            merge_links: c.merge_links.load(Ordering::Relaxed),
            merge_merged: c.merge_merged.load(Ordering::Relaxed),
            merge_aliases: c.merge_aliases.load(Ordering::Relaxed),
            merge_growths: c.merge_growths.load(Ordering::Relaxed),
            merge_shared: c.merge_shared.load(Ordering::Relaxed),
            emitted: self.emitted,
            epoch: self.sh.epoch.load(Ordering::Relaxed),
            net: self.sh.net.load(Ordering::Relaxed),
            parked: self.parked.len() as u64,
            parked_bytes: self.parked_bytes,
            deferred: self.deferred,
            resolved: self.resolved,
            queued: self.queue.len() as u64,
            step_max_s: c.step_max_ns.load(Ordering::Relaxed) as f64 * 1e-9,
            step_max_gid: c.step_max_gid.load(Ordering::Relaxed),
            slow_steps: c.slow_steps.load(Ordering::Relaxed),
            look: lock(&c.look).clone(),
            branches: c.branches.load(Ordering::Relaxed),
            dev_moves: c.dev_moves.load(Ordering::Relaxed),
            starts: c.starts.load(Ordering::Relaxed),
            neartie_seen: c.neartie_seen.load(Ordering::Relaxed),
            merges: c.merges.load(Ordering::Relaxed),
            merge_decisions: c.merge_decisions.load(Ordering::Relaxed),
            value_choices: c.value_choices.load(Ordering::Relaxed),
            value_choice_rows: c.value_choice_rows.load(Ordering::Relaxed),
            teacher_decisions: c.teacher_decisions.load(Ordering::Relaxed),
            value_only_decisions: c.value_only_decisions.load(Ordering::Relaxed),
            tail_rows: c.tail_rows.load(Ordering::Relaxed),
            tail_tokens: c.tail_tokens.load(Ordering::Relaxed),
            tail_max: c.tail_max.load(Ordering::Relaxed),
            aborted_row_tokens: c.aborted_row_tokens.load(Ordering::Relaxed),
            game_panics: c.game_panics.load(Ordering::Relaxed),
            cap_decisions: c.cap_decisions.load(Ordering::Relaxed),
            cap_full: c.cap_full.load(Ordering::Relaxed),
            cap_sims: c.cap_sims.load(Ordering::Relaxed),
            cap_g_e6: c.cap_g_e6.load(Ordering::Relaxed),
            cap_f_e6: c.cap_f_e6.load(Ordering::Relaxed),
            cap_changed: c.cap_changed.load(Ordering::Relaxed),
            cap_targets: c.cap_targets.load(Ordering::Relaxed),
            cap_forced: c.cap_forced.load(Ordering::Relaxed),
            esc_checked: c.esc_checked.load(Ordering::Relaxed),
            esc_triggered: c.esc_triggered.load(Ordering::Relaxed),
            esc_walks: c.esc_walks.load(Ordering::Relaxed),
            esc_dropped_sims: c.esc_dropped_sims.load(Ordering::Relaxed),
            esc_tags: lock(&c.esc_tags).iter().map(|(&t, &(a, b))| (t, a, b)).collect(),
        }
    }

    /// The games dropped after a panic since the last call (docs/search.md 2.18), oldest first: what replays each one
    /// up to its panic (`GameFailure::to_json`). Their result rows came out of `take_results` as aborted rows (reason
    /// `"panic"`, no samples).
    pub fn take_failures(&mut self) -> Vec<GameFailure> {
        std::mem::take(&mut *lock(&self.sh.failures))
    }

    /// The games in progress. Never waits for a search thread: a chunk being searched right now
    /// counts its games as of its group's last dispatch and is left out of the other fields (a
    /// game whose step takes minutes must not hold the caller - and with it Python's GIL - that
    /// long).
    pub fn in_flight(&self) -> InFlight {
        let mut r = InFlight::default();
        let mut oldest = u64::MAX;
        for (g, grp) in self.sh.groups.iter().enumerate() {
            for (c, ch) in grp.chunks.iter().enumerate() {
                let ch = match ch.try_lock() {
                    Ok(ch) => ch,
                    Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
                    Err(std::sync::TryLockError::WouldBlock) => {
                        r.games += self.cbusy[g][c] as u64;
                        continue;
                    }
                };
                for s in &ch.slots {
                    let Some(game) = s.game.as_ref() else { continue };
                    r.games += 1;
                    oldest = oldest.min(s.gid as u64);
                    r.max_steps = r.max_steps.max(s.steps);
                    r.max_rounds = r.max_rounds.max(game.rounds());
                }
            }
        }
        if r.games > 0 {
            r.oldest_age_games = (self.next_gid as u64).saturating_sub(oldest);
        }
        r
    }
}

impl<G: SearchGame> Drop for Driver<G> {
    fn drop(&mut self) {
        self.sh.stop.store(true, Ordering::SeqCst);
        self.sh.queue_cv.notify_all();
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

/// Training sample arrays (docs/search.md 2.4) of `records`.
pub struct SampleArrays {
    pub n: usize,
    pub f: usize,
    pub x: Vec<f32>,
    pub player: Vec<i32>,
    pub n_players: Vec<i32>,
    pub opt_off: Vec<i64>,
    pub opt_action: Vec<i32>,
    pub pi: Vec<f32>,
    pub z: Vec<f32>,
    pub q: Vec<f32>,
    pub sc: Vec<f32>,
    pub net: Vec<u32>,
    /// Auxiliary targets [n * aw] (`DriverCfg::aux`; aw = 0: none recorded).
    pub aw: usize,
    pub aux: Vec<f32>,
    /// Variable-length rows (docs/search.md 2.15): `tails` - the game declares `TAILS`, so the `t_*` arrays are
    /// present (`t_off` n + 1 entries); `pointers` - `OPTION_POINTERS`, so the `ov_*` arrays are. Else all empty.
    pub tails: bool,
    pub pointers: bool,
    pub t_off: Vec<i64>,
    pub t_seg: Vec<u16>,
    pub t_slot: Vec<u32>,
    pub t_val: Vec<f32>,
    pub ov_off: Vec<i64>,
    pub ov_opt: Vec<i32>,
    pub ov_tok: Vec<i64>,
    /// Prefix segments (docs/az.md 88; `sample_arrays_prefix` with a game's `PREFIX_SEGS`, else empty): the `t_*`
    /// arrays hold each row's other tokens, and row r's segment-k prefix tokens are its runs `pr_off[r * K + k]` ..
    /// `pr_off[r * K + k + 1]` (`pr_start`: the first token's index in store `p_store[r]`'s (-1: none) list k,
    /// `pr_len` the tokens) - `tail::prefix_arrays`' arrays, the stores local to these rows.
    pub p_segs: Vec<u16>,
    pub p_store: Vec<i32>,
    pub pr_off: Vec<i64>,
    pub pr_start: Vec<u32>,
    pub pr_len: Vec<u32>,
    pub ps_off: Vec<i64>,
    pub ps_slot: Vec<u32>,
    pub ps_nz: Vec<i64>,
    pub ps_col: Vec<u16>,
    pub ps_val: Vec<f32>,
}

/// `sample_arrays_rows` of a game without tails or pointer overrides; a record with either is refused (a panic:
/// they would be dropped).
pub fn sample_arrays(recs: &[Record], f: usize) -> SampleArrays {
    sample_arrays_rows(recs, f, false, false)
}

/// Training sample arrays of `records` of a game with tails (`tails`: the `t_*` arrays, `t_off` n + 1 entries even
/// if every tail is empty) and / or pointer overrides (`pointers`: the `ov_*` arrays; docs/search.md 2.15). A
/// record carrying what its flag leaves out is refused (a panic: never a silent drop). A record's prefix tokens
/// (docs/az.md 88) are in its `t_*` tokens here (the full rows: `sample_arrays_prefix` keeps them apart).
pub fn sample_arrays_rows(recs: &[Record], f: usize, tails: bool, pointers: bool) -> SampleArrays {
    sample_arrays_prefix(recs, f, tails, pointers, &[])
}

/// `sample_arrays_rows` with the prefix segments `pre` (a game's `SearchGame::PREFIX_SEGS`, docs/az.md 88) apart:
/// the `p_*` / `ps_*` arrays (`SampleArrays::p_segs` = `pre`). Empty `pre`: every row's full tail in `t_*`.
pub fn sample_arrays_prefix(recs: &[Record], f: usize, tails: bool, pointers: bool, pre: &[u16]) -> SampleArrays {
    let n = recs.len();
    let aw = recs.first().map_or(0, |r| r.aux.len());
    let mut s = SampleArrays {
        n,
        f,
        x: Vec::with_capacity(n * f),
        player: Vec::with_capacity(n),
        n_players: Vec::with_capacity(n),
        opt_off: vec![0],
        opt_action: Vec::new(),
        pi: Vec::new(),
        z: Vec::with_capacity(n * MAX_SEATS),
        q: Vec::with_capacity(n * MAX_SEATS),
        sc: Vec::with_capacity(n * MAX_SEATS),
        net: Vec::with_capacity(n),
        aw,
        aux: Vec::with_capacity(n * aw),
        tails,
        pointers,
        t_off: Vec::new(),
        t_seg: Vec::new(),
        t_slot: Vec::new(),
        t_val: Vec::new(),
        ov_off: Vec::new(),
        ov_opt: Vec::new(),
        ov_tok: Vec::new(),
        p_segs: Vec::new(),
        p_store: Vec::new(),
        pr_off: Vec::new(),
        pr_start: Vec::new(),
        pr_len: Vec::new(),
        ps_off: Vec::new(),
        ps_slot: Vec::new(),
        ps_nz: Vec::new(),
        ps_col: Vec::new(),
        ps_val: Vec::new(),
    };
    let apart = tails && !pre.is_empty();
    if tails {
        s.t_off.push(0);
    }
    if pointers {
        s.ov_off.push(0);
    }
    for r in recs {
        debug_assert_eq!(r.x.len(), f);
        s.x.extend_from_slice(&r.x);
        s.player.push(r.player as i32);
        s.n_players.push(r.n_players as i32);
        s.opt_action.extend(r.opts.iter().map(|&a| a as i32));
        s.opt_off.push(s.opt_action.len() as i64);
        s.pi.extend_from_slice(&r.pi);
        s.z.extend_from_slice(&r.z);
        s.q.extend_from_slice(&r.q);
        s.sc.extend_from_slice(&r.sc);
        s.net.push(r.net);
        assert_eq!(r.aux.len(), aw, "records with different auxiliary target widths");
        s.aux.extend_from_slice(&r.aux);
        if tails {
            if r.tail.pre.is_some() && !apart {
                let t = r.tail.full();
                s.t_seg.extend_from_slice(&t.seg);
                s.t_slot.extend_from_slice(&t.slot);
                s.t_val.extend_from_slice(&t.val);
            } else {
                s.t_seg.extend_from_slice(&r.tail.seg);
                s.t_slot.extend_from_slice(&r.tail.slot);
                s.t_val.extend_from_slice(&r.tail.val);
            }
            s.t_off.push(s.t_seg.len() as i64);
        } else {
            assert!(r.tail.is_empty(), "sample_arrays: a record with tail tokens for arrays without tails");
        }
        if pointers {
            for &(o, t) in &r.ov {
                s.ov_opt.push(o as i32);
                s.ov_tok.push(t);
            }
            s.ov_off.push(s.ov_opt.len() as i64);
        } else {
            assert!(r.ov.is_empty(), "sample_arrays: a record with pointer overrides for arrays without them");
        }
    }
    if apart {
        let p = crate::tail::prefix_arrays(recs.iter().map(|r| &r.tail), pre.len(), |v| v, |_| false);
        s.p_segs = pre.to_vec();
        s.p_store = p.store;
        s.pr_off = p.roff;
        s.pr_start = p.rstart;
        s.pr_len = p.rlen;
        s.ps_off = p.off;
        s.ps_slot = p.slot;
        s.ps_nz = p.nz;
        s.ps_col = p.col;
        s.ps_val = p.val;
    }
    s
}

#[cfg(test)]
mod tests;
// variable-length rows through the driver (docs/search.md 2.15)
#[cfg(test)]
#[path = "driver/tests/tail.rs"]
mod tail_tests;
// prefix segments: the seats' stores of history tokens (docs/az.md 88)
#[cfg(test)]
#[path = "driver/tests/prefix.rs"]
mod prefix_tests;
// game records of variable-length rows (docs/search.md 2.15, 2.17)
#[cfg(test)]
#[path = "driver/tests/trace_tail.rs"]
mod trace_tail_tests;
