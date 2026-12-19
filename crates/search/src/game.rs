//! The `SearchGame` trait: everything the search, the self-play driver and the bindings need
//! from a game (docs/search.md 1). The toy game (`toy.rs`) and each game's AZ decision layer
//! (Caverna Zero, Glass Road Zero) implement it.
use crate::rng::Rng;
pub use crate::tail::{TailBuf, TailSeg};

/// Value / margin vectors are fixed arrays of this many seats (Caverna: up to 7 players; Glass
/// Road 1-4): the protocol and the network's value head always carry 8.
pub const MAX_SEATS: usize = 8;

/// A game the search can play (docs/search.md 1 has the full contract).
///
/// * **Decisions**: `to_move()` is the seat that must pick one of `legal_actions()` (global
///   action ids `< NUM_ACTIONS`, a deterministic order, no duplicates, never empty while the
///   game is not over). A turn may consist of several consecutive decisions by the same seat.
/// * **Chance**: `step` pushes one key per chance outcome that occurred during the step (the
///   order they occurred). Keys must be canonical: two outcomes are the same iff their keys
///   are equal. `force_chance(keys)` queues outcomes the next chance events must take when
///   possible (MCTS `chance_k`); an impossible forced outcome falls back to the game's own,
///   and the actual outcome is what `step` reports. `force_chance(&[])` clears the queue.
///   **Revelations count as chance**: whatever a step reveals that the searching seat could
///   not predict (Glass Road: which seats followed a played card, a face-down card at its
///   reveal) must be keyed too, or two worlds revealing different facts would share a search
///   node when they lead to the same next decision. Such keys cannot be forced (fall back)
///   but are consumed from the queue like any other (docs/search.md 1, 9.2).
/// * **Hidden information**: `determinize(viewer, rng)` resamples, in place, everything the
///   viewer cannot see, consistently with what it has seen. It must never change revealed
///   facts nor the viewer's own legal actions at the current decision. The search calls it
///   with `viewer` = the root decider (`to_move()`) only; other viewers must still be valid
///   (tests, analysis).
/// * **Values**: `result()` per seat (only meaningful once over) sums to 1 with ties split;
///   `margin(seat)` is the auxiliary target (score - best other score, scaled so typical
///   values are O(1)); `score` is for reports only.
/// * **Features**: `encode(viewer, out)` writes the network input (`NUM_FEATURES` f32, `out`
///   is zeroed by the caller) from the viewer's perspective; it must not read hidden
///   information (the state may be a determinized world).
/// * **External seats** (a player outside the AZ action layer, e.g. the JS bot through the
///   Node bridge): `export_state()` describes the state for that player, `apply_external`
///   applies its answer (any number of moves); afterwards the driver re-reads everything.
/// * **Deferred results** (docs/search.md 1.1): a game whose terminal result comes from outside
///   (MTG Zero's team draft: the matches of the drafted decks) is over (`to_move()` None) with
///   `deferred()` true until `resolve(results)`; the search evaluates such a terminal with the
///   network, the driver parks it until the results come (docs/search.md 2.8). `result()` and
///   `margin()` are never called on it. **Teams**: `team_size()` seats per team, seat `s` in
///   team `s % (num_players() / team_size())`; `result()` = the team's outcome / team_size.
/// * **Auxiliary targets** (optional; docs/search.md 1.2, docs/az.md 15): `AUX` names the
///   segments (name, width) of a per-decision label vector of `aux_width()` floats that
///   `aux_target(viewer, out)` writes for the pending decision from the TRUE state - it may
///   read what `viewer` cannot see (MTG Zero's belief target: the opponent's actual hand), since
///   it is a training label, never an input: `encode` stays blind to it. A driver created with
///   `aux` on records it with every sample (`Record::aux`); off (the default) nothing changes.
///   The loss of each segment is the game package's (zero/package.py `aux`).
/// * **Belief-weighted deals** (optional; docs/search.md 3.8): `determinize_with(viewer, rng,
///   belief)` is `determinize` with the hidden cards drawn by weights from the network's
///   prediction of the auxiliary targets for `viewer` (`Belief`); default: `determinize`.
pub trait SearchGame: Clone + Send + Sync + 'static {
    /// Settings shared by all games of one driver, parsed from a JSON string.
    type Spec: Clone + Send + Sync + 'static;
    const NAME: &'static str;
    const NUM_ACTIONS: usize;
    const NUM_FEATURES: usize;
    const MIN_PLAYERS: usize;
    const MAX_PLAYERS: usize;

    fn parse_spec(json: &str) -> Result<Self::Spec, String>;
    fn new_game(spec: &Self::Spec, players: usize, seed: u64) -> Result<Self, String>;

    fn num_players(&self) -> usize;
    /// The seat to decide, None iff the game is over.
    fn to_move(&self) -> Option<usize>;
    fn legal_actions(&self, out: &mut Vec<u16>);
    /// Apply a legal action; push the keys of the chance outcomes that occurred.
    fn step(&mut self, a: u16, chance: &mut Vec<u64>) -> Result<(), String>;
    /// Queue chance outcomes for the next chance events (see the trait docs).
    fn force_chance(&mut self, forced: &[u64]) {
        let _ = forced;
    }
    fn result(&self) -> [f32; MAX_SEATS];
    fn margin(&self, seat: usize) -> f32;
    fn score(&self, seat: usize) -> f32;
    fn determinize(&mut self, viewer: usize, rng: &mut Rng);
    fn encode(&self, viewer: usize, out: &mut [f32]);
    /// `encode(viewer)` as its non-zero features (docs/search.md 2.12): append to `idx` / `val` every
    /// feature whose f32 bits are not 0 (-0.0 included), in ascending index order - exactly the
    /// non-zeros of `encode(viewer, out)` on a zeroed `out`. `scratch` is `NUM_FEATURES` zeros on entry
    /// and must be zeros again on return. The driver's sparse batches and its evaluation cache's key
    /// read a row this way. Default: `encode` into `scratch`, then `sparse_scan` (which zeroes it
    /// again); a game may emit its pairs without the dense row.
    fn encode_sparse(&self, viewer: usize, scratch: &mut [f32], idx: &mut Vec<u32>, val: &mut Vec<f32>) {
        self.encode(viewer, scratch);
        sparse_scan(scratch, idx, val);
    }
    /// Tail segments (docs/search.md 1.4). Default: none - every path below is the path of before.
    const TAILS: &'static [TailSeg] = &[];
    /// Prefix segments (docs/az.md 88): tail segments (the last of `TAILS`, ascending) whose tokens a seat's rows of one
    /// game hold append-only (a game's history) - the driver keeps them once per seat and game (`tail::PrefixDedup`)
    /// and its samples reference them (`p_store` / `p_len` / `ps_*`). Default: none - every path the path of before.
    const PREFIX_SEGS: &'static [u16] = &[];
    /// Sparse segments (docs/az.md 88.6): tail segments (the last of `TAILS`, ascending) whose tokens the driver's
    /// network rows carry as their non-zero floats (`TailBuf::with_sparse`, `Batch::ts_*`) instead of dense: a game's
    /// history, mostly zeros. The rows' content is unchanged (every key, sample and answer the same). Default: the
    /// prefix segments (memory ones, docs/az.md 88.3); none for a game without them - every path the path of before.
    const SPARSE_SEGS: &'static [u16] = Self::PREFIX_SEGS;
    /// The rows carry pointer overrides (`option_overrides`). Default false.
    const OPTION_POINTERS: bool = false;
    /// A row's capacity 1 + Σ head slots + its tail tokens may not pass this (docs/search.md 2.15). Required finite
    /// when `TAILS` is non-empty (a const assert in the driver).
    const MAX_ROW_TOKENS: usize = usize::MAX;
    /// The layout's head tokens `1 + Σ count` (the global token plus every segment's head slots, tail or not): a
    /// row's capacity is `HEAD_TOKENS + its tail tokens` (docs/search.md 2.15; the API change of 2026-11-11).
    /// Required non-zero when `TAILS` is non-empty (the same compile-time assert as `MAX_ROW_TOKENS`); zero.package
    /// checks it against the layout. Default 0.
    const HEAD_TOKENS: usize = 0;
    /// `encode(viewer)` as the head, plus the tail tokens (`tail` empty on entry, any order: the driver sorts and
    /// validates). `head` is zeroed by the caller. Default: `encode` and no tokens.
    ///
    /// With `TAILS` non-empty, `encode` must return the head of `encode_row` and **panic if the tail would be
    /// non-empty** (the refusal of head-only callers, R1), and the driver never calls `encode_sparse`: it calls
    /// `encode_row` into its scratch row, then `sparse_scan`.
    fn encode_row(&self, viewer: usize, head: &mut [f32], tail: &mut TailBuf) {
        let _ = tail;
        self.encode(viewer, head)
    }
    /// The pointer overrides of `viewer`'s row (docs/search.md 2.15): (index in `legal`, packed token or -1),
    /// appended to `out` (empty on entry), indexes ascending. Called only for a row with options and only when
    /// `OPTION_POINTERS`. `legal` is `legal_actions()`, in its order. Default: none.
    fn option_overrides(&self, viewer: usize, legal: &[u16], out: &mut Vec<(u32, i64)>) {
        let _ = (viewer, legal, out);
    }
    /// Rounds played so far (reports).
    fn rounds(&self) -> u32 {
        0
    }
    /// The pending decision is minor (MTG: which land to tap for mana): a self-play network
    /// seat with `sims_minor` searches it with that many simulations and never records it
    /// (docs/search.md 3). Default: no decision is minor.
    fn minor_decision(&self) -> bool {
        false
    }
    /// The pending decision is searched with the seat's simulations (`sims`, `sims_fast` or
    /// `sims_minor`, as drawn) divided by this, at least one: a lighter class of decisions,
    /// recorded as usual (MTG Zero's `team_draft`: deckbuilding at half a pick's simulations,
    /// its DESIGN.md 2.3.9). Every network seat, self-play or evaluation (docs/search.md 3).
    /// Default 1: every decision gets the seat's budget.
    fn sims_divisor(&self) -> u32 {
        1
    }
    /// The pending decision is a **value choice** (docs/search.md 3.17): a choice among options whose
    /// worth shows only in the decider's own view of what follows (MTG Zero: a sealed player's choice of
    /// its deck among builds of its pool, hidden from the opponent). A network seat with
    /// `value_choice_worlds` M > 0 values each option by the network's value, from the decider's view,
    /// of the state one decision on, averaged over M worlds (a one-ply `lookahead::Look`), and chooses
    /// by those values (`value_choice_temp`); the decision is never recorded. A seat without the setting
    /// searches it as any other decision. Default: no decision is.
    fn value_choice(&self) -> bool {
        false
    }
    /// A **teacher decision** (docs/search.md 3.19; opt-in, default none): the game itself names the
    /// pending decision's move as a policy over `legal` (the driver's `legal_actions()`, in its order),
    /// written to `out` (empty on entry: exactly one weight per legal action, finite, >= 0, a positive
    /// sum) -> true. A network seat then plays the policy's first largest weight without searching, and a
    /// recording self-play seat records the decision with that policy (normalised) as its policy target
    /// and no root value (its `q` is the outcome, as a value-only row's). MTG Zero: a best-of-three seat
    /// that sideboards by a matchup model's choice table (its ENGINE.md 168). Called at every network
    /// seat's real decision with two or more options, before any search: keep it cheap. Never called
    /// inside a search's simulations (a tree expands the decision with the network's priors). Default:
    /// no decision is.
    fn teacher_policy(&self, legal: &[u16], out: &mut Vec<f32>) -> bool {
        let _ = (legal, out);
        false
    }
    /// A **value-only decision** (docs/search.md 3.20; opt-in, default none): the pending decision is searched and
    /// played as any other, but a recording self-play seat records it WITHOUT its policy target - as a value-only
    /// row of the decider (its own view, no options, no policy; its `q` the search's root value, its auxiliary
    /// targets as a decision's), so the network's value head learns from the position and its policy nothing. MTG
    /// Zero: the pile picks of a Doomsday resolution its self-play training wheel forces (ENGINE.md 180.12), whose
    /// searches know the forcing and whose visit counts would teach the policy against the pick it must learn. Asked
    /// on the real game at a network seat's searched decision (two or more options) when it is recorded, and by
    /// `record::replay` at every sample's step; never inside a search. A teacher decision (`teacher_policy`) is
    /// recorded with its policy whatever this says. Default: no decision is.
    fn value_only_decision(&self) -> bool {
        false
    }
    /// Every search of this game values a leaf of another seat than the root's decider on the root decider's own view
    /// (`leaf_value_view` 'root', docs/az.md 93; docs/search.md 3.6): a hidden-information game whose other seats' rows
    /// cannot see the root decider's hidden cards. Then a network seat with `leaf_value_view` 'mover' is refused by
    /// `Driver::new`, and `simulate(root_view=false)` by the dynamic tree (`dynapi`), each naming the setting - loudly,
    /// never switched silently. Default false (either view).
    const ROOT_VIEW_ONLY: bool = false;
    /// The game is over (`to_move()` None) but its result comes from outside: episodes of
    /// another game decide it (docs/search.md 1.1). Until `resolve`, the search treats this
    /// terminal as a leaf the network evaluates and the driver parks the game; nothing calls
    /// `result()` or `margin()` on it. Default: never.
    fn deferred(&self) -> bool {
        false
    }
    /// The game is over (`to_move()` None) **without a result**: it ended where the game can't
    /// go on exactly (MTG Zero: a number past its exact range, ENGINE.md 100.7). Opt-in, default
    /// never. Such a game is neither a win, a loss nor a draw: the driver ends it as not over
    /// (`GameResult::over` false, `aborted` true: no training samples, as a game cut at
    /// `max_steps`), and a search walk that reaches it treats it as a leaf the network evaluates
    /// (as a deferred terminal before `resolve`); nothing calls `result()` or `margin()` on it.
    fn aborted(&self) -> bool {
        false
    }
    /// What must be played to resolve the deferred terminal (JSON; by convention
    /// `{"episodes": [<a spec of the resolver game>, ...], ...}`, read by the run's game
    /// package, docs/az.md 11). Called once, when the driver parks the game.
    fn deferred_payload(&self) -> Result<String, String> {
        Ok(String::new())
    }
    /// The outcome of a deferred terminal from its episodes' results (JSON, in the payload's
    /// order; the run's convention `[{"result": [...], "scores": [...]}, ...]`). Afterwards
    /// `deferred()` is false and `result()` / `margin()` / `score()` hold the outcome. A
    /// malformed or impossible result is an error, never a default.
    fn resolve(&mut self, results: &str) -> Result<(), String> {
        let _ = results;
        Err(format!("{}: no deferred result to resolve", Self::NAME))
    }
    /// Seats per team (it divides `num_players()`; seat `s` is in team `s % (num_players() /
    /// team_size())`): `result()[s]` = the team's outcome / team_size, so the vector still sums
    /// to 1, and the search's utility is `team_size x result[s]` (+ the margin term): Q stays in
    /// [0, 1], `c_puct` and `cq_c_scale` keep their meaning (docs/search.md 3). Default 1.
    fn team_size(&self) -> usize {
        1
    }
    /// State description for an external seat (JSON).
    fn export_state(&self) -> String {
        String::new()
    }
    /// Apply an external seat's answer to `export_state()`.
    fn apply_external(&mut self, payload: &str, chance: &mut Vec<u64>) -> Result<(), String> {
        let _ = (payload, chance);
        Err(format!("{}: external seats are not supported", Self::NAME))
    }
    /// Game-specific built-in bots (`random` is always available).
    fn bot_names() -> &'static [&'static str] {
        &[]
    }
    fn make_bot(spec: &Self::Spec, name: &str, seed: u64) -> Option<Box<dyn Bot<Self>>> {
        let _ = (spec, name, seed);
        None
    }
    /// Segments (name, width) of the auxiliary targets, in vector order (see the trait docs);
    /// empty: the game has none.
    const AUX: &'static [(&'static str, usize)] = &[];
    /// Width of the auxiliary target vector (the segments' sum).
    fn aux_width() -> usize {
        Self::AUX.iter().map(|s| s.1).sum()
    }
    /// The auxiliary targets of the pending decision for `viewer` (its decider) into `out`
    /// (`aux_width()` floats, zeroed by the caller), read from the true state: a training label
    /// that may hold what `viewer` cannot see (never fed to the network). A segment left all zero
    /// is "no target here" for a multinomial loss (docs/az.md 15.2).
    fn aux_target(&self, viewer: usize, out: &mut [f32]) {
        let _ = (viewer, out);
    }
    /// `determinize` dealt by a belief (docs/search.md 3.8): resample everything hidden from
    /// `viewer` as `determinize` does - the same constraints, the same reseeding - but draw the
    /// hidden cards the belief is about with weights from `belief` (the network's prediction of
    /// this game's auxiliary targets for the root decider, `Belief::pred`; `belief_weight` is the
    /// shared weight formula). The search calls it instead of `determinize` only while its tree
    /// holds a belief (seat key `belief_tilt` > 0); `pred` comes from the root decider's own
    /// features, never from the true state. Default: `determinize`, the belief ignored (a game
    /// without a weighted deal searches as before; a seat asking for one there pays the root's
    /// extra row for nothing: the driver refuses `belief_tilt` for a game without `AUX`).
    fn determinize_with(&mut self, viewer: usize, rng: &mut Rng, belief: &Belief) {
        let _ = belief;
        self.determinize(viewer, rng)
    }
    /// The seat whose turn it is, for a game with turns (MTG's active player): the lookahead's
    /// horizon 'next_turn' (docs/search.md 3.9) ends a line when the root decider's next turn begins
    /// (`rounds()` past the root's and this seat the decider). Default None: the game has no turns
    /// (that horizon is refused).
    fn active_seat(&self) -> Option<usize> {
        None
    }
    /// What the game built from its seed that a game record carries (docs/search.md 2.17, zero-farm's
    /// self-play records): text the game defines (MTG Zero: each seat's deck), compared with the replayed
    /// game's at the end of a replay (`record::replay`) - so a record whose setup another machine built
    /// differently (another platform's libm in a deck builder) is refused, not trained on. Called on a
    /// finished (or resigned) game. Default empty: nothing to record.
    fn record_setup(&self) -> String {
        String::new()
    }
    /// Why replaying a game of `spec` from its record would depend on the platform's libm, else None (the default):
    /// the engine computes part of what a replay compares - a seat's deck in `record_setup`, the game itself - with
    /// `f64` transcendental functions (`exp`, `powf`, `ln`, ...), whose last bits differ between C runtimes. A worker
    /// off the reference platform (Windows x64) refuses such settings (zero-core docs/az.md 62, zero-farm PROTOCOL.md
    /// 11.4): its records would be refused by the trainer's replay. What only steers the search (noise, the prior's
    /// softmax, a belief's weights) plays differently there but replays exactly, as a network's rounding does.
    fn libm_replay(_spec: &Self::Spec) -> Option<String> {
        None
    }
    /// **Chained episodes** (opt-in; docs/search.md 1.3, docs/az.md 42): this game's episodes are the parts of one
    /// contest (MTG Zero: the games of a best-of-three match, each its own episode). An episode ends where `to_move()`
    /// is None, and the search and the driver treat that state as any terminal: its `result()` and `margin()` are the
    /// episode's (its records' z and sc, the values a simulation backs up there). Then the driver asks `next_episode`
    /// how the contest goes on, and hands the contest out as one result row (docs/search.md 2.14). Default false: an
    /// episode is a whole game, and nothing below is called.
    fn chained(&self) -> bool {
        false
    }
    /// A chained game's next episode, from the state where this one ended: `conceded` None when it ended by the rules
    /// (`to_move()` None, neither deferred nor aborted), Some(seat) when that seat resigned it (the driver's resign
    /// rule, docs/search.md 3.14, at a decision `can_concede()` allowed: the state is that decision's, before its move)
    /// - the game counts the episode as lost by that seat. -> `Next::Continue(state)`: the contest goes on, the state's
    /// first decision is the next episode's; `Next::Over(result)`: the contest is over, its result per seat (as
    /// `result()`: it sums to 1, ties split). A function of the state alone (the contest replays from its seed and
    /// actions). Default: the contest is this one episode; a concession is an error.
    fn next_episode(&self, conceded: Option<usize>) -> Result<Next<Self>, String> {
        match conceded {
            None => Ok(Next::Over(self.result())),
            Some(s) => Err(format!("{}: seat {s} conceded, but the game does not chain its episodes", Self::NAME)),
        }
    }
    /// The self-play resign rule may count the pending decision's search (docs/search.md 3.14): a chained game marks
    /// the decisions where no episode is in progress to concede false (MTG Zero: sideboarding between the games of a
    /// match). Their searches neither extend nor break the rule's run. Default true (every decision).
    fn can_concede(&self) -> bool {
        true
    }
    /// **Observable answers** (opt-in; docs/search.md 3.18): the game answers some decisions itself when their seat has
    /// a single option and keys that answer (MTG Zero's `KEY_AUTO`), and some such answers are observed by the other
    /// seats exactly as the same answer chosen among several (MTG Zero: a pass of priority). A search node is then
    /// one world's view of an observation only: in a world where that seat had alternatives the tree holds the
    /// seat's node, in another its keyed answer. With `ANSWERS` the driver reuses a tree by the observation: across
    /// such answers of the other seats, asked or answered by the game alike, the new root merges every node the real
    /// line reaches (`Tree::line_advance`), and a tree is never reused across an answer the observation cannot place
    /// (`KeyObs::Opaque`). Default false: none of it runs (the reuse of before, bit for bit).
    const ANSWERS: bool = false;
    /// The class of the pending decision (MTG Zero: its decision kind): part of a search node's signature with
    /// `ANSWERS` (a node is one class of decision of its decider), and `answer_obs`'s `tag`. Default 0.
    fn decision_tag(&self) -> u16 {
        0
    }
    /// What every other seat observes of `seat` answering `a` at a decision of class `tag`, when that answer is
    /// observed alike in every world whatever the seat's alternatives were (MTG Zero: a pass of priority), in the
    /// form of the chance key the game emits when it makes that answer itself (`key_obs` `Answer`); None (the
    /// default): not such an answer - a tree is not reused across it.
    fn answer_obs(seat: usize, tag: u16, a: u16) -> Option<u64> {
        let _ = (seat, tag, a);
        None
    }
    /// How `viewer` (a tree's root decider) observes the chance key `key` of a real transition (`KeyObs`; default
    /// `Plain`). Only read with `ANSWERS`.
    fn key_obs(key: u64, viewer: usize) -> KeyObs {
        let _ = (key, viewer);
        KeyObs::Plain
    }
    /// **Merge key** of the current state for near-tie branches (docs/search.md 2.11; opt-in, default None = never
    /// merges): two states with equal keys are equivalent - every seat's information state is the same and the hidden
    /// parts are the same in distribution (MTG Zero: the same cards in each hidden zone as multisets, the same
    /// knowledge, any unknown library order), so their futures are the same in distribution under any policy. A branch
    /// whose state's key equals one of its game's (after the branch point) has merged back: it ends there and its rows
    /// take the game's outcome. A key must never be equal for states that are not equivalent (a false merge labels rows
    /// with another game's outcome); a missed merge only costs compute, so return None whenever unsure.
    fn merge_key(&self) -> Option<u128> {
        None
    }
    /// Whether `alt` is a real alternative to `played` at the pending decision for a near-tie branch (docs/search.md
    /// 2.11; default true): false for options that are equivalent to it (MTG Zero: two copies of a card) or that are not
    /// decisions worth a branch (MTG Zero: opening the mana-ability window, a mana colour, the order of triggers).
    fn branch_alt_ok(&self, played: u16, alt: u16) -> bool {
        let _ = (played, alt);
        true
    }
}

/// How a tree's viewer observes one chance key of a real transition (`SearchGame::key_obs`, docs/search.md 3.18).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyObs {
    /// As it is: two worlds share a node only where it is equal.
    Plain,
    /// Another seat's answer the game made itself (it had a single option), observed exactly as that seat choosing
    /// the same answer among several: `SearchGame::answer_obs` of that answer is this key.
    Answer,
    /// Another seat's answer the game made itself whose chosen counterpart the observation cannot place (MTG Zero:
    /// a single option naming a hidden card's slot): a tree is not reused across it.
    Opaque,
}

/// What follows a chained game's episode (`SearchGame::next_episode`, docs/search.md 1.3).
#[derive(Clone, Debug)]
pub enum Next<G> {
    /// The contest goes on: the state its next episode starts from.
    Continue(G),
    /// The contest is over: its result per seat.
    Over([f32; MAX_SEATS]),
}

/// The root's belief of a search (docs/search.md 3.8): the network's auxiliary predictions for the
/// root decider (`pred`, `SearchGame::aux_width()` floats in `AUX` order - a multinomial segment's
/// distribution over its columns, `zero.net.aux_predict`), computed once per decision from the
/// root's features (the decider's own view), and the seat's tilt, clip and per-target tilts.
/// `SearchGame::determinize_with` deals the hidden cards it is about from it.
#[derive(Clone, Debug, PartialEq)]
pub struct Belief {
    pub pred: Vec<f32>,
    /// alpha > 0 (seat key `belief_tilt`): the weights are the belief's ratio to the uniform deal
    /// to this power (1: the belief's expected counts, to first order; 0 would be today's deal and
    /// is never set - a tree without a belief deals as before).
    pub tilt: f64,
    /// R >= 1 (seat key `belief_clip`): every weight in [1/R, R], so no card is ever ruled out or
    /// forced.
    pub clip: f64,
    /// Per-target tilts (seat key `belief_tilts`, docs/search.md 3.8.1): one per `SearchGame::AUX`
    /// target, in `AUX` order - a target the seat names gets its own alpha (0 = not tilted by its
    /// own setting) - or empty (the seat names none: every literal of before). The game decides
    /// what each target's tilt deals (MTG Zero: `belief` its hand by `tilt`, `deck` its whole unseen
    /// deck by this). With per-target tilts `tilt` may be 0: the game's own deal takes no tilt.
    pub tilts: Vec<f64>,
}

impl Belief {
    /// The tilt of `AUX` target `i` set by the seat's `belief_tilts` (0: none).
    pub fn target_tilt(&self, i: usize) -> f64 {
        self.tilts.get(i).copied().unwrap_or(0.0)
    }
}

/// The weight of one category of hidden cards in a weighted deal (docs/search.md 3.8): `pred` =
/// the belief's expected count of it among the cards the deal draws (already less what the viewer
/// knows), `uniform` = the uniform deal's expected count there; -> clip((max(pred, 0) / max(uniform,
/// eps))^tilt, 1/clip, clip). A category the belief puts at 0 gets 1/clip, never 0.
pub fn belief_weight(pred: f64, uniform: f64, tilt: f64, clip: f64) -> f64 {
    let r = pred.max(0.0) / uniform.max(1e-9);
    let w = if r > 0.0 { r.powf(tilt) } else { 0.0 };
    let lo = 1.0 / clip;
    if w.is_nan() {
        return lo;
    }
    w.clamp(lo, clip)
}

/// The non-zero floats of a feature row into (index, value) pairs (docs/search.md 2.12): appends to `idx` /
/// `val` every float of `x` whose bits are not 0 (-0.0 and NaN included), in ascending index order,
/// zeroes each of them in `x`, -> how many. The rows are sparse (a Delver position: ~250 non-zeros of
/// 37,620), so blocks of 32 zero floats are skipped (an OR over the block's bits) and a block's non-zero
/// lanes are taken from a bit mask, without a branch per float.
pub fn sparse_scan(x: &mut [f32], idx: &mut Vec<u32>, val: &mut Vec<f32>) -> u32 {
    const B: usize = 32;
    let start = idx.len();
    // SAFETY: f32 and u32 have the same size and alignment; a float is replaced by 0.0's bits only
    let u: &mut [u32] = unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr() as *mut u32, x.len()) };
    let mut base = 0usize;
    let mut blocks = u.chunks_exact_mut(B);
    for blk in &mut blocks {
        let mut any = 0u32;
        for &w in blk.iter() {
            any |= w;
        }
        if any != 0 {
            let mut m = 0u32;
            for (j, &w) in blk.iter().enumerate() {
                m |= ((w != 0) as u32) << j;
            }
            while m != 0 {
                let j = m.trailing_zeros() as usize;
                m &= m - 1;
                idx.push((base + j) as u32);
                val.push(f32::from_bits(blk[j]));
                blk[j] = 0;
            }
        }
        base += B;
    }
    for (j, w) in blocks.into_remainder().iter_mut().enumerate() {
        if *w != 0 {
            idx.push((base + j) as u32);
            val.push(f32::from_bits(*w));
            *w = 0;
        }
    }
    (idx.len() - start) as u32
}

/// A built-in (Rust) player. `legal` = the decision's legal actions (>= 2 of them).
pub trait Bot<G>: Send {
    fn choose(&mut self, g: &G, legal: &[u16]) -> u16;
}

/// Uniform over the legal actions.
pub struct RandomBot {
    pub rng: Rng,
}

impl<G> Bot<G> for RandomBot {
    fn choose(&mut self, _g: &G, legal: &[u16]) -> u16 {
        legal[self.rng.below(legal.len() as u32) as usize]
    }
}

/// `make_bot` with the generic `random` bot added.
pub fn make_bot<G: SearchGame>(spec: &G::Spec, name: &str, seed: u64) -> Option<Box<dyn Bot<G>>> {
    if name == "random" {
        return Some(Box::new(RandomBot { rng: Rng::new(seed) }));
    }
    G::make_bot(spec, name, seed)
}

/// The team of `seat` in a game of `n` seats with `team_size` seats per team (the
/// `SearchGame::team_size` convention: seat `s` is in team `s % (n / team_size)`).
pub fn team_of(seat: usize, n: usize, team_size: usize) -> usize {
    seat % (n / team_size.max(1)).max(1)
}

/// Bot names a game accepts.
pub fn bot_names<G: SearchGame>() -> Vec<&'static str> {
    let mut v = vec!["random"];
    v.extend_from_slice(G::bot_names());
    v
}
