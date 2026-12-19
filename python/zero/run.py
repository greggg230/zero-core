"""AlphaZero loop: self-play -> train -> evaluate vs the yardstick -> Elo matches (docs/az.md).

  python -m <pkg>.az.run --run runs/toy1 --preset toy-1      (a game package: grz, cvz, ...)
  python -m zero.run --run runs/toy1 --game toy --iters 40 --games 1000 --threads 4   (the core)

Iteration i self-plays with models/iter_{i-1}.pt (the Rust driver in this process, CPU or
CUDA inference; samples streamed into shards under data/iter_NNNN/), trains on the newest
iterations' data (a RAM-bounded window), writes models/iter_i.pt (atomic), evaluates it
against the yardstick (the run's anchor at Elo 1000: a built-in bot, or an external player
such as 'ext:toyheur' / a game's 'ext:jsbot') and the random bot, plays Elo matches against
the checkpoints i-1, i-2, i-4 ... i-32, refits the ratings and appends a line to
metrics.jsonl. Resumes from the newest checkpoint - unless its network was built for another
encoding than this build's game feeds it: then the run refuses to start (zero.net's encoding
guard, exit status 78 = runctl.EXIT_REFUSED, not restarted by the supervisor; docs/az.md 10.4;
every checkpoint the run loads is checked so). Settings: DEFAULTS (+ the game package's
overrides) < --preset (the core's toy presets + the game package's) < the run's config.json <
flags given on this command line (saved).

Control files in the run directory (zero/runctl.py): STOP = end after the current
iteration; PAUSE = stop at the next pause point (between batches / training steps) and exit
with status 75; tools/supervise.py relaunches the run when PAUSE is removed.

--rolling 1: one persistent driver keeps --conc games in flight across iterations; an
iteration's self-play ends when --games games have FINISHED (docs/search.md 2.6).

--resolver <game>: a co-training run (zero/cotrain.py, docs/az.md 11): this run's game ends at
deferred terminals whose results come from episodes of the resolver game, played by a second
network trained in the same run (<run>/resolver/); --resolver-cfg holds its settings.

--selfplay-league 0.25: a quarter of the self-play games put a past checkpoint of the run (the pool
--selfplay-league-pool, raw offsets back) in one seat; only the current network's decisions are
recorded (zero/league.py, docs/az.md 14). --selfplay-league 1.0 --selfplay-league-fixed <a frozen
checkpoint>: every self-play game against that fixed opponent instead (copied into the run's league/,
its sha256 recorded): a best-response run (docs/az.md 14.7).

--aux-<name>-w 0.5: an auxiliary training target of the game (the game package's `aux`, e.g. MTG Zero's
`belief`, the opponent's hand): self-play records it with every sample, the network gets an auxiliary
head (added to a checkpoint without one, everything else as it was) and training adds its loss x the
weight (zero/auxtarget.py, docs/az.md 15). 0 (the default): the run of before.

--reader-<target> 1: the game package's reader of that auxiliary target (docs/az.md 36; the toy's
--reader-next-card): a small MLP of the network reads declared public features, predicts the target
(trained by its loss: needs --aux-<target>-w > 0) and feeds the prediction into the trunk (added to a
checkpoint without it, every output unchanged). --reader-detach 0: the trunk's losses train it too.
0 (the default): the network of before.

--selfplay-belief-tilt 1 / --eval-belief-tilt 1: the root's belief (docs/search.md 3.8, docs/az.md 18):
every full search of that seat asks the network's auxiliary head once for the root's prediction of the
hidden cards and deals its simulations' worlds by it (the game's `determinize_with`; belief_clip,
belief_mix, belief_fast). Needs a checkpoint with the head (aux_<name>_w > 0 in its history): one
without it is refused (net.HeadMissing, exit 78). 0 (the default): the run of before.

--selfplay-remote <name>: another machine (a remote of the game package) self-plays too, with the
same checkpoint: both machines pull the iteration's --games (the total) from one shared queue, each
with at most its throughput's share in flight; its shards come back into data/iter_i/
(zero/remoteplay.py, zero/workqueue.py, docs/az.md 5.3). A co-training run: the resolver's
--resolver-cfg '{"selfplay_remote": ...}' (the remote plays a share of the queued episodes, 11.6).
--selfplay-remote a,b: several hosts, each its own workers and mirror; the run directory's
`selfplay_remotes` file (one name per line) replaces the list at every self-play phase - hosts join
and leave a live run - and alone turns remote self-play on; --selfplay-local 0: this machine plays
only while no remote worker takes work (docs/az.md 34).
"""
import argparse
import contextlib
import glob
import json
import math
import os
import shutil
import sys
import threading
import time
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from . import auxtarget as AUX, budget as BU, escalate as ESC, fulltags as FT, valuetags as VT, elo, forks as FK, gamerec as GR, games as G, league as L, package, precision as PR, resign as RS, runctl
from .data import BAD, ShardWriter, TargetStats, Window, WindowCache, batches, shard_format, shard_paths, shard_rows
from .rows import forward_kw
from .farm_pool import Refused as PoolRefused
from .finite import NonFinite, check_state, head
from .infer import T_STEP, NetEvaluator, drive, new_stream, use_amp
from .net import (NO_DECAY, EncodingMismatch, add_aux, add_reader, aux_layout, check_belief_head, check_checkpoint, load,
                  check_dup_reduce, make_net, no_decay_params, reader_layout, save, set_dup_reduce)
from .protocol import MAX_SEATS
from .runctl import EXIT_PAUSED, EXIT_REFUSED, Paused
from .shardthread import MB, SampleClock, ThreadedShardWriter, split_records

BIG = 1 << 62                                      # a rolling driver's quota when its phases end by end_phase()
# Games dropped after a panic (docs/search.md 2.18): their replay records, one JSON object a line, in the run directory;
# more than this share of an iteration's games (at least 3) fails the run (Run.failure_metrics).
GAME_FAILURES = 'game_failures.jsonl'
GAME_FAILURE_LIMIT = 0.05

DEFAULTS = dict(
    preset='',
    # game: a game registered in the package's compiled module ('toy', 'caverna', 'glassroad'),
    # its JSON spec, player counts to sample per self-play game
    game='toy', spec='', players=[2],
    # game_layout: the layout revision of a game whose name changed meaning (GamePackage.game_aliases, docs/az.md 73):
    # set at a run's first start from the package's table (None for every game whose name never changed), kept from
    # then on; a config that names an aliased game without it (written before the change) is that name's old game
    game_layout=None,
    # self-play: games per iteration (rolling: games FINISHED per iteration), games in
    # flight, search threads, batches in flight (groups), torch intra-op threads (1: on a
    # saturated CPU every torch op with > 1 thread waits for preempted threads - measured
    # 10-1000x slower on the shared desktop, docs/az.md 7)
    iters=40, games=1000, rolling=0, conc=256, threads=4, groups=2, torch_threads=1,
    # groups for matches with an external player: its batches are answered on threads while
    # the other groups search (infer.drive), so more groups hide more of a slow player's latency
    # but shrink the network batches. Caverna's JS bot is fast (~18 ms per decision) and CUDA
    # inference costs ~2.6 ms per call on the shared GPU whatever the batch: 200 games vs the JS
    # bot took 129 s inline, 110 s async with 2 groups, 128 s with 4, 186 s with 8 (docs/az.md 5).
    # A game package may override it (Glass Road's ~0.1 s bot: 8, GamePackage.defaults)
    ext_groups=2,
    # search: playout cap (a p_full share of decisions gets `sims` and becomes a sample, the
    # rest sims_fast), PUCT constant (values are P(win) in [0, 1]), root noise, temperature
    # moves, chance_k (sampled chance outcomes kept per edge; 0 = resample every visit),
    # margin_w (utility = P(win) + margin_w tanh(margin)), redet (fresh determinization every
    # simulation)
    sims=64, sims_fast=16, p_full=0.25, c_puct=1.0, alpha=0.3, eps=0.25, temp_moves=20,
    chance_k=0, margin_w=0.0, redet=1, max_steps=100_000,
    # how the playout cap picks its full searches (zero/budget.py, docs/az.md 60, docs/search.md 3.21): 'random' = a
    # coin of probability p_full per decision, as before | 'prior_uncertainty' = by the root prior's uncertainty u =
    # 1 - max P0, full with probability min(1, p_full_floor + (p_full - p_full_floor) g(u) / p_full_u_mean), g the
    # p_full_shape 'linear' | 'sqrt' | 'square', p_full_u_mean the mean of g(u) over the self-play decisions (0 =
    # unset, required with the rule: selfplay.budget.g_mean measures it) - the same simulations per decision as the
    # coin, the full searches where the search is likely to change the move
    p_full_rule='random', p_full_floor=0.05, p_full_shape='linear', p_full_u_mean=0.0,
    # simulations of the game's minor decisions in self-play (SearchGame::minor_decision, e.g.
    # MTG's choice of the land to tap), never recorded; 0 = searched like the others
    sims_minor=0,
    # policy target of the recorded (full-search) decisions: 'visits' (the root visit
    # distribution) | 'cq' (Gumbel AlphaZero's completed-Q target softmax(ln P0 + (cq_c_visit +
    # max N) cq_c_scale completedQ), docs/search.md 3.1); the search itself is the same
    policy_target='visits', cq_c_visit=50.0, cq_c_scale=1.0,
    # cq_prior_w = beta in (0, 1], the prior's exponent in the recorded 'cq' target softmax(beta ln P0 +
    # sigma completedQ) (docs/search.md 3.13, docs/az.md 26): beta < 1 gives the generations' policy a
    # bounded fixed point instead of a cumulative sum of advantages. Self-play's seat only (the moves,
    # the 'cq' rule, the Gumbel root and every evaluation never read it). 1 = off, as before
    cq_prior_w=1.0,
    # network (only when the run's first network is created): arch 'mlp' (hidden x blocks),
    # 'grid' (a conv tower of `ch` channels x blocks over the game package's board planes,
    # GamePackage.grids; net.GridNet) or 'tokens' (a transformer over the game package's
    # objects, GamePackage.tokens; net.TokenNet: width `hidden`, `blocks` layers, `heads`
    # attention heads, feed-forward width `ff`, 0 = 2 x hidden)
    hidden=256, blocks=4, arch='mlp', ch=64, heads=4, ff=0,
    # training: steps = new samples * reuse / batch (at least min_steps); AdamW; LR halving
    # every lr_halve_every iterations (floor lr_min), linear warmup while the optimizer state
    # is fresh
    batch=512, reuse=4.0, lr=1e-3, wd=1e-4, lr_halve_every=30, lr_min=1e-4, lr_warmup_steps=100, min_steps=50,
    # window: newest `window` iterations (growing 1 + iter // 2 with window_grow), more until
    # min_window_samples; data kept keep_data iterations; RAM budget; samples per shard;
    # window_cache 1 = the window's shards stay in RAM between iterations and each training loads
    # only the new ones (zero/data.py WindowCache: the same window; while it fits the budget)
    window=8, window_grow=1, min_window_samples=20_000, keep_data=12, ram_budget_gb=4.0, shard_rows=65536,
    window_cache=0,
    # window_sparse 1 = the window keeps each row's features as their non-zeros (zero/data.py
    # SparseRows): the same window and batches, in a fraction of the RAM for sparse encodings
    # (MTG's ~0.7% non-zero); with window_cache the cache then keeps every shard whole, also when the
    # window is over budget (subsampled from the cache), so an iteration loads only its new shards.
    # The budget (ram_budget_gb) still counts dense rows: the same rows as without it
    window_sparse=0,
    # shard_sparse 1 = self-play writes each shard's features as their non-zeros (zero/data.py: x_ptr /
    # x_idx / x_val, meta x_format 'sparse'; every other array as before): the dense rows bit for bit in a
    # fraction of the disk and write time for sparse encodings (MTG's ~0.7% non-zero). Every reader takes
    # both formats, so a window may mix them (docs/az.md 32). 0 = dense shards, byte for byte as before
    shard_sparse=0,
    # allow_draft_layout 1 = a run may train on a game package's token layout marked `draft` (variable-length rows,
    # docs/az.md 43.4: MTG Zero's layout v7 while it is built; R16). 0 (the default): such a run is refused at start
    # (exit 78); a layout without `draft` - every layout of before - is unaffected either way
    allow_draft_layout=0,
    # train_prefetch n > 0 = training batches built n steps ahead on a background thread while the
    # device trains (zero/data.py batches: the same batches in the same order)
    train_prefetch=0,
    # train_static 1 = a token network trains through its static forward (TokenNet.forward_static, the
    # inference CUDA graphs' - every batch one chunk of its longest row's tokens, no host sync, a few
    # hundred kernels instead of eager `forward`'s per-segment packing and chunks of 64 rows) and, on
    # CUDA, a fused AdamW: the same losses and updates up to float32 rounding, ~3x faster a step on
    # MTG Zero's Delver network (docs/az.md 10.9). Another network is refused. 0 = as before
    train_static=0,
    # value target = (1 - q) z + q root-search estimate, q = value_q * min(1, iter / warmup)
    value_q=0.5, value_q_warmup=5, margin_loss_w=0.5,
    # outcome-weighted value targets (zero/valuetags.py, docs/az.md 89, docs/search.md 3.23): 'tag:v,...' - the
    # self-play records at those decision classes (SearchGame::decision_tag; MTG Zero: 1 + DecisionKind, the mulligan
    # 2) get q = (1 - v) z + v q: their value_q is scaled by v ('2:0': the outcome alone there); '' = off
    value_q_tags='',
    # full searches at chosen decision classes (zero/fulltags.py, docs/az.md 91, docs/search.md 3.24): '2' / '2,43' - a
    # playout-cap self-play seat (sims_fast) searches every decision of those classes (SearchGame::decision_tag; MTG
    # Zero: the keep / mulligan 2) with the full budget (sims, root noise, recorded) instead of the coin; '' = off
    selfplay_full_tags='',
    # the escalation trigger (zero/escalate.py, docs/az.md 92, docs/search.md 3.25): 1 = a playout-cap self-play seat's
    # fast search whose neglected root option (visits <= escalate_neglect, or a share below escalate_neglect_share) is
    # valued one step (escalate_samples walks through chance) at >= the move's Q - escalate_delta is searched again as
    # a full one (sims, root noise, recorded, flagged); 0 = off
    selfplay_escalate=0, escalate_neglect=1, escalate_neglect_share=0.0, escalate_delta=0.0, escalate_samples=4,
    # evaluation: the yardstick (Elo anchor = 1000): a built-in bot or 'ext:<name>'; 0 random games:
    # no match against the random bot (the reference games below still rate it, unless ref_games 0)
    yardstick='heuristic', eval_games=200, eval_sims=32, eval_random_games=50, eval_every=1, elo_games=100,
    ref_games=400,
    # the rule of the moves a network seat does not sample (docs/search.md 3.3): 'visits' = argmax
    # (N, P0), AlphaZero's, the default (today's moves, bit for bit) | 'cq' = argmax of the completed-Q
    # improved policy's logits (the 'cq' target's, with cq_c_visit and cq_c_scale) among the options
    # with at least *_min_visits visits (0: all). eval_select: every evaluation seat - the yardstick,
    # random and Elo matches here or on the eval_remote, co-training's evaluations of both networks
    # (resolver_cfg for the resolver's), and by default zero.h2h / zero.replay of the run's checkpoints;
    # the evaluations record it ('select', absent = 'visits') and each rule has its own Elo pool
    # (elo/ for 'visits', elo/<rule>/ for another: docs/az.md 5.4), so a run can change it at a restart.
    # selfplay_select: self-play's moves after its first temp_moves searched decisions of a game (the
    # recorded targets stay policy_target's)
    eval_select='visits', eval_select_min_visits=0, selfplay_select='visits', selfplay_select_min_visits=0,
    # the 'cq' rule's own completed-Q transform (docs/az.md 5.4): eval_select_c_visit / _c_scale for
    # every evaluation seat, selfplay_select_c_visit / _c_scale for self-play's moves after temp_moves.
    # None (unset, the default) = cq_c_visit / cq_c_scale, the training target's (one knob for both,
    # as before these settings); a number = the rule's own, so that a training A/B of cq_c_scale
    # leaves the evaluation's moves (and its Elo pool, named after the rule's transform) alone. The
    # recorded targets never read them; only with the rule 'cq'. On the command line 'none' unsets one.
    eval_select_c_visit=None, eval_select_c_scale=None, selfplay_select_c_visit=None, selfplay_select_c_scale=None,
    # root minimum visits ("forced playouts", docs/search.md 3.5, docs/az.md 5.5): a full search
    # (self-play: the recorded ones, sims; evaluation: every search) whose root has 2 ..
    # root_min_visits_max_actions options gives each at least k visits when its budget allows (2 x
    # options x k <= its simulations), so a near-one-hot prior cannot starve an option of the Q its
    # completed-Q target and rule need. The forced walks come out of the same budget; the visit
    # counts (the 'visits' target, temperature sampling, the 'visits' rule) and the root value
    # target leave them out. selfplay_root_min_visits: self-play's seat; eval_root_min_visits: every
    # evaluation seat (its moves change: the Elo pool's name gets '-f<k>'). 0 = off (the default:
    # today's searches, bit for bit)
    selfplay_root_min_visits=0, eval_root_min_visits=0, root_min_visits_max_actions=4,
    # root-view leaf values (docs/search.md 3.6, docs/az.md 16): 'mover' = a search leaf's value
    # comes from the network on its decider's view (the default: today's searches, bit for bit);
    # 'root' = from the root decider's view of the same (sampled) state - its own hidden cards as
    # they are, the other seats' unknown - in a second, value-only row of the same batch (the priors
    # stay the decider's). selfplay_leaf_value_view: self-play's seat; eval_leaf_value_view: every
    # evaluation seat (its moves change: the Elo pool's name gets '-rv'). selfplay_view_samples: the
    # share of self-play's recorded decisions that also record value-only samples - the real state
    # from each other recording seat's view, in its perspective, no options (no policy loss) - so
    # the value head learns the views root-view leaves ask it for; view_sample_target: their value
    # target's q, 'next_q' (that seat's next search's root value, z if none) | 'z'. 0 = off.
    # These are a perfect-information game's values; a NEW run of a game its package declares of hidden information
    # (GamePackage.hidden_info) gets HIDDEN_INFO_DEFAULTS instead (below, docs/az.md 90)
    selfplay_leaf_value_view='mover', eval_leaf_value_view='mover', selfplay_view_samples=0.0,
    view_sample_target='next_q',
    # information-set merging (docs/search.md 3.16, docs/az.md 30): 1 = the seat's trees merge their nodes by the
    # root decider's observation (single-observer information-set MCTS inside the tree: the other seat's nodes
    # subset-armed over the union of its sampled worlds' options, the root decider's next decision one node whatever
    # the other seat was dealt). selfplay_infoset_merge: self-play's seat, every search of it (full, fast, minor;
    # its records, root values and resignation read the root as before; a remote worker whose checkout does not
    # merge is refused); needs selfplay_leaf_value_view 'root'. eval_infoset_merge: every evaluation seat; needs
    # eval_leaf_value_view 'root'; its moves change, so the Elo pool's name gets '-ism'. 0 = off (the default:
    # today's searches, bit for bit)
    selfplay_infoset_merge=0, eval_infoset_merge=0,
    # the root's belief (docs/search.md 3.8, docs/az.md 18): a full search of the seat asks the network's
    # auxiliary head once for the root's prediction of the hidden cards (one extra row: the root's own
    # features, the decider's view) and deals every simulation's world by it - the game's
    # `determinize_with`, weights clip((belief / uniform)^tilt, 1/belief_clip, belief_clip) - but a
    # belief_mix share dealt uniformly; belief_fast 1: fast and minor searches too. selfplay_belief_tilt:
    # self-play's seat (a league opponent's too); eval_belief_tilt: every evaluation seat (its moves
    # change: the Elo pool's name gets '-b<tilt>...'). Needs the auxiliary head (a checkpoint without it
    # is refused: net.HeadMissing). 0 = off (the default: today's searches, bit for bit)
    selfplay_belief_tilt=0.0, eval_belief_tilt=0.0, belief_clip=20.0, belief_mix=0.0, belief_fast=0,
    # per-target tilts of the root's belief (docs/search.md 3.8.1, docs/az.md 38): {target: alpha} - an auxiliary
    # target of the game the seat's deal tilts by its own alpha (MTG Zero: 'deck', its whole unseen deck); a seat
    # with one > 0 asks the belief even with its <pre>_belief_tilt 0 (belief_clip / _mix / _fast apply). {} = none
    # (the default: today's searches, bit for bit). The Elo pool's name gets '-t<target><alpha>'
    selfplay_belief_tilts={}, eval_belief_tilts={},
    # value choices (docs/search.md 3.17, docs/az.md 39): at a decision the game marks (`SearchGame::value_choice`:
    # MTG Zero's sealed deck choice) a network seat values each option by the network's value from its own view of
    # the state one decision on, averaged over <pre>_value_choice_worlds worlds (a one-ply lookahead whose rows go in
    # the batches), and takes the best mean (temperature 0) or draws by softmax(mean / <pre>_value_choice_temp);
    # never recorded (the network cannot see the options). The Elo pool's name gets '-vc<worlds>[t<temp>]'. 0 worlds
    # = off (the default: the decision searched as any other, today's searches bit for bit)
    selfplay_value_choice_worlds=0, selfplay_value_choice_temp=0.0, eval_value_choice_worlds=0, eval_value_choice_temp=0.0,
    # an eval job's rows carry their games' records (docs/az.md 50; zero-farm analysis campaigns): every real move, the
    # seat, result and setup of each game, replayed on the desktop. Native eval jobs only (the worker's
    # `evaljob`); a Python match refuses it. 0 = off (the default: the rows of before)
    eval_trace=0,
    # readers (docs/az.md 36): the game package's `readers`, each turned on by its run setting
    # `reader_<target>` (default 0 = off: the network of before) - a small branch of the network reading
    # declared features, trained by its auxiliary target's loss (aux_<target>_w > 0), its prediction an
    # input of the trunk. reader_detach 1: the prediction enters the trunk detached (only the auxiliary
    # loss trains the reader); 0: the trunk's losses train it too
    reader_detach=1,
    # the root search (docs/search.md 3.7, docs/az.md 19): 'puct' (the default: today's searches, bit
    # for bit) | 'gumbel' = Gumbel AlphaZero's root (Danihelka et al. 2022) - Gumbel noise per root
    # option and sequential halving over the gumbel_m options of highest noise + log-prior, the
    # completed-Q sigma of the 'cq' target; the move is the halving's winner (it replaces root Dirichlet
    # noise, temperature sampling and the move rule *_select; PUCT stays below the root). Every search
    # of the seat is one (full, fast, minor). selfplay_root_search: self-play's seat (needs
    # policy_target 'cq': the target shares its sigma, cq_c_visit / cq_c_scale); its first temp_moves
    # searched decisions of a game get noise of scale selfplay_gumbel_scale (1 = sampling from the
    # improved policy, the paper's), later ones none. eval_root_search: every evaluation seat (sigma =
    # the evaluation rule's transform, eval_select_c_* else cq_c_*; noise eval_gumbel_scale, 0 =
    # deterministic, the default) - its moves change, so its Elo pool is 'gumbel-m<m>...'. Exclusive with
    # the root minimum visits of the same side (sequential halving already visits every considered option)
    selfplay_root_search='puct', eval_root_search='puct', gumbel_m=16, selfplay_gumbel_scale=1.0,
    eval_gumbel_scale=0.0,
    # the game spec of every match that records nothing (vs the yardstick, vs random, Elo, the
    # reference games); '' = the game package's evaluation spec for the self-play spec
    # (GamePackage.eval_specs; MTG: a fixed deck set, self-play random decks), else the spec
    eval_spec='',
    # cheaper Elo (CPU runs): each checkpoint plays the first `elo_opponents` of the checkpoints
    # 1, 2, 4 ... 32 evaluations back (x eval_every iterations; 0 = all), at elo_sims (0 = eval_sims);
    # elo_together = 1 plays an iteration's Elo matches in one driver (larger network batches, other
    # seeds). elo_offsets ('1,2,4,8'; '' = the evaluations back above): each evaluated checkpoint plays
    # the checkpoints that many ITERATIONS back instead, whatever eval_every (every iteration writes
    # one; elo_opponents is not used): the ones never evaluated are rated through these games only
    # and are never models/best.pt (docs/az.md 5)
    # elo_games 0: no checkpoint-against-checkpoint Elo matches at all - with elo_anchors, the anchor games only
    # (docs/az.md 56.2)
    elo_opponents=0, elo_sims=0, elo_together=0, elo_offsets='',
    # fixed anchors (docs/az.md 20.1): frozen checkpoints ('path' or 'label=path', comma-separated; '' =
    # off: nothing changes) every evaluated checkpoint of the pool plays elo_anchor_games games against
    # (at elo_sims; those of iteration >= elo_anchor_from, 0 = all of the pool's, the older ones caught up
    # first). Their ratings are FIXED: the first anchor's at elo_anchor_elo, each later one's once, from
    # elo_anchor_calib_games games against each anchor before it, kept in the pool's results.json
    # ('anchors': with each file's sha256 - another file under the label is refused). A Bradley-Terry fit
    # over the pool's whole results with them fixed rates every player: 'elo_anchored' in the metrics (and
    # evals.jsonl), the pool's anchored.json, a log line. elo_paired 1: every Elo match (offsets, anchors,
    # calibration) is played as paired games (docs/az.md 20.3: games 2k and 2k + 1 share their deal with
    # the seats swapped; even game counts). Single-game runs only
    elo_anchors='', elo_anchor_games=100, elo_anchor_elo=1000.0, elo_anchor_calib_games=200, elo_anchor_from=0,
    elo_paired=0,
    # held-out losses (docs/az.md 20.2, zero/heldout.py): the shards of a frozen set (comma-separated
    # files or directories; '' = off, nothing changes) on which every evaluated checkpoint's value and
    # policy losses are measured ('heldout' in the metrics, a log line), on heldout_device ('' = the
    # train_device); computed here, also with eval_remote
    heldout_shards='', heldout_device='',
    # evaluation on another machine (a name in the game package's `remotes`, 'local' for tests;
    # '' = here): the loop queues each evaluated checkpoint and keeps training (zero.remote)
    eval_remote='',
    # ... or on the farm: eval_remote 'pool:<farm run>' (zero/eval_pool.py, docs/az.md 65; a farm run of its own, never
    # the self-play pool's) plays every match of the evaluation as an eval batch of that farm run, with the farm pool's
    # settings (pool_build, pool_runtime, pool_worker, pool_url, pool_key, pool_farm_release, pool_expires_days,
    # pool_min_agent, pool_alternates, pool_alt_vendor, pool_priority, pool_needs_ram_mb, pool_export); the games of a
    # batch the farm has not delivered eval_pool_deadline_s seconds after it was put are played here by pool_worker on
    # the same graphs with eval_pool_threads threads (0 = no deadline: wait for the farm); eval_pool_spot of the farm's
    # games are replayed through the engine; the batches' games per lease ('auto' or n) and the seconds between polls.
    # Unused unless eval_remote names a pool
    eval_pool_deadline_s=1800.0, eval_pool_threads=4, eval_pool_spot=0.05, eval_pool_games_per_lease='auto',
    eval_pool_poll_s=20.0,
    # self-play on another machine too (a name in the game package's `remotes`, 'local' for tests;
    # '' = off; zero.remoteplay, docs/az.md 5.3): both machines pull the iteration's games (`games`
    # in total) from one shared queue with the same checkpoint, its shards join data/iter_i/; worker
    # processes there (0 = the remote's `procs`), seconds the end of a phase waits for its last
    # shards, and (co-training: the resolver's setting) seconds of a worker's running time after
    # which an episode it has not finished is requeued here at the latest
    # A comma-separated list of names (or the run directory's `selfplay_remotes` file, one name per line,
    # re-read at every self-play phase: hosts join and leave a live run; the file alone turns remote
    # self-play on): every host its own workers, mirror and shards, one shared queue (docs/az.md 34)
    selfplay_remote='', selfplay_remote_procs=0, selfplay_remote_wait=30.0, selfplay_remote_timeout=3600.0,
    # the zero-farm pool (a `selfplay_remote` name `pool:<farm run>`: friends' idle PCs through the farm's
    # coordinator, zero/farm_pool.py, docs/az.md 45; unused without one): the worker build (required) and its
    # runtime build, that build's signed executable here (its check-config picks the template's settings), the
    # coordinator ('' = zero.farm_def.URL), the generations a farm game may lag (accepted into iteration i while
    # its network >= i - 1 - pool_max_stale), the coordinator's quota per generation (0 = games) and slack, games
    # per lease ('auto' or n), the run's priority on the farm, the RAM a lease needs (0 = the coordinator's
    # default), seconds between result polls, the data key and farm-release ('' = zero.farm_def's), the
    # definitions' expiry in days (0 = never), and the oldest farm agent the run's leases may go to (zero-farm
    # PROTOCOL rev 9; '' = none: 0.2.8 is the first agent that takes records' templates naming split or
    # double-faced cards, rev 8); the farm run's alternates (PROTOCOL rev 11: worker builds of the same engine
    # signed for another runtime pack, e.g. the CUDA pack for NVIDIA PCs; comma-separated build ids, '' = none)
    # and the GPU vendor of those whose pack names none ('' = none), and the games of a GPU lease ('auto' or a
    # number; '' = the key left out: GPU leases sized as before); the farm run's rolling leases (PROTOCOL rev 15:
    # `selfplay.rolling`, a JSON object of inflight / gpu_inflight / block / max_s / flush_s, or 'auto'; staleness
    # then judged per row; 'auto' by default since 2026-11-17, a deliberate change: docs/az.md 54.7 - it matters
    # only with a farm pool attached; '' = off, classic leases as before, and what a worker build without the
    # feature `rolling` needs: the pool refuses such a build while this is set); the graph the pool exports each
    # generation as (zero.onnx_export.GRAPHS: '' the default graph, as before; 'fast' the fast graph - TokenNet's
    # arithmetic, the same interface and answers, a fraction of the CPU time - 'fast-att23', 'fast-matmul'; docs/az.md 63)
    pool_build='', pool_runtime='', pool_worker='', pool_url='', pool_max_stale=1, pool_quota=0, pool_slack=0.1,
    pool_games_per_lease='auto', pool_priority=1.0, pool_needs_ram_mb=0, pool_poll_s=10.0, pool_key='',
    pool_farm_release='', pool_expires_days=30, pool_min_agent='0.2.8', pool_alternates='', pool_alt_vendor='',
    pool_gpu_games_per_lease='', pool_rolling='auto', pool_export='', pool_variants='',
    # with selfplay_local 0, the pool counts as a remote taking work while a valid game arrived within this many
    # seconds (this machine then only trains; when the farm goes quiet it plays again: the run never stalls)
    pool_live_s=900.0,
    # with selfplay_local 0, the pool also counts as taking work for pool_live_s after the trainer's start and after
    # each generation it registers, until a game arrives (docs/az.md 84: no local burst while the farm's first leases
    # start). False = only a game counts, as before
    pool_live_start=False,
    # why the run's self-play stays on this machine although a published farm build exists for its commit (the game
    # package's `farm_build`; docs/az.md 70): free text, logged at every start. Required at a fresh start and at a fork's
    # first start when there is such a build and self-play names no farm pool ('' there: refused, exit 78); a resumed
    # run only warns. Trainer-only (no worker reads it). '' = none given (a run without a published build needs none)
    selfplay_local_reason='',
    # selfplay_local 0 = while at least one remote worker takes work, this machine's driver takes no
    # games (the run's machine only trains: an actor / learner split); with none (all offline, backing
    # off, refused, or no host listed) it plays the quota itself, so the run never stalls. 1 = this
    # machine always takes its share, as before (docs/az.md 34)
    selfplay_local=1,
    # the shared queue (zero/workqueue.py): each machine's in-flight cap in iterations of its own
    # throughput (its measured share of the iteration's games or matches x this: 1 = a game it starts
    # finishes within about one iteration); co-training: a worker backing off this many seconds
    # gives its outstanding matches back (requeued here), and a match outstanding on a worker longer
    # than this many of its expected latencies is requeued (at least 120 s, at most
    # selfplay_remote_timeout; 0 = the timeout only); linger 1 = the workers keep playing with their
    # checkpoint while the run trains (those games count for the next iteration, one checkpoint stale)
    selfplay_remote_inflight=1.0, selfplay_remote_giveback=30.0, selfplay_remote_overdue=3.0,
    selfplay_remote_linger=0,
    # selfplay_local_linger 1 = this machine's self-play driver plays on too while the run trains (on a
    # thread, its network batches on a CUDA stream of their own beside the training's): new games up to
    # its cap, and the games in flight carried over finish with the checkpoint they began with; the games
    # finished then count for the next iteration (its quota takes them first), one checkpoint stale - as
    # a remote's lingering games. Needs selfplay_remote (the shared queue); single-game runs without the
    # self-play league. 0 = this machine's self-play waits while the run trains, as before
    selfplay_local_linger=0,
    # shard_writer_thread 1 = self-play's training records are converted and written into shards on a thread of
    # their own (zero/shardthread.py, docs/az.md 31): the thread that drives the search only takes them from the
    # driver (SearchDriver.take_records: moved, not copied) and queues them, at most shard_writer_queue_mb MB (it
    # waits while the queue is full; metrics selfplay.shard_writer). The same shards byte for byte, but the caller's
    # timing changes which games finish when (a rolling or shared quota's games). This machine's self-play, the
    # local linger and the remote workers (their config's); single-game runs. 0 = the samples taken, converted
    # and written between batches, as before
    shard_writer_thread=0, shard_writer_queue_mb=4096,
    # game_records 1 = every self-play game an iteration's quota accepts - this machine's, the remote workers', the farm
    # pool's - is kept as what replays it (its seed, every real move, its setup, spec, outcome and networks) in
    # <run>/records/iter_NNNN/*.jsonl.gz, outside the training window, for a game database (zero/gamerec.py, docs/az.md
    # 59). Read from the driver's game log (SearchDriver.set_game_log): the same games, search and shards, byte for
    # byte. 0 = no records, as before. With it every other game the run plays is kept too (docs/az.md 59.3): its
    # evaluations' (the yardstick and random games 'eval', the Elo matches 'elo', the anchors' games and calibrations
    # 'anchor', the reference games 'ref'; a remote evaluation's copied back from its mirror) in
    # <run>/records/<kind>/iter_NNNN/, each record naming both players and their seats
    game_records=0,
    # branched self-play games and archive starts (zero/forks.py, docs/az.md 24, docs/search.md 2.11):
    # selfplay_branch p = a share p of the games each spawn one branch game from a copy of their state at
    # a uniformly drawn decision of theirs: 1..selfplay_branch_moves deviation moves sampled from the
    # network's priors at temperature selfplay_branch_temp (never recorded), then normal self-play, its
    # rows' z its own outcome; a branch counts as one of the iteration's games. selfplay_archive = an
    # archive file ('zero-archive/1', built for the run's spec by the game's own tool): a share
    # selfplay_archive_p of the games start from one of its positions instead of a new deal. 0 / '' =
    # off: nothing changes. Single-game runs without the league; branching needs rolling self-play
    # (selfplay_branch_differ 1: a branch's first deviation never the game's own move there)
    selfplay_branch=0.0, selfplay_branch_moves=3, selfplay_branch_temp=2.0, selfplay_branch_differ=0, selfplay_archive='',
    selfplay_archive_p=0.1,
    # near-tie branches (docs/az.md 72, docs/search.md 2.11.1; with selfplay_branch > 0 only): selfplay_branch_rule
    # 'neartie' draws the branch point among decisions where the search could not separate the move played from a
    # credible runner-up - visits >= selfplay_branch_n_min, prior >= selfplay_branch_p_min, |Q gap| <=
    # selfplay_branch_eps, the played move's Q in [selfplay_branch_q_lo, selfplay_branch_q_hi] - and the branch plays
    # that runner-up (one deviation), then normal self-play; a branch that reaches one of its game's later states
    # (the game's merge_key) ends there with the game's outcome. 'uniform' = the branched games above
    selfplay_branch_rule='uniform', selfplay_branch_eps=0.02, selfplay_branch_n_min=4, selfplay_branch_p_min=0.02,
    selfplay_branch_q_lo=0.1, selfplay_branch_q_hi=0.9,
    # kind branches (docs/az.md 89, docs/search.md 2.11.2; with selfplay_branch > 0 only): selfplay_branch_rule 'kind'
    # draws the branch point among the decisions of the classes selfplay_branch_tags ('2' or '2,43': the game's
    # SearchGame::decision_tag values; MTG Zero: 1 + DecisionKind, the mulligan 2) and the branch plays another option
    # there (uniform among those branch_alt_ok accepts), then normal self-play with its own outcome
    selfplay_branch_tags='',
    # ... except a batch-bound machine's (its network batches grow with its games in flight, so a
    # smaller cap only starves it: 'auto' = this machine's driver inferring on CUDA / MPS and every
    # remote worker, whatever its device - docs/az.md 56.1; 'local' | 'remote' | 'all' | 'none'): its
    # slots while its games take at most this many iterations (its throughput share x this; 1 = as the
    # others)
    selfplay_remote_batch='auto', selfplay_remote_batch_inflight=2.0,
    infer_device='cpu', train_device='cpu', seed=0,
    # network batches evaluated concurrently on this many Python threads (CPU: small networks
    # whose ops cannot keep the cores busy; give the driver as many `groups`); 1 = inline
    infer_workers=1,
    # infer_token_chunks N > 1 = a token network's CUDA graphs run each batch as at most N chunks of its rows
    # sorted by their token counts, each padded to its own longest row instead of the batch's (docs/az.md 43.11):
    # the same rows, their answers moved by float32 rounding (a row's outputs depend on its batch's shape). 0 / 1 =
    # each batch whole, as before
    infer_token_chunks=0,
    # infer_precision 'bf16' | 'tf32' = the run's CUDA evaluators (self-play, its league seats, its evaluation and Elo
    # matches; not a remote worker's) compute in bfloat16 autocast / with TF32 matmuls (docs/az.md 57): their answers
    # move by that rounding. 'fp32' = float32, as before
    infer_precision='fp32',
    # train_tf32 1 = the training step's float32 matmuls as TF32 on CUDA (docs/az.md 57); 0 = float32, as before
    train_tf32=0,
    # dup_action_reduce 'max' = the run's token network scores an action two of its tokens claim (two equal cards'
    # identity action) by the largest claim, the same on every device and in the farm's export (docs/az.md 58): a
    # network property - a new run's network is built with it, a fork's / resumed run's checkpoint gets it at its next
    # training (its weights untouched), every checkpoint it trains carries it. 'legacy' = the plain scatter of before
    # (undefined on CUDA which claim survives) and leaves a checkpoint's own rule as it is
    dup_action_reduce='legacy',
    # sparse 1 = the run's drivers (self-play and matches) send sparse network batches (each row's
    # non-zero features, DriverCfg::sparse, docs/search.md 2.2): the same rows, games and samples; a
    # token network's CUDA graphs scatter them on the device instead of the host copying the dense
    # rows (docs/az.md 10.6), other evaluators densify them. 0 = dense batches, as before
    sparse=0,
    # eval_cache N > 0 = every network seat of the run (self-play and evaluation) keeps its game's network
    # answers, at most N per game, by a hash of each row's features and options: a row the game already
    # sent is answered from the cache instead of sent (docs/search.md 3.12, docs/az.md 25: the same
    # answers up to the network's float rounding at another batch shape). 0 = off, as before
    eval_cache=0,
    # self-play resignation with a no-resign share (zero/resign.py, docs/az.md 27, docs/search.md 3.14; KataGo's):
    # selfplay_resign_t t > 0 = a self-play game ends when selfplay_resign_k consecutive full searches of its
    # seats (the recorded ones, never fast or minor) found one seat's root win estimate >= 1 - t - the same seat
    # each time -, scored as that seat's win, every record kept (z the resignation's); a share
    # selfplay_resign_noresign of the games (a hash of seed and game: no stream moves) never resigns and reports
    # where it would have (the live wrong-resignation rate, `selfplay.resign`; 1 = a dry run). Evaluations never
    # resign. 0 = off: nothing changes. Two-player single-game runs without the league
    selfplay_resign_t=0.0, selfplay_resign_k=5, selfplay_resign_noresign=0.1,
    # co-training (zero/cotrain.py, docs/az.md 11): the resolver game whose episodes decide this
    # game's deferred terminals ('' = a single-game run: the loop of this module), its settings
    # (a dict of these same settings - game, spec, network, search, training, evaluation; 'preset'
    # names one - saved nested in config.json), the checkpoint its network starts from ('' =
    # fresh; a single-game run's checkpoint works), its episodes in flight in self-play (0 = its
    # `conc`), the backpressure (resolver episodes queued or playing at which this game's
    # self-play waits; 0 = 2 x in flight), and how often this game's evaluation also plays its
    # episodes with the resolver's network (evaluated iterations that are multiples of it; the
    # others play them with the resolver's yardstick; 0 = never), and where those events are played
    # (draft_eval_net_remote: a name in the game package's `remotes`, 'local' for tests; '' = here;
    # zero.remote's `evalnet`, docs/az.md 11.7)
    resolver='', resolver_cfg={}, resolver_init='', resolver_conc=0, pending_max=0, draft_eval_net_every=4,
    draft_eval_net_remote='',
    # the self-play league (zero/league.py, docs/az.md 14): this share of the self-play games puts a
    # past checkpoint of the run in one seat (0 = off: every game the current network's mirror, as
    # before); the pool it is picked from (raw iteration offsets back from the network that
    # self-plays, those that exist, or 'all'), past checkpoints per iteration (one evaluator key
    # each) and how they are picked ('uniform' | 'pfsp': weighted by how often each still beats the
    # current network). Only the current network's decisions become samples. Single-game runs only.
    # selfplay_league_fixed: FIXED opponents instead of the pool - frozen checkpoints ('path' or
    # 'label=path', comma-separated; '' = off: the pool), each copied once into <run>/league/<label>.pt
    # with its sha256 recorded (league/fixed.json; another file under a recorded label is refused), the
    # slots playing those copies (docs/az.md 14.7: a best-response run, selfplay_league 1.0)
    selfplay_league=0.0, selfplay_league_pool=L.DEFAULT_POOL, selfplay_league_slots=1, selfplay_league_pick='uniform',
    selfplay_league_fixed='',
)

PRESETS = {
    # end-to-end check in about a minute (tests, smoke runs)
    'toy-smoke': dict(iters=2, games=48, conc=48, sims=8, sims_fast=4, hidden=32, blocks=1, batch=64,
                      eval_games=16, eval_sims=4, eval_random_games=8, elo_games=8, ref_games=16,
                      min_window_samples=0, threads=2, min_steps=10, lr_warmup_steps=0),
    # the toy proof run (docs/az.md 6): the yardstick is the toy heuristic played through the
    # EXTERNAL seat path (Python, zero/toybots.py), as the JS bot is for Caverna and Glass Road
    'toy-1': dict(iters=24, games=600, conc=300, sims=64, sims_fast=16, p_full=0.25, temp_moves=16,
                  hidden=128, blocks=3, batch=512, reuse=4.0, lr=1e-3, lr_warmup_steps=100,
                  window=6, window_grow=1, min_window_samples=10_000, yardstick='ext:toyheur',
                  eval_games=400, eval_sims=32, eval_random_games=100, elo_games=100, ref_games=1000, threads=4),
    # co-training on the toys (docs/az.md 11): 2v2 toy_team events (games = events resolved per
    # iteration) whose four matches are toy games played by the toy network, both trained here
    'toy-cotrain-smoke': dict(game='toy_team', players=[4], yardstick='greedy', iters=2, games=8, conc=16, sims=8,
                              sims_fast=4, hidden=32, blocks=1, batch=64, eval_games=8, eval_sims=4,
                              eval_random_games=4, elo_games=4, ref_games=8, min_window_samples=0, threads=2,
                              min_steps=10, lr_warmup_steps=0, resolver='toy', resolver_conc=16,
                              resolver_cfg={'preset': 'toy-smoke', 'yardstick': 'heuristic', 'conc': 16,
                                            'eval_games': 8, 'eval_random_games': 4, 'elo_games': 4, 'ref_games': 8}),
}
# The core's toy presets; a game package adds its own (GamePackage.presets: caverna-smoke /
# caverna-2p / caverna-2p-cq, glassroad-smoke / glassroad-2p / glassroad-2p-cq) and may override
# DEFAULTS (GamePackage.defaults). Both dicts are updated in place, so `from zero.run import
# DEFAULTS` sees the package's view.
_CORE_DEFAULTS = dict(DEFAULTS)

# The search settings of a NEW run of a hidden-information game (GamePackage.hidden_info; docs/az.md 90, the setting
# since 2026-12-19): root-view leaf values in self-play and in every evaluation, and value-only samples for half of the
# recorded decisions (MTG Zero's Delver line's values since 2026-10-29), so the value head learns the views the
# root-view leaves ask it for. 'mover' (DEFAULTS) stays a perfect-information game's setting - the cheaper equivalent
# there - and what a run that recorded it (or recorded no such key: a run of before the setting) keeps.
HIDDEN_INFO_DEFAULTS = dict(selfplay_leaf_value_view='root', eval_leaf_value_view='root', selfplay_view_samples=0.5)


def hidden_info_defaults(cfg, saved, given, preset):
    """cfg (resolved, its game resolved) with HIDDEN_INFO_DEFAULTS filled in, in place, when its game is one of the
    active package's hidden-information games (GamePackage.hidden_info) and there is no run config (`saved` empty: a
    new run's first start): each key that neither the flags given now nor the preset set. A run config - any, whatever
    it holds - keeps every value it has, and a key it lacks stays DEFAULTS' (the value its run played with; also what
    zero.h2h reads from a config's missing key). Returns the keys filled in."""
    if saved or cfg.get('game') not in package.active().hidden_info:
        return []
    filled = [k for k in HIDDEN_INFO_DEFAULTS if k not in given and k not in saved and k not in PRESETS.get(preset, {})]
    for k in filled:
        cfg[k] = HIDDEN_INFO_DEFAULTS[k]
    return filled


ROOT_VIEW_KEYS = ('selfplay_leaf_value_view', 'eval_leaf_value_view')


def root_view_refusal(cfg, saved=None, given=None):
    """The refusal (a message) of a run whose game is root-view-only (`SearchGame::ROOT_VIEW_ONLY`, docs/az.md 93) and
    whose resolved settings `cfg` search with 'mover' - a recorded config's value, a flag's, a preset's - else None. A
    recorded run config (`saved`, non-empty) that lacks a key played with 'mover' (DEFAULTS' value when it was made):
    refused too, whatever a preset says now, unless a flag given now (`given`) sets it. Never switched silently:
    tools/root_view_migrate.py moves a recorded run on purpose."""
    from .mcts import root_view_only
    game = cfg.get('game')
    if not game or not root_view_only(game):
        return None
    saved, given = saved or {}, given or {}

    def view(k):
        if saved and k not in saved and k not in given:
            return 'mover'                          # (the value the recorded run played with)
        return cfg.get(k, 'mover')
    bad = [f'{k} {view(k)!r}' for k in ROOT_VIEW_KEYS if view(k) != 'root']
    if not bad:
        return None
    return (f"leaf_value_view 'mover' refused: {game} searches only with root-view leaf values (SearchGame::"
            f"ROOT_VIEW_ONLY, docs/az.md 93), and this run's settings have {', '.join(bad)}. A run config that recorded "
            f"'mover' moves on purpose with: python tools/root_view_migrate.py <run> (root view + value-only samples "
            f"0.5, logged in the run); a new run or a flag: --selfplay-leaf-value-view root --eval-leaf-value-view root")


def leaf_view_note(cfg, saved):
    """The start's log line about the run's leaf values when its game is of hidden information (docs/az.md 90), or
    None: a new run says it got the hidden-information defaults, a recorded run that keeps 'mover' says so (pinned by
    its config; how to adopt root view)."""
    if cfg.get('game') not in package.active().hidden_info:
        return None
    sp, ev = cfg.get('selfplay_leaf_value_view', 'mover'), cfg.get('eval_leaf_value_view', 'mover')
    vs = cfg.get('selfplay_view_samples', 0.0)
    now = f'self-play {sp}, evaluation {ev}, value-only samples {vs}'
    if not saved:
        return f'LEAF VALUES ({cfg["game"]}, a hidden-information game; a new run): {now} (docs/az.md 90)'
    if 'mover' in (sp, ev):
        return (f'LEAF VALUES ({cfg["game"]}, a hidden-information game): {now} - as this run recorded (a recorded run '
                f'keeps its settings); new runs of the game default to root view + value-only samples 0.5: a fork '
                f'adopts them with --set selfplay_leaf_value_view=root eval_leaf_value_view=root '
                f'selfplay_view_samples=0.5 (docs/az.md 90)')
    return None
_CORE_PRESETS = dict(PRESETS)


def apply_package(pkg):
    """The game package's run presets and DEFAULTS overrides (zero.package.register calls this;
    so does importing this module), and the weight setting of each of its auxiliary targets
    (`aux_<name>_w`, default 0 = off; docs/az.md 15), and the package's own run settings
    (`GamePackage.settings`, docs/az.md 40; a name the core already has is an error). Unknown setting
    names are an error."""
    known = dict(_CORE_DEFAULTS, **pkg.aux_settings(), **pkg.reader_settings())
    # the package's own run settings (GamePackage.settings, docs/az.md 40): new names only
    clash = sorted(set(getattr(pkg, 'settings', {})) & set(known))
    if clash:
        raise ValueError(f'{pkg.name}: the package\'s settings {clash} are run settings of the core already '
                         f'(names of the core\'s, an auxiliary target\'s or a reader\'s)')
    known.update(getattr(pkg, 'settings', {}))
    bad = sorted(set(pkg.defaults) - set(known))
    if bad:
        raise ValueError(f'{pkg.name}: unknown run settings in defaults: {bad}')
    for name, p in pkg.presets.items():
        bad = sorted(set(p) - set(known))
        if bad:
            raise ValueError(f'{pkg.name}: preset {name!r} has unknown settings {bad}')
        if 'game_layout' in p:
            raise ValueError(f'{pkg.name}: preset {name!r} sets game_layout: a run records it at its first start '
                             f'(docs/az.md 73: a preset fills the missing settings and would move an old run '
                             f'onto a new layout)')
    if 'game_layout' in pkg.defaults:
        raise ValueError(f'{pkg.name}: defaults set game_layout (docs/az.md 73: a run records it at its first start)')
    DEFAULTS.clear()
    DEFAULTS.update(known)
    DEFAULTS.update(pkg.defaults)
    PRESETS.clear()
    PRESETS.update(_CORE_PRESETS)
    PRESETS.update(pkg.presets)


apply_package(package.active())


def utf8_console():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding='utf-8', errors='replace')
        except Exception:                          # noqa: BLE001
            pass


def below_normal():
    """Long jobs share the desktop: yield the CPU."""
    try:
        import psutil
        p = psutil.Process()
        p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == 'nt' else 10)
    except Exception:                              # noqa: BLE001
        pass


def log(run, msg):
    line = time.strftime('%H:%M:%S ') + msg
    print(line, flush=True)
    with open(os.path.join(run, 'log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def model_path(run, i):
    return os.path.join(run, 'models', f'iter_{i:04d}.pt')


def latest_iter(run):
    its = [int(os.path.basename(p)[5:9]) for p in glob.glob(os.path.join(run, 'models', 'iter_[0-9][0-9][0-9][0-9].pt'))]
    return max(its) if its else None


def read_metrics(run):
    p = os.path.join(run, 'metrics.jsonl')
    if not os.path.exists(p):
        return []
    with open(p, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def append_metrics(run, m):
    with open(os.path.join(run, 'metrics.jsonl'), 'a', encoding='utf-8') as f:
        f.write(json.dumps(m) + '\n')


def lr_at(cfg, it):
    return max(cfg['lr_min'], cfg['lr'] * 0.5 ** ((it - 1) // cfg['lr_halve_every']))


def value_q_at(cfg, it):
    w = cfg['value_q_warmup']
    return cfg['value_q'] * (min(1.0, it / w) if w else 1.0)


def opt_state_mismatch(model, state, params=None):
    """An optimizer state dict (AdamW's) that does not fit `model` (or the parameter list `params`)
    -> why (the first parameter whose moments have another shape, or the parameter count), else
    None. torch's own load_state_dict checks the counts only."""
    params = list(model.parameters()) if params is None else list(params)
    groups = state.get('param_groups') or []
    n = sum(len(g.get('params', [])) for g in groups)
    if n != len(params):
        return f'{n} parameters, the network has {len(params)}'
    ids = [i for g in groups for i in g.get('params', [])]
    for i, p in zip(ids, params):
        for k, v in (state.get('state', {}).get(i) or {}).items():
            if torch.is_tensor(v) and v.dim() > 0 and tuple(v.shape) != tuple(p.shape):
                return f'{k} of parameter {i}: {tuple(v.shape)}, the parameter {tuple(p.shape)}'
    return None


# a gate still exactly 0 after this many training steps whose batches held its segment's tokens: a warning in the
# run's log and `train.tail.gates_stuck` (docs/az.md 43.6)
GATE_STUCK_STEPS = 100


def gated_rows(model, W):
    """Per gated segment of `model` (`TokenNet.gated`, in order) a bool [W.N] of the window's rows holding its tail
    tokens; [] for a network without gates or a window without tails."""
    gated = list(getattr(model, 'gated', None) or [])
    if not gated or getattr(W, 'tail', None) is None:
        return []
    return [W.tail.rows_with_seg(j) for j in gated]       # (a Tail's or a PTail's: its stores, docs/az.md 88)


def stuck_gates(gates, steps):
    """The gated segments whose gate (`TokenNet.gates()`: {name: g}) is still exactly 0 after GATE_STUCK_STEPS training
    steps that held their tokens (`steps`, in the same order) -> [name, ...]."""
    return [n for (n, g), k in zip(gates.items(), steps) if g == 0.0 and k >= GATE_STUCK_STEPS]


def match_opt_groups(state, pgroups):
    """Which of the parameter groups `pgroups` (lists of parameters) an optimizer state dict's groups belong
    to, in the saved order -> [an index of `pgroups` per saved group], or None when a saved group fits none
    (docs/az.md 37: the network of a widened head has the groups of before and new ones, the order of
    history). Each saved group takes the first group not taken with as many parameters whose moments have
    their shapes (a parameter never stepped has none: its count decides)."""
    groups = state.get('param_groups') or []
    st = state.get('state', {})
    taken = []
    for g in groups:
        ids = list(g.get('params', []))
        for j, pg in enumerate(pgroups):
            if j in taken or len(pg) != len(ids):
                continue
            if all(tuple(v.shape) == tuple(p.shape) for i, p in zip(ids, pg) for v in (st.get(i) or {}).values()
                   if torch.is_tensor(v) and v.dim() > 0):
                taken.append(j)
                break
        else:
            return None
    return taken or None


def window_iters(cfg, it):
    return min(cfg['window'], 1 + it // 2) if cfg['window_grow'] else cfg['window']


def minor_metrics(st, st0, results, exact):
    """A self-play phase's minor decisions (self-play seats with sims_minor) from its driver's counter: `minor_per_game`
    over the finished games when `exact` - the phase's driver started and finished every game it played (a fresh,
    non-rolling driver) -, else `minor`, the phase's count over every game in flight (a rolling driver's games carry
    over between phases: its counter and its finished games are not the same games; docs/az.md 47.9)."""
    minor = st.get('minor', 0) - ((st0 or {}).get('minor', 0))
    return {'minor_per_game': minor / max(1, len(results))} if exact else {'minor': minor}


def summarize(rows):
    """rows: (score, margin, rounds, over) of the evaluated player."""
    n = len(rows)
    if not n:
        return {'win': 0.0, 'se': 0.0, 'margin': 0.0, 'games': 0, 'score': 0.0}
    w = sum(r[0] for r in rows) / n
    return {'win': round(w, 4), 'se': round(math.sqrt(max(w * (1 - w), 1e-9) / n), 4),
            'margin': round(sum(r[1] for r in rows) / n, 2), 'games': n, 'score': sum(r[0] for r in rows),
            'rounds': round(sum(r[2] for r in rows) / n, 2), 'unfinished': sum(1 for r in rows if not r[3])}


class Run:
    def __init__(self, run, cfg, pause=None):
        self.run, self.cfg, self.pw = run, cfg, pause
        self.info = G.info(cfg['game'])
        self.yard = cfg['yardstick']
        self.remote = None                         # zero.remote.RemoteEval when eval_remote is set
        self.rsp = None                            # zero.remoteplay.RemotePlay when selfplay_remote is set
        self.roll = None                           # rolling driver + its evaluator
        self.roll_ev = None
        self.roll_spec = None                      # the rolling driver's spec (selfplay_specs, docs/az.md 40)
        self.roll_rows = None                      # ... its specs per seat-table row (league_specs, docs/az.md 14.8)
        self.wcache = None                         # zero.data.WindowCache with window_cache
        # the self-play league (zero/league.py): None when selfplay_league is 0 (nothing changes)
        self.league = L.League(self) if L.enabled(cfg) else None
        self.roll_kinds = None                     # the rolling driver's table: each entry's league game
        self.roll_evs = None                       # ... and its evaluators by key (m, L0, ...)
        # auxiliary targets (docs/az.md 15): the game's layout [[name, width, loss], ...] when one of
        # their weights is on, else [] (off: nothing recorded, built or trained)
        self.aux_w, self.aux = aux_settings(cfg, self.info)
        # readers (docs/az.md 36): the game's readers turned on (reader_<target> 1), [] when none is
        self.readers = reader_settings(cfg, self.aux_w)
        self.heldout = None                        # zero.heldout.HeldOut with heldout_shards (loaded once)
        self.anchor_sha = {}                       # anchor path -> ((size, mtime), sha256)
        self.linger = None                         # selfplay_local_linger: the lingering thread's state
        self.writers = []                          # shard_writer_thread: the self-play phase's writer threads
        self._gamerec = None                       # game_records: the run's records writer (gamerecs)
        # branched games and archive starts (zero/forks.py): the self-play driver's settings, None when off
        self.forks = FK.setup(run, cfg)

    def check(self, where=''):
        if self.pw is not None:
            self.pw.check(where)

    def log(self, msg):
        log(self.run, msg)

    # ---------------------------------------------------------------- models
    def new_model(self):
        c = self.cfg
        torch.manual_seed(c['seed'])
        return make_net(self.info, c['game'], c.get('arch', 'mlp'), c['hidden'], c['blocks'], c['ch'], c.get('heads', 4),
                        c.get('ff', 0), aux=self.aux or None, readers=self.readers or None,
                        dup_reduce=c.get('dup_action_reduce', 'legacy') if c.get('arch') == 'tokens' else None)

    def evaluator(self, path):
        m, _ = load(path, self.cfg['infer_device'], game=self.cfg['game'])
        return NetEvaluator(m, self.cfg['infer_device'], workers=self.cfg.get('infer_workers', 1),
                            token_chunks=self.cfg.get('infer_token_chunks', 0),
                            precision=self.cfg.get('infer_precision', 'fp32'))

    def nn_seat(self, key, sims, selfplay=False):
        """A network seat at the run's settings: self-play's, or every evaluation's (no noise, no
        temperature; the move rule eval_select)."""
        c = self.cfg
        if selfplay:
            return G.nn_seat(key, sims, c['c_puct'], True, c['alpha'], c['eps'], c['temp_moves'], c['sims_fast'],
                             c['p_full'], c['chance_k'], c['margin_w'], bool(c['redet']),
                             c.get('policy_target', 'visits'), c.get('cq_c_visit', 50.0), c.get('cq_c_scale', 1.0),
                             sims_minor=c.get('sims_minor', 0) or None, select=c.get('selfplay_select', 'visits'),
                             select_min_visits=c.get('selfplay_select_min_visits', 0),
                             select_c_visit=c.get('selfplay_select_c_visit'), select_c_scale=c.get('selfplay_select_c_scale'),
                             root_min_visits=c.get('selfplay_root_min_visits', 0),
                             root_min_visits_max_actions=c.get('root_min_visits_max_actions', 4),
                             leaf_value_view=c.get('selfplay_leaf_value_view', 'mover'),
                             view_samples=c.get('selfplay_view_samples', 0.0),
                             view_sample_target=c.get('view_sample_target', 'next_q'),
                             root_search=c.get('selfplay_root_search', 'puct'), gumbel_m=c.get('gumbel_m', 16),
                             gumbel_scale=c.get('selfplay_gumbel_scale', 1.0), eval_cache=c.get('eval_cache', 0),
                             cq_prior_w=c.get('cq_prior_w', 1.0),
                             infoset_merge=bool(c.get('selfplay_infoset_merge', 0)),
                             **belief_keys(c, 'selfplay'), **RS.seat_keys(c), **value_choice_keys(c, 'selfplay'),
                             **BU.seat_keys(c), **VT.seat_keys(c), **FT.seat_keys(c), **ESC.seat_keys(c))
        return G.nn_seat(key, sims, c['c_puct'], chance_k=c['chance_k'], margin_w=c['margin_w'], redet=bool(c['redet']),
                         cq_c_visit=c.get('cq_c_visit', 50.0), cq_c_scale=c.get('cq_c_scale', 1.0),
                         select=c.get('eval_select', 'visits'), select_min_visits=c.get('eval_select_min_visits', 0),
                         select_c_visit=c.get('eval_select_c_visit'), select_c_scale=c.get('eval_select_c_scale'),
                         root_min_visits=c.get('eval_root_min_visits', 0),
                         root_min_visits_max_actions=c.get('root_min_visits_max_actions', 4),
                         leaf_value_view=c.get('eval_leaf_value_view', 'mover'),
                         root_search=c.get('eval_root_search', 'puct'), gumbel_m=c.get('gumbel_m', 16),
                         gumbel_scale=c.get('eval_gumbel_scale', 0.0), eval_cache=c.get('eval_cache', 0),
                         infoset_merge=bool(c.get('eval_infoset_merge', 0)), **belief_keys(c, 'eval'),
                         **value_choice_keys(c, 'eval'))

    def check_belief_heads(self, path):
        """With a root belief on (selfplay_ / eval_belief_tilt > 0, docs/az.md 18) the checkpoint at
        `path` must have the auxiliary head for the game's targets: else net.HeadMissing (the run is
        refused, exit 78) - never a search dealing uniformly in silence."""
        from .mcts import belief_tilts
        c = self.cfg
        on = [k for k in ('selfplay_belief_tilt', 'eval_belief_tilt') if float(c.get(k, 0.0) or 0.0) > 0]
        on += [k + 's' for k in ('selfplay_belief_tilt', 'eval_belief_tilt') if belief_tilts(c, k.split('_')[0])]
        if on:
            m, _ = load(path, 'cpu', game=c['game'])
            check_belief_head(m, c['game'], f'{" / ".join(on)} (checkpoint {path})')

    def eval_tag(self):
        """The name of the evaluation seats' move rule ('visits', 'cq', 'cq-n2' ...): the evaluations'
        'select' and their Elo pool (docs/az.md 5.4)."""
        return elo.eval_tag(self.cfg)

    def driver(self, seats, seed, record=False, conc=None, rolling=False, net=0, groups=None, queue_only=False,
               paired=False, spec=None):
        """A driver for self-play (`record`: the run's spec) or a match (eval_spec, if set).
        `queue_only`: a rolling driver that plays only queued setups (co-training). `paired`: games 2k
        and 2k + 1 share their streams (the driver's `paired`, docs/az.md 20.3). `spec`: self-play's
        spec of the phase instead of the run's (`selfplay_spec`, docs/az.md 40)."""
        c = self.cfg
        if spec is not None and not record:
            raise ValueError('driver: a spec of its own is self-play\'s (record)')
        if spec is None:
            spec = c['spec'] if record else (c.get('eval_spec') or package.active().eval_spec_of(c['game'], c['spec']))
        kw = {'queue_only': True} if queue_only else {}
        if paired:
            kw['paired'] = True
        if c.get('sparse'):
            kw['sparse'] = True                    # sparse network batches (docs/search.md 2.2)
        if record and getattr(self, 'aux', None):
            # self-play records the auxiliary targets (docs/az.md 15; getattr: a caller's stand-in Run
            # with only a cfg, e.g. MTG Zero's test of its evaluation specs, has none)
            kw['aux'] = True
        if record and getattr(self, 'forks', None) is not None:
            kw.update(self.forks.kwargs())         # branched games, archive starts (zero/forks.py)
        return G.Driver(c['game'], seats, spec=spec, concurrency=conc or c['conc'], seed=seed, record=record,
                        threads=c['threads'], groups=groups or c['groups'], max_steps=c['max_steps'], rolling=rolling,
                        net=net, **kw)

    def match_groups(self, ext):
        return self.cfg.get('ext_groups', DEFAULTS['ext_groups']) if ext else None

    # ---------------------------------------------------------------- self-play
    def shard_thread(self, drv, writer, on_item=None):
        """shard_writer_thread (docs/az.md 31): the phase's ShardWriter on a writer thread of its own (a
        zero.shardthread.ThreadedShardWriter the phase feeds with `drv.take_records()`; `on_item(s)`: run
        there on each converted sample dict) - else None, the synchronous writer of before."""
        c = self.cfg
        if not c.get('shard_writer_thread'):
            return None
        if not hasattr(drv, 'take_records'):
            raise RuntimeError('shard_writer_thread: this engine module has no SearchDriver.take_records (built '
                               'from an older zero-core): rebuild it (tools/build_py.sh)')
        tw = ThreadedShardWriter(writer, max_bytes=float(c['shard_writer_queue_mb']) * MB, on_item=on_item)
        self.writers.append(tw)
        return tw

    def selfplay(self, it):
        """Iteration `it`'s self-play (`_selfplay`). An exception on the way out (PAUSE, an error) stops the
        phase's shard writer thread first (shard_writer_thread): the shard it is writing is completed, the
        rest dropped - the iteration is replayed - and no thread outlives the phase."""
        try:
            return self._selfplay(it)
        except BaseException:
            for tw in self.writers:
                tw.abort()
            if getattr(self, '_gamerec', None) is not None:
                self._gamerec.abort()              # (no DONE.json: the iteration's records are played again)
            raise
        finally:
            self.writers = []

    def gamerecs(self):
        """game_records (docs/az.md 59): the run's records writer (zero.gamerec.Records), None when off. (getattr: a
        caller's stand-in Run with only a cfg has none.)"""
        if not self.cfg.get('game_records'):
            return None
        if getattr(self, '_gamerec', None) is None:
            self._gamerec = GR.Records(self.run, self.log)
        return self._gamerec

    def match_sink(self, kind, it):
        """game_records (docs/az.md 59.3): the writer of iteration `it`'s games of `kind` that are not self-play (an
        evaluation's), None when off."""
        if not self.cfg.get('game_records'):
            return None
        return GR.MatchSink(os.path.join(self.run, GR.DIR), kind, it=it, src=getattr(self, 'records_src', 'local'),
                            log=self.log)

    def rec_kw(self, fn, **kw):
        """The keyword that records a match's games (docs/az.md 59.3) for the method `fn` ('play_match',
        'play_matches', 'bots_match') - kw, when game_records is on and `fn` is this class's own; else {} (the call of
        before: a subclass's matches - co-training's primary plays its as the resolver's episodes - are not recorded)."""
        if not self.cfg.get('game_records') or getattr(type(self), fn) is not getattr(Run, fn):
            return {}
        return kw

    def records_close(self, it, out, accepted):
        """game_records: iteration `it`'s records closed (their DONE.json) and their summary into the phase's metrics."""
        gr = self.gamerecs()
        if gr is None:
            return
        out['records'] = r = gr.close(it, accepted)
        self.log(f'iter {it} game records: {r["games"]} games, {r["bytes"] / 1e6:.2f} MB, {r["seconds"]:.2f}s')

    def league_row_specs(self, spec):
        """The specs of the rolling driver's seat table (docs/az.md 14.8): per row the game package's `league_specs`
        answer for the learner's seat in it, else `spec`; None without a league, without the hook, or when it changes
        no row (the driver then plays `spec` alone, exactly as without the hook)."""
        f = package.active().league_spec_fn(self.cfg['game'])
        if self.league is None or f is None:
            return None
        table, kinds = L.rolling_table(self.cfg, {})
        out = []
        for row, kd in zip(table, kinds):
            s = None
            if kd is not None:
                if len(row) != 2:
                    raise ValueError('league_specs: two-player games only (one learner, one opponent)')
                s = f(self, spec, 1 - kd[1])
                if s is not None and (not isinstance(s, str) or not s.strip()):
                    raise ValueError(f'the game package\'s league_specs hook answered {s!r}: a spec JSON or None')
            out.append(spec if s is None else s)
        return out if any(s != spec for s in out) else None

    def check_league_specs(self):
        """League games of their own spec (docs/az.md 14.8) need this machine's rolling driver: refused at the start
        otherwise, never played with the wrong one."""
        c = self.cfg
        if self.league_row_specs(c['spec']) is None:
            return
        if c.get('selfplay_remote') or not c.get('rolling'):
            raise SystemExit('the game package gives the league\'s games specs of their own (league_specs, docs/az.md '
                             '14.8): rolling self-play on this machine only (rolling 1, selfplay_remote \'\')')

    def selfplay_spec(self, it):
        """Iteration `it`'s self-play spec (docs/az.md 40): the game package's `selfplay_specs` hook's answer, else
        (no hook, or it answers None) the run's spec. A spec of the hook's must be a non-empty string."""
        f = package.active().selfplay_spec_fn(self.cfg['game'])
        s = f(self, it) if f is not None else None
        if s is None:
            return self.cfg['spec']
        if not isinstance(s, str) or not s:
            raise ValueError(f'the game package\'s selfplay_specs hook answered {s!r} for iteration {it}: a spec JSON or None')
        return s

    def _selfplay(self, it):
        if self.rsp is not None:
            # (remote self-play follows the phase's spec of the package's: RemotePlay.begin asks it once per iteration
            # and sends it to the workers and the farm pool, docs/az.md 52)
            return self.selfplay_shared(it)        # with a remote: the shared queue (docs/az.md 5.3)
        c = self.cfg
        spec = self.selfplay_spec(it)
        d = os.path.join(self.run, 'data', f'iter_{it:04d}')
        if os.path.exists(d):
            self.drop_data(d, strict=True)         # an interrupted iteration is replayed
        t0 = time.time()
        seat = self.nn_seat('m', c['sims'], selfplay=True)
        rng = np.random.default_rng(c['seed'] * 1_000_003 + it)
        meta = self.shard_meta(it)
        lg = self.league
        if c['rolling']:
            if self.roll is None:
                if lg is not None:
                    table, self.roll_kinds = L.rolling_table(c, seat)
                else:
                    table = [[seat] * p for p in c['players']]
                self.roll = self.driver(table, seed=c['seed'] * 7919 + it, record=True, rolling=True, net=it - 1,
                                        spec=spec if spec != c['spec'] else None)
                self.roll_spec = spec
                self.roll_ev = self.evaluator(model_path(self.run, it - 1))
                self.roll_evs = {'m': self.roll_ev}
            else:
                m, _ = load(model_path(self.run, it - 1), 'cpu', game=c['game'])
                self.roll_ev.set_network(m)
                if spec != self.roll_spec:
                    # (docs/az.md 40: the games the driver starts from now on play the phase's spec)
                    self.roll.set_spec(spec)
                    self.roll_spec = spec
                    self.log(f'iter {it} self-play: the rolling driver plays the game package\'s new spec from now on')
            rows = self.league_row_specs(spec)
            if rows != self.roll_rows:
                # (docs/az.md 14.8: the league's games from now on play their row's spec; [] = the phase's again)
                self.roll.set_row_specs(rows or [])
                self.roll_rows = rows
                self.log(f'iter {it} self-play: ' + ('the league\'s games play specs of their own by the learner\'s seat'
                                                     if rows else 'the league\'s games play the phase\'s spec again'))
            drv, ev = self.roll, self.roll_ev
            evs, kinds = self.roll_evs, self.roll_kinds
            st0 = drv.stats()
            if self.gamerecs() is not None:
                drv.set_game_log(True)             # (game_records, docs/az.md 59: the games finishing from now on)
            drv.resume(c['games'], it - 1)
            prefix = 'r00'
        else:
            counts = rng.choice(c['players'], size=c['games'])
            if lg is not None:
                games, kinds = L.table(c, seat, counts)
            else:
                games, kinds = [[seat] * int(p) for p in counts], None
            drv = self.driver(games, seed=c['seed'] * 1_000_003 + it, record=True, spec=spec if spec != c['spec'] else None)
            if self.gamerecs() is not None:
                drv.set_game_log(True)             # (game_records, docs/az.md 59)
            ev = self.evaluator(model_path(self.run, it - 1))
            evs = {'m': ev}
            st0 = None
            prefix = 'c00'
        if lg is not None:
            plan = lg.plan(it)
            lg.evaluators(it, evs)                 # the slots' past checkpoints (guarded)
        writer = ShardWriter(d, prefix, rows=c['shard_rows'], meta=meta, bad_dir=self.debug_dir())
        results = []
        state = {'n': 0, 't': time.time()}
        prog = os.path.join(self.run, 'progress.json')
        tstats = TargetStats()
        # shard_writer_thread (docs/az.md 31): the records queued as they are, converted, tallied and written
        # on the writer thread; None = here, between batches, as before
        tw = self.shard_thread(drv, writer, on_item=tstats.add)
        clock = SampleClock() if tw is not None else contextlib.nullcontext()

        def take():
            if tw is not None:
                tw.add(drv.take_records())
                return
            s = drv.take_samples()
            tstats.add(s)
            writer.add(s)

        def on_batch(lb):
            state['n'] += 1
            if state['n'] % 32 == 0:
                with clock:
                    take()
                    results.extend(drv.take_results())
            if time.time() - state['t'] > 2:
                state['t'] = time.time()
                p = {'iter': it, 'phase': 'selfplay', 'games': len(results), 'target': c['games'], 'time': time.time()}
                _write_json(prog, p)
        drive(drv, evs, check=lambda: self.check('self-play'), on_batch=on_batch)
        with clock:
            take()
            results.extend(drv.take_results())
        ws = writer.close() if tw is None else tw.close()
        secs = time.time() - t0
        _write_json(prog, {'iter': it, 'phase': 'train', 'time': time.time()})
        st = drv.stats()
        fin = [r for r in results if r['over']]
        leaves = st['leaves'] - (st0['leaves'] if st0 else 0)
        out = {'games': len(results), 'unfinished': len(results) - len(fin), 'samples': ws['samples'],
               'shards': ws['shards'], 'bytes': ws['bytes'],
               'decisions_per_game': sum(r['decisions'] for r in results) / max(1, len(results)),
               'steps_per_game': sum(r['steps'] for r in results) / max(1, len(results)),
               'rounds': sum(r['rounds'] for r in fin) / max(1, len(fin)),
               'avg_score': sum(sum(r['scores']) / r['n'] for r in fin) / max(1, len(fin)),
               'leaves': leaves, 'leaves_per_s': leaves / max(secs, 1e-9),
               'games_per_h': len(results) / max(secs, 1e-9) * 3600, 'seconds': secs,
               'infer_s': ev.seconds, 'avg_batch': ev.leaves / max(1, ev.calls),
               **minor_metrics(st, st0, results, exact=st0 is None),
               'target': tstats.summary(c.get('policy_target', 'visits'))}
        self.view_metrics(out, st, st0, leaves)
        self.belief_metrics(out, st, st0, results)
        self.fork_metrics(it, out, results)
        self.cache_metrics(out, st, st0)
        self.merge_metrics(it, out, st, st0, leaves)
        self.resign_metrics(it, out, results)
        self.budget_metrics(it, out, st, st0)
        self.tail_metrics(it, out, st, st0, results)
        self.failure_metrics(it, out, results, drv)
        self.episode_metrics(it, out, results)
        self.single_game_metrics(it, out, results, spec)
        self.timing_metrics(out, st, st0, ev, secs)
        ev.seconds, ev.calls, ev.leaves = 0.0, 0, 0
        if lg is not None:
            out['league'] = self.league_metrics(it, plan, L.tally(L.League.attribute(results, kinds, plan['slots'])),
                                                None, len(results), evs)
        if c['rolling']:
            inf = drv.in_flight()
            out['rolling'] = {'in_flight': inf['games'], 'restarts': st['restarts'] - st0['restarts'],
                              'restart_sims': st['restart_sims'] - st0['restart_sims'],
                              'dropped_leaves': st['dropped_leaves'] - st0['dropped_leaves']}
        self.writer_metrics(it, out, tw, clock)
        if self.gamerecs() is not None:
            self.gamerecs().add_rows(it, 'local', results)
            self.records_close(it, out, {'local': len(results)})
        return out

    def writer_metrics(self, it, out, tw, clock):
        """shard_writer_thread: the phase's `shard_writer` block (docs/az.md 31) - the caller's seconds in its
        sample handling (samples_s: taking the results and records, splitting, the quota, queueing, its waits
        for room included), its waits for room (waits, wait_s), at the end for the last shard (close_s), the
        writer thread's busy seconds, the queue's peak - and a log line. Nothing when off."""
        if tw is None:
            return
        out['shard_writer'] = w = dict(tw.metrics(), samples_s=round(clock.s, 3))
        self.log(f'iter {it} shard writer thread: caller {w["samples_s"]:.2f}s in the samples ({w["waits"]} waits for '
                 f'room, {w["wait_s"]:.2f}s; {w["close_s"]:.2f}s at the end), writer {w["writer_s"]:.2f}s, queue peak '
                 f'{w["queue_peak_mb"]:.0f} of {w["queue_mb"]:.0f} MB')

    def timing_metrics(self, out, st, st0, ev, secs):
        """Where self-play's seconds went (docs/az.md 48.2): `timing` = this machine's driver's search threads' seconds
        in their chunks (busy_s; busy_share of threads x the phase's seconds), its batch assembly (assemble_s), the
        driving thread's seconds blocked in next_batch for a group's searches (wait_s, wait_share of the phase), and of
        the evaluator's seconds (infer_s, infer_share) those of its CUDA graphs' launches (launch_s: packing, upload,
        replay queued) and results (result_s: the wait for the device and the download), and the batches. A
        search-bound phase waits (wait_share high, busy_share near 1); an inference-bound one sits in result_s with
        idle search threads. The evaluator's launch_s / result_s are reset here (its other counters by the caller)."""
        def d(k):
            return st.get(k, 0) - ((st0 or {}).get(k, 0))
        secs = max(float(secs), 1e-9)
        thr = max(1, int(st.get('threads', 1) or 1))
        launch, result = float(getattr(ev, 'launch_s', 0.0)), float(getattr(ev, 'result_s', 0.0))
        out['timing'] = {'busy_s': round(d('busy_s'), 3), 'busy_share': round(d('busy_s') / (thr * secs), 4),
                         'assemble_s': round(d('assemble_s'), 3), 'wait_s': round(d('wait_s'), 3),
                         'wait_share': round(d('wait_s') / secs, 4), 'infer_share': round(float(getattr(ev, 'seconds', 0.0)) / secs, 4),
                         'launch_s': round(launch, 3), 'result_s': round(result, 3), 'batches': d('batches'),
                         'threads': thr}
        if hasattr(ev, 'launch_s'):
            ev.launch_s = ev.result_s = 0.0

    def view_metrics(self, out, st, st0, leaves):
        """Self-play's root-view metrics (docs/az.md 16), only when a setting is on (the metrics of
        before otherwise): `view` = {rows: value-only rows sent with leaves, rows_per_leaf, samples:
        value-only samples recorded} by this machine's driver."""
        c = self.cfg
        if c.get('selfplay_leaf_value_view', 'mover') == 'mover' and not c.get('selfplay_view_samples'):
            return
        d = lambda k: st.get(k, 0) - ((st0 or {}).get(k, 0))           # noqa: E731
        out['view'] = {'rows': d('view_rows'), 'rows_per_leaf': round(d('view_rows') / max(1, leaves), 4),
                       'samples': d('view_recorded')}

    def fork_metrics(self, it, out, results, remote=None):
        """Self-play's branched games and archive starts (zero/forks.py), only when one is on (the metrics
        of before otherwise): `forks` = the iteration's accepted games, samples and searched decisions by
        origin (game / branch / archive), this machine's and the remote's (`remote`: its tally), logged."""
        if self.forks is None:
            return
        acc = FK.tally(results, FK.new_tally(), self.forks.kinds())
        out['forks'] = FK.summary(FK.merge(acc, remote), self.forks)
        if remote:
            out['forks']['remote'] = {'games': dict(remote['games']), 'samples': dict(remote['samples'])}
        self.log(f'iter {it} forks: {FK.fmt(out["forks"])}')

    def belief_metrics(self, out, st, st0, results):
        """Self-play's root-belief metrics (docs/az.md 18), only when it is on (the metrics of before
        otherwise): `belief` = {rows: root belief rows sent by this machine's driver in the phase, per_decision: per
        searched decision of its finished games - only when the phase's driver started and finished every game it
        played (`st0` None: a rolling driver's rows also count the games still in flight, and its finished games
        include ones begun in an earlier phase: no exact ratio, docs/az.md 47.9)}."""
        from .mcts import belief_tilts
        if not float(self.cfg.get('selfplay_belief_tilt', 0.0) or 0.0) and not belief_tilts(self.cfg, 'selfplay'):
            return
        rows = st.get('belief_rows', 0) - ((st0 or {}).get('belief_rows', 0))
        out['belief'] = {'rows': rows}
        if st0 is None:
            dec = sum(r.get('decisions', 0) for r in results)
            out['belief']['per_decision'] = round(rows / max(1, dec), 4)

    def cache_metrics(self, out, st, st0):
        """Self-play's evaluation-cache metrics (docs/az.md 25), only when it is on (the metrics of before
        otherwise): `eval_cache` = {hits: network rows answered from a game's cache by this machine's
        driver, leaves: leaves expanded at once (every row cached), partial: leaves that sent one row and
        took the other from the cache, clears: caches emptied because full, share: hits / (hits + rows
        sent)}."""
        if not self.cfg.get('eval_cache'):
            return

        def d(k):
            return st.get(k, 0) - ((st0 or {}).get(k, 0))
        hits = d('cache_hits')
        sent = d('leaves') + d('view_rows') + d('belief_rows')
        out['eval_cache'] = {'hits': hits, 'leaves': d('cache_leaves'), 'partial': d('cache_partial'),
                             'clears': d('cache_clears'),
                             'share': round(hits / max(1, hits + sent), 4)}

    def merge_metrics(self, it, out, st, st0, leaves):
        """Self-play's information-set merging (docs/search.md 3.16, docs/az.md 30), only when it is on (the metrics
        of before otherwise): `merge` = this machine's driver's merged trees - links (new child signatures), merged
        (of them, found by their observation), aliases, growths (growth leaves), shared (leaf rows of the viewer taken
        from the tree's encoding, not encoded again), merged_per_leaf. An iteration whose leaves made no link is
        logged: a setting that did nothing."""
        if not int(self.cfg.get('selfplay_infoset_merge', 0) or 0):
            return

        def d(k):
            return st.get(k, 0) - ((st0 or {}).get(k, 0))
        out['merge'] = {'links': d('merge_links'), 'merged': d('merge_merged'), 'aliases': d('merge_aliases'),
                        'growths': d('merge_growths'), 'shared': d('merge_shared'),
                        'merged_per_leaf': round(d('merge_merged') / max(1, leaves), 4)}
        if leaves > 0 and out['merge']['links'] == 0:
            self.log(f'iter {it} WARNING: selfplay_infoset_merge is on but the merged trees made no link '
                     f'({leaves} leaves): nothing was merged (docs/search.md 3.16)')

    def tail_metrics(self, it, out, st, st0, results=None):
        """Self-play's variable-length rows (docs/az.md 43.3), only for a game with tail segments (the metrics of
        before otherwise): `tail` = this machine's driver's network rows sent with a tail (rows), their tail tokens
        (tokens), the most in one row so far (max), and the games aborted by the row limit (aborted_row_tokens: from
        the result rows `results` - every source's, a remote's too - else the driver's count; never a truncated row),
        logged when a game was aborted."""
        if 'tail_rows' not in st:
            return

        def d(k):
            return st.get(k, 0) - ((st0 or {}).get(k, 0))
        out['tail'] = {'rows': d('tail_rows'), 'tokens': d('tail_tokens'), 'max': st.get('tail_max', 0),
                       'aborted_row_tokens': d('aborted_row_tokens')}
        if results is not None:
            out['tail']['aborted_row_tokens'] = sum(1 for r in results if r.get('abort_reason') == 'max_row_tokens')
        if out['tail']['aborted_row_tokens']:
            self.log(f'iter {it}: {out["tail"]["aborted_row_tokens"]} game(s) aborted by max_row_tokens '
                     f'{self.info.get("max_row_tokens")} (counted, no samples; docs/search.md 2.15)')

    def failure_metrics(self, it, out, results, drv):
        """Games dropped after a panic inside them (docs/search.md 2.18, 2.19): an engine bug costs that game, not the
        run. The driver ends such a game as an aborted row (abort_reason 'panic', no samples) and keeps what replays it.
        Here: every failure record of this machine's driver ('local') and of the remote self-play's executors (a
        remote's workers and the zero-farm pool: `RemotePlay.take_failures`, source = the remote's name / 'pool') is
        appended to <run>/game_failures.jsonl (zero.game_failure.record: one JSON object a line with its replay command),
        logged; `panics` (always) = the iteration's dropped games - the aborted rows among `results` (this machine's and
        a remote's) or, if more, the records of this machine and its remotes, plus the pool's (whose dropped games come
        back as records only) -, `game_failures` = the aborted rows among `results`, only when there was a failure. More than
        GAME_FAILURE_LIMIT of an iteration's games dropped (at least 3) is not a rare bug but a broken build: the run
        fails loudly, as it did on the first panic before (a silent run of dropped games is worse)."""
        from . import game_failure as GF
        fails = [(json.loads(x), 'local') for x in drv.take_failures()] if hasattr(drv, 'take_failures') else []
        rsp = getattr(self, 'rsp', None)
        if rsp is not None and hasattr(rsp, 'take_failures'):
            fails += rsp.take_failures()
        n = sum(1 for r in results if r.get('abort_reason') == 'panic')
        pool = sum(1 for _, src in fails if src == 'pool')
        out['panics'] = max(n, len(fails) - pool) + pool
        if not fails and not n:
            return
        if fails:
            path = os.path.join(self.run, GAME_FAILURES)
            commit, build = GF.local_ids()
            try:
                from . import package
                pkg = package.active().name
            except Exception:                      # noqa: BLE001 - (no package registered: the core's toys)
                pkg = 'zero'
            game = getattr(self, 'cfg', {}).get('game')
            GF.append(path, lambda first: [GF.record(x, it=it, source=src, game=game, engine_commit=commit, build=build,
                                                     path=path, line=first + k, pkg=pkg) for k, (x, src) in enumerate(fails)])
        out['game_failures'] = n
        for x, src in fails:
            self.log(f'iter {it}: game {x["gid"]} ({src}, driver seed {x["driver_seed"]}) dropped after a panic at real '
                     f'move {len(x.get("steps") or [])}: {str(x["message"])[:300]} (replay: {GAME_FAILURES})')
        limit = max(3, int(len(results) * GAME_FAILURE_LIMIT))
        self.log(f'iter {it}: {out["panics"]} game(s) dropped after a panic ({n} of {len(results)} rows here; no samples; '
                 f'at most {limit} an iteration; docs/search.md 2.18)')
        if n > limit:
            raise RuntimeError(f'iter {it}: {n} of {len(results)} self-play games panicked (more than {limit}): a broken '
                               f'build, not a rare bug - see {GAME_FAILURES} in the run directory')

    def shard_meta(self, it, **extra):
        """The meta of iteration `it`'s self-play shards: game, features, actions, iter, `extra` (in its order), then the
        shard format's keys (`data.shard_format` of the run's settings and game: sparse, and for a game with
        variable-length rows format v2's `t_segs` / `option_pointers` / `max_row_tokens`, docs/az.md 43) - the meta of
        before, key for key, for a game without them."""
        c = self.cfg
        return {'game': c['game'], **package.layout_stamp(c['game']), 'features': self.info['num_features'], 'actions': self.info['num_actions'], 'iter': it,
                **extra, **shard_format(c, self.info)}

    def check_rows(self):
        """Variable-length rows at the run's start (docs/az.md 43): refused (RowsRefused, exit 78) before any work - a
        package layout marked `draft` without allow_draft_layout (R16); the game's build disagreeing with its layout
        (tails, pointers, limit, head tokens: R15); a game with tails or overrides with an arch other than 'tokens'
        (R4) or dense shards (shard_sparse 0, R8). Nothing for a game and layout without them."""
        c = self.cfg
        lay = package.active().tokens_of(c['game'])
        if lay is not None and lay.get('draft') and not int(c.get('allow_draft_layout', 0) or 0):
            raise RowsRefused(f'game {c["game"]!r}: its token layout {lay.get("name")!r} version {lay.get("version")} is a '
                              f'draft (R16, docs/az.md 43.4): set allow_draft_layout 1 to train on it anyway')
        try:
            package.check_rows(c['game'], self.info)
        except package.RowsMismatch as e:
            raise RowsRefused(str(e)) from None
        if not (self.info.get('tails') or self.info.get('option_pointers')):
            return
        if c.get('arch', 'mlp') != 'tokens':
            raise RowsRefused(f'game {c["game"]!r} has variable-length rows (tail segments / pointer overrides): arch '
                              f'{c.get("arch", "mlp")!r} cannot read them; arch \'tokens\' only (R4)')
        if not int(c.get('shard_sparse', 0) or 0):
            raise RowsRefused(f'game {c["game"]!r} has variable-length rows: its shards are sparse only (shard_sparse 1; '
                              f'a dense shard would drop the tails for an older reader, R8)')

    def resign_metrics(self, it, out, results, remote=None):
        """Self-play resignation (zero/resign.py, docs/az.md 27), only when it is on (the metrics of before
        otherwise): `resign` = the iteration's accepted games resigned, the no-resign games, where those would
        have resigned and how often wrongly, the rows a resignation saves - this machine's and the remote's
        (`remote`: its tally) -, logged."""
        if not RS.enabled(self.cfg):
            return
        acc = RS.merge(RS.tally(results, RS.new_tally()), remote)
        out['resign'] = RS.summary(acc)
        if remote:
            out['resign']['remote'] = {'games': remote['games'], 'resigned': remote['resigned'],
                                       'noresign': remote['noresign']}
        self.log(f'iter {it} resign: {RS.fmt(out["resign"])}')

    def budget_metrics(self, it, out, st, st0):
        """The playout cap of this machine's driver (zero/budget.py, docs/az.md 60), whenever a self-play seat has one:
        `budget` = the phase's capped decisions, the full share, simulations per decision, the mean chance of a full
        search, the mean g(u), the recorded targets off the prior's argmax - logged; with the rule, a mean chance off
        p_full by more than a tenth of it is said loudly (BUDGET DRIFT: p_full_u_mean is stale). (A rolling driver's
        counters span the games in flight: the phase's searches, not exactly its accepted games'.)"""
        e = ESC.summary(st, st0)
        if e is not None:
            # (the escalation trigger, docs/az.md 92: its checks, escalations by decision class, extra full share)
            out['escalate'] = e
            self.log(f'iter {it} {ESC.fmt(e)}')
        b = BU.summary(st, st0)
        if b is None:
            return
        out['budget'] = b
        self.log(f'iter {it} budget: {BU.fmt(b, self.cfg)}')
        drift = BU.drift(b, self.cfg)
        if drift:
            self.log(f'iter {it} BUDGET DRIFT: {drift}')

    def episode_metrics(self, it, out, results):
        """A chained game's contests (docs/az.md 42), only when the games chain (the metrics of before otherwise):
        `episodes` = this machine's finished contests' games - how many, per contest, drawn, resigned, unfinished
        (cut or aborted) - logged. The rows' `games` count contests."""
        eps = [e for r in results for e in (r.get('episodes') or ())]
        if not eps:
            return
        n = sum(1 for r in results if r.get('episodes'))
        out['episodes'] = {'games': len(eps), 'contests': n, 'per_contest': round(len(eps) / max(1, n), 3),
                           'draws': sum(1 for e in eps if e['over'] and max(e['result']) < 1.0 - 1e-6),
                           'resigned': sum(1 for e in eps if (e.get('resign') or {}).get('resigned')),
                           'unfinished': sum(1 for e in eps if not e['over']),
                           'samples_per_game': round(sum(e['samples'] for e in eps) / len(eps), 1)}
        self.log(f"iter {it} episodes: {out['episodes']['games']} games in {n} contests "
                 f"({out['episodes']['per_contest']} each), {out['episodes']['draws']} drawn, "
                 f"{out['episodes']['resigned']} resigned, {out['episodes']['unfinished']} unfinished")

    def single_game_metrics(self, it, out, results, spec):
        """`single_games` (docs/az.md 82): the single games of this machine's `games` (ids: a whole match each when the
        spec's contests are matches) - a chained contest's episodes, else what the game package declares for the spec
        (`id_games`). Written only when it is exact: every row's games known, and the same under the spec this
        process counted its last iteration with (a rolling driver's rows may have started under it: `selfplay_specs`,
        docs/az.md 40 - remembered here, the package's hook is never asked again). A count that is not known is left
        out - whoever reads the row reports those games as not counted. Never the run's failure: a problem is logged
        and the key left out."""
        try:
            c = self.cfg
            specs = {G.spec_json(spec)}
            prev, self._single_spec = getattr(self, '_single_spec', None), G.spec_json(spec)
            if prev is not None:
                specs.add(prev)
            got = {G.single_games_sum(c['game'], s, results, (c.get('players') or [2])[0]) for s in specs}
            if len(got) == 1 and None not in got:
                out['single_games'] = got.pop()
        except Exception as e:                     # noqa: BLE001 - counting only
            self.log(f'iter {it} single games not counted: {type(e).__name__}: {str(e)[:200]}')

    def eval_single_games(self, rec, pg):
        """An evaluation record's `single_games` (docs/az.md 82): its `games` are contests when the evaluation spec
        chains (their games are `pg`, docs/az.md 42), else ids of what the package declares (`id_games`); left out
        when not known."""
        try:
            c = self.cfg
            if self.eval_chained():
                n = len(pg) if pg else None
            else:
                spec = c.get('eval_spec') or package.active().eval_spec_of(c['game'], c['spec'])
                k = package.active().id_games_of(c['game'], G.spec_json(spec))
                n = None if k is None else k * rec['games']
            if n is not None and rec.get('games'):
                rec['single_games'] = n
        except Exception as e:                     # noqa: BLE001 - counting only
            self.log(f'evaluation single games not counted: {type(e).__name__}: {str(e)[:200]}')

    def selfplay_shared(self, it):
        """Iteration `it`'s self-play with a remote (docs/az.md 5.3; zero/remoteplay.py,
        zero/workqueue.py): `games` finished games in total, this machine's and the remote's, every
        one searched with checkpoint it - 1. This machine's driver is a rolling `queue_only` one
        (whatever `rolling` says): a setup of the run's spec is queued for every game it may start
        under its cap - its throughput's share of the iteration x selfplay_remote_inflight (a
        batch-bound driver, CUDA / MPS: its slots while its games take at most
        selfplay_remote_batch_inflight iterations) - so its games finish within about an iteration.
        A finished game counts once the shared quota accepts it; the games beyond the quota (finished
        while it filled) wait, with their samples, for the next iteration, whose quota takes them
        first. The phase ends when the quota is met; the games in flight carry over."""
        from .workqueue import lag_hist, split_games
        from .remoteplay import staleness
        c = self.cfg
        rsp = self.rsp
        d = os.path.join(self.run, 'data', f'iter_{it:04d}')
        if os.path.exists(d) and not rsp.began(it):
            self.drop_data(d, strict=True)         # an interrupted iteration is replayed
        t0 = time.time()
        lg = self.league
        if self.roll is None:
            seat = self.nn_seat('m', c['sims'], selfplay=True)
            if lg is not None:
                table, self.roll_kinds = L.rolling_table(c, seat)
            else:
                table = [[seat] * p for p in c['players']]
            self.roll = self.driver(table, seed=c['seed'] * 7919 + it, record=True, rolling=True, net=it - 1,
                                    queue_only=True)
            self.roll_ev = self.evaluator(model_path(self.run, it - 1))
            self.roll_evs = {'m': self.roll_ev}
            self.held, self.enq, self.taken = deque(), 0, 0
        else:
            m, _ = load(model_path(self.run, it - 1), 'cpu', game=c['game'])
            self.roll_ev.set_network(m)
        drv, ev, evs = self.roll, self.roll_ev, self.roll_evs
        gr = self.gamerecs()
        if gr is not None:
            drv.set_game_log(True)                 # (game_records, docs/az.md 59: the games finishing from now on)
        if lg is not None:
            plan = lg.plan(it)
            lg.evaluators(it, evs)                 # the slots' past checkpoints (guarded)
        st0 = drv.stats()
        meta = self.shard_meta(it)
        writer = ShardWriter(d, 'r00', rows=c['shard_rows'], meta=meta, bad_dir=self.debug_dir())
        tstats = TargetStats()
        rsp.begin(it)                              # (a no-op if the remote began it early)
        # (the iteration's spec: the game package's phase spec, or the run's - docs/az.md 40, 52)
        spec = G.spec_json(rsp.spec_of(it))
        prog = os.path.join(self.run, 'progress.json')
        acc = {'results': [], 'stale': {}, 'finished': 0, 'util': [0.0, 0], 't': 0.0, 'league': {}}

        def tally(sd):
            tstats.add(sd)
            lag_hist(sd['net'], it, acc['stale'])
        # shard_writer_thread (docs/az.md 31): the held games' records are queued as they are, converted, tallied
        # and written on the writer thread; None = here, between batches, as before
        tw = self.shard_thread(drv, writer, on_item=tally)
        clock = SampleClock() if tw is not None else contextlib.nullcontext()
        # (variable-length rows: a dict's tails cut with their games, docs/az.md 43)
        tws = G.tail_widths(self.info)
        take, split = (drv.take_samples, lambda r, x: split_games(r, x, tws)) if tw is None else \
            (drv.take_records, split_records)

        def accept():
            """The held games, oldest first, as many as the quota takes."""
            a = rsp.accept_local(it, len(self.held))
            took = []
            for _ in range(a):
                row, sd = self.held.popleft()
                acc['results'].append(row)
                took.append(row)
                if lg is not None:
                    L.tally([row], acc['league'])
                if sd is not None and tw is not None:
                    tw.add(sd)
                elif sd is not None:
                    tstats.add(sd)
                    writer.add(sd)
                    lag_hist(sd['net'], it, acc['stale'])
            if gr is not None and took:
                gr.add_rows(it, 'local', took)

        def pump(lb=None):
            with clock:
                rows = drv.take_results()
                s = take()
                if rows and lg is not None:
                    L.League.attribute(rows, self.roll_kinds, plan['slots'])   # (the slots' checkpoints now)
                if rows:
                    self.taken += FK.setups(rows)      # (a branch is its game's second row: zero/forks.py)
                    acc['finished'] += len(rows)
                    self.held.extend(split(rows, s))
                if self.held:
                    accept()
            if rsp.need(it) <= 0:
                drv.end_phase()                    # the quota is met: the games in flight carry over
            else:
                cap = rsp.local_cap()
                for _ in range(max(0, cap - (self.enq - self.taken))):
                    drv.enqueue(f'L{self.enq}', spec)
                    self.enq += 1
                acc['util'][0] += min(1.0, (self.enq - self.taken) / max(1, cap))
                acc['util'][1] += 1
            now = time.time()
            if now - acc['t'] > 2:
                acc['t'] = now
                rp = rsp.progress()
                q = rp.get('quota') or {}
                rps = rp.pop('remotes', None)      # (a list of hosts: each host's, docs/az.md 34)
                _write_json(prog, {'iter': it, 'phase': 'selfplay', 'games': q.get('accepted', len(acc['results'])),
                                   'target': c['games'], 'local': len(acc['results']), 'remote': rp,
                                   **({'remotes': rps} if rps is not None else {}), 'time': now})

        with clock:
            accept()                               # the last iteration's leftovers come first
        while rsp.need(it) > 0:
            self.check('self-play')
            if drv.paused:
                drv.resume(BIG, it - 1)            # (again if a lost worker's games reopened the quota)
            pump()
            drive(drv, evs, check=lambda: self.check('self-play'), on_batch=pump)
            pump()
            if rsp.need(it) > 0 and drv.in_flight()['games'] == 0 and not drv.queued:
                time.sleep(0.05)                   # nothing to play (a cap of 0): wait for the quota
        if not drv.paused:
            drv.end_phase()
            drive(drv, evs, check=lambda: self.check('self-play'), on_batch=lambda lb: None)
        rows = drv.take_results()                  # finished while the phase ended: the next iteration's
        if rows and lg is not None:
            L.League.attribute(rows, self.roll_kinds, plan['slots'])
        if rows:
            self.taken += FK.setups(rows)
            acc['finished'] += len(rows)
            self.held.extend(split(rows, take()))
        ws = writer.close() if tw is None else tw.close()
        secs = time.time() - t0                    # this machine's phase (the remote's wait not counted)
        _write_json(prog, {'iter': it, 'phase': 'remote shards', 'time': time.time()})
        util = acc['util'][0] / acc['util'][1] if acc['util'][1] else None
        # (the remote's last shards: waited for while the run goes on; PAUSE ends the wait, STOP bounds it, az.md 47.4)
        rem = rsp.end(it, local={'units': acc['finished'], 'run_s': secs, 'util': util,
                                 'leaves': drv.stats()['leaves'] - st0['leaves']},
                      check=lambda: self.check('remote shards'))
        _write_json(prog, {'iter': it, 'phase': 'train', 'time': time.time()})
        results = acc['results']
        st = drv.stats()
        fin = [r for r in results if r['over']]
        leaves = st['leaves'] - st0['leaves']
        out = {'games': len(results), 'unfinished': len(results) - len(fin), 'samples': ws['samples'],
               'shards': ws['shards'], 'bytes': ws['bytes'],
               'decisions_per_game': sum(r['decisions'] for r in results) / max(1, len(results)),
               'steps_per_game': sum(r['steps'] for r in results) / max(1, len(results)),
               'rounds': sum(r['rounds'] for r in fin) / max(1, len(fin)),
               'avg_score': sum(sum(r['scores']) / r['n'] for r in fin) / max(1, len(fin)),
               'leaves': leaves, 'leaves_per_s': leaves / max(secs, 1e-9),
               'games_per_h': len(results) / max(secs, 1e-9) * 3600, 'seconds': secs,
               'infer_s': ev.seconds, 'avg_batch': ev.leaves / max(1, ev.calls),
               **minor_metrics(st, st0, results, exact=False),
               'target': tstats.summary(c.get('policy_target', 'visits'))}
        self.view_metrics(out, st, st0, leaves)
        self.belief_metrics(out, st, st0, results)
        self.fork_metrics(it, out, results, rem.pop('forks', None))
        self.cache_metrics(out, st, st0)
        self.merge_metrics(it, out, st, st0, leaves)
        self.resign_metrics(it, out, results, rem.pop('resign', None))
        self.budget_metrics(it, out, st, st0)
        self.tail_metrics(it, out, st, st0, results)   # (this machine's driver; every source's aborted games)
        self.failure_metrics(it, out, results, drv)
        self.episode_metrics(it, out, results)
        self.single_game_metrics(it, out, results, spec)
        self.timing_metrics(out, st, st0, ev, secs)
        ev.seconds, ev.calls, ev.leaves = 0.0, 0, 0
        out['rolling'] = {'in_flight': drv.in_flight()['games'], 'restarts': st['restarts'] - st0['restarts'],
                          'restart_sims': st['restart_sims'] - st0['restart_sims'],
                          'dropped_leaves': st['dropped_leaves'] - st0['dropped_leaves']}
        qb = rem.pop('queue')
        total = len(results) + rem['games']
        cons = qb['consumers']
        if gr is not None:
            # (every source's accepted games' records; `accepted` per consumer: a gap is a source without records)
            self.records_close(it, out, dict((qb.get('quota') or {}).get('by') or {}, local=len(results)))
        cons.setdefault('local', {})['games'] = len(results)
        for n, v in cons.items():
            if n != 'local':
                v['games'] = (qb.get('quota') or {}).get('by', {}).get(n, 0)
        for v in cons.values():
            v['share'] = round(v.get('games', 0) / max(1, total), 4)
        rem_league = rem.pop('league', None)
        rems = rem.pop('remotes', None)            # (a list of hosts: each host's share, docs/az.md 34)
        out['remote'] = rem
        if rems is not None:
            out['remotes'] = rems
        if lg is not None:
            out['league'] = self.league_metrics(it, plan, acc['league'], rem_league, total, evs)
        out['queue'] = {'quota': c['games'], 'games': total, 'short': max(0, c['games'] - total),
                        'held': {'local': len(self.held), 'remote': qb.get('held_remote', 0)},
                        'inflight': qb['inflight'], 'batch_inflight': qb['batch_inflight'], 'units': qb['units'],
                        'consumers': cons, 'rates': qb['rates'], 'staleness': staleness(acc['stale'], qb['stale'])}
        self.log(f'iter {it} remote self-play: {_fmt_remote(rem)}')
        for name, r in (rems or {}).items():
            self.log(f'iter {it} remote self-play {name}: {_fmt_remote(r)}')
        self.log(f'iter {it} shared queue: {_fmt_queue(out["queue"])}')
        self.writer_metrics(it, out, tw, clock)
        return out

    def league_metrics(self, it, plan, local, remote, games, evs):
        """The iteration's `selfplay.league` (zero/league.py: the share, the current network's score
        against the past checkpoints, which ones), logged; the slots' inference time."""
        lg = L.metrics(plan, local, remote, games, self.league.pick, fixed=self.league.fixed_sha)
        lg['infer_s'] = round(sum(evs[k].seconds for k in self.league.keys() if k in evs), 2)
        for k in self.league.keys():
            if k in evs:
                evs[k].seconds, evs[k].calls, evs[k].leaves = 0.0, 0, 0
        self.log(f'iter {it} league: {L.fmt(lg)}')
        return lg

    def linger_start(self, it):
        """selfplay_local_linger (docs/az.md 5.3): after iteration `it`'s self-play phase, this machine's
        rolling driver plays on with checkpoint it - 1 on a thread while the run trains - setups queued up
        to its cap as in the phase, the games in flight finishing with the network they began with; the
        finished games are held, with their samples, for iteration it + 1's quota (which takes the held
        games first): one checkpoint stale, as a remote's linger. Its network batches run on a CUDA stream
        of their own (the training's are on the default one). Never after the last iteration, nor with
        STOP, PAUSE or PAUSE_NEXT there, nor more games held than an iteration's quota."""
        c = self.cfg
        if not c.get('selfplay_local_linger') or self.rsp is None or self.roll is None or it >= c['iters'] \
                or runctl.stop_requested(self.run) or runctl.pause_requested(self.run) \
                or runctl.pause_next_requested(self.run):
            return
        st = self.linger = {'stop': threading.Event(), 'games': 0, 'error': None, 't0': time.time(),
                            'leaves0': self.roll.stats()['leaves']}
        st['thread'] = threading.Thread(target=self._linger, args=(it, st), name='zero-local-linger', daemon=True)
        st['thread'].start()

    def _linger(self, it, st):
        from .workqueue import split_games
        c = self.cfg
        drv, evs = self.roll, self.roll_evs
        spec = G.spec_json(c['spec'])
        cap_held = int(c['games'])
        cuda = str(c['infer_device']).startswith('cuda') and torch.cuda.is_available()
        side = new_stream() if cuda else None       # (never a reserved capture stream, docs/az.md 86)
        # shard_writer_thread (docs/az.md 31): the held games keep their records as they are (the next phase's
        # writer thread converts them); None = their sample arrays taken here, as before
        on = bool(c.get('shard_writer_thread'))
        clock = st['clock'] = SampleClock() if on else contextlib.nullcontext()
        tws = G.tail_widths(self.info)              # (variable-length rows: a dict's tails cut with their games)
        take, split = (drv.take_records, split_records) if on else (drv.take_samples,
                                                                       lambda r, x: split_games(r, x, tws))

        def pump(lb=None):
            with clock:
                rows = drv.take_results()
                s = take()
                if rows:
                    self.taken += FK.setups(rows)      # (a branch is its game's second row: zero/forks.py)
                    st['games'] += len(rows)
                    self.held.extend(split(rows, s))
            if st['stop'].is_set() or len(self.held) >= cap_held:
                drv.end_phase()
            else:
                cap = self.rsp.local_cap()
                for _ in range(max(0, cap - (self.enq - self.taken))):
                    drv.enqueue(f'L{self.enq}', spec)
                    self.enq += 1
        try:
            with torch.cuda.stream(side) if side is not None else contextlib.nullcontext():
                drv.resume(BIG, it - 1)            # the same network: the searches in flight go on
                while True:
                    pump()
                    drive(drv, evs, on_batch=pump)
                    if drv.paused:
                        break
                    if drv.in_flight()['games'] == 0 and not drv.queued:
                        time.sleep(0.05)           # nothing to play (a cap of 0)
                pump()
            if side is not None:
                side.synchronize()
        except BaseException as e:                 # noqa: BLE001  (raised by linger_stop on the main thread)
            st['error'] = e

    def linger_stop(self, quiet=False):
        """End the lingering self-play (linger_start): the driver paused, its finished games held -> its
        metrics {games, seconds, leaves, infer_s, held}, None if none ran. A failure on its thread is
        raised here (`quiet`: not - another exception is on its way)."""
        st = self.linger
        if st is None:
            return None
        self.linger = None
        st['stop'].set()
        st['thread'].join()
        if st['error'] is not None and not quiet:
            raise RuntimeError(f'local linger: {type(st["error"]).__name__}: {st["error"]}') from st['error']
        ev = self.roll_ev
        out = {'games': st['games'], 'seconds': round(time.time() - st['t0'], 2),
               'leaves': self.roll.stats()['leaves'] - st['leaves0'], 'infer_s': round(ev.seconds, 2),
               'held': len(self.held)}
        if isinstance(st.get('clock'), SampleClock):
            out['samples_s'] = round(st['clock'].s, 3)       # (shard_writer_thread: its caller's sample handling)
        ev.seconds, ev.calls, ev.leaves = 0.0, 0, 0         # (the next phase's own inference metrics)
        return out

    # ---------------------------------------------------------------- training
    def window_shards(self, it):
        dirs = sorted(glob.glob(os.path.join(self.run, 'data', 'iter_*')), reverse=True)
        dirs = [d for d in dirs if int(os.path.basename(d)[5:9]) <= it]
        out, n = [], 0
        for k, d in enumerate(dirs):
            if k >= window_iters(self.cfg, it) and n >= self.cfg['min_window_samples']:
                break
            for p in shard_paths(d):
                out.append(p)
                with np.load(p) as z:
                    n += int(json.loads(str(z['meta']))['rows'])
        return out

    def train(self, it, new_samples):
        """Train checkpoint it - 1 on the window into checkpoint it (and the optimizer state)."""
        model, ost, stats = self.train_model(it, new_samples)
        self.save_trained(it, model, ost)
        return stats()

    def train_model(self, it, new_samples):
        """`train` without saving -> (model, optimizer state, stats(): the metrics dict, timed when
        called). Co-training trains both networks before either is saved (zero/cotrain.py)."""
        c = self.cfg
        dev = c['train_device']                    # (never another device than the setting's: DeviceRefused at the start)
        t0 = time.time()
        model, _ = load(model_path(self.run, it - 1), dev, game=c['game'])
        added = False
        # a head for some of the game's targets was widened to all of them by `load` (docs/az.md 37)
        widened = getattr(model, 'aux_widened', None)
        if widened:
            self.log(f'iter {it}: auxiliary head of checkpoint {it - 1} widened {[t[0] for t in widened]} -> '
                     f'{[t[0] for t in model.aux_layout]} (every output of before unchanged; docs/az.md 37)')
        if self.aux and aux_layout(model.config.get('aux')) != self.aux:
            if model.config.get('aux'):
                raise SystemExit(f'iter {it}: checkpoint {it - 1} has the auxiliary head {model.config["aux"]}, this run '
                                 f'trains {self.aux} (a head for some of the targets is widened exactly, docs/az.md 37; '
                                 f'a target removed, renamed or changed: net.strip_aux, then fork the run)')
            # a checkpoint without the head (a fork of a run without it): a fresh head, the rest as it was
            model = add_aux(model, self.aux, seed=c['seed'] * 7919 + it)
            added = True
            self.log(f'iter {it}: auxiliary head {self.aux} added to checkpoint {it - 1} (its other outputs unchanged)')
        readers = getattr(self, 'readers', None) or []
        r_added = False
        have = reader_layout(model.config.get('readers'))
        if have != readers:
            if have:
                raise SystemExit(f'iter {it}: checkpoint {it - 1} has the readers {have}, this run reads {readers or "none"} '
                                 f'(a reader is part of the network\'s input: keep it - reader_<target> 1, its declaration '
                                 f'unchanged - or fork from a checkpoint without it; docs/az.md 36)')
            # a checkpoint without readers (a fork of a run without them): fresh readers, the rest as it was
            model = add_reader(model, readers, seed=c['seed'] * 7919 + it + 1)
            r_added = True
            self.log(f'iter {it}: readers {[r["target"] for r in readers]} added to checkpoint {it - 1} (its outputs '
                     f'unchanged)')
        if readers:
            model.reader_detach = bool(c.get('reader_detach', 1))
        # dup_action_reduce 'max' (docs/az.md 58): a checkpoint without it (a fork's, a run that turned it on) gets it
        # here - its weights as they were - and every checkpoint trained from here on carries it
        if check_dup_reduce(c.get('dup_action_reduce', 'legacy')) is not None and set_dup_reduce(
                model, c['dup_action_reduce']):
            self.log(f'iter {it}: checkpoint {it - 1} reduces duplicate action claims by {c["dup_action_reduce"]!r} from '
                     f'here on (dup_action_reduce, docs/az.md 58)')
        model.train()
        static = bool(c.get('train_static'))
        if static and not hasattr(model, 'forward_static'):
            raise SystemExit(f'iter {it}: train_static is for a token network (arch tokens); checkpoint {it - 1} '
                             f'is {model.config.get("arch", "mlp")!r} (set train_static 0)')
        # fused AdamW (train_static on CUDA): the same update, one kernel set for every parameter
        okw = {'fused': True} if static and str(dev).startswith('cuda') else {}
        heads = [p for n, p in model.named_parameters() if n.startswith('aux_head.')]
        rdrs = [p for n, p in model.named_parameters() if n.startswith('readers.')]
        trunk = [p for n, p in model.named_parameters() if not n.startswith('aux_') and not n.startswith('readers.')
                 and n not in NO_DECAY]
        # a widened head's later parts (docs/az.md 37): a group each, after the readers
        more = [[p for n, p in model.named_parameters() if n.startswith(f'aux_more.{k}.')]
                for k in range(len(getattr(model, 'aux_more', None) or []))]
        # the gates (docs/az.md 43.6): a group of their own, last, without weight decay (a network without gates:
        # the groups of before)
        gates = no_decay_params(model)

        def group(g):
            return {'params': g, 'weight_decay': 0.0} if g is gates else {'params': g}
        # parameter groups: the network of before, its auxiliary head, its readers (each when it has them)
        pgroups = [g for g in [trunk, heads, rdrs] + more + [gates] if g]
        if len(pgroups) > 1:
            opt = torch.optim.AdamW([group(g) for g in pgroups], lr=c['lr'], weight_decay=c['wd'], **okw)
        else:
            opt = torch.optim.AdamW(model.parameters(), lr=c['lr'], weight_decay=c['wd'], **okw)
        opt_path = os.path.join(self.run, 'models', 'opt_latest.pt')
        fresh = True
        o = None
        if os.path.exists(opt_path):
            try:
                o = torch.load(opt_path, map_location=dev, weights_only=False)
            except Exception as e:                 # noqa: BLE001
                raise OptimizerStateMismatch(f'iter {it}: the optimizer state {opt_path} cannot be read ({e}). Refused: '
                                             f'delete it to start a fresh optimizer deliberately.') from None
        if o is not None and o.get('iter') != it - 1:
            # (a state of another checkpoint - e.g. the run stopped between writing the checkpoint and its state -:
            # nothing of this network to keep)
            self.log(f'iter {it}: the optimizer state is of iteration {o.get("iter")}, not {it - 1}: fresh optimizer')
        elif o is not None:
            try:
                groups = o['state'].get('param_groups') or []
                k = len(groups)
                if more or gates:
                    # a widened head (docs/az.md 37): each saved group is one part of this network (the
                    # trunk, the head of before, the readers, an earlier widen's part) - matched by its
                    # parameters' shapes, its moments kept; the parts it lacks start fresh. A network with
                    # gates (docs/az.md 43.6) too: its groups end with the gates', in the order of their history
                    # (a head or readers added later come after them) - matched, never assumed
                    at = match_opt_groups(o['state'], pgroups)
                    if at is None:
                        why = opt_state_mismatch(model, o['state'], params=[p for g in pgroups for p in g])
                        raise ValueError(f'it belongs to another network ({why or "its groups fit none of the network"})')
                    ordered = [pgroups[j] for j in at]
                    opt = torch.optim.AdamW(ordered[0] if len(ordered) == 1 and ordered[0] is not gates
                                            else [group(g) for g in ordered],
                                            lr=c['lr'], weight_decay=c['wd'], **okw)
                    opt.load_state_dict(o['state'])
                    for j, g in enumerate(pgroups):
                        if j not in at:
                            opt.add_param_group(group(g))
                elif 0 < k < len(pgroups) and [len(g.get('params', [])) for g in groups] == [len(g) for g in pgroups[:k]]:
                    # the state of the network before its head (and / or readers): kept for it, the new
                    # parts start fresh
                    bad = opt_state_mismatch(model, o['state'], params=[p for g in pgroups[:k] for p in g])
                    if bad:
                        raise ValueError(f'it belongs to another network ({bad})')
                    opt = torch.optim.AdamW(trunk if k == 1 else [group(g) for g in pgroups[:k]], lr=c['lr'],
                                            weight_decay=c['wd'], **okw)
                    opt.load_state_dict(o['state'])
                    for g in pgroups[k:]:
                        opt.add_param_group(group(g))
                else:
                    # (the state of this network: its moments as its parameters, in the optimizer's order;
                    # another network's, e.g. of another encoding, would load and fail at the first step,
                    # docs/az.md 10.4)
                    bad = opt_state_mismatch(model, o['state'], params=[p for g in pgroups for p in g])
                    if bad:
                        raise ValueError(f'it belongs to another network ({bad})')
                    opt.load_state_dict(o['state'])
                fresh = False
            except Exception as e:                 # noqa: BLE001
                # the state saved with checkpoint it - 1 does not fit its network: a fresh optimizer would drop the
                # moments in silence, every iteration (docs/az.md 43.10) - refused (exit 78, not restarted)
                raise OptimizerStateMismatch(
                    f'iter {it}: the optimizer state saved with checkpoint {it - 1} ({opt_path}) does not fit its network '
                    f'({e}). Refused: a fresh optimizer would drop the moments in silence. Delete {opt_path} to start a '
                    f'fresh optimizer deliberately (a network that changed: fork_run starts one).') from None
        lr = lr_at(c, it)
        paths = self.window_shards(it)
        aw = sum(w for _, w, _ in self.aux)
        # a widened head (docs/az.md 37): the window's shards of its older, narrower layouts load too
        older = AUX.older_columns(self.aux, getattr(model, 'aux_older', None)) if aw else None
        bpr = (model.features * 2 + 8 * 16 + 3 * MAX_SEATS * 4 + (2 * aw + 1 if aw else 0)
               + (len(self.aux) if older is not None else 0))
        budget = int(c['ram_budget_gb'] * 1e9 / bpr)
        t1 = time.time()
        if c.get('window_cache') and self.wcache is None:
            self.wcache = WindowCache()
        kw = {'aux_width': aw} if aw else {}
        if older is not None:
            kw['aux_older'] = older
        if c.get('window_sparse'):
            kw['sparse'] = True
        lay = getattr(model, 'config', {}).get('layout')
        if lay is not None and (any(s.get('tail') for s in lay.get('segments', [])) or lay.get('option_pointers')):
            kw['layout'] = lay                     # (variable-length rows: the shards' tails and overrides, docs/az.md 43)
        W = Window(paths, model.features, model.config['actions'], budget_rows=budget, seed=it,
                   cache=self.wcache if c.get('window_cache') else None, **kw)
        load_s = time.time() - t1
        steps = max(c['min_steps'], math.ceil(new_samples * c['reuse'] / c['batch']))
        # value-only samples (no options, docs/az.md 16): no policy loss; the policy loss and the
        # entropy are means over the decisions of a batch. A window without them: the losses of before
        nview = int(np.count_nonzero(np.diff(W.opt_off) == 0))
        vq = value_q_at(c, it)
        mw = c['margin_loss_w']
        amp = use_amp(model, dev)
        rng = np.random.default_rng(c['seed'] * 31 + it)
        acc = {'policy': 0.0, 'value': 0.0, 'margin': 0.0, 'entropy': 0.0, 'value_acc': 0.0}
        if aw:
            for name, _, loss in self.aux:
                acc[f'aux_{name}'] = 0.0
                if loss == 'multinomial':
                    acc[f'aux_{name}_hit'] = 0.0
        # each reader's columns of the forward's auxiliary outputs (after the head's) and of the targets
        rcols, k0 = [], aw
        cols = {name: sl for name, _, sl in AUX.columns(self.aux)}
        tidx = {name: j for j, (name, _, _) in enumerate(self.aux)}
        for r in readers:
            rcols.append((r['target'], [[r['target'], r['width'], r['loss']]], slice(k0, k0 + r['width']),
                          cols[r['target']]))
            k0 += r['width']
            acc[f'reader_{r["target"]}'] = 0.0
            if r['loss'] == 'multinomial':
                acc[f'reader_{r["target"]}_hit'] = 0.0
        if nview:
            acc.update(value_view=0.0, value_decision=0.0)
        last = min(steps, 200)
        S = model.seats
        tokens = (np.asarray(model.present_index(), np.int64), T_STEP) if static else None
        # (a sparse window: the static training's batches travel as their non-zeros, dense on the device)
        feed = batches(W, rng, steps, c['batch'], dev, c.get('train_prefetch', 0), tokens=tokens,
                       coo=static and W.sparse)
        # the gated segments (docs/az.md 43.6): per segment the window's rows holding its tokens, and the steps whose
        # batch held some (a gate still exactly 0 after GATE_STUCK_STEPS of them is said loudly)
        gseen = gated_rows(model, W)
        gsteps = [0] * len(gseen)
        for step in range(steps):
            self.check('training')
            g_lr = lr * min(1.0, (step + 1) / c['lr_warmup_steps']) if fresh and c['lr_warmup_steps'] else lr
            for g in opt.param_groups:
                g['lr'] = g_lr
            idx, b = next(feed)
            for k, has in enumerate(gseen):
                gsteps[k] += bool(has[idx].any())
            with PR.train_scope(c, dev):           # (train_tf32 / infer_precision 'tf32': docs/az.md 57; else no context)
                rk = forward_kw(b)                     # (variable-length rows: tail / ov; {} without - the calls of before)
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                    if static:
                        o = model.forward_static(b['x'], b['n_players'], b['full'], b['ntok'], aux=bool(aw), **rk)
                        plog, vlog, mp = o[:3]
                        if aw:
                            ap = o[3]
                    elif aw:
                        plog, vlog, mp, ap = model(b['x'], b['n_players'], aux=True, **rk)
                    else:
                        plog, vlog, mp = model(b['x'], b['n_players'], **rk)
                plog, vlog, mp = plog.float(), vlog.float(), mp.float()
                logp = F.log_softmax(plog.masked_fill(~b['mask'], -1e9), dim=1)
                if nview:
                    dec = b['mask'].any(1).float()                         # rows with options: decisions
                    lp = (-(b['pi'] * logp).sum(1) * dec).sum() / dec.sum().clamp(min=1.0)
                else:
                    lp = -(b['pi'] * logp).sum(1).mean()
                zt = ((1 - vq) * b['z'] + vq * b['q'])[:, :S]
                lv = -(zt * F.log_softmax(vlog, dim=1).clamp(min=-1e4)).sum(1).mean()
                present = (torch.arange(S, device=b['x'].device)[None, :] < b['n_players'][:, None]).float()
                lm = (((mp - b['sc'][:, :S]) ** 2) * present).sum(1).mean() / 2
                loss = lp + lv + mw * lm
                terms = [lp.detach(), lv.detach(), lm.detach()]
                if aw:
                    # (a window with shards of an older layout: each target's rows, docs/az.md 37)
                    tkw = {'tmask': b['aux_tmask']} if 'aux_tmask' in b else {}
                    la = AUX.losses(self.aux, ap.float(), b['aux'], b['aux_mask'], **tkw)
                    for name, v in la.items():
                        if self.aux_w[name] > 0:
                            loss = loss + self.aux_w[name] * v['loss']
                        terms.append(v['loss'].detach())
                    # the readers: their targets' losses on their own outputs (docs/az.md 36)
                    lr_ = {}
                    for name, lay, rsl, tsl in rcols:
                        rkw = {'tmask': b['aux_tmask'][:, tidx[name]:tidx[name] + 1]} if tkw else {}
                        lr_[name] = AUX.losses(lay, ap[:, rsl].float(), b['aux'][:, tsl], b['aux_mask'], **rkw)[name]
                        loss = loss + self.aux_w[name] * lr_[name]['loss']
                        terms.append(lr_[name]['loss'].detach())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                # the non-finite guard (docs/az.md 4.1): one device sync per step, before the step
                if not bool(torch.isfinite(torch.stack(terms + [gnorm.float()])).all()):
                    with torch.no_grad():
                        per = {'policy': -(b['pi'] * logp).sum(1),
                               'value': -(zt * F.log_softmax(vlog, dim=1).clamp(min=-1e4)).sum(1),
                               'margin': (((mp - b['sc'][:, :S]) ** 2) * present).sum(1) / 2}
                    named = {'policy': lp, 'value': lv, 'margin': lm}
                    if aw:
                        named.update({f'aux_{name}': v['loss'] for name, v in la.items()})
                        named.update({f'reader_{name}': v['loss'] for name, v in lr_.items()})
                    self.nonfinite_step(it, step, steps, b, idx, W, model, named,
                                        gnorm, per, dict(lr=g_lr, value_q=vq, margin_loss_w=mw, amp=amp, device=dev))
                opt.step()
            if step >= steps - last:
                with torch.no_grad():
                    p = logp.exp()
                    if nview:
                        ent = (-(p * logp.clamp(min=-30)).sum(1) * dec).sum() / dec.sum().clamp(min=1.0)
                        lvr = -(zt * F.log_softmax(vlog, dim=1).clamp(min=-1e4)).sum(1)
                        acc['value_view'] += ((lvr * (1 - dec)).sum() / (1 - dec).sum().clamp(min=1.0)).item() / last
                        acc['value_decision'] += ((lvr * dec).sum() / dec.sum().clamp(min=1.0)).item() / last
                    else:
                        ent = -(p * logp.clamp(min=-30)).sum(1).mean()
                    vacc = (vlog.argmax(1) == b['z'][:, :S].argmax(1)).float().mean()
                acc['policy'] += lp.item() / last
                acc['value'] += lv.item() / last
                acc['margin'] += lm.item() / last
                acc['entropy'] += ent.item() / last
                acc['value_acc'] += vacc.item() / last
                if aw:
                    for name, v in la.items():
                        acc[f'aux_{name}'] += v['loss'].item() / last
                        if 'hit' in v:
                            acc[f'aux_{name}_hit'] += v['hit'].item() / last
                    for name, v in lr_.items():
                        acc[f'reader_{name}'] += v['loss'].item() / last
                        if 'hit' in v:
                            acc[f'reader_{name}_hit'] += v['hit'].item() / last
        feed.close()
        model.eval()
        ost = opt.state_dict()

        def stats():
            secs = time.time() - t0
            out = dict({k: round(v, 5) for k, v in acc.items()}, steps=steps, window_samples=W.N, window_loaded=W.loaded,
                       window_reused=W.reused,
                       window_shards=len(paths), window_mb=round(W.nbytes / 1e6, 1), load_s=round(load_s, 2), lr=lr,
                       value_q=vq, seconds=secs, samples_per_s=steps * c['batch'] / max(secs - load_s, 1e-9), device=dev)
            if nview:
                out['window_view_samples'] = nview
            if c.get('train_tf32') and torch.device(dev).type == 'cuda':
                out['tf32'] = True                 # (docs/az.md 57)
            if aw:
                out['aux'] = dict(AUX.window_stats(W, self.aux), weights=dict(self.aux_w))
                if added:
                    out['aux']['head_added'] = True
                if widened:
                    out['aux']['head_widened'] = {'from': [t[0] for t in widened],
                                                  'added': [t[0] for t in self.aux if t not in widened]}
            if readers:
                out['readers'] = {'targets': [r['target'] for r in readers], 'detach': bool(model.reader_detach)}
                if r_added:
                    out['readers']['added'] = True
            if W.tail is not None or W.ov is not None:
                # variable-length rows (docs/az.md 43.3): the window's tails and the network's gates (g = max(theta, 0))
                tc = W.tail.counts() if W.tail is not None else np.zeros(0, np.int64)
                out['tail'] = {'rows': int(np.count_nonzero(tc)), 'tokens': int(tc.sum()), 'max': int(tc.max(initial=0)),
                               'overrides': int(W.ov.NO) if W.ov is not None else 0}
                gates_ = model.gates() if hasattr(model, 'gates') else {}
                if gates_:
                    out['tail']['gates'] = {k: round(v, 6) for k, v in gates_.items()}
                    out['tail']['gate_steps'] = dict(zip(gates_, gsteps))
                    stuck = stuck_gates(gates_, gsteps)
                    if stuck:
                        out['tail']['gates_stuck'] = stuck
            return out
        stuck = stuck_gates(model.gates(), gsteps) if gseen else []
        if stuck:
            self.log(f'iter {it}: WARNING gate{"s" if len(stuck) > 1 else ""} {", ".join(stuck)} still exactly 0 after '
                     f'{", ".join(str(gsteps[list(model.gates()).index(n)]) for n in stuck)} training steps whose batches '
                     f'held {"their" if len(stuck) > 1 else "its"} tokens: the segment changes nothing yet (docs/az.md '
                     f'43.6; an opening gate needs a gradient pushing it up)')
        return model, ost, stats

    def opt_path(self):
        return os.path.join(self.run, 'models', 'opt_latest.pt')

    def save_trained(self, it, model, ost):
        """Checkpoint `it` and the optimizer state (atomic; NonFinite before either is written)."""
        opt_path = self.opt_path()
        check_state(ost, opt_path)                 # NonFinite before either file is written
        save(model, model_path(self.run, it), {'iter': it})
        tmp = opt_path + '.tmp'
        torch.save({'iter': it, 'state': ost}, tmp)
        os.replace(tmp, opt_path)

    def debug_dir(self):
        return os.path.join(self.run, 'debug')

    def nonfinite_step(self, it, step, steps, b, idx, W, model, terms, gnorm, per, info):
        """Training step `step` of iteration `it` produced a NaN / inf loss term or gradient norm:
        save the batch (the tensors fed to the model, where its rows came from, the per-sample
        losses, the weights before the step) to <run>/debug/nonfinite_iter_NNNN_step_SSSS.pt and
        raise NonFinite before optimizer.step()."""
        terms = {k: float(v) for k, v in terms.items()}
        gn = float(gnorm)
        bad = [k for k, v in terms.items() if not math.isfinite(v)] + ([] if math.isfinite(gn) else ['grad_norm'])
        per = {k: v.detach().float().cpu() for k, v in per.items()}
        rows = np.flatnonzero(~torch.isfinite(torch.stack(list(per.values()))).all(0).numpy())
        ins = [k for k in ('x', 'pi', 'z', 'q', 'sc') if not bool(torch.isfinite(b[k]).all())]
        wbad = [n for n, t in model.state_dict().items() if t.is_floating_point() and not bool(torch.isfinite(t).all())]
        src = W.provenance(idx[rows] if len(rows) else idx)
        prov = '; '.join(f'{os.path.relpath(p, self.run)} rows {head(r, 8)}' for p, r in src[:6])
        if len(src) > 6:
            prov += f'; ... (+{len(src) - 6} more shards)'
        path = os.path.join(self.debug_dir(), f'nonfinite_iter_{it:04d}_step_{step + 1:04d}.pt')
        os.makedirs(self.debug_dir(), exist_ok=True)
        tmp = path + f'.{os.getpid()}.tmp'
        torch.save({'iter': it, 'step': step + 1, 'steps': steps, 'terms': terms, 'grad_norm': gn, 'nonfinite': bad,
                    'batch': {k: v.detach().cpu() for k, v in b.items()}, 'window_rows': idx, 'shards': W.paths,
                    'shard_of_row': np.searchsorted(W.starts, idx, side='right') - 1, 'row_in_shard': W.src_row[idx],
                    'bad_batch_rows': rows, 'per_sample': per, 'model_config': model.config,
                    'model_state': {k: v.detach().cpu() for k, v in model.state_dict().items()}, **info}, tmp)
        os.replace(tmp, path)
        what = (f'{len(rows)} of {len(idx)} batch rows have a non-finite per-sample loss, from: {prov}' if len(rows)
                else f'every per-sample loss is finite (the gradient is not); the batch came from: {prov}')
        raise NonFinite(
            f'iter {it} training step {step + 1} of {steps}: non-finite {", ".join(bad)} before optimizer.step() '
            f'(policy {terms["policy"]:.5g}, value {terms["value"]:.5g}, margin {terms["margin"]:.5g}, '
            f'grad norm {gn:.5g}); batch inputs {"non-finite: " + ", ".join(ins) if ins else "finite"}; weights '
            f'{"non-finite: " + head(wbad, 6) if wbad else "finite"}; {what}. Batch, per-sample losses and '
            f'weights saved to {path}')

    def drop_data(self, d, strict=False):
        """Delete data directory `d`, keeping any quarantined shard in it (*.bad.npz, moved to
        <run>/debug/)."""
        for p in glob.glob(os.path.join(d, '*' + BAD)):
            os.makedirs(self.debug_dir(), exist_ok=True)
            os.replace(p, os.path.join(self.debug_dir(), f'{os.path.basename(d)}_{os.path.basename(p)}'))
        shutil.rmtree(d, ignore_errors=not strict)

    # ---------------------------------------------------------------- evaluation
    def opp_seat(self, opp, sims):
        if opp == 'nn':
            return self.nn_seat('o', sims)
        return G.seat_dict(opp)

    def eval_chained(self):
        """The evaluation spec's games chain their episodes (docs/az.md 42: its rows are contests, and the evaluation
        collects their games too); False for every other game, whose evaluation calls are those of before."""
        got = getattr(self, '_eval_chained', None)
        if got is None:
            c = self.cfg
            spec = c.get('eval_spec') or package.active().eval_spec_of(c['game'], c['spec'])
            got = self._eval_chained = G.chained(c['game'], spec, (c.get('players') or [2])[0])
        return got

    def play_match(self, it, opp, n_games, sims, seed, opp_model=None, paired=False, model=None, games=None,
                   rec=None):
        """Checkpoint `it` against `opp` ('nn' + opp_model, a bot name or 'ext:<name>'), seats
        alternating. -> rows (score, margin, rounds, over) of the checkpoint. `paired`: paired games
        (docs/az.md 20.3); `model`: another network than checkpoint `it` (a path: an anchor's
        calibration, docs/az.md 20.1). A game that chains its episodes (docs/az.md 42) plays contests: a row is
        a contest (a match), and `games` (a list) receives the checkpoint's games (`games.episode_rows`). `rec`:
        (kind, iteration, the checkpoint's label, the opponent's label) - with game_records its games' records
        (docs/az.md 59.3; the games are the same)."""
        if n_games <= 0:
            return []
        P = 2
        a = self.nn_seat('m', sims)
        o = self.opp_seat(opp, sims)
        seats = [[a if s == g % P else o for s in range(P)] for g in range(n_games)]
        mp = model or model_path(self.run, it)
        evs = {'m': self.evaluator(mp)}
        if opp == 'nn':
            evs['o'] = self.evaluator(opp_model)
        ext = {}
        if G.is_external(opp):
            ext[opp[4:]] = G.external(opp[4:], seed)
        drv = self.driver(seats, seed=seed, conc=min(self.cfg['conc'], n_games), groups=self.match_groups(ext),
                          paired=paired)
        sink = self.match_sink(rec[0], rec[1]) if rec else None
        if sink is not None:
            drv.set_game_log(True)                 # (game_records, docs/az.md 59.3)
        drive(drv, evs, ext, check=lambda: self.check('evaluation'))
        results = drv.take_results()
        if sink is not None:
            rule = self.eval_tag()
            pm = GR.net_player(mp, rec[2], a, rule)
            po = GR.net_player(opp_model, rec[3], o, rule) if opp == 'nn' else GR.bot_player(opp, rec[3])
            sink.add_rows(results, lambda g: [pm, po] if g % P == 0 else [po, pm],
                          {'driver_seed': int(seed), 'paired': bool(paired)})
        rows = []
        for r in sorted(results, key=lambda r: r['gid']):
            me = r['gid'] % P
            sc = r['scores']
            rows.append((r['result'][me], sc[me] - max(sc[j] for j in range(len(sc)) if j != me), r['rounds'], r['over']))
            if games is not None:
                games.extend(G.episode_rows(r, me))
        return rows

    def play_matches(self, it, opps, n_games, sims, seed, paired=False, paths=None, games=None, rec=None):
        """Checkpoint `it` against each of the checkpoints `opps` (n_games each, seats alternating
        within each match) in ONE driver: every opponent is its own evaluator key, so the
        checkpoint's network batches hold the leaves of all the matches. -> {opp: rows} as
        play_match. `paired`: paired games (n_games even: a pair never spans two opponents);
        `paths`: {opp: its network's path} for opponents that are not checkpoints of the run (the
        anchors, docs/az.md 20.1). `games` (a dict): {opp: the checkpoint's games} of a chained game's contests
        (docs/az.md 42). `rec`: (kind, iteration, the checkpoint's label, {opp: its label}) - with game_records its
        games' records (docs/az.md 59.3)."""
        P = 2
        a = self.nn_seat('m', sims)
        evs = {'m': self.evaluator(model_path(self.run, it))}
        seats = []
        opath = {}
        oseat = {}
        for t, j in enumerate(opps):
            o = self.nn_seat(f'o{t}', sims)
            opath[j] = paths[j] if paths and j in paths else model_path(self.run, j)
            oseat[j] = o
            evs[f'o{t}'] = self.evaluator(opath[j])
            seats += [[a if s == g % P else o for s in range(P)] for g in range(n_games)]
        if not seats:
            return {}
        drv = self.driver(seats, seed=seed, conc=min(self.cfg['conc'], len(seats)), paired=paired)
        sink = self.match_sink(rec[0], rec[1]) if rec else None
        if sink is not None:
            drv.set_game_log(True)                 # (game_records, docs/az.md 59.3)
        drive(drv, evs, check=lambda: self.check('evaluation'))
        results = drv.take_results()
        if sink is not None:
            rule = self.eval_tag()
            pm = GR.net_player(model_path(self.run, it), rec[2], a, rule)
            po = {j: GR.net_player(opath[j], (rec[3] or {}).get(j, j), oseat[j], rule) for j in opps}

            def players_of(gid):
                t, g = divmod(gid, n_games)
                o = po[opps[t]]
                return [pm, o] if g % P == 0 else [o, pm]
            sink.add_rows(results, players_of, {'driver_seed': int(seed), 'paired': bool(paired)})
        out = {j: [] for j in opps}
        for r in sorted(results, key=lambda r: r['gid']):
            t, g = divmod(r['gid'], n_games)
            me = g % P
            sc = r['scores']
            out[opps[t]].append((r['result'][me], sc[me] - max(sc[q] for q in range(len(sc)) if q != me), r['rounds'],
                                 r['over']))
            if games is not None:
                games.setdefault(opps[t], []).extend(G.episode_rows(r, me))
        return out

    def bots_match(self, a, b, n_games, seed, rec_it=None):
        """Two non-network players (Elo reference games). -> score of a. `rec_it`: with game_records, the records'
        iteration (kind 'ref', docs/az.md 59.3)."""
        seats = [[G.seat_dict(a), G.seat_dict(b)] if g % 2 == 0 else [G.seat_dict(b), G.seat_dict(a)] for g in range(n_games)]
        ext = {}
        for s in (a, b):
            if G.is_external(s):
                ext[s[4:]] = G.external(s[4:], seed)
        drv = self.driver(seats, seed=seed, conc=min(self.cfg['conc'], n_games), groups=self.match_groups(ext))
        sink = self.match_sink('ref', rec_it) if rec_it is not None else None
        if sink is not None:
            drv.set_game_log(True)                 # (game_records, docs/az.md 59.3)
        drive(drv, {}, ext, check=lambda: self.check('reference games'))
        results = drv.take_results()
        if sink is not None:
            pa, pb = GR.bot_player(a), GR.bot_player(b)
            sink.add_rows(results, lambda g: [pa, pb] if g % 2 == 0 else [pb, pa], {'driver_seed': int(seed)})
        return sum(r['result'][r['gid'] % 2] for r in results)

    def evaluate(self, it, m):
        c = self.cfg
        t0 = time.time()
        tag = self.eval_tag()                      # the move rule, recorded unless the default
        pg = []
        gk = {'games': pg} if self.eval_chained() else {}       # (docs/az.md 42; else the calls of before)
        m['eval_yard'] = summarize(self.play_match(it, self.yard, c['eval_games'], c['eval_sims'], seed=7919 * it + 1,
                                                   **self.rec_kw('play_match', rec=('eval', it, elo.ckpt_name(it),
                                                                                    self.yard)), **gk))
        m['eval_yard']['opp'] = self.yard
        if pg:
            # a chained game's contests (docs/az.md 42): the rows above are matches, these its games
            m['eval_yard']['per_game'] = G.summarize_games(pg)
        self.eval_single_games(m['eval_yard'], pg)
        if tag != 'visits':
            m['eval_yard']['select'] = tag
        self.log(f'iter {it} vs {self.yard}: {m["eval_yard"]}')
        if c['eval_random_games'] and self.yard != 'random':
            pg = []
            gk = {'games': pg} if self.eval_chained() else {}
            m['eval_random'] = summarize(self.play_match(it, 'random', c['eval_random_games'], c['eval_sims'],
                                                         seed=7919 * it + 2,
                                                         **self.rec_kw('play_match',
                                                                       rec=('eval', it, elo.ckpt_name(it), 'random')),
                                                         **gk))
            if pg:
                m['eval_random']['per_game'] = G.summarize_games(pg)
            self.eval_single_games(m['eval_random'], pg)
            if tag != 'visits':
                m['eval_random']['select'] = tag
            self.log(f'iter {it} vs random: {m["eval_random"]}')
        self.extra_evals(it, m)
        m.setdefault('phases', {})['eval_s'] = time.time() - t0

    def extra_evals(self, it, m):
        """The game package's other yardsticks of checkpoint `it` (GamePackage.evals): measured
        and logged under m['extras'][name], never fed back. One that raises does not stop the
        run (a yardstick, not the loop): its error is logged (EXTRA EVAL FAILED) and recorded as
        m['extras'][name] = {'error': ...}. One with a cadence of its own (GamePackage.evals_every,
        docs/az.md 40) runs only when it is due and is passed over silently otherwise."""
        pkg = package.active()
        for name, fn in pkg.evals_of(self.cfg['game']).items():
            if not pkg.eval_due(name, self.cfg, it):
                continue
            t0 = time.time()
            try:
                r = fn(self, it)
            except Paused:
                raise
            except Exception as e:                 # noqa: BLE001 - recorded, loudly
                m.setdefault('extras', {})[name] = {'error': f'{type(e).__name__}: {e}'[:500]}
                self.log(f'iter {it} {name}: EXTRA EVAL FAILED: {type(e).__name__}: {e}')
                continue
            if r is None:
                self.log(f'iter {it} {name}: skipped')
                continue
            m.setdefault('extras', {})[name] = dict(r, seconds=round(time.time() - t0, 2))
            self.log(f'iter {it} {name}: {_fmt(r)}')

    def elo_update(self, latest, current=None):
        """The Elo pool of the evaluation rule (docs/az.md 5.4: elo/ for 'visits', elo/<rule>/ for
        another, which holds only that rule's evaluations and plays its Elo matches from the
        iteration it began at, `since`): the evaluations not in it yet, the reference and Elo
        matches it lacks, the refit. -> (ratings, best)."""
        c = self.cfg
        t0 = time.time()
        tag = self.eval_tag()
        res = elo.load_results(self.run, anchor=self.yard, tag=tag)
        if tag != 'visits':
            res.setdefault('select', tag)
            res.setdefault('since', latest)
        if self.yard != 'random' and not elo.has(res, 'random', self.yard) and c['ref_games']:
            s = self.bots_match('random', self.yard, c['ref_games'], seed=17, **self.rec_kw('bots_match', rec_it=latest))
            elo.add(res, 'random', self.yard, s, c['ref_games'])
            self.log(f'reference: random vs {self.yard}: {s:.1f}/{c["ref_games"]}')
        logged = res.setdefault('logged', [])
        for m in read_metrics(self.run) + ([current] if current else []):
            name = elo.ckpt_name(m['iter'])
            if name in logged:
                continue
            if m.get('eval_yard') and m['eval_yard'].get('select', 'visits') != tag:
                continue                           # another rule's evaluation: never in this pool
            for k, opp in (('eval_yard', self.yard), ('eval_random', 'random')):
                e = m.get(k)
                if e and e.get('games'):
                    elo.add(res, name, e.get('opp', opp), e['score'], e['games'])
            if m.get('eval_yard'):
                logged.append(name)
                if 'since' in res:
                    res['since'] = min(res['since'], m['iter'])
        elo.save_results(self.run, res, tag=tag)
        e = max(1, int(c['eval_every']))
        since = res.get('since', 0)
        # (elo_games 0: no checkpoint-vs-checkpoint matches - the anchors' games alone, docs/az.md 56.2)
        todo = [(k, j) for k in range(e, latest + 1, e) if k >= since and c['elo_games']
                for j in elo.opponents(k, e, c.get('elo_offsets', ''), c.get('elo_opponents', 0))
                if j >= 0 and os.path.exists(model_path(self.run, j))
                and os.path.exists(model_path(self.run, k))
                and not elo.has(res, elo.ckpt_name(k), elo.ckpt_name(j))]
        sims = c.get('elo_sims') or c['eval_sims']
        pk = {'paired': True} if c.get('elo_paired') else {}     # (docs/az.md 20.3; off: the calls of before)

        def record(k, j, rows, games=None):
            sc = sum(r[0] for r in rows)
            elo.add(res, elo.ckpt_name(k), elo.ckpt_name(j), sc, len(rows))
            elo.save_results(self.run, res, tag=tag)
            # (a chained game's contests, docs/az.md 42: the pool rates the matches; the games are logged beside them)
            pg = f' (games {sum(g[0] for g in games):.1f}/{len(games)})' if games else ''
            self.log(f'elo match {elo.ckpt_name(k)} vs {elo.ckpt_name(j)}: {sc:.1f}/{len(rows)}{pg}{elo.pool_note(tag)}')
        if c.get('elo_together'):
            for k in sorted({k for k, _ in todo}):
                js = [j for kk, j in todo if kk == k]
                gs = {}
                gk = {'games': gs} if self.eval_chained() else {}
                rk = ('elo', latest, elo.ckpt_name(k), {j: elo.ckpt_name(j) for j in js})
                for j, rows in self.play_matches(k, js, c['elo_games'], sims, seed=31 + 7919 * k,
                                                 **self.rec_kw('play_matches', rec=rk), **gk, **pk).items():
                    record(k, j, rows, gs.get(j))
        else:
            for k, j in todo:
                gs = []
                gk = {'games': gs} if self.eval_chained() else {}
                record(k, j, self.play_match(k, 'nn', c['elo_games'], sims, seed=31 + 7919 * k + 101 * j,
                                             opp_model=model_path(self.run, j),
                                             **self.rec_kw('play_match', rec=('elo', latest, elo.ckpt_name(k),
                                                                              elo.ckpt_name(j))), **gk, **pk), gs)
        anchors = elo.parse_anchors(c.get('elo_anchors', ''))
        if anchors:
            self.anchor_matches(res, anchors, latest, tag, sims, pk)
        ratings = elo.fit(res, anchor=self.yard)
        # raw offsets, a rule's pool begun mid-run and a run back at a rule after another rate checkpoints
        # that never played the yardstick in this pool: flagged "evaluated": false in ratings.json and
        # models/index.json, never models/best.pt (None, a default run's pool: every rated one is evaluated)
        evaluated = set(logged) if c.get('elo_offsets') or tag != 'visits' or elo.other_pools(self.run, tag) else None
        elo.write_ratings(self.run, ratings, self.yard, tag=tag, evaluated=evaluated)
        best = elo.tag_checkpoints(self.run, ratings, latest, self.yard, tag=tag, evaluated=evaluated)
        if anchors:
            # the fit with the anchors fixed (docs/az.md 20.1): every player of the pool, the yardstick too
            fixed = {n: a['elo'] for n, a in res['anchors'].items() if a.get('elo') is not None}
            ar = elo.fit_fixed(res, fixed)
            elo.write_anchored(self.run, ar, res['anchors'], tag)
            me = ar.get(elo.ckpt_name(latest))
            if current is not None and me and me[2]:
                current['elo_anchored'] = elo.row(me, tag)
        if current is not None:
            current.setdefault('phases', {})['elo_s'] = time.time() - t0
        return ratings, best

    # ---------------------------------------------------------------- fixed anchors (docs/az.md 20.1)
    def anchor_file_sha(self, path):
        """sha256 of an anchor's file (cached by size and mtime)."""
        import hashlib
        st = os.stat(path)
        key = (st.st_size, st.st_mtime_ns)
        got = self.anchor_sha.get(path)
        if got and got[0] == key:
            return got[1]
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 20), b''):
                h.update(chunk)
        self.anchor_sha[path] = (key, h.hexdigest())
        return h.hexdigest()

    def check_anchors(self):
        """Every anchor of elo_anchors exists and is a network of this build's encoding (with the
        auxiliary head when the evaluation's root belief needs it): else AnchorRefused / EncodingMismatch
        (the run is refused, not restarted)."""
        for label, path in elo.parse_anchors(self.cfg.get('elo_anchors', '')):
            if not os.path.exists(path):
                raise AnchorRefused(f'elo_anchors: the anchor {label!r} ({path}) does not exist')
            check_checkpoint(path, self.cfg['game'])
            if float(self.cfg.get('eval_belief_tilt', 0.0) or 0.0) > 0:
                m, _ = load(path, 'cpu', game=self.cfg['game'])
                check_belief_head(m, self.cfg['game'], f'eval_belief_tilt (the anchor {label!r}, {path})')

    def anchor_matches(self, res, anchors, latest, tag, sims, pk):
        """The anchors' part of `elo_update` (docs/az.md 20.1): each anchor's file checked against the
        sha256 it was fixed with; a new anchor fixed (the pool's first at elo_anchor_elo, a later one by
        elo_anchor_calib_games games against each anchor fixed before it, then a fit of those games
        alone with the earlier ones fixed); then the anchor games of every evaluated checkpoint
        (iteration >= the pool's `since` and elo_anchor_from) that lacks them, elo_anchor_games each, all
        of a checkpoint's anchors in one driver. Everything recorded in `res` (saved after each match)."""
        c = self.cfg
        known = res.setdefault('anchors', {})
        named = [(elo.anchor_name(lb), lb, path) for lb, path in anchors]
        for name, lb, path in named:
            if not os.path.exists(path):
                raise AnchorRefused(f'elo_anchors: the anchor {lb!r} ({path}) does not exist')
            sha = self.anchor_file_sha(path)
            if name in known and known[name].get('sha256') not in (None, sha):
                raise AnchorRefused(f'elo_anchors: the anchor {lb!r} ({path}, sha256 {sha[:12]}) is not the network '
                                    f'it was fixed with in this pool ({known[name]["sha256"][:12]}, '
                                    f'{known[name].get("file")}): another file under the same label would move the '
                                    f'scale - give it another label')
        save = lambda: elo.save_results(self.run, res, tag=tag)
        for i, (name, lb, path) in enumerate(named):
            if known.get(name, {}).get('elo') is not None:
                continue
            entry = {'label': lb, 'file': os.path.basename(path), 'sha256': self.anchor_file_sha(path), 'since': latest}
            fixed = {n: a['elo'] for n, a in known.items() if a.get('elo') is not None}
            if not fixed:
                entry.update(elo=float(c['elo_anchor_elo']), how='set (elo_anchor_elo)')
            else:
                ng = int(c.get('elo_anchor_calib_games', 0))
                if ng <= 0:
                    raise SystemExit(f'elo_anchors: the anchor {lb!r} is new and the pool has fixed anchors already: '
                                     f'it needs elo_anchor_calib_games > 0 to be fixed against them')
                others = [n for n in fixed]
                paths = {n: known[n].get('path') for n in others}
                for n, _, p in named:
                    paths[n] = p
                keys = []
                for j, other in enumerate(sorted(others)):
                    op = paths.get(other)
                    if not elo.has(res, name, other):
                        if not op or not os.path.exists(op):
                            raise AnchorRefused(f'elo_anchors: calibrating {lb!r} needs the fixed anchor {other!r}, '
                                                f'which is not among elo_anchors (its file is needed)')
                        rows = self.play_match(None, 'nn', ng, sims, seed=97 + 1013 * (i + 1) + 31 * j, opp_model=op,
                                               model=path, **self.rec_kw('play_match', rec=('anchor', latest, name,
                                                                                            other)), **pk)
                        sc = sum(r[0] for r in rows)
                        elo.add(res, name, other, sc, len(rows))
                        save()
                        self.log(f'elo anchor calibration {name} vs {other}: {sc:.1f}/{len(rows)}{elo.pool_note(tag)}')
                    keys.append(f'{min(name, other)}|{max(name, other)}')
                fit = elo.fit_fixed(res, fixed, pairs=keys)
                entry.update(elo=round(fit[name][0], 1), se=round(fit[name][1], 1),
                             how=f'calibrated: {ng} games against each of {sorted(others)}')
            entry['path'] = path
            known[name] = entry
            save()
            self.log(f'elo anchor {name} fixed at {entry["elo"]:.1f} ({entry["how"]}){elo.pool_note(tag)}')
        for name, lb, path in named:                # (the path it is played from now: a remote mirror's)
            known[name]['path'] = path
        e = max(1, int(c['eval_every']))
        since = max(res.get('since', 0), int(c.get('elo_anchor_from', 0) or 0))
        ng = int(c.get('elo_anchor_games', 0))
        if ng <= 0:
            return
        for k in range(e, latest + 1, e):
            if k < since or not os.path.exists(model_path(self.run, k)):
                continue
            todo = [(name, path) for name, _, path in named if not elo.has(res, elo.ckpt_name(k), name)]
            if not todo:
                continue
            got = self.play_matches(k, [n for n, _ in todo], ng, sims, seed=53 + 7919 * k, paths=dict(todo),
                                    **self.rec_kw('play_matches', rec=('anchor', latest, elo.ckpt_name(k),
                                                                       {n: n for n, _ in todo})), **pk)
            for name, rows in got.items():
                sc = sum(r[0] for r in rows)
                elo.add(res, elo.ckpt_name(k), name, sc, len(rows))
                save()
                self.log(f'elo match {elo.ckpt_name(k)} vs {name}: {sc:.1f}/{len(rows)}{elo.pool_note(tag)}')

    def heldout_eval(self, it, m):
        """The held-out losses of checkpoint `it` (docs/az.md 20.2) -> m['heldout'] + a log line. A
        failure is logged (HELDOUT FAILED) and recorded, never the run's end (a yardstick)."""
        from .heldout import HeldOut, fmt
        c = self.cfg
        dev = c.get('heldout_device') or c['train_device']
        try:
            if self.heldout is None:
                self.heldout = HeldOut(c['heldout_shards'], game=c['game'])
            model, _ = load(model_path(self.run, it), dev, game=c['game'])
            m['heldout'] = self.heldout.evaluate(model, dev)
            del model
        except Paused:
            raise
        except Exception as e:                     # noqa: BLE001 - recorded, loudly
            m['heldout'] = {'error': f'{type(e).__name__}: {e}'[:500]}
            self.log(f'iter {it} heldout: HELDOUT FAILED: {type(e).__name__}: {e}')
            return
        self.log(f'iter {it} heldout {fmt(m["heldout"])}')

    # ---------------------------------------------------------------- the loop
    def partial_path(self, it):
        return os.path.join(self.run, 'models', f'iter_{it:04d}.json')

    def phase_dir(self, it):
        return os.path.join(self.run, 'data', f'iter_{it:04d}')

    def phase_done(self, it, quiet=False):
        """Iteration `it` (no checkpoint yet) resumes: its self-play phase's DONE.json record when the phase finished
        before the interruption and its data directory is exactly as the marker records it (read_phase_done; logged
        unless `quiet`), else None - the phase is played (again), as before the marker (docs/az.md 47.1)."""
        rec, why = read_phase_done(self.phase_dir(it), it)
        if rec is not None and not quiet:
            self.log(f'iter {it}: its self-play phase finished before the interruption ({PHASE_DONE}: '
                     f'{len(rec["shards"])} shards, {phase_samples(rec["selfplay"])} samples, as recorded): not played '
                     f'again, training on it')
        elif why:
            self.log(f'iter {it}: {os.path.join(self.phase_dir(it), PHASE_DONE)} does not match its directory ({why}): '
                     f'the phase is played again')
        return rec

    def finish_iter(self, it, m, t0):
        """The checkpoint exists: evaluation, Elo, metrics."""
        c = self.cfg
        _write_json(os.path.join(self.run, 'progress.json'), {'iter': it, 'phase': 'eval', 'time': time.time()})
        evaluated = it % max(1, int(c['eval_every'])) == 0 or it == 0
        if evaluated and c.get('heldout_shards'):
            self.heldout_eval(it, m)               # (docs/az.md 20.2: here, also with eval_remote)
        if self.remote is None:
            if evaluated:
                self.evaluate(it, m)
            ratings, best = self.elo_update(it, m)
            me = ratings.get(elo.ckpt_name(it))
            if me:
                m['elo'] = elo.row(me, self.eval_tag())
                self.log(f'iter {it} elo {me[0]:.0f} +-{1.96 * me[1]:.0f}{elo.pool_note(self.eval_tag())}; '
                         + (f'best {best["file"]} {best["elo"]:.0f}' if best else 'no best yet'))
            if m.get('elo_anchored'):
                a = m['elo_anchored']
                self.log(f'iter {it} elo anchored {a["elo"]:.0f} +-{1.96 * a["se"]:.0f}{elo.pool_note(self.eval_tag())}')
        m['seconds'] = time.time() - t0 + m.get('resumed_seconds', 0)
        m['time'] = time.time()
        append_metrics(self.run, m)
        if self.remote is not None and evaluated:
            self.remote.enqueue(it)
        try:
            os.remove(self.partial_path(it))
        except OSError:
            pass
        self.prune(it)

    def prune(self, it):
        for d in glob.glob(os.path.join(self.run, 'data', 'iter_*')):
            if int(os.path.basename(d)[5:9]) <= it - self.cfg['keep_data']:
                self.drop_data(d)                  # never <run>/debug/ (quarantined shards, debug batches)

    def loop(self):
        c = self.cfg
        run = self.run
        check_devices(c)                           # (a CUDA setting on a machine without CUDA: refused, exit 78)
        # variable-length rows (docs/az.md 43): a draft layout, a stale build, an arch or shard format that cannot
        # carry them - refused before any work (exit 78); nothing for a game without them
        self.check_rows()
        # the farm (docs/az.md 70): inert pool settings warned of; a first start (fresh, or a fork's first) without a
        # farm pool and without a reason, while a published farm build exists, refused (exit 78) before any work - a
        # resumed run only warns
        first = first_start(run)
        check_farm_use(run, c, first, self.log)
        start = latest_iter(run)
        if start is None:
            save(self.new_model(), model_path(run, 0), {'iter': 0})
            start = 0
        else:
            # a resume: the newest checkpoint is a network of this build's encoding, or the run
            # refuses to start (EncodingMismatch; exit status EXIT_REFUSED, docs/az.md 10.4)
            check_checkpoint(model_path(run, start), c['game'])
        # the root's belief needs the auxiliary head (HeadMissing: refused the same way, docs/az.md 18)
        self.check_belief_heads(model_path(run, start))
        # the anchors and the held-out set (docs/az.md 20): checked now, refused before any work
        self.check_anchors()
        if self.league is not None:
            # the league's fixed opponents (docs/az.md 14.7): copied / checked now, refused before any work
            self.league.prepare(start + 1)
            self.check_league_specs()
        if c.get('heldout_shards'):
            from .heldout import HeldOut
            try:
                self.heldout = HeldOut(c['heldout_shards'], game=c['game'], features=self.info['num_features'],
                                       actions=self.info['num_actions'])
            except (OSError, ValueError) as e:
                raise HeldOutRefused(f'heldout_shards: {e}') from None
        done = {m['iter'] for m in read_metrics(run)}
        self.log(f'run {run} starting after iter {start}; cfg {json.dumps(c)}')
        if self.forks is not None:
            self.log(f'self-play forks (zero/forks.py): {self.forks.describe()}')
        if RS.enabled(c):
            self.log(f'self-play resignation (zero/resign.py): {RS.fingerprint(c)}')
        if c.get('eval_remote') and str(c['eval_remote']).startswith('pool:'):
            # the run's evaluation on the farm (zero/eval_pool.py, docs/az.md 65)
            from .eval_pool import FarmEval
            self.remote = FarmEval(self, c['eval_remote'])
            self.remote.backfill(start if start in done else start - 1)
            self.log(f'evaluations on the farm: {self.remote.describe()}')
        elif c.get('eval_remote'):
            from .remote import RemoteEval
            self.remote = RemoteEval(self, c['eval_remote'])
            self.remote.backfill(start if start in done else start - 1)
            self.log(f'evaluations on the remote {c["eval_remote"]!r} ({self.remote.spec["host"]})')
        from .remoteplay import remotes_file_in_use
        if c.get('selfplay_remote') or remotes_file_in_use(run):
            # (a list of remotes, or the run directory's selfplay_remotes file - which alone turns remote
            # self-play on: docs/az.md 34)
            from .remoteplay import RemotePlay
            self.rsp = RemotePlay(self, c['selfplay_remote'])
            self.rsp.local(max(2, int(c['groups'])), int(c['conc']), device=c['infer_device'])
            self.rsp.restore(last_rates(read_metrics(run)))
            if not self.rsp.multi and self.rsp.hosts and not self.rsp.pools:
                self.log(f'self-play also on the remote {c["selfplay_remote"]!r} ({self.rsp.spec["host"]}, '
                         f'{self.rsp.procs} worker(s), mirror {self.rsp.rdir}): {c["games"]} games per iteration in '
                         f'total, in flight per machine its throughput share x {self.rsp.inflight:g}'
                         + self.rsp.batch_note() + (', lingering while the run trains' if self.rsp.linger else ''))
            else:
                src = (f'the file {os.path.join(run, "selfplay_remotes")}' if remotes_file_in_use(run)
                       else f'selfplay_remote {c["selfplay_remote"]!r}')
                self.log(f'self-play also on the remotes of {src}: {self.rsp.describe()}: {c["games"]} games per '
                         f'iteration in total, in flight per machine its throughput share x {self.rsp.inflight:g}'
                         + self.rsp.batch_note() + (', lingering while the run trains' if self.rsp.linger else '')
                         + ('' if self.rsp.local_play else '; this machine plays only while no remote worker takes '
                            'work (selfplay_local 0)'))
            if not self.rsp.local_play and not self.rsp.multi:
                self.log('self-play here only while no remote worker takes work (selfplay_local 0)')
        if first:
            # (a fork's first start has passed every start check - the farm's above, the farm pool's settings check in
            # RemotePlay - so its next start is a resume: docs/az.md 70; no-op without fork.json)
            from .tools.fork_run import mark_started
            mark_started(run)
        try:
            self._iterations(start, done)
        finally:
            if self.rsp is not None:
                self.rsp.close()

    def early_remote(self, nxt):
        """Checkpoint nxt - 1 is written: the remote starts iteration nxt's self-play with it now,
        while this machine evaluates (docs/az.md 5.3: on-policy, the checkpoint this machine's
        phase nxt will use). Not after the last iteration, nor when STOP, PAUSE or PAUSE_NEXT is there."""
        if self.rsp is not None and nxt <= self.cfg['iters'] and not runctl.stop_requested(self.run) \
                and not runctl.pause_requested(self.run) and not runctl.pause_next_requested(self.run):
            if self.league is not None:
                self.league.plan(nxt)              # (made here, on the main thread; shipped with the phase)
            self.rsp.begin(nxt)

    def pause_at_boundary(self, last):
        """PAUSE_NEXT (docs/az.md 56.3): iteration `last` is finished - its checkpoint, evaluation and metrics row
        written, every remote shard of its phase fetched - and nothing of the next one has started (no remote head
        start, no lingering: early_remote and the lingers refuse while PAUSE_NEXT is there). PAUSE_NEXT becomes
        PAUSE (PAUSE first: never a moment with neither) and the run pauses: Paused, exit 75; the supervisor
        relaunches it when PAUSE is removed and it resumes after `last`. Only games unfinished at the boundary are
        not kept - in flight, or finished beyond the iteration's quota and held for the next one (counted here) -
        as at any restart."""
        held = len(getattr(self, 'held', None) or ())
        runctl.request_pause(self.run, by=f'PAUSE_NEXT: the boundary after iteration {last}')
        try:
            os.remove(runctl.pause_next_path(self.run))
        except FileNotFoundError:
            pass
        self.log(f'PAUSE_NEXT: iteration {last} is finished and nothing of iteration {last + 1} has started: pausing '
                 f'at the boundary (PAUSE created; {held} finished game(s) held beyond iteration {last}' + "'" + f's quota '
                 f'not kept)')
        if self.pw is not None:
            self.pw.trigger()                      # (the state file's 'pausing' now, never after main's 'paused')
        raise Paused(f'at the boundary after iteration {last}')

    def _iterations(self, start, done):
        c = self.cfg
        run = self.run
        if start not in done:                      # iteration 0, or a checkpoint whose evaluation was interrupted
            t0 = time.time()
            m = {'iter': start}
            if os.path.exists(self.partial_path(start)):
                with open(self.partial_path(start)) as f:
                    m = json.load(f)
                self.log(f'iter {start}: finishing its evaluation (interrupted)')
            self.finish_iter(start, m, t0)
        stop = os.path.join(run, 'STOP')
        for it in range(start + 1, c['iters'] + 1):
            self.check('between iterations')
            if os.path.exists(stop):
                self.log('STOP file found; exiting')
                break
            if runctl.pause_next_requested(run):
                self.pause_at_boundary(it - 1)     # (raises Paused)
            t0 = time.time()
            # a phase that finished before a PAUSE / crash in its training (data/iter_N/DONE.json, verified against the
            # directory, docs/az.md 47.1): trained on as it is, never played again
            done_rec = self.phase_done(it)
            if done_rec is not None:
                sp, sp_s = done_rec['selfplay'], float(done_rec['selfplay_s'])
            else:
                sp = self.selfplay(it)
                sp_s = time.time() - t0
                self.log(f'iter {it} selfplay: {_fmt(sp)}')
                if not (sp.get('remote') or {}).get('cut'):
                    mark_phase_done(self, it, sp, sp_s)
            t1 = time.time()
            self.linger_start(it)                  # (selfplay_local_linger: self-play on while it trains)
            try:
                tr = self.train(it, phase_samples(sp))
            except BaseException:
                self.linger_stop(quiet=True)
                raise
            t2 = time.time()
            lg = self.linger_stop()
            self.log(f'iter {it} train: {_fmt(tr)}')
            resumed = sp_s if done_rec is not None else 0
            m = {'iter': it, 'selfplay': sp, 'train': tr, 'phases': {'selfplay_s': sp_s, 'train_s': t2 - t1},
                 'resumed_seconds': resumed}
            if done_rec is not None:
                m['selfplay_resumed'] = True       # (its phase played by an earlier process: DONE.json)
            if lg is not None:
                m['linger'] = lg
                self.log(f'iter {it} local linger: {lg["games"]} games in {lg["seconds"]:.1f}s while training '
                         f'({lg["leaves"] / max(lg["seconds"], 1e-9):.0f} leaves/s; {lg["held"]} held for iter {it + 1})')
            _write_json(self.partial_path(it), dict(m, resumed_seconds=time.time() - t0 + resumed), strict=True)
            self.early_remote(it + 1)
            self.finish_iter(it, m, t0)
        if self.rsp is not None:
            self.rsp.close()                       # no more self-play: the remote's workers quit
        if self.remote is not None and not os.path.exists(stop):
            drain_remote_evals(run, [self.remote], self.check, self.log)
        _write_json(os.path.join(run, 'progress.json'), {'phase': 'idle', 'time': time.time()})


class OptimizerStateMismatch(EncodingMismatch):
    """The optimizer state saved with the run's last checkpoint (`models/opt_latest.pt`, its iteration's) does not fit
    the checkpoint's network (docs/az.md 43.10): training on with a fresh optimizer would drop its moments in silence -
    refused (exit 78, not restarted). Deleting the file starts a fresh optimizer deliberately."""


class DeviceRefused(EncodingMismatch):
    """A device setting (train_device, heldout_device, infer_device) names CUDA or MPS and this machine has none
    (docs/az.md 47.7): refused at the run's start (exit 78, not restarted) - never trained on the CPU in silence at a
    fraction of the speed (a rented box without a working driver bills on)."""


def check_devices(cfg, where=''):
    """The run's device settings against this machine (DeviceRefused; `where`: a prefix, e.g. 'resolver_cfg: ')."""
    for k in ('train_device', 'heldout_device', 'infer_device'):
        v = str(cfg.get(k) or '')
        ok = (torch.cuda.is_available() if v.startswith('cuda') else
              torch.backends.mps.is_available() if v.startswith('mps') else True)
        if not ok:
            raise DeviceRefused(f'{where}{k} {v!r}: this machine has no {v.split(":")[0].upper()} device that torch can use '
                                f'(torch {torch.__version__}): refused - fix the driver, or set {k} cpu deliberately')


class RowsRefused(EncodingMismatch):
    """A run whose game or layout has variable-length rows it cannot train exactly (docs/az.md 43: a draft layout, a
    build disagreeing with its layout, an arch other than 'tokens', dense shards): refused like an EncodingMismatch
    (exit 78), never started."""


class AnchorRefused(EncodingMismatch):
    """An Elo anchor the run cannot use (docs/az.md 20.1): missing, or another file than the one it was
    fixed with. An EncodingMismatch, so the run is refused (exit 78) and not restarted."""


class HeldOutRefused(EncodingMismatch):
    """A held-out set the run cannot use (docs/az.md 20.2): missing shards, or another game or encoding.
    Refused like an EncodingMismatch (exit 78)."""


class FarmUseRefused(EncodingMismatch):
    """A fresh start or a fork's first start whose self-play names no farm pool while the game package has a published
    farm build for this commit, and no `selfplay_local_reason` (docs/az.md 70): refused like an EncodingMismatch (exit
    78, not restarted) - say why it stays here, or attach the farm."""


# the pool_* settings a run's farm evaluation reads too (eval_remote 'pool:<farm run>', zero/eval_pool.py, docs/az.md
# 65); every other pool_* setting is the self-play pool's alone (docs/az.md 45)
POOL_EVAL_KEYS = ('pool_build', 'pool_runtime', 'pool_worker', 'pool_url', 'pool_priority', 'pool_needs_ram_mb',
                  'pool_key', 'pool_farm_release', 'pool_expires_days', 'pool_min_agent', 'pool_alternates',
                  'pool_alt_vendor', 'pool_export')
# a reason for test harnesses and smoke runs that start many short runs (docs/az.md 70): the same as the setting,
# never saved in the run's config.json
LOCAL_REASON_ENV = 'ZERO_SELFPLAY_LOCAL_REASON'


def selfplay_pools(run, cfg):
    """The farm pools a run's self-play attaches (docs/az.md 45): the 'pool:<farm run>' names of the run directory's
    `selfplay_remotes` file when it has one (the file replaces the setting, docs/az.md 34), else of `selfplay_remote`."""
    from .remoteplay import REMOTES_FILE, read_remotes_file, remote_names
    names = read_remotes_file(os.path.join(run, REMOTES_FILE)) if run else None
    if names is None:
        names = remote_names(cfg.get('selfplay_remote') or '')
    return [n for n in names if str(n).startswith('pool:')]


def inert_pool_settings(cfg, run=None):
    """The pool_* settings a run sets to something other than their default that do nothing (docs/az.md 70): all of
    them while its self-play attaches no farm pool (`selfplay_pools`), except those its farm evaluation reads when
    `eval_remote` is a pool (POOL_EVAL_KEYS) -> sorted names ([] with a pool)."""
    if selfplay_pools(run, cfg):
        return []
    ev = str(cfg.get('eval_remote') or '').startswith('pool:')
    return sorted(k for k in DEFAULTS if k.startswith('pool_') and k in cfg and cfg[k] != DEFAULTS[k]
                  and not (ev and k in POOL_EVAL_KEYS))


def first_start(run):
    """Whether this start is a run's first (docs/az.md 70): no checkpoint yet (a fresh start), or a fork whose
    `fork.json` (tools/fork_run.py) has not been marked started. A run that has started once - every run resumed after
    PAUSE, a crash or a restart, and every fork made before fork.json existed - is not."""
    from .tools.fork_run import read_fork
    if latest_iter(run) is None:
        return True
    f = read_fork(run)
    return f is not None and not f.get('started')


def check_farm_use(run, cfg, first, log, published=None):
    """The run's farm use at its start (docs/az.md 70), before any work. With a self-play farm pool: nothing. Without
    one: (1) pool_* settings that do nothing (`inert_pool_settings`) - a loud warning; (2) the run's reason to stay on
    this machine (`selfplay_local_reason`, else $ZERO_SELFPLAY_LOCAL_REASON) is logged and that is all; (3) without a
    reason, the game package's published farm build for this commit (`published(run, cfg)`, default
    `GamePackage.published_farm_build`; asked with a reason too, which its line then names): none - nothing more; one -
    a loud warning on a resumed run, FarmUseRefused (exit 78) at a first start (`first`: `first_start`)."""
    if selfplay_pools(run, cfg):
        return
    inert = inert_pool_settings(cfg, run)
    if inert:
        ev = str(cfg.get('eval_remote') or '').startswith('pool:')
        log(f'WARNING: pool settings that do nothing: {", ".join(f"{k}={cfg[k]!r}" for k in inert)} - self-play names no '
            f'farm pool (selfplay_remote {cfg.get("selfplay_remote") or ""!r}, no selfplay_remotes file with one)'
            + (', and the farm evaluation reads none of these' if ev else '') + ', so every self-play game is this '
            f'machine\'s and the game package\'s farm yardsticks are off. Attach the farm with selfplay_remote '
            f'pool:<farm run>, or drop them (docs/az.md 70)')
    reason, src = str(cfg.get('selfplay_local_reason') or '').strip(), 'selfplay_local_reason'
    if not reason:
        reason, src = os.environ.get(LOCAL_REASON_ENV, '').strip(), f'${LOCAL_REASON_ENV}'
    if published is None:
        pub = package.active().published_farm_build(run, cfg, log)
    else:
        pub = published(run, cfg)
    if reason:
        log(f'self-play on this machine only ({src}): {reason}'
            + (f' - beside a published farm build of this commit ({pub})' if pub else ''))
        return
    if not pub:
        return
    msg = (f'a published farm build exists for this commit ({pub}), but self-play names no farm pool: every self-play '
           f'game would be this machine\'s. Attach the farm (selfplay_remote pool:<farm run> with its pool settings), or '
           f'say why it stays here: --selfplay-local-reason "<why>" (docs/az.md 70)')
    if first:
        raise FarmUseRefused(f'{msg} - required at a fresh start and at a fork\'s first start')
    log(f'WARNING: {msg} (a resumed run: not refused)')


def aux_settings(cfg, info):
    """(weights {name: aux_<name>_w}, layout) of a run's auxiliary targets (docs/az.md 15): the game
    package's targets for the run's game; the layout [[name, width, loss], ...] when a weight is > 0,
    else []. On, the engine's targets must be the package's (names and widths in order: the engine
    computes them, `SearchGame::AUX`), else SystemExit."""
    targets = package.active().aux_of(cfg['game'])
    w = {name: float(cfg.get(f'aux_{name}_w') or 0.0) for name, _, _ in targets}
    if not any(v > 0 for v in w.values()):
        return w, []
    eng = [(str(n), int(k)) for n, k in info.get('aux_layout') or []]
    want = [(n, k) for n, k, _ in targets]
    if eng != want:
        raise SystemExit(f"auxiliary targets of {cfg['game']!r}: the game package declares {want}, this build's engine "
                         f"computes {eng} (SearchGame::AUX)")
    return w, targets


def reader_settings(cfg, aux_w):
    """The readers a run turns on (docs/az.md 36): the game package's readers whose `reader_<target>` is 1,
    in their normal form (`net.reader_layout`), [] when none is. A reader on needs its target's weight
    (`aux_<target>_w` > 0: its loss is what trains it, and only then does self-play record the target),
    else SystemExit."""
    out = [r for r in package.active().readers_of(cfg['game']) if int(cfg.get(f'reader_{r["target"]}') or 0)]
    for r in out:
        if not aux_w.get(r['target'], 0.0) > 0:
            raise SystemExit(f'reader_{r["target"]} 1 needs aux_{r["target"]}_w > 0: its target\'s auxiliary loss trains '
                             f'the reader (docs/az.md 36)')
    return out


def _fmt(d):
    return json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()})


def _fmt_remote(r):
    """The remote's share of a self-play phase in one log line."""
    s = (f"{r['workers']} worker(s), {r['games']} games, {r['samples']} samples in {r['shards']} shards "
         f"({r['bytes'] / 1e6:.1f} MB), {r['leaves_per_s']:.0f} leaves/s ({r['leaves_per_running_s']:.0f} running), "
         f"{r['seconds']:.0f}s ({r['backoff_s']:.0f}s backing off, started {r.get('lead_s', 0):.0f}s before this "
         f"machine's phase), waited {r['wait_s']:.1f}s")
    if 'matches' in r:
        s += (f"; matches {r['matches']} back, {r['assigned']} assigned, {r['outstanding']} outstanding, "
              f"{r['requeued']} + {r['requeued_timeout']} + {r.get('requeued_backoff', 0)} requeued (lost, overdue, "
              f"backing off), {r['duplicates_dropped']} duplicates dropped")
    if 'held' in r:
        s += f"; {r.get('games_played', 0)} played, {r['held']} held for the next iteration"
    for k in ('late', 'late_prev', 'rejected', 'quarantined', 'fetch_failed', 'session_errors', 'lost'):
        if r.get(k):
            s += f', {k} {r[k]}'
    if r.get('linger'):
        s += f", lingered {r['linger']['seconds']:.0f}s before it ({r['linger']['games']} games)"
    return s


def _fmt_queue(q):
    """The shared queue of a self-play phase in one log line (zero/workqueue.py)."""
    cons = q.get('consumers') or {}
    names = sorted(cons, key=lambda n: (n != 'local', n))
    s = ''
    if 'quota' in q:
        s = f"quota {q['quota']}: {q['games']} games (" + ', '.join(f"{n} {cons[n].get('games', 0)}" for n in names) + ')'
        if q.get('short'):
            s += f", SHORT {q['short']}"
        s += '; '
    s += ('caps ' + ', '.join(f"{n} {cons[n].get('cap')} -> {cons[n].get('cap_next')}" for n in names)
          + '; rates/s ' + ', '.join(f"{n} {cons[n].get('rate', 0):.3g}" for n in names))
    st = (q.get('staleness') or {}).get('summary')
    if st:
        s += f"; staleness: mean {st['mean']:.2f}, max {st['max']}, {100 * st['le1']:.1f}% <= 1 ({st['rows']} rows)"
    return s


def last_rates(rows):
    """The shared queue's consumer rates of the newest metrics row that has them (a restart's first
    caps follow them); a row of a run that had a remote before the shared queue (its
    `selfplay.remote`, no `queue`): this machine's games per second and each worker's share of the
    remote's games per running second, the leaves per game this machine's."""
    for m in reversed(rows):
        sp = m.get('selfplay') or {}
        q = sp.get('queue')
        if q and q.get('rates'):
            return q['rates']
        rem = sp.get('remote')
        if rem and rem.get('games') and rem.get('running_s') and sp.get('games') and sp.get('seconds'):
            out = {'local': {'rate': sp['games'] / sp['seconds']}}
            if sp.get('leaves'):
                out['_leaves_per_unit'] = sp['leaves'] / sp['games']
            w = max(1, int(rem.get('workers') or rem.get('procs') or 1))
            for k in range(w):
                out[f'w{k}'] = {'rate': rem['games'] / rem['running_s'] / w}
            return out
    return None


PHASE_DONE = 'DONE.json'


def phase_samples(sp):
    """The samples a self-play phase's metrics say its data directory holds: this machine's and the remote's."""
    return int(sp['samples']) + int((sp.get('remote') or {}).get('samples', 0))


def write_phase_done(d, it, sp, secs):
    """Iteration `it`'s self-play phase is over and its data directory `d` complete: `d`/DONE.json (docs/az.md 47.1)
    records the phase's metrics `sp`, its seconds and every shard in `d` (name -> bytes, rows), written atomically. A
    resume that finds it - and finds `d` exactly as it records - trains on `d` instead of playing the phase again.
    The shards' rows must add up to the metrics' samples, else RuntimeError (never a marker for a directory that
    does not hold what the phase reported)."""
    shards = {os.path.basename(p): {'bytes': os.path.getsize(p), 'rows': shard_rows(p)} for p in shard_paths(d)}
    rows = sum(v['rows'] for v in shards.values())
    if rows != phase_samples(sp):
        raise RuntimeError(f'{d}: its shards hold {rows} samples, the phase reported {phase_samples(sp)}: no '
                           f'{PHASE_DONE} written')
    os.makedirs(d, exist_ok=True)
    _write_json(os.path.join(d, PHASE_DONE), {'iter': it, 'selfplay': sp, 'selfplay_s': secs, 'shards': shards,
                                              'time': time.time()}, strict=True)


def read_phase_done(d, it):
    """-> (the DONE.json record of iteration `it`'s finished self-play phase, None) when `d` holds exactly the shards it
    records (the same names, bytes and rows, adding up to its samples); else (None, why) - why '' when there is no
    marker (write_phase_done)."""
    p = os.path.join(d, PHASE_DONE)
    if not os.path.exists(p):
        return None, ''
    try:
        with open(p, encoding='utf-8') as f:
            rec = json.load(f)
        if rec.get('iter') != it:
            return None, f'it is of iteration {rec.get("iter")}'
        want = rec['shards']
        have = {os.path.basename(x): x for x in shard_paths(d)}
        if set(have) != set(want):
            extra, gone = sorted(set(have) - set(want)), sorted(set(want) - set(have))
            return None, f'the shards differ (not in it: {extra[:4]}; missing: {gone[:4]})'
        for name, x in have.items():
            got = {'bytes': os.path.getsize(x), 'rows': shard_rows(x)}
            if got != {'bytes': want[name]['bytes'], 'rows': want[name]['rows']}:
                return None, f'{name} is {got}, it records {want[name]}'
        if sum(v['rows'] for v in want.values()) != phase_samples(rec['selfplay']):
            return None, f'its shards do not add up to its samples ({phase_samples(rec["selfplay"])})'
    except (OSError, ValueError, KeyError, TypeError) as e:
        return None, f'unreadable ({type(e).__name__}: {e})'
    return rec, None


def mark_phase_done(R, it, sp, secs):
    """write_phase_done of run `R`'s iteration `it`; a directory that does not hold the samples its phase reported gets no
    marker and a WARNING in the log (an accounting bug to report: the metrics and the data disagree) - the resume then
    plays the phase again, as before the marker."""
    try:
        write_phase_done(R.phase_dir(it), it, sp, secs)
    except RuntimeError as e:
        R.log(f"iter {it}: WARNING {e} - the phase's metrics and its data directory disagree (a bug: report it); a resume "
              f"before checkpoint {it} plays the phase again")


class RemoteEvalsMissing(RuntimeError):
    """The run's last iteration is done but remote evaluations are not recorded (STOP during the end-of-run wait,
    docs/az.md 47.3): the run ends aborted, never 'done' - a restart queues them again and waits for them."""


def drain_remote_evals(run, queues, check, log_fn):
    """The end of a run with remote evaluations (zero.remote's RemoteEval / RemoteNetEval `queues`): wait for every
    queued one to come back - no time limit while the run goes on (docs/az.md 47.3), progress.json rewritten every
    poll (the stall watchdog sees the wait), `check` the pause check (PAUSE ends the wait: Paused). STOP during the
    wait: the iterations not recorded are logged and RemoteEvalsMissing raised (the run never says 'done' with
    evaluations missing)."""
    prog = os.path.join(run, 'progress.json')
    _write_json(prog, {'phase': 'remote evaluations', 'time': time.time()})
    missing = {}
    for q in queues:
        ok = q.drain(check=lambda: check('remote evaluations'), stop=lambda: runctl.stop_requested(run),
                     on_poll=lambda left, q=q: _write_json(prog, {'phase': 'remote evaluations', 'remote': q.name,
                                                                  'queued': left, 'time': time.time()}))
        if not ok:
            missing[q.name] = q.pending()
    if missing:
        what = '; '.join(f'remote {n}: iterations {its}' for n, its in missing.items())
        log_fn(f'remote evaluations NOT recorded (STOP during the end-of-run wait): {what} - restart the run to queue '
               f'and wait for them (docs/az.md 47.3)')
        raise RemoteEvalsMissing(f'remote evaluations not recorded (STOP during the end-of-run wait): {what}')


def _write_json(path, obj, strict=False, indent=None):
    """`obj` into `path` atomically (a temporary file, then a rename; a reader holding the file open on Windows is
    waited for). A file nobody could replace for ~1 s: `strict` (a file a resume needs - models/iter_N.json, a phase's
    DONE.json) raises the PermissionError; otherwise (progress.json: rewritten again in seconds) the temporary file is
    removed and the miss logged to stderr - never left behind."""
    tmp = path + f'.{os.getpid()}.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=indent)
    err = None
    for k in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError as e:
            err = e
            time.sleep(0.05)
    try:
        os.remove(tmp)
    except OSError:
        pass
    if strict:
        raise err
    print(f'{path}: not rewritten ({type(err).__name__}: {err}); the next write replaces it', file=sys.stderr, flush=True)


UNSET = 'none'


def _opt_float(s):
    """A setting whose default is None (unset): a number, or 'none' = unset (`UNSET`, given as
    such: it replaces a saved value)."""
    if s.strip().lower() in (UNSET, ''):
        return UNSET
    try:
        return float(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{s!r}: a number or 'none' (unset)") from None


def parse(argv=None):
    ap = argparse.ArgumentParser(description=f'{package.active().title} AlphaZero loop (docs/az.md)')
    ap.add_argument('--run', required=True)
    for k, v in DEFAULTS.items():
        flag = '--' + k.replace('_', '-')
        if v is None:
            ap.add_argument(flag, type=_opt_float, default=None, help="a number, or 'none' = unset")
        elif isinstance(v, list):
            ap.add_argument(flag, type=int, nargs='+', default=None)
        elif isinstance(v, dict):
            ap.add_argument(flag, type=json.loads, default=None, help='JSON object')
        elif isinstance(v, bool):
            ap.add_argument(flag, type=int, default=None)
        else:
            ap.add_argument(flag, type=type(v), default=None)
    return ap.parse_args(argv)


def resolve_run_game(cfg, saved, given, where='the run'):
    """cfg's game resolved (docs/az.md 73): its name with the layout record the run made it with - the saved config's
    `game_layout` when the game is the saved config's (none saved: the name's meaning before it changed, an old run's
    game), a `game_layout` given now, else (a first start, or another game given now) the name's current revision.
    Sets cfg's `game` to the resolved game and its `game_layout` to that game's stamp; a mismatch exits (refused)."""
    name = cfg.get('game')
    if 'game_layout' in given:
        layout = given['game_layout']
        if isinstance(layout, float) and layout.is_integer():
            layout = int(layout)                    # (--game-layout 8: the flag parses numbers as floats)
    elif saved.get('game') and ('game' not in given or given['game'] == saved['game']):
        layout = saved.get('game_layout')
    else:
        layout = package.active().layout_of(name)
    try:
        package.set_game(cfg, package.resolve_game(name, layout, where))
        # a co-training run's resolver game (docs/az.md 11): the same rule, its layout record in `resolver_cfg`
        if cfg.get('resolver'):
            rname = cfg['resolver']
            if saved.get('resolver') == rname:
                rlayout = (saved.get('resolver_cfg') or {}).get('game_layout')
            else:
                rlayout = package.active().layout_of(rname)
            rgame = package.resolve_game(rname, rlayout, f'{where}: resolver')
            rc = dict(cfg.get('resolver_cfg') or {})
            rc.pop('game_layout', None)
            rc.update(package.layout_stamp(rgame))
            cfg['resolver'], cfg['resolver_cfg'] = rgame, rc
    except package.GameAliasError as e:
        raise SystemExit(str(e)) from None
    return cfg


def resolve_config(args, saved):
    """DEFAULTS < preset < saved config < flags given now."""
    given = {k: getattr(args, k) for k in DEFAULTS if getattr(args, k) is not None}
    given = {k: None if (DEFAULTS[k] is None and v == UNSET) else v for k, v in given.items()}
    preset = given.get('preset') or saved.get('preset') or ''
    if preset and preset not in PRESETS:
        raise SystemExit(f'unknown preset {preset!r} ({sorted(PRESETS)})')
    cfg = dict(DEFAULTS)
    cfg.update(PRESETS.get(preset, {}))
    cfg.update(saved)
    cfg.update(given)
    cfg['preset'] = preset
    resolve_run_game(cfg, saved, given)
    hidden_info_defaults(cfg, saved, given, preset)
    if cfg.get('policy_target', 'visits') not in ('visits', 'cq'):
        raise SystemExit(f"policy_target {cfg['policy_target']!r}: 'visits' or 'cq'")
    check_eval_settings(cfg)
    L.check_settings(cfg)
    for k in package.active().aux_settings():
        w = cfg.get(k, 0.0)
        if not isinstance(w, (int, float)) or isinstance(w, bool) or not w >= 0:
            raise SystemExit(f'{k} {w!r}: a number >= 0 (an auxiliary target weight; 0 = off, docs/az.md 15)')
    for k in list(package.active().reader_settings()) + ['reader_detach']:
        if cfg.get(k, 0) not in (0, 1):
            raise SystemExit(f'{k} {cfg.get(k)!r}: 0 or 1 (docs/az.md 36)')
    if isinstance(cfg.get('resolver_cfg'), dict) and L.enabled(cfg['resolver_cfg']):
        raise SystemExit('resolver_cfg: selfplay_league: single-game runs only (not a co-training resolver)')
    # branched games and archive starts (zero/forks.py): ranges, single-game runs, rolling self-play
    FK.check_settings(cfg)
    if isinstance(cfg.get('resolver_cfg'), dict) and FK.enabled(cfg['resolver_cfg']):
        raise SystemExit('resolver_cfg: selfplay_branch / selfplay_archive: single-game runs only (not a co-training resolver)')
    # self-play resignation (zero/resign.py): ranges, two-player single-game runs without the league
    RS.check_settings(cfg)
    BU.check_settings(cfg)
    # outcome-weighted value targets (zero/valuetags.py): the list's form and ranges, single-game runs
    VT.check_settings(cfg)
    # full searches at chosen decision classes (zero/fulltags.py): the list's form, a playout cap, single-game runs
    FT.check_settings(cfg)
    # the escalation trigger (zero/escalate.py): its settings, a playout cap, single-game runs
    ESC.check_settings(cfg)
    if isinstance(cfg.get('resolver_cfg'), dict) and ESC.enabled(cfg['resolver_cfg']):
        raise SystemExit(f'resolver_cfg: {ESC.NAME}: single-game runs only (not a co-training resolver)')
    if isinstance(cfg.get('resolver_cfg'), dict) and FT.parse(cfg['resolver_cfg'].get(FT.NAME, '')):
        raise SystemExit(f'resolver_cfg: {FT.NAME}: single-game runs only (not a co-training resolver)')
    if isinstance(cfg.get('resolver_cfg'), dict) and VT.parse(cfg['resolver_cfg'].get('value_q_tags', '')):
        raise SystemExit('resolver_cfg: value_q_tags: single-game runs only (not a co-training resolver)')
    if isinstance(cfg.get('resolver_cfg'), dict) and RS.enabled(cfg['resolver_cfg']):
        raise SystemExit('resolver_cfg: selfplay_resign_t: single-game runs only (not a co-training resolver)')
    for where, cc in (('', cfg), ('resolver_cfg: ', cfg.get('resolver_cfg') if isinstance(cfg.get('resolver_cfg'), dict)
                                    else {})):
        v = cc.get('selfplay_local', 1)
        if v not in (0, 1, True, False):
            raise SystemExit(f'{where}selfplay_local {v!r}: 0 or 1 (docs/az.md 34)')
        if not v and (where or cfg.get('resolver')):
            raise SystemExit(f'{where}selfplay_local 0: single-game runs only (docs/az.md 34)')
    if cfg.get('selfplay_local_linger'):
        why = ('needs selfplay_remote (the shared queue holds the games it finishes)' if not cfg.get('selfplay_remote')
               else 'single-game runs only' if cfg.get('resolver')
               else 'not with the self-play league (selfplay_league 0)' if L.enabled(cfg) else None)
        if why:
            raise SystemExit(f'selfplay_local_linger: {why}')
    try:
        cfg['infer_precision'] = PR.check(cfg.get('infer_precision'))
    except ValueError as e:
        raise SystemExit(str(e)) from None
    if cfg.get('train_tf32', 0) not in (0, 1, True, False):
        raise SystemExit(f"train_tf32 {cfg.get('train_tf32')!r}: 0 or 1 (docs/az.md 57)")
    try:
        check_dup_reduce(cfg.get('dup_action_reduce', 'legacy'))
    except ValueError as e:
        raise SystemExit(str(e)) from None
    if cfg.get('dup_action_reduce', 'legacy') != 'legacy' and cfg.get('arch', 'mlp') != 'tokens':
        raise SystemExit(f"dup_action_reduce {cfg['dup_action_reduce']!r}: a token network's (arch tokens; docs/az.md 58)")
    if cfg.get('shard_writer_thread') or (isinstance(cfg.get('resolver_cfg'), dict)
                                          and cfg['resolver_cfg'].get('shard_writer_thread')):
        if cfg.get('resolver'):
            raise SystemExit('shard_writer_thread: single-game runs only (co-training writes its shards on the '
                             'driving thread, as before)')
        if not float(cfg.get('shard_writer_queue_mb', 0)) > 0:
            raise SystemExit(f"shard_writer_queue_mb {cfg.get('shard_writer_queue_mb')!r}: a number > 0 (MB)")
    return cfg


def belief_keys(cfg, pre):
    """The root-belief keyword arguments of `games.nn_seat` for a run's seat `pre` ('selfplay' | 'eval')
    from its settings (`mcts.belief_settings`; {} when its tilt is 0: the seat of before)."""
    from .mcts import belief_settings, belief_tilts
    tilt, clip, mix, fast = belief_settings(cfg, pre)
    tilts = belief_tilts(cfg, pre)
    out = dict(belief_tilt=tilt, belief_clip=clip, belief_mix=mix, belief_fast=fast) if tilt or tilts else {}
    if tilts:
        out['belief_tilts'] = tilts            # (per-target tilts, docs/search.md 3.8.1)
    return out


def value_choice_keys(cfg, pre):
    """The value-choice keyword arguments of `games.nn_seat` for a run's seat `pre` ('selfplay' | 'eval'; docs/search.md
    3.17; {} when its worlds are 0: the seat of before)."""
    w = int(cfg.get(f'{pre}_value_choice_worlds', 0) or 0)
    return dict(value_choice_worlds=w, value_choice_temp=float(cfg.get(f'{pre}_value_choice_temp', 0.0) or 0.0)) if w else {}


def check_eval_settings(cfg, where=''):
    """The move-rule and Elo-offset settings (eval_select, selfplay_select, their guards and their
    completed-Q transforms, the root minimum visits, elo_offsets) -> None, else SystemExit (`where`:
    a prefix, e.g. 'resolver_cfg: ')."""
    from .mcts import (belief_settings, belief_tilts, check_belief, check_leaf_view, check_root_min, check_select,
                       check_select_transform)
    for k in ('eval_select', 'selfplay_select'):
        try:
            check_select(cfg.get(k, 'visits'), cfg.get(k + '_min_visits', 0), what=k)
            check_select_transform(cfg.get(k, 'visits'), cfg.get(k + '_c_visit'), cfg.get(k + '_c_scale'), what=k)
        except ValueError as e:
            raise SystemExit(f'{where}{e}') from None
    for k in ('selfplay_root_min_visits', 'eval_root_min_visits'):
        try:
            check_root_min(cfg.get(k, 0), cfg.get('root_min_visits_max_actions', 4), what=k)
        except ValueError as e:
            raise SystemExit(f'{where}{e}') from None
    try:
        check_leaf_view(cfg.get('selfplay_leaf_value_view', 'mover'), cfg.get('selfplay_view_samples', 0.0),
                        cfg.get('view_sample_target', 'next_q'), what='selfplay_leaf_value_view')
        check_leaf_view(cfg.get('eval_leaf_value_view', 'mover'), what='eval_leaf_value_view')
        from .mcts import check_merge
        check_merge(cfg.get('eval_infoset_merge', 0), cfg.get('eval_leaf_value_view', 'mover'), what='eval_infoset_merge')
        check_merge(cfg.get('selfplay_infoset_merge', 0), cfg.get('selfplay_leaf_value_view', 'mover'),
                    what='selfplay_infoset_merge')
        for pre in ('selfplay', 'eval'):
            tilt, clip, mix, _ = belief_settings(cfg, pre)
            check_belief(tilt, clip, mix, what=f'{pre}_belief_tilt')
            belief_tilts(cfg, pre)
            from .mcts import check_value_choice
            check_value_choice(cfg.get(f'{pre}_value_choice_worlds', 0) or 0, cfg.get(f'{pre}_value_choice_temp', 0.0) or 0.0,
                               what=f'{pre}_value_choice')
    except ValueError as e:
        raise SystemExit(f'{where}{e}') from None
    from .mcts import check_root_search
    for side, scale_d in (('selfplay', 1.0), ('eval', 0.0)):
        try:
            rs = cfg.get(f'{side}_root_search', 'puct')
            check_root_search(rs, cfg.get('gumbel_m', 16), cfg.get(f'{side}_gumbel_scale', scale_d),
                              what=f'{side}_root_search')
        except ValueError as e:
            raise SystemExit(f'{where}{e}') from None
        if rs == 'gumbel' and cfg.get(f'{side}_root_min_visits', 0):
            raise SystemExit(f"{where}{side}_root_min_visits with {side}_root_search 'gumbel': exclusive (sequential "
                             f"halving already visits every considered option; docs/search.md 3.7)")
    if cfg.get('selfplay_root_search', 'puct') == 'gumbel' and cfg.get('policy_target', 'visits') != 'cq':
        raise SystemExit(f"{where}selfplay_root_search 'gumbel' needs policy_target 'cq' (sequential halving's visit "
                         f"counts are its schedule, not a policy; docs/search.md 3.7)")
    from .mcts import check_cq_prior_w
    try:
        check_cq_prior_w(cfg.get('cq_prior_w', 1.0), cfg.get('policy_target', 'visits'))
    except ValueError as e:
        raise SystemExit(f'{where}{e}') from None
    try:
        elo.parse_offsets(cfg.get('elo_offsets', ''))
        anchors = elo.parse_anchors(cfg.get('elo_anchors', ''))
    except ValueError as e:
        raise SystemExit(f'{where}{e}') from None
    for k in ('elo_anchor_games', 'elo_anchor_calib_games', 'elo_anchor_from'):
        v = cfg.get(k, 0)
        if not isinstance(v, int) or isinstance(v, bool) or v < 0:
            raise SystemExit(f'{where}{k} {v!r}: an integer >= 0')
    if (anchors or cfg.get('elo_paired')) and (cfg.get('resolver') or where):
        raise SystemExit(f'{where}elo_anchors / elo_paired: single-game runs only (a co-training run plays its '
                         f'matches as events)')
    if cfg.get('elo_paired'):
        odd = [k for k in ('elo_games', 'elo_anchor_games', 'elo_anchor_calib_games') if int(cfg.get(k, 0)) % 2]
        if odd:
            raise SystemExit(f'{where}elo_paired: {", ".join(f"{k} {cfg[k]}" for k in odd)} must be even (a pair is '
                             f'two games: the same deal, the seats swapped)')


def main(argv=None):
    utf8_console()
    args = parse(argv)
    run = args.run
    os.makedirs(os.path.join(run, 'models'), exist_ok=True)
    if runctl.pause_requested(run):
        log(run, f'PAUSE file present: not starting (exit status {EXIT_PAUSED}; remove it to resume: '
                 f'tools/pause_run.py --resume, or the dashboard)')
        runctl.write_state(run, 'run', state='paused', why='PAUSE file present at start')
        raise SystemExit(EXIT_PAUSED)
    cfg_path = os.path.join(run, 'config.json')
    saved = {}
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            saved = json.load(f)
    cfg = resolve_config(args, saved)
    given = {k: getattr(args, k) for k in DEFAULTS if getattr(args, k) is not None}
    refusal = root_view_refusal(cfg, saved, given)
    if refusal:
        # (docs/az.md 93: before the config is written - a refused start leaves the run as it was)
        log(run, f'run REFUSED (exit status {EXIT_REFUSED}: the supervisor does not restart it): {refusal}')
        runctl.write_state(run, 'run', state='refused', error=refusal[:1000])
        print(refusal, file=sys.stderr, flush=True)
        raise SystemExit(EXIT_REFUSED)
    # (atomically: a kill mid-write would leave a truncated config.json every restart dies on)
    _write_json(cfg_path, cfg, strict=True, indent=1)
    note = leaf_view_note(cfg, saved)
    if note:
        log(run, note)
    torch.set_num_threads(max(1, int(cfg['torch_threads'])))
    below_normal()
    runctl.write_state(run, 'run', state='running')

    def on_pause():
        runctl.write_state(run, 'run', state='pausing', pause_requested=pw.requested, pause_noticed=pw.seen)
        log(run, f'PAUSE file noticed ({pw.seen - pw.requested:.1f}s after it was created): stopping at the next '
                 f'pause point')
    pw = runctl.PauseWatch(run, on_pause=on_pause)
    if cfg.get('resolver'):
        from .cotrain import CoRun
        R = CoRun(run, cfg, pw)
    else:
        R = Run(run, cfg, pw)
    try:
        R.loop()
    except Paused as e:
        pw.close()
        now = time.time()
        log(run, f'PAUSED ({e}); exit status {EXIT_PAUSED}: the supervisor relaunches the run when PAUSE is removed')
        runctl.write_state(run, 'run', state='paused', pause_requested=pw.requested, pause_noticed=pw.seen,
                           workers_stopped=now, exited=now)
        raise SystemExit(EXIT_PAUSED)
    except (EncodingMismatch, PoolRefused) as e:
        # a network of another encoding than this build's (docs/az.md 10.4): no restart fixes it; nor a farm worker
        # build that refuses the run's settings at its start (docs/az.md 70)
        pw.close()
        log(run, f'run REFUSED (exit status {EXIT_REFUSED}: the supervisor does not restart it): {e}')
        runctl.write_state(run, 'run', state='refused', error=f'{type(e).__name__}: {e}'[:1000])
        print(f'{type(e).__name__}: {e}', file=sys.stderr, flush=True)
        raise SystemExit(EXIT_REFUSED)
    except BaseException as e:
        pw.close()
        log(run, f'run aborted: {type(e).__name__}: {e}')
        runctl.write_state(run, 'run', state='aborted', error=f'{type(e).__name__}: {e}'[:500])
        raise
    pw.close()
    log(run, 'done')
    runctl.write_state(run, 'run', state='done')


def cli():
    """`python -m zero.run` / `python -m <pkg>.az.run`: main(); a pause exits at once with status
    75 (os._exit: no waiting for non-daemon threads)."""
    try:
        main()
    except SystemExit as e:
        if e.code == EXIT_PAUSED:
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(EXIT_PAUSED)
        raise


if __name__ == '__main__':
    cli()
