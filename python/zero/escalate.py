"""The escalation trigger: a fast self-play search that contradicts the network is searched again as a full one
(docs/az.md 92, docs/search.md 3.25).

The playout cap (`sims_fast`, `p_full`) searches most self-play decisions with the fast budget (`sims_fast`, no root
noise, not recorded). A fast search of 16 simulations follows the prior: an option the prior puts at a few percent gets
zero or one visit, whatever its value - the network's policy and its value head can disagree there and no recorded
search ever sees it. The trigger looks once the fast search is done: every neglected root option (visits <=
`escalate_neglect`, or a share of the visits below `escalate_neglect_share`) other than the search's move is valued one
step from the root - its Q when visited, else one walk through it (`escalate_samples` walks when its move meets chance,
averaged); when one's value is at least the move's Q - `escalate_delta`, the fast search is dropped and the decision is
searched as a full one (`sims`, the root noise, recorded). Values are the decider's utility (the seat's leaf view:
root view in a hidden-information game). The probe walks are forced walks (`Tree::probe_root`): a fast search that does
not escalate decides as without them.

Selection effect: the recorded rows are no longer a coin's share of the decisions - the escalated ones are the
decisions where policy and value disagree, recorded on top of the coin's p_full. Each is a correct full search (its
target the search's, nothing preferred), but such decisions are over-represented in the training data compared with
the coin alone. Every escalated row is flagged (a game record's `escalated`: its samples' indices) so the training
distribution can be measured or reweighted.

Run settings (zero.run.DEFAULTS): `selfplay_escalate` 0 (off: the seat of before, key for key) / 1; its settings
`escalate_neglect` 1, `escalate_neglect_share` 0.0, `escalate_delta` 0.0, `escalate_samples` 4. The self-play seat's key
`escalate` ({neglect, share, delta, samples}; games.nn_seat), a playout-cap seat's only (`sims_fast`). Evaluations never
carry it. The driver counts the checks, escalations, probe walks and dropped simulations, by decision class
(`esc_*` stats; the metrics' selfplay.escalate).

Remote self-play: a worker whose checkout lacks it is refused by its hello (`fingerprint`); the farm's native worker
reads them as 'play' settings (an older build calls them unknown and refuses).
"""
NAME = 'selfplay_escalate'
KEYS = ('escalate_neglect', 'escalate_neglect_share', 'escalate_delta', 'escalate_samples')


def enabled(cfg):
    return bool(cfg.get(NAME))


def check_settings(cfg, where=''):
    """The run settings (zero.run.resolve_config) -> None, else SystemExit."""
    v = cfg.get(NAME, 0)
    if v not in (0, 1, False, True):
        raise SystemExit(f'{where}{NAME} {v!r}: 0 (off) or 1')
    if not v:
        return
    if not cfg.get('sims_fast'):
        raise SystemExit(f'{where}{NAME}: a playout-cap setting (sims_fast): without it every self-play search is full '
                         f'already')
    if (cfg.get('selfplay_root_search') or 'puct') != 'puct':
        raise SystemExit(f'{where}{NAME}: not built for the Gumbel root search')
    k = seat_keys(cfg)['escalate']
    if not (isinstance(k['neglect'], int) and k['neglect'] >= 0):
        raise SystemExit(f'{where}escalate_neglect {k["neglect"]!r}: an integer >= 0')
    if not 0.0 <= k['share'] <= 1.0:
        raise SystemExit(f'{where}escalate_neglect_share {k["share"]!r}: in [0, 1]')
    if not (isinstance(k['samples'], int) and 1 <= k['samples'] <= 64):
        raise SystemExit(f'{where}escalate_samples {k["samples"]!r}: an integer in 1..64')


def seat_keys(cfg):
    """The self-play seat's keyword arguments of `games.nn_seat` ({} when off: the seat of before)."""
    if not enabled(cfg):
        return {}
    return {'escalate': {'neglect': int(cfg.get('escalate_neglect', 1)), 'share': float(cfg.get('escalate_neglect_share', 0.0)),
                         'delta': float(cfg.get('escalate_delta', 0.0)), 'samples': int(cfg.get('escalate_samples', 4))}}


def fingerprint(cfg):
    """What a remote worker's hello reports (zero/remoteplay.py) and the run checks: '' when off."""
    k = seat_keys(cfg)
    if not k:
        return ''
    e = k['escalate']
    return f'neglect={e["neglect"]} share={e["share"]} delta={e["delta"]} samples={e["samples"]}'


STATS = ('esc_checked', 'esc_triggered', 'esc_walks', 'esc_dropped_sims')


def summary(st, st0=None):
    """A self-play phase's trigger from its driver's counters (`st` - `st0`): None when it checked nothing, else
    {checked, escalated, rate, extra_full_share (escalated / capped decisions), walks, dropped_sims, by_tag {tag:
    [checked, escalated, rate]}}."""
    d = {k: st.get(k, 0) - (st0 or {}).get(k, 0) for k in STATS}
    if d['esc_checked'] <= 0:
        return None
    caps = st.get('cap_decisions', 0) - (st0 or {}).get('cap_decisions', 0)
    t1, t0 = st.get('esc_tags') or {}, (st0 or {}).get('esc_tags') or {}
    by = {}
    for tag, (a, b) in sorted(t1.items()):
        a0, b0 = t0.get(tag, (0, 0))
        if a - a0 > 0:
            by[int(tag)] = [a - a0, b - b0, round((b - b0) / (a - a0), 4)]
    return {'checked': d['esc_checked'], 'escalated': d['esc_triggered'],
            'rate': round(d['esc_triggered'] / d['esc_checked'], 4),
            'extra_full_share': round(d['esc_triggered'] / caps, 4) if caps > 0 else None,
            'walks': d['esc_walks'], 'dropped_sims': d['esc_dropped_sims'], 'by_tag': by}


def fmt(s):
    """One log line of a summary."""
    tags = ', '.join(f'{t}: {r[1]}/{r[0]}' for t, r in s['by_tag'].items())
    extra = '' if s['extra_full_share'] is None else f', +{100 * s["extra_full_share"]:.2f}% decisions searched full'
    return (f"escalation: {s['escalated']} of {s['checked']} fast searches ({100 * s['rate']:.2f}%){extra}, "
            f"{s['walks']} probe walks, {s['dropped_sims']} dropped simulations; by tag {tags}")
