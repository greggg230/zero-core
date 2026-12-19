"""Full searches at chosen decision classes (`selfplay_full_tags`, zero/fulltags.py, docs/az.md 91) and the escalation
trigger (`selfplay_escalate`, zero/escalate.py, docs/az.md 92): the run settings and their checks (off by default: no
seat key), the seat keys and fingerprints, the bindings' stats and flagged rows on keep-or-mulligan-like play, the
summary line."""
import pytest

from zero import escalate as ESC
from zero import fulltags as FT
from zero import games as G
from zero.run import DEFAULTS

from test_forks import play

TAGS = '{"turns": 8, "keys": true, "tags": true}'


def test_off_by_default():
    assert DEFAULTS['selfplay_full_tags'] == '' and DEFAULTS['selfplay_escalate'] == 0
    assert FT.seat_keys(DEFAULTS) == {} and ESC.seat_keys(DEFAULTS) == {}
    assert FT.fingerprint(DEFAULTS) == '' and ESC.fingerprint(DEFAULTS) == ''
    FT.check_settings(dict(DEFAULTS))
    ESC.check_settings(dict(DEFAULTS))


def test_full_tags_settings():
    c = dict(DEFAULTS, selfplay_full_tags='43,2', sims_fast=4)
    FT.check_settings(c)
    assert FT.seat_keys(c) == {'full_tags': [2, 43]} and FT.fingerprint(c) == '2,43'
    for bad in ('2,2', 'x', 2):
        with pytest.raises(SystemExit):
            FT.check_settings(dict(c, selfplay_full_tags=bad))
    with pytest.raises(SystemExit, match='sims_fast'):
        FT.check_settings(dict(c, sims_fast=None))


def test_escalate_settings():
    c = dict(DEFAULTS, selfplay_escalate=1, sims_fast=16, escalate_delta=0.02)
    ESC.check_settings(c)
    assert ESC.seat_keys(c) == {'escalate': {'neglect': 1, 'share': 0.0, 'delta': 0.02, 'samples': 4}}
    assert ESC.fingerprint(c) == 'neglect=1 share=0.0 delta=0.02 samples=4'
    for k, v in (('selfplay_escalate', 2), ('escalate_neglect_share', 1.5), ('escalate_samples', 0),
                 ('escalate_neglect', -1), ('sims_fast', None), ('selfplay_root_search', 'gumbel')):
        with pytest.raises(SystemExit):
            ESC.check_settings(dict(c, **{k: v}))


def test_nn_seat_keys():
    s = G.nn_seat('m', 16, selfplay=True, sims_fast=4, p_full=0.25)
    assert 'full_tags' not in s and 'escalate' not in s
    s = G.nn_seat('m', 16, selfplay=True, sims_fast=4, p_full=0.25, full_tags=[2, 1],
                  escalate={'neglect': 1, 'share': 0, 'delta': 0, 'samples': 4})
    assert s['full_tags'] == [1, 2]
    assert s['escalate'] == {'neglect': 1, 'share': 0.0, 'delta': 0.0, 'samples': 4}
    with pytest.raises(ValueError):
        G.nn_seat('m', 16, selfplay=True, escalate={'neglect': 1, 'share': 0, 'delta': 0, 'samples': 4})
    with pytest.raises(ValueError):
        G.nn_seat('m', 16, full_tags=[1])


def test_the_bindings_report_and_flag_escalations():
    """A pick driver with the trigger always firing (delta 1): every capped fast decision with a neglected option
    escalates; the stats count it by class, the rows flag their samples (every one recorded by an escalation or the
    coin), and the summary says the extra full share."""
    s = G.nn_seat('m', 16, selfplay=True, temp_moves=4, sims_fast=4, p_full=0.25,
                  escalate={'neglect': 1, 'share': 0.0, 'delta': 1.0, 'samples': 2})
    d = G.Driver('pick', [[s, s]] * 20, spec=TAGS, concurrency=8, seed=5, record=True, threads=2)
    rows = play(d)
    st = d.stats()
    assert st['esc_checked'] > 0 and st['esc_triggered'] > 0 and st['esc_walks'] > 0
    assert set(st['esc_tags']) <= {1, 2}
    assert sum(a for a, _ in st['esc_tags'].values()) == st['esc_checked']
    assert sum(b for _, b in st['esc_tags'].values()) == st['esc_triggered']
    flagged = sum(len(r.get('escalated', ())) for r, _ in rows)
    assert flagged == st['esc_triggered']
    for r, _ in rows:
        assert all(0 <= i < r['samples'] for i in r.get('escalated', ()))
    sm = ESC.summary(st)
    assert sm['escalated'] == st['esc_triggered'] and sm['extra_full_share'] > 0
    assert 'escalation:' in ESC.fmt(sm)
    # off: no esc_* stats, no flags
    s0 = G.nn_seat('m', 16, selfplay=True, temp_moves=4, sims_fast=4, p_full=0.25)
    d0 = G.Driver('pick', [[s0, s0]] * 20, spec=TAGS, concurrency=8, seed=5, record=True, threads=2)
    rows0 = play(d0)
    assert 'esc_checked' not in d0.stats() and not any('escalated' in r for r, _ in rows0)
    assert ESC.summary(d0.stats()) is None
