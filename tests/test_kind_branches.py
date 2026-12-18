"""Kind branches (`selfplay_branch_rule` 'kind', zero/forks.py) and outcome-weighted value targets (`value_q_tags`,
zero/valuetags.py) - docs/az.md 89, docs/search.md 2.11.2 / 3.23: the bindings (the branch dict, the seat key, rows,
refusals), the run settings and their checks, the driver kwargs / fingerprints / description / summary, the records'
targets (q pulled to the outcome at the listed classes only, z the outcome, every other array the same), game records
replaying those rows exactly, and rolling toy runs with each on (off: the settings of before)."""
import json

import numpy as np
import pytest

from zero import forks as F
from zero import games as G
from zero import valuetags as VT
from zero.run import DEFAULTS, read_metrics

from test_forks import play
from test_loop import run_loop

TAGS = '{"turns": 8, "keys": true, "tags": true}'      # pick's classes: 1 = each seat's first pick, 2 = the others


def seat(sims=16, **kw):
    return G.nn_seat('m', sims, selfplay=True, temp_moves=4, **kw)


def turn(x):
    """A pick row's turn (encode: x[0] = turn / 8)."""
    return int(round(float(x[0]) * 8))


# ---------------------------------------------------------------- kind branches

def test_the_bindings_play_kind_branches():
    d = G.Driver('pick', [[seat(), seat()]] * 30, spec=TAGS, concurrency=16, seed=5, record=True, threads=2,
                 branch={'p': 1.0, 'rule': 'kind', 'tags': [1]})
    rows = play(d)
    main = [r for r, _ in rows if 'branch' not in r]
    br = [r for r, _ in rows if 'branch' in r]
    assert len(main) == 30 and len(br) == 30
    for r in br:
        b = r['branch']
        assert set(b) == {'at', 'of', 'decision', 'step', 'action', 'moves', 'played', 'same_first', 'start', 'alt',
                          'gap', 'tag', 'merged'}
        assert b['alt'] != b['action'] and b['tag'] == 1 and b['of'] == 2 and b['step'] < 2, b
        assert b['moves'] == b['played'] == 1 and b['merged'] is None and b['gap'] == 0.0, b
        assert 'neartie' not in r
    assert all('neartie' not in r for r in main)
    s = d.stats()
    assert s['branches'] == len(br) == s['dev_moves'] and 'neartie_seen' not in s


@pytest.mark.parametrize('kw,msg', [
    ({'p': 0.5, 'rule': 'kind'}, 'tags'),
    ({'p': 0.5, 'rule': 'kind', 'tags': []}, 'empty'),
    ({'p': 0.5, 'rule': 'kind', 'tags': [2, 2]}, 'twice'),
    ({'p': 0.5, 'rule': 'kind', 'tags': [2], 'moves': 1}, 'other rules'),
    ({'p': 0.5, 'tags': [2]}, 'kind rule'),
    ({'p': 0.5, 'rule': 'best'}, "'kind'"),
])
def test_the_bindings_refuse_bad_kind_settings(kw, msg):
    with pytest.raises(Exception) as e:
        G.Driver('pick', [[seat(), seat()]], spec=TAGS, concurrency=2, seed=1, record=True, branch=kw)
    assert msg in str(e.value), str(e.value)


def test_kind_run_settings_kwargs_and_fingerprint():
    assert DEFAULTS['selfplay_branch_tags'] == '' and 'kind' in F.RULES
    base = dict(DEFAULTS, rolling=1)
    F.check_settings(dict(base, selfplay_branch=0.2, selfplay_branch_rule='kind', selfplay_branch_tags='2'))
    for patch, msg in [({'selfplay_branch_tags': ''}, 'names no decision class'),
                       ({'selfplay_branch_tags': '2,x'}, 'not a decision tag'),
                       ({'selfplay_branch_tags': '2,2'}, 'twice'),
                       ({'selfplay_branch_tags': '70000'}, '0..65535'),
                       ({'selfplay_branch_tags': 2}, 'a string'),
                       ({'selfplay_branch_moves': 2}, "other rules' settings"),
                       ({'selfplay_branch_eps': 0.1}, "other rules' settings"),
                       ({'selfplay_branch_rule': 'uniform'}, 'a setting of selfplay_branch_rule kind'),
                       ({'selfplay_branch_rule': 'neartie'}, 'a setting of selfplay_branch_rule kind')]:
        with pytest.raises(SystemExit, match=msg):
            F.check_settings({**base, 'selfplay_branch': 0.2, 'selfplay_branch_rule': 'kind', 'selfplay_branch_tags': '2',
                              **patch})
    # off (selfplay_branch 0): the tags are only form-checked
    F.check_settings(dict(base, selfplay_branch_tags='2'))
    fk = F.Forks('.', dict(base, selfplay_branch=0.2, selfplay_branch_rule='kind', selfplay_branch_tags=' 43,2'))
    assert fk.kwargs() == {'branch': {'p': 0.2, 'rule': 'kind', 'tags': [2, 43]}}
    assert F.fingerprint(fk) == 'branch p=0.2 rule=kind tags=2,43'
    assert 'classes [2, 43]' in fk.describe()
    # the summary names the kind rule's branches and tags (no gate, gap or merge)
    rows = [{'samples': 10, 'decisions': 12},
            {'samples': 4, 'decisions': 9, 'branch': {'at': 1, 'of': 2, 'moves': 1, 'played': 1, 'same_first': False,
                                                      'alt': 1, 'gap': 0.0, 'tag': 2, 'merged': None}}]
    s = F.summary(F.tally(rows, F.new_tally()), fk)
    assert 'neartie' not in s and s['kind'] == {'branches': 1, 'tags': {'2': [1, 0]}}
    assert 'kind branches 1 at tags 2: 1' in F.fmt(s)


def test_a_rolling_run_with_kind_branches(tmp_path):
    """The toy has one decision class (0): every searched decision of a recording seat is eligible."""
    run = tmp_path / 'kind'
    p = run_loop(run, '--iters', '2', '--rolling', '1', '--games', '64', '--conc', '24', '--selfplay-branch', '0.5',
                 '--selfplay-branch-rule', 'kind', '--selfplay-branch-tags', '0')
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    m = read_metrics(str(run))
    nb = 0
    for r in m[1:]:
        fk = r['selfplay']['forks']
        assert r['selfplay']['games'] == 64 and sum(fk['games'].values()) == 64, fk
        nb += fk['games']['branch']
        assert 'neartie' not in fk and fk['kind']['branches'] == fk['games']['branch'], fk
    assert nb > 0
    log = (run / 'log.txt').read_text(encoding='utf-8')
    assert 'decisions of the classes [0]' in log and 'kind branches' in log


# ---------------------------------------------------------------- outcome-weighted value targets

def test_value_q_tags_parse_and_check():
    assert DEFAULTS['value_q_tags'] == ''
    assert VT.parse('') == [] and VT.parse(None) == []
    assert VT.parse(' 7:0.5, 2:0') == [[2, 0.0], [7, 0.5]]
    for bad, msg in [('2', 'tag:value_q'), ('x:0', 'tag:value_q'), ('2:1.5', 'not in'), ('2:0,2:1', 'twice'),
                     ('70000:0', '0..65535'), ('-1:0', '0..65535'), ('2:nan', 'not in')]:
        with pytest.raises(ValueError, match=msg):
            VT.parse(bad)
    VT.check_settings(dict(DEFAULTS, value_q_tags='2:0'))
    with pytest.raises(SystemExit, match='a string'):
        VT.check_settings(dict(DEFAULTS, value_q_tags=2))
    with pytest.raises(SystemExit, match='twice'):
        VT.check_settings(dict(DEFAULTS, value_q_tags='2:0,2:0'))
    # the seat: no key when off (the seat of before), the sorted pairs when on, a self-play seat's only
    assert VT.seat_keys(DEFAULTS) == {} and VT.fingerprint(DEFAULTS) == ''
    c = dict(DEFAULTS, value_q_tags='7:0.5,2:0')
    assert VT.seat_keys(c) == {'value_q_tags': [[2, 0.0], [7, 0.5]]} and VT.fingerprint(c) == '2:0.0,7:0.5'
    assert seat() == seat(value_q_tags=[]) == seat(value_q_tags=None)
    assert seat(**VT.seat_keys(c))['value_q_tags'] == [[2, 0.0], [7, 0.5]]
    with pytest.raises(ValueError, match='self-play seat'):
        G.nn_seat('m', 8, value_q_tags=[[2, 0.0]])


def records(value_q_tags=None, seed=3):
    s = seat(8, view_samples=1.0, **({'value_q_tags': value_q_tags} if value_q_tags else {}))
    d = G.Driver('pick', [[s, s]] * 24, spec=TAGS, concurrency=12, seed=seed, record=True, threads=2)
    return sorted(play(d), key=lambda rs: rs[0]['gid'])


@pytest.mark.parametrize('v', [0.0, 0.5, 1.0])
def test_value_q_tags_pull_q_to_the_outcome_at_the_listed_classes_only(v):
    off = records()
    on = records([[1, v]])
    assert len(on) == len(off)
    tagged = 0
    for (r, s), (r0, s0) in zip(on, off):
        assert (r['gid'], r['result']) == (r0['gid'], r0['result'])
        assert set(s) == set(s0)
        for k in s:
            if k != 'q':
                assert np.asarray(s[k]).tobytes() == np.asarray(s0[k]).tobytes(), k
        z, q, q0 = np.asarray(s['z']), np.asarray(s['q']), np.asarray(s0['q'])
        for i, x in enumerate(np.asarray(s['x'])):
            if turn(x) < 2:
                tagged += 1
                want = z[i] if v == 0.0 else q0[i] if v == 1.0 else (np.float32(1 - v) * z[i] + np.float32(v) * q0[i])
                assert q[i].tobytes() == np.asarray(want, np.float32).tobytes(), (r['gid'], i)
            else:
                assert q[i].tobytes() == q0[i].tobytes()
    assert tagged > 48


def test_game_records_replay_the_pulled_targets():
    """A traced driver's game records with value_q_tags replay through the engine to the driver's own samples (q as
    float16, the records' precision): a farm worker's records give the trainer the same rows."""
    from test_farm_pool import Hashed
    from zero.infer import drive
    from zero.workqueue import split_games
    E = G.engine()
    s = G.nn_seat('m', 8, selfplay=True, sims_fast=2, p_full=0.5, value_q_tags=[[1, 0.0]])
    drv = G.Driver('pick', [[s, s]], spec=TAGS, concurrency=6, seed=9, record=True, threads=2, groups=1, rolling=True,
                   branch={'p': 1.0, 'rule': 'kind', 'tags': [1]})
    drv.set_trace(True)
    drv.resume(30, 0)
    drive(drv, {'m': Hashed()})
    rows, texts, smp = drv.take_game_records()
    parent, nb, pulled = {}, 0, 0
    for (row, sd), text in zip(split_games(rows, smp), texts):
        if 'branch' in row:
            nb += 1
            got, _ = E.replay_rows('pick', TAGS, text, parent=parent[row['gid']])
        else:
            parent[row['gid']] = text
            got, _ = E.replay_rows('pick', TAGS, text)
        if sd is None:
            continue
        for k in sd:
            a, b = np.asarray(sd[k]), np.asarray(got[k])
            if k in ('pi', 'q'):
                a, b = a.astype(np.float16), b.astype(np.float16)
            assert a.tobytes() == b.tobytes(), (row['gid'], k)
        for i, x in enumerate(np.asarray(sd['x'])):
            if turn(x) < 2:
                pulled += 1
                assert np.asarray(sd['q'])[i].tobytes() == np.asarray(sd['z'])[i].tobytes()
        json.loads(text)
    assert nb >= 5 and pulled > 0, (nb, pulled)


def test_a_rolling_run_with_value_q_tags(tmp_path):
    """The toy's one class (0) listed: every row's q is its z (the shards say so)."""
    run = tmp_path / 'vq'
    p = run_loop(run, '--iters', '1', '--rolling', '1', '--games', '32', '--conc', '16', '--value-q-tags', '0:0')
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    import glob
    from zero.data import read_shard
    paths = sorted(glob.glob(str(run / 'data' / 'iter_*' / '*.npz')))
    assert paths
    for path in paths:
        sh = read_shard(path)
        assert np.array_equal(np.asarray(sh['q'], np.float32), np.asarray(sh['z'], np.float32)), path
