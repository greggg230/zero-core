"""Root-view-only games (`SearchGame::ROOT_VIEW_ONLY`, docs/az.md 93): every Python entry point refuses a 'mover'
search of such a game loudly, naming the setting - a run's start (a recorded config or a flag; exit status 78, the
config left as it was), a fork (unless --root-view), the Python driver's seats, the parity reference search - and the
migration tool moves a recorded run to root view on purpose, logged in the run. The core's toys are not root-view-only:
the declaration is stood in for by patching `zero.mcts.root_view_only` (the Rust side's own tests:
crates/search/src/driver/tests/root_view_only.rs, crates/worker/src/settings.rs)."""
import json
import os

import pytest

from zero import games as G, mcts, runctl
from zero import run as R
from zero.tools import fork_run as FR
from zero.tools import root_view_migrate as RVM

REFUSED = "leaf_value_view 'mover' refused"


@pytest.fixture
def toy_root_only(monkeypatch):
    monkeypatch.setattr(mcts, 'root_view_only', lambda game: (game if isinstance(game, str) else game.name) == 'toy')


def test_the_core_toys_are_not_root_view_only():
    assert G.info('toy').get('root_view_only') is False
    assert not mcts.root_view_only('toy')
    mcts.check_root_view_only('toy', 'mover')          # no refusal


def test_a_runs_start_refuses_mover_and_leaves_its_config(tmp_path, toy_root_only):
    def resolve(argv=(), saved=None):
        return R.resolve_config(R.parse(['--run', 'x'] + list(argv)), dict(saved or {}))

    def view_of(cfg):
        return cfg['selfplay_leaf_value_view'], cfg['eval_leaf_value_view']

    root = ['--selfplay-leaf-value-view', 'root', '--eval-leaf-value-view', 'root']
    e = R.root_view_refusal(resolve())
    assert REFUSED in e and "selfplay_leaf_value_view 'mover'" in e and 'root_view_migrate.py' in e
    assert "eval_leaf_value_view 'mover'" in R.root_view_refusal(resolve(root[:2]))
    assert R.root_view_refusal(resolve(root)) is None
    # a recorded config that lacks the keys (a run of before the setting): 'mover', refused
    old = {k: v for k, v in resolve(root).items() if k not in R.ROOT_VIEW_KEYS}
    assert REFUSED in R.root_view_refusal(resolve(saved=old))
    # ... whatever a preset says now (the key is missing from the RECORD), unless a flag given now sets it
    R.PRESETS['test-root-view'] = {'selfplay_leaf_value_view': 'root', 'eval_leaf_value_view': 'root'}
    try:
        old_p = dict(old, preset='test-root-view')
        assert view_of(resolve(saved=old_p)) == ('root', 'root')
        assert REFUSED in R.root_view_refusal(resolve(saved=old_p), old_p, {})
        assert R.root_view_refusal(resolve(root, saved=old_p), old_p, dict(selfplay_leaf_value_view='root',
                                                                            eval_leaf_value_view='root')) is None
    finally:
        del R.PRESETS['test-root-view']
    # the start itself: exit status 78 before anything is written, the state 'refused', the reason in log.txt
    run = tmp_path / 'r'
    run.mkdir()
    cfg = dict(old, game='toy')
    (run / 'config.json').write_text(json.dumps(cfg))
    with pytest.raises(SystemExit) as ex:
        R.main(['--run', str(run), '--iters', '1'])
    assert ex.value.code == runctl.EXIT_REFUSED
    assert json.loads((run / 'config.json').read_text()) == cfg
    assert runctl.read_state(str(run), 'run')['state'] == 'refused'
    assert 'run REFUSED' in (run / 'log.txt').read_text(encoding='utf-8')


def test_a_fork_refuses_mover_unless_root_view(toy_root_only):
    rec = {'game': 'toy', 'selfplay_leaf_value_view': 'mover', 'eval_leaf_value_view': 'mover',
           'selfplay_view_samples': 0.0}
    with pytest.raises(SystemExit, match=REFUSED):
        FR.fork_root_view(rec, {})
    with pytest.raises(SystemExit, match='--root-view'):
        FR.fork_root_view({'game': 'toy'}, {'selfplay_leaf_value_view': 'root'})
    over, change = FR.fork_root_view(rec, {'reuse': 8}, root_view=True)
    assert over == dict(FR.ROOT_VIEW_SETTINGS, reuse=8)
    assert change == {'old': {k: rec[k] for k in FR.ROOT_VIEW_SETTINGS}, 'new': FR.ROOT_VIEW_SETTINGS}
    # already root: nothing to record; --set the views: accepted
    assert FR.fork_root_view(dict(rec, **FR.ROOT_VIEW_SETTINGS), {}, root_view=True)[1] is None
    assert FR.fork_root_view(rec, {'selfplay_leaf_value_view': 'root', 'eval_leaf_value_view': 'root'})[1] is None
    # another game: either view
    assert FR.fork_root_view(dict(rec, game='other'), {}) == ({}, None)


def test_python_searches_refuse_mover(toy_root_only):
    from zero import parity
    from zero.play import NNSeat, Slot
    import random
    with pytest.raises(ValueError, match=REFUSED):
        Slot(0, 'toy', None, [NNSeat('m', 4), 'random'], random.Random(1))
    Slot(0, 'toy', None, [NNSeat('m', 4, leaf_value_view='root'), 'random'], random.Random(1))
    g = G.engine().Game('toy', None, 2, 5)
    with pytest.raises(ValueError, match=REFUSED):
        parity.search_py(g, None, 4, 0)


def test_the_migration_moves_a_recorded_run_logged(tmp_path, monkeypatch):
    run = tmp_path / 'r'
    run.mkdir()
    cfg = {'game': 'toy', 'sims': 8, 'selfplay_leaf_value_view': 'mover'}
    (run / 'config.json').write_text(json.dumps(cfg))
    old, new, backup = RVM.migrate(str(run), dry_run=True)
    assert backup is None and json.loads((run / 'config.json').read_text()) == cfg
    old, new, backup = RVM.migrate(str(run), now=1795000000.0)
    assert old == {'selfplay_leaf_value_view': 'mover', 'eval_leaf_value_view': 'mover', 'selfplay_view_samples': 0.0}
    assert new == {'selfplay_leaf_value_view': 'root', 'eval_leaf_value_view': 'root', 'selfplay_view_samples': 0.5}
    got = json.loads((run / 'config.json').read_text())
    assert got == dict(cfg, **new)                  # no other key: a farm worker refuses settings it does not know
    assert json.loads(open(backup).read()) == cfg
    entry = json.loads((run / 'root_view_migrations.jsonl').read_text().splitlines()[-1])
    assert entry['old'] == old and entry['new'] == new and entry['backup'] == os.path.basename(backup)
    assert 'ROOT VIEW MIGRATION' in (run / 'log.txt').read_text(encoding='utf-8')
    assert RVM.migrate(str(run))[2] is None        # already root: nothing written
    # a running run is refused
    monkeypatch.setattr(runctl, 'run_status', lambda r: {'run_alive': True, 'state': 'running'})
    (run / 'config.json').write_text(json.dumps(cfg))
    with pytest.raises(SystemExit, match='pause it first'):
        RVM.migrate(str(run))
