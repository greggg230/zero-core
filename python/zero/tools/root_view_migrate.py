"""Move a recorded run to root-view leaf values (docs/az.md 93), on purpose and logged in the run.

A run of a root-view-only game (`SearchGame::ROOT_VIEW_ONLY`: MTG Zero's games) whose config.json recorded 'mover'
leaf values - or no such key, the value a run of before section 67 played with - is refused at its start (exit status
78) and by every evaluation of it: it never switches silently. This tool is the one-line migration when someone means
to resume or fork such a run with root view:

    python tools/root_view_migrate.py <run> [--view-samples 0.5] [--dry-run]

(`tools/root_view_migrate.py` of the core and of each game repo, its pinned core: zero.tools.root_view_migrate.) A
continuation fork of such a run takes the same change with `tools/fork_run.py ... --root-view` (recorded in its
fork.json and printed).

It sets `selfplay_leaf_value_view` and `eval_leaf_value_view` to 'root' and `selfplay_view_samples` to 0.5 (the
hidden-information games' setting, docs/az.md 90), keeps the old config as `config.pre-root-view-<time>.json`, appends
a line (time, the old values, the new, the backup) to the run's `root_view_migrations.jsonl` (not a config key: a farm
worker refuses settings it does not know), and writes one line to the run's log.txt.
A run whose process is running is refused (pause it first: its next start reads the new config). The run's Elo pool moves with
`eval_leaf_value_view` ('-rv', docs/az.md 16): the migration starts the run's root-view Elo series.
"""
import argparse
import json
import os
import shutil
import time

from .. import runctl  # (light: no torch)

KEYS = ('selfplay_leaf_value_view', 'eval_leaf_value_view', 'selfplay_view_samples')


def migrate(run, view_samples=0.5, dry_run=False, now=None):
    """-> (old values, new values, backup path or None). Raises SystemExit with the reason when it refuses."""
    cfg_path = os.path.join(run, 'config.json')
    if not os.path.exists(cfg_path):
        raise SystemExit(f'{run}: no config.json (a new run gets its game\'s settings at its first start)')
    if isinstance(view_samples, bool) or not 0.0 <= float(view_samples) <= 1.0:
        raise SystemExit(f'--view-samples {view_samples!r}: a share in [0, 1]')
    st = runctl.run_status(run) or {}
    if st.get('run_alive'):
        raise SystemExit(f'{run}: its run process is running (state {st.get("state")!r}) - pause it first '
                         f'(tools/pause_run.py); its next start reads the migrated config')
    with open(cfg_path, encoding='utf-8') as f:
        cfg = json.load(f)
    old = {'selfplay_leaf_value_view': cfg.get('selfplay_leaf_value_view', 'mover'),
           'eval_leaf_value_view': cfg.get('eval_leaf_value_view', 'mover'),
           'selfplay_view_samples': cfg.get('selfplay_view_samples', 0.0)}
    new = {'selfplay_leaf_value_view': 'root', 'eval_leaf_value_view': 'root',
           'selfplay_view_samples': float(view_samples)}
    if old == new:
        return old, new, None
    if dry_run:
        return old, new, None
    t = now if now is not None else time.time()
    stamp = time.strftime('%Y%m%d-%H%M%S', time.localtime(t))
    backup = os.path.join(run, f'config.pre-root-view-{stamp}.json')
    shutil.copy2(cfg_path, backup)
    cfg.update(new)
    tmp = cfg_path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(cfg, f, indent=1)
    os.replace(tmp, cfg_path)
    with open(os.path.join(run, 'root_view_migrations.jsonl'), 'a', encoding='utf-8') as f:
        f.write(json.dumps({'time': t, 'old': old, 'new': new, 'backup': os.path.basename(backup)}) + '\n')
    line = (time.strftime('%H:%M:%S ', time.localtime(t)) + f'ROOT VIEW MIGRATION (tools/root_view_migrate.py, '
            f'docs/az.md 93): {old} -> {new}; the old config is {os.path.basename(backup)}')
    with open(os.path.join(run, 'log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')
    return old, new, backup


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('run')
    ap.add_argument('--view-samples', type=float, default=0.5)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(argv)
    old, new, backup = migrate(a.run, a.view_samples, a.dry_run)
    if old == new:
        print(f'{a.run}: already {new} - nothing to do')
    elif a.dry_run:
        print(f'{a.run}: would move {old} -> {new} (dry run: nothing written)')
    else:
        print(f'{a.run}: moved {old} -> {new}; old config {backup}; logged in log.txt')


if __name__ == '__main__':
    main()
