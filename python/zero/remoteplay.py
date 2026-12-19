"""Remote self-play (docs/az.md 5.3; co-training 11.6): another machine self-plays for a run, and
both machines pull an iteration's work from one shared queue (zero/workqueue.py).

* **A single-game run**: iteration i needs `games` finished games in total, across this machine
  and the remote's workers, all searched with checkpoint i-1 (the remote's sample shards come back
  into `data/iter_i/`). Every machine starts games as it has room under its in-flight cap (its
  measured throughput's share of the iteration's games x `selfplay_remote_inflight`; a batch-bound
  one - CUDA / MPS inference - its slots while its games finish within
  `selfplay_remote_batch_inflight` iterations), and a finished game counts only once the run
  **accepts** it: this machine's at once, a worker's when the run answers its `fin` line. The
  iteration ends when `games` are accepted - exactly; games finishing beyond the quota wait, held
  with their samples, for the next iteration (its quota takes them first). A worker never holds a
  share of the quota: a remote that backs off, sleeps or dies leaves the rest of the iteration to
  this machine (whose share grows at once).
* **A co-training run** (`resolver_cfg['selfplay_remote']`): the resolver's matches are the
  coordinator's queue (zero/cotrain.py); this machine's resolver driver takes its share first (the
  coordinator keeps it in reserve), the workers take theirs as they have room under their caps;
  rows come back by tag. A worker backing off takes no new matches, and after
  `selfplay_remote_giveback` s gives its outstanding ones back (requeued here, the second copy of a
  row dropped); a match outstanding longer than `selfplay_remote_overdue` x its worker's expected
  latency (at most `selfplay_remote_timeout` s) of that worker's running time is requeued too.

Run settings: `selfplay_remote` (a name in the game package's `remotes`; 'local' = this machine,
the tests; '' = off; a comma-separated list = several hosts, and the run directory's `selfplay_remotes`
file replaces the list at every phase start: docs/az.md 34; a name `pool:<farm run>` is the zero-farm pool,
friends' idle PCs through the farm's coordinator: zero/farm_pool.py, docs/az.md 45 - it has no sessions and
holds no share of the quota: its games count as they arrive), `selfplay_local` (0: this machine takes no
games while a remote worker takes work, docs/az.md 34.4), `selfplay_remote_procs` (worker processes per
host; 0 = the remote's `procs`),
`selfplay_remote_wait` (seconds the end of a phase still waits for the remote's last shards once STOP is
there; without STOP it waits for them all, docs/az.md 47.4),
`selfplay_remote_inflight` (each machine's in-flight cap, in iterations of its throughput),
`selfplay_remote_batch` ('auto': this machine's driver when it infers on CUDA / MPS, and every remote
worker whatever its device - a worker's driver batches its own games' leaves, so a CPU worker's rate grows
with its in-flight too until its cores are full: docs/az.md 56.1; 'local', 'remote', 'all', 'none') and `selfplay_remote_batch_inflight` (a batch-bound consumer's
cap is its slots while its games take at most this many iterations, zero/workqueue.py),
`selfplay_remote_giveback`, `selfplay_remote_overdue`, `selfplay_remote_timeout` (co-training),
`selfplay_remote_linger` (0/1: the workers keep playing with their checkpoint while the run trains;
those games and rows count for the next iteration, at most one checkpoint stale).

The remote spec's optional `selfplay` dict: {workdir (default the remote's `workdir`; the
environment's ZERO_SELFPLAY_WORKDIR overrides it), procs (default 1), nice (the workers'
niceness, default 0), locks ([lock directories]: a worker backs off while one is held by a live
process; the remote's own `<workdir>/.eval.lock` always: remote evaluation comes first), backoff
('stop', the default: no leaf batches while a lock is held; 'background': macOS only, the worker
plays on under the Darwin background policy - the lowest CPU band, the efficiency cores - and
leaves it once the lock is gone; elsewhere 'stop'),
overrides (run settings for the workers: concurrency, threads, groups, inference; the shards
default to at most 8192 rows), env}.

Local side (`RemotePlay`: threads of the run process; the main thread never waits for the remote
except in `end`: until the phase's last shards are in, PAUSE, or `selfplay_remote_wait` after STOP). Each remote
is a `Host` (its spec, transport,
mirror, sessions); one remote's workers are the consumers 'w0', 'w1', ... as they always were, a list
of hosts' '<name>/w<k>' (docs/az.md 34: hosts join - resolved on a thread - and leave at phase starts):

* a manager thread keeps `procs` persistent **sessions**: `ssh host 'cd repo && python -m
  <pkg>.az.remote selfplay MIRROR K'` (or a local subprocess), one worker each; its stdin is the
  control channel (JSON lines: phase, end, cap, accept, enqueue, fetched, ping, quit), its stdout
  the worker's events (lines `ZERO_SP {json}`: hello, status, fin, shard, row, end, error). A
  session that fails or stays silent for `STALL_S` is killed and started again after `RETRY_S`.
  The mirror `<workdir>/<mirror>` gets config.json (the run's settings + the remote's selfplay
  overrides) and selfplay.json (the worker's mode, locks, niceness, linger, the run's id) at each
  session start, and checkpoint i-1 at each phase start; it computes the caps (`Shares`) every tick
  and sends a worker its own (`cap`, single-game) or assigns it matches under it (co-training);
* `begin(it)`: the sessions get `phase it` (their drivers' new search epoch with checkpoint i-1);
  `end(it)` (or the quota met, single-game): they get `end it`, finish their phase (games in flight
  carry over, as the run's own rolling driver's do) and flush their shards; `end` waits for every
  shard announced in phase i while the run goes on (a worker that dies is waited for no longer;
  PAUSE ends the wait, the iteration is replayed); once STOP is there, at most
  `selfplay_remote_wait` s more, then what is not back is dropped (a shard of phase i never enters
  another iteration; docs/az.md 47.4);
* fetch threads (one per worker) copy each announced shard (a temporary name), check it (the
  non-finite guard, zero/finite.py, and the run's game / features / actions) and rename it into
  `data/iter_i/` - only while phase i accepts. A non-finite shard is quarantined to `<run>/debug/`
  and the run fails with NonFinite at the end of the phase, as a local one would (the window never
  sees it). Every arrived shard's rows go into the iteration's staleness histogram;
* co-training (`co`, the Coordinator): the manager takes queued episodes from the coordinator (at
  most its cap outstanding per session) and sends them to a worker; its rows go into the
  coordinator by tag; a session that dies or stalls has its outstanding episodes requeued here (at
  the front), as has one backing off for longer than the give-back delay or an episode overdue;
  whichever copy finishes second is dropped (at worst played twice).

Remote side (`serve` -> `Worker`): one rolling `queue_only` driver (self-play: the run's seats and
spec, a setup queued for every game the worker may start under its cap; co-training: the queued
episodes) persistent across the run's iterations. It backs off - stops asking for leaf batches, so
its threads idle - while one of its locks is held, marks itself busy for lower-priority jobs
(`<workdir>/.busy-<mirror>-w<K>`: an owner file "<pid> <time>" as the eval lock's) while a phase
runs, writes compressed shards (`data/iter_i/m<KK>-<sid>_SSS.npz`, zlib level 1, on a background
thread) of the games the run accepted and exits when its stdin closes, on `quit`, or when no
control line came for `watchdog_s` (an orphan never outlives its run by long). A worker started for
a slot (mirror, K) that a live worker of the same run still holds stops that one first; another
run's is refused.
"""
import contextlib
import glob
import json
import os
import queue
import random
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
import zlib
from collections import deque

from . import package
from .remote import Transport, _alive, remote_spec
from .farm_pool import Pool, is_pool
from .shardthread import SampleClock, sample_rows, split_records
from .workqueue import Shares, lag_hist, merge_hist, split_games

TAG = 'ZERO_SP '


def _rows_of(info):
    """Whether a game (`games.info`) has variable-length rows (tail segments / pointer overrides, docs/az.md 43): its
    workers must report the capability 'tails' in their hello's `caps` (R13)."""
    return bool(info and (info.get('tails') or info.get('option_pointers')))


def _tail_widths(info):
    """`games.tail_widths` (imported when used)."""
    from .games import tail_widths
    return tail_widths(info)


def split_games_rows(rows, s, widths):
    """`workqueue.split_games` with the game's tail widths (variable-length rows, docs/az.md 43: every key carried)."""
    return split_games(rows, s, widths)


def _belief_of(cfg):
    """The root-belief keys of a run's self-play seat (`run.belief_keys`, {} when off): what a worker's
    hello reports and the run checks (docs/az.md 18.5)."""
    from .run import belief_keys
    return belief_keys(cfg, 'selfplay')


def _resign_of(cfg):
    """A run's self-play resignation (`resign.fingerprint`, '' when off): what a worker's hello reports and the
    run checks (docs/az.md 27)."""
    from .resign import fingerprint
    return fingerprint(cfg)


def _merge_of(cfg):
    """A run's self-play information-set merging (`selfplay_infoset_merge`, '' when off): what a worker's hello
    reports and the run checks (docs/az.md 30) - an older checkout would search its games unmerged in silence."""
    return 'ism' if int(cfg.get('selfplay_infoset_merge', 0) or 0) else ''


def _budget_of(cfg):
    """A run's playout-cap rule (`budget.fingerprint`, '' for the coin): what a worker's hello reports and the run checks
    (docs/az.md 60) - an older checkout would draw its full searches by the coin in silence."""
    from .budget import fingerprint
    return fingerprint(cfg)


def _full_tags_of(cfg):
    """A run's full searches at chosen decision classes (`fulltags.fingerprint`, '' when off): what a worker's hello
    reports and the run checks (docs/az.md 91) - an older checkout would draw those decisions' budgets by the coin."""
    from .fulltags import fingerprint
    return fingerprint(cfg)


def _escalate_of(cfg):
    """A run's escalation trigger (`escalate.fingerprint`, '' when off): what a worker's hello reports and the run checks
    (docs/az.md 92) - an older checkout would keep every fast search in silence."""
    from .escalate import fingerprint
    return fingerprint(cfg)


def _value_q_of(cfg):
    """A run's outcome-weighted value targets (`valuetags.fingerprint`, '' when off): what a worker's hello reports and
    the run checks (docs/az.md 89) - an older checkout would record those rows with the plain targets in silence."""
    from .valuetags import fingerprint
    return fingerprint(cfg)


def _value_choice_of(cfg):
    """A run's self-play value choices (docs/search.md 3.17; '' when off): what a worker's hello reports and the run
    checks (docs/az.md 39) - an older checkout would search the game's value choices as any decision in silence."""
    from .mcts import value_choice_tag
    return value_choice_tag(cfg.get('selfplay_value_choice_worlds', 0) or 0, cfg.get('selfplay_value_choice_temp', 0.0) or 0.0)


def _episodes_of(cfg):
    """A run's self-play episodes (docs/az.md 42; '' unless its spec's games chain their episodes, 'chained'): what a
    worker's hello reports and the run checks - an older checkout would play a whole contest (MTG Zero: a
    best-of-three match) as one episode, every row labelled with the contest's result, in silence."""
    from .games import episodes_tag
    return episodes_tag(cfg['game'], cfg.get('spec', ''), (cfg.get('players') or [2])[0])


def _forks_of(fk):
    """A run's branched games and archive starts as its driver plays them (`forks.fingerprint` of a Run's
    `forks`, '' when off): what a worker's hello reports and the run checks (docs/az.md 24)."""
    from .forks import fingerprint
    return fingerprint(fk)
BIG = 1 << 62                     # a remote driver's quota: its phases end by end_phase()
RETRY_S = 60.0                    # a failed session is started again after this (env ZERO_RSP_RETRY_S)
STALL_S = 300.0                   # a session silent this long is killed (its worker stalled)
PING_S = 20.0                     # the run pings its workers this often ...
WATCHDOG_S = 180.0                # ... and a worker exits after this long without a control line
STATUS_S = 5.0                    # a worker's status line during a phase
IDLE_STATUS_S = 30.0              # ... and between phases
LOCK_POLL_S = 2.0                 # how often a worker looks at its locks
SHARD_ROWS = 8192                 # a worker's shard size unless the remote's overrides set shard_rows
COMPRESS = 1                      # zlib level of the remote shards (data.savez_level)
OVERDUE_MIN_S = 120.0             # co-training: an episode is never overdue sooner (env ZERO_RSP_OVERDUE_MIN_S)
PROVISIONAL_S = 10.0              # an unmeasured worker's first rate after this much of its running time
                                  # in a phase (its status lines; env ZERO_RSP_PROVISIONAL_S)
BATCH_MODES = ('auto', 'local', 'remote', 'all', 'none')   # selfplay_remote_batch: which consumers are batch-bound
BATCH_DEVICES = ('cuda', 'mps')   # 'auto': the local driver inferring on these batches (its rate grows with its
                                  # in-flight); a remote worker is batch-bound on any device (docs/az.md 56.1)


def _now():
    return time.time()


def lock_held(locks):
    """The first lock directory of `locks` held by a live process (its `owner` file "<pid> ..."),
    or being created (no owner file yet, the directory younger than 60 s); else None."""
    for d in locks:
        if not d or not os.path.isdir(d):
            continue
        try:
            with open(os.path.join(d, 'owner'), encoding='utf-8') as f:
                pid = int(f.read().split()[0])
        except (OSError, ValueError, IndexError):
            try:
                if _now() - os.path.getmtime(d) < 60:
                    return d
            except OSError:
                pass
            continue
        if pid != os.getpid() and _owner_alive(pid):
            return d
    return None


def _owner_alive(pid):
    """A lock owner is alive: its process exists and is not a zombie (a dead child its parent has
    not reaped still answers kill(pid, 0) on POSIX)."""
    if not _alive(pid):
        return False
    try:
        import psutil
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except ImportError:
        return True
    except Exception:                              # noqa: BLE001 - gone meanwhile
        return False


# ================================================================== the local side

REMOTES_FILE = 'selfplay_remotes'           # <run>/selfplay_remotes: the hosts of a run's self-play (docs/az.md 34)


def remote_names(setting):
    """The remote names of a `selfplay_remote` setting: a comma-separated list ('' = none), in order,
    each once (docs/az.md 34)."""
    out = []
    for n in str(setting or '').split(','):
        n = n.strip()
        if n and n not in out:
            out.append(n)
    return out


def read_remotes_file(path):
    """The remote names of a `selfplay_remotes` file - one per line, '#' starts a comment, blank lines
    ignored - in order, each once; None when there is no such file (docs/az.md 34)."""
    try:
        with open(path, encoding='utf-8') as f:
            text = f.read()
    except FileNotFoundError:
        return None
    out = []
    for ln in text.splitlines():
        n = ln.split('#', 1)[0].strip()
        if n and n not in out:
            out.append(n)
    return out


def remotes_file_in_use(run):
    """Whether run directory `run` holds a `selfplay_remotes` file (it turns remote self-play on even with
    the setting `selfplay_remote` empty: docs/az.md 34)."""
    return os.path.exists(os.path.join(run, REMOTES_FILE))


def _host_tag(name):
    """A remote name as a part of a file name (a shard's local name, docs/az.md 34)."""
    return ''.join(ch if ch.isalnum() or ch in '._-' else '_' for ch in name)


class Session:
    """One remote worker process and its pipes (reader, writer and stderr threads). Events from
    the worker go to the owner's `_event` on the reader thread."""

    def __init__(self, h, k):
        self.rp, self.h, self.k = h.rp, h, k
        self.name = h.cname(k)
        self.proc = None
        self.wq = queue.Queue()
        self.err = deque(maxlen=60)
        self.eof = threading.Event()
        self.hello = None
        self.phase = None                          # the iteration whose phase was sent
        self.end_sent = None                       # ... and whose end was sent
        self.ended = {}                            # iteration -> the worker's end event
        self.status = {}
        self.error = None
        self.last = _now()                         # last line from the worker
        self.started = _now()
        self.pinged = _now()
        self.assigned = {}                         # co-training: tag -> (worker active_s then, spec)
        self.gave = set()                          # co-training: tags requeued away from it (never handed back)
        self.handled = False
        # single-game: games the worker reported finished (it holds them until accepted), accepted
        self.fin = 0
        self.acc = 0
        self.acc_ph = 0                            # accepted in the open phase, and of those in announced shards
        self.ship_ph = 0
        self.bo_since = None                       # its back-off began (a status line said so)
        self.gave_back = False
        self.sent_cap = None
        self.util = [0.0, 0]                       # co-training: outstanding / cap, sampled while active

    def start(self):
        rp, h = self.rp, self.h
        args = ['selfplay', h.rdir, str(self.k)]
        env = {k: str(v) for k, v in h.env.items()}
        kw = dict(stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                  encoding='utf-8', errors='replace', bufsize=1)
        if os.name == 'nt':
            kw['creationflags'] = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        if h.t.local:
            env.setdefault('PYTHONPATH', os.pathsep.join(p for p in sys.path if p))
            self.proc = subprocess.Popen([h.spec['python'], '-m', rp.module, *args], cwd=h.spec['repo'],
                                         env=dict(os.environ, **env), **kw)
        else:
            exports = ' '.join(f'{k}={shlex.quote(v)}' for k, v in env.items())
            sh = (f'cd {shlex.quote(h.spec["repo"])} && {exports} exec {shlex.quote(h.spec["python"])} -m '
                  f'{rp.module} ' + ' '.join(shlex.quote(a) for a in args))
            self.proc = subprocess.Popen(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20', '-o',
                                          'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=4', h.spec['host'], sh],
                                         **kw)
        for fn, nm in ((self._read, 'out'), (self._write, 'in'), (self._drain, 'err')):
            threading.Thread(target=fn, name=f'zero-rsp-w{self.k}-{nm}', daemon=True).start()

    def send(self, obj):
        self.wq.put(json.dumps(obj, separators=(',', ':')))

    def alive(self):
        return self.proc is not None and not self.eof.is_set() and self.proc.poll() is None

    def backing_off(self):
        return bool(self.status.get('backoff'))

    def _read(self):
        try:
            for line in self.proc.stdout:
                self.last = _now()
                if line.startswith(TAG):
                    try:
                        ev = json.loads(line[len(TAG):])
                    except ValueError:
                        self.err.append(line.rstrip())
                        continue
                    self.rp._event(self, ev)
                elif line.strip():
                    self.err.append(line.rstrip())
        except (OSError, ValueError):
            pass
        finally:
            self.eof.set()
            self.rp._wake()

    def _write(self):
        while True:
            line = self.wq.get()
            if line is None:
                break
            try:
                self.proc.stdin.write(line + '\n')
                self.proc.stdin.flush()
            except (OSError, ValueError):
                break
        try:
            self.proc.stdin.close()
        except (OSError, ValueError):
            pass

    def _drain(self):
        try:
            for line in self.proc.stderr:
                if line.strip():
                    self.err.append(line.rstrip())
        except (OSError, ValueError):
            pass

    def tail(self, n=8):
        return ' | '.join(list(self.err)[-n:])

    def kill(self):
        self.wq.put(None)
        try:
            self.proc.kill()
        except (OSError, AttributeError):
            pass

    def close(self, grace=10.0):
        """quit, close its stdin, wait `grace` s for it to exit, then kill."""
        if self.proc is None:
            return
        if self.proc.poll() is None:
            self.send({'cmd': 'quit'})
            self.wq.put(None)
            try:
                self.proc.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                pass
        self.kill()


def _counters(it):
    """A phase's counters of the remote's work (a host's, and all hosts' together)."""
    return {'it': it, 'announced': 0, 'accepted': 0, 'rows': 0, 'bytes': 0, 'pending': 0, 'rejected': 0,
            'quarantined': 0, 'failed': 0, 'fetch_s': 0.0, 'assigned': 0, 'matches': 0, 'dup': 0, 'requeued': 0,
            'requeued_timeout': 0, 'requeued_backoff': 0, 'errors': 0, 'games': 0, 'lost': 0, 'stale': {}}


class Host:
    """One remote of a run's self-play (`RemotePlay`): its spec, transport, mirror and settings, its
    `procs` worker sessions and their bookkeeping (failures, the checkpoint shipped). A run with one
    remote has one; with a list of remotes (docs/az.md 34) one per name, each with its own mirror on
    its own machine. `prefix`: its consumers' names in the shared queue ('' with one remote: 'w0',
    'w1', ...; '<name>/' with a list)."""

    def __init__(self, rp, name):
        c = rp.R.cfg
        self.rp, self.name = rp, name
        self.spec = remote_spec(name, 'selfplay_remote')
        sp = dict(self.spec.get('selfplay') or {})
        self.t = Transport(self.spec)
        self.workdir = (os.environ.get('ZERO_SELFPLAY_WORKDIR') or sp.get('workdir') or self.spec['workdir']).rstrip('/\\')
        if not self.t.local and not self.workdir.startswith('/'):
            # e.g. Git Bash turned $ZERO_SELFPLAY_WORKDIR=/Users/... into C:/Program Files/Git/Users/...:
            # ssh and scp would create that relative to the remote's home
            raise SystemExit(f'selfplay_remote {name!r}: the remote self-play workdir {self.workdir!r} is not an '
                             f'absolute path on the remote (a Windows shell converted $ZERO_SELFPLAY_WORKDIR? Git '
                             f'Bash: MSYS2_ENV_CONV_EXCL=ZERO_SELFPLAY_WORKDIR)')
        self.rdir = self.workdir + '/' + rp.mirror
        # (where its mirror is: two hosts with the same one would take each other's worker slots)
        self.where = (self.spec['host'], os.path.normcase(os.path.abspath(self.workdir)) if self.t.local else self.workdir)
        self.procs = max(1, int(c.get('selfplay_remote_procs') or sp.get('procs') or 1))
        self.env = dict(self.spec.get('env') or {}, **(sp.get('env') or {}))
        self.overrides = dict(sp.get('overrides') or {})
        self.locks = [self.spec['workdir'].rstrip('/\\') + '/.eval.lock'] + list(sp.get('locks') or [])
        self.nice = int(sp.get('nice', 0))
        self.backoff = sp.get('backoff', 'stop')
        if self.backoff not in ('stop', 'background'):
            raise SystemExit(f"selfplay_remote {name!r}: backoff {self.backoff!r}: 'stop' or 'background'")
        self.conc = int(self.overrides.get('conc') or c['conc'])
        self.groups = int(self.overrides.get('groups') or c['groups'])
        # a worker's most outstanding: its driver's slots (self-play: it starts its own games), plus a
        # queue in its driver (co-training: matches travel to it, so its slots never wait for them)
        self.cap = self.conc + max(1, self.conc // 4) if rp.mode == 'matches' else self.conc
        self.batch = rp.batch_bound('remote', self.overrides.get('infer_device') or c['infer_device'])
        self.prefix = ''                           # its consumers' names: prefix + 'w<k>'
        self.tag = ''                              # a list of hosts: its shards' local names start with it
        self.salt = 0                              # ... and its workers' driver seeds differ by it
        self.sess = [None] * self.procs
        self.next_try = [0.0] * self.procs
        self.fails = 0
        self.streak = 0                            # failures since a worker last said hello
        self.t_faillog = 0.0
        self.refusals = 0                          # workers that refused the run's checkpoint (docs/az.md 10.4)
        self.t_refused = 0.0
        self.model_shipped = None
        self.ship_retry = 0.0
        self.mirror_ready = False
        self.cur = None                            # its counters of the open phase (_counters)
        self.late_total = 0
        self.late_reported = 0
        self.retired = False                       # no longer listed (docs/az.md 34)
        self.th = None                             # a list of hosts: its own manager thread (_host_loop)

    def cname(self, k):
        """Worker `k`'s consumer name in the shared queue."""
        return f'{self.prefix}w{k}'

    def cnames(self):
        return [self.cname(k) for k in range(self.procs)]

    def log(self, msg):
        self.rp.R.log(f'remote self-play {self.name}: {msg}')

    def fail_log(self, msg):
        """A failure to start or keep a worker: logged the first times, then every 10 minutes (a
        remote asleep for a night is not 500 lines)."""
        self.streak += 1
        if self.streak <= 3 or _now() - self.t_faillog > 600:
            self.t_faillog = _now()
            self.log(msg + (f' ({self.streak} failures in a row; logged every 10 minutes now)' if self.streak > 3 else ''))

    def live(self):
        return [s for s in self.sess if s is not None and s.alive()]


class RemotePlay:
    """A run's self-play on the remote `name` (module docstring) - or on several (docs/az.md 34):
    `name` a comma-separated list of remotes, or the run directory's `selfplay_remotes` file (one name
    per line, re-read at every phase start: hosts join and leave a live run). `mode` 'selfplay' (a
    single-game run's self-play: the shared quota of games, shards) or 'matches' (a co-training run's
    resolver episodes from the coordinator given to `begin`: rows and shards; the setting's list, never
    the file). `mirror`: the mirror's name in each remote's selfplay workdir (default the run
    directory's name; a co-training run's resolver: '<run name>.resolver'). The run's own driver is
    the consumer 'local' (`local(lo, hi)`), whose cap `local_cap()` gives."""

    def __init__(self, R, name, mode='selfplay', mirror=None):
        from .run import DEFAULTS
        self.R, self.name, self.mode = R, name, mode
        self.specs = {}                            # iteration -> its phase spec, None = the run's (docs/az.md 52)
        c = R.cfg
        self.mirror = mirror or os.path.basename(os.path.normpath(R.run))

        def setting(k):
            v = c.get(k)
            return DEFAULTS.get(k) if v is None else v
        self.wait_s = float(setting('selfplay_remote_wait'))
        self.timeout_s = float(setting('selfplay_remote_timeout'))
        self.inflight = float(setting('selfplay_remote_inflight'))
        self.batch = str(setting('selfplay_remote_batch') or 'auto')
        if self.batch not in BATCH_MODES:
            raise SystemExit(f'selfplay_remote_batch {self.batch!r}: one of {", ".join(BATCH_MODES)}')
        self.batch_inflight = float(setting('selfplay_remote_batch_inflight') or 0.0)
        self.giveback_s = float(setting('selfplay_remote_giveback'))
        self.overdue = float(setting('selfplay_remote_overdue'))
        self.linger = bool(int(setting('selfplay_remote_linger') or 0))
        # selfplay_local 0 (docs/az.md 34): this machine takes no games while a remote worker takes work
        self.local_play = bool(int(setting('selfplay_local')))
        if not self.local_play and mode != 'selfplay':
            raise SystemExit('selfplay_local 0: single-game runs only (a co-training run\'s resolver plays its '
                             'reserve here)')
        self.local_off = False
        self.overdue_min = float(os.environ.get('ZERO_RSP_OVERDUE_MIN_S', OVERDUE_MIN_S))
        self.provisional_s = float(os.environ.get('ZERO_RSP_PROVISIONAL_S', PROVISIONAL_S))
        self.retry_s = float(os.environ.get('ZERO_RSP_RETRY_S', RETRY_S))
        pkg = package.active()
        self.module = f'{pkg.name}.az.remote' if pkg.name != 'zero' else 'zero.remote'
        self.run_id = f'{socket.gethostname()}:{os.path.abspath(R.run)}'
        self.shares = Shares(self.inflight, self.batch_inflight)
        self.capv = {}                             # the caps now (the manager's last computation)
        self.events = None                         # co-training: events per iteration (the primary's games)
        self.q = None                              # single-game: the open phase's quota
        self.mu = threading.Condition()
        # games the remote executors dropped after a panic (docs/search.md 2.19): (failure dict, source) until the run
        # takes them (Run.failure_metrics: <run>/game_failures.jsonl)
        self.failures = []
        self.want = None                           # the iteration whose phase should run (None: between)
        self.accepting = None                      # the iteration whose shards are taken in
        self.co = None
        self.cur = None                            # the phase's counters (every host's together)
        self.fatal = None                          # a NonFinite to raise on the main thread
        self.closed = False
        self.late_total = 0
        self.late_reported = 0
        self.fq = queue.Queue()
        self.fths = []
        # the hosts (docs/az.md 34): the setting's list, or the run directory's selfplay_remotes file
        # (single-game runs: re-read at every phase start); one remote = 'w0', 'w1', ... as before
        self.setting = remote_names(name)
        self.file = os.path.join(R.run, REMOTES_FILE) if mode == 'selfplay' else None
        names, from_file = self._wanted()
        hnames = [n for n in names if not is_pool(n)]
        self.multi = bool(from_file or len(hnames) >= 2)
        self.listed = names                        # the names that should play
        self.hosts = {}                            # name -> Host (the resolved ones, in the order they joined)
        self.pools = {}                            # name -> farm_pool.Pool ('pool:<farm run>', docs/az.md 45)
        self.resolving = set()                     # names resolving on a thread now
        self.restored = {}                         # a list of hosts: restored rates of consumers not here yet
        if mode != 'selfplay' and len(hnames) != len(names):
            raise SystemExit(f'selfplay_remote {name!r}: the farm pool plays single-game self-play only')
        for n in names:
            if is_pool(n):
                self.pools[n] = Pool(self, n)      # (its settings checked: SystemExit at the run's start)
        if not self.multi:
            if not names:
                raise SystemExit(f'selfplay_remote {name!r}: no remote named')
            if hnames:
                self._add_host(Host(self, hnames[0]))   # (an unknown name: SystemExit, as always)
        else:
            for n in hnames:
                try:
                    h = Host(self, n)
                except (Exception, SystemExit) as e:   # noqa: BLE001 - logged, retried at the next phase
                    self._skipped(n, e)
                    continue
                self._add_host(h)
        self.mth = threading.Thread(target=self._loop, name='zero-rsp', daemon=True)
        self.mth.start()

    # ---------------------------------------------------------------- hosts
    @property
    def spec(self):
        """The (first) host's spec ({} with none)."""
        h = next(iter(self.hosts.values()), None)
        return h.spec if h is not None else {}

    @property
    def rdir(self):
        h = next(iter(self.hosts.values()), None)
        return h.rdir if h is not None else ''

    @property
    def procs(self):
        """Worker processes on every host together."""
        return sum(h.procs for h in self.hosts.values())

    def add_failures(self, source, fails):
        """A remote executor's dropped games (docs/search.md 2.19): failure dicts (`GameFailure::to_json`'s, plus the
        executor's engine_commit / build when it knows them) from `source` ('pool', or a remote's name)."""
        with self.mu:
            self.failures.extend((f, source) for f in fails)

    def take_failures(self):
        """The failures added since the last call, as [(failure dict, source)]."""
        with self.mu:
            out, self.failures = self.failures, []
        return out

    def describe(self):
        """The hosts for the log ('mac' (host, 2 worker(s), mirror ...), ...)."""
        with self.mu:
            hs = [f'{h.name!r} ({h.spec["host"]}, {h.procs} worker(s), mirror {h.rdir})' for h in self.hosts.values()]
            todo = [n for n in self.listed if n not in self.hosts and n not in self.pools]
            ps = [p.describe() for p in self.pools.values()]
        return ', '.join(hs + ps + [f'{n!r} (not resolved yet)' for n in todo]) or 'none yet'

    def _wanted(self):
        """(names, from the file) The remotes that should self-play now: the run directory's
        `selfplay_remotes` file's when it exists (single-game runs), else the setting's."""
        if self.file is not None:
            names = read_remotes_file(self.file)
            if names is not None:
                return names, True
        return list(self.setting), False

    def _skipped(self, name, e):
        self.R.log(f'remote self-play {name}: not added ({type(e).__name__}: {str(e)[-400:]}); retried at the next '
                   f'phase')

    def _label(self, h):
        """(mu held) Host `h`'s consumer names, shard tag and seed salt: a list of hosts names them, one
        remote keeps today's ('w0', no tag, no salt)."""
        if self.multi:
            h.prefix, h.tag = f'{h.name}/', _host_tag(h.name)
            h.salt = (zlib.crc32(h.name.encode('utf-8')) & 0xffffffff) * 104729
        else:
            h.prefix, h.tag, h.salt = '', '', 0

    def _add_host(self, h):
        """(mu held, or before the threads start) Host `h` joins: its consumers enter the shared queue
        (a restored rate first; an unmeasured remote's bootstrap otherwise), its sessions start with the
        manager's next tick. -> False if its mirror is another host's."""
        for o in self.hosts.values():
            if o.where == h.where:
                h.log(f'not added: its mirror {h.rdir} on {h.spec["host"]} is {o.name!r}\'s (one machine and workdir '
                      f'under two names: give each a selfplay workdir of its own); retried at the next phase')
                return False
        self.hosts[h.name] = h
        self._label(h)
        for n in h.cnames():
            self.shares.consumer(n, max(2, h.groups), h.cap, cautious=True, batch=h.batch, slots=h.conc)
            st = self.restored.pop(n, None)
            if st:
                self.shares.restore({n: st})
        if self.cur is not None:
            h.cur = _counters(self.cur['it'])
        if self.multi:
            self._own_thread(h)
        # one fetch thread per worker: the workers' last shards of a phase come back side by side (each
        # copy is an scp with its own ssh handshake, ~1-2 s, then the check)
        while len(self.fths) < max(2, self.procs):
            th = threading.Thread(target=self._fetcher, name=f'zero-rsp-fetch{len(self.fths)}', daemon=True)
            self.fths.append(th)
            th.start()
        return True

    def _relabel(self, multi):
        """(mu held) One remote <-> a list: the hosts' consumers renamed in place (their rates kept); a list's
        hosts each get a manager thread of their own."""
        if multi == self.multi:
            return
        self.multi = multi
        for h in self.hosts.values():
            old = h.cnames()
            self._label(h)
            for k, o in enumerate(old):
                self.shares.rename(o, h.cname(k))
                if h.sess[k] is not None:
                    h.sess[k].name = h.cname(k)
            if multi:
                self._own_thread(h)

    def _own_thread(self, h):
        """(mu held) Host `h`'s workers managed on a thread of its own (a list of hosts): its blocking work -
        a worker's start over ssh, its mirror, the checkpoint's copy - never holds up the other hosts' or the
        caps. One remote: the manager thread does it all, as it always did."""
        if h.th is None:
            h.th = threading.Thread(target=self._host_loop, args=(h,), name=f'zero-rsp-{h.name}', daemon=True)
            h.th.start()

    def _retire(self, h):
        """(mu held; a phase start, so no phase of `h` is open) Host `h` is no longer listed: its
        consumers leave the queue at once; the games its workers hold or play are never accepted (the
        quota never counted them: nothing to give back); its sessions quit (on threads)."""
        h.retired = True
        del self.hosts[h.name]
        for n in h.cnames():
            self.shares.drop(n)
        sess = [s for s in h.sess if s is not None]
        requeue = []
        for s in sess:
            s.handled = True                       # (its end is no failure)
            requeue += [(tag, spec) for tag, (_t, spec) in s.assigned.items()]
            s.assigned.clear()
            threading.Thread(target=s.close, name=f'zero-rsp-retire-{h.name}', daemon=True).start()
        if requeue and self.co is not None:
            self.co.requeue(requeue)
        h.log(f'removed: its {len(sess)} worker(s) quit; the games they hold or play are not counted')

    def _membership(self, it):
        """(mu held) A phase starts: the hosts follow the selfplay_remotes file (or, without one, the
        setting) - the unlisted ones leave, the newly listed ones resolve on a thread (a failure is
        logged and retried at the next phase) and join as they are ready. Every change is logged."""
        try:
            names, from_file = self._wanted()
        except OSError as e:
            self.R.log(f'remote self-play: {self.file} not read ({type(e).__name__}: {e}); the hosts stay '
                       f'[{", ".join(self.listed)}]')
            return
        if names != self.listed:
            added = [n for n in names if n not in self.listed]
            gone = [n for n in self.listed if n not in names]
            self.R.log(f'remote self-play: hosts now [{", ".join(names)}] ('
                       + ', '.join([f'+{n}' for n in added] + [f'-{n}' for n in gone]) + ')'
                       + ('' if names else ': this machine plays alone'))
            self.listed = names
        for n in [n for n in self.hosts if n not in names]:
            self._retire(self.hosts[n])
        for n in [n for n in self.pools if n not in names]:
            # (its held games are dropped: never counted; under mu - Pool.close takes only Pool.mu, never Pool.dmu)
            self.pools.pop(n).close()
            self.R.log(f'farm pool {n}: removed')
        for n in [n for n in names if is_pool(n) and n not in self.pools]:
            try:
                self.pools[n] = Pool(self, n)
                self.R.log(f'farm pool {n}: added')
            except (Exception, SystemExit) as e:   # noqa: BLE001 - logged, retried at the next phase
                self._skipped(n, e)
        hnames = [n for n in names if not is_pool(n)]
        self._relabel(bool(from_file or len(hnames) >= 2))
        for n in hnames:
            if n not in self.hosts and n not in self.resolving:
                self.resolving.add(n)
                threading.Thread(target=self._resolve, args=(n,), name=f'zero-rsp-resolve-{n}', daemon=True).start()

    def _resolve(self, name):
        """(a thread) Host `name`'s spec resolves (a Mapping's checks, a parametrised remote's call) and the
        host joins - unless it was unlisted meanwhile."""
        try:
            h, err = Host(self, name), None
        except (Exception, SystemExit) as e:   # noqa: BLE001 - logged, retried at the next phase
            h, err = None, e
        with self.mu:
            self.resolving.discard(name)
            if self.closed:
                return
            if err is not None:
                self._skipped(name, err)
                return
            if name not in self.listed or name in self.hosts:
                return
            if self._add_host(h):
                h.log(f'added ({h.spec["host"]}, {h.procs} worker(s), mirror {h.rdir})')
                self._refresh()
                self.mu.notify_all()

    def log(self, msg):
        self.R.log(f'remote self-play {self.name}: {msg}' if not self.multi else f'remote self-play: {msg}')

    def _wake(self):
        with self.mu:
            self.mu.notify_all()

    def capacity(self):
        """Episodes outstanding on the remotes at most (co-training: the backpressure's share)."""
        return sum(h.procs * h.cap for h in self.hosts.values())

    def _sessions(self):
        """(mu held) Every host's sessions (not None)."""
        return [s for h in self.hosts.values() for s in h.sess if s is not None]

    def _inc(self, h, key, n=1):
        """(mu held) Counter `key` of the open phase, all hosts' and host `h`'s."""
        if self.cur is not None:
            self.cur[key] += n
        if h is not None and h.cur is not None:
            h.cur[key] += n

    # ---------------------------------------------------------------- the shared queue's model
    def batch_bound(self, who, device):
        """Whether consumer `who` ('local', or 'remote': a worker) inferring on `device` is batch-bound
        (selfplay_remote_batch; zero/workqueue.py). 'auto': a remote worker always (its driver batches its own
        games' leaves on its own machine: on the CPU too its rate grows with its in-flight until its cores are
        full - MTG Zero's pb3, whose Mac fell from 5.9k to 1.0k leaves/s as its caps fell from ~100 to ~10 a
        worker: docs/az.md 56.1), this machine's driver when it infers on CUDA / MPS."""
        if self.batch == 'auto':
            return who == 'remote' or str(device) in BATCH_DEVICES
        return self.batch in ('all', who)

    def local(self, lo, hi, device='cpu', slots=None):
        """The run's own driver as a consumer of the queue: its cap's bounds (a few games per group;
        its driver's slots, `slots` when `hi` holds a queue beyond them), its inference `device`
        (CUDA / MPS: batch-bound, with selfplay_remote_batch 'auto')."""
        with self.mu:
            self.shares.consumer('local', lo, hi, batch=self.batch_bound('local', device), slots=slots)
            self._refresh()

    def batch_note(self):
        """The log's note on the batch-bound consumers ('' if none)."""
        with self.mu:
            names = [n for n, c in self.shares.c.items() if c.get('batch')]
        if not names or self.shares.fb <= self.shares.f:
            return ''
        return (f'; batch-bound ({", ".join(names)}): its slots while its games take at most '
                f'{self.shares.fb:g} iterations')

    def restore(self, rates):
        """The consumers' rates from the run's last metrics row (a restart: the first caps follow
        them, not the slots). With one remote, a row of a list of hosts gives that remote's workers
        theirs ('<name>/w<k>' -> 'w<k>'; other hosts' are dropped); with a list, a row of one remote
        gives it its workers' ('w<k>' -> '<name>/w<k>', the setting's name), and a host not here yet
        gets its rates when it joins."""
        state = dict(rates or {})
        with self.mu:
            if not self.multi:
                h = next(iter(self.hosts.values()), None)
                pre = f'{h.name}/' if h is not None else None
                for n in [n for n in state if '/' in n]:
                    st = state.pop(n)
                    if pre and n.startswith(pre) and n[len(pre):] not in state:
                        state[n[len(pre):]] = st
                self.shares.restore(state)
            else:
                one = self.setting[0] if len(self.setting) == 1 else None
                mine = {n for h in self.hosts.values() for n in h.cnames()} | {'local'}
                keep = {}
                for n, st in state.items():
                    if n.startswith('_'):
                        keep[n] = st
                        continue
                    if one and '/' not in n and n != 'local':
                        n = f'{one}/{n}'
                    if n in mine:
                        keep[n] = st
                    elif isinstance(st, dict):
                        self.restored[n] = st
                self.shares.restore(keep)
            self._refresh()

    def local_cap(self):
        with self.mu:
            return self.capv.get('local', 1)

    def _units(self):
        """An iteration's units: a single-game run's games; a co-training run's matches (its events x
        their mean matches, once events have parked; None before: caps = the consumers' slots)."""
        if self.mode == 'selfplay':
            return int(self.R.cfg['games'])
        co = self.co
        if co is None or not self.events or not getattr(co, 'ev_total', 0):
            return None
        return max(1, round(self.events * co.ep_total / co.ev_total))

    def _refresh(self):
        """(mu held) Who takes work now, the caps, and the local driver's cap in the coordinator. A
        worker not measured yet gets its first rate from its status lines once it has run for
        `provisional_s` in a phase. selfplay_local 0: this machine takes work only while no remote
        worker does."""
        sh = self.shares
        taking = 0
        for h in self.hosts.values():
            for k in range(h.procs):
                s = h.sess[k]
                on = s is not None and s.alive() and s.hello is not None and not s.backing_off()
                sh.set_active(h.cname(k), on)
                taking += on
                st = s.status if s is not None else {}
                if st.get('phase') is not None and st.get('run_s', 0) >= self.provisional_s \
                        and sh.provisional(h.cname(k), st.get('leaves'), st['run_s']):
                    h.log(f'worker {k}: first measured at {st["leaves"] / st["run_s"]:.0f} leaves/s in '
                          f'{st["run_s"]:.0f}s of its phase')
        # (a farm pool takes work while its records arrive: farm_pool.Pool.live, docs/az.md 45)
        taking += sum(1 for p in self.pools.values() if p.live())
        if not self.local_play and 'local' in sh.c:
            off = taking > 0
            if off != self.local_off:
                self.local_off = off
                self.R.log(f'remote self-play: this machine takes no games now ({taking} remote worker(s) take the '
                           f'queue; selfplay_local 0)' if off else
                           'remote self-play: this machine plays again (no remote worker takes work; selfplay_local 0)')
            sh.set_active('local', not off)
        sh.units = self._units()
        self.capv = sh.caps()
        if self.co is not None and 'local' in self.capv:
            self.co.local_cap = self.capv['local']

    # ---------------------------------------------------------------- the main thread's API
    def began(self, it):
        """The remote's phase `it` has begun already (started early: right after checkpoint it - 1
        was written, while the run evaluated it)."""
        with self.mu:
            return self.want == it and self.accepting == it

    def begin(self, it, co=None):
        """Iteration `it`'s self-play starts: the remote's as soon as it can (never waited for).
        The run calls it as soon as checkpoint it - 1 is written (before its evaluation) and again
        when its own phase starts (then a no-op). Single-game: the iteration's quota opens; the hosts
        follow the selfplay_remotes file (docs/az.md 34)."""
        self._phase_spec(it)
        with self.mu:
            if self.fatal is not None:
                raise self.fatal
            if co is not None:
                self.co = co
            if self.want == it and self.accepting == it:
                self.cur['t_local'] = _now()           # this machine's phase starts now
                self._refresh()
                return
            self._membership(it)
            self.want = it
            self.accepting = it
            self.cur = {'it': it, 't0': _now(), 't_local': _now(), 'announced': 0, 'accepted': 0, 'rows': 0, 'bytes': 0,
                        'pending': 0, 'rejected': 0, 'quarantined': 0, 'failed': 0, 'fetch_s': 0.0, 'assigned': 0,
                        'matches': 0, 'dup': 0, 'requeued': 0, 'requeued_timeout': 0, 'requeued_backoff': 0, 'errors': 0,
                        'games': 0, 'lost': 0, 'stale': {}, 'capsum': {}, 'capmax': {}, 'capn': 0}
            for h in self.hosts.values():
                h.cur = _counters(it)
            for s in self._sessions():
                s.acc_ph = s.ship_ph = 0
                s.util = [0.0, 0]
            if self.mode == 'selfplay':
                self.q = {'it': it, 'need': int(self.R.cfg['games']), 'done': 0, 'by': {}, 'open': True}
            self._refresh()
            self.mu.notify_all()
            pools = list(self.pools.values())
        for p in pools:
            p.begin(it, self.specs.get(it))        # (checkpoint it - 1 published on the pool's thread)

    def _phase_spec(self, it):
        """Iteration `it`'s self-play spec (docs/az.md 52): the game package's phase spec (`Run.selfplay_spec`, the
        `selfplay_specs` hook, docs/az.md 40), asked once per iteration here, on the run's thread, and kept in
        `specs` - None for the run's own spec (then every message and definition is what it was)."""
        if self.mode != 'selfplay' or it in self.specs:
            return
        f = getattr(self.R, 'selfplay_spec', None)
        s = f(it) if f is not None else None
        with self.mu:
            self.specs[it] = None if s is None or s == self.R.cfg.get('spec') else s
            for k in [k for k in self.specs if k < it - 8]:
                del self.specs[k]

    def spec_of(self, it):
        """The spec iteration `it` plays (its phase spec, else the run's)."""
        s = self.specs.get(it)
        return s if s is not None else self.R.cfg['spec']

    # ---- single-game: the quota
    def need(self, it):
        """Games iteration `it` still needs (single-game)."""
        with self.mu:
            q = self.q
            return max(0, q['need'] - q['done']) if q is not None and q['it'] == it and q['open'] else 0

    def accept_local(self, it, n):
        """This machine finished `n` more games (oldest first): how many count for iteration `it`
        (the rest wait for the next one)."""
        with self.mu:
            a = self._take(it, 'local', n)
            self._close_if_met()
            return a

    def pool_iteration(self):
        """The iteration whose quota takes games now (single-game; None between phases or once it is met)."""
        with self.mu:
            q = self.q
            if q is None or not q['open'] or self.accepting != q['it']:
                return None
            return q['it']

    def accept_pool(self, it, who, n):
        """The farm pool `who` brings `n` more games (zero/farm_pool.py): how many count for iteration `it` (as a
        remote worker's: as many as the quota still needs). Takes mu: a pool calls it (and `pool_iteration`,
        `add_failures`) never holding its own `Pool.mu` - the lock order of zero/farm_pool.py (docs/az.md 55)."""
        with self.mu:
            a = self._take(it, who, n)
            self._close_if_met()
            return a

    def _take(self, it, who, n):
        """(mu held) Up to `n` games of `who` into iteration `it`'s quota."""
        q = self.q
        if n <= 0 or q is None or q['it'] != it or not q['open']:
            return 0
        a = min(n, q['need'] - q['done'])
        if a <= 0:
            return 0
        q['done'] += a
        q['by'][who] = q['by'].get(who, 0) + a
        return a

    def _close_if_met(self):
        """(mu held) The quota met: closed, the workers told to end their phase (after any `accept`
        sent for it: a worker takes its control lines in order)."""
        q = self.q
        if q is not None and q['open'] and q['done'] >= q['need']:
            self._close_quota()

    def _give_back(self, s, it, n):
        """(mu held) `n` games counted for worker `s` in iteration `it` will not arrive: the quota
        needs them again, while this machine still plays the phase (then reopened: the workers have
        ended theirs, this machine plays the rest). -> False if too late (the iteration is short)."""
        q = self.q
        if n <= 0 or q is None or q['it'] != it or self.want != it:
            return False
        q['done'] -= n
        q['by'][s.name] = q['by'].get(s.name, 0) - n
        if not q['open'] and q['done'] < q['need']:
            q['open'] = True
        self.mu.notify_all()
        return True

    def _end_msg(self, it):
        """A worker's `end` of phase `it`; with a boundary pause pending (<run>/PAUSE_NEXT, docs/az.md 56.3)
        `"linger": false`: the worker ends its phase instead of lingering - the run pauses after this iteration, so
        a lingering game would only be dropped (a worker of an older zero-core ignores the key and lingers)."""
        from .runctl import pause_next_requested
        msg = {'cmd': 'end', 'iter': it}
        if self.linger and pause_next_requested(self.R.run):
            msg['linger'] = False
        return msg

    def _close_quota(self):
        """(mu held) The quota is met: every worker in the phase ends it now (its later games wait)."""
        q = self.q
        q['open'] = False
        for s in self._sessions():
            if s.alive() and s.phase == q['it'] and s.end_sent != q['it']:
                s.send(self._end_msg(q['it']))
                s.end_sent = q['it']
        self.mu.notify_all()

    def _accept_remote(self, s):
        """(mu held) Worker `s`'s finished games, as many as the quota still needs."""
        q = self.q
        if q is None or s.phase != q['it'] or s.end_sent == q['it'] or not s.alive() or s.h.retired:
            return
        a = self._take(q['it'], s.name, s.fin - s.acc)
        if a:
            s.acc += a
            s.acc_ph += a
            s.send({'cmd': 'accept', 'iter': q['it'], 'n': a})
            self._close_if_met()

    def _record(self, out, ends, cur, late, late_prev, wait_s, lead_s, caps, held, outstanding):
        """`out` ({host, procs, workers, in_phase, ended}) completed into a phase's remote record (the
        metrics' `selfplay.remote`; with a list of hosts also each host's, `selfplay.remotes`) from its
        workers' end events and the phase's counters."""
        secs = max([e['seconds'] for e in ends], default=0.0)
        leaves = sum(e['leaves'] for e in ends)
        # single-game: the games whose samples arrived (accepted shards' games, and accepted games with
        # no samples - cut at max_steps - that are in no shard); co-training: the matches it played
        games = cur['games'] + sum(e.get('unshipped', 0) for e in ends) if self.mode == 'selfplay' \
            else sum(e['games'] for e in ends)
        out.update(games=games, games_played=sum(e['games'] for e in ends), samples=cur['rows'],
                   samples_played=sum(e['samples'] for e in ends),
                   shards=cur['accepted'], bytes=cur['bytes'], leaves=leaves,
                   leaves_per_s=round(sum(e['leaves'] / max(e['seconds'], 1e-9) for e in ends), 1),
                   leaves_per_running_s=round(sum(e['leaves'] / max(e['active_s'], 1e-9) for e in ends), 1),
                   seconds=round(secs, 1), running_s=round(max([e['active_s'] for e in ends], default=0.0), 1),
                   backoff_s=round(max([e['backoff_s'] for e in ends], default=0.0), 1),
                   in_flight=sum(e.get('in_flight', 0) for e in ends), late=late, late_prev=late_prev,
                   rejected=cur['rejected'], quarantined=cur['quarantined'], fetch_failed=cur['failed'],
                   fetch_s=round(cur['fetch_s'], 1), wait_s=wait_s, session_errors=cur['errors'],
                   lead_s=lead_s, caps=caps)
        if self.mode == 'selfplay':
            out.update(accepted=sum(e.get('accepted', 0) for e in ends), held=held, lost=cur['lost'])
            if any('league' in e for e in ends):       # the self-play league: its accepted games' (league.tally)
                from .league import merge
                lg = {}
                for e in ends:
                    lg = merge(lg, e.get('league'))
                out['league'] = lg
            if any('forks' in e for e in ends):        # branched games, archive starts: its accepted games' (forks.tally)
                from .forks import merge as fmerge
                fk = None
                for e in ends:
                    fk = fmerge(fk, e.get('forks'))
                out['forks'] = fk
            if any('resign' in e for e in ends):       # self-play resignation: its accepted games' (resign.tally)
                from .resign import merge as rmerge
                rs = None
                for e in ends:
                    rs = rmerge(rs, e.get('resign'))
                out['resign'] = rs
        if self.mode == 'matches':
            out.update(matches=cur['matches'], assigned=cur['assigned'], requeued=cur['requeued'],
                       requeued_timeout=cur['requeued_timeout'], requeued_backoff=cur['requeued_backoff'],
                       duplicates_dropped=cur['dup'], outstanding=outstanding)
        if any('shard_writer' in e for e in ends):  # shard_writer_thread (docs/az.md 31): the workers' summed
            ws = [e['shard_writer'] for e in ends if 'shard_writer' in e]
            out['shard_writer'] = dict({k: round(sum(w.get(k, 0) for w in ws), 3) for k in
                                        ('items', 'rows', 'waits', 'wait_s', 'close_s', 'writer_s', 'samples_s')},
                                       queue_peak_mb=max(w.get('queue_peak_mb', 0) for w in ws), workers=len(ws))
        if any(e.get('linger') for e in ends):
            out['linger'] = {'games': sum((e.get('linger') or {}).get('games', 0) for e in ends),
                             'seconds': round(max((e.get('linger') or {}).get('seconds', 0.0) for e in ends), 1)}
        return out

    def end(self, it, local=None, check=None):
        """Iteration `it`'s self-play ended here: the remote's phase ends too; waits for its last
        shards - every worker of the phase has sent its end (its shards announced) or is gone, and
        every announced shard is fetched (accepted, rejected, quarantined or failed) - with no time
        limit while the run goes on (docs/az.md 47.4: a bounded drain only after a stop request).
        Once STOP is there, at most `selfplay_remote_wait` s more: what is not back by then is dropped
        and the record says `cut`. `check`: called every poll (the run's pause check: PAUSE ends the
        wait at once - Paused, the iteration replayed). `local`: this machine's phase ({units, run_s,
        util}: the shared queue's measurement). -> the remote's share (metrics), with `queue`: the
        consumers' caps, rates and the remote rows' staleness; with a list of hosts also `remotes`,
        each host's share (docs/az.md 34)."""
        from .runctl import stop_requested
        t0 = _now()
        cut = False
        with self.mu:
            self.want = None
            if self.q is not None and self.q['it'] == it:
                self.q['open'] = False
            hosts = list(self.hosts.values())
            targets = [s for s in self._sessions() if s.alive() and s.phase == it]
            for s in targets:
                if s.end_sent != it:
                    s.send(self._end_msg(it))
                    s.end_sent = it
            deadline = None                        # (set once STOP is seen: then at most selfplay_remote_wait s)
            while True:
                done = all(it in s.ended or not s.alive() for s in targets) and self.cur['pending'] == 0
                if done:
                    break
                if check is not None:
                    check()
                if deadline is None and stop_requested(self.R.run):
                    deadline = _now() + self.wait_s
                    self.log(f'iteration {it}: STOP while the phase\'s last shards travel: waiting at most '
                             f'{self.wait_s:g}s more for them')
                if deadline is not None and _now() >= deadline:
                    cut = True
                    break
                self.mu.wait(0.25)
            self.accepting = None
            cur = dict(self.cur)
            ends = [s.ended.get(it) for s in targets]
            late = cur['announced'] - cur['accepted'] - cur['rejected'] - cur['quarantined'] - cur['failed']
            late_prev, self.late_reported = self.late_total - self.late_reported, self.late_total
            live = sum(1 for s in self._sessions() if s.alive())
            out = {'host': self.name if not self.multi else [h.name for h in hosts],
                   'procs': sum(h.procs for h in hosts), 'workers': live, 'in_phase': len(targets),
                   'ended': sum(1 for e in ends if e)}
            # the shared queue: each consumer's phase measured, the next caps
            ncap = max(1, cur['capn'])
            phase_caps = {n: round(v / ncap, 1) for n, v in cur['capsum'].items()}
            meas = {}
            for s in self._sessions():
                e = s.ended.get(it)
                if not e:
                    continue
                util = (s.util[0] / s.util[1]) if (self.mode == 'matches' and s.util[1]) else 1.0
                # its head start (single-game: its running time before this machine's phase began;
                # co-training: none - the matches come with the drafting)
                lead = max(0.0, cur['t_local'] - cur['t0'] - e.get('backoff_s', 0.0)) if self.mode == 'selfplay' \
                    else 0.0
                meas[s.name] = {'units': e.get('games', 0), 'run_s': e.get('active_s', 0.0), 'util': util, 'lead': lead,
                                'leaves': e.get('leaves')}
            # (selfplay_local 0: a phase this machine sat out measures nothing - its rate is kept)
            if local is not None and (self.local_play or phase_caps.get('local', 1) > 0):
                meas['local'] = {'units': local.get('units', 0), 'run_s': local.get('run_s', 0.0),
                                 'util': local.get('util'), 'leaves': local.get('leaves')}
            got = self.shares.observe_phase(meas)
            for n, m in meas.items():
                m['run_s'] = round(m['run_s'], 1)
                m['util'] = None if m.get('util') is None else round(m['util'], 3)
                m['rate_measured'] = None if got.get(n) is None else round(got[n], 4)
            self._refresh()
            rates = self.shares.rates()
            consumers = {}
            for n in self.shares.c:
                m = {k: v for k, v in meas.get(n, {}).items() if k not in ('leaves', 'lead')}
                consumers[n] = dict(m, cap=phase_caps.get(n), cap_max=cur['capmax'].get(n), cap_next=self.capv.get(n),
                                    rate=round(rates.get(n, 0.0), 4))
            quota = None
            if self.q is not None and self.q['it'] == it:
                quota = {'need': self.q['need'], 'accepted': self.q['done'], 'by': dict(self.q['by'])}
            held = sum(max(0, s.fin - s.acc) for s in self._sessions() if s.alive())
            qblock = {'units': self.shares.units, 'inflight': self.inflight, 'batch_inflight': self.shares.fb,
                      'consumers': consumers, 'rates': self.shares.state(), 'stale': dict(cur['stale']), 'quota': quota,
                      'held_remote': held}
            outstanding = sum(len(s.assigned) for s in self._sessions())
            per = []                               # a list of hosts: each host's share
            if self.multi:
                for h in hosts:
                    ht = [s for s in targets if s.h is h]
                    hc = h.cur if h.cur is not None and h.cur['it'] == it else _counters(it)
                    hlate = hc['announced'] - hc['accepted'] - hc['rejected'] - hc['quarantined'] - hc['failed']
                    hprev, h.late_reported = h.late_total - h.late_reported, h.late_total
                    hends = [s.ended.get(it) for s in ht]
                    hout = {'host': h.name, 'procs': h.procs, 'workers': len(h.live()), 'in_phase': len(ht),
                            'ended': sum(1 for e in hends if e)}
                    per.append((h.name, hout, [e for e in hends if e], dict(hc), hlate, hprev,
                                {n: phase_caps[n] for n in h.cnames() if n in phase_caps},
                                sum(max(0, s.fin - s.acc) for s in h.live()),
                                sum(len(s.assigned) for s in h.sess if s is not None)))
        ends = [e for e in ends if e]
        wait_s = round(_now() - t0, 2)
        lead_s = round(cur['t_local'] - cur['t0'], 1)
        out = self._record(out, ends, cur, late, late_prev, wait_s, lead_s, phase_caps, qblock['held_remote'], outstanding)
        if self.multi:
            out['remotes'] = {name: self._record(hout, hends, hc, hlate, hprev, wait_s, lead_s, hcaps, hheld, hout_n)
                              for name, hout, hends, hc, hlate, hprev, hcaps, hheld, hout_n in per}
        if self.pools:
            # the farm pools' share (docs/az.md 45): closed with what they accepted - the run never waits for them
            # (outside mu: end_phase takes Pool.dmu, which a draining pool holds while it calls accept_pool)
            pls = {p.name: p.end_phase(it) for p in list(self.pools.values())}
            out['pools'] = {n: {k: v for k, v in r.items() if k not in ('stale', 'forks')} for n, r in pls.items()}
            if any(r.get('forks') for r in pls.values()):
                # (branched games the pools accepted: into the iteration's forks tally with the remotes', docs/az.md 72.7)
                from .forks import merge as fmerge
                fk = out.get('forks')
                for r in pls.values():
                    fk = fmerge(fk, r.get('forks'))
                out['forks'] = fk
            out['games'] = out.get('games', 0) + sum(r['games'] for r in pls.values())
            out['samples'] = out.get('samples', 0) + sum(r['samples'] for r in pls.values())
            qblock['stale'] = merge_hist(qblock['stale'], *[r['stale'] for r in pls.values()])
        out['queue'] = qblock
        if cut:
            out['cut'] = True                      # (STOP: the phase ended with shards still out, docs/az.md 47.4)
        if self.fatal is not None:
            raise self.fatal
        return out

    def _progress(self, sess, host, caps, cur, by):
        """The progress record of the sessions `sess` (all hosts' or one host's)."""
        live = [s for s in sess if s is not None and s.alive()]
        st = [s.status for s in live if s.status]
        back = any(x.get('backoff') for x in st)
        bg = any(x.get('background') for x in st)
        state = ('background' if bg else 'backing off' if back else 'playing') if any(x.get('phase') for x in st) \
            else ('idle' if live else ('connecting' if any(s is not None for s in sess) else 'offline'))
        out = {'host': host, 'workers': len(live), 'state': state,
               'games': sum(x.get('games', 0) for x in st), 'in_flight': sum(x.get('in_flight', 0) for x in st),
               'samples': cur['rows'] if cur else 0, 'shards': cur['accepted'] if cur else 0, 'caps': caps}
        if self.mode == 'selfplay' and self.q is not None:
            out['games'] = sum(v for k, v in self.q['by'].items() if by(k))
            out['quota'] = {'need': self.q['need'], 'accepted': self.q['done'], 'open': self.q['open']}
            out['held'] = sum(max(0, s.fin - s.acc) for s in live)
        if self.mode == 'matches':
            out['outstanding'] = sum(len(s.assigned) for s in sess if s is not None)
            out['matches'] = cur['matches'] if cur else 0
        return out

    def progress(self):
        """The remote's state for progress.json (with a list of hosts also `remotes`: each host's)."""
        with self.mu:
            out = self._progress(self._sessions(), self.name if not self.multi else list(self.hosts),
                                 dict(self.capv), self.cur, lambda k: k != 'local')
            if self.multi:
                rems = {}
                for h in self.hosts.values():
                    mine = set(h.cnames())
                    r = self._progress(h.sess, h.name, {n: v for n, v in self.capv.items() if n in mine},
                                       h.cur, lambda k, mine=mine: k in mine)
                    r.pop('quota', None)
                    rems[h.name] = r
                out['remotes'] = rems
            pools = list(self.pools.values())
        if pools:
            # (after mu: a pool's lock is taken outside RemotePlay.mu where it can be - lock order, zero/farm_pool.py)
            out['pools'] = {p.name: p.progress() for p in pools}
        return out

    def close(self):
        """The run is ending (STOP, PAUSE, an error, the last iteration): the workers quit (twice
        is harmless)."""
        with self.mu:
            if self.closed:
                return
            self.closed = True
            self.want = None
            self.accepting = None
            if self.q is not None:
                self.q['open'] = False
            sess = self._sessions()
            fths = list(self.fths)
            pools = list(self.pools.values())
            self.mu.notify_all()
        for p in pools:
            p.close()
        ths = [threading.Thread(target=s.close, daemon=True) for s in sess]
        for th in ths:
            th.start()
        for th in ths:
            th.join(15)
        for _ in fths:
            self.fq.put(None)

    # ---------------------------------------------------------------- events (reader threads)
    def _event(self, s, ev):
        kind = ev.get('ev')
        rows = None
        h = s.h
        if kind == 'records':
            # game_records (docs/az.md 59): a worker's accepted games, written outside mu (the writer's lock is innermost)
            gr = self.R.gamerecs() if hasattr(self.R, 'gamerecs') else None
            if gr is not None:
                specs = ev.get('specs') or {}
                # (the engine that played them: the worker's build, docs/az.md 59.4; a worker before it sends none)
                gr.add(ev.get('iter'), s.name, [(r, specs[r['spec']]) for r in ev.get('recs') or []],
                       build=ev.get('build') or {'remote': s.name, 'engine': None})
            return
        with self.mu:
            if kind == 'hello':
                s.hello = ev
                h.streak = 0
                if self.R.league is not None and self.mode == 'selfplay' and not ev.get('league'):
                    # a checkout without the self-play league would play mirror games and record both
                    # seats of the league's games: never used (zero/league.py)
                    s.no_league = True
                lg = self.R.league
                if lg is not None and self.mode == 'selfplay' and lg.fixed and ev.get('league_fixed') != lg.fixed_sha:
                    # the league's fixed opponents (docs/az.md 14.7): a checkout without them (it would
                    # read the slots as past checkpoints) or a mirror holding other files than the
                    # run's copies would play another opponent: never used
                    s.bad_fixed = ev.get('league_fixed')
                want_b = _belief_of(self.R.cfg)
                if want_b and ev.get('belief') != want_b:
                    # a checkout without the root's belief (or reading the settings otherwise) would deal
                    # its worlds uniformly in silence: never used (docs/az.md 18.5)
                    s.no_belief = ev.get('belief')
                want_f = _forks_of(getattr(self.R, 'forks', None)) if self.mode == 'selfplay' else ''
                if want_f and ev.get('forks') != want_f:
                    # a checkout without branched games / archive starts (or with another archive) would
                    # play its games without them in silence: never used (docs/az.md 24)
                    s.no_forks = ev.get('forks')
                want_r = _resign_of(self.R.cfg) if self.mode == 'selfplay' else ''
                if want_r and ev.get('resign') != want_r:
                    # a checkout without self-play resignation (or with other settings) would play its games out
                    # in silence: never used (docs/az.md 27)
                    s.no_resign = ev.get('resign')
                want_m = _merge_of(self.R.cfg) if self.mode == 'selfplay' else ''
                if want_m and ev.get('merge') != want_m:
                    # a checkout without self-play information-set merging would search unmerged in silence:
                    # never used (docs/az.md 30)
                    s.no_merge = ev.get('merge')
                if _rows_of(getattr(self.R, 'info', None)) and 'tails' not in (ev.get('caps') or []):
                    # a checkout without variable-length rows would drop the game's tails / overrides, or refuse
                    # mid-phase: never used (R13, docs/az.md 43.4)
                    s.no_tails = True
                want_u = _budget_of(self.R.cfg) if self.mode == 'selfplay' else ''
                if want_u and ev.get('budget') != want_u:
                    # a checkout without the playout cap's rule (or with other settings) would draw its full searches
                    # by the coin in silence: never used (docs/az.md 60)
                    s.no_budget = ev.get('budget')
                want_q = _value_q_of(self.R.cfg) if self.mode == 'selfplay' else ''
                if want_q and ev.get('value_q') != want_q:
                    # a checkout without outcome-weighted value targets would record those rows with the plain
                    # targets in silence: never used (docs/az.md 89)
                    s.no_value_q = ev.get('value_q')
                want_f = _full_tags_of(self.R.cfg) if self.mode == 'selfplay' else ''
                if want_f and ev.get('full_tags') != want_f:
                    # a checkout without full searches at chosen classes would draw those decisions' budgets by the
                    # coin in silence: never used (docs/az.md 91)
                    s.no_full_tags = ev.get('full_tags')
                want_e = _escalate_of(self.R.cfg) if self.mode == 'selfplay' else ''
                if want_e and ev.get('escalate') != want_e:
                    # a checkout without the escalation trigger would keep every fast search in silence: never used
                    # (docs/az.md 92)
                    s.no_escalate = ev.get('escalate')
                want_v = _value_choice_of(self.R.cfg) if self.mode == 'selfplay' else ''
                if want_v and ev.get('value_choice') != want_v:
                    # a checkout without value choices would search them as any decision, recorded, in silence:
                    # never used (docs/az.md 39)
                    s.no_value_choice = ev.get('value_choice')
                want_e = _episodes_of(self.R.cfg) if self.mode == 'selfplay' else ''
                if want_e and ev.get('episodes') != want_e:
                    # a checkout without chained episodes would play a whole contest as one episode, its rows
                    # labelled with the contest's result, in silence: never used (docs/az.md 42)
                    s.no_episodes = ev.get('episodes')
                if self.R.cfg.get('game_records') and self.mode == 'selfplay' and not ev.get('records'):
                    # a checkout without game records plays on (records only observe): its accepted games are the
                    # records' DONE.json `missing` (docs/az.md 59)
                    h.log(f'worker {s.k}: this checkout sends no game records: its games are not recorded')
                if h.fails or s.k == 0:
                    h.log(f'worker {s.k} up (pid {ev.get("pid")} on {ev.get("host")}, mirror {h.rdir})')
            elif kind == 'status':
                s.status = ev
                if ev.get('backoff'):
                    if s.bo_since is None:
                        s.bo_since = _now()
                else:
                    s.bo_since = None
                    s.gave_back = False
            elif kind == 'fin':                        # single-game: games finished there, held until accepted
                s.fin += int(ev.get('n', 0))
                self._accept_remote(s)
            elif kind == 'unaccepted':                 # an accept it could not take (should not happen)
                n = int(ev.get('n', 0))
                s.acc -= n
                s.acc_ph -= n
                self._give_back(s, ev.get('iter'), n)
            elif kind == 'shard':
                if self.cur is not None and ev.get('iter') == self.accepting == self.cur['it'] and not h.retired:
                    self._inc(h, 'pending')
                    self._inc(h, 'announced')
                    s.ship_ph += int(ev.get('games', 0))
                    self.fq.put((s, ev))
                else:
                    self.late_total += 1               # its phase is over: dropped
                    h.late_total += 1
                    s.send({'cmd': 'fetched', 'path': ev.get('path')})
                    h.log(f'worker {s.k}: shard {os.path.basename(str(ev.get("path")))} of iteration '
                          f'{ev.get("iter")} came after its phase closed: dropped')
            elif kind == 'row':
                rows = [ev['row']]
                s.assigned.pop(ev['row'].get('tag'), None)
            elif kind == 'failure':                    # a game the worker dropped after a panic (docs/search.md 2.19)
                f = dict(ev.get('failure') or {})
                for k in ('engine_commit', 'build'):
                    if ev.get(k):
                        f[k] = ev[k]
                self.failures.append((f, h.name))
            elif kind == 'end':
                s.ended[ev['iter']] = ev
            elif kind == 'error':
                s.error = ev
            self.mu.notify_all()
        if rows is not None and self.co is not None:
            co = self.co
            try:
                n = co.collect_rows(rows)
            except BaseException as e:                 # noqa: BLE001 - raised on the main thread
                co.error = e
                with co.cv:
                    co.cv.notify_all()
                return
            with self.mu:
                if self.cur is not None:
                    self._inc(h, 'matches', n)
                    self._inc(h, 'dup', len(rows) - n)

    # ---------------------------------------------------------------- the manager thread
    def _loop(self):
        last_err = 0.0
        while True:
            with self.mu:
                if self.closed:
                    return
                want = self.want
            try:
                self._tick(want)
            except Exception as e:                     # noqa: BLE001 - logged, retried
                if _now() - last_err > 60:
                    last_err = _now()
                    self.log(f'{type(e).__name__}: {str(e)[-400:]}')
            with self.mu:
                if self.closed:
                    return
                self.mu.wait(0.25)

    def _tick(self, want):
        now = _now()
        with self.mu:
            self._refresh()
            if self.cur is not None and want is not None and self.cur['it'] == want:
                self.cur['capn'] += 1
                for n, v in self.capv.items():
                    self.cur['capsum'][n] = self.cur['capsum'].get(n, 0) + v
                    self.cur['capmax'][n] = max(self.cur['capmax'].get(n, 0), v)
            hosts = [h for h in self.hosts.values() if h.th is None]   # (a list's hosts: their own threads)
        for h in hosts:
            for k in range(h.procs):
                if not h.retired:
                    self._tick_worker(h, k, want, now)

    def _host_loop(self, h):
        """A list of hosts: host `h`'s workers ticked on its own thread (the shared manager computes the
        caps) until the run closes or the host leaves."""
        last_err = 0.0
        while True:
            with self.mu:
                if self.closed or h.retired:
                    return
                want = self.want
            now = _now()
            try:
                for k in range(h.procs):
                    if not h.retired:
                        self._tick_worker(h, k, want, now)
            except Exception as e:                     # noqa: BLE001 - logged, retried
                if _now() - last_err > 60:
                    last_err = _now()
                    h.log(f'{type(e).__name__}: {str(e)[-400:]}')
            with self.mu:
                if self.closed or h.retired:
                    return
                self.mu.wait(0.25)

    def _tick_worker(self, h, k, want, now):
        s = h.sess[k]
        if s is not None and not s.alive() and not s.handled:
            self._lost(s)
            s = None
        if s is None:
            if want is not None and now >= h.next_try[k]:
                try:
                    self._start(h, k)
                except Exception as e:                 # noqa: BLE001 - logged, retried
                    with self.mu:
                        h.fails += 1
                        h.next_try[k] = now + self.retry_s
                        if self.cur is not None:
                            self._inc(h, 'errors')
                    h.fail_log(f'worker {k} not started: {type(e).__name__}: {str(e)[-300:]}; retry in '
                               f'{self.retry_s:.0f}s')
            return
        if now - s.last > STALL_S:
            h.log(f'worker {k} silent for {now - s.last:.0f}s: killed')
            s.kill()
            return
        if getattr(s, 'no_league', False):
            h.next_try[k] = now + max(self.retry_s, 600.0)
            h.fail_log(f'worker {k} REFUSED: its checkout has no self-play league (the run plays one, '
                       f'selfplay_league {self.R.cfg["selfplay_league"]}); killed, retried in 10 minutes')
            s.kill()
            return
        if hasattr(s, 'bad_fixed'):
            h.next_try[k] = now + max(self.retry_s, 600.0)
            h.mirror_ready = False                 # (the next session ships the run's copies again)
            h.fail_log(f"worker {k} REFUSED: its fixed league opponents are {s.bad_fixed!r}, the run's "
                       f'{self.R.league.fixed_sha!r} (label: sha256; an older checkout has none, a mirror without '
                       f"the run's copy None: docs/az.md 14.7); killed, retried in 10 minutes")
            s.kill()
            return
        if hasattr(s, 'no_forks'):
            h.next_try[k] = now + max(self.retry_s, 600.0)
            h.fail_log(f'worker {k} REFUSED: its checkout plays branched games / archive starts as '
                       f'{s.no_forks!r}, the run as {_forks_of(self.R.forks)!r} (an older checkout has none: '
                       f'docs/az.md 24); killed, retried in 10 minutes')
            s.kill()
            return
        if hasattr(s, 'no_resign'):
            h.next_try[k] = now + max(self.retry_s, 600.0)
            h.fail_log(f'worker {k} REFUSED: its checkout plays self-play resignation as {s.no_resign!r}, the run '
                       f'as {_resign_of(self.R.cfg)!r} (an older checkout has none: docs/az.md 27); killed, '
                       f'retried in 10 minutes')
            s.kill()
            return
        if hasattr(s, 'no_merge'):
            h.next_try[k] = now + max(self.retry_s, 600.0)
            h.fail_log(f'worker {k} REFUSED: its checkout plays self-play information-set merging as '
                       f'{s.no_merge!r}, the run as {_merge_of(self.R.cfg)!r} (an older checkout has none: '
                       f'docs/az.md 30); killed, retried in 10 minutes')
            s.kill()
            return
        if hasattr(s, 'no_episodes'):
            h.next_try[k] = now + max(self.retry_s, 600.0)
            h.fail_log(f'worker {k} REFUSED: its checkout plays the episodes of the run\'s spec as {s.no_episodes!r}, the '
                       f'run as {_episodes_of(self.R.cfg)!r} (an older checkout plays a whole contest as one episode: '
                       f'docs/az.md 42); killed, retried in 10 minutes')
            s.kill()
            return
        if hasattr(s, 'no_budget'):
            h.next_try[k] = now + max(self.retry_s, 600.0)
            h.fail_log(f'worker {k} REFUSED: its checkout draws the full searches of its playout cap as {s.no_budget!r}, the '
                       f'run as {_budget_of(self.R.cfg)!r} (an older checkout by the coin: docs/az.md 60); killed, '
                       f'retried in 10 minutes')
            s.kill()
            return
        if hasattr(s, 'no_value_q'):
            h.next_try[k] = now + max(self.retry_s, 600.0)
            h.fail_log(f'worker {k} REFUSED: its checkout records the value targets of the run\'s value_q_tags as '
                       f'{s.no_value_q!r}, the run as {_value_q_of(self.R.cfg)!r} (an older checkout has none: docs/az.md '
                       f'98); killed, retried in 10 minutes')
            s.kill()
            return
        if hasattr(s, 'no_full_tags'):
            h.next_try[k] = now + max(self.retry_s, 600.0)
            h.fail_log(f'worker {k} REFUSED: its checkout plays the full searches of the run\'s selfplay_full_tags as '
                       f'{s.no_full_tags!r}, the run as {_full_tags_of(self.R.cfg)!r} (an older checkout has none: docs/az.md '
                       f'91); killed, retried in 10 minutes')
            s.kill()
            return
        if hasattr(s, 'no_escalate'):
            h.next_try[k] = now + max(self.retry_s, 600.0)
            h.fail_log(f'worker {k} REFUSED: its checkout plays the run\'s escalation trigger as {s.no_escalate!r}, the '
                       f'run as {_escalate_of(self.R.cfg)!r} (an older checkout has none: docs/az.md 92); killed, '
                       f'retried in 10 minutes')
            s.kill()
            return
        if hasattr(s, 'no_value_choice'):
            h.next_try[k] = now + max(self.retry_s, 600.0)
            h.fail_log(f'worker {k} REFUSED: its checkout plays self-play value choices as {s.no_value_choice!r}, the '
                       f'run as {_value_choice_of(self.R.cfg)!r} (an older checkout has none: docs/az.md 39); killed, '
                       f'retried in 10 minutes')
            s.kill()
            return
        if getattr(s, 'no_tails', False):
            h.next_try[k] = now + max(self.retry_s, 600.0)
            h.fail_log(f'worker {k} REFUSED: its checkout reports no capability \'tails\' and the run\'s game has '
                       f'variable-length rows (tail segments / pointer overrides: an older checkout would drop them; R13, '
                       f'docs/az.md 43.4); killed, retried in 10 minutes')
            s.kill()
            return
        if hasattr(s, 'no_belief'):
            h.next_try[k] = now + max(self.retry_s, 600.0)
            h.fail_log(f'worker {k} REFUSED: its checkout plays the root belief as {s.no_belief!r}, the run as '
                       f'{_belief_of(self.R.cfg)!r} (an older checkout has none: docs/az.md 18.5); killed, retried '
                       f'in 10 minutes')
            s.kill()
            return
        if now - s.pinged > PING_S:
            s.pinged = now
            s.send({'cmd': 'ping'})
        if s.hello is not None and self.mode == 'selfplay':
            with self.mu:
                cap = self.capv.get(s.name, 0)
                if cap != s.sent_cap:
                    s.send({'cmd': 'cap', 'n': cap})
                    s.sent_cap = cap
        go = want is not None and s.hello is not None and s.phase != want
        if go and self.mode == 'selfplay':
            with self.mu:                              # the quota met already: nothing to play for
                go = self.q is not None and self.q['it'] == want and self.q['open']
        if go and self._ship_model(h, want):
            with self.mu:
                if self.want == want and s.alive() and not h.retired:
                    msg = {'cmd': 'phase', 'iter': want, 'model': f'models/iter_{want - 1:04d}.pt'}
                    if self.specs.get(want) is not None:
                        msg['spec'] = self.specs[want]     # (the phase's spec of the package's, docs/az.md 52)
                    if self.R.league is not None and self.mode == 'selfplay':
                        msg['league'] = self.R.league.files(want)   # {key: models/iter_j.pt} (shipped)
                    s.send(msg)
                    s.phase = want
                    s.acc_ph = s.ship_ph = 0
                    if self.mode == 'selfplay':
                        self._accept_remote(s)         # the games it held from the last phase count first
        if self.mode == 'matches':
            self._giveback(s)
            self._timeouts(s)
            if want is not None and s.phase == want:
                self._assign(s)
                with self.mu:
                    cap = self.capv.get(s.name, 0)
                    if cap > 0 and not s.backing_off():
                        s.util[0] += min(1.0, len(s.assigned) / cap)
                        s.util[1] += 1

    def _prepare_mirror(self, h):
        if h.mirror_ready:
            return
        h.t.mkdirs(h.rdir + '/models', h.rdir + '/data')
        cfg = dict(self.R.cfg, **h.overrides)
        cfg.update(eval_remote='', selfplay_remote='', resolver='', resolver_cfg={}, resolver_init='')
        fk = getattr(self.R, 'forks', None)
        if self.mode == 'selfplay' and fk is not None and fk.archive:
            # the archive starts' file (zero/forks.py) into the mirror: the workers read it there
            from .forks import MIRROR_NAME
            h.t.put(fk.archive['path'], h.rdir + '/' + MIRROR_NAME)
            cfg['selfplay_archive'] = MIRROR_NAME
        if 'shard_rows' not in h.overrides:
            cfg['shard_rows'] = min(int(cfg['shard_rows']), SHARD_ROWS)
        try:
            test = json.loads(os.environ.get('ZERO_RSP_TEST') or '{}')
        except ValueError:
            test = {}
        spj = {'mode': self.mode, 'locks': h.locks, 'nice': h.nice, 'backoff': h.backoff, 'run_id': self.run_id,
               'workdir': h.workdir, 'mirror': self.mirror, 'watchdog_s': WATCHDOG_S, 'linger': self.linger,
               'test': test}
        if h.salt:                                 # a list of hosts (docs/az.md 34): its name, its seeds' salt
            spj.update(remote=h.name, seed_salt=h.salt)
        for name, obj in (('config.json', cfg), ('selfplay.json', spj)):
            tmp = os.path.join(self.R.run, f'.remote_selfplay_{h.tag + "_" if h.tag else ""}{name}')
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(obj, f, indent=1)
            h.t.put(tmp, h.rdir + '/' + name)
            try:
                os.remove(tmp)
            except OSError:
                pass
        if self.R.league is not None and self.mode == 'selfplay' and self.R.league.fixed:
            # the league's fixed opponents (docs/az.md 14.7): the run's copies, before any worker starts
            # (its hello announces their sha256)
            from .league import FIXED_DIR, fixed_path
            h.t.mkdirs(h.rdir + '/' + FIXED_DIR)
            for label in self.R.league.fixed_sha:
                h.t.put(fixed_path(self.R.run, label), f'{h.rdir}/{FIXED_DIR}/{label}.pt')
        h.mirror_ready = True

    def _start(self, h, k):
        self._prepare_mirror(h)
        s = Session(h, k)
        s.start()
        with self.mu:
            if not h.retired:
                h.sess[k] = s
                return
            s.handled = True                       # unlisted meanwhile: it quits at once
        threading.Thread(target=s.close, daemon=True).start()

    def _ship_model(self, h, want):
        """Checkpoint want - 1 into host `h`'s mirror (once per phase); with the self-play league
        (zero/league.py) also the past checkpoints of the phase's slots (every phase: a worker deletes
        the checkpoints older than its phase - 3 that its phase does not name)."""
        from .run import model_path
        if h.model_shipped == want - 1:
            return True
        if _now() < h.ship_retry:
            return False
        names = [want - 1]
        if self.R.league is not None and self.mode == 'selfplay':
            # (past checkpoints of the run; fixed opponents went into the mirror with its config)
            names += sorted({j for j in self.R.league.plan(want)['slots'] if not isinstance(j, str)} - {want - 1})
        for j in names:
            try:
                h.t.put(model_path(self.R.run, j), f'{h.rdir}/models/iter_{j:04d}.pt')
            except Exception as e:                     # noqa: BLE001 - retried
                h.ship_retry = _now() + 30
                h.log(f'checkpoint {j} not shipped: {type(e).__name__}: {str(e)[-300:]}; retry in 30s')
                return False
        h.model_shipped = want - 1
        return True

    def _lost(self, s):
        """Session `s` ended (its pipes are closed: every row it sent was taken)."""
        h = s.h
        s.handled = True
        rc = None
        if s.proc is not None:
            try:
                rc = s.proc.wait(timeout=5)            # its stdout closed: the exit code follows
            except subprocess.TimeoutExpired:
                s.kill()
                rc = s.proc.poll()
        why = (s.error or {}).get('msg') or s.tail()
        lived = _now() - s.started
        requeue = []
        lost = 0
        with self.mu:
            if h.sess[s.k] is s:
                h.sess[s.k] = None
            if not self.closed:
                h.fails += 1
                h.next_try[s.k] = _now() + (0.0 if lived > 120 and not s.error else self.retry_s)
                if self.cur is not None:
                    self._inc(h, 'errors')
            requeue = [(tag, spec) for tag, (_t, spec) in s.assigned.items()]
            s.assigned.clear()
            # single-game: games it had accepted whose samples never reached a shard are not this
            # iteration's after all - the quota needs them again (while this machine still plays)
            q = self.q
            if q is not None and s.phase == q['it']:
                lost = max(0, s.acc_ph - s.ship_ph)
                if lost and self._give_back(s, q['it'], lost):
                    self._inc(h, 'lost', lost)
            # the next session starts from a mirror prepared again (it may be what failed: removed,
            # half-written) and gets its checkpoint again (6 MB)
            h.mirror_ready = False
            h.model_shipped = None
            self._refresh()
        if requeue and self.co is not None:
            self.co.requeue(requeue)
            with self.mu:
                if self.cur is not None:
                    self._inc(h, 'requeued', len(requeue))
        if self.closed:
            return
        err = s.error or {}
        tail = ((f'; {len(requeue)} episodes requeued here' if requeue else '')
                + (f'; {lost} accepted games lost with it (the quota needs them again)' if lost else '')
                + f'; restart in {max(0.0, h.next_try[s.k] - _now()):.0f}s')
        if err.get('kind') == 'encoding':
            # the worker's build refused the run's checkpoint: a network of another encoding than its
            # checkout's (docs/az.md 10.4) - this machine plays on alone; in full the first times,
            # then every 10 minutes (the worker said hello first: fail_log's streak restarts)
            h.refusals += 1
            if h.refusals <= 3 or _now() - h.t_refused > 600:
                h.t_refused = _now()
                h.log(f"worker {s.k} REFUSED the run's checkpoint (its checkout {h.spec.get('repo')} on "
                      f"{h.spec.get('host')} is not the run's encoding?): {why}{tail}"
                      + (f' ({h.refusals} refusals; logged every 10 minutes now)' if h.refusals > 3 else ''))
            return
        h.fail_log(f'worker {s.k} ended (exit {rc}, after {lived:.0f}s): {str(why)[-500:]}' + tail)
        if err.get('kind') == 'nonfinite':
            self._quarantine_remote(h, err)

    def _quarantine_remote(self, h, err):
        """The worker's own write check found a non-finite shard (its bad copy in the mirror's
        debug/): fetch it into <run>/debug/ and fail the run (as a local bad shard does)."""
        from .finite import NonFinite
        dst = None
        bad = err.get('bad')
        if bad:
            os.makedirs(self.R.debug_dir(), exist_ok=True)
            dst = os.path.join(self.R.debug_dir(), 'remote_' + (f'{h.tag}-' if h.tag else '') + os.path.basename(bad))
            try:
                if not h.t.get(bad, dst):
                    dst = None
            except Exception:                          # noqa: BLE001
                dst = None
        with self.mu:
            self.fatal = NonFinite(f'remote self-play ({h.name}): {err.get("msg", "")[-1500:]}'
                                   + (f' (quarantined here as {dst})' if dst else ''))
            self.mu.notify_all()

    # ---------------------------------------------------------------- co-training
    def _assign(self, s):
        co = self.co
        if co is None or s.hello is None:
            return
        with self.mu:
            cap = self.capv.get(s.name, 0)
        room = cap - len(s.assigned)
        if room <= 0:
            return
        # (an episode requeued away from this worker - overdue there, or given back - never goes back to it: in the
        # tick that requeued it its room is free again, and it would play it twice, docs/az.md 47.5)
        with self.mu:
            skip = frozenset(s.gave)
        items = co.take_for_remote(room, skip)
        if not items:
            return
        act = float(s.status.get('active_s', 0.0))
        with self.mu:
            for tag, spec in items:
                s.assigned[tag] = (act, spec)
                s.send({'cmd': 'enqueue', 'tag': tag, 'spec': spec})
            if self.cur is not None:
                self._inc(s.h, 'assigned', len(items))

    def _giveback(self, s):
        """A worker backing off for `selfplay_remote_giveback` s gives its outstanding episodes back
        (requeued here; whichever copy finishes second is dropped)."""
        if self.co is None or s.bo_since is None or s.gave_back or _now() - s.bo_since < self.giveback_s:
            return
        with self.mu:
            back = [(tag, spec) for tag, (_t, spec) in s.assigned.items()]
            s.assigned.clear()
            s.gave.update(tag for tag, _ in back)
            s.gave_back = True
        if back:
            self.co.requeue(back)
            with self.mu:
                if self.cur is not None:
                    self._inc(s.h, 'requeued_backoff', len(back))
            s.h.log(f'worker {s.k}: backing off for {_now() - s.bo_since:.0f}s ({s.status.get("backoff")}): its '
                    f'{len(back)} outstanding episodes requeued here (a second result is dropped)')

    def overdue_s(self, s):
        """How long (its running time) an episode may stay outstanding on worker `s`: at most
        `selfplay_remote_timeout`; with `selfplay_remote_overdue` k, k x its expected latency (its cap
        over its measured throughput), never less than OVERDUE_MIN_S."""
        lim = self.timeout_s
        with self.mu:
            c = self.shares.c.get(s.name)
            cap = self.capv.get(s.name, 0)
        if self.overdue > 0 and c is not None and c['rate'] and cap > 0:
            lim = min(lim, max(self.overdue_min, self.overdue * cap / c['rate']))
        return lim

    def _timeouts(self, s):
        if self.co is None or 'active_s' not in s.status:
            return
        act = float(s.status['active_s'])
        lim = self.overdue_s(s)
        with self.mu:
            late = [(tag, spec) for tag, (t, spec) in s.assigned.items() if act - t > lim]
            for tag, _ in late:
                del s.assigned[tag]
                s.gave.add(tag)
        if late:
            self.co.requeue(late)
            with self.mu:
                if self.cur is not None:
                    self._inc(s.h, 'requeued_timeout', len(late))
            s.h.log(f'worker {s.k}: {len(late)} episodes not finished within {lim:g}s of its running '
                    f'time: requeued here (a second result is dropped)')

    # ---------------------------------------------------------------- shards (the fetch thread)
    def _fetcher(self):
        while True:
            item = self.fq.get()
            if item is None:
                return
            s, ev = item
            h = s.h
            it = ev['iter']
            # (a list of hosts: the local name starts with the host's tag - two hosts' workers K never
            # write the same name into data/iter_i/)
            name = (f'{h.tag}-' if h.tag else '') + os.path.basename(ev['path'])
            d = os.path.join(self.R.run, 'data', f'iter_{it:04d}')
            final = os.path.join(d, name)
            tmp = final[:-len('.npz')] + '.tmp.npz'   # never a loadable shard name (data.shard_paths)
            t0 = _now()
            res, rows, net = 'failed', 0, None
            try:
                with self.mu:
                    go = self.accepting == it
                if go:
                    os.makedirs(d, exist_ok=True)
                    if not h.t.get(ev['path'], tmp):
                        raise RuntimeError(f'copy of {ev["path"]} failed')
                    res, rows, net = self._check(h, tmp, it, name)
                    if res == 'ok':
                        with self.mu:
                            if self.accepting == it:
                                os.replace(tmp, final)
                                res = 'accepted'
                            else:
                                res = 'late'
                else:
                    res = 'late'
            except Exception as e:                     # noqa: BLE001 - the shard is lost, the run goes on
                h.log(f'shard {name} of iteration {it} not fetched: {type(e).__name__}: {str(e)[-300:]}')
            finally:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            s.send({'cmd': 'fetched', 'path': ev['path']})
            with self.mu:
                for c in (self.cur, h.cur):
                    if c is not None and c['it'] == it:
                        c['pending'] -= 1
                        c['fetch_s'] += _now() - t0
                        if res == 'accepted':
                            c['accepted'] += 1
                            c['rows'] += rows
                            c['bytes'] += int(ev.get('bytes', 0))
                            c['games'] += int(ev.get('games', 0))
                            lag_hist(net, it, c['stale'])
                        elif res in ('rejected', 'quarantined'):
                            c[res] += 1
                        elif res == 'failed':
                            c['failed'] += 1
                self.mu.notify_all()

    def _check(self, h, path, it, name):
        """A fetched shard -> ('ok', rows, net) | ('rejected', 0, None) (another game's or encoder's:
        logged) | ('quarantined', 0, None) (non-finite: moved to <run>/debug/, the run fails at end())."""
        from .data import read_shard
        from .finite import NonFinite, shard_problems
        sh = read_shard(path, dense=False)           # (a sparse shard's features as stored: docs/az.md 32)
        meta = sh['meta']
        info = self.R.info
        want = (self.R.cfg['game'], info['num_features'], info['num_actions'])
        try:
            mg = package.record_game(meta)          # (an aliased name without its layout record: docs/az.md 73)
        except package.GameAliasError as e:
            mg = f'{meta.get("game")!r}: {e}'
        got = (mg, meta.get('features'), meta.get('actions'))
        if got != want:
            h.log(f'shard {name} of iteration {it} REJECTED: game / features / actions {got}, the run\'s {want} '
                  f'(the remote\'s code is not the run\'s?)')
            return 'rejected', 0, None
        probs = shard_problems(sh)
        if probs:
            os.makedirs(self.R.debug_dir(), exist_ok=True)
            bad = os.path.join(self.R.debug_dir(), f'iter_{it:04d}_{name[:-len(".npz")]}.bad.npz')
            os.replace(path, bad)
            msg = (f'remote self-play ({h.name}): non-finite sample values in its shard {name} of iteration {it} '
                   f'(meta {json.dumps(meta)}): ' + '; '.join(probs) + f'. Quarantined in {bad} (never loaded by the '
                   f'window); the run stops at the end of this self-play phase')
            h.log(msg)
            with self.mu:
                self.fatal = NonFinite(msg)
            return 'quarantined', 0, None
        if getattr(self.R, 'aux', None) and 'aux' not in sh:
            # (accepted - its policy / value rows train as any - but its auxiliary rows are masked:
            # the remote's checkout predates the run's auxiliary targets, docs/az.md 15)
            h.log(f'shard {name} of iteration {it} has NO auxiliary targets (the run trains {self.R.aux}): '
                  f"is the remote's checkout the run's?")
        return 'ok', int(meta.get('rows', len(sh['player']))), sh.get('net')


def staleness(local, remote):
    """The iteration's staleness block: the histograms of this machine's rows, the remote's and all
    of them (zero/workqueue.py: rows by checkpoint lag)."""
    from .workqueue import hist_summary
    allh = merge_hist(local, remote)
    return {'local': merge_hist(local), 'remote': merge_hist(remote), 'all': allh, 'summary': hist_summary(allh)}


# ================================================================== the remote side

class _BgWriter:
    """A ShardWriter on a thread of its own: the driver's thread hands it sample dicts and never
    waits for a shard's compression. `games`: the games added since its last shard (a shard holds
    whole games: the writer writes its whole buffer)."""

    def __init__(self, writer):
        self.w = writer
        self.q = queue.Queue()
        self.error = None
        self.games = 0
        self.th = threading.Thread(target=self._run, name='zero-rsp-writer', daemon=True)
        self.th.start()

    def _run(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            if self.error is not None:
                continue
            s, g = item
            try:
                self.games += g
                if s is not None:
                    self.w.add(s)
            except BaseException as e:                 # noqa: BLE001 - raised on the driver's thread
                self.error = e

    def add(self, s, games=0):
        if s is not None and not len(s['player']):
            s = None
        if s is not None or games:
            self.q.put((s, games))

    def check(self):
        if self.error is not None:
            raise self.error

    def close(self):
        self.q.put(None)
        self.th.join()
        self.check()
        return self.w.close()


class Worker:
    """`python -m <pkg>.az.remote selfplay MIRROR K` (module docstring)."""

    def __init__(self, rdir, k):
        self.rdir, self.k = rdir, k
        with open(os.path.join(rdir, 'config.json'), encoding='utf-8') as f:
            self.cfg = json.load(f)
        # the mirror's game resolved (docs/az.md 73.2): a mirror the run wrote names it resolved, a config copied as it
        # is (a run's of before the change: an aliased name without a layout record) is the name's old game - never
        # the name's current revision; a layout record this checkout has no game for is refused in main (an
        # EncodingMismatch: this checkout is not the run's encoding)
        self.game_refused = None
        try:
            package.resolve_saved_games(self.cfg, f'the mirror {rdir}: config.json')
        except package.GameAliasError as e:
            self.game_refused = str(e)
        with open(os.path.join(rdir, 'selfplay.json'), encoding='utf-8') as f:
            self.sp = json.load(f)
        self.mode = self.sp.get('mode', 'selfplay')
        self.linger = bool(self.sp.get('linger'))
        self.test = self.sp.get('test') or {}
        self.sid = '%04x' % random.SystemRandom().getrandbits(16)
        self.prefix = f'm{k:02d}-{self.sid}'
        self.locks = list(self.sp.get('locks') or [])
        # 'background': play on under the Darwin background policy while a lock is held (macOS);
        # elsewhere, or if the policy cannot be set, 'stop'
        self.bg_mode = self.sp.get('backoff') == 'background' and hasattr(os, 'PRIO_DARWIN_BG')
        self.watchdog_s = float(self.sp.get('watchdog_s', WATCHDOG_S))
        self.status_s = float(self.test.get('status_s', STATUS_S))
        self.slot = os.path.join(rdir, f'.w{k:02d}.lock')
        wd = self.sp.get('workdir')
        self.busy = os.path.join(wd, f'.busy-{self.sp.get("mirror", "run")}-w{k:02d}') if wd else None
        self.out_mu = threading.Lock()
        self.ctl = queue.Queue()
        self.last_ctl = _now()
        self.closing = False
        self.stash = None                          # a phase command that came while ending a phase
        self.backlog = []                          # episodes queued before the driver exists
        self.holding = set()                       # co-training: the tags enqueued here whose rows are not sent yet
        self.drv = self.evr = None
        self.active_s = 0.0                        # running time in phases (back-offs excluded)
        self.t_status = 0.0
        self.rows_out = 0
        self.shards_out = 0
        self.mine = False
        # self-play: the games this worker may have in flight (the run's `cap`; its slots until it
        # says), the games it finished that wait for the run's `accept` (with their samples), the
        # setups it queued in its driver and the games it took back out
        self.cap = None
        self.held = deque()
        self.enq = 0
        self.taken = 0
        self.held_samples = []                     # co-training, lingering: rows sent, samples for the next phase
        # the self-play league (zero/league.py): its table's kinds, its slots' evaluators and checkpoints
        from . import league as L
        self.lg_on = self.mode == 'selfplay' and L.enabled(self.cfg)
        self.lg_kinds = None
        self.lg_evs = {}
        self.lg_slots = None
        self.fixed_sha = {}                        # the fixed opponents' sha256 announced at the hello
        from .games import spec_json
        self.spec = spec_json(self.cfg.get('spec'))
        # shard_writer_thread (docs/az.md 31, the run's config): the records taken as they are (take_records) and
        # converted, written and announced on a bounded writer thread (zero/shardthread.py); off: take_samples and
        # the unbounded _BgWriter, as before
        self.threaded = bool(self.cfg.get('shard_writer_thread'))

    def _forks(self):
        """This worker's branched games and archive starts (zero/forks.py: the mirror's config, its
        archive.json), None when off."""
        if self.mode != 'selfplay':
            return None
        if not hasattr(self, 'fk'):
            from .forks import setup
            self.fk = setup(self.rdir, self.cfg)
        return self.fk

    # ---- output
    def emit(self, ev, **kw):
        line = TAG + json.dumps(dict(ev=ev, w=self.k, **kw), separators=(',', ':'))
        with self.out_mu:
            try:
                sys.stdout.write(line + '\n')
                sys.stdout.flush()
            except (OSError, ValueError):
                self.closing = True

    def _failure(self, text):
        """A dropped game's failure record to the run (`failure` event) with this checkout's commit and engine build."""
        from . import game_failure as GF
        try:
            f = json.loads(text)
        except ValueError:
            f = {'message': str(text)}
        commit, build = GF.local_ids()
        self.emit('failure', failure=f, engine_commit=commit, build=build)

    def note(self, msg):
        """The worker's own log (<mirror>/w<K>.log) and stderr."""
        line = time.strftime('%Y-%m-%d %H:%M:%S ') + f'[w{self.k} {self.sid} pid {os.getpid()}] {msg}'
        try:
            with open(os.path.join(self.rdir, f'w{self.k:02d}.log'), 'a', encoding='utf-8') as f:
                f.write(line + '\n')
        except OSError:
            pass
        print(line, file=sys.stderr, flush=True)

    # ---- control
    def _stdin(self):
        try:
            for line in sys.stdin:
                self.last_ctl = _now()
                try:
                    self.ctl.put(json.loads(line))
                except ValueError:
                    pass
        except (OSError, ValueError):
            pass
        self.ctl.put({'cmd': 'eof'})

    def _get(self, timeout):
        try:
            return self.ctl.get(timeout=timeout)
        except queue.Empty:
            return None

    def _watchdog(self):
        if not self.closing and _now() - self.last_ctl > self.watchdog_s:
            self.note(f'no control line for {_now() - self.last_ctl:.0f}s: the run is gone; exiting')
            self.closing = True

    def _control(self, msg, ph):
        cmd = msg.get('cmd')
        if cmd == 'enqueue':
            if msg['tag'] in self.holding:
                # (co-training: an episode it still plays, sent again - never played twice here; its one row answers both)
                self.note(f'enqueue of {msg["tag"]} ignored: this worker still holds it')
                return
            self.holding.add(msg['tag'])
            self.enq += 1
            if self.drv is None:
                self.backlog.append((msg['tag'], msg['spec']))
            else:
                self.drv.enqueue(msg['tag'], msg['spec'])
        elif cmd == 'cap':
            self.cap = max(0, int(msg.get('n', 0)))
        elif cmd == 'accept':
            self._accept(msg, ph)
        elif cmd == 'end':
            if ph is not None:
                if ph['it'] == msg.get('iter') and not ph['closed']:
                    if self.linger and not self.closing and msg.get('linger', True):
                        self._close(ph)            # the phase's shards are done; play on into the next
                    else:
                        self._end_phase(ph)
            else:                                  # nothing running: answer at once
                self.emit('end', iter=msg.get('iter'), games=0, samples=0, shards=0, bytes=0, leaves=0, seconds=0.0,
                          active_s=0.0, backoff_s=0.0, in_flight=0, accepted=0, unshipped=0)
        elif cmd in ('quit', 'eof'):
            self.closing = True
            if ph is not None:
                self._end_phase(ph)
        elif cmd in ('fetched', 'drop'):
            self._rm(msg.get('path'))
        elif cmd == 'phase':
            if ph is not None:                     # the run moved on while this phase ends (or lingers)
                self.stash = msg
                self._end_phase(ph)
            else:
                self._phase(msg)

    def _controls(self, ph):
        while self.stash is None:                  # after a stashed `phase`, the rest is the new phase's
            try:
                msg = self.ctl.get_nowait()
            except queue.Empty:
                return
            self._control(msg, ph)

    def _rm(self, path):
        if not path:
            return
        root = os.path.abspath(self.rdir)
        p = os.path.abspath(path)
        if p.startswith(root + os.sep):
            try:
                os.remove(p)
            except OSError:
                pass

    # ---- slot, busy marker
    def _take_slot(self):
        me = f'{os.getpid()} {_now()} {self.sp.get("run_id", "")}'
        for _ in range(100):
            try:
                os.mkdir(self.slot)
            except FileExistsError:
                try:
                    with open(os.path.join(self.slot, 'owner'), encoding='utf-8') as f:
                        parts = f.read().split(' ', 2)
                    pid, run = int(parts[0]), (parts[2] if len(parts) > 2 else '')
                except (OSError, ValueError, IndexError):
                    try:
                        if _now() - os.path.getmtime(self.slot) > 30:
                            shutil.rmtree(self.slot, ignore_errors=True)
                    except OSError:
                        pass
                    time.sleep(0.5)
                    continue
                if not _alive(pid):
                    shutil.rmtree(self.slot, ignore_errors=True)
                    continue
                if run.strip() != self.sp.get('run_id', ''):
                    raise SystemExit(f'remote self-play: the worker slot {self.slot} is held by another run '
                                     f'({run.strip()}, pid {pid}): two runs with the same mirror name?')
                self.note(f'the same run\'s previous worker pid {pid} still holds the slot: stopping it')
                _terminate(pid)
                shutil.rmtree(self.slot, ignore_errors=True)
                continue
            with open(os.path.join(self.slot, 'owner'), 'w', encoding='utf-8') as f:
                f.write(me)
            self.mine = True
            return
        raise RuntimeError(f'remote self-play: cannot take the worker slot {self.slot}')

    def _release_slot(self):
        if not self.mine:
            return
        try:
            with open(os.path.join(self.slot, 'owner'), encoding='utf-8') as f:
                pid = int(f.read().split()[0])
        except (OSError, ValueError, IndexError):
            pid = os.getpid()
        if pid == os.getpid():
            shutil.rmtree(self.slot, ignore_errors=True)

    def _busy(self, on):
        if not self.busy:
            return
        if on:
            try:
                os.makedirs(self.busy, exist_ok=True)
                with open(os.path.join(self.busy, 'owner'), 'w', encoding='utf-8') as f:
                    f.write(f'{os.getpid()} {_now()}')
            except OSError:
                pass
        else:
            shutil.rmtree(self.busy, ignore_errors=True)

    # ---- the driver
    def _setup(self):
        n = int(self.sp.get('nice', 0))
        if n > 0 and hasattr(os, 'nice'):
            try:
                os.nice(max(0, n - os.nice(0)))
            except OSError:
                pass
        import torch
        torch.set_num_threads(max(1, int(self.cfg.get('torch_threads', 1))))

    def _load(self, it, model, league=None):
        from .infer import NetEvaluator
        from .net import load
        from .run import Run
        from . import league as L
        c = self.cfg
        # (the encoding guard: a checkpoint of another encoding than this checkout's raises
        # EncodingMismatch, reported to the run as an 'encoding' error; docs/az.md 10.4. The
        # tests' 'load_game': a checkout whose game feeds another encoding)
        m, _ = load(os.path.join(self.rdir, model), c['infer_device'], game=self.test.get('load_game') or c['game'])
        if self.drv is None:
            R = Run(self.rdir, c)
            # (float32 whatever the run's infer_precision: a remote worker's inference is its own, docs/az.md 57)
            self.evr = NetEvaluator(m, c['infer_device'], workers=c.get('infer_workers', 1),
                                    token_chunks=c.get('infer_token_chunks', 0))
            seat = R.nn_seat('m', c['sims'], selfplay=True)
            # (a list of hosts, docs/az.md 34: each host's workers K play other games than another host's K)
            seed = int(c['seed']) * 7919 + it + 7_777_777 * (self.k + 1) + int(self.sp.get('seed_salt') or 0)
            # both modes play queued setups only: the run's episodes (co-training), or a setup of the
            # run's spec for every game the worker may start under its cap (self-play)
            table = [[seat] * c['players'][0]] if self.mode == 'matches' else [[seat] * p for p in c['players']]
            if self.lg_on:
                table, self.lg_kinds = L.rolling_table(c, seat)    # the run's league table
            self.drv = R.driver(table, seed=seed, record=True, rolling=True, net=it - 1, queue_only=True)
            if self.cfg.get('game_records') and self.mode == 'selfplay' and not self.test.get('no_records'):
                self.drv.set_game_log(True)        # (game_records, docs/az.md 59: _accept sends the records)
            for tag, spec in self.backlog:
                self.drv.enqueue(tag, spec)
            self.backlog = []
            self.info = R.info
        else:
            self.evr.set_network(m)
        keep = set()
        if self.lg_on:
            # the phase's league slots: {key: models/iter_j.pt}, shipped by the run (zero/league.py)
            if not league or set(league) != {L.key(t) for t in range(int(c.get('selfplay_league_slots', 1)))}:
                raise SystemExit(f'remote self-play: the run plays a league but its phase names the slots {league!r}')
            for k, rel in league.items():
                j = L.slot_of(rel)
                path = os.path.join(self.rdir, *rel.split('/'))
                if L.is_fixed(j):
                    # a fixed opponent (docs/az.md 14.7): the file this worker announced in its hello
                    lb = j[len(L.FIXED_PREFIX):]
                    got = L.sha256_file(path) if os.path.exists(path) else None
                    if lb not in self.fixed_sha or got != self.fixed_sha[lb]:
                        raise SystemExit(f'remote self-play: the fixed league opponent {lb!r} ({path}) is not the '
                                         f'file announced at the hello ({str(got)[:12]} vs '
                                         f'{str(self.fixed_sha.get(lb))[:12]})')
                self.lg_evs[k] = L.load_into(self.lg_evs.get(k), path, c)
                keep.add(os.path.basename(rel))
            self.lg_slots = [L.slot_of(league[L.key(t)]) for t in range(len(league))]
        for p in glob.glob(os.path.join(self.rdir, 'models', 'iter_*.pt')):
            try:
                if int(os.path.basename(p)[5:9]) < it - 3 and os.path.basename(p) not in keep:
                    os.remove(p)
            except (OSError, ValueError):
                pass

    def _cleanup(self):
        """This worker slot's shards left in the mirror (fetched ones are deleted at once; these are
        the late, the dropped and an earlier session's)."""
        for p in glob.glob(os.path.join(self.rdir, 'data', 'iter_*', f'm{self.k:02d}-*')):
            try:
                os.remove(p)
            except OSError:
                pass
        for d in glob.glob(os.path.join(self.rdir, 'data', 'iter_*')):
            try:
                os.rmdir(d)
            except OSError:
                pass

    def _on_shard(self, it, box):
        def cb(path, rows, nbytes):
            bw = box.get('bw')
            games = 0
            if bw is not None:
                games, bw.games = bw.games, 0
            self.shards_out += 1
            if self.test.get('corrupt') and self.shards_out == 1:
                _corrupt(path)                     # the tests: a bad file the arrival check must catch
            if self.test.get('delay_shard_s'):
                time.sleep(float(self.test['delay_shard_s']))
            self.emit('shard', iter=it, path=path, rows=rows, bytes=nbytes, games=games)
            if self.test.get('die_after_shards') and self.shards_out >= int(self.test['die_after_shards']):
                self.note('test: dying after a shard')
                os._exit(9)
        return cb

    def _end_phase(self, ph):
        if not ph['ending']:
            ph['ending'] = True
            self.drv.end_phase()

    def outstanding(self):
        """Setups queued in the driver or playing (queue_only: every setup comes back as one row, and a
        branch of its game as a second one, zero/forks.py: `taken` counts the first)."""
        return self.enq - self.taken

    def _topup(self, ph):
        """Self-play: queue a setup of the run's spec for every game this worker may still start -
        under its cap; between phases (lingering) also counting the games it holds."""
        if ph['ending']:
            return
        cap = self.cap if self.cap is not None else int(self.cfg['conc'])
        room = cap - self.outstanding() - (len(self.held) if ph['closed'] else 0)
        for _ in range(max(0, room)):
            self.drv.enqueue(f'{self.sid}:{self.enq}', self.spec)
            self.enq += 1

    def _accept(self, msg, ph):
        """The run counts `n` more of the held games for its iteration: their samples go into this
        phase's shards (oldest first)."""
        n = int(msg.get('n', 0))
        if ph is None or ph['it'] != msg.get('iter') or ph['closed']:
            self.note(f'accept {msg} with no open phase {msg.get("iter")} here: given back')
            self.emit('unaccepted', iter=msg.get('iter'), n=n)    # the run counts them again
            return
        if n > len(self.held):
            # (should not happen: the run accepts only games this worker said it finished) - never a silent cut, the
            # quota would count games that never arrive: the difference is given back
            short = n - len(self.held)
            self.note(f'accept {msg} with {len(self.held)} games held: {short} given back')
            self.emit('unaccepted', iter=msg.get('iter'), n=short)
            n = len(self.held)
        recs, specs = [], {}
        for _ in range(n):
            row, sd = self.held.popleft()
            ph['bw'].add(sd, 1)
            ph['accepted'] += 1
            if row.get('log'):
                from .gamerec import from_row
                rec, spec = from_row(row, ph['it'], '')
                recs.append(rec)
                specs[rec['spec']] = spec
            if self.lg_on:
                from .league import tally
                tally([row], ph['league'])
            if ph.get('forks') is not None:
                from .forks import tally as ftally
                ftally([row], ph['forks'], self._forks().kinds())
            if ph.get('resign') is not None:
                from .resign import tally as rtally
                rtally([row], ph['resign'])
        if recs:
            # game_records (docs/az.md 59): the accepted games' records, the run writes them (one line, their specs once)
            from .gamerec import build_info
            self.emit('records', iter=ph['it'], recs=recs, specs=specs, build=build_info())
        die = int(self.test.get('die_after_accepts') or 0)
        if die and ph['accepted'] >= die:
            self.note('test: dying with accepted games in no shard yet')
            os._exit(9)

    def _finished(self, ph, rows, s):
        """Games the driver finished: self-play - held for the run's accept (`fin`); co-training - the
        rows to the run at once, the samples into this phase's shards (lingering: the next one's)."""
        if self.lg_on:
            from .league import League
            League.attribute(rows, self.lg_kinds, self.lg_slots)     # (the slots' checkpoints now)
        games = split_records(rows, s) if self.threaded else split_games_rows(rows, s, _tail_widths(self.info))
        from .forks import setups
        self.taken += setups(rows)                 # (a branch is its game's second row: zero/forks.py)
        if ph['closed']:
            ph['linger_games'] += len(games)
        else:
            ph['games'] += len(games)
        if self.mode == 'matches':
            die_rows = int(self.test.get('die_after_rows') or 0)
            for row, sd in games:
                self.emit('row', row=row)
                self.holding.discard(row.get('tag'))
                self.rows_out += 1
                if sd is not None:
                    ph['samples'] += sample_rows(sd)
                    if ph['closed']:
                        self.held_samples.append(sd)
                    else:
                        ph['bw'].add(sd, 1)
                elif not ph['closed']:
                    ph['bw'].add(None, 1)
                if die_rows and self.rows_out >= die_rows:
                    self.note('test: dying after a row')
                    os._exit(9)
        else:
            self.held.extend(games)
            ph['samples'] += sum(sample_rows(sd) for _, sd in games if sd is not None)
            if games:
                self.emit('fin', iter=ph['it'], n=len(games))

    def _status(self, ph, force=False, backoff=None):
        now = _now()
        if not force and now - self.t_status < (self.status_s if ph is not None else IDLE_STATUS_S):
            return
        self.t_status = now
        if ph is None:
            self.emit('status', phase=None, active_s=round(self.active_s, 1), in_flight=0, games=0, held=len(self.held),
                      outstanding=self.outstanding(), cap=self.cap)
            return
        bo = ph['backoff'] + (now - ph['bo_t0'] if ph['bo_t0'] else 0.0)
        st = self.drv.stats()
        self.emit('status', phase=ph['it'], games=ph['games'], samples=ph['samples'], leaves=st['leaves'] - ph['leaves0'],
                  in_flight=self.drv.in_flight()['games'], queued=self.drv.queued, held=len(self.held),
                  outstanding=self.outstanding(), cap=self.cap, linger=ph['closed'],
                  active_s=round(self.active_s + (now - ph['t0']) - bo, 1), phase_s=round(now - ph['t0'], 1),
                  run_s=round(now - ph['t0'] - bo, 1),
                  backoff=backoff or ph.get('bg'), background=bool(ph.get('bg')))

    def _background(self, on):
        """The Darwin background policy for the whole process (its Rust and torch threads too):
        the lowest CPU band, the efficiency cores. -> True if it was set / cleared."""
        try:
            os.setpriority(os.PRIO_DARWIN_PROCESS, 0, os.PRIO_DARWIN_BG if on else 0)
            return True
        except (AttributeError, OSError) as e:
            self.note(f'background policy not {"set" if on else "cleared"}: {e}')
            return False

    def _backoff(self, ph):
        now = _now()
        if now - ph['t_lock'] < LOCK_POLL_S:
            return
        ph['t_lock'] = now
        why = lock_held(self.locks)
        if ph.get('bg'):                           # in the background: leave it once the lock is gone
            if not why:
                self._background(False)
                took = now - ph['bo_t0']
                ph['backoff'] += took
                ph['bo_t0'] = 0.0
                ph['bg'] = None
                self.note(f'out of the background after {took:.0f}s')
                self._busy(True)
                self._status(ph, force=True)
            return
        if not why:
            return
        if self.bg_mode and self._background(True):
            self.note(f'{why} is held: playing on in the background (efficiency cores, lowest priority)')
            self._busy(False)
            ph['bo_t0'] = now
            ph['bg'] = why
            self._status(ph, force=True, backoff=why)
            return
        self.note(f'backing off: {why} is held')
        self._busy(False)
        ph['bo_t0'] = now
        self._status(ph, force=True, backoff=why)
        while not ph['ending'] and not self.closing:
            msg = self._get(1.0)
            if msg is not None:
                self._control(msg, ph)
            self._watchdog()
            if _now() - ph['t_lock'] >= LOCK_POLL_S:
                ph['t_lock'] = _now()
                if not lock_held(self.locks):
                    break
            self._status(ph, backoff=why)
        took = _now() - ph['bo_t0']
        ph['backoff'] += took
        ph['bo_t0'] = 0.0
        self.note(f'continuing after {took:.0f}s')
        if not ph['ending'] and not self.closing:
            self._busy(True)
        if self.closing:
            self._end_phase(ph)
        self._status(ph, force=True)

    def _close(self, ph):
        """The phase's accounting ends: its last shard, the `end` line with its counters. Without
        linger the driver's phase has ended too; lingering, it plays on (into the next phase)."""
        if ph['closed']:
            return
        if ph.get('bg'):
            self._background(False)
            ph['backoff'] += _now() - ph['bo_t0']
            ph['bo_t0'] = 0.0
            ph['bg'] = None
        bw = ph['bw']
        w = bw.close()
        unshipped = bw.games                       # games added after the last shard: no samples (no shard)
        st = self.drv.stats()
        now = _now()
        secs = now - ph['t0']
        bo = ph['backoff'] + (now - ph['bo_t0'] if ph['bo_t0'] else 0.0)
        ph['closed'] = True
        ph['t_close'] = now
        ph['leaves_close'] = st['leaves']
        extra = {'league': ph['league']} if self.lg_on else {}
        if ph.get('forks') is not None:
            extra['forks'] = ph['forks']
        if ph.get('resign') is not None:
            extra['resign'] = ph['resign']
        if self.threaded:
            extra['shard_writer'] = dict(bw.metrics(), samples_s=round(ph['clock'].s, 3))
        self.emit('end', iter=ph['it'], games=ph['games'], samples=ph['samples'], shards=w['shards'], bytes=w['bytes'],
                  leaves=st['leaves'] - ph['leaves0'], seconds=round(secs, 2), active_s=round(secs - bo, 2),
                  backoff_s=round(bo, 2), in_flight=self.drv.in_flight()['games'], queued=self.drv.queued,
                  accepted=ph['accepted'], unshipped=unshipped, held=len(self.held),
                  linger=ph.get('linger_prev'), **extra)
        self.note(f'phase {ph["it"]}: {ph["games"]} games ({ph["accepted"]} accepted, {len(self.held)} held), '
                  f'{ph["samples"]} samples in {w["shards"]} shards ({w["bytes"] / 1e6:.1f} MB), '
                  f'{(st["leaves"] - ph["leaves0"]) / max(secs - bo, 1.0):.0f} leaves/s running, {secs:.0f}s '
                  f'({bo:.0f}s backing off)' + ('; lingering' if self.linger and not ph['ending'] else ''))

    def _phase(self, msg):
        from .data import ShardWriter, shard_format
        from .games import spec_json
        from .infer import drive
        it = int(msg['iter'])
        # (the phase's spec, docs/az.md 52: the run's, unless the run sends the game package's phase spec; the setups
        # queued from now on play it, the games in flight keep theirs)
        self.spec = spec_json(msg['spec'] if msg.get('spec') is not None else self.cfg.get('spec'))
        self._load(it, msg['model'], msg.get('league'))
        self._cleanup()
        c = self.cfg
        drv = self.drv
        meta = {'game': c['game'], **package.layout_stamp(c['game']), 'features': self.info['num_features'],
                'actions': self.info['num_actions'], 'iter': it, 'source': 'remote', 'worker': self.k, 'session': self.sid, **shard_format(c, self.info),
                **({'remote': self.sp['remote']} if self.sp.get('remote') else {})}   # (a list of hosts: its name)
        box = {}
        writer = ShardWriter(os.path.join(self.rdir, 'data', f'iter_{it:04d}'), self.prefix, rows=int(c['shard_rows']),
                             meta=meta, bad_dir=os.path.join(self.rdir, 'debug'), compress=COMPRESS,
                             on_write=self._on_shard(it, box))
        if self.threaded:
            from .shardthread import MB, ThreadedShardWriter
            if not hasattr(drv, 'take_records'):
                raise SystemExit('shard_writer_thread: this engine module has no SearchDriver.take_records (built from '
                                 'an older zero-core): rebuild it')
            bw = ThreadedShardWriter(writer, max_bytes=float(c.get('shard_writer_queue_mb', 4096)) * MB,
                                     name='zero-rsp-writer')
        else:
            bw = _BgWriter(writer)
        box['bw'] = bw
        st0 = drv.stats()
        drv.resume(BIG, it - 1)
        ph = {'it': it, 'games': 0, 'samples': 0, 't0': _now(), 'backoff': 0.0, 'bo_t0': 0.0, 'ending': False,
              't_lock': 0.0, 'leaves0': st0['leaves'], 'bw': bw, 'closed': False, 'accepted': 0,
              'linger_games': 0, 'linger_prev': getattr(self, 'linger_prev', None), 'league': {},
              'clock': SampleClock() if self.threaded else contextlib.nullcontext()}
        if self.mode == 'selfplay' and self._forks() is not None:
            from .forks import new_tally
            ph['forks'] = new_tally()
        from . import resign as RS
        if self.mode == 'selfplay' and RS.enabled(c):
            ph['resign'] = RS.new_tally()
        evs = {'m': self.evr, **self.lg_evs} if self.lg_on else {'m': self.evr}
        self.linger_prev = None
        for sd in self.held_samples:               # co-training: rows finished while lingering, sent already
            bw.add(sd, 1)
        self.held_samples = []
        self._busy(True)
        slow = float(self.test.get('slow_s') or 0)

        def pump(lb=None):
            self._controls(ph)
            self._watchdog()
            if self.closing:
                self._end_phase(ph)
            with ph['clock']:
                rows = drv.take_results()
                s = drv.take_records() if self.threaded else drv.take_samples()
                # games dropped after a panic (docs/search.md 2.18): their rows go back as aborted rows (abort_reason
                # 'panic', no samples; the run counts them); their replay records into this worker's log and to the run
                # (a `failure` event: the run's game_failures.jsonl, docs/search.md 2.19)
                for x in drv.take_failures():
                    print(f'remote self-play: game failure (dropped after a panic): {x}', file=sys.stderr, flush=True)
                    self._failure(x)
                if rows:
                    self._finished(ph, rows, s)
                elif s is not None:
                    raise RuntimeError('remote self-play: samples without finished games')
            if not ph['closed']:
                bw.check()
            if slow:
                time.sleep(slow)
            if not ph['ending']:
                self._backoff(ph)
            if self.mode == 'selfplay':
                self._topup(ph)
            self._status(ph)

        while True:
            pump()
            drive(drv, evs, on_batch=pump)
            if ph['ending']:
                break
            msg = self._get(0.5) if self.stash is None else None   # queue_only, nothing to play: wait
            if msg is not None:
                self._control(msg, ph)
            self._watchdog()
            if self.closing:
                self._end_phase(ph)
            self._status(ph)
        pump()
        if ph['closed']:                           # lingered: those games are the next phase's
            now = _now()
            self.linger_prev = {'games': ph['linger_games'], 'seconds': round(now - ph['t_close'], 1)}
        self._close(ph)
        now = _now()
        self.active_s += (now - ph['t0']) - ph['backoff']
        self._busy(False)

    def main(self):
        from .finite import NonFinite
        from .net import EncodingMismatch
        from .runctl import EXIT_REFUSED
        try:
            if self.game_refused:
                raise EncodingMismatch(self.game_refused)
            self._take_slot()
            self._setup()
            threading.Thread(target=self._stdin, name='zero-rsp-stdin', daemon=True).start()
            self.note(f'started: mode {self.mode}, mirror {self.rdir}, conc {self.cfg["conc"]}, threads '
                      f'{self.cfg["threads"]}, groups {self.cfg["groups"]}, infer_workers {self.cfg.get("infer_workers", 1)}, '
                      f'torch threads {self.cfg.get("torch_threads", 1)}, nice {self.sp.get("nice", 0)}'
                      + (', lingering between phases' if self.linger else '')
                      + ''.join(f', env {k}={os.environ.get(k)!r}' for k in self.test.get('echo_env') or []))
            # (the tests: an older checkout, without the league / the root's belief / fixed opponents, or
            # one announcing other fixed opponents)
            fx = {}
            if self.lg_on and not self.test.get('no_league_fixed'):
                from .league import fixed_shas
                self.fixed_sha = fixed_shas(self.rdir, self.cfg)          # {} without fixed opponents
                fx = {'league_fixed': self.test.get('league_fixed', self.fixed_sha)} if self.fixed_sha else {}
            self.emit('hello', pid=os.getpid(), host=socket.gethostname(), sid=self.sid, conc=self.cfg['conc'],
                      mode=self.mode, **({} if self.test.get('no_league') else {'league': 1}),
                      **({} if self.test.get('no_belief') else {'belief': _belief_of(self.cfg)}),
                      **({} if self.test.get('no_forks') else {'forks': _forks_of(self._forks())}),
                      **({} if self.test.get('no_resign') else {'resign': _resign_of(self.cfg)}),
                      **({} if self.test.get('no_merge') else {'merge': _merge_of(self.cfg)}),
                      **({} if self.test.get('no_value_choice') else {'value_choice': _value_choice_of(self.cfg)}),
                      **({} if self.test.get('no_budget') else {'budget': _budget_of(self.cfg)}),
                      **({} if self.test.get('no_value_q') else {'value_q': _value_q_of(self.cfg)}),
                      **({} if self.test.get('no_full_tags') else {'full_tags': _full_tags_of(self.cfg)}),
                      **({} if self.test.get('no_escalate') else {'escalate': _escalate_of(self.cfg)}),
                      # (variable-length rows: this checkout carries tails and overrides end to end, R13)
                      **({} if self.test.get('no_tails') else {'caps': ['tails']}),
                      **({} if self.test.get('no_episodes') else {'episodes': _episodes_of(self.cfg)}),
                      # (game_records, docs/az.md 59: this checkout sends its accepted games' records)
                      **({} if self.test.get('no_records') else {'records': 1}), **fx)
            while not self.closing:
                if self.stash is not None:
                    msg, self.stash = self.stash, None
                else:
                    msg = self._get(1.0)
                if msg is not None:
                    self._control(msg, None)
                self._watchdog()
                self._status(None)
            return 0
        except NonFinite as e:
            bad = None
            for ln in str(e).split('. '):
                if 'kept in ' in ln:
                    bad = ln.split('kept in ', 1)[1].split(' (never')[0].strip()
            self.emit('error', kind='nonfinite', msg=str(e)[-3000:], bad=bad)
            self.note(f'NonFinite: {e}')
            return 1
        except EncodingMismatch as e:
            self.emit('error', kind='encoding', msg=str(e)[-3000:])
            self.note(f'REFUSED the checkpoint: {e}')
            return EXIT_REFUSED
        except SystemExit as e:
            self.emit('error', kind='refused', msg=str(e))
            self.note(f'refused: {e}')
            return 2
        except BaseException as e:                     # noqa: BLE001 - reported to the run
            tb = traceback.format_exc()
            self.emit('error', kind='error', msg=f'{type(e).__name__}: {e}'[-2000:])
            self.note(tb)
            return 1
        finally:
            self._busy(False)
            self._release_slot()


def _terminate(pid, grace=10.0):
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return
    t = _now() + grace
    while _now() < t:
        if not _alive(pid):
            return
        time.sleep(0.2)
    try:
        os.kill(pid, getattr(signal, 'SIGKILL', signal.SIGTERM))
    except OSError:
        pass


def _corrupt(path):
    """Tests: rewrite a shard with a NaN in x (as a damaged file would arrive; a sparse shard's first
    stored value, in its format)."""
    import numpy as np
    from .data import read_shard, savez_level
    sh = read_shard(path, dense=False)
    meta = sh.pop('meta')
    k = 'x_val' if 'x_val' in sh else 'x'
    x = sh[k].copy()
    x.reshape(-1)[0] = np.nan
    sh[k] = x
    savez_level(path + '.c.tmp', COMPRESS, dict(meta=np.array(json.dumps(meta)), **sh))
    os.replace(path + '.c.tmp', path)


def serve(argv):
    """`python -m <pkg>.az.remote selfplay MIRROR K`."""
    if len(argv) != 2:
        raise SystemExit('usage: python -m <pkg>.az.remote selfplay MIRROR_DIR WORKER')
    w = Worker(argv[0], int(argv[1]))
    code = w.main()
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except (OSError, ValueError):
        pass
    os._exit(code)
