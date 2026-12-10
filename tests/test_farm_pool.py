"""zero.farm_pool (docs/az.md 45): the farm pool of a run's self-play against a fake coordinator - each iteration's
checkpoint published (exported, uploaded, a new definition version, then registered current), the farm's records
replayed into ordinary shards of data/iter_i/ whose rows equal, bit for bit, the shards the farm's games would have
written directly (auxiliary targets and value-only rows included), the iteration's quota counted with the run's own
games, the games beyond it held for the next iteration, stale ones dropped, a tampered record refused (counted against
its machine and kept in debug/pool/), the generation's running total posted before each ack; and the record format
round trip of a traced driver (`take_game_records` -> `replay_rows`)."""
import gzip
import hashlib
import json
import os
import threading
import time
import types
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest

from zero import farm_def as FD, farm_pool as FP, games as G
from zero.data import ShardWriter, read_shard, shard_format, shard_paths
from zero.infer import drive
from zero.run import DEFAULTS
from zero.workqueue import split_games

TOKEN = 'pool-test-token'
FARM = 'toy-farm'
BUILD = 'b' * 24
INFO = G.info('toy')


class Hashed:
    """Uniform priors; a value from a hash of each row's features (q varies across rows)."""

    def __call__(self, lb):
        off = lb.opt_off
        cnt = np.diff(off)
        pri = np.repeat((1.0 / np.maximum(cnt, 1)).astype(np.float32), cnt)
        x = lb.x
        h = (np.asarray(x, np.float32) * ((np.arange(x.shape[1]) * 7 % 13) - 6.0)).sum(1)
        w = (1.0 / (1.0 + np.exp(-h * 0.1))).astype(np.float32)
        v = np.zeros((lb.B, 8), np.float32)
        v[:, 0] = w
        v[:, 1] = 1.0 - w
        return pri, v, np.zeros((lb.B, 8), np.float32)


def farm_games(n, seed, net=0, sims=8, spec=''):
    """A farm worker's games 0..n-1 (a traced rolling toy driver seeded as the farm's: auxiliary targets, value-only
    rows) -> [(gid, record text, the game's samples dict or None)] in the order they finished."""
    seat = G.nn_seat('m', sims, selfplay=True, sims_fast=2, p_full=0.5, view_samples=0.5)
    drv = G.Driver('toy', [[seat, seat]], spec=spec, concurrency=6, seed=seed, record=True, threads=2, groups=1,
                   rolling=True, aux=True)
    drv.set_trace(True)
    out = []
    while len(out) < n:
        drv.resume(n - len(out), net)
        drive(drv, {'m': Hashed()})
        rows, texts, s = drv.take_game_records()
        for (row, sd), t in zip(split_games(rows, s), texts):
            out.append((row['gid'], t, sd))
    return out[:n]


def records_file(header, texts):
    return gzip.compress(('\n'.join([json.dumps(header)] + texts) + '\n').encode())


def header(seed, spec='{}', build=BUILD, aux=True):
    return {'records': 1, 'game': 'toy', 'spec': spec, 'aux': aux, 'features': INFO['num_features'],
            'actions': INFO['num_actions'], 'aux_width': 8, 'seed': seed, 'lease': 'l', 'build_id': build}


class Fake:
    """The coordinator's desktop API in memory."""

    def __init__(self):
        self.runs, self.objects, self.ckpts, self.results, self.calls, self.accepts = {}, {}, {}, [], [], []
        self.raw = []                                      # (method, path, request body bytes)
        self.acked = 0
        self.mu = threading.Lock()

    def add(self, machine, ids, body, gen=0, kind='selfplay'):
        with self.mu:
            key = f'results/{FARM}/{len(self.results)}'
            self.objects[key] = body
            self.results.append({'id': len(self.results) + 1, 'key': key, 'lease_id': f'l{len(self.results)}', 'seq': 0,
                                 'machine_id': machine, 'kind': kind, 'gen': gen, 'games': sum(b - a for a, b in ids),
                                 'ids': ids, 'dup_ids': [], 'sha256': hashlib.sha256(body).hexdigest(), 'size': len(body),
                                 't': 0})

    def __call__(self, method, url, headers, data):
        assert headers['authorization'] == f'Bearer {TOKEN}'
        u = urlparse(url)
        p, q = u.path, parse_qs(u.query)
        body = json.loads(data) if data and headers.get('content-type') == 'application/json' else None
        with self.mu:
            self.calls.append((method, p, body))
            self.raw.append((method, p, data))
            if method == 'PUT' and p.startswith('/v1/admin/artifact/'):
                self.objects[p[len('/v1/admin/artifact/'):]] = data
                return 200, b'{"ok": true}'
            if method == 'GET' and p.startswith('/v1/admin/artifact/'):
                k = p[len('/v1/admin/artifact/'):]
                return (200, self.objects[k]) if k in self.objects else (404, b'{"error": "not_found"}')
            if p == f'/v1/admin/run/{FARM}' and method == 'PUT':
                self.runs[FARM] = body
                return 200, b'{"ok": true}'
            if p == f'/v1/admin/run/{FARM}' and method == 'GET':
                return (200, json.dumps(self.runs[FARM]).encode()) if FARM in self.runs else (404, b'{"error": "not_found"}')
            if p.startswith(f'/v1/admin/run/{FARM}/checkpoint/'):
                gen = int(p.rsplit('/', 1)[1])
                assert any(c[1] == f'/v1/admin/artifact/ckpt/{FARM}/{gen}/model.onnx' for c in self.calls), 'uploaded first'
                self.ckpts[gen] = body
                return 200, b'{"ok": true, "current": true}'
            if p == f'/v1/admin/run/{FARM}/results':
                after = int(q.get('after', ['0'])[0])
                lim = int(q.get('limit', ['500'])[0])
                rs = [r for r in self.results if r['id'] > after][:lim]
                return 200, json.dumps({'results': rs, 'cursor': rs[-1]['id'] if rs else after}).encode()
            if p == f'/v1/admin/run/{FARM}/accept':
                self.accepts.append((body['gen'], body['games'], self.acked))
                return 200, b'{"ok": true}'
            if p == f'/v1/admin/run/{FARM}/ack':
                self.acked = body['cursor']
                return 200, b'{"ok": true}'
        raise AssertionError(f'unexpected {method} {p}')


class Run:
    """The parts of zero.run.Run the pool reads."""

    def __init__(self, run, cfg):
        self.run, self.cfg, self.info, self.aux = str(run), cfg, INFO, ['next_card']
        self.lines = []

    def log(self, msg):
        self.lines.append(msg)

    def debug_dir(self):
        return os.path.join(self.run, 'debug')


def wait(cond, what, t=60):
    t0 = time.time()
    while not cond():
        if time.time() - t0 > t:
            raise AssertionError(f'timed out: {what}')
        time.sleep(0.02)


@pytest.fixture
def pool(tmp_path, monkeypatch):
    fake = Fake()
    real = FD.Client
    monkeypatch.setattr(FD, 'Client', lambda url=FD.URL, **k: real(url, token=TOKEN, transport=fake, tries=1))
    published = []

    def export(self, ckpt, gen, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        out = {}
        for k, name in (('model', 'model.onnx'), ('reference', 'reference.npz')):
            p = os.path.join(out_dir, name)
            with open(p, 'wb') as f:
                f.write(f'{k} of gen {gen}'.encode())
            out[k], out[f'{k}_sha256' if k == 'reference' else 'sha256'] = p, FD.file_sha256(p)
            out[f'{k}_size'] = os.path.getsize(p)
        return out

    def define(self, client, info):
        doc = json.load(open(info['path'], encoding='utf-8'))
        published.append(doc)
        fake.runs.setdefault(FARM, {})['definition'] = {'version': info['version'], 'sha256': info['sha256'], 'key': info['key']}
        return dict(info, published=True)

    monkeypatch.setattr(FP.Pool, '_export', export)
    monkeypatch.setattr(FP.Pool, '_define', define)
    monkeypatch.setattr(FP, 'play_settings', lambda worker, build, cfg, d, log=None: {'game': 'toy', 'spec': '', 'players': [2]})
    cfg = dict(DEFAULTS, game='toy', games=24, players=[2], spec='', shard_rows=40, shard_sparse=1, sparse=1,
               selfplay_remote=f'pool:{FARM}', pool_build=BUILD, pool_poll_s=0.05, pool_url='http://fake',
               pool_rolling='')      # classic leases (the default is 'auto' since 2026-11-17: test_default_...)
    run = tmp_path / 'run'
    os.makedirs(run / 'models')
    return fake, Run(run, cfg), published


def test_records_round_trip_a_traced_driver():
    seed = FP.coordinator_seed(FARM)
    games = farm_games(12, seed)
    E = G.engine()
    rows = views = 0
    for gid, text, sd in games:
        s, info = E.replay_rows('toy', '{}', text, True)
        assert info['gid'] == gid and info['seed'] == E.game_seed_of(seed, gid)
        if sd is None:
            assert s is None
            continue
        assert set(s) == set(sd)
        for k in sd:
            a, b = np.asarray(sd[k]), np.asarray(s[k])
            if k in ('pi', 'q'):
                a, b = a.astype(np.float16), b.astype(np.float16)    # (a record carries them as float16, as shards do)
            assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), k
        rows += len(sd['player'])
        views += int((np.diff(sd['opt_off']) == 0).sum())
    assert rows > 0 and views > 0
    with pytest.raises(ValueError, match='record: '):
        bad = json.loads(games[0][1])
        bad['steps'][3] = 999
        E.replay_rows('toy', '{}', json.dumps(bad), True)


def test_the_pool_publishes_ingests_counts_and_holds(pool):
    from zero.remoteplay import RemotePlay
    fake, R, published = pool
    seed = FP.coordinator_seed(FARM)
    games = farm_games(30, seed)
    rp = RemotePlay(R, R.cfg['selfplay_remote'])
    try:
        assert not rp.hosts and list(rp.pools) == [f'pool:{FARM}']
        rp.begin(1)
        wait(lambda: 0 in fake.ckpts, 'gen 0 registered')
        # the order: run (no self-play) -> artifacts -> definition -> checkpoint registered -> run with self-play
        calls = [(m, p) for m, p, _ in fake.calls]
        i_def = len(published)
        assert i_def == 1 and published[0]['checkpoints'].keys() == {'0'}
        assert published[0]['jobs'] == {'selfplay': {'settings': {'game': 'toy', 'spec': '', 'players': [2]}}, 'eval': None,
                                        'fuzz': None}
        assert calls.index(('PUT', f'/v1/admin/run/{FARM}')) < calls.index(('PUT', f'/v1/admin/artifact/ckpt/{FARM}/0/model.onnx'))
        assert fake.runs[FARM]['selfplay']['max_stale'] == 1 and fake.runs[FARM]['selfplay']['quota'] == 24
        first_put = next(b for m, p, b in fake.calls if m == 'PUT' and p == f'/v1/admin/run/{FARM}')
        assert first_put['selfplay'] is None, 'no self-play before a definition signs a gen'
        # (zero-farm PROTOCOL rev 9: the farm run's leases go only to agents that take its template)
        assert all(b['min_agent'] == '0.2.8' for m, p, b in fake.calls if m == 'PUT' and p == f'/v1/admin/run/{FARM}')
        # this machine plays 4 of the iteration's 24 games itself
        assert rp.accept_local(1, 4) == 4
        by = {gid: (t, sd) for gid, t, sd in games}
        order = [gid for gid, _, _ in games]
        ga, gb = [g for g in order if g < 16], [g for g in order if g >= 16]
        hi = max(order) + 1
        fake.add('m_a', [[0, 16]], records_file(header(seed), [by[g][0] for g in ga]))
        # a tampered record (its first game's move changed): the whole chunk refused, counted against its machine
        tam = json.loads(by[order[0]][0])
        tam['steps'][2] = 999
        fake.add('m_bad', [[100, 101]], records_file(header(seed), [json.dumps(dict(tam, gid=100))]))
        fake.add('m_b', [[16, hi]], records_file(header(seed), [by[g][0] for g in gb]))
        held = len(ga) + len(gb) - 20
        wait(lambda: rp.need(1) == 0, 'the quota met')
        out = rp.end(1)
        pr = out['pools'][f'pool:{FARM}']
        assert pr['games'] == 20 and pr['refused'] == 1 and pr['held'] == held, pr
        assert out['queue']['quota']['by'] == {'local': 4, f'pool:{FARM}': 20}
        st = json.load(open(os.path.join(R.run, 'pool', FARM, 'state.json')))
        assert st['refused'] == {'m_bad': 1}
        assert os.listdir(os.path.join(R.run, 'debug', 'pool', 'm_bad'))
        # the running total for gen 0 (20 accepted + 10 held) went out before the ack of those results
        wait(lambda: any(g == 0 and n == 20 + held for g, n, _ in fake.accepts), 'the total posted')
        first = next(acked for g, n, acked in fake.accepts if (g, n) == (0, 20 + held))
        assert first < 3, 'posted before the ack of the results it counts'
        wait(lambda: fake.acked == 3, 'acked')
        # the rows: the pool's shards == the shards of the same games written directly (arrival order, per machine)
        d = os.path.join(R.run, 'data', 'iter_0001')
        mine = [os.path.basename(p) for p in shard_paths(d)]
        assert mine and all(m.startswith('pool-m_') for m in mine)
        accepted = ga + gb[:20 - len(ga)]
        check_shards(R, d, {'m_a': [g for g in accepted if g < 16], 'm_b': [g for g in accepted if g >= 16]}, by, 1)
        # iteration 2: the held games come first (their network 0 >= 2 - 1 - max_stale)
        rp.begin(2)
        wait(lambda: 1 in fake.ckpts, 'gen 1 registered')
        assert set(published[-1]['checkpoints']) == {'0', '1'}, 'the gen and max_stale gens before it'
        wait(lambda: rp.pool_iteration() == 2 and rp.need(2) == 24 - held, 'the held games accepted')
        # iteration 3: a game of network 0 is too stale (0 < 3 - 1 - 1): dropped
        rp.accept_local(2, 24 - held)
        out2 = rp.end(2)
        assert out2['pools'][f'pool:{FARM}']['games'] == held
        check_shards(R, os.path.join(R.run, 'data', 'iter_0002'), {'m_b': gb[20 - len(ga):]}, by, 2)
        rp.begin(3)
        wait(lambda: 2 in fake.ckpts, 'gen 2 registered')
        extra = farm_games(2, seed)
        fake.add('m_a', [[0, max(g for g, _, _ in extra) + 1]], records_file(header(seed), [t for _, t, _ in extra]))
        wait(lambda: rp.pools[f'pool:{FARM}'].cur.get('stale_dropped', 0) == 2, 'stale games dropped')
        out3 = rp.end(3)
        assert out3['pools'][f'pool:{FARM}']['stale_dropped'] == 2 and out3['pools'][f'pool:{FARM}']['games'] == 0
    finally:
        rp.close()


def check_shards(R, d, by_machine, by, it):
    meta0 = {'game': 'toy', 'features': INFO['num_features'], 'actions': INFO['num_actions'], 'iter': it, 'source': 'pool',
             'farm_run': FARM, **shard_format(R.cfg)}
    for m, gids in by_machine.items():
        ref = os.path.join(R.run, f'ref-{m}-{it}')
        w = ShardWriter(ref, f'pool-{m}', rows=R.cfg['shard_rows'], meta=dict(meta0, machine=m))
        for g in gids:
            if by[g][1] is not None:
                w.add({k: np.array(v) for k, v in by[g][1].items()})
        w.close()
        want = shard_paths(ref)
        got = [p for p in shard_paths(d) if os.path.basename(p).startswith(f'pool-{m}_')]
        assert len(want) == len(got) and want
        for a, b in zip(want, got):
            x, y = np.load(a), np.load(b)
            assert sorted(x.files) == sorted(y.files)
            for k in x.files:
                if k == 'meta':
                    assert json.loads(str(x[k])) == json.loads(str(y[k]))
                    continue
                assert x[k].dtype == y[k].dtype and x[k].shape == y[k].shape and x[k].tobytes() == y[k].tobytes(), (m, k)
        assert read_shard(got[0])['meta']['source'] == 'pool'


class QuotaRP:
    """The parts of zero.remoteplay.RemotePlay a Pool calls: iteration 1 open, a quota of `quota` games."""

    def __init__(self, R, quota=100):
        self.R, self.quota, self.taken = R, quota, 0

    def pool_iteration(self):
        return 1

    def accept_pool(self, it, name, n):
        if self.taken + n > self.quota:
            return False
        self.taken += n
        return True


def _manifests(*mans):
    raws = [json.dumps(m).encode() for m in mans]
    return [(hashlib.sha256(r).hexdigest()[:24], r) for r in raws]


def test_pool_alternates_in_the_puts_definitions_and_records(pool):
    """pool_alternates and pool_gpu_games_per_lease (zero-farm PROTOCOL rev 11, 9.4). Without them (the defaults) every
    PUT of the farm run is, byte for byte, the body of before and each definition's builds are [pool_build]. Resumed
    with an alternate (the worker signed for the CUDA pack) and a GPU lease size: the next gen's definition lists the
    alternate's build after the default one (runtime unchanged), the run is PUT again with `alternates` and
    `selfplay.gpu_games_per_lease` once that definition is registered, and the alternate's records are accepted
    (another build's are refused); the next start with the same settings PUTs nothing more."""
    fake, R, published = pool
    w = {'manifest': 1, 'kind': 'worker', 'version': 'toy-test', 'game': 'zero-toy', 'entry': 'w.exe', 'files': []}
    (rt, rt_raw), (cuda, cuda_raw) = _manifests(
        {'manifest': 1, 'kind': 'runtime', 'version': 'cpu-test', 'files': []},
        {'manifest': 1, 'kind': 'runtime', 'version': 'cuda-test', 'min_agent': '0.2.10',
         'gpu': {'vendor': 'nvidia', 'min_driver': '527.41', 'providers': ['cuda']}, 'files': []})
    (build, build_raw), (alt, alt_raw) = _manifests(dict(w, requires_runtime=rt), dict(w, requires_runtime=cuda))
    for bid, raw in ((rt, rt_raw), (cuda, cuda_raw), (build, build_raw), (alt, alt_raw)):
        fake.objects[f'builds/{bid}/manifest.json'] = raw
    R.cfg.update(pool_build=build, pool_runtime=rt)
    name = f'pool:{FARM}'
    run_puts = lambda: [d for m, p, d in fake.raw if m == 'PUT' and p == f'/v1/admin/run/{FARM}']

    def stop(p):
        p.close()
        p.th.join(10)
        assert not p.th.is_alive()
    # no alternates: the bodies of before (b0930da's _selfplay_body), byte for byte
    p = FP.Pool(QuotaRP(R), name)
    try:
        p.begin(1)
        wait(lambda: 0 in fake.ckpts and len(run_puts()) == 2, 'gen 0 registered, the run PUT twice')
    finally:
        stop(p)
    sp = {'quota': 24, 'slack': 0.1, 'max_stale': 1, 'games_per_lease': 'auto', 'gpu': 'any', 'job': {}}
    old = {'game': 'toy', 'build_id': build, 'runtime': rt, 'priority': 1.0, 'min_agent': '0.2.8', 'selfplay': sp,
           'eval': None, 'state': 'active'}
    assert run_puts() == [json.dumps(dict(old, selfplay=None)).encode(), json.dumps(old).encode()]
    doc0 = published[0]
    assert doc0['builds'] == [build] and doc0['runtime'] == rt and doc0['game'] == 'zero-toy'
    assert doc0 == FD.definition('run', FARM, doc0['version'], 'zero-toy', [build], rt, doc0['checkpoints'], doc0['jobs'],
                                 doc0['created'], doc0['expires'])
    st = json.load(open(os.path.join(R.run, 'pool', FARM, 'state.json')))
    assert 'put_extras' not in st
    # a bad setting is refused when the pool starts
    for k, v in (('pool_alternates', 'xyz'), ('pool_alternates', f'{alt},{alt}'), ('pool_alternates', [alt] * 5),
                 ('pool_alt_vendor', 'NVIDIA'), ('pool_gpu_games_per_lease', 'lots'), ('pool_gpu_games_per_lease', -2)):
        R.cfg[k] = v
        with pytest.raises(SystemExit, match=k):
            FP.Pool(QuotaRP(R), name)
        R.cfg[k] = DEFAULTS[k]
    assert FP.alternate_ids(f' {alt}, {build} ') == [alt, build] and FP.alternate_ids([alt]) == [alt] and FP.alternate_ids('') == []
    # resumed with the CUDA alternate (a comma-separated setting) and GPU leases of 'auto' size (PROTOCOL rev 11)
    R.cfg.update(pool_alternates=alt, pool_gpu_games_per_lease='auto')
    rp = QuotaRP(R)
    p = FP.Pool(rp, name)
    try:
        assert alt in p.describe()
        p.begin(2)
        wait(lambda: 1 in fake.ckpts and len(run_puts()) == 3, 'gen 1 registered, the run PUT again')
        want = [{'build_id': alt, 'runtime': cuda, 'when': {'vendor': 'nvidia'}}]
        put = json.loads(run_puts()[-1])
        assert put == dict(old, alternates=want, selfplay=dict(sp, gpu_games_per_lease='auto'))
        assert list(put)[:6] == ['game', 'build_id', 'runtime', 'priority', 'min_agent', 'alternates']
        assert list(put['selfplay']) == ['quota', 'slack', 'max_stale', 'games_per_lease', 'gpu_games_per_lease', 'gpu', 'job']
        doc1 = published[-1]
        assert doc1['builds'] == [build, alt] and doc1['runtime'] == rt and set(doc1['checkpoints']) == {'0', '1'}
        i_reg = next(i for i, (m, pth, _) in enumerate(fake.calls) if pth == f'/v1/admin/run/{FARM}/checkpoint/1')
        i_put = max(i for i, (m, pth, _) in enumerate(fake.calls) if m == 'PUT' and pth == f'/v1/admin/run/{FARM}')
        assert i_reg < i_put, 'PUT with the alternate once a definition lists its build'
        wait(lambda: p.st.get('put_extras') == {'alternates': want, 'gpu_games_per_lease': 'auto'}, 'what was PUT kept')
        # records: the alternate's worker build is accepted, another build refused
        seed = FP.coordinator_seed(FARM)
        games = farm_games(4, seed)
        fake.add('m_gpu', [[0, max(g for g, _, _ in games) + 1]], records_file(header(seed, build=alt), [t for _, t, _ in games]))
        fake.add('m_x', [[100, 101]], records_file(header(seed, build='e' * 24), [json.dumps(dict(json.loads(games[0][1]), gid=100))]))
        wait(lambda: rp.taken == 4 and p.st['refused'].get('m_x') == 1, 'the alternate\'s games accepted, the other refused')
        assert p.st['refused'] == {'m_x': 1}
    finally:
        stop(p)
    # the same alternates on the next start: no extra PUT
    n = len(run_puts())
    p = FP.Pool(QuotaRP(R), name)
    try:
        p.begin(3)
        wait(lambda: 2 in fake.ckpts, 'gen 2 registered')
    finally:
        stop(p)
    assert len(run_puts()) == n and published[-1]['builds'] == [build, alt]


def test_pool_variants_are_exported_uploaded_signed_registered_and_named(pool, monkeypatch):
    """pool_variants (docs/az.md 67; zero-farm PROTOCOL rev 20, 14): each gen's graph again in each form
    (model-<name>.onnx beside it), uploaded under ckpt/<run>/<gen>/model-<name>.onnx before the definition that signs
    it (checkpoints[gen].variants: its sha256 and size) and the checkpoint PUT that registers it (`variants`: its key
    and sha256); the run's GPU alternate names the first variant (`model`), its min_agent raised to VARIANT_AGENT (a
    larger one kept); bad settings refused; without the setting (the default) none of it."""
    fake, R, published = pool
    w = {'manifest': 1, 'kind': 'worker', 'version': 'toy-test', 'game': 'zero-toy', 'entry': 'w.exe', 'files': []}
    (rt, rt_raw), (cuda, cuda_raw) = _manifests(
        {'manifest': 1, 'kind': 'runtime', 'version': 'cpu-test', 'files': []},
        {'manifest': 1, 'kind': 'runtime', 'version': 'cuda-test', 'min_agent': '0.2.10',
         'gpu': {'vendor': 'nvidia', 'min_driver': '527.41', 'providers': ['cuda']}, 'files': []})
    (build, build_raw), (alt, alt_raw) = _manifests(dict(w, requires_runtime=rt), dict(w, requires_runtime=cuda))
    for bid, raw in ((rt, rt_raw), (cuda, cuda_raw), (build, build_raw), (alt, alt_raw)):
        fake.objects[f'builds/{bid}/manifest.json'] = raw
    made = []

    def make(self, form, src, dst, ckpt=None, gen=None):
        made.append((form, os.path.basename(src), os.path.basename(dst)))
        with open(dst, 'wb') as f:
            f.write(b'fp16 of ' + open(src, 'rb').read())
    monkeypatch.setattr(FP.Pool, '_make_variant', make)
    name = f'pool:{FARM}'
    for v in ('gpu', 'gpu=fp32', 'GPU=fp16', 'gpu=fp16,gpu=fp16', ','.join(f'v{i}=fp16' for i in range(9)),
              'dml=matmul-fp16@ati', 'a=fp16@amd,b=matmul-fp16@amd', 'dml=matmul-fp16@'):
        R.cfg['pool_variants'] = v
        with pytest.raises(SystemExit, match='pool_variants'):
            FP.Pool(QuotaRP(R), name)
    assert FP.variant_setting(' gpu=fp16 , b=fp16') == [('gpu', 'fp16', None), ('b', 'fp16', None)]
    assert FP.variant_setting('') == []
    vs = FP.variant_setting('gpu=fp16,dml=matmul-fp16@amd')
    assert vs == [('gpu', 'fp16', None), ('dml', 'matmul-fp16', 'amd')]
    assert FP.variant_setting('gpu=fp16,dml=matmul@amd') == [('gpu', 'fp16', None), ('dml', 'matmul', 'amd')]
    assert FP.variant_setting('gpu=fixed-fp16@nvidia,dml=matmul@amd') == [('gpu', 'fixed-fp16', 'nvidia'),
                                                                          ('dml', 'matmul', 'amd')]
    assert (FP.variant_of(vs, 'amd'), FP.variant_of(vs, 'nvidia'), FP.variant_of(vs, 'intel')) == ('dml', 'gpu', 'gpu')
    only = FP.variant_setting('dml=matmul-fp16@amd')
    assert (FP.variant_of(only, 'amd'), FP.variant_of(only, 'nvidia')) == ('dml', None)
    R.cfg.update(pool_build=build, pool_runtime=rt, pool_alternates=alt, pool_variants='gpu=fp16')
    p = FP.Pool(QuotaRP(R), name)
    try:
        assert p.min_agent == FD.VARIANT_AGENT
        p.begin(1)
        wait(lambda: 0 in fake.ckpts, 'gen 0 registered')
    finally:
        p.close()
        p.th.join(10)
    assert made == [('fp16', 'model.onnx', 'model-gpu.onnx')]
    key = f'ckpt/{FARM}/0/model-gpu.onnx'
    assert fake.objects[key] == b'fp16 of model of gen 0'
    sha = hashlib.sha256(fake.objects[key]).hexdigest()
    assert fake.ckpts[0]['variants'] == {'gpu': {'model': key, 'sha256': sha}}
    doc = published[-1]
    assert doc['checkpoints']['0']['variants'] == {'gpu': {'model_sha256': sha, 'model_size': len(fake.objects[key])}}
    FD.validate(doc)
    order = [pth for m, pth, _ in fake.calls if m == 'PUT']
    assert order.index(f'/v1/admin/artifact/{key}') < order.index(f'/v1/admin/run/{FARM}/checkpoint/0')
    puts = [json.loads(d) for m, pth, d in fake.raw if m == 'PUT' and pth == f'/v1/admin/run/{FARM}']
    assert all(b['min_agent'] == FD.VARIANT_AGENT for b in puts)
    assert puts[-1]['alternates'] == [{'build_id': alt, 'runtime': cuda, 'when': {'vendor': 'nvidia'}, 'model': 'gpu'}]
    # a larger min_agent stays
    R.cfg['pool_min_agent'] = '0.4.0'
    assert FP.Pool(QuotaRP(R), name).min_agent == '0.4.0'


def test_play_settings_of_a_worker_older_than_trainer_settings(tmp_path, monkeypatch):
    """A worker build older than the pool's own settings (pool_alternates, pool_alt_vendor, pool_gpu_games_per_lease)
    calls them "unknown" in check-config: this zero-core's run_settings.json classifies them trainer-only, so each is
    logged and the template is exactly a current worker's; an "unknown" setting the desktop classifies play, or one
    it doesn't know at all, still refuses."""
    worker = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'worker_stub.py')
    monkeypatch.setenv('WORKER_STUB_BUILD', BUILD)
    monkeypatch.delenv('WORKER_STUB_UNKNOWN', raising=False)
    cfg = dict(DEFAULTS, game='toy', players=[2], spec='')
    lines = []
    new = FP.play_settings(worker, BUILD, cfg, str(tmp_path / 'new'), lines.append)
    assert lines == [] and new and not any(k.startswith('pool_') for k in new)
    trainer = ['pool_alternates', 'pool_alt_vendor', 'pool_gpu_games_per_lease']
    monkeypatch.setenv('WORKER_STUB_UNKNOWN', ','.join(trainer))
    assert FP.play_settings(worker, BUILD, cfg, str(tmp_path / 'old'), lines.append) == new
    assert lines == [f'worker build {BUILD} doesn\'t know trainer-only setting {k}: ignored' for k in trainer]
    play_key = next(k for k in new if k != 'game')
    for c, unknown in ((cfg, f'pool_alternates,{play_key}'), (dict(cfg, no_such_setting=1), 'no_such_setting')):
        monkeypatch.setenv('WORKER_STUB_UNKNOWN', unknown)
        with pytest.raises(SystemExit, match='refuses the run\'s settings'):
            FP.play_settings(worker, BUILD, c, str(tmp_path / 'bad'), lines.append)


def test_play_settings_with_declared_setting_classes(tmp_path, monkeypatch):
    """docs/az.md 61: a game package's new trainer-only setting (GamePackage.setting_classes) that a worker build doesn't
    know. A build without the feature `setting_classes` (an older one) refuses it, as before - the core's table doesn't
    know a package setting; a build announcing the feature gets the run's declared classes with the settings: the key
    declared trainer-only is unused (logged), the template is a current build's plus the declaration (signed with it);
    an unknown key declared play, or one declared nothing, still refuses."""
    from zero import farm_def as FD, farm_h2h as FH, package as P

    class Pkg:
        setting_classes = {'pkg_new_trainer': 'trainer', 'pkg_new_play': 'play'}
    monkeypatch.setattr(P, 'active', lambda: Pkg())
    worker = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'worker_stub.py')
    monkeypatch.setenv('WORKER_STUB_BUILD', BUILD)
    cfg = dict(DEFAULTS, game='toy', players=[2], spec='', pkg_new_trainer={'every': 4})
    lines = []
    monkeypatch.delenv('WORKER_STUB_UNKNOWN', raising=False)
    monkeypatch.delenv('WORKER_STUB_FEATURES', raising=False)
    base = FP.play_settings(worker, BUILD, cfg, str(tmp_path / 'base'), lines.append)
    assert FH.CLASSES_KEY not in base and lines == []
    monkeypatch.setenv('WORKER_STUB_UNKNOWN', 'pkg_new_trainer')
    with pytest.raises(SystemExit, match='refuses the run\'s settings'):            # an older build: as before
        FP.play_settings(worker, BUILD, cfg, str(tmp_path / 'old'), lines.append)
    monkeypatch.setenv('WORKER_STUB_FEATURES', 'rolling,setting_classes')
    new = FP.play_settings(worker, BUILD, cfg, str(tmp_path / 'new'), lines.append)
    decl = new.pop(FH.CLASSES_KEY)
    assert new == base and lines == [f'worker build {BUILD} doesn\'t know setting pkg_new_trainer: trainer by the declared classes']
    assert decl['pkg_new_trainer'] == 'trainer' and decl['game'] == 'play' and set(decl) <= set(cfg)
    assert decl == FH.run_setting_classes(cfg) and all(isinstance(v, str) for v in decl.values())
    FD.check_no_paths(dict(new, **{FH.CLASSES_KEY: decl}), 'settings')      # (a template farm-release would sign)
    for c, unknown in ((dict(cfg, pkg_new_play=1), 'pkg_new_trainer,pkg_new_play'), (dict(cfg, no_such_setting=1), 'no_such_setting')):
        monkeypatch.setenv('WORKER_STUB_UNKNOWN', unknown)
        with pytest.raises(SystemExit, match='refuses the run\'s settings'):
            FP.play_settings(worker, BUILD, c, str(tmp_path / 'bad'), lines.append)
    # the eval template the same way (zero.farm_h2h.play_settings)
    monkeypatch.setenv('WORKER_STUB_UNKNOWN', 'pkg_new_trainer')
    ev = FH.play_settings(worker, BUILD, dict(cfg, eval_spec='x'), str(tmp_path / 'ev'), lines.append)
    assert ev[FH.CLASSES_KEY]['pkg_new_trainer'] == 'trainer' and 'pkg_new_trainer' not in ev


def test_run_setting_classes():
    """The declaration: the package's classes first, then the core table's (a param named with its switch), a pattern's
    class for an auxiliary target's setting, keys neither knows left out; GamePackage refuses a class of a setting it
    doesn't have or a class that is none."""
    from zero import farm_h2h as FH
    from zero.package import GamePackage
    table = {'keys': {'sims': {'class': 'play'}, 'lr': {'class': 'trainer'}, 'lg': {'class': 'python_only'},
                      'lg_pool': {'class': 'param', 'of': 'lg'}},
             'patterns': [{'prefix': 'aux_', 'suffix': '_w', 'class': 'play'}]}
    got = FH.run_setting_classes({'sims': 1, 'lr': 2, 'lg': 0, 'lg_pool': 3, 'aux_deck_w': 0.5, 'pk': 1, 'zz': 1,
                                  FH.CLASSES_KEY: {'stale': 'play'}}, table, {'pk': 'trainer'})
    assert got == {'sims': 'play', 'lr': 'trainer', 'lg': 'python_only', 'lg_pool': 'param:lg', 'aux_deck_w': 'play',
                   'pk': 'trainer'}
    GamePackage('p', 'P', '.', settings={'a': 0, 'b': 1}, setting_classes={'a': 'trainer', 'b': 'param:a'})
    for bad in ({'c': 'trainer'}, {'a': 'sometimes'}, {'a': 'param:zz'}):
        with pytest.raises(ValueError, match='setting_classes'):
            GamePackage('p', 'P', '.', settings={'a': 0, 'b': 1}, setting_classes=bad)


def test_the_pool_follows_the_phase_spec_of_the_game_package(pool, monkeypatch):
    """docs/az.md 52: an iteration whose phase spec (the game package's selfplay_specs hook, through Run.selfplay_spec)
    differs from the run's gets a definition whose self-play template plays it; the records played with it are
    accepted and replayed with it, a spec no gen was defined with is refused; the run's own spec stays accepted."""
    from zero.remoteplay import RemotePlay
    fake, R, published = pool
    monkeypatch.setattr(FP, 'play_settings', lambda worker, build, cfg, d, log=None: {'game': 'toy', 'spec': cfg['spec'],
                                                                                      'players': [2]})
    phase = '{"food": [20, 0]}'
    asked = []

    def selfplay_spec(it):
        asked.append(it)
        return phase if it >= 2 else R.cfg['spec']
    R.selfplay_spec = selfplay_spec
    seed = FP.coordinator_seed(FARM)
    rp = RemotePlay(R, R.cfg['selfplay_remote'])
    try:
        rp.begin(1)
        wait(lambda: 0 in fake.ckpts, 'gen 0 registered')
        assert published[-1]['jobs']['selfplay']['settings']['spec'] == '', 'iteration 1 plays the run\'s spec'
        assert rp.spec_of(1) == R.cfg['spec'] and rp.specs[1] is None
        rp.accept_local(1, 24)
        rp.end(1)
        rp.begin(2)
        rp.begin(2)                                # (a second begin of one iteration asks nothing again)
        assert asked == [1, 2]
        wait(lambda: 1 in fake.ckpts, 'gen 1 registered')
        assert published[-1]['jobs']['selfplay']['settings']['spec'] == phase, 'gen 1\'s template plays the phase spec'
        assert rp.spec_of(2) == phase
        st = json.load(open(os.path.join(R.run, 'pool', FARM, 'state.json')))
        assert st['gens']['1']['spec'] == phase and 'spec' not in st['gens']['0']
        p = rp.pools[f'pool:{FARM}']
        assert p.known_spec(phase) == phase and p.known_spec('') == p.spec and p.known_spec('{"food": [3, 0]}') is None
        games = farm_games(6, seed, net=1, spec=phase)
        hi = max(g for g, _, _ in games) + 1
        fake.add('m_a', [[0, hi]], records_file(header(seed, spec=phase), [t for _, t, _ in games]), gen=1)
        wait(lambda: rp.need(2) == 24 - 6, 'the phase spec\'s games accepted')
        other = farm_games(2, seed, net=1, spec='{"food": [3, 0]}')
        fake.add('m_c', [[0, max(g for g, _, _ in other) + 1]], records_file(header(seed, spec='{"food": [3, 0]}'),
                                                                              [t for _, t, _ in other]), gen=1)
        wait(lambda: json.load(open(os.path.join(R.run, 'pool', FARM, 'state.json'))).get('refused', {}).get('m_c') == 1,
             'a record of an unknown spec refused')
    finally:
        rp.close()


def test_a_phase_spec_with_assets_ships_them_in_its_gens_reference_set(pool, monkeypatch, tmp_path):
    """docs/az.md 87: a phase spec whose game package's `spec_assets` names a file - the template plays the farm spec,
    the gen's reference set (a copy of the exporter's beside its graph) carries the file as asset_<sha256>, signed by the
    definition, the worker's settings check gets the file (--asset), the gen is registered current BEFORE the definition
    of its new template (no lease of that template on the previous gen), this process's engine store has it, and the
    records played with the spec are accepted."""
    from zero import package, spec_assets as SA
    from zero.remoteplay import RemotePlay
    fake, R, published = pool
    asset = tmp_path / 'evaluator.json'
    asset.write_bytes(b'{"a deck evaluator": [1, 2, 3]}' * 50)
    sha = hashlib.sha256(asset.read_bytes()).hexdigest()
    phase = '{"food": [20, 0]}'
    monkeypatch.setitem(package.active().spec_assets, 'toy',
                        lambda spec: (spec, {sha: str(asset)}) if spec == phase else (spec, {}))
    checked = []

    def play(worker, build, cfg, d, log=None, assets=None):
        checked.append((cfg['spec'], dict(assets or {})))
        return {'game': 'toy', 'spec': cfg['spec'], 'players': [2]}
    monkeypatch.setattr(FP, 'play_settings', play)

    def export(self, ckpt, gen, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        m, r = os.path.join(out_dir, 'model.onnx'), os.path.join(out_dir, 'reference.npz')
        with open(m, 'wb') as f:
            f.write(f'model of gen {gen}'.encode())
        np.savez(r, meta=np.array(json.dumps({'gen': gen})), xs_off=np.arange(3))
        return {'model': m, 'sha256': FD.file_sha256(m), 'model_size': os.path.getsize(m), 'reference': r,
                'reference_sha256': FD.file_sha256(r), 'reference_size': os.path.getsize(r)}
    monkeypatch.setattr(FP.Pool, '_export', export)
    order = []
    real_define = FP.Pool._define

    def define(self, client, info):
        order.append(('define', json.load(open(info['path'], encoding='utf-8'))['jobs']['selfplay']['settings']['spec'],
                      sorted(fake.ckpts)))
        return real_define(self, client, info)
    monkeypatch.setattr(FP.Pool, '_define', define)
    R.selfplay_spec = lambda it: phase if it >= 2 else R.cfg['spec']
    seed = FP.coordinator_seed(FARM)
    rp = RemotePlay(R, R.cfg['selfplay_remote'])
    try:
        rp.begin(1)
        wait(lambda: 0 in fake.ckpts, 'gen 0 registered')
        rp.accept_local(1, 24)
        rp.end(1)
        rp.begin(2)
        wait(lambda: 1 in fake.ckpts and len(published) == 2, 'gen 1 registered and defined')
        assert order == [('define', '', []), ('define', phase, [0, 1])], 'gen 1 current before its template is signed'
        assert (phase, {sha: str(asset)}) in checked and ('', {}) in [(c[0], c[1]) for c in checked]
        st = json.load(open(os.path.join(R.run, 'pool', FARM, 'state.json')))
        g1 = st['gens']['1']
        assert g1['assets'] == [sha] and g1['put'] and g1['put_first'] and 'assets' not in st['gens']['0']
        assert os.path.basename(g1['reference']) == 'reference-assets.npz'
        assert SA.read_assets(g1['reference']) == {sha: asset.read_bytes()}
        with np.load(g1['reference']) as z:                  # (the exporter's arrays kept)
            assert json.loads(str(z['meta'])) == {'gen': 1} and list(z['xs_off']) == [0, 1, 2]
        assert published[1]['checkpoints']['1']['reference_sha256'] == FD.file_sha256(g1['reference'])
        assert fake.ckpts[1]['reference_sha256'] == FD.file_sha256(g1['reference'])
        assert fake.objects[f'ckpt/{FARM}/1/reference.npz'] == open(g1['reference'], 'rb').read()
        assert sha in G.engine().asset_shas()
        games = farm_games(6, seed, net=1, spec=phase)
        fake.add('m_a', [[0, max(g for g, _, _ in games) + 1]], records_file(header(seed, spec=phase),
                                                                              [t for _, t, _ in games]), gen=1)
        wait(lambda: rp.need(2) == 24 - 6, 'the phase spec\'s games accepted')
    finally:
        rp.close()
    # a reference set whose asset bytes are not their name's: refused
    bad = tmp_path / 'bad.npz'
    np.savez(bad, **{f'asset_{sha}': np.frombuffer(b'other bytes', np.uint8)})
    with pytest.raises(ValueError, match='another sha256'):
        SA.read_assets(str(bad))


def test_a_remote_worker_takes_the_phase_spec(monkeypatch):
    """docs/az.md 52: a remote self-play worker's `phase` message may carry the phase's spec - the setups it queues
    from then on play it; without the key, the run's."""
    from zero.remoteplay import Worker

    class Stop(Exception):
        pass
    w = object.__new__(Worker)
    w.cfg = {'spec': '{"food": [1, 0]}'}

    def load(*a, **k):
        raise Stop()
    w._load = load
    for msg, want in (({'cmd': 'phase', 'iter': 2, 'model': 'm', 'spec': '{"food": [20, 0]}'}, '{"food": [20, 0]}'),
                      ({'cmd': 'phase', 'iter': 3, 'model': 'm'}, '{"food": [1, 0]}')):
        with pytest.raises(Stop):
            w._phase(msg)
        assert json.loads(w.spec) == json.loads(want)


def test_a_restarted_trainer_puts_its_paused_farm_run_active_again(pool):
    """docs/az.md 85: `selfplay_put` is kept in the pool's state across processes, so before this a restarted trainer
    never PUT its farm run again - one its old companion paused as the run ended stayed paused and the run played
    every game locally. Now each pool process reads the farm run's state once, at its first generation registered (or
    found registered: a restart within an iteration), and PUTs its self-play body with state 'active' when it is not;
    an active farm run is not PUT again; a pause while the process runs is left alone until the next start."""
    fake, R, _ = pool
    name = f'pool:{FARM}'
    run_puts = lambda: [b for m, p, b in fake.calls if m == 'PUT' and p == f'/v1/admin/run/{FARM}']

    def start(it, gen):
        p = FP.Pool(QuotaRP(R), name)
        p.begin(it)
        wait(lambda: gen in fake.ckpts and p.state_checked, f'gen {gen} registered, the state read')
        return p

    def stop(p):
        p.close()
        p.th.join(10)
        assert not p.th.is_alive()
    p = start(1, 0)
    stop(p)
    assert len(run_puts()) == 2 and fake.runs[FARM]['state'] == 'active'
    body = json.loads(json.dumps(run_puts()[-1]))      # (the fake keeps the PUT body object itself)
    # the companion paused the farm run as the run ended; the trainer restarts within iteration 1 (gen 0 registered)
    fake.runs[FARM]['state'] = 'paused'
    p = start(1, 0)
    try:
        wait(lambda: len(run_puts()) == 3, 'PUT active again')
        assert run_puts()[-1] == body and fake.runs[FARM]['state'] == 'active'
        assert any('PUT active again' in ln for ln in R.lines)
        # paused by hand while this process runs: its next gen leaves it paused
        fake.runs[FARM]['state'] = 'paused'
        p.begin(2)
        wait(lambda: 1 in fake.ckpts and p.st['current_gen'] == 1, 'gen 1 registered')
        assert len(run_puts()) == 3 and fake.runs[FARM]['state'] == 'paused'
    finally:
        stop(p)
    # the next start registers a new gen: active again
    p = start(3, 2)
    try:
        wait(lambda: len(run_puts()) == 4, 'PUT active at the new gen')
        assert fake.runs[FARM]['state'] == 'active'
    finally:
        stop(p)
    # active on the coordinator: a start PUTs nothing
    p = start(4, 3)
    stop(p)
    assert len(run_puts()) == 4


def test_selfplay_local_0_leaves_the_games_to_a_delivering_farm(pool):
    from zero.remoteplay import RemotePlay
    fake, R, _ = pool
    R.cfg.update(selfplay_local=0, pool_live_s=1.0)
    seed = FP.coordinator_seed(FARM)
    rp = RemotePlay(R, R.cfg['selfplay_remote'])
    try:
        rp.local(2, 8)
        rp.begin(1)
        wait(lambda: 0 in fake.ckpts, 'gen 0 registered')
        assert rp.local_cap() > 0, 'no farm game yet: this machine plays'
        g = farm_games(2, seed)
        fake.add('m_a', [[0, max(x for x, _, _ in g) + 1]], records_file(header(seed), [t for _, t, _ in g]))
        wait(lambda: rp.local_cap() == 0, 'the farm delivers: this machine plays nothing')
        assert any('takes no games now' in ln for ln in R.lines)
        wait(lambda: rp.local_cap() > 0, 'the farm quiet for pool_live_s: this machine plays again')
    finally:
        rp.close()


def test_pool_live_start_plays_no_burst_while_the_farm_starts(pool):
    """docs/az.md 84: with pool_live_start the pool's start and each generation it registers count as a game would - this
    machine plays nothing while the farm's first leases start, and plays again once the farm stays quiet for
    pool_live_s after the last of them; a stopped pool is never live."""
    from zero.remoteplay import RemotePlay
    fake, R, _ = pool
    R.cfg.update(selfplay_local=0, pool_live_s=2.0, pool_live_start=True)
    seed = FP.coordinator_seed(FARM)
    rp = RemotePlay(R, R.cfg['selfplay_remote'])
    try:
        rp.local(2, 8)
        rp.begin(1)
        assert rp.local_cap() == 0, 'the pool has just started: this machine plays nothing'
        wait(lambda: 0 in fake.ckpts, 'gen 0 registered')
        (p,) = rp.pools.values()
        assert p.t_reg is not None and p.live()
        assert rp.local_cap() == 0, 'gen 0 just registered, no farm game yet: still nothing here'
        wait(lambda: rp.local_cap() > 0, 'no farm game for pool_live_s after the registration: this machine plays')
        assert time.time() - p.t_reg >= 2.0
        g = farm_games(2, seed)
        fake.add('m_a', [[0, max(x for x, _, _ in g) + 1]], records_file(header(seed), [t for _, t, _ in g]))
        wait(lambda: rp.local_cap() == 0, 'the farm delivers: this machine plays nothing')
        p.stopped = {'reason': 'test', 'fix': '', 't': time.time()}
        assert not p.live(), 'a stopped pool is never live'
        p.stopped = None
    finally:
        rp.close()


def test_progress_polling_never_deadlocks_a_draining_backlog(pool):
    """The pb3 hang (docs/az.md 55): the run's thread polls RemotePlay.progress (RemotePlay.mu, then each pool's mu)
    while the pool's thread drains a large held backlog into the quota (once Pool.mu, then RemotePlay.mu per game) -
    the ABBA deadlock. With the lock order (Pool.mu innermost, never held across a RemotePlay call) both finish."""
    import sys
    from zero.remoteplay import RemotePlay
    fake, R, published = pool
    n = 4000
    R.cfg['games'] = n
    rp = RemotePlay(R, R.cfg['selfplay_remote'])
    p = rp.pools[f'pool:{FARM}']
    stuck = False
    old = sys.getswitchinterval()
    try:
        rp.begin(1)
        wait(lambda: 0 in fake.ckpts, 'gen 0 registered')
        # the backlog (as after a long pause): games without rows, so the drain is all lock traffic
        with p.mu:
            p.held.extend({'gid': i, 'machine': 'm', 'net': None, 's': None, 'rows': 0, 'replay_s': 0.0}
                          for i in range(n))
        done = threading.Event()
        polls = [0]

        def poll():
            while not done.is_set():
                rp.progress()
                polls[0] += 1

        def drain():
            p._drain()
            done.set()

        sys.setswitchinterval(1e-5)            # (many thread switches: the race at almost every game)
        ths = [threading.Thread(target=poll, daemon=True), threading.Thread(target=drain, daemon=True)]
        for th in ths:
            th.start()
        end = time.time() + 30                 # (one deadline for both: a deadlock fails the test in 30 s)
        for th in ths:
            th.join(max(0.0, end - time.time()))
        stuck = any(th.is_alive() for th in ths)
        assert not stuck, f'deadlock: progress() and the drain hung ({polls[0]} polls, {len(p.held)} games held)'
        assert polls[0] > 0
        sys.setswitchinterval(old)
        wait(lambda: rp.need(1) == 0, 'the quota met')
        assert rp.q['by'] == {f'pool:{FARM}': n} and not p.held
        out = rp.end(1)
        assert out['pools'][f'pool:{FARM}']['games'] == n
    finally:
        sys.setswitchinterval(old)
        if not stuck:                           # (a deadlocked RemotePlay.mu would hang close: the threads are daemons)
            rp.close()


# ---------------------------------------------------------------- rolling leases (zero-farm PROTOCOL rev 15, docs/az.md 54)
STUB = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'worker_stub.py')


def test_rolling_setting():
    assert FP.rolling_setting('') is None and FP.rolling_setting(None) is None and FP.rolling_setting('  ') is None
    assert FP.rolling_setting('auto') == {'inflight': 'auto', 'gpu_inflight': 'auto'}
    full = {'flush_s': 60, 'inflight': 16, 'gpu_inflight': 'auto', 'block': 4096, 'max_s': 3600}
    want = {'inflight': 16, 'gpu_inflight': 'auto', 'block': 4096, 'max_s': 3600, 'flush_s': 60}
    assert FP.rolling_setting(full) == want and list(FP.rolling_setting(full)) == list(want)
    assert FP.rolling_setting(json.dumps(full)) == want
    assert FP.rolling_setting({'inflight': 8}) == {'inflight': 8}
    for bad in ('lots', '[1]', {}, {'inflight': 0}, {'inflight': 4097}, {'inflight': True}, {'inflight': 2.0},
                {'max_s': 599}, {'flush_s': 5}, {'block': 0}, {'block': 'auto'}, {'speed': 1}):
        with pytest.raises(ValueError, match='rolling'):
            FP.rolling_setting(bad)


def test_pool_rolling_checks_the_worker_and_puts_rolling(pool, monkeypatch):
    """pool_rolling: a worker build that does not announce `rolling` is refused loudly (nothing published) and - a
    definitive answer, docs/az.md 70 - the pool stops instead of retrying; restarted with one that does: every self-play
    PUT carries `selfplay.rolling` (and only then: off, test_pool_alternates_... checks the bodies of before byte for
    byte); an alternate whose executable is the default's is covered, another is logged unchecked."""
    fake, R, published = pool
    w = {'manifest': 1, 'kind': 'worker', 'version': 'toy-test', 'game': 'zero-toy', 'entry': 'w.exe'}
    (rt, rt_raw), (cuda, cuda_raw) = _manifests(
        {'manifest': 1, 'kind': 'runtime', 'version': 'cpu-test', 'files': []},
        {'manifest': 1, 'kind': 'runtime', 'version': 'cuda-test', 'gpu': {'vendor': 'nvidia', 'providers': ['cuda']},
         'files': []})
    exe = {'path': 'w.exe', 'sha256': 'a' * 64, 'size': 1}
    (build, build_raw), (alt, alt_raw), (other, other_raw) = _manifests(
        dict(w, requires_runtime=rt, files=[exe]), dict(w, requires_runtime=cuda, files=[exe]),
        dict(w, requires_runtime=cuda, version='toy-other', files=[dict(exe, sha256='c' * 64)]))
    for bid, raw in ((rt, rt_raw), (cuda, cuda_raw), (build, build_raw), (alt, alt_raw), (other, other_raw)):
        fake.objects[f'builds/{bid}/manifest.json'] = raw
    roll = {'inflight': 64, 'gpu_inflight': 'auto', 'flush_s': 60}
    R.cfg.update(pool_build=build, pool_runtime=rt, pool_worker=STUB, pool_rolling=json.dumps(roll),
                 pool_alternates=f'{alt},{other}')
    monkeypatch.setenv('WORKER_STUB_BUILD', build)
    monkeypatch.delenv('WORKER_STUB_FEATURES', raising=False)
    p = FP.Pool(QuotaRP(R), f'pool:{FARM}')
    try:
        assert 'rolling {"inflight": 64' in p.describe()
        p.begin(1)
        wait(lambda: p.stopped is not None, 'a worker without rolling refused: the pool stops')
        p.th.join(10)
        assert not p.th.is_alive(), 'stopped: not retried'
        assert "not 'rolling'" in p.error and not fake.ckpts and not published
        assert p.progress()['state'] == 'stopped' and "pool_rolling ''" in p.stopped['fix']
        assert not any(m == 'PUT' and pth == f'/v1/admin/run/{FARM}' for m, pth, _ in fake.calls), 'nothing PUT'
    finally:
        p.close()
        p.th.join(10)
    monkeypatch.setenv('WORKER_STUB_FEATURES', 'rolling')    # (the fix: a worker that plays rolling jobs; a restart)
    p = FP.Pool(QuotaRP(R), f'pool:{FARM}')
    try:
        assert p.stopped is None and 'stopped' not in p.st
        p.begin(1)
        wait(lambda: 0 in fake.ckpts and p.st.get('selfplay_put'), 'gen 0 registered once the worker plays rolling jobs')
    finally:
        p.close()
        p.th.join(10)
    puts = [b for m, pth, b in fake.calls if m == 'PUT' and pth == f'/v1/admin/run/{FARM}']
    assert puts[0]['selfplay'] is None and puts[-1]['selfplay']['rolling'] == roll
    assert list(puts[-1]['selfplay'])[-1] == 'rolling'
    assert p.st['put_extras']['rolling'] == roll
    lines = '\n'.join(R.lines)
    assert f"alternate {other}'s executable is not the default build's" in lines
    assert f"alternate {alt}'s executable" not in lines, "the default build's executable: covered"
    assert 'the worker build plays rolling jobs' in lines


def test_rolling_check_never_runs_another_platforms_executable(tmp_path, monkeypatch):
    """A farm release with --mac-publish keeps the macOS build's executable in the builds directory: the rolling check
    must not run it (Windows: WinError 193 every poll, no gen ever registered - seen 2026-11-20 on a live run), only log
    it unchecked; a build of this platform found here is still run and checked."""
    host = FD.host_platform() or 'windows-x64'
    other = next(p for p in FD.PLATFORMS if p != host)
    monkeypatch.setattr(FD, 'host_platform', lambda: host)
    base, mac, win = 'a' * 24, 'c' * 24, 'd' * 24
    for b, body in ((base, b'default'), (mac, b'\xcf\xfa\xed\xfe not this platform'), (win, b'win alternate')):
        os.makedirs(tmp_path / b)
        (tmp_path / b / 'w.exe').write_bytes(body)
    sha = {b: FD.file_sha256(str(tmp_path / b / 'w.exe')) for b in (base, mac, win)}
    mans = {base: {'entry': 'w.exe', 'files': [{'path': 'w.exe', 'sha256': sha[base]}]},
            mac: {'entry': 'w.exe', 'platform': other, 'files': [{'path': 'w.exe', 'sha256': sha[mac]}]},
            win: {'entry': 'w.exe', 'platform': host, 'files': [{'path': 'w.exe', 'sha256': sha[win]}]}}
    monkeypatch.setattr(FD, 'build_manifest', lambda client, b: mans[b])
    ran = []

    def features(exe):
        ran.append(os.path.basename(os.path.dirname(exe)))
        if ran[-1] == mac:
            raise OSError(193, '%1 is not a valid Win32 application')
        return [FD.FEATURE_ROLLING], ran[-1]
    monkeypatch.setattr(FP, 'worker_features', features)
    lines = []
    p = types.SimpleNamespace(worker=str(tmp_path / base / 'w.exe'), build=base, alt_builds=[mac, win], client=None,
                              rolling={'inflight': 'auto'}, log=lines.append)
    FP.Pool._check_rolling(p)
    assert ran == [base, win], 'the default and this platform\'s alternate run, never the other platform\'s'
    assert any(f'alternate {mac} is a {other} build, which this machine cannot run' in x for x in lines)
    assert any('the worker build plays rolling jobs' in x for x in lines)


# a stand-in for a torch worker build's entry (zero-farm PROTOCOL 19.4, zf-pyshim.exe): it answers nothing without
# ZEROFARM_RUNTIME_DIR naming a directory that holds python/python.exe (exit 3, one stderr line), then `info` as the
# worker run by the pack's Python would
_SHIM = '''import json, os, sys
d = os.environ.get('ZEROFARM_RUNTIME_DIR')
if not d:
    sys.stderr.write('zf-pyshim: ZEROFARM_RUNTIME_DIR is not set: the agent sets it for every worker it starts\\n')
    sys.exit(3)
if not os.path.isfile(os.path.join(d, 'python', 'python.exe')):
    sys.stderr.write('zf-pyshim: ZEROFARM_RUNTIME_DIR ' + d + ' holds no python\\\\python.exe\\n')
    sys.exit(3)
print(json.dumps({'build_id': os.path.basename(os.path.dirname(os.path.abspath(__file__))), 'kinds': ['selfplay'],
                  'features': FEATURES, 'runtime': 'torch', 'pack': os.path.basename(d)}))
'''


@pytest.mark.parametrize('pack', ['here', 'missing', 'empty', 'no-rolling', 'broken'])
def test_rolling_check_runs_a_torch_alternate_from_its_runtime_pack(tmp_path, monkeypatch, pack):
    """A torch alternate's entry (zf-pyshim) answers nothing without ZEROFARM_RUNTIME_DIR, its runtime pack's directory
    (docs/az.md 81.1: the pool took that for a definitive refusal and stopped, the run going on without the farm). The
    check gives the alternate its pack - the manifest's `requires_runtime`, published next to the worker builds - for
    that call only; a pack that is not on this machine (or not whole) leaves the alternate unchecked, logged, as an
    executable that is not here; a torch worker without `rolling`, or one that fails for another reason, still refuses."""
    host = FD.host_platform() or 'windows-x64'
    monkeypatch.setattr(FD, 'host_platform', lambda: host)
    monkeypatch.delenv(FP.RUNTIME_DIR_ENV, raising=False)
    base, talt, rt = 'a' * 24, 'e' * 24, 'f' * 24
    feats = [] if pack == 'no-rolling' else [FD.FEATURE_ROLLING]
    native = ("import json, os\nprint(json.dumps({'build_id': os.path.basename(os.path.dirname(os.path.abspath(__file__))),"
              " 'features': FEATURES}))\n")
    for b, body in ((base, native), (talt, _SHIM)):
        os.makedirs(tmp_path / b)
        (tmp_path / b / 'w.py').write_text(body.replace('FEATURES', repr(feats if b == talt else [FD.FEATURE_ROLLING])))
    if pack == 'broken':                      # (the pack is here and whole, and the worker fails on its own)
        (tmp_path / talt / 'w.py').write_text('import sys\nsys.stderr.write("worker_main.py: no engine\\n")\nsys.exit(4)\n')
    if pack != 'missing':
        os.makedirs(tmp_path / rt / 'python')
        if pack != 'empty':
            (tmp_path / rt / 'python' / 'python.exe').write_bytes(b'')
    sha = {b: FD.file_sha256(str(tmp_path / b / 'w.py')) for b in (base, talt)}
    mans = {base: {'entry': 'w.py', 'files': [{'path': 'w.py', 'sha256': sha[base]}]},
            talt: {'entry': 'w.py', 'platform': host, 'requires_runtime': rt,
                   'files': [{'path': 'w.py', 'sha256': sha[talt]}]}}
    monkeypatch.setattr(FD, 'build_manifest', lambda client, b: mans[b])
    lines = []
    p = types.SimpleNamespace(worker=str(tmp_path / base / 'w.py'), build=base, alt_builds=[talt], client=None,
                              rolling={'inflight': 'auto'}, log=lines.append)
    if pack in ('no-rolling', 'broken'):
        with pytest.raises(FP.Refused) as e:
            FP.Pool._check_rolling(p)
        assert f'alternate {talt}' in e.value.reason if pack == 'no-rolling' else 'no engine' in e.value.reason
        return
    FP.Pool._check_rolling(p)
    unchecked = [x for x in lines if 'unchecked' in x]
    if pack == 'here':
        assert not unchecked, unchecked
        assert FP.worker_features(str(tmp_path / talt / 'w.py'), str(tmp_path / rt)) == ([FD.FEATURE_ROLLING], talt)
    else:
        assert len(unchecked) == 1 and f'alternate {talt}' in unchecked[0] and f'runtime pack {rt}' in unchecked[0]
        assert ('not whole on this machine' in unchecked[0]) == (pack == 'empty')
    assert any('the worker build plays rolling jobs' in x for x in lines)
    assert FP.RUNTIME_DIR_ENV not in os.environ, 'the variable is the call\'s only, never this process\'s'
    with pytest.raises(FP.Refused, match='ZEROFARM_RUNTIME_DIR is not set'):
        FP.worker_features(str(tmp_path / talt / 'w.py'))


@pytest.mark.parametrize('setting', ['default', ''])
def test_default_pool_rolling_is_auto(pool, monkeypatch, setting):
    """The deliberate default of 2026-11-17 (docs/az.md 54.7): a farm pool with the default `pool_rolling` ('auto')
    PUTs `selfplay.rolling` {"inflight": "auto", "gpu_inflight": "auto"}; pool_rolling '' PUTs no `rolling` key."""
    from zero.run import _CORE_DEFAULTS
    assert _CORE_DEFAULTS['pool_rolling'] == 'auto'
    fake, R, published = pool
    if setting == 'default':
        del R.cfg['pool_rolling']             # (unset: the pool takes DEFAULTS', as for a run that never named it)
    else:
        R.cfg['pool_rolling'] = setting
    R.cfg['pool_worker'] = STUB
    monkeypatch.setenv('WORKER_STUB_BUILD', BUILD)
    monkeypatch.setenv('WORKER_STUB_FEATURES', 'rolling')
    p = FP.Pool(QuotaRP(R), f'pool:{FARM}')
    try:
        p.begin(1)
        wait(lambda: 0 in fake.ckpts and p.st.get('selfplay_put'), 'gen 0 registered')
    finally:
        p.close()
        p.th.join(10)
    puts = [b for m, pth, b in fake.calls if m == 'PUT' and pth == f'/v1/admin/run/{FARM}']
    sp = [b['selfplay'] for b in puts if b.get('selfplay')]
    assert sp
    if setting == 'default':
        assert all(s['rolling'] == {'inflight': 'auto', 'gpu_inflight': 'auto'} for s in sp)
        assert 'the worker build plays rolling jobs' in '\n'.join(R.lines)
    else:
        assert all('rolling' not in s for s in sp)


class StaleRP(QuotaRP):
    def __init__(self, R, it):
        super().__init__(R)
        self.it = it

    def pool_iteration(self):
        return self.it


def _held(sd, nets, gid, machine='m_a'):
    """A held game (as Pool._chunk keeps it: sparse rows) of samples `sd` whose rows' networks are `nets`."""
    s = {k: np.array(v) for k, v in sd.items()}
    s['net'] = np.asarray(nets, s['net'].dtype)
    s['xs'] = FP._sparse_rows(s)
    del s['x']
    return {'gid': gid, 'machine': machine, 'net': int(min(nets)), 's': s, 'rows': len(nets), 'replay_s': 0.0}


@pytest.mark.parametrize('rolling', [False, True])
def test_staleness_per_row_with_rolling(pool, rolling):
    """Iteration 3, max_stale 1: rows of a network < 1 are stale. Classic (pool_rolling off): a game is dropped when its
    oldest row is stale (as before). Rolling: only the stale rows are dropped, the rest of the game kept (its shard rows
    == the game's newer rows written directly), the game dropped only when none is left; the staleness histogram
    counts the kept rows."""
    from zero.protocol import take_rows
    fake, R, _ = pool
    if rolling:
        R.cfg['pool_rolling'] = 'auto'
    games = [sd for _, _, sd in farm_games(8, FP.coordinator_seed(FARM)) if sd is not None and len(sd['player']) >= 4][:3]
    assert len(games) == 3
    na, nc = len(games[0]['player']), len(games[2]['player'])
    nets_a = [0] * 2 + [1] * (na - 3) + [2]                  # straddles: 2 stale rows, the rest kept
    nets_b = [0] * len(games[1]['player'])                   # all stale
    nets_c = [2] * nc                                        # fresh
    p = FP.Pool(StaleRP(R, 3), f'pool:{FARM}')
    try:
        with p.mu:
            p.held.extend([_held(games[0], nets_a, 1), _held(games[1], nets_b, 2), _held(games[2], nets_c, 3)])
        p._drain()
        for wr in p.writers.values():
            wr.close()
        cur = p.cur
    finally:
        p.close()
        p.th.join(10)
    d = os.path.join(R.run, 'data', 'iter_0003')
    ref = os.path.join(R.run, 'ref-stale')
    meta = {'game': 'toy', 'features': INFO['num_features'], 'actions': INFO['num_actions'], 'iter': 3, 'source': 'pool',
            'machine': 'm_a', 'farm_run': FARM, **shard_format(R.cfg)}
    w = ShardWriter(ref, 'pool-m_a', rows=R.cfg['shard_rows'], meta=meta)
    for sd, nets in ((games[0], nets_a), (games[2], nets_c)):
        s = {k: np.array(v) for k, v in sd.items()}
        s['net'] = np.asarray(nets, s['net'].dtype)
        if rolling and sd is games[0]:
            s = take_rows(s, 2, na)
        if rolling or sd is games[2]:
            w.add(s)
    w.close()
    want, got = shard_paths(ref), shard_paths(d)
    assert len(want) == len(got) and want
    for a, b in zip(want, got):
        x, y = np.load(a), np.load(b)
        assert sorted(x.files) == sorted(y.files)
        for k in x.files:
            if k != 'meta':
                assert x[k].tobytes() == y[k].tobytes(), k
    if rolling:
        assert (cur['games'], cur['stale_dropped'], cur['stale_rows_dropped']) == (2, 1, 2 + len(nets_b))
        assert cur['rows'] == na - 2 + nc
        assert cur['stale'] == {'1': na - 3, '0': 1 + nc}, cur['stale']
        # (the held games built here carry no single-game count: uncounted, docs/az.md 82)
        assert cur['by_machine'] == {'m_a': {'games': 2, 'rows': na - 2 + nc, 'stale_games': 1,
                                             'stale_rows': 2 + len(nets_b), 'lag': cur['stale'],
                                             'single_games': 0, 'single_uncounted': 2}}
    else:
        assert (cur['games'], cur['stale_dropped'], cur['stale_rows_dropped']) == (1, 2, 0)
        assert cur['stale'] == {'0': nc}
        assert cur['by_machine'] == {}


def test_stale_rows_by_machine_in_metrics_and_log(pool):
    """Rolling (docs/az.md 54.8): the iteration's metrics carry each machine's kept rows, stale rows, wholly stale
    games and lag histogram, and the log names the machines whose rows went stale, worst first; a machine with no
    stale rows is in the metrics but not in the log line. Classic: neither (the metrics' keys as before)."""
    fake, R, _ = pool
    R.cfg['pool_rolling'] = 'auto'
    games = [sd for _, _, sd in farm_games(8, FP.coordinator_seed(FARM)) if sd is not None and len(sd['player']) >= 4][:3]
    na, nb, nc = (len(g['player']) for g in games)
    p = FP.Pool(StaleRP(R, 3), f'pool:{FARM}')
    try:
        with p.mu:
            p.held.extend([_held(games[0], [0] + [2] * (na - 1), 1, 'm_slow'),
                           _held(games[1], [0] * nb, 2, 'm_slow'),
                           _held(games[2], [1] * nc, 3, 'm_fast')])
        p._drain()
        out = p.end_phase(3)
    finally:
        p.close()
        p.th.join(10)
    assert out['stale_rows_dropped'] == 1 + nb and out['stale_dropped'] == 1
    assert out['by_machine'] == {
        'm_slow': {'games': 1, 'rows': na - 1, 'stale_games': 1, 'stale_rows': 1 + nb, 'lag': {'0': na - 1},
                   'single_games': 0, 'single_uncounted': 1},
        'm_fast': {'games': 1, 'rows': nc, 'stale_games': 0, 'stale_rows': 0, 'lag': {'1': nc},
                   'single_games': 0, 'single_uncounted': 1}}
    line = [x for x in R.lines if 'stale rows by machine' in x]
    assert len(line) == 1 and f'm_slow {1 + nb}/{na + nb} (' in line[0] and '1 games whole' in line[0], line
    assert 'm_fast' not in line[0]


def test_keep_rows_is_take_rows_for_any_rows():
    """keep_rows (rolling staleness): any set of a sample dict's rows == the concatenation of protocol.take_rows of
    their runs, the variable-length rows' CSRs (tails, pointer overrides: toy_tail) and sparse features included."""
    from test_tail_shards import WIDTHS as widths, samples
    from zero.data import SparseRows
    from zero.protocol import concat_samples, take_rows
    s = samples(n_games=3)
    assert 't_off' in s and 'ov_off' in s and len(s['player']) > 12
    n = len(s['player'])
    for rows in ([0, 2, 3, n - 1], list(range(3, n)), [n // 2], list(range(n))):
        runs, a = [], rows[0]
        for i in range(1, len(rows) + 1):
            if i == len(rows) or rows[i] != rows[i - 1] + 1:
                runs.append((a, rows[i - 1] + 1))
                if i < len(rows):
                    a = rows[i]
        want = concat_samples([take_rows(s, x, y, widths) for x, y in runs])
        got = FP.keep_rows(s, rows, widths)
        assert sorted(got) == sorted(want)
        for k in want:
            g, wv = np.asarray(got[k]), np.asarray(want[k])
            assert g.dtype == wv.dtype and g.shape == wv.shape and g.tobytes() == wv.tobytes(), (rows, k)
        sp = dict(s, xs=SparseRows.from_dense(s['x'], s['x'].shape[1]))
        del sp['x']
        got = FP.keep_rows(sp, rows, widths)
        assert got['xs'].dense(np.arange(len(rows))).tobytes() == want['x'].astype(np.float16).tobytes()


# ------------------------------------------------------------------ definitive refusals vs transient errors (az.md 70)
def test_the_settings_check_names_what_the_worker_refuses(tmp_path, monkeypatch):
    """docs/az.md 70: play_settings' refusals are definitive (farm_pool.Refused, a SystemExit) and name what was refused
    - each key the build calls unknown, with its status - and the fix; a missing executable or another build is refused
    the same way (never a SystemExit the pool's thread would retry forever)."""
    monkeypatch.setenv('WORKER_STUB_BUILD', BUILD)
    monkeypatch.delenv('WORKER_STUB_FEATURES', raising=False)
    cfg = dict(DEFAULTS, game='toy', players=[2], spec='')
    play = FP.play_settings(STUB, BUILD, cfg, str(tmp_path / 'ok'))
    key = next(k for k in play if k != 'game')
    monkeypatch.setenv('WORKER_STUB_UNKNOWN', key)
    with pytest.raises(FP.Refused) as e:
        FP.play_settings(STUB, BUILD, cfg, str(tmp_path / 'bad'), lambda m: None)
    assert f'{key} (unknown)' in e.value.reason and 'refuses the run\'s settings' in e.value.reason
    assert 'farm_release.py release' in e.value.fix and e.value.detail and isinstance(e.value, SystemExit)
    monkeypatch.delenv('WORKER_STUB_UNKNOWN')
    for worker, build, what in ((str(tmp_path / 'nowhere.exe'), BUILD, 'not an executable on this machine'),
                                ('', BUILD, 'not an executable on this machine'),
                                (STUB, 'c' * 24, f'not the self-play worker build {"c" * 24}')):
        with pytest.raises(FP.Refused, match=what):
            FP.play_settings(worker, build, cfg, str(tmp_path / 'w'))
    assert FP.refusal_summary({'failures': ['a', 'b'], 'settings': [{'key': 'a', 'status': 'unknown'}],
                               'driver_error': 'boom'}) == 'a (unknown), b (refused), driver error: boom'
    assert FP.refusal_summary(None, ' some text \n') == 'some text'


def test_a_refusing_worker_build_refuses_the_runs_start(pool, monkeypatch):
    """docs/az.md 70 (the Bauble A/B's pool retried 'refused' forever while the run played desktop-only): a new pool's
    settings check runs at its construction - the run's start - and a definitive refusal propagates (zero.run: exit 78)
    with nothing put on the farm; an answer that is not definitive (the check could not run) is left to the thread."""
    from zero.remoteplay import RemotePlay
    fake, R, published = pool

    def refuse(worker, build, cfg, d, log=None):
        raise FP.Refused(f'worker build {build} refuses the run\'s settings for self-play: bauble_memory (unknown)',
                         detail='the check-config answer')
    monkeypatch.setattr(FP, 'play_settings', refuse)
    with pytest.raises(FP.Refused, match='bauble_memory'):
        RemotePlay(R, R.cfg['selfplay_remote'])
    assert not fake.calls and not published
    lines = '\n'.join(R.lines)
    assert 'REFUSED at the run\'s start' in lines and 'the check-config answer' in lines and 'Fix: ' in lines
    calls = []

    def flaky(worker, build, cfg, d, log=None):
        calls.append(1)
        if len(calls) == 1:
            raise OSError('the worker could not start now')
        return {'game': 'toy', 'spec': '', 'players': [2]}
    monkeypatch.setattr(FP, 'play_settings', flaky)
    p = FP.Pool(QuotaRP(R), f'pool:{FARM}')
    try:
        assert 'could not run now' in R.lines[-1] and p.st.get('play') is None
        p.begin(1)
        wait(lambda: 0 in fake.ckpts, 'gen 0 registered: the thread checked again')
        assert p.stopped is None and len(calls) == 2
    finally:
        p.close()
        p.th.join(10)
    # a resumed pool keeps its template: no check at its start (a live run's restart is unchanged)
    monkeypatch.setattr(FP, 'play_settings', refuse)
    p = FP.Pool(QuotaRP(R), f'pool:{FARM}')
    p.close()
    p.th.join(10)


@pytest.mark.parametrize('cause', ['alternates', 'phase'])
def test_a_definitive_refusal_on_the_thread_stops_the_pool_loudly(pool, monkeypatch, cause):
    """docs/az.md 70: a definitive refusal met on the pool's thread - a coordinator manifest refusing an alternate
    (zero.farm_def's SystemExit, made definitive), a phase spec's settings the build refuses - stops the pool: not
    retried; the log says STOPPED with the fix, again at every iteration's end; the metrics (`stopped`, `error`),
    progress.json's state and the state file carry it; nothing more is published. A restart clears it."""
    fake, R, published = pool
    tries = []
    if cause == 'alternates':
        def alts(client, build, runtime, alt_builds, vendor=None):
            tries.append(1)
            raise SystemExit(f'alternate {"d" * 24} is a \'runtime\' build, not a worker')
        monkeypatch.setattr(FD, 'run_alternates', alts)
    else:
        def play(worker, build, cfg, d, log=None):
            if cfg['spec']:
                tries.append(1)
                raise FP.Refused('worker build refuses the phase spec\'s settings: food (unknown)')
            return {'game': 'toy', 'spec': '', 'players': [2]}
        monkeypatch.setattr(FP, 'play_settings', play)
    p = FP.Pool(QuotaRP(R), f'pool:{FARM}')
    try:
        p.begin(1, spec='{"food": [20, 0]}' if cause == 'phase' else None)
        wait(lambda: p.stopped is not None, 'the pool stopped')
        p.th.join(10)
        assert not p.th.is_alive() and len(tries) == 1, 'never retried'
        time.sleep(0.2)
        assert len(tries) == 1 and not fake.ckpts
        why = 'pool_alternates: alternate' if cause == 'alternates' else 'food (unknown)'
        assert why in p.stopped['reason'] and p.error.startswith('STOPPED (refused)')
        pr = p.progress()
        assert pr['state'] == 'stopped' and why in pr['stopped']['reason'] and pr['stopped']['fix']
        out = p.end_phase(1)
        assert why in out['stopped']['reason'] and out['error'].startswith('STOPPED')
        lines = '\n'.join(R.lines)
        assert 'STOPPED - a definitive refusal, not retried' in lines and 'WITHOUT the farm' in lines
        assert 'STOPPED since' in R.lines[-1] and "iteration 1's games all came from this machine" in R.lines[-1]
        assert 'STOPPED - refused' in p.describe()
        st = json.load(open(os.path.join(R.run, 'pool', FARM, 'state.json')))
        assert why in st['stopped']['reason']
    finally:
        p.close()
        p.th.join(10)
    p = FP.Pool(QuotaRP(R), f'pool:{FARM}')    # (a restart - once fixed - tries the pool again)
    try:
        assert p.stopped is None and 'stopped' not in json.load(open(os.path.join(R.run, 'pool', FARM, 'state.json')))
    finally:
        p.close()
        p.th.join(10)


def test_transient_errors_keep_retrying(pool, monkeypatch):
    """docs/az.md 70: a coordinator that answers 503 is a transient error - logged 'error (retried ...)', the pool keeps
    going and publishes once the coordinator answers; never stopped."""
    fake, R, published = pool
    down = {'n': 3}
    real = Fake.__call__

    def flaky(self, method, url, headers, data):
        if method == 'PUT' and urlparse(url).path == f'/v1/admin/run/{FARM}' and down['n'] > 0:
            down['n'] -= 1
            return 503, b'{"error": "unavailable"}'
        return real(self, method, url, headers, data)
    monkeypatch.setattr(Fake, '__call__', flaky)
    p = FP.Pool(QuotaRP(R), f'pool:{FARM}')
    try:
        p.begin(1)
        wait(lambda: 0 in fake.ckpts, 'gen 0 registered after the coordinator came back')
        assert p.stopped is None and p.error is None and down['n'] == 0
        assert sum('error (retried' in x for x in R.lines) == 3, R.lines
    finally:
        p.close()
        p.th.join(10)


def test_a_torch_alternate_plays_the_weights_variant(pool, monkeypatch):
    """The farm's torch runtime (docs/az.md 80): an alternate whose pack is opted in (`opt_in`: when.opt_in) is named the
    'weights' variant (model-<name>.pt, uploaded under that key, signed and registered as any variant), every other GPU
    alternate a graph variant as before; a 'weights' variant takes no vendor and is never a graph alternate's; an opted-in
    alternate without a 'weights' variant refuses the pool (its worker plays nothing else)."""
    fake, R, published = pool
    w = {'manifest': 1, 'kind': 'worker', 'version': 'toy-test', 'game': 'zero-toy', 'entry': 'w.exe', 'files': []}
    (rt, rt_raw), (cuda, cuda_raw), (tp, tp_raw) = _manifests(
        {'manifest': 1, 'kind': 'runtime', 'version': 'cpu-test', 'files': []},
        {'manifest': 1, 'kind': 'runtime', 'version': 'cuda-test', 'min_agent': '0.2.10',
         'gpu': {'vendor': 'nvidia', 'min_driver': '527.41', 'providers': ['cuda']}, 'files': []},
        {'manifest': 1, 'kind': 'runtime', 'version': 'torch-test', 'min_agent': '0.2.10', 'opt_in': 'torch',
         'gpu': {'vendor': 'nvidia', 'min_driver': '528.33', 'providers': ['torch-cuda']}, 'files': []})
    (build, build_raw), (alt, alt_raw), (talt, talt_raw) = _manifests(
        dict(w, requires_runtime=rt), dict(w, requires_runtime=cuda), dict(w, requires_runtime=tp, entry='zf-pyshim.exe'))
    for bid, raw in ((rt, rt_raw), (cuda, cuda_raw), (tp, tp_raw), (build, build_raw), (alt, alt_raw), (talt, talt_raw)):
        fake.objects[f'builds/{bid}/manifest.json'] = raw
    made = []

    def make(self, form, src, dst, ckpt=None, gen=None):
        made.append((form, os.path.basename(dst)))
        with open(dst, 'wb') as f:
            f.write(form.encode() + b' of ' + open(src, 'rb').read())
    monkeypatch.setattr(FP.Pool, '_make_variant', make)
    for v in ('torch=weights@nvidia', 'a=weights,b=weights'):
        with pytest.raises(ValueError):
            FP.variant_setting(v)
    vs = FP.variant_setting('gpu=fp16,torch=weights')
    assert vs == [('gpu', 'fp16', None), ('torch', 'weights', None)]
    assert (FP.variant_of(vs, 'nvidia'), FP.variant_of(vs, 'nvidia', 'torch'), FP.variant_of(vs, 'amd')) == ('gpu', 'torch', 'gpu')
    assert FP.variant_of(FP.variant_setting('torch=weights'), 'nvidia') is None
    assert FP.variant_file('torch', 'weights') == 'model-torch.pt' and FP.variant_file('gpu', 'fp16') == 'model-gpu.onnx'
    name = f'pool:{FARM}'
    R.cfg.update(pool_build=build, pool_runtime=rt, pool_alternates=f'{talt},{alt}', pool_variants='gpu=fp16,torch=weights')
    p = FP.Pool(QuotaRP(R), name)
    try:
        p.begin(1)
        wait(lambda: 0 in fake.ckpts, 'gen 0 registered')
    finally:
        p.close()
        p.th.join(10)
    assert made == [('fp16', 'model-gpu.onnx'), ('weights', 'model-torch.pt')]
    key = f'ckpt/{FARM}/0/model-torch.pt'
    sha = hashlib.sha256(fake.objects[key]).hexdigest()
    assert fake.ckpts[0]['variants']['torch'] == {'model': key, 'sha256': sha}
    assert published[-1]['checkpoints']['0']['variants']['torch'] == {'model_sha256': sha, 'model_size': len(fake.objects[key])}
    FD.validate(published[-1])
    puts = [json.loads(d) for m, pth, d in fake.raw if m == 'PUT' and pth == f'/v1/admin/run/{FARM}']
    assert puts[-1]['alternates'] == [
        {'build_id': talt, 'runtime': tp, 'when': {'vendor': 'nvidia', 'opt_in': 'torch'}, 'model': 'torch'},
        {'build_id': alt, 'runtime': cuda, 'when': {'vendor': 'nvidia'}, 'model': 'gpu'}]
    # an opted-in alternate without a weights variant: refused (a definitive answer: the pool stops)
    R.cfg.update(pool_variants='gpu=fp16')
    p = FP.Pool(QuotaRP(R), name)
    try:
        p.begin(2)
        wait(lambda: p.stopped, 'the pool stopped')
    finally:
        p.close()
        p.th.join(10)
    assert 'weights' in str(p.stopped)


def test_the_weights_variant_is_the_checkpoints_network(tmp_path):
    """Pool._make_variant('weights'): zero.torch_weights.export of the gen's checkpoint with the run's inference settings."""
    import torch
    from zero import torch_weights as TW
    from zero.net import make_net, save
    from zero import games as G
    torch.manual_seed(0)
    ck = str(tmp_path / 'iter_0007.pt')
    save(make_net(G.info('toy'), 'toy', 'mlp', 8, 1), ck, {'iter': 7})

    class P:
        R = type('R', (), {'cfg': {'infer_precision': 'bf16', 'infer_token_chunks': 0}})()
    FP.Pool._make_variant(P(), 'weights', None, str(tmp_path / 'model-torch.pt'), ckpt=ck, gen=7)
    d = TW.read(str(tmp_path / 'model-torch.pt'))
    assert d['gen'] == 7 and d['infer']['precision'] == 'bf16'


def test_variant_forms_export_their_graph(tmp_path, monkeypatch):
    """docs/az.md 79: a re-exported variant form exports the gen's checkpoint as its graph (`_REEXPORT`: 'fixed-fp16' /
    'fixed' graph 'fast-fixed', 'matmul-fp16' / 'matmul' graph 'fast-matmul') and the '-fp16' forms convert it to
    float16; 'fp16' converts the gen's graph."""
    from zero import farm_h2h as FH, onnx_export as OX
    calls = []

    def export_cached(ckpt, gen, out_dir, game, spec, cache_dir, ckpt_id, checkpoint_iter=None, graph=''):
        os.makedirs(out_dir, exist_ok=True)
        m = os.path.join(out_dir, 'model.onnx')
        open(m, 'wb').write(graph.encode())
        calls.append(('export', graph))
        return {'model': m}

    def to_float16(src, dst):
        open(dst, 'wb').write(b'fp16 ' + open(src, 'rb').read())
        calls.append(('fp16', os.path.basename(src)))
    monkeypatch.setattr(FH, 'export_cached', export_cached)
    monkeypatch.setattr(OX, 'to_float16', to_float16)
    from zero import games as G
    monkeypatch.setattr(G, 'spec_json', lambda s: s)

    class R:
        cfg = {'game': 'toy', 'spec': ''}
    pool = FP.Pool.__new__(FP.Pool)
    pool.R, pool.dir, pool.farm = R(), str(tmp_path), 'f'
    src = tmp_path / 'model.onnx'
    src.write_bytes(b'gen')
    want = {'fixed-fp16': b'fp16 fast-fixed', 'fixed': b'fast-fixed', 'matmul-fp16': b'fp16 fast-matmul',
            'matmul': b'fast-matmul', 'fp16': b'fp16 gen'}
    for form, body in want.items():
        dst = tmp_path / f'model-{form}.onnx'
        pool._make_variant(form, str(src), str(dst), ckpt='ck.pt', gen=3)
        assert dst.read_bytes() == body, form
    assert set(FP._REEXPORT) | {'fp16', FP.WEIGHTS_FORM} == set(FP.VARIANT_FORMS)
    with pytest.raises(ValueError, match='variant form'):
        pool._make_variant('nope', str(src), str(tmp_path / 'x.onnx'))
