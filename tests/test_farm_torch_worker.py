"""The farm's torch worker (zero.farm_torch_worker, docs/az.md 80) on the toy and a small CPU network: aw/1's hello before
torch, a job's records replayed by the trainer's path equal to the trainer's local self-play rows (fp32, deterministic
batches), the model refusal, the self-test, a rolling job's checkpoint / yield / resume / extend / finish, quit, a failed
resume, and the torch-weights/1 file."""
import importlib.util
import json
import os
import queue
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
import torch

from zero import farm_torch_worker as W, games as G, torch_weights as TW
from zero.net import make_net, save
from zero.run import DEFAULTS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = 4242


def gate_tool():
    spec = importlib.util.spec_from_file_location('torch_worker_gate', os.path.join(ROOT, 'tools', 'torch_worker_gate.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def settings(**kw):
    s = dict(DEFAULTS)
    s.update(game='toy', spec='', players=[2], conc=6, threads=1, groups=1, sims=12, sims_fast=4, shard_rows=40)
    s.update(kw)
    return json.loads(json.dumps(s, default=str))


def net(path, seed=0, it=3, cfg=None):
    torch.manual_seed(seed)
    m = make_net(G.info('toy'), 'toy', 'mlp', 16, 1)
    save(m, path, {'iter': it})
    return TW.export(path, path.replace('.pt', '-torch.pt'), cfg or {'infer_precision': 'fp32'}, gen=it)


class Cap:
    """The worker's events, kept; `wait(pred)` until one matches."""

    def __init__(self):
        self.ev = []
        self.cv = threading.Condition()

    def event(self, ev, **kw):
        with self.cv:
            self.ev.append(json.loads(json.dumps(dict(ev=ev, **kw))))
            self.cv.notify_all()

    def log(self, msg):
        pass

    def wait(self, pred, timeout=120):
        t0 = time.time()
        with self.cv:
            while True:
                hit = [e for e in self.ev if pred(e)]
                if hit:
                    return hit[0]
                left = timeout - (time.time() - t0)
                if left <= 0:
                    raise AssertionError(f'no such event within {timeout} s; events: {[e["ev"] for e in self.ev]}')
                self.cv.wait(left)

    def of(self, ev):
        with self.cv:
            return [e for e in self.ev if e['ev'] == ev]


def serve(tmp_path, monkeypatch, job):
    """The worker on a thread in `tmp_path` (its cwd), the job sent -> (events, the control queue, the thread, rc box)."""
    monkeypatch.chdir(tmp_path)
    out, q, box = Cap(), queue.Queue(), {}
    q.put(job)
    th = threading.Thread(target=lambda: box.update(rc=W.serve(str(tmp_path), 'zero', out=out, stdin_q=q)), daemon=True)
    th.start()
    return out, q, th, box


def job_line(model, **kw):
    j = {'op': 'job', 'lease_id': 'L', 'kind': 'selfplay', 'settings': settings(), 'games': 8, 'gid_base': 20,
         'seed': SEED, 'model': model, 'reference': None, 'threads': 1, 'out_dir': 'out', 'device': 'cpu'}
    j.update(kw)
    return j


def test_hello_comes_before_torch_is_imported(tmp_path):
    code = ('import sys; sys.path.insert(0, sys.argv[1]); from zero import farm_torch_worker as W; '
            'h = W.hello(W.build_id(sys.argv[2]), "zero"); print("torch" in sys.modules, "numpy" in sys.modules); '
            'print(__import__("json").dumps(h))')
    p = subprocess.run([sys.executable, '-c', code, os.path.join(ROOT, 'python'), str(tmp_path)], capture_output=True,
                       text=True, check=True)
    flags, h = p.stdout.splitlines()
    assert flags == 'False False'
    h = json.loads(h)
    assert h['aw'] == 1 and h['kinds'] == ['selfplay'] and h['zero_onnx'] == [] and h['models'] == ['torch-weights/1']
    assert 'rolling' in h['features'] and h['build_id'] == 'unsigned-dev'
    (tmp_path / 'manifest.json').write_bytes(b'{"x": 1}')
    import hashlib
    assert W.build_id(str(tmp_path)) == hashlib.sha256(b'{"x": 1}').hexdigest()[:24]


def test_quit_before_a_job(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out, q = Cap(), queue.Queue()
    for m in ({'op': 'ping'}, {'op': 'yield'}, {'op': 'quit'}):
        q.put(m)
    assert W.serve(str(tmp_path), 'zero', out=out, stdin_q=q) == 0
    assert [e['ev'] for e in out.ev] == ['hello', 'status', 'yielded', 'end'] and out.ev[-1]['reason'] == 'quit'


def test_a_jobs_records_replay_to_the_trainers_rows(tmp_path, monkeypatch):
    model = net(str(tmp_path / 'iter_0003.pt'))
    out, q, th, box = serve(tmp_path, monkeypatch, job_line(model, gen=3, groups=2, threads=2))
    th.join(300)
    assert box.get('rc') == 0, out.ev[-3:]
    end = out.ev[-1]
    assert end['ev'] == 'end' and end['reason'] == 'done' and end['unfinished'] == {'gids': []}
    assert end['stats']['provider'] == 'torch-cpu' and end['stats']['games'] == 8
    recs = out.of('records')
    assert recs and sum(r['games'] for r in recs) == 8 and all(r['gen'] == 3 for r in recs)
    assert sorted(g for r in recs for a, b in r['gids'] for g in range(a, b)) == list(range(20, 28))
    assert sum(r['n'] for r in out.of('fin')) == 8
    T = gate_tool()
    cfg = W.job_settings(settings(), 2, None, 2)
    got, probs, heads = T.replay_files(str(tmp_path / 'out'), 'toy', False, SEED)
    assert not probs and {g for g, _ in got} == set(range(20, 28))
    assert all(h['build_id'] == 'unsigned-dev' and h['lease'] == 'L' and h['records'] == 1 for h in heads)
    want = T.trainer_rows(cfg, str(tmp_path / 'iter_0003.pt'), 3, 8, SEED, 20, 'cpu', str(tmp_path / 'trainer'))
    for (g, _), s in got.items():
        ok, why = T.same(s, want[g][1])
        assert ok, f'game {g}: {why}'


def test_an_onnx_model_is_refused(tmp_path, monkeypatch):
    (tmp_path / 'model.onnx').write_bytes(b'\x08\x07\x12\x07pytorch')
    out, q, th, box = serve(tmp_path, monkeypatch, job_line(str(tmp_path / 'model.onnx'), gen=3))
    th.join(60)
    assert box['rc'] == 1
    e = out.of('error')[-1]
    assert e['fatal'] and 'torch-weights/1' in e['message']


def test_a_wrong_sha256_is_refused(tmp_path, monkeypatch):
    model = net(str(tmp_path / 'iter_0003.pt'))
    out, q, th, box = serve(tmp_path, monkeypatch, job_line(model, sha256='0' * 64))
    th.join(60)
    assert box['rc'] == 1 and 'sha256' in out.of('error')[-1]['message']


def reference(path, ckpt, n_batches=4):
    """A reference set as zero.onnx_export writes one: recorded sparse batches of a toy driver and torch's fp32 answers."""
    from zero.infer import NetEvaluator, drive
    from zero.net import load
    m, _ = load(ckpt, 'cpu', game='toy')
    ev = NetEvaluator(m, 'cpu')
    keep = []

    class Rec:
        def __call__(self, lb):
            r = ev(lb)
            if len(keep) < n_batches:
                keep.append(({k: np.array(lb.a[k]) for k in ('xs_off', 'xs_idx', 'xs_val', 'n_players', 'extra', 'opt_off',
                                                              'opt_action')}, [np.array(x) for x in r]))
            return r
    seat = G.nn_seat('m', 8)
    drv = G.Driver('toy', [[seat, seat]], spec='', concurrency=4, seed=1, threads=1, groups=1, sparse=True)
    drive(drv, {'m': Rec()})
    cat = lambda xs: np.concatenate(xs)  # noqa: E731
    xo, oo, bo = [0], [0], [0]
    for b, _ in keep:
        xo += list(xo[-1] + b['xs_off'][1:])
        oo += list(oo[-1] + b['opt_off'][1:])
        bo.append(bo[-1] + len(b['n_players']))
    meta = {'zero_onnx': 1, 'game': 'toy', 'features': int(G.info('toy')['num_features']), 'rows': bo[-1]}
    np.savez(path, meta=json.dumps(meta), xs_off=np.array(xo, np.int64), xs_idx=cat([b['xs_idx'] for b, _ in keep]).astype(np.int32),
             xs_val=cat([b['xs_val'] for b, _ in keep]).astype(np.float32),
             n_players=cat([b['n_players'] for b, _ in keep]).astype(np.int64),
             extra=cat([b['extra'] for b, _ in keep]).astype(np.uint8), opt_off=np.array(oo, np.int64),
             opt_action=cat([b['opt_action'] for b, _ in keep]).astype(np.int32), batch_off=np.array(bo, np.int64),
             priors=cat([r[0] for _, r in keep]), value=cat([r[1] for _, r in keep]), margin=cat([r[2] for _, r in keep]),
             aux=np.zeros((0, 0), np.float32))
    return path


def test_the_self_test_passes_and_a_wrong_reference_fails(tmp_path, monkeypatch):
    model = net(str(tmp_path / 'iter_0003.pt'))
    ref = reference(str(tmp_path / 'reference.npz'), str(tmp_path / 'iter_0003.pt'))
    out, q, th, box = serve(tmp_path, monkeypatch, job_line(model, reference=ref, games=2))
    th.join(120)
    assert box['rc'] == 0
    st = out.of('selftest')
    assert len(st) == 1 and st[0]['ok'] and st[0]['deterministic'] and st[0]['provider'] == 'torch-cpu'
    assert st[0]['max_abs'] < 1e-5 and st[0]['rows'] > 0
    with np.load(ref) as z:
        d = {k: z[k] for k in z.files}
    d['priors'] = d['priors'] + np.float32(0.01)
    np.savez(str(tmp_path / 'bad.npz'), **d)
    out, q, th, box = serve(tmp_path, monkeypatch, job_line(model, reference=str(tmp_path / 'bad.npz'), games=2, out_dir='o2'))
    th.join(120)
    assert box['rc'] == 1 and not out.of('selftest')[0]['ok'] and 'self-test failed' in out.of('error')[-1]['message']


def test_rolling_checkpoint_yield_resume_extend_finish(tmp_path, monkeypatch):
    m3 = net(str(tmp_path / 'iter_0003.pt'), seed=0, it=3)
    m4 = net(str(tmp_path / 'iter_0004.pt'), seed=1, it=4)
    ref4 = reference(str(tmp_path / 'ref4.npz'), str(tmp_path / 'iter_0004.pt'))
    out, q, th, box = serve(tmp_path, monkeypatch, job_line(m3, games=6, rolling=True, flush_s=0.5, status_s=0.5,
                                                             settings=settings(conc=3, shard_rows=100000)))
    out.wait(lambda e: e['ev'] == 'fin')
    q.put({'op': 'checkpoint', 'gen': 4, 'model': m4, 'reference': ref4})
    out.wait(lambda e: e['ev'] == 'selftest' and e.get('gen') == 4)
    q.put({'op': 'yield'})
    out.wait(lambda e: e['ev'] == 'yielded')
    n = len(out.of('fin'))
    time.sleep(0.5)
    assert len(out.of('fin')) == n, 'games finished while yielded'
    q.put({'op': 'resume'})
    out.wait(lambda e: e['ev'] == 'resumed')
    out.wait(lambda e: e['ev'] == 'low')
    q.put({'op': 'extend', 'games': 10})
    out.wait(lambda e: e['ev'] == 'low' and e['games'] == 10)
    out.wait(lambda e: e['ev'] == 'records' and any(b > 26 for _, b in e['gids']), timeout=180)
    q.put({'op': 'finish'})
    th.join(300)
    assert box['rc'] == 0
    end = out.ev[-1]
    assert end['reason'] == 'finish' and end['unfinished'] == {'gids': []}, end
    assert end['stats']['yields'] == 1
    T = gate_tool()
    got, probs, heads = T.replay_files(str(tmp_path / 'out'), 'toy', False, SEED)
    assert not probs and {g for g, _ in got} == set(range(20, 30))
    nets = set()
    for s in got.values():
        if s is not None:
            nets |= set(int(x) for x in s['net'])
    assert nets == {3, 4}, nets
    assert min(h['gen'] for h in heads) == 3 and max(h['gen'] for h in heads) >= 3


def test_quit_drops_the_games_in_flight(tmp_path, monkeypatch):
    m3 = net(str(tmp_path / 'iter_0003.pt'))
    out, q, th, box = serve(tmp_path, monkeypatch, job_line(m3, games=30, rolling=True, settings=settings(conc=4)))
    out.wait(lambda e: e['ev'] == 'fin')
    q.put({'op': 'quit'})
    th.join(120)
    assert box['rc'] == 0
    end = out.ev[-1]
    done = sum(r['games'] for r in out.of('records'))
    assert end['reason'] == 'quit' and done == end['stats']['games']
    left = sum(b - a for a, b in end['unfinished']['gids'])
    assert left == 30 - done and left > 0


def test_a_failed_resume_is_fatal(tmp_path, monkeypatch):
    m3 = net(str(tmp_path / 'iter_0003.pt'))
    calls = {'n': 0}
    real = W.Job._evaluator

    def flaky(self, d, inf):
        calls['n'] += 1
        if calls['n'] > 1:
            raise RuntimeError('CUBLAS_STATUS_ALLOC_FAILED (test)')
        return real(self, d, inf)
    monkeypatch.setattr(W.Job, '_evaluator', flaky)
    out, q, th, box = serve(tmp_path, monkeypatch, job_line(m3, games=40, rolling=True, settings=settings(conc=4)))
    out.wait(lambda e: e['ev'] == 'fin')
    q.put({'op': 'yield'})
    out.wait(lambda e: e['ev'] == 'yielded')
    q.put({'op': 'resume'})
    th.join(120)
    assert box['rc'] == 1 and not out.of('resumed')
    e = out.of('error')[-1]
    assert e['fatal'] and 'resume' in e['message'] and 'CUBLAS' in e['message']


def test_torch_weights_round_trip(tmp_path):
    p = str(tmp_path / 'iter_0005.pt')
    w = net(p, it=5, cfg={'infer_precision': 'bf16', 'infer_token_chunks': 2, 'infer_workers': 1, 'torch_threads': 2})
    d = torch.load(w, weights_only=True)
    assert d['format'] == 'torch-weights/1' and d['gen'] == 5 and set(d) >= {'net_config', 'state_dict', 'infer'}
    assert d['infer'] == {'precision': 'bf16', 'token_chunks': 2, 'workers': 1, 'torch_threads': 2}
    ck = torch.load(p, weights_only=False)
    assert 'optimizer' not in d and all(torch.equal(ck['state'][k], d['state_dict'][k]) for k in ck['state'])
    m, inf = TW.load(w, 'cpu', game='toy')
    from zero.net import load
    m0, _ = load(p, 'cpu', game='toy')
    x = torch.rand(3, m.features)
    n = torch.full((3,), 2, dtype=torch.long)
    for a, b in zip(m(x, n), m0(x, n)):
        assert torch.equal(a, b)
    (tmp_path / 'g.onnx').write_bytes(b'\x08\x07\x12\x07pytorch')
    with pytest.raises(TW.NotTorchWeights):
        TW.read(str(tmp_path / 'g.onnx'))
    with pytest.raises(TW.NotTorchWeights):
        TW.read(p)                        # (a checkpoint is not the variant: weights_only refuses it or its format)


# ---------------------------------------------------------------- samples without rows (docs/az.md 81.2, search.md 2.22)
def _traced(rows, n=12):
    """`n` traced toy games of a rolling driver, the samples' rows on or off -> {gid: (record text, nets)}, the last
    samples dict's keys."""
    from zero.infer import UniformEvaluator, drive
    seat = G.nn_seat('m', 8, selfplay=True, sims_fast=2, p_full=0.5, view_samples=0.5)
    drv = G.Driver('toy', [[seat, seat]], concurrency=4, seed=SEED, record=True, threads=1, groups=1, rolling=True, aux=True)
    drv.set_trace(True)
    if not rows:
        drv.set_sample_rows(False)
    out, keys = {}, None
    while len(out) < n:
        drv.resume(n - len(out), 0)
        drive(drv, {'m': UniformEvaluator()})
        res, texts, s = drv.take_game_records()
        keys, at = set(s), 0
        for r, t in zip(res, texts):
            k = int(r['samples'])
            out[int(r['gid'])] = (t, [int(x) for x in s['net'][at:at + k]])
            at += k
        assert at == len(s['net'])
    return out, keys, drv


def test_a_driver_without_sample_rows_gives_the_same_records_and_no_rows():
    """`SearchDriver.set_sample_rows(False)`: the games' records (and their samples' networks) are the driver's with
    rows, text for text; `take_game_records`' samples are their `net` only - no array of rows is made -, and the calls
    that give rows refuse. Off unless asked (the default driver's dict has its rows); refused once games started."""
    a, ka, _ = _traced(True)
    b, kb, drv = _traced(False)
    assert a == b and len(a) >= 12 and any(n for _, n in a.values())
    assert {'x', 'pi', 'z', 'net'} <= ka and kb == {'net'}
    for take in (drv.take_samples, drv.take_records):
        with pytest.raises(ValueError, match='no rows'):
            take()
    with pytest.raises(ValueError, match='before the first resume'):
        drv.set_sample_rows(True)


def test_the_worker_makes_no_sample_rows(tmp_path, monkeypatch):
    """The torch worker's driver is asked for samples without rows (docs/az.md 81.2: a finished game's rows, dense, were
    made twice on the driving thread only to be dropped - ~200 MB a finished MTG best-of-three): every samples dict it
    takes holds `net` alone, and the job's records are whole (test_a_jobs_records_replay_to_the_trainers_rows)."""
    from zero.run import Run
    seen = []

    class Spy:
        def __init__(self, d):
            self._d = d

        def __getattr__(self, k):
            return getattr(self._d, k)

        def take_game_records(self):
            rows, texts, s = self._d.take_game_records()
            if s is not None:
                seen.append(set(s))
            return rows, texts, s
    real = Run.driver
    monkeypatch.setattr(Run, 'driver', lambda self, *a, **k: Spy(real(self, *a, **k)))
    out, q, th, box = serve(tmp_path, monkeypatch, job_line(None, uniform=True))
    th.join(300)
    assert box.get('rc') == 0, out.ev[-3:]
    assert sum(r['games'] for r in out.of('records')) == 8
    assert seen and all(k == {'net'} for k in seen), seen


# ---------------------------------------------------------------- one CUDA graph capture at a time (docs/az.md 81.3)
OOM = ('CUDA out of memory. Tried to allocate 26.00 MiB. GPU 0 has a total capacity of 31.84 GiB of which 25.65 GiB is '
       'free. Of the allocated memory 3.71 GiB is allocated by PyTorch, with 716.55 MiB allocated in private pools (e.g., '
       'CUDA Graphs), and 546.84 MiB is reserved by PyTorch but unallocated.')


def test_an_out_of_memory_error_says_which_memory_ran_out():
    """docs/az.md 83: the worker of 2026-11-24 died "CUDA out of memory" with 25 GB of the card free - its job stood at
    its memory limit. The fatal error now says so, the message itself unchanged after the note."""
    assert W._size_mb(OOM, 'Tried to allocate') == 26
    assert round(W._size_mb(OOM, 'of which')) == 26266
    assert W._size_mb(OOM, 'nothing here') is None and W._size_mb('Tried to allocate lots', 'Tried to allocate') is None
    # the job at its limit: that is the cause, whatever the card says
    at = W.oom_note(OOM, {'limit_mb': 11543, 'peak_mb': 11540, 'commit_mb': 11200})
    assert at.startswith("[the job's memory limit refused the allocation, not the GPU: the job's memory limit is 11543 MB, "
                         'its peak 11540 MB, this process commits 11200 MB; the GPU had 26266 MB free] ')
    # room on the card and the job short of its limit (or none): the host's commit limit
    for host in ({'limit_mb': 26000, 'peak_mb': 12000, 'commit_mb': 11000}, {'limit_mb': 0, 'peak_mb': 0, 'commit_mb': 900}, None):
        assert W.oom_note(OOM, host).startswith('[the GPU had room: the host'), host
    assert 'no job memory limit, this process commits 900 MB' in W.oom_note(OOM, {'limit_mb': 0, 'peak_mb': 0, 'commit_mb': 900})
    # a card that is full: the facts only, no other cause named
    full = OOM.replace('25.65 GiB is free', '12.00 MiB is free')
    note = W.oom_note(full, {'limit_mb': 26000, 'peak_mb': 12000, 'commit_mb': 11000})
    assert note.startswith("[the job's memory limit is 26000 MB") and 'refused' not in note and 'the GPU had 12 MB free' in note
    assert W.oom_note(full.replace('25.65', 'x'), None) == '[the GPU had 12 MB free] '
    # a host out-of-memory without the device's numbers, and any other error
    assert W.oom_note('out of memory', None) == ''
    assert W.oom_note('RuntimeError: shape mismatch', {'limit_mb': 100, 'peak_mb': 100, 'commit_mb': 100}) == ''
    # this process's own reading never raises: None (no Windows, no job) or the three numbers
    host = W.host_memory()
    assert host is None or (set(host) == {'limit_mb', 'peak_mb', 'commit_mb'} and all(isinstance(v, int) and v >= 0 for v in host.values()))
    if sys.platform == 'win32' and host is not None:
        assert host['commit_mb'] > 0


def test_a_failed_jobs_out_of_memory_error_carries_the_note(tmp_path, monkeypatch):
    """The job thread's failure reaches the agent as the fatal error, with the note in front of an out-of-memory message
    (`_serve_job`)."""
    class Boom:
        status_s, device = 1e9, None

        def __init__(self, *a, **k):
            pass

        def run(self):
            raise MemoryError(OOM)

    monkeypatch.setattr(W, 'Job', Boom)
    monkeypatch.setattr(W, 'host_memory', lambda: {'limit_mb': 1000, 'peak_mb': 990, 'commit_mb': 950})
    events = []

    class Out:
        def event(self, ev, **kw):
            events.append((ev, kw))

        def log(self, *a, **k):
            pass

    q = queue.Queue()
    q.put(None)
    W._serve_job('{}', str(tmp_path), Out(), q, 'b')
    fatal = [kw['message'] for ev, kw in events if ev == 'error' and kw.get('fatal')]
    assert len(fatal) == 1, events
    assert fatal[0].startswith("MemoryError: [the job's memory limit refused the allocation, not the GPU: ")
    assert fatal[0].endswith(OOM)


def test_cuda_graph_captures_never_overlap(monkeypatch):
    """Two evaluators capturing at once (the worker's checkpoint thread building the next evaluator while the one in
    play meets a new batch shape) share torch's one capture stream: CUDA invalidated the capture and the lease died
    (cudaErrorStreamCaptureInvalidated, docs/az.md 81.3). Every capture holds `infer.CAPTURE_MU`: with torch.cuda
    stood in for (no GPU here), two runners' `_graph` on two threads never capture at the same time - while each one's
    warm-up, which is not a capture, still runs beside the other's."""
    import types
    from zero import infer as I
    state = {'in': 0, 'max': 0, 'n': 0, 'warm_beside': False, 'warm': 0}
    mu = threading.Lock()

    class FakeStream:
        cuda_stream = 0

        def __init__(self, *a):
            FakeStream.cuda_stream += 1
            self.cuda_stream = FakeStream.cuda_stream

        def wait_stream(self, other):
            pass

    class FakeCtx:
        def __init__(self, capture):
            self.capture = capture

        def __enter__(self):
            if self.capture:
                with mu:
                    state['in'] += 1
                    state['n'] += 1
                    state['max'] = max(state['max'], state['in'])
            return self

        def __exit__(self, *a):
            if self.capture:
                with mu:
                    state['in'] -= 1
            return False
    fake = types.SimpleNamespace(
        Stream=FakeStream, current_stream=lambda *a: FakeStream(), CUDAGraph=object, current_device=lambda: 0,
        stream=lambda s: FakeCtx(False), graph=lambda g, pool=None, stream=None, capture_error_mode=None: FakeCtx(True),
        graph_pool_handle=lambda: None)
    monkeypatch.setattr(I.torch, 'cuda', fake)
    monkeypatch.setattr(I, '_RESERVED', {})
    both = threading.Barrier(2)

    def runner():
        r = I.TokenGraphRunner.__new__(I.TokenGraphRunner)
        r.graphs, r.pool, r.inp, r.ibuf, r.xstate, r.captures = {}, None, None, None, {}, 0
        r.F, r.dev, r.tf32, r.Wt = 8, 'cpu', False, 1
        r.net = types.SimpleNamespace(tails=[], option_pointers=False)
        calls = []

        def run(x, n, full, ntok, tail=None, ov=None):
            calls.append(1)
            if len(calls) == 1:
                both.wait(10)                    # (both threads are in their warm-ups at once)
            with mu:
                if len(calls) <= 2:
                    state['warm'] += 1
                    state['warm_beside'] |= state['in'] > 0
            time.sleep(0.05)
            return x, None
        r._run = run
        return r
    rs = [runner(), runner()]
    errs = []

    def go(r):
        try:
            for shape in ((64, 16), (128, 16), (64, 32)):
                assert r._graph(*shape) is r._graph(*shape)
        except BaseException as e:  # noqa: BLE001 - shown by the test
            errs.append(e)
    ths = [threading.Thread(target=go, args=(r,)) for r in rs]
    for t in ths:
        t.start()
    for t in ths:
        t.join(60)
    assert not errs, errs
    assert state['n'] == 6 and [r.captures for r in rs] == [3, 3]
    assert state['max'] == 1, f'{state["max"]} captures at once'
    assert isinstance(I.CAPTURE_MU, type(threading.RLock()))


def test_capture_streams_are_never_handed_out(monkeypatch):
    """torch's pool hands its streams out round-robin (32 per device and priority): a runner's copy stream drawn after
    31 others was the capture stream, and another thread's uploads then went into a capture (the farm's torch worker:
    cudaErrorStreamCaptureIsolation / Implicit / Unjoined and illegal memory accesses whenever the checkpoint thread
    captured, docs/az.md 86). Here the pool holds 4 streams: every capture records on the device's reserved capture
    stream, a capturing forward forks onto the reserved fork stream, and `new_stream` - every other stream of the
    package - never gives either out, however often the pool wraps."""
    import types
    from zero import infer as I
    from zero import net as N
    made = []

    class Pool:
        def __init__(self, dev=None):
            k = 0 if dev is None else int(dev)
            made.append(k)
            self.cuda_stream = (k, sum(1 for d in made if d == k) % 4)

    seen = {}

    @__import__('contextlib').contextmanager
    def graph(g, pool=None, stream=None, capture_error_mode=None):
        seen['stream'], seen['mode'] = stream, capture_error_mode
        yield
    capturing = {'on': False}
    fake = types.SimpleNamespace(Stream=Pool, current_device=lambda: 1, graph=graph,
                                 is_current_stream_capturing=lambda: capturing['on'])
    monkeypatch.setattr(I.torch, 'cuda', fake)
    monkeypatch.setattr(I, '_RESERVED', {})
    for dev in (None, 'cuda:0', 'cuda:1'):
        cap, fork = I._reserved(dev)
        assert cap.cuda_stream != fork.cuda_stream
        for _ in range(40):
            assert I.new_stream(dev).cuda_stream not in (cap.cuda_stream, fork.cuda_stream)
        with I.capturing(object(), None, dev):
            assert seen == {'stream': cap, 'mode': I.CAPTURE_MODE}
        assert I.capture_fork_stream(dev) is fork
    assert I._reserved(None) is I._reserved('cuda:1') and I._reserved('cuda:0') is not I._reserved(None)
    # a token network's forward forks onto the reserved stream only while its thread captures
    m = types.SimpleNamespace()
    x = types.SimpleNamespace(is_cuda=True, device='cuda:0')
    monkeypatch.setattr(N.torch, 'is_grad_enabled', lambda: False)
    side = N.TokenNet._side_stream(m, x)
    assert side.cuda_stream not in [s.cuda_stream for s in I._reserved('cuda:0')]
    assert N.TokenNet._side_stream(m, x) is side
    capturing['on'] = True
    assert N.TokenNet._side_stream(m, x) is I._reserved('cuda:0')[1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA graphs need CUDA')
def test_a_capture_beside_another_threads_play_on_the_gpu():
    """The farm's crash on a GPU (docs/az.md 86): one thread plays a token network's CUDA graphs and takes a new
    evaluator every few batches (a checkpoint switch: new copy and download streams), while another builds evaluators
    and captures new batch shapes (the checkpoint's self-test). Before the reserved capture streams this died within
    seconds (cudaErrorStreamCaptureIsolation, ...Invalidated, segfaults); now every answer is the one the same evaluator
    gives alone, and nothing fails."""
    from zero.infer import NetEvaluator
    info = G.info('toy')
    torch.manual_seed(5)
    m = make_net(info, 'toy', 'tokens', 32, 1, heads=2).eval()
    rng = np.random.default_rng(1)
    games = []
    while len(games) < 192:
        g = G.engine().Game('toy', '{}', 2, int(rng.integers(1 << 30)))
        for _ in range(int(rng.integers(0, 30))):
            if g.over:
                break
            legal = g.legal()
            g.step(legal[int(rng.integers(len(legal)))])
        if not g.over:
            games.append(np.asarray(g.encode(g.to_move), np.float32))
    X = np.stack(games)

    def batch(B):
        return X[:B], np.full(B, 2), np.arange(B + 1, dtype=np.int32) * 2, np.tile(np.array([0, 3], np.int32), B)

    def evaluator():
        import copy
        return NetEvaluator(copy.deepcopy(m).to('cuda'), 'cuda', graphs=True)
    want = evaluator().evaluate(*batch(192))
    stop, errs, counts = threading.Event(), [], {'play': 0, 'build': 0}

    def play():
        try:
            while not stop.is_set():
                ev = evaluator()
                for _ in range(20):
                    got = ev.evaluate(*batch(192))
                    assert all(np.array_equal(u, v) for u, v in zip(want, got))
                    counts['play'] += 1
        except BaseException as e:  # noqa: BLE001 - shown by the test
            errs.append(('play', e))
            stop.set()

    def build():
        try:
            while not stop.is_set():
                ev = evaluator()
                for B in (1, 65, 129):                  # (three graphs captured per evaluator)
                    ev.evaluate(*batch(B))
                counts['build'] += 1
        except BaseException as e:  # noqa: BLE001
            errs.append(('build', e))
            stop.set()
    ths = [threading.Thread(target=play), threading.Thread(target=build)]
    for t in ths:
        t.start()
    t0 = time.time()
    # (until both threads did enough - at least 8 s, at most 120 s on a GPU busy with other work)
    while not stop.is_set() and time.time() - t0 < 120 and (time.time() - t0 < 8 or counts['play'] <= 100
                                                            or counts['build'] <= 20):
        time.sleep(0.1)
    stop.set()
    for t in ths:
        t.join(60)
    assert not errs, errs
    assert counts['play'] > 100 and counts['build'] > 20, counts
