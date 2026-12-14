"""The evaluator's cache of memory tokens' keys / values (docs/az.md 88.6, `zero.memkv`): NetEvaluator's answers with
the cache are those without it to float rounding - over several calls whose rows' histories grow (the cache's hits),
rows with and without memory, trunk tail tokens and overrides beside the memory, a budget so small that it empties
every call, every hash colliding (the full compare keeps it exact); `forward`'s / `forward_static`'s `mem` given as
keys / values computed before is the tokens' own memory; a network without memory answers as before (no cache use)."""
import numpy as np
import pytest
import torch

from zero import memkv as MK, rows as RW
from zero.infer import NetEvaluator

from test_tail_net import TOY_TAIL_TOKENS, rand_net, toy_batch

HIST = {"name": "hist", "offset": None, "count": 0, "width": 4, "present": 0, "id": None, "actions": [], "tail": True,
        "memory": True}
PRE = {"name": "pre", "offset": None, "count": 0, "width": 6, "present": 0, "id": None, "actions": [], "tail": True,
       "memory": True, "prefix": True}
MEM = dict(TOY_TAIL_TOKENS, segments=TOY_TAIL_TOKENS['segments'] + [HIST, PRE])
WIDTHS = {0: 16, 1: 4, 2: 4, 3: 6}


# (a memory segment with an identity: its tokens' identity embeddings in the memory too)
MEM_ID = dict(MEM, segments=TOY_TAIL_TOKENS['segments'] + [dict(HIST, id={"at": 1, "radix": [3]}), PRE])


def mem_net(seed=3, layout=MEM):
    net = rand_net(layout, seed=seed)
    assert net.mem == [2, 3]
    with torch.no_grad():
        for xb in net.xblocks:
            xb.o.weight.normal_(0, 0.3)
    return net


def histories(B, seed, steps):
    """Per row a history of hist / pre tokens that grows over `steps` calls (append-only, as a seat's), a row in four
    without any; some floats exactly 0 or -0.0, some slots large. -> [step][row] lists of (seg, slot, floats)."""
    rng = np.random.default_rng(seed)
    out = [[[] for _ in range(B)] for _ in range(steps)]
    for b in range(B):
        if b % 4 == 3:
            continue
        toks = {2: [], 3: []}
        for s in range(steps):
            for seg in (2, 3):
                for _ in range(int(rng.integers(0, 3))):
                    v = rng.normal(size=WIDTHS[seg]).astype(np.float32)
                    v[rng.random(len(v)) < 0.4] = 0.0
                    if seg == 2:                                  # (MEM_ID's identity digits: one-hot or none)
                        v[1:4] = 0.0
                        if rng.random() < 0.6:
                            v[1 + int(rng.integers(3))] = 1.0
                    if rng.random() < 0.2:
                        v[0] = -0.0
                    slot = len(toks[seg]) + (70000 if seg == 3 and b % 2 else 0)
                    toks[seg].append((seg, slot, v))
            out[s][b] = sorted(toks[2] + toks[3], key=lambda t: (t[0], t[1]))
    return out


def batch(d, hist):
    """`toy_batch`'s rows with each row's memory tokens after its tail -> (x, n_players, opt_off, opt_action,
    rows.Tail, rows.Overrides)."""
    B = len(d['t_off']) - 1
    vo = np.concatenate([[0], np.cumsum([WIDTHS[int(s)] for s in d['t_seg']])])
    t_off, seg, slot, val = [0], [], [], []
    for b in range(B):
        for j in range(d['t_off'][b], d['t_off'][b + 1]):
            seg.append(int(d['t_seg'][j]))
            slot.append(int(d['t_slot'][j]))
            val.extend(d['t_val'][vo[j]:vo[j + 1]])
        for s, sl, v in hist[b]:
            seg.append(s)
            slot.append(sl)
            val.extend(v)
        t_off.append(len(seg))
    widths = {k: (w, 4 if k == 0 else 0, i) for i, (k, w) in enumerate(WIDTHS.items())}
    tail = RW.Tail(np.asarray(t_off), np.asarray(seg, np.uint16), np.asarray(slot, np.uint32),
                   np.asarray(val, np.float32), widths)
    ov = RW.Overrides(d['ov_off'], d['ov_opt'], d['ov_tok'])
    return d['x'], d['n_players'], d['opt_off'], d['opt_action'], tail, ov


def same(a, b, tol=2e-5):
    for x, y in zip(a, b):
        assert np.abs(np.asarray(x) - np.asarray(y)).max() <= tol


def run_calls(ev, ref, steps=4, B=9):
    hs = histories(B, 7, steps)
    for s in range(steps):
        d = toy_batch(B, seed=20 + s)
        args = batch(d, hs[s])
        same(ev.evaluate(*args[:4], tail=args[4], ov=args[5]), ref.evaluate(*args[:4], tail=args[4], ov=args[5]))
        # (a batch of two rows of one history: the search's shape)
        sub = [0, 0]
        d2 = toy_batch(2, seed=40 + s)
        args = batch(d2, [hs[s][b] for b in sub])
        same(ev.evaluate(*args[:4], tail=args[4], ov=args[5]), ref.evaluate(*args[:4], tail=args[4], ov=args[5]))


@pytest.mark.parametrize('max_runs,layout', [(4, 'plain'), (0, 'plain'), (4, 'id')])
def test_cache_answers_as_without_it(monkeypatch, max_runs, layout):
    """Growing histories; rows with only memory tail tokens (the trunk's tail empty); `max_runs` 0: every hit compared
    by a gather (a history stored as it grew)."""
    monkeypatch.setattr(MK, '_MAX_RUNS', max_runs)
    net = mem_net(layout=MEM if layout == 'plain' else MEM_ID)
    ev, ref = NetEvaluator(net, 'cpu'), NetEvaluator(net, 'cpu', memory_cache_mb=0)
    assert ev.memcache is not None and ref.memcache is None
    run_calls(ev, ref)
    st = ev.memcache.stats()
    assert st['calls'] == 8 and st['hits'] > st['tokens'] // 3 and st['collisions'] == 0 and st['clears'] == 0
    assert st['resets'] == 1
    assert st['entries'] == st['misses'] and 0 < st['in_place'] <= st['hits']
    hs = histories(6, 11, 3)
    for s in range(3):
        d = toy_batch(6, seed=60 + s, p_tail=0.0, p_mark=0.0, p_gen=0.0)
        args = batch(d, hs[s])
        assert args[4].NT and np.isin(args[4].seg, net.mem).all()
        same(ev.evaluate(*args[:4], tail=args[4], ov=args[5]), ref.evaluate(*args[:4], tail=args[4], ov=args[5]))



@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
@pytest.mark.parametrize('device', ['cuda', 'cuda:0'])
def test_cache_keeps_its_tokens_on_cuda(device):
    """An evaluator on 'cuda' (no index: the run's evaluations) keeps its cache between calls: its pool reports
    cuda:0, the same device (before: a new pool at every call, the cache never hit)."""
    net = mem_net()
    ev, ref = NetEvaluator(net, device), NetEvaluator(net, device, memory_cache_mb=0)
    run_calls(ev, ref)
    st = ev.memcache.stats()
    assert st['resets'] == 1 and st['clears'] == 0 and st['hits'] > st['tokens'] // 3
    assert st['entries'] == st['misses']

def test_cache_tiny_budget_and_new_weights():
    net = mem_net()
    ev, ref = NetEvaluator(net, 'cpu', memory_cache_mb=1e-4), NetEvaluator(net, 'cpu', memory_cache_mb=0)
    run_calls(ev, ref)
    assert ev.memcache.stats()['clears'] >= 6
    # new weights: the cache emptied (its keys / values were the old weights')
    ev2 = NetEvaluator(net, 'cpu')
    run_calls(ev2, ref, steps=2)
    other = mem_net(seed=9)
    ev2.set_weights(other.state_dict())
    ref.set_weights(other.state_dict())
    assert ev2.memcache.stats()['entries'] == 0
    run_calls(ev2, ref, steps=2)


def test_every_hash_colliding(monkeypatch):
    """Every token one hash: the batch twins and the stored tokens compared in full - still exact."""
    net = mem_net()
    ev, ref = NetEvaluator(net, 'cpu'), NetEvaluator(net, 'cpu', memory_cache_mb=0)
    monkeypatch.setattr(MK, '_mix', lambda x: np.zeros_like(x))
    run_calls(ev, ref, steps=3)
    st = ev.memcache.stats()
    assert st['entries'] <= len(net.mem) and st['hits'] < st['tokens'] // 4
    # a batch of other tokens: its hash held by the cache for another token (compared, embedded apart)
    args = batch(toy_batch(5, seed=1), histories(5, 8, 2)[1])
    same(ev.evaluate(*args[:4], tail=args[4], ov=args[5]), ref.evaluate(*args[:4], tail=args[4], ov=args[5]))
    assert ev.memcache.stats()['collisions'] >= 1


def test_forward_mem_given_apart():
    """`forward`'s and `forward_static`'s `mem` as keys / values made before ({'kv', 'full'}) answer as the tokens."""
    net = mem_net()
    B = 9
    hs = histories(B, 3, 2)
    d = toy_batch(B, seed=5)
    x, npl, oo, oa, tail, ov = batch(d, hs[1])
    ism = np.isin(tail.seg.astype(np.int64), net.mem)
    trunk, mt = tail.select(~ism), tail.select(ism)
    xt, nt = torch.from_numpy(x), torch.from_numpy(npl)
    with torch.no_grad():
        ref = net(xt, nt, tail=tail.to_torch('cpu'),
                  ov=RWov(net, tail, ov, oo, oa))
        cache = MK.MemoryKVCache()
        tr, mem = cache.prepare(net, tail, 'cpu')
        assert tr.NT == trunk.NT
        got = net(xt, nt, tail=trunk.to_torch('cpu'), ov=RWov(net, trunk, ov, oo, oa), mem=mem)
        same([r.numpy() for r in ref], [g.numpy() for g in got], 1e-5)
        # the memory tokens given apart (the static form) and their keys / values: the same bits
        mm = mt.memory_torch('cpu')
        a = net._memory_kv_static(mm, B)
        kv = net.memory_kv_tokens(mm)
        full = mm['full']
        b = net._memory_kv_static({'kv': torch.cat([kv.new_zeros(1, kv.shape[1]), kv]),
                                   'full': torch.where(full >= 0, full + 1, -1)}, B)
        for u, v in zip(a, b):
            assert torch.equal(u, v)
        with pytest.raises(ValueError, match='memory token in `tail`'):
            net(xt, nt, tail=tail.to_torch('cpu'), ov=RWov(net, tail, ov, oo, oa), mem=mem)


def RWov(net, tail, ov, oo, oa):
    res = RW.resolve(tail, ov, oo, oa, net.config['layout'])
    return {k: torch.from_numpy(v) for k, v in res.items()}


def test_network_without_memory_unchanged():
    net = rand_net(TOY_TAIL_TOKENS, seed=1)
    ev, ref = NetEvaluator(net, 'cpu'), NetEvaluator(net, 'cpu', memory_cache_mb=0)
    d = toy_batch(12, seed=3)
    widths = {0: (16, 4, 0), 1: (4, 0, 1)}
    tail = RW.Tail(d['t_off'], d['t_seg'], d['t_slot'], d['t_val'], widths)
    ov = RW.Overrides(d['ov_off'], d['ov_opt'], d['ov_tok'])
    a = ev.evaluate(d['x'], d['n_players'], d['opt_off'], d['opt_action'], tail=tail, ov=ov)
    b = ref.evaluate(d['x'], d['n_players'], d['opt_off'], d['opt_action'], tail=tail, ov=ov)
    for u, v in zip(a, b):
        assert np.array_equal(u, v)
    assert ev.memcache.stats()['calls'] == 0
    with pytest.raises(ValueError, match='without memory segments'):
        net(torch.from_numpy(d['x']), torch.from_numpy(d['n_players']), tail=tail.to_torch('cpu'),
            ov=RWov(net, tail, ov, d['opt_off'], d['opt_action']),
            mem={'kv': torch.zeros(1, 4), 'full': torch.zeros(12, 0, dtype=torch.long)})


def test_override_on_a_memory_token_refused():
    """An override naming a memory token is refused with the cache as without it."""
    net = mem_net()
    d = toy_batch(3, seed=4)
    hs = histories(3, 2, 1)[0]
    hs[0] = hs[0] or [(2, 0, np.ones(4, np.float32))]
    from test_tail_net import pack_tok
    d = dict(d, ov_off=np.array([0, 1, 1, 1]), ov_opt=np.array([0], np.int32),
             ov_tok=np.array([pack_tok(2, 0, hs[0][0][1])], np.int64))
    args = batch(d, hs)
    for mb in (None, 0):
        with pytest.raises(ValueError):
            NetEvaluator(net, 'cpu', memory_cache_mb=mb).evaluate(*args[:4], tail=args[4], ov=args[5])


@pytest.mark.parametrize('layout', ['plain', 'id'])
def test_sparse_memory_embedding_per_segment(layout):
    """The training batches' sparse memory (`_memory_embed_sparse`: each segment's tokens at its own width) gives the
    dense path's keys / values and gradients (`_memory_embed` of the same floats made dense)."""
    net = mem_net(layout=MEM if layout == 'plain' else MEM_ID)
    net.train()
    B = 9
    hs = histories(B, 5, 3)
    x, npl, oo, oa, tail, ov = batch(toy_batch(B, seed=8), hs[2])
    mt = tail.select(np.isin(tail.seg.astype(np.int64), net.mem))
    mm = mt.memory_torch('cpu')
    NM, wt = int(mm['seg'].shape[0]), net.t_width
    val = torch.zeros(NM, wt).index_put_((mm['nz_tok'], mm['nz_col']), mm['nz_val'].float())
    dense = {'seg': mm['seg'], 'slot': mm['slot'], 'val': val}
    g = torch.randn(NM, 2 * net.mem_dim)
    out = []
    for m in (mm, dense):
        net.zero_grad()
        kv = net.memory_kv_tokens(m)
        (kv * g).sum().backward()
        out.append((kv.detach(), {n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None}))
    assert (out[0][0] - out[1][0]).abs().max() < 1e-5
    assert out[0][1].keys() == out[1][1].keys() and len(out[0][1]) > 5
    for n in out[0][1]:
        assert (out[0][1][n] - out[1][1][n]).abs().max() < 1e-4 * (1 + out[1][1][n].abs().max()), n



def indexed(ev, tail, mem):
    """`tail` through the evaluator's memory index as a driver's batch would come (docs/az.md 88.9)."""
    ix = ev.memcache.memory_index(ev.model)
    w = {int(s): int(v[0] if isinstance(v, tuple) else v) for s, v in tail.widths.items()}
    a = ix.index_tail(tail.off, tail.seg, tail.slot, np.asarray(tail.val, np.float32), w, [int(s) for s in mem])
    t = RW.Tail(a['t_off'], a['t_seg'], a['t_slot'], a['t_val'], tail._src())
    t.mi = {k: a[k] for k in ('m_off', 'm_ent', 'mn_ent', 'mn_seg', 'mn_slot', 'mn_val', 'm_epoch', 'm_ix')}
    return t


@pytest.mark.parametrize('budget_mb', [256.0, 1e-4])
def test_memory_index_answers_as_without_a_cache(monkeypatch, budget_mb):
    """The driver's memory index (docs/az.md 88.9): batches whose memory comes as entry ids answer as an evaluator
    without a cache - growing histories, rows without memory, rows with memory alone, a budget that starts a new
    epoch at every batch, new weights (a new epoch) - and a tail that holds no memory refuses `take` / `select`."""
    monkeypatch.setenv('ZERO_MEM_INDEX_MB', str(budget_mb))
    net = mem_net()
    ev, ref = NetEvaluator(net, 'cpu'), NetEvaluator(net, 'cpu', memory_cache_mb=0)
    hs = histories(9, 7, 4)
    for s in range(4):
        for B, rows in ((9, range(9)), (2, [0, 0])):
            d = toy_batch(B, seed=20 + s + 7 * B)
            args = batch(d, [hs[s][b] for b in rows])
            same(ev.evaluate(*args[:4], tail=indexed(ev, args[4], net.mem), ov=args[5]),
                 ref.evaluate(*args[:4], tail=args[4], ov=args[5]))
    st = ev.memcache.stats()
    assert st['indexed'] and st['calls'] == 8
    if budget_mb > 1:
        assert st['hits'] > st['tokens'] // 3 and st['resets'] == 0
    else:
        assert st['resets'] >= 7
    # new weights: the index starts a new epoch, the answers the new network's
    net2 = mem_net(seed=9)
    ev.set_weights(net2.state_dict())
    ref2 = NetEvaluator(net2, 'cpu', memory_cache_mb=0)
    d = toy_batch(6, seed=90, p_tail=0.0, p_mark=0.0, p_gen=0.0)
    args = batch(d, hs[3][:6])
    t = indexed(ev, args[4], net.mem)
    same(ev.evaluate(*args[:4], tail=t, ov=args[5]), ref2.evaluate(*args[:4], tail=args[4], ov=args[5]))
    assert ev.memcache.stats()['clears'] == 1
    with pytest.raises(ValueError, match='memory index'):
        t.take(np.arange(2))
    # a batch of an older epoch (made before new weights) is refused, not answered from rows that are gone
    old = indexed(ev, args[4], net.mem)
    ev.set_weights(net.state_dict())
    newer = indexed(ev, args[4], net.mem)
    ev.evaluate(*args[:4], tail=newer, ov=args[5])
    with pytest.raises(RuntimeError, match='epoch'):
        ev.evaluate(*args[:4], tail=old, ov=args[5])
