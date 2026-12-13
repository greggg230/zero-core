"""CUDA graphs of a network with memory segments (docs/az.md 88.9): `TokenGraphRunner` through `NetEvaluator` against
the eager evaluator with its key / value cache (docs/az.md 88.7) - growing histories (the cache's hits), rows without
memory and batches without any, a cache cleared between calls, new weights, a budget so small that every call makes a
new pool, two launches in flight with the cache replaced between them (the graphs' inputs are their own copies, never
the cache's pool), dense and sparse batches, rows of more than LONG_T tokens evaluated eagerly beside the graphs, a
memory-only tail, and an evaluator without a cache. CUDA only."""
import numpy as np
import pytest
import torch

from zero import infer
from zero.infer import NetEvaluator

from test_memkv import MEM, MEM_ID, batch, histories, mem_net, same
from test_tail_net import HEAD_ONLY, TOY_TAIL_TOKENS, leaf_batch, rand_net, toy_batch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')

# (a layout whose every tail segment is a memory one: mtg-zero's EoE layout 7's shape - no trunk tail token ever)
MEM_ONLY = dict(HEAD_ONLY, max_row_tokens=64, segments=HEAD_ONLY['segments'] + [dict(TOY_TAIL_TOKENS['segments'][1], memory=True)]
                + MEM['segments'][-2:])


def pair(net, mb=None):
    """(the graphs' evaluator, the eager one with its cache) of `net` on CUDA."""
    net = net.cuda()
    kw = {} if mb is None else {'memory_cache_mb': mb}
    return NetEvaluator(net, 'cuda', graphs=True, **kw), NetEvaluator(net, 'cuda', graphs=False)


def lb_of(args, net):
    """A sparse LeafBatch of `batch`'s rows (`NetEvaluator.__call__` -> `launch_sparse`)."""
    x, npl, oo, oa, tail, ov = args
    nz = x != 0
    arrays = {'xs_off': np.concatenate([[0], np.cumsum(nz.sum(1))]).astype(np.int64),
              'xs_idx': np.nonzero(nz)[1].astype(np.uint32), 'xs_val': x[nz].astype(np.float32),
              'n_features': x.shape[1], 'player': np.zeros(len(x), np.int64), 'n_players': npl, 'opt_off': oo,
              'opt_action': oa}
    d = {'t_off': tail.off, 't_seg': tail.seg, 't_slot': tail.slot, 't_val': tail.val}
    if ov is not None:
        d.update({'ov_off': ov.off, 'ov_opt': ov.opt, 'ov_tok': ov.tok})
    return leaf_batch(arrays, d, net)


def ev_args(ev, args, net):
    return ev.evaluate(*args[:4], tail=args[4], ov=args[5] if net.option_pointers else None)


def calls(net, steps=4, B=9, seed=7, **kw):
    """`run_calls`' batches: B rows whose histories grow over `steps` calls, then two rows of one history (the
    search's shape)."""
    hs = histories(B, seed, steps)
    for s in range(steps):
        yield batch(toy_batch(B, seed=20 + s, **kw), hs[s])
        yield batch(toy_batch(2, seed=40 + s, **kw), [hs[s][0], hs[s][0]])


def check(ev, ref, net, it, sparse=True):
    n = 0
    for args in it:
        want = ev_args(ref, args, net)
        same(ev_args(ev, args, net), want)
        if sparse:
            same(ev(lb_of(args, net)), want)
        n += 1
    return n


@pytest.mark.parametrize('layout', ['plain', 'id'])
def test_graphs_answer_as_eager_with_the_cache(layout):
    """Growing histories (a row in four without memory), trunk tail tokens and overrides beside the memory; dense and
    sparse batches - eager's answers through the graphs, the cache hit."""
    net = mem_net(layout=MEM if layout == 'plain' else MEM_ID)
    ev, ref = pair(net)
    n = check(ev, ref, net, calls(net))
    assert ev.graph_calls == 2 * n and ev.fast.replays == 2 * n and ev.fast.captures >= 1
    st = ev.memcache.stats()
    assert st['hits'] > st['tokens'] // 3 and st['resets'] == 1 and st['collisions'] == 0
    # (keys with memory: (rows, tokens, tail tokens, overrides, M, S))
    assert all(len(k) == 6 for k in ev.fast.graphs)


def test_batches_without_memory_and_memory_only_tails():
    """A batch none of whose rows has memory (M 0, S 1: no gather); a memory-only tail (every tail segment memory, the
    trunk's tail empty) with and without memory tokens."""
    net = mem_net()
    ev, ref = pair(net)
    d = toy_batch(6, seed=3)
    check(ev, ref, net, [batch(d, [[] for _ in range(6)])])
    assert any(k[4] == 0 and k[5] == 1 for k in ev.fast.graphs)
    net2 = rand_net(MEM_ONLY, seed=4)
    with torch.no_grad():
        for xb in net2.xblocks:
            xb.o.weight.normal_(0, 0.3)
    assert net2.mem == net2.tails == [1, 2, 3] and not net2.option_pointers
    ev2, ref2 = pair(net2)
    hs = histories(7, 5, 3)
    for s in range(3):
        d = toy_batch(7, seed=50 + s, p_tail=0.0, p_mark=0.0, p_gen=0.0)
        args = batch(d, hs[s])
        args = args[:5] + (None,)
        check(ev2, ref2, net2, [args])
    check(ev2, ref2, net2, [batch(toy_batch(3, seed=9, p_tail=0.0, p_mark=0.0, p_gen=0.0), [[]] * 3)[:5] + (None,)])
    assert ev2.graph_calls > 0


def test_cache_cleared_new_weights_and_a_tiny_budget():
    net = mem_net()
    ev, ref = pair(net)
    it = calls(net, steps=4)
    check(ev, ref, net, [next(it), next(it)])
    ev.memcache.clear()                              # (the pool made again: the graphs read their own copies)
    check(ev, ref, net, [next(it), next(it)])
    other = mem_net(seed=9)
    ev.set_weights(other.state_dict())
    ref.set_weights(other.state_dict())
    assert ev.memcache.stats()['entries'] == 0
    check(ev, ref, net, it)
    # a budget so small that the cache is emptied at every call (a new pool each time)
    ev2, _ = pair(net, mb=1e-4)
    check(ev2, ref, net, calls(net, steps=3))
    assert ev2.memcache.stats()['clears'] >= 4
    # no cache at all (memory_cache_mb 0): a cache per batch, nothing kept
    ev3, _ = pair(net, mb=0)
    assert ev3.memcache is None
    check(ev3, ref, net, calls(net, steps=2), sparse=False)


def test_launches_in_flight_read_their_own_copies():
    """Two batches launched before either's result, the cache's pool replaced (cleared, then grown by new tokens)
    between them: each answers as eager."""
    net = mem_net()
    ev, ref = pair(net)
    hs = histories(8, 13, 3)
    a = batch(toy_batch(8, seed=1), hs[1])
    b = batch(toy_batch(8, seed=2), hs[2])
    want_a, want_b = ev_args(ref, a, net), ev_args(ref, b, net)
    f = ev.fast
    ha = f.launch(*a[:4], tail=a[4], ov=a[5])
    ev.memcache.clear()
    hb = f.launch(*b[:4], tail=b[4], ov=b[5])
    # (more tokens embedded: the pool grows into a new tensor, the old freed)
    big = batch(toy_batch(8, seed=3), histories(8, 99, 6)[5])
    hc = f.launch(*big[:4], tail=big[4], ov=big[5])
    same(f.result(ha), want_a)
    same(f.result(hb), want_b)
    same(f.result(hc), ev_args(ref, big, net))


def test_long_rows_eager_beside_the_graphs(monkeypatch):
    """Rows of more than LONG_T trunk tokens evaluated eagerly with their memory (memory tokens are not trunk tokens:
    a row is long by its trunk's tokens)."""
    net = mem_net()
    ev, ref = pair(net)
    monkeypatch.setattr(infer, 'LONG_T', 7)
    n = check(ev, ref, net, calls(net, steps=3, B=12))
    assert 0 < ev.fast.long_rows < 12 * n


def test_chunks_count_trunk_tokens():
    net = mem_net().cuda()
    ev = NetEvaluator(net, 'cuda', graphs=True, token_chunks=3)
    ref = NetEvaluator(net, 'cuda', graphs=False)
    check(ev, ref, net, calls(net, steps=2, B=20), sparse=False)
    tail = batch(toy_batch(5, seed=4), histories(5, 4, 2)[1])[4]
    ism = np.isin(tail.seg.astype(np.int64), net.mem)
    assert ism.any()
    assert np.array_equal(ev.fast._trunk_counts(tail), tail.select(~ism).counts())
