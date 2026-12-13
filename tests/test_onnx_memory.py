"""zero-onnx/2 of a network with memory segments (docs/az.md 88; `onnx_export`'s "Memory networks"): every graph variant
- the default, the fast, the fast at fixed capacities, the static - takes the memory apart from the tail: the tokens to
embed (`mn_*`), cached keys / values (`mc_kv`: rows of an earlier call's `mn_kv`), each row's references (`m_off`,
`m_ref`). Its answers are torch's (eager `forward` and `forward_static`, `zero.onnx_parity`, every token fed as new)
within 2e-5 on rows with trunk tail tokens and memory tokens of a plain and a prefix memory segment, rows without memory,
an ungated and a gated layout; fed a mix of cached rows and new tokens (shuffled, shared by rows, NN = 0, NC = 0, padding)
the same answers; an override naming a memory token, a memory token in the tail, a bad reference or a refused new token
refused on its row; nothing of the memory reaches the trunk before the first block's attention (T); the metadata names the
memory and its interface version; a network without memory segments exports as before (no `memory` key). Skipped without
onnx / onnxscript / onnxruntime."""
import json

import numpy as np
import pytest
import torch

pytest.importorskip('onnx')
pytest.importorskip('onnxscript')
pytest.importorskip('onnxruntime')

from zero import onnx_export as OX, onnx_parity as OP, rows as RW  # noqa: E402
from zero.infer import NetEvaluator  # noqa: E402
from zero.protocol import ROW_LEAF  # noqa: E402

from test_onnx2 import QUIET, gate_rows, kinds_of  # noqa: E402
from test_tail_net import TOY_GATED, TOY_TAIL_TOKENS, rand_net, toy_batch  # noqa: E402

HIST = {"name": "hist", "offset": None, "count": 0, "width": 4, "present": 0, "id": None, "actions": [], "tail": True,
        "memory": True}
PRE = {"name": "pre", "offset": None, "count": 0, "width": 6, "present": 0, "id": None, "actions": [], "tail": True,
       "memory": True, "prefix": True}
MEM = dict(TOY_TAIL_TOKENS, segments=TOY_TAIL_TOKENS['segments'] + [HIST, PRE])
MEM_GATED = dict(TOY_GATED, segments=TOY_GATED['segments'] + [HIST, PRE])
WIDTHS = {0: 16, 1: 4, 2: 4, 3: 6}
GRAPHS = {'default': False, 'fast': True, 'fixed': 'fixed', 'static': 'static'}


def mem_net(layout, seed=3):
    """`rand_net` of a memory layout with every memory read's output map random (a widen leaves them 0: the read
    would add exactly 0)."""
    net = rand_net(layout, seed=seed)
    assert net.mem == [2, 3]
    with torch.no_grad():
        for xb in net.xblocks:
            xb.o.weight.normal_(0, 0.3)
    return net


def with_memory(d, seed, p_mem=0.7, segs=(2, 3)):
    """`toy_batch`'s rows with memory tokens after each row's tail (hist: 1-6 tokens, pre: 0-3, with p_mem; slots
    sorted, some large); `segs` the hist and pre segments' indexes."""
    rng = np.random.default_rng(seed)
    B = len(d['t_off']) - 1
    vo = np.concatenate([[0], np.cumsum([WIDTHS[int(s)] for s in d['t_seg']])])
    t_off, seg, slot, val = [0], [], [], []
    for b in range(B):
        for j in range(d['t_off'][b], d['t_off'][b + 1]):
            seg.append(int(d['t_seg'][j]))
            slot.append(int(d['t_slot'][j]))
            val.extend(d['t_val'][vo[j]:vo[j + 1]])
        if rng.random() < p_mem:
            for s, k in ((2, int(rng.integers(1, 7))), (3, int(rng.integers(0, 4)))):
                for sl in sorted(rng.choice(np.array([0, 1, 2, 3, 5, 8, 13, 100, 70000, (1 << 32) - 1]), k, replace=False)):
                    seg.append(segs[s - 2])
                    slot.append(int(sl))
                    val.extend(rng.normal(size=WIDTHS[s]).astype(np.float32))
        t_off.append(len(seg))
    return {**d, 't_off': np.asarray(t_off, np.int64), 't_seg': np.asarray(seg, np.uint16),
            't_slot': np.asarray(slot, np.uint32), 't_val': np.asarray(val, np.float32)}


def export(net, tmp_path, graph):
    path = str(tmp_path / f'{graph}.onnx')
    meta = OX.export(net, path, 'packed', {'checkpoint': 'toy'}, fast=GRAPHS[graph])
    return path, meta


@pytest.mark.parametrize('graph', list(GRAPHS))
@pytest.mark.parametrize('case', ['plain', 'gated'])
def test_memory_parity_every_graph(tmp_path, graph, case):
    """Each variant within 2e-5 of eager and forward_static, the same bits run twice: batches of 1, 7, 64 and 150 rows
    (leaf, value-only and belief rows) with trunk tail tokens, overrides into tail items and memory tokens (a row
    without any memory too), NaN in absent head slots, 64-row chunks; a batch with memory tokens and no other tail
    token; a batch without any tail token."""
    net = mem_net(MEM if case == 'plain' else MEM_GATED)
    if case == 'gated':
        with torch.no_grad():
            net.gate.fill_(0.37)
    path, meta = export(net, tmp_path, graph)
    assert meta['zero_onnx'] == '2'
    assert json.loads(meta['memory']) == {'segments': [2, 3], 'dim': net.mem_dim, 'heads': net.mem_heads, 'version': 2,
                                          'width': 6, 'kv': 2 * net.mem_dim}
    assert json.loads(meta['outputs'])[-1] == 'mn_kv' and json.loads(meta['inputs'])[-7:] == list(OX.MEM_KV_INPUTS)
    B = 150
    d = with_memory(toy_batch(B, seed=11), seed=5)
    rows = gate_rows(net, d, kinds_of(B, 4))
    tc = rows.tail.counts()
    mc = np.bincount(np.repeat(np.arange(B), tc), weights=(rows.tail.seg >= 2), minlength=B)
    assert (mc > 0).sum() > 50 and (mc == 0).sum() > 20 and ((tc - mc) > 0).sum() > 30
    only = gate_rows(net, with_memory(toy_batch(20, seed=2, p_tail=0.0, p_mark=0.0, p_gen=0.0), seed=6, p_mem=1.0),
                     kinds_of(20, 2))
    assert only.tail.NT > 0 and not np.isin(only.tail.seg, [0, 1]).any()
    none = gate_rows(net, toy_batch(20, seed=3, p_tail=0.0, p_mark=0.0, p_gen=0.0), kinds_of(20, 3))
    assert none.tail.NT == 0
    ok, res = OP.run_gate(net, {'packed': path}, [rows, only, none], sizes=(1, 7, 64, 150), threads=1, **QUIET)
    assert ok, [r for r in res if not r['pass']]
    assert max(r['max'] for r in res) < 2e-5
    assert any(r['packing'] == 'packed-c64' for r in res)


@pytest.mark.parametrize('graph', list(GRAPHS))
def test_memory_reads_change_the_answer(tmp_path, graph):
    """The memory is read: the graph's answers move with a memory token's floats (and torch's with them: the gate)."""
    import onnxruntime as ort
    net = mem_net(MEM)
    path, _ = export(net, tmp_path, graph)
    sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    sizes = OP.graph_sizes(sess)
    rows = gate_rows(net, with_memory(toy_batch(8, seed=1), seed=2, p_mem=1.0), np.full(8, ROW_LEAF, np.uint8))
    f = OP.feeds(rows, v2=sizes)
    a = sess.run(None, f)
    j = int(np.flatnonzero(f['mn_seg'] == 2)[0])           # (every memory token new: reference j its own)
    f2 = dict(f, mn_val=f['mn_val'].copy())
    f2['mn_val'][j, :WIDTHS[2]] += 1.0
    b = sess.run(None, f2)
    r = int(np.searchsorted(f['m_off'], j, side='right') - 1)
    assert not np.asarray(a[4]).any() and not np.asarray(b[4]).any()
    assert np.abs(a[1][r] - b[1][r]).max() > 1e-4
    others = np.arange(8) != r
    assert np.array_equal(np.asarray(a[1])[others], np.asarray(b[1])[others])


@pytest.mark.parametrize('graph', list(GRAPHS))
def test_an_override_naming_a_memory_token_is_refused(tmp_path, graph):
    """torch refuses an override whose target is a memory token (memory tokens score no option); the graph counts it
    on its row (the others 0) and `answer` raises."""
    import onnxruntime as ort
    net = mem_net(MEM)
    path, _ = export(net, tmp_path, graph)
    sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    sizes = OP.graph_sizes(sess)
    base = gate_rows(net, with_memory(toy_batch(12, seed=9), seed=4, p_mem=1.0), np.full(12, ROW_LEAF, np.uint8))
    assert not np.asarray(sess.run(None, OP.feeds(base, v2=sizes))[4]).any()
    t = base.tail
    j = int(np.flatnonzero(t.seg == 2)[0])
    b = int(np.searchsorted(t.off, j, side='right') - 1)
    o = base.ov
    cnt = o.counts().copy()
    opt, tok = [], []
    for r in range(12):
        opt.extend(o.opt[o.off[r]:o.off[r + 1]])
        tok.extend(o.tok[o.off[r]:o.off[r + 1]])
        if r == b:
            opt.append(0)                                            # (option 0, PASS: overridden by nothing else)
            tok.append(int(RW.pack_tok(2, 0, int(t.slot[j]))))
            cnt[r] += 1
    ov = RW.Overrides(np.concatenate([[0], np.cumsum(cnt)]), np.asarray(opt, np.int32), np.asarray(tok, np.int64))
    rows = OP.Rows(base.xs_off, base.xs_idx, base.xs_val, base.n_players, base.opt_off, base.opt_action, base.extra,
                   base.F, tail=base.tail, ov=ov)
    with pytest.raises(ValueError):
        OP.eager_answer(NetEvaluator(net, 'cpu'), rows)
    out = sess.run(None, OP.feeds(rows, v2=sizes))
    ref = np.asarray(out[4])
    assert ref[b] == 1 and ref.sum() == 1, ref
    with pytest.raises(OP.Refused):
        OP.answer(out, rows)


def test_without_memory_no_memory_metadata(tmp_path):
    """A network without memory segments: no `memory` key, no memory buffer in the graph's module."""
    net = rand_net(TOY_TAIL_TOKENS, seed=3)
    meta = OX.export(net, str(tmp_path / 'p.onnx'), 'packed', {'checkpoint': 'toy'})
    assert 'memory' not in meta
    assert not OX._export_module(net)[0].mem_on


@pytest.mark.parametrize('graph', ['fixed', 'static'])
def test_fixed_shape_graphs_take_the_memory_apart(tmp_path, graph):
    """The static and fixed graphs of a memory network (docs/az.md 88): T counts a row's head and trunk tail tokens only,
    `mem_cap` [M] a row's memory references (at most); larger capacities give the same answers (padding, masked); a row
    with more references than M is refused, that row only."""
    import onnxruntime as ort
    net = mem_net(MEM)
    path, meta = export(net, tmp_path, graph)
    names = ['mem_cap'] + list(OX.MEM_KV_INPUTS)
    assert json.loads(meta['inputs'])[-len(names):] == names
    sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    assert [i.name for i in sess.get_inputs()][-len(names):] == names
    sizes = OP.graph_sizes(sess)
    assert sizes['memory'] == [2, 3]
    B = 40
    rows = gate_rows(net, with_memory(toy_batch(B, seed=21), seed=22, p_mem=0.8), np.full(B, ROW_LEAF, np.uint8))
    t = rows.tail
    rowt = np.repeat(np.arange(B), t.counts())
    ism = t.seg >= 2
    nm = np.bincount(rowt[ism], minlength=B)
    nk = np.bincount(rowt[~ism], minlength=B)
    head = OP.presence_sparse(rows, sizes['presence']).sum(1)
    f = OP.feeds(rows, v2=sizes)
    a = sizes['t_align']
    assert len(f['t_cap']) == OX.static_t(head + nk, a) < OX.static_t(head + nk + nm, a)
    assert len(f['mem_cap']) == -(-int(nm.max()) // a) * a
    assert len(f['t_seg']) == int(nk.sum()) and len(f['mn_seg']) == int(nm.sum())
    base = sess.run(None, f)
    assert not np.asarray(base[4]).any()
    wide = dict(f, t_cap=np.zeros(len(f['t_cap']) + 3, np.int32), mem_cap=np.zeros(len(f['mem_cap']) + 5, np.int32))
    out = sess.run(None, wide)
    assert not np.asarray(out[4]).any()
    for u, v in zip(base[:4], out[:4]):
        np.testing.assert_allclose(u, v, atol=2e-6)
    M = int(nm.max())
    short = sess.run(None, dict(f, mem_cap=np.zeros(M - 1, np.int32)))
    ref = np.asarray(short[4])
    assert (ref[nm == M] >= 1).all() and not ref[nm < M].any(), (ref, nm)


@pytest.mark.parametrize('graph', ['fast', 'fixed'])
def test_float16_keeps_psi_offsets_in_float32(tmp_path, graph):
    """`to_float16` of a fast graph (docs/az.md 88): psi's log2(hi 2^16 + lo + 1) / 32 stays float32 - its Mul reads a
    float32 65,536 (the converter alone clipped it to 10,000, and hi 2^16 overflows float16: inf on CUDA for memory
    slots of 2^16 and more, measured) and no float16 round trip sits inside it; a graph's answers on rows with such
    offsets within the worker's float16 tolerances of the float32 graph's; the same bytes twice."""
    import onnx
    import onnxruntime as ort
    from onnx import numpy_helper
    net = mem_net(MEM)
    path, _ = export(net, tmp_path, graph)
    p16, p16b = str(tmp_path / 'm16.onnx'), str(tmp_path / 'm16b.onnx')
    OX.to_float16(path, p16)
    OX.to_float16(path, p16b)
    assert open(p16, 'rb').read() == open(p16b, 'rb').read()
    keep = OX._fp32_logs(onnx.load(path).graph)
    assert any(k.startswith('node_Log') for k in keep)
    g = onnx.load(p16).graph
    init = {t.name: t for t in g.initializer}
    prod = {o: n for n in g.node for o in n.output}
    kept = [n for n in g.node if n.name in keep]
    assert len(kept) == len(keep)
    val = lambda i: float(np.asarray(numpy_helper.to_array(init[i])).reshape(-1)[0])  # noqa: E731
    big = [n for n in kept if n.op_type == 'Mul' and any(
        i in init and init[i].data_type == onnx.TensorProto.FLOAT and val(i) == 65536.0 for i in n.input)]
    assert len(big) == 2                  # (the trunk's tail tokens' psi and the new memory tokens')
    for n in kept:                        # (no Cast of a Cast of a kept node's output: no float16 round trip inside)
        for i in n.input:
            c1 = prod.get(i)
            c2 = prod.get(c1.input[0]) if c1 is not None and c1.op_type == 'Cast' else None
            src = prod.get(c2.input[0]) if c2 is not None and c2.op_type == 'Cast' else None
            assert src is None or src.name not in keep, (n.name, i)
    B = 60
    rows = gate_rows(net, with_memory(toy_batch(B, seed=31), seed=32, p_mem=0.9), kinds_of(B, 3))
    assert (rows.tail.slot >= 1 << 16).any()
    sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    f = OP.feeds(rows, v2=OP.graph_sizes(sess))
    a = sess.run(None, f)
    b = ort.InferenceSession(p16, providers=['CPUExecutionProvider']).run(None, f)
    assert np.array_equal(a[4], b[4]) and b[5].dtype == np.float32 and b[5].shape == a[5].shape
    for x, y in zip(OP.answer(a, rows)[:3], OP.answer(b, rows)[:3]):
        d = np.abs(np.asarray(x, np.float64) - np.asarray(y, np.float64))
        assert np.nanmax(d) <= 5e-2 and np.nanmean(d) <= 3e-3, (np.nanmax(d), np.nanmean(d))


@pytest.mark.parametrize('graph', list(GRAPHS))
def test_segments_absent_from_a_batch(tmp_path, graph):
    """Memory segments with identities of two digits (EoE's are three) and batches without some tail segment - a row of
    items only, of memory only, of one memory segment only, none -: no empty axis inside the graph (the default graph's
    `_tail_embed_own` groups a batch's tokens by segment: an absent segment's identity sums over an empty axis broke
    ONNX Runtime, "8 by 16" in the worker - measured); within 2e-5 of torch."""
    lay = dict(TOY_TAIL_TOKENS, segments=TOY_TAIL_TOKENS['segments'] + [dict(HIST, id={'at': 0, 'radix': [2, 2]}),
                                                                        dict(PRE, id={'at': 0, 'radix': [2, 2]})])
    net = mem_net(lay)
    path, _ = export(net, tmp_path, graph)
    ids = {2: (0, [2, 2]), 3: (0, [2, 2])}     # (one identity layout, as EoE's memory segments)

    def one_hot(d, seed):
        # (the memory tokens' identity digits one-hot or empty, as a game writes them)
        d = with_memory(d, seed=seed, p_mem=d.pop('p_mem'))
        rng = np.random.default_rng(seed)
        val = d['t_val'].copy()
        o = 0
        for sg in d['t_seg']:
            sg = int(sg)
            if sg in ids:
                at, radix = ids[sg]
                has = rng.random() < 0.8
                for r in radix:
                    val[o + at:o + at + r] = 0
                    if has:
                        val[o + at + int(rng.integers(r))] = 1
                    at += r
            o += WIDTHS[sg]
        return dict(d, t_val=val)
    base = toy_batch(24, seed=41)
    sets = [gate_rows(net, one_hot(dict(base, p_mem=0.0), 42), kinds_of(24, 2)),
            gate_rows(net, one_hot(dict(toy_batch(16, seed=43, p_tail=0.0, p_mark=0.0, p_gen=0.0), p_mem=1.0), 44),
                      kinds_of(16, 2)),
            gate_rows(net, one_hot(dict(base, p_mem=0.5), 45), kinds_of(24, 3))]
    ok, res = OP.run_gate(net, {'packed': path}, sets, sizes=(1, 2, 7), threads=1, **QUIET)
    assert ok, [r for r in res if not r['pass']]
    assert max(r['max'] for r in res) < 2e-5


def mixed_feeds(f, kv, rng, p_cached, pad=(0, 0)):
    """`f` (every memory token new; `kv` its call's `mn_kv`) fed again as a caller with a cache feeds it: each token cached
    (its row of `kv` in `mc_kv`) with p_cached, else new, both in a shuffled order, each row's references shuffled;
    `pad` (new tokens, cached rows) unreferenced ones more (a fixed-shape feeder's padding)."""
    NN = len(f['mn_seg'])
    cached = rng.random(NN) < p_cached
    ic, inew = rng.permutation(np.flatnonzero(cached)), rng.permutation(np.flatnonzero(~cached))
    W, KV = f['mn_val'].shape[1], kv.shape[1]
    mc = np.concatenate([kv[ic], rng.normal(size=(pad[1], KV)).astype(np.float32)]) if len(ic) or pad[1] else np.zeros((0, KV), np.float32)
    NC = len(mc)
    where = np.empty(NN, np.int64)
    where[ic] = np.arange(len(ic))
    where[inew] = NC + np.arange(len(inew))
    out = dict(f, mc_kv=mc)
    for k in ('mn_seg', 'mn_slot_hi', 'mn_slot_lo', 'mn_val'):
        v = f[k][inew]
        if pad[0]:
            more = np.zeros((pad[0],) + v.shape[1:], v.dtype)
            if k == 'mn_seg':
                more[:] = 2
            if k == 'mn_val':
                more[:] = rng.normal(size=more.shape)
                more[:, WIDTHS[2]:] = 0
            v = np.concatenate([v, more])
        out[k] = v
    ref = f['m_ref'].copy()
    ok = ref >= 0
    ref[ok] = where[ref[ok]]
    o = f['m_off']
    for r in range(len(o) - 1):
        ref[o[r]:o[r + 1]] = rng.permutation(ref[o[r]:o[r + 1]])
    out['m_ref'] = ref
    return out, ic, inew


def doubled(rows):
    """`rows` twice (every memory token in two rows)."""
    B = rows.B
    return rows.take(np.concatenate([np.arange(B), np.arange(B)]))


def dedup(f):
    """`f` (every memory token new, rows doubled by `doubled`) with each token fed once: the second copy's references to
    the first copy's tokens (a caller's dedup within a batch)."""
    o, B2 = f['m_off'], len(f['m_off']) - 1
    B = B2 // 2
    half = int(o[B])
    keep = np.arange(half)
    out = dict(f)
    for k in ('mn_seg', 'mn_slot_hi', 'mn_slot_lo', 'mn_val'):
        out[k] = f[k][keep]
    ref = f['m_ref'].copy()
    ref[half:] = ref[half:] - half
    out['m_ref'] = ref
    return out


@pytest.mark.parametrize('graph', list(GRAPHS))
def test_cached_keys_values_give_the_same_answers(tmp_path, graph):
    """A caller's cache (docs/az.md 88): the graph fed every memory token new (NC = 0), then the same rows (doubled: each
    token in two rows, fed once) with a mix of cached rows (`mc_kv`, from the first call's `mn_kv`) and new tokens -
    shuffled, each row's references shuffled, every token cached (NN = 0), none cached, unreferenced padding - answers
    the same within float rounding, and torch's within 2e-5; `mn_kv` is each new token's keys / values whatever call
    embeds it."""
    import onnxruntime as ort
    net = mem_net(MEM)
    path, _ = export(net, tmp_path, graph)
    sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    sizes = OP.graph_sizes(sess)
    B = 24
    rows = doubled(gate_rows(net, with_memory(toy_batch(B, seed=51), seed=52, p_mem=0.8), kinds_of(B, 5)))
    f0 = OP.feeds(rows, v2=sizes)
    out0 = sess.run(None, f0)
    assert not np.asarray(out0[4]).any()
    kv0 = out0[5]
    assert kv0.shape == (len(f0['mn_seg']), 2 * net.mem_dim)
    f1 = dedup(f0)
    out1 = sess.run(None, f1)
    half = len(f1['mn_seg'])
    np.testing.assert_allclose(out1[5], kv0[:half], atol=1e-6)
    eager = OP.eager_answer(NetEvaluator(net, 'cpu'), rows)
    rng = np.random.default_rng(7)
    for p_cached, pad in ((0.5, (0, 0)), (1.0, (0, 0)), (0.0, (0, 0)), (0.3, (5, 9))):
        f, ic, inew = mixed_feeds(f1, out1[5], rng, p_cached, pad)
        if p_cached == 1.0:
            assert len(f['mn_seg']) == 0
        if p_cached == 0.0:
            assert len(f['mc_kv']) == 0
        out = sess.run(None, f)
        assert not np.asarray(out[4]).any(), (p_cached, pad)
        for u, v in zip(out[:4], out0[:4]):
            np.testing.assert_allclose(u, v, atol=2e-6)
        assert out[5].shape == (len(inew) + pad[0], 2 * net.mem_dim)
        np.testing.assert_allclose(out[5][:len(inew)], out1[5][inew], atol=1e-6)
        for x, y in zip(OP.answer(out, rows), eager):
            np.testing.assert_allclose(x, y, atol=2e-5)
    # (a batch whose rows reference nothing new and nothing cached: no memory at all)
    none = gate_rows(net, toy_batch(6, seed=53), kinds_of(6, 1))
    fz = OP.feeds(none, v2=sizes)
    assert len(fz['mn_seg']) == 0 and len(fz['mc_kv']) == 0 and len(fz['m_ref']) == 0
    oz = sess.run(None, fz)
    assert not np.asarray(oz[4]).any() and oz[5].shape == (0, 2 * net.mem_dim)
    for x, y in zip(OP.answer(oz, none), OP.eager_answer(NetEvaluator(net, 'cpu'), none)):
        np.testing.assert_allclose(x, y, atol=2e-5)


@pytest.mark.parametrize('graph', list(GRAPHS))
def test_bad_memory_inputs_are_refused_on_their_row(tmp_path, graph):
    """Refused on its row only (docs/az.md 88): a memory segment's token in the tail; a reference outside [0, NC + NN)
    (-1: the feeders' mark of a row whose memory tokens are out of order); a reference to a new token of a segment that
    is not a memory segment's. An unreferenced bad token refuses nothing."""
    import onnxruntime as ort
    net = mem_net(MEM)
    path, _ = export(net, tmp_path, graph)
    sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    sizes = OP.graph_sizes(sess)
    B = 10
    rows = gate_rows(net, with_memory(toy_batch(B, seed=61), seed=62, p_mem=1.0), np.full(B, ROW_LEAF, np.uint8))
    f = OP.feeds(rows, v2=sizes)
    assert not np.asarray(sess.run(None, f)[4]).any()

    def refused(g):
        return np.asarray(sess.run(None, g)[4])
    o = f['m_off']
    r = 3
    for bad in (-1, len(f['mn_seg']), 10 ** 6):
        g = dict(f, m_ref=f['m_ref'].copy())
        g['m_ref'][o[r]] = bad
        ref = refused(g)
        assert ref[r] >= 1 and ref.sum() == ref[r], (bad, ref)
    g = dict(f, mn_seg=f['mn_seg'].copy())
    j = int(f['m_ref'][o[r]])
    g['mn_seg'][j] = 0                                           # (the items segment: no memory segment)
    ref = refused(g)
    assert ref[r] >= 1 and ref.sum() == ref[r], ref
    g = dict(f, mn_seg=np.concatenate([f['mn_seg'], [0]]).astype(np.int32),
             mn_slot_hi=np.concatenate([f['mn_slot_hi'], [0]]).astype(np.int32),
             mn_slot_lo=np.concatenate([f['mn_slot_lo'], [0]]).astype(np.int32),
             mn_val=np.concatenate([f['mn_val'], np.zeros((1, f['mn_val'].shape[1]), np.float32)]))
    assert not refused(g).any()                                  # (unreferenced: refuses nothing)
    # a memory token in the tail: refused on its row (the trunk's tail takes none)
    t = rows.tail
    jm = int(np.flatnonzero(t.seg == 2)[0])
    rm = int(np.searchsorted(t.off, jm, side='right') - 1)
    g = dict(f)
    lo = int(f['t_off'][rm + 1])
    g['t_seg'] = np.insert(f['t_seg'], lo, 2).astype(np.int32)
    g['t_slot_hi'] = np.insert(f['t_slot_hi'], lo, 0).astype(np.int32)
    g['t_slot_lo'] = np.insert(f['t_slot_lo'], lo, 70).astype(np.int32)
    vo = int(np.sum([WIDTHS[int(s_)] for s_ in f['t_seg'][:lo]]))
    g['t_val'] = np.insert(f['t_val'], vo, np.zeros(WIDTHS[2], np.float32))
    g['t_off'] = f['t_off'] + (np.arange(B + 1) > rm)
    if 't_cap' in f:
        g['t_cap'] = np.zeros(len(f['t_cap']) + 1, np.int32)
    ref = refused(g)
    assert ref[rm] >= 1 and ref.sum() == ref[rm], ref
    # a row whose memory tokens are out of order: the feeder marks it (-1), the graph refuses it
    d = with_memory(toy_batch(B, seed=61), seed=62, p_mem=1.0)
    k = int(np.flatnonzero(d['t_seg'] == 2)[0])
    lo2 = int(np.searchsorted(d['t_off'], k, side='right') - 1)
    if d['t_seg'][k + 1] == 2 and k + 1 < d['t_off'][lo2 + 1]:
        d['t_slot'] = d['t_slot'].copy()
        d['t_slot'][k], d['t_slot'][k + 1] = d['t_slot'][k + 1], d['t_slot'][k]
        bad = gate_rows(net, d, np.full(B, ROW_LEAF, np.uint8))
        fb = OP.feeds(bad, v2=sizes)
        assert (fb['m_ref'] == -1).sum() == 1
        ref = refused(fb)
        assert ref[lo2] >= 1 and ref.sum() == ref[lo2], ref


@pytest.mark.parametrize('graph', list(GRAPHS))
def test_nothing_of_the_memory_reaches_the_first_attention(tmp_path, graph):
    """Structural (docs/az.md 88): no memory input is an ancestor of the first block's self-attention (its first fused
    attention node, or its first Softmax) - so nothing of the memory reaches T, the packed list, the gathers of the
    non-zeros or the trunk's tail (the fast graph's CUDA / DirectML failure of the in-graph split came with T depending on
    the memory flags); the memory inputs do reach the outputs."""
    import onnx
    net = mem_net(MEM)
    path, _ = export(net, tmp_path, graph)
    g = onnx.load(path).graph
    prod = {o: n for n in g.node for o in n.output}
    first = next(n for n in g.node if n.op_type in ('MultiHeadAttention', 'Attention', 'Softmax'))

    def ancestors(names):
        seen, todo, ins = set(), list(names), set()
        while todo:
            x = todo.pop()
            n = prod.get(x)
            if n is None:
                ins.add(x)
                continue
            if id(n) in seen:
                continue
            seen.add(id(n))
            todo.extend(i for i in n.input if i)
            for a in n.attribute:
                if a.g is not None:
                    todo.extend(i for nd in a.g.node for i in nd.input if i)
        return ins
    up = ancestors(first.input)
    assert 'x_val' in up and 't_off' in up
    assert not up & set(OX.MEM_KV_INPUTS), sorted(up & set(OX.MEM_KV_INPUTS))
    assert set(OX.MEM_KV_INPUTS) <= ancestors([o.name for o in g.output])


@pytest.mark.parametrize('graph', ['', 'fast', 'fast-matmul', 'fast-fixed', 'static'])
def test_batch_sizes_read_without_an_alias(tmp_path, graph, monkeypatch):
    """Structural (docs/az.md 88.2, the GPU bullet; `onnx_export.size_gathers`): in a memory network's graphs no Squeeze
    reads a Shape's output - every batch size read off an input's shape is a Gather(Shape, 0), a scalar with a buffer of
    its own. A Squeeze there is an alias of the Shape's host output, and ONNX Runtime 1.24.4's CUDA planner (CUDA and
    CPU streams in one session) gave such a size's buffer to another scalar while the size was live: the fixed graph
    failed ("Shape mismatch attempting to re-use buffer"), the static graph answered wrongly, the fast graph's float16
    copy failed (dynamic shapes, measured on the CUDA pack). The answers are the parity tests'. A network without memory
    exports as before: `size_gathers` never runs for it (its exports byte-identical)."""
    import onnx
    from onnx import numpy_helper
    net = mem_net(MEM)
    attention, fast = OX.graph_options(graph)
    path = str(tmp_path / 'm.onnx')
    OX.export(net, path, 'packed', {'checkpoint': 'toy'}, attention=attention, fast=fast)
    g = onnx.load(path).graph
    prod = {o: n for n in g.node for o in n.output}
    init = {i.name: i for i in g.initializer}
    reads = [n for n in g.node for i in n.input[:1] if i in prod and prod[i].op_type == 'Shape']
    assert not [n.name for n in reads if n.op_type in ('Squeeze', 'Unsqueeze', 'Reshape', 'Flatten', 'Identity')]
    sizes = [n for n in reads if n.op_type == 'Gather' and n.input[1] == OX.SIZE_INDEX]
    assert len(sizes) >= 4                                  # (B, nnz, the tail's and the memory's lengths at least)
    assert numpy_helper.to_array(init[OX.SIZE_INDEX]).tolist() == 0
    assert all(next(a.i for a in n.attribute if a.name == 'axis') == 0 for n in sizes)

    def refuse(model):
        raise AssertionError('size_gathers ran on a network without memory')
    monkeypatch.setattr(OX, 'size_gathers', refuse)
    plain = rand_net(TOY_TAIL_TOKENS, seed=3)
    OX.export(plain, str(tmp_path / 'p.onnx'), 'packed', {'checkpoint': 'toy'}, attention=attention, fast=fast)
    gp = onnx.load(str(tmp_path / 'p.onnx')).graph
    assert OX.SIZE_INDEX not in {i.name for i in gp.initializer}


# a memory network whose every tail segment is a memory segment, without option pointers (EoE's layout 7): the items a
# head segment only, hist and pre its tail
MEM_ONLY = dict(TOY_TAIL_TOKENS, option_pointers=False,
                segments=[{k: v for k, v in TOY_TAIL_TOKENS['segments'][0].items() if k != 'tail'}, HIST, PRE])
MEM_ONLY_WIDTHS = {0: 16, 1: 4, 2: 6}


@pytest.mark.parametrize('graph', ['default', 'fast'])
def test_memory_only_tail_pruned_graph(tmp_path, graph, monkeypatch):
    """A network whose tail is all memory and that has no option pointers (docs/az.md 88, `ZeroOnnx2.mem_only`): its
    default and fast graphs leave the trunk's tail out - fewer nodes, the same interface - and answer as the full graph
    (`PRUNE_TAIL` False) does on random EoE-like batches: memory tokens fed new, cached and mixed, rows without memory;
    `refused` the same on batches the network refuses (memory or other tokens in the tail, floats that do not fit the
    widths, overrides, a bad reference); torch's answers within 2e-5."""
    import onnx
    import onnxruntime as ort
    net = rand_net(MEM_ONLY, seed=5)
    assert net.mem == [1, 2] and net.tails == [1, 2] and not net.option_pointers
    with torch.no_grad():
        for xb in net.xblocks:
            xb.o.weight.normal_(0, 0.3)
    path, meta = export(net, tmp_path, graph)
    full = str(tmp_path / f'{graph}-full.onnx')
    with monkeypatch.context() as m:
        m.setattr(OX.ZeroOnnx2, 'PRUNE_TAIL', False)
        meta_full = OX.export(net, full, 'packed', {'checkpoint': 'toy'}, fast=GRAPHS[graph])
    assert meta == meta_full
    ga, gb = onnx.load(path).graph, onnx.load(full).graph
    assert [i.name for i in ga.input] == [i.name for i in gb.input]
    assert [o.name for o in ga.output] == [o.name for o in gb.output]
    assert len(ga.node) < len(gb.node) - 40, (len(ga.node), len(gb.node))
    sa, sb = (ort.InferenceSession(p, providers=['CPUExecutionProvider']) for p in (path, full))
    sizes = OP.graph_sizes(sa)
    assert sizes['memory'] == [1, 2]

    def rows_of(B, seed, p_mem):
        d = with_memory(toy_batch(B, seed=seed, p_tail=0.0, p_mark=0.0, p_gen=0.0), seed=seed + 1, p_mem=p_mem,
                        segs=(1, 2))
        return gate_rows(net, d, kinds_of(B, seed))

    rng = np.random.default_rng(9)
    batches = [rows_of(1, 70, 1.0), rows_of(7, 71, 0.7), rows_of(64, 72, 0.8), rows_of(40, 73, 0.0)]
    for rows in batches:
        f = OP.feeds(rows, v2=sizes)
        assert len(f['t_seg']) == 0                              # (every memory token apart from the tail)
        oa, ob = sa.run(None, f), sb.run(None, f)
        assert not np.asarray(oa[4]).any()
        for u, v in zip(oa, ob):
            np.testing.assert_allclose(u, v, rtol=0, atol=1e-6)
        for x, y in zip(OP.answer(oa, rows), OP.eager_answer(NetEvaluator(net, 'cpu'), rows)):
            np.testing.assert_allclose(x, y, atol=2e-5)
        if len(f['mn_seg']):
            g, _, _ = mixed_feeds(f, oa[5], rng, 0.6)
            ga_, gb_ = sa.run(None, g), sb.run(None, g)
            for u, v in zip(ga_, gb_):
                np.testing.assert_allclose(u, v, rtol=0, atol=1e-6)
            for u, v in zip(ga_[:4], oa[:4]):
                np.testing.assert_allclose(u, v, atol=2e-6)

    # refused batches: `refused` the same, row by row
    rows = batches[2]
    f = OP.feeds(rows, v2=sizes)
    B = rows.B

    def same_refused(g):
        ra, rb = np.asarray(sa.run(None, g)[4]), np.asarray(sb.run(None, g)[4])
        assert ra.any() and np.array_equal(ra, rb), (ra, rb)
    t = rows.tail
    # the memory tokens in the tail (as a feeder that does not split them would send them) and no memory input
    whole = OP.varlen_feeds(rows, None)
    assert len(whole['t_seg']) == t.NT > 0
    same_refused(dict(f, **{k: whole[k] for k in ('t_off', 't_seg', 't_slot_hi', 't_slot_lo', 't_val')}))
    # a tail token of another segment (the items: a head segment; one past the segments) on rows 3 and 5
    for sg in (0, 7):
        g = dict(f)
        g['t_off'] = (np.arange(B + 1) > 3).astype(np.int64) + (np.arange(B + 1) > 5)
        g['t_seg'] = np.array([sg, 1], np.int32)
        g['t_slot_hi'] = np.zeros(2, np.int32)
        g['t_slot_lo'] = np.array([9, 70], np.int32)
        g['t_val'] = rng.normal(size=MEM_ONLY_WIDTHS[min(sg, 2)] + MEM_ONLY_WIDTHS[1]).astype(np.float32)
        same_refused(g)
        same_refused(dict(g, t_val=g['t_val'][:-1]))            # (floats that do not fit the widths)
    # floats without a token
    same_refused(dict(f, t_val=np.ones(3, np.float32)))
    # overrides (no option pointers: every one refused) and a bad memory reference
    g = dict(f, ov_off=np.minimum(np.arange(B + 1), 4).astype(np.int64), ov_opt=np.zeros(4, np.int32),
             ov_seg=np.full(4, -1, np.int32), ov_col=np.zeros(4, np.int32), ov_slot_hi=np.zeros(4, np.int32),
             ov_slot_lo=np.zeros(4, np.int32))
    same_refused(g)
    g = dict(f, m_ref=f['m_ref'].copy())
    g['m_ref'][0] = -1
    same_refused(g)
