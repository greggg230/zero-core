"""zero-onnx/2 of a network with memory segments (docs/az.md 88): every graph variant - the default, the fast, the fast
at fixed capacities, the static - takes the memory tokens in the tail as the worker feeds any tail token and takes them
apart inside the graph (the trunk's tail without them, each row's memory keys / values for the blocks' reads); its
answers are torch's (eager `forward` and `forward_static`, `zero.onnx_parity`) within 2e-5 on rows with trunk tail tokens
and memory tokens of a plain and a prefix memory segment, rows without memory, an ungated and a gated layout; an
override naming a memory token is refused on its row (as torch refuses it); the metadata names the memory; a network
without memory segments exports as before (no `memory` key). Skipped without onnx / onnxscript / onnxruntime."""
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


def with_memory(d, seed, p_mem=0.7):
    """`toy_batch`'s rows with memory tokens after each row's tail (hist: 1-6 tokens, pre: 0-3, with p_mem; slots
    sorted, some large)."""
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
                    seg.append(s)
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
    assert json.loads(meta['memory']) == {'segments': [2, 3], 'dim': net.mem_dim, 'heads': net.mem_heads}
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
    t = rows.tail
    j = int(np.flatnonzero(t.seg == 2)[0])
    voff = np.concatenate([[0], np.cumsum([WIDTHS[int(s)] for s in t.seg])])
    f2 = dict(f, t_val=f['t_val'].copy())
    f2['t_val'][voff[j]:voff[j + 1]] += 1.0
    b = sess.run(None, f2)
    r = int(np.searchsorted(t.off, j, side='right') - 1)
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
    `mem_cap` [M] a row's memory tokens (at most), the fixed graph's `tk_cap` [NK] the batch's trunk tail tokens; larger
    capacities give the same answers (padding, masked); a row with more memory tokens than M is refused, and every row
    when the trunk's tail passes NK."""
    import onnxruntime as ort
    net = mem_net(MEM)
    path, meta = export(net, tmp_path, graph)
    names = ['mem_cap'] + (['tk_cap'] if graph == 'fixed' else [])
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
    if graph == 'fixed':
        assert len(f['tk_cap']) == int(nk.sum())
    base = sess.run(None, f)
    assert not np.asarray(base[4]).any()
    wide = dict(f, t_cap=np.zeros(len(f['t_cap']) + 3, np.int32), mem_cap=np.zeros(len(f['mem_cap']) + 5, np.int32))
    if graph == 'fixed':
        wide['tk_cap'] = np.zeros(len(f['tk_cap']) + 7, np.int32)
    out = sess.run(None, wide)
    assert not np.asarray(out[4]).any()
    for u, v in zip(base[:4], out[:4]):
        np.testing.assert_allclose(u, v, atol=2e-6)
    M = int(nm.max())
    short = sess.run(None, dict(f, mem_cap=np.zeros(M - 1, np.int32)))
    ref = np.asarray(short[4])
    assert (ref[nm == M] >= 1).all() and not ref[nm < M].any(), (ref, nm)
    if graph == 'fixed':
        ref = np.asarray(sess.run(None, dict(f, tk_cap=np.zeros(int(nk.sum()) - 1, np.int32)))[4])
        assert (ref >= 1).all()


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
    assert len(big) == 1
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
    assert np.array_equal(a[-1], b[-1])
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
