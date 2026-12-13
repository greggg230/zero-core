"""Prefix segments (docs/az.md 88): `toy_tail_hist`'s history tokens kept once per seat's store, rows taking runs of
its lists - the driver's sample dicts (`p_*` / `pr_*` / `ps_*`), their concatenation and cuts, canonical stores, a
mutable segment's runs (tokens that change, come back, reorder, go away), the packed floats, shard format v3 (written
and read back bit for bit), the finite guard, and the window: `Window.tail.take` = the full dense rows,
`Window.batch(tokens=...)`'s sparse memory = the batch of a window of the same rows stored dense, tensor for tensor."""
import numpy as np
import pytest
import torch

from zero import _engine as E
from zero import data, games as G, package, protocol
from zero import rows as R
from zero.finite import shard_problems

GAME = 'toy_tail_hist'
INFO = dict(E.game_info_of(GAME))
LAY = package.TOY_TAIL_HIST_TOKENS
WIDTHS = G.tail_widths(INFO)
F, A = INFO['num_features'], INFO['num_actions']


def samples(n_games=8, seed=5, items0=5):
    from test_tail_rows import echo
    seat = G.nn_seat(sims=10, selfplay=True, temp_moves=40, view_samples=0.5)
    d = G.Driver(GAME, [[seat, seat]] * n_games, spec={'items0': items0, 'max_moves': 40}, concurrency=n_games,
                 seed=seed, record=True)
    parts = []
    while True:
        b = d.next_batch()
        if b is None:
            break
        d.submit(b.id, *echo(b, b.x))
        parts.append(d.take_samples())
    parts.append(d.take_samples())
    return protocol.concat_samples(parts)


@pytest.fixture(scope='module')
def S():
    return samples()


def naive_full(s, widths=WIDTHS):
    """Each row's full tail, rebuilt row by row in plain Python: [(seg, slot, floats)] per row."""
    w = {k: v[0] for k, v in widths.items()}
    segs = [int(x) for x in s['p_segs']] if 'p_segs' in s else []
    K = len(segs)
    out = []
    fo = 0
    for r in range(len(s['player'])):
        row = []
        for t in range(int(s['t_off'][r]), int(s['t_off'][r + 1])):
            sg = int(s['t_seg'][t])
            row.append((sg, int(s['t_slot'][t]), s['t_val'][fo:fo + w[sg]].copy()))
            fo += w[sg]
        if K and s['p_store'][r] >= 0:
            st = int(s['p_store'][r])
            for k in range(K):
                base = int(s['ps_off'][st * K + k])
                for q in range(int(s['pr_off'][r * K + k]), int(s['pr_off'][r * K + k + 1])):
                    a, n = base + int(s['pr_start'][q]), int(s['pr_len'][q])
                    assert n >= 1 and a + n <= int(s['ps_off'][st * K + k + 1])
                    for tok in range(a, a + n):
                        v = np.zeros(w[segs[k]], np.asarray(s['ps_val']).dtype)
                        for j in range(int(s['ps_nz'][tok]), int(s['ps_nz'][tok + 1])):
                            v[int(s['ps_col'][j])] = s['ps_val'][j]
                        row.append((segs[k], int(s['ps_slot'][tok]), v))
        elif K:
            assert s['pr_off'][r * K] == s['pr_off'][(r + 1) * K]
        out.append(row)
    return out


def tail_rows(t):
    """A Tail's rows as [(seg, slot, floats)] per row."""
    vo = t.voff()
    return [[(int(t.seg[j]), int(t.slot[j]), t.val[vo[j]:vo[j + 1]]) for j in range(t.off[r], t.off[r + 1])]
            for r in range(t.N)]


def same_rows(a, b):
    assert len(a) == len(b)
    for r, (x, y) in enumerate(zip(a, b)):
        assert [(s, l) for s, l, _ in x] == [(s, l) for s, l, _ in y], f'row {r}'
        for (_, _, u), (_, _, v) in zip(x, y):
            assert u.dtype == v.dtype and np.array_equal(u.view(np.uint16 if u.dtype == np.float16 else np.uint32),
                                                         v.view(np.uint16 if v.dtype == np.float16 else np.uint32)), f'row {r}'


def dense_dict(s):
    """`s` with its rows' full tails in t_* and no stores (what a driver without prefix segments would give)."""
    t = R.Tail.from_arrays(s, WIDTHS)
    d = {k: v for k, v in s.items() if k not in protocol.PREFIX_SAMPLE_KEYS}
    d.update(t.sample_arrays())
    return d


def test_samples_carry_stores(S):
    assert INFO['prefix_segs'] == [2, 3]
    assert list(S['p_segs']) == [2, 3] and S['p_store'].dtype == np.int32 and S['pr_off'].dtype == np.int64
    assert S['pr_start'].dtype == S['pr_len'].dtype == np.uint32
    assert S['ps_val'].dtype == np.float32 and S['ps_col'].dtype == np.uint16
    protocol.validate_samples(S, F, tails=WIDTHS)
    N = len(S['player'])
    assert len(S['pr_off']) == 2 * N + 1 and not np.isin(S['t_seg'], [2, 3]).any()
    taken = int(S['pr_len'].sum())
    # one store a seat and game; a marked item taken (a markh token changed) costs a row a second run, not a store
    assert len(S['ps_off']) - 1 <= 2 * 2 * 8 and int(np.diff(S['pr_off']).max()) >= 2
    # the driver's stores are canonical: Prefix.take of every row gives them back, array for array
    again = R.Prefix.from_arrays(S, WIDTHS).take(np.arange(N)).arrays()
    assert all(np.array_equal(again[k], S[k]) and again[k].dtype == S[k].dtype for k in protocol.PREFIX_SAMPLE_KEYS)
    assert (S['p_store'] >= 0).sum() > N // 2 and len(S['ps_slot']) * 4 < taken, (len(S['ps_slot']), taken)
    # the vectorised rebuild = the row-by-row one; the dense rows hold the history (a moves token per move)
    full = R.Tail.from_arrays(S, WIDTHS)
    same_rows(tail_rows(full), naive_full(S))
    assert full.NT == S['t_seg'].size + taken
    own = R.Tail.from_arrays(S, WIDTHS, full=False)
    assert own.NT == len(S['t_seg'])


def test_concat_and_cuts_keep_the_rows(S):
    N = len(S['player'])
    full = tail_rows(R.Tail.from_arrays(S, WIDTHS))
    cuts = [0, 7, 8, N // 3, N // 2 + 1, N]
    parts = [protocol.take_rows(S, a, b, WIDTHS) for a, b in zip(cuts, cuts[1:])]
    for (a, b), p in zip(zip(cuts, cuts[1:]), parts):
        same_rows(tail_rows(R.Tail.from_arrays(p, WIDTHS)), full[a:b])
        # canonical: stores in the order of their first row, every store used, lists cut to the most a row takes
        st = p['p_store'][p['p_store'] >= 0]
        if len(st):
            assert np.array_equal(np.unique(st), np.arange(st.max() + 1))
            assert np.all(np.maximum.accumulate(st) == st) or np.all(np.diff(np.maximum.accumulate(st)) <= 1)
    c = protocol.concat_samples(parts)
    protocol.validate_samples(c, F, tails=WIDTHS)
    same_rows(tail_rows(R.Tail.from_arrays(c, WIDTHS)), full)
    for k in ('x', 'pi', 'opt_off', 't_off', 'pr_off'):
        assert np.array_equal(c[k], S[k]) if k != 'pr_off' else len(c[k]) == len(S[k])
    # a part without stores (its full tails) beside parts with them
    mixed = protocol.concat_samples([parts[0], dense_dict(parts[1]), parts[2]])
    a, b = cuts[0], cuts[3]
    same_rows(tail_rows(R.Tail.from_arrays(mixed, WIDTHS)), full[a:b])
    assert (mixed['p_store'][cuts[1]:cuts[2]] == -1).all()


def write(tmp, s, name='a', rows=40, meta_info=INFO):
    m = dict({'game': GAME, 'features': F, 'actions': A, 'iter': 1}, **data.shard_format({'shard_sparse': 1}, meta_info))
    w = data.ShardWriter(str(tmp), name, rows=rows, meta=m)
    w.add(s)
    w.close()
    return sorted(data.shard_paths(str(tmp)))


def test_v3_shards_round_trip(tmp_path, S):
    paths = write(tmp_path, S)
    assert len(paths) == 1
    p = data.read_shard(paths[0], dense=False)
    m = p['meta']
    assert m['x_version'] == 3 and m['p_segs'] == [2, 3]
    assert list(m)[:7] == ['game', 'features', 'actions', 'iter', 'x_format', 't_segs', 'option_pointers']
    uints = (np.uint8, np.uint16, np.uint32, np.uint64)
    assert p['p_store'].dtype in (np.int8, np.int16, np.int32, np.int64)
    assert all(p[k].dtype in uints for k in ('pr_n', 'pr_start', 'pr_len', 'ps_n', 'ps_dslot', 'ps_n1', 'ps_n2'))
    assert (p['ps_col'].dtype, p['ps_val'].dtype) == (np.uint8, np.float16)
    assert len(p['pr_n']) == 2 * len(S['player']) and int(p['pr_n'].sum()) == len(p['pr_start']) == len(p['pr_len'])
    assert int(p['ps_n'].sum()) == len(p['ps_dslot']) == len(p['ps_n1']) == len(p['ps_n2'])
    with np.load(paths[0]) as z:
        names = list(z.files)
    assert names[names.index('t_ptr'):] == list(data.ROW_KEYS_V3 + data.PREFIX_KEYS)
    # the own tokens' floats packed too: counts of ones and others, delta columns, the others' float16s
    assert p['t_slot'].dtype in uints and (p['t_col'].dtype, p['t_val'].dtype) == (np.uint8, np.float16)
    assert len(p['t_n1']) == len(p['t_n2']) == len(p['t_seg']) and int(p['t_n2'].sum()) == len(p['t_val'])
    for v in (p['t_val'], p['ps_val']):
        assert not np.any(np.isin(v.view(np.uint16), [0, R.F16_ONE])), 'a stored +0 / 1.0'
    # (the ones are most of the stored floats: they take a column byte each, no value)
    assert int(p['ps_n1'].sum()) > int(p['ps_n2'].sum())
    tail, _ = data.shard_tail(p, WIDTHS)
    assert isinstance(tail, R.PTail) and isinstance(tail.own, R.STail)
    own16 = R.Tail(S['t_off'], S['t_seg'], S['t_slot'], S['t_val'].astype(np.float16), WIDTHS)
    same_rows(tail_rows(tail.own.dense()), tail_rows(own16))
    want = naive_full(S)
    want16 = [[(s, l, v.astype(np.float16)) for s, l, v in row] for row in want]
    same_rows(tail_rows(tail.dense()), want16)
    assert not np.any(p['ps_val'].view(np.uint16) == 0)
    assert all(k not in data.read_shard(paths[0], head_only=True) for k in data.PREFIX_KEYS + data.ROW_KEYS_V3)
    # convert_shard keeps a v3 shard v3, its members as stored
    dst = str(tmp_path / 'conv' / 'c.npz')
    data.convert_shard(paths[0], dst)
    c = data.read_shard(dst, dense=False)
    assert c['meta']['x_version'] == 3 and all(np.array_equal(c[k], p[k]) for k in data.ROW_KEYS_V3 + data.PREFIX_KEYS)
    with pytest.raises(ValueError, match='R10'):
        data.shard_features(paths[0])
    # written again from the shard's own rows (heldout's way): the same members, byte for byte
    assert shard_problems(p) == []
    bad = dict(p)
    bad['ps_val'] = p['ps_val'].copy()
    bad['ps_val'][3] = np.float16(np.inf)
    bad['t_val'] = p['t_val'].copy()
    bad['t_val'][2] = np.float16(np.nan)
    pr = shard_problems(bad)
    assert any(x.startswith('ps_val') for x in pr) and any(x.startswith('t_val') and 'token(s)' in x for x in pr)
    # a float32 value whose float16 is +0 is dropped, a -0.0 kept: the dense rows of the cast, bit for bit
    s3 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in S.items()}
    s3['ps_val'][0], s3['ps_val'][1] = 1e-9, -0.0
    q = data.read_shard(write(tmp_path / 'tiny', s3)[0], dense=False)
    assert len(R.Prefix.from_shard(q, WIDTHS, [2, 3]).val) == len(S['ps_val']) - 1
    t3, _ = data.shard_tail(q, WIDTHS)
    same_rows(tail_rows(t3.dense()), [[(s, l, v.astype(np.float16)) for s, l, v in row] for row in naive_full(s3)])


def test_many_shards_and_a_reader_of_before(tmp_path, S):
    paths = write(tmp_path, S, rows=1)                 # (a shard per sample dict added: one here)
    assert data.read_shard(paths[0])['meta']['x_version'] == 3
    old = data.X_VERSION_MAX
    try:
        data.X_VERSION_MAX = 2                          # (a reader of before refuses it: it would drop the stores)
        with pytest.raises(ValueError, match='version 3'):
            data.read_shard(paths[0])
    finally:
        data.X_VERSION_MAX = old


def windows(tmp_path, S):
    """(a window of v3 shards, a window of the same rows written dense - format v2 without stores)."""
    N = len(S['player'])
    cuts = [0, N // 3, 2 * N // 3, N]
    parts = [protocol.take_rows(S, a, b, WIDTHS) for a, b in zip(cuts, cuts[1:])]
    pv3, pv2 = [], []
    info2 = dict(INFO, prefix_segs=[])
    for k, p in enumerate(parts):
        pv3 += write(tmp_path / 'v3', p, name=f's{k}', rows=10 ** 6)
        pv2 += write(tmp_path / 'v2', dense_dict(p), name=f's{k}', rows=10 ** 6, meta_info=info2)
    assert data.read_shard(pv2[0])['meta']['x_version'] == 2
    return sorted(pv3), sorted(pv2)


@pytest.mark.parametrize('kw', [{}, {'sparse': True}, {'cache': 'cache'}, {'budget_rows': 50}])
def test_window_rows_and_memory(tmp_path, S, kw):
    p3, p2 = windows(tmp_path, S)
    if kw.get('cache'):
        kw = dict(kw, cache=data.WindowCache())
    W3 = data.Window(p3, F, A, layout=LAY, seed=4, **kw)
    W2 = data.Window(p2, F, A, layout=LAY, seed=4, **{k: (data.WindowCache() if k == 'cache' else v) for k, v in kw.items()})
    assert isinstance(W3.tail, R.PTail) and isinstance(W2.tail, R.Tail) and W3.N == W2.N
    idx = np.random.default_rng(1).permutation(W3.N)[:min(37, W3.N)]
    same_rows(tail_rows(W3.tail.take(idx)), tail_rows(W2.tail.take(idx)))
    assert np.array_equal(W3.tail.counts(), W2.tail.counts())
    assert W3.nbytes < W2.nbytes or 'budget_rows' in kw       # (a subsample keeps few rows per store)
    tok = (R.present_index(LAY), 8)
    for flat in (False, True):
        b3 = W3.batch(idx, tokens=tok, flat_tail=flat)
        b2 = W2.batch(idx, tokens=tok, flat_tail=flat)
        assert set(b3) == set(b2) and 'mem' in b3
        for k in b2:
            if isinstance(b2[k], dict):
                assert set(b2[k]) == set(b3[k]), k
                for j in b2[k]:
                    assert torch.equal(b2[k][j], b3[k][j]), (k, j)
            else:
                assert torch.equal(b2[k], b3[k]), k
    # the memory, densified = the dense memory tokens of the full rows (Tail.padded), bit for bit
    full = W3.tail.take(idx)
    _, mt = full.split_memory(R.memory_segs(LAY))
    row, seg, slot, val = mt.padded()
    m = b3['mem']
    dense = torch.zeros((len(m['row']), val.shape[1]), dtype=torch.float32).index_put_((m['nz_tok'], m['nz_col']), m['nz_val'])
    assert torch.equal(m['row'], torch.from_numpy(row)) and torch.equal(m['seg'], torch.from_numpy(seg))
    assert torch.equal(m['slot'], torch.from_numpy(slot))
    assert np.array_equal(dense.numpy().view(np.uint32), val.view(np.uint32))
    cnt = mt.counts()
    assert m['full'].shape == (len(idx), int(cnt.max()))
    assert all(int((m['full'][r] >= 0).sum()) == cnt[r] for r in range(len(idx)))
    assert int(m['full'].max()) == len(m['row']) - 1
    # the trunk's tokens alone in 'tail' / 'full'
    trunk, _ = full.split_memory(R.memory_segs(LAY))
    assert int(b3['ntok'].sum()) == int((R.presence(W3.features(idx, np.float32), LAY)).sum()) + trunk.NT
    # without tokens: the full dense rows (the network's dynamic forward splits them)
    e3, e2 = W3.batch(idx), W2.batch(idx)
    assert 'mem' not in e3 and all(torch.equal(e3['tail'][j], e2['tail'][j]) for j in e2['tail'])


def test_gated_rows_and_heldout_keep_the_stores(tmp_path, S):
    from zero import heldout
    from zero.run import gated_rows
    p3, p2 = windows(tmp_path, S)
    W3 = data.Window(p3, F, A, layout=LAY)
    W2 = data.Window(p2, F, A, layout=LAY)

    class M:
        gated = [1, 2, 3]
    for a, b in zip(gated_rows(M, W3), gated_rows(M, W2)):
        assert np.array_equal(a, b)
    out = str(tmp_path / 'held.npz')
    heldout.make(p3, out, rows=10 ** 6, seed=0)
    h = data.read_shard(out, dense=False)
    assert h['meta']['x_version'] == 3 and h['meta']['p_segs'] == [2, 3]
    tail, _ = data.shard_tail(h, WIDTHS)
    same_rows(tail_rows(tail.dense()), tail_rows(W3.tail.dense()))


def test_packed_floats_round_trip():
    rng = np.random.default_rng(3)
    T = 300
    cnt = rng.integers(0, 12, T)
    cnt[:3] = 0
    nz = np.concatenate([np.zeros(1, np.int64), np.cumsum(cnt)])
    col = np.concatenate([np.sort(rng.choice(900, c, replace=False)) for c in cnt]).astype(np.uint16)
    val = rng.choice(np.array([1.0, 1.0, 1.0, 0.5, -0.0, -1.0, 2.0, 65504.0], np.float16), int(nz[-1]))
    pk = R.pack_floats(nz, col, val)
    assert pk['col'].dtype == np.uint8 and pk['n1'].dtype == np.uint8 and np.any(pk['col'] == 255)
    assert int(pk['n1'].sum()) == int((val.view(np.uint16) == R.F16_ONE).sum()) and len(pk['val']) == int(pk['n2'].sum())
    nz2, col2, val2 = R.unpack_floats(pk['n1'], pk['n2'], pk['col'], pk['val'])
    assert np.array_equal(nz2, nz) and np.array_equal(col2, col), 'columns ascending in each token'
    for t in range(T):
        a = sorted(zip(col[nz[t]:nz[t + 1]].tolist(), val[nz[t]:nz[t + 1]].view(np.uint16).tolist()))
        b = sorted(zip(col2[nz[t]:nz[t + 1]].tolist(), val2[nz[t]:nz[t + 1]].view(np.uint16).tolist()))
        assert a == b, t
    # packing the unpacked floats (ones first) gives the same bytes; a cut stream is refused
    pk2 = R.pack_floats(nz2, col2, val2)
    assert all(np.array_equal(pk[k], pk2[k]) for k in pk)
    with pytest.raises(ValueError, match='packed floats'):
        R.unpack_floats(pk['n1'], pk['n2'], pk['col'][:-1], pk['val'])
    off = np.array([0, 3, 3, 7, 8])
    sl = np.array([0, 1, 2, 5, 4, 9, 9, 7], np.uint32)
    ds = R.delta_slots(sl, off)
    assert ds.tolist() == [0, 2, 2, 10, 1, 10, 0, 14] and np.array_equal(R.undelta_slots(ds, off), sl)
    assert R.narrow_uint(np.array([255])).dtype == np.uint8 and R.narrow_uint(np.array([256])).dtype == np.uint16
    assert R.narrow_uint(np.array([1 << 16])).dtype == np.uint32 and R.narrow_uint(np.array([1 << 40])).dtype == np.uint64


def mutable_prefix():
    """A Prefix of two seats' rows over two prefix segments, segment 0 mutable (tokens that change, come back,
    reorder, go away), built by matching each row's tokens against its seat's lists as the driver does."""
    segs, widths = [5, 6], {5: 4, 6: 3}
    rng = np.random.default_rng(7)
    rows = []
    for r in range(60):
        seat = r % 2
        n0 = int(rng.integers(0, 6))
        mut = [(j, tuple(np.float32(x) for x in rng.choice([0.0, 1.0, 0.5, -0.0], 4))) for j in range(n0)]
        hist = [(j, (np.float32(1.0), np.float32(j / 8), np.float32(0.0))) for j in range(r // 2 + int(rng.integers(0, 2)))]
        rows.append((seat, [mut, hist]))
    lists = {}
    store, roff, rstart, rlen = [], [0], [], []
    for seat, segtoks in rows:
        any_tok = any(len(t) for t in segtoks)
        store.append(seat if any_tok else -1)
        for k, toks in enumerate(segtoks):
            L = lists.setdefault((seat, k), [])
            cur = None
            runs = []
            for tok in toks:
                key = (tok[0], tuple(np.asarray(tok[1], np.float32).view(np.uint32).tolist()))
                if cur and cur[0] + cur[1] < len(L) and L[cur[0] + cur[1]] == key:
                    cur[1] += 1
                    continue
                pos = max((i for i, x in enumerate(L) if x == key), default=None)
                if pos is None:
                    L.append(key)
                    pos = len(L) - 1
                if cur and cur[0] + cur[1] == pos:
                    cur[1] += 1
                else:
                    if cur:
                        runs.append(cur)
                    cur = [pos, 1]
            if cur:
                runs.append(cur)
            if store[-1] >= 0:
                rstart += [a for a, _ in runs]
                rlen += [n for _, n in runs]
            roff.append(len(rstart))
    off, slot, nz, col, val = [0], [], [0], [], []
    for seat in (0, 1):
        for k in (0, 1):
            for sl, bits in lists.get((seat, k), []):
                v = np.asarray(bits, np.uint32).view(np.float32)
                c = np.flatnonzero(np.asarray(bits) != 0)
                slot.append(sl)
                col += c.tolist()
                val += v[c].tolist()
                nz.append(len(col))
            off.append(len(slot))
    want = [[(segs[k], sl, np.asarray(v, np.float32)) for k in (0, 1) for sl, v in segtoks[k]] for _, segtoks in rows]
    pre = R.Prefix(segs, store, roff, rstart, rlen, off, slot, nz, col, np.asarray(val, np.float32), widths)
    return pre, want, widths


def test_mutable_segment_runs_and_canonical_cuts():
    pre, want, widths = mutable_prefix()
    N = pre.N
    own = R.Tail.empty(N, widths)
    same_rows(tail_rows(R.PTail(own, pre).take(np.arange(N))), want)
    assert int(np.diff(pre.roff).max()) >= 3, 'no row of several runs'
    rng = np.random.default_rng(2)
    for _ in range(20):
        idx = rng.integers(0, N, int(rng.integers(1, N)))
        c = pre.take(idx)
        same_rows(tail_rows(R.PTail(R.Tail.empty(len(idx), widths), c).take(np.arange(len(idx)))), [want[i] for i in idx])
        # canonical: every list token taken by some row, runs never adjacent, take again the same arrays
        L = c.lens()
        i, k, t = c.toks(np.arange(c.N))
        assert np.array_equal(np.unique(t), np.arange(c.NS))
        rs = c.run_rowseg()
        assert not np.any((rs[1:] == rs[:-1]) & (c.rstart[:-1].astype(np.int64) + c.rlen[:-1] == c.rstart[1:]))
        again = c.take(np.arange(c.N)).arrays()
        assert all(np.array_equal(again[kk], v) for kk, v in c.arrays().items())
        assert np.array_equal(L, pre.lens()[idx])
    # concat of cuts = the rows; the shard arrays round trip (float16)
    parts = [pre.take(np.arange(a, b)) for a, b in ((0, 13), (13, 14), (14, N))]
    cat = R.Prefix.concat(parts)
    same_rows(tail_rows(R.PTail(own, cat).take(np.arange(N))), want)
    c16 = pre.take(np.arange(N)).cast(np.float16)
    back = R.Prefix.from_shard(c16.shard_arrays(), widths, [5, 6])
    same_rows(tail_rows(R.PTail(R.Tail.empty(N, widths, np.float16), back).take(np.arange(N))),
              [[(s, l, v.astype(np.float16)) for s, l, v in row] for row in want])
    # the sparse memory of the stored rows = their dense memory
    m = R.memory_mem(R.Tail.empty(5, widths), pre, np.arange(5, 10), 'cpu')
    full = R.PTail(own, pre).take(np.arange(5, 10))
    dense = torch.zeros((len(m['row']), 4)).index_put_((m['nz_tok'], m['nz_col']), m['nz_val'])
    row, seg, slot, val = full.padded()
    assert np.array_equal(dense.numpy().view(np.uint32), val.view(np.uint32))


def test_batches_without_tails_search_the_same():
    """`set_batch_tails(False)` (docs/search.md 2.23): the batches leave the tail tokens out - nothing is made dense -
    and a search whose evaluator reads none of them (the uniform one) plays and records the same."""
    from zero.infer import UniformEvaluator

    def run(tails):
        seat = G.nn_seat(sims=10, selfplay=True, temp_moves=40)
        d = G.Driver(GAME, [[seat, seat]] * 4, spec={'items0': 5, 'max_moves': 40}, concurrency=4, seed=7, record=True)
        if not tails:
            d.set_batch_tails(False)
        ev, parts, keys = UniformEvaluator(), [], set()
        while True:
            b = d.next_batch()
            if b is None:
                break
            keys |= set(b.a)
            assert (b.tail is None) == (not tails)
            d.submit(b.id, *ev(b))
            parts.append(d.take_samples())
        parts.append(d.take_samples())
        return protocol.concat_samples(parts), keys

    (a, ka), (b, kb) = run(True), run(False)
    assert {'t_off', 't_seg', 't_slot', 't_val'} <= ka and not {'t_off', 't_seg', 't_slot', 't_val'} & kb
    assert sorted(a) == sorted(b)
    for k in a:
        assert np.array_equal(np.asarray(a[k]), np.asarray(b[k])), k
