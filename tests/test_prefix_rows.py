"""Prefix segments (docs/az.md 88): `toy_tail_hist`'s history tokens kept once per seat's store - the driver's sample
dicts (`p_*` / `ps_*`), their concatenation and cuts, shard format v3 (written and read back bit for bit), the finite
guard, and the window: `Window.tail.take` = the full dense rows, `Window.batch(tokens=...)`'s sparse memory = the
batch of a window of the same rows stored dense, tensor for tensor."""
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
                for tok in range(base, base + int(s['p_len'][r * K + k])):
                    v = np.zeros(w[segs[k]], np.asarray(s['ps_val']).dtype)
                    for q in range(int(s['ps_nz'][tok]), int(s['ps_nz'][tok + 1])):
                        v[int(s['ps_col'][q])] = s['ps_val'][q]
                    row.append((segs[k], int(s['ps_slot'][tok]), v))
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
    assert list(S['p_segs']) == [2, 3] and S['p_store'].dtype == np.int32 and S['p_len'].dtype == np.uint32
    assert S['ps_val'].dtype == np.float32 and S['ps_col'].dtype == np.uint16
    protocol.validate_samples(S, F, tails=WIDTHS)
    N = len(S['player'])
    assert len(S['p_len']) == 2 * N and not np.isin(S['t_seg'], [2, 3]).any()
    taken = int(S['p_len'].sum())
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
    for k in ('x', 'pi', 'opt_off', 't_off', 'p_len'):
        assert np.array_equal(c[k], S[k]) if k != 'p_len' else len(c[k]) == len(S[k])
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
    dt = {k: p[k].dtype for k in data.PREFIX_KEYS}
    assert dt == {'p_store': np.int32, 'p_len': np.uint32, 'ps_off': np.int64, 'ps_slot': np.uint32,
                  'ps_nnz': np.uint16, 'ps_col': np.uint16, 'ps_val': np.float16}
    with np.load(paths[0]) as z:
        names = list(z.files)
    assert names[names.index('t_ptr'):] == list(data.ROW_KEYS_V3 + data.PREFIX_KEYS)
    # the own tokens' floats sparse too (docs/az.md 88.2): counts, columns, the non-zero float16s
    assert (p['t_nnz'].dtype, p['t_col'].dtype, p['t_val'].dtype) == (np.uint16, np.uint16, np.float16)
    assert len(p['t_nnz']) == len(p['t_seg']) and int(p['t_nnz'].sum()) == len(p['t_col']) == len(p['t_val'])
    assert not np.any(p['t_val'].view(np.uint16) == 0)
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
    assert len(q['ps_val']) == len(S['ps_val']) - 1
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
