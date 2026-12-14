"""An evaluator's cache of memory tokens' keys / values (docs/az.md 88.6).

A memory token's keys / values (`TokenNet.memory_kv_tokens`: `mem_kv(mem_ln(embedding))`) are a function of the token
alone - its segment, slot and floats - and, within a search, nearly every leaf repeats its tokens (a seat's history is
append-only). `MemoryKVCache.prepare` takes a batch's tail apart: the trunk's tail, and the memory as `forward`'s
`mem` = {'kv', 'full'} - each distinct token's keys / values from the cache, the tokens it does not hold embedded in one
batch and kept.

Exact: a token is keyed by a 64-bit hash of its content (segment, slot, its floats' bits: a -0.0 counts), computed
vectorised over the batch (each memory segment's tokens as one [k, width] block of bits: a dot with random odd 64-bit
weights, wrapping); a hit is then compared with the stored token in full (segment, slot, every float's bits), and a
token that matches neither the stored one nor its batch twin is embedded apart, never cached. So the answers are those without the cache to float rounding (the embedding of a token in a batch
of other tokens: the products' blocking). Bounded by bytes: past the budget the cache is emptied (a generation);
eviction costs only recompute. The keys / values are those of the weights at insertion: `clear` on new weights
(NetEvaluator does)."""
import os
import threading

import numpy as np
import torch

DEFAULT_MB = 256
_MEMO_HEAD = 4                 # a run remembered by its first tokens (their hashes and slots)
_MEMO_RUNS = 64                # runs remembered (a few per concurrent game and seat)
_MAX_RUNS = 4                  # a block's hits compared by slices up to this many runs, else by a gather
_ENTRY_OVERHEAD = 160          # per cached token: the dict's entry and key (an int), the index arrays
INDEX_ENV = 'ZERO_MEM_INDEX'   # '1': drivers' batches through a memory index (docs/az.md 88.9; `infer.drive`)
INDEX_MB_ENV = 'ZERO_MEM_INDEX_MB'
INDEX_DEFAULT_MB = 2048        # the index's entries and the pool's rows (a run's local self-play: ~600k tokens)


def _mix(x):
    """splitmix64's finalizer on uint64 [n] (in place, wrapping)."""
    x ^= x >> np.uint64(30)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(27)
    x *= np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(31)
    return x


def _ranges(starts, lens):
    lens = np.asarray(lens, np.int64)
    if not len(lens):
        return np.zeros(0, np.int64)
    ends = np.cumsum(lens)
    if not int(ends[-1]):
        return np.zeros(0, np.int64)
    return np.repeat(np.asarray(starts, np.int64) - (ends - lens), lens) + np.arange(int(ends[-1]), dtype=np.int64)


def _up(a, device):
    """numpy `a` on `device`: to CUDA through pinned memory without waiting (a pageable copy waits for the device
    stream: for everything queued before it, an evaluator's graphs in flight included); elsewhere as `.to`."""
    t = torch.from_numpy(np.ascontiguousarray(a))
    d = torch.device(device)
    if d.type == 'cuda':
        return t.pin_memory().to(d, non_blocking=True)
    return t.to(d)


def _device(device):
    """`device` as its tensors report it: 'cuda' (no index) is the current CUDA device ('cuda:0'). A pool made on
    torch.device('cuda') reports cuda:0, which never equals torch.device('cuda'): compared unnormalised, every call
    made a new pool - the cache emptied before each batch, every token embedded again (eoe4's evaluations, 12-13)."""
    d = torch.device(device)
    if d.type == 'cuda' and d.index is None:
        d = torch.device('cuda', torch.cuda.current_device())
    return d


class MemoryKVCache:
    """Memory tokens' keys / values by content (module docstring). `max_bytes`: the budget (default 256 MB); `stats()`
    the counts. Thread-safe (one lock a batch)."""

    def __init__(self, max_bytes=DEFAULT_MB << 20):
        self.max_bytes = int(max_bytes)
        self.lock = threading.Lock()
        self.hits = self.misses = self.tokens = self.calls = self.clears = self.collisions = self.in_place = 0
        self.resets = 0                                   # pools made for a new device / width (the first included)
        # the driver's memory index (docs/az.md 88.9; `memory_index`): its own pool of rows by entry id, its epoch
        self.rindex = None
        self.ipool = None
        self.iepoch = None
        self.ihits = self.inew = self.icalls = 0
        self._w = np.random.default_rng(0x6D656D6B76).integers(0, 1 << 62, 4096, dtype=np.int64).view(np.uint64) * \
            np.uint64(4) + np.uint64(1)                    # (odd weights: each column's bits mixed in)
        self._reset(None)

    def _reset(self, where):
        self.index = {}                                   # hash -> entry (1..n-1; 0 the null row)
        self.n = 1
        self.eseg = np.full(1024, -1, np.int64)           # entry's segment, slot, row in its segment's content
        self.eslot = np.zeros(1024, np.int64)
        self.erow = np.zeros(1024, np.int64)
        self.content = {}                                 # segment -> [cap, width] uint32: the entries' float bits
        self.ccount = {}
        # the last runs seen, by their first tokens: (bits, slots, entries) - a leaf's run compared with its search's
        # last one in place (slices), its equal tokens' entries taken from it (no hash, lookup or gather)
        self.memo = {}
        self.memo_bytes = 0
        self.pool = None if where is None else torch.zeros(1024, where[1], dtype=torch.float32, device=where[0])

    def clear(self):
        """Forget every token (new weights)."""
        with self.lock:
            self._reset(None)
            if self.rindex is not None:
                self.rindex.clear()                       # (a new epoch: the next batch's tokens all new)
            self.ipool = None
            self.iepoch = None

    def memory_index(self, model):
        """The driver-side index of `model`'s memory tokens this cache serves (docs/az.md 88.9: `<package>._engine.
        MemIndex`, made once; budget ZERO_MEM_INDEX_MB, default INDEX_DEFAULT_MB) - for
        `SearchDriver.set_memory_index`."""
        with self.lock:
            if self.rindex is None:
                from .games import engine
                mb = float(os.environ.get(INDEX_MB_ENV, '') or INDEX_DEFAULT_MB)
                self.rindex = engine().MemIndex(mb, 2 * int(model.mem_dim) * 4)
            return self.rindex

    def nbytes(self):
        pool = 0 if self.pool is None else self.pool.element_size() * self.pool.nelement()
        return int(pool + sum(c.nbytes for c in self.content.values()) + 3 * self.eseg.nbytes
                   + _ENTRY_OVERHEAD * (self.n - 1) + self.memo_bytes)

    def stats(self):
        if self.rindex is not None:
            return dict(self.rindex.stats(), calls=self.icalls, tokens=self.ihits + self.inew, hits=self.ihits,
                        misses=self.inew, hit_rate=self.ihits / max(1, self.ihits + self.inew), indexed=True)
        return {'calls': self.calls, 'tokens': self.tokens, 'hits': self.hits, 'misses': self.misses,
                'collisions': self.collisions, 'clears': self.clears, 'in_place': self.in_place, 'resets': self.resets, 'entries': self.n - 1, 'bytes': self.nbytes(),
                'hit_rate': self.hits / max(1, self.tokens)}

    def _grow(self, n_new):
        need = self.n + n_new
        if need > len(self.eseg):
            cap = max(need, 2 * len(self.eseg))
            for k, fill in (('eseg', -1), ('eslot', 0), ('erow', 0)):
                a = getattr(self, k)
                b = np.full(cap, fill, a.dtype)
                b[:len(a)] = a
                setattr(self, k, b)
        if need > self.pool.shape[0]:
            p = self.pool.new_zeros(max(need, 2 * self.pool.shape[0]), self.pool.shape[1])
            p[:self.n] = self.pool[:self.n]
            self.pool = p

    def _store(self, seg, rows):
        """Rows of float bits [k, width] of segment `seg` kept -> their rows in its content."""
        c = self.content.get(seg)
        n0 = self.ccount.get(seg, 0)
        k = rows.shape[0]
        if c is None or n0 + k > c.shape[0]:
            b = np.zeros((max(n0 + k, 2 * (0 if c is None else c.shape[0]), 256), rows.shape[1]), np.uint32)
            if c is not None:
                b[:n0] = c[:n0]
            c = self.content[seg] = b
        c[n0:n0 + k] = rows
        self.ccount[seg] = n0 + k
        return np.arange(n0, n0 + k)

    def _same(self, seg, U, hit, rows):
        """bool [len(hit)]: `U[hit]` (float bits [k, width]) equal to segment `seg`'s stored rows `rows` (-1: not
        compared, False). Compared by runs of consecutive rows on both sides (slices: a search's leaves repeat their
        tokens in the order they were stored), or, when the stored rows are scattered (a history stored as it grew,
        among other tokens), by one gather. (Storing them again in the batch's order was measured: the copies filled
        the budget, ~100 generations in 8 games, the hit rate 99.7% -> 98.3%.)"""
        c = self.content[seg]
        out = np.zeros(len(hit), bool)
        v = np.flatnonzero(rows >= 0)
        if not len(v):
            return out
        hv, rv = hit[v], rows[v]
        brk = np.flatnonzero((hv[1:] != hv[:-1] + 1) | (rv[1:] != rv[:-1] + 1)) + 1
        if len(brk) > _MAX_RUNS:
            out[v] = ~(U[hv] != c[rv]).any(1)
            return out
        st = [0] + brk.tolist()
        en = brk.tolist() + [len(v)]
        for i, j in zip(st, en):
            h0, r0, n = int(hv[i]), int(rv[i]), j - i
            out[v[i:j]] = ~(U[h0:h0 + n] != c[r0:r0 + n]).any(1)
        return out

    def prepare(self, model, tail, device, host_full=False, embed=None):
        """A batch's tail (`rows.Tail`) for `model` (a TokenNet with memory segments) -> (the trunk's tail, a
        `rows.Tail` without memory tokens, None when it has none; `mem` = {'kv' [S, 2 dm] (row 0 the null slot's), 'full' int64 [B, M]} on
        `device`: `forward`'s; 'kv' may be the cache's own pool: a later call never writes a row a batch uses - an eviction
        makes a new pool). Inference only (no gradients); the caller's autocast applies to
        the tokens embedded here. `host_full`: 'full' stays a numpy array on the host (`infer.TokenGraphRunner` packs
        it into its graphs' inputs). `embed`: what embeds the new tokens, `TokenNet.memory_kv_groups`' function of
        numpy groups [(segment, slots int64 [n], floats float32 [n, its width])] -> keys / values [sum n, 2 dm] on
        `device` (the graphs' captured one, `infer.TokenGraphRunner._mem_embed`); None: `memory_kv_groups` itself."""
        with self.lock, torch.inference_mode():
            return self._prepare(model, tail, device, host_full, embed)

    def _prepare_indexed(self, model, tail, device, host_full, embed):
        """`prepare` of a batch whose memory came through this cache's memory index (docs/az.md 88.9): the rows by
        entry id from the index's pool, the tokens it carries embedded and written there (then committed)."""
        mi = tail.mi
        if self.rindex is None or int(mi['m_ix']) != self.rindex.ident:
            raise RuntimeError('MemoryKVCache: a batch indexed by another memory index (docs/az.md 88.9)')
        epoch = int(mi['m_epoch'])
        dev = _device(device)
        dm2 = 2 * model.mem_dim
        if self.ipool is None or self.ipool.device != dev or self.ipool.shape[1] != dm2 or self.iepoch != epoch:
            if self.iepoch is not None and epoch < self.iepoch:
                raise RuntimeError(f'MemoryKVCache: a batch of memory index epoch {epoch} after epoch {self.iepoch} '
                                   f'(its rows are gone)')
            self.ipool = torch.zeros(1024, dm2, dtype=torch.float32, device=dev)     # (row 0: the null row)
            self.iepoch = epoch
            self.resets += 1
        B = tail.N
        m_off = np.asarray(mi['m_off'], np.int64)
        m_ent = np.asarray(mi['m_ent'], np.int64)
        mn_ent = np.asarray(mi['mn_ent'], np.int64)
        NM, NN = len(m_ent), len(mn_ent)
        need = 1 + max(int(m_ent.max(initial=0)), int(mn_ent.max(initial=0)))
        if need > self.ipool.shape[0]:
            p = self.ipool.new_zeros(max(need, 2 * self.ipool.shape[0]), dm2)
            p[:self.ipool.shape[0]] = self.ipool
            self.ipool = p
        if NN:
            # the carried tokens, grouped by segment (`TokenNet.memory_kv_groups`; the index sends them so)
            sg = np.asarray(mi['mn_seg'], np.int64)
            sl = np.asarray(mi['mn_slot'], np.int64)
            val = np.asarray(mi['mn_val'], np.float32)
            cut = np.flatnonzero(sg[1:] != sg[:-1]) + 1
            groups, v0 = [], 0
            for a, b in zip([0] + cut.tolist(), cut.tolist() + [NN]):
                s = int(sg[a])
                w = int(model.segs[s]['width'])
                groups.append((s, np.ascontiguousarray(sl[a:b]), val[v0:v0 + (b - a) * w].reshape(b - a, w)))
                v0 += (b - a) * w
            if v0 != len(val):
                raise RuntimeError(f'MemoryKVCache: the index carried {len(val)} floats for tokens of {v0}')
            if embed is not None:
                kv = embed(groups).float()
            else:
                kv = model.memory_kv_groups([(s, _up(a, device), _up(v, device)) for s, a, v in groups]).float()
            self.ipool[_up(mn_ent, self.ipool.device)] = kv
            self.rindex.commit(epoch, mn_ent)
        self.icalls += 1
        self.inew += NN
        self.ihits += NM - NN
        cnt = np.diff(m_off)
        M = int(cnt.max(initial=0))
        row = np.repeat(np.arange(B), cnt)
        pos = np.arange(NM) - m_off[:-1][row]
        full = np.full((B, M), -1, np.int64)
        full[row, pos] = m_ent
        from .rows import Tail
        trunk = None if (NM and not tail.NT) else Tail(tail.off, tail.seg, tail.slot, tail.val, tail._src())
        return trunk, {'kv': self.ipool, 'full': full if host_full else _up(full, device)}

    def _prepare(self, model, tail, device, host_full=False, embed=None):
        if getattr(tail, 'mi', None) is not None:
            return self._prepare_indexed(model, tail, device, host_full, embed)
        B = tail.N
        segs = tail.seg
        lut = np.zeros(max(int(segs.max(initial=0)), max(model.mem)) + 1, bool)
        lut[model.mem] = True
        ism = lut[segs]
        dm2 = 2 * model.mem_dim
        if not ism.any():
            full = np.zeros((B, 0), np.int64)
            return tail, {'kv': torch.zeros(1, dm2, device=device), 'full': full if host_full else _up(full, device)}
        allm = bool(ism.all())
        trunk = tail.select(~ism) if not allm else None
        mi = np.arange(tail.NT) if allm else np.flatnonzero(ism)
        NM = len(mi)
        vo = tail.voff()
        val = tail.val if tail.val.dtype == np.float32 else tail.val.astype(np.float32)
        bits = np.ascontiguousarray(val).view(np.uint32)
        row = np.repeat(np.arange(B), tail.counts())[mi]
        mseg = segs[mi].astype(np.int64)
        mslot = tail.slot[mi].astype(np.int64)
        # runs of consecutive tokens of one row and segment: their floats one contiguous [k, width] block
        key = row * 65536 + mseg
        brk = np.flatnonzero((key[1:] != key[:-1]) | (mi[1:] != mi[:-1] + 1)) + 1
        bst = np.concatenate([np.zeros(1, np.int64), brk]).tolist()
        ben = np.concatenate([brk, np.full(1, NM, np.int64)]).tolist()
        bseg = mseg[bst].tolist()
        dev = _device(device)
        if self.pool is None or self.pool.device != dev or self.pool.shape[1] != dm2:
            self._reset((dev, dm2))
            self.resets += 1
        # the budget: room for every token of this batch, else a new generation (before any lookup)
        if self.n > 1 and self.nbytes() + NM * (dm2 * 4 + _ENTRY_OVERHEAD + 24) + 4 * int(vo[mi[-1] + 1] - vo[mi[0]]) \
                > self.max_bytes:
            self._reset((dev, dm2))
            self.clears += 1
        # each run against the last run that began with the same tokens (in place: equal bits and slot -> its entry)
        tent = np.zeros(NM, np.int64)                     # entry; 0 none yet; -(1 + fresh row): embedded apart
        need = np.ones(NM, bool)
        views, keys = [], []
        W = self._w
        for a, b, s in zip(bst, ben, bseg):
            w = int(model.segs[s]['width'])
            U = bits[vo[mi[a]]:vo[mi[b - 1] + 1]].reshape(b - a, w)
            views.append(U)
            q = min(b - a, _MEMO_HEAD)
            key = (s,) + tuple(np.einsum('ij,j->i', U[:q], W[:w]).tolist()) + tuple(mslot[a:a + q].tolist())
            keys.append(key)
            m = self.memo.get(key)
            if m is not None:
                Uo, so, eo = m
                n = min(b - a, len(so))
                eq = (mslot[a:a + n] == so[:n]) & (eo[:n] > 0)
                if eq.any():
                    eq &= ~(U[:n] != Uo[:n]).any(1)
                    tent[a:a + n][eq] = eo[:n][eq]
                    need[a:a + n][eq] = False
        idx = np.flatnonzero(need)
        self.in_place += NM - len(idx)
        # the others: hashed (their [k, width] bits dotted with the column weights, then segment / slot mixed in)
        H = np.zeros(NM, np.uint64)
        if len(idx):
            nb = np.searchsorted(np.asarray(ben), idx, side='right')
            cut = np.flatnonzero(nb[1:] != nb[:-1]) + 1
            for i, j in zip([0] + cut.tolist(), cut.tolist() + [len(idx)]):
                k = int(nb[i])
                a, b, U = bst[k], ben[k], views[k]
                w = U.shape[1]
                if j - i == b - a:
                    np.einsum('ij,j->i', U, W[:w], out=H[a:b])
                else:
                    H[idx[i:j]] = np.einsum('ij,j->i', U[idx[i:j] - a], W[:w])
            h = H[idx]
            h ^= _mix((mseg[idx].astype(np.uint64) << np.uint64(32)) | mslot[idx].astype(np.uint64))
            H[idx] = _mix(h)
            get = self.index.get
            tent[idx] = np.fromiter(map(get, H[idx].tolist(), [0] * len(idx)), np.int64, len(idx))
        # the hits compared in full (a hash the cache holds for another token: embedded apart, not cached)
        hit = idx[tent[idx] != 0]
        if len(hit):
            e = tent[hit]
            ok = (self.eseg[e] == mseg[hit]) & (self.eslot[e] == mslot[hit])
            erow = np.where(ok, self.erow[e], -1)
            hb = np.searchsorted(np.asarray(ben), hit, side='right')       # each hit's run
            cut = np.flatnonzero(hb[1:] != hb[:-1]) + 1
            for i, j in zip([0] + cut.tolist(), cut.tolist() + [len(hit)]):
                k = int(hb[i])
                if ok[i:j].any():
                    ok[i:j] &= self._same(bseg[k], views[k], hit[i:j] - bst[k], erow[i:j])
            if not ok.all():
                self.collisions += int((~ok).sum())
                tent[hit[~ok]] = -1
        fresh, fents, fseg, fslot = [], [], [], []       # the tokens embedded here: bits, new entry (-1 apart), ...
        nf = 0
        miss = idx[tent[idx] == 0]
        if len(miss):
            # new tokens: an entry for each distinct one (a twin compared in full: one unlike its twin embedded apart)
            uh, first, inv = np.unique(H[miss], return_index=True, return_inverse=True)
            # (the new entries in the batch's token order: stored so, a later batch compares them in runs of slices)
            order = np.argsort(first, kind='stable')
            rank = np.empty(len(order), np.int64)
            rank[order] = np.arange(len(order))
            uh, first, inv = uh[order], first[order], rank[inv.reshape(-1)]
            u = miss[first]
            mb = np.searchsorted(np.asarray(ben), miss, side='right')
            row_of = lambda i: views[mb[i]][miss[i] - bst[mb[i]]]
            rep = first[inv]
            tw = np.flatnonzero(rep != np.arange(len(miss)))
            bad = [int(i) for i in tw if mslot[miss[i]] != mslot[miss[rep[i]]] or mseg[miss[i]] != mseg[miss[rep[i]]]
                   or not np.array_equal(row_of(i), row_of(rep[i]))]
            if bad:
                tent[miss[bad]] = -1
                keep = np.ones(len(miss), bool)
                keep[bad] = False
                miss, inv = miss[keep], inv[keep]
            k = len(u)
            self._grow(k)
            ents = np.arange(self.n, self.n + k)
            us = mseg[u]
            self.eseg[ents] = us
            self.eslot[ents] = mslot[u]
            rows = [row_of(int(i)) for i in first]
            for sg in np.unique(us).tolist():
                q = np.flatnonzero(us == sg)
                self.erow[ents[q]] = self._store(sg, np.stack([rows[int(i)] for i in q]))
            self.index.update(zip(uh.tolist(), ents.tolist()))
            self.n += k
            tent[miss] = ents[inv]
            fresh += rows
            fents.append(ents)
            fseg.append(us)
            fslot.append(mslot[u])
            nf += k
        own = np.flatnonzero(tent < 0)
        if len(own):
            ob = np.searchsorted(np.asarray(ben), own, side='right')
            tent[own] = -(1 + nf + np.arange(len(own)))
            fresh += [views[ob[i]][own[i] - bst[ob[i]]] for i in range(len(own))]
            fents.append(np.full(len(own), -1, np.int64))
            fseg.append(mseg[own])
            fslot.append(mslot[own])
            nf += len(own)
        kv = None
        if nf:
            # one embedding of the tokens embedded here, a group per segment (`TokenNet.memory_kv_groups`), back in order
            fs, fl = np.concatenate(fseg), np.concatenate(fslot)
            order = np.argsort(fs, kind='stable')
            groups = []
            for sg in np.unique(fs).tolist():
                q = order[fs[order] == sg]
                groups.append((sg, np.ascontiguousarray(fl[q]), np.stack([fresh[i] for i in q.tolist()]).view(np.float32)))
            # (kept as float32: an autocast's bfloat16 keys / values are exact in it, and the read casts them back)
            if embed is not None:
                kv = embed(groups).float()
            else:
                kv = model.memory_kv_groups([(sg, _up(sl, device), _up(v, device)) for sg, sl, v in groups]).float()
            if nf > 1 and not np.array_equal(order, np.arange(nf)):
                back = np.empty(nf, np.int64)
                back[order] = np.arange(nf)
                kv = kv[_up(back, kv.device)]
            fe = np.concatenate(fents)
            new = np.flatnonzero(fe > 0)
            if len(new):
                self.pool[_up(fe[new], self.pool.device)] = kv[_up(new, kv.device)]
        # the runs remembered (bits copied: the batch's arrays are not ours), the oldest forgotten past _MEMO_RUNS
        for (a, b, s), key, U in zip(zip(bst, ben, bseg), keys, views):
            old = self.memo.pop(key, None)
            if old is not None:
                self.memo_bytes -= old[0].nbytes
            self.memo[key] = (U.copy(), mslot[a:b].copy(), tent[a:b].copy())
            self.memo_bytes += U.nbytes
        while len(self.memo) > _MEMO_RUNS:
            self.memo_bytes -= self.memo.pop(next(iter(self.memo)))[0].nbytes
        self.calls += 1
        self.tokens += NM
        self.misses += nf
        self.hits += NM - nf
        # the rows' sources: the pool itself (row 0 the null row; a later call only appends rows or makes a new pool,
        # so the forward reads these rows unchanged), or, with tokens embedded apart, the rows this batch uses
        apart = np.flatnonzero(tent < 0)
        if not len(apart):
            src, tsrc = self.pool, tent
        else:
            cached = tent > 0
            ue, uinv = np.unique(tent[cached], return_inverse=True)
            src = self.pool.index_select(0, _up(np.concatenate([np.zeros(1, np.int64), ue]), self.pool.device))
            tsrc = np.zeros(NM, np.int64)
            tsrc[cached] = 1 + uinv.reshape(-1)
            fr = -tent[apart] - 1
            tsrc[apart] = 1 + len(ue) + np.arange(len(apart))
            src = torch.cat([src, kv[_up(fr, kv.device)]])
        cnt = np.bincount(row, minlength=B)
        M = int(cnt.max())
        pos = np.arange(NM) - np.concatenate([np.zeros(1, np.int64), np.cumsum(cnt)[:-1]])[row]
        full = np.full((B, M), -1, np.int64)
        full[row, pos] = tsrc
        return trunk, {'kv': src, 'full': full if host_full else _up(full, device)}
