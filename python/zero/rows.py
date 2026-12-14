"""Variable-length rows on the host (docs/search.md 2.15, docs/az.md 43): a row's **tail** tokens past its
fixed-width head and its **pointer overrides**, as CSRs over rows (numpy). One container per kind, passed through
every consumer (batches, samples, shards, the window, the evaluator) instead of each growing its own arrays.

* `Tail`: `off` int64 [N+1] (row r's tokens are `[off[r], off[r+1])`), `seg` uint16 [NT] (the segment's index in
  the layout's `segments`), `slot` uint32 [NT] (>= the segment's head slots), `val` float32 or float16
  [Σ width(seg)] (each token's floats, consecutive; the offsets are the cumulative widths, never stored), `widths`
  {seg: width} of the layout's tail segments (and `heads` {seg: head slots} when known: padding needs them). A
  row's tokens are sorted by (seg, slot), without duplicates.
* `Overrides`: `off` int64 [N+1], `opt` int32 [NO] (the option's index in its row, ascending), `tok` int64 [NO]
  (`pack_tok(seg, col, slot)`, or -1: the generic logit).
* `resolve` turns overrides into the network's input (section 2.6 of the API): each override's row, action,
  extended position (head slot: its place in the full token axis; tail token: `n_tok` + its index in the batch's
  tail) and column - refusing (ValueError, R6) a pointer to an absent head slot, a missing tail token, a column
  out of range or an option out of its row.
* `token_full`: a static forward's `full` / `ntok` with each row's tail tokens after its head tokens.

Batch dicts and sample dicts name the CSR offsets `t_off` / `ov_off`; shards (format v2, zero/data.py) `t_ptr` /
`ov_ptr`. A game without tail segments has none of these keys anywhere (every path of before).

Prefix segments (docs/az.md 88; a game's `prefix_segs`, the layout's `"prefix": true` memory segments - a game's
history, and segments whose tokens change only now and then): sample dicts and shards (format v3) keep a seat's
prefix-segment tokens of one game once, in the seat's **store** (one list per prefix segment), and a row references
**runs** of each list (a history that only grows: one run a row; a mutable segment: a few). The keys
(`PREFIX_KEYS`): `p_segs` uint16 [K] (the prefix segments, in segment order; a shard's meta `p_segs` instead),
`p_store` int32 [N] (the row's store, -1: none), `pr_off` int64 [N * K + 1] (row r's segment-k runs are `pr_off[r * K
+ k]` .. `pr_off[r * K + k + 1]`, row-major), `pr_start` uint32 [NR] (a run's first token in its store's list k),
`pr_len` uint32 [NR] (its tokens, >= 1), `ps_off` int64 [S * K + 1] (store s, segment k's tokens are `ps_off[s * K +
k]` .. `ps_off[s * K + k + 1]`), `ps_slot` uint32 [NS], `ps_nz` int64 [NS + 1] (each store token's non-zero floats -
bits not 0, a -0.0 kept - in `ps_col` uint16 (the column) / `ps_val` (float32 in samples)). The `t_*` arrays then hold
each row's other tokens; row r's full tail is its own tokens followed by, for each k, its runs' tokens densified to the
segment's width. `Prefix` holds them; `PTail` (`own` Tail + `pre` Prefix) is a tail kept so (a window's), its `take`
the full rows (dense); `Tail.from_arrays` of a dict with them gives the full rows too. Canonical stores (`Prefix.take`,
what the driver and the native worker write): in the order of their first row, each list cut to the tokens the rows
take (in list order), each run renumbered so and runs the cut made adjacent merged. A v3 shard keeps the own tokens'
floats sparse too: `STail` (`off` / `seg` / `slot` as a Tail's, `nz` / `col` / `val` the non-zero floats), a window's
`PTail.own`; its `dense` is the Tail. A shard stores both kinds of floats packed (`pack_floats`: the floats that are
exactly 1.0 without a value, the columns as delta bytes) and every count as a narrow uint (`narrow_uint`).
"""
import numpy as np

TAIL_KEYS = ('t_seg', 't_slot', 't_val')
PREFIX_KEYS = ('p_segs', 'p_store', 'pr_off', 'pr_start', 'pr_len', 'ps_off', 'ps_slot', 'ps_nz', 'ps_col', 'ps_val')
# a v3 shard's prefix members (after `ov_tok`; meta `p_segs`): `Prefix.shard_arrays`
SHARD_PREFIX_KEYS = ('p_store', 'pr_n', 'pr_start', 'pr_len', 'ps_n', 'ps_dslot', 'ps_n1', 'ps_n2', 'ps_col', 'ps_val')
# a v3 shard's own-token members: `STail.shard_arrays`
SHARD_OWN_KEYS = ('t_ptr', 't_seg', 't_slot', 't_n1', 't_n2', 't_col', 't_val')
OV_KEYS = ('ov_opt', 'ov_tok')


def pack_tok(seg, col, slot):
    """An override's target token: (seg << 40) | (col << 32) | slot, int64 (numpy arrays or ints)."""
    return (np.asarray(seg, np.int64) << 40) | (np.asarray(col, np.int64) << 32) | np.asarray(slot, np.int64)


def unpack_tok(tok):
    """`pack_tok`'s inverse -> (seg, col, slot) int64 arrays (`tok` >= 0)."""
    t = np.asarray(tok, np.int64)
    return (t >> 40) & 0xffff, (t >> 32) & 0xff, t & 0xffffffff


def _offsets(d, prefix):
    for k in (prefix + 'off', prefix + 'ptr'):
        if k in d:
            return np.asarray(d[k], np.int64)
    raise KeyError(f'{prefix}off / {prefix}ptr')


def _ranges(starts, lens):
    """The concatenated ranges [starts[i], starts[i] + lens[i])."""
    lens = np.asarray(lens, np.int64)
    if not len(lens) or not lens.sum():
        return np.zeros(0, np.int64)
    ends = np.cumsum(lens)
    base = np.repeat(np.asarray(starts, np.int64) - (ends - lens), lens)
    return base + np.arange(int(ends[-1]), dtype=np.int64)


def _width_heads(widths):
    """{seg: width} and {seg: head} (None if unknown) from {seg: width} or `layout_tails`' {seg: (width, count,
    k)}."""
    w, h = {}, {}
    for s, v in dict(widths).items():
        if isinstance(v, (tuple, list)):
            w[int(s)], h[int(s)] = int(v[0]), int(v[1])
        else:
            w[int(s)] = int(v)
    return w, (h if len(h) == len(w) else None)


class Tail:
    """The tail tokens of N rows (module docstring)."""
    __slots__ = ('off', 'seg', 'slot', 'val', 'widths', 'heads', '_vo', 'mi')

    def __init__(self, off, seg, slot, val, widths):
        # a driver batch's memory through its memory index (docs/az.md 88.9; `protocol.LeafBatch.tail`): the arrays
        # `m_*` / `mn_*` beside the trunk's tokens here, which hold no memory token. None: every token is here.
        self.mi = None
        self.off = np.asarray(off, np.int64)
        self.seg = np.asarray(seg, np.uint16)
        self.slot = np.asarray(slot, np.uint32)
        self.val = np.asarray(val)
        if self.val.dtype not in (np.float32, np.float16):
            self.val = self.val.astype(np.float32)
        self.widths, self.heads = _width_heads(widths)
        self._vo = None
        if len(self.off) < 1 or self.off[0] != 0 or int(self.off[-1]) != len(self.seg) or len(self.slot) != len(self.seg):
            raise ValueError(f'Tail: offsets {self.off[:1]}..{self.off[-1:]} for {len(self.seg)} tokens / '
                             f'{len(self.slot)} slots')
        if np.any(np.diff(self.off) < 0):
            raise ValueError('Tail: offsets not ascending')
        unknown = set(np.unique(self.seg).tolist()) - set(self.widths)
        if unknown:
            raise ValueError(f'Tail: tokens of segments {sorted(unknown)}, not tail segments {sorted(self.widths)}')
        if int(self.voff()[-1]) != len(self.val):
            raise ValueError(f'Tail: {len(self.val)} floats for tokens of {int(self.voff()[-1])}')

    @property
    def N(self):
        return len(self.off) - 1

    @property
    def NT(self):
        return len(self.seg)

    def tok_width(self):
        """Each token's width (int64 [NT])."""
        lut = np.zeros(max(self.widths, default=0) + 1, np.int64)
        for s, w in self.widths.items():
            lut[s] = w
        return lut[self.seg.astype(np.int64)]

    def voff(self):
        """Each token's first float in `val` (int64 [NT + 1])."""
        if self._vo is None:
            self._vo = np.concatenate([np.zeros(1, np.int64), np.cumsum(self.tok_width())])
        return self._vo

    @classmethod
    def from_arrays(cls, d, widths, prefix='t_', full=True, p_segs=None):
        """From a batch / sample dict (`t_off`) or a shard (`t_ptr`), and the layout's tail widths ({seg: width}
        or `layout_tails`). A dict with prefix stores (`p_store`, docs/az.md 88; `p_segs` from the dict or given):
        the rows' full tails (`full`; False: the own tokens alone)."""
        t = cls(_offsets(d, prefix), d[prefix + 'seg'], d[prefix + 'slot'], d[prefix + 'val'], widths)
        if full and 'p_store' in d:
            return PTail(t, Prefix.from_arrays(d, widths, p_segs)).take(np.arange(t.N))
        return t

    @classmethod
    def empty(cls, n, widths, dtype=np.float32):
        """N rows without a tail token."""
        return cls(np.zeros(int(n) + 1, np.int64), np.zeros(0, np.uint16), np.zeros(0, np.uint32), np.zeros(0, dtype),
                   widths)

    def _src(self):
        return {s: (w, self.heads[s]) for s, w in self.widths.items()} if self.heads is not None else self.widths

    def counts(self):
        """Tail tokens per row (int64 [N])."""
        return np.diff(self.off)

    def take(self, rows):
        """Rows `rows` (int array, any order, repeats allowed) as a new Tail."""
        self._whole('take')
        rows = np.asarray(rows, np.int64)
        lo, hi = self.off[rows], self.off[rows + 1]
        lens = hi - lo
        toks = _ranges(lo, lens)
        vo = self.voff()
        fl = _ranges(vo[toks], vo[toks + 1] - vo[toks]) if len(toks) else np.zeros(0, np.int64)
        off = np.concatenate([np.zeros(1, np.int64), np.cumsum(lens)])
        return Tail(off, self.seg[toks], self.slot[toks], self.val[fl], self._src())

    @staticmethod
    def concat(parts):
        """The rows of `parts` (Tails of one layout) in order (a `PTail` among them: a PTail)."""
        parts = list(parts)
        if not parts:
            raise ValueError('Tail.concat: no parts')
        if any(isinstance(p, PTail) for p in parts):
            return PTail.concat(parts)
        if any(isinstance(p, STail) for p in parts):
            return STail.concat(parts)
        for p in parts:
            p._whole('concat')
        w0 = parts[0].widths
        if any(p.widths != w0 for p in parts):
            raise ValueError('Tail.concat: parts of different tail segments')
        offs, base = [np.zeros(1, np.int64)], 0
        for p in parts:
            offs.append(p.off[1:] + base)
            base += int(p.off[-1])
        dt = np.result_type(*[p.val.dtype for p in parts])
        return Tail(np.concatenate(offs), np.concatenate([p.seg for p in parts]),
                    np.concatenate([p.slot for p in parts]), np.concatenate([p.val.astype(dt, copy=False) for p in parts]),
                    parts[0]._src())

    def nbytes(self):
        return int(self.off.nbytes + self.seg.nbytes + self.slot.nbytes + self.val.nbytes)

    def subset(self, rows):
        """Rows `rows` kept as they are stored (a Tail: `take`; a `PTail`'s keeps its stores)."""
        return self.take(rows)

    def rows_with_seg(self, seg):
        """bool [N]: the rows holding a token of segment `seg`."""
        has = np.zeros(self.N, bool)
        has[np.repeat(np.arange(self.N), self.counts())[self.seg == seg]] = True
        return has

    def sample_arrays(self):
        """This tail as a sample dict's keys (`t_off`, `t_seg`, `t_slot`, `t_val`)."""
        return {'t_off': self.off, 't_seg': self.seg, 't_slot': self.slot, 't_val': self.val}

    def _whole(self, what):
        if getattr(self, 'mi', None) is not None:
            raise ValueError(f'Tail.{what}: a tail whose memory comes through a memory index (docs/az.md 88.9): only '
                             f'memkv.MemoryKVCache.prepare reads it')

    def select(self, keep):
        """The tokens where `keep` (bool [NT]) of the same rows, in order, as a new Tail."""
        self._whole('select')
        keep = np.asarray(keep, bool)
        row = np.repeat(np.arange(self.N), self.counts())
        cnt = np.bincount(row[keep], minlength=self.N)
        toks = np.flatnonzero(keep)
        vo = self.voff()
        fl = _ranges(vo[toks], vo[toks + 1] - vo[toks]) if len(toks) else np.zeros(0, np.int64)
        return Tail(np.concatenate([np.zeros(1, np.int64), np.cumsum(cnt)]), self.seg[toks], self.slot[toks],
                    self.val[fl], self._src())

    def split_memory(self, mem_segs):
        """(the trunk's tail, the memory tail): the tokens of segments other than `mem_segs` (a layout's memory
        segments, `memory_segs`), and theirs (docs/az.md 88: `TokenNet.forward_static` takes them apart)."""
        ism = np.isin(self.seg.astype(np.int64), np.asarray(sorted(mem_segs), np.int64))
        return self.select(~ism), self.select(ism)

    def memory_torch(self, device, m_step=1):
        """This tail (a batch's memory tokens) as `TokenNet.forward_static`'s `mem` (docs/az.md 88): `memory_mem`'s
        sparse form."""
        return memory_mem(self, None, None, device, m_step)

    def check(self):
        """Each row's tokens sorted by (seg, slot) without duplicates, slots past their segment's head (when the
        heads are known); ValueError otherwise."""
        if not self.NT:
            return
        row = np.repeat(np.arange(self.N), self.counts())
        key = (self.seg.astype(np.int64) << 32) | self.slot.astype(np.int64)
        same = row[1:] == row[:-1]
        if np.any(same & (key[1:] <= key[:-1])):
            raise ValueError('Tail: a row\'s tokens not sorted by (seg, slot) or duplicated')
        if self.heads is not None:
            lut = np.zeros(max(self.heads) + 1, np.int64)
            for s, h in self.heads.items():
                lut[s] = h
            if np.any(self.slot.astype(np.int64) < lut[self.seg.astype(np.int64)]):
                raise ValueError('Tail: a token inside its segment\'s head slots')

    def padded(self):
        """(row int64 [NT], seg int64 [NT], slot int64 [NT], val float32 [NT, Wt]): Wt = the widest tail segment, a
        token's floats in its first width(seg) columns, zeros after."""
        wt = max(self.widths.values(), default=0)
        row = np.repeat(np.arange(self.N, dtype=np.int64), self.counts())
        val = np.zeros((self.NT, wt), np.float32)
        if self.NT:
            mask = np.arange(wt)[None, :] < self.tok_width()[:, None]
            val[mask] = self.val.astype(np.float32, copy=False)
        return row, self.seg.astype(np.int64), self.slot.astype(np.int64), val

    def to_torch(self, device, pad_to=None):
        """The network's `tail` (API section 2.6) as tensors on `device`; padded to `pad_to` entries (row 0, the
        first tail segment, slot = its head slots, floats 0: never referenced) when given."""
        import torch
        row, seg, slot, val = self.padded()
        if pad_to is not None and pad_to > self.NT:
            if self.heads is None:
                raise ValueError('Tail.to_torch: padding needs the segments\' head slots (widths from layout_tails)')
            k = int(pad_to) - self.NT
            s0 = min(self.widths)
            row = np.concatenate([row, np.zeros(k, np.int64)])
            seg = np.concatenate([seg, np.full(k, s0, np.int64)])
            slot = np.concatenate([slot, np.full(k, self.heads[s0], np.int64)])
            val = np.concatenate([val, np.zeros((k, val.shape[1]), np.float32)])
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)
        return {'row': t(row), 'seg': t(seg), 'slot': t(slot), 'val': t(val)}

    def to_torch_flat(self, device):
        """`to_torch`'s tail (unpadded) for a transfer: 'row' / 'seg' / 'slot' as there, the floats as stored ('vflat':
        `val`, float16 or float32, no padding columns) and each token's first float ('voff' int64 [NT + 1]) instead of
        'val' [NT, Wt]. `expand_tail` makes 'val' of them on their device: `to_torch`'s bit for bit (a float16 is exact
        in float32). The training feed's upload (`data.batches`, docs/az.md 57.3): fewer bytes, no host padding."""
        import torch
        row = np.repeat(np.arange(self.N, dtype=np.int64), self.counts())
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)
        return {'row': t(row), 'seg': t(self.seg.astype(np.int64)), 'slot': t(self.slot.astype(np.int64)),
                'vflat': t(self.val), 'voff': t(self.voff())}

    def __repr__(self):
        return f'Tail(N={self.N}, NT={self.NT}, segs={sorted(self.widths)})'


class STail:
    """Tail tokens of N rows with their floats sparse (a v3 shard's own tokens, docs/az.md 88.2): `off`, `seg`, `slot`
    as a `Tail`'s, `nz` int64 [NT + 1] (token i's non-zero floats are `nz[i]` .. `nz[i + 1]`, bits not 0), `col` uint16
    (the column in its token) and `val` float16 / float32 of them. `dense` gives the `Tail` (the dropped floats 0); a
    window keeps a v3 shard's own tokens so and densifies the rows a batch takes."""
    __slots__ = ('off', 'seg', 'slot', 'nz', 'col', 'val', 'widths', 'heads')

    def __init__(self, off, seg, slot, nz, col, val, widths):
        self.off = np.asarray(off, np.int64)
        self.seg = np.asarray(seg, np.uint16)
        self.slot = np.asarray(slot, np.uint32)
        self.nz = np.asarray(nz, np.int64)
        self.col = np.asarray(col, np.uint16)
        self.val = np.asarray(val)
        if self.val.dtype not in (np.float32, np.float16):
            self.val = self.val.astype(np.float32)
        self.widths, self.heads = _width_heads(widths)
        if len(self.off) < 1 or self.off[0] != 0 or int(self.off[-1]) != len(self.seg) or len(self.slot) != len(self.seg):
            raise ValueError(f'STail: offsets {self.off[:1]}..{self.off[-1:]} for {len(self.seg)} tokens / '
                             f'{len(self.slot)} slots')
        if np.any(np.diff(self.off) < 0):
            raise ValueError('STail: offsets not ascending')
        unknown = set(np.unique(self.seg).tolist()) - set(self.widths)
        if unknown:
            raise ValueError(f'STail: tokens of segments {sorted(unknown)}, not tail segments {sorted(self.widths)}')
        if len(self.nz) != len(self.seg) + 1 or self.nz[0] != 0 or np.any(np.diff(self.nz) < 0) \
                or int(self.nz[-1]) != len(self.col) or len(self.val) != len(self.col):
            raise ValueError(f'STail: non-zero offsets of {len(self.nz)} entries for {len(self.seg)} tokens, '
                             f'{len(self.col)} columns, {len(self.val)} values')
        if len(self.col) and np.any(self.col.astype(np.int64) >= np.repeat(self.tok_width(), np.diff(self.nz))):
            raise ValueError('STail: a column past its segment\'s width')

    N = Tail.N
    NT = Tail.NT
    tok_width = Tail.tok_width
    _src = Tail._src
    counts = Tail.counts
    rows_with_seg = Tail.rows_with_seg

    @classmethod
    def from_arrays(cls, d, widths):
        """From a v3 shard's own tokens (`t_ptr`, `t_seg`, `t_slot`, the floats packed: `t_n1`, `t_n2`, `t_col`,
        `t_val`, `pack_floats`)."""
        nz, col, val = unpack_floats(d['t_n1'], d['t_n2'], d['t_col'], d['t_val'])
        return cls(_offsets(d, 't_'), d['t_seg'], np.asarray(d['t_slot']).astype(np.uint32), nz, col, val, widths)

    @classmethod
    def of(cls, tail):
        """A `Tail`'s floats kept sparse (bits not 0)."""
        if isinstance(tail, STail):
            return tail
        keep = _nonzero_bits(tail.val)
        ent = np.flatnonzero(keep)
        vo = tail.voff()
        tok = np.searchsorted(vo, ent, side='right') - 1
        cnt = np.bincount(tok, minlength=tail.NT)
        return cls(tail.off, tail.seg, tail.slot, np.concatenate([np.zeros(1, np.int64), np.cumsum(cnt)]),
                   (ent - vo[tok]).astype(np.uint16), tail.val[ent], tail._src())

    def shard_arrays(self):
        """As a v3 shard's members (`t_ptr` .. `t_val`: `t_slot` a narrow uint, the floats - float16 - packed,
        `pack_floats`)."""
        if self.val.dtype != np.float16:
            raise ValueError('STail.shard_arrays: values not float16')
        pk = pack_floats(self.nz, self.col, self.val)
        return {'t_ptr': self.off, 't_seg': self.seg, 't_slot': narrow_uint(self.slot), 't_n1': pk['n1'],
                't_n2': pk['n2'], 't_col': pk['col'], 't_val': pk['val']}

    def take(self, rows):
        """Rows `rows` (any order, repeats allowed) as a new STail."""
        rows = np.asarray(rows, np.int64)
        lo = self.off[rows]
        lens = self.off[rows + 1] - lo
        return self._tokens(_ranges(lo, lens), np.concatenate([np.zeros(1, np.int64), np.cumsum(lens)]))

    def _tokens(self, toks, off):
        nzs = self.nz[toks]
        nzl = self.nz[toks + 1] - nzs
        q = _ranges(nzs, nzl)
        return STail(off, self.seg[toks], self.slot[toks], np.concatenate([np.zeros(1, np.int64), np.cumsum(nzl)]),
                     self.col[q], self.val[q], self._src())

    def select(self, keep):
        """The tokens where `keep` (bool [NT]) of the same rows, in order, as a new STail."""
        keep = np.asarray(keep, bool)
        row = np.repeat(np.arange(self.N), self.counts())
        cnt = np.bincount(row[keep], minlength=self.N)
        return self._tokens(np.flatnonzero(keep), np.concatenate([np.zeros(1, np.int64), np.cumsum(cnt)]))

    def split_memory(self, mem_segs):
        """`Tail.split_memory`'s (trunk, memory), both STails."""
        ism = np.isin(self.seg.astype(np.int64), np.asarray(sorted(mem_segs), np.int64))
        return self.select(~ism), self.select(ism)

    def subset(self, rows):
        return self.take(rows)

    def dense(self):
        """The `Tail` (each token's floats at its width, the dropped ones 0)."""
        w = self.tok_width()
        vo = np.concatenate([np.zeros(1, np.int64), np.cumsum(w)])
        val = np.zeros(int(vo[-1]), self.val.dtype)
        if len(self.col):
            val[np.repeat(vo[:-1], np.diff(self.nz)) + self.col.astype(np.int64)] = self.val
        return Tail(self.off, self.seg, self.slot, val, self._src())

    @staticmethod
    def concat(parts):
        """The rows of `parts` (STails, or Tails: made sparse) in order."""
        parts = [STail.of(p) for p in parts]
        w0 = parts[0].widths
        if any(p.widths != w0 for p in parts):
            raise ValueError('STail.concat: parts of different tail segments')
        offs, nzs, tb, nb = [np.zeros(1, np.int64)], [np.zeros(1, np.int64)], 0, 0
        for p in parts:
            offs.append(p.off[1:] + tb)
            nzs.append(p.nz[1:] + nb)
            tb, nb = tb + p.NT, nb + len(p.col)
        dt = np.result_type(*[p.val.dtype for p in parts])
        return STail(np.concatenate(offs), np.concatenate([p.seg for p in parts]), np.concatenate([p.slot for p in parts]),
                     np.concatenate(nzs), np.concatenate([p.col for p in parts]),
                     np.concatenate([p.val.astype(dt, copy=False) for p in parts]), parts[0]._src())

    def nbytes(self):
        return int(sum(a.nbytes for a in (self.off, self.seg, self.slot, self.nz, self.col, self.val)))

    def sample_arrays(self):
        return self.dense().sample_arrays()

    def check(self):
        self.dense().check()

    def __repr__(self):
        return f'STail(N={self.N}, NT={self.NT}, nnz={len(self.col)}, segs={sorted(self.widths)})'


def as_dense(t):
    """A `Tail` of `t` (a Tail as it is, an STail densified)."""
    return t.dense() if isinstance(t, STail) else t


def _narrow_signed(a):
    """The narrowest of int8 / int16 / int32 / int64 holding every value (data.py's `_narrow_int`)."""
    a = np.asarray(a)
    lo, hi = (int(a.min()), int(a.max())) if a.size else (0, 0)
    for dt in (np.int8, np.int16, np.int32):
        if np.iinfo(dt).min <= lo and hi <= np.iinfo(dt).max:
            return a.astype(dt)
    return a.astype(np.int64)


def _nonzero_bits(v):
    """bool: the floats of `v` (float16 / float32) whose bits are not 0 (a -0.0 counts)."""
    v = np.ascontiguousarray(v)
    return v.view(np.uint16 if v.dtype == np.float16 else np.uint32) != 0


def narrow_uint(a):
    """The narrowest of uint8 / uint16 / uint32 / uint64 holding every value of `a` (empty: uint8) - format v3's counts
    (the native worker's `narrow_u`)."""
    a = np.asarray(a)
    hi = int(a.max()) if a.size else 0
    if a.size and int(a.min()) < 0:
        raise ValueError('narrow_uint: a negative value')
    for dt in (np.uint8, np.uint16, np.uint32):
        if hi <= np.iinfo(dt).max:
            return a.astype(dt)
    return a.astype(np.uint64)


F16_ONE = 0x3C00


def delta_slots(slot, off):
    """A store's slots as format v3 keeps them: in each list (`off`: the lists' offsets) the first slot, then each
    minus the one before, zigzag-coded (d >= 0: 2d, else -2d - 1), as a narrow uint (a history's slots count up: 2s)."""
    s = np.asarray(slot).astype(np.int64)
    d = s.copy()
    if len(s) > 1:
        cont = np.ones(len(s), bool)
        cont[np.asarray(off, np.int64)[:-1][np.diff(off) > 0]] = False
        cont[0] = False
        d[cont] = s[cont] - s[np.flatnonzero(cont) - 1]
    return narrow_uint(np.where(d >= 0, 2 * d, -2 * d - 1))


def undelta_slots(z, off):
    """`delta_slots`' inverse -> uint32 slots."""
    z = np.asarray(z).astype(np.int64)
    d = np.where(z % 2 == 0, z // 2, -(z + 1) // 2)
    off = np.asarray(off, np.int64)
    if int(off[-1]) != len(d):
        raise ValueError(f'Prefix: {len(d)} slots for lists of {int(off[-1])} tokens')
    c = np.cumsum(d)
    starts = np.repeat(off[:-1], np.diff(off))
    base = np.concatenate([np.zeros(1, np.int64), c])[starts]
    s = c - base
    if len(s) and (int(s.min()) < 0 or int(s.max()) > 0xffffffff):
        raise ValueError('Prefix: a slot out of range')
    return s.astype(np.uint32)                                   # float16 1.0's bits


def pack_floats(nz, col, val):
    """Sparse float16 tokens as format v3 stores them (docs/az.md 88): `nz` int64 [T + 1] (token i's floats are
    `nz[i]` .. `nz[i + 1]`), `col` their columns, `val` float16 (bits not 0) -> {'n1': each token's floats exactly
    1.0 (stored without a value), 'n2': its others (narrow uints), 'col' uint8: the columns - each token's ones, then its
    others, each part ascending - as deltas in bytes (a part's first column, then each column minus the one before; a
    delta d is d // 255 bytes 255 then d % 255), 'val' float16: the others' values in that order}."""
    nz = np.asarray(nz, np.int64)
    T = len(nz) - 1
    v = np.ascontiguousarray(np.asarray(val, np.float16))
    c = np.asarray(col).astype(np.int64)
    tok = np.repeat(np.arange(T, dtype=np.int64), np.diff(nz))
    part = (v.view(np.uint16) != F16_ONE).astype(np.int64)
    order = np.lexsort((c, part, tok))
    tok, part, c, v = tok[order], part[order], c[order], v[order]
    n1 = np.bincount(tok[part == 0], minlength=T)
    n2 = np.bincount(tok[part == 1], minlength=T)
    g = tok * 2 + part
    d = c.copy()
    if len(c) > 1:
        cont = np.flatnonzero(g[1:] == g[:-1]) + 1
        d[cont] = c[cont] - c[cont - 1]
    nb = d // 255 + 1
    out = np.full(int(nb.sum()), 255, np.uint8)
    out[np.cumsum(nb) - 1] = (d % 255).astype(np.uint8)
    return {'n1': narrow_uint(n1), 'n2': narrow_uint(n2), 'col': out, 'val': v[part == 1]}


def unpack_floats(n1, n2, col, val):
    """`pack_floats`' inverse -> (nz int64 [T + 1], col uint16, val float16): each token's floats, columns ascending
    (the same floats, bit for bit; the order a sparse token has everywhere else). Refuses (ValueError) arrays that do
    not fit together."""
    n1 = np.asarray(n1).astype(np.int64)
    n2 = np.asarray(n2).astype(np.int64)
    b = np.asarray(col).astype(np.int64)
    val = np.asarray(val, np.float16)
    T = len(n1)
    if len(n2) != T:
        raise ValueError(f'packed floats: {T} counts of ones, {len(n2)} of values')
    term = b < 255
    S = np.cumsum(b)[term]
    E = int(n1.sum() + n2.sum())
    if len(S) != E or (len(b) and not term[-1]) or len(val) != int(n2.sum()):
        raise ValueError(f'packed floats: {len(S)} columns in {len(b)} bytes, {E} counted; {len(val)} values, '
                         f'{int(n2.sum())} counted')
    cnt = np.stack([n1, n2], 1).reshape(-1)
    gfirst = np.repeat(np.concatenate([np.zeros(1, np.int64), np.cumsum(cnt)])[:-1], cnt)
    c = S - np.concatenate([np.zeros(1, np.int64), S])[gfirst]
    if len(c) and int(c.max()) > 0xffff:
        raise ValueError('packed floats: a column past 65535')
    other = np.repeat(np.tile(np.array([False, True]), T), cnt)
    # (each token's two ascending parts merged: keys token * 2^16 + column, each part's keys ascending)
    tok = np.repeat(np.arange(T, dtype=np.int64), n1 + n2)
    key = (tok << 16) | c
    k1, k2 = key[~other], key[other]
    pos = np.empty(E, np.int64)
    pos[~other] = np.arange(len(k1)) + np.searchsorted(k2, k1)
    pos[other] = np.arange(len(k2)) + np.searchsorted(k1, k2)
    col = np.empty(E, np.uint16)
    col[pos] = c
    v = np.empty(E, np.float16)
    v.view(np.uint16)[pos[~other]] = F16_ONE
    v[pos[other]] = val
    return np.concatenate([np.zeros(1, np.int64), np.cumsum(n1 + n2)]), col, v


class Prefix:
    """The prefix-segment tokens of N rows by reference to stores (module docstring; docs/az.md 88): `segs` int64 [K],
    `store` int32 [N] (-1: none), `roff` int64 [N * K + 1] (row r's segment-k runs are `roff[r * K + k]` ..
    `roff[r * K + k + 1]`), `rstart` uint32 [NR] (a run's first token in its store's list k), `rlen` uint32 [NR] (its
    tokens, >= 1), `off` int64 [S * K + 1] (store s's list k is tokens `off[s * K + k]` .. `off[s * K + k + 1]`), `slot`
    uint32 [NS], `nz` int64 [NS + 1], `col` uint16 [NNZ], `val` float32 / float16 [NNZ], `width` int64 [K] (each prefix
    segment's width)."""
    __slots__ = ('segs', 'store', 'roff', 'rstart', 'rlen', 'off', 'slot', 'nz', 'col', 'val', 'width')

    def __init__(self, segs, store, roff, rstart, rlen, off, slot, nz, col, val, widths):
        self.segs = np.asarray(segs, np.int64).reshape(-1)
        K = len(self.segs)
        self.store = np.asarray(store, np.int32).reshape(-1)
        N = len(self.store)
        self.roff = np.asarray(roff, np.int64)
        self.rstart = np.asarray(rstart, np.uint32)
        self.rlen = np.asarray(rlen, np.uint32)
        self.off = np.asarray(off, np.int64)
        self.slot = np.asarray(slot, np.uint32)
        self.nz = np.asarray(nz, np.int64)
        self.col = np.asarray(col, np.uint16)
        self.val = np.asarray(val)
        if self.val.dtype not in (np.float32, np.float16):
            self.val = self.val.astype(np.float32)
        if widths is None:                          # (unknown widths: concatenation, cutting; never densified)
            w = {int(sg): -1 for sg in self.segs}
        else:
            w, _ = _width_heads(widths)
        if not K or any(int(sg) not in w for sg in self.segs):
            raise ValueError(f'Prefix: prefix segments {self.segs.tolist()}, tail segments {sorted(w)}')
        self.width = np.asarray([w[int(sg)] for sg in self.segs], np.int64)
        if len(self.off) < 1 or (len(self.off) - 1) % K or self.off[0] != 0 or np.any(np.diff(self.off) < 0) \
                or int(self.off[-1]) != len(self.slot):
            raise ValueError(f'Prefix: list offsets of {len(self.off)} entries for {K} segments, {len(self.slot)} tokens')
        if len(self.nz) != len(self.slot) + 1 or self.nz[0] != 0 or np.any(np.diff(self.nz) < 0) \
                or int(self.nz[-1]) != len(self.col) or len(self.val) != len(self.col):
            raise ValueError(f'Prefix: non-zero offsets of {len(self.nz)} entries for {len(self.slot)} tokens, '
                             f'{len(self.col)} columns, {len(self.val)} values')
        NR = len(self.rstart)
        if len(self.roff) != N * K + 1 or self.roff[0] != 0 or np.any(np.diff(self.roff) < 0) \
                or int(self.roff[-1]) != NR or len(self.rlen) != NR:
            raise ValueError(f'Prefix: run offsets of {len(self.roff)} entries for {N} rows of {K} segments, {NR} runs '
                             f'({len(self.rlen)} lengths)')
        S = self.S
        if N and (self.store.min() < -1 or self.store.max() >= S):
            raise ValueError(f'Prefix: a row of store {int(self.store.max())}, {S} stores')
        if NR:
            if int(self.rlen.min()) < 1:
                raise ValueError('Prefix: an empty run')
            rs = self.run_rowseg()
            st = self.store[rs // K].astype(np.int64)
            if np.any(st < 0):
                raise ValueError('Prefix: a row without a store takes tokens')
            lid = st * K + rs % K
            if np.any(self.rstart.astype(np.int64) + self.rlen > np.diff(self.off)[lid]):
                raise ValueError('Prefix: a run past its store\'s list')
        if len(self.col) and widths is not None:
            tokw = self._tok_width()
            if np.any(self.col.astype(np.int64) >= np.repeat(tokw, np.diff(self.nz))):
                raise ValueError('Prefix: a column past its segment\'s width')

    @property
    def N(self):
        return len(self.store)

    @property
    def K(self):
        return len(self.segs)

    @property
    def S(self):
        return (len(self.off) - 1) // self.K

    @property
    def NS(self):
        return len(self.slot)

    def run_rowseg(self):
        """Each run's row * K + segment (int64 [NR])."""
        return np.repeat(np.arange(self.N * self.K, dtype=np.int64), np.diff(self.roff))

    def lens(self):
        """Each row's tokens of each prefix segment (int64 [N, K])."""
        return np.bincount(self.run_rowseg(), weights=self.rlen, minlength=self.N * self.K).astype(np.int64) \
            .reshape(self.N, self.K)

    def _tok_k(self):
        """Each store token's segment k (int64 [NS])."""
        return np.repeat(np.tile(np.arange(self.K), self.S), np.diff(self.off))

    def _tok_width(self):
        return self.width[self._tok_k()]

    @classmethod
    def from_arrays(cls, d, widths, p_segs=None):
        """From a sample dict's keys (`p_segs` from the dict, else given)."""
        segs = d['p_segs'] if 'p_segs' in d else p_segs
        if segs is None:
            raise ValueError('Prefix.from_arrays: no p_segs')
        return cls(segs, d['p_store'], d['pr_off'], d['pr_start'], d['pr_len'], d['ps_off'], d['ps_slot'], d['ps_nz'],
                   d['ps_col'], d['ps_val'], widths)

    @classmethod
    def from_shard(cls, d, widths, p_segs):
        """From a v3 shard's members (`p_store` .. `ps_val`: counts for offsets, the floats packed)."""
        K = len(p_segs)
        cum = lambda a: np.concatenate([np.zeros(1, np.int64), np.cumsum(np.asarray(a).astype(np.int64))])
        nz, col, val = unpack_floats(d['ps_n1'], d['ps_n2'], d['ps_col'], d['ps_val'])
        pr_n = np.asarray(d['pr_n'])
        if len(pr_n) != len(d['p_store']) * K:
            raise ValueError(f'Prefix: {len(pr_n)} run counts for {len(d["p_store"])} rows of {K} segments')
        off = cum(d['ps_n'])
        return cls(p_segs, np.asarray(d['p_store']).astype(np.int32), cum(pr_n), d['pr_start'], d['pr_len'], off,
                   undelta_slots(d['ps_dslot'], off), nz, col, val, widths)

    @classmethod
    def empty(cls, n, segs, widths, dtype=np.float32):
        """N rows without a prefix token (no store)."""
        K = len(segs)
        return cls(segs, np.full(int(n), -1, np.int32), np.zeros(int(n) * K + 1, np.int64), np.zeros(0, np.uint32),
                   np.zeros(0, np.uint32), np.zeros(1, np.int64), np.zeros(0, np.uint32), np.zeros(1, np.int64),
                   np.zeros(0, np.uint16), np.zeros(0, dtype), widths)

    def arrays(self, with_segs=True):
        """As a sample dict's keys (`PREFIX_KEYS`; `with_segs` False: without `p_segs`)."""
        out = {'p_segs': self.segs.astype(np.uint16)} if with_segs else {}
        out.update(p_store=self.store, pr_off=self.roff, pr_start=self.rstart, pr_len=self.rlen, ps_off=self.off,
                   ps_slot=self.slot, ps_nz=self.nz, ps_col=self.col, ps_val=self.val)
        return out

    def shard_arrays(self):
        """As a v3 shard's members (`SHARD_PREFIX_KEYS`, docs/az.md 88): the values must be float16 (`cast`) - every
        count a narrow uint, the floats packed (`pack_floats`)."""
        if self.val.dtype != np.float16:
            raise ValueError('Prefix.shard_arrays: values not float16 (cast them first)')
        pk = pack_floats(self.nz, self.col, self.val)
        return {'p_store': _narrow_signed(self.store), 'pr_n': narrow_uint(np.diff(self.roff)),
                'pr_start': narrow_uint(self.rstart), 'pr_len': narrow_uint(self.rlen),
                'ps_n': narrow_uint(np.diff(self.off)), 'ps_dslot': delta_slots(self.slot, self.off), 'ps_n1': pk['n1'],
                'ps_n2': pk['n2'], 'ps_col': pk['col'], 'ps_val': pk['val']}

    def counts(self):
        """Prefix tokens per row (int64 [N])."""
        return self.lens().sum(1)

    def nbytes(self):
        return int(sum(a.nbytes for a in (self.store, self.roff, self.rstart, self.rlen, self.off, self.slot, self.nz,
                                          self.col, self.val)))

    def _runs(self, rows):
        """The runs of rows `rows` in tail order -> (b int64: the row's index in `rows`, k int64, q int64: the run)."""
        rows = np.asarray(rows, np.int64)
        K = self.K
        rs = (rows[:, None] * K + np.arange(K)).reshape(-1)
        nr = self.roff[rs + 1] - self.roff[rs]
        q = _ranges(self.roff[rs], nr)
        ri = np.repeat(np.arange(len(rs), dtype=np.int64), nr)
        return ri // K, ri % K, q

    def toks(self, rows):
        """The prefix tokens of rows `rows` in tail order -> (i int64 [NP]: the row's index in `rows`, k int64: its
        segment's, t int64: the store token) - rows in `rows`' order, each row's k ascending, each segment's runs in
        order."""
        rows = np.asarray(rows, np.int64)
        b, k, q = self._runs(rows)
        st = self.store[rows[b]].astype(np.int64)
        L = self.rlen[q].astype(np.int64)
        t = _ranges(self.off[st * self.K + k] + self.rstart[q], L)
        return np.repeat(b, L), np.repeat(k, L), t

    def take(self, rows):
        """Rows `rows` (any order, repeats allowed) as a new Prefix with canonical stores: those the rows reference in
        the order of their first row, each list cut to the tokens the rows take (in list order; the runs renumbered,
        runs the cut made adjacent merged; the stores' values copied)."""
        rows = np.asarray(rows, np.int64)
        K, B = self.K, len(rows)
        st = self.store[rows].astype(np.int64)
        ref = st >= 0
        u, first = np.unique(st[ref], return_index=True)
        order = u[np.argsort(first, kind='stable')]
        remap = np.full(max(self.S, 1), -1, np.int64)
        remap[order] = np.arange(len(order))
        b, k, q = self._runs(rows)
        lid = st[b] * K + k
        L = self.rlen[q].astype(np.int64)
        gs = self.off[lid] + self.rstart[q]
        NS = self.NS
        cov = np.cumsum(np.bincount(gs, minlength=NS + 1)[:NS + 1] - np.bincount(gs + L, minlength=NS + 1)[:NS + 1])
        keep = cov[:NS] > 0
        kc = np.concatenate([np.zeros(1, np.int64), np.cumsum(keep)])
        G = np.flatnonzero(keep)
        newlid = np.full(max(self.S, 1) * K, -1, np.int64)
        if len(order):
            newlid[(order[:, None] * K + np.arange(K)).reshape(-1)] = np.arange(len(order) * K)
        key = newlid[np.searchsorted(self.off, G, side='right') - 1]
        tok = G[np.argsort(key, kind='stable')]
        newL = np.bincount(key, minlength=len(order) * K)
        nstart = kc[gs] - kc[self.off[lid]]
        ri = b * K + k
        merge = np.zeros(len(q), bool)
        if len(q) > 1:
            merge[1:] = (ri[1:] == ri[:-1]) & (nstart[:-1] + L[:-1] == nstart[1:])
        head = ~merge
        gid = np.cumsum(head) - 1
        mlen = np.bincount(gid, weights=L, minlength=int(head.sum())).astype(np.int64)
        nr = np.bincount(ri[head], minlength=B * K)
        nzs = self.nz[tok]
        nzl = self.nz[tok + 1] - nzs
        qq = _ranges(nzs, nzl)
        cat0 = lambda a: np.concatenate([np.zeros(1, np.int64), np.cumsum(a)])
        return Prefix(self.segs, np.where(ref, remap[np.maximum(st, 0)], -1).astype(np.int32), cat0(nr),
                      nstart[head], mlen, cat0(newL), self.slot[tok], cat0(nzl), self.col[qq], self.val[qq],
                      self._widths())

    def _widths(self):
        return None if np.any(self.width < 0) else {int(s): int(w) for s, w in zip(self.segs, self.width)}

    def cast(self, dtype):
        """The values as `dtype` (float16 for a shard), those whose bits are then 0 dropped (the dense rows of the
        cast, bit for bit)."""
        v = self.val.astype(dtype)
        keep = _nonzero_bits(v)
        if keep.all():
            return Prefix(self.segs, self.store, self.roff, self.rstart, self.rlen, self.off, self.slot, self.nz,
                          self.col, v, self._widths())
        tok = np.repeat(np.arange(self.NS), np.diff(self.nz))
        cnt = np.bincount(tok[keep], minlength=self.NS)
        return Prefix(self.segs, self.store, self.roff, self.rstart, self.rlen, self.off, self.slot,
                      np.concatenate([np.zeros(1, np.int64), np.cumsum(cnt)]), self.col[keep], v[keep], self._widths())

    @staticmethod
    def concat(parts):
        """The rows of `parts` (Prefixes of the same segments) in order, their stores one after the other."""
        parts = list(parts)
        segs = parts[0].segs
        if any(not np.array_equal(p.segs, segs) for p in parts):
            raise ValueError(f'Prefix.concat: parts of different prefix segments {[p.segs.tolist() for p in parts]}')
        sb = tb = nb = rb = 0
        store, roff, off, nz = [], [np.zeros(1, np.int64)], [np.zeros(1, np.int64)], [np.zeros(1, np.int64)]
        for p in parts:
            store.append(np.where(p.store >= 0, p.store.astype(np.int64) + sb, -1))
            roff.append(p.roff[1:] + rb)
            off.append(p.off[1:] + tb)
            nz.append(p.nz[1:] + nb)
            sb, tb, nb, rb = sb + p.S, tb + p.NS, nb + len(p.col), rb + len(p.rstart)
        dt = np.result_type(*[p.val.dtype for p in parts])
        known = [p._widths() for p in parts if p._widths() is not None]
        return Prefix(segs, np.concatenate(store).astype(np.int32), np.concatenate(roff),
                      np.concatenate([p.rstart for p in parts]), np.concatenate([p.rlen for p in parts]),
                      np.concatenate(off), np.concatenate([p.slot for p in parts]), np.concatenate(nz),
                      np.concatenate([p.col for p in parts]), np.concatenate([p.val.astype(dt, copy=False) for p in parts]),
                      known[0] if known else None)

    def __repr__(self):
        return f'Prefix(N={self.N}, K={self.K}, S={self.S}, NS={self.NS}, runs={len(self.rstart)}, nnz={len(self.col)})'


class PTail:
    """A tail whose prefix-segment tokens are kept in stores (module docstring; docs/az.md 88): `own` (a Tail of each
    row's other tokens) and `pre` (a Prefix of the same rows). `take` gives the full rows (a dense Tail, the rows the
    game wrote); `subset` keeps the stores."""
    __slots__ = ('own', 'pre')

    def __init__(self, own, pre):
        if own.N != pre.N:
            raise ValueError(f'PTail: {own.N} rows of own tokens, {pre.N} of prefix tokens')
        # (a row with a store keeps every prefix token there; one without - a dict made without stores - may hold them)
        bad = np.isin(own.seg.astype(np.int64), pre.segs)
        if bad.any() and np.any(pre.store[np.repeat(np.arange(own.N), own.counts())[bad]] >= 0):
            raise ValueError('PTail: a row with a store holds prefix tokens of its own')
        self.own, self.pre = own, pre

    @property
    def N(self):
        return self.own.N

    @property
    def NT(self):
        return int(self.own.NT + self.pre.counts().sum())

    @property
    def widths(self):
        return self.own.widths

    @property
    def heads(self):
        return self.own.heads

    def _src(self):
        return self.own._src()

    def counts(self):
        return self.own.counts() + self.pre.counts()

    def nbytes(self):
        return self.own.nbytes() + self.pre.nbytes()

    def take(self, rows):
        """Rows `rows`' full tails as a dense Tail (each row's own tokens, then its prefix tokens)."""
        return dense_rows(self.own.take(rows), self.pre, rows)

    def subset(self, rows):
        return PTail(self.own.take(rows), self.pre.take(rows))

    def dense(self):
        return self.take(np.arange(self.N))

    def rows_with_seg(self, seg):
        k = np.flatnonzero(self.pre.segs == int(seg))
        if not len(k):
            return self.own.rows_with_seg(seg)
        return self.pre.lens()[:, int(k[0])] > 0

    def sample_arrays(self):
        """As a sample dict's keys: the own tokens' `t_*` and the stores' `PREFIX_KEYS`."""
        return {**self.own.sample_arrays(), **self.pre.arrays()}

    def check(self):
        self.take(np.arange(self.N)).check()

    @staticmethod
    def concat(parts):
        """The rows of `parts` (PTails, or Tails: rows without stores) in order."""
        parts = list(parts)
        pt = [p for p in parts if isinstance(p, PTail)]
        segs = pt[0].pre.segs
        dt = np.result_type(*[p.pre.val.dtype for p in pt])
        pres = [p.pre if isinstance(p, PTail) else Prefix.empty(p.N, segs, pt[0].pre._widths(), dt) for p in parts]
        return PTail(Tail.concat([p.own if isinstance(p, PTail) else p for p in parts]), Prefix.concat(pres))

    def __repr__(self):
        return f'PTail(N={self.N}, own={self.own!r}, pre={self.pre!r})'


def dense_rows(own, pre, rows):
    """The full tails (a dense Tail) of rows `rows` of a Prefix `pre`, with `own` (a Tail of those rows in that order:
    their own tokens): each row's own tokens, then its prefix tokens densified (the dtype of both values)."""
    own = as_dense(own)
    rows = np.asarray(rows, np.int64)
    B = len(rows)
    i, k, t = pre.toks(rows)
    a = own.counts()
    p = np.bincount(i, minlength=B).astype(np.int64)
    cnt = a + p
    off = np.concatenate([np.zeros(1, np.int64), np.cumsum(cnt)])
    NT = int(off[-1])
    own_row = np.repeat(np.arange(B, dtype=np.int64), a)
    own_pos = off[own_row] + (np.arange(own.NT, dtype=np.int64) - own.off[own_row])
    pfirst = np.concatenate([np.zeros(1, np.int64), np.cumsum(p)])
    pre_pos = off[i] + a[i] + (np.arange(len(t), dtype=np.int64) - pfirst[i])
    seg = np.zeros(NT, np.uint16)
    slot = np.zeros(NT, np.uint32)
    width = np.zeros(NT, np.int64)
    seg[own_pos], slot[own_pos], width[own_pos] = own.seg, own.slot, own.tok_width()
    seg[pre_pos], slot[pre_pos], width[pre_pos] = pre.segs[k], pre.slot[t], pre.width[k]
    vo = np.concatenate([np.zeros(1, np.int64), np.cumsum(width)])
    val = np.zeros(int(vo[-1]), np.result_type(own.val.dtype, pre.val.dtype))
    if own.NT:
        ow = own.tok_width()
        val[_ranges(vo[own_pos], ow)] = own.val
    if len(t):
        nzs = pre.nz[t]
        nzl = pre.nz[t + 1] - nzs
        q = _ranges(nzs, nzl)
        val[np.repeat(vo[pre_pos], nzl) + pre.col[q].astype(np.int64)] = pre.val[q]
    return Tail(off, seg, slot, val, own._src())


def memory_mem(own, pre, rows, device, m_step=1):
    """`TokenNet.forward_static`'s `mem` (docs/az.md 88) of a batch's memory tokens, sparse - no dense memory on the
    host: `own` (a Tail of the B rows: their memory tokens kept as rows, e.g. `Tail.split_memory`'s) and, with a
    Prefix `pre`, rows `rows` of it (the rows' prefix tokens, after each row's own). -> {'row', 'seg', 'slot' int64
    [NM] (the NM tokens: rows ascending, each row's in tail order), 'nz_tok', 'nz_col' int64 [NNZ], 'nz_val' float32
    [NNZ] (the tokens' non-zero floats: token, column, value - a -0.0 kept), 'full' int64 [B, M] (row b's i-th token's
    index, -1 after; M the longest row's count rounded up to `m_step`)} as tensors on `device`. The dense values:
    `zeros(NM, Wt).index_put_((nz_tok, nz_col), nz_val)`, `Tail.padded`'s bit for bit."""
    import torch
    B = own.N
    a = own.counts()
    if pre is not None:
        i, k, t = pre.toks(rows)
        p = np.bincount(i, minlength=B).astype(np.int64)
    else:
        i = k = t = np.zeros(0, np.int64)
        p = np.zeros(B, np.int64)
    cnt = a + p
    first = np.concatenate([np.zeros(1, np.int64), np.cumsum(cnt)])
    NM = int(first[-1])
    own_row = np.repeat(np.arange(B, dtype=np.int64), a)
    own_pos = first[own_row] + (np.arange(own.NT, dtype=np.int64) - own.off[own_row])
    row = np.zeros(NM, np.int64)
    seg = np.zeros(NM, np.int64)
    slot = np.zeros(NM, np.int64)
    row[own_pos], seg[own_pos], slot[own_pos] = own_row, own.seg, own.slot
    nt, nc, nv = [], [], []
    if isinstance(own, STail) and own.NT:
        nzl = np.diff(own.nz)
        nt.append(np.repeat(own_pos, nzl))
        nc.append(own.col.astype(np.int64))
        nv.append(own.val.astype(np.float32))
    elif own.NT:
        nzm = _nonzero_bits(own.val)
        ent = np.flatnonzero(nzm)
        vo = own.voff()
        tok = np.searchsorted(vo, ent, side='right') - 1
        nt.append(own_pos[tok])
        nc.append(ent - vo[tok])
        nv.append(own.val[ent].astype(np.float32))
    if len(t):
        pfirst = np.concatenate([np.zeros(1, np.int64), np.cumsum(p)])
        pre_pos = first[i] + a[i] + (np.arange(len(t), dtype=np.int64) - pfirst[i])
        row[pre_pos], seg[pre_pos], slot[pre_pos] = i, pre.segs[k], pre.slot[t]
        nzs = pre.nz[t]
        nzl = pre.nz[t + 1] - nzs
        q = _ranges(nzs, nzl)
        nt.append(np.repeat(pre_pos, nzl))
        nc.append(pre.col[q].astype(np.int64))
        nv.append(pre.val[q].astype(np.float32))
    cat = lambda xs, dt: np.concatenate(xs).astype(dt, copy=False) if xs else np.zeros(0, dt)
    M = -(-int(cnt.max(initial=0)) // m_step) * m_step
    full = np.full((B, M), -1, np.int64)
    if NM:
        rr = np.repeat(np.arange(B), cnt)
        j = np.arange(NM, dtype=np.int64)
        full[rr, j - first[rr]] = j
    tt = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(device)
    return {'row': tt(row), 'seg': tt(seg), 'slot': tt(slot), 'nz_tok': tt(cat(nt, np.int64)),
            'nz_col': tt(cat(nc, np.int64)), 'nz_val': tt(cat(nv, np.float32)), 'full': tt(full)}


def expand_tail(b, wt):
    """A batch dict whose 'tail' is `Tail.to_torch_flat`'s -> the same dict with that tail as `Tail.to_torch`'s ('val'
    float32 [NT, wt], `wt` the widest tail segment: each token's floats in its first columns, zeros after), made on the
    tensors' device without a host sync (index_copy_). Any other batch (no tail, or a padded one) is returned as is."""
    tl = b.get('tail')
    if not isinstance(tl, dict) or 'vflat' not in tl:
        return b
    import torch
    tl = dict(tl)
    vflat, voff = tl.pop('vflat'), tl.pop('voff')
    nt = voff.numel() - 1
    val = torch.zeros(nt * wt, dtype=torch.float32, device=vflat.device)
    n = vflat.numel()
    if n:
        k = torch.arange(n, device=vflat.device)
        tok = torch.searchsorted(voff[1:], k, right=True)    # each float's token
        val.index_copy_(0, tok * wt + (k - voff[tok]), vflat.float())
    tl['val'] = val.view(nt, wt)
    return dict(b, tail=tl)


class Overrides:
    """The pointer overrides of N rows (module docstring)."""
    __slots__ = ('off', 'opt', 'tok')

    def __init__(self, off, opt, tok):
        self.off = np.asarray(off, np.int64)
        self.opt = np.asarray(opt, np.int32)
        self.tok = np.asarray(tok, np.int64)
        if len(self.off) < 1 or self.off[0] != 0 or int(self.off[-1]) != len(self.opt) or len(self.tok) != len(self.opt):
            raise ValueError(f'Overrides: offsets ..{self.off[-1:]} for {len(self.opt)} options / {len(self.tok)} tokens')
        if np.any(np.diff(self.off) < 0):
            raise ValueError('Overrides: offsets not ascending')

    @property
    def N(self):
        return len(self.off) - 1

    @property
    def NO(self):
        return len(self.opt)

    @classmethod
    def from_arrays(cls, d, prefix='ov_'):
        return cls(_offsets(d, prefix), d[prefix + 'opt'], d[prefix + 'tok'])

    @classmethod
    def empty(cls, n):
        return cls(np.zeros(int(n) + 1, np.int64), np.zeros(0, np.int32), np.zeros(0, np.int64))

    def counts(self):
        return np.diff(self.off)

    def take(self, rows):
        rows = np.asarray(rows, np.int64)
        lo, hi = self.off[rows], self.off[rows + 1]
        pos = _ranges(lo, hi - lo)
        return Overrides(np.concatenate([np.zeros(1, np.int64), np.cumsum(hi - lo)]), self.opt[pos], self.tok[pos])

    @staticmethod
    def concat(parts):
        parts = list(parts)
        if not parts:
            raise ValueError('Overrides.concat: no parts')
        offs, base = [np.zeros(1, np.int64)], 0
        for p in parts:
            offs.append(p.off[1:] + base)
            base += int(p.off[-1])
        return Overrides(np.concatenate(offs), np.concatenate([p.opt for p in parts]), np.concatenate([p.tok for p in parts]))

    def nbytes(self):
        return int(self.off.nbytes + self.opt.nbytes + self.tok.nbytes)

    def __repr__(self):
        return f'Overrides(N={self.N}, NO={self.NO})'


def layout_tails(lay):
    """{seg index: (width, count, k)} of a layout's tail segments (`tail: true`; k = the order among them)."""
    out = {}
    for i, s in enumerate(lay.get('segments', [])):
        if s.get('tail'):
            out[i] = (int(s['width']), int(s.get('count') or 0), len(out))
    return out


def prefix_segs(lay):
    """A layout's prefix segments' indexes (docs/az.md 88: memory segments a seat's rows hold append-only)."""
    return [i for i, s in enumerate(lay.get('segments', [])) if s.get('prefix')]


def memory_segs(lay):
    """A layout's memory segments' indexes (docs/az.md 88: tail-only segments the blocks read by cross-attention)."""
    return [i for i, s in enumerate(lay.get('segments', [])) if s.get('memory')]


def tail_segs(lay):
    """A layout's tail segments as shard meta `t_segs`: [[seg, name, width, count], ...] in layout order."""
    return [[i, str(s['name']), int(s['width']), int(s.get('count') or 0)]
            for i, s in enumerate(lay.get('segments', [])) if s.get('tail')]


def info_segs(info):
    """A game's tail segments (`games.info(game)['tails']`) as shard meta `t_segs`."""
    return [[int(t['seg']), str(t['name']), int(t['width']), int(t['head'])] for t in info.get('tails') or []]


def head_tokens(lay):
    """A layout's head tokens: 1 + Σ count over its segments (the global token and every head slot)."""
    return 1 + sum(int(s.get('count') or 0) for s in lay.get('segments', []))


def seg_columns(lay):
    """Each segment's pointer columns: its `actions` pairs, + 1 with `id_actions`, + its `columns`."""
    return [len(s.get('actions') or []) + (s.get('id_actions') is not None) + int(s.get('columns') or 0)
            for s in lay.get('segments', [])]


def present_index(lay):
    """Each head slot's present flag's feature in the full token axis order (-1: always present) - TokenNet's
    `present_index()` of the layout (head slots only)."""
    out = []
    for s in lay.get('segments', []):
        c = int(s.get('count') or 0)
        if not c:
            continue
        for slot in range(c):
            out.append(-1 if s.get('present') is None else int(s['offset']) + slot * int(s['width']) + int(s['present']))
    return np.asarray(out, np.int64)


def presence(x, lay):
    """Rows' head tokens present: bool [N, 1 + head slots] from dense features x [N, F] (`infer.token_presence`)."""
    pidx = present_index(lay)
    P = np.ones((x.shape[0], 1 + len(pidx)), bool)
    has = pidx >= 0
    P[:, 1:][:, has] = np.asarray(x)[:, pidx[has]] > 0.5
    return P


def resolve(tail, ov, opt_off, opt_action, lay, present=None):
    """Overrides as the network's `ov` (API section 2.6, numpy): {'row', 'act', 'ref', 'col'} int64 [NO] - the
    override's row, its option's action, the extended position of its target (a head slot's place in the full
    token axis, `1 + Σ_{s' < s} count(s') + slot`; a tail token's `n_tok` + its index in `tail` (`padded()` order);
    -1: the generic logit) and the pointer column. `present` (bool [N, n_tok], `presence`; None: not checked): the
    rows' head tokens. ValueError (R6) for an option out of its row, a column out of its segment's columns, a
    target head slot not present, a missing tail token, a token of no segment."""
    N = len(opt_off) - 1
    if ov.N != N or (tail is not None and tail.N != N):
        raise ValueError(f'resolve: {ov.N} override rows / {None if tail is None else tail.N} tail rows for {N} rows')
    if not ov.NO:
        # (no override: nothing to resolve or check - the arrays below, empty; most batches, docs/az.md 43.12)
        return {k: np.zeros(0, np.int64) for k in ('row', 'act', 'ref', 'col')}
    opt_off = np.asarray(opt_off, np.int64)
    opt_action = np.asarray(opt_action, np.int64)
    segs = lay.get('segments', [])
    counts = np.asarray([int(s.get('count') or 0) for s in segs], np.int64)
    first = np.concatenate([np.ones(1, np.int64), 1 + np.cumsum(counts)])[:len(segs)]
    n_tok = 1 + int(counts.sum())
    ncols = np.asarray(seg_columns(lay), np.int64)
    row = np.repeat(np.arange(N, dtype=np.int64), ov.counts())
    opt = ov.opt.astype(np.int64)
    nopt = opt_off[row + 1] - opt_off[row]
    if np.any((opt < 0) | (opt >= nopt)):
        k = int(np.flatnonzero((opt < 0) | (opt >= nopt))[0])
        raise ValueError(f'resolve: row {row[k]}: override of option {opt[k]}, the row has {nopt[k]} options')
    act = opt_action[opt_off[row] + opt]
    tok = ov.tok
    ref = np.full(len(tok), -1, np.int64)
    col = np.zeros(len(tok), np.int64)
    pt = np.flatnonzero(tok >= 0)
    if np.any(tok < -1):
        raise ValueError(f'resolve: token {int(tok[tok < -1][0])} is neither -1 nor a packed token')
    if len(pt):
        s, c, l = unpack_tok(tok[pt])
        if np.any(s >= len(segs)):
            raise ValueError(f'resolve: a token of segment {int(s.max())}; the layout has {len(segs)}')
        if np.any(c >= ncols[s]):
            k = int(np.flatnonzero(c >= ncols[s])[0])
            raise ValueError(f'resolve: column {int(c[k])} of segment {segs[s[k]]["name"]}, which has {int(ncols[s[k]])}')
        col[pt] = c
        head = l < counts[s]
        h = pt[head]
        if len(h):
            pos = first[s[head]] + l[head]
            if present is not None and not np.all(np.asarray(present)[row[h], pos]):
                k = int(np.flatnonzero(~np.asarray(present)[row[h], pos])[0])
                raise ValueError(f'resolve: row {int(row[h][k])}: a pointer to head slot {int(l[head][k])} of '
                                 f'{segs[s[head][k]]["name"]}, which is not present')
            ref[h] = pos
        t = pt[~head]
        if len(t):
            if tail is None:
                raise ValueError('resolve: a pointer to a tail token without a tail')
            kt = np.zeros(tail.NT, dtype=[('r', '<i8'), ('k', '<i8')])
            kt['r'] = np.repeat(np.arange(N, dtype=np.int64), tail.counts())
            kt['k'] = (tail.seg.astype(np.int64) << 32) | tail.slot.astype(np.int64)
            q = np.zeros(len(t), dtype=kt.dtype)
            q['r'] = row[t]
            q['k'] = (s[~head] << 32) | l[~head]
            j = np.searchsorted(kt, q)
            ok = (j < tail.NT)
            ok[ok] = kt[j[ok]] == q[ok]
            if not ok.all():
                k = int(np.flatnonzero(~ok)[0])
                raise ValueError(f'resolve: row {int(q["r"][k])}: a pointer to tail token ({segs[s[~head][k]]["name"]}, '
                                 f'slot {int(l[~head][k])}), which the row does not have')
            ref[t] = n_tok + j
    return {'row': row, 'act': act, 'ref': ref, 'col': col}


def ov_torch(r, device):
    """`resolve`'s dict as tensors on `device`."""
    import torch
    return {k: torch.from_numpy(np.ascontiguousarray(v)).to(device) for k, v in r.items()}


def token_full(P_head, tail_counts, n_tok, t_step):
    """A static forward's (full int64 [B, T], ntok int64 [B]): `infer.token_index`'s layout of the head tokens
    (`P_head` bool [B, n_tok]: their places in the full token axis), then each row's tail tokens at `n_tok` + j (j:
    the token's index in the batch's tail), T the longest row's tokens rounded up to `t_step`."""
    P = np.asarray(P_head, bool)
    B = P.shape[0]
    tc = np.asarray(tail_counts, np.int64)
    nh = P.sum(1).astype(np.int64)
    ntok = nh + tc
    T = -(-int(ntok.max(initial=1)) // t_step) * t_step
    full = np.zeros((B, T), np.int64)
    r, c = np.nonzero(P)
    full[r, (np.cumsum(P, 1) - 1)[r, c]] = c
    if tc.sum():
        tr = np.repeat(np.arange(B), tc)
        j = np.arange(int(tc.sum()), dtype=np.int64)
        first = np.concatenate([np.zeros(1, np.int64), np.cumsum(tc)])[:-1]
        full[tr, nh[tr] + (j - first[tr])] = n_tok + j
    return full, ntok


def forward_kw(b):
    """A training batch's variable-length row inputs for the network (`Window.batch`): {'tail', 'ov', 'mem'} as made,
    {} for a batch without (the forward's call of before)."""
    return {k: b[k] for k in ('tail', 'ov', 'mem') if k in b}


def eval_kw(tail, ov):
    """`NetEvaluator.evaluate`'s variable-length row arguments: {'tail', 'ov'} for the ones given, {} without (the
    call of before)."""
    return {k: v for k, v in (('tail', tail), ('ov', ov)) if v is not None}


def sample_rows(s, widths, a=0, b=None):
    """A sample dict's tails and overrides of rows [a, b) -> (Tail or None, Overrides or None)."""
    N = len(s['player'])
    b = N if b is None else b
    rr = np.arange(a, b)
    tail = Tail.from_arrays(s, widths).take(rr) if 't_off' in s else None
    ov = Overrides.from_arrays(s).take(rr) if 'ov_off' in s else None
    return tail, ov


def shard_layout(meta):
    """A layout that names a v2 shard's tail segments and overrides only (from its meta `t_segs` /
    `option_pointers`): enough for `data.Window` to load them, not to resolve overrides (the other segments' head
    slots are unknown) - `Window.use_layout(network layout)` before `batch`. None for a shard without them."""
    t = (meta or {}).get('t_segs')
    if not t and not (meta or {}).get('option_pointers'):
        return None
    n = 1 + max([int(s) for s, *_ in t], default=-1)
    segs = [{'name': f'?{i}', 'count': 0, 'width': 1, 'placeholder': True} for i in range(n)]
    for s, name, w, h in t:
        segs[int(s)] = {'name': name, 'count': int(h), 'width': int(w), 'tail': True}
    for s in (meta or {}).get('p_segs') or []:          # (format v3's prefix segments: memory segments, docs/az.md 88)
        segs[int(s)].update(memory=True, prefix=True)
    out = {'segments': segs, 'placeholder': True}
    if (meta or {}).get('option_pointers'):
        out['option_pointers'] = True
    return out


def game_row(g, viewer, widths=None, pointers=False):
    """A game's (`<pkg>._engine.Game`) row of `viewer` for an evaluator: (x f32 [1, F], Tail of 1 row or None,
    Overrides of 1 row or None) - `encode_row` and, with `pointers`, `option_overrides` against `legal()` (a game
    without tail segments: `encode`, the call of before)."""
    if not widths and not pointers:
        return np.asarray(g.encode(viewer), np.float32)[None], None, None
    x, t = g.encode_row(viewer)
    tail = None
    if widths:
        n = len(t['t_seg'])
        tail = Tail(np.array([0, n], np.int64), t['t_seg'], t['t_slot'], t['t_val'], widths)
    ov = None
    if pointers:
        o, k = g.option_overrides(viewer)
        ov = Overrides(np.array([0, len(o)], np.int64), o, k)
    return np.asarray(x, np.float32)[None], tail, ov
