//! Variable-length rows (docs/search.md 1.4, 2.15): a network row is the fixed-width **head** (`encode`, the
//! game's `NUM_FEATURES` floats) plus a **tail** of extra tokens, one per object past a segment's head slots
//! (or of a tail-only segment), and, with `SearchGame::OPTION_POINTERS`, the row's **pointer overrides**.
//!
//! * A tail token is `(seg, slot, floats)`: `seg` the segment's index in the game's token layout (a
//!   `SearchGame::TAILS` entry), `slot >= ` the segment's head slots, `width(seg)` floats.
//! * A sealed tail is sorted by (seg, slot), without duplicates (`TailBuf::seal`).
//! * An override is `(opt, tok)`: the option's index in the row's option list and the packed target token
//!   (`pack_tok`), or -1 for the generic logit.
//!
//! A game without tails never builds a `TailBuf` row with a token and never emits an override: every path of
//! the driver is then the path of before (the golden digests are the proof).

/// A tail segment of the game's token layout (docs/search.md 1.4): its index in the layout's `segments`, name,
/// slot width and head slots. In layout order; must equal the layout's tail segments (zero.package checks).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TailSeg {
    pub seg: u16,
    pub name: &'static str,
    pub width: usize,
    pub head: usize,
}

/// The tail tokens of one row while a game encodes it (`SearchGame::encode_row`): tokens in any order,
/// sorted and checked by `seal`.
///
/// **Sparse segments** (docs/az.md 88.6; a buffer of `with_sparse`, the driver's with `SearchGame::SPARSE_SEGS`): a
/// token of such a segment is kept as its non-zero floats (column ascending, value; non-zero by its bits, so a -0.0 is
/// kept), never as a dense slice. `token_sparse` pushes one so; a `token` of a sparse segment is written into a scratch
/// slice and compressed at the buffer's next call (`seal` included). Sealed, `val` holds the floats of the dense tokens
/// only and `sparse_nz` / `sparse_col` / `sparse_val` the sparse tokens' non-zeros, in token order; the sparse segments
/// are the last tail segments, so a sealed row's sparse tokens end it. `dense_into` gives the row every consumer of
/// dense floats reads: bit for bit the row a dense buffer makes of the same calls. A buffer of `new` has no sparse
/// segments (every token dense: the buffer of before).
#[derive(Clone, Debug)]
pub struct TailBuf {
    seg: Vec<u16>,
    slot: Vec<u32>,
    val: Vec<f32>,
    /// sparse token k's non-zeros: `sp_col` / `sp_val[sp_nz[k]..sp_nz[k + 1]]` (`sp_nz` starts with 0)
    sp_nz: Vec<u32>,
    sp_col: Vec<u16>,
    sp_val: Vec<f32>,
    segs: &'static [TailSeg],
    sparse_segs: &'static [u16],
    /// per segment index: its place in `segs` (| `SPARSE` for a sparse segment), `NO_SEG` for none (`seg_info` O(1))
    ix: Vec<u16>,
    /// the last token is a sparse segment's given by `token`: its floats are `pend` until `flush` compresses them
    pending: bool,
    pend: Vec<f32>,
    /// scratch of `seal`: the tokens' float offsets (sparse: their index), the sort order, the sorted floats
    off: Vec<usize>,
    order: Vec<u32>,
    tmp: Vec<f32>,
    tmp_nz: Vec<u32>,
    tmp_col: Vec<u16>,
    tmp_val: Vec<f32>,
}

const NO_SEG: u16 = u16::MAX;
const SPARSE: u16 = 0x8000;

impl Default for TailBuf {
    /// A buffer of no tail segments (a game without `TAILS`): `token` panics.
    fn default() -> Self {
        TailBuf::new(&[])
    }
}

impl TailBuf {
    pub fn new(segs: &'static [TailSeg]) -> Self {
        TailBuf::with_sparse(segs, &[])
    }

    /// A buffer whose tokens of the segments `sparse` are kept sparse (the type docs). `sparse` must be the last
    /// segments of `segs`, ascending (`prefix_segs_ok`; a game's `SPARSE_SEGS`, checked at compile time by the driver).
    pub fn with_sparse(segs: &'static [TailSeg], sparse: &'static [u16]) -> Self {
        assert!(prefix_segs_ok(segs, sparse), "TailBuf: sparse segments {sparse:?} are not the last tail segments, ascending");
        assert!(segs.len() < SPARSE as usize, "TailBuf: {} tail segments", segs.len());
        let n = segs.iter().map(|s| s.seg as usize + 1).max().unwrap_or(0);
        let mut ix = vec![NO_SEG; n];
        for (i, s) in segs.iter().enumerate() {
            ix[s.seg as usize] = i as u16 | if sparse.contains(&s.seg) { SPARSE } else { 0 };
        }
        TailBuf {
            seg: Vec::new(),
            slot: Vec::new(),
            val: Vec::new(),
            sp_nz: vec![0],
            sp_col: Vec::new(),
            sp_val: Vec::new(),
            segs,
            sparse_segs: sparse,
            ix,
            pending: false,
            pend: Vec::new(),
            off: Vec::new(),
            order: Vec::new(),
            tmp: Vec::new(),
            tmp_nz: Vec::new(),
            tmp_col: Vec::new(),
            tmp_val: Vec::new(),
        }
    }

    /// The tail segments this buffer accepts (the game's `TAILS`).
    pub fn segs(&self) -> &'static [TailSeg] {
        self.segs
    }

    /// The segments whose tokens this buffer keeps sparse (empty: a buffer of `new`).
    pub fn sparse_segs(&self) -> &'static [u16] {
        self.sparse_segs
    }

    #[inline]
    fn ent(&self, seg: u16) -> u16 {
        self.ix.get(seg as usize).copied().unwrap_or(NO_SEG)
    }

    /// The `TailSeg` of segment index `seg`, None if it is not a tail segment.
    #[inline]
    pub fn seg_info(&self, seg: u16) -> Option<&'static TailSeg> {
        let e = self.ent(seg);
        let segs = self.segs;
        (e != NO_SEG).then(|| &segs[(e & !SPARSE) as usize])
    }

    /// Segment `seg`'s tokens are kept sparse in this buffer.
    #[inline]
    pub fn is_sparse_seg(&self, seg: u16) -> bool {
        let e = self.ent(seg);
        e != NO_SEG && e & SPARSE != 0
    }

    /// (seg's info, sparse) checked for a new token (seg, slot): panics (an engine bug, R2) if `seg` is not a tail
    /// segment or `slot < head`.
    fn check(&self, seg: u16, slot: u32) -> (&'static TailSeg, bool) {
        let e = self.ent(seg);
        if e == NO_SEG {
            panic!("tail token of segment {seg}, which is not a tail segment (tail segments: {:?})", self.segs.iter().map(|s| (s.seg, s.name)).collect::<Vec<_>>());
        }
        let s = &self.segs[(e & !SPARSE) as usize];
        if (slot as usize) < s.head {
            panic!("tail token ({} {seg}, slot {slot}) inside the segment's {} head slots", s.name, s.head);
        }
        (s, e & SPARSE != 0)
    }

    /// A pending sparse token's floats compressed into the sparse arrays.
    #[inline]
    fn flush(&mut self) {
        if self.pending {
            self.pending = false;
            for (c, &x) in self.pend.iter().enumerate() {
                if x.to_bits() != 0 {
                    self.sp_col.push(c as u16);
                    self.sp_val.push(x);
                }
            }
            self.sp_nz.push(self.sp_col.len() as u32);
        }
    }

    /// A zeroed slice of `seg`'s width for (seg, slot). Panics (an engine bug, R2) if `seg` is not a tail
    /// segment or `slot < head`.
    pub fn token(&mut self, seg: u16, slot: u32) -> &mut [f32] {
        self.flush();
        let (s, sparse) = self.check(seg, slot);
        let w = s.width;
        self.seg.push(seg);
        self.slot.push(slot);
        if sparse {
            self.pending = true;
            self.pend.clear();
            self.pend.resize(w, 0.0);
            return &mut self.pend;
        }
        let off = self.val.len();
        self.val.resize(off + w, 0.0);
        &mut self.val[off..]
    }

    /// A token (seg, slot) given by its non-zero floats: `vals[i]` at column `cols[i]`, columns strictly ascending and
    /// below the segment's width (a value whose bits are 0 is dropped) - the token `token` makes when those floats are
    /// written into its zeroed slice. Panics as `token`, and on columns out of order or of range (an engine bug).
    pub fn token_sparse(&mut self, seg: u16, slot: u32, cols: &[u16], vals: &[f32]) {
        self.flush();
        let (s, sparse) = self.check(seg, slot);
        assert_eq!(cols.len(), vals.len(), "token_sparse: {} columns, {} values", cols.len(), vals.len());
        let w = s.width;
        let mut last: i32 = -1;
        let mut zero = false;
        for (&c, &x) in cols.iter().zip(vals) {
            if c as i32 <= last || c as usize >= w {
                panic!("token_sparse ({} {seg}, slot {slot}): columns {cols:?} not strictly ascending below the width {w}", s.name);
            }
            last = c as i32;
            zero |= x.to_bits() == 0;
        }
        self.seg.push(seg);
        self.slot.push(slot);
        if sparse {
            if zero {
                for (&c, &x) in cols.iter().zip(vals) {
                    if x.to_bits() != 0 {
                        self.sp_col.push(c);
                        self.sp_val.push(x);
                    }
                }
            } else {
                // (every value non-zero, as a memoized token's are: copied whole - the same arrays, docs/az.md 88.8)
                self.sp_col.extend_from_slice(cols);
                self.sp_val.extend_from_slice(vals);
            }
            self.sp_nz.push(self.sp_col.len() as u32);
        } else {
            let off = self.val.len();
            self.val.resize(off + w, 0.0);
            for (&c, &x) in cols.iter().zip(vals) {
                self.val[off + c as usize] = x;
            }
        }
    }

    /// Tokens of one segment given by their non-zeros at once: token j is (seg, `slots[j]`) with the floats
    /// `vals[ends[j - 1]..ends[j]]` at the columns `cols[..]` alike (`ends` cumulative, from 0) - exactly the tokens
    /// `token_sparse` makes one by one, checked as it checks them. A history's memo emits a row's tokens so (one copy
    /// of arrays kept contiguous instead of a call a token: docs/az.md 88.8).
    pub fn tokens_sparse(&mut self, seg: u16, slots: &[u32], ends: &[u32], cols: &[u16], vals: &[f32]) {
        self.flush();
        assert!(slots.len() == ends.len() && cols.len() == vals.len() && ends.last().map_or(0, |&e| e as usize) == cols.len(), "tokens_sparse: {} slots, {} ends, {} columns, {} values", slots.len(), ends.len(), cols.len(), vals.len());
        let (s, sparse) = match slots.first() {
            Some(&slot) => self.check(seg, slot),
            None => return,
        };
        let (w, head) = (s.width, s.head);
        let (mut a, mut zero) = (0usize, false);
        for (&slot, &e) in slots.iter().zip(ends) {
            let e = e as usize;
            if (slot as usize) < head || e < a {
                panic!("tokens_sparse ({} {seg}): slot {slot} inside the segment's {head} head slots, or ends not ascending", s.name);
            }
            let mut last: i32 = -1;
            for (&c, &x) in cols[a..e].iter().zip(&vals[a..e]) {
                if c as i32 <= last || c as usize >= w {
                    panic!("tokens_sparse ({} {seg}, slot {slot}): columns {:?} not strictly ascending below the width {w}", s.name, &cols[a..e]);
                }
                last = c as i32;
                zero |= x.to_bits() == 0;
            }
            a = e;
        }
        if !sparse || zero {
            let mut a = 0usize;
            for (&slot, &e) in slots.iter().zip(ends) {
                self.token_sparse(seg, slot, &cols[a..e as usize], &vals[a..e as usize]);
                a = e as usize;
            }
            return;
        }
        self.seg.extend(std::iter::repeat_n(seg, slots.len()));
        self.slot.extend_from_slice(slots);
        let base = *self.sp_nz.last().expect("the sparse offsets");
        self.sp_nz.extend(ends.iter().map(|&e| base + e));
        self.sp_col.extend_from_slice(cols);
        self.sp_val.extend_from_slice(vals);
    }

    pub fn len(&self) -> usize {
        self.seg.len()
    }

    pub fn is_empty(&self) -> bool {
        self.seg.is_empty()
    }

    pub fn clear(&mut self) {
        self.seg.clear();
        self.slot.clear();
        self.val.clear();
        self.sp_nz.clear();
        self.sp_nz.push(0);
        self.sp_col.clear();
        self.sp_val.clear();
        self.pending = false;
    }

    /// Sort by (seg, slot) (stable, values moved with them); panic (an engine bug, R2) on a duplicate (seg, slot).
    pub fn seal(&mut self) {
        self.flush();
        let n = self.seg.len();
        if n == 0 {
            return;
        }
        let key = |i: usize| ((self.seg[i] as u64) << 32) | self.slot[i] as u64;
        let mut sorted = true;
        for i in 1..n {
            let (a, b) = (key(i - 1), key(i));
            if a == b {
                self.dup_panic(i);
            }
            if a > b {
                sorted = false;
            }
        }
        if sorted {
            return;
        }
        // (each token's floats: a dense token's first float in `val`, a sparse one's index)
        self.off.clear();
        let (mut o, mut k) = (0usize, 0usize);
        for i in 0..n {
            if self.is_sparse_seg(self.seg[i]) {
                self.off.push(k);
                k += 1;
            } else {
                self.off.push(o);
                o += self.width(self.seg[i]);
            }
        }
        self.order.clear();
        self.order.extend(0..n as u32);
        let (seg, slot) = (&self.seg, &self.slot);
        self.order.sort_by_key(|&i| ((seg[i as usize] as u64) << 32) | slot[i as usize] as u64);
        for k in 1..n {
            let (a, b) = (self.order[k - 1] as usize, self.order[k] as usize);
            if self.seg[a] == self.seg[b] && self.slot[a] == self.slot[b] {
                self.dup_panic(b);
            }
        }
        self.tmp.clear();
        self.tmp_nz.clear();
        self.tmp_nz.push(0);
        self.tmp_col.clear();
        self.tmp_val.clear();
        let mut seg2 = Vec::with_capacity(n);
        let mut slot2 = Vec::with_capacity(n);
        for &i in &self.order {
            let i = i as usize;
            let s = self.seg[i];
            if self.is_sparse_seg(s) {
                let k = self.off[i];
                let (a, b) = (self.sp_nz[k] as usize, self.sp_nz[k + 1] as usize);
                self.tmp_col.extend_from_slice(&self.sp_col[a..b]);
                self.tmp_val.extend_from_slice(&self.sp_val[a..b]);
                self.tmp_nz.push(self.tmp_col.len() as u32);
            } else {
                let w = self.width(s);
                self.tmp.extend_from_slice(&self.val[self.off[i]..self.off[i] + w]);
            }
            seg2.push(s);
            slot2.push(self.slot[i]);
        }
        self.seg = seg2;
        self.slot = slot2;
        std::mem::swap(&mut self.val, &mut self.tmp);
        std::mem::swap(&mut self.sp_nz, &mut self.tmp_nz);
        std::mem::swap(&mut self.sp_col, &mut self.tmp_col);
        std::mem::swap(&mut self.sp_val, &mut self.tmp_val);
    }

    fn dup_panic(&self, i: usize) -> ! {
        let name = self.seg_info(self.seg[i]).map_or("?", |s| s.name);
        panic!("duplicate tail token ({name} {}, slot {})", self.seg[i], self.slot[i]);
    }

    fn width(&self, seg: u16) -> usize {
        self.seg_info(seg).map_or(0, |s| s.width)
    }

    pub fn seg(&self) -> &[u16] {
        &self.seg
    }
    pub fn slot(&self) -> &[u32] {
        &self.slot
    }
    /// The dense tokens' floats (every token's for a buffer without sparse segments).
    pub fn val(&self) -> &[f32] {
        &self.val
    }
    /// The sealed buffer's sparse tokens: their count, then each one's non-zeros (`sparse_nz` offsets [count + 1] into
    /// `sparse_col` / `sparse_val`); they are the row's last tokens.
    pub fn n_sparse(&self) -> usize {
        self.sp_nz.len() - 1
    }
    pub fn sparse_nz(&self) -> &[u32] {
        &self.sp_nz
    }
    pub fn sparse_col(&self) -> &[u16] {
        &self.sp_col
    }
    pub fn sparse_val(&self) -> &[f32] {
        &self.sp_val
    }

    /// The sealed row's floats, every token's dense (`width(seg)` each, in token order), appended to `out`: the `val` a
    /// buffer without sparse segments holds.
    pub fn dense_into(&self, out: &mut Vec<f32>) {
        if self.n_sparse() == 0 {
            out.extend_from_slice(&self.val);
            return;
        }
        let nd = self.seg.len() - self.n_sparse();
        out.extend_from_slice(&self.val);
        for (k, &s) in self.seg[nd..].iter().enumerate() {
            let o = out.len();
            out.resize(o + self.width(s), 0.0);
            for q in self.sp_nz[k] as usize..self.sp_nz[k + 1] as usize {
                out[o + self.sp_col[q] as usize] = self.sp_val[q];
            }
        }
    }

    /// Replace the tokens by a sealed row's (`seg` / `slot` sorted, `val` their floats, every token dense): a row
    /// encoded elsewhere.
    pub fn set_sealed(&mut self, seg: &[u16], slot: &[u32], val: &[f32]) {
        self.clear();
        let mut o = 0usize;
        for (&s, &l) in seg.iter().zip(slot) {
            let w = self.width(s);
            self.token(s, l).copy_from_slice(&val[o..o + w]);
            o += w;
        }
        self.seal();
    }

    /// Replace the tokens by sealed buffer `src`'s (a row encoded elsewhere: a merged tree's encoding of a leaf, docs/search.md
    /// 3.16; a lookahead's row): the same tokens, each kept as this buffer keeps its segment's.
    pub fn copy_from(&mut self, src: &TailBuf) {
        if self.sparse_segs == src.sparse_segs && self.segs == src.segs {
            self.seg.clone_from(&src.seg);
            self.slot.clone_from(&src.slot);
            self.val.clone_from(&src.val);
            self.sp_nz.clone_from(&src.sp_nz);
            self.sp_col.clone_from(&src.sp_col);
            self.sp_val.clone_from(&src.sp_val);
            self.pending = false;
            return;
        }
        self.clear();
        let nd = src.seg.len() - src.n_sparse();
        let mut o = 0usize;
        for t in 0..src.seg.len() {
            let (s, l) = (src.seg[t], src.slot[t]);
            if t < nd {
                let w = src.width(s);
                self.token(s, l).copy_from_slice(&src.val[o..o + w]);
                o += w;
            } else {
                let k = t - nd;
                let (a, b) = (src.sp_nz[k] as usize, src.sp_nz[k + 1] as usize);
                self.token_sparse(s, l, &src.sp_col[a..b], &src.sp_val[a..b]);
            }
        }
        self.seal();
    }

    /// A copy of the (sealed) tokens as a record's row (every token dense).
    pub fn to_row(&self) -> TailRow {
        let mut val = Vec::new();
        self.dense_into(&mut val);
        TailRow { seg: self.seg.clone(), slot: self.slot.clone(), val, pre: None }
    }

    /// `tail_mix` of the sealed row (its dense floats, `dense_into`) and overrides `ov`, without densifying it: the same
    /// inputs in the same order (a sparse token's non-zero floats are those its dense floats mix).
    pub fn mix(&self, a: &mut u64, b: &mut u64, ov: &[(u32, i64)]) {
        if self.n_sparse() == 0 {
            return tail_mix(a, b, &self.seg, &self.slot, &self.val, ov);
        }
        use crate::lookahead::obs_mix as mix;
        for (t, (&s, &l)) in self.seg.iter().zip(&self.slot).enumerate() {
            mix(a, b, TAIL_TOKEN | t as u64, ((s as u64) << 32) | l as u64);
        }
        for (p, v) in self.val.iter().enumerate() {
            let bits = v.to_bits();
            if bits != 0 {
                mix(a, b, TAIL_FLOAT | p as u64, bits as u64);
            }
        }
        let nd = self.seg.len() - self.n_sparse();
        let mut base = self.val.len() as u64;
        for (k, &s) in self.seg[nd..].iter().enumerate() {
            for q in self.sp_nz[k] as usize..self.sp_nz[k + 1] as usize {
                mix(a, b, TAIL_FLOAT | (base + self.sp_col[q] as u64), self.sp_val[q].to_bits() as u64);
            }
            base += self.width(s) as u64;
        }
        tail_mix_rest(a, b, self.seg.len(), ov);
    }
}

/// A sealed row's tail tokens (records, samples): sorted by (seg, slot), each token's floats consecutive in
/// `val` (`width(seg)` each). A record of a game with prefix segments (`SearchGame::PREFIX_SEGS`, docs/az.md 88)
/// holds its prefix-segment tokens in its seat's store instead (`pre`: for each prefix segment k, runs of the
/// store's list k, after the row's own tokens): `seg` / `slot` / `val` are then the row's other tokens.
#[derive(Clone, Debug, Default)]
pub struct TailRow {
    pub seg: Vec<u16>,
    pub slot: Vec<u32>,
    pub val: Vec<f32>,
    pub pre: Option<PrefixRef>,
}

impl PartialEq for TailRow {
    /// The same full rows (`full`): own tokens and prefix tokens alike, however stored.
    fn eq(&self, o: &TailRow) -> bool {
        if self.pre.is_none() && o.pre.is_none() {
            return self.seg == o.seg && self.slot == o.slot && self.val.iter().map(|v| v.to_bits()).eq(o.val.iter().map(|v| v.to_bits()));
        }
        let (a, b) = (self.full(), o.full());
        a.seg == b.seg && a.slot == b.slot && a.val.iter().map(|v| v.to_bits()).eq(b.val.iter().map(|v| v.to_bits()))
    }
}

impl TailRow {
    /// The row's tokens: its own and its prefix's (the row limit counts them all).
    pub fn len(&self) -> usize {
        self.seg.len() + self.pre.as_ref().map_or(0, |p| p.tokens())
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// The full row (`pre` None): its own tokens, then each prefix segment's tokens (its runs of the store's list k,
    /// in order) densified - the row the game wrote, bit for bit.
    pub fn full(&self) -> TailRow {
        let mut out = TailRow { seg: self.seg.clone(), slot: self.slot.clone(), val: self.val.clone(), pre: None };
        if let Some(p) = &self.pre {
            let st = p.store.lock();
            for (k, sg) in st.segs.iter().enumerate() {
                for &(s, l) in p.runs_of(k) {
                    for j in s as usize..(s + l) as usize {
                        out.seg.push(st.seg_ids[k]);
                        out.slot.push(sg.slot[j]);
                        let o = out.val.len();
                        out.val.resize(o + st.widths[k], 0.0);
                        for q in sg.nz[j] as usize..sg.nz[j + 1] as usize {
                            out.val[o + sg.col[q] as usize] = sg.val[q];
                        }
                    }
                }
            }
        }
        out
    }
}

/// A token's key in a store's index (`StoreSeg::index`): its slot and non-zero floats (column, bits). Equal tokens have
/// equal keys; a lookup is confirmed by an exact compare (`StoreSeg::same`).
fn token_key(slot: u32, v: &[f32]) -> u64 {
    let mut h: u64 = 0x9E37_79B9_7F4A_7C15 ^ slot as u64;
    let mut mix = |x: u64| {
        h = (h ^ x).wrapping_mul(0x0100_0000_01B3).rotate_left(29).wrapping_add(0x9E37_79B9_7F4A_7C15);
    };
    for (c, &x) in v.iter().enumerate() {
        let b = x.to_bits();
        if b != 0 {
            mix(((c as u64) << 32) | b as u64);
        }
    }
    h
}

/// One prefix segment's tokens in a store (`PrefixStore`): token j's slot `slot[j]`, its non-zero floats (bits not 0:
/// a -0.0 is kept) at columns `col[nz[j]..nz[j + 1]]` with values `val[..]`; `index` the last token of each key
/// (`token_key`), so a row finds a token the list already holds.
#[derive(Clone, Debug, Default)]
pub struct StoreSeg {
    pub slot: Vec<u32>,
    pub nz: Vec<u32>,
    pub col: Vec<u16>,
    pub val: Vec<f32>,
    index: std::collections::HashMap<u64, u32>,
}

impl StoreSeg {
    fn new() -> StoreSeg {
        StoreSeg { slot: Vec::new(), nz: vec![0], col: Vec::new(), val: Vec::new(), index: std::collections::HashMap::new() }
    }
    pub fn len(&self) -> usize {
        self.slot.len()
    }
    pub fn is_empty(&self) -> bool {
        self.slot.is_empty()
    }
    /// Append a token (its dense floats, its key) -> its index.
    fn push(&mut self, slot: u32, v: &[f32], key: u64) -> u32 {
        let j = self.slot.len() as u32;
        self.slot.push(slot);
        for (c, &x) in v.iter().enumerate() {
            if x.to_bits() != 0 {
                self.col.push(c as u16);
                self.val.push(x);
            }
        }
        self.nz.push(self.col.len() as u32);
        self.index.insert(key, j);
        j
    }
    /// Token j equals (slot, dense floats `v`) bit for bit.
    fn same(&self, j: usize, slot: u32, v: &[f32]) -> bool {
        if self.slot[j] != slot {
            return false;
        }
        let (mut q, end) = (self.nz[j] as usize, self.nz[j + 1] as usize);
        for (c, &x) in v.iter().enumerate() {
            if x.to_bits() != 0 {
                if q >= end || self.col[q] as usize != c || self.val[q].to_bits() != x.to_bits() {
                    return false;
                }
                q += 1;
            }
        }
        q == end
    }
}

/// A seat's prefix tokens of one game (docs/az.md 88): per prefix segment (`SearchGame::PREFIX_SEGS`, in order) a list of
/// the tokens the seat's rows hold, each stored once, sparse. Append-only: a row references runs of each list, which
/// never change.
#[derive(Debug)]
pub struct PrefixStore {
    pub seg_ids: Vec<u16>,
    pub widths: Vec<usize>,
    pub segs: Vec<StoreSeg>,
}

/// A shared store (records of one seat hold it; `PrefixDedup` appends to it while the game plays).
#[derive(Clone)]
pub struct SharedStore(std::sync::Arc<std::sync::Mutex<PrefixStore>>);

impl SharedStore {
    fn new(st: PrefixStore) -> SharedStore {
        SharedStore(std::sync::Arc::new(std::sync::Mutex::new(st)))
    }
    pub fn lock(&self) -> std::sync::MutexGuard<'_, PrefixStore> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }
    /// The store's identity (the same store, however many records hold it).
    pub fn id(&self) -> usize {
        std::sync::Arc::as_ptr(&self.0) as *const () as usize
    }
}

impl std::fmt::Debug for SharedStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SharedStore({:#x})", self.id())
    }
}

/// A row's prefix tokens: for each prefix segment k, `nrun[k]` runs (start, length) of `store`'s list k (in `runs`,
/// segment after segment): the row's segment-k tokens are those runs' tokens, in order.
#[derive(Clone, Debug)]
pub struct PrefixRef {
    pub store: SharedStore,
    pub nrun: Vec<u32>,
    pub runs: Vec<(u32, u32)>,
}

impl PrefixRef {
    pub fn tokens(&self) -> usize {
        self.runs.iter().map(|&(_, l)| l as usize).sum()
    }
    /// Segment k's runs.
    pub fn runs_of(&self, k: usize) -> &[(u32, u32)] {
        let a: usize = self.nrun[..k].iter().map(|&n| n as usize).sum();
        &self.runs[a..a + self.nrun[k] as usize]
    }
    /// Segment k's tokens.
    pub fn len_of(&self, k: usize) -> usize {
        self.runs_of(k).iter().map(|&(_, l)| l as usize).sum()
    }
}

/// Whether `pre` (a game's `PREFIX_SEGS`) is a valid set of prefix segments of `tails` (its `TAILS`): ascending, each
/// a tail segment, and together the last tail segments (so a sealed row's prefix tokens end it).
pub const fn prefix_segs_ok(tails: &[TailSeg], pre: &[u16]) -> bool {
    let (n, k) = (tails.len(), pre.len());
    if k > n {
        return false;
    }
    let mut i = 0;
    while i < k {
        if tails[n - k + i].seg != pre[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// The per-seat prefix stores of one game (docs/az.md 88): `split` moves a sealed row's prefix-segment tokens into
/// its seat's store, the row's `pre` referencing them as runs - so a game holds each distinct prefix token of a seat
/// once. Each segment's list is matched on its own, token by token: a token continues the row's current run when the
/// list's next token equals it, else it is found among the list's tokens (`StoreSeg::index`, an exact compare), else
/// it is appended. A history that only grows is one run a row; a mutable segment (tokens that change, return to an
/// earlier value, go away) costs its rows a few runs and the list its new tokens only.
#[derive(Debug, Default)]
pub struct PrefixDedup {
    seg_ids: Vec<u16>,
    widths: Vec<usize>,
    seats: Vec<Option<SharedStore>>,
}

impl PrefixDedup {
    /// `pre`: the game's prefix segments (`SearchGame::PREFIX_SEGS`) of its tail segments `tails` (none: `split`
    /// changes nothing).
    pub fn new(tails: &[TailSeg], pre: &[u16]) -> PrefixDedup {
        let widths = pre.iter().map(|&s| tails.iter().find(|t| t.seg == s).map_or(0, |t| t.width)).collect();
        PrefixDedup { seg_ids: pre.to_vec(), widths, seats: Vec::new() }
    }

    /// Forget every seat's store (a new game / episode / branch: its records start again).
    pub fn reset(&mut self) {
        self.seats.clear();
    }

    /// Seat `seat`'s sealed row `t` with its prefix tokens moved to the seat's store (`pre`; None when the row has
    /// none). A row of a game without prefix segments is returned as it is.
    pub fn split(&mut self, seat: usize, mut t: TailRow) -> TailRow {
        if self.seg_ids.is_empty() {
            return t;
        }
        assert!(t.pre.is_none(), "internal: PrefixDedup::split of a split row");
        let first = self.seg_ids[0];
        let i0 = t.seg.iter().position(|&s| s >= first).unwrap_or(t.seg.len());
        if i0 == t.seg.len() {
            return t;
        }
        let k_of = |s: u16| self.seg_ids.iter().position(|&x| x == s).unwrap_or_else(|| panic!("internal: tail token of segment {s} among the prefix segments {:?}", self.seg_ids));
        // (the own floats are those before the prefix tokens' floats, whose widths we know)
        let pre_floats: usize = t.seg[i0..].iter().map(|&s| self.widths[k_of(s)]).sum();
        assert!(pre_floats <= t.val.len(), "internal: a row's prefix tokens past its floats");
        let fo = t.val.len() - pre_floats;
        let kk = self.seg_ids.len();
        let mut cnt = vec![0u32; kk];
        for &s in &t.seg[i0..] {
            cnt[k_of(s)] += 1;
        }
        if self.seats.len() <= seat {
            self.seats.resize(seat + 1, None);
        }
        let store = match &self.seats[seat] {
            Some(s) => s.clone(),
            None => {
                let segs = (0..kk).map(|_| StoreSeg::new()).collect();
                let s = SharedStore::new(PrefixStore { seg_ids: self.seg_ids.clone(), widths: self.widths.clone(), segs });
                self.seats[seat] = Some(s.clone());
                s
            }
        };
        let mut nrun = vec![0u32; kk];
        let mut runs: Vec<(u32, u32)> = Vec::new();
        {
            let mut st = store.lock();
            let (mut j, mut f) = (i0, fo);
            for k in 0..kk {
                let w = self.widths[k];
                let sg = &mut st.segs[k];
                let mut cur: Option<(u32, u32)> = None;
                for _ in 0..cnt[k] {
                    let (slot, v) = (t.slot[j], &t.val[f..f + w]);
                    // the run's next token, else the list's token of the same key, else a new token
                    let next = cur.map(|(s, l)| s + l).filter(|&q| (q as usize) < sg.len() && sg.same(q as usize, slot, v));
                    let pos = match next {
                        Some(q) => q,
                        None => {
                            let key = token_key(slot, v);
                            match sg.index.get(&key).copied().filter(|&q| sg.same(q as usize, slot, v)) {
                                Some(q) => q,
                                None => sg.push(slot, v, key),
                            }
                        }
                    };
                    match &mut cur {
                        Some((s, l)) if *s + *l == pos => *l += 1,
                        _ => {
                            if let Some(c) = cur.replace((pos, 1)) {
                                runs.push(c);
                                nrun[k] += 1;
                            }
                        }
                    }
                    j += 1;
                    f += w;
                }
                if let Some(c) = cur {
                    runs.push(c);
                    nrun[k] += 1;
                }
            }
        }
        t.seg.truncate(i0);
        t.slot.truncate(i0);
        t.val.truncate(fo);
        t.pre = Some(PrefixRef { store, nrun, runs });
        t
    }
}

/// The stores of `rows` (records' tails, in order) as arrays local to them (docs/az.md 88): the stores in the order of
/// their first row, each segment list cut to the tokens these rows take (in list order), each row's runs renumbered so
/// and adjacent runs merged (the canonical stores, `rows.Prefix.take`'s). -> (p_store [rows], pr_off [rows * K + 1],
/// pr_start / pr_len [runs] (start in its store's list k), ps_off [S * K + 1], ps_slot, ps_nz [NS + 1], ps_col, ps_val)
/// with `conv` applied to each value (a value whose converted bits are 0 dropped: `conv` = identity for float32
/// samples, the float16 cast for shards).
pub struct PrefixArrays<V> {
    pub store: Vec<i32>,
    pub roff: Vec<i64>,
    pub rstart: Vec<u32>,
    pub rlen: Vec<u32>,
    pub off: Vec<i64>,
    pub slot: Vec<u32>,
    pub nz: Vec<i64>,
    pub col: Vec<u16>,
    pub val: Vec<V>,
}

pub fn prefix_arrays<'a, V, I, F, Z>(rows: I, k: usize, conv: F, zero: Z) -> PrefixArrays<V>
where
    I: IntoIterator<Item = &'a TailRow> + Clone,
    F: Fn(f32) -> V,
    Z: Fn(&V) -> bool,
{
    let mut out = PrefixArrays { store: Vec::new(), roff: vec![0], rstart: Vec::new(), rlen: Vec::new(), off: vec![0], slot: Vec::new(), nz: vec![0], col: Vec::new(), val: Vec::new() };
    let mut ids: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    // per store: the store, per list a coverage count difference array (runs' starts +1, ends -1)
    let mut stores: Vec<(SharedStore, Vec<Vec<i32>>)> = Vec::new();
    for t in rows.clone() {
        if let Some(p) = &t.pre {
            assert_eq!(p.nrun.len(), k, "internal: a row's prefix of {} segments, the arrays' {k}", p.nrun.len());
            let s = *ids.entry(p.store.id()).or_insert_with(|| {
                stores.push((p.store.clone(), vec![Vec::new(); k]));
                stores.len() - 1
            });
            let cov = &mut stores[s].1;
            for (kk, c) in cov.iter_mut().enumerate() {
                for &(a, l) in p.runs_of(kk) {
                    let e = (a + l) as usize;
                    if c.len() <= e {
                        c.resize(e + 1, 0);
                    }
                    c[a as usize] += 1;
                    c[e] -= 1;
                }
            }
        }
    }
    // each list's kept tokens: renumbering `kc` (kept tokens before each), the tokens copied in list order
    let mut renum: Vec<Vec<Vec<u32>>> = Vec::with_capacity(stores.len());
    for (st, cov) in &stores {
        let st = st.lock();
        let mut rk = Vec::with_capacity(k);
        for (kk, c) in cov.iter().enumerate() {
            let sg = &st.segs[kk];
            let mut kc = Vec::with_capacity(c.len());
            let (mut depth, mut kept) = (0i32, 0u32);
            for (j, &d) in c.iter().enumerate() {
                kc.push(kept);
                depth += d;
                if depth > 0 {
                    kept += 1;
                    out.slot.push(sg.slot[j]);
                    for q in sg.nz[j] as usize..sg.nz[j + 1] as usize {
                        let v = conv(sg.val[q]);
                        if !zero(&v) {
                            out.col.push(sg.col[q]);
                            out.val.push(v);
                        }
                    }
                    out.nz.push(out.col.len() as i64);
                }
            }
            out.off.push(out.slot.len() as i64);
            rk.push(kc);
        }
        renum.push(rk);
    }
    for t in rows {
        match &t.pre {
            None => {
                out.store.push(-1);
                for _ in 0..k {
                    out.roff.push(out.rstart.len() as i64);
                }
            }
            Some(p) => {
                let s = ids[&p.store.id()];
                out.store.push(s as i32);
                for kk in 0..k {
                    let kc = &renum[s][kk];
                    let first = out.rstart.len();
                    for &(a, l) in p.runs_of(kk) {
                        let na = kc[a as usize];
                        if out.rstart.len() > first && out.rstart[out.rstart.len() - 1] + out.rlen[out.rlen.len() - 1] == na {
                            *out.rlen.last_mut().unwrap() += l;
                        } else {
                            out.rstart.push(na);
                            out.rlen.push(l);
                        }
                    }
                    out.roff.push(out.rstart.len() as i64);
                }
            }
        }
    }
    out
}

/// An override's target token (docs/search.md 2.15): `(seg << 40) | (col << 32) | slot`.
pub fn pack_tok(seg: u16, col: u8, slot: u32) -> i64 {
    ((seg as i64) << 40) | ((col as i64) << 32) | slot as i64
}

/// `pack_tok`'s inverse: (seg, col, slot). `tok` must be >= 0 (-1 is the generic logit, not a token).
pub fn unpack_tok(tok: i64) -> (u16, u8, u32) {
    debug_assert!(tok >= 0, "unpack_tok of {tok}");
    (((tok >> 40) & 0xffff) as u16, ((tok >> 32) & 0xff) as u8, (tok & 0xffff_ffff) as u32)
}

// The key mixing of a tail and overrides (docs/search.md 2.15, `tail_mix`). `lookahead::obs_hash` mixes a head
// pair of floats as (pair index i, bits), with i < 2^31 (a feature index is a u32). Every input of a tail mix has
// one of the top three bits of its index set, so no tail input can equal a head pair's input, and the four
// domains below are disjoint:
//   100 | t                         token t's header, value (seg << 32) | slot
//   010 | p                         the float at position p of the row's `val` (non-zero bits only)
//   110 | (k << 32) | opt           override k (k < 2^29), value tok as u64
//   111                             the counts, value (tokens << 32) | overrides
// A token's width is its segment's, so (headers, val positions) identify every float of every token: two rows
// whose tails or overrides differ in any bit, seg, slot or count feed different inputs.
const TAIL_TOKEN: u64 = 0x8000_0000_0000_0000;
const TAIL_FLOAT: u64 = 0x4000_0000_0000_0000;
const TAIL_OVERRIDE: u64 = 0xC000_0000_0000_0000;
const TAIL_COUNTS: u64 = 0xE000_0000_0000_0000;

/// Mix a sealed tail and overrides into an observation hash state (docs/search.md 2.15, K2): continues the
/// head's `(a, b)` lanes before `obs_finish`. An empty tail with no overrides mixes nothing (K1: the key of
/// before).
pub fn tail_mix(a: &mut u64, b: &mut u64, seg: &[u16], slot: &[u32], val: &[f32], ov: &[(u32, i64)]) {
    debug_assert_eq!(seg.len(), slot.len());
    if seg.is_empty() && ov.is_empty() {
        return;
    }
    use crate::lookahead::obs_mix as mix;
    for (t, (&s, &l)) in seg.iter().zip(slot).enumerate() {
        mix(a, b, TAIL_TOKEN | t as u64, ((s as u64) << 32) | l as u64);
    }
    for (p, v) in val.iter().enumerate() {
        let bits = v.to_bits();
        if bits != 0 {
            mix(a, b, TAIL_FLOAT | p as u64, bits as u64);
        }
    }
    tail_mix_rest(a, b, seg.len(), ov);
}

/// `tail_mix`'s overrides and counts (after the tokens' inputs) of a tail of `ntok` tokens.
fn tail_mix_rest(a: &mut u64, b: &mut u64, ntok: usize, ov: &[(u32, i64)]) {
    use crate::lookahead::obs_mix as mix;
    for (k, &(opt, tok)) in ov.iter().enumerate() {
        assert!(k < 1 << 29, "tail_mix: {} overrides", ov.len());
        mix(a, b, TAIL_OVERRIDE | ((k as u64) << 32) | opt as u64, tok as u64);
    }
    mix(a, b, TAIL_COUNTS, ((ntok as u64) << 32) | ov.len() as u64);
}

#[cfg(test)]
mod tests {
    use super::*;

    static SEGS: [TailSeg; 2] = [TailSeg { seg: 0, name: "items", width: 3, head: 2 }, TailSeg { seg: 2, name: "marks", width: 1, head: 0 }];

    #[test]
    fn seal_sorts_tokens_with_their_floats() {
        let mut t = TailBuf::new(&SEGS);
        t.token(2, 5)[0] = 5.0;
        t.token(0, 3).copy_from_slice(&[1.0, 2.0, 3.0]);
        t.token(0, 2).copy_from_slice(&[4.0, 5.0, 6.0]);
        t.token(2, 0)[0] = 7.0;
        t.seal();
        assert_eq!(t.seg(), &[0, 0, 2, 2]);
        assert_eq!(t.slot(), &[2, 3, 0, 5]);
        assert_eq!(t.val(), &[4.0, 5.0, 6.0, 1.0, 2.0, 3.0, 7.0, 5.0]);
        t.clear();
        assert!(t.is_empty());
        t.seal();
    }

    #[test]
    #[should_panic(expected = "duplicate tail token")]
    fn seal_refuses_duplicates() {
        let mut t = TailBuf::new(&SEGS);
        t.token(0, 3);
        t.token(2, 1);
        t.token(0, 3);
        t.seal();
    }

    #[test]
    #[should_panic(expected = "duplicate tail token")]
    fn seal_refuses_adjacent_duplicates() {
        let mut t = TailBuf::new(&SEGS);
        t.token(0, 3);
        t.token(0, 3);
        t.seal();
    }

    #[test]
    #[should_panic(expected = "inside the segment's 2 head slots")]
    fn token_refuses_head_slots() {
        TailBuf::new(&SEGS).token(0, 1);
    }

    #[test]
    #[should_panic(expected = "not a tail segment")]
    fn token_refuses_other_segments() {
        TailBuf::new(&SEGS).token(1, 9);
    }

    #[test]
    fn pack_round_trips() {
        for &(s, c, l) in &[(0u16, 0u8, 0u32), (7, 3, 99), (u16::MAX, u8::MAX, u32::MAX), (1, 0, 1 << 31)] {
            let t = pack_tok(s, c, l);
            assert!(t >= 0);
            assert_eq!(unpack_tok(t), (s, c, l));
        }
        assert_eq!(pack_tok(1, 2, 3), (1 << 40) | (2 << 32) | 3);
    }

    static SP: [TailSeg; 3] = [
        TailSeg { seg: 0, name: "items", width: 3, head: 2 },
        TailSeg { seg: 2, name: "hist", width: 5, head: 0 },
        TailSeg { seg: 4, name: "links", width: 4, head: 0 },
    ];

    /// The same calls on a dense buffer and on one keeping segments 2 and 4 sparse (docs/az.md 88.6).
    fn both(f: impl Fn(&mut TailBuf)) -> (TailBuf, TailBuf) {
        let (mut d, mut s) = (TailBuf::new(&SP), TailBuf::with_sparse(&SP, &[2, 4]));
        f(&mut d);
        f(&mut s);
        d.seal();
        s.seal();
        (d, s)
    }

    fn dense(t: &TailBuf) -> Vec<u32> {
        let mut v = Vec::new();
        t.dense_into(&mut v);
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// `tokens_sparse` makes the tokens `token_sparse` makes one by one: sparse and dense segments, a 0.0 dropped
    /// (the call a token), an empty token, an empty call.
    #[test]
    fn tokens_sparse_is_token_sparse_one_by_one() {
        let toks: [(u16, &[u32], &[u32], &[u16], &[f32]); 4] = [
            (2, &[0, 1, 4], &[2, 2, 5], &[1, 4, 0, 2, 3], &[1.0, -0.0, 2.0, 3.0, 4.0]),
            (4, &[3], &[1], &[2], &[0.0]),
            (0, &[2, 3], &[1, 3], &[1, 0, 2], &[5.0, 6.0, 7.0]),
            (2, &[], &[], &[], &[]),
        ];
        let one = |t: &mut TailBuf| {
            for (seg, slots, ends, cols, vals) in toks {
                let mut a = 0;
                for (&slot, &e) in slots.iter().zip(ends) {
                    t.token_sparse(seg, slot, &cols[a..e as usize], &vals[a..e as usize]);
                    a = e as usize;
                }
            }
        };
        let bulk = |t: &mut TailBuf| {
            for (seg, slots, ends, cols, vals) in toks {
                t.tokens_sparse(seg, slots, ends, cols, vals);
            }
        };
        let ((d1, s1), (d2, s2)) = (both(one), both(bulk));
        for (x, y) in [(&d1, &d2), (&s1, &s2)] {
            assert_eq!((x.seg(), x.slot()), (y.seg(), y.slot()));
            assert_eq!(dense(x), dense(y));
            assert_eq!(x.sparse_nz(), y.sparse_nz());
            assert_eq!(x.sparse_col(), y.sparse_col());
            assert_eq!(x.sparse_val().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), y.sparse_val().iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        }
        assert_eq!(dense(&s2), dense(&d1));
    }

    #[test]
    #[should_panic(expected = "not strictly ascending")]
    fn tokens_sparse_checks_the_columns() {
        TailBuf::with_sparse(&SP, &[2, 4]).tokens_sparse(2, &[0, 1], &[1, 3], &[1, 3, 3], &[1.0, 2.0, 3.0]);
    }

    #[test]
    fn sparse_tokens_are_the_dense_row() {
        let calls = |t: &mut TailBuf| {
            t.token_sparse(4, 1, &[0, 3], &[1.5, -0.0]);
            t.token(2, 7).copy_from_slice(&[0.0, 2.0, 0.0, -0.0, 3.0]);
            t.token(0, 9).copy_from_slice(&[1.0, 0.0, 2.0]);
            t.token_sparse(2, 3, &[1, 2, 4], &[0.0, 4.0, 5.0]);
            t.token_sparse(0, 2, &[2], &[6.0]);
            t.token(4, 0)[2] = 7.0;
            t.token_sparse(2, 0, &[], &[]);
        };
        let (d, s) = both(calls);
        assert_eq!(d.seg(), &[0, 0, 2, 2, 2, 4, 4]);
        assert_eq!((d.seg(), d.slot()), (s.seg(), s.slot()));
        assert_eq!(dense(&d), d.val().iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        assert_eq!(dense(&s), dense(&d));
        // (sealed: the dense tokens' floats, then the sparse ones' non-zeros - a 0.0 dropped, a -0.0 kept)
        assert_eq!(s.val(), &[0.0, 0.0, 6.0, 1.0, 0.0, 2.0]);
        assert_eq!(s.n_sparse(), 5);
        assert_eq!(s.sparse_nz(), &[0, 0, 2, 5, 6, 8]);
        assert_eq!(s.sparse_col(), &[2, 4, 1, 3, 4, 2, 0, 3]);
        assert_eq!(s.sparse_val().iter().map(|x| x.to_bits()).collect::<Vec<_>>(), [4.0f32, 5.0, 2.0, -0.0, 3.0, 7.0, 1.5, -0.0].iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        // the same key, the same record row
        let (mut a1, mut b1, mut a2, mut b2) = (1u64, 2u64, 1u64, 2u64);
        let ov = [(0u32, pack_tok(2, 1, 3))];
        tail_mix(&mut a1, &mut b1, d.seg(), d.slot(), d.val(), &ov);
        s.mix(&mut a2, &mut b2, &ov);
        assert_eq!((a1, b1), (a2, b2));
        let (mut a3, mut b3) = (1u64, 2u64);
        d.mix(&mut a3, &mut b3, &ov);
        assert_eq!((a1, b1), (a3, b3));
        assert!(d.to_row() == s.to_row());
        assert_eq!(s.to_row().val.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), dense(&d));
        // copies across kinds and alike
        for src in [&d, &s] {
            for mut dst in [TailBuf::new(&SP), TailBuf::with_sparse(&SP, &[2, 4]), TailBuf::with_sparse(&SP, &[4])] {
                dst.token(0, 5);
                dst.copy_from(src);
                assert_eq!((dst.seg(), dst.slot()), (d.seg(), d.slot()));
                assert_eq!(dense(&dst), dense(&d));
            }
        }
        let mut z = TailBuf::with_sparse(&SP, &[2, 4]);
        z.set_sealed(d.seg(), d.slot(), d.val());
        assert_eq!((dense(&z), z.n_sparse()), (dense(&d), 5));
        // sorted calls move nothing, cleared buffers start again
        let (d2, s2) = both(|t| {
            t.token(0, 2)[0] = 1.0;
            t.token_sparse(2, 0, &[4], &[9.0]);
            t.token(2, 1)[0] = 8.0;
        });
        assert_eq!(dense(&s2), dense(&d2));
        let mut c = s2.clone();
        c.clear();
        assert!(c.is_empty() && c.n_sparse() == 0 && c.val().is_empty());
        c.seal();
        assert!(dense(&c).is_empty());
    }

    #[test]
    #[should_panic(expected = "not strictly ascending")]
    fn token_sparse_refuses_unsorted_columns() {
        TailBuf::with_sparse(&SP, &[2, 4]).token_sparse(2, 0, &[3, 1], &[1.0, 2.0]);
    }

    #[test]
    #[should_panic(expected = "not strictly ascending")]
    fn token_sparse_refuses_columns_past_the_width() {
        TailBuf::new(&SP).token_sparse(0, 2, &[3], &[1.0]);
    }

    #[test]
    #[should_panic(expected = "duplicate tail token")]
    fn sparse_duplicates_are_refused() {
        let mut t = TailBuf::with_sparse(&SP, &[2, 4]);
        t.token_sparse(2, 1, &[], &[]);
        t.token(2, 1);
        t.seal();
    }

    #[test]
    #[should_panic(expected = "not the last tail segments")]
    fn sparse_segments_end_the_layout() {
        TailBuf::with_sparse(&SP, &[2]);
    }

    #[test]
    fn seg_info_is_a_lookup() {
        let t = TailBuf::with_sparse(&SP, &[4]);
        assert_eq!(t.seg_info(2).map(|s| s.name), Some("hist"));
        assert!(t.seg_info(1).is_none() && t.seg_info(3).is_none() && t.seg_info(99).is_none());
        assert!(t.is_sparse_seg(4) && !t.is_sparse_seg(2) && !t.is_sparse_seg(99));
    }

    #[test]
    fn tail_mix_empty_is_a_no_op() {
        let (mut a, mut b) = (1u64, 2u64);
        tail_mix(&mut a, &mut b, &[], &[], &[], &[]);
        assert_eq!((a, b), (1, 2));
    }
}
