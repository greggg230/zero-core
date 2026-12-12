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
#[derive(Clone, Debug)]
pub struct TailBuf {
    seg: Vec<u16>,
    slot: Vec<u32>,
    val: Vec<f32>,
    segs: &'static [TailSeg],
    /// scratch of `seal`: the tokens' float offsets, the sort order, the sorted floats
    off: Vec<usize>,
    order: Vec<u32>,
    tmp: Vec<f32>,
}

impl Default for TailBuf {
    /// A buffer of no tail segments (a game without `TAILS`): `token` panics.
    fn default() -> Self {
        TailBuf::new(&[])
    }
}

impl TailBuf {
    pub fn new(segs: &'static [TailSeg]) -> Self {
        TailBuf { seg: Vec::new(), slot: Vec::new(), val: Vec::new(), segs, off: Vec::new(), order: Vec::new(), tmp: Vec::new() }
    }

    /// The tail segments this buffer accepts (the game's `TAILS`).
    pub fn segs(&self) -> &'static [TailSeg] {
        self.segs
    }

    /// The `TailSeg` of segment index `seg`, None if it is not a tail segment.
    pub fn seg_info(&self, seg: u16) -> Option<&'static TailSeg> {
        self.segs.iter().find(|s| s.seg == seg)
    }

    /// A zeroed slice of `seg`'s width for (seg, slot). Panics (an engine bug, R2) if `seg` is not a tail
    /// segment or `slot < head`.
    pub fn token(&mut self, seg: u16, slot: u32) -> &mut [f32] {
        let Some(s) = self.seg_info(seg) else {
            panic!("tail token of segment {seg}, which is not a tail segment (tail segments: {:?})", self.segs.iter().map(|s| (s.seg, s.name)).collect::<Vec<_>>());
        };
        if (slot as usize) < s.head {
            panic!("tail token ({} {seg}, slot {slot}) inside the segment's {} head slots", s.name, s.head);
        }
        let w = s.width;
        self.seg.push(seg);
        self.slot.push(slot);
        let off = self.val.len();
        self.val.resize(off + w, 0.0);
        &mut self.val[off..]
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
    }

    /// Sort by (seg, slot) (stable, values moved with them); panic (an engine bug, R2) on a duplicate (seg, slot).
    pub fn seal(&mut self) {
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
        self.off.clear();
        let mut o = 0usize;
        for i in 0..n {
            self.off.push(o);
            o += self.width(self.seg[i]);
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
        let mut seg2 = Vec::with_capacity(n);
        let mut slot2 = Vec::with_capacity(n);
        for &i in &self.order {
            let i = i as usize;
            let w = self.width(self.seg[i]);
            self.tmp.extend_from_slice(&self.val[self.off[i]..self.off[i] + w]);
            seg2.push(self.seg[i]);
            slot2.push(self.slot[i]);
        }
        self.seg = seg2;
        self.slot = slot2;
        std::mem::swap(&mut self.val, &mut self.tmp);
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
    pub fn val(&self) -> &[f32] {
        &self.val
    }

    /// Replace the tokens by a sealed row's (`seg` / `slot` sorted, `val` their floats): a row encoded elsewhere
    /// (a merged tree's encoding of a leaf, docs/search.md 3.16).
    pub fn set_sealed(&mut self, seg: &[u16], slot: &[u32], val: &[f32]) {
        self.seg.clear();
        self.seg.extend_from_slice(seg);
        self.slot.clear();
        self.slot.extend_from_slice(slot);
        self.val.clear();
        self.val.extend_from_slice(val);
    }

    /// A copy of the (sealed) tokens as a record's row.
    pub fn to_row(&self) -> TailRow {
        TailRow { seg: self.seg.clone(), slot: self.slot.clone(), val: self.val.clone(), pre: None }
    }
}

/// A sealed row's tail tokens (records, samples): sorted by (seg, slot), each token's floats consecutive in
/// `val` (`width(seg)` each). A record of a game with prefix segments (`SearchGame::PREFIX_SEGS`, docs/az.md 88)
/// holds its prefix-segment tokens in its seat's store instead (`pre`: the first `len[k]` tokens of each of the
/// store's segment lists, after the row's own tokens): `seg` / `slot` / `val` are then the row's other tokens.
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
    /// The full row (`pre` None): its own tokens, then each prefix segment's first `len[k]` store tokens densified
    /// - the row the game wrote, bit for bit.
    pub fn full(&self) -> TailRow {
        let mut out = TailRow { seg: self.seg.clone(), slot: self.slot.clone(), val: self.val.clone(), pre: None };
        if let Some(p) = &self.pre {
            let st = p.store.lock();
            for (k, sg) in st.segs.iter().enumerate() {
                for j in 0..p.len[k] as usize {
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
        out
    }
}

/// One prefix segment's tokens in a store (`PrefixStore`): token j's slot `slot[j]`, its non-zero floats (bits not 0:
/// a -0.0 is kept) at columns `col[nz[j]..nz[j + 1]]` with values `val[..]`.
#[derive(Clone, Debug, Default)]
pub struct StoreSeg {
    pub slot: Vec<u32>,
    pub nz: Vec<u32>,
    pub col: Vec<u16>,
    pub val: Vec<f32>,
}

impl StoreSeg {
    fn new() -> StoreSeg {
        StoreSeg { slot: Vec::new(), nz: vec![0], col: Vec::new(), val: Vec::new() }
    }
    pub fn len(&self) -> usize {
        self.slot.len()
    }
    pub fn is_empty(&self) -> bool {
        self.slot.is_empty()
    }
    /// Append a token (its dense floats).
    fn push(&mut self, slot: u32, v: &[f32]) {
        self.slot.push(slot);
        for (c, &x) in v.iter().enumerate() {
            if x.to_bits() != 0 {
                self.col.push(c as u16);
                self.val.push(x);
            }
        }
        self.nz.push(self.col.len() as u32);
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

/// A seat's prefix tokens of one game (docs/az.md 88): per prefix segment (`SearchGame::PREFIX_SEGS`, in order) the
/// tokens the seat's rows hold, each once, sparse. Append-only: a row references the first `len[k]` tokens of each
/// list, which never change.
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

/// A row's prefix tokens: the first `len[k]` tokens of `store`'s segment list k.
#[derive(Clone, Debug)]
pub struct PrefixRef {
    pub store: SharedStore,
    pub len: Vec<u32>,
}

impl PrefixRef {
    pub fn tokens(&self) -> usize {
        self.len.iter().map(|&n| n as usize).sum()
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
/// its seat's current store - appended where the row holds more of a segment than the store, the row's `pre`
/// referencing them - so a game holds each prefix token once. A row whose tokens are not those of the store
/// (divergence: a token the store holds differs) starts a new store, the seat's current one from then on.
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
        // own floats before i0
        let mut fo = 0usize;
        // (the widths of the own tokens: from the prefix widths' complement - the floats are consecutive, so the
        // own floats are those before the prefix tokens' floats, whose widths we know)
        let pre_floats: usize = t.seg[i0..].iter().map(|&s| self.widths[k_of(s)]).sum();
        assert!(pre_floats <= t.val.len(), "internal: a row's prefix tokens past its floats");
        fo += t.val.len() - pre_floats;
        let kk = self.seg_ids.len();
        let mut cnt = vec![0u32; kk];
        for &s in &t.seg[i0..] {
            cnt[k_of(s)] += 1;
        }
        if self.seats.len() <= seat {
            self.seats.resize(seat + 1, None);
        }
        // does the row agree with the seat's current store (each segment's common part)?
        let agree = match &self.seats[seat] {
            None => false,
            Some(st) => {
                let st = st.lock();
                let (mut ok, mut j, mut f) = (true, i0, fo);
                for k in 0..kk {
                    let sg = &st.segs[k];
                    let m = (cnt[k] as usize).min(sg.len());
                    for q in 0..cnt[k] as usize {
                        let w = self.widths[k];
                        if q < m && ok && !sg.same(q, t.slot[j], &t.val[f..f + w]) {
                            ok = false;
                        }
                        j += 1;
                        f += w;
                    }
                }
                ok
            }
        };
        if !agree {
            let segs = (0..kk).map(|_| StoreSeg::new()).collect();
            self.seats[seat] = Some(SharedStore::new(PrefixStore { seg_ids: self.seg_ids.clone(), widths: self.widths.clone(), segs }));
        }
        let store = self.seats[seat].clone().unwrap();
        {
            let mut st = store.lock();
            let (mut j, mut f) = (i0, fo);
            for k in 0..kk {
                let w = self.widths[k];
                let have = st.segs[k].len();
                for q in 0..cnt[k] as usize {
                    if q >= have {
                        st.segs[k].push(t.slot[j], &t.val[f..f + w]);
                    }
                    j += 1;
                    f += w;
                }
            }
        }
        t.seg.truncate(i0);
        t.slot.truncate(i0);
        t.val.truncate(fo);
        t.pre = Some(PrefixRef { store, len: cnt });
        t
    }
}

/// The stores of `rows` (records' tails, in order) as arrays local to them (docs/az.md 88): the stores in the order of
/// their first row, each segment list cut to the most any of these rows takes. -> (p_store [rows], p_len [rows * K],
/// ps_off [S * K + 1], ps_slot, ps_nz [NS + 1], ps_col, ps_val) with `conv` applied to each value (a value whose
/// converted bits are 0 dropped: `conv` = identity for float32 samples, the float16 cast for shards).
pub struct PrefixArrays<V> {
    pub store: Vec<i32>,
    pub len: Vec<u32>,
    pub off: Vec<i64>,
    pub slot: Vec<u32>,
    pub nz: Vec<i64>,
    pub col: Vec<u16>,
    pub val: Vec<V>,
}

pub fn prefix_arrays<'a, V, I, F, Z>(rows: I, k: usize, conv: F, zero: Z) -> PrefixArrays<V>
where
    I: IntoIterator<Item = &'a TailRow>,
    F: Fn(f32) -> V,
    Z: Fn(&V) -> bool,
{
    let mut out = PrefixArrays { store: Vec::new(), len: Vec::new(), off: vec![0], slot: Vec::new(), nz: vec![0], col: Vec::new(), val: Vec::new() };
    let mut ids: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    let mut stores: Vec<(SharedStore, Vec<u32>)> = Vec::new();
    for t in rows {
        match &t.pre {
            None => {
                out.store.push(-1);
                out.len.extend(std::iter::repeat(0).take(k));
            }
            Some(p) => {
                assert_eq!(p.len.len(), k, "internal: a row's prefix of {} segments, the arrays' {k}", p.len.len());
                let s = *ids.entry(p.store.id()).or_insert_with(|| {
                    stores.push((p.store.clone(), vec![0; k]));
                    stores.len() - 1
                });
                for (m, &n) in stores[s].1.iter_mut().zip(&p.len) {
                    *m = (*m).max(n);
                }
                out.store.push(s as i32);
                out.len.extend_from_slice(&p.len);
            }
        }
    }
    for (st, lens) in &stores {
        let st = st.lock();
        for (kk, &n) in lens.iter().enumerate() {
            let sg = &st.segs[kk];
            for j in 0..n as usize {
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
            out.off.push(out.slot.len() as i64);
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
    for (k, &(opt, tok)) in ov.iter().enumerate() {
        assert!(k < 1 << 29, "tail_mix: {} overrides", ov.len());
        mix(a, b, TAIL_OVERRIDE | ((k as u64) << 32) | opt as u64, tok as u64);
    }
    mix(a, b, TAIL_COUNTS, ((seg.len() as u64) << 32) | ov.len() as u64);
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

    #[test]
    fn tail_mix_empty_is_a_no_op() {
        let (mut a, mut b) = (1u64, 2u64);
        tail_mix(&mut a, &mut b, &[], &[], &[], &[]);
        assert_eq!((a, b), (1, 2));
    }
}
