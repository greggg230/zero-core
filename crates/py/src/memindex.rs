//! The driver's index of memory tokens (docs/az.md 88.9): the batches of a memory network's evaluator carry each memory
//! token as an entry id, not as its floats.
//!
//! A memory token's keys / values are a function of its content alone, and the leaves of a search share nearly all of
//! them; `zero.memkv.MemoryKVCache` found the shared ones by hashing and comparing every token's dense floats in Python
//! on every batch (~100k tokens of ~400 floats a self-play batch of eoe4: the run's local self-play spent 83% of its time
//! there). This index does that work where the tokens are still sparse (`Batch::ts_*`): a token's content is its
//! segment, slot and non-zero floats by column (the farm worker's `memcache` words), compared in full on every hit (a
//! hash collision never gives another token's entry). The evaluator keeps a pool of keys / values by entry id.
//!
//! * Per batch: each row's memory token ids (`m_off`, `m_ent`); the tokens the evaluator does not hold yet once each,
//!   dense and grouped by segment (`mn_ent`, `mn_seg`, `mn_slot`, `mn_val`); the trunk's tail tokens (every tail token
//!   that is not memory) dense as before (`t_*`); the index's `epoch`.
//! * An entry is **pending** from the batch that first carries it until the evaluator `commit`s it (its keys / values
//!   written to the pool). A later batch that meets a pending entry carries its floats again (the same id: the
//!   evaluator writes the same token's row again), so a batch never refers to a row nobody has written.
//! * Bounded: past the budget (bytes: the entries' words and a pool row each) the index starts a new epoch before the
//!   batch (every token new again); `clear` (new weights) does the same. The evaluator makes a new pool for a new epoch
//!   and refuses a batch of an older one.
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Default)]
struct IdHasher(u64);

impl Hasher for IdHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!("IdHasher hashes u64 only")
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = x;
    }
}

type IdMap = HashMap<u64, u32, BuildHasherDefault<IdHasher>>;

const NONE: u32 = u32::MAX;

fn mix(h: u64, w: u32) -> u64 {
    (h ^ w as u64).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(23)
}

fn fmix(mut h: u64) -> u64 {
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    h ^ (h >> 33)
}

fn hash_words(w: &[u32]) -> u64 {
    fmix(w.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| mix(h, x)))
}

/// One tail token's floats: its non-zeros (columns ascending, non-zero by their bits) or its dense slice.
#[derive(Clone, Copy)]
pub enum Tok<'a> {
    Sparse(&'a [u16], &'a [f32]),
    Dense(&'a [f32]),
}

impl Tok<'_> {
    /// The content words [seg, slot, (column, bits) of each non-zero float] (the same for a token's sparse and dense
    /// forms: a 0.0 is no word, a -0.0 is one).
    fn words(&self, seg: u16, slot: u32, out: &mut Vec<u32>) {
        out.push(seg as u32);
        out.push(slot);
        match *self {
            Tok::Sparse(c, v) => {
                for (&c, &v) in c.iter().zip(v) {
                    out.push(c as u32);
                    out.push(v.to_bits());
                }
            }
            Tok::Dense(v) => {
                for (i, x) in v.iter().enumerate() {
                    let b = x.to_bits();
                    if b != 0 {
                        out.push(i as u32);
                        out.push(b);
                    }
                }
            }
        }
    }

    /// Its `width` floats appended to `out` (zeros past a dense slice's end).
    fn dense_into(&self, width: usize, out: &mut Vec<f32>) {
        let o = out.len();
        out.resize(o + width, 0.0);
        match *self {
            Tok::Sparse(c, v) => {
                for (&c, &v) in c.iter().zip(v) {
                    if (c as usize) < width {
                        out[o + c as usize] = v;
                    }
                }
            }
            Tok::Dense(v) => {
                let n = v.len().min(width);
                out[o..o + n].copy_from_slice(&v[..n]);
            }
        }
    }
}

struct Ent {
    w0: u32,
    wn: u32,
    next: u32,
    committed: bool,
    /// The last batch (`Index::stamp`) that carried its floats.
    shipped: u64,
}

static NEXT_IDENT: AtomicU64 = AtomicU64::new(1);

/// The index (module docs). Entry ids start at 1 (0: the pool's null row).
pub struct Index {
    pub ident: u64,
    pub budget: usize,
    pub row_bytes: usize,
    pub epoch: u64,
    map: IdMap,
    ents: Vec<Ent>,
    words: Vec<u32>,
    bytes: usize,
    stamp: u64,
    pub refs: u64,
    pub hits: u64,
    pub new: u64,
    pub reshipped: u64,
    pub resets: u64,
    pub clears: u64,
}

/// A batch's tail through the index (module docs).
#[derive(Default)]
pub struct Indexed {
    pub epoch: u64,
    pub m_off: Vec<i64>,
    pub m_ent: Vec<i64>,
    pub mn_ent: Vec<i64>,
    pub mn_seg: Vec<i64>,
    pub mn_slot: Vec<i64>,
    pub mn_val: Vec<f32>,
    pub t_off: Vec<i64>,
    pub t_seg: Vec<u16>,
    pub t_slot: Vec<u32>,
    pub t_val: Vec<f32>,
}

impl Index {
    /// An index of about `budget` bytes, each entry counting `row_bytes` more (the evaluator's pool row).
    pub fn new(budget: usize, row_bytes: usize) -> Index {
        Index {
            ident: NEXT_IDENT.fetch_add(1, Ordering::Relaxed),
            budget,
            row_bytes,
            epoch: 1,
            map: IdMap::default(),
            ents: Vec::new(),
            words: Vec::new(),
            bytes: 0,
            stamp: 0,
            refs: 0,
            hits: 0,
            new: 0,
            reshipped: 0,
            resets: 0,
            clears: 0,
        }
    }

    fn restart(&mut self) {
        self.map = IdMap::default();
        self.ents = Vec::new();
        self.words = Vec::new();
        self.bytes = 0;
        self.epoch += 1;
    }

    /// Forget every entry (new weights): a new epoch.
    pub fn clear(&mut self) {
        self.restart();
        self.clears += 1;
    }

    pub fn entries(&self) -> usize {
        self.ents.len()
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// The evaluator wrote the rows of entries `ids` (of epoch `epoch`; an older epoch's: nothing to do).
    pub fn commit(&mut self, epoch: u64, ids: &[i64]) -> Result<(), String> {
        if epoch != self.epoch {
            return Ok(());
        }
        for &id in ids {
            let e = self.ents.get_mut((id - 1) as usize).ok_or_else(|| format!("MemIndex.commit: no entry {id} in epoch {epoch}"))?;
            e.committed = true;
        }
        Ok(())
    }

    fn find(&self, h: u64, w: &[u32]) -> Option<usize> {
        let mut e = *self.map.get(&h)?;
        while e != NONE {
            let x = &self.ents[e as usize];
            if &self.words[x.w0 as usize..(x.w0 + x.wn) as usize] == w {
                return Some(e as usize);
            }
            e = x.next;
        }
        None
    }

    fn push(&mut self, h: u64, w: &[u32]) -> usize {
        let e = self.ents.len() as u32;
        let next = self.map.insert(h, e).unwrap_or(NONE);
        self.ents.push(Ent { w0: self.words.len() as u32, wn: w.len() as u32, next, committed: false, shipped: self.stamp });
        self.words.extend_from_slice(w);
        // (the entry, its words, a map slot, the pool's row)
        self.bytes += 24 + 4 * w.len() + 16 + self.row_bytes;
        e as usize
    }

    /// The tail of `b` rows (`t_off` [b + 1], `t_seg`, `t_slot`, token j of row r's floats `tok(r, j)`) through the
    /// index: segments with `is_mem[seg]` are memory, `width(seg)` a segment's floats.
    pub fn index_tail<'a>(&mut self, b: usize, t_off: &[i64], t_seg: &[u16], t_slot: &[u32], tok: impl Fn(usize, usize) -> Tok<'a>, width: impl Fn(u16) -> usize, is_mem: &[bool]) -> Indexed {
        if self.bytes > self.budget {
            self.restart();
            self.resets += 1;
        }
        self.stamp += 1;
        let mem = |s: u16| is_mem.get(s as usize).copied().unwrap_or(false);
        let mut out = Indexed { epoch: self.epoch, ..Default::default() };
        out.m_off.reserve(b + 1);
        out.t_off.reserve(b + 1);
        out.m_off.push(0);
        out.t_off.push(0);
        let mut news: Vec<(u16, u32, i64, usize, usize)> = Vec::new();
        let mut w: Vec<u32> = Vec::with_capacity(1024);
        for r in 0..b {
            for j in t_off[r] as usize..t_off[r + 1] as usize {
                let (seg, slot) = (t_seg[j], t_slot[j]);
                let t = tok(r, j);
                if !mem(seg) {
                    out.t_seg.push(seg);
                    out.t_slot.push(slot);
                    t.dense_into(width(seg), &mut out.t_val);
                    continue;
                }
                w.clear();
                t.words(seg, slot, &mut w);
                let h = hash_words(&w);
                self.refs += 1;
                let e = match self.find(h, &w) {
                    Some(e) => {
                        let x = &mut self.ents[e];
                        if x.committed {
                            self.hits += 1;
                        } else if x.shipped != self.stamp {
                            // (pending since an earlier batch the evaluator has not answered: its floats again)
                            x.shipped = self.stamp;
                            self.reshipped += 1;
                            news.push((seg, slot, e as i64 + 1, r, j));
                        }
                        e
                    }
                    None => {
                        let e = self.push(h, &w);
                        self.new += 1;
                        news.push((seg, slot, e as i64 + 1, r, j));
                        e
                    }
                };
                out.m_ent.push(e as i64 + 1);
            }
            out.m_off.push(out.m_ent.len() as i64);
            out.t_off.push(out.t_seg.len() as i64);
        }
        // the tokens to embed, grouped by segment (each group one [n, width] block of `mn_val`)
        news.sort_by_key(|x| x.0);
        for &(seg, slot, id, r, j) in &news {
            out.mn_ent.push(id);
            out.mn_seg.push(seg as i64);
            out.mn_slot.push(slot as i64);
            tok(r, j).dense_into(width(seg), &mut out.mn_val);
        }
        out
    }
}

