//! A memory network's keys / values cache (zero-core docs/az.md 88; `onnx_export`'s "Memory networks").
//!
//! A memory token's keys / values (`mem_kv(mem_ln(embedding))`) are a function of the token alone - its segment, slot and
//! floats - and the graph of a memory network (metadata `memory` version 2) takes them apart: the tokens it embeds this
//! call (`mn_seg`, `mn_slot_hi`, `mn_slot_lo`, `mn_val` [NN, WM]), the cached rows the batch uses (`mc_kv` [NC, KV]), each
//! row's references into both (`m_off` [B+1], `m_ref` [NM]), and it answers the new tokens' keys / values (`mn_kv`
//! [NN, KV]). Within a search the leaves share nearly all their memory (a seat's history only grows), so a session keeps
//! a cache of those rows keyed by the token's content and the graph embeds only the tokens it has not seen.
//!
//! * **Exact**: a token's key is its segment, its slot and its floats' bits (the non-zero ones, by column); a hit compares
//!   that whole content with the entry's, so a hash collision never returns another token's row. A cached row is the
//!   graph's own answer for that token (float rounding of whichever call embedded it).
//! * Each piece's memory tokens are taken out of the tail (`t_*` keeps the trunk's) and looked up as they come: a hit's
//!   row is appended to `mc_kv` for that reference (a token in several rows: its row several times, the same floats -
//!   no per-token dedup map on the hot path); the misses are deduplicated by content (`mn_*`, each new token once).
//!   A sparse token (`Batch::ts_*`, docs/az.md 88.6) gives its words from its non-zeros, without a scan.
//! * The R5 checks the graph cannot make (a row's references are a set): a row whose memory tokens are not after its trunk
//!   tail tokens or not strictly ascending by (segment, slot) gets a reference of -1, which the graph refuses on that row.
//! * Bounded by bytes (`ZERO_WORKER_MEM_CACHE_MB`, default [`DEFAULT_MB`]; 0 turns the cache off: every token new, none
//!   deduplicated): two generations, each up to half the budget; a hit in the old one is copied to the current one, and
//!   when the current one is full the old one is dropped. An eviction only costs a recompute.
//! * [`counters`]: the process's lookups, hits, new tokens, evictions (the job's stats `mem_cache`).

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{json, Value};
use zero_search::driver::Batch;

/// The environment variable that sets a session's cache budget in MB (0: no cache).
pub const ENV_MB: &str = "ZERO_WORKER_MEM_CACHE_MB";
/// The default budget (MB) of a session's cache.
pub const DEFAULT_MB: usize = 256;
/// The memory interface this worker feeds (metadata `memory` `version`).
pub const VERSION: i64 = 2;

/// A memory graph's interface (metadata `memory` {"segments", "dim", "heads", "version": 2, "width", "kv"}).
#[derive(Clone, Debug)]
pub struct MemSpec {
    /// The memory segments.
    pub segs: Vec<i32>,
    /// `mn_val`'s width (the widest memory segment's).
    pub width: usize,
    /// A key / value row's floats (2 dm).
    pub kv: usize,
    /// Per segment index: a memory segment.
    is_mem: Vec<bool>,
}

impl MemSpec {
    /// The graph's memory interface (None: a network without memory); refused for a memory graph of another interface
    /// version (one that takes the memory tokens in the tail: re-export it).
    pub fn of(meta: &[(String, String)], path: &Path) -> Result<Option<MemSpec>, String> {
        let Some(raw) = meta.iter().find(|e| e.0 == "memory").map(|e| e.1.as_str()) else {
            return Ok(None);
        };
        let v: Value = serde_json::from_str(raw).map_err(|e| format!("{}: metadata memory: {e}", path.display()))?;
        let ver = v.get("version").and_then(|x| x.as_i64());
        if ver != Some(VERSION) {
            return Err(format!("{}: a memory graph of interface version {ver:?}: this worker feeds version {VERSION} (memory tokens apart from the tail, zero-core docs/az.md 88): re-export it", path.display()));
        }
        let segs: Vec<i32> = v.get("segments").and_then(|s| s.as_array()).ok_or_else(|| format!("{}: metadata memory without segments", path.display()))?.iter().map(|s| s.as_i64().map(|x| x as i32).ok_or_else(|| format!("{}: metadata memory segment {s}", path.display()))).collect::<Result<_, _>>()?;
        let num = |k: &str| v.get(k).and_then(|x| x.as_u64()).filter(|&x| x > 0).map(|x| x as usize).ok_or_else(|| format!("{}: metadata memory without {k}", path.display()));
        let (width, kv) = (num("width")?, num("kv")?);
        if segs.is_empty() || segs.iter().any(|&s| !(0..1 << 15).contains(&s)) {
            return Err(format!("{}: metadata memory segments {segs:?}", path.display()));
        }
        Ok(Some(MemSpec::new(segs, width, kv)))
    }

    pub fn new(segs: Vec<i32>, width: usize, kv: usize) -> MemSpec {
        let mut is_mem = vec![false; segs.iter().map(|&s| s as usize + 1).max().unwrap_or(0)];
        for &s in &segs {
            is_mem[s as usize] = true;
        }
        MemSpec { segs, width, kv, is_mem }
    }

    /// Segment `seg` is a memory segment.
    pub fn is_mem(&self, seg: u16) -> bool {
        self.is_mem.get(seg as usize).copied().unwrap_or(false)
    }

    /// Per segment index (up to `n`): a memory segment (`session::varlen_piece_with`'s tokens to leave out).
    pub fn mask(&self, n: usize) -> Vec<bool> {
        (0..n.max(self.is_mem.len())).map(|s| self.is_mem.get(s).copied().unwrap_or(false)).collect()
    }
}

/// The process's cache counters (every session's).
pub struct Counters {
    /// Memory token references fed (every row's).
    pub refs: AtomicU64,
    /// Tokens looked up in the cache (a piece's new tokens once).
    pub lookups: AtomicU64,
    /// Of them, found in a cache.
    pub hits: AtomicU64,
    /// Rows dropped with an old generation.
    pub evicted: AtomicU64,
    /// Bytes held at the last insert (the last session's).
    pub bytes: AtomicU64,
    /// Time building the memory inputs and caching the new tokens' keys / values (ns; the graph's run aside).
    pub ns: AtomicU64,
}

static COUNTERS: Counters = Counters { refs: AtomicU64::new(0), lookups: AtomicU64::new(0), hits: AtomicU64::new(0), evicted: AtomicU64::new(0), bytes: AtomicU64::new(0), ns: AtomicU64::new(0) };

/// The process's counters.
pub fn counters() -> &'static Counters {
    &COUNTERS
}

/// The counters as the job's stats show them (`mem_cache`), None before any memory token.
pub fn stats() -> Option<Value> {
    let c = counters();
    let (refs, look, hits) = (c.refs.load(Ordering::Relaxed), c.lookups.load(Ordering::Relaxed), c.hits.load(Ordering::Relaxed));
    if refs == 0 {
        return None;
    }
    Some(json!({
        "refs": refs, "distinct": look, "hits": hits, "new": look - hits,
        "hit_rate": if look > 0 { ((hits as f64 / look as f64) * 1e4).round() / 1e4 } else { 0.0 },
        "embedded_per_ref": ((((look - hits) as f64) / refs as f64) * 1e4).round() / 1e4,
        "evicted": c.evicted.load(Ordering::Relaxed), "mb": c.bytes.load(Ordering::Relaxed) >> 20,
        "feed_ms": c.ns.load(Ordering::Relaxed) / 1_000_000,
    }))
}

/// A u64 hash passed through (the keys are hashes already).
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

/// A token's content as words appended to `out`: [seg, slot, (column, bits) of each non-zero float...] (the floats
/// scanned 8 at a time: a token's floats are mostly 0).
fn words_of(seg: u16, slot: u32, vals: &[f32], out: &mut Vec<u32>) {
    out.push(seg as u32);
    out.push(slot);
    let mut c0 = 0usize;
    for ch in vals.chunks(8) {
        if ch.iter().fold(0u32, |a, v| a | v.to_bits()) != 0 {
            for (i, v) in ch.iter().enumerate() {
                let b = v.to_bits();
                if b != 0 {
                    out.push((c0 + i) as u32);
                    out.push(b);
                }
            }
        }
        c0 += ch.len();
    }
}

/// `words_of` of a token given by its non-zero floats (`Batch::ts_*`: columns ascending, bits not 0): the same words.
fn words_of_sparse(seg: u16, slot: u32, cols: &[u16], vals: &[f32], out: &mut Vec<u32>) {
    out.reserve(2 + 2 * cols.len());
    out.push(seg as u32);
    out.push(slot);
    for (&c, &v) in cols.iter().zip(vals) {
        out.push(c as u32);
        out.push(v.to_bits());
    }
}

/// A token's content hash (of its `words_of`).
fn hash_words(w: &[u32]) -> u64 {
    fmix(w.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| mix(h, x)))
}

#[derive(Default)]
struct Gen {
    map: IdMap,
    /// Per entry: its words' start and length, the next entry of its hash.
    ents: Vec<(u32, u32, u32)>,
    words: Vec<u32>,
    kv: Vec<f32>,
    bytes: usize,
}

impl Gen {
    fn find(&self, h: u64, words: &[u32]) -> Option<usize> {
        let mut e = *self.map.get(&h)?;
        while e != NONE {
            let (w0, wn, next) = self.ents[e as usize];
            if &self.words[w0 as usize..(w0 + wn) as usize] == words {
                return Some(e as usize);
            }
            e = next;
        }
        None
    }

    fn push(&mut self, h: u64, words: &[u32], kv: &[f32]) -> usize {
        let e = self.ents.len() as u32;
        let next = self.map.insert(h, e).unwrap_or(NONE);
        self.ents.push((self.words.len() as u32, words.len() as u32, next));
        self.words.extend_from_slice(words);
        self.kv.extend_from_slice(kv);
        // (the entry, its words and floats, a map slot)
        self.bytes += 12 + 4 * words.len() + 4 * kv.len() + 16;
        e as usize
    }
}

/// A session's cache (the module docs).
pub struct MemCache {
    kv: usize,
    budget: usize,
    cur: Gen,
    old: Gen,
}

/// One piece's memory inputs (the graph's `mn_*`, `mc_kv`, `m_off`, `m_ref`) and the new tokens to cache.
#[derive(Clone, Debug, Default)]
pub struct MemFeeds {
    pub mn_seg: Vec<i32>,
    pub mn_slot_hi: Vec<i32>,
    pub mn_slot_lo: Vec<i32>,
    /// [NN, width]: each token's floats, zeros past its segment's width.
    pub mn_val: Vec<f32>,
    /// [NC, kv].
    pub mc_kv: Vec<f32>,
    pub m_off: Vec<i64>,
    pub m_ref: Vec<i64>,
    /// Per new token: its hash and its words' range in `words` (to cache its `mn_kv` row); empty without a cache.
    pending: Vec<(u64, u32, u32)>,
    words: Vec<u32>,
}

impl MemFeeds {
    pub fn nn(&self) -> usize {
        self.mn_seg.len()
    }
    /// The most references of a row.
    pub fn max_row(&self) -> usize {
        self.m_off.windows(2).map(|w| (w[1] - w[0]) as usize).max().unwrap_or(0)
    }
}

impl MemCache {
    /// A cache of rows of `kv` floats holding about `budget` bytes (0: none).
    pub fn new(kv: usize, budget: usize) -> MemCache {
        MemCache { kv, budget, cur: Gen::default(), old: Gen::default() }
    }

    /// A cache with the budget of `ZERO_WORKER_MEM_CACHE_MB` (default [`DEFAULT_MB`]).
    pub fn from_env(kv: usize) -> MemCache {
        let mb = std::env::var(ENV_MB).ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(DEFAULT_MB);
        MemCache::new(kv, mb << 20)
    }

    pub fn enabled(&self) -> bool {
        self.budget > 0
    }

    /// The bytes held.
    pub fn bytes(&self) -> usize {
        self.cur.bytes + self.old.bytes
    }

    /// Drop every row.
    pub fn clear(&mut self) {
        self.cur = Gen::default();
        self.old = Gen::default();
    }

    /// The token's cached row appended to `out`, if it has one.
    fn lookup_into(&mut self, h: u64, words: &[u32], out: &mut Vec<f32>) -> bool {
        let kv = self.kv;
        if let Some(e) = self.cur.find(h, words) {
            out.extend_from_slice(&self.cur.kv[e * kv..(e + 1) * kv]);
            return true;
        }
        let Some(e) = self.old.find(h, words) else {
            return false;
        };
        out.extend_from_slice(&self.old.kv[e * kv..(e + 1) * kv]);
        // (a hit in the old generation lives on in the current one)
        let row: Vec<f32> = self.old.kv[e * kv..(e + 1) * kv].to_vec();
        self.cur.push(h, words, &row);
        self.roll();
        true
    }

    /// A full current generation becomes the old one (the old one dropped).
    fn roll(&mut self) {
        if self.cur.bytes > self.budget / 2 {
            counters().evicted.fetch_add(self.old.ents.len() as u64, Ordering::Relaxed);
            self.old = std::mem::take(&mut self.cur);
        }
    }

    /// The memory inputs of rows `idx` of `b` (the module docs): `voff` each tail token's first float in `b.t_val` (a
    /// sparse token's floats are its non-zeros, `Batch::ts_*`: read as they are, no scan), `spec` the graph's.
    pub fn feeds(&mut self, spec: &MemSpec, b: &Batch, voff: &[usize], idx: &[usize]) -> MemFeeds {
        let wm = spec.width;
        let on = self.enabled();
        let mut f = MemFeeds { m_off: Vec::with_capacity(idx.len() + 1), ..Default::default() };
        f.m_off.push(0);
        let tails = !b.t_off.is_empty();
        let kv = self.kv;
        // each memory token looked up in the cache as it comes (a hit: its row appended to `mc_kv`, once per reference -
        // the same floats however often a piece holds it); the misses deduplicated by content within the piece (`uniq`)
        // and embedded once each. `rows`: per reference a cached row (>= 0), a new token n (-2 - n), or a row's R5 mark
        // (-1).
        let mut uniq: IdMap = IdMap::default();
        // (per new token: its place in the batch, the next new token of its hash, its words' range in `uw`, its sparse
        // index (`Batch::ts_*`) or None)
        let mut utok: Vec<(usize, u32, u32, u32, Option<usize>)> = Vec::new();
        let mut uw: Vec<u32> = Vec::new();
        let mut rows: Vec<i64> = Vec::new();
        let mut row_off: Vec<usize> = vec![0];
        let (mut refs, mut looked, mut hits) = (0u64, 0u64, 0u64);
        for &r in idx {
            let mut bad = false;
            let mut last: Option<(u16, u32)> = None;
            let start = rows.len();
            if tails {
                for j in b.t_off[r] as usize..b.t_off[r + 1] as usize {
                    let (seg, slot) = (b.t_seg[j], b.t_slot[j]);
                    if !spec.is_mem(seg) {
                        bad |= last.is_some();
                        continue;
                    }
                    if last.is_some_and(|l| l >= (seg, slot)) {
                        bad = true;
                    }
                    last = Some((seg, slot));
                    let sp = b.sparse_tok(r, j);
                    if !on {
                        utok.push((j, NONE, 0, 0, sp));
                        rows.push(-2 - (utok.len() - 1) as i64);
                        continue;
                    }
                    let w0 = uw.len();
                    match sp {
                        Some(k) => {
                            let (c, v) = b.sparse_nz(k);
                            words_of_sparse(seg, slot, c, v, &mut uw);
                        }
                        None => words_of(seg, slot, &b.t_val[voff[j]..voff[j + 1]], &mut uw),
                    }
                    let h = hash_words(&uw[w0..]);
                    // (a new token of the piece already: the same reference, not looked up again)
                    let mut e = uniq.get(&h).copied().unwrap_or(NONE);
                    while e != NONE {
                        let (_, next, a, n, _) = utok[e as usize];
                        if uw[a as usize..(a + n) as usize] == uw[w0..] {
                            break;
                        }
                        e = next;
                    }
                    if e != NONE {
                        uw.truncate(w0);
                        rows.push(-2 - e as i64);
                        continue;
                    }
                    looked += 1;
                    let at = (f.mc_kv.len() / kv) as i64;
                    if self.lookup_into(h, &uw[w0..], &mut f.mc_kv) {
                        hits += 1;
                        uw.truncate(w0);
                        rows.push(at);
                        continue;
                    }
                    let e = utok.len() as u32;
                    let next = uniq.insert(h, e).unwrap_or(NONE);
                    utok.push((j, next, w0 as u32, (uw.len() - w0) as u32, sp));
                    f.pending.push((h, w0 as u32, (uw.len() - w0) as u32));
                    rows.push(-2 - e as i64);
                }
            }
            if bad {
                rows.insert(start, -1);
            }
            refs += (rows.len() - start) as u64;
            row_off.push(rows.len());
        }
        // the new tokens' inputs
        for &(j, _, _, _, sp) in &utok {
            let (seg, slot) = (b.t_seg[j], b.t_slot[j]);
            f.mn_seg.push(seg as i32);
            f.mn_slot_hi.push((slot >> 16) as i32);
            f.mn_slot_lo.push((slot & 0xffff) as i32);
            let n0 = f.mn_val.len();
            f.mn_val.resize(n0 + wm, 0.0);
            match sp {
                Some(k) => {
                    let (c, v) = b.sparse_nz(k);
                    for (&c, &x) in c.iter().zip(v) {
                        if (c as usize) < wm {
                            f.mn_val[n0 + c as usize] = x;
                        }
                    }
                }
                None => {
                    let vals = &b.t_val[voff[j]..voff[j + 1]];
                    let w = vals.len().min(wm);
                    f.mn_val[n0..n0 + w].copy_from_slice(&vals[..w]);
                }
            }
        }
        if on {
            // (the new tokens' words, kept until `insert`)
            f.words = uw;
        }
        let nc = (f.mc_kv.len() / kv) as i64;
        f.m_ref.reserve(rows.len());
        for k in 0..idx.len() {
            for &u in &rows[row_off[k]..row_off[k + 1]] {
                f.m_ref.push(match u {
                    -1 => -1,
                    u if u >= 0 => u,
                    u => nc + (-2 - u),
                });
            }
            f.m_off.push(f.m_ref.len() as i64);
        }
        let c = counters();
        c.refs.fetch_add(refs, Ordering::Relaxed);
        c.lookups.fetch_add(if on { looked } else { utok.len() as u64 }, Ordering::Relaxed);
        c.hits.fetch_add(hits, Ordering::Relaxed);
        f
    }

    /// The graph's `mn_kv` ([NN, kv]) for feeds `f`: the new tokens cached.
    pub fn insert(&mut self, f: &MemFeeds, mn_kv: &[f32]) -> Result<(), String> {
        if !self.enabled() {
            return Ok(());
        }
        let kv = self.kv;
        if mn_kv.len() != f.pending.len() * kv {
            return Err(format!("output mn_kv: {} floats for {} new memory tokens of {kv}", mn_kv.len(), f.pending.len()));
        }
        for (n, &(h, w0, wn)) in f.pending.iter().enumerate() {
            self.cur.push(h, &f.words[w0 as usize..(w0 + wn) as usize], &mn_kv[n * kv..(n + 1) * kv]);
            self.roll();
        }
        counters().bytes.store(self.bytes() as u64, Ordering::Relaxed);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn content_words_match_only_the_same_token() {
        let v = [0.0f32, 1.5, 0.0, -0.0, 2.0];
        let mut w = Vec::new();
        words_of(3, 70_000, &v, &mut w);
        assert_eq!(w, vec![3, 70_000, 1, 1.5f32.to_bits(), 3, (-0.0f32).to_bits(), 4, 2.0f32.to_bits()]);
        // (the same content whatever the floats' length past the last non-zero; any other bit, column, slot or
        // segment another)
        let ws = |seg: u16, slot: u32, v: &[f32]| {
            let mut o = Vec::new();
            words_of(seg, slot, v, &mut o);
            o
        };
        assert_eq!(ws(3, 70_000, &[0.0, 1.5, 0.0, -0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0]), w);
        for other in [ws(3, 70_001, &v), ws(2, 70_000, &v), ws(3, 70_000, &[0.0, 1.5, 0.0, 0.0, 2.0]), ws(3, 70_000, &[0.0, 1.5, 0.0, -0.0, 2.0, 1.0])] {
            assert_ne!(other, w);
            assert_ne!(hash_words(&other), hash_words(&w));
        }
        // (a non-zero past the first chunk of 8)
        let mut long = vec![0.0f32; 20];
        long[17] = 3.0;
        assert_eq!(ws(1, 2, &long), vec![1, 2, 17, 3.0f32.to_bits()]);
    }
}
