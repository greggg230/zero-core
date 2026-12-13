//! Sample shards in zero-core's format (`python/zero/data.py`: `write_shard`, `ShardWriter`), so the
//! trainer's arrival check, non-finite guard and window take them as a remote worker's: a zip of `.npy`
//! members (deflate, zlib level 1 as remote shards), in data.py's order -
//! `meta` (0-d unicode: the JSON meta), then the features (`shard_sparse` 1: `x_ptr` int64 [N+1],
//! `x_idx` uint16 (int32 past 65,536 columns), `x_val` float16 - the non-zeros of each row's float16
//! cast, a -0.0 kept; 0: `x` float16 [N, F]), `player` int8, `n_players` int8, `opt_off` int32 [N+1],
//! `opt_action` in the narrowest of int8 / int16 / int32 / int64, `pi` float16, `z` / `q` / `sc`
//! float16 [N, P] (P = the most players in the shard), `net` int32, and `aux` float16 [N, W] when the
//! samples carry auxiliary targets. Meta: the writer's keys + `rows` (+ `x_version` 1, `x_cols`,
//! `x_nnz` for sparse). Float16 casts round to nearest even, as numpy's `astype(np.float16)`.
//!
//! A `ShardWriter` takes finished games' samples in order and writes a shard once it holds at least
//! `rows` samples (whole games), and the rest at `close` - data.py's cut points. A shard with a NaN /
//! inf after the casts is written as `<name>.bad.npz` and refused (`NonFinite`, as `write_shard`).
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use flate2::write::DeflateEncoder;
use flate2::Compression;
use half::f16;
use serde_json::{Map, Value};
use zero_search::driver::Record;
use zero_search::MAX_SEATS;

/// A numpy array to store: dtype descr, shape, little-endian bytes.
pub struct Npy {
    pub descr: String,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

fn shape_text(s: &[usize]) -> String {
    match s.len() {
        0 => "()".into(),
        1 => format!("({},)", s[0]),
        _ => format!("({})", s.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ")),
    }
}

impl Npy {
    /// The `.npy` bytes (format 1.0, the header padded to 64 bytes, as numpy writes).
    pub fn bytes(&self) -> Vec<u8> {
        let mut h = format!("{{'descr': '{}', 'fortran_order': False, 'shape': {}, }}", self.descr, shape_text(&self.shape));
        let total = 10 + h.len() + 1;
        h.push_str(&" ".repeat((64 - total % 64) % 64));
        h.push('\n');
        let mut out = Vec::with_capacity(10 + h.len() + self.data.len());
        out.extend_from_slice(b"\x93NUMPY\x01\x00");
        out.extend_from_slice(&(h.len() as u16).to_le_bytes());
        out.extend_from_slice(h.as_bytes());
        out.extend_from_slice(&self.data);
        out
    }

    pub fn f16(v: &[f16], shape: Vec<usize>) -> Npy {
        Npy { descr: "<f2".into(), shape, data: v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect() }
    }
    pub fn u8(v: &[u8], shape: Vec<usize>) -> Npy {
        Npy { descr: "|u1".into(), shape, data: v.to_vec() }
    }
    pub fn u64(v: &[u64], shape: Vec<usize>) -> Npy {
        Npy { descr: "<u8".into(), shape, data: v.iter().flat_map(|x| x.to_le_bytes()).collect() }
    }
    pub fn i8(v: &[i8], shape: Vec<usize>) -> Npy {
        Npy { descr: "|i1".into(), shape, data: v.iter().map(|x| *x as u8).collect() }
    }
    pub fn i16(v: &[i16], shape: Vec<usize>) -> Npy {
        Npy { descr: "<i2".into(), shape, data: v.iter().flat_map(|x| x.to_le_bytes()).collect() }
    }
    pub fn u16(v: &[u16], shape: Vec<usize>) -> Npy {
        Npy { descr: "<u2".into(), shape, data: v.iter().flat_map(|x| x.to_le_bytes()).collect() }
    }
    pub fn u32(v: &[u32], shape: Vec<usize>) -> Npy {
        Npy { descr: "<u4".into(), shape, data: v.iter().flat_map(|x| x.to_le_bytes()).collect() }
    }
    pub fn i32(v: &[i32], shape: Vec<usize>) -> Npy {
        Npy { descr: "<i4".into(), shape, data: v.iter().flat_map(|x| x.to_le_bytes()).collect() }
    }
    pub fn i64(v: &[i64], shape: Vec<usize>) -> Npy {
        Npy { descr: "<i8".into(), shape, data: v.iter().flat_map(|x| x.to_le_bytes()).collect() }
    }
    /// `np.array(s)`: a 0-d unicode array (UTF-32).
    pub fn unicode(s: &str) -> Npy {
        let n = s.chars().count();
        Npy { descr: format!("<U{}", n.max(1)), shape: vec![], data: if n == 0 { vec![0; 4] } else { s.chars().flat_map(|c| (c as u32).to_le_bytes()).collect() } }
    }
}

/// `_narrow_int`: the narrowest of int8 / int16 / int32 / int64 holding every value (empty: int8).
fn narrow(v: &[i64], shape: Vec<usize>) -> Npy {
    let (lo, hi) = (v.iter().copied().min().unwrap_or(0), v.iter().copied().max().unwrap_or(0));
    if lo >= i8::MIN as i64 && hi <= i8::MAX as i64 {
        Npy::i8(&v.iter().map(|&x| x as i8).collect::<Vec<_>>(), shape)
    } else if lo >= i16::MIN as i64 && hi <= i16::MAX as i64 {
        Npy::i16(&v.iter().map(|&x| x as i16).collect::<Vec<_>>(), shape)
    } else if lo >= i32::MIN as i64 && hi <= i32::MAX as i64 {
        Npy::i32(&v.iter().map(|&x| x as i32).collect::<Vec<_>>(), shape)
    } else {
        Npy::i64(v, shape)
    }
}

/// `rows.narrow_uint`: the narrowest of uint8 / uint16 / uint32 / uint64 holding every value (empty: uint8).
pub fn narrow_u(v: &[u64], shape: Vec<usize>) -> Npy {
    let hi = v.iter().copied().max().unwrap_or(0);
    if hi <= u8::MAX as u64 {
        Npy::u8(&v.iter().map(|&x| x as u8).collect::<Vec<_>>(), shape)
    } else if hi <= u16::MAX as u64 {
        Npy::u16(&v.iter().map(|&x| x as u16).collect::<Vec<_>>(), shape)
    } else if hi <= u32::MAX as u64 {
        Npy::u32(&v.iter().map(|&x| x as u32).collect::<Vec<_>>(), shape)
    } else {
        Npy::u64(v, shape)
    }
}

/// Sparse float16 tokens as format v3 stores them (`rows.pack_floats`, docs/az.md 88): per token `n1` its floats that
/// are exactly 1.0 (no value stored) and `n2` the others, `col` the columns - each token's ones, then its others, each
/// part ascending - as deltas in bytes (a part's first column, then each column minus the one before; a delta d is
/// d / 255 bytes 255 and then d % 255), `val` the others' values.
#[derive(Default)]
pub struct PackedFloats {
    pub n1: Vec<u64>,
    pub n2: Vec<u64>,
    pub col: Vec<u8>,
    pub val: Vec<f16>,
}

const F16_ONE: u16 = 0x3C00;

impl PackedFloats {
    fn put(&mut self, d: u32) {
        for _ in 0..d / 255 {
            self.col.push(255);
        }
        self.col.push((d % 255) as u8);
    }
    /// A token's non-zero floats (column, value), columns ascending.
    pub fn push(&mut self, ents: &[(u16, f16)]) {
        let (mut a, mut b) = (0u64, 0u64);
        let mut prev: Option<u16> = None;
        for &(c, v) in ents {
            if v.to_bits() == F16_ONE {
                self.put((c - prev.unwrap_or(0)) as u32);
                prev = Some(c);
                a += 1;
            }
        }
        prev = None;
        for &(c, v) in ents {
            if v.to_bits() != F16_ONE {
                self.put((c - prev.unwrap_or(0)) as u32);
                prev = Some(c);
                self.val.push(v);
                b += 1;
            }
        }
        self.n1.push(a);
        self.n2.push(b);
    }
    /// The inverse of `push` for every token: (nz offsets [T + 1], col, value) - each token's ones then others.
    pub fn unpack(n1: &[u64], n2: &[u64], col: &[u8], val: &[f16]) -> Result<(Vec<usize>, Vec<u16>, Vec<f16>), String> {
        let (mut nz, mut cs, mut vs) = (vec![0usize], Vec::new(), Vec::new());
        let (mut q, mut v) = (0usize, 0usize);
        for (&a, &b) in n1.iter().zip(n2) {
            for (n, one) in [(a, true), (b, false)] {
                let mut c = 0u32;
                for _ in 0..n {
                    let mut d = 0u32;
                    loop {
                        let x = *col.get(q).ok_or("packed columns: past the end")?;
                        q += 1;
                        d += x as u32;
                        if x < 255 {
                            break;
                        }
                    }
                    c += d;
                    cs.push(u16::try_from(c).map_err(|_| "packed columns: a column past 65535")?);
                    if one {
                        vs.push(f16::from_bits(F16_ONE));
                    } else {
                        vs.push(*val.get(v).ok_or("packed values: past the end")?);
                        v += 1;
                    }
                }
            }
            nz.push(cs.len());
        }
        if q != col.len() || v != val.len() {
            return Err(format!("packed floats: {} of {} column bytes, {v} of {} values used", q, col.len(), val.len()));
        }
        Ok((nz, cs, vs))
    }
}

/// A zip of `members` (deflate at `level`; no zip64: members and the file stay under 4 GiB) at `path`.
pub fn write_npz(path: &Path, members: &[(&str, Npy)], level: u32) -> Result<u64, String> {
    let f = File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    let mut central = Vec::new();
    let mut off: u64 = 0;
    let ioe = |e: std::io::Error| format!("{}: {e}", path.display());
    for (name, a) in members {
        let raw = a.bytes();
        let crc = crc32fast::hash(&raw);
        let mut enc = DeflateEncoder::new(Vec::new(), Compression::new(level));
        enc.write_all(&raw).map_err(ioe)?;
        let comp = enc.finish().map_err(ioe)?;
        let fname = format!("{name}.npy");
        if raw.len() as u64 >= u32::MAX as u64 || comp.len() as u64 >= u32::MAX as u64 || off >= u32::MAX as u64 {
            return Err(format!("{}: member {fname} over 4 GiB (zip64 not written)", path.display()));
        }
        let mut lh = Vec::new();
        lh.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        lh.extend_from_slice(&20u16.to_le_bytes()); // version needed
        lh.extend_from_slice(&0u16.to_le_bytes()); // flags
        lh.extend_from_slice(&8u16.to_le_bytes()); // deflate
        lh.extend_from_slice(&0u16.to_le_bytes()); // time
        lh.extend_from_slice(&0x21u16.to_le_bytes()); // date 1980-01-01
        lh.extend_from_slice(&crc.to_le_bytes());
        lh.extend_from_slice(&(comp.len() as u32).to_le_bytes());
        lh.extend_from_slice(&(raw.len() as u32).to_le_bytes());
        lh.extend_from_slice(&(fname.len() as u16).to_le_bytes());
        lh.extend_from_slice(&0u16.to_le_bytes());
        lh.extend_from_slice(fname.as_bytes());
        w.write_all(&lh).map_err(ioe)?;
        w.write_all(&comp).map_err(ioe)?;
        let mut ch = Vec::new();
        ch.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        ch.extend_from_slice(&20u16.to_le_bytes()); // made by
        ch.extend_from_slice(&20u16.to_le_bytes());
        ch.extend_from_slice(&0u16.to_le_bytes());
        ch.extend_from_slice(&8u16.to_le_bytes());
        ch.extend_from_slice(&0u16.to_le_bytes());
        ch.extend_from_slice(&0x21u16.to_le_bytes());
        ch.extend_from_slice(&crc.to_le_bytes());
        ch.extend_from_slice(&(comp.len() as u32).to_le_bytes());
        ch.extend_from_slice(&(raw.len() as u32).to_le_bytes());
        ch.extend_from_slice(&(fname.len() as u16).to_le_bytes());
        ch.extend_from_slice(&[0u8; 8]); // extra len, comment len, disk, internal attrs
        ch.extend_from_slice(&0u32.to_le_bytes()); // external attrs
        ch.extend_from_slice(&(off as u32).to_le_bytes());
        ch.extend_from_slice(fname.as_bytes());
        central.extend_from_slice(&ch);
        off += (lh.len() + comp.len()) as u64;
    }
    let mut end = Vec::new();
    end.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    end.extend_from_slice(&[0u8; 4]);
    end.extend_from_slice(&(members.len() as u16).to_le_bytes());
    end.extend_from_slice(&(members.len() as u16).to_le_bytes());
    end.extend_from_slice(&(central.len() as u32).to_le_bytes());
    end.extend_from_slice(&(off as u32).to_le_bytes());
    end.extend_from_slice(&0u16.to_le_bytes());
    w.write_all(&central).map_err(ioe)?;
    w.write_all(&end).map_err(ioe)?;
    w.flush().map_err(ioe)?;
    Ok(off + central.len() as u64 + end.len() as u64)
}

/// Shard format v2 of a game with variable-length rows (zero-core data.py `rows_meta`, docs/az.md 43.1): its tail
/// segments (segment, name, width, head slots), pointer overrides, row limit; the shard's meta keys `t_segs`,
/// `option_pointers`, `max_row_tokens` and its members `t_ptr` .. `ov_tok`.
#[derive(Clone, Debug)]
pub struct RowsFmt {
    pub tails: Vec<(u16, String, usize, usize)>,
    pub option_pointers: bool,
    pub max_row_tokens: Option<usize>,
    /// The game's prefix segments (docs/az.md 88; empty: none): format v3, the meta's `p_segs` and the members
    /// `p_store` .. `ps_val` after `ov_tok`.
    pub prefix: Vec<u16>,
}

impl RowsFmt {
    /// A game's format v2, None for a game without tail segments or pointer overrides (the format of before).
    pub fn of(info: &zero_search::dynapi::GameInfo) -> Option<RowsFmt> {
        if info.tails.is_empty() && !info.option_pointers {
            return None;
        }
        Some(RowsFmt { tails: info.tails.iter().map(|t| (t.seg, t.name.to_string(), t.width, t.head)).collect(), option_pointers: info.option_pointers, max_row_tokens: info.max_row_tokens, prefix: info.prefix_segs.clone() })
    }
    /// The meta keys of `shard_format(cfg, info)`, in its order.
    pub fn meta(&self) -> Vec<(&'static str, Value)> {
        let mut m = vec![
            ("t_segs", Value::from(self.tails.iter().map(|(s, n, w, h)| serde_json::json!([s, n, w, h])).collect::<Vec<_>>())),
            ("option_pointers", Value::from(self.option_pointers)),
            ("max_row_tokens", self.max_row_tokens.map_or(Value::Null, Value::from)),
        ];
        if !self.prefix.is_empty() {
            m.push(("p_segs", Value::from(self.prefix.clone())));
        }
        m
    }
    /// The shard's `x_version`: 3 with prefix segments (an older reader would drop their tokens), else 2.
    pub fn version(&self) -> u32 {
        if self.prefix.is_empty() {
            2
        } else {
            3
        }
    }
}

/// One finished game's samples.
pub struct GameSamples {
    pub gid: u32,
    pub records: Vec<Record>,
}

/// The shard arrays of `games`' samples (data.py's `compact` / `compact_sparse`; with `v2`, format v2's members
/// after them, `compact_rows`) -> (members without meta, meta additions, non-finite problems). Records with tail
/// tokens or overrides need `v2` (and sparse) - else Err: never dropped in silence (data.py R8).
#[allow(clippy::type_complexity)]
pub fn shard_arrays(games: &[GameSamples], f: usize, sparse: bool, v2: Option<&RowsFmt>) -> Result<(Vec<(&'static str, Npy)>, Map<String, Value>, Vec<String>), String> {
    let recs: Vec<&Record> = games.iter().flat_map(|g| g.records.iter()).collect();
    if v2.is_some() && !sparse {
        return Err("tail tokens / pointer overrides need a sparse shard (shard_sparse 1; zero-core docs/az.md 43.1, R8)".into());
    }
    if v2.is_none() && recs.iter().any(|r| !r.tail.is_empty() || !r.ov.is_empty()) {
        return Err("samples with tail tokens / pointer overrides for a shard of format 1: they would be dropped (zero-core data.py R8)".into());
    }
    let n = recs.len();
    let mut out: Vec<(&'static str, Npy)> = Vec::new();
    let mut extra = Map::new();
    let mut probs = Vec::new();
    let bad = |v: &[f16]| v.iter().position(|x| !x.is_finite());
    if sparse {
        let mut ptr = Vec::with_capacity(n + 1);
        ptr.push(0i64);
        let mut idx: Vec<u32> = Vec::new();
        let mut val: Vec<f16> = Vec::new();
        for r in &recs {
            for (i, &x) in r.x.iter().enumerate() {
                let h = f16::from_f32(x);
                if h.to_bits() != 0 {
                    idx.push(i as u32);
                    val.push(h);
                }
            }
            ptr.push(idx.len() as i64);
        }
        if let Some(k) = bad(&val) {
            let row = ptr.partition_point(|&p| p <= k as i64) - 1;
            probs.push(format!("x: non-finite value at row {row}, column {}", idx[k]));
        }
        extra.insert("x_version".into(), Value::from(v2.map_or(1, |f| f.version())));
        extra.insert("x_cols".into(), Value::from(f));
        extra.insert("x_nnz".into(), Value::from(val.len()));
        let nnz = val.len();
        out.push(("x_ptr", Npy::i64(&ptr, vec![n + 1])));
        if f <= 1 << 16 {
            out.push(("x_idx", Npy::u16(&idx.iter().map(|&i| i as u16).collect::<Vec<_>>(), vec![nnz])));
        } else {
            out.push(("x_idx", Npy::i32(&idx.iter().map(|&i| i as i32).collect::<Vec<_>>(), vec![nnz])));
        }
        out.push(("x_val", Npy::f16(&val, vec![nnz])));
    } else {
        let x: Vec<f16> = recs.iter().flat_map(|r| r.x.iter().map(|&v| f16::from_f32(v))).collect();
        if let Some(k) = bad(&x) {
            probs.push(format!("x: non-finite value at row {}, column {}", k / f.max(1), k % f.max(1)));
        }
        out.push(("x", Npy::f16(&x, vec![n, f])));
    }
    let p = recs.iter().map(|r| r.n_players as usize).max().unwrap_or(1);
    out.push(("player", Npy::i8(&recs.iter().map(|r| r.player as i8).collect::<Vec<_>>(), vec![n])));
    out.push(("n_players", Npy::i8(&recs.iter().map(|r| r.n_players as i8).collect::<Vec<_>>(), vec![n])));
    let mut off = Vec::with_capacity(n + 1);
    off.push(0i32);
    let mut acts = Vec::new();
    let mut pi = Vec::new();
    for r in &recs {
        acts.extend(r.opts.iter().map(|&a| a as i64));
        pi.extend(r.pi.iter().map(|&v| f16::from_f32(v)));
        off.push(acts.len() as i32);
    }
    out.push(("opt_off", Npy::i32(&off, vec![n + 1])));
    out.push(("opt_action", narrow(&acts, vec![acts.len()])));
    if let Some(k) = bad(&pi) {
        probs.push(format!("pi: non-finite value at option {k}"));
    }
    out.push(("pi", Npy::f16(&pi, vec![pi.len()])));
    for (name, get) in [("z", 0usize), ("q", 1), ("sc", 2)] {
        let v: Vec<f16> = recs
            .iter()
            .flat_map(|r| {
                let a: &[f32; MAX_SEATS] = match get {
                    0 => &r.z,
                    1 => &r.q,
                    _ => &r.sc,
                };
                a[..p].iter().map(|&x| f16::from_f32(x)).collect::<Vec<_>>()
            })
            .collect();
        if let Some(k) = bad(&v) {
            probs.push(format!("{name}: non-finite value at row {}", k / p));
        }
        out.push((name, Npy::f16(&v, vec![n, p])));
    }
    out.push(("net", Npy::i32(&recs.iter().map(|r| r.net as i32).collect::<Vec<_>>(), vec![n])));
    let aw = recs.first().map_or(0, |r| r.aux.len());
    if aw > 0 {
        let v: Vec<f16> = recs.iter().flat_map(|r| r.aux.iter().map(|&x| f16::from_f32(x))).collect();
        if let Some(k) = bad(&v) {
            probs.push(format!("aux: non-finite value at row {}", k / aw));
        }
        out.push(("aux", Npy::f16(&v, vec![n, aw])));
    }
    if let Some(fmt) = v2 {
        // format v2 (data.py `compact_rows`): t_ptr int64 [N+1], t_seg uint16, t_slot uint32, t_val float16 (each
        // token's floats), ov_ptr int64 [N+1], ov_opt int32, ov_tok int64 - empty CSRs for the kind the game lacks
        let (mut tp, mut ts, mut tl, mut tv) = (vec![0i64], Vec::new(), Vec::new(), Vec::new());
        let (mut op, mut oo, mut ot) = (vec![0i64], Vec::new(), Vec::new());
        for r in &recs {
            if !fmt.tails.is_empty() {
                if r.tail.pre.is_some() && fmt.prefix.is_empty() {
                    // (a row's prefix tokens in a shard without stores: its full row)
                    let t = r.tail.full();
                    ts.extend_from_slice(&t.seg);
                    tl.extend_from_slice(&t.slot);
                    tv.extend(t.val.iter().map(|&x| f16::from_f32(x)));
                } else {
                    ts.extend_from_slice(&r.tail.seg);
                    tl.extend_from_slice(&r.tail.slot);
                    tv.extend(r.tail.val.iter().map(|&x| f16::from_f32(x)));
                }
            } else if !r.tail.is_empty() {
                return Err("samples with tail tokens for a game without tail segments".into());
            }
            tp.push(ts.len() as i64);
            if fmt.option_pointers {
                oo.extend(r.ov.iter().map(|o| o.0 as i32));
                ot.extend(r.ov.iter().map(|o| o.1));
            } else if !r.ov.is_empty() {
                return Err("samples with pointer overrides for a game without them".into());
            }
            op.push(oo.len() as i64);
        }
        if let Some(k) = bad(&tv) {
            probs.push(format!("t_val: non-finite tail float {k}"));
        }
        out.push(("t_ptr", Npy::i64(&tp, vec![n + 1])));
        out.push(("t_seg", Npy::u16(&ts, vec![ts.len()])));
        out.push(("t_slot", Npy::u32(&tl, vec![tl.len()])));
        if fmt.prefix.is_empty() {
            out.push(("t_val", Npy::f16(&tv, vec![tv.len()])));
        } else {
            // format v3 (data.py `compact_rows`, docs/az.md 88): the own tokens' slots narrow, their floats packed
            // (`PackedFloats`: t_n1, t_n2, t_col, t_val)
            let width = |sg: u16| fmt.tails.iter().find(|t| t.0 == sg).map_or(0, |t| t.2);
            let mut pk = PackedFloats::default();
            let mut ents: Vec<(u16, f16)> = Vec::new();
            let mut at = 0usize;
            for &sg in &ts {
                let w = width(sg);
                ents.clear();
                for (c, h) in tv[at..at + w].iter().enumerate() {
                    if h.to_bits() != 0 {
                        ents.push((c as u16, *h));
                    }
                }
                at += w;
                pk.push(&ents);
            }
            if at != tv.len() {
                return Err(format!("tail floats {} for tokens of {at}", tv.len()));
            }
            let tl64: Vec<u64> = tl.iter().map(|&x| x as u64).collect();
            out.pop();
            out.push(("t_slot", narrow_u(&tl64, vec![tl64.len()])));
            out.push(("t_n1", narrow_u(&pk.n1, vec![pk.n1.len()])));
            out.push(("t_n2", narrow_u(&pk.n2, vec![pk.n2.len()])));
            out.push(("t_col", Npy::u8(&pk.col, vec![pk.col.len()])));
            out.push(("t_val", Npy::f16(&pk.val, vec![pk.val.len()])));
        }
        out.push(("ov_ptr", Npy::i64(&op, vec![n + 1])));
        out.push(("ov_opt", Npy::i32(&oo, vec![oo.len()])));
        out.push(("ov_tok", Npy::i64(&ot, vec![ot.len()])));
        if !fmt.prefix.is_empty() {
            // format v3 (data.py `compact_rows`, docs/az.md 88): the rows' stores, local to the shard (canonical), their
            // values float16 (a value whose float16 is +0 dropped), every count narrow and the floats packed
            let k = fmt.prefix.len();
            let p = zero_search::tail::prefix_arrays(recs.iter().map(|r| &r.tail), k, f16::from_f32, |h: &f16| h.to_bits() == 0);
            if let Some(i) = bad(&p.val) {
                probs.push(format!("ps_val: non-finite prefix float {i}"));
            }
            let u = |v: &[u32]| v.iter().map(|&x| x as u64).collect::<Vec<u64>>();
            let d = |o: &[i64]| o.windows(2).map(|w| (w[1] - w[0]) as u64).collect::<Vec<u64>>();
            out.push(("p_store", narrow(&p.store.iter().map(|&x| x as i64).collect::<Vec<_>>(), vec![n])));
            out.push(("pr_n", narrow_u(&d(&p.roff), vec![n * k])));
            out.push(("pr_start", narrow_u(&u(&p.rstart), vec![p.rstart.len()])));
            out.push(("pr_len", narrow_u(&u(&p.rlen), vec![p.rlen.len()])));
            let pn = d(&p.off);
            out.push(("ps_n", narrow_u(&pn, vec![pn.len()])));
            // (the slots: each list's first, then each minus the one before, zigzag - `rows.delta_slots`)
            let mut ds = Vec::with_capacity(p.slot.len());
            for w in p.off.windows(2) {
                let mut prev = 0i64;
                for &sl in &p.slot[w[0] as usize..w[1] as usize] {
                    let d = sl as i64 - prev;
                    ds.push(if d >= 0 { 2 * d as u64 } else { (-2 * d - 1) as u64 });
                    prev = sl as i64;
                }
            }
            out.push(("ps_dslot", narrow_u(&ds, vec![ds.len()])));
            let mut pk = PackedFloats::default();
            let mut ents: Vec<(u16, f16)> = Vec::new();
            for w in p.nz.windows(2) {
                ents.clear();
                ents.extend((w[0] as usize..w[1] as usize).map(|q| (p.col[q], p.val[q])));
                pk.push(&ents);
            }
            out.push(("ps_n1", narrow_u(&pk.n1, vec![pk.n1.len()])));
            out.push(("ps_n2", narrow_u(&pk.n2, vec![pk.n2.len()])));
            out.push(("ps_col", Npy::u8(&pk.col, vec![pk.col.len()])));
            out.push(("ps_val", Npy::f16(&pk.val, vec![pk.val.len()])));
        }
    }
    Ok((out, extra, probs))
}

/// A written shard.
#[derive(Clone, Debug)]
pub struct Written {
    pub seq: usize,
    pub path: PathBuf,
    pub rows: usize,
    pub bytes: u64,
    pub games: usize,
    pub gids: Vec<u32>,
    /// The oldest network id of its rows (PROTOCOL.md 5's `gen`: the oldest checkpoint generation its games
    /// were played with).
    pub gen: Option<u32>,
}

pub struct ShardWriter {
    dir: PathBuf,
    prefix: String,
    rows: usize,
    meta: Map<String, Value>,
    sparse: bool,
    features: usize,
    level: u32,
    /// Format v2 (a game with variable-length rows), None: the format of before.
    v2: Option<RowsFmt>,
    buf: Vec<GameSamples>,
    nbuf: usize,
    /// Games added since the last shard that had no samples (counted with the next shard).
    empty_games: Vec<u32>,
    pub seq: usize,
    pub written: Vec<Written>,
}

impl ShardWriter {
    /// `v2`: format v2 for a game with variable-length rows (`RowsFmt::of`; refused with dense shards, R8).
    #[allow(clippy::too_many_arguments)]
    pub fn new(dir: &Path, prefix: &str, rows: usize, meta: Map<String, Value>, sparse: bool, features: usize, level: u32, v2: Option<RowsFmt>) -> Result<ShardWriter, String> {
        if v2.is_some() && !sparse {
            return Err("a game with tail tokens / pointer overrides: its shards are sparse only (shard_sparse 1; zero-core docs/az.md 43.1, R8)".into());
        }
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        Ok(ShardWriter { dir: dir.to_path_buf(), prefix: prefix.to_string(), rows: rows.max(1), meta, sparse, features, level, v2, buf: Vec::new(), nbuf: 0, empty_games: Vec::new(), seq: 0, written: Vec::new() })
    }

    /// A finished game's samples (data.py `ShardWriter.add`: a shard at `rows` samples) -> the shard
    /// written, if any.
    pub fn add(&mut self, g: GameSamples) -> Result<Option<Written>, String> {
        if g.records.is_empty() {
            self.empty_games.push(g.gid);
            return Ok(None);
        }
        self.nbuf += g.records.len();
        self.buf.push(g);
        if self.nbuf >= self.rows {
            return self.flush();
        }
        Ok(None)
    }

    pub fn flush(&mut self) -> Result<Option<Written>, String> {
        if self.buf.is_empty() {
            return Ok(None);
        }
        let games = std::mem::take(&mut self.buf);
        self.nbuf = 0;
        let (arrays, extra, probs) = shard_arrays(&games, self.features, self.sparse, self.v2.as_ref())?;
        let rows: usize = games.iter().map(|g| g.records.len()).sum();
        let mut meta = self.meta.clone();
        if self.sparse {
            meta.insert("x_format".into(), Value::String("sparse".into()));
        }
        if let Some(fmt) = &self.v2 {
            // (`shard_format(cfg, info)`'s keys after x_format)
            for (k, v) in fmt.meta() {
                meta.insert(k.into(), v);
            }
        }
        meta.insert("rows".into(), Value::from(rows));
        meta.extend(extra);
        let name = format!("{}_{:03}", self.prefix, self.seq);
        let path = self.dir.join(format!("{name}.npz"));
        let mut gids: Vec<u32> = games.iter().map(|g| g.gid).collect();
        gids.extend(std::mem::take(&mut self.empty_games));
        let ngames = gids.len();
        let mut members = vec![("meta", Npy::unicode(&Value::Object(meta.clone()).to_string()))];
        if !probs.is_empty() {
            let bad = self.dir.join(format!("{name}.bad.npz"));
            meta.insert("nonfinite".into(), Value::from(probs.clone()));
            members[0] = ("meta", Npy::unicode(&Value::Object(meta).to_string()));
            members.extend(arrays);
            write_npz(&bad, &members, self.level)?;
            return Err(format!("NonFinite: non-finite sample values in shard {name}: {}. The samples were kept in {} (never loaded by the window)", probs.join("; "), bad.display()));
        }
        members.extend(arrays);
        let tmp = self.dir.join(format!("{name}.{}.tmp.npz", std::process::id()));
        let bytes = write_npz(&tmp, &members, self.level)?;
        std::fs::rename(&tmp, &path).map_err(|e| format!("{}: {e}", path.display()))?;
        let gen = games.iter().flat_map(|g| g.records.iter().map(|r| r.net)).min();
        let w = Written { seq: self.seq, path, rows, bytes, games: ngames, gids, gen };
        self.seq += 1;
        self.written.push(w.clone());
        Ok(Some(w))
    }

    /// Games added that are in no shard yet.
    pub fn pending_games(&self) -> usize {
        self.buf.len() + self.empty_games.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn npy_header_is_aligned() {
        let a = Npy::i32(&[1, 2, 3], vec![3]).bytes();
        let hl = u16::from_le_bytes([a[8], a[9]]) as usize;
        assert_eq!((10 + hl) % 64, 0);
        assert!(std::str::from_utf8(&a[10..10 + hl]).unwrap().starts_with("{'descr': '<i4', 'fortran_order': False, 'shape': (3,), }"));
        assert_eq!(&a[10 + hl..], &[1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0]);
    }

    #[test]
    fn narrowest_int() {
        assert_eq!(narrow(&[], vec![0]).descr, "|i1");
        assert_eq!(narrow(&[-128, 127], vec![2]).descr, "|i1");
        assert_eq!(narrow(&[300], vec![1]).descr, "<i2");
        assert_eq!(narrow(&[70000], vec![1]).descr, "<i4");
    }

    #[test]
    fn packed_floats_round_trip() {
        // ones without values, others with; columns as delta bytes, a delta past 254 as 255s and the rest
        let h = f16::from_f32;
        let toks: Vec<Vec<(u16, f16)>> = vec![
            vec![(0, h(1.0)), (3, h(0.5)), (4, h(1.0)), (300, h(1.0)), (301, h(-0.0)), (700, h(2.0))],
            vec![],
            vec![(255, h(1.0)), (510, h(0.25)), (765, h(1.0))],
            vec![(9, h(-1.0))],
        ];
        let mut pk = PackedFloats::default();
        for t in &toks {
            pk.push(t);
        }
        assert_eq!((pk.n1.clone(), pk.n2.clone()), (vec![3, 0, 2, 0], vec![3, 0, 1, 1]));
        assert_eq!(&pk.col[..5], &[0, 4, 255, 41, 3], "ones of token 0: 0, +4, +296 (255 then 41); others from 3");
        let (nz, col, val) = PackedFloats::unpack(&pk.n1, &pk.n2, &pk.col, &pk.val).unwrap();
        assert_eq!(nz, vec![0, 6, 6, 9, 10]);
        for (t, want) in toks.iter().enumerate() {
            let mut got: Vec<(u16, u16)> = (nz[t]..nz[t + 1]).map(|q| (col[q], val[q].to_bits())).collect();
            got.sort();
            assert_eq!(got, want.iter().map(|&(c, v)| (c, v.to_bits())).collect::<Vec<_>>());
        }
        assert!(PackedFloats::unpack(&pk.n1, &pk.n2, &pk.col[..pk.col.len() - 1], &pk.val).is_err());
        assert_eq!(narrow_u(&[], vec![0]).descr, "|u1");
        assert_eq!(narrow_u(&[255], vec![1]).descr, "|u1");
        assert_eq!(narrow_u(&[256], vec![1]).descr, "<u2");
        assert_eq!(narrow_u(&[70000], vec![1]).descr, "<u4");
        assert_eq!(narrow_u(&[1 << 40], vec![1]).descr, "<u8");
    }

    #[test]
    fn f16_rounds_to_nearest_even() {
        // 2049 is halfway between 2048 and 2050 (f16 spacing 2 there): even mantissa 2048
        assert_eq!(f16::from_f32(2049.0).to_f32(), 2048.0);
        assert_eq!(f16::from_f32(2051.0).to_f32(), 2052.0);
        assert_eq!(f16::from_f32(-0.0).to_bits(), 0x8000);
        assert_eq!(f16::from_f32(1e-9).to_bits(), 0);
        assert!(f16::from_f32(70000.0).is_infinite());
    }
}
