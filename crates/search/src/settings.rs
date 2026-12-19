//! The driver's settings from JSON (docs/search.md 4.1): seat settings -> `SeatCfg`, `branch` ->
//! `BranchCfg`, `starts` -> `StartsCfg`, and a whole `DriverCfg` with its de-duplicated seat table.
//! The one parser of these settings: the Python bindings (`zero_py`'s `SearchDriver`, which hands
//! its dicts over as JSON values) and native workers (zero-farm's `zero_worker`, reading a run's
//! settings) both call it, so a seat setting reaches every driver in one change.
//!
//! The rules are the bindings' since the beginning (moved here unchanged, zero-farm phase 0b,
//! docs/az.md 44), in JSON terms:
//! * a missing setting or `null` is its default;
//! * an integer setting takes a JSON integer in range or a boolean (Python's `int` accepts `True`), a
//!   float setting any number or a boolean, a text setting a string; anything else is an error;
//! * a flag (`selfplay`, `redet`, `record`, `belief_fast`, `infoset_merge`, branch's `differ`) is
//!   true when its value is truthy as in Python (a non-zero number, a non-empty string / list /
//!   object, `true`);
//! * an unknown setting is an error - a network seat's (`SEAT_KEYS`), a bot or external seat's (only
//!   `bot` / `external`), branch's, starts'.
use serde_json::{Map, Value};

use crate::driver::{Escalate, BranchCfg, BranchRule, DriverCfg, NearTie, FullRule, KeyKind, LeafView, NnSeat, PolicyTarget, RootSearch, SeatCfg, Select, StartsCfg, ViewTarget, BELIEF_CLIP};
use crate::lookahead::LookCfg;

/// The settings of a network seat (each `NnSeat` field's key; docs/search.md 3).
pub const SEAT_KEYS: &[&str] = &["key", "sims", "c_puct", "selfplay", "alpha", "eps", "temp_moves", "sims_fast", "sims_minor", "p_full", "chance_k", "margin_w", "redet", "policy_target", "cq_c_visit", "cq_c_scale", "select", "select_min_visits", "select_c_visit", "select_c_scale", "record", "root_min_visits", "root_min_visits_max_actions", "leaf_value_view", "view_samples", "view_sample_target", "belief_tilt", "belief_clip", "belief_mix", "belief_fast", "belief_tilts", "root_search", "gumbel_m", "gumbel_scale", "gumbel_c_visit", "gumbel_c_scale", "lookahead", "eval_cache", "resign_t", "resign_k", "resign_noresign", "cq_prior_w", "infoset_merge", "value_choice_worlds", "value_choice_temp", "p_full_rule", "p_full_floor", "p_full_shape", "p_full_u_mean", "value_q_tags", "full_tags", "escalate"];

/// The settings of a branch (docs/search.md 2.11) and of archive starts.
pub const BRANCH_KEYS: &[&str] = &["p", "moves", "temp", "differ", "rule", "eps", "n_min", "p_min", "q_lo", "q_hi", "tags"];
/// The near-tie rule's settings (docs/search.md 2.11.1), and the uniform rule's (refused with the other rule).
const NEARTIE_KEYS: &[&str] = &["eps", "n_min", "p_min", "q_lo", "q_hi"];
const UNIFORM_KEYS: &[&str] = &["moves", "temp", "differ"];
/// The kind rule's own settings (docs/search.md 2.11.2).
const KIND_KEYS: &[&str] = &["tags"];
pub const STARTS_KEYS: &[&str] = &["p", "specs"];

/// The value of `k` in `d`: None when missing or null (the setting's default).
fn opt<'a>(d: &'a Map<String, Value>, k: &str) -> Option<&'a Value> {
    d.get(k).filter(|v| !v.is_null())
}

fn kind(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "a list",
        Value::Object(_) => "an object",
    }
}

/// An integer setting (u64 range first; a boolean is 0 / 1, as Python's int).
fn int_of(k: &str, v: &Value) -> Result<i128, String> {
    match v {
        Value::Bool(b) => Ok(*b as i128),
        Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                Ok(u as i128)
            } else if let Some(i) = n.as_i64() {
                Ok(i as i128)
            } else {
                Err(format!("{k}: an integer, not {n}"))
            }
        }
        _ => Err(format!("{k}: an integer, not {} ({v})", kind(v))),
    }
}

fn u32_of(k: &str, v: &Value) -> Result<u32, String> {
    let i = int_of(k, v)?;
    u32::try_from(i).map_err(|_| format!("{k} {i}: out of range (0..={})", u32::MAX))
}

fn f64_of(k: &str, v: &Value) -> Result<f64, String> {
    match v {
        Value::Bool(b) => Ok(*b as u8 as f64),
        Value::Number(n) => n.as_f64().ok_or_else(|| format!("{k}: a number, not {n}")),
        _ => Err(format!("{k}: a number, not {} ({v})", kind(v))),
    }
}

fn str_of<'a>(k: &str, v: &'a Value) -> Result<&'a str, String> {
    v.as_str().ok_or_else(|| format!("{k}: a string, not {} ({v})", kind(v)))
}

/// Python's truthiness of a JSON value (null is never asked: it is the default).
pub fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|x| x != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

fn get_u32(d: &Map<String, Value>, k: &str, default: u32) -> Result<u32, String> {
    opt(d, k).map_or(Ok(default), |v| u32_of(k, v))
}

fn get_f64(d: &Map<String, Value>, k: &str, default: f64) -> Result<f64, String> {
    opt(d, k).map_or(Ok(default), |v| f64_of(k, v))
}

fn get_str<'a>(d: &'a Map<String, Value>, k: &str, default: &'a str) -> Result<&'a str, String> {
    opt(d, k).map_or(Ok(default), |v| str_of(k, v))
}

fn flag(d: &Map<String, Value>, k: &str, default: bool) -> bool {
    opt(d, k).map_or(default, truthy)
}

fn object<'a>(what: &str, v: &'a Value) -> Result<&'a Map<String, Value>, String> {
    v.as_object().ok_or_else(|| format!("{what}: an object of settings, not {} ({v})", kind(v)))
}

/// A spec-like value as the JSON text the game parses: a string as it is, null "{}" (the game's
/// default), anything else serialised (`serde_json`: keys in sorted order - a caller that must
/// reproduce another serialisation, as zero_py Python's `json.dumps`, hands over the string).
pub fn spec_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => "{}".into(),
        other => other.to_string(),
    }
}

/// The evaluator key `name` of kind `kind` -> its index in `keys` (added at the end when new); one
/// name for both a network and an external seat is an error.
pub fn key_index(keys: &mut Vec<(String, KeyKind)>, name: &str, kind: KeyKind) -> Result<u16, String> {
    match keys.iter().position(|k| k.0 == name) {
        Some(i) if keys[i].1 == kind => Ok(i as u16),
        Some(_) => Err(format!("evaluator key {name:?} used for both a network and an external seat")),
        None => {
            keys.push((name.to_string(), kind));
            Ok((keys.len() - 1) as u16)
        }
    }
}

/// `branch` {p, moves, temp, differ} (docs/search.md 2.11; another key is an error), or with `rule` 'neartie'
/// {p, rule, eps, n_min, p_min, q_lo, q_hi} (2.11.1: the near-tie rule; a uniform rule's setting given with it is an
/// error, and a near-tie setting without it), or with `rule` 'kind' {p, rule, tags} (2.11.2: tags a list of decision
/// classes, at least one; stored sorted, a repeat refused). `rule` 'uniform' (or missing / null) is the uniform rule.
pub fn parse_branch(v: &Value) -> Result<BranchCfg, String> {
    let d = object("branch", v)?;
    for k in d.keys() {
        if !BRANCH_KEYS.contains(&k.as_str()) {
            return Err(format!("branch: unknown key {k:?} (p, moves, temp, differ; rule, eps, n_min, p_min, q_lo, q_hi; tags)"));
        }
    }
    let p = f64_of("branch p", d.get("p").ok_or("branch: p (the share of games that branch) is required")?)?;
    let given = |ks: &[&'static str]| -> Vec<&'static str> { ks.iter().copied().filter(|k| opt(d, k).is_some()).collect() };
    let b = match get_str(d, "rule", "uniform")? {
        "uniform" => {
            let bad = given(NEARTIE_KEYS);
            if !bad.is_empty() {
                return Err(format!("branch: {bad:?} are settings of the near-tie rule (rule 'neartie'), not of the uniform rule"));
            }
            if !given(KIND_KEYS).is_empty() {
                return Err("branch: tags is a setting of the kind rule (rule 'kind'), not of the uniform rule".into());
            }
            BranchCfg { p, moves: get_u32(d, "moves", 3)?, temp: get_f64(d, "temp", 2.0)?, differ: flag(d, "differ", false), rule: BranchRule::Uniform }
        }
        "neartie" => {
            let bad = given(UNIFORM_KEYS);
            if !bad.is_empty() {
                return Err(format!("branch rule neartie: {bad:?} are the uniform rule's settings (a near-tie branch plays one deviation, the runner-up)"));
            }
            if !given(KIND_KEYS).is_empty() {
                return Err("branch rule neartie: tags is a setting of the kind rule (rule 'kind')".into());
            }
            let z = NearTie::default();
            let nt = NearTie { eps: get_f64(d, "eps", z.eps)?, n_min: get_u32(d, "n_min", z.n_min)?, p_min: get_f64(d, "p_min", z.p_min)?, q_lo: get_f64(d, "q_lo", z.q_lo)?, q_hi: get_f64(d, "q_hi", z.q_hi)? };
            BranchCfg { p, moves: 1, temp: 2.0, differ: false, rule: BranchRule::NearTie(nt) }
        }
        "kind" => {
            let mut bad = given(UNIFORM_KEYS);
            bad.extend(given(NEARTIE_KEYS));
            if !bad.is_empty() {
                return Err(format!("branch rule kind: {bad:?} are other rules' settings (a kind branch plays one deviation, another option drawn uniformly)"));
            }
            let mut tags = tag_list("branch tags", d.get("tags").ok_or("branch rule kind: tags (the decision classes that branch) is required")?)?;
            let n = tags.len();
            tags.sort_unstable();
            tags.dedup();
            if tags.len() != n {
                return Err("branch rule kind: a tag listed twice".into());
            }
            BranchCfg { p, moves: 1, temp: 2.0, differ: false, rule: BranchRule::Kind(tags) }
        }
        r => return Err(format!("branch rule {r:?}: 'uniform', 'neartie' or 'kind'")),
    };
    b.check()?;
    Ok(b)
}

/// A list of decision classes (`SearchGame::decision_tag`: integers 0..=65535).
fn tag_list(what: &str, v: &Value) -> Result<Vec<u16>, String> {
    let a = v.as_array().ok_or_else(|| format!("{what}: a list of decision tags (integers 0..=65535), not {}", kind(v)))?;
    a.iter().map(|x| x.as_u64().filter(|&t| t <= u16::MAX as u64).map(|t| t as u16).ok_or_else(|| format!("{what}: {x} is not a decision tag (an integer 0..=65535)"))).collect()
}

/// A seat's `full_tags` (docs/search.md 3.24): a list of decision tags -> sorted (a repeat refused).
fn full_tags(v: &Value) -> Result<Vec<u16>, String> {
    let mut out = tag_list("full_tags", v)?;
    out.sort_unstable();
    NnSeat::check_full_tags(&out)?;
    Ok(out)
}

/// A seat's `escalate` (docs/search.md 3.25): an object {neglect, share, delta, samples} (defaults 1, 0, -, 4; delta
/// required), null = off.
fn escalate(v: &Value) -> Result<Escalate, String> {
    let d = object("escalate", v)?;
    for k in d.keys() {
        if !["neglect", "share", "delta", "samples"].contains(&k.as_str()) {
            return Err(format!("escalate: unknown key {k:?} (neglect, share, delta, samples)"));
        }
    }
    let delta = opt(d, "delta").ok_or("escalate: delta is required (the trigger's margin, docs/search.md 3.25)")?;
    let e = Escalate { neglect: get_u32(d, "neglect", 1)?, share: get_f64(d, "share", 0.0)?, delta: f64_of("escalate: delta", delta)?, samples: get_u32(d, "samples", 4)? };
    e.check()?;
    Ok(e)
}

/// A seat's `value_q_tags` (docs/search.md 3.23): a list of [tag, v] pairs -> sorted by tag (a repeat refused, every v
/// in [0, 1]).
fn value_q_tags(v: &Value) -> Result<Vec<(u16, f32)>, String> {
    let what = "value_q_tags: a list of [decision tag, value_q] pairs";
    let a = v.as_array().ok_or_else(|| format!("{what}, not {}", kind(v)))?;
    let mut out = Vec::with_capacity(a.len());
    for e in a {
        match e.as_array().map(|x| x.as_slice()) {
            Some([t, q]) => {
                let t = t.as_u64().filter(|&t| t <= u16::MAX as u64).ok_or_else(|| format!("{what}: {t} is not a decision tag (an integer 0..=65535)"))?;
                out.push((t as u16, f64_of("value_q_tags value_q", q)? as f32));
            }
            _ => return Err(format!("{what} ({e} is not a pair)")),
        }
    }
    out.sort_by_key(|x| x.0);
    NnSeat::check_value_q_tags(&out)?;
    Ok(out)
}

/// `starts` {p, specs: [[id, spec JSON or object], ...]} (docs/search.md 2.11).
pub fn parse_starts(v: &Value) -> Result<StartsCfg, String> {
    let d = object("starts", v)?;
    for k in d.keys() {
        if !STARTS_KEYS.contains(&k.as_str()) {
            return Err(format!("starts: unknown key {k:?} (p, specs)"));
        }
    }
    let p = f64_of("starts p", d.get("p").ok_or("starts: p (the share of games started from the archive) is required")?)?;
    let list = d.get("specs").ok_or("starts: specs ([(id, spec), ...]) is required")?;
    let list = list.as_array().ok_or_else(|| format!("starts: specs is a list of (id, spec), not {}", kind(list)))?;
    let mut specs = Vec::with_capacity(list.len());
    for e in list {
        match e.as_array().map(|a| a.as_slice()) {
            Some([Value::String(id), sp]) => specs.push((id.clone(), spec_text(sp))),
            _ => return Err("starts: each entry is (id, spec)".into()),
        }
    }
    let c = StartsCfg { p, specs };
    c.check()?;
    Ok(c)
}

/// A seat: {'bot': name} | {'external': key} | a network seat's settings (`SEAT_KEYS`, defaults =
/// `NnSeat::eval`'s; docs/search.md 3). Evaluator keys are added to `keys`.
pub fn parse_seat(v: &Value, keys: &mut Vec<(String, KeyKind)>) -> Result<SeatCfg, String> {
    let d = object("seat", v)?;
    for (only, what) in [("bot", "a bot seat"), ("external", "an external seat")] {
        if let Some(x) = d.get(only) {
            if let Some(k) = d.keys().find(|k| k.as_str() != only) {
                return Err(format!("seat: unknown setting {k:?} of {what} ({only:?} only)"));
            }
            let name = str_of(only, x)?;
            return Ok(if only == "bot" { SeatCfg::Bot(name.to_string()) } else { SeatCfg::External(key_index(keys, name, KeyKind::External)?) });
        }
    }
    for k in d.keys() {
        if !SEAT_KEYS.contains(&k.as_str()) {
            return Err(format!("seat: unknown setting {k:?} (bot, external, {SEAT_KEYS:?})"));
        }
    }
    let key = key_index(keys, get_str(d, "key", "m")?, KeyKind::Nn)?;
    let sims_fast = opt(d, "sims_fast").map(|v| u32_of("sims_fast", v)).transpose()?;
    let sims_minor = opt(d, "sims_minor").map(|v| u32_of("sims_minor", v)).transpose()?;
    // training target of recorded decisions: 'visits' (default) | 'cq' (docs/search.md 3.1)
    let (cq_c_visit, cq_c_scale) = (get_f64(d, "cq_c_visit", 50.0)?, get_f64(d, "cq_c_scale", 1.0)?);
    let policy_target = PolicyTarget::parse(get_str(d, "policy_target", "visits")?, cq_c_visit, cq_c_scale)?;
    // the prior's exponent beta in the 'cq' target (docs/search.md 3.13; absent: 1.0, the target of before)
    let policy_target = policy_target.with_prior_w(get_f64(d, "cq_prior_w", 1.0)?)?;
    let select = get_str(d, "select", "visits")?;
    for k in ["select_c_visit", "select_c_scale"] {
        if select == "visits" && opt(d, k).is_some() {
            return Err(format!("{k}: a setting of select 'cq' ('visits' has no completed-Q transform)"));
        }
    }
    // the root search: 'puct' (default) | 'gumbel' with its settings (docs/search.md 3.7; sigma's
    // transform absent: the seat's cq_c_visit, cq_c_scale)
    let root_search = get_str(d, "root_search", "puct")?;
    for k in ["gumbel_m", "gumbel_scale", "gumbel_c_visit", "gumbel_c_scale"] {
        if root_search != "gumbel" && opt(d, k).is_some() {
            return Err(format!("{k}: a setting of root_search 'gumbel'"));
        }
    }
    let root_search = RootSearch::parse(root_search, get_u32(d, "gumbel_m", 16)?, get_f64(d, "gumbel_scale", 1.0)?, get_f64(d, "gumbel_c_visit", cq_c_visit)?, get_f64(d, "gumbel_c_scale", cq_c_scale)?)?;
    // the playout cap's rule (docs/search.md 3.21): 'random' (default, the coin of before) | 'prior_uncertainty' with
    // its floor, shape and the mean of g(u) (the last three: that rule's only)
    let p_full_rule = get_str(d, "p_full_rule", "random")?;
    for k in ["p_full_floor", "p_full_shape", "p_full_u_mean"] {
        if p_full_rule == "random" && opt(d, k).is_some() {
            return Err(format!("{k}: a setting of p_full_rule 'prior_uncertainty'"));
        }
    }
    let p_full_u_mean = opt(d, "p_full_u_mean").map(|v| f64_of("p_full_u_mean", v)).transpose()?;
    let p_full_rule = FullRule::parse(p_full_rule, get_f64(d, "p_full_floor", 0.05)?, get_str(d, "p_full_shape", "linear")?, p_full_u_mean)?;
    // the exhaustive lookahead (docs/search.md 3.9): an object of its settings (or their JSON), null = off
    let look = match opt(d, "lookahead") {
        Some(v) => Some(Box::new(LookCfg::parse(&spec_text(v))?)),
        None => None,
    };
    // per-target tilts of the root's belief ({target: alpha}, docs/search.md 3.8.1): sorted by name
    let belief_tilts = match opt(d, "belief_tilts") {
        Some(v) => {
            let o = v.as_object().ok_or("belief_tilts: a dict {target: alpha}")?;
            let mut t = Vec::with_capacity(o.len());
            for (name, a) in o {
                t.push((name.clone(), f64_of("belief_tilts: a dict {target: alpha}", a).map_err(|_| "belief_tilts: a dict {target: alpha}".to_string())?));
            }
            t.sort_by(|a, b| a.0.cmp(&b.0));
            t
        }
        None => Vec::new(),
    };
    Ok(SeatCfg::Nn(NnSeat {
        key,
        sims: get_u32(d, "sims", 100)?,
        c_puct: get_f64(d, "c_puct", 1.0)?,
        selfplay: flag(d, "selfplay", false),
        alpha: get_f64(d, "alpha", 0.3)?,
        eps: get_f64(d, "eps", 0.25)?,
        temp_moves: get_u32(d, "temp_moves", 30)?,
        sims_fast,
        p_full: get_f64(d, "p_full", 1.0)?,
        sims_minor,
        chance_k: get_u32(d, "chance_k", 0)?,
        margin_w: get_f64(d, "margin_w", 0.0)?,
        redet: flag(d, "redet", true),
        policy_target,
        // the rule of the moves it does not sample: 'visits' (default) | 'cq' with the guard
        // select_min_visits and the completed-Q transform select_c_visit, select_c_scale (absent:
        // the target's cq_c_visit, cq_c_scale; docs/search.md 3.3)
        select: Select::parse(select, get_u32(d, "select_min_visits", 0)?, get_f64(d, "select_c_visit", cq_c_visit)?, get_f64(d, "select_c_scale", cq_c_scale)?)?,
        // whether its full searches are recorded (absent: true; false: a league opponent, a past
        // checkpoint whose moves are not the current policy's, docs/az.md 14)
        record: flag(d, "record", true),
        // root minimum visits of its full searches (0 = off) on roots of up to
        // root_min_visits_max_actions options (docs/search.md 3.5)
        root_min_visits: get_u32(d, "root_min_visits", 0)?,
        root_min_visits_max_actions: get_u32(d, "root_min_visits_max_actions", 4)?,
        // whose view a leaf's value comes from: 'mover' (default) | 'root' (docs/search.md 3.6)
        leaf_value_view: LeafView::parse(get_str(d, "leaf_value_view", "mover")?)?,
        // value-only samples: a share of the recorded decisions (0 = off) and their q target
        view_samples: get_f64(d, "view_samples", 0.0)?,
        view_target: ViewTarget::parse(get_str(d, "view_sample_target", "next_q")?)?,
        // the root's belief (docs/search.md 3.8): its tilt (0 = off), clip, uniform share, and
        // whether fast and minor searches take it too
        belief_tilt: get_f64(d, "belief_tilt", 0.0)?,
        belief_clip: get_f64(d, "belief_clip", BELIEF_CLIP)?,
        belief_mix: get_f64(d, "belief_mix", 0.0)?,
        belief_fast: flag(d, "belief_fast", false),
        belief_tilts,
        root_search,
        look,
        // the game's evaluation cache: at most this many answers per game (0 = off; docs/search.md 3.12)
        eval_cache: get_u32(d, "eval_cache", 0)?,
        // self-play resignation (docs/search.md 3.14): the threshold t (0 = off), the consecutive decided
        // full searches k, the share of games that never resign (checked by the driver)
        resign_t: get_f64(d, "resign_t", 0.0)?,
        resign_k: get_u32(d, "resign_k", 5)?,
        resign_noresign: get_f64(d, "resign_noresign", 0.1)?,
        // information-set merging (docs/search.md 3.16; absent: false, the tree of before; checked by the driver:
        // root-view leaf values, an evaluation seat)
        infoset_merge: flag(d, "infoset_merge", false),
        // value choices (docs/search.md 3.17; absent: 0 worlds, off): the worlds that value each option of a
        // decision the game marks, and the temperature of the choice (0: the best mean value)
        value_choice_worlds: get_u32(d, "value_choice_worlds", 0)?,
        value_choice_temp: get_f64(d, "value_choice_temp", 0.0)?,
        // the playout cap's rule (docs/search.md 3.21; absent: the random coin of before; checked by the driver)
        p_full_rule,
        // outcome-weighted value targets at chosen decision classes (docs/search.md 3.23; absent: none)
        value_q_tags: opt(d, "value_q_tags").map(value_q_tags).transpose()?.unwrap_or_default(),
        // full searches at chosen decision classes (docs/search.md 3.24; absent: none, the coin at every decision)
        full_tags: opt(d, "full_tags").map(full_tags).transpose()?.unwrap_or_default(),
        // the escalation trigger (docs/search.md 3.25; absent or null: off)
        escalate: opt(d, "escalate").map(escalate).transpose()?,
    }))
}

/// The driver arguments besides its seats (`zero_py`'s `SearchDriver(...)` keywords, their defaults).
#[derive(Clone, Debug)]
pub struct DriverArgs {
    /// The game's spec as JSON text ("{}": the game's default).
    pub spec: String,
    pub concurrency: usize,
    pub seed: u64,
    pub record: bool,
    pub threads: usize,
    pub groups: usize,
    pub max_steps: u64,
    pub rolling: bool,
    pub net: u32,
    pub queue_only: bool,
    pub move_log: u32,
    pub aux: bool,
    pub paired: bool,
    pub sparse: bool,
    /// The driver's row limit (`DriverCfg::max_row_tokens`, docs/search.md 2.15; None: the game's own).
    pub max_row_tokens: Option<usize>,
}

impl Default for DriverArgs {
    fn default() -> DriverArgs {
        DriverArgs { spec: "{}".into(), concurrency: 64, seed: 0, record: false, threads: 4, groups: 2, max_steps: 100_000, rolling: false, net: 0, queue_only: false, move_log: 0, aux: false, paired: false, sparse: false, max_row_tokens: None }
    }
}

/// A whole driver's settings: `seats` = per game its seats' settings (`parse_seat`), each distinct
/// seat once in the table (`DriverCfg::seats`, `games` indexing it), then `branch` and `starts`.
pub fn driver_cfg(seats: &[Vec<Value>], branch: Option<&Value>, starts: Option<&Value>, a: DriverArgs) -> Result<DriverCfg, String> {
    let mut keys = Vec::new();
    let mut table: Vec<SeatCfg> = Vec::new();
    let mut games = Vec::with_capacity(seats.len());
    for row in seats {
        let mut ix = Vec::with_capacity(row.len());
        for s in row {
            let sc = parse_seat(s, &mut keys)?;
            let i = match table.iter().position(|x| *x == sc) {
                Some(i) => i,
                None => {
                    table.push(sc);
                    table.len() - 1
                }
            };
            ix.push(u16::try_from(i).map_err(|_| "more than 65,536 distinct seats".to_string())?);
        }
        games.push(ix);
    }
    let branch = branch.map(parse_branch).transpose()?;
    let starts = starts.map(parse_starts).transpose()?;
    let DriverArgs { spec, concurrency, seed, record, threads, groups, max_steps, rolling, net, queue_only, move_log, aux, paired, sparse, max_row_tokens } = a;
    Ok(DriverCfg { spec, seats: table, games, keys, concurrency, seed, record, threads, groups, max_steps, rolling, net, queue_only, move_log, aux, paired, sparse, branch, starts, max_row_tokens })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn nn(v: Value) -> Result<NnSeat, String> {
        match parse_seat(&v, &mut Vec::new())? {
            SeatCfg::Nn(n) => Ok(n),
            s => Err(format!("not a network seat: {s:?}")),
        }
    }

    #[test]
    fn defaults_are_the_eval_seat() {
        assert_eq!(nn(json!({})).unwrap(), NnSeat::eval(0, 100));
        assert_eq!(nn(json!({"sims": null, "redet": null})).unwrap(), NnSeat::eval(0, 100));
    }

    #[test]
    fn value_q_tags_pairs() {
        // [tag, v] pairs, sorted by tag; null / absent: none (docs/search.md 3.23)
        assert_eq!(nn(json!({"value_q_tags": [[7, 0.5], [2, 0]]})).unwrap().value_q_tags, vec![(2, 0.0), (7, 0.5)]);
        assert_eq!(nn(json!({"value_q_tags": null})).unwrap(), NnSeat::eval(0, 100));
        assert_eq!(nn(json!({"value_q_tags": []})).unwrap(), NnSeat::eval(0, 100));
        assert!(nn(json!({"value_q_tags": [[2, 1.5]]})).unwrap_err().contains("[0, 1]"));
        assert!(nn(json!({"value_q_tags": [[2, 0], [2, 1]]})).unwrap_err().contains("once"));
        assert!(nn(json!({"value_q_tags": [[2]]})).unwrap_err().contains("pair"));
        assert!(nn(json!({"value_q_tags": {"2": 0}})).unwrap_err().contains("pairs"));
        assert!(nn(json!({"value_q_tags": [[-1, 0]]})).unwrap_err().contains("decision tag"));
        let s = NnSeat { value_q_tags: vec![(2, 0.0), (7, 0.5)], ..NnSeat::eval(0, 1) };
        assert_eq!((s.value_q_of(2), s.value_q_of(7), s.value_q_of(3)), (Some(0.0), Some(0.5), None));
    }

    #[test]
    fn python_value_rules() {
        // a boolean is an integer / a float; a float is not an integer; flags are truthy
        let s = nn(json!({"sims": true, "c_puct": false, "selfplay": "yes", "redet": 0, "record": [], "alpha": 1})).unwrap();
        assert_eq!((s.sims, s.c_puct, s.selfplay, s.redet, s.record, s.alpha), (1, 0.0, true, false, false, 1.0));
        assert!(nn(json!({"sims": 64.0})).is_err());
        assert!(nn(json!({"sims": -1})).is_err());
        assert!(nn(json!({"sims": 4294967296u64})).is_err());
        assert!(nn(json!({"select": 1})).is_err());
    }

    #[test]
    fn unknown_settings_are_errors() {
        assert!(nn(json!({"sim": 8})).unwrap_err().contains("unknown setting \"sim\""));
        assert!(parse_seat(&json!({"bot": "random", "sims": 8}), &mut Vec::new()).is_err());
        assert!(parse_seat(&json!({"external": "x", "bot": "random"}), &mut Vec::new()).is_err());
        assert!(parse_branch(&json!({"p": 0.5, "moves": 2, "x": 1})).is_err());
        assert!(parse_starts(&json!({"p": 0.5, "specs": [["a", "{}"]], "q": 1})).is_err());
        assert!(parse_seat(&json!("nn"), &mut Vec::new()).is_err());
    }

    #[test]
    fn keys_and_table() {
        let m = json!({"sims": 8, "selfplay": true});
        let o = json!({"key": "o", "sims": 8});
        let cfg = driver_cfg(&[vec![m.clone(), o.clone()], vec![o.clone(), m.clone()], vec![json!({"bot": "random"}), json!({"external": "js"})]], None, None, DriverArgs::default()).unwrap();
        assert_eq!(cfg.games, vec![vec![0, 1], vec![1, 0], vec![2, 3]]);
        assert_eq!(cfg.keys, vec![("m".to_string(), KeyKind::Nn), ("o".into(), KeyKind::Nn), ("js".into(), KeyKind::External)]);
        assert!(driver_cfg(&[vec![json!({"key": "js"}), json!({"external": "js"})]], None, None, DriverArgs::default()).is_err());
    }

    #[test]
    fn branch_starts_and_subsettings() {
        let b = parse_branch(&json!({"p": 0.25, "differ": 1})).unwrap();
        assert_eq!(b, BranchCfg { p: 0.25, moves: 3, temp: 2.0, differ: true, rule: BranchRule::Uniform });
        assert!(parse_branch(&json!({"moves": 2})).is_err());
        // the near-tie rule (docs/search.md 2.11.1): its defaults, its keys only with it, the uniform rule's never with it
        let b = parse_branch(&json!({"p": 0.2, "rule": "neartie"})).unwrap();
        assert_eq!(b, BranchCfg { p: 0.2, moves: 1, temp: 2.0, differ: false, rule: BranchRule::NearTie(NearTie { eps: 0.02, n_min: 4, p_min: 0.02, q_lo: 0.1, q_hi: 0.9 }) });
        let b = parse_branch(&json!({"p": 0.2, "rule": "neartie", "eps": 0.05, "n_min": 8, "p_min": 0, "q_lo": 0, "q_hi": 1})).unwrap();
        assert_eq!(b.neartie(), Some(&NearTie { eps: 0.05, n_min: 8, p_min: 0.0, q_lo: 0.0, q_hi: 1.0 }));
        assert_eq!(parse_branch(&json!({"p": 0.2, "rule": "uniform"})).unwrap().rule, BranchRule::Uniform);
        assert!(parse_branch(&json!({"p": 0.2, "rule": "neartie", "moves": 1})).unwrap_err().contains("uniform rule's settings"));
        assert!(parse_branch(&json!({"p": 0.2, "rule": "neartie", "differ": 0})).is_err());
        assert!(parse_branch(&json!({"p": 0.2, "eps": 0.1})).unwrap_err().contains("near-tie rule"));
        assert!(parse_branch(&json!({"p": 0.2, "rule": "nearest"})).is_err());
        assert!(parse_branch(&json!({"p": 0.2, "rule": "neartie", "n_min": 0})).unwrap_err().contains("n_min"));
        assert!(parse_branch(&json!({"p": 0.2, "rule": "neartie", "q_lo": 0.8, "q_hi": 0.2})).unwrap_err().contains("q_lo"));
        assert!(parse_branch(&json!({"p": 0.2, "rule": "neartie", "eps": -0.1})).unwrap_err().contains("eps"));
        assert!(parse_branch(&json!({"p": 0.2, "rule": "neartie", "p_min": 1.5})).unwrap_err().contains("p_min"));
        // the kind rule (docs/search.md 2.11.2): its tags sorted, required, a repeat or another rule's setting refused
        let b = parse_branch(&json!({"p": 0.3, "rule": "kind", "tags": [5, 2]})).unwrap();
        assert_eq!(b, BranchCfg { p: 0.3, moves: 1, temp: 2.0, differ: false, rule: BranchRule::Kind(vec![2, 5]) });
        assert!(parse_branch(&json!({"p": 0.3, "rule": "kind"})).unwrap_err().contains("tags"));
        assert!(parse_branch(&json!({"p": 0.3, "rule": "kind", "tags": []})).unwrap_err().contains("empty"));
        assert!(parse_branch(&json!({"p": 0.3, "rule": "kind", "tags": [2, 2]})).unwrap_err().contains("twice"));
        assert!(parse_branch(&json!({"p": 0.3, "rule": "kind", "tags": [70000]})).unwrap_err().contains("decision tag"));
        assert!(parse_branch(&json!({"p": 0.3, "rule": "kind", "tags": [2], "moves": 1})).unwrap_err().contains("other rules"));
        assert!(parse_branch(&json!({"p": 0.3, "rule": "kind", "tags": [2], "eps": 0.1})).unwrap_err().contains("other rules"));
        assert!(parse_branch(&json!({"p": 0.3, "tags": [2]})).unwrap_err().contains("kind rule"));
        assert!(parse_branch(&json!({"p": 0.3, "rule": "neartie", "tags": [2]})).unwrap_err().contains("kind rule"));
        let s = parse_starts(&json!({"p": 1, "specs": [["a", "{\"x\": 1}"], ["b", {"y": 2}]]})).unwrap();
        assert_eq!(s.specs, vec![("a".to_string(), "{\"x\": 1}".to_string()), ("b".into(), "{\"y\":2}".into())]);
        let t = nn(json!({"belief_tilts": {"deck": 1, "belief": 0.5}, "select": "cq", "select_c_scale": 0.3, "cq_c_scale": 2})).unwrap();
        assert_eq!(t.belief_tilts, vec![("belief".to_string(), 0.5), ("deck".into(), 1.0)]);
        assert_eq!(t.select, Select::Cq { c_visit: 50.0, c_scale: 0.3, min_visits: 0 });
        assert!(nn(json!({"select_c_visit": 3})).is_err());
        assert!(nn(json!({"gumbel_m": 3})).is_err());
        let g = nn(json!({"root_search": "gumbel", "cq_c_visit": 10})).unwrap();
        assert_eq!(g.root_search, RootSearch::Gumbel { m: 16, scale: 1.0, c_visit: 10.0, c_scale: 1.0 });
    }
}
