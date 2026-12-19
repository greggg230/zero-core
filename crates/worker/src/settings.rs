//! A run's settings -> the self-play driver a worker plays: the Rust port of what a Python remote
//! self-play worker builds from its mirror's `config.json` (zero-core `remoteplay.Worker._load`:
//! `Run.nn_seat('m', sims, selfplay=True)` = `games.nn_seat` with `run.belief_keys`,
//! `resign.seat_keys`, `run.value_choice_keys` and the `mcts` checks; `Run.driver(table, seed,
//! record=True, rolling=True, net, queue_only=True)`), then zero_search's shared parser
//! (`settings::driver_cfg`) - so the seat dict is the Python one, key for key and type for type, and
//! its parsing is the same code. tools/driver_settings_dump.py `--compare-worker` checks every
//! preset and run config against the Python path (docs/az.md 44).
//!
//! Evaluation (zero-farm eval jobs, docs/az.md 44.2): `eval_seat` is `Run.nn_seat(key, sims)` (the same
//! `games.nn_seat` port), `eval_driver_cfg` the driver of `Run.play_match` / zero.h2h's seat order, and
//! `eval_lease_cfg` how a lease of its games is played.
//!
//! Python's value rules are kept where they decide anything: `c[k]` (a missing key is an error;
//! null passes through as None), `c.get(k, d)` (only a missing key takes d), `x or d` (a falsy x
//! takes d), `float()` / `int()` (an int truncates a float; a boolean is 0 / 1), truthiness. One
//! deliberate difference: a string where `float()` / `int()` would parse a number is refused
//! (never seen in a run's settings; the worker fails loudly rather than guess).
use serde_json::{Map, Value};
use zero_search::driver::DriverCfg;
use zero_search::dynapi::GameInfo;
use zero_search::settings::{driver_cfg, DriverArgs};

use crate::pyjson::PyJson;

pub const BELIEF_CLIP: f64 = 20.0;
pub const VALUE_CHOICE_MAX_WORLDS: f64 = 1024.0;

/// A run's settings (`config.json`): a JSON object, keys in file order.
#[derive(Clone, Debug)]
pub struct Settings {
    pub raw: PyJson,
}

fn kind(v: &PyJson) -> &'static str {
    match v {
        PyJson::Null => "None",
        PyJson::Bool(_) => "a bool",
        PyJson::Int(_) => "an int",
        PyJson::Float(_) => "a float",
        PyJson::Str(_) => "a str",
        PyJson::List(_) => "a list",
        PyJson::Dict(_) => "a dict",
    }
}

pub fn truthy(v: &PyJson) -> bool {
    match v {
        PyJson::Null => false,
        PyJson::Bool(b) => *b,
        PyJson::Int(i) => *i != 0,
        PyJson::Float(f) => *f != 0.0,
        PyJson::Str(s) => !s.is_empty(),
        PyJson::List(l) => !l.is_empty(),
        PyJson::Dict(d) => !d.is_empty(),
    }
}

/// Python's `float(v)` (a string refused: see the module docs).
pub fn py_float(what: &str, v: &PyJson) -> Result<f64, String> {
    match v {
        PyJson::Bool(b) => Ok(*b as u8 as f64),
        PyJson::Int(i) => Ok(*i as f64),
        PyJson::Float(f) => Ok(*f),
        _ => Err(format!("{what} {}: {} where a number is needed", v.dumps(), kind(v))),
    }
}

/// Python's `int(v)` (a float truncated toward 0; a string refused).
pub fn py_int(what: &str, v: &PyJson) -> Result<i128, String> {
    match v {
        PyJson::Bool(b) => Ok(*b as i128),
        PyJson::Int(i) => Ok(*i),
        PyJson::Float(f) if f.is_finite() => Ok(f.trunc() as i128),
        _ => Err(format!("{what} {}: {} where an integer is needed", v.dumps(), kind(v))),
    }
}

/// `isinstance(v, (int, float)) and not isinstance(v, bool)`.
fn is_num(v: &PyJson) -> bool {
    matches!(v, PyJson::Int(_) | PyJson::Float(_))
}

/// `isinstance(v, int) and not isinstance(v, bool)`.
fn is_int(v: &PyJson) -> bool {
    matches!(v, PyJson::Int(_))
}

fn num_val(v: &PyJson) -> f64 {
    match v {
        PyJson::Int(i) => *i as f64,
        PyJson::Float(f) => *f,
        PyJson::Bool(b) => *b as u8 as f64,
        _ => f64::NAN,
    }
}

/// Python's `v == s` for a string s.
fn is_str(v: &PyJson, s: &str) -> bool {
    matches!(v, PyJson::Str(t) if t == s)
}

/// Python's `v == x` for a number x (a bool is 0 / 1; anything else unequal).
fn eq_num(v: &PyJson, x: f64) -> bool {
    matches!(v, PyJson::Int(_) | PyJson::Float(_) | PyJson::Bool(_)) && num_val(v) == x
}

impl Settings {
    pub fn parse(text: &str) -> Result<Settings, String> {
        let raw = PyJson::parse(text)?;
        if !matches!(raw, PyJson::Dict(_)) {
            return Err("settings: a JSON object".into());
        }
        Ok(Settings { raw })
    }

    pub fn from_value(v: &Value) -> Result<Settings, String> {
        Settings::parse(&v.to_string())
    }

    pub fn keys(&self) -> Vec<&str> {
        match &self.raw {
            PyJson::Dict(v) => v.iter().map(|e| e.0.as_str()).collect(),
            _ => Vec::new(),
        }
    }

    /// `c.get(k)`: None when missing (a null value is Some(Null)).
    pub fn get(&self, k: &str) -> Option<&PyJson> {
        self.raw.get(k)
    }

    /// `c[k]`.
    pub fn req(&self, k: &str) -> Result<&PyJson, String> {
        self.get(k).ok_or_else(|| format!("settings: {k:?} is missing (KeyError)"))
    }

    /// `c.get(k, d)`.
    fn get_or<'a>(&'a self, k: &str, d: &'a PyJson) -> &'a PyJson {
        self.get(k).unwrap_or(d)
    }

    /// `c.get(k, d) or d`.
    fn get_or_falsy<'a>(&'a self, k: &str, d: &'a PyJson) -> &'a PyJson {
        match self.get(k) {
            Some(v) if truthy(v) => v,
            _ => d,
        }
    }

    /// Set (or replace) a setting.
    pub fn set(&mut self, k: &str, v: PyJson) {
        if let PyJson::Dict(d) = &mut self.raw {
            if let Some(e) = d.iter_mut().find(|e| e.0 == k) {
                e.1 = v;
            } else {
                d.push((k.to_string(), v));
            }
        }
    }
}

fn val(v: &PyJson) -> Result<Value, String> {
    v.to_value()
}

/// `run.belief_keys(c, pre)` (`pre` 'selfplay' | 'eval') -> (tilt, clip, mix, fast, tilts) as
/// `games.nn_seat` gets them (its defaults when the belief is off: 0, None, 0, False, None).
#[allow(clippy::type_complexity)]
fn belief_keys(c: &Settings, pre: &str) -> Result<(f64, Option<f64>, f64, bool, Vec<(String, f64)>), String> {
    // mcts.belief_settings(cfg, pre)
    let z = PyJson::Float(0.0);
    let clip_d = PyJson::Int(20);
    let zi = PyJson::Int(0);
    let tk = format!("{pre}_belief_tilt");
    let tilt = py_float(&tk, c.get_or_falsy(&tk, &z))?;
    let clip = py_float("belief_clip", c.get_or_falsy("belief_clip", &clip_d))?;
    let mix = py_float("belief_mix", c.get_or_falsy("belief_mix", &z))?;
    let fast = py_int("belief_fast", c.get_or_falsy("belief_fast", &zi))? != 0;
    // mcts.belief_tilts(cfg, pre): checked, the zeros dropped, sorted
    let empty = PyJson::Dict(Vec::new());
    let tsk = format!("{pre}_belief_tilts");
    let t = c.get_or_falsy(&tsk, &empty);
    let tilts = check_belief_tilts(t, &tsk)?;
    let tilts: Vec<(String, f64)> = tilts.into_iter().filter(|x| x.1 > 0.0).collect();
    if tilt != 0.0 || !tilts.is_empty() {
        Ok((tilt, Some(clip), mix, fast, tilts))
    } else {
        Ok((0.0, None, 0.0, false, Vec::new()))
    }
}

/// `mcts.check_belief_tilts` -> the tilts as floats, sorted by name.
fn check_belief_tilts(t: &PyJson, what: &str) -> Result<Vec<(String, f64)>, String> {
    let PyJson::Dict(d) = t else {
        return Err(format!("{what} {}: a dict {{target: tilt}} (docs/search.md 3.8.1)", t.dumps()));
    };
    let mut out = Vec::new();
    for (k, v) in d {
        if !is_num(v) || !num_val(v).is_finite() || num_val(v) < 0.0 {
            return Err(format!("{what} {k:?}: {}: a target name and a finite number >= 0 (0 = off)", v.dumps()));
        }
        out.push((k.clone(), num_val(v)));
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}

/// `run.value_choice_keys(c, pre)` -> (worlds, temp) as `games.nn_seat` gets them (0, 0.0: off).
fn value_choice_keys(c: &Settings, pre: &str) -> Result<(PyJson, PyJson), String> {
    let (zero, zf) = (PyJson::Int(0), PyJson::Float(0.0));
    let wk = format!("{pre}_value_choice_worlds");
    let w = py_int(&wk, c.get_or_falsy(&wk, &zero))?;
    if w == 0 {
        return Ok((PyJson::Int(0), PyJson::Float(0.0)));
    }
    let tk = format!("{pre}_value_choice_temp");
    Ok((PyJson::Int(w), PyJson::Float(py_float(&tk, c.get_or_falsy(&tk, &zf))?)))
}

/// `budget.seat_keys(c)` -> (rule, floor, shape, u_mean) as `games.nn_seat` gets them (rule 'random': off, the
/// others unread).
fn budget_keys(c: &Settings) -> Result<(PyJson, PyJson, PyJson, PyJson), String> {
    let random = PyJson::Str("random".into());
    let rule = c.get_or_falsy("p_full_rule", &random).clone();
    if is_str(&rule, "random") {
        return Ok((random, PyJson::Float(0.05), PyJson::Str("linear".into()), PyJson::Null));
    }
    Ok((
        rule,
        PyJson::Float(py_float("p_full_floor", c.get_or("p_full_floor", &PyJson::Float(0.05)))?),
        c.get_or("p_full_shape", &PyJson::Str("linear".into())).clone(),
        PyJson::Float(py_float("p_full_u_mean", c.req("p_full_u_mean")?)?),
    ))
}

/// `games.nn_seat`'s arguments (Python values; the names its keywords).
struct SeatArgs {
    key: String,
    /// A setting's prefix in messages (`selfplay_` or `eval_`).
    pre: &'static str,
    sims: PyJson,
    c_puct: PyJson,
    selfplay: bool,
    alpha: PyJson,
    eps: PyJson,
    temp_moves: PyJson,
    sims_fast: PyJson,
    p_full: PyJson,
    chance_k: PyJson,
    margin_w: PyJson,
    redet: bool,
    policy_target: PyJson,
    cq_c_visit: PyJson,
    cq_c_scale: PyJson,
    sims_minor: PyJson,
    select: PyJson,
    select_min_visits: PyJson,
    select_c_visit: PyJson,
    select_c_scale: PyJson,
    root_min_visits: PyJson,
    root_min_max: PyJson,
    leaf_value_view: PyJson,
    view_samples: PyJson,
    view_sample_target: PyJson,
    #[allow(clippy::type_complexity)]
    belief: (f64, Option<f64>, f64, bool, Vec<(String, f64)>),
    root_search: PyJson,
    gumbel_m: PyJson,
    gumbel_scale: PyJson,
    eval_cache: PyJson,
    resign: (PyJson, PyJson, PyJson),
    cq_prior_w: PyJson,
    infoset_merge: bool,
    value_choice: (PyJson, PyJson),
    budget: (PyJson, PyJson, PyJson, PyJson),
}

/// The self-play seat of a run's settings, as the seat dict Python builds
/// (`Run.nn_seat(key, sims, selfplay=True)`; `sims` = `c['sims']` as given).
pub fn selfplay_seat(c: &Settings, key: &str) -> Result<Value, String> {
    let zero = PyJson::Int(0);
    let zf = PyJson::Float(0.0);
    // resign.seat_keys(c)
    let resign = if py_float("selfplay_resign_t", c.get_or_falsy("selfplay_resign_t", &zf))? > 0.0 {
        (
            PyJson::Float(py_float("selfplay_resign_t", c.req("selfplay_resign_t")?)?),
            PyJson::Int(py_int("selfplay_resign_k", c.get_or("selfplay_resign_k", &PyJson::Int(5)))?),
            PyJson::Float(py_float("selfplay_resign_noresign", c.get_or("selfplay_resign_noresign", &PyJson::Float(0.1)))?),
        )
    } else {
        (PyJson::Float(0.0), PyJson::Int(5), PyJson::Float(0.1))
    };
    let g = |k: &str, d: PyJson| c.get(k).cloned().unwrap_or(d);
    let mut seat = nn_seat(SeatArgs {
        key: key.into(),
        pre: "selfplay_",
        sims: c.req("sims")?.clone(),
        c_puct: c.req("c_puct")?.clone(),
        selfplay: true,
        alpha: c.req("alpha")?.clone(),
        eps: c.req("eps")?.clone(),
        temp_moves: c.req("temp_moves")?.clone(),
        sims_fast: c.req("sims_fast")?.clone(),
        p_full: c.req("p_full")?.clone(),
        chance_k: c.req("chance_k")?.clone(),
        margin_w: c.req("margin_w")?.clone(),
        redet: truthy(c.req("redet")?),
        policy_target: g("policy_target", PyJson::Str("visits".into())),
        cq_c_visit: g("cq_c_visit", PyJson::Float(50.0)),
        cq_c_scale: g("cq_c_scale", PyJson::Float(1.0)),
        sims_minor: c.get_or_falsy("sims_minor", &PyJson::Null).clone(),
        select: g("selfplay_select", PyJson::Str("visits".into())),
        select_min_visits: g("selfplay_select_min_visits", zero.clone()),
        select_c_visit: g("selfplay_select_c_visit", PyJson::Null),
        select_c_scale: g("selfplay_select_c_scale", PyJson::Null),
        root_min_visits: g("selfplay_root_min_visits", zero.clone()),
        root_min_max: g("root_min_visits_max_actions", PyJson::Int(4)),
        leaf_value_view: g("selfplay_leaf_value_view", PyJson::Str("mover".into())),
        view_samples: g("selfplay_view_samples", zf.clone()),
        view_sample_target: g("view_sample_target", PyJson::Str("next_q".into())),
        belief: belief_keys(c, "selfplay")?,
        root_search: g("selfplay_root_search", PyJson::Str("puct".into())),
        gumbel_m: g("gumbel_m", PyJson::Int(16)),
        gumbel_scale: g("selfplay_gumbel_scale", PyJson::Float(1.0)),
        eval_cache: g("eval_cache", zero.clone()),
        resign,
        cq_prior_w: g("cq_prior_w", PyJson::Float(1.0)),
        infoset_merge: truthy(c.get_or("selfplay_infoset_merge", &zero)),
        value_choice: value_choice_keys(c, "selfplay")?,
        budget: budget_keys(c)?,
    })?;
    // valuetags.seat_keys(c): outcome-weighted value targets (docs/az.md 89), the key only when on
    let vq = value_q_tags(c)?;
    if !vq.is_empty() {
        let list = vq.into_iter().map(|(t, v)| Value::from(vec![Value::from(t as i64), Value::from(v)])).collect::<Vec<_>>();
        seat.as_object_mut().ok_or("internal: a seat that is not a dict")?.insert("value_q_tags".into(), Value::from(list));
    }
    // fulltags.seat_keys(c): full searches at chosen decision classes (docs/az.md 91), the key only when on
    let ft = tag_setting(c, "selfplay_full_tags")?;
    if !ft.is_empty() {
        let list = ft.into_iter().map(|t| Value::from(t as i64)).collect::<Vec<_>>();
        seat.as_object_mut().ok_or("internal: a seat that is not a dict")?.insert("full_tags".into(), Value::from(list));
    }
    // escalate.seat_keys(c): the escalation trigger (docs/az.md 92), the key only when on
    if let Some(e) = escalate_keys(c)? {
        seat.as_object_mut().ok_or("internal: a seat that is not a dict")?.insert("escalate".into(), e);
    }
    Ok(seat)
}

/// `escalate.seat_keys(c)` (docs/az.md 92): selfplay_escalate on -> the seat's {neglect, share, delta, samples}
/// (int(), float(), float(), int() of the run settings, defaults 1, 0.0, 0.0, 4); off -> None.
pub fn escalate_keys(c: &Settings) -> Result<Option<Value>, String> {
    let zero = PyJson::Int(0);
    if !truthy(c.get_or("selfplay_escalate", &zero)) {
        return Ok(None);
    }
    let neglect = py_int("escalate_neglect", c.get_or("escalate_neglect", &PyJson::Int(1)))?;
    let share = py_float("escalate_neglect_share", c.get_or("escalate_neglect_share", &PyJson::Float(0.0)))?;
    let delta = py_float("escalate_delta", c.get_or("escalate_delta", &PyJson::Float(0.0)))?;
    let samples = py_int("escalate_samples", c.get_or("escalate_samples", &PyJson::Int(4)))?;
    let neglect = u32::try_from(neglect).map_err(|_| format!("escalate_neglect {neglect}: an integer >= 0"))?;
    let samples = u32::try_from(samples).map_err(|_| format!("escalate_samples {samples}: an integer in 1..64"))?;
    Ok(Some(serde_json::json!({"neglect": neglect, "share": share, "delta": delta, "samples": samples})))
}

/// `valuetags.parse(cfg['value_q_tags'])` (docs/az.md 89): 'tag:v,tag:v' -> (tag, v) sorted by tag; '' / missing ->
/// none. A malformed list, a tag outside 0..=65535, a v outside [0, 1] or a repeated tag is an error (as Python's).
pub fn value_q_tags(c: &Settings) -> Result<Vec<(u16, f64)>, String> {
    let text = match c.get("value_q_tags") {
        None | Some(PyJson::Null) => return Ok(Vec::new()),
        Some(PyJson::Str(s)) => s.clone(),
        Some(v) => return Err(format!("value_q_tags {}: a string 'tag:v,tag:v' ('' = off)", v.dumps())),
    };
    let mut out: Vec<(u16, f64)> = Vec::new();
    if text.trim().is_empty() {
        return Ok(out);
    }
    for part in text.trim().split(',') {
        let part = part.trim();
        let (t, v) = part.split_once(':').ok_or_else(|| format!("value_q_tags {text:?}: {part:?} is not tag:value_q (e.g. 2:0)"))?;
        let t: i64 = t.trim().parse().map_err(|_| format!("value_q_tags {text:?}: {part:?} is not tag:value_q (e.g. 2:0)"))?;
        let v: f64 = v.trim().parse().map_err(|_| format!("value_q_tags {text:?}: {part:?} is not tag:value_q (e.g. 2:0)"))?;
        if !(0..=0xFFFF).contains(&t) {
            return Err(format!("value_q_tags {text:?}: {part:?} is not tag:value_q with a tag in 0..65535"));
        }
        if !(0.0..=1.0).contains(&v) {
            return Err(format!("value_q_tags {text:?}: tag {t}'s value_q {v} is not in [0, 1]"));
        }
        if out.iter().any(|x| x.0 as i64 == t) {
            return Err(format!("value_q_tags {text:?}: tag {t} given twice"));
        }
        out.push((t as u16, v));
    }
    out.sort_by_key(|x| x.0);
    Ok(out)
}

/// The evaluation seat of a run's settings, as the seat dict Python builds (`Run.nn_seat(key, sims)`: the
/// seat of every evaluation match - the yardstick, random and Elo matches, zero-farm's eval jobs -: no
/// noise, no temperature, the move rule eval_select; `sims` as given, `c['eval_sims']` in an evaluation).
pub fn eval_seat(c: &Settings, key: &str, sims: &PyJson) -> Result<Value, String> {
    let zero = PyJson::Int(0);
    let g = |k: &str, d: PyJson| c.get(k).cloned().unwrap_or(d);
    nn_seat(SeatArgs {
        key: key.into(),
        pre: "eval_",
        sims: sims.clone(),
        c_puct: c.req("c_puct")?.clone(),
        selfplay: false,
        // (games.nn_seat's defaults: an evaluation seat's noise and temperature settings are never read)
        alpha: PyJson::Float(0.3),
        eps: PyJson::Float(0.25),
        temp_moves: PyJson::Int(20),
        sims_fast: PyJson::Null,
        p_full: PyJson::Float(1.0),
        chance_k: c.req("chance_k")?.clone(),
        margin_w: c.req("margin_w")?.clone(),
        redet: truthy(c.req("redet")?),
        policy_target: PyJson::Str("visits".into()),
        cq_c_visit: g("cq_c_visit", PyJson::Float(50.0)),
        cq_c_scale: g("cq_c_scale", PyJson::Float(1.0)),
        sims_minor: PyJson::Null,
        select: g("eval_select", PyJson::Str("visits".into())),
        select_min_visits: g("eval_select_min_visits", zero.clone()),
        select_c_visit: g("eval_select_c_visit", PyJson::Null),
        select_c_scale: g("eval_select_c_scale", PyJson::Null),
        root_min_visits: g("eval_root_min_visits", zero.clone()),
        root_min_max: g("root_min_visits_max_actions", PyJson::Int(4)),
        leaf_value_view: g("eval_leaf_value_view", PyJson::Str("mover".into())),
        view_samples: PyJson::Float(0.0),
        view_sample_target: PyJson::Str("next_q".into()),
        belief: belief_keys(c, "eval")?,
        root_search: g("eval_root_search", PyJson::Str("puct".into())),
        gumbel_m: g("gumbel_m", PyJson::Int(16)),
        gumbel_scale: g("eval_gumbel_scale", PyJson::Float(0.0)),
        eval_cache: g("eval_cache", zero.clone()),
        resign: (PyJson::Float(0.0), PyJson::Int(5), PyJson::Float(0.1)),
        cq_prior_w: PyJson::Float(1.0),
        infoset_merge: truthy(c.get_or("eval_infoset_merge", &zero)),
        value_choice: value_choice_keys(c, "eval")?,
        budget: (PyJson::Str("random".into()), PyJson::Float(0.05), PyJson::Str("linear".into()), PyJson::Null),
    })
}

/// `games.nn_seat`: its checks in its order, then the dict (key for key, type for type).
fn nn_seat(a: SeatArgs) -> Result<Value, String> {
    let pre = a.pre;
    let (select, select_min_visits, policy_target, cq_prior_w) = (&a.select, &a.select_min_visits, &a.policy_target, &a.cq_prior_w);
    let (root_search, gumbel_m, gumbel_scale, root_min_visits, root_min_max) = (&a.root_search, &a.gumbel_m, &a.gumbel_scale, &a.root_min_visits, &a.root_min_max);
    let (select_c_visit, select_c_scale, leaf_value_view, view_samples, view_sample_target) = (&a.select_c_visit, &a.select_c_scale, &a.leaf_value_view, &a.view_samples, &a.view_sample_target);
    let (cq_c_visit, cq_c_scale, eval_cache, infoset_merge) = (&a.cq_c_visit, &a.cq_c_scale, &a.eval_cache, a.infoset_merge);
    let (belief_tilt, belief_clip, belief_mix, belief_fast, belief_tilts) = (a.belief.0, a.belief.1, a.belief.2, a.belief.3, &a.belief.4);
    let (resign_t, resign_k, resign_noresign) = (&a.resign.0, &a.resign.1, &a.resign.2);
    let (vc_worlds, vc_temp) = (&a.value_choice.0, &a.value_choice.1);

    // ---- games.nn_seat's checks, in its order
    // mcts.check_select
    if !(is_str(select, "visits") || is_str(select, "cq")) {
        return Err(format!("select {}: one of ('visits', 'cq')", select.dumps()));
    }
    if !is_int(select_min_visits) || num_val(select_min_visits) < 0.0 {
        return Err(format!("select_min_visits {}: an integer >= 0", select_min_visits.dumps()));
    }
    if is_str(select, "visits") && truthy(select_min_visits) {
        return Err(format!("select_min_visits {}: a guard of select 'cq' ('visits' has none)", select_min_visits.dumps()));
    }
    // mcts.check_cq_prior_w
    if !is_num(cq_prior_w) || !(num_val(cq_prior_w) > 0.0 && num_val(cq_prior_w) <= 1.0) {
        return Err(format!("cq_prior_w {}: the prior's exponent in the 'cq' target, in (0, 1] (1 = off)", cq_prior_w.dumps()));
    }
    if !eq_num(cq_prior_w, 1.0) && !is_str(policy_target, "cq") {
        return Err(format!("cq_prior_w {}: a setting of policy_target 'cq' ({} has no prior term)", cq_prior_w.dumps(), policy_target.dumps()));
    }
    // mcts.check_root_search (gumbel_c_visit / _c_scale: None)
    if !(is_str(root_search, "puct") || is_str(root_search, "gumbel")) {
        return Err(format!("root_search {}: one of ('puct', 'gumbel')", root_search.dumps()));
    }
    if !is_int(gumbel_m) || num_val(gumbel_m) < 1.0 {
        return Err(format!("gumbel_m {}: an integer >= 1", gumbel_m.dumps()));
    }
    if !matches!(gumbel_scale, PyJson::Null) && (!is_num(gumbel_scale) || !num_val(gumbel_scale).is_finite() || num_val(gumbel_scale) < 0.0) {
        return Err(format!("gumbel_scale {}: a finite number >= 0", gumbel_scale.dumps()));
    }
    if is_str(root_search, "gumbel") && truthy(root_min_visits) {
        return Err("root_min_visits with root_search 'gumbel': exclusive (sequential halving already visits every considered option; docs/search.md 3.7)".into());
    }
    // mcts.check_select_transform
    for (name, x) in [("c_visit", select_c_visit), ("c_scale", select_c_scale)] {
        if matches!(x, PyJson::Null) {
            continue;
        }
        if !is_num(x) || !num_val(x).is_finite() || num_val(x) < 0.0 {
            return Err(format!("select_{name} {}: a finite number >= 0 (unset: cq_{name})", x.dumps()));
        }
        if is_str(select, "visits") {
            return Err(format!("select_{name} {}: a setting of select 'cq' ('visits' has no completed-Q transform)", x.dumps()));
        }
    }
    // mcts.check_root_min
    if !is_int(root_min_visits) || num_val(root_min_visits) < 0.0 {
        return Err(format!("root_min_visits {}: an integer >= 0 (0 = off)", root_min_visits.dumps()));
    }
    if !is_int(root_min_max) || num_val(root_min_max) < 2.0 {
        return Err(format!("root_min_visits_max_actions {}: an integer >= 2", root_min_max.dumps()));
    }
    // mcts.check_leaf_view
    if !(is_str(leaf_value_view, "mover") || is_str(leaf_value_view, "root")) {
        return Err(format!("leaf_value_view {}: one of ('mover', 'root')", leaf_value_view.dumps()));
    }
    if !is_num(view_samples) || !(0.0..=1.0).contains(&num_val(view_samples)) {
        return Err(format!("view_samples {}: a share in [0, 1] (0 = off)", view_samples.dumps()));
    }
    if !(is_str(view_sample_target, "next_q") || is_str(view_sample_target, "z")) {
        return Err(format!("view_sample_target {}: one of ('next_q', 'z')", view_sample_target.dumps()));
    }
    // mcts.check_belief (the values are floats already)
    if !(belief_tilt.is_finite() && belief_tilt >= 0.0) {
        return Err(format!("belief_tilt {belief_tilt}: a finite number >= 0 (0 = off)"));
    }
    if let Some(cl) = belief_clip {
        if !(cl.is_finite() && cl >= 1.0) {
            return Err(format!("belief_clip {cl}: a finite number >= 1 (every weight in [1/clip, clip])"));
        }
    }
    if !(belief_mix.is_finite() && (0.0..1.0).contains(&belief_mix)) {
        return Err(format!("belief_mix {belief_mix}: a share in [0, 1) of the simulations dealt uniformly (1 would make belief_tilt a no-op: set it to 0)"));
    }
    // (check_belief_tilts: done by belief_keys; `if v` drops none: they are > 0)
    // mcts.check_merge (a bool)
    if infoset_merge && !is_str(leaf_value_view, "root") {
        return Err("infoset_merge: needs leaf_value_view 'root' (a merged node of another seat is valued from the root decider's view; docs/search.md 3.16)".into());
    }
    // mcts.check_value_choice
    let wv = num_val(vc_worlds);
    if wv.trunc() != wv || !(0.0..=VALUE_CHOICE_MAX_WORLDS).contains(&wv) {
        return Err(format!("value_choice_worlds {}: worlds per option, an integer in [0, 1024] (0 = off)", vc_worlds.dumps()));
    }
    let tv = num_val(vc_temp);
    if !(tv.is_finite() && tv >= 0.0) {
        return Err(format!("value_choice_temp {}: a temperature >= 0 (0: the best mean value)", vc_temp.dumps()));
    }
    // eval_cache: `int(eval_cache) != eval_cache or eval_cache < 0`
    let ec = py_int("eval_cache", eval_cache)?;
    if (ec as f64) != num_val(eval_cache) || num_val(eval_cache) < 0.0 {
        return Err(format!("eval_cache {}: answers per game, an integer >= 0 (0 = off)", eval_cache.dumps()));
    }
    // resign.check_values (the values are numbers already)
    let (rt, rk, rn) = (num_val(resign_t), resign_k, num_val(resign_noresign));
    if !(0.0..0.5).contains(&rt) {
        return Err(format!("resign_t {rt}: a threshold in [0, 0.5) (0 = off; a search is decided when a seat's root win estimate is >= 1 - t)"));
    }
    if num_val(rk) < 1.0 {
        return Err(format!("resign_k {}: an integer >= 1 (consecutive decided full searches)", rk.dumps()));
    }
    if !(0.0..=1.0).contains(&rn) {
        return Err(format!("resign_noresign {rn}: a share in [0, 1] of the games that never resign"));
    }
    if truthy(resign_t) && !a.selfplay {
        return Err(format!("resign_t {rt}: a self-play seat only (evaluations play their games out)"));
    }
    // budget.check_values (docs/search.md 3.21)
    let (b_rule, b_floor, b_shape, b_mean) = (&a.budget.0, &a.budget.1, &a.budget.2, &a.budget.3);
    if !(is_str(b_rule, "random") || is_str(b_rule, "prior_uncertainty")) {
        return Err(format!("p_full_rule {}: one of ('random', 'prior_uncertainty')", b_rule.dumps()));
    }
    let budget_on = is_str(b_rule, "prior_uncertainty");
    if budget_on {
        if !truthy(&a.sims_fast) {
            return Err("p_full_rule 'prior_uncertainty': a playout-cap seat's (sims_fast)".into());
        }
        if !(is_str(b_shape, "linear") || is_str(b_shape, "sqrt") || is_str(b_shape, "square")) {
            return Err(format!("p_full_shape {}: one of ('linear', 'sqrt', 'square')", b_shape.dumps()));
        }
        let pf = num_val(&a.p_full);
        if !is_num(&a.p_full) || !(pf > 0.0 && pf <= 1.0) {
            return Err(format!("p_full {}: in (0, 1] with p_full_rule 'prior_uncertainty'", a.p_full.dumps()));
        }
        let fl = num_val(b_floor);
        if !(0.0..=pf).contains(&fl) {
            return Err(format!("p_full_floor {}: a share in [0, p_full {pf}] (every decision's least chance of a full search)", b_floor.dumps()));
        }
        let um = num_val(b_mean);
        if !(um.is_finite() && um > 0.0) {
            return Err(format!("p_full_u_mean {}: the mean > 0 of g(u) over the self-play decisions (measure it: selfplay.budget.g_mean; docs/az.md 60)", b_mean.dumps()));
        }
        if is_str(root_search, "gumbel") {
            return Err("p_full_rule 'prior_uncertainty': not built for root_search 'gumbel'".into());
        }
    }

    // ---- the dict
    let mut d = Map::new();
    d.insert("key".into(), Value::String(a.key.clone()));
    d.insert("sims".into(), val(&a.sims)?);
    d.insert("c_puct".into(), val(&a.c_puct)?);
    d.insert("selfplay".into(), Value::Bool(a.selfplay));
    d.insert("alpha".into(), val(&a.alpha)?);
    d.insert("eps".into(), val(&a.eps)?);
    d.insert("temp_moves".into(), val(&a.temp_moves)?);
    d.insert("sims_fast".into(), val(&a.sims_fast)?);
    d.insert("p_full".into(), val(&a.p_full)?);
    d.insert("chance_k".into(), val(&a.chance_k)?);
    d.insert("margin_w".into(), val(&a.margin_w)?);
    d.insert("redet".into(), Value::Bool(a.redet));
    let f = |x: f64| serde_json::Number::from_f64(x).map(Value::Number).ok_or_else(|| format!("{x}: not a finite number"));
    // mcts.select_transform (computed unconditionally: float(None) fails as in Python)
    let sel = (
        py_float(&format!("{pre}select_c_visit / cq_c_visit"), if matches!(select_c_visit, PyJson::Null) { cq_c_visit } else { select_c_visit })?,
        py_float(&format!("{pre}select_c_scale / cq_c_scale"), if matches!(select_c_scale, PyJson::Null) { cq_c_scale } else { select_c_scale })?,
    );
    if !is_str(policy_target, "visits") {
        d.insert("policy_target".into(), val(policy_target)?);
        d.insert("cq_c_visit".into(), f(py_float("cq_c_visit", cq_c_visit)?)?);
        d.insert("cq_c_scale".into(), f(py_float("cq_c_scale", cq_c_scale)?)?);
    } else if !is_str(select, "visits") {
        d.insert("cq_c_visit".into(), f(sel.0)?);
        d.insert("cq_c_scale".into(), f(sel.1)?);
    }
    if !is_str(select, "visits") {
        d.insert("select".into(), val(select)?);
        d.insert("select_min_visits".into(), Value::from(py_int(&format!("{pre}select_min_visits"), select_min_visits)? as i64));
        if !is_str(policy_target, "visits") && sel != (py_float("cq_c_visit", cq_c_visit)?, py_float("cq_c_scale", cq_c_scale)?) {
            d.insert("select_c_visit".into(), f(sel.0)?);
            d.insert("select_c_scale".into(), f(sel.1)?);
        }
    }
    if truthy(&a.sims_minor) {
        d.insert("sims_minor".into(), Value::from(py_int("sims_minor", &a.sims_minor)? as i64));
    }
    if truthy(root_min_visits) {
        d.insert("root_min_visits".into(), Value::from(py_int(&format!("{pre}root_min_visits"), root_min_visits)? as i64));
        d.insert("root_min_visits_max_actions".into(), Value::from(py_int("root_min_visits_max_actions", root_min_max)? as i64));
    }
    if !is_str(leaf_value_view, "mover") {
        d.insert("leaf_value_view".into(), val(leaf_value_view)?);
    }
    if truthy(view_samples) {
        d.insert("view_samples".into(), f(py_float(&format!("{pre}view_samples"), view_samples)?)?);
        d.insert("view_sample_target".into(), val(view_sample_target)?);
    }
    if belief_tilt != 0.0 || !belief_tilts.is_empty() {
        d.insert("belief_tilt".into(), f(belief_tilt)?);
        d.insert("belief_clip".into(), f(belief_clip.unwrap_or(BELIEF_CLIP))?);
        d.insert("belief_mix".into(), f(belief_mix)?);
        d.insert("belief_fast".into(), Value::Bool(belief_fast));
        if !belief_tilts.is_empty() {
            let mut t = Map::new();
            for (k, x) in belief_tilts {
                t.insert(k.clone(), f(*x)?);
            }
            d.insert("belief_tilts".into(), Value::Object(t));
        }
    }
    if is_str(root_search, "gumbel") {
        let (cv, cs) = if is_str(policy_target, "cq") { (py_float("cq_c_visit", cq_c_visit)?, py_float("cq_c_scale", cq_c_scale)?) } else { sel };
        d.insert("root_search".into(), Value::String("gumbel".into()));
        d.insert("gumbel_m".into(), Value::from(py_int("gumbel_m", gumbel_m)? as i64));
        d.insert("gumbel_scale".into(), f(py_float(&format!("{pre}gumbel_scale"), gumbel_scale)?)?);
        d.insert("gumbel_c_visit".into(), f(cv)?);
        d.insert("gumbel_c_scale".into(), f(cs)?);
    }
    if truthy(eval_cache) {
        d.insert("eval_cache".into(), Value::from(ec as i64));
    }
    if truthy(resign_t) {
        d.insert("resign_t".into(), f(num_val(resign_t))?);
        d.insert("resign_k".into(), Value::from(py_int("resign_k", resign_k)? as i64));
        d.insert("resign_noresign".into(), f(num_val(resign_noresign))?);
    }
    if !eq_num(cq_prior_w, 1.0) {
        d.insert("cq_prior_w".into(), f(py_float("cq_prior_w", cq_prior_w)?)?);
    }
    if infoset_merge {
        d.insert("infoset_merge".into(), Value::Bool(true));
    }
    if truthy(vc_worlds) {
        d.insert("value_choice_worlds".into(), Value::from(py_int("value_choice_worlds", vc_worlds)? as i64));
        d.insert("value_choice_temp".into(), f(num_val(vc_temp))?);
    }
    if budget_on {
        d.insert("p_full_rule".into(), val(b_rule)?);
        d.insert("p_full_floor".into(), f(num_val(b_floor))?);
        d.insert("p_full_shape".into(), val(b_shape)?);
        d.insert("p_full_u_mean".into(), f(num_val(b_mean))?);
    }
    Ok(Value::Object(d))
}

/// `run.aux_settings(cfg, info)`: whether a run records its game's auxiliary targets (a weight
/// `aux_<target>_w` > 0 of one of the game's targets; the game package declares the engine's
/// targets, which Python checks).
pub fn aux_on(c: &Settings, info: &GameInfo) -> Result<bool, String> {
    let z = PyJson::Float(0.0);
    let mut on = false;
    for (name, _) in &info.aux {
        let k = format!("aux_{name}_w");
        if py_float(&k, c.get_or_falsy(&k, &z))? > 0.0 {
            on = true;
        }
    }
    // run.reader_settings: a reader on needs its target's weight
    for (name, _) in &info.aux {
        let r = format!("reader_{name}");
        if py_int(&r, c.get_or_falsy(&r, &PyJson::Int(0)))? != 0 {
            let k = format!("aux_{name}_w");
            if py_float(&k, c.get_or_falsy(&k, &z))? <= 0.0 {
                return Err(format!("{r} 1 needs {k} > 0: its target's auxiliary loss trains the reader (docs/az.md 36)"));
            }
        }
    }
    Ok(on)
}

/// `spec_json(c['spec'])`: '' or None -> "{}", a string as it is, else Python's `json.dumps`.
pub fn spec_of(c: &Settings) -> Result<String, String> {
    let s = c.req("spec")?;
    Ok(match s {
        PyJson::Null => "{}".into(),
        PyJson::Str(t) if t.is_empty() => "{}".into(),
        PyJson::Str(t) => t.clone(),
        other => other.dumps(),
    })
}

fn usize_of(c: &Settings, k: &str) -> Result<usize, String> {
    match c.req(k)? {
        PyJson::Bool(b) => Ok(*b as usize),
        PyJson::Int(i) => usize::try_from(*i).map_err(|_| format!("{k} {i}: out of range")),
        v => Err(format!("{k} {}: an integer", v.dumps())),
    }
}

/// A seat of an eval job (zero-farm PROTOCOL.md 5.2): a network, by its generation in the job's `models` - playing the
/// job's evaluation settings, or with a `set` of its own (docs/az.md 68) -, or a built-in bot of the game.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EvalSeat {
    Net(u32),
    /// `{"net": <gen>, "set": {<setting>: <value>, ...}}`: a network seat whose evaluation settings differ from the job's
    /// by these (keys of [`SEAT_READS`]: what its `Run.nn_seat(key, eval_sims)` reads) - the seat's settings are the job's
    /// with the set over them (Python's `dict(settings, **set)`). The set as compact JSON with its keys sorted (the job
    /// line's parser holds objects so; the result rows write it this way).
    NetSet(u32, String),
    Bot(String),
}

/// The settings a network seat of an evaluation reads (`Run.nn_seat(key, c['eval_sims'])` and `eval_sims` itself): what
/// an eval job seat's `set` may carry (docs/az.md 68) - every other key of a set is refused (a setting of the match, an
/// unknown one, a Python-only feature). zero-core's tests/test_seat_settings.py checks it against what Run.nn_seat reads
/// and against zero.seat_settings.SEAT_KEYS.
pub const SEAT_READS: &[&str] = &[
    "eval_sims", "c_puct", "chance_k", "margin_w", "redet", "cq_c_visit", "cq_c_scale", "eval_select", "eval_select_min_visits",
    "eval_select_c_visit", "eval_select_c_scale", "eval_root_min_visits", "root_min_visits_max_actions", "eval_leaf_value_view",
    "eval_root_search", "gumbel_m", "eval_gumbel_scale", "eval_cache", "eval_infoset_merge", "eval_belief_tilt", "belief_clip",
    "belief_mix", "belief_fast", "eval_belief_tilts", "eval_value_choice_worlds", "eval_value_choice_temp",
];

fn net_gen(v: &Value, g: &Value) -> Result<u32, String> {
    match g.as_u64() {
        Some(g) if g <= u32::MAX as u64 => Ok(g as u32),
        _ => Err(format!("seat {v}: net is a checkpoint generation (an integer >= 0)")),
    }
}

impl EvalSeat {
    /// `{"net": <gen>}`, `{"net": <gen>, "set": {...}}` or `{"bot": "<name>"}` (nothing else in it); an external bot
    /// (`ext:<name>`, a process on the desktop) is refused, as is a set that is empty, not an object, on a bot, or names a
    /// key outside [`SEAT_READS`].
    pub fn parse(v: &Value) -> Result<EvalSeat, String> {
        let o = v.as_object().ok_or_else(|| format!("seat {v}: {{\"net\": <gen>}} or {{\"bot\": <name>}}"))?;
        if let Some(set) = o.get("set") {
            if o.len() != 2 || !o.contains_key("net") {
                return Err(format!("seat {v}: a set goes with a network seat only: {{\"net\": <gen>, \"set\": {{<setting>: <value>}}}}"));
            }
            let g = net_gen(v, &o["net"])?;
            let m = set.as_object().ok_or_else(|| format!("seat {v}: set is an object {{<setting>: <value>}} (docs/az.md 68)"))?;
            if m.is_empty() {
                return Err(format!("seat {v}: an empty set (leave it out: the seat plays the job's settings)"));
            }
            if let Some(k) = m.keys().find(|k| !SEAT_READS.contains(&k.as_str())) {
                return Err(format!(
                    "seat {v}: {k:?} is not a seat setting - a seat's set holds only settings its evaluation seat reads (Run.nn_seat: {}; docs/az.md 68)",
                    SEAT_READS.join(", ")
                ));
            }
            return Ok(EvalSeat::NetSet(g, set.to_string()));
        }
        if o.len() != 1 {
            return Err(format!("seat {v}: one key, net or bot (and a network seat's set)"));
        }
        match (o.get("net"), o.get("bot")) {
            (Some(g), None) => Ok(EvalSeat::Net(net_gen(v, g)?)),
            (None, Some(Value::String(b))) if b.starts_with("ext:") => Err(format!("seat {v}: an external bot ({b}) runs on the desktop, not in a worker (zero.run's ext: players)")),
            (None, Some(Value::String(b))) if !b.is_empty() => Ok(EvalSeat::Bot(b.clone())),
            _ => Err(format!("seat {v}: {{\"net\": <gen>}} or {{\"bot\": <name>}}")),
        }
    }

    /// The network generation of a network seat (with or without a set).
    pub fn net(&self) -> Option<u32> {
        match self {
            EvalSeat::Net(g) | EvalSeat::NetSet(g, _) => Some(*g),
            EvalSeat::Bot(_) => None,
        }
    }

    /// The seat's set as Python values (None: no set).
    pub fn set_pyjson(&self) -> Option<PyJson> {
        match self {
            // (the set's text is serde_json's of a parsed object: it parses)
            EvalSeat::NetSet(_, s) => Some(PyJson::parse(s).expect("a seat's set is a JSON object")),
            _ => None,
        }
    }

    /// The settings this seat's evaluation seat reads: the job's `c`, with the seat's set over them.
    pub fn settings(&self, c: &Settings) -> Settings {
        let mut out = c.clone();
        if let Some(PyJson::Dict(d)) = self.set_pyjson() {
            for (k, x) in d {
                out.set(&k, x);
            }
        }
        out
    }

    /// The seat as the result rows write it (`json.dumps(seat, separators=(',', ':'))` of the seat with its keys sorted:
    /// zero.farm_eval.check_seats' canonical form).
    pub fn pyjson(&self) -> PyJson {
        match self {
            EvalSeat::Net(g) => PyJson::Dict(vec![("net".into(), PyJson::Int(*g as i128))]),
            EvalSeat::NetSet(g, _) => PyJson::Dict(vec![("net".into(), PyJson::Int(*g as i128)), ("set".into(), self.set_pyjson().expect("a set"))]),
            EvalSeat::Bot(b) => PyJson::Dict(vec![("bot".into(), PyJson::Str(b.clone()))]),
        }
    }
}

/// The settings an evaluation match reads (`Run.nn_seat(key, c['eval_sims'])`, `Run.driver(seats, seed,
/// conc=..., paired=...)` with the run's `eval_spec`); every other run setting is unused by an eval job.
/// zero-core's tests/test_worker_settings.py checks the list against what those functions read.
pub const EVAL_READS: &[&str] = &[
    "game", "game_layout", "eval_spec", "conc", "threads", "groups", "max_steps", "sparse", "eval_sims", "c_puct", "chance_k", "margin_w",
    "redet", "cq_c_visit", "cq_c_scale", "eval_select", "eval_select_min_visits", "eval_select_c_visit",
    "eval_select_c_scale", "eval_root_min_visits", "root_min_visits_max_actions", "eval_leaf_value_view",
    "eval_root_search", "gumbel_m", "eval_gumbel_scale", "eval_cache", "eval_infoset_merge", "eval_belief_tilt",
    "belief_clip", "belief_mix", "belief_fast", "eval_belief_tilts", "eval_value_choice_worlds", "eval_value_choice_temp",
    "eval_trace",
];

/// The eval setting `eval_trace` (docs/az.md 50): the job's rows carry their games' records (`evaljob` module docs).
/// Python's `bool(c.get('eval_trace', 0))`: missing or falsy = off; a value that is not a bool or a number refused.
pub fn eval_trace_of(c: &Settings) -> Result<bool, String> {
    match c.get("eval_trace") {
        None | Some(PyJson::Null) => Ok(false),
        Some(v @ (PyJson::Bool(_) | PyJson::Int(_) | PyJson::Float(_))) => Ok(truthy(v)),
        Some(v) => Err(format!("eval_trace {}: 0 / 1 (an eval job's rows carry their games' records)", v.dumps())),
    }
}

/// The evaluation games' spec: the run's `eval_spec` (`zero.games.spec_json`: a dict as `json.dumps` writes
/// it). Python falls back to the game package's `eval_specs` hook (Python code) when it is unset, so an eval
/// job needs it set: the desktop resolves it (zero.farm_h2h does: `Run.driver`'s rule).
pub fn eval_spec_of(c: &Settings) -> Result<String, String> {
    match c.get("eval_spec") {
        Some(PyJson::Str(t)) if !t.is_empty() => Ok(t.clone()),
        Some(v @ PyJson::Dict(d)) if !d.is_empty() => Ok(v.dumps()),
        Some(v) if truthy(v) => Err(format!("eval_spec {}: a spec (JSON text or an object)", v.dumps())),
        _ => Err("eval_spec is unset: an evaluation plays the game package's eval spec (its Python eval_specs hook, \
                  `Run.driver`), which a worker cannot run - the desktop resolves it into the settings (zero.farm_h2h does)"
            .into()),
    }
}

/// A root-view-only game's (`GameInfo::root_view_only`, docs/az.md 93) network seat must search with leaf_value_view
/// 'root': a job whose settings give 'mover' (`setting`: the run setting it came from) is refused before it plays.
fn root_view_check(info: &GameInfo, seat: &Value, setting: &str) -> Result<(), String> {
    let view = seat.get("leaf_value_view").and_then(|v| v.as_str()).unwrap_or("mover");
    if info.root_view_only && view != "root" {
        return Err(zero_search::dynapi::root_view_refusal(info.name, &format!("the job's {setting} {view:?}")));
    }
    Ok(())
}

/// The driver Python's `Run.play_match` builds for an evaluation of `games` games between `seats` (game g:
/// `seats` for even g, reversed for odd g; a network seat is `Run.nn_seat(key, c['eval_sims'])` with key 'm'
/// in `seats[0]` and 'o' in `seats[1]` - a seat with a set the same of the settings with its set over them (docs/az.md
/// 68) -, a bot `G.seat_dict(name)`): `Run.driver(table, seed, conc=min(conc,
/// games), paired=paired)` - a fixed table of game ids 0..games, the run's eval spec, threads, groups,
/// max_steps and sparse (`conc`, `threads`, `groups`: a job's own over the run's). The eval job plays it as
/// [`eval_lease_cfg`] does.
#[allow(clippy::too_many_arguments)]
pub fn eval_driver_cfg(c: &Settings, info: &GameInfo, seats: &[EvalSeat], games: u64, seed: u64, paired: bool, conc: Option<usize>, threads: Option<usize>, groups: Option<usize>) -> Result<DriverCfg, String> {
    if seats.len() != 2 {
        return Err(format!("an eval job has 2 seats (got {}): a match of two players, seats swapped between games", seats.len()));
    }
    if !(info.min_players..=info.max_players).contains(&2) {
        return Err(format!("{}: {}..{} players, an evaluation match has 2", info.name, info.min_players, info.max_players));
    }
    let sims = c.req("eval_sims")?;
    let mut dicts = Vec::with_capacity(2);
    for (k, s) in seats.iter().enumerate() {
        dicts.push(match s {
            EvalSeat::Net(_) => eval_seat(c, ["m", "o"][k], sims)?,
            // (a seat with its own settings: Run.nn_seat(key, eval_sims) of the job's settings with its set over them)
            EvalSeat::NetSet(..) => {
                let cs = s.settings(c);
                eval_seat(&cs, ["m", "o"][k], cs.req("eval_sims")?).map_err(|e| format!("seat {} ({}): {e}", k, s.pyjson().dumps_compact()))?
            }
            EvalSeat::Bot(b) => {
                if !info.bots.contains(&b.as_str()) {
                    return Err(format!("bot {b:?}: {}'s built-in bots are {:?}", info.name, info.bots));
                }
                serde_json::json!({"bot": b})
            }
        });
        if s.net().is_some() {
            root_view_check(info, dicts.last().unwrap(), &format!("seat {k}: eval_leaf_value_view"))?;
        }
    }
    let table: Vec<Vec<Value>> = (0..games).map(|g| if g % 2 == 0 { vec![dicts[0].clone(), dicts[1].clone()] } else { vec![dicts[1].clone(), dicts[0].clone()] }).collect();
    let conc = conc.unwrap_or(usize_of(c, "conc")?).min(games.max(1) as usize);
    let args = DriverArgs {
        spec: eval_spec_of(c)?,
        concurrency: conc,
        seed,
        record: false,
        threads: match threads {
            Some(t) => t,
            None => usize_of(c, "threads")?,
        },
        groups: match groups {
            Some(g) => g,
            None => usize_of(c, "groups")?,
        },
        max_steps: usize_of(c, "max_steps")? as u64,
        rolling: false,
        net: 0,
        queue_only: false,
        move_log: 0,
        aux: false,
        paired,
        sparse: truthy(c.get("sparse").unwrap_or(&PyJson::Null)),
        max_row_tokens: None,
    };
    driver_cfg(&table, None, None, args)
}

/// The driver an eval job plays a lease with: [`eval_driver_cfg`]'s match as a rolling queue_only driver whose
/// table is its first two rows (game gid takes row gid % 2: the match's seats for every game id) and sparse
/// rows (the graph reads them; the same rows). With every game's setup (the eval spec) queued before its
/// first resume and `set_first_gid(gid_base)` it plays games gid_base.. of the match - with one group the
/// fixed table's batches in its order (zero_search `a_queued_rolling_driver_plays_a_fixed_tables_match_
/// batch_for_batch`, docs/search.md 2.16).
pub fn eval_lease_cfg(mut m: DriverCfg) -> DriverCfg {
    m.games.truncate(2);
    if m.games.len() == 1 {
        let r: Vec<u16> = m.games[0].iter().rev().copied().collect();
        m.games.push(r);
    }
    m.rolling = true;
    m.queue_only = true;
    m.sparse = true;
    m
}

/// The driver's `branch` setting of a run's settings (zero-core `forks.Forks.branch`, docs/az.md 24 and 72): None
/// while `selfplay_branch` is 0; the uniform rule's {p, moves, temp, differ} or the near-tie rule's {p, rule, eps,
/// n_min, p_min, q_lo, q_hi} or the kind rule's {p, rule, tags} (docs/az.md 89), each value converted as Python's
/// `float()` / `int()` / `bool(int())` do. A setting of the rule not in play, away from its default, is refused
/// (`forks.check_settings`).
pub fn branch_of(c: &Settings) -> Result<Option<Value>, String> {
    let p = py_float("selfplay_branch", c.get_or_falsy("selfplay_branch", &PyJson::Float(0.0)))?;
    if p <= 0.0 {
        return Ok(None);
    }
    let f = |k: &str, d: f64| -> Result<f64, String> { py_float(k, c.get_or(k, &PyJson::Float(d))) };
    let i = |k: &str, d: i64| -> Result<i128, String> { py_int(k, c.get_or(k, &PyJson::Int(d as i128))) };
    let rule = match c.get_or_falsy("selfplay_branch_rule", &PyJson::Null) {
        PyJson::Null => "uniform".to_string(),
        PyJson::Str(r) => r.clone(),
        v => return Err(format!("selfplay_branch_rule {}: a string ('uniform', 'neartie' or 'kind')", v.dumps())),
    };
    const UNIFORM: [(&str, f64); 3] = [("selfplay_branch_moves", 3.0), ("selfplay_branch_temp", 2.0), ("selfplay_branch_differ", 0.0)];
    const NEARTIE: [(&str, f64); 5] = [("selfplay_branch_eps", 0.02), ("selfplay_branch_n_min", 4.0), ("selfplay_branch_p_min", 0.02), ("selfplay_branch_q_lo", 0.1), ("selfplay_branch_q_hi", 0.9)];
    let moved = |ks: &[(&str, f64)]| -> Vec<String> { ks.iter().filter(|(k, d)| c.get(k).is_some_and(|v| !eq_num(v, *d))).map(|(k, _)| k.to_string()).collect() };
    let mut b = Map::new();
    b.insert("p".into(), Value::from(p));
    let tags = branch_tags(c)?;
    if rule != "kind" && !tags.is_empty() {
        return Err(format!("selfplay_branch_tags: a setting of selfplay_branch_rule kind (the rule is {rule:?})"));
    }
    match rule.as_str() {
        "kind" => {
            let mut bad = moved(&UNIFORM);
            bad.extend(moved(&NEARTIE));
            if !bad.is_empty() {
                return Err(format!("selfplay_branch_rule kind: {} are the other rules' settings: leave them at their defaults", bad.join(", ")));
            }
            if tags.is_empty() {
                return Err("selfplay_branch_rule kind: selfplay_branch_tags names no decision class".into());
            }
            b.insert("rule".into(), Value::from("kind"));
            b.insert("tags".into(), Value::from(tags.into_iter().map(|t| Value::from(t as i64)).collect::<Vec<_>>()));
        }
        "neartie" => {
            let bad = moved(&UNIFORM);
            if !bad.is_empty() {
                return Err(format!("selfplay_branch_rule neartie: {} are the uniform rule's settings: leave them at their defaults", bad.join(", ")));
            }
            b.insert("rule".into(), Value::from("neartie"));
            b.insert("eps".into(), Value::from(f("selfplay_branch_eps", 0.02)?));
            b.insert("n_min".into(), Value::from(i("selfplay_branch_n_min", 4)? as i64));
            b.insert("p_min".into(), Value::from(f("selfplay_branch_p_min", 0.02)?));
            b.insert("q_lo".into(), Value::from(f("selfplay_branch_q_lo", 0.1)?));
            b.insert("q_hi".into(), Value::from(f("selfplay_branch_q_hi", 0.9)?));
        }
        "uniform" => {
            let bad = moved(&NEARTIE);
            if !bad.is_empty() {
                return Err(format!("{}: settings of selfplay_branch_rule neartie (the rule is 'uniform')", bad.join(", ")));
            }
            b.insert("moves".into(), Value::from(i("selfplay_branch_moves", 3)? as i64));
            b.insert("temp".into(), Value::from(f("selfplay_branch_temp", 2.0)?));
            let d = c.get_or_falsy("selfplay_branch_differ", &PyJson::Int(0));
            b.insert("differ".into(), Value::from(py_int("selfplay_branch_differ", d)? != 0));
        }
        r => return Err(format!("selfplay_branch_rule {r:?}: one of uniform, neartie, kind")),
    }
    Ok(Some(Value::Object(b)))
}

/// `forks.parse_tags(cfg['selfplay_branch_tags'])` (docs/az.md 89): '2' / '2,43' -> sorted distinct tags; '' / missing
/// -> none; anything else an error (as Python's).
fn branch_tags(c: &Settings) -> Result<Vec<u16>, String> {
    tag_setting(c, "selfplay_branch_tags")
}

/// A run setting of decision tags (`forks.parse_tags(cfg[name], name)`: selfplay_branch_tags, selfplay_full_tags):
/// '2' / '2,43' -> sorted distinct tags; '' / missing -> none; anything else an error (as Python's).
pub fn tag_setting(c: &Settings, name: &str) -> Result<Vec<u16>, String> {
    let text = match c.get(name) {
        None | Some(PyJson::Null) => return Ok(Vec::new()),
        Some(PyJson::Str(s)) => s.clone(),
        Some(v) => return Err(format!("{name} {}: a string of decision tags ('2', '2,43'; '' = none)", v.dumps())),
    };
    let mut out: Vec<u16> = Vec::new();
    if text.trim().is_empty() {
        return Ok(out);
    }
    for part in text.trim().split(',') {
        let t: i64 = part.trim().parse().map_err(|_| format!("{name} {text:?}: {:?} is not a decision tag (an integer)", part.trim()))?;
        if !(0..=0xFFFF).contains(&t) {
            return Err(format!("{name} {text:?}: {t} is not in 0..65535"));
        }
        if out.contains(&(t as u16)) {
            return Err(format!("{name} {text:?}: {t} given twice"));
        }
        out.push(t as u16);
    }
    out.sort_unstable();
    Ok(out)
}

/// The self-play driver of a Python remote worker for these settings (`remoteplay.Worker._load` with
/// `seed`, `net`): rolling, queue_only, recording, the run's player counts, branched games (`branch_of`: both rules,
/// played by the shared driver exactly as on the desktop). The Python-only features (the self-play league, archive
/// starts) refuse: `check-config` lists them.
pub fn selfplay_driver_cfg(c: &Settings, info: &GameInfo, seed: u64, net: u32) -> Result<DriverCfg, String> {
    if py_float("selfplay_league", c.get_or_falsy("selfplay_league", &PyJson::Int(0)))? > 0.0 {
        return Err("selfplay_league: the self-play league is Python-only (zero/league.py): unsupported by the native worker".into());
    }
    let branch = branch_of(c)?;
    if truthy(c.get_or_falsy("selfplay_archive", &PyJson::Str(String::new()))) {
        return Err("selfplay_archive: archive starts are set up in Python (zero/forks.py): unsupported by the native worker".into());
    }
    let seat = selfplay_seat(c, "m")?;
    root_view_check(info, &seat, "selfplay_leaf_value_view")?;
    let PyJson::List(players) = c.req("players")? else {
        return Err("players: a list of player counts".into());
    };
    let mut table = Vec::with_capacity(players.len());
    for p in players {
        let n = py_int("players", p)?;
        if !is_int(p) || n < 0 {
            return Err(format!("players: {} is not a player count", p.dumps()));
        }
        table.push(vec![seat.clone(); n as usize]);
    }
    let args = DriverArgs {
        spec: spec_of(c)?,
        concurrency: usize_of(c, "conc")?,
        seed,
        record: true,
        threads: usize_of(c, "threads")?,
        groups: usize_of(c, "groups")?,
        max_steps: usize_of(c, "max_steps")? as u64,
        rolling: true,
        net,
        queue_only: true,
        move_log: 0,
        aux: aux_on(c, info)?,
        paired: false,
        sparse: truthy(c.get("sparse").unwrap_or(&PyJson::Null)),
        // (the game's own row limit, as the Python remote worker's driver: docs/search.md 2.15)
        max_row_tokens: None,
    };
    driver_cfg(&table, branch.as_ref(), None, args)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info() -> GameInfo {
        GameInfo { name: "t", num_actions: 4, num_features: 3, min_players: 2, max_players: 2, bots: vec![], aux: vec![("belief", 4), ("deck", 4)], tails: vec![], option_pointers: false, max_row_tokens: None, head_tokens: 0, prefix_segs: vec![], root_view_only: false }
    }

    fn base() -> Settings {
        Settings::parse(r#"{"spec": "", "players": [2], "conc": 8, "threads": 2, "groups": 2, "max_steps": 100, "sims": 64, "sims_fast": 16, "p_full": 0.25, "c_puct": 1.0, "alpha": 0.3, "eps": 0.25, "temp_moves": 20, "chance_k": 0, "margin_w": 0.0, "redet": 1}"#).unwrap()
    }

    #[test]
    fn the_default_seat() {
        let s = selfplay_seat(&base(), "m").unwrap();
        assert_eq!(s, serde_json::json!({"key": "m", "sims": 64, "c_puct": 1.0, "selfplay": true, "alpha": 0.3, "eps": 0.25, "temp_moves": 20, "sims_fast": 16, "p_full": 0.25, "chance_k": 0, "margin_w": 0.0, "redet": true}));
    }

    #[test]
    fn options_as_python() {
        let mut c = base();
        c.set("policy_target", PyJson::Str("cq".into()));
        c.set("cq_c_scale", PyJson::Float(0.3));
        c.set("sims_minor", PyJson::Int(4));
        c.set("eval_cache", PyJson::Int(8192));
        c.set("selfplay_belief_tilts", PyJson::parse(r#"{"deck": 1, "belief": 0}"#).unwrap());
        c.set("selfplay_select", PyJson::Str("cq".into()));
        c.set("selfplay_select_c_scale", PyJson::Float(0.1));
        let s = selfplay_seat(&c, "m").unwrap();
        let o = s.as_object().unwrap();
        assert_eq!(o["policy_target"], "cq");
        assert_eq!(o["cq_c_scale"], 0.3);
        assert_eq!(o["sims_minor"], 4);
        assert_eq!(o["eval_cache"], 8192);
        assert_eq!(o["belief_tilts"], serde_json::json!({"deck": 1.0}));
        assert_eq!(o["belief_tilt"], 0.0);
        assert_eq!(o["belief_clip"], 20.0);
        assert_eq!(o["select"], "cq");
        assert_eq!(o["select_c_scale"], 0.1);
        assert_eq!(o["select_c_visit"], 50.0);
        let d = selfplay_driver_cfg(&c, &info(), 3, 1).unwrap();
        assert!(d.rolling && d.queue_only && d.record && !d.aux && d.games == vec![vec![0, 0]]);
        c.set("aux_deck_w", PyJson::Float(0.5));
        c.set("reader_deck", PyJson::Int(1));
        assert!(selfplay_driver_cfg(&c, &info(), 3, 1).unwrap().aux);
        c.set("aux_deck_w", PyJson::Float(0.0));
        assert!(selfplay_driver_cfg(&c, &info(), 3, 1).is_err());
    }

    #[test]
    fn the_playout_cap_rule_as_python() {
        // budget.seat_keys (docs/search.md 3.21): 'random' adds nothing (the seat of before), the rule its four keys
        let mut c = base();
        c.set("p_full_rule", PyJson::Str("random".into()));
        c.set("p_full_u_mean", PyJson::Float(0.0));
        assert_eq!(selfplay_seat(&c, "m").unwrap(), selfplay_seat(&base(), "m").unwrap());
        c.set("p_full_rule", PyJson::Str("prior_uncertainty".into()));
        assert!(selfplay_seat(&c, "m").unwrap_err().contains("p_full_u_mean"));
        c.set("p_full_u_mean", PyJson::Float(0.17));
        let s = selfplay_seat(&c, "m").unwrap();
        let o = s.as_object().unwrap();
        assert_eq!((o["p_full_rule"].as_str(), o["p_full_floor"].as_f64(), o["p_full_shape"].as_str(), o["p_full_u_mean"].as_f64()), (Some("prior_uncertainty"), Some(0.05), Some("linear"), Some(0.17)));
        assert!(selfplay_driver_cfg(&c, &info(), 3, 1).is_ok());
        c.set("p_full_shape", PyJson::Str("sqrt".into()));
        c.set("p_full_floor", PyJson::Int(0));
        let o = selfplay_seat(&c, "m").unwrap();
        assert_eq!((o["p_full_shape"].as_str(), o["p_full_floor"].as_f64()), (Some("sqrt"), Some(0.0)));
        for (k, v, what) in [("p_full_floor", "0.5", "p_full_floor"), ("p_full_shape", "\"cubic\"", "p_full_shape"), ("p_full_rule", "\"coin\"", "p_full_rule"), ("selfplay_root_search", "\"gumbel\"", "gumbel")] {
            let mut d = c.clone();
            d.set(k, PyJson::parse(v).unwrap());
            assert!(selfplay_seat(&d, "m").unwrap_err().contains(what), "{k}");
        }
        // evaluations have no playout cap: the rule never reaches them
        assert!(!eval_seat(&c, "m", &PyJson::Int(32)).unwrap().as_object().unwrap().contains_key("p_full_rule"));
    }

    #[test]
    fn python_only_features_refuse() {
        for (k, v) in [("selfplay_league", "0.25"), ("selfplay_archive", "\"a.json\"")] {
            let mut c = base();
            c.set(k, PyJson::parse(v).unwrap());
            assert!(selfplay_driver_cfg(&c, &info(), 0, 0).unwrap_err().contains(k));
        }
        let mut c = base();
        c.set("selfplay_league", PyJson::Float(0.0));
        c.set("selfplay_archive", PyJson::Str(String::new()));
        assert!(selfplay_driver_cfg(&c, &info(), 0, 0).is_ok());
    }

    #[test]
    fn branched_games_are_the_python_drivers() {
        use zero_search::driver::{BranchCfg, BranchRule, NearTie};
        // off: no branch; the uniform rule as forks.Forks builds it; the near-tie rule with its settings
        let mut c = base();
        assert_eq!(selfplay_driver_cfg(&c, &info(), 0, 0).unwrap().branch, None);
        c.set("selfplay_branch", PyJson::Float(0.2));
        c.set("selfplay_branch_differ", PyJson::Int(1));
        assert_eq!(selfplay_driver_cfg(&c, &info(), 0, 0).unwrap().branch, Some(BranchCfg { p: 0.2, moves: 3, temp: 2.0, differ: true, rule: BranchRule::Uniform }));
        let want = zero_search::settings::parse_branch(&serde_json::json!({"p": 0.2, "moves": 3, "temp": 2.0, "differ": true})).unwrap();
        assert_eq!(selfplay_driver_cfg(&c, &info(), 0, 0).unwrap().branch, Some(want));
        c.set("selfplay_branch_differ", PyJson::Int(0));
        c.set("selfplay_branch_rule", PyJson::Str("neartie".into()));
        c.set("selfplay_branch_eps", PyJson::Float(0.05));
        c.set("selfplay_branch_n_min", PyJson::Int(8));
        let b = selfplay_driver_cfg(&c, &info(), 0, 0).unwrap().branch.unwrap();
        assert_eq!(b.rule, BranchRule::NearTie(NearTie { eps: 0.05, n_min: 8, ..NearTie::default() }));
        assert_eq!((b.p, b.moves), (0.2, 1));
        // the other rule's settings away from their defaults refuse, as zero.forks.check_settings does
        let mut d = c.clone();
        d.set("selfplay_branch_moves", PyJson::Int(2));
        assert!(selfplay_driver_cfg(&d, &info(), 0, 0).unwrap_err().contains("selfplay_branch_moves"));
        let mut d = c.clone();
        d.set("selfplay_branch_rule", PyJson::Str("uniform".into()));
        assert!(selfplay_driver_cfg(&d, &info(), 0, 0).unwrap_err().contains("selfplay_branch_eps"));
        d.set("selfplay_branch_rule", PyJson::Str("best".into()));
        assert!(selfplay_driver_cfg(&d, &info(), 0, 0).unwrap_err().contains("selfplay_branch_rule"));
        let mut d = c.clone();
        d.set("selfplay_branch_q_lo", PyJson::Float(0.95));
        assert!(selfplay_driver_cfg(&d, &info(), 0, 0).unwrap_err().contains("q_lo"));
    }

    #[test]
    fn kind_branches_and_value_q_tags_are_the_python_drivers() {
        // docs/az.md 89: the kind rule as forks.Forks builds it, the tags sorted; refused away from it
        let mut c = base();
        c.set("selfplay_branch", PyJson::Float(0.25));
        c.set("selfplay_branch_rule", PyJson::Str("kind".into()));
        c.set("selfplay_branch_tags", PyJson::Str(" 43, 2".into()));
        let want = zero_search::settings::parse_branch(&serde_json::json!({"p": 0.25, "rule": "kind", "tags": [2, 43]})).unwrap();
        assert_eq!(selfplay_driver_cfg(&c, &info(), 0, 0).unwrap().branch, Some(want));
        for (k, v, msg) in [("selfplay_branch_tags", PyJson::Str("".into()), "names no decision class"), ("selfplay_branch_tags", PyJson::Str("2,2".into()), "twice"),
                            ("selfplay_branch_tags", PyJson::Str("x".into()), "not a decision tag"), ("selfplay_branch_tags", PyJson::Int(2), "a string"),
                            ("selfplay_branch_moves", PyJson::Int(2), "other rules"), ("selfplay_branch_eps", PyJson::Float(0.1), "other rules")] {
            let mut d = c.clone();
            d.set(k, v);
            assert!(selfplay_driver_cfg(&d, &info(), 0, 0).unwrap_err().contains(msg), "{k}: {msg}");
        }
        let mut d = c.clone();
        d.set("selfplay_branch_rule", PyJson::Str("uniform".into()));
        assert!(selfplay_driver_cfg(&d, &info(), 0, 0).unwrap_err().contains("selfplay_branch_tags"));
        // value_q_tags: the self-play seat's [[tag, v], ...] sorted; '' or missing: no key (the seat of before)
        let c = base();
        assert!(!selfplay_seat(&c, "m").unwrap().as_object().unwrap().contains_key("value_q_tags"));
        let mut d = c.clone();
        d.set("value_q_tags", PyJson::Str("".into()));
        assert_eq!(selfplay_seat(&d, "m").unwrap(), selfplay_seat(&c, "m").unwrap());
        d.set("value_q_tags", PyJson::Str("7:0.5, 2:0".into()));
        let s = selfplay_seat(&d, "m").unwrap();
        assert_eq!(s["value_q_tags"], serde_json::json!([[2, 0.0], [7, 0.5]]));
        let cfg = selfplay_driver_cfg(&d, &info(), 0, 0).unwrap();
        match &cfg.seats[0] {
            zero_search::driver::SeatCfg::Nn(n) => assert_eq!(n.value_q_tags, vec![(2, 0.0), (7, 0.5)]),
            s => panic!("{s:?}"),
        }
        for (v, msg) in [("2:1.5", "[0, 1]"), ("2:0,2:1", "twice"), ("2", "tag:value_q"), ("70000:0", "0..65535")] {
            d.set("value_q_tags", PyJson::Str(v.into()));
            assert!(selfplay_seat(&d, "m").unwrap_err().contains(msg), "{v}: {msg}");
        }
        // an evaluation seat never carries it
        d.set("value_q_tags", PyJson::Str("2:0".into()));
        assert!(!eval_seat(&d, "m", &PyJson::Int(8)).unwrap().as_object().unwrap().contains_key("value_q_tags"));
    }

    #[test]
    fn full_tags_and_escalate_are_the_python_drivers() {
        // fulltags.seat_keys / escalate.seat_keys (docs/az.md 91, 92): the key only when on, the seat of before otherwise
        let c = base();
        let s0 = selfplay_seat(&c, "m").unwrap();
        assert!(!s0.as_object().unwrap().contains_key("full_tags") && !s0.as_object().unwrap().contains_key("escalate"));
        let mut d = c.clone();
        d.set("selfplay_full_tags", PyJson::Str("".into()));
        d.set("selfplay_escalate", PyJson::Int(0));
        d.set("escalate_delta", PyJson::Float(0.5));
        assert_eq!(selfplay_seat(&d, "m").unwrap(), s0);
        d.set("selfplay_full_tags", PyJson::Str("43, 2".into()));
        d.set("selfplay_escalate", PyJson::Int(1));
        d.set("escalate_delta", PyJson::Float(0.02));
        d.set("escalate_samples", PyJson::Int(3));
        let s = selfplay_seat(&d, "m").unwrap();
        assert_eq!(s["full_tags"], serde_json::json!([2, 43]));
        assert_eq!(s["escalate"], serde_json::json!({"neglect": 1, "share": 0.0, "delta": 0.02, "samples": 3}));
        let cfg = selfplay_driver_cfg(&d, &info(), 0, 0).unwrap();
        match &cfg.seats[0] {
            zero_search::driver::SeatCfg::Nn(n) => {
                assert_eq!(n.full_tags, vec![2, 43]);
                assert_eq!(n.escalate, Some(zero_search::driver::Escalate { neglect: 1, share: 0.0, delta: 0.02, samples: 3 }));
            }
            s => panic!("{s:?}"),
        }
        d.set("escalate_samples", PyJson::Int(0));
        assert!(selfplay_driver_cfg(&d, &info(), 0, 0).unwrap_err().contains("samples"));
        // an evaluation seat never carries them
        d.set("escalate_samples", PyJson::Int(4));
        let e = eval_seat(&d, "m", &PyJson::Int(8)).unwrap();
        assert!(!e.as_object().unwrap().contains_key("escalate") && !e.as_object().unwrap().contains_key("full_tags"));
    }

    #[test]
    fn seat_sets_parse_and_apply() {
        // docs/az.md 68: {"net": g, "set": {...}} - SEAT_READS keys only, never empty, never on a bot
        let s = EvalSeat::parse(&serde_json::json!({"set": {"eval_sims": 8, "eval_infoset_merge": 1}, "net": 3})).unwrap();
        assert_eq!(s, EvalSeat::NetSet(3, r#"{"eval_infoset_merge":1,"eval_sims":8}"#.into()));
        assert_eq!((s.net(), s.pyjson().dumps_compact()), (Some(3), r#"{"net":3,"set":{"eval_infoset_merge":1,"eval_sims":8}}"#.into()));
        assert_eq!(EvalSeat::parse(&serde_json::json!({"net": 3})).unwrap(), EvalSeat::Net(3));
        for (v, why) in [
            (serde_json::json!({"net": 1, "set": {}}), "empty set"),
            (serde_json::json!({"net": 1, "set": {"conc": 4}}), "not a seat setting"),
            (serde_json::json!({"net": 1, "set": {"lookahead": "plies=2"}}), "not a seat setting"),
            (serde_json::json!({"net": 1, "set": [1]}), "an object"),
            (serde_json::json!({"bot": "heuristic", "set": {"eval_sims": 8}}), "network seat only"),
            (serde_json::json!({"net": 1, "set": {"eval_sims": 8}, "x": 1}), "network seat only"),
            (serde_json::json!({"net": 1, "x": 1}), "one key"),
        ] {
            assert!(EvalSeat::parse(&v).unwrap_err().contains(why), "{v}: {:?}", EvalSeat::parse(&v));
        }
        // a seat's settings: the job's with the set over them; its seat dict is Run.nn_seat of those
        let mut c = base();
        c.set("eval_sims", PyJson::Int(16));
        c.set("game", PyJson::Str("t".into()));
        c.set("eval_spec", PyJson::Str("{}".into()));
        c.set("eval_leaf_value_view", PyJson::Str("root".into()));
        let seats = [EvalSeat::parse(&serde_json::json!({"net": 1, "set": {"eval_infoset_merge": 1, "eval_sims": 24}})).unwrap(), EvalSeat::Net(1)];
        let d = eval_driver_cfg(&c, &info(), &seats, 4, 0, true, None, None, None).unwrap();
        let mut want = c.clone();
        want.set("eval_infoset_merge", PyJson::Int(1));
        let a = zero_search::settings::driver_cfg(&[vec![eval_seat(&want, "m", &PyJson::Int(24)).unwrap(), eval_seat(&c, "o", &PyJson::Int(16)).unwrap()]], None, None, DriverArgs::default()).unwrap();
        assert_eq!(d.seats, a.seats);
        // the seat's own checks name it: a merge without root-view values
        let bad = [EvalSeat::parse(&serde_json::json!({"net": 1, "set": {"eval_infoset_merge": 1, "eval_leaf_value_view": "mover"}})).unwrap(), EvalSeat::Net(1)];
        let e = eval_driver_cfg(&c, &info(), &bad, 4, 0, true, None, None, None).unwrap_err();
        assert!(e.contains("seat 0") && e.contains("infoset_merge"), "{e}");
    }

    #[test]
    fn a_root_view_only_games_jobs_refuse_mover() {
        // (docs/az.md 93) a self-play or evaluation job of a root-view-only game whose settings give 'mover' (or no
        // key: the value a run of before played with) is refused before it plays, naming the setting
        let ro = GameInfo { root_view_only: true, ..info() };
        let c = base();
        let e = selfplay_driver_cfg(&c, &ro, 3, 1).unwrap_err();
        assert!(e.contains("leaf_value_view 'mover' refused") && e.contains("selfplay_leaf_value_view"), "{e}");
        assert!(selfplay_driver_cfg(&c, &info(), 3, 1).is_ok(), "a game without the declaration: either view");
        let mut r = base();
        r.set("selfplay_leaf_value_view", PyJson::Str("root".into()));
        assert!(selfplay_driver_cfg(&r, &ro, 3, 1).is_ok());
        let mut c = base();
        c.set("eval_sims", PyJson::Int(16));
        c.set("game", PyJson::Str("t".into()));
        c.set("eval_spec", PyJson::Str("{}".into()));
        let e = eval_driver_cfg(&c, &ro, &[EvalSeat::Net(1), EvalSeat::Net(2)], 4, 0, true, None, None, None).unwrap_err();
        assert!(e.contains("leaf_value_view 'mover' refused") && e.contains("seat 0: eval_leaf_value_view"), "{e}");
        c.set("eval_leaf_value_view", PyJson::Str("root".into()));
        assert!(eval_driver_cfg(&c, &ro, &[EvalSeat::Net(1), EvalSeat::Net(2)], 4, 0, true, None, None, None).is_ok());
        // a seat's own set back to 'mover': refused, naming the seat
        let bad = [EvalSeat::Net(1), EvalSeat::parse(&serde_json::json!({"net": 2, "set": {"eval_leaf_value_view": "mover"}})).unwrap()];
        let e = eval_driver_cfg(&c, &ro, &bad, 4, 0, true, None, None, None).unwrap_err();
        assert!(e.contains("seat 1: eval_leaf_value_view"), "{e}");
    }

    #[test]
    fn spec_text_is_json_dumps() {
        let mut c = base();
        c.set("spec", PyJson::parse(r#"{"b": 1, "a": {"x": 0.5}}"#).unwrap());
        assert_eq!(spec_of(&c).unwrap(), r#"{"b": 1, "a": {"x": 0.5}}"#);
    }
}
