"""Outcome-weighted value targets at chosen decision classes (docs/az.md 89, docs/search.md 3.23).

The value head trains on (1 - value_q) z + value_q q: the game's outcome z and the root search's estimate q. With a
high value_q a decision the self-play games rarely vary (MTG Zero's EoE sealed models: the mulligan, kept on nearly
every hand) learns mostly its own estimate back, right or wrong. `value_q_tags` pulls the search's estimate toward
the outcome at chosen decision classes (`SearchGame::decision_tag`, the game's numbering: MTG Zero 1 + its
DecisionKind, the mulligan 2): the driver writes q = (1 - v) z + v q into those records at the game's end (z, the
outcome, unchanged), so they train on (1 - value_q v) z + value_q v q - v scales value_q there, v 0 the outcome
alone at any value_q and warmup. Every executor (this machine, remote workers, the farm's native worker) writes the
same rows, and a game record (records/1, /2) carries the q it wrote, so the trainer's replay of a farm record gives
the same rows too.

Run setting (zero.run.DEFAULTS): `value_q_tags` '' (off: nothing changes, the seat of before key for key) or
'tag:v,tag:v' (v in [0, 1]) - e.g. '2:0' (MTG Zero: the outcome alone at the keep / mulligan decision). The self-play seat's key
`value_q_tags` ([[tag, v], ...] sorted by tag; games.nn_seat). Evaluations record nothing and never carry it.

Remote self-play: a worker whose checkout records these rows otherwise (an older one, with the plain targets) is
refused by its hello (`fingerprint`).
"""


def parse(text):
    """'tag:v,tag:v' -> [[tag, v], ...] sorted by tag; ValueError for a malformed list, a tag outside 0..65535, a v
    outside [0, 1] or a tag given twice. '' / None: []."""
    s = str(text or '').strip()
    if not s:
        return []
    out = {}
    for part in s.split(','):
        part = part.strip()
        t, sep, v = part.partition(':')
        try:
            tag, val = int(t), float(v)
        except ValueError:
            raise ValueError(f'value_q_tags {text!r}: {part!r} is not tag:value_q (e.g. 2:0)') from None
        if not sep or not 0 <= tag <= 0xFFFF:
            raise ValueError(f'value_q_tags {text!r}: {part!r} is not tag:value_q with a tag in 0..65535')
        if not (0.0 <= val <= 1.0):
            raise ValueError(f'value_q_tags {text!r}: tag {tag}\'s value_q {val} is not in [0, 1]')
        if tag in out:
            raise ValueError(f'value_q_tags {text!r}: tag {tag} given twice')
        out[tag] = val
    return [[t, out[t]] for t in sorted(out)]


def check_settings(cfg, where=''):
    """The run setting (zero.run.resolve_config) -> None, else SystemExit."""
    v = cfg.get('value_q_tags', '')
    if not isinstance(v, str):
        raise SystemExit(f"{where}value_q_tags {v!r}: a string 'tag:v,tag:v' ('' = off)")
    try:
        parse(v)
    except ValueError as e:
        raise SystemExit(f'{where}{e}') from None


def seat_keys(cfg):
    """The self-play seat's keyword arguments of `games.nn_seat` ({} when off: the seat of before)."""
    t = parse(cfg.get('value_q_tags', ''))
    return {'value_q_tags': t} if t else {}


def fingerprint(cfg):
    """What a remote worker's hello reports (zero/remoteplay.py) and the run checks: '' when off."""
    return ','.join(f'{t}:{v!r}' for t, v in parse(cfg.get('value_q_tags', '')))
