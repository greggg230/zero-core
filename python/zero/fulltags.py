"""Full searches at chosen decision classes (docs/az.md 91, docs/search.md 3.24).

The playout cap (`sims_fast`, `p_full`) searches a share p_full of self-play's decisions fully (`sims`, the root's
Dirichlet noise, recorded) and the rest with the fast budget (`sims_fast`, no noise, not recorded). A decision the
games meet once or twice - MTG Zero's keep / mulligan - then gets few full searches, and a full one only a few visits
off the prior's choice from the noise: on a hand whose prior puts 1-5% on the other option, the recorded target stays
under 5% and the prior never moves. `selfplay_full_tags` gives every decision of the listed classes
(`SearchGame::decision_tag`, the game's numbering: MTG Zero 1 + its DecisionKind, the keep / mulligan 2) the full search
whatever the coin says; every other decision keeps the coin. Search budget only: no option is preferred, the move
and its target come from the search as at any full search. The coin is drawn all the same (the random streams do not
move), so a run with the setting off plays the games of before bit for bit.

Run setting (zero.run.DEFAULTS): `selfplay_full_tags` '' (off: the seat of before, key for key) or '2' / '2,43'. The
self-play seat's key `full_tags` ([tag, ...] sorted; games.nn_seat), a playout-cap seat's only (`sims_fast`).
Evaluations never carry it. The driver counts the forced full searches (`cap_forced`, the metrics' budget.forced).

Remote self-play: a worker whose checkout lacks it (it would play the coin there) is refused by its hello
(`fingerprint`); the farm's native worker reads it as a 'play' setting (an older build calls it unknown and refuses).
"""
from .forks import parse_tags

NAME = 'selfplay_full_tags'


def parse(text):
    """'2' / '2,43' -> sorted distinct tags; ValueError for anything else; '' / None -> []."""
    return parse_tags(text, NAME)


def check_settings(cfg, where=''):
    """The run setting (zero.run.resolve_config) -> None, else SystemExit: a string of tags, and a playout cap to
    override (sims_fast)."""
    v = cfg.get(NAME, '')
    if not isinstance(v, str):
        raise SystemExit(f"{where}{NAME} {v!r}: a string of decision tags ('2', '2,43'; '' = off)")
    try:
        tags = parse(v)
    except ValueError as e:
        raise SystemExit(f'{where}{e}') from None
    if tags and not cfg.get('sims_fast'):
        raise SystemExit(f'{where}{NAME} {v!r}: a playout-cap setting (sims_fast): without it every self-play search is '
                         f'full already')


def seat_keys(cfg):
    """The self-play seat's keyword arguments of `games.nn_seat` ({} when off: the seat of before)."""
    t = parse(cfg.get(NAME, ''))
    return {'full_tags': t} if t else {}


def fingerprint(cfg):
    """What a remote worker's hello reports (zero/remoteplay.py) and the run checks: '' when off."""
    return ','.join(str(t) for t in parse(cfg.get(NAME, '')))
