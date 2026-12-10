"""Content-addressed assets of a game spec (docs/az.md 87): files a spec names by their content - `sha256:<64 lowercase
hex>` - instead of by a path, so a farm worker plays exactly the trainer's game with the very same bytes.

**Why.** A spec may name a file the game reads (MTG Zero's EoE deck choice names its deck evaluator's export, ~2 MB,
retrained inside the run every few iterations). A path means nothing on a farm PC, and zero-farm refuses a template
holding one (PROTOCOL 7: no path-like strings in a signed definition); the file is too big for a template (a definition
is at most 1 MiB, a job line 1 MB) and changes during the run.

**How.**

* The game package's hook `spec_assets` (`GamePackage.spec_assets`: game -> fn(spec JSON) -> (farm spec JSON,
  {sha256 hex: local file}), or 'module:attr'; none: the spec as it is, no assets) gives the spec a farm worker plays
  - every path the game reads replaced by its file's content address - and the files. [`farm_spec`] asks it and checks
  each file's sha256 (a file that changed under its name is refused).
* The farm pool (zero.farm_pool) plays the farm spec in its template, writes each asset into the gen's reference set
  (`reference.npz`, arrays `asset_<sha256>` of the file's bytes: [`with_assets`]) - whose sha256 the signed definition
  pins, so the assets are signed with it and every PC already downloads it: no protocol change - and registers them in
  its own process before it replays a record ([`register`]: the game package's engine module's `asset_put`).
* The native worker puts a reference set's assets into its store before any game is made, each checked against its
  name (zero_worker `assets`, zero_search `assets`); a game resolves an address from that store or fails loudly.
* A spec without a hook, or a hook that finds nothing to replace, is played and published exactly as before.
"""
import hashlib
import json
import os
import shutil

from . import package

ADDRESS = 'sha256:'
KEY = 'asset_'


def is_sha(s):
    return isinstance(s, str) and len(s) == 64 and all(c in '0123456789abcdef' for c in s)


def address(sha):
    if not is_sha(sha):
        raise ValueError(f'{sha!r}: not a sha256 (64 lowercase hex digits)')
    return ADDRESS + sha


def address_sha(s):
    """The sha256 a content address names, else None."""
    return s[len(ADDRESS):] if isinstance(s, str) and s.startswith(ADDRESS) and is_sha(s[len(ADDRESS):]) else None


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def farm_spec(game, spec):
    """`spec` (JSON text) as a farm worker plays it -> (farm spec JSON text, {sha256: local file}): the game package's
    `spec_assets` hook, each file checked against its sha256 (module docs). No hook, or nothing to replace: (spec, {})."""
    f = package.active().spec_assets_fn(game)
    if f is None:
        return spec, {}
    out, assets = f(spec)
    assets = dict(assets or {})
    for sha, path in assets.items():
        if not is_sha(sha):
            raise ValueError(f'spec_assets of {game!r}: {sha!r} is not a sha256 (64 lowercase hex digits)')
        if not os.path.isfile(path):
            raise ValueError(f'spec_assets of {game!r}: asset {sha[:12]}: {path} is not a file')
        got = file_sha256(path)
        if got != sha:
            raise ValueError(f'spec_assets of {game!r}: {path} has sha256 {got}, not the {sha} its spec names')
    if not assets and out != spec:
        raise ValueError(f'spec_assets of {game!r} changed the spec without naming an asset')
    return out, assets


def engine_put():
    """The active game package's engine module's `asset_put(bytes) -> sha256 hex` (refused loudly without it)."""
    from . import games as G
    E = G.engine()
    f = getattr(E, 'asset_put', None)
    if f is None:
        raise RuntimeError(f'{package.active().engine} has no asset_put: this build cannot resolve a content-addressed '
                           f'spec (docs/az.md 87) - rebuild the engine module of a commit that has it')
    return f


def register(assets):
    """Put every {sha256: file} asset into this process's engine store (each file's bytes checked against its name)."""
    put = engine_put() if assets else None
    for sha, path in sorted(assets.items()):
        with open(path, 'rb') as f:
            b = f.read()
        got = put(b)
        if got != sha:
            raise ValueError(f'asset {path}: sha256 {got}, not {sha}')
    return sorted(assets)


def register_bytes(blobs):
    """Put {sha256: bytes} into this process's engine store, each checked."""
    put = engine_put() if blobs else None
    for sha, b in sorted(blobs.items()):
        got = put(bytes(b))
        if got != sha:
            raise ValueError(f'asset {sha[:12]}: its bytes have sha256 {got}')
    return sorted(blobs)


def with_assets(reference, assets, out):
    """The reference set `reference` (an .npz) with every {sha256: file} asset added as `asset_<sha256>` (a byte
    vector) written to `out` (atomically; `out` may be `reference`) -> out. An asset already there must hold the same
    bytes; no other array is touched (the self-test reads its own keys only)."""
    import numpy as np
    with np.load(reference, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    for sha, path in sorted(assets.items()):
        with open(path, 'rb') as f:
            b = f.read()
        if hashlib.sha256(b).hexdigest() != sha:
            raise ValueError(f'asset {path}: not the sha256 {sha}')
        a = np.frombuffer(b, dtype=np.uint8)
        k = KEY + sha
        if k in arrays and not np.array_equal(arrays[k], a):
            raise ValueError(f'{reference}: {k} holds other bytes')
        arrays[k] = a
    tmp = f'{out}.{os.getpid()}.tmp.npz'
    np.savez(tmp, **arrays)
    os.replace(tmp, out)
    return out


def read_assets(reference):
    """The assets of a reference set -> {sha256: bytes}, each checked against its name (a mismatch raises)."""
    import numpy as np
    out = {}
    with np.load(reference, allow_pickle=False) as z:
        for k in z.files:
            if not k.startswith(KEY):
                continue
            sha = k[len(KEY):]
            a = z[k]
            if a.dtype != np.uint8 or a.ndim != 1:
                raise ValueError(f'{reference}: {k}: an asset is a byte vector, not {a.dtype} {a.shape}')
            b = a.tobytes()
            if hashlib.sha256(b).hexdigest() != sha:
                raise ValueError(f'{reference}: {k}: its bytes have another sha256')
            out[sha] = b
    return out


def asset_args(assets):
    """A worker command line's `--asset FILE` flags for {sha256: file}."""
    return [x for _, p in sorted(assets.items()) for x in ('--asset', p)]


def copy_assets(assets, d):
    """Copy {sha256: file} into directory `d` as `<sha256>` files -> {sha256: copy} (a mirror's own copies)."""
    os.makedirs(d, exist_ok=True)
    out = {}
    for sha, p in sorted(assets.items()):
        dst = os.path.join(d, sha)
        if not os.path.exists(dst) or file_sha256(dst) != sha:
            tmp = dst + f'.{os.getpid()}.tmp'
            shutil.copyfile(p, tmp)
            os.replace(tmp, dst)
        out[sha] = dst
    return out


def spec_text(spec):
    return spec if isinstance(spec, str) else json.dumps(spec)
