"""zero.spec_assets (docs/az.md 85): a spec's content-addressed files - the game package's hook, the checks of each
file against its sha256, the reference set's asset arrays, the engine module's store."""
import hashlib

import numpy as np
import pytest

from zero import games as G, package, spec_assets as SA


def test_farm_spec_asks_the_hook_and_checks_every_file(tmp_path, monkeypatch):
    f = tmp_path / 'e.json'
    f.write_bytes(b'evaluator bytes')
    sha = hashlib.sha256(b'evaluator bytes').hexdigest()
    assert SA.farm_spec('toy', '{"x": 1}') == ('{"x": 1}', {})          # (no hook: the spec as it is)
    hooks = package.active().spec_assets
    monkeypatch.setitem(hooks, 'toy', lambda s: (s.replace('PATH', SA.address(sha)), {sha: str(f)}))
    assert SA.farm_spec('toy', '{"e": "PATH"}') == ('{"e": "sha256:%s"}' % sha, {sha: str(f)})
    monkeypatch.setitem(hooks, 'toy', lambda s: (s, {'0' * 64: str(f)}))
    with pytest.raises(ValueError, match='not the'):
        SA.farm_spec('toy', '{}')
    monkeypatch.setitem(hooks, 'toy', lambda s: (s, {sha: str(tmp_path / 'gone')}))
    with pytest.raises(ValueError, match='not a file'):
        SA.farm_spec('toy', '{}')
    monkeypatch.setitem(hooks, 'toy', lambda s: ('{"other": 1}', {}))
    with pytest.raises(ValueError, match='without naming an asset'):
        SA.farm_spec('toy', '{}')
    monkeypatch.setitem(hooks, 'toy', lambda s: (s, {'ABC': str(f)}))
    with pytest.raises(ValueError, match='not a sha256'):
        SA.farm_spec('toy', '{}')
    assert SA.address_sha(SA.address(sha)) == sha and SA.address_sha('E:/x.json') is None
    with pytest.raises(ValueError):
        SA.address('nope')


def test_reference_assets_round_trip_and_the_engine_store(tmp_path):
    f = tmp_path / 'e.json'
    body = bytes(range(256)) * 9
    f.write_bytes(body)
    sha = hashlib.sha256(body).hexdigest()
    ref = tmp_path / 'reference.npz'
    np.savez(ref, meta=np.array('{"gen": 3}'), batch_off=np.arange(4))
    out = SA.with_assets(str(ref), {sha: str(f)}, str(tmp_path / 'ref2.npz'))
    assert SA.read_assets(out) == {sha: body}
    with np.load(out) as z:
        assert str(z['meta']) == '{"gen": 3}' and list(z['batch_off']) == [0, 1, 2, 3]
    assert SA.read_assets(str(ref)) == {}                     # (the exporter's file untouched)
    SA.with_assets(out, {sha: str(f)}, out)                   # (again: the same bytes, no change)
    assert SA.read_assets(out) == {sha: body}
    other = tmp_path / 'o.json'
    other.write_bytes(b'x')
    with pytest.raises(ValueError, match='not the sha256'):
        SA.with_assets(out, {sha: str(other)}, out)
    assert SA.register({sha: str(f)}) == [sha] and sha in G.engine().asset_shas()
    assert SA.register_bytes({sha: body}) == [sha]
    with pytest.raises(ValueError, match='sha256'):
        SA.register_bytes({'1' * 64: body})
    assert SA.asset_args({sha: 'p'}) == ['--asset', 'p']
