"""The worker's memory key / value cache case (docs/az.md 88; crates/worker/tests/memcache.rs): the toy memory network's
four graphs (default, fast, fixed, static) and batches of growing histories with torch's answers (forward_static) as
JSON. Usage: python tools/mem_kv_case.py <out dir>, then
ZERO_WORKER_TEST_ORT=<onnxruntime library> ZERO_WORKER_TEST_MEM_CASE=<out dir> cargo test -p zero_worker --test memcache -- --ignored"""
import json
import os
import sys

import numpy as np
import torch

ZC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ZC, 'python'), os.path.join(ZC, 'tests')]
from zero import onnx_export as OX, onnx_parity as OP  # noqa: E402
from zero.protocol import ROW_LEAF, ROW_VALUE  # noqa: E402
from test_onnx2 import gate_rows  # noqa: E402
from test_tail_net import toy_batch  # noqa: E402
from test_onnx_memory import MEM, WIDTHS, mem_net, GRAPHS  # noqa: E402

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
torch.manual_seed(0)
net = mem_net(MEM)
for g, fast in GRAPHS.items():
    OX.export(net, os.path.join(out, f'{g}.onnx'), 'packed', {'checkpoint': 'toy'}, fast=fast)

G, STEPS = 14, 5
rng = np.random.default_rng(7)
hist = [[(k, rng.normal(size=WIDTHS[2]).astype(np.float32)) for k in range(2 + 3 * STEPS)] for _ in range(G)]
pre = [sorted(rng.choice([0, 1, 5, 70000], int(rng.integers(0, 3)), replace=False)) for _ in range(G)]
prev = {(g, int(s)): rng.normal(size=WIDTHS[3]).astype(np.float32) for g in range(G) for s in [0, 1, 5, 70000]}
batches = []
for step in range(STEPS):
    per = 3 if step != 3 else 8                     # (step 3: 112 rows - pieces of 64)
    B = G * per
    d = toy_batch(B, seed=100 + step)
    vo = np.concatenate([[0], np.cumsum([{0: 16, 1: 4}[int(s)] for s in d['t_seg']])])
    t_off, seg, slot, val = [0], [], [], []
    for b in range(B):
        g = b % G
        for j in range(d['t_off'][b], d['t_off'][b + 1]):
            seg.append(int(d['t_seg'][j]))
            slot.append(int(d['t_slot'][j]))
            val.extend(d['t_val'][vo[j]:vo[j + 1]])
        if b % 7 != 3:                              # (some rows without memory)
            n = 2 + 3 * step - (b // G) % 2         # (the game's history so far, a row one token behind)
            for k, v in hist[g][:n]:
                seg.append(2)
                slot.append(k)
                val.extend(v)
            for s in pre[g]:
                seg.append(3)
                slot.append(int(s))
                val.extend(prev[(g, int(s))])
        t_off.append(len(seg))
    d = {**d, 't_off': np.asarray(t_off, np.int64), 't_seg': np.asarray(seg, np.uint16),
         't_slot': np.asarray(slot, np.uint32), 't_val': np.asarray(val, np.float32)}
    kinds = np.where(np.arange(B) % 5 == 4, ROW_VALUE, ROW_LEAF).astype(np.uint8)
    rows = gate_rows(net, d, kinds)
    ref = OP.static_answer(net, rows)
    t, ov = rows.tail, rows.ov
    assert np.isfinite(rows.xs_val).all()
    batches.append({
        'b': B, 'xs_off': rows.xs_off.tolist(), 'xs_idx': rows.xs_idx.tolist(), 'xs_val': rows.xs_val.tolist(),
        'n_players': rows.n_players.tolist(), 'opt_off': rows.opt_off.tolist(), 'opt_action': rows.opt_action.tolist(),
        'extra': rows.extra.tolist(), 't_off': np.asarray(t.off).tolist(), 't_seg': np.asarray(t.seg).tolist(),
        't_slot': np.asarray(t.slot).tolist(), 't_val': np.asarray(t.val).tolist(),
        'ov_off': np.asarray(ov.off).tolist(), 'ov_opt': np.asarray(ov.opt).tolist(), 'ov_tok': np.asarray(ov.tok).tolist(),
        'priors': np.asarray(ref[0], np.float64).tolist(), 'value': np.asarray(ref[1], np.float64).reshape(-1).tolist()})
with open(os.path.join(out, 'batches.json'), 'w') as f:
    json.dump({'features': net.features, 'batches': batches}, f)
print('ok', [b['b'] for b in batches])
