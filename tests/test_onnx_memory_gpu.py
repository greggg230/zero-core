"""A memory network's graphs on a GPU provider (docs/az.md 88.2): every graph variant a farm release may name for a
memory run - the default graph ('gpu=fp16' is its float16 copy), 'fast', 'fast-matmul' (DirectML's 'matmul' variants),
'fast-fixed' (CUDA's 'fixed' / 'fixed-fp16') and 'static' - in fp32 and fp16, run on the provider by
`onnx_parity.run_gate` against torch on test_onnx_memory's rows (trunk tail tokens, a plain and a prefix memory segment,
rows without memory). The fast graphs of the first memory interface failed here (an ONNX Runtime buffer-shape
mismatch whenever T depended on the memory); version 2 takes the memory apart from the trunk, which should end it:
this test is the check. Opt-in, it needs the GPU: `ZERO_TEST_GPU=cuda` (CUDAExecutionProvider) or `ZERO_TEST_GPU=dml`
(DmlExecutionProvider), with an onnxruntime that has that provider; skipped otherwise."""
import os

import numpy as np
import pytest

pytest.importorskip('onnx')
pytest.importorskip('onnxscript')
ort = pytest.importorskip('onnxruntime')

from zero import onnx_export as OX, onnx_parity as OP  # noqa: E402

from test_onnx2 import QUIET, gate_rows, kinds_of  # noqa: E402
from test_onnx_memory import MEM, mem_net, with_memory  # noqa: E402
from test_tail_net import toy_batch  # noqa: E402

PROVIDERS = {'cuda': 'CUDAExecutionProvider', 'dml': 'DmlExecutionProvider'}
WANT = os.environ.get('ZERO_TEST_GPU', '').lower()
PROVIDER = PROVIDERS.get(WANT)
pytestmark = pytest.mark.skipif(PROVIDER is None or PROVIDER not in ort.get_available_providers(),
                                reason='opt-in: ZERO_TEST_GPU=cuda|dml with that onnxruntime provider')

GRAPHS = ['', 'fast', 'fast-matmul', 'fast-fixed', 'static']
TOL = {False: 2e-4, True: 5e-2}       # fp32 (GPU kernels round differently from the CPU); fp16 (the worker's TOL_FP16)


def gpu_session(path, threads=4):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if PROVIDER == 'DmlExecutionProvider':
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess = ort.InferenceSession(path, so, providers=[PROVIDER, 'CPUExecutionProvider'])
    assert sess.get_providers()[0] == PROVIDER
    return sess


@pytest.mark.parametrize('fp16', [False, True])
@pytest.mark.parametrize('graph', GRAPHS)
def test_memory_graphs_on_the_gpu(tmp_path, monkeypatch, graph, fp16):
    net = mem_net(MEM)
    attention, fast = OX.graph_options(graph)
    path = str(tmp_path / f'{graph or "default"}.onnx')
    OX.export(net, path, 'packed', {'checkpoint': 'toy'}, attention=attention, fast=fast)
    if fp16:
        half = str(tmp_path / f'{graph or "default"}-fp16.onnx')
        OX.to_float16(path, half)
        path = half
    B = 64
    rows = gate_rows(net, with_memory(toy_batch(B, seed=11), seed=5), kinds_of(B, 4))
    assert np.asarray(rows.tail.seg >= 2).any()
    monkeypatch.setattr(OP, 'session', gpu_session)
    ok, res = OP.run_gate(net, {'packed': path}, [rows], sizes=(1, 7, 64), tol=TOL[fp16], threads=1, **QUIET)
    assert ok, [r for r in res if not r['pass']]
