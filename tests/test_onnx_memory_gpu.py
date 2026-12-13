"""A memory network's graphs on a GPU provider (docs/az.md 88.2): every graph variant a farm release may name for a
memory run - the default graph ('gpu=fp16' is its float16 copy), 'fast', 'fast-matmul' (DirectML's 'matmul' variants),
'fast-fixed' (CUDA's 'fixed' / 'fixed-fp16') and 'static' - in fp32 and fp16, run on the provider by
`onnx_parity.run_gate` against torch on test_onnx_memory's rows (trunk tail tokens, a plain and a prefix memory segment,
rows without memory), in a session built as the worker builds its own (memory pattern off, deterministic compute, TF32
off; memory reuse on). The fast graphs of the first memory interface failed here (an ONNX Runtime buffer-shape
mismatch whenever T depended on the memory); version 2 takes the memory apart from the trunk. Before `size_gathers`
(docs/az.md 88.2, the GPU bullet) the fixed graph failed here ("Shape mismatch attempting to re-use buffer"), the static
graph answered wrongly and the fast graph's float16 copy failed: ONNX Runtime 1.24.4's CUDA planner and the batch sizes'
Squeeze aliases. Opt-in, it needs the GPU: `ZERO_TEST_GPU=cuda` (CUDAExecutionProvider) or `ZERO_TEST_GPU=dml`
(DmlExecutionProvider), with an onnxruntime that has that provider; skipped otherwise. A float16 copy is checked on the
CPU first: `to_float16` is onnxruntime's converter, and onnxruntime-gpu 1.24.4's (an older one than the farm's) writes
copies that are wrong on the CPU too - a skip, not a provider failure (convert with the farm's onnxruntime).

`test_worker_probe_memory_only_tail` (opt-in: `ZERO_TEST_WORKER` a zero_worker build with `probe-providers`,
`ZERO_TEST_WORKER_RUNTIME` its CUDA runtime pack): the worker's own CUDA self-test on the fixed graph of a network whose
every tail segment is a memory segment (EoE's layout 7: the worker runs it without CUDA graphs, dynamic shapes, the
path that failed) and its float16 copy, a reference set of 1-, 7-, 64- and 78-row batches."""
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
needs_provider = pytest.mark.skipif(PROVIDER is None or PROVIDER not in ort.get_available_providers(),
                                    reason='opt-in: ZERO_TEST_GPU=cuda|dml with that onnxruntime provider')
WORKER = os.environ.get('ZERO_TEST_WORKER', '')
WORKER_RUNTIME = os.environ.get('ZERO_TEST_WORKER_RUNTIME', '')

GRAPHS = ['', 'fast', 'fast-matmul', 'fast-fixed', 'static']
TOL = {False: 2e-4, True: 5e-2}       # fp32 (GPU kernels round differently from the CPU); fp16 (the worker's TOL_FP16)


def gpu_session(path, threads=4):
    """The provider's session as the worker builds it (zero_worker `session`): memory pattern off, deterministic
    compute, CUDA's TF32 off (float32 throughout); memory reuse on (the C API cannot turn it off)."""
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.enable_mem_pattern = False
    so.use_deterministic_compute = True
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    prov = (PROVIDER, {'use_tf32': '0'}) if PROVIDER == 'CUDAExecutionProvider' else PROVIDER
    sess = ort.InferenceSession(path, so, providers=[prov, 'CPUExecutionProvider'])
    assert sess.get_providers()[0] == PROVIDER
    return sess


@needs_provider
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
    if fp16:
        ok, _ = OP.run_gate(net, {'packed': path}, [rows], sizes=(1, 7, 64), tol=TOL[fp16], threads=1, **QUIET)
        if not ok:
            pytest.skip(f'the float16 copy fails on the CPU too: onnxruntime {ort.__version__}\'s converter')
    monkeypatch.setattr(OP, 'session', gpu_session)
    ok, res = OP.run_gate(net, {'packed': path}, [rows], sizes=(1, 7, 64), tol=TOL[fp16], threads=1, **QUIET)
    assert ok, [r for r in res if not r['pass']]


@pytest.mark.skipif(not (WORKER and WORKER_RUNTIME), reason='opt-in: ZERO_TEST_WORKER and ZERO_TEST_WORKER_RUNTIME')
@pytest.mark.parametrize('fp16', [False, True])
def test_worker_probe_memory_only_tail(tmp_path, fp16):
    import subprocess
    from test_onnx_memory import MEM_ONLY
    from test_tail_net import rand_net
    import torch
    net = rand_net(MEM_ONLY, seed=5)
    with torch.no_grad():
        for xb in net.xblocks:
            xb.o.weight.normal_(0, 0.3)
    path = str(tmp_path / 'fixed.onnx')
    OX.export(net, path, 'packed', {'checkpoint': 'toy'}, fast='fixed')
    if fp16:
        OX.to_float16(path, str(tmp_path / 'fixed-fp16.onnx'))
        path = str(tmp_path / 'fixed-fp16.onnx')
    B = 150
    d = with_memory(toy_batch(B, seed=40, p_tail=0.0, p_mark=0.0, p_gen=0.0), seed=41, p_mem=0.8, segs=(1, 2))
    rows = gate_rows(net, d, kinds_of(B, 42))
    ref = str(tmp_path / 'reference.npz')
    OX.write_reference_rows(net, rows, np.array([0, 1, 8, 72, 150]), ref)
    # (the runtime pack's DLLs only: CUDA toolkits on PATH break its cuDNN loading)
    sysroot = os.environ.get('SystemRoot', '')
    clean = [WORKER_RUNTIME] + ([os.path.join(sysroot, 'System32'), sysroot] if sysroot else ['/usr/bin', '/bin'])
    p = subprocess.run([WORKER, 'probe-providers', '--runtime-dir', WORKER_RUNTIME, '--model', path, '--reference', ref,
                        '--providers', 'cuda,cpu', '--reps', '2'], capture_output=True, text=True, timeout=600,
                       cwd=WORKER_RUNTIME, env=dict(os.environ, PATH=os.pathsep.join(clean)))
    out = p.stdout + p.stderr
    lines = [ln.strip() for ln in out.splitlines() if ln.strip().startswith(('PASS', 'FAIL'))]
    cpu = [ln for ln in lines if ln.startswith(('PASS cpu', 'FAIL cpu'))]
    if fp16 and cpu and cpu[0].startswith('FAIL'):
        pytest.skip(f'the float16 copy fails on the CPU too: onnxruntime {ort.__version__}\'s converter')
    assert p.returncode == 0 and any(ln.startswith('PASS cuda') for ln in lines), out[-3000:]
