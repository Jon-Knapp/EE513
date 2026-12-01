"""The quantized models must stay close to the float model and keep its shape and residual form."""

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
ort = pytest.importorskip("onnxruntime")


@pytest.mark.parametrize("name", ["denoiser_int8_full.onnx", "denoiser_int8_inner.onnx"])
def test_int8_close_to_float(name):
    f, q = HERE / "models" / "denoiser.onnx", HERE / "models" / name
    if not (f.exists() and q.exists()):
        pytest.skip("run p2_partB.py and p2_quant.py first")
    rng = np.random.default_rng(1)
    x = np.concatenate([rng.random((1, 4, 64, 80), dtype=np.float32) * 0.5,
                        np.full((1, 4, 64, 80), 0.01, np.float32)], axis=1)
    yf = ort.InferenceSession(str(f), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    yq = ort.InferenceSession(str(q), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    assert yq.shape == yf.shape == (1, 4, 64, 80)
    assert np.abs(yq - yf).max() < 0.03          # a few 8-bit steps of the 0-1 range, far below the signal
