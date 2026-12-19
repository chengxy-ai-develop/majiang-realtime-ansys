"""
V3 ONNX 导出与 PyTorch vs ONNX Runtime 数值对齐单元测试。
"""
import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
HUD_DIR = REPO_ROOT / "riichi_tactical_hud"
TRAIN_DIR = REPO_ROOT / "training"
for _p in (HUD_DIR, TRAIN_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


@pytest.mark.skipif(
    importlib.util.find_spec("onnx") is None or importlib.util.find_spec("onnxruntime") is None,
    reason="onnx or onnxruntime not installed in local environment",
)
def test_onnx_export_and_parity(tmp_path: Path):
    import onnxruntime as ort
    import torch

    from export_v3_onnx import export_student_onnx
    from model_v3 import RiichiDecisionNetV3
    from obs_spec_v3 import ONNX_INPUT_NAMES, ONNX_OUTPUT_NAMES

    torch.manual_seed(123)
    model = RiichiDecisionNetV3().eval()
    onnx_path = tmp_path / "decision_v3_smoke.onnx"

    report = export_student_onnx(model, onnx_path, opset=17, verify=True, atol=1e-4)
    assert onnx_path.exists()
    assert report["size_mb"] > 10.0

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    assert tuple(i.name for i in sess.get_inputs()) == ONNX_INPUT_NAMES
    assert tuple(o.name for o in sess.get_outputs()) == ONNX_OUTPUT_NAMES

    for name in ONNX_OUTPUT_NAMES:
        assert report[f"max_diff_b1_{name}"] < 1e-4
        assert report[f"max_diff_b3_{name}"] < 1e-4
