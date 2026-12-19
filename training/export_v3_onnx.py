"""
RiichiDecisionNet V3（纯静态 Student）ONNX 导出与 PyTorch vs ORT 数值对齐验证脚本。
"""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
HUD_DIR = REPO_ROOT / "riichi_tactical_hud"
TRAIN_DIR = REPO_ROOT / "training"
for _p in (HUD_DIR, TRAIN_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from model_v3 import RiichiDecisionNetV3  # noqa: E402
from obs_spec_v3 import (  # noqa: E402
    ACTION_DIM,
    ACTION_FEAT_DIM,
    ONNX_INPUT_NAMES,
    ONNX_OUTPUT_NAMES,
    OPP_COUNT,
    OPP_GLOBAL_DIM,
    OPP_RIVER_LEN,
    OPP_RIVER_META_DIM,
    OPP_TILE_PLANES,
    SELF_PLANE_CHANNELS,
    TABLE_GLOBAL_DIM,
    TILE_TYPES,
)


def make_dummy_inputs(batch_size: int = 2, seed: int = 123) -> Tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(seed)
    self_planes = torch.rand((batch_size, SELF_PLANE_CHANNELS, TILE_TYPES), generator=g, dtype=torch.float32)
    legal_mask = (torch.rand((batch_size, ACTION_DIM), generator=g) > 0.6).float()
    legal_mask[:, 0] = 1.0  # 确保至少有一个合法动作
    action_feats = torch.rand((batch_size, ACTION_DIM, ACTION_FEAT_DIM), generator=g, dtype=torch.float32) * legal_mask.unsqueeze(-1)
    opp_river_tiles = torch.randint(-1, TILE_TYPES, (batch_size, OPP_COUNT, OPP_RIVER_LEN), generator=g, dtype=torch.int64)
    opp_river_meta = torch.zeros((batch_size, OPP_COUNT, OPP_RIVER_LEN, OPP_RIVER_META_DIM), dtype=torch.float32)
    opp_tile_planes = torch.randint(0, 3, (batch_size, OPP_COUNT, OPP_TILE_PLANES, TILE_TYPES), generator=g).float()
    opp_global_feats = torch.rand((batch_size, OPP_COUNT, OPP_GLOBAL_DIM), generator=g, dtype=torch.float32)
    table_global_feats = torch.rand((batch_size, TABLE_GLOBAL_DIM), generator=g, dtype=torch.float32)
    return (
        self_planes,
        action_feats,
        legal_mask,
        opp_river_tiles,
        opp_river_meta,
        opp_tile_planes,
        opp_global_feats,
        table_global_feats,
    )


def export_student_onnx(
    model: RiichiDecisionNetV3,
    out_path: Path,
    opset: int = 17,
    verify: bool = True,
    atol: float = 1e-4,
) -> Dict[str, float]:
    model_cpu = model.to("cpu").eval()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dummy = make_dummy_inputs(batch_size=2, seed=42)
    dynamic_axes = {name: {0: "batch"} for name in (*ONNX_INPUT_NAMES, *ONNX_OUTPUT_NAMES)}

    export_kwargs = dict(
        input_names=list(ONNX_INPUT_NAMES),
        output_names=list(ONNX_OUTPUT_NAMES),
        dynamic_axes=dynamic_axes,
        opset_version=opset,
        do_constant_folding=True,
    )
    # PyTorch 2.5+ 默认 dynamo=True 对动态控制流兼容性不如传统导出器，显式关闭
    try:
        torch.onnx.export(model_cpu, dummy, str(out_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model_cpu, dummy, str(out_path), **export_kwargs)

    report: Dict[str, float] = {"size_mb": round(out_path.stat().st_size / (1024 * 1024), 3)}

    if verify:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        for bs in (1, 3):
            test_in = make_dummy_inputs(batch_size=bs, seed=100 + bs)
            with torch.no_grad():
                pt_outs = [o.numpy() for o in model_cpu(*test_in)]
            ort_feed = {name: t.numpy() for name, t in zip(ONNX_INPUT_NAMES, test_in)}
            ort_outs = sess.run(list(ONNX_OUTPUT_NAMES), ort_feed)
            for name, pt_a, ort_a in zip(ONNX_OUTPUT_NAMES, pt_outs, ort_outs):
                diff = float(np.max(np.abs(pt_a - ort_a)))
                key = f"max_diff_b{bs}_{name}"
                report[key] = diff
                if diff > atol:
                    raise AssertionError(f"ONNX 数值对齐失败: {key}={diff:.3e} > {atol:.1e}")

        # 测 Batch=1 CPU 平均延迟
        feed_b1 = {name: t.numpy() for name, t in zip(ONNX_INPUT_NAMES, make_dummy_inputs(batch_size=1, seed=7))}
        for _ in range(3):
            sess.run(None, feed_b1)
        t0 = time.perf_counter()
        iters = 10
        for _ in range(iters):
            sess.run(None, feed_b1)
        report["cpu_b1_ms"] = round((time.perf_counter() - t0) * 1000.0 / iters, 2)

    return report


def main():
    p = argparse.ArgumentParser(description="导出 RiichiDecisionNet V3 纯静态 Student ONNX")
    p.add_argument("--ckpt", type=str, default="", help="可选：.pt 检查点路径（为空则导出随机权重用于烟测）")
    p.add_argument("--out", type=str, required=True, help="输出 .onnx 文件路径")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--no-verify", action="store_true")
    p.add_argument("--report-json", type=str, default="")
    args = p.parse_args()

    model = RiichiDecisionNetV3()
    if args.ckpt:
        ck = torch.load(args.ckpt, map_location="cpu")
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        model.load_state_dict(sd)

    report = export_student_onnx(model, Path(args.out), opset=args.opset, verify=(not args.no_verify))
    txt = json.dumps(report, indent=2, ensure_ascii=False)
    print(txt, flush=True)
    if args.report_json:
        Path(args.report_json).write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
