"""
RiichiDecisionNet V3 模型与 V2 读河编码器权重热加载单元测试：
- Student 与 Teacher 前向输出 shape 校验
- legal_mask 屏蔽后非法动作 softmax 概率严格为 0
- Stage 1 损失可正常反传、梯度非空且无 NaN
- V2 权重热加载校验：OppRiverEncoder 加载 V2 兼容 state_dict 后，
  三家 aux_tenpai / aux_wait 输出与独立 V2 原模型误差 < 1e-5
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
HUD_DIR = REPO_ROOT / "riichi_tactical_hud"
TRAIN_DIR = REPO_ROOT / "training"
for _p in (HUD_DIR, TRAIN_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_v3 import compute_stage1_loss
from export_v3_onnx import make_dummy_inputs
from model_v3 import (
    OppRiverEncoder,
    RiichiDecisionNetV3,
    RiichiDecisionTeacherV3,
    count_parameters,
    freeze_opp_encoder,
    load_v2_encoder_weights,
)


def test_student_and_teacher_forward_mask_and_backward():
    torch.manual_seed(0)
    model = RiichiDecisionNetV3()
    tot_p, _ = count_parameters(model)
    assert 9_000_000 <= tot_p <= 18_000_000, f"Unexpected param count: {tot_p}"

    inputs = make_dummy_inputs(batch_size=4, seed=7)
    legal_mask = inputs[2]
    outs = model(*inputs)
    policy_logits, q1, q2, v, aux_tenpai, aux_wait, aux_score = outs

    assert policy_logits.shape == (4, 37)
    assert q1.shape == (4, 37)
    assert q2.shape == (4, 37)
    assert v.shape == (4, 1)
    assert aux_tenpai.shape == (4, 3)
    assert aux_wait.shape == (4, 3, 34)
    assert aux_score.shape == (4, 1)

    # 非法动作 softmax 概率必须严格为 0
    probs = F.softmax(policy_logits, dim=-1)
    illegal = legal_mask < 0.5
    assert float(probs[illegal].max().item()) == 0.0

    # 构造合法标签测试反传
    expert_action = legal_mask.argmax(dim=-1).long()
    y_tenpai = torch.randint(0, 2, (4, 3)).float()
    y_waits = torch.zeros((4, 3, 34), dtype=torch.float32)
    y_waits[:, 0, 5] = 1.0
    kyoku_delta_self = torch.tensor([3900.0, -8000.0, 0.0, 12000.0])

    loss, parts = compute_stage1_loss(outs, expert_action, y_tenpai, y_waits, inputs[5], kyoku_delta_self)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)

    # 验证独立 Teacher 带 oracle_feats 前向
    teacher = RiichiDecisionTeacherV3()
    oracle = torch.randint(0, 2, (4, 3, 37)).float()
    t_outs = teacher(*inputs, oracle_feats=oracle)
    assert t_outs[0].shape == (4, 37)


def test_v2_encoder_weight_transfer_exact():
    torch.manual_seed(42)
    v2_ref = OppRiverEncoder().eval()
    v3_model = RiichiDecisionNetV3().eval()

    info = load_v2_encoder_weights(v3_model, v2_ref.state_dict(), strict=True)
    assert info["missing_keys"] == []
    assert info["unexpected_keys"] == []

    freeze_opp_encoder(v3_model, freeze=True)
    assert all(not p.requires_grad for p in v3_model.opp_encoder.parameters())

    inputs = make_dummy_inputs(batch_size=3, seed=99)
    with torch.no_grad():
        _, _, _, _, v3_tenpai, v3_wait, _ = v3_model(*inputs)
        # 逐对手调用原 V2 编码器
        b = inputs[3].size(0)
        ref_t, ref_w, _, _ = v2_ref(
            inputs[3].reshape(b * 3, 24),
            inputs[4].reshape(b * 3, 24, 4),
            inputs[5].reshape(b * 3, 12, 34),
            inputs[6].reshape(b * 3, 16),
        )
        ref_t = ref_t.view(b, 3)
        ref_w = ref_w.view(b, 3, 34)

    diff_t = float((v3_tenpai - ref_t).abs().max().item())
    diff_w = float((v3_wait - ref_w).abs().max().item())
    assert diff_t < 1e-5, f"tenpai transfer diff too large: {diff_t}"
    assert diff_w < 1e-5, f"wait transfer diff too large: {diff_w}"


def test_train_resume_preserves_best_val_loss(tmp_path: Path):
    """验证验证后回写 last_ckpt.best_val_loss 且二次 --resume 不会用旧值覆盖 best。"""
    import numpy as np
    from extract_v3_shards import ShardWriterV3, parse_single_game_v3
    from train_v3_stage1 import build_argparser, train_stage1

    fixture = REPO_ROOT / "tests" / "fixtures" / "sample_game.mjai.json"
    _, samples = parse_single_game_v3(fixture.name, fixture.read_bytes())
    data_dir = tmp_path / "shards"
    data_dir.mkdir()
    w = ShardWriterV3("train", data_dir, shard_size=64)
    w.add_many(samples[:64])
    w.flush_all()

    ckpt_dir = tmp_path / "ckpts"
    parser = build_argparser()

    # 第 1 次训练（1 epoch）
    args1 = parser.parse_args([
        "--data-dir", str(data_dir),
        "--ckpt-dir", str(ckpt_dir),
        "--epochs", "1",
        "--batch-size", "32",
        "--grad-accum", "1",
        "--cpu",
        "--skip-test",
    ])
    sum1 = train_stage1(args1)
    last1 = torch.load(ckpt_dir / "last_v3_stage1.pt", map_location="cpu")
    best1 = torch.load(ckpt_dir / "best_v3_stage1.pt", map_location="cpu")
    assert abs(float(last1["best_val_loss"]) - float(best1["val_res"]["loss"])) < 1e-6
    assert abs(float(sum1["best_val_loss"]) - float(best1["val_res"]["loss"])) < 1e-6

    # 第 2 次 --resume 训练到第 2 epoch，验证 best_val_loss 单调不增且 last 与 best 同步
    args2 = parser.parse_args([
        "--data-dir", str(data_dir),
        "--ckpt-dir", str(ckpt_dir),
        "--epochs", "2",
        "--batch-size", "32",
        "--grad-accum", "1",
        "--cpu",
        "--skip-test",
        "--resume",
    ])
    sum2 = train_stage1(args2)
    last2 = torch.load(ckpt_dir / "last_v3_stage1.pt", map_location="cpu")
    best2 = torch.load(ckpt_dir / "best_v3_stage1.pt", map_location="cpu")
    assert float(best2["val_res"]["loss"]) <= float(best1["val_res"]["loss"]) + 1e-6
    assert abs(float(last2["best_val_loss"]) - float(best2["val_res"]["loss"])) < 1e-6
    assert abs(float(sum2["best_val_loss"]) - float(best2["val_res"]["loss"])) < 1e-6
