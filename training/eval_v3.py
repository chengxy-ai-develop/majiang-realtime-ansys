"""
RiichiDecisionNet V3 损失函数、分片加载器与分层离线评估模块（支持独立 CLI 运行）。

评估指标覆盖：
- 总 loss 及分项 loss（policy_ce / tenpai_bce / wait_bce / score_huber）
- 专家切牌 Top-1 / Top-3 一致率、非法动作率（红线 0.0%）
- 赤 5 动作样本数与 Top-1 召回率（0m/0p/0s，动作 ID 9/19/29）
- 关键局分层 Top-1（对手立直时、自家一向听/听牌时）
- 读河辅助头（严格对齐 V2 口径）：tenpai_auc_all、wait_top3_hit_rate、wait_top5_hit_rate
- 本局得分变化辅助头：score_huber
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
HUD_DIR = REPO_ROOT / "riichi_tactical_hud"
TRAIN_DIR = REPO_ROOT / "training"
for _p in (HUD_DIR, TRAIN_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from model_v3 import RiichiDecisionNetV3, RiichiDecisionTeacherV3  # noqa: E402
from obs_spec_v3 import ACTION_IS_AKA  # noqa: E402

AKA_ACTION_IDS = tuple(i for i, flag in enumerate(ACTION_IS_AKA) if flag)  # (9, 19, 29)


def load_v3_shard(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def compute_stage1_loss(
    outputs: Tuple[torch.Tensor, ...],
    expert_action: torch.Tensor,     # (B,) int64
    y_opp_tenpai: torch.Tensor,      # (B, 3) float32
    y_opp_waits: torch.Tensor,       # (B, 3, 34) float32
    opp_tile_planes: torch.Tensor,   # (B, 3, 12, 34) float32
    kyoku_delta_self: torch.Tensor,  # (B,) float32
    w_policy: float = 1.0,
    w_tenpai: float = 0.5,
    w_wait: float = 1.0,
    w_score: float = 0.3,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Stage 1 纯静态多任务损失：
      L = w_policy * CE(policy_logits, expert_action)
        + w_tenpai * BCE(aux_tenpai, y_opp_tenpai)
        + w_wait   * masked_BCE(aux_wait, y_opp_waits)   # 非振听听牌对手且非该对手现物（V2 同口径）
        + w_score  * Huber(aux_score, clip(kyoku_delta_self / 12000, -2, 2), delta=1.0)
    注：
      - 默认 w_tenpai=0.5, w_wait=1.0 保持与 V2 1:2 的听牌/待牌权重比。
      - 禁止对 37 维 policy CE 开启标准 PyTorch label_smoothing：标准实现会给被 -1e4 屏蔽的
        非法动作位分配非零目标概率，导致 log_softmax(-1e4) * eps 引发 loss 爆炸，本期固定关闭。
    """
    policy_logits, _q1, _q2, _v, aux_tenpai, aux_wait, aux_score = outputs

    loss_policy = F.cross_entropy(policy_logits, expert_action)
    loss_tenpai = F.binary_cross_entropy_with_logits(aux_tenpai, y_opp_tenpai)

    # 展开 B*3 对齐 V2 待牌条件损失口径
    b = aux_wait.size(0)
    w_logits_flat = aux_wait.reshape(b * 3, 34)
    yw_flat = y_opp_waits.reshape(b * 3, 34)
    tp_flat = opp_tile_planes.reshape(b * 3, 12, 34)

    has_wait = yw_flat.sum(dim=1) > 0.5
    if has_wait.any():
        non_genbutsu = (tp_flat[has_wait, 1, :] < 0.5).float()
        raw_w = F.binary_cross_entropy_with_logits(w_logits_flat[has_wait], yw_flat[has_wait], reduction="none")
        loss_wait = (raw_w * non_genbutsu).sum() / non_genbutsu.sum().clamp_min(1.0)
    else:
        loss_wait = w_logits_flat.sum() * 0.0

    score_target = torch.clamp(kyoku_delta_self / 12000.0, -2.0, 2.0).unsqueeze(-1)
    loss_score = F.huber_loss(aux_score, score_target, delta=1.0)

    total = w_policy * loss_policy + w_tenpai * loss_tenpai + w_wait * loss_wait + w_score * loss_score
    parts = {
        "loss": float(total.detach().item()),
        "loss_policy": float(loss_policy.detach().item()),
        "loss_tenpai": float(loss_tenpai.detach().item()),
        "loss_wait": float(loss_wait.detach().item()),
        "loss_score": float(loss_score.detach().item()),
    }
    return total, parts


def _safe_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return None
    try:
        from sklearn.metrics import roc_auc_score

        return float(roc_auc_score(y_true, y_score))
    except Exception:
        # 无 sklearn 时用 Mann-Whitney U 秩和法回退计算精确 AUC
        pos = y_true > 0.5
        n_pos = int(pos.sum())
        n_neg = len(y_true) - n_pos
        if n_pos == 0 or n_neg == 0:
            return None
        order = np.argsort(y_score)
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
        auc = (ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
        return float(auc)


@torch.no_grad()
def evaluate_v3_shards(
    model: RiichiDecisionNetV3,
    shard_paths: Sequence[Path],
    device: torch.device,
    batch_size: int = 512,
    use_amp: bool = False,
    max_samples: int = 0,
    w_policy: float = 1.0,
    w_tenpai: float = 0.5,
    w_wait: float = 1.0,
    w_score: float = 0.3,
    source_filter: Optional[int] = None,
) -> Dict[str, Optional[float]]:
    model.eval()
    is_teacher = isinstance(model, RiichiDecisionTeacherV3)
    tot_n = 0
    sum_loss = sum_lp = sum_lt = sum_lw = sum_ls = 0.0

    top1_hits = 0
    top3_hits = 0
    illegal_preds = 0

    aka5_cnt = 0
    aka5_top1 = 0
    opp_riichi_cnt = 0
    opp_riichi_top1 = 0
    near_tenpai_cnt = 0
    near_tenpai_top1 = 0

    all_t_prob: List[np.ndarray] = []
    all_t_true: List[np.ndarray] = []
    wait_top3_hits = 0
    wait_top5_hits = 0
    wait_sample_cnt = 0

    for sp in shard_paths:
        arr = load_v3_shard(Path(sp))
        if source_filter is not None:
            sids = arr.get("source_id")
            if sids is None:
                if source_filter != 0:
                    continue
            else:
                keep = np.flatnonzero(sids == source_filter)
                if len(keep) == 0:
                    continue
                if len(keep) != len(arr["expert_action"]):
                    arr = {k: v[keep] for k, v in arr.items()}
        n = len(arr["expert_action"])
        if max_samples > 0 and tot_n >= max_samples:
            break

        for s in range(0, n, batch_size):
            if max_samples > 0 and tot_n >= max_samples:
                break
            e = min(n, s + batch_size)
            if max_samples > 0 and tot_n + (e - s) > max_samples:
                e = s + (max_samples - tot_n)

            b_sp = torch.from_numpy(arr["self_planes"][s:e]).float().to(device, non_blocking=True)
            b_af = torch.from_numpy(arr["action_feats"][s:e]).float().to(device, non_blocking=True)
            b_lm = torch.from_numpy(arr["legal_mask"][s:e]).float().to(device, non_blocking=True)
            b_rt = torch.from_numpy(arr["opp_river_tiles"][s:e]).long().to(device, non_blocking=True)
            b_rm = torch.from_numpy(arr["opp_river_meta"][s:e]).float().to(device, non_blocking=True)
            b_tp = torch.from_numpy(arr["opp_tile_planes"][s:e]).float().to(device, non_blocking=True)
            b_og = torch.from_numpy(arr["opp_global_feats"][s:e]).float().to(device, non_blocking=True)
            b_tg = torch.from_numpy(arr["table_global_feats"][s:e]).float().to(device, non_blocking=True)

            b_act = torch.from_numpy(arr["expert_action"][s:e]).long().to(device, non_blocking=True)
            b_yt = torch.from_numpy(arr["y_opp_tenpai"][s:e]).float().to(device, non_blocking=True)
            b_yw = torch.from_numpy(arr["y_opp_waits"][s:e]).float().to(device, non_blocking=True)
            b_kd = torch.from_numpy(arr["kyoku_delta_self"][s:e]).float().to(device, non_blocking=True)
            b_or = (
                torch.from_numpy(arr["oracle_feats"][s:e]).float().to(device, non_blocking=True)
                if is_teacher
                else None
            )

            if use_amp and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    outs = (
                        model(b_sp, b_af, b_lm, b_rt, b_rm, b_tp, b_og, b_tg, oracle_feats=b_or)
                        if is_teacher
                        else model(b_sp, b_af, b_lm, b_rt, b_rm, b_tp, b_og, b_tg)
                    )
                    _, parts = compute_stage1_loss(
                        outs, b_act, b_yt, b_yw, b_tp, b_kd,
                        w_policy=w_policy, w_tenpai=w_tenpai, w_wait=w_wait, w_score=w_score,
                    )
            else:
                outs = (
                    model(b_sp, b_af, b_lm, b_rt, b_rm, b_tp, b_og, b_tg, oracle_feats=b_or)
                    if is_teacher
                    else model(b_sp, b_af, b_lm, b_rt, b_rm, b_tp, b_og, b_tg)
                )
                _, parts = compute_stage1_loss(
                    outs, b_act, b_yt, b_yw, b_tp, b_kd,
                    w_policy=w_policy, w_tenpai=w_tenpai, w_wait=w_wait, w_score=w_score,
                )

            bs = e - s
            tot_n += bs
            sum_loss += parts["loss"] * bs
            sum_lp += parts["loss_policy"] * bs
            sum_lt += parts["loss_tenpai"] * bs
            sum_lw += parts["loss_wait"] * bs
            sum_ls += parts["loss_score"] * bs

            policy_logits = outs[0].float().cpu().numpy()
            act_np = arr["expert_action"][s:e]
            lm_np = arr["legal_mask"][s:e]

            top1 = np.argmax(policy_logits, axis=1)
            top3 = np.argpartition(-policy_logits, 3, axis=1)[:, :3]
            correct1 = top1 == act_np
            top1_hits += int(correct1.sum())
            top3_hits += int((top3 == act_np[:, None]).any(axis=1).sum())
            illegal_preds += int((lm_np[np.arange(bs), top1] < 0.5).sum())

            # 赤 5 动作子集统计
            is_aka_lbl = np.isin(act_np, AKA_ACTION_IDS)
            if np.any(is_aka_lbl):
                aka5_cnt += int(is_aka_lbl.sum())
                aka5_top1 += int(correct1[is_aka_lbl].sum())

            # 对手立直分层（opp_global_feats[:, :, 5] > 0.5）
            has_opp_riichi = (arr["opp_global_feats"][s:e, :, 5] > 0.5).any(axis=1)
            if np.any(has_opp_riichi):
                opp_riichi_cnt += int(has_opp_riichi.sum())
                opp_riichi_top1 += int(correct1[has_opp_riichi].sum())

            # 自家一向听/听牌分层（任意合法动作切后向听 <= 1，即 action_feats[..., 0] <= 1/8 + 1e-4）
            af_sub = arr["action_feats"][s:e].astype(np.float32)
            sh_masked = np.where(lm_np > 0.5, af_sub[:, :, 0], 1.0)
            is_near_tenpai = sh_masked.min(axis=1) <= (1.0 / 8.0 + 1e-3)
            if np.any(is_near_tenpai):
                near_tenpai_cnt += int(is_near_tenpai.sum())
                near_tenpai_top1 += int(correct1[is_near_tenpai].sum())

            # 读河辅助头统计（展开 B*3 对齐 V2 口径）
            t_prob = torch.sigmoid(outs[4]).float().cpu().numpy().reshape(-1)
            t_true = arr["y_opp_tenpai"][s:e].reshape(-1)
            all_t_prob.append(t_prob)
            all_t_true.append(t_true)

            yw_flat = arr["y_opp_waits"][s:e].reshape(-1, 34)
            has_w = yw_flat.sum(axis=1) > 0
            if np.any(has_w):
                w_prob = torch.sigmoid(outs[5]).float().cpu().numpy().reshape(-1, 34)[has_w]
                tp_flat = arr["opp_tile_planes"][s:e].reshape(-1, 12, 34)[has_w]
                non_gb = tp_flat[:, 1, :] == 0
                w_prob_masked = w_prob * non_gb
                w_true = yw_flat[has_w]

                top5_idx = np.argpartition(-w_prob_masked, 5, axis=1)[:, :5]
                top3_idx = np.argpartition(-w_prob_masked, 3, axis=1)[:, :3]
                rows = np.arange(len(w_true))[:, None]
                wait_top3_hits += int((w_true[rows, top3_idx].sum(axis=1) > 0).sum())
                wait_top5_hits += int((w_true[rows, top5_idx].sum(axis=1) > 0).sum())
                wait_sample_cnt += len(w_true)

    denom = max(tot_n, 1)
    t_prob_all = np.concatenate(all_t_prob) if all_t_prob else np.array([], dtype=np.float32)
    t_true_all = np.concatenate(all_t_true) if all_t_true else np.array([], dtype=np.uint8)

    return {
        "samples": int(tot_n),
        "loss": sum_loss / denom,
        "loss_policy": sum_lp / denom,
        "loss_tenpai": sum_lt / denom,
        "loss_wait": sum_lw / denom,
        "score_huber": sum_ls / denom,
        "top1_acc": top1_hits / denom,
        "top3_acc": top3_hits / denom,
        "illegal_rate": illegal_preds / denom,
        "aka5_count": int(aka5_cnt),
        "aka5_top1_acc": (aka5_top1 / aka5_cnt) if aka5_cnt > 0 else None,
        "opp_riichi_count": int(opp_riichi_cnt),
        "opp_riichi_top1_acc": (opp_riichi_top1 / opp_riichi_cnt) if opp_riichi_cnt > 0 else None,
        "near_tenpai_count": int(near_tenpai_cnt),
        "near_tenpai_top1_acc": (near_tenpai_top1 / near_tenpai_cnt) if near_tenpai_cnt > 0 else None,
        "tenpai_auc_all": _safe_roc_auc(t_true_all, t_prob_all),
        "wait_non_furiten_samples": int(wait_sample_cnt),
        "wait_top3_hit_rate": (wait_top3_hits / wait_sample_cnt) if wait_sample_cnt > 0 else None,
        "wait_top5_hit_rate": (wait_top5_hits / wait_sample_cnt) if wait_sample_cnt > 0 else None,
        "source_filter": source_filter,
    }


def main():
    p = argparse.ArgumentParser(description="评估 RiichiDecisionNet V3 检查点")
    p.add_argument("--ckpt", type=str, required=True, help="V3 .pt 检查点路径")
    p.add_argument("--data-dir", type=str, required=True, help="V3 分片目录")
    p.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--out-json", type=str, default="")
    p.add_argument("--source", type=str, default="all", choices=["all", "tenhou", "majsoul"])
    p.add_argument("--report-by-source", action="store_true", help="同时输出天凤(0)/雀魂(1)分组指标")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device)
    state_dict = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    is_teacher_ckpt = any(k.startswith("oracle_encoder.") for k in state_dict)
    model = (RiichiDecisionTeacherV3() if is_teacher_ckpt else RiichiDecisionNetV3()).to(device)
    model.load_state_dict(state_dict)

    shards = sorted(Path(args.data_dir).glob(f"{args.split}_*.npz"))
    if not shards:
        raise FileNotFoundError(f"在 {args.data_dir} 中未找到 {args.split}_*.npz")

    source_ids = {"tenhou": 0, "majsoul": 1}
    source_filter = None if args.source == "all" else source_ids[args.source]
    eval_kwargs = dict(
        device=device,
        batch_size=args.batch_size,
        use_amp=(device.type == "cuda"),
        max_samples=args.max_samples,
    )
    report = evaluate_v3_shards(model, shards, source_filter=source_filter, **eval_kwargs)
    if args.report_by_source:
        report["by_source"] = {
            name: evaluate_v3_shards(model, shards, source_filter=sid, **eval_kwargs)
            for name, sid in source_ids.items()
        }
    report["split"] = args.split
    report["device"] = str(device)
    txt = json.dumps(report, indent=2, ensure_ascii=False)
    print(txt, flush=True)
    if args.out_json:
        Path(args.out_json).write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
