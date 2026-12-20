"""
RiichiDecisionNet V3 Stage 1 纯静态基线训练脚本。

特性：
1. 自动适配 CPU（本地 smoke）与 CUDA FP16 AMP（Colab T4）。
2. 支持从 V2 best_river_reader_static_v2.pt 热加载 opp_encoder，并支持前 N Epoch 冻结预热 + 后续低学习率解冻微调。
3. 支持训练期 score_valid 随机 dropout（默认 0.15），兼容 Stage 0 点数 OCR 未上线时的平场回退。
4. 支持 Drive -> 本地 SSD 分片缓存、梯度累积、--max-steps、分片级断点续传。
"""
import argparse
import gc
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
HUD_DIR = REPO_ROOT / "riichi_tactical_hud"
TRAIN_DIR = REPO_ROOT / "training"
for _p in (HUD_DIR, TRAIN_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_v3 import compute_stage1_loss, evaluate_v3_shards, load_v3_shard  # noqa: E402
from model_v3 import (  # noqa: E402
    RiichiDecisionNetV3,
    RiichiDecisionTeacherV3,
    count_parameters,
    freeze_opp_encoder,
    load_v2_encoder_weights,
)


def _apply_batch_score_dropout(table_global: torch.Tensor, prob: float) -> torch.Tensor:
    if prob <= 0.0:
        return table_global
    drop_mask = torch.rand(table_global.size(0), device=table_global.device) < prob
    if not drop_mask.any():
        return table_global
    out = table_global.clone()
    out[drop_mask, 0:4] = 25000.0 / 50000.0
    out[drop_mask, 4:7] = 0.0
    out[drop_mask, 7:11] = 0.0
    out[drop_mask, 7] = 1.0
    out[drop_mask, 11] = 0.0
    out[drop_mask, 12] = 0.0
    out[drop_mask, 24] = 0.0
    return out


def _sync_local_cache(src_dir: Path, cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    src_files = sorted(src_dir.glob("*.npz"))
    copied = 0
    for src in src_files:
        dst = cache_dir / src.name
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)
            copied += 1
    meta_src = src_dir / "meta_v3.json"
    if meta_src.exists():
        shutil.copy2(meta_src, cache_dir / "meta_v3.json")
    print(f"本地 SSD 缓存就绪: {cache_dir} (共 {len(src_files)} 片，新拷贝 {copied} 片)", flush=True)
    return cache_dir


def _build_optimizer(model: RiichiDecisionNetV3, lr: float, opp_lr_scale: float, weight_decay: float):
    opp_params = list(model.opp_encoder.parameters())
    opp_ids = {id(p) for p in opp_params}
    other_params = [p for p in model.parameters() if id(p) not in opp_ids]
    return torch.optim.AdamW(
        [
            {"params": other_params, "lr": lr},
            {"params": opp_params, "lr": lr * opp_lr_scale},
        ],
        weight_decay=weight_decay,
    )


def masked_policy_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    legal_mask: torch.Tensor,
    temperature: float = 2.0,
) -> torch.Tensor:
    """仅对合法动作的 teacher→student 软目标交叉熵；返回乘以 T^2 的蒸馏项。"""
    mask = legal_mask > 0.5
    log_ps = F.log_softmax(student_logits.float() / temperature, dim=-1)
    log_pt = F.log_softmax(teacher_logits.float() / temperature, dim=-1)
    per_action = (log_pt.exp() * (log_pt - log_ps)) * mask.float()
    # 标准逐样本 KL 尺度：先在动作维求和，再对 batch 平均；最后乘 T^2。
    return per_action.sum(dim=-1).mean() * (temperature ** 2)


def _estimate_epoch_optimizer_steps(shard_paths: List[Path], batch_size: int, grad_accum: int) -> int:
    steps = 0
    for sp in shard_paths:
        with np.load(sp) as d:
            n = int(d["expert_action"].shape[0])
        batches = int(math.ceil(n / float(batch_size)))
        steps += int(math.ceil(batches / float(grad_accum)))
    return steps


def _scheduled_lrs(base_lrs: List[float], next_step: int, total_steps: int, warmup_steps: int, min_lr_ratio: float) -> List[float]:
    step = max(1, int(next_step))
    if warmup_steps > 0 and step <= warmup_steps:
        mult = step / float(warmup_steps)
    else:
        denom = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, (step - warmup_steps) / float(denom)))
        mult = min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
    return [float(base) * mult for base in base_lrs]


def train_stage1(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.resume and args.init_from:
        raise ValueError("--resume 与 --init-from 互斥：前者续训优化器，后者只热启权重并重置训练状态")
    if args.mode == "distill" and not args.teacher_ckpt:
        raise ValueError("--mode distill 需要 --teacher-ckpt")

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    use_amp = (device.type == "cuda") and (not args.no_amp)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print(f"训练设备: {device} | AMP={use_amp}", flush=True)

    data_dir = Path(args.data_dir)
    if args.local_cache_dir:
        data_dir = _sync_local_cache(data_dir, Path(args.local_cache_dir))

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_shards = sorted(data_dir.glob("train_*.npz"))
    val_shards = sorted(data_dir.glob("val_*.npz"))
    test_shards = sorted(data_dir.glob("test_*.npz"))
    if not train_shards:
        raise FileNotFoundError(f"在 {data_dir} 中未找到 train_*.npz")
    if not val_shards:
        # 极小 fixture smoke 时允许用 train 分片兜底做验证
        val_shards = list(train_shards[:1])
        print("[提示] 未找到 val_*.npz，使用首个 train 分片作为 smoke 验证集。", flush=True)

    model_cls = RiichiDecisionTeacherV3 if args.mode == "teacher" else RiichiDecisionNetV3
    model = model_cls().to(device)
    tot_p, _ = count_parameters(model)
    print(f"{model_cls.__name__} 初始化完成 | mode={args.mode} | 参数量: {tot_p / 1e6:.2f} M", flush=True)

    last_ckpt = ckpt_dir / "last_v3_stage1.pt"
    best_ckpt = ckpt_dir / "best_v3_stage1.pt"

    if args.v2_ckpt and not (args.resume and last_ckpt.exists()) and not args.init_from:
        info = load_v2_encoder_weights(model, args.v2_ckpt, strict=True)
        print(f"已热加载 V2 编码器权重: {args.v2_ckpt} | missing={len(info['missing_keys'])}", flush=True)

    if args.init_from:
        ck = torch.load(args.init_from, map_location=device)
        state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        expected = model.state_dict()
        usable = {k: v for k, v in state.items() if k in expected and tuple(v.shape) == tuple(expected[k].shape)}
        ignored = sorted(set(state) - set(usable))
        missing = sorted(set(expected) - set(usable))
        missing_non_oracle = [k for k in missing if not k.startswith("oracle_encoder.")]
        if args.mode == "teacher" and missing and not missing_non_oracle:
            new_oracle_tensors = sum(
                1 for name, _ in model.named_parameters() if name.startswith("oracle_encoder.")
            )
            print(
                f"[init-from] Oracle Teacher 热启：{new_oracle_tensors} 个 oracle_encoder 参数张量保持随机初始化",
                flush=True,
            )
        elif missing:
            raise ValueError(f"--init-from 缺少学生模型权重键: {missing[:8]}")
        model.load_state_dict(usable, strict=False)
        print(
            f"[init-from] 仅加载匹配权重 {len(usable)} 项 | 新优化器/global_step=0/best_val_loss=inf | ignored={ignored[:8]}",
            flush=True,
        )

    teacher = None
    if args.mode == "distill":
        teacher = RiichiDecisionTeacherV3().to(device)
        t_ck = torch.load(args.teacher_ckpt, map_location=device)
        t_state = t_ck["model"] if isinstance(t_ck, dict) and "model" in t_ck else t_ck
        t_missing = teacher.load_state_dict(t_state, strict=False).missing_keys
        if t_missing:
            raise ValueError(f"teacher checkpoint 不完整，缺少: {t_missing[:8]}")
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False
        print(f"Teacher 已加载并冻结: {args.teacher_ckpt}", flush=True)

    optimizer = _build_optimizer(model, lr=args.lr, opp_lr_scale=args.opp_lr_scale, weight_decay=args.weight_decay)
    base_lrs = [float(g["lr"]) for g in optimizer.param_groups]
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_amp else None

    start_epoch = 0
    resume_shard_idx = 0
    global_step = 0
    best_val_loss = float("inf")
    schedule_total_steps = 0
    warmup_steps = 0

    if args.resume and last_ckpt.exists():
        ck = torch.load(last_ckpt, map_location=device)
        if ck.get("mode", "student") != args.mode:
            raise ValueError(f"resume mode 不匹配: checkpoint={ck.get('mode')} args={args.mode}")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        if scaler is not None and ck.get("scaler") is not None:
            scaler.load_state_dict(ck["scaler"])
        start_epoch = int(ck.get("epoch", 0))
        resume_shard_idx = int(ck.get("next_shard_idx", 0))
        global_step = int(ck.get("global_step", 0))
        best_val_loss = float(ck.get("best_val_loss", float("inf")))
        if best_ckpt.exists():
            best_ck = torch.load(best_ckpt, map_location="cpu")
            best_prev = float(best_ck.get("val_res", {}).get("loss", float("inf")))
            best_val_loss = min(best_val_loss, best_prev)
        print(
            f"已恢复断点: epoch={start_epoch}, next_shard={resume_shard_idx}, step={global_step}, best_val={best_val_loss:.5f}",
            flush=True,
        )

    if args.scheduler == "cosine":
        steps_per_epoch = _estimate_epoch_optimizer_steps(train_shards, args.batch_size, args.grad_accum)
        schedule_total_steps = (
            int(args.total_train_steps)
            if args.total_train_steps > 0
            else steps_per_epoch * max(1, args.epochs)
        )
        if args.max_steps > 0 and args.total_train_steps <= 0:
            schedule_total_steps = min(steps_per_epoch * max(1, args.epochs), int(args.max_steps))
        schedule_total_steps = max(1, schedule_total_steps)
        warmup_steps = int(round(schedule_total_steps * args.warmup_ratio))
        print(
            f"Scheduler=cosine | total_steps={schedule_total_steps} | warmup={warmup_steps} | min_lr_ratio={args.min_lr_ratio}",
            flush=True,
        )

    rng = np.random.default_rng(args.seed)
    t_start = time.time()
    history: List[dict] = []
    stop_early = False

    for epoch in range(start_epoch, args.epochs):
        if stop_early:
            break
        t_ep = time.time()
        should_freeze = epoch < args.freeze_opp_epochs
        freeze_opp_encoder(model, freeze=should_freeze)
        model.train()
        _, trainable_p = count_parameters(model)
        print(
            f"\n--- Epoch {epoch + 1}/{args.epochs} | opp_frozen={should_freeze} | trainable={trainable_p / 1e6:.2f}M ---",
            flush=True,
        )

        # 确定性每轮分片顺序，保证分片级续训不重不漏
        ep_rng = np.random.default_rng(args.seed + epoch * 997)
        shard_order = list(train_shards)
        ep_rng.shuffle(shard_order)

        ep_loss = ep_lp = ep_lt = ep_lw = ep_ls = ep_lk = 0.0
        ep_n = 0
        start_sh = resume_shard_idx if epoch == start_epoch else 0
        resume_shard_idx = 0
        last_next_ep, last_next_sh = epoch + 1, 0

        optimizer.zero_grad(set_to_none=True)
        accum_cnt = 0

        for sh_i in range(start_sh, len(shard_order)):
            sp = shard_order[sh_i]
            arr = load_v3_shard(sp)
            n = len(arr["expert_action"])
            perm = ep_rng.permutation(n)

            for s in range(0, n, args.batch_size):
                idx = perm[s : s + args.batch_size]
                b_sp = torch.from_numpy(arr["self_planes"][idx]).float().to(device, non_blocking=True)
                b_af = torch.from_numpy(arr["action_feats"][idx]).float().to(device, non_blocking=True)
                b_lm = torch.from_numpy(arr["legal_mask"][idx]).float().to(device, non_blocking=True)
                b_rt = torch.from_numpy(arr["opp_river_tiles"][idx]).long().to(device, non_blocking=True)
                b_rm = torch.from_numpy(arr["opp_river_meta"][idx]).float().to(device, non_blocking=True)
                b_tp = torch.from_numpy(arr["opp_tile_planes"][idx]).float().to(device, non_blocking=True)
                b_og = torch.from_numpy(arr["opp_global_feats"][idx]).float().to(device, non_blocking=True)
                b_tg = torch.from_numpy(arr["table_global_feats"][idx]).float().to(device, non_blocking=True)

                b_tg = _apply_batch_score_dropout(b_tg, args.score_dropout)

                b_act = torch.from_numpy(arr["expert_action"][idx]).long().to(device, non_blocking=True)
                b_yt = torch.from_numpy(arr["y_opp_tenpai"][idx]).float().to(device, non_blocking=True)
                b_yw = torch.from_numpy(arr["y_opp_waits"][idx]).float().to(device, non_blocking=True)
                b_kd = torch.from_numpy(arr["kyoku_delta_self"][idx]).float().to(device, non_blocking=True)
                b_or = (
                    torch.from_numpy(arr["oracle_feats"][idx]).float().to(device, non_blocking=True)
                    if args.mode in ("teacher", "distill")
                    else None
                )

                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        outs = (
                            model(b_sp, b_af, b_lm, b_rt, b_rm, b_tp, b_og, b_tg, oracle_feats=b_or)
                            if args.mode == "teacher"
                            else model(b_sp, b_af, b_lm, b_rt, b_rm, b_tp, b_og, b_tg)
                        )
                        loss, parts = compute_stage1_loss(
                            outs, b_act, b_yt, b_yw, b_tp, b_kd,
                            w_policy=args.w_policy,
                            w_tenpai=args.w_tenpai,
                            w_wait=args.w_wait,
                            w_score=args.w_score,
                        )
                        if args.mode == "distill":
                            with torch.no_grad():
                                t_logits = teacher(
                                    b_sp, b_af, b_lm, b_rt, b_rm, b_tp, b_og, b_tg,
                                    oracle_feats=b_or,
                                )[0]
                            kl_loss = masked_policy_kl(outs[0], t_logits, b_lm, args.kl_temp)
                            loss = loss + args.w_kl * kl_loss
                            parts["loss_kl"] = float(kl_loss.detach().item())
                            parts["loss"] = float(loss.detach().item())
                        scaled_loss = loss / args.grad_accum
                    scaler.scale(scaled_loss).backward()
                else:
                    outs = (
                        model(b_sp, b_af, b_lm, b_rt, b_rm, b_tp, b_og, b_tg, oracle_feats=b_or)
                        if args.mode == "teacher"
                        else model(b_sp, b_af, b_lm, b_rt, b_rm, b_tp, b_og, b_tg)
                    )
                    loss, parts = compute_stage1_loss(
                        outs, b_act, b_yt, b_yw, b_tp, b_kd,
                        w_policy=args.w_policy,
                        w_tenpai=args.w_tenpai,
                        w_wait=args.w_wait,
                        w_score=args.w_score,
                    )
                    if args.mode == "distill":
                        with torch.no_grad():
                            t_logits = teacher(
                                b_sp, b_af, b_lm, b_rt, b_rm, b_tp, b_og, b_tg,
                                oracle_feats=b_or,
                            )[0]
                        kl_loss = masked_policy_kl(outs[0], t_logits, b_lm, args.kl_temp)
                        loss = loss + args.w_kl * kl_loss
                        parts["loss_kl"] = float(kl_loss.detach().item())
                        parts["loss"] = float(loss.detach().item())
                    (loss / args.grad_accum).backward()

                accum_cnt += 1
                if accum_cnt >= args.grad_accum:
                    if args.scheduler == "cosine":
                        lrs = _scheduled_lrs(
                            base_lrs, global_step + 1, schedule_total_steps,
                            warmup_steps, args.min_lr_ratio,
                        )
                        for group, lr in zip(optimizer.param_groups, lrs):
                            group["lr"] = lr
                    if use_amp:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    accum_cnt = 0
                    global_step += 1

                bs = len(idx)
                ep_n += bs
                ep_loss += parts["loss"] * bs
                ep_lp += parts["loss_policy"] * bs
                ep_lt += parts["loss_tenpai"] * bs
                ep_lw += parts["loss_wait"] * bs
                ep_ls += parts["loss_score"] * bs
                ep_lk += parts.get("loss_kl", 0.0) * bs

                if args.max_steps > 0 and global_step >= args.max_steps:
                    stop_early = True
                    break

            # 处理尾批未满的梯度累积
            if accum_cnt > 0:
                if args.scheduler == "cosine":
                    lrs = _scheduled_lrs(
                        base_lrs, global_step + 1, schedule_total_steps,
                        warmup_steps, args.min_lr_ratio,
                    )
                    for group, lr in zip(optimizer.param_groups, lrs):
                        group["lr"] = lr
                if use_amp:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accum_cnt = 0
                global_step += 1

            # 分片级断点保存（防止 Colab T4 长 Epoch 中途断连）
            # 注：若因 --max-steps 在 shard 中途提前停止，next_shard_idx 保持 sh_i（仅限 smoke，正式续训按完整 shard 边界）
            if (sh_i + 1) % max(1, args.save_every_shards) == 0 or (sh_i + 1) == len(shard_order) or stop_early:
                if stop_early:
                    last_next_ep, last_next_sh = epoch, sh_i
                elif (sh_i + 1) == len(shard_order):
                    last_next_ep, last_next_sh = epoch + 1, 0
                else:
                    last_next_ep, last_next_sh = epoch, sh_i + 1
                torch.save(
                    {
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scaler": scaler.state_dict() if scaler is not None else None,
                        "epoch": last_next_ep,
                        "next_shard_idx": last_next_sh,
                        "global_step": global_step,
                        "best_val_loss": best_val_loss,
                        "mode": args.mode,
                    },
                    last_ckpt,
                )

            if (sh_i + 1) % max(1, args.log_every_shards) == 0 or (sh_i + 1) == len(shard_order) or stop_early:
                el = (time.time() - t_ep) / 60.0
                denom = max(ep_n, 1)
                print(
                    f"Epoch {epoch + 1} | shard {sh_i + 1}/{len(shard_order)} | step={global_step} | "
                    f"loss={ep_loss / denom:.4f} (p={ep_lp / denom:.4f}, t={ep_lt / denom:.4f}, w={ep_lw / denom:.4f}, s={ep_ls / denom:.4f}"
                    + (f", kl={ep_lk / denom:.4f}" if args.mode == "distill" else "")
                    + f") | lr={optimizer.param_groups[0]['lr']:.6g} | {el:.2f} min",
                    flush=True,
                )

            if stop_early:
                break

        val_res = evaluate_v3_shards(
            model,
            val_shards,
            device=device,
            batch_size=args.batch_size,
            use_amp=use_amp,
            max_samples=args.val_max_samples,
            w_policy=args.w_policy,
            w_tenpai=args.w_tenpai,
            w_wait=args.w_wait,
            w_score=args.w_score,
        )
        ep_min = (time.time() - t_ep) / 60.0
        print(
            f">>> Epoch {epoch + 1} 验证 ({ep_min:.2f} min) | val_loss={val_res['loss']:.4f} | "
            f"top1={val_res['top1_acc']:.4f} | top3={val_res['top3_acc']:.4f} | "
            f"illegal={val_res['illegal_rate']:.4f} | tenpai_auc={val_res['tenpai_auc_all']}",
            flush=True,
        )

        if val_res["loss"] < best_val_loss:
            best_val_loss = val_res["loss"]
            torch.save(
                {
                    "model": model.state_dict(),
                    "val_res": val_res,
                    "epoch": epoch,
                    "global_step": global_step,
                    "mode": args.mode,
                },
                best_ckpt,
            )
            print(f"  [新最佳] 已保存 {best_ckpt.name} (val_loss={best_val_loss:.4f})", flush=True)

        # 验证后回写 last_ckpt，确保 best_val_loss 同步，防止下次 --resume 用更差验证覆盖 best
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None,
                "epoch": last_next_ep,
                "next_shard_idx": last_next_sh,
                "global_step": global_step,
                "best_val_loss": best_val_loss,
                "mode": args.mode,
            },
            last_ckpt,
        )

        history.append({"epoch": epoch + 1, "minutes": round(ep_min, 3), "val": val_res})
        gc.collect()

    summary = {
        "device": str(device),
        "params_m": round(tot_p / 1e6, 3),
        "mode": args.mode,
        "global_step": global_step,
        "best_val_loss": best_val_loss,
        "train_total_minutes": round((time.time() - t_start) / 60.0, 2),
        "scheduler": args.scheduler,
        "schedule_total_steps": schedule_total_steps,
        "warmup_steps": warmup_steps,
        "min_lr_ratio": args.min_lr_ratio if args.scheduler == "cosine" else None,
        "final_lrs": [float(g["lr"]) for g in optimizer.param_groups],
        "init_from": args.init_from or None,
        "kl_temp": args.kl_temp if args.mode == "distill" else None,
        "w_kl": args.w_kl if args.mode == "distill" else None,
        "history": history,
    }

    if test_shards and best_ckpt.exists() and not args.skip_test:
        ck = torch.load(best_ckpt, map_location=device)
        model.load_state_dict(ck["model"])
        summary["test"] = evaluate_v3_shards(
            model,
            test_shards,
            device=device,
            batch_size=args.batch_size,
            use_amp=use_amp,
            max_samples=args.val_max_samples,
            w_policy=args.w_policy,
            w_tenpai=args.w_tenpai,
            w_wait=args.w_wait,
            w_score=args.w_score,
        )

    report_path = ckpt_dir / "train_summary_v3_stage1.json"
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.mode == "teacher" and best_ckpt.exists():
        teacher_path = ckpt_dir / "teacher_v3_stage1.pt"
        shutil.copy2(best_ckpt, teacher_path)
        summary["teacher_checkpoint"] = str(teacher_path)
        report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Oracle Teacher 权重已另存: {teacher_path}", flush=True)
    print(f"\n训练结束，摘要已写入: {report_path}", flush=True)
    return summary


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="RiichiDecisionNet V3 Stage 1 纯静态基线训练")
    p.add_argument("--data-dir", type=str, required=True, help="V3 分片目录")
    p.add_argument("--local-cache-dir", type=str, default="", help="可选：将 Drive 分片缓存到本地 SSD 的目录")
    p.add_argument("--ckpt-dir", type=str, required=True, help="检查点与报告输出目录")
    p.add_argument("--v2-ckpt", type=str, default="", help="可选：V2 best_river_reader_static_v2.pt 路径")
    p.add_argument("--init-from", type=str, default="", help="仅热启模型权重：新建优化器/epoch=0/steps=0/best_val_loss=inf")
    p.add_argument("--mode", choices=["student", "teacher", "distill"], default="student")
    p.add_argument("--teacher-ckpt", type=str, default="", help="mode=distill 时的1A Oracle Teacher checkpoint")
    p.add_argument("--kl-temp", type=float, default=2.0)
    p.add_argument("--w-kl", type=float, default=0.4)
    p.add_argument("--scheduler", choices=["constant", "cosine"], default="constant")
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--total-train-steps", type=int, default=0, help="cosine总步数覆盖；0自动按epochs×每轮优化步估算")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--freeze-opp-epochs", type=int, default=1, help="前 N Epoch 冻结 V2 opp_encoder")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--grad-accum", type=int, default=2, help="梯度累积步数")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--opp-lr-scale", type=float, default=0.1, help="解冻后 opp_encoder 学习率倍率")
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--score-dropout", type=float, default=0.15, help="训练期 score_valid 置 0 的概率")
    p.add_argument("--w-policy", type=float, default=1.0)
    p.add_argument("--w-tenpai", type=float, default=0.5)
    p.add_argument("--w-wait", type=float, default=1.0)
    p.add_argument("--w-score", type=float, default=0.3)
    p.add_argument("--max-steps", type=int, default=0, help="最多优化步数（0 不限，本地 smoke 可设 5）")
    p.add_argument("--val-max-samples", type=int, default=0, help="验证/测试最多评估样本数（0 不限）")
    p.add_argument("--save-every-shards", type=int, default=5)
    p.add_argument("--log-every-shards", type=int, default=5)
    p.add_argument("--resume", action="store_true", help="从 last_v3_stage1.pt 断点续训")
    p.add_argument("--skip-test", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p


if __name__ == "__main__":
    train_stage1(build_argparser().parse_args())
