# V3 M2-A GPU Smoke 复核与正式 1A 放行裁决

> **评审对象**：`docs/V3_M2A_GPU_SMOKE_REPORT.md`（Colab Tesla T4 High-RAM 15360 MiB，PyTorch `2.14.1+cu130`，真实旧 15k 天凤分片）  
> **裁决结论**：**CONDITIONAL GO（条件放行正式 1A）**  
> **前置生效条件**：待本地 15k 雀魂分片提取验收完成并合并至 `/content/v3_m2_combined` 后，补跑 1 条约 30 秒的双源非空 + Teacher 自动识别校验命令，通过即直接启动正式 1A，无需重跑 20 步训练 smoke。

---

## 1. Smoke 复核结论（逐项核验）

| 核验项 | 实测结果 | 判定 |
|---|---|---|
| 1A Teacher 热启与 AMP | 285 项权重匹配 + 8 项 `oracle_encoder` 随机初始化，AMP=True，`opp_frozen=True`（5.65M 可训），20 步无 NaN，`illegal=0`，峰值显存 **1217 MiB** | **PASS** |
| 1B Distill 解冻与 KL 通路 | Teacher 冻结加载，Student 全参 10.76M 解冻，修正后 KL 为正且有限（`0.0269`），`illegal=0`，峰值显存 **4939 MiB（4.82 GiB）** | **PASS** |
| ONNX 导出与 CPU 延迟 | `41.452 MB`，B1/B3 全输出最大绝对误差 `2.0981e-5 < 1e-4`，CPU B1 延迟 **15.08 ms < 20 ms** | **PASS** |
| `eval_v3.py` 分源 CLI | 旧天凤 4096 条 `illegal=0`、`by_source.tenhou=4096`、`majsoul=0` 不崩溃 | **PASS（缺雀魂非空与 Teacher CLI 实测）** |

> **补充说明（KL 数值预期）**：smoke 阶段 1B 的 `kl=0.0269` 偏小属于正常现象——因为 smoke Teacher 仅从同一份 15k Student 权重多训了 20 步，两者 logits 分布仍高度接近。正式 1B 对接训满 2 Epoch 的正式 Teacher 后，`kl` 预计会自然升至 `0.1–0.6` 量级。

---

## 2. 四项问题直接裁决

### 2.1 是否足以放行正式 1A？ → **CONDITIONAL GO**

核心 CUDA/AMP/热启/蒸馏/显存/ONNX 工程路径已全部打通，T4 16GB 显存余量超过 10 GiB，不存在显存或数值稳定性隐患。

在 15k 雀魂分片上传解压进 `/content/v3_m2_combined` 后，**正式 1A 开跑前仅需补跑以下 1 条 2-in-1 校验命令**（约 30 秒），一次性补齐当前唯二未实测点（① 双源均非零；② `eval_v3.py` 在 CUDA 上自动识别 `RiichiDecisionTeacherV3` 并读取雀魂 `oracle_feats`）：

```bash
python3 training/eval_v3.py \
  --ckpt /content/m2a_gpu_smoke/teacher/teacher_v3_stage1.pt \
  --data-dir /content/v3_m2_combined \
  --split test --max-samples 2048 --report-by-source
```

**放行标准**：退出码 `0`、`by_source.tenhou.samples == 2048`、`by_source.majsoul.samples == 2048`、两侧 `illegal_rate == 0` 且无 NaN。通过后立即启动正式 1A。

### 2.2 Colab Runtime 持久化策略 → **1A 接受本地 SSD + 阶段回传；1B 必须做 Ep1 外部备份**

- **正式 1A（预计 ~2.6–2.8 h）**：**接受**直接将 `--ckpt-dir` 设为 `/content/m2a/stage1a_teacher`，不强制挂载 Google Drive，也不必在训练中途定期上传 129 MB 的 `last_v3_stage1.pt`。
  - **操作要求**：
    1. Epoch 1 验证完成并落盘 `best_v3_stage1.pt`（约第 1.3 h）后，顺手复制为 `ep1_best.pt`（43 MB）并下载/回传一份到本地，作为低成本保险；
    2. 1A 全部结束并跑完 `eval_v3.py --report-by-source` 后，**第一时间**将 `teacher_v3_stage1.pt`（43 MB）、`train_summary_v3_stage1.json`、`eval_test_teacher_by_source.json` 和训练日志打包回传本地归档并记录 SHA-256。
- **后续 1B（预计 ~4.8–5.2 h，Session 2）**：由于耗时近 1A 两倍，若届时仍未挂载 Drive，**强制要求在 Epoch 1 结束（约第 1.7 h）后立即将 `ep1_frozen_best.pt`（43 MB）与 `last_v3_stage1.pt`（129 MB）备份到外部存储/本地**，避免 Ep2 万一断连导致重跑前 2 小时。

### 2.3 正式 1A 超参数是否调整？ → **主体超参严格锁定 Runbook §4.2，仅调密日志间隔**

- **锁定不变**：`--mode teacher --epochs 2 --freeze-opp-epochs 2 --batch-size 512 --grad-accum 2 --lr 5e-4 --opp-lr-scale 0.005 --weight-decay 1e-2 --scheduler cosine --warmup-ratio 0.05 --min-lr-ratio 0.05 --w-policy 1.0 --w-tenpai 1.5 --w-wait 3.0 --w-score 0.3 --score-dropout 0.15 --val-max-samples 0 --save-every-shards 10`。
  - *不建议因显存充裕而增大 batch*：当前等效 batch = 1024 与 15k 基线及 `lr=5e-4` 标定一致，贸然改动会引入不必要的变量。
- **唯一推荐微调**：将 `--log-every-shards` 从 `10` 调密为 **`5`**（118 片 ≈ 每 ~3.5 分钟输出一行进度日志），零性能损耗，便于及时观察 Colab 存活、吞吐稳定性和 loss 趋势。

### 2.4 目录隔离与 Ep1 备份 → **同意，但须防误用 smoke 权重**

- 保留 `/content/m2a_gpu_smoke` 用于上述前置校验没问题，但在前置校验通过、启动正式 1A 后，建议**删除或移走 `/content/m2a_gpu_smoke/teacher/teacher_v3_stage1.pt`**（仅保留日志/JSON），彻底杜绝后续 Session 2 误把 smoke Teacher 传给 1B。
- 正式 1A 输出目录使用 `/content/m2a/stage1a_teacher` 清晰合理。
- **同意在 1A Epoch 1 结束后备份 `ep1_best.pt`**（仅 43 MB）：既做断连保底，也便于事后复盘 Ep1 vs Ep2 的 `top1_acc` 与 `tenpai_auc` 演进。

---

## 3. 执行者开跑前检查清单（注意事项）

1. **代码版本对齐**：确认 Colab 仓库 `git rev-parse HEAD` 已包含最新代码（核对 `5854f50..985dcd5` 之间无遗漏的 `training/` 改动；若仅有文档提交则直接继续）。
2. **数据规模与无泄漏核对**：雀魂 15k 合并进 `/content/v3_m2_combined` 后，确认 `train_*.npz ≈ 118`、`val_*.npz ≈ 16`、`test_*.npz ≈ 16`，且没有任何 `val_*` 或 `test_*` 被放入训练集。
3. **日志持久化**：正式 1A 务必使用 `tee` 或重定向保存完整输出到 `/content/m2a/stage1a_teacher/train_1a.log`，避免浏览器刷新丢失训练曲线。
4. **严格执行 1A → 1B 放行门禁**：1A 完成后必须先跑全量 `eval_v3.py --split test --report-by-source` 并核对门槛：
   - 天凤 test `top1_acc ≥ 74.5%`（若 `< 73.0%` 立即停止排查 `oracle_feats` 通路，不要启动 1B）；
   - 双源 `illegal_rate == 0`；
   - 天凤 test `tenpai_auc_all ≥ 0.9630`。
5. **归档后再释出 Runtime**：确认本地已收到 `teacher_v3_stage1.pt`、`eval_test_teacher_by_source.json`、`train_summary_v3_stage1.json` 且 SHA-256 校验通过，再关闭或重置 Session 1 Runtime。
