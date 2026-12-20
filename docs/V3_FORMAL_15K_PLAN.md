# V3 Stage 1 正式 15,000 场训练方案与决策规范


> **执行状态（2026-12-20 10:30）**：已按本计划完成 Phase 1A/1B、全量 test、V2 同测试基线、分支 B 低 LR 重试与 ONNX parity。工程红线与低 LR 候选的策略硬门槛通过；但该候选 wait Top-5 为 59.1670%，比 V2 基线低 0.15641 pp，**超出豁免允许的 0.15 pp 下限 0.006414 pp**，因此准确状态为 near-pass / **未正式全面通过验收**；详见 [`V3_FORMAL_15K_REPORT.md`](V3_FORMAL_15K_REPORT.md)。下文保留原始计划与门槛；实际结果、回退执行记录、seed 瑕疵与处置建议以新报告为准。

- 编写日期：2026-12-19
- 适用分支与代码：`feat/decision-v3`（不改代码，完全基于现有 `training/train_v3_stage1.py`、`training/eval_v3.py`、`training/export_v3_onnx.py` 执行）
- 运行环境：Google Colab Pro，T4 High-RAM（15,360 MiB VRAM，8 vCPU，AMP FP16）
- 数据规模：Tenhou Houou 2026 + 2025 约 15,000 个完整半庄（预计总样本 ~7.20M：train ~5.76M / ~58 片，val ~0.72M / ~8 片，test ~0.72M / ~8 片）

---

## 1. 3k 扩展与冻结对照：读牌河回退根因判断

在同一 139,411 条测试集上的三组实测结果：

| 指标（139,411 test） | V2 同测试基线 | V3 解冻1轮（1冻+1解） | V3 全程冻结（2冻） | 关键差值 |
|---|---:|---:|---:|---|
| Top-1 切牌准确率 | — | **69.9278%** | 68.0441% | 解冻 **+1.88 pp** |
| 对手立直时 Top-1（n=24,824） | — | **67.9141%** | 60.2240% | 解冻 **+7.69 pp** |
| 听牌 AUC | 0.9637044 | 0.9631725 | **0.9637046** | 解冻 −0.00053；冻结 ≈0 |
| 待牌 Top-3（n=58,006） | 43.2369% | 42.0767% | **43.2352%** | 解冻 −1.16 pp；冻结 ≈0 |
| 待牌 Top-5（n=58,006） | 59.1422% | 58.0285% | **59.1387%** | 解冻 −1.11 pp；冻结 ≈0 |

### 根因拆解（按主次排序）

1. **直接诱因：解冻后的学习率过高 + 无衰减（主因）**
   - 全程冻结对照已用因果消融证明：`opp_encoder` 冻结时读牌河指标与 V2 几乎逐位一致（`OppRiverEncoder` 使用 LayerNorm/GroupNorm，无 BatchNorm 漂移）。回退 100% 发生在第 2 个 Epoch 解冻 `opp_encoder` 之后。
   - `train_v3_stage1.py` 使用**恒定学习率** `AdamW`（无 cosine decay）。`best_river_reader_static_v2.pt` 本身是已经充分收敛的权重；在 3k Epoch 2 中以恒定 `opp_lr = 1e-3 × 0.1 = 1e-4` 连续更新 1,135 步，对已收敛编码器来说步长偏大，直接扰动了精细的待牌概率排序。
2. **结构性梯度失衡：策略头梯度压倒读牌河辅助头（主因）**
   - 在 `RiichiDecisionNetV3` 中，`policy_head` 的梯度同时通过 `opp_token_proj(river_ctx, zone_ctx)` 和风险摘要 `sigmoid(aux_tenpai) * sigmoid(aux_wait)` 反传进 `opp_encoder`。
   - 3k 配置中 `w_policy=1.0`（`loss_policy ≈ 0.80`，100% 样本稠密反传），而读牌河权重被减半为 `w_tenpai=0.5, w_wait=1.0`（有效项分别仅 `~0.074` 和 `~0.228`，且 `loss_wait` 仅在非振听听牌对手上触发，占 `B×3` 槽位的 `58,006 / 418,233 ≈ 13.9%`）。
   - 解冻后 `opp_riichi Top-1` 暴涨 **+7.69 pp**（60.22% → 67.91%），说明策略梯度确实在驱动 `opp_encoder` 学习强攻防特征（立直弃和/对攻压力），但在弱 `aux_loss` 约束下顺带扭曲了 `wait_head` 的纯待牌条件排序。
3. **数据规模与目标基线本身（次因，解释为何未达 60%）**
   - **关键事实**：在 3k 的 2026 测试集上，**V2 基线自身的 wait Top-5 也只有 59.14%**（1k smoke 上仅 58.77%），尚未到 60%。这意味着“wait Top-5 < 60%”不仅有 V3 解冻回退（−1.11 pp），还包含测试集分布/静态副露口径下的基线天花板。
   - 从 1k → 3k，V3 相比同测试 V2 的 wait Top-5 差距已从 **−1.43 pp 缩小到 −1.11 pp**，说明扩大数据量（5× 到 15k）有助于缓解过拟合与梯度噪声，但**单靠扩数据不调超参无法消除梯度竞争**。

### 结论：不能全程冻结，也不能用 0.1 粗暴解冻
- 若 15k 全程冻结：读牌河虽可保平 V2（~59.1%），但会永久损失立直防守/攻防决策能力（3k 上 `opp_riichi Top-1` 差 7.69 pp、总体 Top-1 差 1.88 pp），且**数学上不可能**让读牌河超越 V2 冲向 ≥60%。
- 正确路径是：**阶段 1 冻结预热（让策略主干在 5,600+ 步内充分收敛）→ 备份冻结检查点 → 阶段 2 极低学习率解冻（`opp_lr_scale=0.02`，即 `2e-5`）+ 恢复 V2 原始强度的辅助损失权重（`w_tenpai=1.0, w_wait=2.0`）**。

---

## 2. 正式 15k 推荐训练配置、分阶段命令与耗时预估

### 2.1 推荐方案：2 Epochs = 1 冻结 + 1 极低 LR 解冻（分两步执行以保留冻结备份）

选择 **2 Epochs（1 冻结 + 1 解冻）** 而非“2 冻结 + 1 解冻”的理由：
- 15k 单 Epoch 约 **5,625 优化步**（是 3k 单 Epoch 的 **5×**、是 3k 整个 2-Epoch 训练总步数的 **2.5×**），1 个冻结 Epoch 已足以让 5.61M 的 `self_encoder` / `cross_seat_tf` / `action_trunk` 收敛到平稳区间。
- 相比“2 冻结 + 1 解冻”（约 166 min），“1 冻结 + 1 解冻”（约 125 min）在 Colab T4 单会话内更安全，且可把省下的时间留给：必要时按决策树补跑低 LR 恢复或第 3 轮微调。

> **重要代码细节（必须遵守）**：`train_v3_stage1.py` 在 `--resume` 时会直接执行 `optimizer.load_state_dict(ck["optimizer"])`，**不会**用新命令行参数覆盖优化器里保存的 `lr` / `opp_lr_scale`。因此 **Phase 1A 启动时就必须传入最终的 `--lr 1e-3 --opp-lr-scale 0.02 --w-tenpai 1.0 --w-wait 2.0`**（Epoch 1 期间 `opp_encoder` 冻结，该参数不影响 Epoch 1 更新，但会正确写入 `last_v3_stage1.pt` 的参数组学习率，供 Phase 1B 解冻时生效）。

### 2.2 核心超参数表

| 参数 | 推荐值 | 相对 3k 的改动与理由 |
|---|---|---|
| `--epochs` | Phase 1A `1` → Phase 1B `2` | 两步串行，强制在解冻前留存 `best_ep1_frozen.pt` 回滚点 |
| `--freeze-opp-epochs` | `1` | 15k 下 1 轮 = ~5,625 步，预热足够充分 |
| `--batch-size` / `--grad-accum` | `512` / `2` | 有效 batch = 1,024，T4 15GB 实测最稳 |
| `--lr` | `1e-3` | 保持主干学习率不变 |
| `--opp-lr-scale` | **`0.02`**（`opp_lr = 2e-5`） | 从 `0.1` 降至 `0.02`：15k 步数 5×，总学习率预算 `5625×2e-5 ≈ 0.11`，控制表征漂移 |
| `--w-policy` / `--w-score` | `1.0` / `0.3` | 保持不变 |
| `--w-tenpai` / `--w-wait` | **`1.0` / `2.0`** | 从 `0.5 / 1.0` 翻倍恢复至 V2 原始强度，对抗策略头梯度压制 |
| `--score-dropout` | `0.15` | 保持，兼容 Stage 0 点数 OCR 缺失时的平场回退 |
| `--save-every-shards` | `5` | 约 58 片训练分片，每 ~3.5 min（冻结）/ ~7 min（解冻）落盘一次断点 |
| `--log-every-shards` | `5` | 实时监控 `loss_tenpai` / `loss_wait` 是否抬升 |
| `--val-max-samples` | `150000` | 验证耗时约数分钟，Top-1 抽样标准误 <0.12 pp；最终 test 评估必须用 `0`（全量） |
| `--local-cache-dir` | **留空**（若分片已在 `/content` 本地 SSD） | 避免在 Colab 本地盘重复拷贝 ~15 GB 分片；仅当 `--data-dir` 在 Drive 时启用 |

### 2.3 确切执行命令（本次实际分片目录为 `/content/shards_v3_formal15k`，V2 权重在 `/content/best_river_reader_static_v2.pt`）

**Step 1（Phase 1A）：Epoch 1 冻结预热（跳过训练末自动 test，先留存冻结备份）**
```bash
python training/train_v3_stage1.py \
  --data-dir /content/shards_v3_formal15k \
  --ckpt-dir /content/ckpt_v3_15k \
  --v2-ckpt /content/best_river_reader_static_v2.pt \
  --epochs 1 \
  --freeze-opp-epochs 1 \
  --batch-size 512 \
  --grad-accum 2 \
  --lr 1e-3 \
  --opp-lr-scale 0.02 \
  --weight-decay 1e-2 \
  --score-dropout 0.15 \
  --w-policy 1.0 \
  --w-tenpai 1.0 \
  --w-wait 2.0 \
  --w-score 0.3 \
  --val-max-samples 150000 \
  --save-every-shards 5 \
  --log-every-shards 5 \
  --skip-test \
  --seed 42
```

**Step 2（强制备份冻结检查点，确保 100% 可回滚）**
```bash
cp /content/ckpt_v3_15k/best_v3_stage1.pt /content/ckpt_v3_15k/best_ep1_frozen.pt
cp /content/ckpt_v3_15k/train_summary_v3_stage1.json /content/ckpt_v3_15k/summary_ep1_frozen.json
```

**Step 3（Phase 1B）：断点续训进入 Epoch 2（解冻 `opp_encoder`，`opp_lr=2e-5`）**
```bash
python training/train_v3_stage1.py \
  --data-dir /content/shards_v3_formal15k \
  --ckpt-dir /content/ckpt_v3_15k \
  --epochs 2 \
  --freeze-opp-epochs 1 \
  --batch-size 512 \
  --grad-accum 2 \
  --lr 1e-3 \
  --opp-lr-scale 0.02 \
  --weight-decay 1e-2 \
  --score-dropout 0.15 \
  --w-policy 1.0 \
  --w-tenpai 1.0 \
  --w-wait 2.0 \
  --w-score 0.3 \
  --val-max-samples 150000 \
  --save-every-shards 5 \
  --log-every-shards 5 \
  --skip-test \
  --resume \
  --seed 42
```

**Step 4：全量 Test 独立评估（同时评估 Epoch 2 最佳权重、Epoch 1 冻结备份、以及同测试 V2 基线）**
```bash
# 1) 评估最终最佳权重（全量 test，约 720k 样本）
python training/eval_v3.py \
  --ckpt /content/ckpt_v3_15k/best_v3_stage1.pt \
  --data-dir /content/shards_v3_formal15k \
  --split test \
  --batch-size 512 \
  --max-samples 0 \
  --out-json /content/ckpt_v3_15k/test_eval_v3_15k_best.json

# 2) 评估 Epoch 1 冻结备份（作为同测试 V2 读牌河基线 + 冻结回滚候选，精度与 V2 一致至 1e-5）
python training/eval_v3.py \
  --ckpt /content/ckpt_v3_15k/best_ep1_frozen.pt \
  --data-dir /content/shards_v3_formal15k \
  --split test \
  --batch-size 512 \
  --max-samples 0 \
  --out-json /content/ckpt_v3_15k/test_eval_v3_15k_ep1_frozen.json
```
> 提示：由于 `best_ep1_frozen.pt` 的 `opp_encoder` 权重未做任何梯度更新，它在全量 test 上的 `tenpai_auc_all`、`wait_top3_hit_rate`、`wait_top5_hit_rate` 等价于同测试 V2 基线（3k 实测误差 ≤0.0035 pp）；如需要严格独立 V2 报告，可直接运行新增的独立评估脚本（`training/eval_v2_baseline_v3test.py`，已在真实 fixture 上验证）：
> ```bash
> python training/eval_v2_baseline_v3test.py \
>   --v2-ckpt /content/best_river_reader_static_v2.pt \
>   --data-dir /content/shards_v3_formal15k --split test \
>   --batch-size 2048 --max-samples 0 \
>   --out-json /content/ckpt_v3_15k/v2_baseline_15k_test.json
> ```

**Step 5：通过验收门槛后导出正式 ONNX 并做 parity 校验**
```bash
python training/export_v3_onnx.py \
  --ckpt /content/ckpt_v3_15k/best_v3_stage1.pt \
  --out /content/ckpt_v3_15k/decision_v3_stage1.onnx \
  --report-json /content/ckpt_v3_15k/onnx_parity_15k.json
```

### 2.4 15k 全流程预计耗时（基于 3k T4 实测线性推算）

| 阶段 | 3k 实测基准（12 训练片） | 15k 预计（~58 训练片） | 说明 |
|---|---:|---:|---|
| 样本提取（进行中） | 21.0 min | **~105 min** | 已在运行 |
| Phase 1A：Epoch 1（opp 冻结） | 8.55 min | **~41–43 min** | 含 150k 验证约 45 s |
| Phase 1B：Epoch 2（opp 解冻） | 16.69 min | **~80–83 min** | 含 150k 验证约 45 s |
| 全量 Test 评估（×2 权重）+ ONNX 导出 | 0.8 min（单次，139k） | **~7–9 min** | 全量 test ~720k 样本（`--max-samples 0`） |
| **训练+评估+导出合计** | 26.0 min | **~130–135 min（~2.2 h）** | 加上提取全程约 4.0 h |

---

## 3. 验收门槛与检查点选择 / 回滚决策树

### 3.1 正式版验收门槛（全量 15k test 评估）

1. **工程红线（一票否决）**：
   - `illegal_rate == 0.0`
   - ONNX parity（B1/B3 全部 7 输出）最大误差 `< 1e-4`，CPU Batch=1 延迟 `< 20 ms`，HUD 自动识别 `V3` 正常。
2. **策略门槛（硬指标）**：
   - 全量 test `top1_acc >= 69.93%`（不得低于 3k 扩展的 69.9278%；预期达到 **71.0%–72.5%**）
   - `opp_riichi_top1_acc >= 67.91%`（不低于 3k）
   - `aka5_top1_acc >= 52.0%`（不低于 3k）
3. **读牌河门槛（相对同测试 V2 基线 + 绝对目标）**：
   - **目标达标**：`wait_top5_hit_rate >= 60.0%` **且** `wait_top5 >= V2_baseline - 0.20 pp` **且** `tenpai_auc_all >= V2_baseline - 0.0005`
   - **同测试基线豁免条款**：由于 3k 上 V2 自身 wait Top-5 为 `59.14%`，若 15k 全量 test 上 V2 基线本身 `< 60.0%`，而 V3 满足 `wait_top5 >= V2_baseline - 0.15 pp` 且 `tenpai_auc >= V2_baseline - 0.0003`（即相对 V2 无回退甚至反超），允许按**条件通过**上线，不再因数据集分布上限阻塞 Stage 2。

### 3.2 检查点选择与回滚决策树

```text
全量 test 评估完成（对比 best_v3_stage1.pt [Ep2] vs best_ep1_frozen.pt [Ep1 ≈ V2基线]）
│
├─ [分支 A：全面达标]
│   Ep2 满足：illegal==0 & Top-1 >= 69.93% & (wait_top5 >= 60.0% 或 >= V2 - 0.15pp) & AUC >= V2 - 0.0005
│   ──▶ 选用 Ep2，导出为正式版 decision_v3_stage1.onnx，进入 HUD 联调与 Stage 2。
│
├─ [分支 B：策略达标，但读牌河仍明显回退（wait_top5 < V2 - 0.50pp 或 AUC < V2 - 0.0010）]
│   ├─ 检查 best_ep1_frozen.pt：
│   │   ├─ 若 Ep1 冻结版 Top-1 >= 69.93%（15k 数据红利下有可能达到）：
│   │   │   ──▶ 直接回滚选用 best_ep1_frozen.pt 作为默认安全版（读牌河=V2，策略不低于3k）。
│   │   └─ 若 Ep1 冻结版 Top-1 < 69.93%（例如 69.2%，且 opp_riichi 显著弱于 Ep2）：
│   │       ──▶ 用新 ckpt 目录从 best_ep1_frozen.pt 重启 1 轮极保守解冻微调：
│   │           不加 --resume（避免沿用旧优化器），仅需 1 个 Epoch（~82 min）：
│   │           建议 --opp-lr-scale 0.005 --w-tenpai 1.5 --w-wait 3.0；
│   │           或临时双轨产出：HUD 默认挂冻结版，Stage 2 决策底座用 Ep2。
│   └─ （注：若需从 best_ep1_frozen.pt 更换 opp_lr_scale 补跑，必须新建 --ckpt-dir 并手动加载权重，
│       或直接在单次短跑前修改 --opp-lr-scale，避免 --resume 恢复旧优化器 lr。）
│
└─ [分支 C：策略未达标（Top-1 < 69.93%）]
    ├─ 若训练曲线仍在明显下降且读牌河健康：
    │   ──▶ 基于 last_v3_stage1.pt 加跑 --epochs 3 --resume（~82 min）。
    └─ 若 loss 异常/停滞或 2025 分片分布异常：
        ──▶ 暂停推广，优先排查 2025+2026 提取统计（meta_v3.json）与 V2 热加载日志（missing==0）。
```

---

## 4. 3k 结论的统计与方法局限 & 15k 跑期间监控清单

### 4.1 3k 结论的统计与方法局限

1. **测试集嵌套非独立**：3k test（139k）包含 1k smoke test（51k），15k test（~720k）也将包含 3k 的 2026 测试半庄（同 crc32 切分）。跨规模比较有样本重叠；唯有**同一测试集上的 V3 vs V2 对比**才是严格无偏的。
2. **牌局内样本强相关（有效样本量远小于 139k）**：同一半庄内的 ~480 个切牌步高度相关，3k test 仅对应 ~300 个独立半庄（15k test 约 ~1,500 个独立半庄）。按独立样本算出的二项标准误会低估真实方差，0.1–0.3 pp 的微小波动可能落在噪声内。
3. **稀缺子集样本量偏小**：3k test 中 `aka5` 仅 `n=779`（95% 置信区间宽约 ±3.5 pp），因此 1k → 3k 的 `+9.2 pp` 增益存在较大抽样波动；15k 下 `aka5` test 预计扩至 ~4,000 条（置信区间收窄至 ±1.5 pp）。
4. **单年份分布（仅 2026）**：3k 未覆盖 2025 牌谱；15k 混合 2026+2025 后需核对两年数据在局风、副露率、平均样本数上无格式漂移。
5. **最优检查点选择目标偏移**：`train_v3_stage1.py` 仅按总 `val_loss` 决定是否覆盖 `best_v3_stage1.pt`。当 `policy_ce` 下降 0.08 而 `wait_bce` 上升 0.005 时，总 `val_loss` 仍会下降并覆盖 `best_v3_stage1.pt`，导致“策略更优但读牌河回退”的权重静默覆盖冻结检查点——这正是本方案要求 **Phase 1A 结束立刻手动备份 `best_ep1_frozen.pt`** 的直接原因。
6. **缺少学习率调度**：当前脚本采用恒定学习率（无 warmup / cosine decay），在 15k 的 11,000+ 总步数下后期可能出现轻微震荡；本轮不改代码，主要靠 `grad_accum=2`（大有效 batch=1,024）与低 `opp_lr_scale=0.02` 控制稳定性。

### 4.2 正式 15k 运行期间监控清单

1. **提取完成后、开训前（必查）**：
   - 检查 `meta_v3.json`：总场次接近 15,000，总样本约 7.0M–7.4M，`train/val/test` 比例接近 `80/10/10`，无 0 样本异常分片。
   - 检查磁盘剩余空间：`df -h /content`（需保留 ≥20 GB 空间；分片在 `/content` 时**不要**再传 `--local-cache-dir`）。
   - 确认启动日志打印 `已热加载 V2 编码器权重 ... | missing=0` 与 `训练设备: cuda | AMP=True`。
2. **Phase 1A（Epoch 1 冻结，~42 min）**：
   - 确认日志打印 `opp_frozen=True | trainable=5.61M`。
   - 每 5 片日志观察 `p`（policy CE）是否平稳下降（预期 ~1.05 → ~0.82），无 `NaN`/`Inf`。
   - Epoch 1 验证结束：核对 `tenpai_auc` 与 `wait_top5` 应与 V2 持平，**立即备份 `best_ep1_frozen.pt`**（建议顺手拷一份到 Drive 防断连）。
3. **Phase 1B（Epoch 2 解冻，~82 min）**：
   - 确认续训日志打印 `已恢复断点: epoch=1, next_shard=0` 且 `opp_frozen=False | trainable=10.76M`。
   - **重点盯防前 15 片（前 3 次日志）**：对比 `t=`（tenpai BCE）与 `w=`（wait BCE）相对 Epoch 1 末尾的变化——若 `w` 持续抬升 >`+0.015` 或出现震荡，说明 `0.02` 仍偏大，记录现象并在验证后按决策树处理。
   - 每 30–40 分钟关注一次 Colab 会话活性，避免长时间无交互触发断连（即便断连，也可直接用原命令 `--resume` 从最近 5 片断点续训）。
4. **训练结束与收尾**：
   - 跑完 Step 4 全量 test 评估与 Step 5 ONNX 导出+parity，将 `best_v3_stage1.pt`、`best_ep1_frozen.pt`、`decision_v3_stage1.onnx` 与全部 JSON 报告打包下载到本地 `_artifacts/v3_15k/`。
   - 校验本地文件完整后，执行 **Runtime → Disconnect and delete runtime**，确认 0 active sessions 停止扣费。
