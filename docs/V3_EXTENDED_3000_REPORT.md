# V3 Stage 1 扩展实验报告（3,000 场，Colab T4 High-RAM）

- 日期：2026-12-19
- 运行环境：Google Colab Pro，T4 High-RAM（15,360 MiB，8 vCPU），PyTorch 2.14.1+cu130，AMP
- 数据：Tenhou Houou 2026，前 3,000 个完整半庄（含 smoke 用的前 1,000 场）
- 代码：`feat/decision-v3`，训练脚本 `training/train_v3_stage1.py`，评估 `training/eval_v3.py`，导出 `training/export_v3_onnx.py`
- 权重初始化：热加载真实 V2 编码器 `best_river_reader_static_v2.pt`（`missing=0`）

## 1. 结果摘要

| 阶段 | 结果 |
|---|---|
| 样本提取 | **1,439,585** 条；**21.0 min**（1,259.5 s）；train **1,158,072** / val **142,102** / test **139,411**；16 个分片（train 12、val 2、test 2，train 末片 58,072，val/test 末片 42,102 / 39,411） |
| 训练 | **2 Epoch，2,270 步，25.25 min**（Epoch 1 8.548 min，Epoch 2 16.689 min）；验证用 100,000 样本上限，best val loss **1.113516** |
| 独立评估+导出 | 全量 test 评估（139,411）+ ONNX 导出+parity：**47 s** |
| ONNX | **41.452 MB**；8 输入 / 7 输出；CPU Batch=1 **11.88 ms**；B1/B3 全部输出最大误差 **≤1.91e-5** |
| 合法性 | **illegal_rate = 0** |

> 说明：3,000 场测试集包含 smoke 1,000 场的测试样本，因此“扩展实验 vs smoke”的提升可能包含数据规模红利；下面所有 V3 vs V2 对比均为**同一 139,411 条 test 集**。全程无 NaN、无训练失败。

## 2. 完整测试集指标（139,411 条）

| 指标 | V2 同测试集基线 | V3 3k 扩展 | V3 − V2 |
|---|---:|---:|---:|
| Top-1 切牌准确率 | —（V2 无策略头） | **69.9278%** | — |
| Top-3 切牌准确率 | — | **94.9495%** | — |
| 赤 5 识别 Top-1（n=779） | — | **51.9897%** | — |
| 对手立直时 Top-1（n=24,824） | — | **67.9141%** | — |
| 自家听牌附近 Top-1（n=58,040） | — | **76.4748%** | — |
| 听牌 AUC（全量） | 0.9637044 | 0.9631725 | **−0.0005319** |
| 待牌 Top-3（非振听 n=58,006） | 43.2369% | 42.0767% | **−1.1602 pp** |
| 待牌 Top-5（非振听 n=58,006） | 59.1422% | 58.0285% | **−1.1137 pp** |

其他测试指标：loss 1.121010；policy CE 0.801354；tenpai BCE 0.147063；wait BCE 0.228266；score Huber 0.059528；illegal 0。

### 2.1 与 V2 基线的结论（重要）

- **策略头明显可用**：Top-1 69.93%、Top-3 94.95%、赤 5 51.99%、立直时 67.91%。V2 只有读牌河两个头，不能直接比较切牌准确率；但 V3 已显著超过 smoke 的 68.06%/94.19%/42.76%。
- **读牌河头出现小幅回退**：同一 139,411 条 test 上，V3 相比 V2 基线 tenpai AUC −0.00053、wait Top-3 −1.16 pp、wait Top-5 −1.11 pp。
- **原因可从训练日志定位**：Epoch 1 冻结 V2 编码器时验证 wait Top-5 = 59.01%、Top-3 = 43.18%、AUC = 0.96351，已基本与 V2 基线持平；Epoch 2 解冻编码器（lr×0.1）后，策略 Top-1 从 67.28% 升到 70.23%，但 wait Top-5 回落到 58.09%、Top-3 回落到 42.41%。**当前 0.1 的 opp_lr_scale 在放大策略头的同时轻微破坏了读牌河表征。**
- 计划里 wait Top-5 ≥60% 的验收目标**尚未达到**。正式 15k 运行不应直接复用本配置；建议：
  1. 前 2 个 Epoch 保持 `opp_encoder` 冻结，只在最后 1 个 Epoch 以更低 `opp_lr_scale`（如 0.02–0.03）微调；或
  2. 提高读牌河辅助损失权重（`--w-tenpai 1.0 --w-wait 2.0`，对齐 V2 原始训练），并同时监控策略头；
  3. 始终在相同 test 上计算 V2 同测试基线；触发 wait Top-5 回退时回滚到冻结编码器的最优检查点。

### 2.2 补充实验：编码器全程冻结（读取河保护）

为验证回退来源，追加了一次 **`--epochs 2 --freeze-opp-epochs 2`** 的 3k 实验（其余配置不变，检查点目录 `/content/ckpt_v3_ext3k_frozen`，训练 17.27 min）：

| 指标（139,411 test） | V2 同测试基线 | V3 扩展（冻结 1 + 解冻 1） | V3 扩展（全程冻结 2） |
|---|---:|---:|---:|
| Top-1 切牌准确率 | — | **69.9278%** | 68.0441% |
| Top-3 切牌准确率 | — | **94.9495%** | 93.6971% |
| 赤 5 Top-1 | — | **51.9897%** | 46.2131% |
| opp_riichi Top-1 | — | **67.9141%** | 60.2240% |
| near_tenpai Top-1 | — | **76.4748%** | 75.3859% |
| tenpai AUC | 0.9637044 | 0.9631725 | **0.9637046** |
| wait Top-3 | 43.2369% | 42.0767% | **43.2352%** |
| wait Top-5 | 59.1422% | 58.0285% | **59.1387%** |
| illegal rate | 0 | 0 | 0 |

- **全程冻结**时读牌河三个指标与 V2 同测试基线几乎逐位一致（AUC +2e-7、Top-3 −0.0017 pp、Top-5 −0.0035 pp），说明回退确实来自第 2 个 Epoch 解冻编码器。
- 全程冻结时验证集策略 Top-1 68.50%（Epoch 1 67.211% → Epoch 2 68.50%），低于解冻后的 70.228%；也就是 **用约 1.9 pp Top-1 换取读牌河与 V2 持平**。
- 对 HUD 的两个候选：
  - **策略优先**：`decision_v3_stage1_ext3k.onnx`（69.93% Top-1；读牌河比 V2 低约 1.1 pp）。
  - **读牌河保真优先**：`decision_v3_stage1_ext3k_frozen.onnx`（读牌河 = V2 同测试；Top-1 68.04%）。
- 正式 15k 建议：先冻结编码器 2–3 个 Epoch 把策略头练起来，再以 `--opp-lr-scale 0.02~0.03` 解冻 1 个 Epoch，并把 `--w-tenpai 1.0 --w-wait 2.0` 调回 V2 原始强度；按验证集同时约束 policy 与 read-river，最终选择两者都不低于 V2 基线的检查点。

## 3. 训练曲线

| Epoch | 时间 | 阶段 | val loss | Top-1 | Top-3 | tenpai AUC | wait Top-3 | wait Top-5 | aka5 Top-1 | opp_riichi Top-1 |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8.548 min | opp 冻结（trainable 5.61M） | 1.207692 | 67.28% | 93.288% | 0.963507 | 43.181% | 59.012% | 46.643% | 60.237% |
| 2 | 16.689 min | opp 解冻，lr×0.1 | **1.113516** | **70.228%** | **95.005%** | 0.963085 | 42.409% | 58.087% | 55.124% | 68.447% |

训练配置：`--epochs 2 --freeze-opp-epochs 1 --batch-size 512 --grad-accum 2 --lr 1e-3 --opp-lr-scale 0.1 --score-dropout 0.15 --w-tenpai 0.5 --w-wait 1.0 --save-every-shards 2 --log-every-shards 1 --val-max-samples 100000`，seed 42。

## 4. 从 smoke 到 3k 扩展的变化

| 指标 | smoke（1k games，test 51,257） | 3k 扩展（test 139,411） | 变化 |
|---|---:|---:|---:|
| loss | 1.173259 | 1.121010 | −0.052249 |
| policy CE | 0.855445 | 0.801354 | −0.054091 |
| Top-1 | 68.0648% | 69.9278% | **+1.8630 pp** |
| Top-3 | 94.1920% | 94.9495% | +0.7575 pp |
| 赤 5 Top-1 | 42.7562% | 51.9897% | **+9.2335 pp** |
| opp_riichi Top-1 | 65.8474% | 67.9141% | +2.0667 pp |
| near_tenpai Top-1 | 74.7594% | 76.4748% | +1.7154 pp |
| tenpai AUC | 0.9642419 | 0.9631725 | −0.0010694 |
| wait Top-3 | 42.5241% | 42.0767% | −0.4474 pp |
| wait Top-5 | 57.3416% | 58.0285% | +0.6869 pp |
| illegal rate | 0 | 0 | — |

smoke 的 V2 同测试基线 wait Top-5 为 58.7710%；3k 扩展的 V2 同测试基线 wait Top-5 为 59.1422%。**V3 的读牌河仍略低于同测试 V2，但差距从 −1.43 pp 缩小到 −1.11 pp。**

## 5. ONNX 与 HUD 验证

- 导出：`decision_v3_stage1_ext3k.onnx`，**41.452 MB**，8 输入 / 7 输出，opset 17。
- parity（PyTorch vs ONNXRuntime）：B1 最大误差 `aux_tenpai` **1.9073e-5**；B3 最大误差 `aux_tenpai` **1.5259e-5**；其余输出均 ≤1.05e-5；CPU Batch=1 **11.88 ms**。
- `main_hud.py` 已新增候选文件名 `decision_v3_stage1_ext3k.onnx`（自动发现顺序在正式模型之后、smoke 之前）。
- 本地 headless 真实 UI 验证：自动识别 `V3-CPU` / `decision_v3_stage1_ext3k.onnx`；单帧推理 **36.3 ms**、含牌效总 **45.5 ms**；`recommend_v3` 正常生成 Top-3、15 个手牌卡片（14 张手牌+stretch）和调试 JSON；无异常。
- 已实测真实 V2 ONNX 与 V3 ONNX 在同一 `RiskAnalysisEngine` 中分别识别为 `V2-CPU` / `V3-CPU`，V2/Mock 回退路径正常。

## 6. 产物位置（本地，未入库）

- `_artifacts/v3_ext3k/ckpt_v3_ext3k/best_v3_stage1.pt`（42 MB）
- `_artifacts/v3_ext3k/ckpt_v3_ext3k/decision_v3_stage1_ext3k.onnx`（42 MB）
- `_artifacts/v3_ext3k/ckpt_v3_ext3k/test_eval_v3_ext3k.json`
- `_artifacts/v3_ext3k/ckpt_v3_ext3k/train_summary_v3_stage1.json`
- `_artifacts/v3_ext3k/ckpt_v3_ext3k/onnx_parity_ext3k.json`
- `_artifacts/v3_ext3k/shards_v3_ext3k/meta_v3.json`
- `_artifacts/v3_ext3k_frozen/ckpt_v3_ext3k_frozen/best_v3_stage1.pt`、`decision_v3_stage1_ext3k_frozen.onnx`、`test_eval_v3_ext3k_frozen.json`、`train_summary_v3_stage1.json`、`onnx_parity_ext3k_frozen.json`（全程冻结补充实验；ONNX 41.452 MB，B1 最大误差 1.14e-5、B3 最大误差 2.67e-5，CPU B1 12.74 ms）
- `riichi_tactical_hud/decision_v3_stage1_ext3k.onnx`（本地 HUD 测试副本，`*.onnx` 被 gitignore）
- `riichi_tactical_hud/decision_v3_stage1_ext3k_frozen.onnx`（读牌河保真候选，本地 HUD 测试副本）
- 原始压缩包：`_artifacts/v3_ext3k/v3_ext3k_artifacts.zip`（76.19 MB）
- 原始压缩包：`_artifacts/v3_ext3k_frozen/v3_ext3k_frozen_artifacts.zip`（76.23 MB）

> Colab 运行期间收到 inactivity disconnect 提示；点击 Reconnect 后原会话恢复，`/content` 中分片、检查点、日志均保留，训练实际已完整结束。产物经临时文件托管下载到本地。
> 两个模型的结果与产物均已保存并校验后，已执行 **Runtime → Disconnect and delete runtime**；账户显示 0 active sessions，Compute Units 不再扣减。

## 7. 下一步

1. **正式 Stage 1（约 15,000 场）**：先解决读牌河回退（冻结编码器更久 / 降低 opp lr / 提高 aux loss），目标 wait Top-5 ≥60%，策略 Top-1 不低于 3k 扩展的 69.93%；保存同测试 V2 基线。
2. 把正式 ONNX 命名为 `decision_v3_stage1.onnx` 放入 HUD，并用真实雀魂 16:9 截图做端到端联调。
3. Stage 2 IQL（需补 `s'`、轨迹、终止奖励建模与独立评估器）、Stage 3 PPO、Stage 0 点数/本场/供托 OCR。
