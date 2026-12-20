# V3 M2-A（30k 混源 + Oracle 蒸馏）T4 16GB 训练执行手册

> **定位**：本文档为 M2-A（15k 天凤凤凰桌 + 15k 雀魂王座之间 = 30k 完整四人半庄，单卡 Colab T4 16GB）的精确执行 Runbook。  
> **前置代码基线**：`feat/decision-v3` @ `93497f3`（M2-Wave1 已合入，60 passed / 0 skipped）。  
> **参考对比基线**：已发布 `v3-stage1-static-15k`（`_artifacts/v3_15k/lowlr/selected_artifacts/best_v3_stage1_model_only.pt`，SHA-256 `80aa546139a05ba6567f4deef85a9971aef3129dae187a80c5bf6a5c81193b28`）。

---

## 0. 开跑前必做的 3 处极小代码补丁（共 ~10 行）

在启动 Colab T4 之前，建议先在本地合入以下 3 处精准补丁并跑通 `pytest`（均为单点修复，不改动观测规格与网络结构）：

1. **`training/train_v3_stage1.py`（放宽 `--init-from` 以支持 Student → Teacher 热启）**  
   - **现状**：第 172 行只要 `missing` 非空即抛 `ValueError`，导致 15k Static Student 权重无法热启 1A Oracle Teacher（缺 `oracle_encoder.*`）。  
   - **改动**：仅当 `args.mode == "teacher"` 时，允许缺失键**严格限定**为 `k.startswith("oracle_encoder.")`，其余任何键缺失仍报错；同时打印新随机初始化的 `oracle_encoder` 参数张量数量。
2. **`training/train_v3_stage1.py`（修正 `masked_policy_kl` 归一化尺度）**  
   - **现状**：第 98 行 `per_action.sum() / mask.float().sum().clamp_min(1.0) * (temperature ** 2)` 按合法动作总数（约 10–12 × B）做平均，数值比标准逐样本 KL 缩小了 ~10 倍，导致 `--w-kl 0.4` 实际有效权重仅 ~0.04。  
   - **改动**：改为逐样本求和再按 batch 平均：`return per_action.sum(dim=-1).mean() * (temperature ** 2)`。  
   - **若暂不改此行**：1B 命令中请将 `--w-kl` 从 `0.4` 改为 `2.5` 以补偿 ~10× 尺度差（但仍强烈建议直接修复代码，保证后续 M2-B 指标口径统一）。
3. **`training/eval_v3.py`（`main()` 自动识别 Teacher 检查点）**  
   - **现状**：`evaluate_v3_shards()` 已支持 `RiichiDecisionTeacherV3`，但 `main()` 第 320 行写死了 `model = RiichiDecisionNetV3().to(device)`，直接用 `eval_v3.py` 评估 `teacher_v3_stage1.pt` 会因多余 `oracle_encoder.*` 键报错。  
   - **改动**：在 `load_state_dict` 前检查 `any(k.startswith("oracle_encoder.") for k in state_dict)`，为真时实例化 `RiichiDecisionTeacherV3()`。

---

## 1. 合并数据目录结构与防泄漏纪律

### 1.1 目录布局（全部落地到本地 SSD `/content/v3_m2_combined`）

严禁在训练循环中直接从挂载的 Google Drive 逐片读取 `.npz`（I/O 抖动会拖慢 T4 20–40%）。先将天凤 15k 与雀魂 15k 分片全部解压/复制到 `/content/v3_m2_combined`：

```text
/content/v3_m2_combined/
├── train_0000.npz ... train_0058.npz      # 天凤 15k 训练集（59 片，~5.75M 样本，无 source_id 默认 0=tenhou）
├── train_ms_0000.npz ... train_ms_XXXX.npz # 雀魂 15k 训练集（~59 片，~5.75M 样本，source_id=1）
├── val_0000.npz ... val_0007.npz          # 天凤 15k 验证集（8 片，~0.71M 样本）
├── val_ms_0000.npz ... val_ms_XXXX.npz    # 雀魂 15k 验证集（~8 片，~0.71M 样本）
├── test_0000.npz ... test_0007.npz        # 天凤 15k 固定测试集（8 片，712,371 样本，回归锚点）
└── test_ms_0000.npz ... test_ms_XXXX.npz  # 雀魂 15k 独立测试集（~8 片，~0.71M 样本）
```

### 1.2 三条防泄漏与防偏差铁律

1. **绝不把旧 `val_*.npz` 混入 `train`**：保持天凤与雀魂各自的 8:1:1 半庄级 `crc32` 划分。旧 `test_*.npz` 与新 `test_ms_*.npz` 严格隔离在训练外。
2. **训练期混源自动打乱**：`train_v3_stage1.py` 每个 Epoch 会以确定性种子对 `train_*.npz` 列表做 `shuffle`，天凤与雀魂分片会自动交错采样，不会出现分源顺序偏差。
3. **正式训练必须设 `--val-max-samples 0`（关键！）**：`sorted(glob("val_*.npz"))` 会把 `val_0000..0007`（天凤）全排在 `val_ms_*`（雀魂）之前。如果沿用旧的 `--val-max-samples 100000`，验证集只读前 1–2 片就截断，**几乎完全看不到雀魂验证样本**！全量 16 片 val（~1.42M 样本）在 T4 上前向仅需 ~3.5 分钟/轮，2 个 Epoch 共只多 ~7 分钟，换取双源无偏的 `best_val_loss` 选择，性价比极高。

### 1.3 开跑前数据校验命令

```bash
ls /content/v3_m2_combined/train_*.npz | wc -l    # 预期 ~118
ls /content/v3_m2_combined/val_*.npz   | wc -l    # 预期 ~16
ls /content/v3_m2_combined/test_*.npz  | wc -l    # 预期 ~16
```

---

## 2. 核心决策与精确超参数

### 2.1 Stage 1A：Oracle Teacher（全信息教师模型）

- **初始化决策**：**从已发布 15k Static best (`best_v3_stage1_model_only.pt`) 热启**，仅随机初始化 `oracle_encoder.*`。  
  - *理由*：比从零/仅加载 V2 encoder 省 1–2 个 Epoch 的基础策略收敛时间，在 2 Epoch 预算内把算力全部集中在学习 `oracle_feats → 动作精修` 上。
- **`opp_encoder` 冻结决策**：**全程冻结（`--freeze-opp-epochs 2`）**。  
  - *理由*：① Teacher 已通过 `oracle_feats` 直接看到三家完整手牌与精确向听，无需解冻 `opp_encoder` 拟合读牌河；② 保持 V2 读牌河表征零漂移；③ 跳过 `opp_encoder` 反向传播，单轮耗时减半（~75–80 min/Ep，2 Ep 合计仅 **~2.6 小时**）。
- **超参数表**：

| 参数 | 推荐值 | 说明 |
|---|---|---|
| `--mode` | `teacher` | 训练 `RiichiDecisionTeacherV3`，结束后自动另存 `teacher_v3_stage1.pt` |
| `--init-from` | `best_v3_stage1_model_only.pt` | 15k Static 最佳权重热启（仅 `oracle_encoder.*` 随机初始化） |
| `--epochs` | `2` | 30k × 2 Ep ≈ 22,600 优化步 |
| `--freeze-opp-epochs` | `2` | 全程冻结 `opp_encoder` |
| `--batch-size` / `--grad-accum` | `512` / `2` | 等效 batch = 1024（与 15k 基线一致） |
| `--lr` | `5e-4` | 已预热主干，使用 15k 首轮的一半学习率防震荡 |
| `--scheduler` / `--warmup-ratio` / `--min-lr-ratio` | `cosine` / `0.05` / `0.05` | 约 1,130 步 warmup，末尾退火至 `2.5e-5` |
| `--w-policy` / `--w-tenpai` / `--w-wait` / `--w-score` | `1.0` / `1.5` / `3.0` / `0.3` | 沿用 15k 低 LR 分支验证过的辅助头平衡权重 |
| `--score-dropout` | `0.15` | 保持对 Stage 0 点数 OCR 缺失/回退态的鲁棒性 |
| `--val-max-samples` | `0` | 全量双源 val（~3.5 min/轮） |
| `--save-every-shards` / `--log-every-shards` | `10` / `10` | 30k 共 ~118 片，每 ~10 片（约 6–7 分钟）落盘一次 |

### 2.2 Stage 1B：无 Oracle Student 蒸馏

- **初始化决策**：**从已发布 15k Static best (`best_v3_stage1_model_only.pt`) 热启**（**不要**从 1A Teacher 剥离 `oracle_encoder` 后的基础权重热启）。  
  - *理由*：1A Teacher 的 `cross_seat_tf` 与 `policy_head` 已适配 `oracle_delta` 残差分支，拿掉 Oracle 后隐状态分布发生偏移；而 15k Static best 本身就是无 Oracle 空间里最干净的收敛点。
- **`opp_encoder` 冻结决策**：**Epoch 1 冻结 + Epoch 2 极低 LR 解冻（`--freeze-opp-epochs 1 --opp-lr-scale 0.005`）**。  
  - *理由*：Epoch 1 在不扰动读牌河的前提下，先让主干吸收雀魂 15k 新分布与 Teacher 软标签；Epoch 2 以 `opp_lr ≤ 2.5e-6`（配合 cosine 退火实效更低）微调 `opp_encoder`，在防止 `wait_top5` 回退的同时捕获 30k 混源牌河特征。
- **超参数表**：

| 参数 | 推荐值 | 说明 |
|---|---|---|
| `--mode` | `distill` | 冻结 Teacher 前向产出软目标 + 合法动作掩码 $T^2\text{KL}$ |
| `--init-from` | `best_v3_stage1_model_only.pt` | 从 15k Static best 热启 Student |
| `--teacher-ckpt` | `.../m2a_teacher/teacher_v3_stage1.pt` | 1A 产出的最佳 Teacher |
| `--epochs` | `2` | Ep1 冻结 + Ep2 极低 LR 解冻 |
| `--freeze-opp-epochs` | `1` | 与 15k 成功经验一致 |
| `--batch-size` / `--grad-accum` | `512` / `2` | 若 T4 16GB 偶发 OOM（极低概率），降为 `256` / `4` 保持等效 1024 |
| `--lr` / `--opp-lr-scale` | `5e-4` / `0.005` | `opp_encoder` 峰值仅 `2.5e-6`，随 cosine 进一步衰减 |
| `--scheduler` / `--warmup-ratio` / `--min-lr-ratio` | `cosine` / `0.05` / `0.05` | 平滑衔接冻结→解冻切换，减少后期抖动 |
| `--kl-temp` | `2.0` | 经典温度 $T=2$，保留次优切牌排序信息 |
| `--w-policy` / `--w-kl` | `0.6` / `0.4`（修复 KL 归一化后） | 真值 CE 与 Teacher 软标签 60/40 平衡；*未修代码时改用 `--w-kl 2.5`* |
| `--w-tenpai` / `--w-wait` / `--w-score` | `1.5` / `3.0` / `0.3` | 严防读牌河辅助头被策略梯度稀释 |
| `--score-dropout` | `0.15` | 与 1A 一致 |
| `--val-max-samples` | `0` | 全量双源 val |
| `--save-every-shards` / `--log-every-shards` | `10` / `10` | 每 ~10–15 分钟落盘一次，方便断点 `--resume` |

---

## 3. T4 16GB 耗时与 Session 拆分预估

以 15k 实测基准（59 train shards：冻结 1 Ep = `37.63 min`，解冻 1 Ep = `74.0 min`）线性外推至 30k（~118 train shards）：

| 阶段 | 计算构成 | 预估耗时 | 建议归属 Session |
|---|---|---|---|
| **Pre-check GPU Smoke** | 1A 20 步 + 1B 20 步 + 导出验证 | ~5–8 min | Session 1 |
| **1A Oracle Teacher（2 Ep 全冻结）** | ~78 min × 2 + 全量 val ~7 min | **~2.6–2.8 h** | Session 1 |
| **1A 全量 Test 分源评估** | 16 片 test（~1.42M 样本） | ~10 min | Session 1 |
| **1B Student Distill（Ep1 冻结 + Ep2 解冻）** | Ep1 ~100 min + Ep2 ~195 min + 全量 val ~7 min | **~4.8–5.2 h** | Session 2 |
| **1B 全量 Test 分源评估 + ONNX 导出校验** | 16 片 test + ORT parity | ~15–20 min | Session 2 |
| **总计** | — | **~7.8–8.4 h** | **拆为 2 个独立 T4 Session** |

> **关键说明**：因为 1A 全程冻结 `opp_encoder` 省下了 ~75 分钟，总耗时控制在 **~8 小时**以内（优于原先 9 小时预估）。拆成两个独立 T4 Session（Session 1 ~3h，Session 2 ~5.5h）并把 `--ckpt-dir` 指向 Google Drive，可彻底规避 Colab 单次断连风险；若中途断连，直接去掉 `--init-from` 改加 `--resume` 即可从 `last_v3_stage1.pt` 无缝续训。

---

## 4. 可直接复制执行的命令清单

假设仓库在 `/content/majiang-realtime-ansys`，数据在 `/content/v3_m2_combined`，15k 基线权重在 `/content/drive/MyDrive/mj_v3/v3_15k/best_v3_stage1_model_only.pt`，检查点目录在 `/content/drive/MyDrive/mj_v3/m2a/`。

### 4.1 开跑前 T4 GPU Smoke（必须全部通过再进正式训练）

```bash
cd /content/majiang-realtime-ansys
export BASE_CKPT="/content/drive/MyDrive/mj_v3/v3_15k/best_v3_stage1_model_only.pt"
export DATA_DIR="/content/v3_m2_combined"
export SMOKE_DIR="/content/m2a_gpu_smoke"

# 1) 1A Teacher GPU Smoke（验证热启、FP16 AMP、oracle_feats、显存峰值）
python3 training/train_v3_stage1.py \
  --data-dir "$DATA_DIR" \
  --ckpt-dir "$SMOKE_DIR/teacher" \
  --mode teacher \
  --init-from "$BASE_CKPT" \
  --epochs 1 --freeze-opp-epochs 1 \
  --batch-size 512 --grad-accum 2 \
  --lr 5e-4 --scheduler cosine --warmup-ratio 0.1 --min-lr-ratio 0.05 \
  --w-policy 1.0 --w-tenpai 1.5 --w-wait 3.0 --w-score 0.3 \
  --max-steps 20 --val-max-samples 4096 --skip-test --log-every-shards 1

# 2) 1B Student Distill GPU Smoke（验证双模型显存峰值、KL 有限非零、解冻路径）
python3 training/train_v3_stage1.py \
  --data-dir "$DATA_DIR" \
  --ckpt-dir "$SMOKE_DIR/student" \
  --mode distill \
  --init-from "$BASE_CKPT" \
  --teacher-ckpt "$SMOKE_DIR/teacher/teacher_v3_stage1.pt" \
  --epochs 1 --freeze-opp-epochs 0 \
  --batch-size 512 --grad-accum 2 \
  --lr 5e-4 --opp-lr-scale 0.005 \
  --scheduler cosine --warmup-ratio 0.1 --min-lr-ratio 0.05 \
  --kl-temp 2.0 --w-policy 0.6 --w-kl 0.4 \
  --w-tenpai 1.5 --w-wait 3.0 --w-score 0.3 \
  --max-steps 20 --val-max-samples 4096 --skip-test --log-every-shards 1

# 3) 验证分源评估与 ONNX 导出
python3 training/eval_v3.py \
  --ckpt "$SMOKE_DIR/student/best_v3_stage1.pt" \
  --data-dir "$DATA_DIR" --split test --max-samples 4096 --report-by-source

python3 training/export_v3_onnx.py \
  --ckpt "$SMOKE_DIR/student/best_v3_stage1.pt" \
  --out "$SMOKE_DIR/student/smoke_v3.onnx"
```

**GPU Smoke 通过标准**：
- `nvidia-smi` 峰值显存 **< 12 GB**（1B 解冻步预期 ~7–10 GB，留足 4 GB 以上余量）；
- 无 `NaN`/`Inf` 损失，`kl` 损失为正且在合理量级（修复归一化后约 `0.05–0.8`）；
- `illegal_rate == 0`，`by_source` 同时输出 `tenhou` 与 `majsoul`；
- ONNX 导出及 ORT parity 通过（最大绝对误差 `< 1e-4`）。

---

### 4.2 Session 1：正式 1A Oracle Teacher 训练与评估

```bash
export OUT_1A="/content/drive/MyDrive/mj_v3/m2a/stage1a_teacher"

python3 training/train_v3_stage1.py \
  --data-dir "$DATA_DIR" \
  --ckpt-dir "$OUT_1A" \
  --mode teacher \
  --init-from "$BASE_CKPT" \
  --epochs 2 --freeze-opp-epochs 2 \
  --batch-size 512 --grad-accum 2 \
  --lr 5e-4 --opp-lr-scale 0.005 --weight-decay 1e-2 \
  --scheduler cosine --warmup-ratio 0.05 --min-lr-ratio 0.05 \
  --w-policy 1.0 --w-tenpai 1.5 --w-wait 3.0 --w-score 0.3 \
  --score-dropout 0.15 \
  --val-max-samples 0 \
  --save-every-shards 10 --log-every-shards 10 \
  --skip-test

# 全量分源评估 Teacher（需先合入 eval_v3.py 识别 Teacher 补丁）
python3 training/eval_v3.py \
  --ckpt "$OUT_1A/teacher_v3_stage1.pt" \
  --data-dir "$DATA_DIR" --split test --report-by-source \
  --out-json "$OUT_1A/eval_test_teacher_by_source.json"
```

> **1A 放行门槛（进入 1B 前必查）**：Teacher 在全量 `test`（`tenhou` 子集）的 `top1_acc` 应 **≥ 74.5%**（明显高于 15k Static Student 的 `71.68%`），`illegal_rate == 0`，`tenpai_auc_all ≥ 0.9630`。若 Teacher `top1_acc < 73.0%`，**立刻停止，不要启动 1B**，先排查 `oracle_feats` 特征通路或学习率。

---

### 4.3 Session 2：正式 1B Student 蒸馏训练、分源评估与导出

```bash
export TEACHER_CKPT="/content/drive/MyDrive/mj_v3/m2a/stage1a_teacher/teacher_v3_stage1.pt"
export OUT_1B="/content/drive/MyDrive/mj_v3/m2a/stage1b_student"

python3 training/train_v3_stage1.py \
  --data-dir "$DATA_DIR" \
  --ckpt-dir "$OUT_1B" \
  --mode distill \
  --init-from "$BASE_CKPT" \
  --teacher-ckpt "$TEACHER_CKPT" \
  --epochs 2 --freeze-opp-epochs 1 \
  --batch-size 512 --grad-accum 2 \
  --lr 5e-4 --opp-lr-scale 0.005 --weight-decay 1e-2 \
  --scheduler cosine --warmup-ratio 0.05 --min-lr-ratio 0.05 \
  --kl-temp 2.0 --w-policy 0.6 --w-kl 0.4 \
  --w-tenpai 1.5 --w-wait 3.0 --w-score 0.3 \
  --score-dropout 0.15 \
  --val-max-samples 0 \
  --save-every-shards 10 --log-every-shards 10 \
  --skip-test
```

> **操作提示（Epoch 1 保险备份）**：日志打印完 `Epoch 1 验证` 并保存 `best_v3_stage1.pt` 后，建议在另一个 cell（或通过 Drive）把 `best_v3_stage1.pt` 顺手拷贝为 `ep1_frozen_best.pt`。若 Epoch 2 解冻导致读牌河指标退化超限，可直接以 `ep1_frozen_best.pt` 作为保底候选或做分支对比，无需重跑 Epoch 1。  
> **断点续训命令**：如遇 Colab 断连，删除 `--init-from "$BASE_CKPT"` 并加上 `--resume`，其余参数保持完全一致即可续跑。

训练完成后，在固定 15k 天凤测试集与雀魂测试集上执行全量分源评估并导出 ONNX：

```bash
python3 training/eval_v3.py \
  --ckpt "$OUT_1B/best_v3_stage1.pt" \
  --data-dir "$DATA_DIR" --split test --report-by-source \
  --out-json "$OUT_1B/eval_test_student_by_source.json"

python3 training/export_v3_onnx.py \
  --ckpt "$OUT_1B/best_v3_stage1.pt" \
  --out "$OUT_1B/riichi_decision_v3_m2a.onnx"
```

---

## 5. 监控指标、止损条件与 M2-A 验收决策树

### 5.1 训练期实时监控与止损（发现即停，不浪费 GPU 配额）

| 监控项 | 正常区间 | 止损条件（满足任一即中止排查） |
|---|---|---|
| `loss` / `policy` / `kl` | 单调缓慢下降，全程有限 | 连续 2 个 log 窗口出现 `NaN`/`Inf`，或 loss 反弹 > +0.3 |
| 1A Teacher Ep1 `val top1_acc` | ≥ 73.5% | Ep1 结束仍 < 72.0%（Oracle 分支未起作用） |
| 1B Distill Ep1 `val top1_acc` | ≥ 71.5% | Ep1 结束 < 70.5%（KL 权重过大或 Teacher 温度失配） |
| 1B Distill `illegal_rate` | 严格 `0.0` | 任何大于 `0` 的数值（立即排查 `legal_mask`） |
| 单片耗时 | 1A ~40s/片；1B Ep1 ~50s/片，Ep2 ~100s/片 | 超过 2× 正常耗时（检查是否误从 Drive 直读分片） |

### 5.2 M2-A 最终验收门槛（对比固定 15k 天凤测试集 `712,371` 条）

对照基准为 `v3-stage1-static-15k`（天凤 test：`Top-1 71.68%`、`opp_riichi 68.14%`、`aka5 54.50%`、`tenpai AUC 0.96317`、`wait Top-5 59.17%`、`illegal=0`）：

1. **硬性红线（必须全部满足，否则不替换 HUD 线上模型）**：
   - `illegal_rate == 0`（天凤与雀魂均为 0）；
   - 天凤 test `tenpai_auc_all ≥ 0.9628`（相对 V2 基线 `0.96314` 回退不超过 `0.00035`）；
   - 天凤 test `wait_top5_hit_rate ≥ 59.00%`（不允许再次出现 15k 首轮那种 −0.67 pp 级大幅退化）；
   - ONNX parity 最大误差 `< 1e-4` 且 CPU Batch=1 延迟与 15k 版本持平（~15–20 ms）。
2. **达标升级条件（满足即封存 M2-A 为新基线并可切入 M2-B 扩量或 M3 Stage 2 IQL）**：
   - 天凤 test `top1_acc ≥ 72.5%`（较 15k Static `+0.8 pp` 以上）**且** `opp_riichi_top1_acc ≥ 69.5%`（验证 Oracle 蒸馏对防守决策有效）；
   - 雀魂 test `top1_acc` 与天凤同量级（无明显域崩溃），且 `aka5_top1_acc` 与 `near_tenpai_top1_acc` 同步提升。
3. **回滚/分支处置**：
   - 若 Ep2 解冻后 `top1_acc` 提升但 `wait_top5 < 59.00%`：优先评估 `ep1_frozen_best.pt`；若 `ep1_frozen_best.pt` 已满足全部门槛，直接选用 Ep1；否则在下一轮把 `opp-lr-scale` 降至 `0.002` 或全程冻结。
   - 若 1B 相对 15k Static 提升不足 `+0.4 pp`（但 1A Teacher 显著高出 `+3 pp` 以上）：说明蒸馏信号偏弱，下一轮优先把 `--w-policy / --w-kl` 调整为 `0.5 / 0.5` 或检查 `kl_temp=3.0`，暂不盲目扩到 60k。
