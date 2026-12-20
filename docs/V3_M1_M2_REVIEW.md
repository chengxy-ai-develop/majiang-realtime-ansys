# M1 复核裁决与 M2 最小可行第一步评审（Review & Go/No-Go）

- 评审日期：2026-12-20
- 复核基线：`feat/decision-v3` @ `16b5bec`（对照 `docs/V3_STAGE0_SCORE_OCR_REPORT.md`、`vision_engine.py`、`extract_v3_shards.py`）
- 评审范围：M1（Stage 0 点数/本场/立直棒 OCR）放行裁决 + M2（多源扩量 + Oracle Guiding）最小可行执行路线

---

## 1. M1（Stage 0）复核与放行裁决

### 1.1 直接裁决
1. **允许将 M1 标记为「工程实现完成、统计验收暂缓」，立即放行进入 M2**，不因凑齐 30 张多样截图而阻塞 M2。
   - 保留项：在日常对局或后续补录中并行收集 `>= 30` 张含 `honba > 0`、`riichi_sticks > 1`、负分/大分差及多皮肤的 16:9 原始截图，补完统计精度报告后再正式关闭 M1 DoD。
2. **当前 HUD 保持 Stage 0 默认启用是安全的，不需要改成默认关闭。**

### 1.2 裁决依据
- **M1 与 M2 完全解耦**：M2 训练与评估全部基于 MJAI 牌谱（精确点数直接来自 JSON，不经 OCR），等待 30 张人工截图对 M2 零增益、只会白白拖慢模型主线。
- **Fail-Closed 安全边界已经过验证**：
  - `validate_score_fields` 强制要求 4 家合法整百点数 + `honba(0..20)` + `riichi_sticks(0..12)` 且严格满足 `sum(scores) + riichi_sticks * 1000 == 100000`；随机 OCR 误读恰好撞中 4 家精确守恒的概率极低。
  - 实测 28 例噪声/遮挡扰动 **0 例 valid-but-wrong**，1280×720 本场漏读时安全回退 `score_valid=False`（平场 25,000 + 胶囊标黄 + 12.4 ms 点击手改恢复），51/51 自动化测试全绿。
- **关于端到端耗时增加约 0.25 s（1290 ms → 1540 ms）**：
  - 原因是 `Stage0OcrReader` 的 `RapidOCR()`（det+rec）在 CPU 上与 CPU YOLO 争抢线程。对按 `F2` 手动触发的单帧分析而言，1.54 s 完全可接受，且切到 `onnxruntime-directml` 跑 YOLO 后该竞争会自然消失。
  - 后续顺手优化（非阻塞）：可给 `RapidOCR` 限制推理线程数（1–2 线程）或在顶部栏保留一个默认勾选的「场况 OCR」开关，无需现在返工。

---

## 2. M2 最小可行第一步：代码先行 + 两档数据与硬件路线

### 2.1 核心拍板：先在本地 CPU 完成全部 M2 代码与单测，再决定租用 T4 还是 L4/A100

**明确先做代码（M2-Wave 1，纯本地 CPU、0 GPU 成本）**，全部跑通本地 fixture 与 2-step smoke 测试后再开 Colab：
1. **扩展 `training/extract_v3_shards.py`（多源 + 去重 + 防泄漏）**：
   - 放开 HF tar 过滤，支持 `--sources tenhou,majsoul`、`--rooms houou,throne`、`--years 2024,2025,2026`，以直接读取 `nikketryhard/tenhou-houou-mjai` 中的 `tenhou-houou-*.tar` 与 `majsoul-throne-*.tar`。
   - **雀魂 MJAI 兼容校验（必查）**：用 1–2 局真实 `majsoul-throne` 样本核对赤 5 写法、起始点数、局末 `end_game` 事件，并加硬过滤**只保留 4 人半庄**（剔除三麻、东风战、残缺牌谱）。
   - **SQLite 去重索引（`dedup_index.sqlite`）**：记录 `(canonical_id PRIMARY KEY, content_sha256 UNIQUE, source, year, split, num_samples)`，杜绝跨 tar / 跨年份重复与 train/val/test 泄漏。
   - **切分与多源评估兼容**：天凤沿用原有 `game_name` 的 `crc32 % 10` 切分，确保现有 15k test（712,371 样本）作为固定纵向对照集；分片追加 `source_id`（`0=tenhou, 1=majsoul`），方便 `eval_v3.py` 分别汇报天凤与雀魂测试指标。
2. **升级训练管线（Cosine LR + `--init-from` + Oracle 1A/1B 蒸馏）**：
   - 增加 `--init-from <ckpt>`（仅加载模型权重、新建优化器、强制重置 `best_val_loss = float("inf")`），与 `--resume` 彻底解耦，根除 15k low-LR 沿用旧 `best_val_loss` 的问题。
   - 增加 `--scheduler cosine --warmup-ratio 0.05 --min-lr-ratio 0.05`，解决恒定学习率解冻拉伤 `opp_encoder` 的顽疾。
   - 接入已有 `RiichiDecisionTeacherV3` 与 `oracle_feats (3, 37)`：实现 `--mode teacher`（1A 全信息教师）与 `--mode distill --teacher-ckpt ... --kl-temp 2.0 --w-kl 0.4`（1B 纯静态学生，仅在 `legal_mask > 0.5` 上计算温度 KL 蒸馏损失，导出 ONNX 仍为纯静态 Student）。
   - 新增 `tests/test_m2_oracle_pipeline.py`（纯 CPU 可跑）：覆盖雀魂 MJAI 解析、SQLite 去重、`--init-from` 重置、合法动作 KL 蒸馏无 NaN、Teacher→Student 2-step smoke + ONNX 导出。

### 2.2 先扩哪些年份/房型？

- **房型拍板：只取最高段位 4 人半庄——`tenhou-houou`（凤凰桌）+ `majsoul-throne`（王座之间）**，暂不混入 `majsoul-jade`（玉之间，水平梯度偏低会拉低专家策略纯度）。
- **年份拍板：优先最新 3 年 `2024 / 2025 / 2026`**（最贴近当前攻防节奏与雀魂实战环境）。

### 2.3 单卡 T4 16GB 的最小可行规模（两档阶梯，先验证增益再扩 60k）

| 阶段 | 数据规模与配比 | 压缩分片体积 | 单卡 T4 16GB 预计耗时 | 核心目标 |
|---|---|---|---|---|
| **M2-A（单 T4 最小可行验证，推荐先跑）** | **30,000 场**（~1,440 万样本）= **15k 天凤凤桌（复用已有 2025–2026）+ 15k 雀魂王座（2024–2026）** | ~1.8 GB（新增雀魂仅 ~0.9 GB） | 仅新提 15k 雀魂 ~105 min；1A Teacher（2 Ep）~4.2 h；1B Student 蒸馏（1冻+1解 Cosine）~4.8 h（分两次会话断点续训） | **半价验证两大核心假设**：① Oracle Guiding + Cosine LR 在同一 15k 天凤 test 上显著超过 15k 纯静态基线（Top-1 ≥ 72.5%，读牌河不回退 V2）；② 引入雀魂王座提升雀魂 test 表现且不伤天凤 |
| **M2-B（全量扩容，M2-A 验证通过后再开）** | **60,000 场**（~2,880 万样本）= **30k–35k 天凤（2023–2026）+ 25k–30k 雀魂王座（2023–2026）** | ~3.6 GB | 强烈建议切 **Colab A100/L4**（1A+1B 合计 ~5–6 h 一气跑完）；若坚持 T4 需 ~22–25 h 多次接力 | 冲刺 Stage 1 终版基座（目标固定 15k test Top-1 ≥ 73.0%、wait Top-5 ≥ V2 并冲击 ≥60%），为 M3 Stage 2 IQL 提供 60k 高质量轨迹 |

> **关键省时技巧**：现有 `_artifacts/v3_15k/v3_formal15k_shards.zip` 已有 15,000 场天凤分片，M2-A 只需补提 **15,000 场雀魂王座**（或用新脚本补齐 `source_id` 与 SQLite 索引），可把提取时间压缩一半，单卡 T4 完全吃得下。

### 2.4 M2-A 验收门槛与止损条件
- **通过并升 M2-B 的门槛**：
  1. `illegal_rate == 0`，ONNX parity `< 1e-4`，CPU B1 `< 20 ms`；
  2. 在同一天凤 15k test 上：`Top-1 >= 72.5%`（较 `v3-stage1-static-15k` 的 `71.68%` 净升 ≥ +0.8 pp），`opp_riichi >= 69.0%`；
  3. 读牌河无回退：`tenpai AUC >= V2_baseline`，`wait Top-5 >= V2_baseline - 0.10 pp`（目标直接反超 V2）；
  4. 雀魂王座独立 test 集 `Top-1 >= 70.0%`（确认跨平台分布融合有效）。
- **止损/排查条件**：若 M2-A 的 1B 蒸馏版未能明显超过 15k 纯静态基线（`< +0.4 pp`）或雀魂/天凤互相拖累，先在本地排查雀魂 MJAI 解析差异与蒸馏超参（`kl_temp` / `w_kl`），绝不盲目扩到 60k。

---

## 3. 立即执行建议

**下一步（M2-Wave 1，纯本地代码实现，不开 Colab）**：
1. 扩展 `training/extract_v3_shards.py`：支持 `majsoul-throne` tar、`source_id`、4 人半庄过滤与 `dedup_index.sqlite` 去重；
2. 扩展 `training/train_v3_stage1.py`（及 `eval_v3.py` 分源汇总）：加入 `--init-from`（重置 `best_val_loss=inf`）、Cosine LR + warmup、1A Teacher 与 1B 合法动作 KL 蒸馏；
3. 补齐 `tests/test_m2_oracle_pipeline.py` 并在本地 CPU 跑通全量 `pytest` 后，再启动 **M2-A（30k：15k 天凤 + 15k 雀魂王座）** 的 Colab T4 训练。
