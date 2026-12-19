# RiichiDecisionNet V3 — Stage 1 Smoke 验收报告

> 运行日期：2026-12-19（Asia/Shanghai）
> 运行环境：Google Colab Pro，Tesla T4 High-RAM（GPU 15360 MiB，8 vCPU），PyTorch 2.14.1+cu130
> 代码版本：`feat/decision-v3` @ `6e76a04`（本报告由项目负责人在 Colab 上执行并记录；Gemini 仅参与方案评审与本地代码修改）

## 1. 本轮完成范围

按 `docs/V3_PLAN_REVIEW_AND_DECISIONS.md` 的 D1–D5 决策，Wave 1 已完成：

- `ObservationSpec V3` 共享特征构建器（37 维动作、`self_planes (9,34)`、`action_feats (37,6)`、`legal_mask (37)`、`opp_*` V2 同构输入、`table_global_feats (25)`、Oracle、轨迹/结果字段）；
- MJAI → V3 分片提取管线（完整半庄抽样、四家视角、已立直后强制摸切跳过、crc32 8:1:1 半庄切分、精确 `kyoku_delta` 结算）；
- `RiichiDecisionNetV3`（纯静态 Student，10.762M 参数）与 V2 兼容 `OppRiverEncoder`；
- Stage 1 训练、评估、ONNX 导出脚本与 13 项本地/Colab CPU 单元测试；
- Colab T4 High-RAM smoke：1,000 场完整半庄 → 482,088 条决策样本 → 2 Epoch 训练 → 测试集评估 → ONNX 导出与 parity。

Wave 1 **未**包含：Stage 2 IQL、Stage 3 PPO、点数/本场/供托 OCR（均按 D5 延后）。T6 HUD V3 集成在 smoke 完成后以提交 `88d1bf9` 落地，见 [`V3_HUD_INTEGRATION.md`](V3_HUD_INTEGRATION.md)。

## 2. 正确性与兼容性验证

### 2.1 本地单元测试

```text
pytest -q tests/
13 passed, 7 warnings in 26.03s     （本地 Windows CPU）
13 passed, 5 warnings in 22.78s     （Colab T4 运行时 CPU 测试）
```

覆盖：动作双向映射与普通 5/赤 5 合法掩码、暗杠 2 张可见计入 `ponkan_cnt`、action 特征、score dropout、真实样本提取/轨迹/结算、HUD-MJAI 对齐、模型前向与反向、V2 转移、断点续训 best-val 回写、ONNX parity。

### 2.2 真实 V2 权重热加载

使用从 Google Drive 取出的真实 `best_river_reader_static_v2.pt`（19.7 MB）在本地验证：

- 与 `RiverReaderNetV2` state_dict 键：144 / 144 完全一致，`missing_keys=[]`、`unexpected_keys=[]`；
- 加载到 `RiichiDecisionNetV3.opp_encoder` 后，与独立 `RiverReaderNetV2` 在随机输入上的 `aux_tenpai` / `aux_wait` 最大绝对误差均为 `0.0`；
- Colab 训练启动日志：`已热加载 V2 编码器权重: /content/best_river_reader_static_v2.pt | missing=0`。

### 2.3 T6 HUD 接入验证（本地 CPU，真实 ONNX）

- `tests/test_hud_v3_integration.py` 新增后全套测试 **22 passed**（含 fake session 的 V2/V3/Mock 自动识别、乱序输出名映射、masked softmax、普通 5/赤 5/重复牌映射、`min(q1,q2)`、异常 shape 报错、V2/Mock 兼容、暗杠拆分同源、`main_hud.py` 编译）。
- 使用真实 `decision_v3_stage1_smoke.onnx` 通过 `RiskAnalysisEngine` 实跑：`model_version=v3`、`V3-CPU`、单帧推理 `v3_ms≈32.6 ms`（含牌效总 42.5 ms），`recommend_v3` 返回 3 个合法动作、概率和为 1、非法动作概率为 0。
- 使用真实 `river_reader_static_v2.onnx` 对照：`model_version=v2`、`V2-CPU`、单帧总 19.5 ms，旧 `recommend_safe/balanced` 正常；Mock 路径仍保持。
- 真实界面联调仍需放入 16:9 雀魂截图运行 `main_hud.py`（当前环境无显示器/PySide6 完整运行条件；仅做编译与逻辑级验证）。

### 2.4 单场真实牌谱端到端（本地 fixture）

`tests/fixtures/sample_game.mjai.json`（2026 天凤凤凰桌真实半庄，755 个 dahai、14 局、含立直/赤宝/流局）：

- 提取 695 条自主切牌样本，四家视角分布 186/178/171/160；
- 14 局 `kyoku_delta` 与相邻 `start_kyoku.scores` 的差值逐局一致；
- 最终分数 `[28000, 15100, 38100, 18800]`、顺位 `[1,3,0,2]`（0 起点，1 位=actor2）正确；
- 本地 CPU 单场解析约 4.3–5.0 s。

## 3. Colab T4 Smoke 结果

> 说明：本次 Colab 的 `drive.mount()` 触发了 Google 身份验证挑战（需要手机/安全码），因此 smoke 改为**不挂载 Drive**：从 GitHub `feat/decision-v3` clone 到 `/content/majiang-realtime-ansys`，分片/checkpoint 放在 `/content` 本地盘，产物已打包下载保存。`training/colab_v3_stage1.ipynb` 的挂载 Drive 版本仍保留，待 Google 账号完成授权后可直接用于正式训练。

### 3.1 数据提取（1,000 场完整半庄）

命令：

```bash
python training/extract_v3_shards.py \
  --out-dir /content/shards_v3_smoke --years 2026 \
  --sample-percent 100 --games-limit 1000 \
  --shard-size 100000 --tmp-dir /content/tenhou_tmp_v3 --reset
```

结果（`_artifacts/v3_smoke/shards_v3_smoke/meta_v3.json` / `progress.json`）：

| 项目 | 结果 |
| --- | --- |
| 处理半庄 | 1,000 场（2026 天凤凤凰桌） |
| 总样本 | **482,088** 条自主切牌（四家视角合计） |
| 实际耗时 | **468.8 s（7.8 min）**，约 128 场/min |
| train | 388,140 条（4 个分片：100,000 / 100,000 / 100,000 / 88,140） |
| val | 42,691 条（1 个分片） |
| test | 51,257 条（1 个分片） |
| 分片体积 | train 11.74 / 11.73 / 11.73 / 10.33 MB；val 5.00 MB；test 6.01 MB |

### 3.2 训练（Stage 1 纯静态基线，2 Epoch）

命令：

```bash
python -u training/train_v3_stage1.py \
  --data-dir /content/shards_v3_smoke --ckpt-dir /content/ckpt_v3_smoke \
  --v2-ckpt /content/best_river_reader_static_v2.pt \
  --epochs 2 --freeze-opp-epochs 1 \
  --batch-size 512 --grad-accum 2 --lr 1e-3 --opp-lr-scale 0.1 \
  --score-dropout 0.15 --save-every-shards 2 --log-every-shards 1 \
  --val-max-samples 50000
```

结果（`_artifacts/v3_smoke/ckpt_v3_smoke/train_summary_v3_stage1.json`）：

| 项目 | Epoch 1（冻结 opp_encoder） | Epoch 2（全部解冻，opp lr×0.1） |
| --- | --- | --- |
| 训练耗时 | 2.82 min | 5.44 min |
| val loss | 1.2540 | **1.1677（best）** |
| val Top-1 | 65.71% | **68.55%** |
| val Top-3 | 92.54% | **94.21%** |
| val tenpai AUC | 0.9635 | 0.9629 |
| val wait Top-5 | 59.82% | 59.39% |
| 非法动作率 | 0.0000 | 0.0000 |

- 总耗时 **8.28 min**，762 个优化步；训练稳定，未出现 NaN/发散。
- 参数量 **10.762M**（与 `test_model_v3` 的 9M–18M 预期一致）。
- Epoch 1 仅 2.8 分钟，Epoch 2 解冻后 5.4 分钟；完整 4-shard smoke 速度支持后续按 15,000 场扩展到多小时正式训练。

### 3.3 独立测试集全量评估（51,257 条）

命令：

```bash
python -u training/eval_v3.py \
  --ckpt /content/ckpt_v3_smoke/best_v3_stage1.pt \
  --data-dir /content/shards_v3_smoke --split test \
  --batch-size 512 --out-json /content/ckpt_v3_smoke/test_eval_v3_smoke.json
```

结果（`_artifacts/v3_smoke/ckpt_v3_smoke/test_eval_v3_smoke.json`）：

| 指标 | 结果 | 方案目标 / 参考 |
| --- | --- | --- |
| loss | 1.1733 | — |
| policy CE | 0.8554 | — |
| tenpai BCE | 0.1437 | — |
| wait BCE（非振听、非现物） | 0.2282 | — |
| score Huber | 0.0592 | — |
| **专家切牌 Top-1 一致率** | **68.06%** | 方案 ≥68%（smoke 已达） |
| **Top-3 一致率** | **94.19%** | 方案 ≥88%（smoke 已达） |
| 非法动作率 | **0.00%** | 红线 0% |
| 赤 5 动作 Top-1 召回率 | 42.76%（283 条） | 待正式训练提高；需专门分析 |
| 对手立直子集 Top-1 | 65.85%（8,951 条） | 关键防守分层 |
| 自家一向听/听牌子集 Top-1 | 74.76%（21,303 条） | 关键进攻分层 |
| **tenpai AUC（全量）** | **0.96424** | 同测试集 V2 基线 0.96423；方案 ≥0.945 |
| 非振听听牌样本数 | 20,847 | — |
| wait Top-3 命中率 | 42.52% | 同测试集 V2 基线 43.56% |
| **wait Top-5 命中率** | **57.34%** | 同测试集 V2 基线 58.77%；方案 ≥60% — **smoke 未达，需正式训练** |

**同测试集 V2 基线对照（现场补跑）**：为公平比较，用真实 `best_river_reader_static_v2.pt` 在同一批 51,257 条 V3 test 样本（展平为 153,771 个对手视角）上直接推理：

| 指标 | V2 基线（同 test） | V3 smoke（同 test） | 差值 |
| --- | --- | --- | --- |
| tenpai AUC | 0.964226 | 0.964242 | +0.000016 |
| wait Top-3 | 43.56% | 42.52% | −1.03 pp |
| wait Top-5 | 58.77% | 57.34% | −1.43 pp |
| 非振听听牌样本数 | 20,847 | 20,847 | 一致 |

V2 基线在同一个 smoke 测试集上的 wait Top-5 是 58.77%（不是其全量 358 万 test 的 60.27%），所以 57.34% 是相对 V2 有约 1.4 pp 的小幅退化；在仅 2 Epoch、482k 样本的 smoke 上可接受，但正式训练必须把读河头恢复/提升到不低于 V2 同口径。

注意：

- 以上是 **1,000 场 / 482k 样本 / 2 Epoch** 的 smoke；V2 基线是 2024–2026 约 3600 万训练样本、8 Epoch 的结果，不能视为同量级最终结论。
- Top-1/Top-3 只衡量与人类专家动作的一致性，不等价于“面向结果”的最优性；Stage 2 需要独立 FQE/模拟器评测。
- 赤 5 子集样本仅 283 条，Top-1 召回明显偏低；正式训练需要增大样本、检查赤 5 损失权重/采样平衡。
- 读河辅助头在 smoke 略低于同测试集 V2（wait Top-5 57.34% vs 58.77%）；正式训练需监控，必要时把 `w_tenpai/w_wait` 从 0.5/1.0 调回 V2 的 1.0/2.0，或增大辅助头权重/训练轮数。

### 3.4 ONNX 导出与数值对齐

命令：

```bash
python -u training/export_v3_onnx.py \
  --ckpt /content/ckpt_v3_smoke/best_v3_stage1.pt \
  --out /content/ckpt_v3_smoke/decision_v3_stage1_smoke.onnx \
  --report-json /content/ckpt_v3_smoke/onnx_parity_smoke.json
```

结果（`_artifacts/v3_smoke/ckpt_v3_smoke/onnx_parity_smoke.json`）：

| 项目 | 结果 |
| --- | --- |
| ONNX 大小 | 41.45 MB |
| 7 路输出最大绝对误差（Batch=1） | 1.14e-05（`aux_tenpai`；全部 < 1e-5 量级） |
| 7 路输出最大绝对误差（Batch=3） | 1.53e-05（`aux_tenpai`；全部 < 1e-4 目标） |
| Batch=1 CPU 平均推理延迟 | 12.59 ms |
| 输入/输出签名 | 8 输入 / 7 输出，与 `ONNX_INPUT_NAMES` / `ONNX_OUTPUT_NAMES` 一致 |

## 4. 产物清单（本地 `_artifacts/v3_smoke/`）

- `ckpt_v3_smoke/best_v3_stage1.pt`（43.2 MB，最佳 val checkpoint）
- `ckpt_v3_smoke/decision_v3_stage1_smoke.onnx`（43.5 MB，可加载 ONNX）
- `ckpt_v3_smoke/train_summary_v3_stage1.json`（2 Epoch + 50k test 摘要）
- `ckpt_v3_smoke/test_eval_v3_smoke.json`（51,257 条全量 test 评估）
- `ckpt_v3_smoke/onnx_parity_smoke.json`（ONNX parity/延迟）
- `shards_v3_smoke/meta_v3.json`、`progress.json`
- `v3_smoke_artifacts.zip`（76.2 MB，以上全部打包）

另：真实 V2 原始权重在 `_artifacts/best_river_reader_static_v2.pt`（不提交 git）；原始测试数据不落 git。

## 5. 下一步建议

1. **正式 Stage 1 数据**：15,000 场完整半庄（约 7M–9M 决策步），建议 `--years 2026,2025,2024 --sample-percent 100 --games-limit 15000`（`sample-percent` 会先过滤牌谱，设 10 会导致有效场数不足）；按 smoke 速度预计提取约 2 小时。注意提取端按整个 tar 包做断点边界，单 tar 中断需清理残留后重跑。**3,000 场扩展实验已完成**：见 [`V3_EXTENDED_3000_REPORT.md`](V3_EXTENDED_3000_REPORT.md)。
2. **正式训练**：以真实 V2 checkpoint 热启，3–5 个 Epoch 起步（smoke 速度估算 15k 场约 1.2–1.5 h/Epoch，需分 2 次 T4 会话）；监控 wait Top-5 / tenpai AUC，不达标则调高 `w_tenpai/w_wait`、延长冻结编码器或降低 opp 学习率；3k 扩展中 Epoch 2 解冻导致读牌河小幅回退，详见扩展报告。
3. **T6 HUD 集成**：已在提交 `88d1bf9` 完成（V2/V3/Mock 自动识别、统一 `split_meld_tiles_approx`、Top-3 推荐/ΔQ 展示，`tests/test_hud_v3_integration.py` 覆盖）；仍需用真实雀魂 16:9 截图做 V3 推理与界面联调。
4. **Stage 0 OCR**：点数/本场/供托 ROI 标定与手改；当前 V3 支持 `score_valid=0` 平场回退，不阻塞训练。
5. **Stage 2 / 3**：待 Stage 1 正式指标与 HUD 闭环后推进；IQL 需先补齐连续 `s'` 轨迹与独立评测（FQE / 模拟器同牌山镜像对局）。
