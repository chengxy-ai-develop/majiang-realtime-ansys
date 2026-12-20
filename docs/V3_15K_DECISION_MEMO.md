# V3 Stage 1 正式 15k 最终处置裁决备忘录

- 裁决日期：2026-12-20
- 适用候选：`_artifacts/v3_15k/lowlr/selected_artifacts/decision_v3_stage1.onnx`（SHA-256 `dafa317788437f130634ff7690f56599b67f32fe57e9866aaf585e4e31ea69e1`）及 `best_v3_stage1_model_only.pt`
- 依据报告：`docs/V3_FORMAL_15K_REPORT.md`、`test_eval_v3_15k_lowlr_best.json`、`v2_baseline_15k_test.json`、`onnx_parity_lowlr.json`

## 1. 最终裁决

**选择 (a)：接受当前低 LR 候选（`ckpt_v3_15k_lowlr`）作为「条件发布版（Conditional Release）」，不再重开 T4 补训，立即进入本地 HUD 自动识别与界面回归验证，并以此作为 Stage 1 封板底座推进后续阶段。**

> 措辞纪律：对外与文档中统一标注为 **“Stage 1 条件发布版（Conditional Release）”**，如实保留 `wait Top-5` 距豁免线差 `0.006414 pp` 与绝对目标 `<60%` 的事实，不宣称“无保留全面达标”。

## 2. 裁决理由（为什么选 (a)，否定 (b) 与 (c)）

### 2.1 为什么接受 (a)（低 LR 候选）
1. **工程与策略硬门槛全部高质量通过**（同一 712,371 全量 test）：
   - `illegal_rate = 0.0`，ONNX B1/B3 最大误差 `2.2888e-5 < 1e-4`，CPU B1 `15.98 ms < 20 ms`。
   - `Top-1 = 71.6763%`（高于 69.93% 门槛 **+1.75 pp**），`Top-3 = 95.2109%`，`aka5 Top-1 = 54.4987%`（+2.50 pp），`opp_riichi Top-1 = 68.1412%`（+0.23 pp）。
2. **读牌河整体质量已与 V2 持平甚至局部反超**：
   - `tenpai AUC = 0.96316882` vs V2 `0.96314026`（**+0.00002856，反超 V2**）。
   - `wait Top-3 = 43.40243%` vs V2 `43.39136%`（**+0.01108 pp，反超 V2**）。
   - `wait Top-5 = 59.16698%` vs V2 `59.32339%`（`−0.15641 pp`），满足原主目标容差 `V2 − 0.20 pp`（`59.1234%`），仅比更严的豁免线 `V2 − 0.15 pp`（`59.17339%`）差 **`0.006414 pp`**。
3. **0.006414 pp 远在统计噪声之内**：
   - 在 `n = 297,928` 的 wait 子集上，即便按乐观独立二项分布估算，标准误也有 `SE ≈ 0.090 pp`；考虑同一半庄内样本强相关（约 1,500 个独立测试半庄），真实标准误约为 `0.15–0.25 pp`。
   - `0.006414 pp`（约 19.1 / 297,928 次命中）仅相当于 **0.07 个标准误**，完全落在随机抽样与训练种子噪声范围内，无实际决策意义。
4. **关于 `best_val_loss=1.4201` 瑕疵的审计结论**：
   - 低 LR 复训仅运行了 **1 个 Epoch**（Epoch 1 → 2），全过程只有一个 Epoch 末检查点；因此 `last_v3_stage1.pt` 就是该轮唯一且最终的模型权重，并未遗漏任何更优的中间 Epoch。
   - 后续若在其他实验中进行跨目标权重 re-seed，统一在 seed 脚本中将 `best_val_loss` 重置为 `float("inf")` 即可彻底规避。

### 2.2 为什么拒绝 (b)（回滚 Frozen Ep1）
- Frozen Ep1 在全部三项策略硬门槛上均不达标：`Top-1 = 69.6384%`（差 0.29 pp）、`aka5 = 48.2226%`（差 3.78 pp）、最关键的 **`opp_riichi Top-1 = 61.4588%`**（比低 LR 候选低 **6.68 pp**、比门槛低 6.45 pp）。
- 用 6.68 pp 的立直攻防决策损失去换取 `wait Top-5` 上 0.16 pp 的微弱差距（且 `AUC` 与 `wait Top-3` 反而弱于低 LR 候选），工程性价比极差。`best_ep1_frozen.pt` 仅保留在 `_artifacts/v3_15k/stage_ab/` 作为基线与回滚归档。

### 2.3 为什么拒绝 (c)（继续重开 T4 补训）
- 从实测帕累托曲线可见：`scale=0.02` → `opp_riichi 69.74% / wait Top-5 58.66%`；`scale=0.005` → `opp_riichi 68.14% / wait Top-5 59.17%`；`scale=0.0` → `opp_riichi 61.46% / wait Top-5 59.33%`。
- 当前 `opp_riichi Top-1`（`68.14%`）距离 `67.91%` 硬门槛仅余 `+0.23 pp` 裕量。为了追逐 `0.0064 pp` 的测试集噪声而进一步压低 `opp_lr_scale`（如 `0.002`）或加大 `w_wait`，极易把 `opp_riichi` 压破硬门槛，同时浪费 ~80+ 分钟 T4 算力并陷入对单一测试集阈值的过拟合（Goodhart 效应）。

## 3. 下一步执行指令（本地执行，无需重开 Colab）

1. **部署正式条件发布 ONNX 到 HUD 目录**：
   ```powershell
   Copy-Item "..\_artifacts\v3_15k\lowlr\selected_artifacts\decision_v3_stage1.onnx" `
             "riichi_tactical_hud\decision_v3_stage1.onnx" -Force
   Get-FileHash "riichi_tactical_hud\decision_v3_stage1.onnx" -Algorithm SHA256
   ```
   确认 SHA-256 为 `DAFA317788437F130634FF7690F56599B67F32FE57E9866AAF585E4E31EA69E1`。

2. **运行全量单测 + 真实新 ONNX 集成验证**：
   ```powershell
   $env:V3_SMOKE_ONNX = "riichi_tactical_hud\decision_v3_stage1.onnx"
   pytest -q tests/
   ```
   确认所有测试（含 `test_real_smoke_onnx_if_present`）全部通过，且无 skip。

3. **本地 HUD 自动识别与界面回归**：
   - 启动 `riichi_tactical_hud\main_hud.py`，确认右上角模型徽标自动识别为 `V3-CPU` 或 `V3-DirectML`（优先加载 `decision_v3_stage1.onnx`）。
   - 用 1–2 张真实雀魂 16:9 截图测试：核对 `V3 推荐` 行、手牌卡片 V3 概率/ΔQ 展示、Top-1 金框高亮、点击改牌 20ms 重算、`MiniHudBar` 切换与 `risk_summary` JSON 输出。

4. **归档与下一阶段**：
   - 保留 `_artifacts/v3_15k/` 下全部归档（`lowlr/`、`stage_ab/`、`v3_formal15k_shards.zip`），不删除 `best_ep1_frozen.pt`。
   - HUD 回归无误后，Stage 1 正式收口，下一阶段转入 **Stage 0 点数/本场/供托 OCR** 或 **Stage 2 IQL 离线强化学习**（后续任何 re-seed 脚本统一设置 `best_val_loss = float("inf")`）。
