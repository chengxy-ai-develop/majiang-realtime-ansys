# RiichiDecisionNet V3 方案评审、拍板结论与 ObservationSpec V3 规范

本文档记录 `feat/decision-v3` 分支（Wave 1）的技术评审结论、已拍板决策以及 V3 共享观测张量规范。后续所有数据提取、训练、评估、导出与 HUD 接入均以本规范为唯一事实来源（Single Source of Truth）。

> 实际 Colab T4 smoke 运行结果、指标与产物见 [`V3_STAGE1_SMOKE_REPORT.md`](V3_STAGE1_SMOKE_REPORT.md)。

---

## 一、核心评审结论与基准修正

1. **V2 训练耗时基准修正**：
   - `test_evaluation_report_v2.json` 中的 `train_total_minutes = 538.3` 仅为 Epoch 4 断点恢复后 **5 个 Epoch** 的累计（实测约 `106.6 min / Epoch`）。
   - V2 完整 8 Epoch 在单卡 Tesla T4 上约需 **14 小时**。V3 因单样本需编码 3 家对手并叠加自手牌与跨座位融合，算力开销显著高于 V2，因此**不预先承诺固定总耗时**，必须先完成 1,000 场 smoke 实测吞吐后再定正式轮数。
2. **V2 `global_feats` 拆分**：
   - V2 原 16 维 `global_feats` 中有 9 维属于**逐对手（per-opponent）标量**，不可直接合并进单一桌级向量。
   - V3 彻底拆分为 `opp_global_feats (B, 3, 16)`（100% 保持 V2 顺序以热加载权重）与 `table_global_feats (B, 25)`（纯桌级与自家场况）。
3. **状态与逐动作特征彻底解耦**：
   - `self_planes (B, 9, 34)` 仅放当前静态手牌/副露/牌河/宝牌状态；
   - 逐候选动作的试切向听、进张、振听、赤 5/宝牌属性全部放入独立的 `action_feats (B, 37, 6)`，非法动作行全 0 并由 `legal_mask (B, 37)` 屏蔽。
4. **Oracle 解耦为独立 Teacher → 纯静态 Student**：
   - 弃用单模型 `OracleDropout` 退火裁剪方案，避免捷径依赖与归一化分布漂移。
   - `oracle_feats (3, 37)` 仅记录当前帧三家对手真实手牌（含赤 5），严禁偷看未来摸牌或牌山顺序；线上 ONNX 只导出无 Oracle 分支的 Student。
5. **轨迹与局收支结算口径**：
   - 必须按完整半庄抽样、保留四家全部自主切牌步，落盘 `actor / kyoku_idx / step_idx / is_kyoku_last / kyoku_delta / final_scores / final_rank`，为 Stage 2 预留完整轨迹。
   - 严禁直接把 `hora.deltas` 当作本局净点数变化（未扣除立直棒）；必须按相邻 `start_kyoku.scores` 差值（或精确追踪 `reach_accepted` 扣棒 + `hora/ryukyoku` 结算 + 终局余棒归 1 位）计算 `kyoku_delta`。

---

## 二、已拍板决策清单（D1–D5）

| 编号 | 决策项 | 拍板口径 |
| --- | --- | --- |
| **D1** | **动作空间** | 保留 **37 维切牌动作**（严格对齐 `tile_utils.YOLO_37_NAMES`：`1m..9m, 0m, 1p..9p, 0p, 1s..9s, 0s, 1z..7z`）。普通 5 仅当手牌非赤 5 张数 `> 0` 时合法；赤 5 仅当手牌赤 5 张数 `> 0` 时合法。**本期仅做切牌，不做吃/碰/杠/立直/食替**。已立直后的强制摸切跳过，立直宣言当巡的 `dahai` 仍作为自主切牌样本保留。 |
| **D2** | **观测拆分** | `self_planes (B, 9, 34)` 纯状态 + `action_feats (B, 37, 6)` 逐动作 + `legal_mask (B, 37)` + `opp_global_feats (B, 3, 16)` + `table_global_feats (B, 25)`。训练期支持对 `score_valid` 做随机 dropout（如 15%）以兼容 Stage 0 OCR 未上线时的平场回退。 |
| **D3** | **Oracle 与蒸馏** | 数据立即落盘 `oracle_feats (3, 37)`；代码保留独立 `RiichiDecisionTeacherV3`，但 Wave 1 先跑**纯静态 Student 基线**（热加载 V2 读河编码器），不阻塞 T1–T5 闭环。 |
| **D4** | **数据与切分** | 数据源为 `nikketryhard/tenhou-houou-mjai`（2024–2026 天凤凤凰桌）。按完整半庄确定性抽样（smoke：1,000 场 ≈ 0.65–0.75M 步；Stage 1 正式：~15,000 场 ≈ 10M 步）。Train/Val/Test 沿用 V2 的 `zlib.crc32(game_name) % 10`（8:1:1）保证半庄不泄漏且测试集与 V2 可比。副露两端统一走 `_split_meld_tiles_approx`；暗杠在牌谱提取中按“可见 2 张明牌”模拟以对齐静态截图。 |
| **D5** | **训练与范围** | Wave 1 仅完成 Stage 1 共享特征、数据提取、模型、训练/评估、ONNX 导出与本地 CPU 测试。Stage 2 IQL（含未来可研究的 $\Delta V_{\text{rank}}$ 奖励）、Stage 3 PPO、Stage 0 点数 OCR、T6 HUD 集成均在本轮范围之外。 |

---

## 三、ObservationSpec V3 张量规范（ONNX / PyTorch / HUD 统一签名）

### 3.1 模型输入（共 8 个张量，支持动态 Batch `B`）

| 输入名 | Shape | Dtype | 含义与取值范围 |
| --- | --- | --- | --- |
| `self_planes` | `(B, 9, 34)` | `float32` | 自家纯静态状态平面（见 3.2） |
| `action_feats` | `(B, 37, 6)` | `float32` | 37 维候选动作特征；非法动作行全 0（见 3.3） |
| `legal_mask` | `(B, 37)` | `float32` | 合法切牌掩码（`1.0` 可切，`0.0` 不可切） |
| `opp_river_tiles` | `(B, 3, 24)` | `int64` | 下/对/上家最近 24 巡牌河 ID（`0..33`，空位 `-1`） |
| `opp_river_meta` | `(B, 3, 24, 4)` | `float32` | 每张弃牌 `[立直宣言牌, 巡目序号0..23, 是否宝牌, 是否赤宝]` |
| `opp_tile_planes` | `(B, 3, 12, 34)` | `float32` | 与 V2 完全一致的三家 12 通道牌面特征 |
| `opp_global_feats` | `(B, 3, 16)` | `float32` | 与 V2 完全一致的三家 16 维逐对手特征 |
| `table_global_feats` | `(B, 25)` | `float32` | 桌级与自家场况特征（见 3.4） |

### 3.2 `self_planes (B, 9, 34)` 通道定义

| 通道 | 含义 | 值域 |
| --- | --- | --- |
| 0 | 自家手牌张数 / 4.0 | `[0, 1]` |
| 1 | 自家手牌持有掩码（张数 > 0 为 1） | `{0, 1}` |
| 2 | 自家手牌赤宝掩码（仅列 4/13/22 可能为 1） | `{0, 1}` |
| 3 | 自家副露吃牌张数 / 4.0（经 `_split_meld_tiles_approx`） | `[0, 1]` |
| 4 | 自家副露碰杠张数 / 4.0（经 `_split_meld_tiles_approx`） | `[0, 1]` |
| 5 | 自家牌河张数 / 4.0 | `[0, 1]` |
| 6 | 自家牌河是否出现（自家现物） | `{0, 1}` |
| 7 | 实际宝牌牌种掩码（由宝牌指示牌推导） | `{0, 1}` |
| 8 | 自家手牌中该牌种宝牌计数 `min(4, hand_cnt[t] * dora_cnt[t]) / 4.0` | `[0, 1]` |

### 3.3 `action_feats (B, 37, 6)` 特征定义（非法动作行全 0）

| 下标 | 含义 | 值域 |
| --- | --- | --- |
| 0 | 切该牌后的向听数 / 8.0（0.0 = 听牌） | `[0, 1]` |
| 1 | 切该牌后的进张枚数 `min(40, ukeire) / 40.0` | `[0, 1]` |
| 2 | 切该牌后是否保持全手最低向听数 | `{0, 1}` |
| 3 | 切该牌后是否导致振听（切后听牌且待牌与 `自家牌河 ∪ {本切牌}` 有交集） | `{0, 1}` |
| 4 | 该动作是否为赤 5（`0m/0p/0s`） | `{0, 1}` |
| 5 | 该动作对应牌种是否为宝牌（`dora_cnt[tid] > 0`） | `{0, 1}` |

### 3.4 `table_global_feats (B, 25)` 下标定义

| 下标 | 含义 | 说明 |
| --- | --- | --- |
| `0..3` | 四家绝对点数 / 50000.0 | 相对自家视角顺序：`[bottom(自家), right(下家), top(对家), left(上家)]` |
| `4..6` | 相对自家分差 `(opp - self) / 30000.0` | 顺序 `[right, top, left]`，截断到 `[-2.0, 2.0]` |
| `7..10` | 自家当前顺位 one-hot | `[1位, 2位, 3位, 4位]` |
| `11` | `min(honba, 5) / 5.0` | 本场数 |
| `12` | `min(riichi_sticks, 4) / 4.0` | 供托立直棒数 |
| `13` | `round_prog / 7.0` | 局进度（东1=0 .. 南4=7） |
| `14` | `rem_tiles / 70.0` | 剩余牌山数 |
| `15` | 自家是否门清 | `1.0` 门清 / `0.0` 已副露 |
| `16` | 自家是否立直 | `1.0` / `0.0` |
| `17` | 自家是否庄家 | `1.0` / `0.0` |
| `18..21` | 自家自风 one-hot | `[东, 南, 西, 北]` |
| `22` | `min(len(dora_inds), 5) / 5.0` | 已翻宝牌指示牌数 |
| `23` | `sum(aka_visible) / 3.0` | 全桌可见赤宝数（牌河+副露+宝牌指示+自家手牌） |
| `24` | `score_valid` | `1.0` 有效点数 / `0.0` 缺失回退平场默认值（此时 `0..3` 为 `25000/50000=0.5`、`4..7` 为 0、顺位默认第 1 位、本场/供托为 0） |

### 3.5 模型输出（共 7 个张量，固定接口兼容 Stage 2）

| 输出名 | Shape | Dtype | 用途 |
| --- | --- | --- | --- |
| `policy_logits` | `(B, 37)` | `float32` | 掩码后的切牌 logits（非法位 `-1e4`） |
| `q1` | `(B, 37)` | `float32` | 动作价值头 1（Stage 2 IQL 使用，Stage 1 占位） |
| `q2` | `(B, 37)` | `float32` | 动作价值头 2（Stage 2 IQL 使用，Stage 1 占位） |
| `v` | `(B, 1)` | `float32` | 状态价值头（Stage 2/3 使用，Stage 1 占位） |
| `aux_tenpai` | `(B, 3)` | `float32` | 三家对手听牌 logits（顺序 `[right, top, left]`） |
| `aux_wait` | `(B, 3, 34)` | `float32` | 三家对手条件荣和待牌 logits |
| `aux_score` | `(B, 1)` | `float32` | 预测本局归一化得分变化 `clip(kyoku_delta_self / 12000, -2, 2)` |

---

## 四、已知边界与后续项

1. **动作空间限制**：本期仅输出 37 维切牌决策；吃/碰/杠/立直动作与食替（Kuikae）禁切规则留待后续版本。
2. **暗杠可见性与 T6 HUD 同步**：雀魂静态截图中暗杠仅露出 2 张明牌，牌谱提取端按“保留 2 张明牌进入副露列表”模拟，`obs_spec_v3.split_meld_tiles_approx` 已将残余同牌 `>= 2` 计为 `ponkan_cnt += 1`（残余单张不增计数）。**T6 接入 HUD 时，必须将 `riichi_tactical_hud/risk_engine.py` 中的 `_split_meld_tiles_approx` 改为直接复用 `obs_spec_v3.split_meld_tiles_approx`，确保两端同源统一。**
3. **断点续传边界说明**：
   - **训练端（`train_v3_stage1.py`）**：正式续训以完整 shard 为边界并在每次验证后回写 `last_v3_stage1.pt` 的 `best_val_loss`（同时比对 `best_v3_stage1.pt`）。`--max-steps` 仅用于 smoke 调试；若在 shard 中途因 `--max-steps` 停机，续训会从当前 `sh_i` 重跑该 shard 而不会跳过剩余样本。
   - **提取端（`extract_v3_shards.py`）**：按完整 tar 包粒度在 `flush_all()` 后持久化 `progress.json` 与 `done_files`。Smoke（1,000 场）建议一次性跑完；正式批量提取若单个 tar 中途异常中断，需配合 `--reset` 或清理该未完成 tar 产生的残留分片后重跑，避免样本重复。
4. **Stage 2 顺位价值差**：将 $\Delta V_{\text{rank}}$（基于牌谱拟合的点数/局数 → 期望 Pt 价值函数）记为 Stage 2 优先研究项，不在 Wave 1 实现。
