# RiichiDecisionNet V3 下一阶段演进拍板方案（Stage 0 → 扩量 Oracle Stage 1 → Stage 2 IQL → Stage 3 PPO）

- 编写日期：2026-12-20
- 当前基线：`feat/decision-v3` @ `2b3b341`（`V3-Stage1-Static-15k` 条件发布版已落地 HUD，24 项测试与 2 帧实机回归通过，Colab T4 已释放）
- 原则说明：此前“不再重开 T4 / 不追 0.0064 pp”仅针对 15k 条件发布版的收口裁决；现按原三阶段演进方案正式规划下一阶段，不因旧豁免线拒绝数据扩容与算法升级。

---

## 1. 总体优先级拍板（明确执行顺序）

按工程收益、依赖关系与算力投入产出比，明确排定四阶段串行里程碑：

| 顺序 | 里程碑 | 执行环境 | 预计周期 | 核心交付 |
|---|---|---|---|---|
| **M1（立即启动）** | **Stage 0：四家点数 / 本场 / 立直棒 OCR + HUD 场况闭环** | **纯本地 Windows CPU（0 GPU 成本）** | **1–2 天** | 升级版 `vision_engine.py` + `main_hud.py` 点数胶囊/手改 + 真实截图 OCR 回归测试 |
| **M2（核心升级）** | **扩量 + 完整 Oracle Guiding Stage 1（60k–80k 半庄，天凤凤桌 + 雀魂王座）** | Colab Pro（推荐 A100/L4，兼容 T4 断点续训） | **1–1.5 周** | `v3-stage1-oracle-60k` 正式版 ONNX（超越 15k 纯静态基线，打通 1A Teacher → 1B Student 蒸馏） |
| **M3（质变阶段）** | **Stage 2：离线强化学习 IQL + 镜像牌山模拟器对局基准** | Colab Pro + 本地/云端 Rust 模拟器 | **1.5–2 周** | `decision_v3_stage2_iql.onnx`（首次训练 Q1/Q2/V 头，以 2,000+ 半庄镜像对局净胜 Stage 1 验收） |
| **M4（长期终局）** | **Stage 3：Rust 模拟器在线自博弈 PPO（+ KL 锚定与读河混采防遗忘）** | 高配单卡（L4/A100/4090）+ 多核 CPU | 视 M3 收益决定 | `decision_v3_stage3_ppo.onnx` |

### 为什么 M1（Stage 0）必须排第一、M2（扩量 Oracle Stage 1）必须排在 M3（Stage 2 IQL）之前？

1. **为什么先做 Stage 0（而不是直接跑 Stage 2 或先扩 60k）**：
   - `obs_spec_v3.build_v3_observation` 与已部署的 `decision_v3_stage1.onnx` **已经原生消费 13 维场况/顺位特征**（`table_global_feats[0:13]` + `score_valid=24`），但因为 `vision_engine.py` 没做点数 OCR，线上 HUD 目前永远走 `score_valid=False`（25,000 平场回退）。
   - 如果不先补齐 Stage 0，哪怕后面训出极强的 Stage 2 IQL（核心价值就在南场顺位避四与分差博弈），在真实 HUD 里依然**无法触发任何顺位决策能力**。
   - Stage 0 纯本地 CPU 1–2 天可交付、零 Colab 算力成本，立刻让现有 15k 模型在真实雀魂南场对局中释放场况感知能力。
2. **为什么 M2（扩量 + Oracle Guiding Stage 1）排在 M3（Stage 2 IQL）之前**：
   - 离线 RL（IQL）完全受限于行为策略 $\pi_\beta$ 与离线状态-动作覆盖度：15k 纯静态基线仅涵盖 2025–2026 天凤单源（南 4 复杂分差状态仅 ~15k 局，按顺位分箱后稀疏），且 `RiichiDecisionTeacherV3` 与分片里的 `oracle_feats (3, 37)` 都已实现却尚未真正启用。
   - 先将 Stage 1 升级为 **60k–80k 天凤凤桌 + 雀魂王座 + 完整 Oracle Guiding 蒸馏 + Cosine LR**，既能让监督基座显著上台阶、补齐雀魂王座规则分布，又直接为 M3 IQL 产出更高质量的轨迹数据集与初始化主干，避免拿弱基座在稀疏数据上盲调 RL。

---

## 2. M1 详细设计：Stage 0 点数 / 本场 / 立直棒 OCR（本地即可启动）

### 2.1 改动范围与风险评估
- **仅改局部，风险极低**：
  - **不改动**：`RIVER_QUADS`、YOLO 9 切片推理、`postprocess_and_draw`、`obs_spec_v3.py` 语义、`risk_engine.py` 推理逻辑（`obs_spec_v3.build_v3_observation` 已原生支持 `state["scores"]`、`state["honba"]`、`state["riichi_sticks"]`、`state["score_valid"]`）。
  - **仅改动**：`riichi_tactical_hud/vision_engine.py`（新增 ROI、OCR 读取与守恒校验）与 `riichi_tactical_hud/main_hud.py`（展示四家点数/本场/供托胶囊、标黄异常、支持点击手改 20ms 重算）。

### 2.2 新增 ROI 与旋转规范（16:9 归一化坐标，需用本机实机截图标定微调）
在 `vision_engine.py` 的 `RECT_ROIS` 中新增 6 个小矩形区，全部复用同一 `CenterOcrReader`（`RapidOCR(use_text_det=False, use_angle_cls=False)`），在现有并行线程池内随 `read_center()` 一起执行：
1. **四家点数框**（中央风向盘四边）：
   - `score_bottom`：0° 正向直认；
   - `score_top`：旋转 `180°` 拉正后直认；
   - `score_left` / `score_right`：按实机截图文字朝向分别旋转 `90° CW` / `90° CCW` 拉正后直认。
2. **本场数与立直棒数**（左上角宝牌区旁或中央计数器）：
   - `honba`（本场数，0–20）；
   - `riichi_sticks`（供托立直棒数，0–12）。
3. **耗时预算**：6 个纯数字小裁剪区预计额外增加 `30–45 ms`，完全隐藏在 YOLO 推理（CPU ~1,190 ms / DirectML ~120 ms）的并行线程内，端到端新增延迟 `< 10 ms`。

### 2.3 校验与安全回退机制（防误识别反转南 4 决策）
1. **格式解析**：点数仅接受 `^-?\d{3,6}$` 且为 `100` 的整数倍（覆盖击飞负分如 `-1200` 与常规 `25000`）；`honba` 限 `0..20`；`riichi_sticks` 限 `0..12`。
2. **总分守恒硬校验（四人半庄核心防线）**：
   - 计算 `total = sum(scores.values()) + riichi_sticks * 1000`。
   - **严格通过**：`total == 100000` → `score_valid = True`，刷新内存缓存 `last_valid_scores`。
   - **立直棒交叉推断容错**：若 4 家点数均合法且 `sum(scores)` 为 `1000` 整数倍、`0 <= (100000 - sum(scores)) // 1000 <= 12`，而 `riichi_sticks` OCR 失败或与差值不符，可自动反推 `riichi_sticks` 并标注 `inferred=True`，仍通过守恒。
   - **异常安全回退**：任何一处解析失败或守恒不成立 → 强制设 **`score_valid = False`**（让 V3 退回 25,000 平场，绝不喂入 `250000` 等脏数字），HUD 顶部点数胶囊标黄告警，并允许用户点击手动修正后 20ms 瞬时重算。

### 2.4 M1 验收标准（DoD）与回滚条件
- **DoD**：
  1. 准备 `>= 30` 张真实雀魂 16:9 截图（覆盖东南场、含百位余数、本场 >0、立直棒 >0、负分/大比分差、至少 2 种分辨率/窗口化）；四家点数精确率 `>= 98%`，`honba`/`riichi_sticks` 精确率 `>= 95%`。
  2. **零脏数据渗透红线**：故意注入遮挡/噪声裁剪测试，守恒校验 100% 拦截（0 例错误点数带着 `score_valid=True` 进入 V3）。
  3. 原有 `tests/` 全部 24 项测试通过 + 新增 `tests/test_stage0_score_ocr.py` 覆盖解析、守恒、反推与回退。
  4. 实机 HUD 确认修改点数后（如南 4 落后 3,000 点 vs 领先 20,000 点）`recommend_v3` 与 `report.json` 正确反映 `score_valid=true`。
- **停止/回滚条件**：若侧家旋转小字在部分皮肤/分辨率下 OCR 精确率低于 95%，改用数字模板匹配或局部二值化增强后再验收；若短期无法稳定，默认保持 `score_valid=False` 开关兜底，绝不带病上线。

---

## 3. M2 详细设计：封存 15k 基线 + 扩量完整 Oracle Guiding Stage 1

### 3.1 基线封存与数据规模拍板
- **基线封存**：将当前 `_artifacts/v3_15k/lowlr/` 正式命名为 **`v3-stage1-static-15k`**（纯静态基线封存版），永久保留其权重、ONNX 与 `712,371` 全量 test 报告作为后续所有迭代的对照锚点。
- **为什么不盲目上“几千万场”，而是定在 60,000–80,000 场（最低 50,000 场）**：
  1. **模型容量匹配**：当前 `RiichiDecisionNetV3` 为 `10.76M` 参数（受限于 HUD 本地 CPU B1 `<20 ms` 与 ~41 MB ONNX 体积）。**60k–80k 完整半庄 ≈ 2,900 万–3,800 万条决策样本**（是 15k 的 **4–5.3×**），已充分覆盖 10.76M 模型的表达容量；若扩到百万/千万场，必须在同步把参数量扩到 30M–50M+ 的前提下才有明显收益，那会破坏现有 HUD 离线延迟目标。
  2. **数据源配比（对齐雀魂实战分布）**：
     - **天凤凤桌（Tenhou Houou，2022–2026）**：`40,000–50,000` 场（覆盖多年份，消除单年分布偏移）；
     - **雀魂王座之间（Majsoul Throne，4p 半庄 MJAI）**：`20,000–30,000` 场（直接引入雀魂段位配点风格与实战节奏；若初期仅拿到天凤源，先以 50k 天凤跑通，再混入王座）。
  3. **去重与防泄漏切分**：
     - 统一构造规范化对局 ID：`tenhou:<log_id>` / `majsoul:<uuid>`，同时计算内容指纹 `sha256(初始配牌 + 庄家 + 东1前5手)`，跨压缩包/跨来源先去重再入库。
     - 沿用 `zlib.crc32(canonical_id) % 10`（8:1:1）半庄级切分；**严格保留现有 15k 的 2025–2026 天凤 test 集作为固定纵向对照基准**，并单列雀魂王座 test 子集，分别汇报天凤与雀魂指标。

### 3.2 完整 Oracle Guiding（1A Teacher → 1B Student）与训练脚本必要升级
现有代码已具备 `RiichiDecisionTeacherV3`（`model_v3.py`）和分片内 `oracle_feats (3, 37)`（`extract_v3_shards.py`），M2 启动前只需做 4 项轻量代码补齐：
1. **Cosine LR + Warmup 调度**：解决 15k 恒定学习率在长步数下反复拉扯 `opp_encoder` 的根本工程短板。
2. **区分 `--init-from` 与 `--resume`**：新阶段热启动权重时强制重置优化器与 `best_val_loss = float("inf")`，彻底根除 15k low-LR 沿用旧加权 `best_val_loss` 的瑕疵。
3. **1A Teacher 模式**：训练 `RiichiDecisionTeacherV3`（输入含 `oracle_feats`），2–3 Epoch，产出冻结的 `teacher_v3_stage1.pt`。
4. **1B Student 蒸馏模式**：训练纯静态 `RiichiDecisionNetV3`，在合法动作集合上计算温度 $T=2.0$ 的软标签蒸馏：
   $$\mathcal{L}_{1\text{B}} = 0.6\,\mathcal{L}_{\text{CE}}(\pi_s, a_{\text{expert}}) + 0.4\,T^2\,\mathcal{L}_{\text{KL}}(\pi_s^{(T)} \| \pi_t^{(T)}) + 1.5\,\mathcal{L}_{\text{tenpai}} + 3.0\,\mathcal{L}_{\text{wait}} + 0.3\,\mathcal{L}_{\text{score}}$$
   - 保护读牌河：Epoch 1 冻结 `opp_encoder`，Epoch 2–3 以 `opp_lr_scale = 0.005` + cosine 衰减微调；导出 ONNX 仍只导出纯静态 Student，线上零开销。

### 3.3 显存与时长可行性（以 60,000 场 / ~2,880 万样本 / ~3.6 GB 压缩分片估算）

| 环节 | 显存占用（batch 512） | Colab Pro T4（16GB） | Colab Pro A100（40GB） / L4（24GB） |
|---|---|---|---|
| 60k 牌谱提取 | CPU 任务 | ~6.5–7.0 h（分 2–3 批按 tar 续传） | 本地/云端 16 核约 ~2.0 h |
| 1A Teacher（2 Epochs） | ~8.5 GB（AMP FP16） | ~9–10 h（分片续训） | **~2.0–2.5 h** |
| 1B Student 蒸馏（1冻+2解） | ~10.5 GB（Teacher `no_grad`） | ~13–15 h（分片续训） | **~3.0–3.5 h** |
| 全量评估 + ONNX 导出 | ~4 GB | ~20 min | ~6 min |

> 建议：M2 正式 60k 训练优先选用 **Colab Pro A100 或 L4**（单会话 5–6 小时内可一气跑完 1A+1B，成本与稳定度均远优于 T4 多次接力）；提取可在本地多核或分批完成。

### 3.4 M2 验收标准（DoD）与停止/回滚条件
- **DoD（在同一 15k 固定 test 集 + 新增 60k 全量 test 集上双评估）**：
  1. `illegal_rate == 0.0`，ONNX parity `< 1e-4`，CPU B1 `< 20 ms`。
  2. 策略相对 `v3-stage1-static-15k` 明确提升：固定 15k test 上 `Top-1 >= 73.0%`（相对 71.68% 提升 ≥1.3 pp），`opp_riichi Top-1 >= 70.0%`，`aka5 Top-1 >= 57.0%`。
  3. 读牌河无回退且争取突破：`tenpai AUC >= V2_baseline`，`wait Top-5 >= V2_baseline`（目标冲击 `>= 60.0%`）。
- **停止/回滚条件**：若 1B 蒸馏版在 15k 固定 test 上相对纯静态 60k 无显著提升（`< +0.3 pp`），说明 Teacher 软标签温度/权重未调顺，先在 15k 分片上做 1 轮快速消融（调整 `w_kl` / `T`）再上 60k，避免浪费全量算力；若读牌河回退超过 `0.20 pp`，直接锁定 Epoch 1 冻结备份并回调 `opp_lr_scale`。

---

## 4. M3 详细设计：Stage 2 离线强化学习（IQL）与防过拟合验收

### 4.1 启动 Stage 2 必须补齐的代码、数据与评估设施
1. **轨迹索引与 `s'` 构建（数据层）**：
   - `extract_v3_shards.py` 已落盘 `game_hash`、`kyoku_idx`、`actor`、`step_idx`、`is_kyoku_last`、`kyoku_delta_self`、`final_scores`、`final_rank`，但同分片内样本是按全局出牌时序混排的，相邻行不是同一玩家的 `(s_t, s_{t+1})`。
   - **必补**：增加轨迹打包/索引步骤——按 `(game_hash, kyoku_idx, actor)` 分组并按 `step_idx` 排序，确保单条玩家单局轨迹不跨分片切裂，并写入 `next_idx`（`int32`，局末步为 `-1`）与预计算的终局复合回报 $R_T = \alpha(\text{round})\cdot r_{\text{kyoku}} + (1-\alpha)\cdot r_{\text{match}}$（中间步 $r_t = 0$，终局步 $r_T = R_T$，采用雀魂王座半庄配点）。
2. **训练代码（`training/train_v3_stage2_iql.py`）**：
   - 从 M2 最佳 Stage 1 权重热启动；维护 EMA 目标网络 `q1_target`、`q2_target`（$\tau_{\text{ema}} = 0.005$）。
   - 三项 IQL 损失：Expectile `v_head`（$\tau \in [0.70, 0.80]$）+ 双 Q TD 回归（仅查询数据集动作 $a$，不做 OOD 动作外推）+ 截断 AWR 策略提取（$w = \min(\exp(\beta(Q-V)), 20.0)$）。
   - **双防漂移锚定**：强制叠加读河辅助损失（`w_tenpai=1.5, w_wait=3.0`）与相对 Stage 1 策略的 KL 锚定（`beta_kl * KL(pi || pi_stage1)`），防止离线 RL 破坏基础牌理与读河精度。
3. **当前 15k 轨迹是否够用**：
   - **仅够做 Stage 2 管线 smoke / 调试**（15k ≈ 150 万条玩家-小局轨迹，可验证 TD 收敛、Expectile 稳定性与 AWR 权重分布）。
   - **不够做正式 Stage 2 模型**：南 4 关键避四/逆转分差状态在 15k 中覆盖稀疏，正式训练必须跑在 M2 的 **60k–80k** 轨迹集上。

### 4.2 如何避免把“离线奖励过拟合”当成真实棋力提升（铁律）
**严禁仅凭离线 $\mathbb{E}[Q(s,a)]$ 升高或 TD loss 下降判定 Stage 2 成功！** 必须通过三层漏斗验收：
1. **第一层（离线健康度诊断）**：
   - 留出 test 集上 `Q(s, a)` 与真实局收支 `kyoku_delta_self` / 终局 `final_pt` 的 Spearman 秩相关显著为正且无明显高估；
   - 策略偏移可控：`KL(pi_stage2 || pi_stage1)` 落在合理区间（如 `0.05–0.35`），`illegal_rate == 0`，读牌河 `AUC` 与 `wait Top-5` 不低于 Stage 1 基线。
2. **第二层（黄金标准：镜像牌山模拟器对局基准）**：
   - 接入开源 Rust 立直麻将引擎（MJAI 协议兼容，如 `riichi` / Mortal 生态），通过与 HUD 100% 同源的静态观测包装器（丢弃手摸切、统一副露拆分）进行 **`>= 2,000` 场半庄（推荐 `4,000` 场）四座位轮转同牌山镜像对局（Duplicated Boards）**。
   - **硬验收门槛**：Stage 2 对比 M2 Stage 1 必须实现统计显著净胜（配对半庄 Pt 差双尾 `p < 0.05`）：平均顺位提升 `>= 0.03` 或每百半庄期望王座 Pt 净增 `>= +15 Pt`，且四位率不恶化、对立直放铳率不异常飙升。
3. **第三层（人工复盘抽检）**：
   - 抽取 50 手 Stage 2 与 Stage 1 分歧最大的关键局（尤其是南 3/南 4 大分差手牌），核验其“反牌理”选择具备合理的避四/保一/高打点逻辑，而非 Q 值高估造成的随机怪手。

- **M3 停止/回滚条件**：若离线指标好看但 2,000 场镜像对局未显著胜过 Stage 1（`p >= 0.05` 或四位率上升），立即回滚保留 M2 Stage 1 作为 HUD 默认模型，优先排查奖励缩放 $\alpha$、$\tau/\beta$ 温度与 `score_valid` 分布，不把未验证棋力净增益的 RL 权重推入 HUD。

---

## 5. 立即开做的第一项（Action Item）

**立即在本地启动 M1（Stage 0 点数 / 本场 / 立直棒 OCR）**：
1. 收集/确认 30+ 张真实 16:9 雀魂截图（含现有 `hud_regression/` 截图与南场/本场/立直棒/负分样例）；
2. 在 `vision_engine.py` 标定 6 个 ROI（四家点数 + 本场 + 立直棒）并接入 `CenterOcrReader` + 总分守恒校验；
3. 在 `main_hud.py` 接入点数/顺位/本场/立直棒胶囊（异常标黄 + 点击手改 20ms 重算）；
4. 补齐 `tests/test_stage0_score_ocr.py` 与实机回归后合入 `feat/decision-v3`，再开启 M2 扩量 Oracle Guiding Stage 1。
