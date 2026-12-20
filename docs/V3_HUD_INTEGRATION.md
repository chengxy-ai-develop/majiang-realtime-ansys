# V3 决策模型 HUD 接入说明（T6）

## 0. 当前发布状态（2026-12-20 16:05 更新）

- 本机 HUD 目录已放入正式 15k **Stage 1 条件发布版（Conditional Release）**：`decision_v3_stage1.onnx`，43,465,965 bytes，SHA-256 `dafa317788437f130634ff7690f56599b67f32fe57e9866aaf585e4e31ea69e1`。它会在下一次启动时优先自动加载（`Risk:V3-CPU`；有 DirectML 时可为 `V3-DirectML`）。
- 依据：Gemini 桌面会话「立直麻将决策模型评审」在 2026-12-20 的独立裁决（`docs/V3_15K_DECISION_MEMO.md`）。低 LR 候选的 wait Top-5 `59.16698%` 仍比 V2 豁免线 `59.17339%` 低 `0.006414 pp`、绝对目标 60% 未达；选择它意味着**条件发布**，不是无保留全面达标。
- 实机验证：两张真实 1920×1080 雀魂截图自动加载、V3 推荐、卡片概率/ΔQ、Top-1 金框、点击改牌约 13 ms 重算、MiniHudBar 与 `risk_summary` JSON 全部通过；全量测试 24 passed / 0 skipped。详情与证据索引见 `docs/V3_15K_HUD_RELEASE_REPORT.md`。
- 实机另修复了 `save_snapshot()` 对报告中 `river_set` (`set`) 无法 JSON 序列化的问题：现在按稳定顺序写为列表，并新增回归测试；模型推理、特征或 UI 展示语义未改。
- **Stage 0 场况闭环已实现（M1，待更大截图集验收）**：`vision_engine.py` 从中央点数盘读取四家点数、从左上读取本场/供托，经 `sum(scores)+riichi_sticks*1000==100000` 硬校验后写入 `scores/honba/riichi_sticks/score_ocr/score_valid`。HUD 新增六个可点击场况胶囊；不合法时标黄、`score_valid=False` 回退平场，手改合法后约 12–15 ms 重算。现有两张1920×1080真实盘面四家点数、本场0、供托1全部正确，详见 `docs/V3_STAGE0_SCORE_OCR_REPORT.md`；不同本场/供托/皮肤样本覆盖仍不足，不能宣称统计学准确率验收。

## 1. 模型放置位置与自动识别顺序

将导出的 ONNX 文件放入 `riichi_tactical_hud/` 目录后，启动 `main_hud.py` 时按以下优先级自动加载：

1. `decision_v3_stage1.onnx`（V3 正式模型）
2. `decision_v3_stage1_ext3k.onnx`（3,000 场扩展实验模型，策略优先；读牌河较 V2 低约 1.1 pp）
3. `decision_v3_stage1_ext3k_frozen.onnx`（3,000 场扩展实验模型，全程冻结编码器；读牌河与 V2 持平，Top-1 68.04%）
4. `decision_v3_stage1_smoke.onnx`（V3 1,000 场 smoke 实验模型）
5. `river_reader_static_v2.onnx`（V2 读牌河模型回退）
6. 若以上均不存在，保持内置 **Mock 演示模式**。

也可通过界面右上角 **「加载 V2/V3 模型」** 手动切换任意 V2 或 V3 ONNX 权重。`RiskAnalysisEngine.load_model()` 会根据 ONNX 输入名自动识别：
- 含 `self_planes`（且满足 8 输入 / 7 输出规范）→ `model_version="v3"`，徽标显示 `V3-<后端>`；
- 含 `river_tiles` → `model_version="v2"`，徽标显示 `V2-<后端>`；
- 未知输入签名会抛出明确 `ValueError`，不会静默按 V2 处理。

## 2. 新增报告字段与 UI 展示

`RiskAnalysisEngine.analyze(state)` 在完整保留原有 V2/Mock 报告字段的基础上新增：

- `model_version`: `"v3" | "v2" | "mock"`
- `recommend_v3`: V3 合法动作 Top-3 列表（按概率降序、`action_id` 升序），每项含 `action_id`、`tile_id`、`token`、`tile_cn`、`prob`、`prob_pct`、`q`、`delta_q`、`is_aka`；V2/Mock 下为 `[]`。
- `v3_value` / `v3_aux_score`: V3 价值头与终局分差辅助头标量；V2/Mock 下为 `None`。
- `hand_evals[i]`（仅 V3 模式追加）: `v3_action_id`、`v3_prob`、`v3_q`、`v3_delta_q`、`v3_recommended`（Top-1 推荐高亮）。普通 5 与赤 5（`0m/0p/0s`）按 37 维动作空间分开映射。
- `timings`: 新增 `v3_ms`，同时保留 `v2_ms` 与 `risk_total_ms` 以兼容旧快照。

HUD 界面变化：
- 推荐区新增独立一行 **「V3 推荐」**（如 `V3 推荐: 5m(62.1%)  2p(12.3%)  1s(8.4%)`）；
- 手牌卡片在 V3 模式下追加一行 `V3 xx.x%｜ΔQ ±x.xx`，Top-1 推荐牌高亮边框，原有放铳率、向听/进张与战术标签全部保留；
- 迷你悬浮条在有 `recommend_v3` 时优先展示 V3 Top 推荐；调试 JSON `risk_summary` 追加 `model_version` 与 `recommend_v3`。

## 3. V2/Mock 回退与副露同源统一

- V2 与 Mock 路径保持原有推理与展示逻辑，旧复盘快照 JSON 可直接兼容。
- `risk_engine._split_meld_tiles_approx` 已统一指向 `obs_spec_v3.split_meld_tiles_approx`，暗杠 2 张可见在训练与 HUD 侧均按 `ponkan_cnt=1` 处理，消除特征漂移。

## 4. 已知边界（Stage 1 阶段）

- **Q1 / Q2 / V 头尚未训练；`aux_score` 有监督但非 RL 价值**：Stage 1 的损失只直接训练切牌策略、三家辅助听牌/待牌与 `aux_score` 的 Huber 终局分差回归；`q1/q2/v` 从未进入 Stage 1 损失，所以 HUD 的 `q`/`delta_q`/`v3_value` 仍是占位输出，不能当真实收益价值。`v3_aux_score` 是 Stage 1 有监督分差预测，不是 IQL 的 Q/V，也不是胜率。
- **Stage 0 场况 OCR 已接入但覆盖有限**：`vision_engine.py` 已读取四家点数/本场/供托并支持值守恒、供托差值反推、异常回退与 HUD 手改；当前只在两张完整1080p真实盘面（本场均0、供托均1）逐字段核对，尚缺其它本场/供托/窗口化/皮肤样本，不能声称全面精度验收。
- **动作空间边界**：当前 37 维动作空间仅覆盖切牌决策，吃/碰/杠/立直与食替（Kuikae）规则不在本模型动作空间内。

## 5. 本地运行依赖备注

- `rapidocr-onnxruntime` 是实际打开截图做 YOLO/OCR 分析所必需的。Python 3.13 暂无 1.3.20+ 发行版，需用 1.2.3；`requirements.txt` 已按 Python 版本声明兼容区间。仅运行不触达截图的逻辑单测不能替代真实截图回归。
- 当前环境只有 CPU 版 `onnxruntime`，所以实机徽标是 `V3-CPU`；页面总耗时含 YOLO/OCR，不能拿它替代 ONNX 单次 CPU Batch=1 的 15.98 ms parity 延迟。
