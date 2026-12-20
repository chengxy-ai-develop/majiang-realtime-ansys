# V3 Stage 1 正式 15k 条件发布版：HUD 落地与实机回归报告

- 日期：2026-12-20（Asia/Shanghai，最终验证约 15:40）
- 分支：`feat/decision-v3`；功能基线 `6317b7b`
- 处置依据：Gemini 桌面会话「立直麻将决策模型评审」直接裁决，已落盘为 `docs/V3_15K_DECISION_MEMO.md`
- 发布模型：低 LR 候选 `decision_v3_stage1.onnx`，SHA-256 `dafa317788437f130634ff7690f56599b67f32fe57e9866aaf585e4e31ea69e1`
- 证据目录：`../_artifacts/v3_15k/hud_regression/`（本地、gitignored）

## 0. 裁决与最终状态

**Gemini 选择方案 (a)：接受低 LR 候选 `ckpt_v3_15k_lowlr` 作为「Stage 1 条件发布版（Conditional Release）」，不再重开 T4 补训，转入本地 HUD 接入与界面回归。** 本次没有更改数值门槛，也没有把原本的 near-pass 改写成“无保留全面达标”。

严格验收事实保持不变：工程项与三项策略硬门槛通过；wait Top-5 `59.16698%` 仍比 V2 豁免线 `V2−0.15 pp = 59.17339%` 低 `0.006414 pp`，绝对目标 `60%` 未达。Gemini 的完整理由（包括统计噪声、策略裕量与继续补训的 Goodhart 风险）见其直接撰写的 `V3_15K_DECISION_MEMO.md`。对外统一标注为 **Stage 1 条件发布版**。

HUD 回归已通过。按裁决，Stage 1 条件发布版完成落地并进入下一阶段准备（Stage 0 点数/本场/供托 OCR 或 Stage 2 IQL 尚未开始）；全部旧归档与 `best_ep1_frozen.pt` 回滚点保留。

## 1. 部署与自动识别

- 源：`_artifacts/v3_15k/lowlr/selected_artifacts/decision_v3_stage1.onnx`
- 目标：`riichi_tactical_hud/decision_v3_stage1.onnx`
- 大小：`43,465,965 bytes`；部署前后 SHA-256 均精确为 `dafa317788437f130634ff7690f56599b67f32fe57e9866aaf585e4e31ea69e1`。
- `*.onnx` 与 `*.pt` 仍由 `.gitignore` 排除；模型未提交到 git，但已在本机 HUD 自动发现顺序中排第一。
- 实际启动 `riichi_tactical_hud/main_hud.py`（项目 `.venv`）后，顶栏直接显示 **`YOLO:CPU | Risk:V3-CPU`**，未点手动加载、无 Mock；证明新文件已走自动发现并成功创建 V3 推理引擎。本机是 `onnxruntime` CPU 版，所以徽标为 `V3-CPU`（Gemini 允许 `V3-CPU` 或 `V3-DirectML`）。

本机 HUD 目录原先缺少 YOLO 与 V2 对照权重。已用仓库自带 `download_weights.py --source auto` 从项目 GitHub Release `weights-v1` 下载并落位（被 gitignore）：

| 文件 | 大小 | SHA-256 |
|---|---:|---|
| `majsoul_tile_yolov8s_v3.onnx` | 44,797,177 | `4cd2dd4d75c143e18ddf9bcfe1d049446416919f82d1087cea5c760665757bd3` |
| `river_reader_static_v2.onnx` | 20,794,487 | `4876e5bdc6d26a90366b4d0add166ce6b1f6257eca58f9ea3f452510256803ae` |

## 2. 本地环境缺口与修复

1. 第一次真实截图分析时，HUD 窗口已成功加载 `V3-CPU`，但实际 YOLO/OCR 线程报 `No module named 'rapidocr_onnxruntime'`。这是 `.venv` 缺仓库要求的 OCR 依赖，不是新 ONNX 的问题。
2. 项目 `.venv` 为 Python 3.13；HUD `requirements.txt` 原先写 `rapidocr-onnxruntime>=1.3.20`，但该系列没有支持 Python 3.13 的发行版（最高可用 `1.2.3`；根 `requirements.txt` 的注释也说明了这一点）。已在该 `.venv` 安装 `rapidocr-onnxruntime==1.2.3`（pip 同时将 opencv-python 更新为 5.1.0.95），并把 HUD 依赖声明改为按 Python 版本选择兼容版本，避免后来者再次被阻塞。
3. 重新启动后，两张真实 1920×1080 雀魂截图均完成 YOLO → OCR → V2/V3 风险分析 → HUD 渲染全链路，无异常弹窗。

## 3. 自动化测试

运行命令（HUD 目录，显式让真实 ONNX 集成测试使用最终发布权重）：

```powershell
$env:V3_SMOKE_ONNX = "riichi_tactical_hud\decision_v3_stage1.onnx"
pytest -q tests/
```

- 首次部署后：**23 passed, 7 warnings in 26.72s**，无 skipped（`hud_regression/pytest_full.log`）。
- 修正实机发现的快照 JSON 缺陷并加入回归测试后（最终复跑）：**24 passed, 7 warnings in 27.45s**，无 skipped（`hud_regression/pytest_full_after_fix.log`）。
- 其中 `test_real_smoke_onnx_if_present` 由环境变量指向最终低 LR ONNX，实际创建 `RiskAnalysisEngine`，断言 `model_version=v3`、非 Mock、合法 Top-3、概率有限且唯一动作概率和归一。其余覆盖 V3/V2/Mock 自动识别、赤 5 分离、统一副露、HUD 渲染与编译。

## 4. 实机界面回归

直接在已登录的 Windows 桌面启动 `main_hud.py`，用窗口「打开截图」依次载入两张真实雀魂 16:9 截图，点击手牌、输入修正并保存 HUD 自己生成的 `report.json`。以下结果来自程序输出，不是根据截图目测推断。

证据目录 `_artifacts/v3_15k/hud_regression/evidence_clean/` 只保留 HUD 窗口区域；HUD 自存的原始游戏截图、检测框图与完整 `report.json` 在 `snapshot1_screen204026/`、`snapshot2_screen055015/`、`snapshot3_screen055015_after_edit/`。

### 4.1 实机帧 A：`ScreenShot_2026-12-12_204026_781.png`

- HUD 识别状态：南 1 局、余 35、宝牌指示 3s、自风北；`self_hand` 有 11 槽（含 0p 赤牌与重复牌），`report.json` 中 `model_version="v3"`、`is_mock=false`、`risk_backend="V3-CPU"`。
- 实机首帧遥测：总 `1298 ms`（抓图 32 / YOLO 1193 / OCR 355 / V3 22.9 / 牌效 2.5），最终保存的独立风险推理 `risk_total_ms=26.0`、`v3_ms=22.9`、`eff_ms=2.5`。这组总耗时包含离线 CPU 识图，不是 V3 ONNX 单次延迟门槛 15.98 ms 的替代指标。
- `V3 推荐: 1s(94.5%)  4s(3.7%)  7p(1.3%)`；精确概率 `94.477% / 3.662% / 1.254%`，递减，Top-1 `1s` 与策略概率排序一致。
- 11 张手牌卡片全部有 `V3 xx.x%｜ΔQ ±x.xx` 行；仅 `index=5, token=1s, tile_cn=一索` 的 `v3_recommended=true`，界面恰有一张金色 `#FFD54F` 边框，且其 `94.5%` 与推荐行 Top-1 相等。按 `v3_action_id` 去重后策略概率和 `0.9999999912`（浮点误差内为 1）；重复的 `6z` 两张对应同一动作、概率相同，未错误聚合为普通牌。
- 对手听牌率：下家 5.9%、对家 4.1%、上家 11.8%。HUD 原有 V2 风格安全/攻守建议与三家高危待牌卡片仍正常显示。
- 图标证据：`evidence_clean/02_real_screenshot_204026_hud_only.png`；完整原始输出见 `snapshot1_screen204026/report.json`。

### 4.2 实机帧 B：`ScreenShot_2026-12-12_055015_457.png`

- HUD 识别状态：南 3 局、余 15、宝牌指示西（3z）、自风北；`self_hand` 8 槽（对应已有副露的盘面），`model_version="v3"`、`is_mock=false`、`V3-CPU`。
- 实机首帧遥测：总 `1289 ms`（抓图 32 / YOLO 1225 / OCR 16 / V3 15.0 / 牌效 1.3）；保存报告 `risk_total_ms=17.0`、`v3_ms=15.0`、`eff_ms=1.3`。
- 三家状态正确进入 V3 报告：下家东家 `is_riichi=true`、tenpai `100.0%`（界面红色「立直中」）；对家南 `9.4%`（界面「1副露」）；上家西 `7.3%`。
- `V3 推荐: 1p(57.0%)  6m(28.4%)  3s(7.6%)`；精确概率 `57.016% / 28.397% / 7.560%`。8 张卡片全部有 V3 概率/ΔQ，仅 `index=2, token=1p, tile_cn=一筒` 标记 `v3_recommended=true` 并带金框；重复 `6m` 与 `5s` 各自映射到同一动作且概率一致，按 `v3_action_id` 去重后概率和 `1.0000000116`。
- 图标证据：`evidence_clean/03_real_screenshot_055015_hud_only.png`；完整原始输出见 `snapshot2_screen055015/report.json`。

### 4.3 点击改牌重算

在实机帧 B 上点击第一张手牌，弹出「手动修正手牌：将第 1 张手牌 (6m) 修改为…」；选择下一项 `7m` 确认后：

- HUD 底部状态为 **`已手动修正并重算（耗时 13.3 ms）`**；状态中自手第 0 张从 `6m` 变 `7m`，其余槽不变；`risk_total_ms=13.3`、`v3_ms=11.8`、`eff_ms=1.0`，达到页面宣称的约 20 ms 内重算。
- 推荐从 `1p 57.0% / 6m 28.4% / 3s 7.6%` 即时变为 **`7m(73.6%)  1p(17.8%)  6m(4.7%)`**；唯一金框从旧 `index=2` 移到新 `index=0`（七万），7 个唯一动作概率和 `1.0000000183`；三家听牌率也由 V3 重算为下家 100.0%、对家 8.9%、上家 6.3%。
- 图标证据：`evidence_clean/05_hand_edit_dialog_hud_only.png`（弹窗）与 `evidence_clean/04_real_screenshot_055015_after_hand_edit_hud_only.png`（重算后）；修改后的完整输出见 `snapshot3_screen055015_after_edit/report.json`。

### 4.4 MiniHudBar 与 `risk_summary` JSON

- 点击「迷你悬浮条」后主窗隐藏、置顶窄条显示：`下:100% 对:9% 上:6% V3: 7m(73.6%) 1p(17.8%) | 稳切: 七万(0.2%) 一筒(6.4%) 13ms [F2] [展开]`，与改牌后的报告一致；点击「展开」可恢复主窗（往返均已实测）。图标证据：`evidence_clean/06_mini_bar_after_edit_hud_only.png`。
- 最终 ONNX 的额外无显示器 UI 检查（`hud_regression/inprocess_ui_checks.json`）：自动加载 `v3 / V3-CPU / is_mock=false`；渲染后 `txt_json.risk_summary.model_version="v3"`、`is_mock=false`、3 条 `recommend_v3`；11 张卡片都含 V3/ΔQ，恰 1 张金框；MiniHudBar 文本以 `V3: 1s(94.5%) 4s(3.7%)` 开头。检查断言全部为 true。

## 5. 实机发现并修复的快照序列化缺陷

- 复现：在 V3 结果上点击「收藏复盘快照」，日志抛 `TypeError: Object of type set is not JSON serializable`，目录只写出了 `screenshot.png`、`debug_boxes.png`，无法写 `report.json`。原因是 `report["opponents"][seat]["river_set"]` 为 `set`，原有 `json.dumps` 未处理。
- 修复（仅 HUD 调试归档序列化，不触碰模型、风险计算、`vision_engine.py` 或 T6 语义）：在 `riichi_tactical_hud/main_hud.py` 增加 `_snapshot_json_default`，把 `set/frozenset` 按 `sorted(..., key=str)` 写为稳定列表；`save_snapshot()` 的 `json.dumps` 引用它。其它不可序列化类型仍明确抛 `TypeError`，不静默丢失信息。
- 回归测试：`tests/test_hud_headless_smoke.py` 新增 `test_snapshot_report_serializes_river_sets`，覆盖非空/空 set 和未知类型失败路径。总测试数 23 → 24，全部通过。
- 修复后在同一实机进程点击快照，三个时刻均成功写出 `report.json`，重新 `json.loads` 成功，`river_set` 已是列表；修复前的残缺目录仅留作审计（`hud_regression/before_fix_incomplete_snapshot/`），不充当成功证据。

## 6. 交付边界与下一步

- 已交付：条件发布 ONNX 在 HUD 自动优先加载；全量测试通过；两条真实雀魂截图的 V3 推荐/卡片/金框/重算/MiniHudBar/JSON 回归通过；快照序列化缺陷已修复且复测。
- 本回归不替代识图模型精度验收，也不重新评估 test 指标。仍需如实说明：Stage 1 是 **条件发布**；Q/V/aux_score 头仍未训练，点数/本场/供托 OCR 与吃碰杠立直动作不在当前能力内（见 `V3_HUD_INTEGRATION.md`）。
- Colab/T4 未重开，仍保持已释放；未产生新训练；旧 lowLR、首轮 Ep2、frozen 与原始分片归档未删除。后续可在新会话从 Stage 0 点数 OCR 或 Stage 2 IQL 继续；如再 re-seed，`best_val_loss` 用 `float('inf')`。
