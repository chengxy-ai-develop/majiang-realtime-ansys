# V3 Stage 0 场况 OCR（M1）实现与验证报告

- 日期：2026-12-20（Asia/Shanghai）
- 起点：`feat/decision-v3` @ `2b3b341`；下一阶段方向由 Gemini 写入 `docs/V3_NEXT_STAGE_PLAN.md`（M1 Stage 0 → M2 扩量 Oracle Stage1 → M3 IQL → M4 PPO）
- 当前结论：**M1 后端与 HUD 闭环已实现，在现有两张完整实机盘面上逐字段正确、异常回退与手改重算通过；尚缺 Gemini 要求的 30+ 张多样真实截图，故不能宣称统计学精度 DoD 已全部通过。**

## 1. 本轮实现

### 1.1 `vision_engine.py`

- 新增 `STAGE0_ROIS`（16:9 归一化）：中央点数盘一块 + 左上供托/本场两块。
- 新增 `parse_score_text`、`parse_counter_text`、`validate_score_fields`、`apply_manual_score_edit` 纯逻辑。
- 新增 `Stage0OcrReader`，与既有 `CenterOcrReader`/YOLO 在同一 `ThreadPoolExecutor` 内并行：
  - 四家点数用中央小图整块检测+识别。实测定向单行 rec-only 会漏读右侧首位或把旋转数字倒读，所以这里没有机械复用 rec-only；检测器自动裁正四边数字，四家均读对。
  - 供托/本场用白字二值化 + 单行 rec，严格解析末尾 `x/× + 1–2位数字`。单数字原始 rec 置信度约0.37–0.62，因此绕过其0.5总过滤，以0.45下限+严格语法+后续点数守恒共同把关。
- `VisionPipelineV3.analyze()` 产出的 `state` 新增：
  - `scores`: `{bottom,right,top,left}` 整数；
  - `honba`、`riichi_sticks`；
  - `score_valid`（只有全部校验通过才 true）；
  - `score_ocr`：原始点数/计数文本与置信度、识别归属、是否供托反推、手改标记、原因、耗时。
- 已有 `obs_spec_v3.build_v3_observation` 无需改语义：`score_valid=true` 时 13 维场况特征实际启用，否则仍回退平场。

### 1.2 守恒与安全回退

- 点数必须为三位至六位整数、为100整数倍（允许负数击飞分）；本场0–20；供托0–12。
- 硬规则：`sum(scores) + riichi_sticks * 1000 == 100000`。
- 若四家点数都合法，但供托 OCR 失败/越界/与缺口不符，允许由 `(100000-sum(scores))/1000` 反推0–12根，标 `inferred_riichi_sticks=true`；HUD 显示“供托反推”。
- 缺任一家、点数非法、本场缺失、守恒失败等均返回 `valid=false`；HUD 六个胶囊标黄，`score_valid=false`，V3 走平场默认值，不允许脏数字进入模型。
- 手改调用同一 `apply_manual_score_edit` 校验；满足守恒才恢复 `score_valid=true`，否则仍标黄回退。

### 1.3 `main_hud.py`

- 局数/余牌/宝牌/自风下新增一行六个胶囊：`自家 / 下家 / 对家 / 上家 / 本场 / 供托`，每个均可点击手改（整百/整数步进）。
- 合法：青绿色显示“场况 OCR: 守恒 ✓”，反推/手改另标注；非法：黄色显示“校验失败·已回退平场，可点击数字手改”。
- `risk_summary` JSON 新增 `score_valid/scores/honba/riichi_sticks`，完整 `board_state` 保留 `score_ocr` 审计字段；快照继续正常写 `report.json`。
- 未改 `obs_spec_v3.py`、`risk_engine.py`、模型 ONNX 或已有 T6 推理语义。

## 2. 实机与自动化验证

证据均在 `_artifacts/v3_stage0/`（本地、gitignored）。截图证据已裁为 HUD 窗口，不包含外围桌面。

### 2.1 真实雀魂 1920×1080 盘面

| 源截图 | HUD 字段识别结果 | 与真值/守恒 | V3 `score_valid=true` 推荐 |
|---|---|---|---|
| `ScreenShot_2026-12-12_204026_781.png`（南1局） | 自家22500 / 下家22000 / 对家37000 / 上家17500；本场0、供托1根 | 四家与计数逐项正确；99000+1000=100000 | `1s 94.644% / 4s 3.753% / 7p 1.071%`；旧平场回退为 `94.477/3.662/1.254` |
| `ScreenShot_2026-12-12_055015_457.png`（南3局） | 自家30500 / 下家20900 / 对家32100 / 上家15500；本场0、供托1根 | 四家与计数逐项正确；99000+1000=100000 | `1p 56.379% / 6m 30.476% / 3s 6.829%`；旧平场为 `57.016/28.397/7.560` |

- 说明场况确已进入 V3：`table_global_feats[24]=1.0`，四家点数、本场、供托、顺位特征均写入；真实推荐相对平场回退发生小幅变化。Q/V 未训练的限制仍存在，此处只证明场况输入闭环，不把概率变化当棋力提升。
- 实机结果图：`01_stage0_initial_autodetect_hud_only.png`、`02_stage0_real_A_hud_only.png`、`03_stage0_real_B_hud_only.png`；HUD 自存 `report.json`：`snapshot_A_score_valid/`、`snapshot_B_score_valid/`。两帧识别原始字段与置信度在各自 `state.score_ocr`。
- 两帧实机首帧总耗时约1544 / 1539 ms（YOLO约1247/1478、OCR中心318/15、V3约48/15 ms）；此前旧版同机约1288–1298 ms。Stage0 小图识别在后台线程，未阻塞 YOLO等待但其CPU竞争使端到端可见增加约0.2–0.3 s（会随负载变动）。未达到原计划预估的“<10ms新增”，如实记录。

### 2.2 手改重算与异常回退

- 点击“自家: 30500”出现点数修正对话框：`04_stage0_manual_score_dialog_hud_only.png`。
- 在合法态将自家从30500改为31500：点数总和变100000，与场况守恒时供托被反推为0根（显示“供托反推·手改”，仍 `score_valid=true`），V3约12.4 ms重算；证明反推也作用于手改路径。
- 再将自家改为33500：总和102000，守恒失败，六个胶囊变黄、提示“校验失败·已回退平场”，状态栏 `score_valid=False 已回退平场`；`recommend_v3` 恢复旧平场 `1p57.016/6m28.397/3s7.560`。证据：`05_stage0_invalid_score_fallback_hud_only.png`、`snapshot_C_manual_invalid_fallback/report.json`。
- 将自家改回30500：自动反推供托1根、六个胶囊恢复青绿、`score_valid=true`，约12.4 ms后推荐恢复 `1p56.379/6m30.476/3s6.829`。证据：`06_stage0_manual_score_recovered_hud_only.png`、`snapshot_D_manual_score_recovered/report.json`。

### 2.3 分辨率与扰动

- 原始1920×1080两张：四家点数/本场/供托全对，`valid=true, reason=ok`。
- 对原图做等比例缩小：1600×900 与1366×768 两图四家点数均全对、本场0、由缺口反推供托1根，`valid=true`（右下小字rec置信度低于0.45，所以走反推）；1280×720 四家点数仍全对，但本场极小字漏“0”，系统**安全回退 invalid_or_missing_honba**，没有给错值。记录：`ocr_resize_results.json`。
- 对得分区域做遮挡/高斯噪声：第一批10例中9例被拒，1例噪声后仍完整读对全部真值并标记valid（不是错值）；第二批18例全部被拒且没有 valid-but-wrong。记录：`ocr_probe_results.json`、`ocr_noise_results.json`、`stage0_validation_summary.json`。
- 人为遮掉供托计数：两张均由点数缺口反推1根并 `inferred=true`；人为遮掉本场计数：两张均 invalid，回退平场。符合设计。

### 2.4 自动化测试

- 新增 `tests/test_stage0_score_ocr.py`：27个参数化/功能用例，覆盖点数/计数解析、精确守恒、供托反推、负分、缺字段/非法值/非百倍/不守恒拒绝、手改失败→恢复、真实布局的 OCR token 四席位归属。
- `V3_SMOKE_ONNX=riichi_tactical_hud/decision_v3_stage1.onnx pytest -q tests/`：**51 passed, 7 warnings, 23.65s, 0 skipped**（原24 + 新27），日志 `_artifacts/v3_stage0/pytest_stage0_progress.log`。

## 3. DoD 对照与当前缺口

| Gemini M1 DoD | 当前状态 |
|---|---|
| ≥30张真实多样截图，四家点数精确率≥98%、本场/供托≥95% | **未达证据量**：本机只有两张含完整中央点数盘+计数区的原图；其余旧图是回放/局部界面，不能充当标注样本。两图逐字段正确但 n=2，本场均为0、供托均为1，不能计算可信泛化准确率。 |
| 遮挡/噪声零脏数据进入V3 | 已做小型扰动集：无 valid-but-wrong；缺分/缺本场/不守恒均回退，允许的供托反推守恒成立。只对现有两类盘面与有限扰动，不等于任意噪声证明。 |
| 原24测试+新增Stage0测试 | 已做：51 passed /0 skipped。 |
| 实机手改点数后score_valid与报告反映 | 已做：合法启用→非法回退→恢复的实机截图与HUD `report.json` 均核验。 |

**当前不能宣布 M1 完整验收。** 已确认的是正向功能与安全回退在现有小样本上成立。要关闭M1，仍需更多含不同本场/供托、南4大分差、负分、不同分辨率/窗口/皮肤的真实截图；特别是本场非0与供托非0/非1从未真实观测，当前不能外推准确率。当前默认严格：任何未通过上述字段/守恒的盘面 `score_valid=false` 回退平场，不阻止后续开发。

## 4. 下一步

1. 继续收集/补录真实雀魂16:9盘面（本场/供托/胜负后大分差优先），达到覆盖后关闭M1；若任意皮肤的计数识别不达标，再换局部模板或专门数字分类器。
2. 按 Gemini 路线进入 **M2：60k–80k 半庄 + 天凤/雀魂多源 + 完整 Oracle Guiding Stage1**。不得把当前15k条件包或Stage0的输入接通当成最终棋力；M2 需先做数据源可用性/去重/防泄漏与1A/1B蒸馏脚本，再开新训练会话。
3. M2 后再做 Stage2 IQL（先补轨迹索引、s′、终局复合回报与镜像牌山基准），最后才评估 Stage3 PPO。
