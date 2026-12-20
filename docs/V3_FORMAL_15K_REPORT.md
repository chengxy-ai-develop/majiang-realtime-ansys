# V3 Stage 1 正式 15,000 场训练、回退复训与验收报告

- 日期：2026-12-20（Asia/Shanghai；训练/评估收尾约 10:57，Gemini 最终处置与 HUD 条件发布落地约 15:45）
- 环境：Google Colab Pro，T4 High-RAM，PyTorch `2.14.1+cu130`，CUDA 可用，AMP=True，8 vCPU，约 51 GB RAM
- 代码：`feat/decision-v3` @ `b1eaa01`（未修改训练、评估、导出或 HUD 代码；只在临时目录准备了从 frozen 权重初始化新优化器的 seed 脚本）
- 数据：Tenhou Houou 15,000 场正式 V3 分片；权重初始化 `best_river_reader_static_v2.pt`

## 0. 验收结论（先看）

**严格数值验收结论：最终候选按公开门槛仍为 near-pass，不宣布“无保留全面达标”。后续 Gemini 已在独立桌面会话中直接裁决：接受该低 LR 候选作为「Stage 1 条件发布版（Conditional Release）」，立即完成本地 HUD 落地与回归，不再重开 T4。该处置不改变数值差，也不把“条件发布”改写为“全部门槛通过”。**

> 裁决原文与完整理由：`docs/V3_15K_DECISION_MEMO.md`。落地/测试/真实截图证据：`docs/V3_15K_HUD_RELEASE_REPORT.md`。HUD 回归已通过，Stage 1 条件发布版已部署为本机自动加载的 `decision_v3_stage1.onnx`；旧归档、首轮对照与 frozen 回滚点全部保留。

- **工程数值项：通过；新候选 HUD 落地回归也已完成。** 所有全量 test 的 `illegal_rate=0`；最终低 LR 候选 ONNX 最大误差 `2.2888e-5 < 1e-4`，CPU Batch=1 `15.98 ms < 20 ms`。裁决前未擅自推广候选；Gemini 裁决后已复制新 ONNX 到 HUD（部署前后 SHA-256 精确一致），实机确认 `YOLO:CPU | Risk:V3-CPU` 自动加载，两张真实 1920×1080 雀魂截图、点击改牌重算、MiniHudBar、JSON 均通过；修复实机发现的快照 set 序列化缺陷后全量测试 **24 passed / 0 skipped**。
- **策略硬门槛：低 LR 候选通过。** Top-1 `71.6763% >= 69.93%`，对手立直 Top-1 `68.1412% >= 67.91%`，赤 5 Top-1 `54.4987% >= 52.0%`。
- **读牌河：只差极小但明确的数值缺口。** 候选 AUC `0.96316882 > V2 基线 0.96314026`，wait Top-5 `59.1670%`，相对 V2 `-0.1564 pp`；但豁免条款允许的最大回退是 `0.15 pp`，**仍超出 0.006414 pp（约 19.1 / 297,928 个 wait 命中）**，且绝对目标 `>=60%` 未达。因此不能把“条件通过”写成已达标。
- **最终状态：** `ckpt_v3_15k_lowlr` 经 Gemini 独立评审成为 **Stage 1 条件发布版**（比首轮 15k 高 LR 解冻策略少 0.3452 pp，但 wait Top-5 +0.5092 pp、AUC +0.0001905）。选它的依据包括工程/策略裕量、AUC 与 wait Top-3 反超、0.006414 pp 约 0.07 个独立样本标准误，以及继续压低 opp LR 可能击穿仅余 +0.2312 pp 的对手立直门槛。禁止把它写成无保留全面通过；应始终保留“条件发布”限定与 0.006414 pp 事实。frozen 仍是读牌河安全回滚归档，但策略不达门槛，未作为发布版。

## 1. 数据与权重恢复

- `temp.sh` 原始归档用 **POST** 下载成功（HTTP 200，约 52.7 s）：
  - 文件大小：`817,305,570 bytes`
  - SHA-256：`1b30d00e09dbdbc39e6da9df2eb09fe48554b59e9c4a100fc1053c7b516c2537`
  - ZIP 完整性：77 entries，`testzip()=None`；解压后 75 个 `.npz`，总计约 0.885 GB
- `meta_v3.json` 逐项校验：
  - `games_processed=15000`，`total_samples=7192763`
  - train `5,773,560`（59 片，710,227,498 bytes）
  - val `706,832`（8 片，86,942,227 bytes）
  - test `712,371`（8 片，87,651,548 bytes）
- V2 权重上传后校验：`20,652,375 bytes`，SHA-256 `423be30f63c77c7931f459ac17e77c53f713906f62546d98d6d14f0a3ca67091`，checkpoint 含 `model/val_res/epoch`。

## 2. 计划内训练：Phase 1A + Phase 1B

### 2.1 Phase 1A（Epoch 1，冻结 `opp_encoder`）

严格使用方案命令：`epochs=1`、`freeze-opp-epochs=1`、batch 512、grad_accum 2、`lr=1e-3`、`opp-lr-scale=0.02`、`w-tenpai=1.0`、`w-wait=2.0`、`score-dropout=0.15`、`val-max-samples=150000`、`save/log-every-shards=5`、`skip-test`、seed 42。

- 日志确认：`cuda | AMP=True`，`已热加载 V2 编码器权重 ... missing=0`，`opp_frozen=True | trainable=5.61M`。
- 共 5,659 优化步，`train_total_minutes=37.63`；最后一片训练均值：loss 1.4813（p=0.8692，t=0.1483，w=0.2229，s=0.0603）。
- 验证（150,000）：
  - `val_loss=1.4201014184`，Top-1 `69.9080%`，Top-3 `94.2680%`
  - `tenpai_auc=0.9633528678`，wait Top-3 `43.3571%`，wait Top-5 `58.9836%`
  - 赤 5 Top-1 `50.3546%`，对手立直 Top-1 `61.8358%`，`illegal=0`
- 结束即备份并 `cmp` 逐字节校验：
  - `best_ep1_frozen.pt` = Epoch 1 `best_v3_stage1.pt` 的副本，`43,155,706 bytes`
  - `summary_ep1_frozen.json` = 当时摘要副本，993 bytes

### 2.2 Phase 1B（Epoch 2，lr×0.02 解冻）

使用方案 `--resume` 命令，参数与 Phase 1A 相同，仅 `epochs=2` 并加 `--resume`。日志确认：

- `已恢复断点: epoch=1, next_shard=0, step=5659, best_val=1.42010`
- `opp_frozen=False | trainable=10.76M`
- 6,145 → 11,318 步，Epoch 2 用时 `74.25 min`（`train_total_minutes`）。
- 训练曲线检查：p 从冻结末 0.8692 降至 0.7633，t 稳定在 0.1476–0.1483，w 从 0.2229 缓升至 0.2247（没有计划警示的 >+0.015 抬升，也无 NaN/OOM）。
- 验证：`val_loss=1.3615974027`，Top-1 `72.1260%`，Top-3 `95.5413%`，赤 5 `58.3924%`，对手立直 `69.9462%`，`illegal=0`，AUC `0.9633222883`，wait Top-3 `43.0633%`，wait Top-5 `58.5849%`。

## 3. 最终候选为何不是首轮 Ep2：全量 test 决策

同一全量 test：**712,371 样本**；wait 非振听子集 **297,928**，赤 5 样本 **4,079**，对手立直样本 **126,750**，自家听牌附近 **298,950**。以下对比严格使用同一 test。

| 指标 | V2 同测试基线 | Frozen Ep1 | 首轮 Ep2（lr×0.02） | 低 LR 重试候选（lr×0.005） |
|---|---:|---:|---:|---:|
| Top-1 切牌 | — | 69.6384% | **72.0215%** | 71.6763% |
| Top-3 切牌 | — | 94.0761% | **95.4607%** | 95.2109% |
| 赤 5 Top-1 | — | 48.2226% | **55.2341%** | 54.4987% |
| 对手立直 Top-1 | — | 61.4588% | **69.7389%** | 68.1412% |
| 自家听牌附近 Top-1 | — | 76.6553% | **78.5720%** | 78.3586% |
| 听牌 AUC（全量） | 0.9631402645 | 0.9631405587 | 0.9629783084 | **0.9631688238** |
| 待牌 Top-3（n=297,928） | 43.3914% | 43.3957% | 42.9376% | **43.4024%** |
| 待牌 Top-5（n=297,928） | **59.3234%** | 59.3268% | 58.6578% | 59.1670% |
| illegal rate | — | 0 | 0 | 0 |

配对差值：

| 相对同测试 V2 基线 | Frozen Ep1 | 首轮 Ep2 | 低 LR 候选 |
|---|---:|---:|---:|
| AUC 差 | +0.000000294 | −0.000161956 | **+0.000028559** |
| wait Top-3 差 | +0.00436 pp | −0.45380 pp | **+0.01108 pp** |
| wait Top-5 差 | +0.00336 pp | −0.66560 pp | **−0.15641 pp** |

### 3.1 决策树路径

1. 首轮 Ep2 策略硬门槛全过，但 `wait_top5 < V2−0.50 pp`（−0.6656 pp），触发**分支 B**；AUC 实际只 −0.000162，说明回退主要在 Top-5 排序而非整体 AUC。
2. 检查 frozen：Top-1 69.6384% 未达 69.93%，对手立直接近 61.46% 显著弱于 Ep2，因此不能把 frozen 当作满足全部策略门槛的正式版。
3. 按分支 B 的低 LR 方案，用 frozen 初始化**新目录**、新 AdamW、`opp_lr_scale=0.005`（opp lr=5e-6）、`w_tenpai=1.5`、`w_wait=3.0`，其余沿用推荐配置，执行 1 个 Epoch 的极保守解冻。

## 4. 分支 B 低 LR 重试

- 新目录 `/content/ckpt_v3_15k_lowlr`；未沿用 Phase 1B 的旧优化器/动量。seed 脚本加载 `best_ep1_frozen.pt` 的 `model` 权重，重建 AdamW，验证 `state_entries=0`、两组 lr=`[0.001, 5e-6]`、weight_decay=`[0.01, 0.01]`，还验证了重载后的 epoch=1、next_shard=0、step=5659。
- **重要实现细节/瑕疵：** seed 时沿用了旧目标下的 `best_val_loss=1.4201014`。新目标权重改变后 `val_loss` 绝对值不可跨配置比较；本轮实际 `val_loss=1.6670568742` 反而大于 seed 的旧数，因此训练脚本没有写出新的 `best_v3_stage1.pt`，只正常写出最终 `last_v3_stage1.pt`（含最终模型与优化器）。评估/导出使用该最终 last 权重；归档中的 `best_v3_stage1_lowlr.pt` / `best_v3_stage1.pt` 是它的事后别名，不是脚本自动挑选的 best。原始 `summary` 的 `best_val_loss` 字段仍是 seed 旧值，真实 Epoch 2 验证数在 `history[0].val`。最终选型没有依赖该加权 val_loss，而用同测试全量指标。该问题已在报告披露，不修正/隐瞒原始摘要。
- 共新增 5,659 步（global_step 5659 → 11318），`train_total_minutes=73.89`（历史 epoch 73.881）。
- 训练稳定：p 0.8098 → 0.7754，t 0.1477–0.1483，w 0.2226 → 0.2236，s≈0.0592；无 NaN/OOM。
- 验证（150,000）：`val_loss=1.6670568742`（新权重目标），Top-1 `71.9160%`，Top-3 `95.3473%`，赤 5 `56.8558%`，对手立直 `68.5769%`，`illegal=0`，AUC `0.9634014379`，wait Top-3 `43.4927%`，wait Top-5 `58.8787%`。

全量 test 的 loss 细项（仅作记录）：

| 指标 | Frozen | 首轮 Ep2 | 低 LR 候选 |
|---|---:|---:|---:|
| total loss | 1.1319598305 | 1.0664368941 | 1.0752345106 |
| policy CE | 0.8160352584 | 0.7482775135 | 0.7586013344 |
| tenpai BCE | 0.1484718364 | 0.1485494619 | 0.1481267446 |
| wait BCE | 0.2237363222 | 0.2259862118 | 0.2246610364 |
| score Huber | 0.0598411120 | 0.0596614575 | 0.0596958926 |

## 5. 逐条验收

### 5.1 最终候选低 LR（全量 test + ONNX）

| 门槛 | 门槛值 | 实测 | 判定 |
|---|---:|---:|---|
| illegal rate | =0 | 0.0 | 通过 |
| ONNX B1/B3 全部 7 输出最大误差 | <1e-4 | 2.288818e-5 | 通过 |
| CPU Batch=1 延迟 | <20 ms | 15.98 ms | 通过 |
| Top-1 | ≥69.93% | 71.6763% | 通过（+1.7463 pp） |
| 对手立直 Top-1 | ≥67.91% | 68.1412% | 通过（+0.2312 pp） |
| 赤 5 Top-1 | ≥52.0% | 54.4987% | 通过（+2.4987 pp） |
| 绝对读牌河目标 wait Top-5 | ≥60.0% | 59.1670% | 未达（−0.8330 pp） |
| 目标：相对 V2 −0.20 pp 以内 | ≥59.1234% | 59.1670% | 数值通过 |
| 目标/豁免：AUC 不低于 V2−0.0003 | ≥0.9628403 | 0.9631688 | 通过 |
| **豁免相对门槛：wait Top-5 ≥ V2−0.15 pp** | **≥59.17339%** | **59.16698%** | **未通过，差 0.006414 pp** |

V2 自身 `59.3234% <60%`，所以触发同测试基线豁免的**前提成立**；AUC 裕量也充足；唯一卡点是豁免的 wait Top-5 相对下限。按公开阈值严格比较，应标记为 **near-pass / 未正式通过验收**，不能使用“全面达标”或“已正式验收”的措辞。

### 5.2 对照的工程验收

首轮 Ep2 ONNX（仅作策略优先对照，未被选为最终候选）：41.452 MiB，B1/B3 最大误差 `1.9073e-5`（B3 aux_tenpai），CPU B1 `11.51 ms`，数值验收通过。最终低 LR ONNX：41.452 MiB，B1 最大误差 `aux_tenpai=2.2888e-5`，B3 最大误差 `aux_tenpai=2.0981e-5`，整体最大 `2.2888e-5`，CPU B1 `15.98 ms`。裁决前未把候选擅自推广；Gemini 裁决后已完成新低 LR ONNX 的 HUD 自动识别/界面回归，并修复/补测实机发现的快照 JSON `set` 序列化问题；详见 `docs/V3_15K_HUD_RELEASE_REPORT.md`。

### 5.3 回滚/双轨建议

- **低 LR 候选（Gemini 裁决接受为 Stage 1 条件发布版，已落 HUD）**：在策略全部通过的前提下只比严格 wait 豁免线少 0.006414 pp，AUC 与 wait Top-3 已反超 V2，作为继续开发和后续阶段的主底座；不要把它描述为已全部过线。实际 HUD 证据见 `docs/V3_15K_HUD_RELEASE_REPORT.md`。
- **Frozen Ep1（读牌河安全回滚）**：读牌河与 V2 几乎逐位一致（AUC +2.94e-7，wait Top-5 +0.00336 pp），但策略 Top-1 差 0.2916 pp、对手立直 Top-1 差约 8.28 pp，不满足策略硬门槛；如选择它，必须按“策略未达标/阶段回滚”记录，而不是正式通过。
- **首轮 Ep2（策略优先对照）**：Top-1 72.0215% 最高，但 wait Top-5 相对 V2 回退 0.6656 pp，被明确回退。

## 6. 本地产物与校验

大产物均通过 Colab `/content` 打包下载到 `_artifacts/v3_15k/`（另在本地从最终 checkpoint 派生一个 model-only 副本），全部未提交到 git。

- 最终低 LR 归档：`_artifacts/v3_15k/lowlr/v3_15k_selected_lowlr_artifacts.zip`（148,050,287 bytes，SHA-256 `213e82c758854b2e3ffc7b93fcffa584afb997ba256bc37ce7c79037efa9e5bf`），`testzip()=None`。
- 解压后：
  - `best_v3_stage1.pt`：129,223,557 bytes，完整训练最后权重+优化器，SHA-256 `8a19c387b6549a03bb295d3915fa02d18190bad603d1501297d8e1197ceac31d`
  - `best_v3_stage1_model_only.pt`：43,154,427 bytes，仅 `model` 的本地派生副本，逐 tensor 等于上面 checkpoint 的 `model`，SHA-256 `80aa546139a05ba6567f4deef85a9971aef3129dae187a80c5bf6a5c81193b28`
  - `decision_v3_stage1.onnx`：43,465,965 bytes，SHA-256 `dafa317788437f130634ff7690f56599b67f32fe57e9866aaf585e4e31ea69e1`
  - `test_eval_v3_15k_lowlr_best.json`、`onnx_parity_lowlr.json`、`train_summary_v3_stage1.json`、`summary_ep2_lowlr_final.json`、`phase1c_lowlr_console.log`、`eval_lowlr_pipeline.log`、`seed_lowlr.py`
- 首轮 A/B 对照与 frozen 回滚归档：`_artifacts/v3_15k/stage_ab/v3_15k_stageAB_artifacts.zip`，119,980,320 bytes，SHA-256 `a6d822c6610eb2061e8579a3d8fdb576fa26abc707648c03a2370d142cf782e9`，`testzip()=None`；解压到 `stage_ab/artifacts/`，包括：
  - 首轮 Ep2 `best_v3_stage1.pt`：43,155,706 bytes，SHA-256 `8981bb2a638a76c795bd53da059c202b3ea1240d5e7088237567e6c035868a89`；Ep2 `decision_v3_stage1.onnx`：43,465,965 bytes，SHA-256 `6b7d48ad9041222ceb790b1048450bbf5ab83d68216023d6fe29e79fb121421c`。
  - `best_ep1_frozen.pt`：43,155,706 bytes，SHA-256 `97abe8a59478b2a1da8efb07ce16c78eeb13f86be461ef7a4e1cdde290fa4047`；`summary_ep1_frozen.json`、Ep2 两份 summary、`test_eval` best/frozen、`v2_baseline_15k_test.json`、`onnx_parity_15k.json`、两份训练日志与评估日志、`meta_v3.json`、`progress.json`。
- 小型报告包已先下载并校验解压（`stage_ab/reports/`、`lowlr/reports/`）。
- 原始 15k 分片归档已完整下载到 `_artifacts/v3_15k/v3_formal15k_shards.zip`：本地 `817,305,570 bytes`、SHA-256 `1b30d00e09dbdbc39e6da9df2eb09fe48554b59e9c4a100fc1053c7b516c2537` **精确匹配原归档**，77 个 ZIP 条目、`testzip()=None`。
- Runtime 清理证据截图：`_artifacts/v3_15k/evidence/runtime_deleted_no_active_sessions.webp`（Active sessions: **No active sessions**）与 `runtime_disconnected_ready_reconnect.webp`（顶部 Reconnect，终端 `[disconnected]`）。
- 裁决后本地 HUD 落地（gitignored）：`riichi_tactical_hud/decision_v3_stage1.onnx` 43,465,965 bytes，SHA-256 与上面低 LR 源文件完全一致；另用官方脚本补齐本地 YOLO 与 V2 对照权重。实机回归与修复证据在 `_artifacts/v3_15k/hud_regression/`，全量测试 23→24 passed（加入快照序列化回归后，0 skipped）。没有重开 Colab/T4，没有新训练。

> 本地文件校验和已全部通过；原始临时托管链接仅作来源记录，过期/失效不影响已下载的本地归档。

## 7. 运行事故与恢复记录（对后续执行重要）

1. 显示器在训练期间自动息屏后，Windows 会话**未锁定**（`sessionLocked=false`），但 CUA 画面和 Chrome 新页面出现停滞/白屏，一度误判成前端卡死。Chrome 重载后仍白；用无害鼠标微动唤醒显示器后页面正常渲染。随后启动临时保持显示/系统唤醒的后台任务，长任务期间不再息屏。
2. 息屏前保存未落盘的 Notebook 单元在浏览器重载后消失，但 Colab 服务端训练进程未受影响；通过 Colab 终端直接 `tail` `/content/v3_15k_logs/*.log` 继续监控。Phase 1A 的 `37.63 min`、Phase 1B 的 `74.25 min` 均完整结束。
3. 每次长训练都保留落盘控制台日志；背景进程 `nohup` 启动，`best_ep1_frozen.pt` 在任何解冻前已备份且逐字节校验。Phase 1B/低 LR 的 loss 监控见报告各节与原始日志。
4. 大归档 `temp.sh` 上传曾返回瞬时 HTTP 500；重试后成功。报告小包先下载；权重/ONNX 最终归档完整下载且 ZIP/哈希验证通过后，才执行 **Runtime → Disconnect and delete runtime**。删除确认后顶部变 Reconnect、终端显示 `[disconnected]`；菜单里 Disconnect and delete runtime 已灰，Manage sessions 打开显示 **No active sessions**。之后已停止临时保持唤醒后台任务，T4 释放。

## 8. 交付判定与后续

- 本轮最终交付：完整训练/评估/归档证据链、frozen 回滚点、首轮 A/B 对照、Gemini 独立裁决备忘录、低 LR 条件发布 checkpoint/ONNX、全量指标与 parity 报告、新模型 HUD 自动加载与真实截图回归、缺陷修复及其测试。
- **不应宣称**“15k 所有门槛全面达标”。准确状态是：**严格数值验收为 near-pass（wait Top-5 豁免线差 0.006414 pp）；Gemini 独立评审接受为 Stage 1 条件发布版；HUD 落地与回归已通过，可在此限定下进入后续阶段。**
- 后续不重开本轮 T4，不继续追逐单一 test 阈值。按裁决转入 **Stage 0 点数/本场/供托 OCR** 或 **Stage 2 IQL**；下一轮若跨目标 re-seed，统一把 `best_val_loss` 设为 `float('inf')`。保留 frozen 作为读牌河回滚归档，不得删除任何已有低 LR/首轮/frozen/分片产物。
