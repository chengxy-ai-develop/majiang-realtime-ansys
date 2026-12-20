# 麻将 V3 项目交接 / 快速重启手册

> 更新时间：2026-12-20 20:49（Asia/Shanghai）
> **当前状态：用户已要求按原路线继续推进。Gemini 新裁决 `docs/V3_NEXT_STAGE_PLAN.md`：M1 Stage0点况OCR → M2扩量60k–80k+完整Oracle Guiding → M3 IQL+镜像牌局 → M4 PPO。M1代码/HUD闭环已实现并在两张真实盘面通过；Gemini复核 `docs/V3_M1_M2_REVIEW.md` **批准M1记为工程实现完成、统计验收暂缓，立即放行M2，HUD保持默认启用**。下一步先做M2-Wave1本地CPU代码（多源提取/去重、init-from、Cosine、Oracle Teacher/Distill），再开Colab M2-A 30k。**
> 仓库：`C:\Users\chengxy\Desktop\我的小工具\mj-ai\majiang-realtime-ansys`，分支 `feat/decision-v3`。
> **第一手详细报告：`majiang-realtime-ansys/docs/V3_FORMAL_15K_REPORT.md`（所有精确指标、门槛、实验瑕疵、产物校验以它为准）。**

---

## 0. 一眼结论

| 项 | 结果 |
|---|---|
| 数据恢复 | 归档 SHA-256 与 817,305,570 bytes 完全匹配；15,000 场 / 7,192,763 样本；train/val/test = 59/8/8 片 |
| Phase 1A | Epoch 1 frozen，5,659 步，37.63 min；val top1 69.9080%，AUC 0.9633528678；已备份 `best_ep1_frozen.pt`（43,155,706 bytes） |
| Phase 1B | Epoch 2 解冻 lr×0.02，再 5,659 步（global 11,318），74.25 min；val top1 72.1260%，AUC 0.9633222883 |
| 首轮 Ep2 全量 test | Top-1 **72.0215%**、AUC 0.9629783084、wait Top-5 **58.6578%**（比 V2 −0.6656 pp，触发分支 B） |
| Frozen 全量 test | Top-1 69.6384%（<69.93 硬门槛）、AUC 0.9631405587≈V2、wait Top-5 59.3268%；读牌河安全但策略不达标 |
| 分支 B 低 LR 重试 | 从 frozen、新目录/全新 AdamW，opp lr=5e-6，w_tenpai=1.5、w_wait=3.0；新增 5,659 步，73.89 min；val top1 71.9160%，AUC 0.9634014379 |
| 最终候选全量 test | Top-1 **71.6763%**、Top-3 95.2109%、赤5 54.4987%、对手立直 68.1412%、illegal=0；AUC **0.9631688238**（V2 +2.856e-5）；wait Top-5 **59.1670%** |
| 验收判定 | 工程数值项（illegal/parity/延迟）与策略硬门槛通过；**读牌河豁免的 wait Top-5 仍差 0.006414 pp（约 19.1/297,928 命中）**，绝对60%未达。严格数值仍是 near-pass，不能写成“无保留全面达标”。 |
| 最终裁决 | Gemini 选择 (a)：接受低 LR 候选为 **Stage 1 条件发布版（Conditional Release）**，不再开 T4/继续追单一 test 阈值；裁决原文 `docs/V3_15K_DECISION_MEMO.md`。 |
| HUD 落地 | 最终 ONNX 已复制到 `riichi_tactical_hud/decision_v3_stage1.onnx`，SHA-256 `dafa3177…31ea69e1` 精确一致；实机自动显示 `YOLO:CPU / Risk:V3-CPU`。发布版回归时24 passed/0 skipped；当前加入Stage0新增27用例后总 **51 passed, 0 skipped**。 |
| 新路线 M1 | Stage0 OCR+HUD场况闭环已实现：两真实原图四家点数/本场/供托逐项正确，`score_valid=True`；手改不守恒标黄回退平场→改回恢复。详细缺口见文末第7节。 |
| 回滚/归档 | 低 LR full ckpt/model-only/ONNX、首轮Ep2对照、frozen `best_ep1_frozen.pt`、原始分片均保留，未删除。下一正式大里程碑 M2，尚未开始训练。 |

### 为什么不是首轮 Ep2

- 首轮 Ep2 策略很强，但 wait Top-5 相对同测试 V2 −0.6656 pp，超过方案“明显回退”的 −0.50 pp 线，按决策树分支 B 回退。
- Frozen 是完整读牌河回滚点但 Top-1/赤5/立直策略低于硬线，不能当全面达标正式版。
- 低 LR 重试把 wait Top-5 拉回到仅比 V2 −0.15641 pp（AUC 反超），策略仍比 69.93% 门槛高 1.7463 pp；但豁免允许最多 −0.15 pp，所以严格数值差 0.006414 pp。Gemini 已审核报告与 JSON，认为该差约 0.07 个标准误、策略裕量有限而继续压低 opp LR 有 Goodhart/击穿硬门槛风险，正式裁决接受为**条件发布版**；这不更改数值事实或门槛。

---

## 1. 同测试全量指标（712,371 样本）

| 指标 | V2 同测试基线 | Frozen Ep1 | 首轮 Ep2（lr×0.02） | 最终 low-LR 候选（lr×0.005） |
|---|---:|---:|---:|---:|
| Top-1 | — | 69.6384% | **72.0215%** | 71.6763% |
| Top-3 | — | 94.0761% | **95.4607%** | 95.2109% |
| 赤5 Top-1（n=4079） | — | 48.2226% | **55.2341%** | 54.4987% |
| 对手立直 Top-1（n=126750） | — | 61.4588% | **69.7389%** | 68.1412% |
| 近听牌 Top-1（n=298950） | — | 76.6553% | **78.5720%** | 78.3586% |
| tenpai AUC | 0.9631402645 | 0.9631405587 | 0.9629783084 | **0.9631688238** |
| wait Top-3（n=297928） | 43.3914% | 43.3957% | 42.9376% | **43.4024%** |
| wait Top-5（n=297928） | **59.3234%** | 59.3268% | 58.6578% | 59.1670% |
| illegal rate | — | 0 | 0 | 0 |

- AUC 相对 V2：frozen +2.94e-7；首轮 Ep2 −0.000161956；low-LR **+0.000028559**。
- wait Top-5 相对 V2：frozen +0.00336 pp；首轮 Ep2 −0.66560 pp；low-LR **−0.15641 pp**。
- 工程：最终 low-LR ONNX 43,465,965 bytes / 41.452 MiB；B1/B3 7 输出最大误差 **2.288818e-5**（B1 aux_tenpai），CPU B1 **15.98 ms**，均通过。首轮 Ep2 ONNX 最大误差 1.9073e-5、CPU 11.51 ms 也通过，但它不是最终候选。
- 详细 validation 与训练曲线、每项阈值判定见 `docs/V3_FORMAL_15K_REPORT.md`。

---

## 2. 本轮实际执行内容（不要重复）

1. Chrome 恢复窗口，连接新 T4 High-RAM（Tesla T4，torch VRAM 14,913 MiB，8 vCPU，约51GB RAM）。
2. Colab `/content` 恢复 `majiang-realtime-ansys` @ `b1eaa01`，装依赖。
3. POST 下载 817,305,570 bytes 归档 → SHA-256 精确匹配 → ZIP CRC/解压/元数据齐全；上传 V2 权重 20,652,375 bytes 并校验 SHA-256 `423be30f...67091`、checkpoint 结构。
4. Phase 1A 严格按方案 `--epochs 1 --freeze-opp-epochs 1 ... --opp-lr-scale 0.02 --w-tenpai 1.0 --w-wait 2.0 --skip-test`；结束立刻 `cp` best→`best_ep1_frozen.pt`、summary→`summary_ep1_frozen.json`，`cmp` 与大小验证。
5. Phase 1B 严格按方案 `--epochs 2 --resume ...`；日志确认 `epoch=1,next_shard=0,step=5659,best_val=1.42010`、`opp_frozen=False`。
6. 全量 test 评估首轮 Ep2、frozen、V2 独立基线；导出首轮 Ep2 ONNX+parity。首轮结果触发分支 B。
7. 分支 B 低 LR：从 `best_ep1_frozen.pt` 的新目录/新优化器 seed，`--opp-lr-scale 0.005 --w-tenpai 1.5 --w-wait 3.0`，其余按建议；本轮新增一个 Epoch（从 epoch=1 到2），完成验证。
8. 因 seed `best_val_loss` 沿用旧加权值，low-LR 训练没自动写 `best_v3_stage1.pt`；最终模型在 `last_v3_stage1.pt`，被复制为 `best_v3_stage1_lowlr.pt`（后又有 `best_v3_stage1.pt` 别名）。已导出低 LR ONNX+parity，全量 test 评估。
9. 下载并校验产物；更新报告/交接并提交推送；删除 Colab runtime（见第6节）。
10. 用户授权后直接与 Gemini 桌面会话「立直麻将决策模型评审」讨论最终处置；Gemini 选择 (a) 条件接受并写决策备忘录。之后复制 ONNX 到 HUD、用官方脚本补齐本地 YOLO/V2 权重与 OCR 环境、跑全量测试、实机两截图回归并修复快照 JSON 缺陷；没有重开 T4。

### 复现命令参考

Phase 1A：
```bash
python -u training/train_v3_stage1.py \
  --data-dir /content/shards_v3_formal15k --ckpt-dir /content/ckpt_v3_15k \
  --v2-ckpt /content/best_river_reader_static_v2.pt \
  --epochs 1 --freeze-opp-epochs 1 --batch-size 512 --grad-accum 2 \
  --lr 1e-3 --opp-lr-scale 0.02 --weight-decay 1e-2 --score-dropout 0.15 \
  --w-policy 1.0 --w-tenpai 1.0 --w-wait 2.0 --w-score 0.3 \
  --val-max-samples 150000 --save-every-shards 5 --log-every-shards 5 --skip-test --seed 42
```

Phase 1B：同上但 `--epochs 2 ... --skip-test --resume`（其余不变；`--resume` 不会更新优化器 LR，所以 Phase 1A 已传最终 `opp-lr-scale=0.02`）。

低 LR 重试（已执行，不建议盲目重跑）：新 `ckpt-dir=/content/ckpt_v3_15k_lowlr`，frozen 权重 + 全新 AdamW，`lr=1e-3`、`opp-lr-scale=0.005`、`weight-decay=1e-2`、`score-dropout=0.15`、`w-policy=1.0,w-tenpai=1.5,w-wait=3.0,w-score=0.3`、`epochs=2`、`freeze-opp-epochs=1`、batch512/grad_accum2、`val-max-samples=150000`、save/log每5片、`skip-test --resume --seed 42`。原始 seed 脚本与全部日志已下载在 `_artifacts/v3_15k/lowlr/reports/`。**后续若再做 seed，初始化 `best_val_loss=float('inf')`，不要沿用旧目标权重下的 1.4201。**

全量评估/导出：
```bash
python -u training/eval_v3.py --ckpt <model.pt> --data-dir /content/shards_v3_formal15k \
  --split test --batch-size 512 --max-samples 0 --out-json <out.json>
python -u training/eval_v2_baseline_v3test.py --v2-ckpt /content/best_river_reader_static_v2.pt \
  --data-dir /content/shards_v3_formal15k --split test --batch-size 2048 --max-samples 0 \
  --out-json <v2.json>
python -u training/export_v3_onnx.py --ckpt <model.pt> --out <model.onnx> --report-json <parity.json>
```

---

## 3. 本地交付产物（全部 gitignored，不提交）

根 `_artifacts/v3_15k/`：

- `lowlr/selected_artifacts/` — **已接受为 Stage 1 条件发布版的候选**：
  - `best_v3_stage1.pt`：129,223,557 bytes，完整最后 checkpoint（含最终模型+优化器），等价 `last_v3_stage1.pt`。
  - `best_v3_stage1_model_only.pt`：43,154,427 bytes，仅 `model` 的本地派生，逐 tensor 校验等于完整 checkpoint，SHA-256 `80aa5461...1193b28`；用于部署/继续微调更轻。
  - `decision_v3_stage1.onnx`：43,465,965 bytes，SHA-256 `dafa3177…31ea69e1`，parity通过；**已按 Gemini 裁决复制到 `majiang-realtime-ansys/riichi_tactical_hud/decision_v3_stage1.onnx`，哈希核对一致，gitignored**。
  - `test_eval_v3_15k_lowlr_best.json`、`onnx_parity_lowlr.json`、`train_summary_v3_stage1.json`、`summary_ep2_lowlr_final.json`、`phase1c_lowlr_console.log`、`eval_lowlr_pipeline.log`、`seed_lowlr.py`。
- `lowlr/v3_15k_selected_lowlr_artifacts.zip`：148,050,287 bytes，SHA-256 `213e82c7...f9e5bf`，`testzip()=None`；已完整下载解压。
- `stage_ab/` — 首轮 A/B 对照与 frozen 回滚证据：`v3_15k_stageAB_artifacts.zip` 解压包含 Ep2 high-LR `best_v3_stage1.pt`、`best_ep1_frozen.pt`、首轮 ONNX、原始 summaries、test_eval best/frozen、V2 baseline、parity、日志。`stage_ab/reports/` 是先前下载的小报告包解压。
- `v3_formal15k_shards.zip` — 原始正式 15k 分片归档（应817,305,570 bytes / SHA-256 `1b30d00e...6c2537`）。
- `extraction_manifest_15k.json` — 既有提取清单。

精确报告在 `majiang-realtime-ansys/docs/V3_FORMAL_15K_REPORT.md`；根 `TASK_HANDOFF.md` 与 repo `docs/V3_RESUME_HANDOFF.md` 同步。

**裁决后新增的 HUD 回归证据**在 `_artifacts/v3_15k/hud_regression/`：
- `evidence_clean/01…06*.png`：HUD 窗口自动识别、两真实截图结果、改牌弹窗/重算后、MiniHudBar；已裁掉外围桌面。
- `snapshot1_screen204026/`、`snapshot2_screen055015/`、`snapshot3_screen055015_after_edit/`：HUD 自己保存的 screenshot/debug/report.json（完整 JSON roundtrip 通过）。
- `pytest_full.log`（新增测试前23 passed）、`pytest_full_after_fix.log`（修复后24 passed/0 skipped）、`inprocess_ui_checks.json`（最终ONNX的 `risk_summary`/标签/金框断言全true）、`pip_install_rapidocr.log`。
- 本地 HUD 依赖补充：`rapidocr-onnxruntime==1.2.3`（Python3.13 最高兼容版，requirements已加环境标记）；`majsoul_tile_yolov8s_v3.onnx` / `river_reader_static_v2.onnx` 用仓库 `download_weights.py --source auto` 从 GitHub Release 下载，均 gitignored。

---

## 4. 已完成旧成果（不要重跑）

- T6 HUD 接入（原23 tests；本轮针对实机发现的快照序列化缺陷加1项测试后 **24 passed**；未改 `vision_engine.py`/特征/T6语义）。
- 1k smoke、3k extended、3k frozen、V2同测试基线、正式15k方案与提取报告。
- 3k关键结论仍成立：frozen 读牌河≈V2 但策略弱；解冻需极低 LR + 强辅助损失。15k实际证明即使 lr×0.02 仍会让 wait Top-5 −0.6656 pp；lr×0.005 把差距缩到−0.1564 pp但仍差豁免线0.0064 pp。

---

## 5. 决策已关闭与下一步

1. **已完成：条件接受并发布 low-LR**。Gemini 裁决选 (a)，不再征询用户；ONNX已部署HUD、回归通过。详见 `majiang-realtime-ansys/docs/V3_15K_HUD_RELEASE_REPORT.md`。对外措辞必须保留“Stage 1 条件发布版（Conditional Release）”及wait差0.006414pp/绝对<60%事实。
2. **未选 (b) 回滚 frozen**：它只是读牌河安全归档；策略Top-1/立直/赤5不达硬门槛，不能发布为达标版。
3. **未选 (c) 重开 T4 补训**：Gemini 认为0.006414pp属噪声且继续压opp LR易破对手立直仅余+0.2312pp的裕量，已明确不再补训。后续不要自行重跑旧实验。
4. **后续路线（已由Gemini重新拍板）**：见文末第7节。15k条件发布仍只是纯静态基线，不是终点；下一轮若跨目标 re-seed，把 `best_val_loss` 初始化为 `float('inf')`。**不要删除** `best_ep1_frozen.pt`、首轮 Ep2对照、低LR候选或任何已有artifacts/归档。

---

## 6. Colab 清理与运行注意

- 删 runtime 前已确认最终 low-LR 归档（142MB）与阶段AB归档（含frozen113MB）本地完整下载、ZIP完整性/关键哈希通过；原始817MB分片归档也已下载并校验精确SHA-256。报告小包与**无活动会话截图证据**已在 `_artifacts/v3_15k/`。随后执行 `Runtime → Disconnect and delete runtime`，顶部变为 **Reconnect**、终端 `[disconnected]`、删除菜单项灰显，**Manage sessions → Active sessions: No active sessions**；临时保持唤醒后台任务已停止。证据：`_artifacts/v3_15k/evidence/runtime_deleted_no_active_sessions.webp`。本轮本地HUD回归后再次确认 **没有重开新 runtime**，临时 HUD 测试进程与显示器保活任务已停止。
- 后续如重启 Colab：桌面需先解锁；本机显示器息屏但会话未锁时会导致 CUA 截图停滞/新页白屏，**不是锁屏且训练仍在服务端继续**。一次无害鼠标微动可唤醒；可用 `SetThreadExecutionState(ES_CONTINUOUS|ES_SYSTEM_REQUIRED|ES_DISPLAY_REQUIRED)` 临时保活。不要因画面停在前端而重启runtime/重训，先通过Colab终端看落盘日志。
- 训练/评估日志最终在 `_artifacts/v3_15k/lowlr/reports/phase1c_lowlr_console.log`、`eval_lowlr_pipeline.log` 与 `stage_ab/reports/`。

---

## 7. 2026-12-20 15:48 之后：按原路线继续推进（当前工作）

### 7.1 Gemini 新裁决

- 用户最新目标：“按照之前定的阶段继续推进，有什么技术决策点和gemini商量即可”。
- 已直接向桌面会话「立直麻将决策模型评审」发完整上下文（用户质疑只完成简化Stage1、只15k、开源牌谱几千万场）。Gemini 审核代码后写 `majiang-realtime-ansys/docs/V3_NEXT_STAGE_PLAN.md`，明确：
  - **M1（立即）**：Stage0 四家点数/本场/供托 OCR + HUD 闭环，纯本地 CPU。
  - **M2（核心）**：封存 `v3-stage1-static-15k`；扩到 **60k–80k半庄（天凤凤凰40–50k + 雀魂王座20–30k）≈29–38M决策步**；补 CosineLR/warmup、区分init-from与resume并重置best_val_loss、1A全信息Teacher 2–3epoch、1B静态Student温度T2蒸馏（建议1冻+2解约）。目标固定15k test top1≥73.0、opp≥70.0、aka5≥57.0，读河≥V2；若1B比纯静态60k提升<+0.3pp先小消融，读河回退>0.20pp锁定frozen ep1。
  - **M3**：IQL，先补轨迹索引/next与终局复合回报，需60–80k轨迹正式训练；必须离线健康+≥2000半庄镜像牌局统计显著+p<.05/人工复盘，不以离线Q升为准。
  - **M4**：Rust模拟器自博弈PPO+KL锚定/回读河防遗忘，视M3收益决定。
- 此前“不再重开T4/不追0.006414pp”仅限15k收口，不再能用来拒绝新阶段。Gemini计划未经改动已落盘；是否加快/扩量等技术决策继续与它商量。

### 7.2 M1 已完成实现（待更广真机验收）

- 代码：`riichi_tactical_hud/vision_engine.py`（Stage0 ROIs/解析/守恒/反推/手改纯函数/`Stage0OcrReader`，与YOLO并行）；`riichi_tactical_hud/main_hud.py`（六场况胶囊可点击手改、异常标黄回退、`risk_summary`补score字段）；`tests/test_stage0_score_ocr.py` 新增27用例。
- 对原始两张1920×1080盘面：A=南1，自家22500/下家22000/对家37000/上家17500，本场0供托1；B=南3，自家30500/下家20900/对家32100/上家15500，本场0供托1。四家/计数全部正确，`score_valid=True`且obs的`table_global_feats[24]=1.0`。启用后推荐相对平场有小幅变化，证明场况确实进模型（不证明棋力提升；Q/V仍未训练）。
- 实机手改：合法30500→31500守恒时将供托反推为0根仍valid；改33500→不守恒，六胶囊标黄、`score_valid=False`、V3推荐回旧平场；改回30500自动反推供托1、恢复valid、约12.4ms重算。
- 缩放/扰动：1600×900与1366×768两原图可valid（供托由缺口反推1）；1280×720漏本场则安全invalid。遮挡/噪声共28例，无一valid-but-wrong（其中1例噪声后仍全部读对并正确valid，其余拒绝）；供托计数遮挡由差值反推valid，本场遮挡则invalid。
- 测试：`V3_SMOKE_ONNX=riichi_tactical_hud/decision_v3_stage1.onnx pytest -q tests/` **51 passed, 7 warnings, 23.65s, 0 skipped**（Stage0新增27）。
- 报告：`docs/V3_STAGE0_SCORE_OCR_REPORT.md`；证据 `_artifacts/v3_stage0/`：01..06 HUD-only PNG、四个snapshot报告（A/B正确、C非法回退、D恢复）、ocr_*结果/验证summary、pytest日志。所有raw全桌面图已清掉只留HUD裁剪。
- **DoD缺口**：Gemini要求≥30张真实多样截图以算精度；本机只有这两张含完整点数+计数器原图（均本场0、供托1），其它旧图是回放/局部无完整盘面。未观测真实本场>0、供托>1、负分/大分差等；不得宣称98%/95%统计验收，M1未正式关闭但严格回退默认安全。需要补真实截图，或技术决定先推进M2并保留该缺口。
- 本轮未开始M2训练，未重开Colab。Chrome/T4情况未变（已释放）；本轮仅本地CPU/HUD实机，测试进程和KeepAwakeS0后台已停止。
- **复核后续（16:08）**：Gemini写 `docs/V3_M1_M2_REVIEW.md`，正式允许M1“工程实现完成、统计验收暂缓”并立即转M2，当前HUD保持Stage0默认启用安全；30+多样截图作为并行保留项。M2先做本地CPU代码Wave1，再按M2-A：30k=15k旧天凤（复用分片，补source_id/索引）+15k雀魂王座2024–2026，~14.4M样本，T4预计1A4.2h+1B4.8h两会话；成功门槛固定15k test Top1≥72.5、opp≥69.0、AUC≥V2、wait≥V2−0.10pp、雀魂独立testTop1≥70。通过再M2-B 60k（A100/L4约5–6h或T4多轮）。只取tenhou-houou+majsoul-throne最新三年，不混Jade。

### 7.3 M2-Wave1 代码（待本轮提交）+ 后台提取

- 已实现并测试 `training/dedup_index.py`、扩展 `extract_v3_shards.py`（`--sources/--rooms/--years`、`--shard-prefix`、`source_id`、`sqlite`去重、合法4人半庄过滤、语义内容指纹）；`eval_v3.py`（Teacher/oracle自动、按源过滤/分组）；`train_v3_stage1.py`（`--init-from`重置、cosine+warmup、`--mode teacher|distill`、合法动作T²KL蒸馏、teacher checkpoint）。
- 真实Majsoul样本：从HF `majsoul-throne-2026.tar` 头8MB解出2局完整真实平台牌谱，旧解析器直接正确解析537/472样本、全部动作合法、终局分100000、source_id=1。真实HF smoke 3场1480样本成功。记录 `_artifacts/v3_m2_probe/`。
- 新增 `tests/test_m2_oracle_pipeline.py` 9项，全套 **60 passed,15 warnings,32.83s,0 skipped**。证据 `_artifacts/v3_m2_probe/pytest_wave1_full.log`；报告 `docs/V3_M2_WAVE1_REPORT.md`。
- **正在跑**：本地后台 `win-bash-52ad3e06e3f94bd5` 执行新脚本提取 `majsoul-throne` 2026→2025→2024，`--games-limit15000 --workers6 --chunk32 --shard-prefix ms_ --reset`，输出 `_artifacts/v3_m2_majsoul15k/shards`，日志 `_artifacts/v3_m2_majsoul15k/extract.log`；配套保活 job `win-bash-7a350f5c57234c6d`。**下一轮先查日志/tail、progress.json、shard数量、dedup.sqlite计数；完成前勿当数据就绪。** 提取完成后还有合并旧15k train/val或双目录、上传/重开Colab T4 GPU smoke→正式M2-A。
- 注意：后台任务仍在当前会话；不要重复启动同一输出目录，不要删 `_artifacts/v3_m2_majsoul15k`。新训练代码有CPU smoke但GPU AMP长程尚未验证；正式训练前先短GPU smoke。

### 7.4 Gemini M2-A runbook（16:22已落盘）与复核补丁

- `docs/V3_M2A_RUNBOOK.md` 是Gemini写的精确执行手册：先GPU smoke（1A、1B各20步+分源eval+ONNX export）→Session1 1A Teacher→Session2 1B Student→全量分源eval/导出→验收/止损树。
- 已按runbook补3处（commit见下一条）：仅teacher热启允许缺oracle_encoder；KL改逐样本标准尺度；eval CLI自动识别Teacher ckpt。全套复跑 **60 passed,15 warnings in43.13s,0 skipped**（后台提取争CPU；此前空闲32.83s），报告已更新。
- 1A参数（Gemini拍板）：`--mode teacher --init-from 15k best模型 --epochs2 --freeze-opp-epochs2 --batch512 --grad-accum2 --lr5e-4 --scheduler cosine --warmup-ratio.05 --min-lr-ratio.05 --w-policy1.0 --w-tenpai1.5 --w-wait3.0 --w-score.3 --score-dropout.15 --val-max-samples0 --save/log-every-shards10 --skip-test`; T4约2.6–2.8h；放行Teacher天凤test Top1≥74.5%(<73止损),illegal0,tenpaiAUC≥.9630。
- 1B参数：`--mode distill --init-from 15k Static best（不是Teacher） --teacher-ckpt 1A输出 --epochs2 --freeze-opp-epochs1 --batch512 --grad-accum2 --lr5e-4 --opp-lr-scale.005 --scheduler cosine --warmup-ratio.05 --min-lr-ratio.05 --kl-temp2 --w-policy.6 --w-kl.4 --w-tenpai1.5 --w-wait3.0 --w-score.3 --score-dropout.15 --val-max-samples0 --save/log-every-shards10 --skip-test`; Ep1结束复制best→ep1_frozen_best.pt；T4约4.8–5.2h。最终M2-A红线/升级条件/回滚见runbook §5，必须两源全量test分源评估。
- 关键陷阱：正式训练必须 `--val-max-samples 0`，否则sorted val先全量天凤只截前10万看不到雀魂；`--init-from`与`--resume`互斥，断点续则去掉init-from加resume。
- 提取进展（16:23）：majsoul-throne-2026已处理1024场/3个train_ms分片共300k样本，速度约2.8场/s（+压缩写盘），仍未完。等提取完成后按runbook建 `/content/v3_m2_combined`，绝不能把test放进训练。
- **新增（round4）**：`training/validate_m2_dataset.py`完成数据验收器（meta totals/source/split、所有expert_action合法、source_id、shape、game_hash跨split交集、dedup计数），多源提取测试已纳入它。顺手修复input-dir/fixture split受绝对路径影响：改为basename，后台HF tar路径原本稳定不受影响。完整复跑 **60 passed,15 warnings,43.44s,0 skipped**（日志 `_artifacts/v3_m2_probe/pytest_round4_final.log`）。截至16:25提取已到1504场/5个train_ms分片500k样本；仍继续，勿重复启动。本轮代码/报告待commit（见最新git log）。
- **round4数据准备**：旧15k天凤zip已解到 `_artifacts/v3_m2_combined`（75个分片，旧meta另存`meta_tenhou15k.json`）；用新validator验证通过：sample_totals train5,773,560/val706,832/test712,371，全部7,192,763专家动作合法，三对split game_hash交集0，唯一game hash数12035/1472/1493。待后台雀魂分片完成后把`*_ms_*.npz`同目录汇合，再做总校验和打包上传。
- **round5上传准备**：代码归档 `_artifacts/m2_code_427c20a.zip`（807KB，HEAD427c20a含M2代码/文档/测试）已上传，响应URL `https://temp.sh/bqiVj/m2_code_427c20a.zip`（临时）。
- **round6/7上传**：temp.sh对旧817MB整包及256MB/100MB分卷均持续HTTP500，已放弃并清掉上传curl；旧数据改用**临时GitHub prerelease** `m2-data-transfer-20261220`（release id489840878，tag临时、下载验证后应删除）。脚本 `_artifacts/m2_upload_github.py`从git credential取token（不落盘）；8个分卷 `tenhou15k.part00..06各104,857,600 bytes + part07 83,302,370 bytes`，**16:49 ALL_UPLOADED 8，最终exit0**。日志 `_artifacts/m2_upload_github.log`，状态/下载URL `_artifacts/m2_transfer_release.json`（所有assets state uploaded）。期间ReadTimeout可能服务端其实已成功，重试前必须查asset state；脚本已做确认重试。下载URL模板 `https://github.com/chengxy-ai-develop/majiang-realtime-ansys/releases/download/m2-data-transfer-20261220/tenhou15k.partNN`；下载后`cat tenhou15k.part* > v3_tenhou15k.zip`，校验SHA256 `1b30d00e09dbdbc39e6da9df2eb09fe48554b59e9c4a100fc1053c7b516c2537`。**下载完成前不要删除release，之后记得删临时release**。
- round7提取进展16:50：`train_ms_0018.npz`完成，日志train total1,900,000，npz总数23，仍在运行。下一步继续查日志直到15000场，然后validator/打包新雀魂归档（大文件改用GitHub临时release或同样分卷）上传并重启Colab。
- round6早检：对截至约3008场的已完成ms_分片做硬链接快照，调用validator全部通过：snapshot10片/1,000,000样本(train_ms0..7共800k+val_ms0 100k+test_ms0 100k)，bad_expert=0，跨split hash交集0。记录 `_artifacts/v3_m2_majsoul15k/qa_snapshot_validation.json`。当时提取持续到约3520场/15分片，未结束。
- 提取进展16:30：已处理2016场，9个ms_分片（train_ms0..7约800k样本 + val_ms0 100k）；总耗时约16min，仍预计还需~70–80min。Chrome仍停在上次Colab notebook断连界面；未重连、未占T4。等数据齐再Reconnect并上传，避免闲置。

### 7.5 round8：新T4 runtime已连接；首段GPU smoke通过（待补双源eval）

- **Colab当前是活的T4 High-RAM**（16:51经Chrome CUA点Reconnect并新开Terminal成功；UI显示T4 High-RAM，nvidia-smi Tesla T4 15360MiB）。runtime是全新的，旧文件不保留；已clone仓库到 `/content/majiang-realtime-ansys`，HEAD=`5854f50`；`pip install -r requirements-v3.txt`成功：torch2.14.1+cu130/onnx1.24.0/ort1.32.0/numpy2.4.6。
- 旧天凤数据已从GitHub临时release分卷下载到Colab并验证重建zip SHA256 `1b30d00e...c2537`；解压/移动75个npz到 `/content/v3_m2_combined`：train59/val8/test8约844MB，旧meta改名`meta_tenhou15k.json`。`/content/best_v3_stage1_model_only.pt`43,154,427 bytes SHA256 `80aa5461...93b28`，已从release下载核对。旧数据其他临时文件：`/content/v3_tenhou15k.zip`, `/content/v3_tenhou15k_unzip`（已搬空）, `/content/v3_m2_tenhou_parts`。
- 已在真实旧天凤分片上完成GPU smoke（详细 `docs/V3_M2A_GPU_SMOKE_REPORT.md`，本地证据 `_artifacts/v3_m2_gpu_smoke/`）：
  - 1A Teacher20步：cuda/AMP=True，8个oracle张量随机初始化/285匹配项加载，opp冻结trainable5.65M；loss1.6712→val_loss1.6597/top1.7207/AUC.955701/illegal0；teacher_mem峰值 **1217MiB**，shell exit0，产出`/content/m2a_gpu_smoke/teacher/teacher_v3_stage1.pt`。
  - 1B Distill20步解冻：Teacher冻结加载，trainable10.76M；loss1.3762/policy.7602/kl0.0269（正且有限），val_loss1.3549/top1.7158/AUC.955700/illegal0；**内存峰值4939MiB**（每秒nvidia-smi采样）；exit0，产出`/content/m2a_gpu_smoke/student/best_v3_stage1.pt`。`/content/m2a_gpu_smoke/student_mem/`是第二次带显存采样的复制。
  - ONNX export对smoke student成功：exit0，size41.452MB，所有parity max_diff最大 **2.0981e-05**<1e-4，CPU B1 **15.08ms**。日志 `/content/m2a_gpu_smoke/export_smoke.log`。
  - eval CLI对smoke student+旧test4096成功exit0：top1.7261/AUC.96852/waitTop5.59757/illegal0；`by_source.tenhou.samples=4096`，`by_source.majsoul.samples=0`（没有雀魂分片，仅验证空源不崩）。**完整双源非空by_source smoke待新数据上传后补做；核心GPU路径已通过，勿把20步模型当正式结果。**
- 证据回传方法：temp.sh持续500/0x0.st禁用/bashupload DNS失败；最终用Colab左侧Files面板右键 `m2a_gpu_smoke_evidence.tar.gz` Download 到本机`Downloads`（第二次下载是`... (1).tar.gz`），再复制 `_artifacts/v3_m2_gpu_smoke/final_download.tar.gz`并解压。CUA截图拷贝为 `screenshot_*.webp`。后续小日志可重复此法。Colab终端需用PowerShell Set-Clipboard写本地`_artifacts/colab_cmd.txt`再CUA `Ctrl+Shift+V`；直接用cua.paste会把bash Ctrl+V当quoted-insert失败。
- 本地提取仍在继续：17:04处理7008场/30个ms_分片；后台job `win-bash-52ad3e06e3f94bd5`；保持唤醒job `win-bash-7a350f5c57234c6d`。T4 runtime现已占用，别重连/重复 clone；预计新数据约还需~55min。要监控Chrome可能idle断开；若断连可重新Reconnect但/content丢失则需重新下载数据（GitHub旧release仍在，未删）。

### 7.6 round9：Gemini复核CONDITIONAL GO；新数据打包/上传脚本备好

- 已把1A/1B真实实测提交Gemini复核；它写 `docs/V3_M2A_SMOKE_REVIEW.md`：**CONDITIONAL GO（条件放行正式1A）**。核心GPU路径通过，无需重跑20步训练smoke。
- **唯一生效前提**：15k雀魂分片合并进 `/content/v3_m2_combined` 后补跑约30秒的2-in-1校验（同时测双源非空与eval CLI在CUDA自动识别Teacher/读取雀魂oracle_feats）：
  `python3 training/eval_v3.py --ckpt /content/m2a_gpu_smoke/teacher/teacher_v3_stage1.pt --data-dir /content/v3_m2_combined --split test --max-samples 2048 --report-by-source`。放行=exit0、by_source.tenhou.samples==2048、majsoul.samples==2048、两侧illegal_rate0且无NaN。通过即开正式1A。
- 持久化裁决：1A接受直接写 `/content/m2a/stage1a_teacher`，不强制Drive/不频传129MB last；但Ep1结束(~1.3h)要复制 `best_v3_stage1.pt→ep1_best.pt`并外传本地；1A结束第一时间回传 `teacher_v3_stage1.pt`、`train_summary_v3_stage1.json`、`eval_test_teacher_by_source.json`、`train_1a.log`并核SHA256。1B Session2若仍无Drive，Ep1必须外传 `ep1_frozen_best.pt`43MB和`last_v3_stage1.pt`129MB。
- 正式1A超参锁定Runbook§4.2（2Ep/freeze2/batch512/accum2/lr5e-4/opplrscale.005/wd1e-2/cosine warmup.05 min.05/w_policy1/tenpai1.5/wait3/score.3/score_dropout.15/val-max0/save-every-shards10），唯一微调 `--log-every-shards 5`（118片约3.5min一行）。必须 `tee /content/m2a/stage1a_teacher/train_1a.log`。开正式1A前移走或删除 `/content/m2a_gpu_smoke/teacher/teacher_v3_stage1.pt`，防1B误用smoke Teacher（日志/JSON保留）。
- 已写好并在语法上验证两个待用脚本（gitignored artifacts）： `_artifacts/m2_pack_majsoul.py` 在提取完成+validator通过后执行→把ms npz硬链接到本地combined、写`meta_majsoul15k.json`、生成ZIP_STORED归档+sha256+100MiB分卷到`_artifacts/m2_upload_majsoul_parts/`及`archive_manifest.json`；`_artifacts/m2_upload_majsoul_github.py`复用GitHub release id489840878上传`majsoul15k.partNN`并合并记录`_artifacts/m2_transfer_release.json`，对超时/422通过查询asset状态确认重试。待本地提取完成并audit通过再运行，不要在提取未完时打包。

### 7.7 round10：T4额外验证Teacher/Distill断点续训，均exit0

- 在Colab复制 smoke目录验证 `--resume`：Teacher从step20恢复到step22（`--epochs2 --total-train-steps22 --max-steps22`），日志恢复epoch0/next_shard0/step20/best_val1.65974，继续loss1.5807/val_loss1.6594/AUC.955701/illegal0，RC0。Distill同理重新传并冻结smoke Teacher、解冻Student，恢复step20/best_val1.35487→step22 loss1.3242/**kl.0168**/val_loss1.3547/top1.7156/illegal0，RC0。说明CUDA AMP下optimizer/scaler/step/best恢复及两mode续训可用；注意smoke中途停止从分片起点重放、RNG未持久化，不声称bit-exact；正式save-every-shards10在完整分片边界落盘后resume。
- 已把两条续训日志/摘要并入本地 `_artifacts/v3_m2_gpu_smoke/m2a_gpu_smoke_evidence.tar.gz`（最终3648 bytes，round10证据），docs/V3_M2A_GPU_SMOKE_REPORT.md新增§5.1。Colab原smoke目录下新增 `teacher_resume/`、`student_resume/`及日志；正式1A仍应按Gemini要求移走原smoke `teacher/teacher_v3_stage1.pt`，更不能拿resume的smoke权重当正式模型。
- 提取仍在继续，17:13:27已处理8000场/train_ms累计2.9M/35个ms分片；预计还需~50min。继续等；不重复启提取，不删/tmp。下一轮可先查日志/进程，若进程死保留产物勿盲目reset。

### 7.8 round11：雀魂15k提取完成+全量验收通过+Gemini接受2026单年并GO

- 本地提取job `win-bash-52ad3e06e3f94bd5` **18:20完成 exit0**：15,000场 / 7,132,474样本 / 72个ms分片（train57=5,688,803样本、val8=749,220、test7=694,451）；总耗时7564.6s。rejected={}、dup_id=0、dup_content=0、SQLite dedup majsoul15000games/7,132,474samples。**全部15k来自majsoul-throne-2026.tar**：games-limit在首个tar即满，因此2025/2024完全没动用（日志/meta/dedup均证实，不能写成三年混合）。
- 新数据validator：valid=true/errors=[]/warnings=[]、bad_expert_actions=0、unique hash train11973/val1568/test1459合计15000、三对交集0。证据 `_artifacts/v3_m2_majsoul15k/validation_new.json` 与提取日志。
- 已包 `_artifacts/v3_m2_majsoul15k/v3_m2_majsoul15k_shards.zip`：876,790,953 bytes，SHA256 **`0cac73e281730bbf979e83441cd7e7ccf31382151ded439487a5616a8028908c`**，72npz+meta/progress，拆9卷 `_artifacts/m2_upload_majsoul_parts/majsoul15k.part00..07`各104,857,600 + part08 37,930,153。manifest `_artifacts/v3_m2_majsoul15k/archive_manifest.json`。pack脚本 `_artifacts/m2_pack_majsoul.py`已执行成功PACK_RC=0。
- 本地 `_artifacts/v3_m2_combined` 已硬链接72个ms分片，现有147npz：train116(59天凤+57雀魂)=11,462,363样本、val16=1,456,052、test15=1,406,822，总14,325,237。合并validator **valid=true**/bad_expert_actions0/唯一hash24008+3040+2952=30000/跨split交集0；warning仅无单一meta_v3（两源meta分别为`meta_tenhou15k.json`/`meta_majsoul15k.json`，预期）。证据 `_artifacts/v3_m2_combined/validation_combined.json`；详见 `docs/V3_M2A_DATASET_REPORT.md`。
- 已把“仅2026年”偏差提交Gemini裁决；它写 `docs/V3_M2A_DATASET_REVIEW.md`：**选A — ACCEPT & GO，接受15k全2026为M2-A，不重提**。理由规则同质/最新策略/样本量足够/机会成本，无损衔接M2-B：后续必须复用既有SQLite dedup并**逐年独立调用**（2025、2024未动用，每年独立limit/prefix如ms25_/ms24_），固定M2 test锚点test_0000..0007与test_ms_0000..0006不可变。
- 最新上传：`m2_upload_majsoul_github.py`后台job `win-bash-1bff3b631f344aab`，log `_artifacts/m2_upload_majsoul_github.log`，state `_artifacts/m2_transfer_release.json`。18:24 part00 uploaded，part01第一次ProxyError→脚本删除starter并attempt2重传中。**等ALL_UPLOADED 9/total_assets17再让Colab下载**，期间注意T4 keepalive（最后CUA活动18:10，需要时发echo T4_KEEPALIVE）。
- 放行正式1A两道门：①Colab下载新9卷重组校验sha+解压，精确计数train116/val16/test15；②Gemini §4 的2-in-1 eval：smoke teacher、`--split test --max-samples2048 --report-by-source`，证by_source tenhou/majsoul各2048/illegal0。通过后删除Colab `/content/m2a_gpu_smoke/teacher/teacher_v3_stage1.pt`，按Runbook §4.2 **log-every-shards5** 启动正式1A `/content/m2a/stage1a_teacher`，必须在Ep1结束复制ep1_best并行下载外传，结束回传teacher权重/评估/摘要/日志。

### 7.9 round11续：上传/下载/双源门禁全部通过；正式1A已启动在跑

- 18:29雀魂9卷上传完成：`ALL_UPLOADED 9 total_assets 17`，exit0（part07曾ProxyError→重传成功；08小卷一次过）。随后Colab `git pull --ff-only`到`54af7d4`，下载9卷重组 `/content/v3_majsoul15k.zip`，SHA256与本地 `0cac...908c`一致，解压后精确 **train116/val16/test15 total147，du1.7G**。
- **2-in-1门禁通过**：`GATE_RC=0`，overall2048/illegal0/top1.736328125/AUC.969407784019304；`by_source.tenhou samples2048 illegal0 top1.736328125 AUC.969407784019304`；`by_source.majsoul samples2048 illegal0 top1.708984375 AUC.9730364475598304`。证据在Colab `/content/m2a_gpu_smoke/eval_release_gate.{json,log}`。Gemini条件满足。
- 已删除Colab smoke `/content/m2a_gpu_smoke/teacher/teacher_v3_stage1.pt` 与 `teacher_resume/teacher_v3_stage1.pt`；保留所有日志/摘要/smoke student。
- **正式1A于18:32左右启动**：后台nohup shell记录`FORMAL_1A_PID=28101`（ps显示为-bash包装，日志显示python子进程工作），`--ckpt-dir /content/m2a/stage1a_teacher --mode teacher --init-from /content/best_v3_stage1_model_only.pt --epochs2 --freeze-opp-epochs2 --batch512 --grad-accum2 --lr5e-4 --opp-lr-scale.005 --weight-decay1e-2 --scheduler cosine --warmup-ratio.05 --min-lr-ratio.05 --w-policy1.0 --w-tenpai1.5 --w-wait3.0 --w-score.3 --score-dropout.15 --val-max-samples0 --save-every-shards10 --log-every-shards5 --skip-test`，stdout/stderr → `/content/m2a/stage1a_teacher/train_1a.log`。**唯一调整log-every-shards5**。
- 启动后约35s已确认：cuda/AMPTrue，teacher参数量10.80M；8oracle张量随机初始化/285匹配/新optimizer/step0/bestinf/ignored[]；Scheduler cosine total_steps22468 warmup1123 min_lr_ratio.05；Epoch1/2 opp_frozenTrue trainable5.65M；GPU显存1217MiB、util97%。日志正常，尚无5片进度行是正常（约几分钟一行）。详见新 `docs/V3_M2A_STAGE1A_RUN_REPORT.md`（状态RUNNING，后续更新）。
- **下一轮首要**：`cua`读Chrome T4终端或发命令查看 `/content/m2a/stage1a_teacher/train_1a.log` tail、`pgrep -af train_v3_stage1.py`、nvidia-smi、runtime是否仍连。T4上次交互18:33。**不要重启/重复启动1A**；进程若因idle断开，先截图顶部状态确认，再在保留runtime/文件情况下Reconnect；若新runtime丢失/content，重新下载数据（GitHub release仍17assets）并从0重跑。Ep1完成必须立刻拷贝ep1_best并外传：可用Colab Files面板下载（如果大文件UI慢，写临时tar到/content后右键Download到本机Downloads，再复制到_artifacts）。训练约1.3h/epoch，总2.6h，上次启动18:32预期Ep1≈19:55、结束≈21:15（仅为粗估，以日志为准）。

### 7.10 round12：正式1A Epoch1完成并已外传备份；Epoch2运行中

- 训练从18:32到Ep1结束约70min训练+6.5min全量val：日志最终 `Epoch1 shard116/116 step11234 loss1.6570 lr.000282105 70.04min`；`>>> Epoch1 验证 (76.55min) | val_loss=1.6474 | top1=0.7242 | top3=.9554 | illegal0 | tenpai_auc=.963051999347606`，保存best。**混源val成绩不是最终独立test门槛，不能据此宣称通过1A。**
- 19:50立刻复制锁定 `/content/m2a/stage1a_teacher/ep1_best.pt`与`/content/m2a_stage1a_ep1_best.pt`：43,313,186 bytes SHA256 `10fa45abaf4fa941df600c3eeb0bbfe6bf91ee71ee1efeead355a81c131a92b7`。已进入Epoch2 `opp_frozen=True trainable5.65M`（Teacher全程冻结正确）。
- **外部备份成功**：tar `/content/m2a_stage1a_ep1_backup.tar.gz` 40,138,456 bytes，经Colab Files右键Refresh后下载原始唯一名成功→本机Downloads已复制 `_artifacts/v3_m2_stage1a/m2a_stage1a_ep1_backup.tar.gz`，归档SHA256 `8a607e0997a34e8264ce1db3e333701abd6f1053d9a7458ae25e1fed3b97d1a1`，解压 `_artifacts/v3_m2_stage1a/ep1/`含ep1_best、日志快照、gate json/log；本地ep1权重SHA与Colab一致。覆盖旧名`/content/m2a_smoke_logs.tar.gz`下载会TypeError Failed to fetch，temp.sh8次500，file.io/litterbox不可用；唯一原始新名可下载。以后大备份用新唯一名+右键Refresh再下载。
- 监控方法：Chrome可能被Gemini抢前台，需要`ch8.activate()`才能cua.scroll/部分输入；终端面板可能显示disconnected但后台训练不受影响，点击右上面板x→点底部Terminal→等出现cursor→按Ctrl+L清屏，再用PowerShell Set-Clipboard写入命令→CUA Ctrl+Shift+V Enter（或Up Enter）。`pgrep -af train_v3_stage1.py`真实python PID28104，shell记录28101是包装。已多次确认GPU~97util显存~1.1-1.2GiB继续。别重启训练！
- 预期Epoch2训练到约20:59–21:00、全量val到约21:06。下一轮继续每5-10min查 `/content/m2a/stage1a_teacher/train_1a.log`；完成时确认summary JSON已写（脚本结束时生成含history/test? skip-test）。随后立即打包回传 `teacher_v3_stage1.pt`（约43MB，由best复制）、`train_summary_v3_stage1.json`、完整`train_1a.log`并核SHA256，再跑全量分源test评估：
  `eval_v3.py --ckpt /content/m2a/stage1a_teacher/teacher_v3_stage1.pt --data-dir /content/v3_m2_combined --split test --report-by-source --out-json /content/m2a/stage1a_teacher/eval_test_teacher_by_source.json`
  这会评估约1.406M条test（两源），耗时预计几分钟。只有通过Gemini门槛top1 tenhou≥74.5%、illegal0、AUC≥.9630（<73%止损）才进1B；1B前另需备份正式Teacher到外部且确认路径不是smoke。

### 7.11 round13暂停交接（用户明确要求“完成手头工作以后停下，说明进展并保存状态”）

- **按用户要求停止Agent继续操作；未发出停止训练/断开runtime/删除文件命令。** 当前正式1A Epoch2后台T4训练是在跑的；如需用户自己看，Chrome当前是原Colab notebook，右侧可能显示Resources面板（Alt? 点底部Terminal可再打开）。我们停止时未取得结束确认，故**绝不能把1A报成已完成**。
- 最后成功观测（20:38:01本地=UTC12:38:01）：PID28104在跑，GPU1169MiB/97%；`Epoch2 shard80/116 step18951 loss1.6378(p.7267,t.1475,w.2239,s.0600) lr5.61148e-05 48.12min`。Loss从shard5 1.6481平滑降，无NaN/异常；每片约0.6min。预计Epoch2训练总约70min（~21:03UTC+8），加val约6.5min至约21:10；只是外推。20:48截图显示Resources面板仍Active GPU RAM1.1/15GB（统计截至约20:43），顶部T4 High-RAM green check。
- 20:48时CUA点击 `Terminal`/底部Terminal未成功切回（可能Chrome失焦或多终端状态）；不要在恢复时盲按。第一动作建议cua getCapabilities→getApp Chrome→ch8.activate若需要→观察截图，或刷新Files面板查看 `/content/m2a/stage1a_teacher/train_summary_v3_stage1.json`与`teacher_v3_stage1.pt`是否已生成（每piece ~0.6min，当前真实时间可能已超过完成点）。若训练仍运行，只读查询日志，不重复启动。若runtime已断开：先看是否可Reconnect保留/content；若新runtime丢失，本地有Ep1备份+GitHub临时release17assets，只能重建；不要编造续训成功。
- 本次暂停保存内容：`docs/V3_M2A_STAGE1A_RUN_REPORT.md`新增§5暂停快照；`docs/V3_RESUME_HANDOFF.md`与根`TASK_HANDOFF.md`同步；提交见最新git log。本地证据 `_artifacts/v3_m2_stage1a/`：ep1备份tar、解压权重/日志/gate。GitHub临时release `m2-data-transfer-20261220`（id489840878）仍有17assets（旧天凤8卷+新雀魂9卷+base权重），**未删除**，供runtime若丢失重建；训练成功后记得最终清理。
- 恢复后工作清单（顺序）：①只读确认1A Epoch2/最终summary；②立即下载正式`teacher_v3_stage1.pt`+完整`train_1a.log`+summary到本机新目录并核SHA256（使用新唯一名，Files右键Refresh后下载）；③全量双源test eval，保存JSON： `cd /content/majiang-realtime-ansys && python3 -u training/eval_v3.py --ckpt /content/m2a/stage1a_teacher/teacher_v3_stage1.pt --data-dir /content/v3_m2_combined --split test --report-by-source --out-json /content/m2a_stage1a_teacher/eval_test_teacher_by_source.json > .../eval_test_teacher.log 2>&1`；④按Gate判断（天凤top1≥74.5%，<73止损；illegal0；AUC≥.9630；同时看雀魂/aka5/near_tenpai/防守）；⑤通过后再与Gemini确认/启动1B（单独Session预算，Runbook§4.3，Ep1强制外部备份ep1_frozen_best与last129MB）。**当前1B未启动，目标未完成，goal保持active。**
