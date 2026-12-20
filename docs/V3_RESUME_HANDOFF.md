# 麻将 V3 项目交接 / 快速重启手册

> 更新时间：2026-12-20 15:45（Asia/Shanghai）
> **当前状态：15k 训练/评估/归档完成；严格数值验收仍为 near-pass。Gemini 桌面会话已独立裁决接受低 LR 候选为「Stage 1 条件发布版（Conditional Release）」，不重开 T4。该 ONNX 已部署到本地 HUD 并完成自动识别、全量测试、两张真实雀魂截图、改牌重算、MiniHudBar 与 JSON 回归；Colab runtime 已删除并确认 0 active sessions，T4 已释放。**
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
| HUD 落地 | 最终 ONNX 已复制到 `riichi_tactical_hud/decision_v3_stage1.onnx`，SHA-256 `dafa3177…31ea69e1` 精确一致；实机自动显示 `YOLO:CPU / Risk:V3-CPU`。全量测试 **24 passed,7 warnings,0 skipped**；两真实截图/卡片/金框/13ms重算/MiniHudBar/JSON通过。 |
| 回滚/归档 | 低 LR full ckpt/model-only/ONNX、首轮Ep2对照、frozen `best_ep1_frozen.pt`、原始分片均保留，未删除。后续下一阶段为 Stage0 OCR 或 Stage2 IQL（尚未开始）。 |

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
4. **下一阶段选项（尚未开始）**：按 Gemini 裁决转向 Stage 0 点数/本场/供托 OCR 或 Stage 2 IQL。下一轮若跨目标 re-seed，把 `best_val_loss` 初始化为 `float('inf')`。**不要删除** `best_ep1_frozen.pt`、首轮 Ep2对照、低LR候选或任何已有artifacts/归档。

---

## 6. Colab 清理与运行注意

- 删 runtime 前已确认最终 low-LR 归档（142MB）与阶段AB归档（含frozen113MB）本地完整下载、ZIP完整性/关键哈希通过；原始817MB分片归档也已下载并校验精确SHA-256。报告小包与**无活动会话截图证据**已在 `_artifacts/v3_15k/`。随后执行 `Runtime → Disconnect and delete runtime`，顶部变为 **Reconnect**、终端 `[disconnected]`、删除菜单项灰显，**Manage sessions → Active sessions: No active sessions**；临时保持唤醒后台任务已停止。证据：`_artifacts/v3_15k/evidence/runtime_deleted_no_active_sessions.webp`。本轮本地HUD回归后再次确认 **没有重开新 runtime**，临时 HUD 测试进程与显示器保活任务已停止。
- 后续如重启 Colab：桌面需先解锁；本机显示器息屏但会话未锁时会导致 CUA 截图停滞/新页白屏，**不是锁屏且训练仍在服务端继续**。一次无害鼠标微动可唤醒；可用 `SetThreadExecutionState(ES_CONTINUOUS|ES_SYSTEM_REQUIRED|ES_DISPLAY_REQUIRED)` 临时保活。不要因画面停在前端而重启runtime/重训，先通过Colab终端看落盘日志。
- 训练/评估日志最终在 `_artifacts/v3_15k/lowlr/reports/phase1c_lowlr_console.log`、`eval_lowlr_pipeline.log` 与 `stage_ab/reports/`。
