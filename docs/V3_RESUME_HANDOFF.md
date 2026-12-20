# 麻将 V3 项目交接 / 快速重启手册

> 更新时间：2026-12-20 10:57（Asia/Shanghai）
> **当前状态：15k 正式训练、A/B 全量评估、分支 B 低 LR 重试、ONNX parity、本地归档与报告提交均已完成；严格验收未完全通过，不得宣布“正式全面达标”。Colab runtime 已删除并确认 0 active sessions，T4 已释放。**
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
| 验收判定 | 工程数值项（illegal/parity/延迟）与策略硬门槛通过；**读牌河豁免的 wait Top-5 仍差 0.006414 pp（约 19.1/297,928 命中）**；新候选 HUD 自动识别/界面回归未重测（未推广候选）。准确状态为 near-pass / 未正式通过；不能写成“全面达标”。 |
| 建议候选 | `/content/ckpt_v3_15k_lowlr` 的最终 low-LR 模型 = 本地 `_artifacts/v3_15k/lowlr/selected_artifacts/best_v3_stage1_model_only.pt` 和 `decision_v3_stage1.onnx`；待人工决定接受微小差/继续/回滚。**未改动 HUD 默认或把候选复制为自动加载的正式 ONNX。** |

### 为什么不是首轮 Ep2

- 首轮 Ep2 策略很强，但 wait Top-5 相对同测试 V2 −0.6656 pp，超过方案“明显回退”的 −0.50 pp 线，按决策树分支 B 回退。
- Frozen 是完整读牌河回滚点但 Top-1/赤5/立直策略低于硬线，不能当全面达标正式版。
- 低 LR 重试把 wait Top-5 拉回到仅比 V2 −0.15641 pp（AUC 反超），策略仍比 69.93% 门槛高 1.7463 pp；但豁免允许最多 −0.15 pp，所以严格数值差 0.006414 pp，**未正式通过**。这极小差距是否按统计/四舍五入容忍须用户决定，不应私自改写门槛。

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

- `lowlr/selected_artifacts/` — **最终推荐候选，未正式通过**：
  - `best_v3_stage1.pt`：129,223,557 bytes，完整最后 checkpoint（含最终模型+优化器），等价 `last_v3_stage1.pt`。
  - `best_v3_stage1_model_only.pt`：43,154,427 bytes，仅 `model` 的本地派生，逐 tensor 校验等于完整 checkpoint，SHA-256 `80aa5461...1193b28`；用于部署/继续微调更轻。
  - `decision_v3_stage1.onnx`：43,465,965 bytes，SHA-256 `dafa3177...31ea69e1`，parity通过；**尚未复制到 HUD，等用户确认是否接受候选**。
  - `test_eval_v3_15k_lowlr_best.json`、`onnx_parity_lowlr.json`、`train_summary_v3_stage1.json`、`summary_ep2_lowlr_final.json`、`phase1c_lowlr_console.log`、`eval_lowlr_pipeline.log`、`seed_lowlr.py`。
- `lowlr/v3_15k_selected_lowlr_artifacts.zip`：148,050,287 bytes，SHA-256 `213e82c7...f9e5bf`，`testzip()=None`；已完整下载解压。
- `stage_ab/` — 首轮 A/B 对照与 frozen 回滚证据：`v3_15k_stageAB_artifacts.zip` 解压包含 Ep2 high-LR `best_v3_stage1.pt`、`best_ep1_frozen.pt`、首轮 ONNX、原始 summaries、test_eval best/frozen、V2 baseline、parity、日志。`stage_ab/reports/` 是先前下载的小报告包解压。
- `v3_formal15k_shards.zip` — 原始正式 15k 分片归档（应817,305,570 bytes / SHA-256 `1b30d00e...6c2537`）。
- `extraction_manifest_15k.json` — 既有提取清单。

精确报告在 `majiang-realtime-ansys/docs/V3_FORMAL_15K_REPORT.md`；根 `TASK_HANDOFF.md` 与 repo `docs/V3_RESUME_HANDOFF.md` 同步。

---

## 4. 已完成旧成果（不要重跑）

- T6 HUD 接入（23 tests passed，不要改 `vision_engine.py`/T6语义除非明确需要并补测）。
- 1k smoke、3k extended、3k frozen、V2同测试基线、正式15k方案与提取报告。
- 3k关键结论仍成立：frozen 读牌河≈V2 但策略弱；解冻需极低 LR + 强辅助损失。15k实际证明即使 lr×0.02 仍会让 wait Top-5 −0.6656 pp；lr×0.005 把差距缩到−0.1564 pp但仍差豁免线0.0064 pp。

---

## 5. 下一步选项（等待用户决策）

1. **条件接受/发布候选 low-LR**：工程数值项与策略均通过、AUC与wait Top-3反超/持平V2、wait Top-5只差0.006414pp。若用户明确接受该极差，可把 `decision_v3_stage1.onnx` 复制为 `riichi_tactical_hud/decision_v3_stage1.onnx` 并做HUD自动识别/真实截图回归；报告里必须保留严格未通过事实。
2. **继续更保守算法探索**：从 low-LR 最终权重另起新目录、新优化器，考虑更低 opp LR/更短步数/更强读牌河辅助权重，并用同 test 全量阈值严格判定；不要再耗一轮重跑既有实验，先汇报实验设计。
3. **正式回滚 frozen**：读牌河与V2逐位一致，但策略Top-1/立直等未过硬门槛；如回滚必须按策略未达标记录并补导出 frozen ONNX/回归，不得写成全面达标。
4. **不要删除** `best_ep1_frozen.pt`、首轮 Ep2对照、低LR候选或任何已有artifacts/归档。

---

## 6. Colab 清理与运行注意

- 删 runtime 前已确认最终 low-LR 归档（142MB）与阶段AB归档（含frozen113MB）本地完整下载、ZIP完整性/关键哈希通过；原始817MB分片归档也已下载并校验精确SHA-256。报告小包与**无活动会话截图证据**已在 `_artifacts/v3_15k/`。随后执行 `Runtime → Disconnect and delete runtime`，顶部变为 **Reconnect**、终端 `[disconnected]`、删除菜单项灰显，**Manage sessions → Active sessions: No active sessions**；临时保持唤醒后台任务已停止。证据：`_artifacts/v3_15k/evidence/runtime_deleted_no_active_sessions.webp`。
- 后续如重启 Colab：桌面需先解锁；本机显示器息屏但会话未锁时会导致 CUA 截图停滞/新页白屏，**不是锁屏且训练仍在服务端继续**。一次无害鼠标微动可唤醒；可用 `SetThreadExecutionState(ES_CONTINUOUS|ES_SYSTEM_REQUIRED|ES_DISPLAY_REQUIRED)` 临时保活。不要因画面停在前端而重启runtime/重训，先通过Colab终端看落盘日志。
- 训练/评估日志最终在 `_artifacts/v3_15k/lowlr/reports/phase1c_lowlr_console.log`、`eval_lowlr_pipeline.log` 与 `stage_ab/reports/`。
