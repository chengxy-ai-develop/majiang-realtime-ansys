# 麻将 V3 项目交接 / 快速重启手册

> 更新时间：2026-12-20 00:35（Asia/Shanghai）
> **当前状态：按用户要求停止在“15,000 场数据提取完成”节点；Colab runtime 已删除，Goal 已暂停，尚未开始 15k 正式训练。**
> 仓库：`C:\Users\chengxy\Desktop\我的小工具\mj-ai\majiang-realtime-ansys`，分支 `feat/decision-v3`。最新提交见 `git log`；已推送至 `feat/decision-v3`。

---

## 0. 快速重启（TL;DR）

1. **解锁 Windows 桌面 → Chrome → Colab tab `Untitled1.ipynb`**（Drive id `1IVyJfBgjS0Cy4msdPzM4p-Mc278D4rdy`）。上次已删除 runtime；点 **Reconnect / Connect**，确认 T4 High-RAM、GPU、1 active session。
2. 克隆/更新仓库并装依赖：
   ```bash
   git clone --depth 1 --branch feat/decision-v3 https://github.com/chengxy-ai-develop/majiang-realtime-ansys.git /content/majiang-realtime-ansys
   # 若已有：git -C /content/majiang-realtime-ansys fetch --depth 1 origin feat/decision-v3 && git -C /content/majiang-realtime-ansys reset --hard origin/feat/decision-v3
   pip install -q huggingface_hub zstandard onnx onnxruntime scikit-learn pytest
   ```
3. **恢复 15k 分片**（优先，免去约 100 分钟重新提取）：
   ```bash
   # temp.sh 需 POST 下载；有效期页面显示 2026-12-22 16:24:23
   curl -L -sS --max-time 900 -X POST "https://temp.sh/dsLdv/v3_formal15k_shards.zip" -o /content/v3_formal15k_shards.zip
   python -c "import hashlib,zipfile; p='/content/v3_formal15k_shards.zip'; h=hashlib.sha256(open(p,'rb').read()).hexdigest(); print(h); assert h=='1b30d00e09dbdbc39e6da9df2eb09fe48554b59e9c4a100fc1053c7b516c2537'; zipfile.ZipFile(p).extractall('/content')"
   ```
   成功标志：`/content/shards_v3_formal15k/meta_v3.json` 中 `games_processed=15000`、`total_samples=7192763`；train/val/test = 59/8/8 个 `.npz`。
   若链接失效：用下面的 **重新提取命令** 重跑（约 100.2 分钟）：
   ```bash
   cd /content/majiang-realtime-ansys && python -u training/extract_v3_shards.py \
     --out-dir /content/shards_v3_formal15k --years 2026,2025 \
     --sample-percent 100 --games-limit 15000 --shard-size 100000 \
     --tmp-dir /content/tenhou_tmp_v3_formal15k --reset
   ```
4. 上传真实 V2 权重：本地 `_artifacts/best_river_reader_static_v2.pt`（20 MB）通过 Colab 左侧 Files → Upload to session storage 到 `/content/best_river_reader_static_v2.pt`；确认 `ls -lh` 为 20M。
5. 按 `docs/V3_FORMAL_15K_PLAN.md` 跑 **Phase 1A → 备份 frozen 检查点 → Phase 1B**，再全量 test / V2 同测试基线 / 导出 ONNX（命令见第 4 节）。
6. 完成后下载产物并 `Runtime → Disconnect and delete runtime`。Goal 处于 paused，需要先 `update_goal(action="resume")` 或告诉我“继续”。

---

## 1. 本轮最终停止时的状态

- **已完成**：15,000 场提取，并已验证 `meta_v3.json`。
- **未开始**：15k 训练（无 15k checkpoint / test / ONNX）。
- **Colab**：最后一个 runtime 已执行 `Disconnect and delete runtime`；`/content` 已释放，**不要假设旧路径还在**。
- **分片归档**：`https://temp.sh/dsLdv/v3_formal15k_shards.zip`
  - 大小 817,305,570 bytes；77 个条目（75 个 npz + `meta_v3.json` + `progress.json`）
  - SHA-256 `1b30d00e09dbdbc39e6da9df2eb09fe48554b59e9c4a100fc1053c7b516c2537`
  - 未在本地保存全量副本（temp.sh 到本机约 0.2 MB/s，过慢）；**链接过期/失效就只能重提取**。
  - 本地 `_artifacts/v3_15k/` 只保存本交接文档/清单，不含分片。
- **Goal**：已按用户“先停止任务”要求暂停；下次重启目标时恢复。
- **Git**：`feat/decision-v3`，包含 T6、3k/frozen 报告、正式方案、V2 基线脚本与本次提取报告。

### 15k 提取数据（已核对）

| 项目 | 数值 |
|---|---:|
| Tenhou Houou 年份 | 2026（12,188 场）+ 2025（2,812 场） |
| 处理场次 | **15,000** |
| 总样本 | **7,192,763** |
| train | 5,773,560（59 分片，710.2 MB） |
| val | 706,832（8 分片，86.9 MB） |
| test | 712,371（8 分片，87.7 MB） |
| 全部 npz | 75 个 / 884.8 MB |
| 耗时 | 6,009.7 s（100.2 min；2026 81.2min + 2025 19.0min） |

提取命令、完整验证输出、归档说明见 `majiang-realtime-ansys/docs/V3_15K_EXTRACTION_REPORT.md`。

---

## 2. 已完成成果（供重启后快速定位）

### 代码 / HUD
- `feat/decision-v3` 的 `88d1bf9`：T6 HUD 接入 V3（V2/V3/Mock 自动识别、推荐/ΔQ、统一暗杠拆分）。
- `12005a5`：可选 headless UI 测试 + T6 验证记录；**23 passed**（本地 `.venv`，含真实 ONNX 与 headless PySide6 烟雾）。
- 本地 HUD 候选 ONNX（被 gitignore）：
  - `riichi_tactical_hud/decision_v3_stage1_ext3k.onnx`（策略优先：69.93% Top-1）
  - `riichi_tactical_hud/decision_v3_stage1_ext3k_frozen.onnx`（读牌河与 V2 持平：68.04% Top-1）
  - `riichi_tactical_hud/decision_v3_stage1_smoke.onnx`（smoke）
- 自动发现顺序：`decision_v3_stage1.onnx` → `..._ext3k.onnx` → `..._ext3k_frozen.onnx` → `..._smoke.onnx` → V2 → Mock。

### 训练结果（已有）
| 实验 | test 样本 | Top-1 | Top-3 | 赤5 Top-1 | AUC | wait T3 | wait T5 | 备注 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1k smoke | 51,257 | 68.06% | 94.19% | 42.76% | 0.96424 | 42.52% | 57.34% | `_artifacts/v3_smoke/` |
| 3k ext（冻结1+解冻1） | 139,411 | **69.93%** | **94.95%** | 51.99% | 0.96317 | 42.08% | 58.03% | `_artifacts/v3_ext3k/` |
| 3k frozen（全程冻结） | 139,411 | 68.04% | 93.70% | 46.21% | **0.96370** | **43.24%** | **59.14%** | `_artifacts/v3_ext3k_frozen/` |
| V2 同测试基线 | 139,411 | — | — | — | 0.96370 | 43.24% | 59.14% | `v2_baseline_ext3k_test.json` |

关键结论：解冻 1 轮提升策略，但读牌河回退约 1.1pp；全程冻结读牌河与 V2 逐位持平。正式 15k 方案见 `docs/V3_FORMAL_15K_PLAN.md`（Gemini 复盘撰写，我修正了目录与导出参数）。

### 本地关键文件
- `majiang-realtime-ansys/docs/V3_FORMAL_15K_PLAN.md` — **下一次训练的权威操作手册**
- `majiang-realtime-ansys/docs/V3_15K_EXTRACTION_REPORT.md`
- `majiang-realtime-ansys/docs/V3_EXTENDED_3000_REPORT.md`
- `majiang-realtime-ansys/docs/V3_STAGE1_SMOKE_REPORT.md`、`docs/V3_HUD_INTEGRATION.md`
- `_artifacts/v3_ext3k/`、`_artifacts/v3_ext3k_frozen/`、`_artifacts/v3_smoke/`（含本地最好模型、ONNX、JSON 报告）
- `_artifacts/best_river_reader_static_v2.pt`（真实 V2 checkpoint，20 MB）
- `_artifacts/river_reader_static_v2.onnx`（真实 V2 ONNX）
- `training/eval_v2_baseline_v3test.py` — 独立 V2 同测试基线评估脚本
- `training/colab_v3_stage1.ipynb` — 可用模板；支持 `USE_DRIVE=0` 无挂载模式

---

## 3. 正式 15k 训练（下一步，尚未执行）

完整说明/验收/回滚树：`docs/V3_FORMAL_15K_PLAN.md`。核心配置（Gemini 推荐）：
**2 Epoch = Epoch 1 冻结预热 + Epoch 2 极低 LR 解冻**；必须在 Phase 1A 就传最终 `opp-lr-scale=0.02` 与 `w-tenpai=1.0, w-wait=2.0`（`--resume` 会沿用优化器内 LR）。

### Phase 1A（约 42 min，跳过末尾 test）
```bash
cd /content/majiang-realtime-ansys && python -u training/train_v3_stage1.py \
  --data-dir /content/shards_v3_formal15k --ckpt-dir /content/ckpt_v3_15k \
  --v2-ckpt /content/best_river_reader_static_v2.pt \
  --epochs 1 --freeze-opp-epochs 1 --batch-size 512 --grad-accum 2 \
  --lr 1e-3 --opp-lr-scale 0.02 --weight-decay 1e-2 --score-dropout 0.15 \
  --w-policy 1.0 --w-tenpai 1.0 --w-wait 2.0 --w-score 0.3 \
  --val-max-samples 150000 --save-every-shards 5 --log-every-shards 5 \
  --skip-test --seed 42
```
**结束立刻备份（关键回滚点）**：
```bash
cp /content/ckpt_v3_15k/best_v3_stage1.pt /content/ckpt_v3_15k/best_ep1_frozen.pt
cp /content/ckpt_v3_15k/train_summary_v3_stage1.json /content/ckpt_v3_15k/summary_ep1_frozen.json
```

### Phase 1B（约 80–83 min，解冻微调）
```bash
cd /content/majiang-realtime-ansys && python -u training/train_v3_stage1.py \
  --data-dir /content/shards_v3_formal15k --ckpt-dir /content/ckpt_v3_15k \
  --v2-ckpt /content/best_river_reader_static_v2.pt \
  --epochs 2 --freeze-opp-epochs 1 --batch-size 512 --grad-accum 2 \
  --lr 1e-3 --opp-lr-scale 0.02 --weight-decay 1e-2 --score-dropout 0.15 \
  --w-policy 1.0 --w-tenpai 1.0 --w-wait 2.0 --w-score 0.3 \
  --val-max-samples 150000 --save-every-shards 5 --log-every-shards 5 \
  --skip-test --resume --seed 42
```
启动日志应显示 `已热加载 V2 编码器权重 ... missing=0`（Phase 1A）、`已恢复断点: epoch=1, next_shard=0` 与 `opp_frozen=False`（Phase 1B）。

### 全量评估 + V2 基线 + 导出（约 7–9 min）
```bash
cd /content/majiang-realtime-ansys
python -u training/eval_v3.py --ckpt /content/ckpt_v3_15k/best_v3_stage1.pt --data-dir /content/shards_v3_formal15k --split test --batch-size 512 --max-samples 0 --out-json /content/ckpt_v3_15k/test_eval_v3_15k_best.json
python -u training/eval_v3.py --ckpt /content/ckpt_v3_15k/best_ep1_frozen.pt --data-dir /content/shards_v3_formal15k --split test --batch-size 512 --max-samples 0 --out-json /content/ckpt_v3_15k/test_eval_v3_15k_ep1_frozen.json
python -u training/eval_v2_baseline_v3test.py --v2-ckpt /content/best_river_reader_static_v2.pt --data-dir /content/shards_v3_formal15k --split test --batch-size 2048 --max-samples 0 --out-json /content/ckpt_v3_15k/v2_baseline_15k_test.json
python -u training/export_v3_onnx.py --ckpt /content/ckpt_v3_15k/best_v3_stage1.pt --out /content/ckpt_v3_15k/decision_v3_stage1.onnx --report-json /content/ckpt_v3_15k/onnx_parity_15k.json
```
验收门槛见方案第 3 节：illegal=0；ONNX 误差 <1e-4、CPU B1 <20ms；Top-1 ≥69.93%（预期 71–72.5%）；读牌河相对 V2 同测试 baseline 无回退（wait Top-5 ≥ V2−0.15pp、AUC ≥ V2−0.0003）；否则回滚 `best_ep1_frozen.pt`。

---

## 3.5 黑屏 / 息屏运行的前置条件（用户不想开屏时）

可以只关闭显示器，但 **Windows 不能进入登录锁屏，也不能睡眠**；只有“显示器黑屏 + 会话保持登录”时 CUA 窗口级自动化才通常可用（仍需实测一次）。

1. 设置 → 账户 → 登录选项 → “如果离开，Windows 应何时要求重新登录？”= **从不**；关闭动态锁。
2. 设置 → 系统 → 电源和电池 → 屏幕和睡眠：**接通电源时睡眠 = 从不**；屏幕可设为 1–5 分钟后关闭（只要不触发锁定）。
3. 设置 → 个性化 → 锁屏界面 → 屏幕保护程序：关闭，或取消“恢复时显示登录屏幕”。
4. 可选（管理员 PowerShell）：
   ```powershell
   powercfg /change monitor-timeout-ac 1
   powercfg /change standby-timeout-ac 0
   powercfg /change hibernate-timeout-ac 0
   ```
5. 用显示器电源键关闭显示器，不要用 `Win+L`。笔记本不要合盖（合盖默认睡眠；如必须，设为“接通电源合盖时不采取操作”并注意散热）。
6. 若组策略/公司 MDM 强制锁屏，以上可能被覆盖，只能由用户解锁；不要尝试绕过登录。
7. 实测：屏幕黑后让助手读取一次 Colab 输出/写一个无害单元格；若 CUA 仍能读窗口且输出前进即可。若出现 `FOREGROUND_DENIED`、日志停在旧进度，多半是进了锁屏；此时停止 UI 操作并请用户解锁。Colab 服务端任务可继续，解锁后先 Reconnect。
8. 仍建议长任务启用分片/epoch 断点与临时归档，防止锁屏或断连丢进度。

## 4. 重启时注意 / 教训

- **Colab 长时间无交互会断连**：3k 与 15k 运行中均出现过；Reconnect 后 `/content` 与训练结果都保留过。15k 时页面曾卡在 “Connecting / Resuming execution”，但输出仍在更新直至完成；不要急着重启 session，先等/看输出是否前进。若出现 “Runtime disconnected” 对话框，先点 **Reconnect**，不要先 reload。
- **`/content` 不是持久存储**：本次已删除 runtime，必须用 temp.sh 归档或重新提取恢复 15k 分片；不要在旧 `/content` 路径上直接开训。
- **不要在 `/content` 数据上再加 `--local-cache-dir`**（会重复拷贝）；只有分片在 Drive 时才用。
- **`--resume` 不复写优化器 LR**：Phase 1A 必须传最终 `--opp-lr-scale 0.02 --w-tenpai 1.0 --w-wait 2.0`。
- **导出 CLI**：`export_v3_onnx.py` 用 `--report-json`（没有 `--verify/--out-report`）；已在校订方案中修正。
- 15k 训练结束后先下载 best/frozen checkpoint、ONNX、`test_eval*`、`onnx_parity*`、`train_summary*`，再删除 runtime。
- 15k test 与 3k/1k 有样本重叠（同 crc32 切分）；只有同一 test 上的 V3 vs V2 对比才严格。
- Gemini 客户端会话：“立直麻将决策模型评审”，挂载目录 `mj-ai`；它可改本地文件、不能操作 Chrome/Colab。若需再评审：发消息引用本交接文档和 `docs/V3_FORMAL_15K_PLAN.md` 即可。

## 5. 仍未完成（后续路线）
1. 15k Phase 1A/1B → 评估 → 导出正式 `decision_v3_stage1.onnx` → HUD 真机截图联调。
2. Stage 0 点数/本场/供托 OCR（当前 V3 `score_valid=False` 平场回退）。
3. Stage 2 IQL（需补 `s'`、轨迹与终止奖励建模、独立 FQE/模拟器评估）；Stage 3 PPO。
