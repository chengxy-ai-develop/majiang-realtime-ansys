# V3 M2-A 正式 1A Oracle Teacher 运行报告

> 状态：**RUNNING**（2026-12-20 18:33 Asia/Shanghai 已确认启动，后台T4训练中；本文件将在各阶段完成后更新，当前不是最终训练结果）。

## 1. 开跑前数据与门禁

- 本地新雀魂2026王座15k已提取、验收并上传（9个分卷）；Colab下载重组 `/content/v3_majsoul15k.zip`，SHA-256核对为 `0cac73e281730bbf979e83441cd7e7ccf31382151ded439487a5616a8028908c`。
- Colab `/content/v3_m2_combined` 解压后精确计数：**train116 / val16 / test15，共147个npz，约1.7GB**。旧天凤15k与新雀魂2026-only15k的统计/合法性见 `V3_M2A_DATASET_REPORT.md`；Gemini已以 `V3_M2A_DATASET_REVIEW.md` 裁决 **ACCEPT & GO**，不重提跨年数据。
- 仓库拉到 `54af7d4`。删除Colab中smoke teacher的两个权重副本，保留日志/摘要，防止1B误用。

### 2-in-1放行校验（通过）

命令：`eval_v3.py --ckpt /content/m2a_gpu_smoke/teacher/teacher_v3_stage1.pt --data-dir /content/v3_m2_combined --split test --max-samples 2048 --report-by-source --out-json /content/m2a_gpu_smoke/eval_release_gate.json`

- **GATE_RC=0**；overall samples=2048、illegal_rate=0、top1=0.736328125、tenpai_auc=.969407784019304。
- `by_source.tenhou`：**samples=2048、illegal_rate=0**、top1=.736328125、AUC=.969407784019304。
- `by_source.majsoul`：**samples=2048、illegal_rate=0**、top1=.708984375、AUC=.9730364475598304。
- 该条一次验证了双源均非空、Teacher检查点在CUDA自动识别及雀魂oracle_feats可正常前向；Gemini要求的正式1A前置条件满足。

## 2. 正式1A启动配置

输出目录 `/content/m2a/stage1a_teacher`；完整stdout/stderr写 `/content/m2a/stage1a_teacher/train_1a.log`。命令严格按Runbook §4.2并采用Gemini复核的唯一微调 `--log-every-shards 5`：

`--mode teacher --init-from /content/best_v3_stage1_model_only.pt --epochs 2 --freeze-opp-epochs 2 --batch-size 512 --grad-accum 2 --lr 5e-4 --opp-lr-scale .005 --weight-decay 1e-2 --scheduler cosine --warmup-ratio .05 --min-lr-ratio .05 --w-policy 1.0 --w-tenpai 1.5 --w-wait 3.0 --w-score .3 --score-dropout .15 --val-max-samples 0 --save-every-shards 10 --log-every-shards 5 --skip-test`。

### 启动后约35秒观测（18:33本地/10:33UTC）

- 日志：`训练设备: cuda | AMP=True`；`RiichiDecisionTeacherV3`，参数量10.80M。
- `--init-from`：8个`oracle_encoder`参数张量随机初始化，加载285项匹配权重，新optimizer/global_step=0/best_val_loss=inf，ignored=[]。
- `Scheduler=cosine | total_steps=22468 | warmup=1123 | min_lr_ratio=0.05`。
- `Epoch 1/2 | opp_frozen=True | trainable=5.65M` 已进入训练。
- `nvidia-smi`：显存使用 **1217MiB**、GPU util **97%**；shell记录 `FORMAL_1A_PID=28101`（`ps -p`显示为后台bash包装进程，日志正常由子python写入）。首批进度日志按5片间隔约几分钟后出现。

## 3. 监控/备份/验收待办（尚未完成）

1. 关注`train_1a.log`每5片一行：loss有限、val阶段到点出现、runtime在线；若异常/断连按最后完整分片last ckpt `--resume`（去掉init-from，其余参数一致）。
2. Ep1验证后复制`best_v3_stage1.pt→ep1_best.pt`并下载/外传43MB保险；这是Gemini明确要求的持久化动作。
3. 两Epoch结束后第一时间归档`teacher_v3_stage1.pt`（约43MB）、`train_summary_v3_stage1.json`、`train_1a.log`，核对权重SHA-256；然后跑全量分源test评估`eval_test_teacher_by_source.json`。
4. 1A→1B门禁：天凤全量test top1≥74.5%（<73止损不启动1B）、illegal_rate0、tenpai_auc_all≥.9630；同时检查雀魂test/aka5/near_tenpai与防守指标，不能只看总平均。
5. 只有1A通过后才按Runbook §4.3启动1B蒸馏；目前**1B尚未启动**。
