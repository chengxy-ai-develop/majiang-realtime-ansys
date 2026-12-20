# V3 M2-A 正式 1A Oracle Teacher 运行报告

> 状态：**Epoch 2训练中；按用户要求于20:48暂停Agent监控/新工作，未终止Colab训练**（Epoch1已于19:50训练并验证完毕、best已外部备份；恢复后先检查Epoch2是否自然完成，本文件尚不是最终训练结果）。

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

## 4. Epoch 1完成记录与外部备份（19:50–19:55）

- 训练全程 **116/116片**；最后一片日志 `step=11234 | loss=1.6570 (p=.7460,t=.1474,w=.2239,s=.0605) | lr=.000282105 | 70.04 min`，随后全量val到总时点76.55min（验证约6.5min）。全段loss/各分项有限，GPU稳定~97%util、显存约1.1–1.2GiB（周期监控），runtime顶部保持T4连接；终端面板偶发 `[disconnected]` 是前端终端socket断，重开Terminal并Ctrl+L即恢复，后台python（`pgrep` PID28104）持续训练、未重跑。
- **全量val（1,456,052条双源验证集，val_max_samples=0）**：`val_loss=1.6474`、`top1=0.7242`、`top3=0.9554`、`illegal=0.0000`、`tenpai_auc=0.963051999347606`，日志标注`[新最佳] 已保存 best_v3_stage1.pt`。该val是混源合并验证集，不等同于最终两个独立test门槛；正式Top1/AUC最终裁决须待全量分源test。
- **Ep1权重已立即锁定**：Colab `/content/m2a/stage1a_teacher/ep1_best.pt`及 `/content/m2a_stage1a_ep1_best.pt`，**43,313,186 bytes，SHA-256 `10fa45abaf4fa941df600c3eeb0bbfe6bf91ee71ee1efeead355a81c131a92b7`**。
- **已外传本机**：首次尝试覆盖旧名下载失败（Colab Files TypeError Failed to fetch），temp.sh重试8次均500、file.io/litterbox不可用；最后在Colab Files面板右键Refresh后发现新文件、下载原始唯一名 `m2a_stage1a_ep1_backup.tar.gz`（40,138,456 bytes）成功，保存 `_artifacts/v3_m2_stage1a/m2a_stage1a_ep1_backup.tar.gz`（归档SHA-256 `8a607e0997a34e8264ce1db3e333701abd6f1053d9a7458ae25e1fed3b97d1a1`）。解压到 `_artifacts/v3_m2_stage1a/ep1/`，内含ep1权重、到Epoch1结束附近的`train_1a.log`快照、放行gate的eval JSON/log；本地重新计算ep1权重SHA-256与Colab一致，满足“Ep1外部备份”要求。
- 19:50日志已进入 `--- Epoch 2/2 | opp_frozen=True | trainable=5.65M ---`（Teacher全程冻结读河是预期配置）。Epoch2 仍需约70min训练+6.5min验证，之后跑全量分源test评估。

## 5. 20:48暂停交接（用户要求保存状态后停止）

- **停止原因是用户要求暂停，不是训练报错**。最后一次成功读到的训练日志（20:38:01本地，UTC12:38:01）：
  - `PID 28104 python3 -u training/train_v3_stage1.py ...`存在，GPU显存1169MiB、util97%。
  - `Epoch 2 | shard 80/116 | step=18951 | loss=1.6378 (p=.7267,t=.1475,w=.2239,s=.0600) | lr=5.61148e-05 | 48.12 min`（Epoch2内已跑48.12min；分段loss从shard5 1.6481逐步降至1.6378，均有限；每片约0.6min，直线外推Epoch2训练约70min、再val约6.5min）。
- 20:48尝试最后一次读取时，Chrome Colab右侧从Terminal切到了Resources面板，CUA点击Terminal标签/重开终端暂未切回；截图Resources显示该GPU runtime活跃且GPU RAM1.1/15GB（统计截至约20:43）。**未观察到错误/NaN/退出，也未执行任何停止、断开或删除runtime操作；后台nohup训练应仍在运行。**
- 下次继续的第一步（只读检查）：确认 `cua.getCapabilities`/Chrome窗口，可能需要`ch8.activate()`恢复前台；若终端显示Resources点`Terminal`标签或关闭面板后点底部Terminal，等待连接/按Ctrl+L；不要在未确认前重启训练。也可用Colab Files刷新看`m2a/stage1a_teacher/train_summary_v3_stage1.json`/`teacher_v3_stage1.pt`是否出现。若runtime仍在，应已自然跑到Epoch2结束；若已断连且/content丢失，则本地只有Ep1备份+完整数据在临时GitHub release；可重新下载并从0/或找不到Ep1外部续训标准入口时重跑（不要假装resume成功）。
- 若Epoch2已完成：`train_summary_v3_stage1.json`应含两轮history、global_step≈22468、best_val_loss与mode teacher；`teacher_v3_stage1.pt`应由best复制。立即打包下载`teacher_v3_stage1.pt`/完整`train_1a.log`/summary（新唯一文件名，Files右键Refresh后下载；已证明原始唯一名可下，覆盖旧名易Failed to fetch），核SHA256；然后全量分源test eval（见handoff下一条命令）并按Gemini门槛决定1B。
- 本地已保存的Epoch1保险不变：`_artifacts/v3_m2_stage1a/m2a_stage1a_ep1_backup.tar.gz`（40,138,456 bytes，SHA256`8a607e09...d1a1`）及解压目录ep1；Ep1权重SHA256`10fa45...a92b7`。Git最新已提交状态为`ae51fe2`（本次暂停记录另commit）。
