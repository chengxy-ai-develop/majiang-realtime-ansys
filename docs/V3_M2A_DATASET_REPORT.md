# V3 M2-A 数据验收报告（天凤15k + 雀魂王座15k）

> 时间：2026-12-20 18:21–18:22（Asia/Shanghai）；提取已结束且退出码0。  
> **口径警告**：新15k雀魂实际全部来自 `majsoul-throne-2026.tar`；原Runbook的“2024–2026”未真正跨年覆盖，已提交Gemini裁决是否接受为M2-A（见后续review文档）。本报告只记录事实，不把2026-only写成三年混合。

## 1. 雀魂王座提取结果

命令：`extract_v3_shards.py --hf-repo nikketryhard/tenhou-houou-mjai --sources majsoul --rooms throne --years 2026,2025,2024 --games-limit 15000 --workers 6 --chunk-games 32 --shard-size 100000 --shard-prefix ms_ --reset`。

- 本地开始16:14，结束18:20；提取+写盘总耗时 **7564.6s（126.0min）**。
- HF `majsoul-throne-2026.tar` 内达到 `games-limit 15000` 后停止，所以没有处理2025/2024；日志仅完成这一tar，meta `sources=["majsoul"]`、`shard_prefix="ms_"`。
- 接受 **15,000场**；`rejected_counts={}`、`duplicate_ids=0`、`duplicate_content=0`；SQLite去重 `majsoul:15000 games / 7,132,474 samples`。
- 总样本 **7,132,474**：train **5,688,803**（57片：0..55整片各100k + `train_ms_0056` 88,803）；val **749,220**（8片，最后49,220）；test **694,451**（7片，最后94,451）。
- 归档 `_artifacts/v3_m2_majsoul15k/v3_m2_majsoul15k_shards.zip`：**876,790,953 bytes**，SHA-256 **`0cac73e281730bbf979e83441cd7e7ccf31382151ded439487a5616a8028908c`**；72个npz + meta/progress，拆成 `majsoul15k.part00..07`各104,857,600 bytes + part08 37,930,153 bytes，清单 `_artifacts/v3_m2_majsoul15k/archive_manifest.json`。

### 新数据validator（`_artifacts/v3_m2_majsoul15k/validation_new.json`）

- **valid=true**，errors=[]，warnings=[]。
- 全量7,132,474条专家动作合法，`bad_expert_actions=0`。
- source_id全为majsoul=1、split/source分组与meta一致。
- 唯一game_hash：train11,973 / val1,568 / test1,459，合计恰 **15,000**；train-val、train-test、val-test交集全0。

## 2. 本地合并目录与总验收

`_artifacts/v3_m2_combined` 现有147个npz（旧天凤硬链接+新雀魂硬链接；meta分别另存`meta_tenhou15k.json`/`meta_majsoul15k.json`）：

| split | 天凤15k | 雀魂王座（2026） | 合计 | 分片数 |
|---|---:|---:|---:|---:|
| train | 5,773,560 | 5,688,803 | 11,462,363 | 59 + 57 = 116 |
| val | 706,832 | 749,220 | 1,456,052 | 8 + 8 = 16 |
| test | 712,371 | 694,451 | 1,406,822 | 8 + 7 = 15 |
| 合计 | 7,192,763 | 7,132,474 | **14,325,237** | 147 |

实际分片数116/16/15，与Runbook的估算“~118/16/16”略有差异，原因是两个数据集的样本数不被100,000整除；不是缺分片。有效训练样本是**11,462,363**（不含两个val与两个test）；不把总14.33M误写成训练样本数。

### 合并validator（`_artifacts/v3_m2_combined/validation_combined.json`）

- **valid=true**，errors=[]；仅warning为combined没有单一`meta_v3.json`（两来源meta分别保存，属预期）。
- 全部 **14,325,237** 条专家动作合法，`bad_expert_actions=0`。
- 唯一game_hash：train24,008 / val3,040 / test2,952，合计 **30,000**。
- 三对split的game_hash交集均为0，未发现跨split泄漏；`test_*`/`val_*`没有放进train通配。

## 3. 上传与下一步

- 新9个100MiB分卷正在上传到既有临时GitHub prerelease `m2-data-transfer-20261220`（id489840878）；日志 `_artifacts/m2_upload_majsoul_github.log`、状态 `_artifacts/m2_transfer_release.json`。上传完成后在Colab下载、重组并核对上述SHA256，再解压到 `/content/v3_m2_combined`（此时应train116/val16/test15，npz147）。
- 随后运行Gemini要求的2-in-1放行校验（Teacher ckpt、双源test各2048、illegal0）。
- **先等Gemini对“仅2026年”是否可接受给出裁决**；若接受则按已放行的Runbook正式1A；若要求跨年混合则必须先调整数据方案，不能把当前数据冒充2024–2026混合。
