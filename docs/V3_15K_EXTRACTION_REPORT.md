# V3 Stage 1 正式 15,000 场数据提取报告

- 日期：2026-12-20（Asia/Shanghai）
- 运行环境：Google Colab Pro，T4 High-RAM（15,360 MiB、8 vCPU）
- 分支/代码：`feat/decision-v3` @ `5da2f02`（提取时运行版本；后续仅新增文档/评估脚本，未改提取逻辑）
- 数据：Tenhou Houou `2026` + `2025`

## 1. 提取结果（已核对 `meta_v3.json`）

| 项目 | 结果 |
|---|---:|
| 处理场次 | **15,000**（2026：12,188 场 + 2025：2,812 场） |
| 总样本 | **7,192,763** |
| train | **5,773,560**（59 个分片，710.2 MB） |
| val | **706,832**（8 个分片，86.9 MB） |
| test | **712,371**（8 个分片，87.7 MB） |
| 分片总数/大小 | **75 个 `.npz`**，总计 **884.8 MB** |
| 总耗时 | **6,009.7 s = 100.2 min** |
| 其中 2026 tar | 12,188 场 / 81.2 min |
| 其中 2025 tar | 2,812 场 / 19.0 min |
| 抽样比例 / shard_size | 100% / 100,000 |
| meta 版本 | `static_v3`，action_dim 37，oracle_dim 37 |

验证输出（Colab cell 实际输出）：

```python
{'version': 'static_v3', 'games_processed': 15000, 'sample_percent': 100, 'shard_size': 100000,
 'shard_counts': {'train': 59, 'val': 8, 'test': 8},
 'sample_totals': {'train': 5773560, 'val': 706832, 'test': 712371},
 'total_samples': 7192763}
# npz_files 75 total_MB 884.8
# train 59 710.2 MB / val 8 86.9 MB / test 8 87.7 MB
```

提取命令（实际执行）：

```bash
python -u training/extract_v3_shards.py \
  --out-dir /content/shards_v3_formal15k \
  --years 2026,2025 --sample-percent 100 --games-limit 15000 \
  --shard-size 100000 --tmp-dir /content/tenhou_tmp_v3_formal15k --reset
```

## 2. 分片归档与快速恢复

- 归档：`/content/v3_formal15k_shards.zip`（T4 上生成后上传）
- 大小：**817,305,570 bytes（817.3 MB）**
- 内容：**77 个条目** = 75 个 `.npz` + `shards_v3_formal15k/meta_v3.json` + `shards_v3_formal15k/progress.json`
- SHA-256：`1b30d00e09dbdbc39e6da9df2eb09fe48554b59e9c4a100fc1053c7b516c2537`
- 临时下载地址：**https://temp.sh/dsLdv/v3_formal15k_shards.zip**
  - Temp.sh 页面显示 Expire Time：`2026-12-22 16:24:23`（备用前请先核对链接是否仍有效）
  - 该链接是 POST 下载页，不是直接 GET：`curl -L -sS -X POST <url> -o /content/v3_formal15k_shards.zip`
- 本地未保存 817 MB 全量副本（本地到 temp.sh 下载过慢，约 0.2 MB/s；已验证 33 MB 前无损坏）。**下一次若链接失效，只能重新提取（约 100 分钟）**；重新提取命令见上。
- `/content` 中的原始分片已随 runtime 删除而释放；不要在重启后假设旧 `/content` 仍然存在。

## 3. 本轮未做（按用户要求在此停止）

- **尚未开始正式 15k 训练**：没有 15k 的 checkpoint、test 评估或 ONNX。
- 训练方案与验收门槛见 [`V3_FORMAL_15K_PLAN.md`](V3_FORMAL_15K_PLAN.md)；下一步从 Phase 1A 开始。
- 删除 runtime 前已确认提取 cell 完成（绿色对勾）；随后执行 **Runtime → Disconnect and delete runtime**，释放 T4。
