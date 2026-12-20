# 雀魂本地离线攻防 HUD（Majsoul Tactical HUD）

全离线运行的雀魂对局实时分析工具：一键热键截屏 → YOLOv8s V3 + RapidOCR 双线程并行识图 → RiverReaderNet V2 静态读牌河（Batch=3）→ 暗黑赛博 HUD 实时展示三家听牌率、高危待牌 Top-5、手牌放铳率、向听/进张牌效与战术防守标签。

## 一、目录文件说明

- `main_hud.py`：PySide6 暗黑赛博 HUD 主程序（支持完整面板 / 迷你置顶悬浮条切换、点击改牌 20ms 重算、复盘快照归档）
- `vision_engine.py`：YOLOv8s V3 9 切片离线识图 + RapidOCR 并行场况提取 + `mss` 毫秒级抓屏
- `risk_engine.py`：RiverReaderNet V2 静态特征组装与 ONNX 推理（未放入权重时自动启用 Mock 演示模式）
- `tile_utils.py`：37/34 牌面编码、极速向听数/进张（牌效）引擎与现物/筋/壁/绝张规则标签
- `requirements.txt`：Python 依赖清单
- `start_hud.bat`：Windows 一键启动脚本

## 二、快速部署（Windows）

### 1. 安装依赖
建议在 Python 3.10 / 3.11 环境下运行：
```bash
pip install -r requirements.txt
```
> **强烈推荐开启显卡硬解提速（耗时从 ~1.3s 降至 ~0.35s）**：
> ```bash
> pip uninstall -y onnxruntime
> pip install onnxruntime-directml
> ```
> DirectML 支持所有 Windows N 卡、A 卡及核显，无需安装 CUDA。

### 2. 放置 ONNX 模型权重
在仓库根目录执行 `python download_weights.py`。它从 Hugging Face 或 GitHub Release `weights-v1` 下载，并硬链接到本目录：
1. `majsoul_tile_yolov8s_v3.onnx`（已封版的 V3 离线识图模型）
2. `river_reader_static_v2.onnx`

> 若 `river_reader_static_v2.onnx` 还在训练中，直接启动客户端即可进入 **Mock 演示模式** 提前体验全流程；等模型训完拖入同目录后点击「加载 V2 模型」或重启即刻无缝生效。

### 3. 启动与实战热键
双击 `start_hud.bat` 或运行 `python main_hud.py`：
- **`F2`**：全局热键一键抓取主屏 16:9 画面并输出攻防报告
- **迷你悬浮条**：点击右上角「迷你悬浮条」可缩为半透明置顶窄条贴在游戏边缘，不挡牌桌
- **手动微调**：点击自家手牌区任意一张牌，可手动修正误识别并在 ~20ms 内瞬时重算放铳率
- **收藏复盘快照**：点击「收藏复盘快照」自动将原图、YOLO 检测图与完整 JSON 报告归档至 `snapshots/` 目录

### 4. V3 实验模型（可选）
- 将导出的 `decision_v3_stage1.onnx`、`decision_v3_stage1_ext3k.onnx`、`decision_v3_stage1_ext3k_frozen.onnx` 或 `decision_v3_stage1_smoke.onnx` 放入本目录后，HUD 会按 **V3 优先、V2 回退、无权重 Mock** 自动识别加载，也可通过「加载 V2/V3 模型」手动切换。
- V3 模式下会额外展示 37 维切牌推荐概率与手牌卡片标注（Stage 1 的 Q/分数头尚未训练，当前仅作占位展示）。详见 `../docs/V3_HUD_INTEGRATION.md`。
- 本机已部署的 15k 候选是 **Stage 1 条件发布版（Conditional Release）**：策略与工程门槛通过，但 wait Top-5 距豁免线仍差 0.006414 pp，不等于无保留全面达标。裁决、实机截图回归和已修复的快照 JSON 序列化缺陷见 `../docs/V3_15K_HUD_RELEASE_REPORT.md`；该权重被 `.gitignore` 排除，不随仓库分发。
