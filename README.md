# 雀魂盘面实时识图（majiang-realtime-ansys）

从雀魂（Mahjong Soul）**16:9** 对局截图里读出盘面：四家牌河、自家手牌、副露、宝牌指示牌、局数、余牌和庄家自风。

当前有两条识别路线，以及一个收集训练切图的小工具：

| 入口 | 脚本 | 做什么 |
| --- | --- | --- |
| `start_hud.bat` | `riichi_tactical_hud/main_hud.py` | **攻防 HUD。** F2 抓主屏，YOLOv8s V3 + RapidOCR 识图，RiverReader V2（缺权重时 Mock）出听牌率/放铳率。详见 `riichi_tactical_hud/README.md`。 |
| `start_v3.bat` | `majsoul_local_vision_v3.py` | **离线主路线。** YOLOv8s ONNX 认牌 + RapidOCR 读局数/余牌，不调用云端。 |
| `start.bat` | `majsoul_vision_tester.py` | 云端对照。本地透视拉正后拼成一张图，交给视觉大模型输出 JSON。 |
| 直接运行 | `牌切图分析.py` | 从截图里框选单张牌面，存到 `native_tiles/`，供收集 37 类图鉴。 |

坐标全部按 **16:9** 画面归一化。窗口比例不是 16:9、或截进了窗口边框/任务栏时，牌河和手牌区域会偏。

## 环境

- Windows（界面用 Tkinter，剪贴板用 `ImageGrab`）
- Python 3.10+
- 依赖见 `requirements.txt`

```text
opencv-python
numpy
pillow
requests
onnxruntime
rapidocr-onnxruntime
```

安装：

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`start.bat` / `start_v3.bat` 固定调用项目目录下的 `.venv\Scripts\python.exe`。

ONNX Runtime 会优先用 `CUDAExecutionProvider`，没有 CUDA 时自动落到 CPU。状态栏会显示实际用的 provider。

攻防 HUD 共用这个 `.venv`。它额外依赖 PySide6、mss、pynput、psutil（见 `riichi_tactical_hud/requirements.txt`）。当前环境是 Python 3.13，`rapidocr-onnxruntime` 最高只能装到 1.2.3（1.3.20 要求 `<3.13`），接口与现有 V3 客户端相同，继续用已安装的 1.2.3。推理后端按 HUD README 换成了 `onnxruntime-directml`（本机无 CUDA 时走 DirectML，CPU 仍可用）。

## 权重

ONNX 和训练检查点不进 git。运行时只需要两份 ONNX，脚本会下载一次并硬链接到程序查找的路径：

| 文件 | 放到 |
| --- | --- |
| `majsoul_tile_yolov8s_v3.onnx` | 项目根、`model/`、`riichi_tactical_hud/` |
| `river_reader_static_v2.onnx` | `riichi_river_reader_ckpts/`、`riichi_tactical_hud/` |

两个地址内容相同，任选其一。默认先试 Hugging Face，失败再试 GitHub Release `weights-v1`。

```bash
.venv\Scripts\python.exe download_weights.py
.venv\Scripts\python.exe download_weights.py --source hf
.venv\Scripts\python.exe download_weights.py --source github
```

- GitHub：<https://github.com/chengxy-ai-develop/majiang-realtime-ansys/releases/tag/weights-v1>
- Hugging Face：<https://huggingface.co/chengxy-ai-develop/majiang-realtime-ansys>

`.pt` 检查点只留在本机训练目录，不发布。

## 离线识别（V3，推荐）

双击 `start_v3.bat`，或：

```bash
.venv\Scripts\python.exe majsoul_local_vision_v3.py
```

启动时如果项目根目录有 `majsoul_tile_yolov8s_v3.onnx`（约 43 MB），会自动加载。`model/` 里还有一份同名备份。也可以在界面里点「选择模型」。

用法：

1. 「打开16:9截图」，或先用 `Win+Shift+S` 截图再点「读取剪贴板」。
2. 默认置信度 `0.45`，可在 `0.10`–`0.80` 之间调，再点「重新识别」。
3. 左侧是检测框：绿框是正常牌，红框带 `*` 是立直横置牌。
4. 右侧「识别核对表」是可读结果，「标准 JSON」可点「复制JSON」。

一次推理会把 9 张切片（四家牌河、自家底栏、宝牌、三家副露）拼成一个 batch 送进 YOLO，局数和余牌用 RapidOCR 读青色字。

### 牌名

37 类，和模型类别顺序一致：

- 万 / 筒 / 索：`1m`–`9m`、`1p`–`9p`、`1s`–`9s`
- 赤宝牌：`0m` 赤五万、`0p` 赤五筒、`0s` 赤五索
- 字牌：`1z` 东、`2z` 南、`3z` 西、`4z` 北、`5z` 白、`6z` 发、`7z` 中
- 牌河里横放的立直宣言牌在牌名后加 `*`，例如 `1s*`

### JSON

```json
{
  "round": "南3局",
  "remaining_tiles": 15,
  "dealer": "bottom",
  "seat_winds": {
    "bottom": "东",
    "right": "南",
    "top": "西",
    "left": "北"
  },
  "dora_indicators": ["3z"],
  "self_hand": ["6m", "6m", "1p"],
  "melds": {
    "bottom": ["8s", "8s", "8s"],
    "right": [],
    "top": ["3m"],
    "left": []
  },
  "rivers": {
    "bottom": ["3z", "8s"],
    "right": ["1s", "7s", "1s*"],
    "top": ["3z", "1m"],
    "left": ["1s", "1z"]
  }
}
```

座位固定为画面方位，不是自风名：

- `bottom` 自家，`right` 下家，`top` 对家，`left` 上家
- `dealer` 是庄家所在方位。庄家靠中央风向盘的红色「東」用 HSV 判断，再按逆时针推出四家自风
- `remaining_tiles` 读不到时为 `-1`
- 自家底栏里较高、未横置的牌算手牌，其余算自家副露。副露目前是摊平的牌列表，没有按「吃 / 碰 / 杠」分组

## 云端对照

```bash
.venv\Scripts\python.exe majsoul_vision_tester.py
```

本地只做透视拉正和拼图（约 1160×840），牌面识别交给视觉模型。内置预设：

- 阿里云百炼 `qwen3-vl-plus` / `qwen3-vl-flash`（OpenAI 兼容）
- Google Gemini 原生 API
- 任意 OpenAI 兼容中转

界面里填 Base URL、模型名和 API Key。配置会写到项目根目录的 `vision_config.json`。

**不要把带真实 Key 的 `vision_config.json` 提交到 GitHub / Gitee。** 推送前删掉 `api_key`，或把该文件放进 `.gitignore`。

## 牌面收集

```bash
.venv\Scripts\python.exe 牌切图分析.py
```

打开 16:9 截图或剪贴板，切到自家手牌、四家牌河或宝牌区，用鼠标框白色牌面正脸（不要带 3D 厚边），输入牌名回车保存。文件落到 `native_tiles/`，同一牌名按 `_01`、`_02` 递增。可撤销上一张。

## 目录

```text
majsoul_local_vision_v3.py    离线识别客户端
majsoul_vision_tester.py      云端视觉模型对照客户端
牌切图分析.py                  单张牌面收集器
download_weights.py           从 Release 或 Hugging Face 拉取 ONNX
model/                        牌面 ONNX 的一份硬链接（下载后才有）
native_tiles/                 已收集的牌面切图
vision_config.json            云端 API 配置（含密钥，勿提交）
requirements.txt
start.bat / start_v3.bat
```

## 已知限制

- 只标定了雀魂默认 16:9 布局，改皮肤、改分辨率比例或截进窗口装饰都会错位。
- 牌河后处理会丢掉过暗的牌背、边缘半张牌和过细的 3D 厚度边；对家牌河顶部的白板厚边有专门过滤，极端角度仍可能漏牌或串行。
- 每家牌河最多保留一张立直横置牌（长宽比最大的那张）。
- 副露没有按面子分组，暗杠、加杠和横置牌不会单独标出。
