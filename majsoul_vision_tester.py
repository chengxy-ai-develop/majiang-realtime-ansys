import base64
import json
import re
import threading
import time
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

import cv2
import numpy as np
import requests
from PIL import Image, ImageGrab, ImageTk

# ================= 1. 16:9 归一化 ROI 与牌河透视标定 =================
RIVER_QUADS = {
    "bottom": np.array([[0.392, 0.495], [0.612, 0.495], [0.642, 0.720], [0.362, 0.720]], dtype=np.float32),
    "right":  np.array([[0.585, 0.508], [0.578, 0.242], [0.742, 0.222], [0.768, 0.522]], dtype=np.float32),
    "top":    np.array([[0.600, 0.302], [0.398, 0.302], [0.384, 0.152], [0.614, 0.152]], dtype=np.float32),
    "left":   np.array([[0.415, 0.242], [0.408, 0.508], [0.238, 0.522], [0.265, 0.222]], dtype=np.float32),
}

RECT_ROIS = {
    "dora":         (0.008, 0.024, 0.155, 0.118),
    "center_round": (0.464, 0.352, 0.534, 0.394),
    "center_rem":   (0.464, 0.390, 0.534, 0.430),
    "self_hand":    (0.105, 0.850, 0.670, 0.992),
    "self_melds":   (0.692, 0.860, 0.960, 0.975),
    "meld_top":     (0.160, 0.018, 0.410, 0.088),
    "meld_left":    (0.085, 0.520, 0.190, 0.800),
    "meld_right":   (0.810, 0.130, 0.910, 0.460),
}

SEAT_WIND_BOXES = {
    "bottom": (0.408, 0.455, 0.438, 0.496),
    "right":  (0.553, 0.455, 0.583, 0.496),
    "top":    (0.548, 0.295, 0.578, 0.332),
    "left":   (0.417, 0.295, 0.447, 0.332),
}

DEFAULT_PROMPT = """你是专业的日本立直麻将（雀魂）视觉识别引擎。这张图片是由雀魂16:9截图经过本地透视拉正和旋正后拼接而成的纯正向2D牌面拼图。
请严格识别图中每个标注区域的信息，并仅输出一个合法的 JSON 对象（不要输出任何解释或额外文字）。

【牌名编码规范】
- 万子：1m ~ 9m，赤宝牌五万：0m
- 筒子：1p ~ 9p，赤宝牌五筒：0p（注意：雀魂普通5p是4黑点+中间1红点，赤5p是全红5点）
- 索子：1s ~ 9s，赤宝牌五索：0s（注意：赤5s全红，普通5s仅中间1根红）
- 字牌：东=1z, 南=2z, 西=3z, 北=4z, 白=5z, 发=6z, 中=7z
- 牌背/暗牌/空区域忽略，不要编造不存在的牌。

【阅读顺序与立直规则】
1. 四家牌河（River Bottom / Right / Top / Left）已经全部旋正：请严格按【从左到右、从上到下】逐行输出。
2. 如果牌河中某张牌明显是【横着放】的（宽明显大于高），说明是立直宣言牌，请在该牌名末尾加星号，例如 "1s*"。
3. 副露区（Melds）如果没有明牌则输出空数组 []；若有明牌，按从左到右逐组输出，例如 [["8s","8s","8s"], ["7z","7z","7z"]]。

【严格 JSON 输出格式】
{
  "round": "南3局",
  "remaining_tiles": 15,
  "dora_indicators": ["3z"],
  "self_hand": ["6m", "6m", "1p"],
  "melds": {
    "bottom": [["8s", "8s", "8s"]],
    "right": [],
    "top": [["3m", "1m", "2m"]],
    "left": []
  },
  "rivers": {
    "bottom": ["3z", "8s"],
    "right": ["1s", "7s", "1s*"],
    "top": ["3z", "1m"],
    "left": ["1s", "1z"]
  }
}"""

MODEL_PRESETS = {
    "阿里云百炼 - Qwen3-VL-Plus (推荐)": {
        "protocol": "openai",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen3-vl-plus",
        "disable_thinking": True,
        "json_mode": True,
    },
    "阿里云百炼 - Qwen3-VL-Flash (极速低价)": {
        "protocol": "openai",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen3-vl-flash",
        "disable_thinking": True,
        "json_mode": True,
    },
    "Google Gemini 原生API - Flash": {
        "protocol": "gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
        "model": "gemini-3.8-flash",
        "disable_thinking": True,
        "json_mode": True,
    },
    "OpenAI / 通用兼容中转站": {
        "protocol": "openai",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "disable_thinking": False,
        "json_mode": True,
    },
}

CONFIG_FILE = Path("vision_config.json")


# ================= 2. 本地 OpenCV 图像处理模块 =================
def crop_norm(img: np.ndarray, box: tuple) -> np.ndarray:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)
    return img[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]


def warp_river(img: np.ndarray, quad_norm: np.ndarray, out_w: int = 360, out_h: int = 240) -> np.ndarray:
    h, w = img.shape[:2]
    src = quad_norm.copy()
    src[:, 0] *= w
    src[:, 1] *= h
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (out_w, out_h))


def detect_seat_winds(img: np.ndarray) -> dict:
    """零 OCR 检测红底「東」庄家位，逆时针推算四家自风"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    red_mask = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 120, 100), (10, 255, 255)),
        cv2.inRange(hsv, (165, 120, 100), (180, 255, 255)),
    )
    ratios = {seat: float((crop_norm(red_mask, box) > 0).mean()) for seat, box in SEAT_WIND_BOXES.items()}
    dealer = max(ratios, key=ratios.get)
    order = ["bottom", "right", "top", "left"]
    wind_names = ["东", "南", "西", "北"]
    d_idx = order.index(dealer)
    return {
        "dealer": dealer,
        "seat_winds": {order[(d_idx + i) % 4]: wind_names[i] for i in range(4)},
        "red_ratios": {k: round(v, 3) for k, v in ratios.items()},
    }


def resize_fit(img: np.ndarray, max_w: int, max_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((max_h, max_w, 3), dtype=np.uint8)
    scale = min(max_w / w, max_h / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
    return cv2.resize(img, (nw, nh), interpolation=interp)


def build_composite_image(bgr_img: np.ndarray) -> tuple[np.ndarray, dict, float]:
    """将 16:9 雀魂原图转换为 1160x840 纯正向高清 2D 拼图，同时返回 HSV 庄家自风与耗时(ms)"""
    t0 = time.perf_counter()
    wind_info = detect_seat_winds(bgr_img)

    canvas = np.full((840, 1160, 3), 26, dtype=np.uint8)

    def place(patch, x, y, box_w, box_h, title, border_col=(90, 160, 220)):
        fitted = resize_fit(patch, box_w, box_h)
        fh, fw = fitted.shape[:2]
        canvas[y:y + fh, x:x + fw] = fitted
        cv2.rectangle(canvas, (x - 1, y - 1), (x + fw, y + fh), border_col, 1)
        cv2.putText(canvas, title, (x, y - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 235, 235), 1, cv2.LINE_AA)

    # 左侧 2x2：四家牌河（360x240，全正向，按序从左到右从上到下）
    river_layout = [
        ("River Bottom (Self)", "bottom", 20, 30),
        ("River Right (Shimo)", "right", 400, 30),
        ("River Top (Toimen)", "top", 20, 305),
        ("River Left (Kami)", "left", 400, 305),
    ]
    for title, seat, x, y in river_layout:
        warped = warp_river(bgr_img, RIVER_QUADS[seat], out_w=360, out_h=240)
        place(warped, x, y, 360, 240, title, (0, 165, 255))

    # 右侧：中央局数/余牌（放大高清晰）、宝牌指示牌、四家副露
    rx = 785
    rnd = crop_norm(bgr_img, RECT_ROIS["center_round"])
    rem = crop_norm(bgr_img, RECT_ROIS["center_rem"])
    place(rnd, rx, 30, 170, 56, "Center Round", (255, 255, 0))
    place(rem, rx + 185, 30, 170, 56, "Remaining Tiles", (255, 220, 0))

    dora = crop_norm(bgr_img, RECT_ROIS["dora"])
    place(dora, rx, 120, 355, 85, "Dora Indicators", (0, 255, 255))

    self_melds = crop_norm(bgr_img, RECT_ROIS["self_melds"])
    place(self_melds, rx, 240, 355, 80, "Melds Bottom (Self)", (80, 255, 120))

    meld_top = cv2.rotate(crop_norm(bgr_img, RECT_ROIS["meld_top"]), cv2.ROTATE_180)
    place(meld_top, rx, 355, 355, 72, "Melds Top (Toimen)", (255, 120, 255))

    meld_left = cv2.rotate(crop_norm(bgr_img, RECT_ROIS["meld_left"]), cv2.ROTATE_90_COUNTERCLOCKWISE)
    place(meld_left, rx, 460, 170, 85, "Melds Left", (200, 120, 255))

    meld_right = cv2.rotate(crop_norm(bgr_img, RECT_ROIS["meld_right"]), cv2.ROTATE_90_CLOCKWISE)
    place(meld_right, rx + 185, 460, 170, 85, "Melds Right", (200, 120, 255))

    # 底部通栏：自家手牌
    hand = crop_norm(bgr_img, RECT_ROIS["self_hand"])
    place(hand, 20, 595, 1120, 225, "Self Hand (Upright)", (0, 240, 80))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return canvas, wind_info, elapsed_ms


def bgr_to_jpeg_b64(bgr_img: np.ndarray, quality: int = 92) -> str:
    ok, buf = cv2.imencode(".jpg", bgr_img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    assert ok, "JPEG 编码失败"
    return base64.b64encode(buf.tobytes()).decode("utf-8")


# ================= 3. 通用云端视觉 API 调用层 =================
def call_vision_api(
    bgr_img: np.ndarray,
    protocol: str,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    proxy: str = "",
    disable_thinking: bool = True,
    json_mode: bool = True,
    timeout: int = 60,
) -> dict:
    b64 = bgr_to_jpeg_b64(bgr_img, quality=92)
    proxies = {"http": proxy, "https": proxy} if proxy.strip() else None
    t0 = time.perf_counter()

    if protocol == "openai":
        url = base_url.strip().rstrip("/")
        if not url.endswith("/chat/completions"):
            url += "/chat/completions"

        headers = {
            "Authorization": f"Bearer {api_key.strip()}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model.strip(),
            "temperature": 0.0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "high"},
                        },
                    ],
                }
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if disable_thinking:
            # 阿里云百炼 Qwen3-VL 等支持关闭思考模式大幅提速
            payload["enable_thinking"] = False

        resp = requests.post(url, headers=headers, json=payload, proxies=proxies, timeout=timeout)
        elapsed_s = time.perf_counter() - t0
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:800]}")
        data = resp.json()
        raw_text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        usage_str = f"in={usage.get('prompt_tokens', '?')} / out={usage.get('completion_tokens', '?')}"
        return {"raw_text": raw_text, "elapsed_s": elapsed_s, "usage": usage_str}

    elif protocol == "gemini":
        url = f"{base_url.strip().rstrip('/')}/models/{model.strip()}:generateContent?key={api_key.strip()}"
        gen_cfg = {"temperature": 0.0}
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"
        if disable_thinking:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}

        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                    ]
                }
            ],
            "generationConfig": gen_cfg,
        }
        resp = requests.post(url, json=payload, proxies=proxies, timeout=timeout)
        elapsed_s = time.perf_counter() - t0
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:800]}")
        data = resp.json()
        parts = data["candidates"][0]["content"]["parts"]
        raw_text = "".join(p.get("text", "") for p in parts if "text" in p)
        usage = data.get("usageMetadata", {})
        usage_str = f"in={usage.get('promptTokenCount', '?')} / out={usage.get('candidatesTokenCount', '?')}"
        return {"raw_text": raw_text, "elapsed_s": elapsed_s, "usage": usage_str}

    else:
        raise ValueError(f"未知协议类型: {protocol}")


def extract_json_obj(raw_text: str):
    txt = raw_text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, flags=re.S)
    if m:
        txt = m.group(1)
    return json.loads(txt)


def format_readable_report(parsed: dict, wind_info: dict) -> str:
    lines = []
    lines.append(f"【场况】 局数: {parsed.get('round', '?')} | 余牌: {parsed.get('remaining_tiles', '?')}")
    lines.append(
        f"【自风(本地HSV)】 庄家: {wind_info['dealer']} | "
        f"下家:{wind_info['seat_winds']['right']} 对家:{wind_info['seat_winds']['top']} "
        f"上家:{wind_info['seat_winds']['left']} 自家:{wind_info['seat_winds']['bottom']}"
    )
    lines.append(f"【宝牌指示】 {' '.join(parsed.get('dora_indicators', []))}")
    hand = parsed.get("self_hand", [])
    lines.append(f"【自家手牌 ({len(hand)}张)】 {' '.join(hand)}")
    lines.append("-" * 52)
    melds = parsed.get("melds", {})
    rivers = parsed.get("rivers", {})
    seat_cn = {"bottom": "自家(bottom)", "right": "下家(right) ", "top": "对家(top)   ", "left": "上家(left)  "}
    for s in ["bottom", "right", "top", "left"]:
        r_list = rivers.get(s, [])
        m_list = melds.get(s, [])
        m_str = " | ".join([" ".join(g) if isinstance(g, list) else str(g) for g in m_list]) if m_list else "无"
        lines.append(f"{seat_cn[s]} 牌河({len(r_list):2d}张): {' '.join(r_list)}")
        lines.append(f"              副露: {m_str}")
    return "\n".join(lines)


# ================= 4. Tkinter 可视化测试客户端 =================
class MajsoulVisionApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("雀魂识图测试客户端 - 本地拉正拼图 + 多模型云端 API 验证")
        self.root.geometry("1380x880")
        self.root.minsize(1160, 740)

        self.orig_bgr = None
        self.comp_bgr = None
        self.wind_info = None
        self.local_ms = 0.0
        self.last_json_text = ""

        self._build_ui()
        self._load_config()

    def _build_ui(self):
        # 顶部：模型与 API 配置栏
        cfg_frame = ttk.LabelFrame(self.root, text="云端视觉 API 配置（可自由切换不同模型测试）", padding=8)
        cfg_frame.pack(fill="x", padx=10, pady=(8, 4))

        row1 = ttk.Frame(cfg_frame)
        row1.pack(fill="x", pady=2)
        ttk.Label(row1, text="快捷预设:").pack(side="left")
        self.preset_var = tk.StringVar(value=list(MODEL_PRESETS.keys())[0])
        preset_cb = ttk.Combobox(row1, textvariable=self.preset_var, values=list(MODEL_PRESETS.keys()), width=32, state="readonly")
        preset_cb.pack(side="left", padx=(4, 12))
        preset_cb.bind("<<ComboboxSelected>>", self._on_preset_change)

        ttk.Label(row1, text="协议:").pack(side="left")
        self.proto_var = tk.StringVar(value="openai")
        ttk.Combobox(row1, textvariable=self.proto_var, values=["openai", "gemini"], width=9, state="readonly").pack(side="left", padx=(4, 12))

        ttk.Label(row1, text="模型名称:").pack(side="left")
        self.model_var = tk.StringVar(value="qwen3-vl-plus")
        ttk.Entry(row1, textvariable=self.model_var, width=26).pack(side="left", padx=(4, 12))

        self.no_think_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(row1, text="关闭思考模式(提速)", variable=self.no_think_var).pack(side="left", padx=6)

        self.json_mode_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(row1, text="强制JSON输出", variable=self.json_mode_var).pack(side="left", padx=6)

        ttk.Button(row1, text="保存配置", command=self._save_config).pack(side="right", padx=4)

        row2 = ttk.Frame(cfg_frame)
        row2.pack(fill="x", pady=(4, 0))
        ttk.Label(row2, text="Base URL:").pack(side="left")
        self.url_var = tk.StringVar(value="https://dashscope.aliyuncs.com/compatible-mode/v1")
        ttk.Entry(row2, textvariable=self.url_var, width=48).pack(side="left", padx=(4, 10))

        ttk.Label(row2, text="API Key:").pack(side="left")
        self.key_var = tk.StringVar(value="")
        self.key_entry = ttk.Entry(row2, textvariable=self.key_var, width=32, show="*")
        self.key_entry.pack(side="left", padx=(4, 4))
        self.show_key = False
        ttk.Button(row2, text="显/隐", width=5, command=self._toggle_key).pack(side="left", padx=(0, 10))

        ttk.Label(row2, text="代理(可选):").pack(side="left")
        self.proxy_var = tk.StringVar(value="")
        ttk.Entry(row2, textvariable=self.proxy_var, width=22).pack(side="left", padx=4)

        # 中部操作栏
        act_frame = ttk.Frame(self.root, padding=(10, 4))
        act_frame.pack(fill="x")
        ttk.Button(act_frame, text="1. 打开本地截图", command=self._open_file).pack(side="left", padx=(0, 6))
        ttk.Button(act_frame, text="读取剪贴板截图", command=self._from_clipboard).pack(side="left", padx=(0, 12))

        ttk.Label(act_frame, text="发送模式:").pack(side="left")
        self.send_mode_var = tk.StringVar(value="composite")
        ttk.Radiobutton(act_frame, text="本地拉正拼图(推荐)", variable=self.send_mode_var, value="composite", command=self._refresh_preview).pack(side="left", padx=4)
        ttk.Radiobutton(act_frame, text="原始截图(A/B对比)", variable=self.send_mode_var, value="original", command=self._refresh_preview).pack(side="left", padx=(4, 14))

        self.run_btn = ttk.Button(act_frame, text="▶ 2. 调用云端API识别", command=self._start_recognition)
        self.run_btn.pack(side="left", padx=(0, 8))
        ttk.Button(act_frame, text="保存拉正拼图", command=self._save_composite).pack(side="left", padx=4)
        ttk.Button(act_frame, text="复制JSON", command=self._copy_json).pack(side="left", padx=4)

        self.status_var = tk.StringVar(value="就绪：请先打开一张 16:9 雀魂截图或从剪贴板读取。")
        ttk.Label(act_frame, textvariable=self.status_var, foreground="#0066cc").pack(side="right")

        # 主体左右分栏
        paned = ttk.PanedWindow(self.root, orient="horizontal")
        paned.pack(fill="both", expand=True, padx=10, pady=(2, 10))

        # 左侧图像预览
        left_frame = ttk.LabelFrame(paned, text="图像预览（当前将发送给 API 的画面）", padding=6)
        paned.add(left_frame, weight=3)
        self.preview_label = ttk.Label(left_frame, text="暂无图片\n\n支持 16:9 雀魂截图或 Win+Shift+S 剪贴板读取", anchor="center")
        self.preview_label.pack(fill="both", expand=True)
        self.preview_label.bind("<Configure>", lambda e: self._refresh_preview())

        # 右侧多标签页结果面板
        right_frame = ttk.Notebook(paned)
        paned.add(right_frame, weight=2)

        tab_report = ttk.Frame(right_frame, padding=6)
        self.report_text = scrolledtext.ScrolledText(tab_report, font=("Consolas", 10), wrap="word")
        self.report_text.pack(fill="both", expand=True)
        right_frame.add(tab_report, text="识别核对表 (易读)")

        tab_json = ttk.Frame(right_frame, padding=6)
        self.json_text = scrolledtext.ScrolledText(tab_json, font=("Consolas", 10), wrap="word")
        self.json_text.pack(fill="both", expand=True)
        right_frame.add(tab_json, text="原始 JSON 输出")

        tab_prompt = ttk.Frame(right_frame, padding=6)
        self.prompt_text = scrolledtext.ScrolledText(tab_prompt, font=("Consolas", 9), wrap="word")
        self.prompt_text.insert("1.0", DEFAULT_PROMPT)
        self.prompt_text.pack(fill="both", expand=True)
        right_frame.add(tab_prompt, text="识别提示词 (可编辑)")

    def _toggle_key(self):
        self.show_key = not self.show_key
        self.key_entry.config(show="" if self.show_key else "*")

    def _on_preset_change(self, _event=None):
        p = MODEL_PRESETS[self.preset_var.get()]
        self.proto_var.set(p["protocol"])
        self.url_var.set(p["base_url"])
        self.model_var.set(p["model"])
        self.no_think_var.set(p["disable_thinking"])
        self.json_mode_var.set(p["json_mode"])

    def _save_config(self):
        cfg = {
            "preset": self.preset_var.get(),
            "protocol": self.proto_var.get(),
            "base_url": self.url_var.get(),
            "api_key": self.key_var.get(),
            "model": self.model_var.get(),
            "proxy": self.proxy_var.get(),
            "disable_thinking": self.no_think_var.get(),
            "json_mode": self.json_mode_var.get(),
        }
        CONFIG_FILE.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
        self.status_var.set(f"配置已保存到 {CONFIG_FILE.name}")

    def _load_config(self):
        if not CONFIG_FILE.exists():
            return
        try:
            cfg = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            if cfg.get("preset") in MODEL_PRESETS:
                self.preset_var.set(cfg["preset"])
            self.proto_var.set(cfg.get("protocol", "openai"))
            self.url_var.set(cfg.get("base_url", ""))
            self.key_var.set(cfg.get("api_key", ""))
            self.model_var.set(cfg.get("model", ""))
            self.proxy_var.set(cfg.get("proxy", ""))
            self.no_think_var.set(cfg.get("disable_thinking", True))
            self.json_mode_var.set(cfg.get("json_mode", True))
        except Exception:
            pass

    def _load_bgr_image(self, bgr: np.ndarray, source_name: str):
        self.orig_bgr = bgr
        self.comp_bgr, self.wind_info, self.local_ms = build_composite_image(bgr)
        self._refresh_preview()
        w = self.wind_info
        self.status_var.set(
            f"已加载 {source_name} | 本地拉正耗时: {self.local_ms:.1f}ms | HSV庄家: {w['dealer']}"
        )
        self.report_text.delete("1.0", "end")
        self.report_text.insert(
            "end",
            f"本地预处理完成（耗时 {self.local_ms:.1f} ms）\n"
            f"HSV 庄家检测: {w['dealer']} | 自风: {w['seat_winds']}\n\n"
            "点击上方「▶ 2. 调用云端API识别」开始测试当前模型。\n",
        )

    def _open_file(self):
        path = filedialog.askopenfilename(
            title="选择雀魂 16:9 截图",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.webp"), ("All files", "*.*")],
        )
        if not path:
            return
        # 支持中文路径读取
        data = np.fromfile(path, dtype=np.uint8)
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if bgr is None:
            messagebox.showerror("错误", "无法解析该图片文件。")
            return
        self._load_bgr_image(bgr, Path(path).name)

    def _from_clipboard(self):
        try:
            clip = ImageGrab.grabclipboard()
        except Exception as e:
            messagebox.showerror("剪贴板读取失败", str(e))
            return
        if isinstance(clip, Image.Image):
            rgb = np.array(clip.convert("RGB"))
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            self._load_bgr_image(bgr, "剪贴板截图")
        else:
            messagebox.showwarning("提示", "剪贴板中没有检测到图片，请先截图后再试。")

    def _refresh_preview(self):
        target = self.comp_bgr if self.send_mode_var.get() == "composite" else self.orig_bgr
        if target is None:
            return
        lw = max(320, self.preview_label.winfo_width() - 10)
        lh = max(240, self.preview_label.winfo_height() - 10)
        rgb = cv2.cvtColor(resize_fit(target, lw, lh), cv2.COLOR_BGR2RGB)
        img_tk = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.preview_label.configure(image=img_tk, text="")
        self.preview_label.image = img_tk

    def _save_composite(self):
        if self.comp_bgr is None:
            messagebox.showwarning("提示", "请先加载一张截图。")
            return
        path = filedialog.asksaveasfilename(defaultextension=".jpg", initialfile="majsoul_composite.jpg")
        if path:
            ok, buf = cv2.imencode(".jpg", self.comp_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            if ok:
                buf.tofile(path)
                self.status_var.set(f"拼图已保存至 {Path(path).name}")

    def _copy_json(self):
        if not self.last_json_text:
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(self.last_json_text)
        self.status_var.set("已复制 JSON 到剪贴板")

    def _start_recognition(self):
        if self.comp_bgr is None:
            messagebox.showwarning("提示", "请先打开截图或读取剪贴板图片。")
            return
        if not self.key_var.get().strip():
            messagebox.showwarning("缺少 API Key", "请先在顶部填入对应的 API Key。")
            return

        target_img = self.comp_bgr if self.send_mode_var.get() == "composite" else self.orig_bgr
        mode_tag = "拉正拼图" if self.send_mode_var.get() == "composite" else "原始截图"
        prompt = self.prompt_text.get("1.0", "end").strip()

        self.run_btn.config(state="disabled")
        self.status_var.set(f"正在调用 {self.model_var.get()} ({mode_tag})，请稍候...")

        def worker():
            try:
                res = call_vision_api(
                    bgr_img=target_img,
                    protocol=self.proto_var.get(),
                    base_url=self.url_var.get(),
                    api_key=self.key_var.get(),
                    model=self.model_var.get(),
                    prompt=prompt,
                    proxy=self.proxy_var.get(),
                    disable_thinking=self.no_think_var.get(),
                    json_mode=self.json_mode_var.get(),
                )
                self.root.after(0, lambda: self._on_success(res, mode_tag))
            except Exception as exc:
                self.root.after(0, lambda: self._on_error(str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _on_success(self, res: dict, mode_tag: str):
        self.run_btn.config(state="normal")
        raw = res["raw_text"]
        self.status_var.set(
            f"完成 [{self.model_var.get()} | {mode_tag}] | 本地 {self.local_ms:.1f}ms + API {res['elapsed_s']:.2f}s | Token: {res['usage']}"
        )

        self.json_text.delete("1.0", "end")
        self.report_text.delete("1.0", "end")

        try:
            parsed = extract_json_obj(raw)
            # 合并本地 HSV 庄家自风，形成最终完整盘面 JSON
            parsed["dealer_local_hsv"] = self.wind_info["dealer"]
            parsed["seat_winds_local_hsv"] = self.wind_info["seat_winds"]
            pretty = json.dumps(parsed, indent=2, ensure_ascii=False)
            self.last_json_text = pretty
            self.json_text.insert("end", pretty)

            report = format_readable_report(parsed, self.wind_info)
            header = f"模型: {self.model_var.get()} ({mode_tag}) | 耗时: {res['elapsed_s']:.2f}s | Token: {res['usage']}\n{'='*52}\n"
            self.report_text.insert("end", header + report)
        except Exception as e:
            self.last_json_text = raw
            self.json_text.insert("end", raw)
            self.report_text.insert("end", f"JSON 解析失败 ({e})，请查看「原始 JSON 输出」标签页：\n\n{raw}")

    def _on_error(self, err_msg: str):
        self.run_btn.config(state="normal")
        self.status_var.set("API 调用失败，请检查 Key / 网络 / 代理设置")
        self.report_text.delete("1.0", "end")
        self.report_text.insert("end", f"调用报错：\n{err_msg}")


if __name__ == "__main__":
    root = tk.Tk()
    app = MajsoulVisionApp(root)
    root.mainloop()
