import json
import re
import threading
import time
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageGrab, ImageTk
from rapidocr_onnxruntime import RapidOCR

# ================= 1. 基础配置与 16:9 标定坐标 =================
CLASS_NAMES = [
    "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "0m",
    "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "0p",
    "1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "0s",
    "1z", "2z", "3z", "4z", "5z", "6z", "7z",
]

RIVER_QUADS = {
    "bottom": np.array([[0.392, 0.495], [0.612, 0.495], [0.642, 0.720], [0.362, 0.720]], dtype=np.float32),
    "right":  np.array([[0.585, 0.508], [0.578, 0.242], [0.742, 0.222], [0.768, 0.522]], dtype=np.float32),
    "top":    np.array([[0.600, 0.302], [0.398, 0.302], [0.384, 0.152], [0.614, 0.152]], dtype=np.float32),
    "left":   np.array([[0.415, 0.242], [0.408, 0.508], [0.238, 0.522], [0.265, 0.222]], dtype=np.float32),
}

RECT_ROIS = {
    "dora":         (0.008, 0.024, 0.155, 0.118),
    "center_round": (0.452, 0.348, 0.548, 0.398),
    "center_rem":   (0.464, 0.390, 0.534, 0.430),
    "self_bottom":  (0.105, 0.845, 0.968, 0.995),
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

DEFAULT_ONNX = Path("majsoul_tile_yolov8s_v3.onnx")


# ================= 2. 轻量纯 ONNX YOLOv8 批量推理引擎 =================
class YoloOnnxEngine:
    def __init__(self, onnx_path: str, imgsz: int = 640):
        self.imgsz = imgsz
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        avail = ort.get_available_providers()
        use_providers = [p for p in providers if p in avail] or ["CPUExecutionProvider"]
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=use_providers)
        self.input_name = self.session.get_inputs()[0].name
        self.provider = self.session.get_providers()[0]

    def _letterbox(self, bgr: np.ndarray):
        h, w = bgr.shape[:2]
        r = min(self.imgsz / h, self.imgsz / w)
        nw, nh = int(round(w * r)), int(round(h * r))
        dw, dh = (self.imgsz - nw) / 2.0, (self.imgsz - nh) / 2.0
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0
        return rgb, (r, left, top, w, h)

    def predict_batch(self, imgs_bgr: list[np.ndarray], conf_thres: float = 0.28, iou_thres: float = 0.45):
        """将多张切片拼成 1 个 Batch 一次性推理，大幅压缩 CPU 耗时"""
        batch_arr = []
        metas = []
        for im in imgs_bgr:
            arr, meta = self._letterbox(im)
            batch_arr.append(arr)
            metas.append(meta)

        inp = np.stack(batch_arr, axis=0)
        outputs = self.session.run(None, {self.input_name: inp})[0]  # (B, 4+37, 8400)

        results = []
        for i, meta in enumerate(metas):
            r, pad_l, pad_t, orig_w, orig_h = meta
            pred = outputs[i].T  # (8400, 41)
            scores = pred[:, 4:]
            cls_ids = np.argmax(scores, axis=1)
            confs = scores[np.arange(len(scores)), cls_ids]
            mask = confs >= conf_thres
            if not np.any(mask):
                results.append([])
                continue

            pred_f = pred[mask]
            cls_f = cls_ids[mask]
            confs_f = confs[mask]

            cx, cy, bw, bh = pred_f[:, 0], pred_f[:, 1], pred_f[:, 2], pred_f[:, 3]
            x1 = np.clip((cx - bw / 2.0 - pad_l) / r, 0, orig_w)
            y1 = np.clip((cy - bh / 2.0 - pad_t) / r, 0, orig_h)
            x2 = np.clip((cx + bw / 2.0 - pad_l) / r, 0, orig_w)
            y2 = np.clip((cy + bh / 2.0 - pad_t) / r, 0, orig_h)

            boxes_xywh = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
            idxs = cv2.dnn.NMSBoxes(boxes_xywh, confs_f.tolist(), conf_thres, iou_thres)
            dets = []
            if len(idxs) > 0:
                for k in np.array(idxs).flatten().tolist():
                    bx1, by1, bx2, by2 = float(x1[k]), float(y1[k]), float(x2[k]), float(y2[k])
                    w_box, h_box = bx2 - bx1, by2 - by1
                    if w_box < 12 or h_box < 12:
                        continue
                    cid = int(cls_f[k])
                    dets.append({
                        "tile": CLASS_NAMES[cid],
                        "conf": round(float(confs_f[k]), 2),
                        "ratio": w_box / max(h_box, 1.0),
                        "sideways": bool((w_box / max(h_box, 1.0)) > 1.28),
                        "cx": (bx1 + bx2) / 2.0,
                        "cy": (by1 + by2) / 2.0,
                        "w": w_box,
                        "h": h_box,
                        "box": (int(bx1), int(by1), int(bx2), int(by2)),
                    })
            results.append(dets)
        return results


# ================= 3. 图像处理、OCR 与盘面后处理 =================
def crop_norm(img: np.ndarray, box: tuple) -> np.ndarray:
    h, w = img.shape[:2]
    return img[int(box[1] * h):int(box[3] * h), int(box[0] * w):int(box[2] * w)]


def warp_river(img: np.ndarray, quad_norm: np.ndarray, out_w: int = 360, out_h: int = 240) -> np.ndarray:
    h, w = img.shape[:2]
    src = quad_norm.copy()
    src[:, 0] *= w
    src[:, 1] *= h
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (out_w, out_h))


def detect_seat_winds(img: np.ndarray) -> dict:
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
    }


def ocr_cyan_text(ocr_engine: RapidOCR, crop_bgr: np.ndarray) -> str:
    """原图 2.5 倍放大 + 暗底留白直接识别，避免 Otsu 二值化破坏青色字体笔画"""
    up = cv2.resize(crop_bgr, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    bg_col = [int(c) for c in np.median(up.reshape(-1, 3), axis=0)]
    padded = cv2.copyMakeBorder(up, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=bg_col)
    res, _ = ocr_engine(padded, use_cls=False)
    if res:
        txt = "".join(item[1] for item in res).strip()
        if txt:
            return txt
    # 兜底：高亮度青色像素反色黑字
    bg_max = np.maximum(up[:, :, 0], up[:, :, 1])
    _, bin_inv = cv2.threshold(bg_max, 115, 255, cv2.THRESH_BINARY_INV)
    fb = cv2.copyMakeBorder(cv2.cvtColor(bin_inv, cv2.COLOR_GRAY2BGR), 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    res2, _ = ocr_engine(fb, use_cls=False)
    return "".join(item[1] for item in res2).strip() if res2 else ""


def postprocess_and_draw(crop_bgr: np.ndarray, dets: list, mode: str = "line", is_top_river: bool = False):
    h, w = crop_bgr.shape[:2]
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    vis = crop_bgr.copy()
    filtered = []

    for d in dets:
        x1, y1, x2, y2 = d["box"]
        # 1. 过滤暗色牌背误检（真牌正脸象牙白，平均灰度通常 > 130）
        roi_g = gray[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
        if roi_g.size > 0 and float(roi_g.mean()) < 115.0:
            continue

        if mode == "river":
            # 2. 过滤左右边缘蹭进来的半张杂牌
            if d["cx"] < 20 or d["cx"] > w - 20:
                continue
            # 3. 核心：一刀切掉所有细长 3D 厚度边（真牌无论竖放还是横置，短边均 >= 36px）
            if min(d["w"], d["h"]) < 34:
                continue
            # 4. 过滤离谱长宽比（真立直横置牌长宽比约 1.3~1.75）
            if d["ratio"] > 1.95 or d["ratio"] < 0.42:
                continue

        filtered.append(d)

    if mode == "river" and filtered:
        # 去除对家顶部 3D 厚边产生的重叠假框（同列且上下中心距 < 52px 时，丢弃上方厚边框、保留下方真牌）
        if is_top_river:
            keep = []
            for a in filtered:
                ay1 = a["box"][1]
                is_bevel_phantom = (
                    a["tile"] == "5z"
                    and ay1 < 28
                    and any(
                        (a is not b)
                        and abs(a["cx"] - b["cx"]) < 40
                        and 6 < (b["cy"] - a["cy"]) < 70
                        for b in filtered
                    )
                )
                if not is_bevel_phantom:
                    keep.append(a)
            # 一整行全是 5z 且下方还有真牌：白只有 4 张，顶部整行白板是厚边
            if keep:
                top_cy = min(d["cy"] for d in keep)
                top_row = [d for d in keep if d["cy"] - top_cy < 28]
                lower = [d for d in keep if d not in top_row]
                if lower and len(top_row) >= 3 and all(d["tile"] == "5z" for d in top_row):
                    keep = lower
            filtered = keep
            if not filtered:
                return filtered, vis

        # 按实际首行顶部位置动态分行，彻底避免第 3 行串行
        min_cy = min(d["cy"] for d in filtered)
        row_h = max(48.0, float(np.median([max(d["w"], d["h"]) for d in filtered])) * 0.86)
        filtered.sort(key=lambda d: (int(max(0, d["cy"] - min_cy + row_h * 0.35) // row_h), d["cx"]))

        # 每家最多只有 1 张立直宣言牌
        side_idxs = [i for i, d in enumerate(filtered) if d["sideways"]]
        if len(side_idxs) > 1:
            best_i = max(side_idxs, key=lambda i: filtered[i]["ratio"])
            for i in side_idxs:
                filtered[i]["sideways"] = (i == best_i)
    else:
        filtered.sort(key=lambda d: d["cx"])

    for d in filtered:
        x1, y1, x2, y2 = d["box"]
        color = (0, 0, 255) if (mode == "river" and d["sideways"]) else (0, 225, 0)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        tag = f"{d['tile']}{'*' if (mode == 'river' and d['sideways']) else ''}"
        cv2.putText(vis, tag, (x1 + 2, max(14, y1 + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(vis, tag, (x1 + 2, max(14, y1 + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    return filtered, vis


def resize_fit(img: np.ndarray, max_w: int, max_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((max_h, max_w, 3), dtype=np.uint8)
    s = min(max_w / w, max_h / h)
    nw, nh = max(1, int(w * s)), max(1, int(h * s))
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_CUBIC if s > 1.0 else cv2.INTER_AREA)


def analyze_screenshot(bgr_img: np.ndarray, yolo: YoloOnnxEngine, ocr: RapidOCR, conf: float = 0.45):
    t0 = time.perf_counter()

    # 1. 切图与拉正
    wind_info = detect_seat_winds(bgr_img)
    r_bottom = warp_river(bgr_img, RIVER_QUADS["bottom"], 360, 240)
    r_right  = warp_river(bgr_img, RIVER_QUADS["right"], 360, 240)
    r_top    = warp_river(bgr_img, RIVER_QUADS["top"], 360, 240)
    r_left   = warp_river(bgr_img, RIVER_QUADS["left"], 360, 240)

    c_bot_bar = crop_norm(bgr_img, RECT_ROIS["self_bottom"])
    c_dora    = crop_norm(bgr_img, RECT_ROIS["dora"])
    c_m_top   = cv2.resize(cv2.rotate(crop_norm(bgr_img, RECT_ROIS["meld_top"]), cv2.ROTATE_180), None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    c_m_left  = cv2.rotate(crop_norm(bgr_img, RECT_ROIS["meld_left"]), cv2.ROTATE_90_COUNTERCLOCKWISE)
    c_m_rgt   = cv2.rotate(crop_norm(bgr_img, RECT_ROIS["meld_right"]), cv2.ROTATE_90_CLOCKWISE)

    # 2. 一次性 Batch 推理（9 张切片合并单次前向）
    t_yolo0 = time.perf_counter()
    batch_imgs = [r_bottom, r_right, r_top, r_left, c_bot_bar, c_dora, c_m_top, c_m_left, c_m_rgt]
    batch_dets = yolo.predict_batch(batch_imgs, conf_thres=conf, iou_thres=0.45)
    yolo_ms = (time.perf_counter() - t_yolo0) * 1000.0

    # 3. 高对比 OCR
    t_ocr0 = time.perf_counter()
    round_txt = ocr_cyan_text(ocr, crop_norm(bgr_img, RECT_ROIS["center_round"]))
    m_rnd = re.search(r"[东南西北]\s*\d\s*局", round_txt)
    if m_rnd:
        round_txt = re.sub(r"\s+", "", m_rnd.group(0))
    rem_txt = ocr_cyan_text(ocr, crop_norm(bgr_img, RECT_ROIS["center_rem"]))
    rem_nums = re.findall(r"\d+", rem_txt)
    rem_tiles = int(rem_nums[0]) if rem_nums else -1
    ocr_ms = (time.perf_counter() - t_ocr0) * 1000.0

    # 4. 后处理与绘制可视化看板
    names_river = ["bottom", "right", "top", "left"]
    rivers_out, river_vis = {}, {}
    for idx, seat in enumerate(names_river):
        dets, vis = postprocess_and_draw(batch_imgs[idx], batch_dets[idx], mode="river", is_top_river=(seat == "top"))
        rivers_out[seat] = [f"{d['tile']}*" if d["sideways"] else d["tile"] for d in dets]
        river_vis[seat] = vis

    bot_all, bot_vis = postprocess_and_draw(c_bot_bar, batch_dets[4], mode="line")
    if bot_all:
        max_h = max(d["h"] for d in bot_all)
        hand_dets = [d for d in bot_all if (d["h"] >= max_h * 0.78 and not d["sideways"])]
        mb_dets = [d for d in bot_all if d not in hand_dets]
    else:
        hand_dets, mb_dets = [], []
    dora_dets, dora_vis = postprocess_and_draw(c_dora, batch_dets[5], mode="line")
    mt_dets, mt_vis     = postprocess_and_draw(c_m_top, batch_dets[6], mode="line")
    ml_dets, ml_vis     = postprocess_and_draw(c_m_left, batch_dets[7], mode="line")
    mr_dets, mr_vis     = postprocess_and_draw(c_m_rgt, batch_dets[8], mode="line")

    # 拼装可视化画布
    canvas = np.full((800, 1160, 3), 24, dtype=np.uint8)
    def place(patch, x, y, bw, bh, title, col=(100, 180, 240)):
        f = resize_fit(patch, bw, bh)
        fh, fw = f.shape[:2]
        canvas[y:y + fh, x:x + fw] = f
        cv2.rectangle(canvas, (x - 1, y - 1), (x + fw, y + fh), col, 1)
        cv2.putText(canvas, title, (x, y - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)

    place(river_vis["bottom"], 20, 30, 360, 240, "River Bottom (Self)", (0, 180, 255))
    place(river_vis["right"], 400, 30, 360, 240, "River Right (Shimo)", (0, 180, 255))
    place(river_vis["top"], 20, 305, 360, 240, "River Top (Toimen)", (0, 180, 255))
    place(river_vis["left"], 400, 305, 360, 240, "River Left (Kami)", (0, 180, 255))

    rx = 785
    place(dora_vis, rx, 30, 355, 85, "Dora Indicators", (0, 255, 255))
    place(mt_vis, rx, 265, 355, 80, "Melds Top (Toimen 2x)", (255, 120, 255))
    place(ml_vis, rx, 385, 170, 90, "Melds Left", (200, 120, 255))
    place(mr_vis, rx + 185, 385, 170, 90, "Melds Right", (200, 120, 255))
    place(bot_vis, 20, 580, 1120, 200, "Self Hand & Melds", (0, 240, 80))

    total_ms = (time.perf_counter() - t0) * 1000.0
    parsed = {
        "round": round_txt,
        "remaining_tiles": rem_tiles,
        "dealer": wind_info["dealer"],
        "seat_winds": wind_info["seat_winds"],
        "dora_indicators": [d["tile"] for d in dora_dets],
        "self_hand": [d["tile"] for d in hand_dets],
        "melds": {
            "bottom": [d["tile"] for d in mb_dets],
            "right": [d["tile"] for d in mr_dets],
            "top": [d["tile"] for d in mt_dets],
            "left": [d["tile"] for d in ml_dets],
        },
        "rivers": rivers_out,
    }
    timing = {"total_ms": total_ms, "yolo_ms": yolo_ms, "ocr_ms": ocr_ms}
    return parsed, canvas, timing


def format_report(p: dict, timing: dict) -> str:
    lines = [
        f"离线推理总耗时: {timing['total_ms']:.0f} ms (YOLO Batch: {timing['yolo_ms']:.0f} ms | OCR: {timing['ocr_ms']:.0f} ms)",
        "=" * 54,
        f"【场况】 局数: {p['round'] or '未识别'} | 余牌: {p['remaining_tiles']}",
        f"【自风】 庄家: {p['dealer']} | 下家:{p['seat_winds']['right']} 对家:{p['seat_winds']['top']} 上家:{p['seat_winds']['left']} 自家:{p['seat_winds']['bottom']}",
        f"【宝牌】 {' '.join(p['dora_indicators']) or '无'}",
        f"【手牌 ({len(p['self_hand'])}张)】 {' '.join(p['self_hand'])}",
        "-" * 54,
    ]
    cn = {"bottom": "自家(bottom)", "right": "下家(right) ", "top": "对家(top)   ", "left": "上家(left)  "}
    for s in ["bottom", "right", "top", "left"]:
        r = p["rivers"][s]
        m = p["melds"][s]
        lines.append(f"{cn[s]} 牌河({len(r):2d}张): {' '.join(r)}")
        lines.append(f"              副露: {' '.join(m) if m else '无'}")
    return "\n".join(lines)


# ================= 4. Tkinter 离线桌面客户端 =================
class LocalVisionApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("雀魂离线识图客户端 V3 (YOLOv8s ONNX + RapidOCR)")
        self.root.geometry("1380x840")

        self.yolo = None
        self.ocr = RapidOCR()
        self.orig_bgr = None
        self.vis_bgr = None
        self.last_json = ""

        self._build_ui()
        if DEFAULT_ONNX.exists():
            self._load_model(str(DEFAULT_ONNX))

    def _build_ui(self):
        top = ttk.Frame(self.root, padding=8)
        top.pack(fill="x")

        ttk.Label(top, text="ONNX 模型:").pack(side="left")
        self.model_path_var = tk.StringVar(value=str(DEFAULT_ONNX) if DEFAULT_ONNX.exists() else "未选择")
        ttk.Entry(top, textvariable=self.model_path_var, width=38).pack(side="left", padx=(4, 4))
        ttk.Button(top, text="选择模型", command=self._choose_model).pack(side="left", padx=(0, 12))

        ttk.Label(top, text="置信度:").pack(side="left")
        self.conf_var = tk.DoubleVar(value=0.45)
        ttk.Spinbox(top, from_=0.10, to=0.80, increment=0.05, textvariable=self.conf_var, width=5).pack(side="left", padx=(4, 12))

        ttk.Button(top, text="1. 打开16:9截图", command=self._open_file).pack(side="left", padx=4)
        ttk.Button(top, text="读取剪贴板 (Win+Shift+S)", command=self._from_clipboard).pack(side="left", padx=4)
        ttk.Button(top, text="重新识别", command=self._run_infer).pack(side="left", padx=4)
        ttk.Button(top, text="复制JSON", command=self._copy_json).pack(side="left", padx=4)

        self.status_var = tk.StringVar(value="就绪：请确认已加载 majsoul_tile_yolov8s_v3.onnx")
        ttk.Label(top, textvariable=self.status_var, foreground="#0066cc").pack(side="right", padx=6)

        paned = ttk.PanedWindow(self.root, orient="horizontal")
        paned.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        left = ttk.LabelFrame(paned, text="V3 检测框可视化（绿框=正常牌，红框*=立直横置牌）", padding=6)
        paned.add(left, weight=3)
        self.preview_lbl = ttk.Label(left, text="打开截图或读取剪贴板后将自动在 0.5 秒内完成离线识别", anchor="center")
        self.preview_lbl.pack(fill="both", expand=True)
        self.preview_lbl.bind("<Configure>", lambda e: self._refresh_preview())

        nb = ttk.Notebook(paned)
        paned.add(nb, weight=2)

        t1 = ttk.Frame(nb, padding=6)
        self.report_txt = scrolledtext.ScrolledText(t1, font=("Consolas", 10), wrap="word")
        self.report_txt.pack(fill="both", expand=True)
        nb.add(t1, text="识别核对表 (易读)")

        t2 = ttk.Frame(nb, padding=6)
        self.json_txt = scrolledtext.ScrolledText(t2, font=("Consolas", 10), wrap="word")
        self.json_txt.pack(fill="both", expand=True)
        nb.add(t2, text="标准 JSON (对接V2模型)")

    def _choose_model(self):
        path = filedialog.askopenfilename(filetypes=[("ONNX model", "*.onnx")])
        if path:
            self._load_model(path)

    def _load_model(self, path: str):
        try:
            self.yolo = YoloOnnxEngine(path)
            self.model_path_var.set(path)
            self.status_var.set(f"模型加载成功 ({self.yolo.provider})，请打开截图")
        except Exception as e:
            messagebox.showerror("模型加载失败", str(e))

    def _open_file(self):
        path = filedialog.askopenfilename(filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.webp")])
        if not path:
            return
        bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is not None:
            self.orig_bgr = bgr
            self._run_infer()

    def _from_clipboard(self):
        clip = ImageGrab.grabclipboard()
        if isinstance(clip, Image.Image):
            self.orig_bgr = cv2.cvtColor(np.array(clip.convert("RGB")), cv2.COLOR_RGB2BGR)
            self._run_infer()
        else:
            messagebox.showwarning("提示", "剪贴板中没有图片")

    def _run_infer(self):
        if self.orig_bgr is None:
            return
        if self.yolo is None:
            messagebox.showwarning("未加载模型", "请先点击「选择模型」加载 majsoul_tile_yolov8s_v3.onnx。")
            return

        self.status_var.set("正在本地离线识别...")
        conf = float(self.conf_var.get())

        def worker():
            try:
                parsed, vis, timing = analyze_screenshot(self.orig_bgr, self.yolo, self.ocr, conf=conf)
                self.root.after(0, lambda: self._on_done(parsed, vis, timing))
            except Exception as exc:
                self.root.after(0, lambda: messagebox.showerror("推理出错", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _on_done(self, parsed: dict, vis: np.ndarray, timing: dict):
        self.vis_bgr = vis
        self._refresh_preview()
        self.last_json = json.dumps(parsed, indent=2, ensure_ascii=False)
        self.report_txt.delete("1.0", "end")
        self.report_txt.insert("end", format_report(parsed, timing))
        self.json_txt.delete("1.0", "end")
        self.json_txt.insert("end", self.last_json)
        self.status_var.set(f"离线识别完成 | 总耗时 {timing['total_ms']:.0f} ms (YOLO {timing['yolo_ms']:.0f} ms)")

    def _refresh_preview(self):
        if self.vis_bgr is None:
            return
        lw = max(320, self.preview_lbl.winfo_width() - 10)
        lh = max(240, self.preview_lbl.winfo_height() - 10)
        rgb = cv2.cvtColor(resize_fit(self.vis_bgr, lw, lh), cv2.COLOR_BGR2RGB)
        img_tk = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.preview_lbl.configure(image=img_tk, text="")
        self.preview_lbl.image = img_tk

    def _copy_json(self):
        if self.last_json:
            self.root.clipboard_clear()
            self.root.clipboard_append(self.last_json)
            self.status_var.set("已复制标准 JSON 到剪贴板")


if __name__ == "__main__":
    root = tk.Tk()
    LocalVisionApp(root)
    root.mainloop()
