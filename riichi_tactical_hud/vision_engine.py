"""
雀魂本地离线视觉识别引擎 V3.1 (YOLOv8s ONNX + RapidOCR 单行极速并行流水线)。
本次修复与优化：
  1. 自动读取 ONNX 内置 names 元数据，彻底根除类别映射错位（兜底对齐 1m..9m,0m,1p..9p,0p,1s..9s,0s,1z..7z）
  2. 宝牌区增加高亮白底过滤，彻底杜绝把盖着的暗金牌背误认成假宝牌
  3. 中央局数/余牌改用单行直认模式（本机 rapidocr-onnxruntime 1.2.3：use_text_det=False, use_angle_cls=False）
     + 亮度对比增强。新版 API 的 use_det/use_cls/use_rec 在 1.2.3 上既关不掉检测，传给 __call__ 还会直接报错。
"""
import ast
from concurrent.futures import ThreadPoolExecutor
import re
import time
from typing import Dict, List, Optional, Tuple

import cv2
import mss
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageGrab

from tile_utils import YOLO_37_NAMES

# 透视拉正四点标定（16:9 归一化坐标，顺序：左上、右上、右下、左下）
RIVER_QUADS = {
    "bottom": np.array([[0.392, 0.495], [0.612, 0.495], [0.642, 0.720], [0.362, 0.720]], dtype=np.float32),
    "right":  np.array([[0.585, 0.508], [0.578, 0.242], [0.742, 0.222], [0.768, 0.522]], dtype=np.float32),
    "top":    np.array([[0.600, 0.262], [0.398, 0.262], [0.380, 0.132], [0.618, 0.132]], dtype=np.float32),
    "left":   np.array([[0.415, 0.242], [0.408, 0.508], [0.238, 0.522], [0.265, 0.222]], dtype=np.float32),
}

# 矩形 ROI（16:9 归一化坐标 x1, y1, x2, y2）
RECT_ROIS = {
    "dora":         (0.008, 0.024, 0.155, 0.118),
    "center_round": (0.466, 0.352, 0.534, 0.392),
    "center_rem":   (0.468, 0.392, 0.532, 0.428),
    "self_bottom":  (0.105, 0.845, 0.968, 0.995),
    "meld_top":     (0.160, 0.018, 0.410, 0.088),
    "meld_left":    (0.085, 0.520, 0.190, 0.800),
    "meld_right":   (0.810, 0.130, 0.910, 0.460),
}

# Stage 0：中央点数盘与左上供托/本场计数（1920x1080 实机图标定，16:9 归一化）
STAGE0_ROIS = {
    "scores_panel": (0.4375, 0.3148, 0.5625, 0.4630),
    "riichi_sticks": (0.0260, 0.1204, 0.0755, 0.1648),
    "honba":          (0.0990, 0.1204, 0.1510, 0.1648),
}

DEALER_BADGE_ROIS = {
    "bottom": (0.408, 0.450, 0.448, 0.495),
    "right":  (0.552, 0.450, 0.592, 0.495),
    "top":    (0.548, 0.295, 0.588, 0.340),
    "left":   (0.412, 0.295, 0.452, 0.340),
}

SEAT_ORDER = ["bottom", "right", "top", "left"]
WIND_ORDER = ["东", "南", "西", "北"]
_SCORE_RE = re.compile(r"^-?\d{3,6}$")
_COUNTER_RE = re.compile(r"[xX×✕*＊]\s*(\d{1,2})\s*$")


def select_ort_providers() -> Tuple[List[str], str]:
    avail = ort.get_available_providers()
    if "CUDAExecutionProvider" in avail:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"], "CUDA"
    if "DmlExecutionProvider" in avail:
        return ["DmlExecutionProvider", "CPUExecutionProvider"], "DirectML"
    return ["CPUExecutionProvider"], "CPU"


def ensure_16_9(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    target_ratio = 16.0 / 9.0
    cur_ratio = w / float(h)
    if abs(cur_ratio - target_ratio) < 0.02:
        return bgr
    if cur_ratio > target_ratio:
        new_w = int(round(h * target_ratio))
        x0 = (w - new_w) // 2
        return bgr[:, x0:x0 + new_w]
    else:
        new_h = int(round(w / target_ratio))
        y0 = (h - new_h) // 2
        return bgr[y0:y0 + new_h, :]


def capture_screen_bgr(monitor_idx: int = 1) -> Tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    with mss.mss() as sct:
        mons = sct.monitors
        idx = monitor_idx if 0 <= monitor_idx < len(mons) else 1
        raw = sct.grab(mons[idx])
        bgr = np.asarray(raw)[:, :, :3].copy()
    bgr = ensure_16_9(bgr)
    return bgr, (time.perf_counter() - t0) * 1000.0


def capture_clipboard_bgr() -> Optional[np.ndarray]:
    img = ImageGrab.grabclipboard()
    if isinstance(img, Image.Image):
        rgb = np.array(img.convert("RGB"))
        return ensure_16_9(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return None


def crop_norm(img: np.ndarray, roi: Tuple[float, float, float, float]) -> np.ndarray:
    h, w = img.shape[:2]
    x1 = max(0, int(roi[0] * w))
    y1 = max(0, int(roi[1] * h))
    x2 = min(w, int(roi[2] * w))
    y2 = min(h, int(roi[3] * h))
    return img[y1:y2, x1:x2]


def warp_river(img: np.ndarray, quad_norm: np.ndarray, out_w: int = 360, out_h: int = 240) -> np.ndarray:
    h, w = img.shape[:2]
    src = quad_norm.copy()
    src[:, 0] *= w
    src[:, 1] *= h
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (out_w, out_h))


def detect_dealer_seat(bgr: np.ndarray) -> str:
    best_seat = "bottom"
    best_score = -1.0
    for seat, roi in DEALER_BADGE_ROIS.items():
        patch = crop_norm(bgr, roi)
        if patch.size == 0:
            continue
        b = patch[:, :, 0].astype(np.float32)
        g = patch[:, :, 1].astype(np.float32)
        r = patch[:, :, 2].astype(np.float32)
        red_mask = (r > 110) & ((r - g) > 35) & ((r - b) > 35)
        score = float(red_mask.mean())
        if score > best_score:
            best_score = score
            best_seat = seat
    return best_seat


def infer_seat_winds(dealer: str) -> Dict[str, str]:
    d_idx = SEAT_ORDER.index(dealer) if dealer in SEAT_ORDER else 0
    return {SEAT_ORDER[(d_idx + i) % 4]: WIND_ORDER[i] for i in range(4)}


def parse_score_text(text: str):
    """把单行 OCR 文本解析为百点整数；格式不符返回 None。"""
    s = str(text or "").strip().replace(" ", "")
    s = s.replace(",", "").replace("，", "")
    s = s.replace("−", "-").replace("–", "-").replace("—", "-")
    if not _SCORE_RE.fullmatch(s):
        return None
    value = int(s)
    return value if value % 100 == 0 else None


def parse_counter_text(text: str):
    """解析「x1 / 图x0 / 围×0」式本场或立直棒计数；格式不符返回 None。"""
    s = str(text or "").strip().replace(" ", "")
    match = _COUNTER_RE.search(s)
    return int(match.group(1)) if match else None


def validate_score_fields(scores, honba, riichi_sticks) -> dict:
    """校验四家点数、本场、供托；四人点数+供托*1000必须守恒为100000。

    只做纯数据判断，不读写 HUD。供托 OCR 失败或读错时，允许由点数缺口反推；
    任何其它字段不完整/不合法/不守恒都返回 valid=False，调用方必须 score_valid=False。
    """
    clean_scores = {}
    invalid_scores = []
    if not isinstance(scores, dict):
        return {
            "valid": False,
            "reason": "scores_not_dict",
            "scores": {},
            "honba": honba if isinstance(honba, int) and not isinstance(honba, bool) else None,
            "riichi_sticks": None,
            "inferred_riichi_sticks": False,
            "total_with_sticks": None,
        }
    for seat in SEAT_ORDER:
        value = scores.get(seat)
        if isinstance(value, bool) or not isinstance(value, int):
            invalid_scores.append(seat)
            continue
        if abs(value) > 999999 or value % 100 != 0:
            invalid_scores.append(seat)
            continue
        clean_scores[seat] = value

    honba_ok = isinstance(honba, int) and not isinstance(honba, bool) and 0 <= honba <= 20
    sticks_ok = (
        isinstance(riichi_sticks, int)
        and not isinstance(riichi_sticks, bool)
        and 0 <= riichi_sticks <= 12
    )
    base = {
        "scores": clean_scores,
        "honba": honba if honba_ok else None,
        "riichi_sticks": riichi_sticks if sticks_ok else None,
        "inferred_riichi_sticks": False,
        "total_with_sticks": None,
    }
    if invalid_scores or len(clean_scores) != len(SEAT_ORDER):
        return {**base, "valid": False, "reason": "invalid_or_missing_scores"}
    if not honba_ok:
        return {**base, "valid": False, "reason": "invalid_or_missing_honba"}

    total = sum(clean_scores.values())
    expected_total = total + (riichi_sticks * 1000 if sticks_ok else 0)
    if sticks_ok and expected_total == 100000:
        return {
            **base,
            "valid": True,
            "reason": "ok",
            "total_with_sticks": expected_total,
        }

    missing = 100000 - total
    if missing >= 0 and missing % 1000 == 0:
        inferred = missing // 1000
        if 0 <= inferred <= 12:
            return {
                **base,
                "valid": True,
                "reason": "riichi_sticks_inferred",
                "riichi_sticks": inferred,
                "inferred_riichi_sticks": True,
                "total_with_sticks": total + inferred * 1000,
            }
    return {**base, "valid": False, "reason": "score_conservation_failed"}


def apply_manual_score_edit(state: dict, field: str, value: int) -> dict:
    """把 HUD 手改写回 state 并重跑守恒校验；返回本轮校验结果。"""
    if field in SEAT_ORDER:
        scores = state.get("scores")
        if not isinstance(scores, dict):
            scores = {}
        scores = dict(scores)
        scores[field] = int(value)
        state["scores"] = scores
    elif field == "honba":
        state["honba"] = int(value)
    elif field == "riichi_sticks":
        state["riichi_sticks"] = int(value)
    else:
        raise ValueError(f"unknown score field: {field}")

    result = validate_score_fields(
        state.get("scores"), state.get("honba", 0), state.get("riichi_sticks", 0)
    )
    if result["valid"]:
        state["scores"] = dict(result["scores"])
        state["honba"] = result["honba"]
        state["riichi_sticks"] = result["riichi_sticks"]
    state["score_valid"] = bool(result["valid"])
    meta = state.get("score_ocr")
    if not isinstance(meta, dict):
        meta = {}
    meta = dict(meta)
    meta.update(
        {
            "valid": bool(result["valid"]),
            "reason": result["reason"],
            "inferred_riichi_sticks": result["inferred_riichi_sticks"],
            "manual_override": True,
        }
    )
    state["score_ocr"] = meta
    return result


def _letterbox(im: np.ndarray, new_shape: int = 640) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    h, w = im.shape[:2]
    r = min(new_shape / h, new_shape / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (new_shape - nw) / 2.0, (new_shape - nh) / 2.0
    resized = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    out = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return out, r, (dw, dh)


def _nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thres: float) -> List[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[1:][iou <= iou_thres]
    return keep


class YoloOnnxDetector:
    def __init__(self, onnx_path: str, imgsz: int = 640):
        self.onnx_path = str(onnx_path)
        self.imgsz = imgsz
        providers, self.backend_name = select_ort_providers()
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(self.onnx_path, sess_options=sess_opts, providers=providers)
        self.input_name = self.sess.get_inputs()[0].name
        self.in_shape = self.sess.get_inputs()[0].shape
        self.class_names = self._load_class_names()

    def _load_class_names(self) -> List[str]:
        """优先从 ONNX 内置 metadata 读取真实训练类别表，避免任何索引错位"""
        try:
            meta = self.sess.get_modelmeta().custom_metadata_map
            if meta and "names" in meta:
                parsed = ast.literal_eval(meta["names"])
                if isinstance(parsed, dict) and len(parsed) >= 34:
                    return [str(parsed[i]) for i in range(len(parsed))]
                if isinstance(parsed, list) and len(parsed) >= 34:
                    return [str(x) for x in parsed]
        except Exception:
            pass
        return list(YOLO_37_NAMES)

    def predict_batch(self, images: List[np.ndarray], conf_thres: float = 0.45, iou_thres: float = 0.45) -> List[List[dict]]:
        metas = []
        tensors = []
        for im in images:
            lb, r, (dw, dh) = _letterbox(im, self.imgsz)
            rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            tensors.append(np.transpose(rgb, (2, 0, 1)))
            metas.append((im.shape[:2], r, dw, dh))

        is_dynamic = not isinstance(self.in_shape[0], int) or self.in_shape[0] != 1
        if is_dynamic:
            batch_in = np.stack(tensors, axis=0)
            raw_out = self.sess.run(None, {self.input_name: batch_in})[0]
        else:
            outs = [self.sess.run(None, {self.input_name: t[None, ...]})[0][0] for t in tensors]
            raw_out = np.stack(outs, axis=0)

        results: List[List[dict]] = []
        for b_idx, pred in enumerate(raw_out):
            if pred.shape[0] < pred.shape[1]:
                pred = pred.T
            boxes_xywh = pred[:, :4]
            cls_scores = pred[:, 4:]
            cls_ids = np.argmax(cls_scores, axis=1)
            confs = cls_scores[np.arange(len(cls_ids)), cls_ids]

            mask = confs >= conf_thres
            if not np.any(mask):
                results.append([])
                continue

            boxes_xywh = boxes_xywh[mask]
            confs = confs[mask]
            cls_ids = cls_ids[mask]

            x1 = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2.0
            y1 = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2.0
            x2 = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2.0
            y2 = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2.0
            boxes = np.stack([x1, y1, x2, y2], axis=1)

            keep = _nms_boxes(boxes, confs, iou_thres)
            (orig_h, orig_w), r, dw, dh = metas[b_idx]
            dets = []
            for k in keep:
                bx1 = float(np.clip((boxes[k, 0] - dw) / r, 0, orig_w))
                by1 = float(np.clip((boxes[k, 1] - dh) / r, 0, orig_h))
                bx2 = float(np.clip((boxes[k, 2] - dw) / r, 0, orig_w))
                by2 = float(np.clip((boxes[k, 3] - dh) / r, 0, orig_h))
                bw, bh = max(1.0, bx2 - bx1), max(1.0, by2 - by1)
                cid = int(cls_ids[k])
                tile_name = self.class_names[cid] if 0 <= cid < len(self.class_names) else f"c{cid}"
                dets.append({
                    "tile": tile_name,
                    "conf": float(confs[k]),
                    "x1": bx1, "y1": by1, "x2": bx2, "y2": by2,
                    "cx": (bx1 + bx2) / 2.0, "cy": (by1 + by2) / 2.0,
                    "w": bw, "h": bh,
                    "sideways": (bw / bh) > 1.18,
                })
            results.append(dets)
        return results


def postprocess_and_draw(
    im: np.ndarray,
    dets: List[dict],
    mode: str = "river",
    is_top_river: bool = False,
) -> Tuple[List[dict], np.ndarray]:
    vis = im.copy()
    filtered = list(dets)

    if mode == "dora" and filtered:
        # 宝牌指示牌底面是高亮白色，盖着的牌背为暗黑/暗金色，按中心亮度过滤误检牌背
        bright_keep = []
        for d in filtered:
            x1, y1, x2, y2 = int(d["x1"]), int(d["y1"]), int(d["x2"]), int(d["y2"])
            patch = im[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
            if patch.size == 0:
                continue
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            # 取前 75% 亮像素均值，翻开的牌通常 > 165，暗金牌背通常 < 110
            p75 = float(np.percentile(gray, 75))
            if p75 >= 130.0:
                bright_keep.append(d)
        filtered = bright_keep
        filtered.sort(key=lambda d: d["cx"])
    elif mode == "river" and filtered:
        filtered.sort(key=lambda d: d["conf"], reverse=True)
        dedup = []
        for d in filtered:
            if all(abs(d["cx"] - e["cx"]) > 14 or abs(d["cy"] - e["cy"]) > 14 for e in dedup):
                dedup.append(d)
        filtered = dedup

        if is_top_river:
            keep = []
            for a in filtered:
                is_bevel = (
                    a["tile"] == "5z"
                    and a["cy"] < 85
                    and any((a is not b) and abs(a["cx"] - b["cx"]) < 24 and (8 < (b["cy"] - a["cy"]) < 54) for b in filtered)
                )
                if not is_bevel:
                    keep.append(a)
            filtered = keep

        filtered.sort(key=lambda d: d["cy"])
        rows: List[List[dict]] = []
        for d in filtered:
            placed = False
            for r in rows:
                if abs(d["cy"] - r[0]["cy"]) < 36:
                    r.append(d)
                    placed = True
                    break
            if not placed:
                rows.append([d])
        ordered = []
        for r in rows:
            r.sort(key=lambda d: d["cx"])
            ordered.extend(r)
        filtered = ordered

        # 每家最多保留 1 张横置立直牌（取最早且宽高比最明显的）
        side_idxs = [i for i, d in enumerate(filtered) if d["sideways"]]
        if len(side_idxs) > 1:
            best_i = max(side_idxs, key=lambda i: filtered[i]["w"] / max(filtered[i]["h"], 1.0))
            for i in side_idxs:
                if i != best_i:
                    filtered[i]["sideways"] = False
    else:
        filtered.sort(key=lambda d: d["cx"])

    for d in filtered:
        color = (40, 60, 255) if (mode == "river" and d["sideways"]) else (40, 235, 90)
        x1, y1, x2, y2 = int(d["x1"]), int(d["y1"]), int(d["x2"]), int(d["y2"])
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        lbl = d["tile"] + ("*" if (mode == "river" and d["sideways"]) else "")
        cv2.putText(vis, lbl, (x1 + 2, max(12, y1 + 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return filtered, vis


class CenterOcrReader:
    """单行极速场况 OCR（跳过 det/cls 直接 rec）"""
    def __init__(self):
        self._ocr = None

    def _ensure_loaded(self):
        if self._ocr is None:
            from rapidocr_onnxruntime import RapidOCR
            # 1.2.3 用 Global.use_text_det / use_angle_cls。不要把 use_det 传进 __call__。
            self._ocr = RapidOCR(use_text_det=False, use_angle_cls=False)

    def _prep_line(self, crop: np.ndarray) -> np.ndarray:
        up = cv2.resize(crop, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
        lab = cv2.cvtColor(up, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4)).apply(l)
        enh = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
        return cv2.copyMakeBorder(enh, 8, 8, 12, 12, cv2.BORDER_REPLICATE)

    def _extract_text(self, res) -> str:
        if not res:
            return ""
        parts = []
        for item in res:
            if isinstance(item, (list, tuple)):
                if len(item) >= 2 and isinstance(item[0], str):
                    parts.append(item[0])
                elif len(item) >= 2 and isinstance(item[1], str):
                    parts.append(item[1])
        return "".join(parts).replace(" ", "")

    def read_center(self, bgr: np.ndarray) -> Tuple[str, int, float]:
        t0 = time.perf_counter()
        self._ensure_loaded()
        round_crop = self._prep_line(crop_norm(bgr, RECT_ROIS["center_round"]))
        rem_crop = self._prep_line(crop_norm(bgr, RECT_ROIS["center_rem"]))

        round_str = "東1局"
        rem_tiles = 35

        res_r, _ = self._ocr(round_crop)
        txt_r = self._extract_text(res_r)
        if txt_r:
            wind = "南" if "南" in txt_r else ("西" if "西" in txt_r else ("北" if "北" in txt_r else "東"))
            num = "1"
            for ch in txt_r:
                if ch in "1234":
                    num = ch
                    break
            round_str = f"{wind}{num}局"

        res_m, _ = self._ocr(rem_crop)
        txt_m = self._extract_text(res_m)
        digits = "".join(ch for ch in txt_m if ch.isdigit())
        if digits:
            val = int(digits[-2:]) if len(digits) >= 2 else int(digits)
            if 0 <= val <= 70:
                rem_tiles = val

        return round_str, rem_tiles, (time.perf_counter() - t0) * 1000.0


class Stage0OcrReader:
    """Stage 0：四家点数（中央小图检测识别）+ 左上本场/供托计数（单行直认）。"""

    def __init__(self):
        self._score_ocr = None
        self._counter_reader = None
        self.last_valid_status = None

    def _ensure_loaded(self):
        if self._score_ocr is None:
            from rapidocr_onnxruntime import RapidOCR

            # 中央三家侧边数字字体/旋转使 rec-only 容易漏首位；带检测的整块小图实测四家全对。
            self._score_ocr = RapidOCR()
            self._counter_reader = CenterOcrReader()
            self._counter_reader._ensure_loaded()

    @staticmethod
    def _read_counter(counter_reader: CenterOcrReader, crop: np.ndarray):
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
        binary_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        raw = counter_reader._ocr.text_recognizer(
            [counter_reader._prep_line(binary_bgr)]
        )[0]
        if not raw:
            return None, "", 0.0
        text, score = str(raw[0][0]), float(raw[0][1])
        value = parse_counter_text(text)
        # rec-only 的原始置信度对单个数字偏低；只用严格 "x数字" 语法和白字二值化兜底。
        if value is None or score < 0.45:
            return None, text, score
        return value, text, score

    @staticmethod
    def _read_scores(score_ocr, crop: np.ndarray):
        h, w = crop.shape[:2]
        result, _ = score_ocr(crop)
        scores = {}
        tokens = []
        for item in result or []:
            try:
                box, text, conf = item[0], str(item[1]), float(item[2])
                xs = [float(p[0]) for p in box]
                ys = [float(p[1]) for p in box]
            except Exception:
                continue
            cx_rel = ((min(xs) + max(xs)) / 2.0) / max(w, 1)
            cy_rel = ((min(ys) + max(ys)) / 2.0) / max(h, 1)
            value = parse_score_text(text)
            seat = None
            if value is not None:
                if cy_rel < 0.34:
                    seat = "top"
                elif cy_rel > 0.68:
                    seat = "bottom"
                elif cx_rel < 0.50:
                    seat = "left"
                else:
                    seat = "right"
                old = scores.get(seat)
                if old is None or conf > old[1]:
                    scores[seat] = (value, conf)
            tokens.append(
                {"text": text, "conf": round(conf, 4), "seat": seat, "value": value}
            )
        return {seat: item[0] for seat, item in scores.items()}, tokens

    def read_status(self, bgr: np.ndarray):
        t0 = time.perf_counter()
        self._ensure_loaded()
        raw_scores, tokens = self._read_scores(
            self._score_ocr, crop_norm(bgr, STAGE0_ROIS["scores_panel"])
        )
        riichi_raw, riichi_txt, riichi_conf = self._read_counter(
            self._counter_reader, crop_norm(bgr, STAGE0_ROIS["riichi_sticks"])
        )
        honba_raw, honba_txt, honba_conf = self._read_counter(
            self._counter_reader, crop_norm(bgr, STAGE0_ROIS["honba"])
        )
        validation = validate_score_fields(raw_scores, honba_raw, riichi_raw)
        meta = {
            "valid": bool(validation["valid"]),
            "reason": validation["reason"],
            "inferred_riichi_sticks": bool(validation["inferred_riichi_sticks"]),
            "raw_scores": dict(raw_scores),
            "raw_honba": honba_raw,
            "raw_riichi_sticks": riichi_raw,
            "counter_texts": {
                "honba": {"text": honba_txt, "conf": round(honba_conf, 4)},
                "riichi_sticks": {"text": riichi_txt, "conf": round(riichi_conf, 4)},
            },
            "score_tokens": tokens,
            "manual_override": False,
            "ocr_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        if validation["valid"]:
            self.last_valid_status = {
                "scores": dict(validation["scores"]),
                "honba": validation["honba"],
                "riichi_sticks": validation["riichi_sticks"],
            }
        return validation, meta


class VisionPipelineV3:
    def __init__(self, yolo_onnx_path: str):
        self.yolo = YoloOnnxDetector(yolo_onnx_path)
        self.ocr = CenterOcrReader()
        self.status_ocr = Stage0OcrReader()
        self._pool = ThreadPoolExecutor(max_workers=2)

    @property
    def backend_name(self) -> str:
        return self.yolo.backend_name

    def analyze(self, bgr_img: np.ndarray, conf: float = 0.45) -> Tuple[dict, np.ndarray, dict]:
        t_start = time.perf_counter()
        bgr_img = ensure_16_9(bgr_img)

        ocr_fut = self._pool.submit(self.ocr.read_center, bgr_img)
        status_fut = self._pool.submit(self.status_ocr.read_status, bgr_img)
        dealer = detect_dealer_seat(bgr_img)
        seat_winds = infer_seat_winds(dealer)

        r_bottom = warp_river(bgr_img, RIVER_QUADS["bottom"])
        r_right  = warp_river(bgr_img, RIVER_QUADS["right"])
        r_top    = warp_river(bgr_img, RIVER_QUADS["top"])
        r_left   = warp_river(bgr_img, RIVER_QUADS["left"])
        c_bot    = crop_norm(bgr_img, RECT_ROIS["self_bottom"])
        c_dora   = crop_norm(bgr_img, RECT_ROIS["dora"])
        c_m_top  = cv2.resize(cv2.rotate(crop_norm(bgr_img, RECT_ROIS["meld_top"]), cv2.ROTATE_180), None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        c_m_left = cv2.rotate(crop_norm(bgr_img, RECT_ROIS["meld_left"]), cv2.ROTATE_90_COUNTERCLOCKWISE)
        c_m_rgt  = cv2.rotate(crop_norm(bgr_img, RECT_ROIS["meld_right"]), cv2.ROTATE_90_CLOCKWISE)

        t_yolo0 = time.perf_counter()
        batch_imgs = [r_bottom, r_right, r_top, r_left, c_bot, c_dora, c_m_top, c_m_left, c_m_rgt]
        batch_dets = self.yolo.predict_batch(batch_imgs, conf_thres=conf, iou_thres=0.45)
        yolo_ms = (time.perf_counter() - t_yolo0) * 1000.0

        rb_d, rb_v = postprocess_and_draw(r_bottom, batch_dets[0], mode="river")
        rr_d, rr_v = postprocess_and_draw(r_right, batch_dets[1], mode="river")
        rt_d, rt_v = postprocess_and_draw(r_top, batch_dets[2], mode="river", is_top_river=True)
        rl_d, rl_v = postprocess_and_draw(r_left, batch_dets[3], mode="river")

        bot_all, bot_v = postprocess_and_draw(c_bot, batch_dets[4], mode="line")
        if bot_all:
            max_h = max(d["h"] for d in bot_all)
            hand_d = [d for d in bot_all if (d["h"] >= max_h * 0.78 and not d["sideways"])]
            mb_d = [d for d in bot_all if d not in hand_d]
        else:
            hand_d, mb_d = [], []

        dora_d, dora_v = postprocess_and_draw(c_dora, batch_dets[5], mode="dora")
        mt_d, mt_v = postprocess_and_draw(c_m_top, batch_dets[6], mode="line")
        ml_d, ml_v = postprocess_and_draw(c_m_left, batch_dets[7], mode="line")
        mr_d, mr_v = postprocess_and_draw(c_m_rgt, batch_dets[8], mode="line")

        round_str, rem_tiles, ocr_ms = ocr_fut.result()
        score_status, score_meta = status_fut.result()

        def fmt_river(ds):
            return [d["tile"] + ("*" if d["sideways"] else "") for d in ds]

        state = {
            "round": round_str,
            "remaining_tiles": rem_tiles,
            "dealer": dealer,
            "seat_winds": seat_winds,
            "dora_indicators": [d["tile"] for d in dora_d],
            "scores": dict(score_status["scores"]),
            "honba": score_status["honba"] if score_status["honba"] is not None else 0,
            "riichi_sticks": (
                score_status["riichi_sticks"]
                if score_status["riichi_sticks"] is not None
                else 0
            ),
            "score_valid": bool(score_status["valid"]),
            "score_ocr": score_meta,
            "self_hand": [d["tile"] for d in hand_d],
            "rivers": {
                "bottom": fmt_river(rb_d),
                "right":  fmt_river(rr_d),
                "top":    fmt_river(rt_d),
                "left":   fmt_river(rl_d),
            },
            "melds": {
                "bottom": [d["tile"] for d in mb_d],
                "right":  [d["tile"] for d in mr_d],
                "top":    [d["tile"] for d in mt_d],
                "left":   [d["tile"] for d in ml_d],
            },
        }

        canvas = np.full((660, 1120, 3), 18, dtype=np.uint8)
        def place(img_patch, x, y, w, h, title):
            ph, pw = img_patch.shape[:2]
            scale = min(w / max(pw, 1), h / max(ph, 1))
            nw, nh = max(1, int(pw * scale)), max(1, int(ph * scale))
            rs = cv2.resize(img_patch, (nw, nh), interpolation=cv2.INTER_AREA)
            canvas[y:y + nh, x:x + nw] = rs
            cv2.rectangle(canvas, (x, y), (x + nw, y + nh), (60, 90, 140), 1)
            cv2.putText(canvas, title, (x + 4, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (150, 210, 255), 1, cv2.LINE_AA)

        place(rb_v, 16, 28, 320, 210, "River Bottom (Self)")
        place(rr_v, 352, 28, 320, 210, "River Right (Shimo)")
        place(rt_v, 16, 268, 320, 210, "River Top (Toimen)")
        place(rl_v, 352, 268, 320, 210, "River Left (Kami)")
        place(dora_v, 692, 28, 260, 95, "Dora Indicators")
        place(mt_v, 692, 158, 380, 90, "Melds Top")
        place(ml_v, 692, 280, 185, 195, "Melds Left")
        place(mr_v, 892, 280, 185, 195, "Melds Right")
        place(bot_v, 16, 512, 1080, 132, "Self Hand & Melds (Auto-Split)")

        vision_total_ms = (time.perf_counter() - t_start) * 1000.0
        timings = {
            "yolo_ms": round(yolo_ms, 1),
            "ocr_ms": round(ocr_ms, 1),
            "vision_parallel_ms": round(vision_total_ms, 1),
        }
        return state, canvas, timings
