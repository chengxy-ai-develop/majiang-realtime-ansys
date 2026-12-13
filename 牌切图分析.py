import json
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageGrab, ImageTk

# ================= 1. 16:9 ROI 配置（与主客户端一致） =================
RIVER_QUADS = {
    "bottom": np.array([[0.392, 0.495], [0.612, 0.495], [0.642, 0.720], [0.362, 0.720]], dtype=np.float32),
    "right":  np.array([[0.585, 0.508], [0.578, 0.242], [0.742, 0.222], [0.768, 0.522]], dtype=np.float32),
    "top":    np.array([[0.600, 0.302], [0.398, 0.302], [0.384, 0.152], [0.614, 0.152]], dtype=np.float32),
    "left":   np.array([[0.415, 0.242], [0.408, 0.508], [0.238, 0.522], [0.265, 0.222]], dtype=np.float32),
}

RECT_ROIS = {
    "self_hand": (0.105, 0.850, 0.670, 0.992),
    "dora":      (0.008, 0.024, 0.155, 0.118),
}

TILE_ROWS = [
    ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "0m"],
    ["1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "0p"],
    ["1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "0s"],
    ["1z", "2z", "3z", "4z", "5z", "6z", "7z"],
]
ALL_TILES = [t for row in TILE_ROWS for t in row]
TILE_HINT = {"1z": "1z东", "2z": "2z南", "3z": "3z西", "4z": "4z北", "5z": "5z白", "6z": "6z发", "7z": "7z中"}

OUT_DIR = Path("native_tiles")
OUT_DIR.mkdir(exist_ok=True)


def crop_norm(img: np.ndarray, box: tuple) -> np.ndarray:
    h, w = img.shape[:2]
    return img[int(box[1] * h):int(box[3] * h), int(box[0] * w):int(box[2] * w)]


def warp_river(img: np.ndarray, quad_norm: np.ndarray, out_w: int = 540, out_h: int = 360) -> np.ndarray:
    h, w = img.shape[:2]
    src = quad_norm.copy()
    src[:, 0] *= w
    src[:, 1] *= h
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (out_w, out_h))


def trim_dark_border(bgr: np.ndarray, thresh: int = 145) -> np.ndarray:
    """温和裁掉四周暗色桌布与灰暗 3D 厚边，尽量只保留象牙白牌面正脸"""
    if bgr.shape[0] < 16 or bgr.shape[1] < 16:
        return bgr
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    row_mean = gray.mean(axis=1)
    col_mean = gray.mean(axis=0)
    ys = np.where(row_mean > thresh)[0]
    xs = np.where(col_mean > thresh)[0]
    if len(ys) < 12 or len(xs) < 12:
        return bgr
    return bgr[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]


class TileCollectorApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("雀魂原生牌面收集器 (路线B - 37类图鉴)")
        self.root.geometry("1280x780")

        self.orig_bgr = None
        self.cur_roi_bgr = None
        self.cur_crop_bgr = None
        self.disp_scale = 1.0
        self.drag_start = None
        self.rect_id = None
        self.history = []  # 用于撤销

        self.tile_buttons = {}
        self._build_ui()
        self._refresh_counts()

    def _build_ui(self):
        # 顶部控制条
        top = ttk.Frame(self.root, padding=8)
        top.pack(fill="x")
        ttk.Button(top, text="1. 打开16:9截图", command=self._open_file).pack(side="left", padx=(0, 6))
        ttk.Button(top, text="读取剪贴板", command=self._from_clipboard).pack(side="left", padx=(0, 14))

        ttk.Label(top, text="切换区域:").pack(side="left")
        self.view_var = tk.StringVar(value="self_hand")
        views = [
            ("自家手牌(最清)", "self_hand"),
            ("自家牌河", "bottom"),
            ("下家牌河", "right"),
            ("对家牌河", "top"),
            ("上家牌河", "left"),
            ("宝牌区", "dora"),
        ]
        for label, val in views:
            ttk.Radiobutton(top, text=label, variable=self.view_var, value=val, command=self._switch_view).pack(side="left", padx=4)

        self.auto_trim_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="自动裁去暗色边缘", variable=self.auto_trim_var, command=self._reapply_crop).pack(side="left", padx=12)

        self.progress_var = tk.StringVar(value="收集进度: 0 / 37 种")
        ttk.Label(top, textvariable=self.progress_var, font=("Microsoft YaHei", 10, "bold"), foreground="#007722").pack(side="right", padx=8)

        # 主体左右分栏
        body = ttk.Frame(self.root, padding=(8, 0, 8, 8))
        body.pack(fill="both", expand=True)

        # 左侧：可拉框的放大画布
        left = ttk.LabelFrame(body, text="2. 鼠标左键拖动框选单张牌面（只框白色正脸，不含3D厚边）", padding=6)
        left.pack(side="left", fill="both", expand=True, padx=(0, 8))
        self.canvas = tk.Canvas(left, bg="#1e1e1e", cursor="crosshair")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<Configure>", lambda e: self._render_roi())

        # 右侧：预览 + 快捷输入 + 37类点击图鉴
        right = ttk.Frame(body, width=470)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        prev_box = ttk.LabelFrame(right, text="3. 当前裁切预览 & 命名保存", padding=8)
        prev_box.pack(fill="x", pady=(0, 8))

        prev_row = ttk.Frame(prev_box)
        prev_row.pack(fill="x")
        self.crop_preview = tk.Label(prev_row, text="暂无裁切", width=16, height=9, bg="#2b2b2b", fg="#cccccc")
        self.crop_preview.pack(side="left", padx=(0, 12))

        ctrl_col = ttk.Frame(prev_row)
        ctrl_col.pack(side="left", fill="both", expand=True)
        ttk.Label(ctrl_col, text="敲牌名按回车保存 (如 5p, 1z):").pack(anchor="w")
        self.code_var = tk.StringVar()
        self.code_entry = ttk.Entry(ctrl_col, textvariable=self.code_var, font=("Consolas", 13), width=12)
        self.code_entry.pack(anchor="w", pady=(4, 8))
        self.code_entry.bind("<Return>", lambda e: self._save_by_entry())

        btn_row = ttk.Frame(ctrl_col)
        btn_row.pack(anchor="w")
        ttk.Button(btn_row, text="保存(Enter)", command=self._save_by_entry).pack(side="left", padx=(0, 6))
        ttk.Button(btn_row, text="撤销上一张", command=self._undo_last).pack(side="left")

        self.tip_var = tk.StringVar(value=f"保存目录: ./{OUT_DIR.name}/")
        ttk.Label(ctrl_col, textvariable=self.tip_var, foreground="#0066cc", wraplength=260).pack(anchor="w", pady=(10, 0))

        # 37类图鉴按钮矩阵
        grid_box = ttk.LabelFrame(right, text="或直接点击下方牌名按钮保存（绿色 = 已收集）", padding=6)
        grid_box.pack(fill="both", expand=True)

        for r_idx, row in enumerate(TILE_ROWS):
            rf = ttk.Frame(grid_box)
            rf.pack(fill="x", pady=4)
            for code in row:
                btn = tk.Button(
                    rf,
                    text=TILE_HINT.get(code, code),
                    width=5,
                    height=2,
                    font=("Consolas", 9, "bold"),
                    command=lambda c=code: self._save_tile(c),
                )
                btn.pack(side="left", padx=2, pady=2)
                self.tile_buttons[code] = btn

    def _open_file(self):
        path = filedialog.askopenfilename(filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.webp")])
        if not path:
            return
        bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            messagebox.showerror("错误", "无法读取图片")
            return
        self.orig_bgr = bgr
        self._switch_view()

    def _from_clipboard(self):
        clip = ImageGrab.grabclipboard()
        if isinstance(clip, Image.Image):
            self.orig_bgr = cv2.cvtColor(np.array(clip.convert("RGB")), cv2.COLOR_RGB2BGR)
            self._switch_view()
        else:
            messagebox.showwarning("提示", "剪贴板里没有图片")

    def _switch_view(self):
        if self.orig_bgr is None:
            return
        v = self.view_var.get()
        if v in RECT_ROIS:
            self.cur_roi_bgr = crop_norm(self.orig_bgr, RECT_ROIS[v])
        else:
            self.cur_roi_bgr = warp_river(self.orig_bgr, RIVER_QUADS[v], out_w=540, out_h=360)
        self._render_roi()

    def _render_roi(self):
        if self.cur_roi_bgr is None:
            return
        cw = max(200, self.canvas.winfo_width() - 10)
        ch = max(200, self.canvas.winfo_height() - 10)
        h, w = self.cur_roi_bgr.shape[:2]
        self.disp_scale = min(cw / w, ch / h)
        nw, nh = max(1, int(w * self.disp_scale)), max(1, int(h * self.disp_scale))
        interp = cv2.INTER_CUBIC if self.disp_scale > 1.0 else cv2.INTER_AREA
        rgb = cv2.cvtColor(cv2.resize(self.cur_roi_bgr, (nw, nh), interpolation=interp), cv2.COLOR_BGR2RGB)
        self.tk_img = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.tk_img)
        self.rect_id = None

    def _on_press(self, event):
        if self.cur_roi_bgr is None:
            return
        self.drag_start = (event.x, event.y)
        if self.rect_id:
            self.canvas.delete(self.rect_id)
        self.rect_id = self.canvas.create_rectangle(event.x, event.y, event.x, event.y, outline="#00ff66", width=2)

    def _on_drag(self, event):
        if not self.drag_start or not self.rect_id:
            return
        self.canvas.coords(self.rect_id, self.drag_start[0], self.drag_start[1], event.x, event.y)

    def _on_release(self, event):
        if not self.drag_start or self.cur_roi_bgr is None:
            return
        x1, y1 = min(self.drag_start[0], event.x), min(self.drag_start[1], event.y)
        x2, y2 = max(self.drag_start[0], event.x), max(self.drag_start[1], event.y)
        self.drag_start = None
        if (x2 - x1) < 10 or (y2 - y1) < 10:
            return
        h, w = self.cur_roi_bgr.shape[:2]
        ox1 = max(0, min(w - 1, int(x1 / self.disp_scale)))
        oy1 = max(0, min(h - 1, int(y1 / self.disp_scale)))
        ox2 = max(0, min(w, int(x2 / self.disp_scale)))
        oy2 = max(0, min(h, int(y2 / self.disp_scale)))
        if (ox2 - ox1) < 8 or (oy2 - oy1) < 8:
            return
        self.raw_crop_bgr = self.cur_roi_bgr[oy1:oy2, ox1:ox2].copy()
        self._reapply_crop()
        self.code_entry.focus_set()

    def _reapply_crop(self):
        if not hasattr(self, "raw_crop_bgr") or self.raw_crop_bgr is None:
            return
        crop = trim_dark_border(self.raw_crop_bgr) if self.auto_trim_var.get() else self.raw_crop_bgr.copy()
        self.cur_crop_bgr = crop
        # 预览缩放至 110x150
        h, w = crop.shape[:2]
        s = min(110 / w, 150 / h)
        vis = cv2.resize(crop, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_CUBIC)
        tk_crop = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)))
        self.crop_preview.configure(image=tk_crop, text="", width=116, height=154)
        self.crop_preview.image = tk_crop

    def _save_by_entry(self):
        code = self.code_var.get().strip().lower()
        if code not in ALL_TILES:
            messagebox.showwarning("无效牌名", f"'{code}' 不在 37 类标准编码中（如 1m-9m, 0m, 1p-9p, 0p, 1s-9s, 0s, 1z-7z）。")
            return
        self._save_tile(code)
        self.code_var.set("")

    def _save_tile(self, code: str):
        if self.cur_crop_bgr is None:
            messagebox.showwarning("提示", "请先在左侧画面中用鼠标拉框选中一张牌。")
            return
        existing = list(OUT_DIR.glob(f"{code}_*.png"))
        idx = len(existing) + 1
        while (OUT_DIR / f"{code}_{idx:02d}.png").exists():
            idx += 1
        save_path = OUT_DIR / f"{code}_{idx:02d}.png"
        ok, buf = cv2.imencode(".png", self.cur_crop_bgr)
        if ok:
            buf.tofile(str(save_path))
            self.history.append(save_path)
            self.tip_var.set(f"已保存: {save_path.name}")
            self._refresh_counts()

    def _undo_last(self):
        if not self.history:
            return
        last = self.history.pop()
        if last.exists():
            last.unlink()
            self.tip_var.set(f"已撤销删除: {last.name}")
            self._refresh_counts()

    def _refresh_counts(self):
        collected_types = 0
        for code, btn in self.tile_buttons.items():
            cnt = len(list(OUT_DIR.glob(f"{code}_*.png")))
            base = TILE_HINT.get(code, code)
            if cnt > 0:
                collected_types += 1
                btn.config(text=f"{base}\n({cnt})", bg="#c8f7c5", fg="#004d00")
            else:
                btn.config(text=base, bg="#f0f0f0", fg="#333333")
        self.progress_var.set(f"收集进度: {collected_types} / 37 种（共 {len(list(OUT_DIR.glob('*.png')))} 张）")


if __name__ == "__main__":
    root = tk.Tk()
    TileCollectorApp(root)
    root.mainloop()