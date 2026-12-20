"""
雀魂本地离线攻防 HUD (Majsoul Tactical HUD) - PySide6 暗黑赛博仪表盘客户端
核心特性：
  1. 全局热键 F2 一键无感截屏分析（兼容全屏/窗口/剪贴板/本地图片）
  2. YOLO V3 + RapidOCR 双线程并行识别 + DirectML/CUDA 自动硬件加速
  3. RiverReaderNet V2 (Batch=3) 全桌听牌率与 34 维放铳热力分析（支持无权重 Mock 联调）
  4. 手牌攻防决策台（综合放铳率 + 27-bit 牌效向听/进张 + 现物/筋/壁标签 + 点击改牌 20ms 瞬时重算）
  5. 完整战术面板 <-> 迷你置顶悬浮条 一键切换 + 性能遥测与复盘快照归档
"""
import json
import os
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import psutil
from PySide6.QtCore import Qt, QThread, Signal, QObject
from PySide6.QtGui import QAction, QColor, QFont, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from risk_engine import OPP_SEATS, RiskAnalysisEngine
from tile_utils import YOLO_37_NAMES, tile_label_cn
from vision_engine import (
    VisionPipelineV3,
    apply_manual_score_edit,
    capture_clipboard_bgr,
    capture_screen_bgr,
)

APP_DIR = Path(__file__).resolve().parent
SNAPSHOT_DIR = APP_DIR / "snapshots"
SCORE_FIELDS = (
    ("bottom", "自家"),
    ("right", "下家"),
    ("top", "对家"),
    ("left", "上家"),
    ("honba", "本场"),
    ("riichi_sticks", "供托"),
)

DARK_CYBER_QSS = """
QMainWindow, QWidget#RootWidget {
    background-color: #0B0F19;
    color: #E6EDF7;
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
}
QFrame#TopBar, QFrame#SummaryBar {
    background-color: #111827;
    border: 1px solid #1F2B42;
    border-radius: 10px;
}
QFrame#OppCard {
    background-color: #131B2E;
    border: 1px solid #223152;
    border-radius: 12px;
}
QFrame#OppCardRiichi {
    background-color: #1E1322;
    border: 1px solid #FF2E54;
    border-radius: 12px;
}
QFrame#HandSection {
    background-color: #101726;
    border: 1px solid #1E2C47;
    border-radius: 12px;
}
QPushButton {
    background-color: #1A253D;
    color: #DCE7F9;
    border: 1px solid #2C3E63;
    border-radius: 7px;
    padding: 6px 12px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #243556;
    border-color: #00F0FF;
}
QPushButton#PrimaryBtn {
    background-color: #0A4A6E;
    border: 1px solid #00D4FF;
    color: #FFFFFF;
}
QPushButton#PrimaryBtn:hover {
    background-color: #0E6696;
}
QPushButton#MiniToggleBtn {
    background-color: #281B45;
    border: 1px solid #9B6DFF;
    color: #E7DBFF;
}
QPushButton#TileCardBtn {
    background-color: #162036;
    border: 1px solid #2A3B5E;
    border-radius: 9px;
    padding: 6px 4px;
    text-align: center;
}
QPushButton#TileCardBtn:hover {
    border: 1px solid #00F0FF;
    background-color: #1C2A47;
}
QLabel#Capsule {
    background-color: #18233A;
    border: 1px solid #2A3E66;
    border-radius: 6px;
    padding: 3px 8px;
    color: #9EE6FF;
    font-weight: 600;
}
QPushButton#ScoreCapsule {
    background-color: #18233A;
    border: 1px solid #2A3E66;
    border-radius: 6px;
    padding: 3px 8px;
    color: #9EE6FF;
    font-weight: 600;
}
QLabel#TelemetryPill {
    background-color: #0E1626;
    border: 1px solid #243452;
    border-radius: 6px;
    padding: 3px 8px;
    color: #8EA8CC;
    font-family: "Consolas", monospace;
    font-size: 11px;
}
QProgressBar {
    background-color: #0B111E;
    border: 1px solid #233252;
    border-radius: 5px;
    text-align: center;
    color: #FFFFFF;
    font-weight: bold;
    height: 18px;
}
QProgressBar::chunk {
    border-radius: 4px;
}
QTextEdit {
    background-color: #0C1220;
    color: #C7D7F2;
    border: 1px solid #22304D;
    border-radius: 8px;
    font-family: "Consolas", monospace;
    font-size: 12px;
}
QTabWidget::pane {
    border: 1px solid #22304D;
    border-radius: 8px;
    background-color: #0F1626;
}
QTabBar::tab {
    background-color: #151F33;
    color: #9BB0D1;
    padding: 6px 14px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    margin-right: 3px;
}
QTabBar::tab:selected {
    background-color: #1E2E4D;
    color: #00F0FF;
    font-weight: bold;
}
"""


def risk_color_hex(pct: float) -> str:
    if pct <= 0.05:
        return "#00E676"  # 现物翠绿
    if pct < 3.0:
        return "#38D996"  # 安全绿
    if pct < 8.0:
        return "#FFB300"  # 警戒黄
    return "#FF2E54"      # 高危红


def _snapshot_json_default(obj):
    """将报告中的 set（如对手河牌 river_set）稳定转换为可写入复盘 JSON 的列表。"""
    if isinstance(obj, (set, frozenset)):
        return sorted(obj, key=str)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def tenpai_color_hex(pct: float) -> str:
    if pct < 30.0:
        return "#00D4FF"
    if pct < 70.0:
        return "#FFB300"
    return "#FF2E54"


def bgr_to_qpixmap(bgr: np.ndarray, max_w: int = 1040, max_h: int = 440) -> QPixmap:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
    pix = QPixmap.fromImage(qimg)
    return pix.scaled(max_w, max_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)


class GlobalHotkeyBridge(QObject):
    triggered = Signal()

    def __init__(self):
        super().__init__()
        self._listener = None

    def start(self, key_name: str = "f2"):
        self.stop()
        try:
            from pynput import keyboard
            target = getattr(keyboard.Key, key_name.lower(), keyboard.Key.f2)

            def on_press(k):
                if k == target:
                    self.triggered.emit()

            self._listener = keyboard.Listener(on_press=on_press)
            self._listener.daemon = True
            self._listener.start()
        except Exception as e:
            print(f"[Hotkey] 注册全局热键失败: {e}")

    def stop(self):
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None


class AnalysisWorker(QThread):
    finished_ok = Signal(dict, dict, object, dict, object)
    failed = Signal(str)

    def __init__(
        self,
        vision: VisionPipelineV3,
        risk: RiskAnalysisEngine,
        bgr_img: np.ndarray,
        conf: float,
        capture_ms: float,
    ):
        super().__init__()
        self.vision = vision
        self.risk = risk
        self.bgr_img = bgr_img
        self.conf = conf
        self.capture_ms = capture_ms

    def run(self):
        try:
            t_all = time.perf_counter()
            state, debug_canvas, v_timings = self.vision.analyze(self.bgr_img, conf=self.conf)
            report = self.risk.analyze(state)
            total_ms = self.capture_ms + (time.perf_counter() - t_all) * 1000.0
            timings = {
                "capture_ms": round(self.capture_ms, 1),
                **v_timings,
                **report["timings"],
                "total_ms": round(total_ms, 1),
            }
            self.finished_ok.emit(state, report, debug_canvas, timings, self.bgr_img)
        except Exception as e:
            self.failed.emit(str(e))


class OpponentCard(QFrame):
    def __init__(self, seat_key: str, seat_cn: str):
        super().__init__()
        self.seat_key = seat_key
        self.setObjectName("OppCard")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(6)

        hdr = QHBoxLayout()
        self.lbl_title = QLabel(f"{seat_cn}")
        self.lbl_title.setStyleSheet("font-size: 14px; font-weight: bold; color: #FFFFFF;")
        self.lbl_badge = QLabel("待分析")
        self.lbl_badge.setStyleSheet(
            "background-color: #1D2A44; color: #9BB5D9; border-radius: 5px; padding: 2px 7px; font-size: 11px; font-weight: bold;"
        )
        hdr.addWidget(self.lbl_title)
        hdr.addStretch()
        hdr.addWidget(self.lbl_badge)
        lay.addLayout(hdr)

        self.bar_tenpai = QProgressBar()
        self.bar_tenpai.setRange(0, 100)
        self.bar_tenpai.setValue(0)
        self.bar_tenpai.setFormat("听牌率 --%")
        lay.addWidget(self.bar_tenpai)

        self.lbl_waits_title = QLabel("高危待牌 Top-5:")
        self.lbl_waits_title.setStyleSheet("color: #7D95B8; font-size: 11px;")
        lay.addWidget(self.lbl_waits_title)

        self.waits_row = QHBoxLayout()
        self.waits_row.setSpacing(5)
        self.wait_chips: List[QLabel] = []
        for _ in range(5):
            chip = QLabel("--")
            chip.setAlignment(Qt.AlignCenter)
            chip.setStyleSheet(
                "background-color: #0D1424; border: 1px solid #22304C; border-radius: 6px; padding: 4px 4px; font-size: 11px; color: #C5D6F0;"
            )
            self.wait_chips.append(chip)
            self.waits_row.addWidget(chip)
        lay.addLayout(self.waits_row)

    def update_data(self, info: dict):
        is_r = info["is_riichi"]
        self.setObjectName("OppCardRiichi" if is_r else "OppCard")
        self.style().unpolish(self)
        self.style().polish(self)

        dealer_tag = " [庄]" if info.get("is_dealer") else ""
        self.lbl_title.setText(f"{info['seat_cn']} ({info.get('wind', '')}){dealer_tag}")

        hints_txt = " · ".join(info.get("hints", []))
        if is_r:
            badge_bg, badge_fg = "#5A1226", "#FF6B86"
        elif info.get("meld_count", 0) > 0:
            badge_bg, badge_fg = "#4A3510", "#FFC95C"
        else:
            badge_bg, badge_fg = "#1A2942", "#8FB4E0"
        self.lbl_badge.setText(hints_txt or "门清")
        self.lbl_badge.setStyleSheet(
            f"background-color: {badge_bg}; color: {badge_fg}; border-radius: 5px; padding: 2px 7px; font-size: 11px; font-weight: bold;"
        )

        pct = info["tenpai_pct"]
        col = tenpai_color_hex(pct)
        self.bar_tenpai.setValue(int(round(pct)))
        self.bar_tenpai.setFormat(f"听牌率 {pct:.1f}%")
        self.bar_tenpai.setStyleSheet(f"QProgressBar::chunk {{ background-color: {col}; border-radius: 4px; }}")

        waits = info.get("top_waits", [])
        for idx, chip in enumerate(self.wait_chips):
            if idx < len(waits):
                w = waits[idx]
                wc = risk_color_hex(w["deal_in_pct"])
                chip.setText(f"{w['tile_cn']}\n{w['deal_in_pct']:.1f}%")
                chip.setStyleSheet(
                    f"background-color: #111A2E; border: 1px solid {wc}; border-radius: 6px; padding: 4px 3px; font-size: 11px; font-weight: bold; color: {wc};"
                )
            else:
                chip.setText("--")
                chip.setStyleSheet(
                    "background-color: #0D1424; border: 1px solid #22304C; border-radius: 6px; padding: 4px 3px; font-size: 11px; color: #566885;"
                )


class MiniHudBar(QWidget):
    """迷你置顶悬浮条模式"""
    expand_requested = Signal()
    capture_requested = Signal()

    def __init__(self):
        super().__init__(None, Qt.WindowStaysOnTopHint | Qt.FramelessWindowHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground, False)
        self.setStyleSheet(
            "background-color: rgba(11, 15, 25, 235); color: #E6EDF7; border: 1px solid #00D4FF; border-radius: 10px; font-family: 'Microsoft YaHei UI';"
        )
        self._drag_pos = None

        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 6, 10, 6)
        lay.setSpacing(10)

        self.lbl_opps = QLabel("下:--%  对:--%  上:--%")
        self.lbl_opps.setStyleSheet("border: none; font-weight: bold; color: #9EE6FF; font-size: 12px;")
        self.lbl_rec = QLabel("按 F2 一键分析")
        self.lbl_rec.setStyleSheet("border: none; font-weight: bold; color: #00E676; font-size: 12px;")
        self.lbl_ms = QLabel("-- ms")
        self.lbl_ms.setStyleSheet("border: none; color: #8EA8CC; font-family: Consolas; font-size: 11px;")

        btn_cap = QPushButton("F2")
        btn_cap.setFixedSize(36, 26)
        btn_cap.setStyleSheet("background-color: #0A4A6E; border: 1px solid #00D4FF; border-radius: 5px; font-weight: bold;")
        btn_cap.clicked.connect(self.capture_requested.emit)

        btn_exp = QPushButton("展开")
        btn_exp.setFixedSize(46, 26)
        btn_exp.setStyleSheet("background-color: #281B45; border: 1px solid #9B6DFF; border-radius: 5px;")
        btn_exp.clicked.connect(self.expand_requested.emit)

        lay.addWidget(self.lbl_opps)
        lay.addWidget(self.lbl_rec)
        lay.addWidget(self.lbl_ms)
        lay.addWidget(btn_cap)
        lay.addWidget(btn_exp)

    def update_summary(self, report: dict, total_ms: float):
        opps = report["opponents"]
        self.lbl_opps.setText(
            f"下:{opps['right']['tenpai_pct']:.0f}%  对:{opps['top']['tenpai_pct']:.0f}%  上:{opps['left']['tenpai_pct']:.0f}%"
        )
        safe = report.get("recommend_safe", [])
        bal = report.get("recommend_balanced", [])
        rec_v3 = report.get("recommend_v3", [])
        s_txt = " ".join(f"{x['tile_cn']}({x['total_deal_in_pct']:.1f}%)" for x in safe[:2])
        if rec_v3:
            v3_txt = " ".join(f"{x['token']}({x['prob_pct']:.1f}%)" for x in rec_v3[:2])
            self.lbl_rec.setText(f"V3: {v3_txt} | 稳切: {s_txt}")
        else:
            b_txt = f"{bal[0]['tile_cn']}" if bal else "--"
            self.lbl_rec.setText(f"稳切: {s_txt} | 攻守: {b_txt}")
        self.lbl_ms.setText(f"{total_ms:.0f}ms")

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, event):
        if self._drag_pos is not None and event.buttons() & Qt.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_pos)

    def mouseReleaseEvent(self, event):
        self._drag_pos = None


class TacticalHudWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("雀魂本地离线攻防 HUD · V3 Vision + V2/V3 Decision")
        self.resize(1180, 780)
        self.setStyleSheet(DARK_CYBER_QSS)

        self.vision: Optional[VisionPipelineV3] = None
        self.risk = RiskAnalysisEngine()
        self.worker: Optional[AnalysisWorker] = None

        self.last_state: Optional[dict] = None
        self.last_report: Optional[dict] = None
        self.last_bgr: Optional[np.ndarray] = None
        self.last_canvas: Optional[np.ndarray] = None
        self.latency_hist: deque = deque(maxlen=10)
        self.proc = psutil.Process(os.getpid())

        self.mini_hud = MiniHudBar()
        self.mini_hud.expand_requested.connect(self._exit_mini_mode)
        self.mini_hud.capture_requested.connect(self.trigger_screen_capture)

        self.hotkey_bridge = GlobalHotkeyBridge()
        self.hotkey_bridge.triggered.connect(self.trigger_screen_capture)
        self.hotkey_bridge.start("f2")

        self._build_ui()
        self._auto_discover_models()

    def _build_ui(self):
        root = QWidget()
        root.setObjectName("RootWidget")
        self.setCentralWidget(root)
        main_lay = QVBoxLayout(root)
        main_lay.setContentsMargins(12, 10, 12, 10)
        main_lay.setSpacing(10)

        # 1. 顶部控制栏
        top_bar = QFrame()
        top_bar.setObjectName("TopBar")
        top_lay = QHBoxLayout(top_bar)
        top_lay.setContentsMargins(10, 8, 10, 8)
        top_lay.setSpacing(8)

        btn_cap = QPushButton("一键截屏分析 (F2)")
        btn_cap.setObjectName("PrimaryBtn")
        btn_cap.clicked.connect(self.trigger_screen_capture)

        btn_clip = QPushButton("剪贴板识别")
        btn_clip.clicked.connect(self.trigger_clipboard_capture)

        btn_file = QPushButton("打开截图")
        btn_file.clicked.connect(self.trigger_open_image)

        btn_yolo = QPushButton("加载 YOLO V3")
        btn_yolo.clicked.connect(self.choose_yolo_model)

        btn_v2 = QPushButton("加载 V2/V3 模型")
        btn_v2.clicked.connect(self.choose_v2_model)

        self.spin_conf = QDoubleSpinBox()
        self.spin_conf.setRange(0.20, 0.85)
        self.spin_conf.setSingleStep(0.05)
        self.spin_conf.setValue(0.45)
        self.spin_conf.setPrefix("阈值:")
        self.spin_conf.setStyleSheet("background-color:#162036; color:#DCE7F9; border:1px solid #2A3B5E; border-radius:6px; padding:4px;")

        self.chk_top = QCheckBox("置顶")
        self.chk_top.toggled.connect(self._toggle_always_on_top)

        btn_mini = QPushButton("迷你悬浮条")
        btn_mini.setObjectName("MiniToggleBtn")
        btn_mini.clicked.connect(self._enter_mini_mode)

        btn_snap = QPushButton("收藏复盘快照")
        btn_snap.clicked.connect(self.save_snapshot)

        top_lay.addWidget(btn_cap)
        top_lay.addWidget(btn_clip)
        top_lay.addWidget(btn_file)
        top_lay.addWidget(self.spin_conf)
        top_lay.addStretch()
        top_lay.addWidget(btn_yolo)
        top_lay.addWidget(btn_v2)
        top_lay.addWidget(self.chk_top)
        top_lay.addWidget(btn_snap)
        top_lay.addWidget(btn_mini)
        main_lay.addWidget(top_bar)

        # 2. 场况胶囊 + 性能遥测栏
        status_row = QHBoxLayout()
        status_row.setSpacing(8)
        self.lbl_round = QLabel("局数: --")
        self.lbl_rem = QLabel("余牌: --")
        self.lbl_dora = QLabel("宝牌: --")
        self.lbl_wind = QLabel("自风: --")
        for lb in (self.lbl_round, self.lbl_rem, self.lbl_dora, self.lbl_wind):
            lb.setObjectName("Capsule")
            status_row.addWidget(lb)

        status_row.addStretch()
        self.lbl_model_badge = QLabel("YOLO: 未加载 | Risk: Mock")
        self.lbl_model_badge.setObjectName("TelemetryPill")
        self.lbl_telemetry = QLabel("耗时: -- ms | 均值: -- ms | RAM: -- MB")
        self.lbl_telemetry.setObjectName("TelemetryPill")
        status_row.addWidget(self.lbl_model_badge)
        status_row.addWidget(self.lbl_telemetry)
        main_lay.addLayout(status_row)

        # 2b. Stage 0 场况胶囊（OCR 值点击可手改；异常时标黄并回退平场）
        score_row = QHBoxLayout()
        score_row.setSpacing(8)
        self.score_buttons: Dict[str, QPushButton] = {}
        for field, label_cn in SCORE_FIELDS:
            btn = QPushButton(f"{label_cn}: --")
            btn.setObjectName("ScoreCapsule")
            btn.setToolTip("点击手动修正；校验通过后 20ms 内重算")
            btn.clicked.connect(
                lambda _=False, f=field: self._edit_score_field(f)
            )
            score_row.addWidget(btn)
            self.score_buttons[field] = btn
        score_row.addStretch()
        self.lbl_score_hint = QLabel("场况 OCR: 待分析")
        self.lbl_score_hint.setStyleSheet("color: #8EA8CC; font-size: 12px;")
        score_row.addWidget(self.lbl_score_hint)
        main_lay.addLayout(score_row)

        # 3. 三家威胁雷达卡片（下家 / 对家 / 上家）
        opp_row = QHBoxLayout()
        opp_row.setSpacing(10)
        self.opp_cards: Dict[str, OpponentCard] = {
            "right": OpponentCard("right", "下家"),
            "top":   OpponentCard("top", "对家"),
            "left":  OpponentCard("left", "上家"),
        }
        for k in OPP_SEATS:
            opp_row.addWidget(self.opp_cards[k], 1)
        main_lay.addLayout(opp_row)

        # 4. 自家手牌切牌决策台
        hand_box = QFrame()
        hand_box.setObjectName("HandSection")
        hand_lay = QVBoxLayout(hand_box)
        hand_lay.setContentsMargins(12, 10, 12, 10)
        hand_lay.setSpacing(8)

        rec_row = QHBoxLayout()
        lbl_h_title = QLabel("自家手牌攻防决策台（点击任意手牌可手动改牌并 20ms 瞬时重算）")
        lbl_h_title.setStyleSheet("font-weight: bold; color: #B9D4F5; font-size: 13px;")
        self.lbl_rec_safe = QLabel("最稳弃和: --")
        self.lbl_rec_safe.setStyleSheet("color: #00E676; font-weight: bold; font-size: 13px;")
        self.lbl_rec_bal = QLabel("攻守平衡: --")
        self.lbl_rec_bal.setStyleSheet("color: #00D4FF; font-weight: bold; font-size: 13px;")
        rec_row.addWidget(lbl_h_title)
        rec_row.addStretch()
        rec_row.addWidget(self.lbl_rec_safe)
        rec_row.addSpacing(14)
        rec_row.addWidget(self.lbl_rec_bal)
        hand_lay.addLayout(rec_row)

        v3_rec_row = QHBoxLayout()
        self.lbl_rec_v3 = QLabel("V3 推荐: --")
        self.lbl_rec_v3.setStyleSheet("color: #FFD54F; font-weight: bold; font-size: 13px;")
        v3_rec_row.addWidget(self.lbl_rec_v3)
        v3_rec_row.addStretch()
        hand_lay.addLayout(v3_rec_row)

        self.hand_scroll = QScrollArea()
        self.hand_scroll.setWidgetResizable(True)
        self.hand_scroll.setFixedHeight(184)
        self.hand_scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")
        self.hand_container = QWidget()
        self.hand_container.setStyleSheet("background: transparent;")
        self.hand_cards_lay = QHBoxLayout(self.hand_container)
        self.hand_cards_lay.setContentsMargins(2, 2, 2, 2)
        self.hand_cards_lay.setSpacing(6)
        self.hand_cards_lay.addStretch()
        self.hand_scroll.setWidget(self.hand_container)
        hand_lay.addWidget(self.hand_scroll)
        main_lay.addWidget(hand_box)

        # 5. 底部折叠抽屉（默认收起，保持极简）
        drawer_hdr = QHBoxLayout()
        self.btn_drawer = QPushButton("▶ 展开调试面板（YOLO 检测框预览 / 盘面 JSON / 详细耗时）")
        self.btn_drawer.clicked.connect(self._toggle_drawer)
        drawer_hdr.addWidget(self.btn_drawer)
        drawer_hdr.addStretch()
        self.lbl_status = QLabel("就绪：按 F2 截屏或打开 16:9 截图")
        self.lbl_status.setStyleSheet("color: #8EA8CC; font-size: 12px;")
        drawer_hdr.addWidget(self.lbl_status)
        main_lay.addLayout(drawer_hdr)

        self.drawer_tabs = QTabWidget()
        self.drawer_tabs.setVisible(False)
        self.drawer_tabs.setMinimumHeight(230)

        self.lbl_debug_img = QLabel("暂无检测图")
        self.lbl_debug_img.setAlignment(Qt.AlignCenter)
        self.drawer_tabs.addTab(self.lbl_debug_img, "YOLO V3 检测框预览")

        self.txt_json = QTextEdit()
        self.txt_json.setReadOnly(True)
        self.drawer_tabs.addTab(self.txt_json, "盘面 JSON 与 V2/V3 报告")

        main_lay.addWidget(self.drawer_tabs, 1)

    def _auto_discover_models(self):
        yolo_cand = APP_DIR / "majsoul_tile_yolov8s_v3.onnx"
        if yolo_cand.exists():
            try:
                self.vision = VisionPipelineV3(str(yolo_cand))
            except Exception as e:
                self.lbl_status.setText(f"YOLO 加载失败: {e}")

        # 按 V3 优先、V2 回退顺序自动发现模型
        risk_candidates = [
            APP_DIR / "decision_v3_stage1.onnx",
            APP_DIR / "decision_v3_stage1_ext3k.onnx",
            APP_DIR / "decision_v3_stage1_ext3k_frozen.onnx",
            APP_DIR / "decision_v3_stage1_smoke.onnx",
            APP_DIR / "river_reader_static_v2.onnx",
        ]
        for cand in risk_candidates:
            if cand.exists():
                try:
                    if self.risk.load_model(str(cand)):
                        break
                except Exception as e:
                    self.lbl_status.setText(f"模型加载失败 ({cand.name}): {e}")

        self._refresh_model_badge()

    def _refresh_model_badge(self):
        y_txt = f"YOLO:{self.vision.backend_name}" if self.vision else "YOLO:未加载"
        r_txt = f"Risk:{self.risk.backend_name}"
        self.lbl_model_badge.setText(f"{y_txt} | {r_txt}")

    def choose_yolo_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择 YOLOv8s V3 ONNX 模型", str(APP_DIR), "ONNX (*.onnx)")
        if not path:
            return
        try:
            self.vision = VisionPipelineV3(path)
            self._refresh_model_badge()
            self.lbl_status.setText(f"已加载 YOLO 模型: {Path(path).name}")
        except Exception as e:
            QMessageBox.critical(self, "加载失败", str(e))

    def choose_v2_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择读牌河/决策模型 ONNX", str(APP_DIR), "ONNX (*.onnx)")
        if not path:
            return
        try:
            if self.risk.load_model(path):
                self._refresh_model_badge()
                self.lbl_status.setText(f"已加载模型 ({self.risk.backend_name}): {Path(path).name}")
                if self.last_state is not None:
                    self._recompute_risk_only()
        except Exception as e:
            QMessageBox.critical(self, "加载失败", str(e))

    def _toggle_always_on_top(self, checked: bool):
        self.setWindowFlag(Qt.WindowStaysOnTopHint, checked)
        self.show()

    def _toggle_drawer(self):
        vis = not self.drawer_tabs.isVisible()
        self.drawer_tabs.setVisible(vis)
        self.btn_drawer.setText(
            "▼ 收起调试面板（YOLO 检测框预览 / 盘面 JSON / 详细耗时）" if vis
            else "▶ 展开调试面板（YOLO 检测框预览 / 盘面 JSON / 详细耗时）"
        )

    def _enter_mini_mode(self):
        self.hide()
        self.mini_hud.move(self.x() + 40, max(20, self.y()))
        self.mini_hud.show()

    def _exit_mini_mode(self):
        self.mini_hud.hide()
        self.show()
        self.raise_()

    def _ensure_vision_ready(self) -> bool:
        if self.vision is None:
            QMessageBox.warning(
                self,
                "未加载 YOLO 模型",
                "请先点击右上角「加载 YOLO V3」选择 majsoul_tile_yolov8s_v3.onnx（或将其直接放到本程序同目录下自动加载）。",
            )
            return False
        return True

    def trigger_screen_capture(self):
        if not self._ensure_vision_ready():
            return
        if self.worker is not None and self.worker.isRunning():
            return
        bgr, cap_ms = capture_screen_bgr(1)
        self._start_worker(bgr, cap_ms)

    def trigger_clipboard_capture(self):
        if not self._ensure_vision_ready():
            return
        t0 = time.perf_counter()
        bgr = capture_clipboard_bgr()
        if bgr is None:
            self.lbl_status.setText("剪贴板中未检测到图片（请先 Win+Shift+S 截屏）")
            return
        self._start_worker(bgr, (time.perf_counter() - t0) * 1000.0)

    def trigger_open_image(self):
        if not self._ensure_vision_ready():
            return
        path, _ = QFileDialog.getOpenFileName(self, "选择雀魂 16:9 截图", str(APP_DIR), "Images (*.png *.jpg *.jpeg)")
        if not path:
            return
        t0 = time.perf_counter()
        data = np.fromfile(path, dtype=np.uint8)
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if bgr is None:
            QMessageBox.warning(self, "读取失败", "无法解码该图片文件。")
            return
        self._start_worker(bgr, (time.perf_counter() - t0) * 1000.0)

    def _start_worker(self, bgr: np.ndarray, capture_ms: float):
        self.lbl_status.setText("正在并行识图与分析放铳率...")
        self.worker = AnalysisWorker(self.vision, self.risk, bgr, float(self.spin_conf.value()), capture_ms)
        self.worker.finished_ok.connect(self._on_analysis_done)
        self.worker.failed.connect(self._on_analysis_failed)
        self.worker.start()

    def _on_analysis_failed(self, err: str):
        self.lbl_status.setText(f"分析出错: {err}")
        QMessageBox.critical(self, "推理异常", err)

    def _on_analysis_done(self, state: dict, report: dict, debug_canvas: np.ndarray, timings: dict, bgr_img: np.ndarray):
        self.last_state = state
        self.last_report = report
        self.last_canvas = debug_canvas
        self.last_bgr = bgr_img
        self.latency_hist.append(timings["total_ms"])
        self._render_report(state, report, timings)

        if debug_canvas is not None:
            self.lbl_debug_img.setPixmap(bgr_to_qpixmap(debug_canvas))

    def _recompute_risk_only(self):
        if self.last_state is None:
            return
        report = self.risk.analyze(self.last_state)
        self.last_report = report
        timings = {
            "capture_ms": 0.0,
            "yolo_ms": 0.0,
            "ocr_ms": 0.0,
            **report["timings"],
            "total_ms": report["timings"]["risk_total_ms"],
        }
        self._render_report(self.last_state, report, timings)
        self.lbl_status.setText(f"已手动修正并重算（耗时 {timings['total_ms']:.1f} ms）")

    def _render_report(self, state: dict, report: dict, timings: dict):
        # 1. 场况胶囊
        self.lbl_round.setText(f"局数: {state.get('round', '--')}")
        self.lbl_rem.setText(f"余牌: {state.get('remaining_tiles', '--')}")
        doras = " ".join(tile_label_cn(t) for t in state.get("dora_indicators", [])) or "--"
        self.lbl_dora.setText(f"宝牌指示: {doras}")
        sw = state.get("seat_winds", {}).get("bottom", "--")
        self.lbl_wind.setText(f"自风: {sw}")
        self._update_score_capsules(state)

        # 2. 性能遥测
        avg_ms = sum(self.latency_hist) / max(len(self.latency_hist), 1)
        ram_mb = self.proc.memory_info().rss / (1024 * 1024)
        model_ver = report.get("model_version", "mock")
        if model_ver == "v3":
            inf_tag = f"V3 {timings.get('v3_ms', 0.0):.1f}"
        else:
            inf_tag = f"V2 {timings.get('v2_ms', 0.0):.1f}"
        self.lbl_telemetry.setText(
            f"总 {timings['total_ms']:.0f}ms (抓{timings['capture_ms']:.0f} | YOLO {timings['yolo_ms']:.0f} | OCR {timings['ocr_ms']:.0f} | {inf_tag} | 牌效 {timings['eff_ms']:.1f}) | 均{avg_ms:.0f}ms | {ram_mb:.0f}MB"
        )

        # 3. 三家威胁卡片
        for seat in OPP_SEATS:
            self.opp_cards[seat].update_data(report["opponents"][seat])

        # 4. 推荐结论
        safe = report.get("recommend_safe", [])
        bal = report.get("recommend_balanced", [])
        rec_v3 = report.get("recommend_v3", [])
        self.lbl_rec_safe.setText(
            "最稳弃和: " + ("  ".join(f"{x['tile_cn']}({x['total_deal_in_pct']:.1f}%)" for x in safe) if safe else "--")
        )
        self.lbl_rec_bal.setText(
            "攻守平衡: " + (
                "  ".join(
                    f"{x['tile_cn']}({x['total_deal_in_pct']:.1f}%/{x['shanten']}向)" if x["is_discard_turn"]
                    else f"{x['tile_cn']}({x['total_deal_in_pct']:.1f}%)"
                    for x in bal
                )
                if bal else "--"
            )
        )
        self.lbl_rec_v3.setText(
            "V3 推荐: " + ("  ".join(f"{x['token']}({x['prob_pct']:.1f}%)" for x in rec_v3) if rec_v3 else "--")
        )

        # 5. 重建手牌卡片
        while self.hand_cards_lay.count():
            item = self.hand_cards_lay.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        for h in report.get("hand_evals", []):
            col = risk_color_hex(h["total_deal_in_pct"])
            sh_txt = (
                f"{'听牌' if h['shanten'] == 0 else str(h['shanten']) + '向'} / {h['ukeire']}进"
                if h["is_discard_turn"] else f"当前{h['shanten']}向"
            )
            if h["causes_furiten"]:
                sh_txt += " 振听!"
            tag_txt = " · ".join(h["tags"][:2]) if h["tags"] else f"主威胁:{h['primary_threat_cn']}{h['primary_threat_pct']:.1f}%"

            has_v3 = h.get("v3_prob") is not None
            card_lines = [
                h["tile_cn"],
                f"{h['total_deal_in_pct']:.1f}%",
                sh_txt,
                tag_txt,
            ]
            if has_v3:
                card_lines.append(f"V3 {h['v3_prob'] * 100.0:.1f}%｜ΔQ {h.get('v3_delta_q', 0.0):+.2f}")

            btn = QPushButton("\n".join(card_lines))
            btn.setObjectName("TileCardBtn")
            btn.setFixedSize(98 if has_v3 else 88, 158 if has_v3 else 144)
            is_v3_top1 = bool(h.get("v3_recommended", False))
            border_col = "#FFD54F" if is_v3_top1 else col
            bg_col = "#1D2842" if is_v3_top1 else "#151F34"
            btn.setStyleSheet(
                f"QPushButton#TileCardBtn {{ background-color: {bg_col}; border: 2px solid {border_col}; border-radius: 9px; color: #E8F1FF; font-size: 11px; font-weight: bold; }}"
                f"QPushButton#TileCardBtn:hover {{ background-color: #1F2F4F; border: 2px solid #00F0FF; }}"
            )
            idx_copy = h["index"]
            tok_copy = h["token"]
            btn.clicked.connect(lambda _=False, i=idx_copy, t=tok_copy: self._edit_hand_tile(i, t))
            self.hand_cards_lay.addWidget(btn)
        self.hand_cards_lay.addStretch()

        # 6. JSON 与迷你悬浮条同步
        self.txt_json.setPlainText(
            json.dumps({"board_state": state, "timings": timings, "risk_summary": {
                "is_mock": report["is_mock"],
                "model_version": model_ver,
                "score_valid": bool(state.get("score_valid", False)),
                "scores": state.get("scores", {}),
                "honba": state.get("honba", 0),
                "riichi_sticks": state.get("riichi_sticks", 0),
                "opponents": {k: {"tenpai_pct": v["tenpai_pct"], "top_waits": v["top_waits"]} for k, v in report["opponents"].items()},
                "recommend_safe": report["recommend_safe"],
                "recommend_balanced": report["recommend_balanced"],
                "recommend_v3": rec_v3,
            }}, indent=2, ensure_ascii=False)
        )
        self.mini_hud.update_summary(report, timings["total_ms"])
        mock_tip = " [当前为 Mock 演示模式，放入 V3/V2 ONNX 自动切换真模型]" if report["is_mock"] else f" [{self.risk.backend_name}]"
        self.lbl_status.setText(f"分析完成 ({timings['total_ms']:.0f} ms){mock_tip}")

    def _update_score_capsules(self, state: dict):
        scores = state.get("scores") if isinstance(state.get("scores"), dict) else {}
        valid = bool(state.get("score_valid", False))
        meta = state.get("score_ocr") if isinstance(state.get("score_ocr"), dict) else {}
        normal_style = (
            "QPushButton#ScoreCapsule { background-color: #102B2B; border: 1px solid #13A08C;"
            " border-radius: 6px; padding: 3px 8px; color: #9EE6FF; font-weight: 600; }"
        )
        invalid_style = (
            "QPushButton#ScoreCapsule { background-color: #332814; border: 1px solid #FFB300;"
            " border-radius: 6px; padding: 3px 8px; color: #FFE08A; font-weight: 600; }"
        )
        for field, label_cn in SCORE_FIELDS:
            value = scores.get(field) if field in ("bottom", "right", "top", "left") else state.get(field)
            suffix = "根" if field == "riichi_sticks" and isinstance(value, int) else ""
            if isinstance(value, int) and not isinstance(value, bool):
                text = f"{label_cn}: {value}{suffix}"
            else:
                text = f"{label_cn}: ?"
            btn = self.score_buttons[field]
            btn.setText(text)
            btn.setStyleSheet(normal_style if valid else invalid_style)
            if valid:
                tip = "OCR 通过四人点数 + 供托 × 1000 = 100000 守恒校验；点击可手改"
                if meta.get("inferred_riichi_sticks"):
                    tip += "（供托由点数缺口反推）"
                if meta.get("manual_override"):
                    tip += "（已手动修正）"
                btn.setToolTip(tip)
            else:
                reason = meta.get("reason", "no_ocr_result")
                btn.setToolTip(
                    f"OCR 未通过场况校验（{reason}），V3 已回退 score_valid=False 平场；点击可手改"
                )
        if valid:
            self.lbl_score_hint.setText("场况 OCR: 守恒 ✓")
            if meta.get("inferred_riichi_sticks"):
                self.lbl_score_hint.setText("场况 OCR: 守恒 ✓（供托反推）")
            if meta.get("manual_override"):
                self.lbl_score_hint.setText(self.lbl_score_hint.text() + "·手改")
            self.lbl_score_hint.setStyleSheet("color: #38D996; font-size: 12px;")
        else:
            self.lbl_score_hint.setText("场况 OCR: 校验失败·已回退平场，可点击数字手改")
            self.lbl_score_hint.setStyleSheet("color: #FFB300; font-size: 12px;")

    def _edit_score_field(self, field: str):
        if self.last_state is None:
            return
        labels = dict(SCORE_FIELDS)
        if field in ("bottom", "right", "top", "left"):
            scores = self.last_state.get("scores")
            if not isinstance(scores, dict):
                scores = {}
            current = scores.get(field)
            if not isinstance(current, int):
                current = 25000
            title = f"手动修正{labels[field]}点数"
            prompt = (
                f"将{labels[field]}点数改为（100 的整数倍；四人点数+供托×1000 必须=100000）："
            )
            value, ok = QInputDialog.getInt(self, title, prompt, current, -999900, 999900, 100)
        else:
            current = self.last_state.get(field, 0)
            if not isinstance(current, int):
                current = 0
            if field == "honba":
                title, prompt = "手动修正本场", "本场数（0–20）："
                value, ok = QInputDialog.getInt(self, title, prompt, current, 0, 20, 1)
            else:
                title, prompt = "手动修正供托", "场上立直棒根数（0–12）："
                value, ok = QInputDialog.getInt(self, title, prompt, current, 0, 12, 1)
        if not ok:
            return
        result = apply_manual_score_edit(self.last_state, field, int(value))
        self._recompute_risk_only()
        elapsed = self.last_report["timings"]["risk_total_ms"] if self.last_report else 0.0
        if result["valid"]:
            self.lbl_status.setText(
                f"已手动修正{labels[field]}并重算（耗时 {elapsed:.1f} ms）；score_valid=True"
            )
        else:
            self.lbl_status.setText(
                f"已手动修正{labels[field]}并重算（耗时 {elapsed:.1f} ms）；"
                f"校验未通过({result['reason']})，score_valid=False 已回退平场"
            )

    def _edit_hand_tile(self, idx: int, old_token: str):
        if self.last_state is None:
            return
        new_tok, ok = QInputDialog.getItem(
            self,
            "手动修正手牌",
            f"将第 {idx + 1} 张手牌 ({old_token}) 修改为（修改后 20ms 瞬时重算）：",
            YOLO_37_NAMES,
            YOLO_37_NAMES.index(old_token) if old_token in YOLO_37_NAMES else 0,
            False,
        )
        if ok and new_tok:
            self.last_state["self_hand"][idx] = new_tok
            self._recompute_risk_only()

    def save_snapshot(self):
        if self.last_state is None or self.last_report is None:
            self.lbl_status.setText("暂无可收藏的对局分析结果")
            return
        SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        snap_dir = SNAPSHOT_DIR / f"{ts}_{self.last_state.get('round', 'kyoku')}"
        snap_dir.mkdir(parents=True, exist_ok=True)
        if self.last_bgr is not None:
            cv2.imencode(".png", self.last_bgr)[1].tofile(str(snap_dir / "screenshot.png"))
        if self.last_canvas is not None:
            cv2.imencode(".png", self.last_canvas)[1].tofile(str(snap_dir / "debug_boxes.png"))
        (snap_dir / "report.json").write_text(
            json.dumps(
                {"state": self.last_state, "report": self.last_report},
                indent=2,
                ensure_ascii=False,
                default=_snapshot_json_default,
            ),
            encoding="utf-8",
        )
        self.lbl_status.setText(f"已归档复盘快照 -> snapshots/{snap_dir.name}")

    def closeEvent(self, event):
        self.hotkey_bridge.stop()
        self.mini_hud.close()
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    win = TacticalHudWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
