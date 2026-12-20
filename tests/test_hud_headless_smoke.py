"""
可选的 HUD 无显示器烟雾测试（仅在装有 PySide6 且本地存在 smoke ONNX 时运行）。

用于验证 T6 接入的真实 UI 路径：main_hud 自动发现 V3 ONNX → RiskAnalysisEngine
V3 推理 → _render_report 更新 V3 推荐标签、手牌卡片与调试 JSON。

在无 PySide6/pynput 的环境（如普通 CPU CI、Colab）自动 skip，不影响主测试集。
"""
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
HUD_DIR = REPO_ROOT / "riichi_tactical_hud"
ARTIFACT = REPO_ROOT.parent / "_artifacts" / "v3_smoke" / "ckpt_v3_smoke" / "decision_v3_stage1_smoke.onnx"


def _sample_state():
    return {
        "round": "東2局",
        "remaining_tiles": 42,
        "dealer": "right",
        "seat_winds": {"bottom": "北", "right": "东", "top": "南", "left": "西"},
        "dora_indicators": ["4m"],
        "self_hand": [
            "1m", "2m", "3m", "5m", "0m", "2p", "3p", "4p",
            "6s", "7s", "8s", "5z", "5z", "1z",
        ],
        "rivers": {
            "bottom": ["9m", "1p"],
            "right": ["1z", "9s", "3m*"],
            "top": ["7z", "2s"],
            "left": ["1m", "8p"],
        },
        "melds": {"bottom": [], "right": [], "top": ["6z", "6z", "6z"], "left": ["7z", "7z"]},
    }


def test_main_hud_headless_v3_smoke(monkeypatch, tmp_path):
    pytest.importorskip("PySide6")
    pytest.importorskip("pynput")
    if not ARTIFACT.exists():
        pytest.skip(f"smoke ONNX not found: {ARTIFACT}")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")

    if str(HUD_DIR) not in sys.path:
        sys.path.insert(0, str(HUD_DIR))

    # 将 smoke ONNX 复制到受控的 APP_DIR，验证 auto-discover 的 V3 优先路径
    app_dir = tmp_path / "hud"
    app_dir.mkdir()
    shutil.copy2(ARTIFACT, app_dir / "decision_v3_stage1.onnx")

    import main_hud
    from PySide6.QtWidgets import QApplication

    monkeypatch.setattr(main_hud, "APP_DIR", app_dir)
    app = QApplication.instance() or QApplication([])
    win = main_hud.TacticalHudWindow()
    try:
        assert win.risk.model_version == "v3"
        state = _sample_state()
        report = win.risk.analyze(state)
        timings = {
            "capture_ms": 0.0,
            "yolo_ms": 0.0,
            "ocr_ms": 0.0,
            "total_ms": report["timings"]["risk_total_ms"],
            **report["timings"],
        }
        win._render_report(state, report, timings)

        assert "V3 推荐" in win.lbl_rec_v3.text()
        assert len(report["recommend_v3"]) == 3
        assert all(report["recommend_v3"][i]["prob"] >= report["recommend_v3"][i + 1]["prob"] for i in range(2))
        # 14 张手牌 + 末尾 stretch
        assert win.hand_cards_lay.count() >= 15
        summary = json.loads(win.txt_json.toPlainText())["risk_summary"]
        assert summary["model_version"] == "v3"
        assert len(summary["recommend_v3"]) == 3
    finally:
        try:
            win.hotkey_bridge.stop()
        except Exception:
            pass
        win.close()
        app.processEvents()


def test_snapshot_report_serializes_river_sets():
    pytest.importorskip("PySide6")
    if str(HUD_DIR) not in sys.path:
        sys.path.insert(0, str(HUD_DIR))

    import main_hud

    payload = {
        "report": {
            "opponents": {
                "right": {"river_set": {27, 2, 26}},
                "left": {"river_set": set()},
            }
        }
    }
    text = json.dumps(
        payload, ensure_ascii=False, default=main_hud._snapshot_json_default
    )
    assert json.loads(text)["report"]["opponents"]["right"]["river_set"] == [2, 26, 27]
    assert json.loads(text)["report"]["opponents"]["left"]["river_set"] == []
    with pytest.raises(TypeError):
        main_hud._snapshot_json_default(object())
