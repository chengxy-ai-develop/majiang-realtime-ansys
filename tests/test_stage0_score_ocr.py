"""Stage 0 场况 OCR 后端的纯逻辑测试：解析、守恒、手改与失败回退。"""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
HUD_DIR = REPO_ROOT / "riichi_tactical_hud"
if str(HUD_DIR) not in sys.path:
    sys.path.insert(0, str(HUD_DIR))

from vision_engine import (  # noqa: E402
    Stage0OcrReader,
    apply_manual_score_edit,
    parse_counter_text,
    parse_score_text,
    validate_score_fields,
)


VALID_SCORES = {"bottom": 22500, "right": 22000, "top": 37000, "left": 17500}


@pytest.mark.parametrize(
    "text,expected",
    [
        ("22500", 22500),
        (" 37,000 ", 37000),
        ("−1200", -1200),
        ("100", 100),
        ("22550", None),
        ("123", None),
        ("abc", None),
        ("1234567", None),
        ("", None),
    ],
)
def test_parse_score_text(text, expected):
    assert parse_score_text(text) == expected


@pytest.mark.parametrize(
    "text,expected",
    [("x1", 1), ("图x0", 0), ("围×０", 0), ("ax12", 12), ("x21", 21), ("x", None), ("x1a", None)],
)
def test_parse_counter_text(text, expected):
    assert parse_counter_text(text) == expected


def test_score_conservation_accepts_exact_scores_and_sticks():
    result = validate_score_fields(VALID_SCORES, 0, 1)
    assert result["valid"] is True
    assert result["reason"] == "ok"
    assert result["total_with_sticks"] == 100000
    assert result["riichi_sticks"] == 1
    assert result["inferred_riichi_sticks"] is False


def test_score_conservation_can_infer_sticks_from_gap():
    # 点数之和为99000，OCR 漏读/读错供托时由缺口反推 1 根。
    for bad_sticks in (None, 0, 4, 13):
        result = validate_score_fields(VALID_SCORES, 0, bad_sticks)
        assert result["valid"] is True
        assert result["reason"] == "riichi_sticks_inferred"
        assert result["riichi_sticks"] == 1
        assert result["inferred_riichi_sticks"] is True
        assert result["total_with_sticks"] == 100000


@pytest.mark.parametrize(
    "scores,honba,sticks,reason",
    [
        ({**VALID_SCORES, "bottom": 22550}, 0, 1, "invalid_or_missing_scores"),
        ({k: v for k, v in VALID_SCORES.items() if k != "left"}, 0, 1, "invalid_or_missing_scores"),
        ({**VALID_SCORES, "bottom": 25500}, 0, 1, "score_conservation_failed"),
        ({**VALID_SCORES, "bottom": 22500 - 1500}, 0, 1, "score_conservation_failed"),
        (VALID_SCORES, 21, 1, "invalid_or_missing_honba"),
        (VALID_SCORES, None, 1, "invalid_or_missing_honba"),
    ],
)
def test_invalid_ocr_never_becomes_score_valid(scores, honba, sticks, reason):
    result = validate_score_fields(scores, honba, sticks)
    assert result["valid"] is False
    assert result["reason"] == reason


def test_negative_score_and_zero_sticks_are_valid():
    scores = {"bottom": -1000, "right": 30000, "top": 40000, "left": 31000}
    result = validate_score_fields(scores, 3, 0)
    assert result["valid"] is True
    assert result["total_with_sticks"] == 100000
    assert result["honba"] == 3


def test_manual_score_edit_recomputes_validity_and_can_recover():
    state = {
        "scores": dict(VALID_SCORES),
        "honba": 0,
        "riichi_sticks": 1,
        "score_valid": True,
        "score_ocr": {"valid": True, "reason": "ok", "manual_override": False},
    }
    bad = apply_manual_score_edit(state, "bottom", 25500)
    assert bad["valid"] is False
    assert state["score_valid"] is False
    assert state["score_ocr"]["manual_override"] is True
    assert state["scores"]["bottom"] == 25500

    good = apply_manual_score_edit(state, "bottom", 22500)
    assert good["valid"] is True
    assert state["score_valid"] is True
    assert state["riichi_sticks"] == 1
    assert state["score_ocr"]["reason"] == "ok"

    json.dumps(state, ensure_ascii=False)


def test_score_token_classification_matches_real_layout():
    # 中央裁剪 240x160 的相对坐标；模拟 RapidOCR 返回的轴对齐四家数字与局数/余牌。
    result = [
        ([[80, 15], [155, 15], [155, 35], [80, 35]], "37000", "0.82"),
        ([[80, 50], [160, 50], [160, 80], [80, 80]], "南1局", "0.73"),
        ([[20, 55], [55, 55], [55, 115], [20, 115]], "17500", "0.78"),
        ([[190, 52], [225, 52], [225, 108], [190, 108]], "22000", "0.83"),
        ([[80, 90], [160, 90], [160, 115], [80, 115]], "余35", "0.72"),
        ([[80, 132], [160, 132], [160, 152], [80, 152]], "22500", "0.74"),
    ]

    def fake_ocr(_crop):
        return result, [0.1, 0.0, 0.1]

    scores, tokens = Stage0OcrReader._read_scores(fake_ocr, np.zeros((160, 240, 3), dtype=np.uint8))
    assert scores == {"top": 37000, "left": 17500, "right": 22000, "bottom": 22500}
    assert len(tokens) == 6
    assert [t["text"] for t in tokens if t["seat"] is None] == ["南1局", "余35"]
