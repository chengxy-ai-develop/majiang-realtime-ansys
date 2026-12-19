"""
T6 HUD 接入 V3 模型集成测试（纯 CPU 可跑，不依赖 Colab 或显示器）。
覆盖：
1. V3 / V2 / Mock 自动识别与乱序输出名映射；
2. V3 报告字段、masked softmax、普通 5 / 赤 5 / 重复牌映射、min(q1, q2) 与 delta_q；
3. V2 / Mock 向后兼容与统一 _split_meld_tiles_approx（含暗杠 2 张可见）；
4. 可选真实 smoke ONNX 推理验证；
5. main_hud.py 语法编译检查。
"""
import os
import py_compile
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Sequence

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
HUD_DIR = REPO_ROOT / "riichi_tactical_hud"
if str(HUD_DIR) not in sys.path:
    sys.path.insert(0, str(HUD_DIR))

import obs_spec_v3
import risk_engine


def _make_sample_state(self_hand=None, self_melds=None) -> dict:
    if self_hand is None:
        # 14 张可切牌手牌，同时包含普通 5m、赤 0m、以及两张重复的 5z
        self_hand = [
            "1m", "2m", "3m", "5m", "0m",
            "2p", "3p", "4p",
            "6s", "7s", "8s",
            "5z", "5z", "1z",
        ]
    return {
        "round": "東2局",
        "remaining_tiles": 42,
        "dealer": "right",
        "seat_winds": {"bottom": "北", "right": "东", "top": "南", "left": "西"},
        "dora_indicators": ["4m"],
        "self_hand": list(self_hand),
        "rivers": {
            "bottom": ["9m", "1p"],
            "right": ["1z", "9s", "3m*"],
            "top": ["7z", "2s"],
            "left": ["1m", "8p"],
        },
        "melds": {
            "bottom": list(self_melds) if self_melds is not None else [],
            "right": [],
            "top": ["6z", "6z", "6z"],
            "left": ["7z", "7z"],  # 暗杠 2 张可见
        },
    }


class _FakeSession:
    def __init__(self, input_names: Sequence[str], output_names: Sequence[str], outputs_by_name: Dict[str, np.ndarray]):
        self._inputs = [SimpleNamespace(name=n) for n in input_names]
        self._outputs = [SimpleNamespace(name=n) for n in output_names]
        self._outputs_by_name = outputs_by_name
        self.last_feed = None

    def get_inputs(self):
        return self._inputs

    def get_outputs(self):
        return self._outputs

    def run(self, output_names, feed_dict):
        self.last_feed = feed_dict
        return [self._outputs_by_name[o.name] for o in self._outputs]


def _make_v3_outputs() -> Dict[str, np.ndarray]:
    # 合法动作中：1z(aid=30) 最高，5m(aid=4) 第二，0m(aid=9) 第三，5z(aid=34) 第四
    # 同时给非法动作 9p(aid=18) 设极大 logit，验证 masked softmax 严格置 0
    logits = np.full((1, 37), -5.0, dtype=np.float32)
    logits[0, obs_spec_v3.token_to_action_id("1z")] = 3.0
    logits[0, obs_spec_v3.token_to_action_id("5m")] = 2.0
    logits[0, obs_spec_v3.token_to_action_id("0m")] = 1.0
    logits[0, obs_spec_v3.token_to_action_id("5z")] = 0.5
    logits[0, obs_spec_v3.token_to_action_id("9p")] = 99.0  # 非法动作

    q1 = np.full((1, 37), -0.5, dtype=np.float32)
    q2 = np.full((1, 37), -0.2, dtype=np.float32)
    aid_1z = obs_spec_v3.token_to_action_id("1z")
    aid_5m = obs_spec_v3.token_to_action_id("5m")
    aid_0m = obs_spec_v3.token_to_action_id("0m")
    aid_5z = obs_spec_v3.token_to_action_id("5z")

    q1[0, aid_1z], q2[0, aid_1z] = 0.80, 0.60   # min = 0.60 (max legal q)
    q1[0, aid_5m], q2[0, aid_5m] = 0.30, 0.50   # min = 0.30 -> delta_q = -0.30
    q1[0, aid_0m], q2[0, aid_0m] = 0.45, 0.10   # min = 0.10 -> delta_q = -0.50
    q1[0, aid_5z], q2[0, aid_5z] = -0.10, -0.05  # min = -0.10 -> delta_q = -0.70

    aux_tenpai = np.array([[2.0, -1.0, 0.0]], dtype=np.float32)
    aux_wait = np.full((1, 3, 34), -4.0, dtype=np.float32)
    aux_wait[0, 0, 12] = 1.5  # 下家对 4p(tid=12) 高危

    return {
        "policy_logits": logits,
        "q1": q1,
        "q2": q2,
        "v": np.array([[0.25]], dtype=np.float32),
        "aux_tenpai": aux_tenpai,
        "aux_wait": aux_wait,
        "aux_score": np.array([[-1.25]], dtype=np.float32),
    }


def test_auto_detect_v3_and_shuffled_outputs(monkeypatch, tmp_path):
    dummy = tmp_path / "decision_v3_stage1_smoke.onnx"
    dummy.write_bytes(b"fake-onnx")

    shuffled_out = ["aux_wait", "q2", "v", "policy_logits", "aux_score", "q1", "aux_tenpai"]
    fake_sess = _FakeSession(obs_spec_v3.ONNX_INPUT_NAMES, shuffled_out, _make_v3_outputs())

    monkeypatch.setattr(risk_engine, "select_ort_providers", lambda: (["CPUExecutionProvider"], "CPU"))
    monkeypatch.setattr(risk_engine.ort, "InferenceSession", lambda *a, **kw: fake_sess)

    eng = risk_engine.RiskAnalysisEngine()
    assert eng.model_version == "mock"
    assert eng.is_mock is True

    assert eng.load_model(str(dummy)) is True
    assert eng.model_version == "v3"
    assert eng.backend_name == "V3-CPU"
    assert eng.is_mock is False

    report = eng.analyze(_make_sample_state())
    assert report["model_version"] == "v3"
    assert report["recommend_v3"][0]["token"] == "1z"
    assert report["v3_value"] == pytest.approx(0.25, abs=1e-6)
    assert report["v3_aux_score"] == pytest.approx(-1.25, abs=1e-6)


def test_auto_detect_v2(monkeypatch, tmp_path):
    dummy = tmp_path / "river_reader_static_v2.onnx"
    dummy.write_bytes(b"fake-v2")

    v2_outputs = {
        "tenpai_logit": np.array([1.2, -0.5, 0.3], dtype=np.float32),
        "wait_logits": np.full((3, 34), -3.0, dtype=np.float32),
    }
    fake_sess = _FakeSession(
        ["river_tiles", "river_meta", "tile_planes", "global_feats"],
        ["tenpai_logit", "wait_logits"],
        v2_outputs,
    )
    monkeypatch.setattr(risk_engine, "select_ort_providers", lambda: (["CPUExecutionProvider"], "CPU"))
    monkeypatch.setattr(risk_engine.ort, "InferenceSession", lambda *a, **kw: fake_sess)

    eng = risk_engine.RiskAnalysisEngine(str(dummy))
    assert eng.model_version == "v2"
    assert eng.backend_name == "V2-CPU"
    assert eng.is_mock is False


def test_load_model_missing_and_unknown(monkeypatch, tmp_path):
    eng = risk_engine.RiskAnalysisEngine()
    assert eng.load_model(str(tmp_path / "not_exists.onnx")) is False
    assert eng.model_version == "mock"

    unknown_file = tmp_path / "unknown.onnx"
    unknown_file.write_bytes(b"fake")
    fake_sess = _FakeSession(["foo_input"], ["bar_output"], {"bar_output": np.zeros((1,), dtype=np.float32)})
    monkeypatch.setattr(risk_engine, "select_ort_providers", lambda: (["CPUExecutionProvider"], "CPU"))
    monkeypatch.setattr(risk_engine.ort, "InferenceSession", lambda *a, **kw: fake_sess)

    with pytest.raises(ValueError, match="无法识别"):
        eng.load_model(str(unknown_file))
    # 失败后不应破坏原有 Mock 状态
    assert eng.model_version == "mock"
    assert eng.is_mock is True


def test_v3_report_structure_and_aka_mapping(monkeypatch, tmp_path):
    dummy = tmp_path / "v3.onnx"
    dummy.write_bytes(b"fake-v3")
    fake_sess = _FakeSession(obs_spec_v3.ONNX_INPUT_NAMES, obs_spec_v3.ONNX_OUTPUT_NAMES, _make_v3_outputs())
    monkeypatch.setattr(risk_engine, "select_ort_providers", lambda: (["CPUExecutionProvider"], "CPU"))
    monkeypatch.setattr(risk_engine.ort, "InferenceSession", lambda *a, **kw: fake_sess)

    eng = risk_engine.RiskAnalysisEngine(str(dummy))
    state = _make_sample_state()
    obs = obs_spec_v3.build_v3_observation(state)
    report = eng.analyze(state)

    assert report["model_version"] == "v3"
    assert report["is_mock"] is False
    assert report["timings"]["v2_ms"] == 0.0
    assert report["timings"]["v3_ms"] >= 0.0
    assert report["timings"]["risk_total_ms"] >= 0.0

    rec_v3 = report["recommend_v3"]
    assert 1 <= len(rec_v3) <= 3
    assert [r["token"] for r in rec_v3] == ["1z", "5m", "0m"]
    assert rec_v3[0]["prob"] > rec_v3[1]["prob"] > rec_v3[2]["prob"]
    for r in rec_v3:
        assert obs["legal_mask"][r["action_id"]] > 0.5
        assert r["token"] != "9p"

    # 验证手牌中唯一合法动作概率和为 1.0
    unique_probs = {}
    for h in report["hand_evals"]:
        unique_probs[h["v3_action_id"]] = h["v3_prob"]
    assert sum(unique_probs.values()) == pytest.approx(1.0, abs=1e-5)

    # 普通 5m 与赤 0m 映射为不同动作 ID、不同概率与 Q
    eval_5m = next(h for h in report["hand_evals"] if h["token"] == "5m")
    eval_0m = next(h for h in report["hand_evals"] if h["token"] == "0m")
    assert eval_5m["v3_action_id"] == obs_spec_v3.token_to_action_id("5m")
    assert eval_0m["v3_action_id"] == obs_spec_v3.token_to_action_id("0m")
    assert eval_5m["v3_action_id"] != eval_0m["v3_action_id"]
    assert eval_5m["v3_prob"] > eval_0m["v3_prob"]
    assert eval_5m["v3_q"] == pytest.approx(0.30, abs=1e-5)
    assert eval_0m["v3_q"] == pytest.approx(0.10, abs=1e-5)
    assert eval_5m["v3_delta_q"] == pytest.approx(-0.30, abs=1e-5)
    assert eval_0m["v3_delta_q"] == pytest.approx(-0.50, abs=1e-5)

    # 重复的 5z 得到完全一致的动作分
    evals_5z = [h for h in report["hand_evals"] if h["token"] == "5z"]
    assert len(evals_5z) == 2
    assert evals_5z[0]["v3_action_id"] == evals_5z[1]["v3_action_id"]
    assert evals_5z[0]["v3_prob"] == evals_5z[1]["v3_prob"]
    assert evals_5z[0]["v3_q"] == pytest.approx(-0.10, abs=1e-5)
    assert evals_5z[0]["v3_delta_q"] == pytest.approx(-0.70, abs=1e-5)
    assert evals_5z[0]["v3_recommended"] is False

    # Top-1 推荐标志仅 1z 为 True
    eval_1z = next(h for h in report["hand_evals"] if h["token"] == "1z")
    assert eval_1z["v3_recommended"] is True
    assert eval_1z["v3_delta_q"] == pytest.approx(0.0, abs=1e-5)

    # 辅助头输出接入三家威胁
    assert report["opponents"]["right"]["tenpai_prob"] >= 0.99  # 下家立直保底 >= 0.99
    assert report["v3_value"] == pytest.approx(0.25, abs=1e-6)
    assert report["v3_aux_score"] == pytest.approx(-1.25, abs=1e-6)


def test_v3_bad_output_shape_raises(monkeypatch, tmp_path):
    dummy = tmp_path / "v3_bad.onnx"
    dummy.write_bytes(b"fake-v3")
    bad_outputs = _make_v3_outputs()
    bad_outputs["policy_logits"] = np.zeros((2, 37), dtype=np.float32)  # 错误批次维
    fake_sess = _FakeSession(obs_spec_v3.ONNX_INPUT_NAMES, obs_spec_v3.ONNX_OUTPUT_NAMES, bad_outputs)
    monkeypatch.setattr(risk_engine, "select_ort_providers", lambda: (["CPUExecutionProvider"], "CPU"))
    monkeypatch.setattr(risk_engine.ort, "InferenceSession", lambda *a, **kw: fake_sess)

    eng = risk_engine.RiskAnalysisEngine(str(dummy))
    with pytest.raises(ValueError, match="policy_logits"):
        eng.analyze(_make_sample_state())


def test_v2_and_mock_compatibility(monkeypatch, tmp_path):
    state = _make_sample_state()

    # 1. Mock 模式
    mock_eng = risk_engine.RiskAnalysisEngine()
    mock_rep = mock_eng.analyze(state)
    assert mock_rep["model_version"] == "mock"
    assert mock_rep["is_mock"] is True
    assert mock_rep["recommend_v3"] == []
    assert mock_rep["v3_value"] is None
    assert mock_rep["v3_aux_score"] is None
    assert "recommend_safe" in mock_rep and "recommend_balanced" in mock_rep
    assert "v2_ms" in mock_rep["timings"] and "v3_ms" in mock_rep["timings"]
    assert all("v3_prob" not in h for h in mock_rep["hand_evals"])

    # 2. V2 模式
    dummy_v2 = tmp_path / "v2.onnx"
    dummy_v2.write_bytes(b"fake-v2")
    v2_outputs = {
        "tenpai_logit": np.array([1.5, -0.5, 0.1], dtype=np.float32),
        "wait_logits": np.full((3, 34), -3.0, dtype=np.float32),
    }
    fake_v2 = _FakeSession(
        ["river_tiles", "river_meta", "tile_planes", "global_feats"],
        ["tenpai_logit", "wait_logits"],
        v2_outputs,
    )
    monkeypatch.setattr(risk_engine, "select_ort_providers", lambda: (["CPUExecutionProvider"], "CPU"))
    monkeypatch.setattr(risk_engine.ort, "InferenceSession", lambda *a, **kw: fake_v2)

    v2_eng = risk_engine.RiskAnalysisEngine(str(dummy_v2))
    v2_rep = v2_eng.analyze(state)
    assert v2_rep["model_version"] == "v2"
    assert v2_rep["is_mock"] is False
    assert v2_rep["recommend_v3"] == []
    assert v2_rep["v3_value"] is None
    assert v2_rep["v3_aux_score"] is None
    assert v2_rep["timings"]["v3_ms"] == 0.0
    assert len(v2_rep["hand_evals"]) == len(state["self_hand"])
    assert all("v3_prob" not in h for h in v2_rep["hand_evals"])


def test_unified_split_meld_tiles_approx():
    assert risk_engine._split_meld_tiles_approx is obs_spec_v3.split_meld_tiles_approx

    cases = [
        ["1m", "2m", "3m"],               # 吃
        ["5p", "5p", "0p"],               # 碰（含赤 5）
        ["7z", "7z"],                     # 暗杠 2 张可见 -> ponkan_cnt == 1
        ["1m", "2m", "3m", "7z", "7z"],   # 混合
    ]
    for tokens in cases:
        assert risk_engine._split_meld_tiles_approx(tokens) == obs_spec_v3.split_meld_tiles_approx(tokens)

    _, _, chi_c, ponkan_c = risk_engine._split_meld_tiles_approx(["7z", "7z"])
    assert chi_c == 0
    assert ponkan_c == 1

    # 11 张手牌 + 自家暗杠 2 张可见 -> 属于可切牌回合
    state = _make_sample_state(
        self_hand=["1m", "2m", "3m", "4p", "5p", "6p", "2s", "3s", "4s", "1z", "2z"],
        self_melds=["7z", "7z"],
    )
    rep = risk_engine.RiskAnalysisEngine().analyze(state)
    assert rep["hand_evals"] and rep["hand_evals"][0]["is_discard_turn"] is True


def test_real_smoke_onnx_if_present():
    env_path = os.environ.get("V3_SMOKE_ONNX", "").strip()
    candidates = []
    if env_path:
        candidates.append(Path(env_path))
    candidates.extend([
        REPO_ROOT.parent / "_artifacts" / "v3_smoke" / "ckpt_v3_smoke" / "decision_v3_stage1_smoke.onnx",
        REPO_ROOT / "_artifacts" / "v3_smoke" / "ckpt_v3_smoke" / "decision_v3_stage1_smoke.onnx",
    ])
    onnx_path = next((p for p in candidates if p.exists()), None)
    if onnx_path is None:
        pytest.skip("未找到真实 smoke ONNX，跳过实测")

    eng = risk_engine.RiskAnalysisEngine(str(onnx_path))
    assert eng.model_version == "v3"
    assert eng.is_mock is False

    state = _make_sample_state()
    obs = obs_spec_v3.build_v3_observation(state)
    rep = eng.analyze(state)
    assert rep["model_version"] == "v3"
    assert len(rep["recommend_v3"]) >= 1
    assert np.isfinite(rep["v3_value"])
    assert np.isfinite(rep["v3_aux_score"])
    for r in rep["recommend_v3"]:
        assert obs["legal_mask"][r["action_id"]] > 0.5
        assert np.isfinite(r["prob"])
        assert np.isfinite(r["q"])
    unique_probs = {h["v3_action_id"]: h["v3_prob"] for h in rep["hand_evals"]}
    assert sum(unique_probs.values()) == pytest.approx(1.0, abs=1e-4)


def test_main_hud_compiles():
    py_compile.compile(str(HUD_DIR / "main_hud.py"), doraise=True)
