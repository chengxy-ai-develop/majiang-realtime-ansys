"""
ObservationSpec V3 单元测试：
- 37 维动作映射与反向映射（含 0m/0p/0s 与 5mr/5pr/5sr）
- shape / dtype / 值域 / 无 NaN
- legal_mask 与手牌+赤 5 严格一致（只有赤 5、只有普通 5、同时持有 5 与赤 5）
- action_feats 非法行全 0、振听判定、最小向听标记
- score_valid=False 与 apply_score_dropout 平场回退
"""
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
HUD_DIR = REPO_ROOT / "riichi_tactical_hud"
if str(HUD_DIR) not in sys.path:
    sys.path.insert(0, str(HUD_DIR))

from obs_spec_v3 import (
    ACTION_DIM,
    ACTION_FEAT_DIM,
    ACTION_IS_AKA,
    ACTION_NAMES,
    OPP_COUNT,
    OPP_GLOBAL_DIM,
    OPP_RIVER_LEN,
    OPP_RIVER_META_DIM,
    OPP_TILE_PLANES,
    SELF_PLANE_CHANNELS,
    TABLE_GLOBAL_DIM,
    TABLE_GLOBAL_INDEX,
    TILE_TYPES,
    action_id_to_tile,
    apply_score_dropout,
    build_v3_observation,
    tile_to_action_id,
    token_to_action_id,
)
from tile_utils import YOLO_37_NAMES


def _sample_state(self_hand, scores=None, rivers=None, melds=None, dora_indicators=None):
    return {
        "round": "南2局",
        "remaining_tiles": 42,
        "dealer": "right",
        "seat_winds": {"bottom": "北", "right": "东", "top": "南", "left": "西"},
        "dora_indicators": dora_indicators if dora_indicators is not None else ["4m"],
        "self_hand": list(self_hand),
        "rivers": rivers
        if rivers is not None
        else {
            "bottom": ["1m", "9p"],
            "right": ["1z", "2z", "3z*"],
            "top": ["9s", "8s"],
            "left": ["7z"],
        },
        "melds": melds
        if melds is not None
        else {"bottom": [], "right": [], "top": ["2p", "3p", "4p"], "left": []},
        "scores": scores if scores is not None else {"bottom": 21000, "right": 35000, "top": 24000, "left": 20000},
        "honba": 2,
        "riichi_sticks": 1,
        "score_valid": True,
    }


def test_action_mapping_roundtrip():
    assert len(ACTION_NAMES) == ACTION_DIM == 37
    assert tuple(YOLO_37_NAMES) == ACTION_NAMES
    for aid, name in enumerate(ACTION_NAMES):
        tid, is_aka = action_id_to_tile(aid)
        assert 0 <= tid < TILE_TYPES
        assert tile_to_action_id(tid, is_aka) == aid
        assert token_to_action_id(name) == aid
        assert ACTION_IS_AKA[aid] == is_aka

    # MJAI 赤 5 与雀魂 0 写法一致
    assert token_to_action_id("5mr") == token_to_action_id("0m") == 9
    assert token_to_action_id("5pr") == token_to_action_id("0p") == 19
    assert token_to_action_id("5sr") == token_to_action_id("0s") == 29
    assert token_to_action_id("5m") == 4
    assert token_to_action_id("5p") == 14
    assert token_to_action_id("5s") == 24
    assert token_to_action_id("E") == token_to_action_id("1z") == 30


def test_shapes_dtypes_ranges_and_no_nan():
    hand = ["1m", "2m", "3m", "4m", "5m", "0m", "6m", "2p", "3p", "4p", "6s", "7s", "8s", "5z"]
    obs = build_v3_observation(_sample_state(hand))

    assert obs["self_planes"].shape == (SELF_PLANE_CHANNELS, TILE_TYPES)
    assert obs["action_feats"].shape == (ACTION_DIM, ACTION_FEAT_DIM)
    assert obs["legal_mask"].shape == (ACTION_DIM,)
    assert obs["opp_river_tiles"].shape == (OPP_COUNT, OPP_RIVER_LEN)
    assert obs["opp_river_meta"].shape == (OPP_COUNT, OPP_RIVER_LEN, OPP_RIVER_META_DIM)
    assert obs["opp_tile_planes"].shape == (OPP_COUNT, OPP_TILE_PLANES, TILE_TYPES)
    assert obs["opp_global_feats"].shape == (OPP_COUNT, OPP_GLOBAL_DIM)
    assert obs["table_global_feats"].shape == (TABLE_GLOBAL_DIM,)

    assert obs["opp_river_tiles"].dtype == np.int64
    for k, v in obs.items():
        if k != "opp_river_tiles":
            assert v.dtype == np.float32
        assert not np.isnan(v).any(), f"NaN in {k}"
        assert not np.isinf(v).any(), f"Inf in {k}"

    assert obs["self_planes"].min() >= 0.0 and obs["self_planes"].max() <= 1.0
    assert obs["action_feats"].min() >= 0.0 and obs["action_feats"].max() <= 1.0
    assert set(np.unique(obs["legal_mask"])).issubset({0.0, 1.0})


def test_aka5_vs_normal5_legal_mask_and_action_feats():
    # 1) 同时有 5m 和 0m：两个动作均合法
    hand_both = ["1m", "2m", "3m", "5m", "0m", "6m", "2p", "3p", "4p", "6s", "7s", "8s", "5z", "5z"]
    obs_both = build_v3_observation(_sample_state(hand_both, dora_indicators=["4m"]))
    assert obs_both["legal_mask"][4] == 1.0   # 5m
    assert obs_both["legal_mask"][9] == 1.0   # 0m
    assert obs_both["action_feats"][4, 4] == 0.0  # 5m 非赤
    assert obs_both["action_feats"][9, 4] == 1.0  # 0m 是赤
    assert obs_both["action_feats"][4, 5] == 1.0  # 4m 指示 -> 5m 为宝牌
    assert obs_both["action_feats"][9, 5] == 1.0  # 0m 牌种也是宝牌
    assert obs_both["self_planes"][2, 4] == 1.0   # 手牌赤万位置标记

    # 2) 仅有 0m（无普通 5m）：仅 0m 合法，5m 非法且 action_feats 全 0
    hand_only_aka = ["1m", "2m", "3m", "0m", "6m", "7m", "2p", "3p", "4p", "6s", "7s", "8s", "5z", "5z"]
    obs_aka = build_v3_observation(_sample_state(hand_only_aka))
    assert obs_aka["legal_mask"][4] == 0.0
    assert obs_aka["legal_mask"][9] == 1.0
    assert np.all(obs_aka["action_feats"][4] == 0.0)

    # 3) 仅有普通 5m（无 0m）：仅 5m 合法，0m 非法且 action_feats 全 0
    hand_only_norm = ["1m", "2m", "3m", "5m", "6m", "7m", "2p", "3p", "4p", "6s", "7s", "8s", "5z", "5z"]
    obs_norm = build_v3_observation(_sample_state(hand_only_norm))
    assert obs_norm["legal_mask"][4] == 1.0
    assert obs_norm["legal_mask"][9] == 0.0
    assert np.all(obs_norm["action_feats"][9] == 0.0)

    # 所有非法动作行必须全 0
    illegal_rows = obs_norm["legal_mask"] < 0.5
    assert np.all(obs_norm["action_feats"][illegal_rows] == 0.0)


def test_furiten_and_min_shanten_action_feats():
    # 手牌切 9s 听 1m/4m，但自家牌河已有 1m -> 切 9s 应判定 causes_furiten = 1
    hand = ["2m", "3m", "4p", "5p", "6p", "7p", "8p", "9p", "2s", "3s", "4s", "5z", "5z", "9s"]
    obs = build_v3_observation(_sample_state(hand, rivers={"bottom": ["1m"], "right": [], "top": [], "left": []}))
    aid_9s = token_to_action_id("9s")
    assert obs["legal_mask"][aid_9s] == 1.0
    assert obs["action_feats"][aid_9s, 0] == 0.0  # 0 向听（听牌）
    assert obs["action_feats"][aid_9s, 2] == 1.0  # 保持最低向听
    assert obs["action_feats"][aid_9s, 3] == 1.0  # 振听


def test_score_valid_and_dropout():
    hand = ["1m", "2m", "3m", "4m", "5m", "6m", "2p", "3p", "4p", "6s", "7s", "8s", "5z", "5z"]
    obs_valid = build_v3_observation(_sample_state(hand), score_valid=True)
    obs_invalid = build_v3_observation(_sample_state(hand), score_valid=False)

    assert obs_valid["table_global_feats"][TABLE_GLOBAL_INDEX["score_valid"]] == 1.0
    assert obs_invalid["table_global_feats"][TABLE_GLOBAL_INDEX["score_valid"]] == 0.0
    assert np.allclose(obs_invalid["table_global_feats"][0:4], 0.5)
    assert np.allclose(obs_invalid["table_global_feats"][4:7], 0.0)

    dropped = apply_score_dropout(obs_valid["table_global_feats"])
    assert np.allclose(dropped, obs_invalid["table_global_feats"])


def test_ankan_2_visible_counts_as_meld_and_discard_turn():
    from obs_spec_v3 import split_meld_tiles_approx

    # 暗杠露出 2 张 7z 应计为 1 组刻杠；残余单张不增加计数
    _, meld_pk, chi_c, pk_c = split_meld_tiles_approx(["7z", "7z"])
    assert chi_c == 0
    assert pk_c == 1
    assert meld_pk[33] == 2

    _, meld_pk_single, chi_c_s, pk_c_s = split_meld_tiles_approx(["7z"])
    assert chi_c_s == 0
    assert pk_c_s == 0
    assert meld_pk_single[33] == 1

    # 自手 11 张 + 自家副露 ['7z', '7z'] -> 14 - 3*1 == 11，属于可切牌回合，切牌向听/进张非零
    hand_11 = ["2m", "3m", "4p", "5p", "6p", "2s", "3s", "4s", "5z", "5z", "9s"]
    state = _sample_state(
        hand_11,
        melds={"bottom": ["7z", "7z"], "right": [], "top": [], "left": []},
    )
    obs = build_v3_observation(state)
    assert obs["self_planes"][4, 33] == 0.5  # 2 / 4.0

    aid_9s = token_to_action_id("9s")
    assert obs["legal_mask"][aid_9s] == 1.0
    assert obs["action_feats"][aid_9s, 0] == 0.0   # 切 9s 后听牌 (0 向听)
    assert obs["action_feats"][aid_9s, 1] > 0.0    # 听 1m/4m 进张非零
    assert obs["action_feats"][aid_9s, 2] == 1.0   # 保持最低向听
    # 切其他牌（如 2m）向听退化且全手至少存在不同向听值，证明已走 is_discard_turn 分支
    aid_2m = token_to_action_id("2m")
    assert obs["action_feats"][aid_2m, 0] > 0.0
