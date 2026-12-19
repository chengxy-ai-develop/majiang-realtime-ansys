"""
Sim-to-Real 对齐单元测试：
验证同一盘面下，从 MJAI 快照构造的 state 与手工构造的 HUD 风格 state
经 obs_spec_v3.build_v3_observation 输出的 8 个张量逐元素完全一致（最大误差 < 1e-5），
覆盖赤宝、立直横置宣言牌、副露近似拆分与暗杠可见 2 张模拟。
"""
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
HUD_DIR = REPO_ROOT / "riichi_tactical_hud"
TRAIN_DIR = REPO_ROOT / "training"
for _p in (HUD_DIR, TRAIN_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from extract_v3_shards import build_hud_state_from_mjai_snapshot
from obs_spec_v3 import build_v3_observation
from tile_utils import parse_tile_token


def test_mjai_snapshot_matches_hud_state_exact():
    # 设定绝对座位 actor=2 为自家(bottom)，庄家 oya=1(left)
    # 相对座位映射：bottom=2(南), right=3(西), top=0(北), left=1(东/庄)
    actor = 2
    oya = 1

    hands_cnt = [[0] * 34 for _ in range(4)]
    hands_aka = [[0, 0, 0] for _ in range(4)]
    self_tokens = ["1m", "2m", "3m", "5m", "0m", "6p", "7p", "8p", "2s", "3s", "4s", "6z", "6z", "1z"]
    for tok in self_tokens:
        tid, aka, _ = parse_tile_token(tok)
        hands_cnt[actor][tid] += 1
        if aka:
            hands_aka[actor][tid // 9] += 1

    vis_rivers = [
        ["9m", "8p", "1z*"],        # abs 0 -> top
        ["1p", "0s"],               # abs 1 -> left (dealer)
        ["9s", "7z"],               # abs 2 -> bottom (self)
        ["4m", "5p*", "6m"],        # abs 3 -> right
    ]
    vis_melds = [
        ["3p", "4p", "0p"],         # abs 0 -> top (含赤5顺子)
        ["7z", "7z"],               # abs 1 -> left (暗杠可见2张明牌模拟)
        [],                         # abs 2 -> bottom
        ["2s", "2s", "2s", "8m", "8m", "8m"],  # abs 3 -> right (双碰)
    ]
    scores_abs = [22000, 31000, 26000, 21000]

    mjai_state = build_hud_state_from_mjai_snapshot(
        actor=actor,
        hands_cnt=hands_cnt,
        hands_aka=hands_aka,
        vis_rivers=vis_rivers,
        vis_melds=vis_melds,
        dora_ind_tokens=["4m", "0p"],
        bakaze="S",
        kyoku=3,
        oya=oya,
        rem_tiles=31,
        scores=scores_abs,
        honba=1,
        kyotaku=2,
    )

    hud_state = {
        "round": "南3局",
        "remaining_tiles": 31,
        "dealer": "left",
        "seat_winds": {"bottom": "南", "right": "西", "top": "北", "left": "东"},
        "dora_indicators": ["4m", "0p"],
        "self_hand": self_tokens,
        "rivers": {
            "bottom": ["9s", "7z"],
            "right": ["4m", "5p*", "6m"],
            "top": ["9m", "8p", "1z*"],
            "left": ["1p", "0s"],
        },
        "melds": {
            "bottom": [],
            "right": ["2s", "2s", "2s", "8m", "8m", "8m"],
            "top": ["3p", "4p", "0p"],
            "left": ["7z", "7z"],
        },
        "scores": {"bottom": 26000, "right": 21000, "top": 22000, "left": 31000},
        "honba": 1,
        "riichi_sticks": 2,
        "score_valid": True,
    }

    obs_mjai = build_v3_observation(mjai_state)
    obs_hud = build_v3_observation(hud_state)

    assert set(obs_mjai.keys()) == set(obs_hud.keys())
    for k in obs_mjai:
        diff = float(np.max(np.abs(obs_mjai[k].astype(np.float32) - obs_hud[k].astype(np.float32))))
        assert diff < 1e-5, f"Mismatch on {k}: max_diff={diff}"
