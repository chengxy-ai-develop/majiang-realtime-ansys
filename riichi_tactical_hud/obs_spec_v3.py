"""
ObservationSpec V3 共享观测张量规范与特征构建器。
训练数据提取、评估、ONNX 导出与未来 HUD 推理全部复用本模块，确保 100% 同源无漂移。

动作空间说明：
- 共 37 维，严格对齐 tile_utils.YOLO_37_NAMES（每门 1..9 后接赤 0，最后 1z..7z）。
- 本期仅覆盖切牌动作；吃/碰/杠/立直/食替（Kuikae）另案处理。

静态副露对齐说明：
- 训练提取与 HUD 推理统一走本模块的 split_meld_tiles_approx（与 risk_engine.py 同源）。
- 对手暗杠在静态截图中通常仅可见 2 张明牌，牌谱提取端按“可见 2 张”入表以对齐 HUD 分布。
"""
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from tile_utils import (
    TILE_ID_TO_STR,
    WIND_CN_TO_ID,
    YOLO_37_NAMES,
    calc_shanten,
    dora_from_indicator,
    parse_round_str,
    parse_tile_token,
)

# ================= 1. 维度与常量规范 =================
ACTION_DIM = 37
TILE_TYPES = 34
SELF_PLANE_CHANNELS = 9
ACTION_FEAT_DIM = 6
OPP_COUNT = 3
OPP_RIVER_LEN = 24
OPP_RIVER_META_DIM = 4
OPP_TILE_PLANES = 12
OPP_GLOBAL_DIM = 16
TABLE_GLOBAL_DIM = 25
ORACLE_DIM = 37

SEAT_ORDER = ("bottom", "right", "top", "left")
OPP_SEATS = ("right", "top", "left")
WIND_ORDER_CN = ("东", "南", "西", "北")
DEFAULT_SCORES = (25000, 25000, 25000, 25000)

ONNX_INPUT_NAMES = (
    "self_planes",
    "action_feats",
    "legal_mask",
    "opp_river_tiles",
    "opp_river_meta",
    "opp_tile_planes",
    "opp_global_feats",
    "table_global_feats",
)

ONNX_OUTPUT_NAMES = (
    "policy_logits",
    "q1",
    "q2",
    "v",
    "aux_tenpai",
    "aux_wait",
    "aux_score",
)

# 37 维动作表与 34 维牌种映射（严格对齐 YOLO_37_NAMES）
ACTION_NAMES: Tuple[str, ...] = tuple(YOLO_37_NAMES)
_AKA_TILE_TO_ACTION: Dict[int, int] = {4: 9, 13: 19, 22: 29}  # 0m->9, 0p->19, 0s->29
_ACTION_TO_TILE_AND_AKA: List[Tuple[int, bool]] = []
_NORMAL_TILE_TO_ACTION: Dict[int, int] = {}

for _aid, _name in enumerate(ACTION_NAMES):
    _tid, _is_aka, _ = parse_tile_token(_name)
    assert _tid >= 0, f"Invalid action name: {_name}"
    _ACTION_TO_TILE_AND_AKA.append((_tid, _is_aka))
    if not _is_aka:
        _NORMAL_TILE_TO_ACTION[_tid] = _aid

ACTION_ID_TO_TILE_ID: Tuple[int, ...] = tuple(t for t, _ in _ACTION_TO_TILE_AND_AKA)
ACTION_IS_AKA: Tuple[bool, ...] = tuple(a for _, a in _ACTION_TO_TILE_AND_AKA)

# table_global_feats 下标常量（共 25 维）
TABLE_GLOBAL_INDEX = {
    "score_bottom": 0,
    "score_right": 1,
    "score_top": 2,
    "score_left": 3,
    "diff_right": 4,
    "diff_top": 5,
    "diff_left": 6,
    "rank_1st": 7,
    "rank_2nd": 8,
    "rank_3rd": 9,
    "rank_4th": 10,
    "honba": 11,
    "riichi_sticks": 12,
    "round_prog": 13,
    "rem_tiles": 14,
    "self_is_menzen": 15,
    "self_is_riichi": 16,
    "self_is_dealer": 17,
    "self_wind_e": 18,
    "self_wind_s": 19,
    "self_wind_w": 20,
    "self_wind_n": 21,
    "dora_ind_cnt": 22,
    "aka_vis_cnt": 23,
    "score_valid": 24,
}


# ================= 2. 动作与牌面映射 =================
def tile_to_action_id(tile_id: int, is_aka: bool = False) -> int:
    """将 (tile_id 0..33, is_aka) 映射为 37 维动作 ID（0..36）。"""
    if is_aka and tile_id in _AKA_TILE_TO_ACTION:
        return _AKA_TILE_TO_ACTION[tile_id]
    if tile_id in _NORMAL_TILE_TO_ACTION:
        return _NORMAL_TILE_TO_ACTION[tile_id]
    return -1


def action_id_to_tile(action_id: int) -> Tuple[int, bool]:
    """将 37 维动作 ID 反向映射为 (tile_id 0..33, is_aka)。"""
    if 0 <= action_id < ACTION_DIM:
        return _ACTION_TO_TILE_AND_AKA[action_id]
    return -1, False


def token_to_action_id(token: str) -> int:
    """将任意牌面字符串（兼容 0m/5mr/1z/E/9s*）映射为 37 维动作 ID。"""
    tid, is_aka, _ = parse_tile_token(token)
    if tid < 0:
        return -1
    return tile_to_action_id(tid, is_aka)


# ================= 3. 共享副露近似拆分（与 risk_engine.py 严格一致） =================
def split_meld_tiles_approx(meld_tokens: Sequence[str]) -> Tuple[List[int], List[int], int, int]:
    """
    将静态可见副露明牌近似拆分为：
      (meld_chi[34], meld_ponkan[34], chi_cnt, ponkan_cnt)
    规则：先提取相同牌 >= 3 张为刻/杠，再提取同门顺子，残余牌（如暗杠仅见 2 张明牌/漏检）归入刻杠区。
    """
    cnt = [0] * TILE_TYPES
    for tok in meld_tokens:
        tid, _, _ = parse_tile_token(tok)
        if tid >= 0:
            cnt[tid] += 1

    meld_chi = [0] * TILE_TYPES
    meld_ponkan = [0] * TILE_TYPES
    chi_cnt = 0
    ponkan_cnt = 0

    rem = list(cnt)
    for t in range(TILE_TYPES):
        if rem[t] >= 3:
            take = min(4, rem[t])
            meld_ponkan[t] += take
            rem[t] -= take
            ponkan_cnt += 1

    for s in range(3):
        base = s * 9
        for i in range(7):
            while rem[base + i] >= 1 and rem[base + i + 1] >= 1 and rem[base + i + 2] >= 1:
                meld_chi[base + i] += 1
                meld_chi[base + i + 1] += 1
                meld_chi[base + i + 2] += 1
                rem[base + i] -= 1
                rem[base + i + 1] -= 1
                rem[base + i + 2] -= 1
                chi_cnt += 1

    for t in range(TILE_TYPES):
        if rem[t] >= 2:
            # 静态截图中暗杠仅露出 2 张明牌（或刻子漏检 1 张），计为 1 组刻杠
            meld_ponkan[t] += rem[t]
            ponkan_cnt += 1
        elif rem[t] > 0:
            meld_ponkan[t] += rem[t]

    return meld_chi, meld_ponkan, chi_cnt, ponkan_cnt


# ================= 4. 带缓存的逐动作牌效（向听/进张/振听）计算 =================
@lru_cache(maxsize=131072)
def _eval_post_discard_hand(cnt_tuple: Tuple[int, ...], open_melds: int) -> Tuple[int, Tuple[int, ...]]:
    """
    给定切牌后的 13-3k 张手牌计数，缓存返回 (shanten, ukeire_tile_ids)。
    具体剩余枚数结合当前桌面可见牌计数即时求和，避免将 visible_counts 放进 cache key。
    """
    cnt = list(cnt_tuple)
    sh = calc_shanten(cnt, open_melds)
    ukeire_kinds: List[int] = []
    for cand in range(TILE_TYPES):
        if cnt[cand] >= 4:
            continue
        cnt[cand] += 1
        if calc_shanten(cnt, open_melds) < sh:
            ukeire_kinds.append(cand)
        cnt[cand] -= 1
    return sh, tuple(ukeire_kinds)


def compute_legal_mask(hand_counts_34: Sequence[int], hand_aka_3: Sequence[int]) -> np.ndarray:
    """
    根据手牌 34 维总张数与 3 门赤宝持有数(0/1)构造 37 维合法切牌掩码：
    - 非 5 牌与字牌：count[t] > 0 合法；
    - 普通 5（5m/5p/5s）：非赤张数 count[t] - aka[suit] > 0 合法；
    - 赤 5（0m/0p/0s）：aka[suit] > 0 合法。
    """
    mask = np.zeros(ACTION_DIM, dtype=np.float32)
    aka_cols = {4: 0, 13: 1, 22: 2}
    for tid in range(TILE_TYPES):
        c = int(hand_counts_34[tid])
        if c <= 0:
            continue
        if tid in aka_cols:
            s_idx = aka_cols[tid]
            aka_c = min(c, int(hand_aka_3[s_idx]))
            norm_c = c - aka_c
            if norm_c > 0:
                mask[tile_to_action_id(tid, False)] = 1.0
            if aka_c > 0:
                mask[tile_to_action_id(tid, True)] = 1.0
        else:
            mask[tile_to_action_id(tid, False)] = 1.0
    return mask


def _compute_self_rank_index(scores_rel: Sequence[float]) -> int:
    """
    根据相对视角 4 家分数 [bottom, right, top, left] 返回自家顺位下标 0..3（0=1位）。
    同分按相对座次顺序决胜。
    """
    self_sc = float(scores_rel[0])
    rank = 0
    for i in range(1, 4):
        if float(scores_rel[i]) > self_sc:
            rank += 1
    return rank


def apply_score_dropout(table_global: np.ndarray) -> np.ndarray:
    """将 table_global_feats 中的点数/分差/顺位/本场/供托回退为平场默认值并置 score_valid=0。"""
    out = table_global.copy()
    out[0:4] = 25000.0 / 50000.0
    out[4:7] = 0.0
    out[7:11] = 0.0
    out[7] = 1.0  # 默认 1 位（25000 平场起家基准）
    out[11] = 0.0
    out[12] = 0.0
    out[24] = 0.0
    return out


# ================= 5. 统一观测张量构建器 =================
def build_v3_observation(
    state: dict,
    score_valid: Optional[bool] = None,
) -> Dict[str, np.ndarray]:
    """
    将标准盘面 state（兼容 vision_engine.py 输出与 MJAI 转换状态）构建为 ObservationSpec V3 张量字典。

    state 字段说明：
      - round: str (如 "東1局")
      - remaining_tiles: int (0..70)
      - dealer: str ("bottom"|"right"|"top"|"left")
      - seat_winds: dict[seat -> "东"|"南"|"西"|"北"]
      - dora_indicators: list[str]
      - self_hand: list[str]
      - rivers: dict[seat -> list[str]] (立直宣言牌带 '*')
      - melds: dict[seat -> list[str]]
      - 可选场况字段：
        - scores: dict[seat -> int] 或 list/tuple[4]（按 bottom/right/top/left 顺序）
        - honba: int (默认 0)
        - riichi_sticks: int (默认 0)
        - score_valid: bool (若参数未显式传入则读取此字段；无 scores 字段时默认 False)
    """
    round_wind_id, round_prog = parse_round_str(state.get("round", "東1局"))
    rem_tiles = int(np.clip(int(state.get("remaining_tiles", 35)), 0, 70))
    dealer = state.get("dealer", "bottom")
    seat_winds = state.get("seat_winds", {"bottom": "东", "right": "南", "top": "西", "left": "北"})

    # 1. 解析宝牌指示牌与实际宝牌
    dora_inds: List[int] = []
    dora_cnt_arr = [0] * TILE_TYPES
    dora_adj_arr = [0] * TILE_TYPES
    aka_visible = [0, 0, 0]

    for tok in state.get("dora_indicators", []):
        tid, aka, _ = parse_tile_token(tok)
        if tid >= 0:
            dora_inds.append(tid)
            if aka:
                aka_visible[tid // 9] = 1
            da = dora_from_indicator(tid)
            if da >= 0:
                dora_cnt_arr[da] += 1
                if da < 27:
                    pos = da % 9
                    if pos > 0:
                        dora_adj_arr[da - 1] = 1
                    if pos < 8:
                        dora_adj_arr[da + 1] = 1

    # 2. 解析四家牌河、副露与全桌可见牌
    parsed_rivers: Dict[str, List[Tuple[int, bool, bool]]] = {}
    parsed_melds: Dict[str, Tuple[List[int], List[int], int, int]] = {}
    is_riichi_map: Dict[str, bool] = {}
    riichi_pos_map: Dict[str, int] = {}
    tot_vis = [0] * TILE_TYPES

    rivers_in = state.get("rivers", {})
    melds_in = state.get("melds", {})

    for s in SEAT_ORDER:
        r_list: List[Tuple[int, bool, bool]] = []
        r_flag_seen = False
        r_pos = -1
        for idx, tok in enumerate(rivers_in.get(s, [])):
            tid, aka, is_r = parse_tile_token(tok)
            if tid < 0:
                continue
            r_list.append((tid, is_r, aka))
            tot_vis[tid] += 1
            if aka:
                aka_visible[tid // 9] = 1
            if is_r and not r_flag_seen:
                r_flag_seen = True
                r_pos = idx
        parsed_rivers[s] = r_list
        is_riichi_map[s] = r_flag_seen
        riichi_pos_map[s] = r_pos

        m_tokens = melds_in.get(s, [])
        for tok in m_tokens:
            tid, aka, _ = parse_tile_token(tok)
            if tid >= 0:
                tot_vis[tid] += 1
                if aka:
                    aka_visible[tid // 9] = 1
        parsed_melds[s] = split_meld_tiles_approx(m_tokens)

    for dt in dora_inds:
        tot_vis[dt] += 1

    # 3. 解析自家手牌（含赤宝）
    self_hand_cnt = [0] * TILE_TYPES
    self_hand_aka = [0, 0, 0]
    for tok in state.get("self_hand", []):
        tid, aka, _ = parse_tile_token(tok)
        if tid >= 0:
            self_hand_cnt[tid] += 1
            tot_vis[tid] += 1
            if aka:
                self_hand_aka[tid // 9] += 1
                aka_visible[tid // 9] = 1

    # 4. 构建 self_planes (9, 34) —— 纯状态
    self_planes = np.zeros((SELF_PLANE_CHANNELS, TILE_TYPES), dtype=np.float32)
    self_m_chi, self_m_ponkan, self_chi_c, self_ponkan_c = parsed_melds["bottom"]
    self_open_melds = self_chi_c + self_ponkan_c
    self_river_cnt = [0] * TILE_TYPES
    self_river_set: Set[int] = set()
    for rt, _, _ in parsed_rivers["bottom"]:
        self_river_cnt[rt] += 1
        self_river_set.add(rt)

    for t in range(TILE_TYPES):
        hc = self_hand_cnt[t]
        if hc > 0:
            self_planes[0, t] = min(4, hc) / 4.0
            self_planes[1, t] = 1.0
        if self_m_chi[t] > 0:
            self_planes[3, t] = min(4, self_m_chi[t]) / 4.0
        if self_m_ponkan[t] > 0:
            self_planes[4, t] = min(4, self_m_ponkan[t]) / 4.0
        if self_river_cnt[t] > 0:
            self_planes[5, t] = min(4, self_river_cnt[t]) / 4.0
            self_planes[6, t] = 1.0
        if dora_cnt_arr[t] > 0:
            self_planes[7, t] = 1.0
            if hc > 0:
                self_planes[8, t] = min(4, hc * dora_cnt_arr[t]) / 4.0

    if self_hand_aka[0] > 0:
        self_planes[2, 4] = 1.0
    if self_hand_aka[1] > 0:
        self_planes[2, 13] = 1.0
    if self_hand_aka[2] > 0:
        self_planes[2, 22] = 1.0

    # 5. 构建 legal_mask (37,) 与 action_feats (37, 6) —— 逐候选动作
    legal_mask = compute_legal_mask(self_hand_cnt, self_hand_aka)
    action_feats = np.zeros((ACTION_DIM, ACTION_FEAT_DIM), dtype=np.float32)

    total_hand_tiles = sum(self_hand_cnt)
    expected_full = 14 - 3 * self_open_melds
    is_discard_turn = total_hand_tiles >= expected_full and total_hand_tiles > 0

    # 按唯一牌种计算一次试切结果，5 与赤 5 共享牌效计算
    post_eval_by_tid: Dict[int, Tuple[int, int, bool]] = {}
    min_shanten_after = 8
    if is_discard_turn:
        work_cnt = list(self_hand_cnt)
        for tid in range(TILE_TYPES):
            if work_cnt[tid] <= 0:
                continue
            work_cnt[tid] -= 1
            sh, ukeire_kinds = _eval_post_discard_hand(tuple(work_cnt), self_open_melds)
            work_cnt[tid] += 1
            ukeire_cnt = 0
            for w in ukeire_kinds:
                rem = 4 - tot_vis[w]
                if rem > 0:
                    ukeire_cnt += rem
            causes_furiten = False
            if sh == 0:
                for w in ukeire_kinds:
                    if w == tid or w in self_river_set:
                        causes_furiten = True
                        break
            post_eval_by_tid[tid] = (sh, ukeire_cnt, causes_furiten)
            if sh < min_shanten_after:
                min_shanten_after = sh
    elif total_hand_tiles > 0:
        sh_now = calc_shanten(self_hand_cnt, self_open_melds)
        min_shanten_after = sh_now
        for tid in range(TILE_TYPES):
            if self_hand_cnt[tid] > 0:
                post_eval_by_tid[tid] = (sh_now, 0, False)

    for aid in range(ACTION_DIM):
        if legal_mask[aid] < 0.5:
            continue
        tid, is_aka = _ACTION_TO_TILE_AND_AKA[aid]
        sh, ukeire_cnt, causes_furiten = post_eval_by_tid.get(tid, (8, 0, False))
        action_feats[aid, 0] = min(8, max(0, sh)) / 8.0
        action_feats[aid, 1] = min(40, max(0, ukeire_cnt)) / 40.0
        action_feats[aid, 2] = 1.0 if sh == min_shanten_after else 0.0
        action_feats[aid, 3] = 1.0 if causes_furiten else 0.0
        action_feats[aid, 4] = 1.0 if is_aka else 0.0
        action_feats[aid, 5] = 1.0 if dora_cnt_arr[tid] > 0 else 0.0

    # 6. 构建三家对手 V2 兼容张量 (right, top, left)
    opp_river_tiles = np.full((OPP_COUNT, OPP_RIVER_LEN), -1, dtype=np.int64)
    opp_river_meta = np.zeros((OPP_COUNT, OPP_RIVER_LEN, OPP_RIVER_META_DIM), dtype=np.float32)
    opp_tile_planes = np.zeros((OPP_COUNT, OPP_TILE_PLANES, TILE_TYPES), dtype=np.float32)
    opp_global_feats = np.zeros((OPP_COUNT, OPP_GLOBAL_DIM), dtype=np.float32)

    for b_i, target in enumerate(OPP_SEATS):
        seq = parsed_rivers[target][-OPP_RIVER_LEN:]
        r_len = len(parsed_rivers[target])
        m_chi, m_ponkan, chi_c, ponkan_c = parsed_melds[target]
        tot_melds = chi_c + ponkan_c
        t_riichi = is_riichi_map[target]

        target_river_cnt = [0] * TILE_TYPES
        for rt, _, _ in parsed_rivers[target]:
            target_river_cnt[rt] += 1

        for idx, (rt, r_flag, r_aka) in enumerate(seq):
            opp_river_tiles[b_i, idx] = rt
            opp_river_meta[b_i, idx, 0] = 1.0 if r_flag else 0.0
            opp_river_meta[b_i, idx, 1] = float(idx)
            opp_river_meta[b_i, idx, 2] = 1.0 if dora_cnt_arr[rt] > 0 else 0.0
            opp_river_meta[b_i, idx, 3] = 1.0 if r_aka else 0.0

        for t in range(TILE_TYPES):
            c = target_river_cnt[t]
            if c > 0:
                opp_tile_planes[b_i, 0, t] = float(min(4, c))
                opp_tile_planes[b_i, 1, t] = 1.0
            opp_tile_planes[b_i, 2, t] = float(min(4, m_chi[t]))
            opp_tile_planes[b_i, 3, t] = float(min(4, m_ponkan[t]))
            opp_tile_planes[b_i, 4, t] = float(min(4, tot_vis[t]))
            opp_tile_planes[b_i, 5, t] = float(min(4, dora_cnt_arr[t]))
            opp_tile_planes[b_i, 6, t] = float(dora_adj_arr[t])

        opp_tile_planes[b_i, 7, round_wind_id] = 1.0
        sw_id = WIND_CN_TO_ID.get(seat_winds.get(target, "南"), 28)
        opp_tile_planes[b_i, 8, sw_id] = 1.0
        opp_tile_planes[b_i, 9, 31:34] = 1.0
        if parsed_rivers[target]:
            opp_tile_planes[b_i, 10, parsed_rivers[target][-1][0]] = 1.0

        other_r_cnt = 0
        other_max_m = 0
        for p in SEAT_ORDER:
            if p == target:
                continue
            pm = parsed_melds[p][2] + parsed_melds[p][3]
            if pm > other_max_m:
                other_max_m = pm
            if is_riichi_map[p]:
                other_r_cnt += 1
                for rt, _, _ in parsed_rivers[p]:
                    opp_tile_planes[b_i, 11, rt] = 1.0

        r_pos_val = (
            min(riichi_pos_map[target], OPP_RIVER_LEN - 1) / float(OPP_RIVER_LEN)
            if (t_riichi and riichi_pos_map[target] >= 0)
            else 0.0
        )
        opp_global_feats[b_i] = np.array([
            rem_tiles / 70.0,
            min(r_len, OPP_RIVER_LEN) / float(OPP_RIVER_LEN),
            min(tot_melds, 4) / 4.0,
            min(chi_c, 4) / 4.0,
            min(ponkan_c, 4) / 4.0,
            1.0 if t_riichi else 0.0,
            r_pos_val,
            other_r_cnt / 3.0,
            min(other_max_m, 4) / 4.0,
            min(len(dora_inds), 5) / 5.0,
            float(aka_visible[0]),
            float(aka_visible[1]),
            float(aka_visible[2]),
            1.0 if (target == dealer) else 0.0,
            round_prog / 7.0,
            1.0 if tot_melds > 0 else 0.0,
        ], dtype=np.float32)

    # 7. 构建 table_global_feats (25,)
    raw_scores = state.get("scores", None)
    if score_valid is None:
        if "score_valid" in state:
            is_score_valid = bool(state["score_valid"])
        else:
            is_score_valid = raw_scores is not None
    else:
        is_score_valid = bool(score_valid)

    if is_score_valid and raw_scores is not None:
        if isinstance(raw_scores, dict):
            scores_rel = [float(raw_scores.get(s, 25000)) for s in SEAT_ORDER]
        else:
            scores_rel = [float(x) for x in raw_scores[:4]]
            if len(scores_rel) < 4:
                scores_rel = list(DEFAULT_SCORES)
                is_score_valid = False
        honba = int(state.get("honba", 0))
        riichi_sticks = int(state.get("riichi_sticks", 0))
    else:
        scores_rel = list(DEFAULT_SCORES)
        honba = 0
        riichi_sticks = 0
        is_score_valid = False

    table_global = np.zeros(TABLE_GLOBAL_DIM, dtype=np.float32)
    for i in range(4):
        table_global[i] = float(np.clip(scores_rel[i] / 50000.0, -2.0, 4.0))
    for i in range(3):
        diff = (scores_rel[i + 1] - scores_rel[0]) / 30000.0
        table_global[4 + i] = float(np.clip(diff, -2.0, 2.0))

    rank_idx = _compute_self_rank_index(scores_rel) if is_score_valid else 0
    table_global[7 + rank_idx] = 1.0
    table_global[11] = min(max(honba, 0), 5) / 5.0
    table_global[12] = min(max(riichi_sticks, 0), 4) / 4.0
    table_global[13] = round_prog / 7.0
    table_global[14] = rem_tiles / 70.0
    table_global[15] = 1.0 if self_open_melds == 0 else 0.0
    table_global[16] = 1.0 if is_riichi_map["bottom"] else 0.0
    table_global[17] = 1.0 if dealer == "bottom" else 0.0

    self_wind_id = WIND_CN_TO_ID.get(seat_winds.get("bottom", "东"), 27)
    wind_slot = min(3, max(0, self_wind_id - 27))
    table_global[18 + wind_slot] = 1.0

    table_global[22] = min(len(dora_inds), 5) / 5.0
    table_global[23] = sum(aka_visible) / 3.0
    table_global[24] = 1.0 if is_score_valid else 0.0

    return {
        "self_planes": self_planes,
        "action_feats": action_feats,
        "legal_mask": legal_mask,
        "opp_river_tiles": opp_river_tiles,
        "opp_river_meta": opp_river_meta,
        "opp_tile_planes": opp_tile_planes,
        "opp_global_feats": opp_global_feats,
        "table_global_feats": table_global,
    }
