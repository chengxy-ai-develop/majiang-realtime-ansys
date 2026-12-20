"""
MJAI 牌谱 -> ObservationSpec V3 分片数据提取管线。

核心特性：
1. 100% 复用 riichi_tactical_hud/obs_spec_v3.py 的 build_v3_observation，确保训练与 HUD 零漂移。
2. 按完整半庄确定性抽样并保留四家全部自主切牌（跳过已立直后的强制摸切；立直宣言当巡保留）。
3. 沿用 V2 的 zlib.crc32(game_name) % 10（8:1:1）半庄级切分，防泄漏且测试集与 V2 可比。
4. 精确结算每局 kyoku_delta（考虑立直棒/供托/双响/流局/终局余棒归 1 位）与 final_scores / final_rank。
5. 同步落盘 oracle_feats (3, 37) 与轨迹字段（actor, kyoku_idx, step_idx, is_kyoku_last），为 Teacher 蒸馏与 Stage 2 预留。
6. 支持 --fixture（本地单文件测试）、--input-dir（本地目录）与 --hf-repo（Colab 流式解压 tar），支持按 shard 断点续传。
"""
import argparse
import gc
import gzip
import io
import json
import os
import sys
import tarfile
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# 将 riichi_tactical_hud 加入模块搜索路径，保证同源导入
REPO_ROOT = Path(__file__).resolve().parent.parent
HUD_DIR = REPO_ROOT / "riichi_tactical_hud"
if str(HUD_DIR) not in sys.path:
    sys.path.insert(0, str(HUD_DIR))

from obs_spec_v3 import (  # noqa: E402
    ACTION_DIM,
    OPP_COUNT,
    OPP_RIVER_LEN,
    ORACLE_DIM,
    SEAT_ORDER,
    TILE_TYPES,
    WIND_ORDER_CN,
    build_v3_observation,
    tile_to_action_id,
    token_to_action_id,
)
from tile_utils import TERMINALS, TILE_ID_TO_STR, parse_tile_token  # noqa: E402
from dedup_index import (  # noqa: E402
    DedupIndex,
    ID_TO_SOURCE,
    SOURCE_IDS,
    canonical_game_id,
    inspect_mjai_game,
    select_hf_target_tars,
    source_from_name,
    tar_year,
)


# ================= 1. 27-bit 极速听牌/待牌引擎（对齐 V2 nb_cell_0.py） =================
def _build_suit_tables():
    suit_no_pair = {0}
    suit_with_pair = set()
    honor_no_pair = {0}
    honor_with_pair = set()

    cur_no = {0}
    melds_suit = [(i, i, i) for i in range(9)] + [(i, i + 1, i + 2) for i in range(7)]
    for _ in range(4):
        nxt = set()
        for code in cur_no:
            for a, b, c in melds_suit:
                if a == b:
                    if ((code >> (3 * a)) & 7) <= 1:
                        nxt.add(code + (3 << (3 * a)))
                else:
                    if (
                        ((code >> (3 * a)) & 7) <= 3
                        and ((code >> (3 * b)) & 7) <= 3
                        and ((code >> (3 * c)) & 7) <= 3
                    ):
                        nxt.add(code + (1 << (3 * a)) + (1 << (3 * b)) + (1 << (3 * c)))
        suit_no_pair.update(nxt)
        cur_no = nxt

    for code in suit_no_pair:
        for i in range(9):
            if ((code >> (3 * i)) & 7) <= 2:
                suit_with_pair.add(code + (2 << (3 * i)))

    cur_h = {0}
    for _ in range(4):
        nxt = set()
        for code in cur_h:
            for i in range(7):
                if ((code >> (3 * i)) & 7) <= 1:
                    nxt.add(code + (3 << (3 * i)))
        honor_no_pair.update(nxt)
        cur_h = nxt

    for code in honor_no_pair:
        for i in range(7):
            if ((code >> (3 * i)) & 7) <= 2:
                honor_with_pair.add(code + (2 << (3 * i)))

    return suit_no_pair, suit_with_pair, honor_no_pair, honor_with_pair


SUIT_NO_PAIR, SUIT_WITH_PAIR, HONOR_NO_PAIR, HONOR_WITH_PAIR = _build_suit_tables()
SHIFT_9 = [3 * i for i in range(9)]
SHIFT_7 = [3 * i for i in range(7)]


def _encode_suit_9(cnt: Sequence[int], offset: int) -> int:
    return (
        cnt[offset]
        | (cnt[offset + 1] << 3)
        | (cnt[offset + 2] << 6)
        | (cnt[offset + 3] << 9)
        | (cnt[offset + 4] << 12)
        | (cnt[offset + 5] << 15)
        | (cnt[offset + 6] << 18)
        | (cnt[offset + 7] << 21)
        | (cnt[offset + 8] << 24)
    )


def _encode_honor_7(cnt: Sequence[int]) -> int:
    return (
        cnt[27]
        | (cnt[28] << 3)
        | (cnt[29] << 6)
        | (cnt[30] << 9)
        | (cnt[31] << 12)
        | (cnt[32] << 15)
        | (cnt[33] << 18)
    )


def get_waits(cnt: Sequence[int], is_menzen: bool) -> List[int]:
    waits: List[int] = []
    s_sums = [sum(cnt[0:9]), sum(cnt[9:18]), sum(cnt[18:27]), sum(cnt[27:34])]
    rems = [s % 3 for s in s_sums]
    nz = [s for s in range(4) if rems[s] != 0]

    cand_suits: List[int] = []
    if len(nz) == 1 and rems[nz[0]] == 1:
        cand_suits = [nz[0]]
    elif len(nz) == 2 and rems[nz[0]] == 2 and rems[nz[1]] == 2:
        cand_suits = nz

    if cand_suits:
        codes = [
            _encode_suit_9(cnt, 0),
            _encode_suit_9(cnt, 9),
            _encode_suit_9(cnt, 18),
            _encode_honor_7(cnt),
        ]
        others_ok = True
        for s in range(4):
            if s not in cand_suits:
                if (s < 3 and codes[s] not in SUIT_NO_PAIR) or (s == 3 and codes[3] not in HONOR_NO_PAIR):
                    others_ok = False
                    break

        if others_ok:
            for s in cand_suits:
                if len(cand_suits) == 1:
                    pair_suit = s
                else:
                    pair_suit = cand_suits[1] if s == cand_suits[0] else cand_suits[0]
                    if (pair_suit < 3 and codes[pair_suit] not in SUIT_WITH_PAIR) or (
                        pair_suit == 3 and codes[3] not in HONOR_WITH_PAIR
                    ):
                        continue

                if s < 3:
                    base = s * 9
                    for i in range(9):
                        t = base + i
                        if cnt[t] >= 4:
                            continue
                        if cnt[t] == 0 and (i == 0 or cnt[t - 1] == 0) and (i == 8 or cnt[t + 1] == 0):
                            continue
                        new_code = codes[s] + (1 << SHIFT_9[i])
                        ok = (new_code in SUIT_WITH_PAIR) if (s == pair_suit) else (new_code in SUIT_NO_PAIR)
                        if ok:
                            waits.append(t)
                else:
                    for i in range(7):
                        t = 27 + i
                        if cnt[t] == 0 or cnt[t] >= 4:
                            continue
                        new_code = codes[3] + (1 << SHIFT_7[i])
                        ok = (new_code in HONOR_WITH_PAIR) if (3 == pair_suit) else (new_code in HONOR_NO_PAIR)
                        if ok:
                            waits.append(t)

    if is_menzen:
        pairs = 0
        single_t = -1
        bad = False
        for t in range(34):
            c = cnt[t]
            if c == 2:
                pairs += 1
            elif c == 1:
                if single_t == -1:
                    single_t = t
                else:
                    bad = True
                    break
            elif c > 2:
                bad = True
                break
        if not bad and pairs == 6 and single_t != -1 and single_t not in waits:
            waits.append(single_t)

        term_sum = sum(cnt[t] for t in TERMINALS)
        if term_sum == 13:
            missing = [t for t in TERMINALS if cnt[t] == 0]
            if len(missing) == 0:
                for t in TERMINALS:
                    if t not in waits:
                        waits.append(t)
            elif len(missing) == 1 and missing[0] not in waits:
                waits.append(missing[0])

    return waits


# ================= 2. 牌面格式规范化与辅助工具 =================
_ZSTD_DCTX = None


def decompress_game(mname: str, raw: bytes) -> bytes:
    global _ZSTD_DCTX
    if mname.endswith(".zst"):
        import zstandard as zstd

        if _ZSTD_DCTX is None:
            _ZSTD_DCTX = zstd.ZstdDecompressor()
        with _ZSTD_DCTX.stream_reader(io.BytesIO(raw)) as reader:
            return reader.read()
    if mname.endswith(".gz"):
        return gzip.decompress(raw)
    return raw


def split_for_game(game_name: str) -> str:
    """严格沿用 V2 的 zlib.crc32(game_name) % 10（8:1:1）半庄切分。"""
    mod = zlib.crc32(game_name.encode("utf-8")) % 10
    if mod < 8:
        return "train"
    if mod == 8:
        return "val"
    return "test"


def should_keep_game(game_name: str, sample_percent: int) -> bool:
    if sample_percent >= 100:
        return True
    if sample_percent <= 0:
        return False
    return (zlib.crc32((game_name + "_v3").encode("utf-8")) % 100) < sample_percent


def _canonical_token(pai: str, is_riichi: bool = False) -> str:
    tid, is_aka, _ = parse_tile_token(pai)
    if tid < 0:
        return pai
    if is_aka:
        base = {4: "0m", 13: "0p", 22: "0s"}[tid]
    else:
        base = TILE_ID_TO_STR[tid]
    return base + ("*" if is_riichi else "")


def _hand_to_tokens(cnt: Sequence[int], aka_3: Sequence[int]) -> List[str]:
    tokens: List[str] = []
    aka_cols = {4: 0, 13: 1, 22: 2}
    aka_names = {0: "0m", 1: "0p", 2: "0s"}
    for tid in range(TILE_TYPES):
        c = int(cnt[tid])
        if c <= 0:
            continue
        if tid in aka_cols:
            s_idx = aka_cols[tid]
            aka_c = min(c, int(aka_3[s_idx]))
            norm_c = c - aka_c
            tokens.extend([TILE_ID_TO_STR[tid]] * norm_c)
            tokens.extend([aka_names[s_idx]] * aka_c)
        else:
            tokens.extend([TILE_ID_TO_STR[tid]] * c)
    return tokens


def _hand_to_oracle_37(cnt: Sequence[int], aka_3: Sequence[int]) -> np.ndarray:
    """将某家当前手牌编码为 37 维计数（普通 5 与赤 5 分开计数）。"""
    vec = np.zeros(ORACLE_DIM, dtype=np.uint8)
    aka_cols = {4: 0, 13: 1, 22: 2}
    for tid in range(TILE_TYPES):
        c = int(cnt[tid])
        if c <= 0:
            continue
        if tid in aka_cols:
            s_idx = aka_cols[tid]
            aka_c = min(c, int(aka_3[s_idx]))
            norm_c = c - aka_c
            if norm_c > 0:
                vec[tile_to_action_id(tid, False)] = norm_c
            if aka_c > 0:
                vec[tile_to_action_id(tid, True)] = aka_c
        else:
            vec[tile_to_action_id(tid, False)] = c
    return vec


def _compute_ranks_abs(final_scores: Sequence[float]) -> np.ndarray:
    """按天凤/雀魂规则计算四家绝对座位的顺位（0=1位 .. 3=4位），同分起家优先。"""
    order = sorted(range(4), key=lambda p: (-float(final_scores[p]), p))
    ranks = np.zeros(4, dtype=np.uint8)
    for r, p in enumerate(order):
        ranks[p] = r
    return ranks


def _bakaze_to_round_str(bakaze: str, kyoku: int) -> str:
    w_map = {"E": "東", "S": "南", "W": "西", "N": "北"}
    return f"{w_map.get(bakaze, '東')}{max(1, min(4, int(kyoku)))}局"


def build_hud_state_from_mjai_snapshot(
    actor: int,
    hands_cnt: Sequence[Sequence[int]],
    hands_aka: Sequence[Sequence[int]],
    vis_rivers: Sequence[Sequence[str]],
    vis_melds: Sequence[Sequence[str]],
    dora_ind_tokens: Sequence[str],
    bakaze: str,
    kyoku: int,
    oya: int,
    rem_tiles: int,
    scores: Sequence[int],
    honba: int,
    kyotaku: int,
) -> dict:
    """
    将 MJAI 内部牌桌快照转换为与 vision_engine.py 100% 兼容的 HUD 风格 state 字典（相对 actor 视角）。
    """
    rel_seats = [(actor + i) % 4 for i in range(4)]
    dealer_rel_idx = (oya - actor) % 4
    dealer_seat_name = SEAT_ORDER[dealer_rel_idx]

    seat_winds = {}
    rivers = {}
    melds = {}
    scores_rel = {}
    for i, abs_p in enumerate(rel_seats):
        sname = SEAT_ORDER[i]
        seat_winds[sname] = WIND_ORDER_CN[(abs_p - oya) % 4]
        rivers[sname] = list(vis_rivers[abs_p])
        melds[sname] = list(vis_melds[abs_p])
        scores_rel[sname] = int(scores[abs_p])

    return {
        "round": _bakaze_to_round_str(bakaze, kyoku),
        "remaining_tiles": int(rem_tiles),
        "dealer": dealer_seat_name,
        "seat_winds": seat_winds,
        "dora_indicators": list(dora_ind_tokens),
        "self_hand": _hand_to_tokens(hands_cnt[actor], hands_aka[actor]),
        "rivers": rivers,
        "melds": melds,
        "scores": scores_rel,
        "honba": int(honba),
        "riichi_sticks": int(kyotaku),
        "score_valid": True,
    }


# ================= 3. 单场半庄 MJAI 解析器 =================
def parse_single_game_v3(
    game_name: str, raw_bytes: bytes, source_id: Optional[int] = None
) -> Tuple[str, List[dict]]:
    """
    解析单场半庄 MJAI JSONL，返回 (split_name, samples_list)。
    每条样本包含全部 V3 观测张量、37 维专家动作、Oracle、读河标签、轨迹字段与局/半庄结果。
    """
    if source_id is None:
        source_id = SOURCE_IDS[source_from_name(game_name)]
    split_name = split_for_game(game_name)
    game_hash = zlib.crc32(game_name.encode("utf-8")) & 0xFFFFFFFF

    try:
        text_bytes = decompress_game(game_name, raw_bytes)
        lines = text_bytes.splitlines()
    except Exception:
        return split_name, []

    all_samples: List[dict] = []
    cur_kyoku_samples: List[dict] = []
    actor_step_counter = [0, 0, 0, 0]

    hands_cnt: Optional[List[List[int]]] = None
    hands_aka: Optional[List[List[int]]] = None
    vis_rivers: List[List[str]] = [[] for _ in range(4)]
    vis_melds: List[List[str]] = [[] for _ in range(4)]
    open_meld_cnt = [0, 0, 0, 0]  # 仅统计吃/碰/明杠（决定是否门清）
    is_riichi = [False, False, False, False]
    riichi_pending = [False, False, False, False]
    dora_ind_tokens: List[str] = []

    bakaze = "E"
    kyoku = 1
    oya = 0
    honba = 0
    kyotaku = 0
    rem_tiles = 70
    kyoku_idx = -1

    kyoku_start_scores: Optional[List[int]] = None
    cur_scores = [25000, 25000, 25000, 25000]

    def _finalize_kyoku(next_scores: Sequence[int]):
        if not cur_kyoku_samples or kyoku_start_scores is None:
            cur_kyoku_samples.clear()
            return
        delta_abs = np.array(
            [float(next_scores[p] - kyoku_start_scores[p]) for p in range(4)],
            dtype=np.float32,
        )
        # 标记每位 actor 在本局的最后一次决策步
        last_idx_by_actor: Dict[int, int] = {}
        for idx, rec in enumerate(cur_kyoku_samples):
            last_idx_by_actor[int(rec["actor"])] = idx
        for idx, rec in enumerate(cur_kyoku_samples):
            act = int(rec["actor"])
            rec["kyoku_delta"] = delta_abs
            rec["kyoku_delta_self"] = np.float32(delta_abs[act])
            rec["is_kyoku_last"] = np.uint8(1 if last_idx_by_actor.get(act) == idx else 0)
        all_samples.extend(cur_kyoku_samples)
        cur_kyoku_samples.clear()

    for raw_line in lines:
        if not raw_line:
            continue
        try:
            ev = json.loads(raw_line)
        except Exception:
            continue

        etype = ev.get("type")

        if etype == "start_kyoku":
            new_scores = [int(x) for x in ev.get("scores", cur_scores)]
            # 若上一局尚未结算，用本局 start_kyoku.scores 与上一局起点分数做精确差值
            if cur_kyoku_samples:
                _finalize_kyoku(new_scores)

            tehais = ev.get("tehais", [])
            if len(tehais) != 4:
                hands_cnt = None
                continue

            kyoku_idx += 1
            hands_cnt = [[0] * TILE_TYPES for _ in range(4)]
            hands_aka = [[0, 0, 0] for _ in range(4)]
            for p in range(4):
                for ps in tehais[p]:
                    tid, aka, _ = parse_tile_token(ps)
                    if tid >= 0:
                        hands_cnt[p][tid] += 1
                        if aka:
                            hands_aka[p][tid // 9] += 1

            vis_rivers = [[] for _ in range(4)]
            vis_melds = [[] for _ in range(4)]
            open_meld_cnt = [0, 0, 0, 0]
            is_riichi = [False, False, False, False]
            riichi_pending = [False, False, False, False]
            dora_ind_tokens = []

            dm = ev.get("dora_marker", "")
            if dm:
                dora_ind_tokens.append(_canonical_token(dm))

            bakaze = str(ev.get("bakaze", "E"))
            kyoku = int(ev.get("kyoku", 1))
            oya = int(ev.get("oya", 0))
            honba = int(ev.get("honba", 0))
            kyotaku = int(ev.get("kyotaku", 0))
            rem_tiles = 70
            kyoku_start_scores = list(new_scores)
            cur_scores = list(new_scores)

        elif hands_cnt is None or hands_aka is None:
            continue

        elif etype == "tsumo":
            actor = int(ev["actor"])
            tid, aka, _ = parse_tile_token(ev["pai"])
            if tid >= 0:
                hands_cnt[actor][tid] += 1
                if aka:
                    hands_aka[actor][tid // 9] += 1
            rem_tiles = max(0, rem_tiles - 1)

        elif etype == "dora":
            dm = ev.get("dora_marker", "")
            if dm:
                dora_ind_tokens.append(_canonical_token(dm))

        elif etype == "reach":
            actor = int(ev["actor"])
            riichi_pending[actor] = True

        elif etype == "reach_accepted":
            actor = int(ev["actor"])
            is_riichi[actor] = True
            cur_scores[actor] -= 1000
            kyotaku += 1

        elif etype in ("chi", "pon", "daiminkan"):
            actor = int(ev["actor"])
            target = int(ev["target"])
            called_tok = _canonical_token(ev["pai"])
            if vis_rivers[target]:
                popped_tok = vis_rivers[target].pop()
                if popped_tok.endswith("*"):
                    riichi_pending[target] = True

            open_meld_cnt[actor] += 1
            vis_melds[actor].append(called_tok)
            for ps in ev.get("consumed", []):
                ctid, caka, _ = parse_tile_token(ps)
                if ctid >= 0:
                    hands_cnt[actor][ctid] = max(0, hands_cnt[actor][ctid] - 1)
                    if caka:
                        hands_aka[actor][ctid // 9] = max(0, hands_aka[actor][ctid // 9] - 1)
                    vis_melds[actor].append(_canonical_token(ps))

        elif etype == "ankan":
            actor = int(ev["actor"])
            consumed = list(ev.get("consumed", []))
            canon_consumed: List[str] = []
            for ps in consumed:
                ctid, caka, _ = parse_tile_token(ps)
                if ctid >= 0:
                    hands_cnt[actor][ctid] = max(0, hands_cnt[actor][ctid] - 1)
                    if caka:
                        hands_aka[actor][ctid // 9] = max(0, hands_aka[actor][ctid // 9] - 1)
                    canon_consumed.append(_canonical_token(ps))
            # 静态对齐红线：雀魂截图对手暗杠仅露出 2 张明牌（赤 5 优先露出）
            canon_consumed.sort(key=lambda tok: 0 if tok.startswith("0") else 1)
            vis_melds[actor].extend(canon_consumed[:2])

        elif etype == "kakan":
            actor = int(ev["actor"])
            tid, aka, _ = parse_tile_token(ev["pai"])
            if tid >= 0:
                hands_cnt[actor][tid] = max(0, hands_cnt[actor][tid] - 1)
                if aka:
                    hands_aka[actor][tid // 9] = max(0, hands_aka[actor][tid // 9] - 1)
                vis_melds[actor].append(_canonical_token(ev["pai"]))

        elif etype == "dahai":
            actor = int(ev["actor"])
            pai_str = ev["pai"]
            tid, aka, _ = parse_tile_token(pai_str)
            act_id = token_to_action_id(pai_str)
            if tid < 0 or act_id < 0:
                continue

            # 仅对“尚未进入立直锁定态”的玩家采集自主切牌样本；本巡立直宣言仍采集
            if not is_riichi[actor]:
                hud_state = build_hud_state_from_mjai_snapshot(
                    actor=actor,
                    hands_cnt=hands_cnt,
                    hands_aka=hands_aka,
                    vis_rivers=vis_rivers,
                    vis_melds=vis_melds,
                    dora_ind_tokens=dora_ind_tokens,
                    bakaze=bakaze,
                    kyoku=kyoku,
                    oya=oya,
                    rem_tiles=rem_tiles,
                    scores=cur_scores,
                    honba=honba,
                    kyotaku=kyotaku,
                )
                obs = build_v3_observation(hud_state, score_valid=True)

                # 校验专家动作合法（防止坏牌谱污染）
                if obs["legal_mask"][act_id] > 0.5:
                    # 构造当前帧三家对手 Oracle 与读河标签（严禁偷看未来）
                    oracle_3x37 = np.zeros((OPP_COUNT, ORACLE_DIM), dtype=np.uint8)
                    y_opp_tenpai = np.zeros(OPP_COUNT, dtype=np.uint8)
                    y_opp_waits = np.zeros((OPP_COUNT, TILE_TYPES), dtype=np.uint8)
                    opp_stype = np.zeros(OPP_COUNT, dtype=np.uint8)

                    for i in range(OPP_COUNT):
                        opp = (actor + 1 + i) % 4
                        oracle_3x37[i] = _hand_to_oracle_37(hands_cnt[opp], hands_aka[opp])
                        opp_menzen = open_meld_cnt[opp] == 0
                        waits = get_waits(hands_cnt[opp], opp_menzen)
                        if waits:
                            y_opp_tenpai[i] = 1
                            opp_river_set = {parse_tile_token(tok)[0] for tok in vis_rivers[opp]}
                            is_furiten = any(w in opp_river_set for w in waits)
                            if not is_furiten:
                                for w in waits:
                                    y_opp_waits[i, w] = 1
                        opp_stype[i] = 2 if is_riichi[opp] else (1 if open_meld_cnt[opp] > 0 else 0)

                    cur_kyoku_samples.append({
                        "self_planes": obs["self_planes"].astype(np.float16),
                        "action_feats": obs["action_feats"].astype(np.float16),
                        "legal_mask": obs["legal_mask"].astype(np.uint8),
                        "opp_river_tiles": obs["opp_river_tiles"].astype(np.int8),
                        "opp_river_meta": obs["opp_river_meta"].astype(np.uint8),
                        "opp_tile_planes": obs["opp_tile_planes"].astype(np.uint8),
                        "opp_global_feats": obs["opp_global_feats"].astype(np.float16),
                        "table_global_feats": obs["table_global_feats"].astype(np.float16),
                        "expert_action": np.uint8(act_id),
                        "oracle_feats": oracle_3x37,
                        "y_opp_tenpai": y_opp_tenpai,
                        "y_opp_waits": y_opp_waits,
                        "opp_sample_type": opp_stype,
                        "actor": np.uint8(actor),
                        "kyoku_idx": np.uint8(min(255, max(0, kyoku_idx))),
                        "step_idx": np.uint16(min(65535, actor_step_counter[actor])),
                        "game_hash": np.uint32(game_hash),
                        "source_id": np.uint8(int(source_id)),
                    })
                    actor_step_counter[actor] += 1

            # 扣除切出的牌并更新牌河
            hands_cnt[actor][tid] = max(0, hands_cnt[actor][tid] - 1)
            if aka:
                hands_aka[actor][tid // 9] = max(0, hands_aka[actor][tid // 9] - 1)
            is_r_tile = riichi_pending[actor]
            if is_r_tile:
                riichi_pending[actor] = False
            vis_rivers[actor].append(_canonical_token(pai_str, is_riichi=is_r_tile))

        elif etype == "hora":
            deltas = ev.get("deltas", [])
            if len(deltas) == 4:
                for p in range(4):
                    cur_scores[p] += int(deltas[p])
            kyotaku = 0

        elif etype == "ryukyoku":
            deltas = ev.get("deltas", [])
            if len(deltas) == 4:
                for p in range(4):
                    cur_scores[p] += int(deltas[p])

        elif etype == "end_game":
            # 终局若仍有未领供托，按规则归 1 位（最高分，同分起家优先）
            final_scores_list = list(cur_scores)
            if kyotaku > 0:
                winner = min(range(4), key=lambda p: (-final_scores_list[p], p))
                final_scores_list[winner] += kyotaku * 1000
                kyotaku = 0
            if cur_kyoku_samples:
                _finalize_kyoku(final_scores_list)

            final_scores_arr = np.array(final_scores_list, dtype=np.float32)
            final_rank_arr = _compute_ranks_abs(final_scores_list)
            for rec in all_samples:
                rec["final_scores"] = final_scores_arr
                rec["final_rank"] = final_rank_arr

    # 容错：若牌谱末尾缺少 end_game 事件，补全最后一局和终局字段
    if cur_kyoku_samples:
        final_scores_list = list(cur_scores)
        if kyotaku > 0:
            winner = min(range(4), key=lambda p: (-final_scores_list[p], p))
            final_scores_list[winner] += kyotaku * 1000
        _finalize_kyoku(final_scores_list)
    if all_samples and "final_scores" not in all_samples[-1]:
        final_scores_arr = np.array(cur_scores, dtype=np.float32)
        final_rank_arr = _compute_ranks_abs(cur_scores)
        for rec in all_samples:
            if "final_scores" not in rec:
                rec["final_scores"] = final_scores_arr
                rec["final_rank"] = final_rank_arr

    return split_name, all_samples


def _worker_process_chunk(chunk_items: List[Tuple[str, bytes]]) -> Dict[str, List[dict]]:
    out: Dict[str, object] = {"train": [], "val": [], "test": [], "games": []}
    for item in chunk_items:
        if len(item) >= 3:
            gname, raw, sid = item[0], item[1], int(item[2])
        else:
            gname, raw = item
            sid = SOURCE_IDS[source_from_name(gname)]
        sp, samples = parse_single_game_v3(gname, raw, source_id=sid)
        out["games"].append(
            {
                "game_name": gname,
                "source_id": sid,
                "num_samples": len(samples),
            }
        )
        if samples:
            out[sp].extend(samples)
    return out


# ================= 4. 分片落盘与元数据管理 =================
SHARD_FIELDS = (
    "self_planes",
    "action_feats",
    "legal_mask",
    "opp_river_tiles",
    "opp_river_meta",
    "opp_tile_planes",
    "opp_global_feats",
    "table_global_feats",
    "expert_action",
    "oracle_feats",
    "y_opp_tenpai",
    "y_opp_waits",
    "opp_sample_type",
    "actor",
    "kyoku_idx",
    "step_idx",
    "game_hash",
    "source_id",
    "is_kyoku_last",
    "kyoku_delta",
    "kyoku_delta_self",
    "final_scores",
    "final_rank",
)


class ShardWriterV3:
    def __init__(
        self,
        split: str,
        out_dir: Path,
        shard_size: int,
        start_idx: int = 0,
        total_saved: int = 0,
        name_prefix: str = "",
    ):
        self.split = split
        self.out_dir = out_dir
        self.shard_size = shard_size
        self.shard_idx = start_idx
        self.total_saved = total_saved
        self.name_prefix = name_prefix
        self.buf: List[dict] = []

    def add_many(self, items: List[dict]) -> int:
        flushed = 0
        self.buf.extend(items)
        while len(self.buf) >= self.shard_size:
            self._flush_slice(self.buf[: self.shard_size])
            self.buf = self.buf[self.shard_size :]
            flushed += 1
        return flushed

    def flush_all(self) -> int:
        if not self.buf:
            return 0
        self._flush_slice(self.buf)
        self.buf = []
        return 1

    def _flush_slice(self, chunk: List[dict]):
        n = len(chunk)
        arrays = {}
        for k in SHARD_FIELDS:
            first = chunk[0][k]
            if isinstance(first, np.ndarray):
                arrays[k] = np.stack([x[k] for x in chunk], axis=0)
            else:
                arrays[k] = np.array([x[k] for x in chunk], dtype=type(first))

        save_path = self.out_dir / f"{self.split}_{self.name_prefix}{self.shard_idx:04d}.npz"
        np.savez_compressed(save_path, **arrays)
        size_mb = save_path.stat().st_size / (1024 * 1024)
        self.shard_idx += 1
        self.total_saved += n
        print(
            f"  [shard] {save_path.name} | n={n:,} | {size_mb:.2f} MB | {self.split} total={self.total_saved:,}",
            flush=True,
        )


def write_meta_v3(
    out_dir: Path,
    progress: dict,
    shard_size: int,
    sample_percent: int,
    games_processed: int,
    shard_prefix: str = "",
    dedup_counts: Optional[dict] = None,
):
    meta = {
        "version": "static_v3",
        "action_dim": ACTION_DIM,
        "self_plane_channels": 9,
        "action_feat_dim": 6,
        "opp_river_len": OPP_RIVER_LEN,
        "opp_river_meta_dim": 4,
        "opp_tile_planes": 12,
        "opp_global_dim": 16,
        "table_global_dim": 25,
        "oracle_dim": ORACLE_DIM,
        "shard_size": shard_size,
        "sample_percent": sample_percent,
        "games_processed": games_processed,
        "shard_counts": progress["shard_idx"],
        "sample_totals": progress["totals"],
        "total_samples": sum(progress["totals"].values()),
        "fields": list(SHARD_FIELDS),
        "source_ids": dict(SOURCE_IDS),
        "sources": sorted(progress.get("sources", [])),
        "shard_prefix": shard_prefix,
        "dedup_index": "dedup_index.sqlite",
        "dedup_counts": dedup_counts or {},
    }
    (out_dir / "meta_v3.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


# ================= 5. CLI 主入口 =================
def _save_progress(progress_file: Path, progress: dict, writers: Dict[str, ShardWriterV3], games_total: int):
    for sp in ("train", "val", "test"):
        progress["shard_idx"][sp] = writers[sp].shard_idx
        progress["totals"][sp] = writers[sp].total_saved
    progress["games_processed"] = games_total
    progress_file.write_text(json.dumps(progress, indent=2, ensure_ascii=False), encoding="utf-8")


def run_extraction(args: argparse.Namespace) -> dict:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_file = out_dir / "progress.json"
    shard_prefix = str(getattr(args, "shard_prefix", "") or "")

    if progress_file.exists() and not args.reset:
        progress = json.loads(progress_file.read_text(encoding="utf-8"))
    else:
        progress = {
            "done_files": [],
            "shard_idx": {"train": 0, "val": 0, "test": 0},
            "totals": {"train": 0, "val": 0, "test": 0},
            "games_processed": 0,
        }
    for k, v in {
        "done_files": [],
        "sources": [],
        "rejected_counts": {},
        "duplicate_ids": 0,
        "duplicate_content": 0,
    }.items():
        progress.setdefault(k, v)

    # 明文 SQLite 索引：重置输出目录时一并从头建库。
    if args.reset:
        for suffix in ("", "-wal", "-shm"):
            try:
                (out_dir / f"dedup_index.sqlite{suffix}").unlink()
            except FileNotFoundError:
                pass
    dedup = DedupIndex(out_dir / "dedup_index.sqlite")

    writers = {
        sp: ShardWriterV3(
            sp,
            out_dir,
            shard_size=args.shard_size,
            start_idx=progress["shard_idx"][sp],
            total_saved=progress["totals"][sp],
            name_prefix=shard_prefix,
        )
        for sp in ("train", "val", "test")
    }

    games_processed = int(progress.get("games_processed", 0))
    t0 = time.time()

    def _accept_candidate(game_name: str, raw: bytes, source: str, year: str):
        """返回 (split, source_id)；非法/重复返回 None。仅主进程调用。"""
        nonlocal games_processed
        info = inspect_mjai_game(game_name, raw)
        if not info["valid"]:
            reason = info["reason"]
            progress["rejected_counts"][reason] = progress["rejected_counts"].get(reason, 0) + 1
            return None
        cid = canonical_game_id(source, game_name)
        if dedup.canonical_seen(cid):
            progress["duplicate_ids"] += 1
            return None
        if dedup.content_seen(info["content_sha256"]):
            progress["duplicate_content"] += 1
            return None
        sp = split_for_game(game_name)
        if not dedup.add_pending(
            cid, info["content_sha256"], source, year, sp, shard_prefix
        ):
            return None
        games_processed += 1
        progress["sources"] = sorted(set(progress["sources"]) | {source})
        return sp, SOURCE_IDS[source]

    # 模式 A：单文件 fixture / 本地调试
    if args.fixture:
        fpath = Path(args.fixture)
        raw = fpath.read_bytes()
        source = source_from_name(str(fpath), args.default_source)
        game_name = fpath.name
        accepted = _accept_candidate(game_name, raw, source, tar_year(str(fpath)))
        if accepted:
            sp, sid = accepted
            _, samples = parse_single_game_v3(game_name, raw, source_id=sid)
            if samples:
                writers[sp].add_many(samples)
            dedup.set_num_samples(canonical_game_id(source, game_name), len(samples))
        dedup.commit()

    # 模式 B：本地文件夹批量扫描
    elif args.input_dir:
        in_dir = Path(args.input_dir)
        files = sorted(
            p
            for p in in_dir.rglob("*")
            if p.is_file() and p.name.endswith((".json", ".jsonl", ".mjson", ".zst", ".gz"))
        )
        for p in files:
            if args.games_limit > 0 and games_processed >= args.games_limit:
                break
            if not should_keep_game(p.name, args.sample_percent):
                continue
            raw = p.read_bytes()
            source = source_from_name(str(p), args.default_source)
            game_name = p.name
            accepted = _accept_candidate(game_name, raw, source, tar_year(str(p)))
            if accepted:
                sp, sid = accepted
                _, samples = parse_single_game_v3(game_name, raw, source_id=sid)
                if samples:
                    writers[sp].add_many(samples)
                dedup.set_num_samples(canonical_game_id(source, game_name), len(samples))
        dedup.commit()

    # 模式 C：Hugging Face tar 流式下载与多进程解压
    else:
        from huggingface_hub import HfApi, hf_hub_download

        local_tmp = Path(args.tmp_dir)
        local_tmp.mkdir(parents=True, exist_ok=True)
        api = HfApi()
        all_repo_files = api.list_repo_files(repo_id=args.hf_repo, repo_type="dataset")
        sources = [s.strip().lower() for s in args.sources.split(",") if s.strip()]
        rooms = [r.strip().lower() for r in args.rooms.split(",") if r.strip()]
        years = [y.strip() for y in args.years.split(",") if y.strip()]
        target_tars = select_hf_target_tars(
            all_repo_files, sources, rooms, years, newest_first=args.newest_first
        )
        if not target_tars:
            raise RuntimeError(
                f"未在 {args.hf_repo} 匹配到 sources={sources} rooms={rooms} years={years} 的 tar 包"
            )

        num_workers = args.workers if args.workers > 0 else max(2, (os.cpu_count() or 4) - 1)
        print(f"待处理 tar 包 ({len(target_tars)} 个): {target_tars} | workers={num_workers}", flush=True)

        def _consume_result(res):
            for sp in ("train", "val", "test"):
                if res[sp]:
                    writers[sp].add_many(res[sp])
            for gm in res.get("games", []):
                src = ID_TO_SOURCE[int(gm["source_id"])]
                cid = canonical_game_id(src, gm["game_name"])
                dedup.set_num_samples(cid, int(gm["num_samples"]))

        with ProcessPoolExecutor(max_workers=num_workers) as pool:
            for tar_rel in target_tars:
                if args.games_limit > 0 and games_processed >= args.games_limit:
                    break
                if tar_rel in progress["done_files"]:
                    print(f"[跳过已完成] {tar_rel}", flush=True)
                    continue

                t_tar = time.time()
                print(f"\n>>> 下载 {tar_rel} ...", flush=True)
                local_tar = Path(
                    hf_hub_download(
                        repo_id=args.hf_repo,
                        repo_type="dataset",
                        filename=tar_rel,
                        local_dir=str(local_tmp),
                    )
                )
                base_tar = Path(tar_rel).name.lower()
                if base_tar.startswith("majsoul-"):
                    source = "majsoul"
                elif base_tar.startswith("tenhou-"):
                    source = "tenhou"
                else:
                    raise RuntimeError(f"无法识别 tar 来源: {tar_rel}")
                sid = SOURCE_IDS[source]
                year = tar_year(tar_rel)
                mode = "r:gz" if (tar_rel.endswith(".gz") or tar_rel.endswith(".tgz")) else "r:"
                chunk: List[Tuple[str, bytes, int]] = []
                pending_futs = []
                tar_games = 0
                reached_limit = False

                with tarfile.open(local_tar, mode) as tf:
                    for member in tf:
                        if not member.isfile():
                            continue
                        mname = member.name
                        if Path(mname).name.startswith("._"):
                            continue
                        if not mname.endswith((".zst", ".json", ".jsonl", ".mjson", ".gz")):
                            continue
                        if not should_keep_game(mname, args.sample_percent):
                            continue
                        fobj = tf.extractfile(member)
                        if fobj is None:
                            continue
                        raw = fobj.read()
                        accepted = _accept_candidate(mname, raw, source, year)
                        if accepted is None:
                            continue
                        chunk.append((mname, raw, sid))
                        tar_games += 1

                        if len(chunk) >= args.chunk_games:
                            pending_futs.append(pool.submit(_worker_process_chunk, chunk))
                            chunk = []

                        if len(pending_futs) >= num_workers * 2:
                            res = pending_futs.pop(0).result()
                            _consume_result(res)
                            if tar_games % 500 < args.chunk_games:
                                el = time.time() - t_tar
                                print(
                                    f"  已处理 {games_processed:,} 场 | 速度 {tar_games / max(el, 1e-3):.1f} 场/秒",
                                    flush=True,
                                )

                        if args.games_limit > 0 and games_processed >= args.games_limit:
                            reached_limit = True
                            break

                if chunk:
                    pending_futs.append(pool.submit(_worker_process_chunk, chunk))
                for fut in pending_futs:
                    _consume_result(fut.result())

                if local_tar.exists() and not args.keep_tar:
                    local_tar.unlink()
                gc.collect()

                # 仅在单个 tar 完整处理并 flush 全部缓冲后才写入 progress.json，避免 tar 间缓冲丢失或重复
                for sp in ("train", "val", "test"):
                    writers[sp].flush_all()
                dedup.commit()
                if not reached_limit:
                    progress["done_files"].append(tar_rel)
                _save_progress(progress_file, progress, writers, games_processed)
                print(
                    f"<<< {tar_rel} 处理完成 | 本包接受 {tar_games:,} 场 | 耗时 {(time.time() - t_tar) / 60:.1f} min | "
                    f"rejected={progress['rejected_counts']} dup_id={progress['duplicate_ids']} dup_content={progress['duplicate_content']}",
                    flush=True,
                )

    for sp in ("train", "val", "test"):
        writers[sp].flush_all()
    dedup.commit()
    dedup_counts = dedup.counts()
    progress["dedup_counts"] = dedup_counts
    _save_progress(progress_file, progress, writers, games_processed)
    meta = write_meta_v3(
        out_dir,
        progress,
        args.shard_size,
        args.sample_percent,
        games_processed,
        shard_prefix=shard_prefix,
        dedup_counts=dedup_counts,
    )
    dedup.close()
    elapsed = time.time() - t0
    print(
        f"\n提取完成 | 接受场数={games_processed:,} | 总样本={meta['total_samples']:,} | "
        f"耗时={elapsed:.1f}s | dedup={dedup_counts} | rejected={progress['rejected_counts']}",
        flush=True,
    )
    return meta


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MJAI -> ObservationSpec V3 分片提取管线")
    p.add_argument("--out-dir", type=str, required=True, help="输出分片目录")
    p.add_argument("--fixture", type=str, default="", help="单个 MJAI 文件路径（本地调试/测试）")
    p.add_argument("--input-dir", type=str, default="", help="本地 MJAI 文件夹路径")
    p.add_argument("--hf-repo", type=str, default="nikketryhard/tenhou-houou-mjai", help="Hugging Face 数据集仓库")
    p.add_argument("--years", type=str, default="2026,2025,2024", help="目标年份列表，逗号分隔")
    p.add_argument("--sources", type=str, default="tenhou", help="HF来源: tenhou,majsoul（逗号分隔）")
    p.add_argument("--rooms", type=str, default="houou,throne", help="房型: houou,throne（忽略其它房型）")
    p.add_argument("--default-source", choices=sorted(SOURCE_IDS), default="tenhou", help="fixture/input-dir文件名未含来源时默认")
    p.add_argument("--shard-prefix", type=str, default="", help="分片文件名前缀，例如ms_ → train_ms_0000.npz，用于与旧天凤分片共存")
    p.add_argument("--newest-first", action="store_true", default=True, help="优先从最新年份 tar 包开始抽取")
    p.add_argument("--sample-percent", type=int, default=100, help="按半庄确定性抽样百分比 (1..100)")
    p.add_argument("--games-limit", type=int, default=0, help="最多处理的半庄数（0 表示不限制，smoke 设为 1000）")
    p.add_argument("--shard-size", type=int, default=100_000, help="单分片样本数（默认 100,000）")
    p.add_argument("--chunk-games", type=int, default=64, help="多进程每批半庄数")
    p.add_argument("--workers", type=int, default=0, help="并行进程数（0 自动）")
    p.add_argument("--tmp-dir", type=str, default="/content/tenhou_tmp_v3", help="tar 临时下载目录")
    p.add_argument("--keep-tar", action="store_true", help="处理后保留本地 tar")
    p.add_argument("--reset", action="store_true", help="忽略旧 progress.json 从头开始")
    return p


if __name__ == "__main__":
    run_extraction(build_argparser().parse_args())
