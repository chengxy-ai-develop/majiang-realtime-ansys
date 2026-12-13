"""
立直麻将牌面编码、27-bit 极速向听/进张（牌效）与战术规则标签引擎。
所有牌面 ID 严格对齐 RiverReaderNet V2：
  0..8   -> 1m..9m
  9..17  -> 1p..9p
  18..26 -> 1s..9s
  27..33 -> 1z..7z (东南西北白发中)
"""
from functools import lru_cache
from typing import Dict, List, Set, Tuple

# YOLOv8s V3 37 类真实训练顺序（每门 1~9 后接赤 0，最后 1z~7z）
YOLO_37_NAMES = [
    "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "0m",
    "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "0p",
    "1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "0s",
    "1z", "2z", "3z", "4z", "5z", "6z", "7z",
]

TILE_ID_TO_STR = (
    [f"{i}m" for i in range(1, 10)]
    + [f"{i}p" for i in range(1, 10)]
    + [f"{i}s" for i in range(1, 10)]
    + [f"{i}z" for i in range(1, 8)]
)

TILE_ID_TO_CN = (
    [f"{c}万" for c in "一二三四五六七八九"]
    + [f"{c}筒" for c in "一二三四五六七八九"]
    + [f"{c}索" for c in "一二三四五六七八九"]
    + ["东", "南", "西", "北", "白", "发", "中"]
)

TILE_STR_TO_ID: Dict[str, int] = {s: i for i, s in enumerate(TILE_ID_TO_STR)}
# 兼容 MJAI 与赤宝牌写法
TILE_STR_TO_ID.update({
    "0m": 4, "5mr": 4, "0p": 13, "5pr": 13, "0s": 22, "5sr": 22,
    "E": 27, "S": 28, "W": 29, "N": 30, "P": 31, "F": 32, "C": 33,
    "东": 27, "東": 27, "南": 28, "西": 29, "北": 30, "白": 31, "发": 32, "發": 32, "中": 33,
})

AKA_STRS = {"0m", "5mr", "0p", "5pr", "0s", "5sr"}
TERMINALS = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)
WIND_CN_TO_ID = {"东": 27, "東": 27, "南": 28, "西": 29, "北": 30}


def parse_tile_token(token: str) -> Tuple[int, bool, bool]:
    """
    解析带可选立直标记 '*' 的牌字符串，如 '9s*' -> (26, False, True), '0p' -> (13, True, False)
    返回: (tile_id 0..33 或 -1, is_aka, is_riichi)
    """
    if not token:
        return -1, False, False
    s = token.strip()
    is_riichi = s.endswith("*")
    if is_riichi:
        s = s[:-1]
    is_aka = s in AKA_STRS
    tid = TILE_STR_TO_ID.get(s, -1)
    return tid, is_aka, is_riichi


def tile_label_cn(token: str) -> str:
    tid, is_aka, is_r = parse_tile_token(token)
    if tid < 0:
        return token
    base = ("赤" + TILE_ID_TO_CN[tid]) if is_aka else TILE_ID_TO_CN[tid]
    return base + ("*" if is_r else "")


def dora_from_indicator(ind_id: int) -> int:
    if ind_id < 0:
        return -1
    if ind_id < 27:
        base = (ind_id // 9) * 9
        return base + ((ind_id % 9 + 1) % 9)
    if ind_id < 31:
        return 27 + ((ind_id - 27 + 1) % 4)
    return 31 + ((ind_id - 31 + 1) % 3)


def parse_round_str(round_str: str) -> Tuple[int, int]:
    """
    解析局数字符串如 '南3局' / '東1局' -> (round_wind_id 27..30, round_prog 0..7)
    """
    if not round_str:
        return 27, 0
    wind_id = 27
    base_prog = 0
    if "南" in round_str:
        wind_id = 28
        base_prog = 4
    elif "西" in round_str:
        wind_id = 29
        base_prog = 7
    elif "北" in round_str:
        wind_id = 30
        base_prog = 7

    kyoku = 1
    for ch in round_str:
        if ch in "1234":
            kyoku = int(ch)
            break
    return wind_id, min(7, base_prog + max(0, kyoku - 1))


# ================= 极速向听数与牌效（进张）引擎 =================
@lru_cache(maxsize=65536)
def _suit_patterns(counts_tuple: Tuple[int, ...]) -> Tuple[Tuple[int, int, int], ...]:
    c = list(counts_tuple)
    best: Dict[Tuple[int, int], int] = {}

    def dfs(idx: int, melds: int, taatsu: int, pair: int):
        while idx < 9 and c[idx] == 0:
            idx += 1
        if idx == 9:
            key = (melds, pair)
            if taatsu > best.get(key, -1):
                best[key] = taatsu
            return

        if c[idx] >= 3:
            c[idx] -= 3
            dfs(idx, melds + 1, taatsu, pair)
            c[idx] += 3
        if idx <= 6 and c[idx] >= 1 and c[idx + 1] >= 1 and c[idx + 2] >= 1:
            c[idx] -= 1
            c[idx + 1] -= 1
            c[idx + 2] -= 1
            dfs(idx, melds + 1, taatsu, pair)
            c[idx] += 1
            c[idx + 1] += 1
            c[idx + 2] += 1
        if pair == 0 and c[idx] >= 2:
            c[idx] -= 2
            dfs(idx, melds, taatsu, 1)
            c[idx] += 2
        if c[idx] >= 2:
            c[idx] -= 2
            dfs(idx, melds, taatsu + 1, pair)
            c[idx] += 2
        if idx <= 7 and c[idx] >= 1 and c[idx + 1] >= 1:
            c[idx] -= 1
            c[idx + 1] -= 1
            dfs(idx, melds, taatsu + 1, pair)
            c[idx] += 1
            c[idx + 1] += 1
        if idx <= 6 and c[idx] >= 1 and c[idx + 2] >= 1:
            c[idx] -= 1
            c[idx + 2] -= 1
            dfs(idx, melds, taatsu + 1, pair)
            c[idx] += 1
            c[idx + 2] += 1
        saved = c[idx]
        c[idx] = 0
        dfs(idx + 1, melds, taatsu, pair)
        c[idx] = saved

    dfs(0, 0, 0, 0)
    return tuple((m, t, p) for (m, p), t in best.items())


def calc_shanten(cnt: List[int], open_melds: int = 0) -> int:
    h_melds = 0
    h_pairs = 0
    for t in range(27, 34):
        if cnt[t] >= 3:
            h_melds += 1
        elif cnt[t] == 2:
            h_pairs += 1

    h_opts = [(h_melds, h_pairs, 0)]
    if h_pairs > 0:
        h_opts.append((h_melds, h_pairs - 1, 1))

    s0 = _suit_patterns(tuple(cnt[0:9]))
    s1 = _suit_patterns(tuple(cnt[9:18]))
    s2 = _suit_patterns(tuple(cnt[18:27]))

    min_shanten = 8
    need_groups = 4 - open_melds

    for m0, t0, p0 in s0:
        for m1, t1, p1 in s1:
            if p0 + p1 > 1:
                continue
            for m2, t2, p2 in s2:
                if p0 + p1 + p2 > 1:
                    continue
                for mh, th, ph in h_opts:
                    pair = p0 + p1 + p2 + ph
                    if pair > 1:
                        continue
                    melds = m0 + m1 + m2 + mh
                    taatsu = t0 + t1 + t2 + th
                    if melds + taatsu > need_groups:
                        taatsu = need_groups - melds
                    sh = 2 * need_groups - 2 * melds - taatsu - pair
                    if sh < min_shanten:
                        min_shanten = sh

    if open_melds == 0:
        pairs = sum(1 for c in cnt if c >= 2)
        kinds = sum(1 for c in cnt if c >= 1)
        chii_sh = 6 - pairs + max(0, 7 - kinds)
        if chii_sh < min_shanten:
            min_shanten = chii_sh

        term_kinds = sum(1 for t in TERMINALS if cnt[t] >= 1)
        term_pair = 1 if any(cnt[t] >= 2 for t in TERMINALS) else 0
        kokushi_sh = 13 - term_kinds - term_pair
        if kokushi_sh < min_shanten:
            min_shanten = kokushi_sh

    return min_shanten


def analyze_hand_efficiency(
    hand_tokens: List[str],
    open_melds: int,
    visible_counts: List[int],
    self_river_ids: Set[int],
) -> Dict[int, dict]:
    cnt = [0] * 34
    for tok in hand_tokens:
        tid, _, _ = parse_tile_token(tok)
        if tid >= 0:
            cnt[tid] += 1

    total_tiles = sum(cnt)
    expected_full = 14 - 3 * open_melds
    is_discard_turn = (total_tiles >= expected_full)

    results: Dict[int, dict] = {}
    unique_tids = sorted({parse_tile_token(tok)[0] for tok in hand_tokens if parse_tile_token(tok)[0] >= 0})

    for tid in unique_tids:
        if is_discard_turn:
            cnt[tid] -= 1
            sh = calc_shanten(cnt, open_melds)
            ukeire_cnt = 0
            ukeire_kinds = []
            for cand in range(34):
                if cnt[cand] >= 4:
                    continue
                rem = max(0, 4 - visible_counts[cand])
                cnt[cand] += 1
                if calc_shanten(cnt, open_melds) < sh:
                    ukeire_kinds.append(cand)
                    ukeire_cnt += rem
                cnt[cand] -= 1
            cnt[tid] += 1

            causes_furiten = False
            if sh == 0:
                new_river = self_river_ids | {tid}
                causes_furiten = any(w in new_river for w in ukeire_kinds)

            results[tid] = {
                "shanten": sh,
                "ukeire": ukeire_cnt,
                "ukeire_kinds": ukeire_kinds,
                "causes_furiten": causes_furiten,
                "is_discard_turn": True,
            }
        else:
            sh_now = calc_shanten(cnt, open_melds)
            results[tid] = {
                "shanten": sh_now,
                "ukeire": -1,
                "ukeire_kinds": [],
                "causes_furiten": False,
                "is_discard_turn": False,
            }

    return results


def build_tactical_tags(
    tile_id: int,
    opp_rivers: Dict[str, Set[int]],
    opp_active: Dict[str, bool],
    visible_counts: List[int],
) -> List[str]:
    tags: List[str] = []
    seat_cn = {"right": "下", "top": "对", "left": "上"}

    gb_seats = [seat_cn[s] for s in ("right", "top", "left") if tile_id in opp_rivers[s]]
    if len(gb_seats) == 3:
        tags.append("三家现物")
    elif gb_seats:
        tags.append(f"{''.join(gb_seats)}现物")

    if tile_id < 27:
        base = (tile_id // 9) * 9
        num = tile_id % 9 + 1
        suji_seats = []
        for s in ("right", "top", "left"):
            if tile_id in opp_rivers[s]:
                continue
            r = opp_rivers[s]
            is_suji = False
            if num in (1, 2, 3) and (base + num + 2) in r:
                is_suji = True
            elif num in (7, 8, 9) and (base + num - 4) in r:
                is_suji = True
            elif num in (4, 5, 6) and (base + num - 4) in r and (base + num + 2) in r:
                is_suji = True
            if is_suji:
                suji_seats.append(seat_cn[s])
        if suji_seats:
            tags.append(f"{''.join(suji_seats)}筋")

        wall_check = []
        if num in (1, 2):
            wall_check.append(base + 2)
        elif num == 3:
            wall_check.append(base + 3)
        elif num in (8, 9):
            wall_check.append(base + 6)
        elif num == 7:
            wall_check.append(base + 5)
        for wc in wall_check:
            if visible_counts[wc] >= 4:
                tags.append(f"{TILE_ID_TO_STR[wc]}全壁")
                break
            elif visible_counts[wc] == 3:
                tags.append(f"{TILE_ID_TO_STR[wc]}三张壁")
                break
    else:
        vc = visible_counts[tile_id]
        if vc >= 3:
            tags.append(f"字牌已见{vc}张")
        elif vc == 0:
            tags.append("生张字牌")

    return tags[:3]
