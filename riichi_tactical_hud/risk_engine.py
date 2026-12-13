"""
RiverReaderNet V2 纯静态读牌河推理引擎 + 综合放铳分析与切牌建议生成器。
- 特征构建 100% 对齐阶段一/阶段二训练张量规格（支持 Batch=3 一次性评估下家/对家/上家）。
- 当 river_reader_static_v2.onnx 尚未下载时，自动切换为内置启发式 Mock 引擎，
  确保在等待 Colab 训练期间即可完整调试与体验桌面 HUD。
"""
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import onnxruntime as ort

from tile_utils import (
    TILE_ID_TO_STR,
    WIND_CN_TO_ID,
    analyze_hand_efficiency,
    build_tactical_tags,
    dora_from_indicator,
    parse_round_str,
    parse_tile_token,
    tile_label_cn,
)
from vision_engine import select_ort_providers

MAX_RIVER_LEN = 24
OPP_SEATS = ["right", "top", "left"]
SEAT_CN = {"bottom": "自家", "right": "下家", "top": "对家", "left": "上家"}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _split_meld_tiles_approx(meld_tokens: List[str]) -> Tuple[List[int], List[int], int, int]:
    """
    将静态截图识别出的副露明牌近似拆分为：顺子吃牌计数(34)、刻杠计数(34)、顺子组数、刻杠组数。
    """
    cnt = [0] * 34
    for tok in meld_tokens:
        tid, _, _ = parse_tile_token(tok)
        if tid >= 0:
            cnt[tid] += 1

    meld_chi = [0] * 34
    meld_ponkan = [0] * 34
    chi_cnt = 0
    ponkan_cnt = 0

    rem = list(cnt)
    # 1. 先提取刻子/杠子（相同牌 >= 3 张）
    for t in range(34):
        if rem[t] >= 3:
            take = min(4, rem[t])
            meld_ponkan[t] += take
            rem[t] -= take
            ponkan_cnt += 1

    # 2. 再提取数牌顺子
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

    # 3. 残余零散牌（如暗杠/漏检）归入刻杠区
    for t in range(34):
        if rem[t] > 0:
            meld_ponkan[t] += rem[t]

    return meld_chi, meld_ponkan, chi_cnt, ponkan_cnt


def build_v2_batch_features(state: dict) -> Tuple[Dict[str, np.ndarray], Dict[str, dict], List[int]]:
    """
    将识图输出的盘面 state 转换为 RiverReaderNetV2 的 Batch=3 输入张量（顺序：right, top, left）。
    同时返回每家基础统计与全场 34 维可见牌计数。
    """
    seats = ["bottom", "right", "top", "left"]
    round_wind_id, round_prog = parse_round_str(state.get("round", "東1局"))
    rem_tiles = int(state.get("remaining_tiles", 35))
    dealer = state.get("dealer", "bottom")
    seat_winds = state.get("seat_winds", {"bottom": "东", "right": "南", "top": "西", "left": "北"})

    # 宝牌与赤宝可见性
    dora_inds = []
    dora_cnt_arr = [0] * 34
    dora_adj_arr = [0] * 34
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

    # 解析四家牌河、副露与手牌
    parsed_rivers: Dict[str, List[Tuple[int, bool, bool]]] = {}
    parsed_melds: Dict[str, Tuple[List[int], List[int], int, int]] = {}
    is_riichi_map: Dict[str, bool] = {}
    riichi_pos_map: Dict[str, int] = {}
    tot_vis = [0] * 34

    for s in seats:
        r_list = []
        r_flag_seen = False
        r_pos = -1
        for idx, tok in enumerate(state.get("rivers", {}).get(s, [])):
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

        m_tokens = state.get("melds", {}).get(s, [])
        for tok in m_tokens:
            tid, aka, _ = parse_tile_token(tok)
            if tid >= 0:
                tot_vis[tid] += 1
                if aka:
                    aka_visible[tid // 9] = 1
        parsed_melds[s] = _split_meld_tiles_approx(m_tokens)

    for dt in dora_inds:
        tot_vis[dt] += 1
    for tok in state.get("self_hand", []):
        tid, aka, _ = parse_tile_token(tok)
        if tid >= 0:
            tot_vis[tid] += 1
            if aka:
                aka_visible[tid // 9] = 1

    # 拼装 Batch=3 张量 (right, top, left)
    B = 3
    river_tiles = np.full((B, MAX_RIVER_LEN), -1, dtype=np.int64)
    river_meta = np.zeros((B, MAX_RIVER_LEN, 4), dtype=np.float32)
    tile_planes = np.zeros((B, 12, 34), dtype=np.float32)
    global_feats = np.zeros((B, 16), dtype=np.float32)
    opp_meta: Dict[str, dict] = {}

    for b_i, target in enumerate(OPP_SEATS):
        seq = parsed_rivers[target][-MAX_RIVER_LEN:]
        r_len = len(parsed_rivers[target])
        m_chi, m_ponkan, chi_c, ponkan_c = parsed_melds[target]
        tot_melds = chi_c + ponkan_c
        t_riichi = is_riichi_map[target]

        target_river_cnt = [0] * 34
        for rt, _, _ in parsed_rivers[target]:
            target_river_cnt[rt] += 1

        for idx, (rt, r_flag, r_aka) in enumerate(seq):
            river_tiles[b_i, idx] = rt
            river_meta[b_i, idx, 0] = 1.0 if r_flag else 0.0
            river_meta[b_i, idx, 1] = float(idx)
            river_meta[b_i, idx, 2] = 1.0 if dora_cnt_arr[rt] > 0 else 0.0
            river_meta[b_i, idx, 3] = 1.0 if r_aka else 0.0

        for t in range(34):
            c = target_river_cnt[t]
            if c > 0:
                tile_planes[b_i, 0, t] = min(4, c)
                tile_planes[b_i, 1, t] = 1.0
            tile_planes[b_i, 2, t] = min(4, m_chi[t])
            tile_planes[b_i, 3, t] = min(4, m_ponkan[t])
            tile_planes[b_i, 4, t] = min(4, tot_vis[t])
            tile_planes[b_i, 5, t] = min(4, dora_cnt_arr[t])
            tile_planes[b_i, 6, t] = float(dora_adj_arr[t])

        tile_planes[b_i, 7, round_wind_id] = 1.0
        sw_id = WIND_CN_TO_ID.get(seat_winds.get(target, "南"), 28)
        tile_planes[b_i, 8, sw_id] = 1.0
        tile_planes[b_i, 9, 31:34] = 1.0
        if parsed_rivers[target]:
            tile_planes[b_i, 10, parsed_rivers[target][-1][0]] = 1.0

        other_r_cnt = 0
        other_max_m = 0
        for p in seats:
            if p == target:
                continue
            pm = parsed_melds[p][2] + parsed_melds[p][3]
            if pm > other_max_m:
                other_max_m = pm
            if is_riichi_map[p]:
                other_r_cnt += 1
                for rt, _, _ in parsed_rivers[p]:
                    tile_planes[b_i, 11, rt] = 1.0

        r_pos_val = (
            min(riichi_pos_map[target], MAX_RIVER_LEN - 1) / float(MAX_RIVER_LEN)
            if (t_riichi and riichi_pos_map[target] >= 0)
            else 0.0
        )
        global_feats[b_i] = np.array([
            rem_tiles / 70.0,
            min(r_len, MAX_RIVER_LEN) / float(MAX_RIVER_LEN),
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

        # 染手/副露特征提示
        hints = []
        if t_riichi:
            hints.append("立直中")
        elif tot_melds > 0:
            hints.append(f"{tot_melds}副露")
        else:
            hints.append("门清")

        # 检查是否疑似清一色/混一色（牌河极度缺少某花色且副露集中于该花色）
        suit_names = ["万", "筒", "索"]
        for si in range(3):
            base = si * 9
            r_suit = sum(target_river_cnt[base:base + 9])
            m_suit = sum(m_chi[base:base + 9]) + sum(m_ponkan[base:base + 9])
            other_m_suit = sum(m_chi[:27]) + sum(m_ponkan[:27]) - m_suit
            if (tot_melds >= 2 and m_suit >= 6 and other_m_suit == 0) or (r_len >= 7 and r_suit == 0 and m_suit >= 3):
                hints.append(f"疑似{suit_names[si]}染手")
                break

        opp_meta[target] = {
            "seat": target,
            "seat_cn": SEAT_CN[target],
            "wind": seat_winds.get(target, ""),
            "is_dealer": (target == dealer),
            "is_riichi": t_riichi,
            "meld_count": tot_melds,
            "river_len": r_len,
            "river_set": {rt for rt, _, _ in parsed_rivers[target]},
            "hints": hints,
        }

    inputs = {
        "river_tiles": river_tiles,
        "river_meta": river_meta,
        "tile_planes": tile_planes,
        "global_feats": global_feats,
    }
    return inputs, opp_meta, tot_vis


class RiskAnalysisEngine:
    def __init__(self, v2_onnx_path: Optional[str] = None):
        self.sess: Optional[ort.InferenceSession] = None
        self.backend_name = "Mock(等待V2权重)"
        self.is_mock = True
        self.onnx_path = ""
        if v2_onnx_path and Path(v2_onnx_path).exists():
            self.load_model(v2_onnx_path)

    def load_model(self, v2_onnx_path: str) -> bool:
        p = Path(v2_onnx_path)
        if not p.exists():
            return False
        providers, bname = select_ort_providers()
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(p), sess_options=sess_opts, providers=providers)
        self.backend_name = f"V2-{bname}"
        self.is_mock = False
        self.onnx_path = str(p)
        return True

    def _mock_predict(self, inputs: Dict[str, np.ndarray], opp_meta: Dict[str, dict], tot_vis: List[int]):
        """
        当 river_reader_static_v2.onnx 尚未到位时的轻量化规则估算器（仅用于界面联调演示）。
        """
        tenpai_probs = np.zeros(3, dtype=np.float32)
        wait_probs = np.zeros((3, 34), dtype=np.float32)

        for i, seat in enumerate(OPP_SEATS):
            m = opp_meta[seat]
            if m["is_riichi"]:
                tp = 0.995
            else:
                base = min(0.65, m["river_len"] * 0.032 + m["meld_count"] * 0.16)
                tp = max(0.02, min(0.88, base))
            tenpai_probs[i] = tp

            gb = m["river_set"]
            for t in range(34):
                if t in gb:
                    wait_probs[i, t] = 0.0
                    continue
                rem = max(0, 4 - tot_vis[t])
                if rem == 0:
                    wait_probs[i, t] = 0.002
                    continue
                # 中张危险度高，幺九与字牌偏低
                if t < 27:
                    n = t % 9 + 1
                    w = 0.095 if 3 <= n <= 7 else (0.065 if n in (2, 8) else 0.04)
                else:
                    w = 0.035
                wait_probs[i, t] = min(0.35, w * (rem / 3.0))
        return tenpai_probs, wait_probs

    def analyze(self, state: dict) -> dict:
        t0 = time.perf_counter()
        inputs, opp_meta, tot_vis = build_v2_batch_features(state)

        t_inf0 = time.perf_counter()
        if self.sess is not None:
            t_logit, w_logits = self.sess.run(None, inputs)
            tenpai_probs = _sigmoid(np.asarray(t_logit, dtype=np.float32)).reshape(3)
            wait_probs = _sigmoid(np.asarray(w_logits, dtype=np.float32)).reshape(3, 34)
        else:
            tenpai_probs, wait_probs = self._mock_predict(inputs, opp_meta, tot_vis)
        v2_ms = (time.perf_counter() - t_inf0) * 1000.0

        # 现物硬置 0 & 计算综合放铳率
        opp_reports = {}
        opp_deal_in = {}
        opp_rivers_sets = {}
        opp_active = {}

        for i, seat in enumerate(OPP_SEATS):
            meta = opp_meta[seat]
            gb = meta["river_set"]
            opp_rivers_sets[seat] = gb
            tp = float(tenpai_probs[i])
            if meta["is_riichi"]:
                tp = max(tp, 0.99)
            opp_active[seat] = (meta["is_riichi"] or meta["meld_count"] > 0 or tp >= 0.25)

            cond_w = wait_probs[i].copy()
            for t in gb:
                cond_w[t] = 0.0
            deal_in = tp * cond_w
            opp_deal_in[seat] = deal_in

            top_idx = np.argsort(-deal_in)[:5]
            top_waits = [
                {
                    "tile_id": int(idx),
                    "tile": TILE_ID_TO_STR[int(idx)],
                    "tile_cn": tile_label_cn(TILE_ID_TO_STR[int(idx)]),
                    "cond_wait_pct": round(float(cond_w[idx]) * 100.0, 1),
                    "deal_in_pct": round(float(deal_in[idx]) * 100.0, 1),
                }
                for idx in top_idx
                if deal_in[idx] > 0.001
            ]

            opp_reports[seat] = {
                **meta,
                "tenpai_prob": tp,
                "tenpai_pct": round(tp * 100.0, 1),
                "top_waits": top_waits,
            }

        # 全桌 34 张牌综合放铳率
        total_deal_in = np.zeros(34, dtype=np.float32)
        for t in range(34):
            p_safe = (
                (1.0 - float(opp_deal_in["right"][t]))
                * (1.0 - float(opp_deal_in["top"][t]))
                * (1.0 - float(opp_deal_in["left"][t]))
            )
            total_deal_in[t] = 1.0 - p_safe

        # 牌效 + 手牌切牌决策
        t_eff0 = time.perf_counter()
        self_melds = state.get("melds", {}).get("bottom", [])
        _, _, s_chi, s_ponkan = _split_meld_tiles_approx(self_melds)
        self_open_melds = s_chi + s_ponkan
        self_river_ids = {parse_tile_token(tok)[0] for tok in state.get("rivers", {}).get("bottom", []) if parse_tile_token(tok)[0] >= 0}
        hand_tokens = state.get("self_hand", [])
        eff_map = analyze_hand_efficiency(hand_tokens, self_open_melds, tot_vis, self_river_ids)

        hand_evals = []
        for idx, tok in enumerate(hand_tokens):
            tid, is_aka, _ = parse_tile_token(tok)
            if tid < 0:
                continue
            tot_p = float(total_deal_in[tid])
            # 找出最大威胁来源
            threats = {s: float(opp_deal_in[s][tid]) for s in OPP_SEATS}
            max_seat = max(threats, key=threats.get)
            max_seat_p = threats[max_seat]

            tags = build_tactical_tags(tid, opp_rivers_sets, opp_active, tot_vis)
            eff = eff_map.get(tid, {"shanten": -1, "ukeire": -1, "causes_furiten": False, "is_discard_turn": False})

            hand_evals.append({
                "index": idx,
                "token": tok,
                "tile_id": tid,
                "tile_cn": tile_label_cn(tok),
                "is_aka": is_aka,
                "total_deal_in": tot_p,
                "total_deal_in_pct": round(tot_p * 100.0, 2),
                "threats_pct": {s: round(threats[s] * 100.0, 1) for s in OPP_SEATS},
                "primary_threat_seat": max_seat,
                "primary_threat_cn": SEAT_CN[max_seat][0],
                "primary_threat_pct": round(max_seat_p * 100.0, 1),
                "tags": tags,
                "shanten": eff["shanten"],
                "ukeire": eff["ukeire"],
                "causes_furiten": eff["causes_furiten"],
                "is_discard_turn": eff["is_discard_turn"],
            })

        eff_ms = (time.perf_counter() - t_eff0) * 1000.0

        # 生成两条直观推荐（去重同种牌）
        seen_tids = set()
        unique_evals = []
        for h in hand_evals:
            if h["tile_id"] not in seen_tids:
                seen_tids.add(h["tile_id"])
                unique_evals.append(h)

        safest_list = sorted(unique_evals, key=lambda x: (x["total_deal_in"], x["shanten"], -x["ukeire"]))
        # 攻守平衡：优先最小向听、不振听，在合理安全度内取最大进张
        if unique_evals and unique_evals[0]["is_discard_turn"]:
            min_sh = min(x["shanten"] for x in unique_evals)
            balanced_list = sorted(
                unique_evals,
                key=lambda x: (
                    x["shanten"] - min_sh,
                    1 if x["causes_furiten"] else 0,
                    x["total_deal_in"] * 12.0 - max(0, x["ukeire"]) * 0.03,
                ),
            )
        else:
            balanced_list = safest_list

        return {
            "is_mock": self.is_mock,
            "risk_backend": self.backend_name,
            "opponents": opp_reports,
            "total_deal_in_34": [round(float(x) * 100.0, 2) for x in total_deal_in],
            "hand_evals": hand_evals,
            "recommend_safe": safest_list[:3],
            "recommend_balanced": balanced_list[:3],
            "timings": {
                "v2_ms": round(v2_ms, 1),
                "eff_ms": round(eff_ms, 1),
                "risk_total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            },
        }
