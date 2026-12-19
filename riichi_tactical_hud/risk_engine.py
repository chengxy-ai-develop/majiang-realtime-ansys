"""
读牌河与决策模型推理引擎（支持 RiverReaderNet V2 / DecisionNet V3 / Mock 自动识别）+ 综合放铳分析与切牌建议生成器。
- V2 特征构建 100% 对齐阶段一/阶段二训练张量规格（支持 Batch=3 一次性评估下家/对家/上家）。
- V3 特征构建直接复用 obs_spec_v3.build_v3_observation（8 输入 / 7 输出，37 维切牌策略 + 辅助听牌/待牌头）。
- 副露拆分统一复用 obs_spec_v3.split_meld_tiles_approx，确保训练与 HUD 100% 同源无漂移。
- 当 ONNX 权重尚未到位时，自动切换为内置启发式 Mock 引擎，确保可完整调试与体验桌面 HUD。
"""
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import onnxruntime as ort

from obs_spec_v3 import (
    ACTION_DIM,
    ACTION_ID_TO_TILE_ID,
    ACTION_IS_AKA,
    ACTION_NAMES,
    ONNX_INPUT_NAMES,
    ONNX_OUTPUT_NAMES,
    build_v3_observation,
    split_meld_tiles_approx,
    token_to_action_id,
)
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

try:
    from vision_engine import select_ort_providers
except ImportError:
    def select_ort_providers() -> Tuple[List[str], str]:
        avail = ort.get_available_providers()
        if "CUDAExecutionProvider" in avail:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"], "CUDA"
        if "DmlExecutionProvider" in avail:
            return ["DmlExecutionProvider", "CPUExecutionProvider"], "DirectML"
        return ["CPUExecutionProvider"], "CPU"

MAX_RIVER_LEN = 24
OPP_SEATS = ["right", "top", "left"]
SEAT_CN = {"bottom": "自家", "right": "下家", "top": "对家", "left": "上家"}

_V3_EXPECTED_INPUT_SHAPES: Dict[str, Tuple[int, ...]] = {
    "self_planes": (1, 9, 34),
    "action_feats": (1, 37, 6),
    "legal_mask": (1, 37),
    "opp_river_tiles": (1, 3, 24),
    "opp_river_meta": (1, 3, 24, 4),
    "opp_tile_planes": (1, 3, 12, 34),
    "opp_global_feats": (1, 3, 16),
    "table_global_feats": (1, 25),
}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _masked_softmax(logits: np.ndarray, legal_mask: np.ndarray) -> np.ndarray:
    """对合法动作做数值稳定的 masked softmax，非法动作概率严格为 0.0。"""
    logits_f64 = np.asarray(logits, dtype=np.float64).reshape(-1)
    mask = np.asarray(legal_mask, dtype=np.float32).reshape(-1) > 0.5
    probs = np.zeros_like(logits_f64, dtype=np.float64)
    if not np.any(mask):
        return probs.astype(np.float32)
    legal_logits = logits_f64[mask]
    max_l = float(np.max(legal_logits))
    exps = np.exp(np.clip(legal_logits - max_l, -60.0, 0.0))
    total = float(np.sum(exps))
    if total > 0.0 and math.isfinite(total):
        probs[mask] = exps / total
    else:
        probs[mask] = 1.0 / float(np.sum(mask))
    return probs.astype(np.float32)


# 统一复用 obs_spec_v3.split_meld_tiles_approx，保证暗杠（2 张可见）等边界与训练端完全一致
_split_meld_tiles_approx = split_meld_tiles_approx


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
        self.model_version: str = "mock"
        self.backend_name = "Mock(等待权重)"
        self.is_mock = True
        self.onnx_path = ""
        self._input_names: Tuple[str, ...] = ()
        self._output_names: Tuple[str, ...] = ()
        if v2_onnx_path and Path(v2_onnx_path).exists():
            self.load_model(v2_onnx_path)

    def load_model(self, v2_onnx_path: str) -> bool:
        p = Path(v2_onnx_path)
        if not p.exists():
            return False
        providers, bname = select_ort_providers()
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(p), sess_options=sess_opts, providers=providers)
        in_names = tuple(inp.name for inp in sess.get_inputs())
        out_names = tuple(out.name for out in sess.get_outputs())
        in_set = set(in_names)
        out_set = set(out_names)

        if "self_planes" in in_set:
            missing_in = [n for n in ONNX_INPUT_NAMES if n not in in_set]
            if missing_in:
                raise ValueError(
                    f"V3 ONNX 输入不完整，缺少: {missing_in}（实际输入: {list(in_names)}）"
                )
            missing_out = [n for n in ONNX_OUTPUT_NAMES if n not in out_set]
            if missing_out:
                raise ValueError(
                    f"V3 ONNX 输出不完整，缺少: {missing_out}（实际输出: {list(out_names)}）"
                )
            model_version = "v3"
            backend_name = f"V3-{bname}"
        elif "river_tiles" in in_set:
            model_version = "v2"
            backend_name = f"V2-{bname}"
        else:
            raise ValueError(
                f"无法识别 ONNX 模型输入签名: {list(in_names)}（期望包含 'self_planes' (V3) 或 'river_tiles' (V2)）"
            )

        self.sess = sess
        self.model_version = model_version
        self.backend_name = backend_name
        self.is_mock = False
        self.onnx_path = str(p)
        self._input_names = in_names
        self._output_names = out_names
        return True

    def _run_v3(self, state: dict) -> Tuple[np.ndarray, np.ndarray, dict]:
        obs = build_v3_observation(state)
        v3_inputs: Dict[str, np.ndarray] = {}
        for name in ONNX_INPUT_NAMES:
            arr = np.expand_dims(obs[name], axis=0)
            expected = _V3_EXPECTED_INPUT_SHAPES[name]
            if tuple(arr.shape) != expected:
                raise ValueError(
                    f"V3 输入张量 '{name}' 形状异常: 期望 {expected}，实际 {tuple(arr.shape)}"
                )
            v3_inputs[name] = arr

        try:
            raw_outputs = self.sess.run(None, v3_inputs)
        except Exception as e:
            raise RuntimeError(f"V3 ONNX 推理失败（请检查模型输入批次/形状）: {e}") from e

        if len(raw_outputs) != len(self._output_names):
            raise ValueError(
                f"V3 ONNX 输出数量异常: 期望 {len(self._output_names)}，实际 {len(raw_outputs)}"
            )

        out_map = {
            name: np.asarray(val, dtype=np.float32)
            for name, val in zip(self._output_names, raw_outputs)
        }

        def _extract_1d(key: str, expected_size: int) -> np.ndarray:
            arr = out_map[key]
            if arr.ndim == 2 and arr.shape[0] != 1:
                raise ValueError(
                    f"V3 输出 '{key}' 批次维度异常: 期望 B=1，实际 {tuple(arr.shape)}"
                )
            if arr.size != expected_size:
                raise ValueError(
                    f"V3 输出 '{key}' 形状异常: 期望元素数 {expected_size}，实际 {tuple(arr.shape)}"
                )
            return arr.reshape(expected_size)

        policy_logits = _extract_1d("policy_logits", ACTION_DIM)
        q1 = _extract_1d("q1", ACTION_DIM)
        q2 = _extract_1d("q2", ACTION_DIM)
        v_arr = _extract_1d("v", 1)
        aux_score_arr = _extract_1d("aux_score", 1)
        aux_tenpai = _extract_1d("aux_tenpai", 3)

        aux_wait_raw = out_map["aux_wait"]
        if aux_wait_raw.ndim >= 3 and aux_wait_raw.shape[0] != 1:
            raise ValueError(
                f"V3 输出 'aux_wait' 批次维度异常: 期望 B=1，实际 {tuple(aux_wait_raw.shape)}"
            )
        if aux_wait_raw.size != 3 * 34:
            raise ValueError(
                f"V3 输出 'aux_wait' 形状异常: 期望 (1, 3, 34)，实际 {tuple(aux_wait_raw.shape)}"
            )
        aux_wait = aux_wait_raw.reshape(3, 34)

        legal_mask = obs["legal_mask"].reshape(ACTION_DIM)
        probs = _masked_softmax(policy_logits, legal_mask)
        q_min = np.minimum(q1, q2)

        legal_indices = [aid for aid in range(ACTION_DIM) if legal_mask[aid] > 0.5]
        max_legal_q = float(np.max(q_min[legal_indices])) if legal_indices else 0.0
        delta_q = np.zeros(ACTION_DIM, dtype=np.float32)
        for aid in legal_indices:
            delta_q[aid] = float(q_min[aid]) - max_legal_q

        ranked_legal = sorted(legal_indices, key=lambda aid: (-float(probs[aid]), aid))
        top1_action_id = ranked_legal[0] if ranked_legal else -1

        recommend_v3 = []
        for aid in ranked_legal[:3]:
            tok = ACTION_NAMES[aid]
            recommend_v3.append({
                "action_id": int(aid),
                "tile_id": int(ACTION_ID_TO_TILE_ID[aid]),
                "token": tok,
                "tile_cn": tile_label_cn(tok),
                "prob": float(probs[aid]),
                "prob_pct": round(float(probs[aid]) * 100.0, 1),
                "q": float(q_min[aid]),
                "delta_q": float(delta_q[aid]),
                "is_aka": bool(ACTION_IS_AKA[aid]),
            })

        tenpai_probs = _sigmoid(aux_tenpai).reshape(3)
        wait_probs = _sigmoid(aux_wait).reshape(3, 34)

        v3_info = {
            "probs": probs,
            "q_min": q_min,
            "delta_q": delta_q,
            "legal_mask": legal_mask,
            "recommend_v3": recommend_v3,
            "top1_action_id": top1_action_id,
            "v3_value": float(v_arr[0]),
            "v3_aux_score": float(aux_score_arr[0]),
        }
        return tenpai_probs, wait_probs, v3_info

    def _mock_predict(self, inputs: Dict[str, np.ndarray], opp_meta: Dict[str, dict], tot_vis: List[int]):
        """
        当 ONNX 权重尚未到位时的轻量化规则估算器（仅用于界面联调演示）。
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

        v2_ms = 0.0
        v3_ms = 0.0
        v3_info: Optional[dict] = None

        t_inf0 = time.perf_counter()
        if self.sess is not None and self.model_version == "v3":
            tenpai_probs, wait_probs, v3_info = self._run_v3(state)
            v3_ms = (time.perf_counter() - t_inf0) * 1000.0
        elif self.sess is not None and self.model_version == "v2":
            t_logit, w_logits = self.sess.run(None, inputs)
            tenpai_probs = _sigmoid(np.asarray(t_logit, dtype=np.float32)).reshape(3)
            wait_probs = _sigmoid(np.asarray(w_logits, dtype=np.float32)).reshape(3, 34)
            v2_ms = (time.perf_counter() - t_inf0) * 1000.0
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

            item = {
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
            }
            if v3_info is not None:
                aid = token_to_action_id(tok)
                if 0 <= aid < ACTION_DIM:
                    v3_prob = float(v3_info["probs"][aid])
                    v3_q = float(v3_info["q_min"][aid])
                    v3_delta_q = float(v3_info["delta_q"][aid])
                    v3_rec = bool(aid == v3_info["top1_action_id"])
                else:
                    v3_prob = 0.0
                    v3_q = 0.0
                    v3_delta_q = 0.0
                    v3_rec = False
                item.update({
                    "v3_action_id": int(aid),
                    "v3_prob": v3_prob,
                    "v3_q": v3_q,
                    "v3_delta_q": v3_delta_q,
                    "v3_recommended": v3_rec,
                })
            hand_evals.append(item)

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
            "model_version": self.model_version,
            "risk_backend": self.backend_name,
            "opponents": opp_reports,
            "total_deal_in_34": [round(float(x) * 100.0, 2) for x in total_deal_in],
            "hand_evals": hand_evals,
            "recommend_safe": safest_list[:3],
            "recommend_balanced": balanced_list[:3],
            "recommend_v3": v3_info["recommend_v3"] if v3_info is not None else [],
            "v3_value": v3_info["v3_value"] if v3_info is not None else None,
            "v3_aux_score": v3_info["v3_aux_score"] if v3_info is not None else None,
            "timings": {
                "v2_ms": round(v2_ms, 1),
                "v3_ms": round(v3_ms, 1),
                "eff_ms": round(eff_ms, 1),
                "risk_total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            },
        }
