"""
RiichiDecisionNet V3 模型架构、V2 读河编码器热加载与可选独立 Oracle Teacher。

架构要点：
1. OppRiverEncoder 与 V2 (RiverReaderNetV2) 逐层、逐参数名 100% 兼容，可直接热加载 best_river_reader_static_v2.pt。
2. Student (RiichiDecisionNetV3) 为纯静态结构，不含 Oracle 分支，ONNX 导出零裁剪风险。
3. 37 维切牌头融合牌级表征 (按 ACTION_ID_TO_TILE_ID 索引) + 动作 ID 嵌入 + action_feats (37, 6) + 跨座位融合表征。
4. 固定 8 输入 / 7 输出签名（policy_logits, q1, q2, v, aux_tenpai, aux_wait, aux_score），直接兼容 Stage 2。
5. 可选 RiichiDecisionTeacherV3 独立继承并在跨座位融合层注入 OracleEncoder(3, 37)，供后续 1A/1B 蒸馏使用。
"""
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
HUD_DIR = REPO_ROOT / "riichi_tactical_hud"
if str(HUD_DIR) not in sys.path:
    sys.path.insert(0, str(HUD_DIR))

from obs_spec_v3 import (  # noqa: E402
    ACTION_DIM,
    ACTION_FEAT_DIM,
    ACTION_ID_TO_TILE_ID,
    OPP_COUNT,
    ORACLE_DIM,
    SELF_PLANE_CHANNELS,
    TABLE_GLOBAL_DIM,
    TILE_TYPES,
)

MASK_FILL_VALUE = -1e4  # FP16 安全掩码极小值（softmax(-1e4) == 0.0 且不溢出）


# ================= 1. V2 兼容基础模块 =================
class SuitAwareResBlock(nn.Module):
    """分花色残差块：万/筒/索 (9/9/9) 共享 1D 卷积，字牌 (7) 独立点卷积。"""

    def __init__(self, channels: int = 256, dropout: float = 0.08):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv_suit = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.conv_honor = nn.Conv1d(channels, channels, kernel_size=1)
        self.norm2 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm1(x))
        m, p, s, z = torch.split(h, [9, 9, 9, 7], dim=-1)
        h = torch.cat([self.conv_suit(m), self.conv_suit(p), self.conv_suit(s), self.conv_honor(z)], dim=-1)
        h = self.conv2(self.drop(F.gelu(self.norm2(h))))
        return x + h


class CrossSuitZoneModule(nn.Module):
    """四区池化 (9/9/9/7) 跨花色交互模块。"""

    def __init__(self, channels: int = 256, hidden: int = 256):
        super().__init__()
        self.fc1 = nn.Linear(channels * 8, hidden)
        self.fc2 = nn.Linear(hidden, channels * 4)
        self.norm = nn.GroupNorm(8, channels)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        zones = torch.split(x, [9, 9, 9, 7], dim=-1)
        pooled = []
        for z in zones:
            pooled.append(z.mean(dim=-1))
            pooled.append(z.amax(dim=-1))
        ctx = F.gelu(self.fc1(torch.cat(pooled, dim=-1)))
        gates = self.fc2(ctx).view(x.size(0), 4, x.size(1), 1)
        z_out = [zones[i] + gates[:, i] for i in range(4)]
        return self.norm(torch.cat(z_out, dim=-1)), ctx


class OppRiverEncoder(nn.Module):
    """
    与 RiverReaderNetV2 逐键 100% 兼容的读河编码器。
    可直接加载 best_river_reader_static_v2.pt 的 state_dict。
    """

    def __init__(
        self,
        d_model: int = 192,
        nhead: int = 6,
        num_tf_layers: int = 4,
        backbone_ch: int = 256,
        num_res_blocks: int = 6,
    ):
        super().__init__()
        self.d_model = d_model
        self.backbone_ch = backbone_ch

        self.register_buffer(
            "plane_scale",
            torch.tensor([0.25, 1.0, 0.25, 0.25, 0.25, 0.25, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32).view(
                1, 12, 1
            ),
        )
        self.register_buffer(
            "meta_scale",
            torch.tensor([1.0, 1.0 / 23.0, 1.0, 1.0], dtype=torch.float32).view(1, 1, 4),
        )

        self.tile_emb = nn.Embedding(35, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(24, d_model)
        self.meta_proj = nn.Linear(4, d_model)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=512,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.river_tf = nn.TransformerEncoder(enc_layer, num_layers=num_tf_layers, enable_nested_tensor=False)
        self.river_norm = nn.LayerNorm(d_model)
        self.river_to_plane = nn.Linear(d_model, 64)

        self.tile_id_emb = nn.Parameter(torch.randn(1, 32, 34) * 0.02)
        self.stem = nn.Sequential(
            nn.Conv1d(12 + 16 + 64 + 32, backbone_ch, kernel_size=1),
            nn.GroupNorm(8, backbone_ch),
            nn.GELU(),
        )
        self.blocks_a = nn.ModuleList([SuitAwareResBlock(backbone_ch) for _ in range(num_res_blocks // 2)])
        self.zone_mid = CrossSuitZoneModule(backbone_ch, hidden=256)
        self.blocks_b = nn.ModuleList(
            [SuitAwareResBlock(backbone_ch) for _ in range(num_res_blocks - num_res_blocks // 2)]
        )
        self.zone_end = CrossSuitZoneModule(backbone_ch, hidden=256)

        self.tenpai_head = nn.Sequential(
            nn.Linear(d_model + 16 + 256, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
        )
        self.wait_head = nn.Sequential(
            nn.Conv1d(backbone_ch, 128, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(128, 1, kernel_size=1),
        )

    def forward(
        self,
        river_tiles: torch.Tensor,   # (N, 24) int64
        river_meta: torch.Tensor,    # (N, 24, 4) float32
        tile_planes: torch.Tensor,   # (N, 12, 34) float32
        global_feats: torch.Tensor,  # (N, 16) float32
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n = river_tiles.size(0)
        valid = river_tiles >= 0
        idx_shifted = torch.where(valid, river_tiles + 1, torch.zeros_like(river_tiles))
        pos_ids = torch.arange(24, device=river_tiles.device).unsqueeze(0)
        r_emb = self.tile_emb(idx_shifted) + self.pos_emb(pos_ids) + self.meta_proj(river_meta * self.meta_scale)

        cls_tok = self.cls_token.expand(n, -1, -1)
        seq = torch.cat([cls_tok, r_emb], dim=1)
        cls_valid = torch.zeros((n, 1), dtype=torch.bool, device=river_tiles.device)
        pad_mask = torch.cat([cls_valid, ~valid], dim=1)
        seq_out = self.river_norm(self.river_tf(seq, src_key_padding_mask=pad_mask))
        river_ctx = seq_out[:, 0, :]

        tp = tile_planes * self.plane_scale
        g_exp = global_feats.unsqueeze(-1).expand(-1, -1, 34)
        r_exp = F.gelu(self.river_to_plane(river_ctx)).unsqueeze(-1).expand(-1, -1, 34)
        tid_exp = self.tile_id_emb.expand(n, -1, -1)

        x = self.stem(torch.cat([tp, g_exp, r_exp, tid_exp], dim=1))
        for blk in self.blocks_a:
            x = blk(x)
        x, _ = self.zone_mid(x)
        for blk in self.blocks_b:
            x = blk(x)
        x, zone_ctx = self.zone_end(x)

        tenpai_logit = self.tenpai_head(torch.cat([river_ctx, global_feats, zone_ctx], dim=-1)).squeeze(-1)
        wait_logits = self.wait_head(x).squeeze(1)
        return tenpai_logit, wait_logits, river_ctx, zone_ctx


# ================= 2. 自家手牌编码器与桌级场况编码器 =================
class SelfHandEncoder(nn.Module):
    """编码自家纯静态平面 self_planes (B, 9, 34)，输出逐牌表征与全局手牌向量。"""

    def __init__(self, in_ch: int = SELF_PLANE_CHANNELS, hidden_ch: int = 256, num_blocks: int = 4):
        super().__init__()
        self.tile_id_emb = nn.Parameter(torch.randn(1, 32, TILE_TYPES) * 0.02)
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch + 32, hidden_ch, kernel_size=1),
            nn.GroupNorm(8, hidden_ch),
            nn.GELU(),
        )
        self.blocks_a = nn.ModuleList([SuitAwareResBlock(hidden_ch) for _ in range(num_blocks // 2)])
        self.zone_mid = CrossSuitZoneModule(hidden_ch, hidden=256)
        self.blocks_b = nn.ModuleList([SuitAwareResBlock(hidden_ch) for _ in range(num_blocks - num_blocks // 2)])
        self.zone_end = CrossSuitZoneModule(hidden_ch, hidden=256)

    def forward(self, self_planes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b = self_planes.size(0)
        x = self.stem(torch.cat([self_planes, self.tile_id_emb.expand(b, -1, -1)], dim=1))
        for blk in self.blocks_a:
            x = blk(x)
        x, _ = self.zone_mid(x)
        for blk in self.blocks_b:
            x = blk(x)
        x, ctx = self.zone_end(x)
        return x, ctx  # (B, 256, 34), (B, 256)


class GlobalEncoder(nn.Module):
    """编码 25 维桌级场况并输出座位级 FiLM 调制参数与上下文向量。"""

    def __init__(self, in_dim: int = TABLE_GLOBAL_DIM, out_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )
        self.film_gamma = nn.Linear(out_dim, out_dim)
        self.film_beta = nn.Linear(out_dim, out_dim)

    def forward(self, table_global: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g = self.net(table_global)
        gamma = 1.0 + 0.1 * torch.tanh(self.film_gamma(g))
        beta = self.film_beta(g)
        return g, gamma, beta


# ================= 3. RiichiDecisionNet V3（纯静态 Student） =================
class RiichiDecisionNetV3(nn.Module):
    def __init__(
        self,
        seat_dim: int = 256,
        fusion_layers: int = 3,
        fusion_heads: int = 8,
        self_blocks: int = 4,
    ):
        super().__init__()
        self.seat_dim = seat_dim

        # 1. V2 兼容三家读河编码器（支持热加载）
        self.opp_encoder = OppRiverEncoder()
        self.opp_token_proj = nn.Sequential(
            nn.Linear(self.opp_encoder.d_model + 256 + 16 + 1, seat_dim),
            nn.LayerNorm(seat_dim),
            nn.GELU(),
        )

        # 2. 自家手牌与桌级全局编码器
        self.self_encoder = SelfHandEncoder(in_ch=SELF_PLANE_CHANNELS, hidden_ch=seat_dim, num_blocks=self_blocks)
        self.global_encoder = GlobalEncoder(in_dim=TABLE_GLOBAL_DIM, out_dim=seat_dim)

        # 3. 4 座位跨座融合主干（[self, right, top, left]）
        self.seat_pos_emb = nn.Parameter(torch.randn(1, 4, seat_dim) * 0.02)
        fusion_layer = nn.TransformerEncoderLayer(
            d_model=seat_dim,
            nhead=fusion_heads,
            dim_feedforward=seat_dim * 3,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.cross_seat_tf = nn.TransformerEncoder(fusion_layer, num_layers=fusion_layers, enable_nested_tensor=False)
        self.cross_seat_norm = nn.LayerNorm(seat_dim)

        self.fused_proj = nn.Sequential(
            nn.Linear(seat_dim * 3, seat_dim),
            nn.LayerNorm(seat_dim),
            nn.GELU(),
        )

        # 4. 37 维动作打分特征融合：牌级表征 + 动作嵌入 + action_feats(6) + 三家放铳风险摘要(3) + 全局融合向量
        self.register_buffer(
            "action_to_tile_idx",
            torch.tensor(ACTION_ID_TO_TILE_ID, dtype=torch.long),
            persistent=False,
        )
        self.action_id_emb = nn.Parameter(torch.randn(1, ACTION_DIM, 32) * 0.02)
        self.action_ctx_proj = nn.Linear(seat_dim, 128)
        self.action_tile_proj = nn.Linear(seat_dim, 128)

        act_in_dim = 128 + 128 + 32 + ACTION_FEAT_DIM + OPP_COUNT
        self.action_trunk = nn.Sequential(
            nn.Linear(act_in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.GELU(),
        )
        self.policy_head = nn.Linear(128, 1)
        self.q1_head = nn.Linear(128, 1)
        self.q2_head = nn.Linear(128, 1)

        # 5. 状态价值与局得分变化辅助头
        self.v_head = nn.Sequential(
            nn.Linear(seat_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        self.aux_score_head = nn.Sequential(
            nn.Linear(seat_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def _encode_core(
        self,
        self_planes: torch.Tensor,
        action_feats: torch.Tensor,
        legal_mask: torch.Tensor,
        opp_river_tiles: torch.Tensor,
        opp_river_meta: torch.Tensor,
        opp_tile_planes: torch.Tensor,
        opp_global_feats: torch.Tensor,
        table_global_feats: torch.Tensor,
        oracle_delta: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, ...]:
        b = self_planes.size(0)

        # 1) 编码三家对手（reshape 为 B*3 直接复用 V2 编码器）
        n_opp = b * OPP_COUNT
        t_logit_flat, w_logits_flat, r_ctx_flat, z_ctx_flat = self.opp_encoder(
            opp_river_tiles.reshape(n_opp, 24),
            opp_river_meta.reshape(n_opp, 24, 4),
            opp_tile_planes.reshape(n_opp, 12, 34),
            opp_global_feats.reshape(n_opp, 16),
        )
        aux_tenpai = t_logit_flat.view(b, OPP_COUNT)
        aux_wait = w_logits_flat.view(b, OPP_COUNT, TILE_TYPES)

        opp_tok_in = torch.cat(
            [
                r_ctx_flat.view(b, OPP_COUNT, -1),
                z_ctx_flat.view(b, OPP_COUNT, -1),
                opp_global_feats,
                torch.sigmoid(aux_tenpai).unsqueeze(-1),
            ],
            dim=-1,
        )
        opp_tokens = self.opp_token_proj(opp_tok_in)  # (B, 3, seat_dim)

        # 2) 编码自家手牌与桌级场况
        self_tile_feat, self_ctx = self.self_encoder(self_planes)  # (B, 256, 34), (B, 256)
        global_ctx, film_gamma, film_beta = self.global_encoder(table_global_feats)

        # 3) 4 座位跨座融合 + FiLM 场况调制
        seat_tokens = torch.cat([self_ctx.unsqueeze(1), opp_tokens], dim=1)  # (B, 4, seat_dim)
        seat_tokens = seat_tokens * film_gamma.unsqueeze(1) + film_beta.unsqueeze(1) + self.seat_pos_emb
        if oracle_delta is not None:
            seat_tokens = seat_tokens + oracle_delta
        fused_seats = self.cross_seat_norm(self.cross_seat_tf(seat_tokens))

        self_fused = fused_seats[:, 0, :]
        opp_mean = fused_seats[:, 1:, :].mean(dim=1)
        fused_ctx = self.fused_proj(torch.cat([self_fused, opp_mean, global_ctx], dim=-1))  # (B, seat_dim)

        # 4) 37 维动作打分特征
        # self_tile_feat: (B, 256, 34) -> transpose (B, 34, 256) -> gather -> (B, 37, 256)
        tile_feat_37 = self_tile_feat.transpose(1, 2)[:, self.action_to_tile_idx, :]
        tile_feat_37 = F.gelu(self.action_tile_proj(tile_feat_37))  # (B, 37, 128)

        # 将三家预测的放铳概率 (tenpai * wait) 按 37 维动作索引提供给动作头（显式攻守桥接）
        opp_deal_in_34 = torch.sigmoid(aux_tenpai).unsqueeze(-1) * torch.sigmoid(aux_wait)  # (B, 3, 34)
        opp_risk_37 = opp_deal_in_34.transpose(1, 2)[:, self.action_to_tile_idx, :]  # (B, 37, 3)

        ctx_37 = F.gelu(self.action_ctx_proj(fused_ctx)).unsqueeze(1).expand(-1, ACTION_DIM, -1)
        aid_37 = self.action_id_emb.expand(b, -1, -1)

        act_h = self.action_trunk(
            torch.cat([tile_feat_37, ctx_37, aid_37, action_feats, opp_risk_37], dim=-1)
        )

        raw_policy = self.policy_head(act_h).squeeze(-1)  # (B, 37)
        legal_bool = legal_mask > 0.5
        policy_logits = torch.where(legal_bool, raw_policy, torch.full_like(raw_policy, MASK_FILL_VALUE))

        q1 = self.q1_head(act_h).squeeze(-1)
        q2 = self.q2_head(act_h).squeeze(-1)
        v = self.v_head(fused_ctx)
        aux_score = self.aux_score_head(fused_ctx)

        return policy_logits, q1, q2, v, aux_tenpai, aux_wait, aux_score

    def forward(
        self,
        self_planes: torch.Tensor,         # (B, 9, 34)
        action_feats: torch.Tensor,        # (B, 37, 6)
        legal_mask: torch.Tensor,          # (B, 37)
        opp_river_tiles: torch.Tensor,     # (B, 3, 24)
        opp_river_meta: torch.Tensor,      # (B, 3, 24, 4)
        opp_tile_planes: torch.Tensor,     # (B, 3, 12, 34)
        opp_global_feats: torch.Tensor,    # (B, 3, 16)
        table_global_feats: torch.Tensor,  # (B, 25)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._encode_core(
            self_planes=self_planes,
            action_feats=action_feats,
            legal_mask=legal_mask,
            opp_river_tiles=opp_river_tiles,
            opp_river_meta=opp_river_meta,
            opp_tile_planes=opp_tile_planes,
            opp_global_feats=opp_global_feats,
            table_global_feats=table_global_feats,
            oracle_delta=None,
        )


# ================= 4. 可选独立 Oracle Teacher（供后续 1A/1B 蒸馏） =================
class RiichiDecisionTeacherV3(RiichiDecisionNetV3):
    """
    独立上帝视角 Teacher：在跨座位融合前注入三家对手当前手牌 oracle_feats (B, 3, 37)。
    Student 架构不继承此类，导出 ONNX 始终仅导出纯静态 RiichiDecisionNetV3。
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.oracle_encoder = nn.Sequential(
            nn.Linear(ORACLE_DIM, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, self.seat_dim),
            nn.LayerNorm(self.seat_dim),
            nn.GELU(),
        )

    def forward(
        self,
        self_planes: torch.Tensor,
        action_feats: torch.Tensor,
        legal_mask: torch.Tensor,
        opp_river_tiles: torch.Tensor,
        opp_river_meta: torch.Tensor,
        opp_tile_planes: torch.Tensor,
        opp_global_feats: torch.Tensor,
        table_global_feats: torch.Tensor,
        oracle_feats: Optional[torch.Tensor] = None,  # (B, 3, 37)
    ):
        oracle_delta = None
        if oracle_feats is not None:
            opp_oracle = self.oracle_encoder(oracle_feats.float() / 4.0)  # (B, 3, seat_dim)
            zeros_self = torch.zeros(
                (opp_oracle.size(0), 1, self.seat_dim),
                dtype=opp_oracle.dtype,
                device=opp_oracle.device,
            )
            oracle_delta = torch.cat([zeros_self, opp_oracle], dim=1)  # (B, 4, seat_dim)

        return self._encode_core(
            self_planes=self_planes,
            action_feats=action_feats,
            legal_mask=legal_mask,
            opp_river_tiles=opp_river_tiles,
            opp_river_meta=opp_river_meta,
            opp_tile_planes=opp_tile_planes,
            opp_global_feats=opp_global_feats,
            table_global_feats=table_global_feats,
            oracle_delta=oracle_delta,
        )


# ================= 5. V2 热加载与冻结/解冻工具 =================
def load_v2_encoder_weights(
    model: RiichiDecisionNetV3,
    ckpt_or_state: Union[str, Path, Dict[str, torch.Tensor]],
    strict: bool = True,
) -> Dict[str, list]:
    """
    将 V2 checkpoint（best_river_reader_static_v2.pt 或 state_dict）热加载到 model.opp_encoder。
    """
    if isinstance(ckpt_or_state, (str, Path)):
        raw = torch.load(str(ckpt_or_state), map_location="cpu")
        state_dict = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
    else:
        state_dict = ckpt_or_state

    incompatible = model.opp_encoder.load_state_dict(state_dict, strict=strict)
    return {
        "missing_keys": list(incompatible.missing_keys),
        "unexpected_keys": list(incompatible.unexpected_keys),
    }


def freeze_opp_encoder(model: RiichiDecisionNetV3, freeze: bool = True) -> None:
    """冻结或解冻 V2 读河编码器权重。"""
    for p in model.opp_encoder.parameters():
        p.requires_grad = not freeze


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
