"""
V3 牌谱提取管线单元测试（基于真实 2026 样本 tests/fixtures/sample_game.mjai.json）：
- 决策数与已立直强制摸切跳过逻辑
- 动作映射合法性（100% 合法，含赤 5）
- 轨迹字段（actor / kyoku_idx / step_idx / is_kyoku_last）完整性
- 精确 kyoku_delta 结算（核对立直棒与相邻 start_kyoku.scores 差值）
- crc32 8:1:1 半庄切分一致性与防泄漏
- 分片 .npz 写入与读回校验
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
HUD_DIR = REPO_ROOT / "riichi_tactical_hud"
TRAIN_DIR = REPO_ROOT / "training"
for _p in (HUD_DIR, TRAIN_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from extract_v3_shards import (
    SHARD_FIELDS,
    ShardWriterV3,
    parse_single_game_v3,
    split_for_game,
    write_meta_v3,
)

FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "sample_game.mjai.json"


def test_parse_real_sample_game_v3():
    assert FIXTURE_PATH.exists(), f"Missing fixture: {FIXTURE_PATH}"
    raw = FIXTURE_PATH.read_bytes()
    split_name, samples = parse_single_game_v3(FIXTURE_PATH.name, raw)

    assert split_name == split_for_game(FIXTURE_PATH.name)
    assert split_name in ("train", "val", "test")

    # 统计原始 dahai 数（755），扣除已立直后的强制摸切后应显著小于 755 且 > 500
    events = [json.loads(line) for line in raw.splitlines() if line]
    total_dahai = sum(1 for e in events if e.get("type") == "dahai")
    assert total_dahai == 755
    assert 500 < len(samples) < total_dahai

    # 校验每条样本合法性、Oracle 与轨迹字段
    actors_seen = set()
    prev_step = {0: -1, 1: -1, 2: -1, 3: -1}
    for rec in samples:
        act_id = int(rec["expert_action"])
        assert 0 <= act_id < 37
        assert rec["legal_mask"][act_id] == 1, f"Illegal expert action {act_id}"
        assert rec["oracle_feats"].shape == (3, 37)
        assert rec["y_opp_tenpai"].shape == (3,)
        assert rec["y_opp_waits"].shape == (3, 34)

        actor = int(rec["actor"])
        actors_seen.add(actor)
        step = int(rec["step_idx"])
        assert step == prev_step[actor] + 1
        prev_step[actor] = step

    # 四家均应作为 self 视角保留
    assert actors_seen == {0, 1, 2, 3}

    # 校验第 0 局（东1）精确 kyoku_delta：起始 [25000]*4 -> 第 1 局起始 [24000, 23500, 24500, 28000]
    k0_samples = [r for r in samples if int(r["kyoku_idx"]) == 0]
    assert len(k0_samples) > 0
    expected_k0_delta = np.array([-1000.0, -1500.0, -500.0, 3000.0], dtype=np.float32)
    assert np.allclose(k0_samples[0]["kyoku_delta"], expected_k0_delta)
    for r in k0_samples:
        assert float(r["kyoku_delta_self"]) == float(expected_k0_delta[int(r["actor"])])

    # 校验每局每个有决策的 actor 恰好有 1 个 is_kyoku_last == 1
    kyoku_actor_last_cnt = {}
    for r in samples:
        key = (int(r["kyoku_idx"]), int(r["actor"]))
        kyoku_actor_last_cnt[key] = kyoku_actor_last_cnt.get(key, 0) + int(r["is_kyoku_last"])
    assert all(v == 1 for v in kyoku_actor_last_cnt.values())

    # 校验最终顺位与终局分数（最后一局起始 [20000, 23100, 38100, 18800]，actor 0 荣和 actor 1 8000 -> [28000, 15100, 38100, 18800]）
    expected_final = np.array([28000.0, 15100.0, 38100.0, 18800.0], dtype=np.float32)
    expected_ranks = np.array([1, 3, 0, 2], dtype=np.uint8)  # 1位=actor2(38100), 2位=actor0(28000), 3位=actor3(18800), 4位=actor1(15100)
    assert np.allclose(samples[0]["final_scores"], expected_final)
    assert np.array_equal(samples[0]["final_rank"], expected_ranks)


def test_split_determinism_and_shard_roundtrip(tmp_path: Path):
    # 验证 8:1:1 半庄切分确定性
    counts = {"train": 0, "val": 0, "test": 0}
    for i in range(1000):
        name = f"2026010100gm-00a9-0000-{i:08x}.mjai.json.zst"
        sp = split_for_game(name)
        assert sp == split_for_game(name)
        counts[sp] += 1
    assert 750 <= counts["train"] <= 850
    assert 70 <= counts["val"] <= 130
    assert 70 <= counts["test"] <= 130

    # 分片写入与读回校验
    raw = FIXTURE_PATH.read_bytes()
    sp, samples = parse_single_game_v3(FIXTURE_PATH.name, raw)
    writer = ShardWriterV3(sp, tmp_path, shard_size=200)
    writer.add_many(samples)
    writer.flush_all()

    npz_files = sorted(tmp_path.glob(f"{sp}_*.npz"))
    assert len(npz_files) == (len(samples) + 199) // 200

    total_read = 0
    for f in npz_files:
        with np.load(f) as d:
            for k in SHARD_FIELDS:
                assert k in d.files
            total_read += len(d["expert_action"])
    assert total_read == len(samples)

    meta = write_meta_v3(
        tmp_path,
        {"shard_idx": {sp: writer.shard_idx}, "totals": {sp: writer.total_saved}},
        shard_size=200,
        sample_percent=100,
        games_processed=1,
    )
    assert meta["total_samples"] == len(samples)
    assert (tmp_path / "meta_v3.json").exists()
