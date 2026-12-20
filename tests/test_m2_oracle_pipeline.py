"""M2-Wave1: 多源去重、init-from重置、Cosine、Oracle 1A/1B 蒸馏与导出烟测。"""
import argparse
import json
import sqlite3
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
HUD_DIR = REPO_ROOT / "riichi_tactical_hud"
TRAIN_DIR = REPO_ROOT / "training"
for _p in (HUD_DIR, TRAIN_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dedup_index import (  # noqa: E402
    DedupIndex,
    canonical_game_id,
    inspect_mjai_game,
    select_hf_target_tars,
)
from extract_v3_shards import (  # noqa: E402
    ShardWriterV3,
    build_argparser as build_extract_parser,
    parse_single_game_v3,
    run_extraction,
)
from model_v3 import RiichiDecisionNetV3, RiichiDecisionTeacherV3  # noqa: E402
from train_v3_stage1 import (  # noqa: E402
    _scheduled_lrs,
    build_argparser as build_train_parser,
    masked_policy_kl,
    train_stage1,
)
from validate_m2_dataset import validate_dataset  # noqa: E402

FIXTURE = REPO_ROOT / "tests" / "fixtures" / "sample_game.mjai.json"


def _mini_events():
    return [
        {"type": "start_game", "names": ["a", "b", "c", "d"], "kyoku_first": 0, "aka_flag": True},
        {
            "type": "start_kyoku", "bakaze": "E", "kyoku": 1, "honba": 0, "oya": 0,
            "scores": [25000] * 4,
            "tehais": [[f"{i + 1}m" for i in range(13)] for _ in range(4)],
            "dora_marker": "1m",
        },
        *[{"type": "dahai", "actor": i % 4, "pai": "1m", "tsumogiri": False} for i in range(5)],
        {"type": "end_game"},
    ]


def test_inspect_rejects_non_four_player_and_tonpuu_and_missing_end():
    raw = "\n".join(json.dumps(e) for e in _mini_events()).encode()
    ok = inspect_mjai_game("majsoul-throne-2026/260101_x.mjai.json", raw)
    assert ok["valid"] is True
    # 指纹不含玩家名/文件名，改名字不变；改首局前5切牌会变。
    p = _mini_events(); p[0]["names"] = ["w", "x", "y", "z"]
    raw2 = "\n".join(json.dumps(e) for e in p).encode()
    assert inspect_mjai_game("other-name.mjai.json", raw2)["content_sha256"] == ok["content_sha256"]
    p[2]["pai"] = "2m"
    assert inspect_mjai_game("x.mjai.json", "\n".join(json.dumps(e) for e in p).encode())["content_sha256"] != ok["content_sha256"]

    p = _mini_events(); p[0]["names"] = ["a", "b", "c"]
    assert inspect_mjai_game("x.json", "\n".join(json.dumps(e) for e in p).encode())["reason"] == "not_four_player"
    p = _mini_events(); p[0]["kyoku_first"] = 4
    assert inspect_mjai_game("x.json", "\n".join(json.dumps(e) for e in p).encode())["reason"] == "not_hanchan"
    p = _mini_events()[:-1]
    assert inspect_mjai_game("x.json", "\n".join(json.dumps(e) for e in p).encode())["reason"] == "missing_end_game"
    assert inspect_mjai_game("bad.json", b"\x00not-json")["reason"] == "decode_or_json_error"


def test_inspect_real_tenhou_and_majsoul_source_rules(tmp_path):
    info = inspect_mjai_game(FIXTURE.name, FIXTURE.read_bytes())
    assert info["valid"] and info["num_kyoku"] == 14
    sp, samples = parse_single_game_v3(FIXTURE.name, FIXTURE.read_bytes())
    assert sp == "train" and len(samples) == 695
    assert samples[0]["source_id"].dtype == np.uint8
    assert samples[0]["source_id"] == 0
    _, ms = parse_single_game_v3("majsoul-throne-2026/260101_x.mjai.json", FIXTURE.read_bytes(), source_id=1)
    assert ms and ms[0]["source_id"] == 1
    assert canonical_game_id("majsoul", "a/b/260101_x.mjai.json.zst") == "majsoul:260101_x"


def test_hf_target_tar_filter_keeps_only_throne_houou_latest_years():
    files = [
        "tenhou-houou-2023.tar", "tenhou-houou-2024.tar", "tenhou-houou-2025.tar", "tenhou-houou-2026.tar",
        "majsoul-jade-2025.tar", "majsoul-throne-2023.tar", "majsoul-throne-2024.tar",
        "majsoul-throne-2025.tar", "majsoul-throne-2026.tar", "tenhou-original-xml.tar.zst", "README.md",
    ]
    selected = select_hf_target_tars(files, ["tenhou", "majsoul"], ["houou", "throne"], ["2024", "2025", "2026"])
    assert selected == [
        "tenhou-houou-2026.tar", "majsoul-throne-2026.tar",
        "tenhou-houou-2025.tar", "majsoul-throne-2025.tar",
        "tenhou-houou-2024.tar", "majsoul-throne-2024.tar",
    ]
    assert all("jade" not in x for x in selected)


def test_dedup_index_blocks_id_and_content_duplicates(tmp_path):
    db = DedupIndex(tmp_path / "dedup.sqlite")
    try:
        assert db.add_pending("majsoul:u1", "h" * 64, "majsoul", "2026", "train", "ms_")
        db.set_num_samples("majsoul:u1", 123)
        assert db.canonical_seen("majsoul:u1")
        assert db.content_seen("h" * 64)
        assert db.add_pending("majsoul:u2", "h" * 64, "majsoul", "2026", "train") is False
        assert db.counts() == {"majsoul": {"games": 1, "samples": 123}}
    finally:
        db.close()


def test_extract_multisource_dedup_and_shard_prefix(tmp_path):
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    raw = FIXTURE.read_bytes()
    (in_dir / "majsoul-throne-a.mjai.json").write_bytes(raw)
    (in_dir / "majsoul-throne-b.mjai.json").write_bytes(raw)  # 不同id，相同内容指纹
    out = tmp_path / "out"
    args = build_extract_parser().parse_args([
        "--out-dir", str(out), "--input-dir", str(in_dir), "--default-source", "majsoul",
        "--shard-size", "200", "--shard-prefix", "ms_", "--reset",
    ])
    meta = run_extraction(args)
    assert meta["games_processed"] == 1
    assert meta["total_samples"] == 695
    assert meta["sources"] == ["majsoul"]
    assert meta["dedup_counts"] == {"majsoul": {"games": 1, "samples": 695}}
    shards = sorted(out.glob("train_ms_*.npz"))
    assert len(shards) == 4 and not list(out.glob("train_000*.npz"))
    with np.load(shards[0]) as d:
        assert d["source_id"].dtype == np.uint8 and np.all(d["source_id"] == 1)
        assert d["oracle_feats"].shape[1:] == (3, 37)
    con = sqlite3.connect(out / "dedup_index.sqlite")
    row = con.execute("SELECT source,split,num_samples,shard_prefix FROM games").fetchone()
    con.close()
    assert row == ("majsoul", "train", 695, "ms_")
    audit = validate_dataset(out)
    assert audit["valid"] is True
    assert audit["bad_expert_actions"] == 0
    assert audit["counts_by_split_source"] == {"train/majsoul": 695}
    assert all(v == 0 for v in audit["game_hash_intersections"].values())


def test_masked_kl_is_finite_zero_on_match_and_ignores_illegal():
    torch.manual_seed(0)
    logits = torch.randn(3, 37, requires_grad=True)
    mask = torch.zeros(3, 37)
    for i in range(3):
        mask[i, i * 7:(i + 1) * 7] = 1.0
    teacher = logits.detach().clone()
    loss = masked_policy_kl(logits, teacher, mask, temperature=2.0)
    assert float(loss.detach()) == pytest.approx(0.0, abs=1e-7)
    teacher2 = teacher.clone()
    teacher2[~mask.bool()] += 1e4  # 非法位无论多大都不应影响合法动作KL
    loss2 = masked_policy_kl(logits, teacher2, mask, temperature=2.0)
    assert float(loss2.detach()) == pytest.approx(0.0, abs=1e-6)
    loss2.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    # 标准逐样本尺度：动作维求和后按 batch 平均，再乘 T^2（不是按合法动作总数平均）。
    student = torch.tensor([[1.0, 0.5, 0.2, 0.0], [0.1, 0.3, 0.7, 0.2]], requires_grad=True)
    teacher_alt = torch.tensor([[0.2, 0.9, 0.1, 0.3], [0.4, 0.2, 0.1, 0.8]])
    mask2 = torch.tensor([[1, 1, 1, 0], [1, 0, 1, 0]], dtype=torch.float32)
    got = masked_policy_kl(student, teacher_alt, mask2, temperature=2.0)
    logps = torch.log_softmax(student.float() / 2.0, dim=-1)
    logpt = torch.log_softmax(teacher_alt.float() / 2.0, dim=-1)
    ref_each = ((logpt.exp() * (logpt - logps)) * mask2).sum(dim=-1).mean() * 4.0
    assert float(got.detach()) == pytest.approx(float(ref_each), rel=1e-6, abs=1e-7)


def test_cosine_warmup_then_decay_to_floor():
    base = [1e-3, 5e-5]
    warm = _scheduled_lrs(base, 1, 100, 10, 0.05)
    assert warm[0] == pytest.approx(base[0] * 0.1)
    peak = _scheduled_lrs(base, 10, 100, 10, 0.05)
    assert peak[0] == pytest.approx(base[0])
    end = _scheduled_lrs(base, 100, 100, 10, 0.05)
    assert end[0] == pytest.approx(base[0] * 0.05)
    assert warm[1] / base[1] == pytest.approx(warm[0] / base[0])


@lru_cache(maxsize=1)
def _fixture_samples():
    return parse_single_game_v3(FIXTURE.name, FIXTURE.read_bytes())[1]


def _write_fixture_train_shard(tmp_path, n):
    data_dir = tmp_path / "shards"
    data_dir.mkdir(exist_ok=True)
    w = ShardWriterV3("train", data_dir, shard_size=100000)
    w.add_many(_fixture_samples()[:n])
    w.flush_all()
    return data_dir


def test_init_from_resets_step_and_best_and_cosine_applies(tmp_path):
    data_dir = _write_fixture_train_shard(tmp_path, 32)
    p = build_train_parser()
    base_dir = tmp_path / "base"
    a1 = p.parse_args([
        "--data-dir", str(data_dir), "--ckpt-dir", str(base_dir), "--epochs", "1",
        "--batch-size", "16", "--grad-accum", "1", "--cpu", "--skip-test", "--max-steps", "2",
    ])
    base = train_stage1(a1)
    assert base["global_step"] == 2 and base["mode"] == "student"
    src = base_dir / "best_v3_stage1.pt"

    new_dir = tmp_path / "new"
    a2 = p.parse_args([
        "--data-dir", str(data_dir), "--ckpt-dir", str(new_dir), "--epochs", "1",
        "--batch-size", "16", "--grad-accum", "1", "--cpu", "--skip-test",
        "--max-steps", "1", "--init-from", str(src), "--scheduler", "cosine",
        "--total-train-steps", "4", "--warmup-ratio", "0", "--min-lr-ratio", "0.1",
    ])
    new = train_stage1(a2)
    assert new["global_step"] == 1
    assert new["init_from"] == str(src)
    assert new["scheduler"] == "cosine" and new["mode"] == "student"
    assert new["final_lrs"][0] < a2.lr
    assert abs(new["best_val_loss"] - new["history"][0]["val"]["loss"]) < 1e-8


def test_teacher_distill_smoke_export_is_static_only(tmp_path):
    data_dir = _write_fixture_train_shard(tmp_path, 32)
    p = build_train_parser()
    teacher_dir = tmp_path / "teacher"
    student_init = tmp_path / "student_init.pt"
    torch.save({"model": RiichiDecisionNetV3().state_dict()}, student_init)
    at = p.parse_args([
        "--data-dir", str(data_dir), "--ckpt-dir", str(teacher_dir), "--mode", "teacher",
        "--init-from", str(student_init),
        "--epochs", "1", "--batch-size", "16", "--grad-accum", "1", "--cpu",
        "--skip-test", "--max-steps", "1",
    ])
    ts = train_stage1(at)
    tpath = teacher_dir / "teacher_v3_stage1.pt"
    assert ts["mode"] == "teacher" and tpath.exists() and ts["init_from"] == str(student_init)
    tck = torch.load(tpath, map_location="cpu")
    assert any(k.startswith("oracle_encoder.") for k in tck["model"])
    assert np.isfinite(ts["best_val_loss"])

    distill_dir = tmp_path / "distill"
    ad = p.parse_args([
        "--data-dir", str(data_dir), "--ckpt-dir", str(distill_dir), "--mode", "distill",
        "--teacher-ckpt", str(tpath), "--init-from", str(tpath),
        "--epochs", "1", "--batch-size", "16", "--grad-accum", "1", "--cpu",
        "--skip-test", "--max-steps", "1", "--kl-temp", "2.0", "--w-kl", "0.4",
    ])
    ds = train_stage1(ad)
    assert ds["mode"] == "distill" and ds["global_step"] == 1
    assert ds["init_from"] == str(tpath) and ds["kl_temp"] == 2.0 and ds["w_kl"] == 0.4
    assert np.isfinite(ds["best_val_loss"]) and np.isfinite(ds["history"][0]["val"]["loss"])
    ck = torch.load(distill_dir / "best_v3_stage1.pt", map_location="cpu")
    assert not any(k.startswith("oracle_encoder.") for k in ck["model"])

    from export_v3_onnx import export_student_onnx

    model = RiichiDecisionNetV3()
    model.load_state_dict(ck["model"])
    out = tmp_path / "distilled_student.onnx"
    report = export_student_onnx(model, out, opset=17, verify=False)
    assert out.exists() and report["size_mb"] > 10.0
    import onnx

    proto = onnx.load(str(out))
    assert "oracle_feats" not in [i.name for i in proto.graph.input]
    assert len(proto.graph.input) == 8 and len(proto.graph.output) == 7
