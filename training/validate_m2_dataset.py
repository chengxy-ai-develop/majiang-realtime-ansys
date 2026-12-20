"""校验 V3/M2 分片目录：来源、split、总数、动作合法性与game_hash防泄漏。"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

import numpy as np

SHARD_RE = re.compile(r"^(train|val|test)_(.*)\.npz$")
EXPECTED_SOURCES = {0: "tenhou", 1: "majsoul"}


def validate_dataset(data_dir: Path) -> dict:
    data_dir = Path(data_dir)
    errors = []
    warnings = []
    meta_path = data_dir / "meta_v3.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    if not meta:
        warnings.append("meta_v3.json missing")
    counts = defaultdict(int)
    shard_counts = defaultdict(int)
    unique_games = defaultdict(set)
    sources_by_split = defaultdict(set)
    missing_source_id = []
    bad_expert = 0
    checked = 0
    expected_shape_errors = 0

    shard_files = []
    for p in sorted(data_dir.glob("*.npz")):
        m = SHARD_RE.match(p.name)
        if not m:
            warnings.append(f"unclassified npz: {p.name}")
            continue
        split, prefix = m.groups()
        shard_files.append((p, split, prefix))
        with np.load(p) as arr:
            n = int(arr["expert_action"].shape[0])
            if "source_id" in arr.files:
                sids = arr["source_id"].astype(np.uint8)
            elif "ms_" in prefix:
                sids = np.full(n, 1, dtype=np.uint8)
                missing_source_id.append(p.name)
            else:
                sids = np.zeros(n, dtype=np.uint8)
            for sid in np.unique(sids):
                counts[(split, int(sid))] += int((sids == sid).sum())
                shard_counts[(split, int(sid))] += 1
                sources_by_split[split].add(int(sid))
            if "ms_" in prefix and not np.all(sids == 1):
                errors.append(f"{p.name}: ms_ shard contains non-majsoul source_id")
            if "ms_" not in prefix and not np.all(sids == 0):
                errors.append(f"{p.name}: unprefixed shard contains non-tenhou source_id")
            ea = arr["expert_action"].astype(np.int64)
            lm = arr["legal_mask"]
            if lm.ndim != 2 or lm.shape[1] != 37 or lm.shape[0] != n:
                errors.append(f"{p.name}: legal_mask shape {lm.shape}")
            else:
                bad = int((lm[np.arange(n), ea] < 0.5).sum())
                bad_expert += bad
                checked += n
            if arr["self_planes"].shape[1:] != (9, 34):
                expected_shape_errors += 1
            unique_games[split].update(int(x) for x in np.unique(arr["game_hash"]))

    actual_totals = {sp: sum(v for (s, _), v in counts.items() if s == sp) for sp in ("train", "val", "test")}
    actual_sources = {
        src: {
            "split_counts": {sp: counts.get((sp, sid), 0) for sp in ("train", "val", "test")},
            "shard_counts": {sp: shard_counts.get((sp, sid), 0) for sp in ("train", "val", "test")},
            "games": len(set().union(*(unique_games[sp] for sp in unique_games))) if len(sources_by_split) <= 1 else None,
        }
        for sid, src in EXPECTED_SOURCES.items()
    }
    # 混源目录：各 split 总唯一 game_hash，只用于泄漏检查，不用于归因 source。
    hash_intersections = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        inter = unique_games[a] & unique_games[b]
        hash_intersections[f"{a}_{b}"] = len(inter)
        if inter:
            errors.append(f"game_hash leak {a}/{b}: {len(inter)}")
    if bad_expert:
        errors.append(f"illegal expert actions: {bad_expert}")
    if missing_source_id:
        errors.append(f"ms_ shards missing source_id: {missing_source_id[:5]}")
    if meta:
        meta_totals = meta.get("sample_totals", {})
        mismatch = {sp: [meta_totals.get(sp), actual_totals[sp]] for sp in actual_totals if int(meta_totals.get(sp, -1)) != actual_totals[sp]}
        if mismatch:
            errors.append(f"meta.sample_totals mismatch: {mismatch}")
        if int(meta.get("total_samples", -1)) != sum(actual_totals.values()):
            errors.append("meta.total_samples mismatch")

    dedup = {}
    dbp = data_dir / "dedup_index.sqlite"
    if dbp.exists():
        con = sqlite3.connect(dbp)
        try:
            rows = con.execute("SELECT source,split,COUNT(*),COALESCE(SUM(num_samples),0) FROM games GROUP BY source,split").fetchall()
            dedup = {f"{s}/{sp}": {"games": int(n), "samples": int(samples)} for s, sp, n, samples in rows}
            zero = con.execute("SELECT canonical_id FROM games WHERE num_samples<=0 LIMIT 3").fetchall()
            if zero:
                warnings.append(f"dedup entries with zero samples: {zero}")
        finally:
            con.close()

    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "data_dir": str(data_dir),
        "npz_shards": len(shard_files),
        "sample_totals": actual_totals,
        "total_samples": sum(actual_totals.values()),
        "counts_by_split_source": {f"{sp}/{EXPECTED_SOURCES[sid]}": v for (sp, sid), v in sorted(counts.items())},
        "shards_checked_for_expert_action_legality": checked,
        "bad_expert_actions": bad_expert,
        "unique_game_hash_by_split": {k: len(v) for k, v in unique_games.items()},
        "game_hash_intersections": hash_intersections,
        "dedup_counts": dedup,
        "meta": {k: meta.get(k) for k in ("games_processed", "sources", "shard_prefix", "total_samples", "dedup_counts", "rejected_counts")},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out-json", default="")
    args = p.parse_args()
    report = validate_dataset(Path(args.data_dir))
    txt = json.dumps(report, indent=2, ensure_ascii=False)
    print(txt)
    if args.out_json:
        Path(args.out_json).write_text(txt, encoding="utf-8")
    raise SystemExit(0 if report["valid"] else 1)


if __name__ == "__main__":
    main()
