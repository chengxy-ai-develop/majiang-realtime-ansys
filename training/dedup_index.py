"""M2 多源牌谱：来源/年份识别、合法性校验、内容指纹与 SQLite 去重索引。"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import re
import sqlite3
import zstandard as zstd
from pathlib import Path

SOURCE_IDS = {"tenhou": 0, "majsoul": 1}
ID_TO_SOURCE = {v: k for k, v in SOURCE_IDS.items()}


def source_from_name(game_name: str, default: str = "tenhou") -> str:
    low = str(game_name).replace("\\", "/").lower()
    if "majsoul" in low:
        return "majsoul"
    if "tenhou" in low:
        return "tenhou"
    return default


def canonical_game_id(source: str, game_name: str) -> str:
    base = Path(str(game_name).replace("\\", "/")).name
    for suffix in (
        ".mjai.json.zst",
        ".mjai.json.gz",
        ".mjai.json",
        ".jsonl.zst",
        ".jsonl",
        ".mjson",
        ".json",
    ):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    return f"{source}:{base}"


def _decompress_fresh(game_name: str, raw: bytes) -> bytes:
    if game_name.endswith(".zst"):
        with zstd.ZstdDecompressor().stream_reader(io.BytesIO(raw)) as reader:
            return reader.read()
    if game_name.endswith(".gz"):
        return gzip.decompress(raw)
    return raw


def inspect_mjai_game(game_name: str, raw: bytes) -> dict:
    """只接受完整4人半庄，并返回内容指纹。

    内容指纹 = sha256(首局 start_kyoku 的关键信息 + 首局前5次 dahai)。
    不含玩家名/文件名，用于识别跨目录、跨归档重复；撞到不同后续牌谱的概率可忽略。
    """
    result = {
        "valid": False,
        "reason": "",
        "content_sha256": None,
        "events": 0,
        "num_kyoku": 0,
        "potentially_hanchan": False,
    }
    try:
        text = _decompress_fresh(game_name, raw)
        lines = [ln for ln in text.splitlines() if ln.strip()]
        events = [json.loads(ln) for ln in lines]
    except Exception:
        result["reason"] = "decode_or_json_error"
        return result
    result["events"] = len(events)
    if not events or events[0].get("type") != "start_game":
        result["reason"] = "missing_start_game"
        return result
    if events[-1].get("type") != "end_game":
        result["reason"] = "missing_end_game"
        return result
    start = events[0]
    if len(start.get("names", [])) != 4:
        result["reason"] = "not_four_player"
        return result
    if int(start.get("kyoku_first", 0)) != 0:
        result["reason"] = "not_hanchan"
        return result
    starts = [e for e in events if e.get("type") == "start_kyoku"]
    asides = [e for e in starts if len(e.get("tehais", [])) != 4]
    if not starts or asides:
        result["reason"] = "bad_start_kyoku"
        return result
    result["num_kyoku"] = len(starts)
    result["potentially_hanchan"] = True

    # 只取首局开局与首局前5个切牌，生成与来源/玩家名无关的内容指纹。
    first = starts[0]
    start_keys = ("bakaze", "kyoku", "honba", "oya", "scores", "tehais", "dora_marker")
    fingerprint = {
        "start_kyoku": {k: first.get(k) for k in start_keys},
        "first_dahai": [],
    }
    for ev in events:
        if ev.get("type") == "dahai":
            fingerprint["first_dahai"].append(
                [ev.get("actor"), ev.get("pai"), bool(ev.get("tsumogiri"))]
            )
            if len(fingerprint["first_dahai"]) >= 5:
                break
    if len(fingerprint["first_dahai"]) < 5:
        result["reason"] = "too_short_for_hanchan"
        return result
    payload = json.dumps(
        fingerprint, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    result["content_sha256"] = hashlib.sha256(payload).hexdigest()
    result["valid"] = True
    result["reason"] = "ok"
    return result


def tar_year(tar_name: str) -> str:
    m = re.search(r"(?<!\d)(20\d{2})(?!\d)", Path(str(tar_name)).name)
    return m.group(1) if m else ""


def select_hf_target_tars(
    all_files, sources, rooms, years, newest_first: bool = True
) -> list:
    wanted_sources = {s.strip().lower() for s in sources if s.strip()}
    wanted_rooms = {r.strip().lower() for r in rooms if r.strip()}
    wanted_years = {str(y).strip() for y in years if str(y).strip()}
    selected = []
    for f in all_files:
        if not str(f).endswith(".tar"):
            continue
        name = Path(f).name.lower()
        m = re.fullmatch(r"(tenhou-houou|majsoul-(?:jade|throne))-(20\d{2})\.tar", name)
        if not m:
            continue
        prefix, year = m.groups()
        if year not in wanted_years:
            continue
        if prefix.startswith("tenhou"):
            source, room = "tenhou", "houou"
        else:
            source, room = "majsoul", prefix.split("-", 1)[1]
        if source in wanted_sources and room in wanted_rooms:
            selected.append(f)
    selected.sort(key=lambda x: (tar_year(x), x), reverse=newest_first)
    return selected


class DedupIndex:
    """单进程 SQLite 索引；worker 只解析，不并发写库。"""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS games (
                canonical_id TEXT PRIMARY KEY,
                content_sha256 TEXT NOT NULL UNIQUE,
                source TEXT NOT NULL,
                year TEXT,
                split TEXT NOT NULL,
                num_samples INTEGER NOT NULL DEFAULT 0,
                shard_prefix TEXT NOT NULL DEFAULT ''
            )
            """
        )
        self.conn.commit()

    def canonical_seen(self, canonical_id: str) -> bool:
        cur = self.conn.execute(
            "SELECT 1 FROM games WHERE canonical_id=? LIMIT 1", (canonical_id,)
        )
        return cur.fetchone() is not None

    def content_seen(self, content_sha256: str) -> bool:
        cur = self.conn.execute(
            "SELECT 1 FROM games WHERE content_sha256=? LIMIT 1", (content_sha256,)
        )
        return cur.fetchone() is not None

    def add_pending(
        self,
        canonical_id: str,
        content_sha256: str,
        source: str,
        year: str,
        split: str,
        shard_prefix: str = "",
    ) -> bool:
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO games "
            "(canonical_id,content_sha256,source,year,split,num_samples,shard_prefix) "
            "VALUES (?,?,?,?,?,0,?)",
            (canonical_id, content_sha256, source, year, split, shard_prefix),
        )
        return cur.rowcount > 0

    def set_num_samples(self, canonical_id: str, num_samples: int):
        self.conn.execute(
            "UPDATE games SET num_samples=? WHERE canonical_id=?",
            (int(num_samples), canonical_id),
        )

    def commit(self):
        self.conn.commit()

    def counts(self) -> dict:
        rows = self.conn.execute(
            "SELECT source, COUNT(*), COALESCE(SUM(num_samples),0) "
            "FROM games GROUP BY source ORDER BY source"
        ).fetchall()
        return {r[0]: {"games": int(r[1]), "samples": int(r[2])} for r in rows}

    def close(self):
        self.conn.commit()
        self.conn.close()
