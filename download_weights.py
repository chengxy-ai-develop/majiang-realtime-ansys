"""Download the two ONNX weights this repo runs, without storing them in git.

Places each file where the apps already look:

  majsoul_tile_yolov8s_v3.onnx
    ./
    ./model/
    ./riichi_tactical_hud/
  river_reader_static_v2.onnx
    ./riichi_river_reader_ckpts/
    ./riichi_tactical_hud/

Sources (same file names):

  GitHub Release weights-v1
    https://github.com/chengxy-ai-develop/majiang-realtime-ansys
  Hugging Face model repo
    https://huggingface.co/chengxy-ai-develop/majiang-realtime-ansys

Usage:
  python download_weights.py              # try Hugging Face, then GitHub
  python download_weights.py --source hf
  python download_weights.py --source github
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TAG = "weights-v1"
GH_REPO = "chengxy-ai-develop/majiang-realtime-ansys"
HF_REPO = "chengxy-ai-develop/majiang-realtime-ansys"

# Unique download name -> extra copies (the first path is where the bytes land).
FILES = {
    "majsoul_tile_yolov8s_v3.onnx": [
        ROOT / "majsoul_tile_yolov8s_v3.onnx",
        ROOT / "model" / "majsoul_tile_yolov8s_v3.onnx",
        ROOT / "riichi_tactical_hud" / "majsoul_tile_yolov8s_v3.onnx",
    ],
    "river_reader_static_v2.onnx": [
        ROOT / "riichi_river_reader_ckpts" / "river_reader_static_v2.onnx",
        ROOT / "riichi_tactical_hud" / "river_reader_static_v2.onnx",
    ],
}


def _url(source: str, name: str) -> str:
    if source == "github":
        return f"https://github.com/{GH_REPO}/releases/download/{TAG}/{name}"
    if source == "hf":
        return f"https://huggingface.co/{HF_REPO}/resolve/main/{name}"
    raise ValueError(source)


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  GET {url}")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)


def _link_or_copy(src: Path, dest: Path) -> None:
    if dest.resolve() == src.resolve():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        dest.unlink()
    try:
        dest.hardlink_to(src)
    except OSError:
        shutil.copy2(src, dest)


def fetch(name: str, source: str) -> None:
    paths = FILES[name]
    primary = paths[0]
    order = ["hf", "github"] if source == "auto" else [source]
    errors: list[str] = []
    for item in order:
        url = _url(item, name)
        try:
            _download(url, primary)
            break
        except Exception as exc:  # noqa: BLE001 - report every source, then fail
            errors.append(f"{item}: {exc}")
            if primary.exists():
                primary.unlink()
    else:
        raise SystemExit(f"无法下载 {name}\n" + "\n".join(errors))
    for extra in paths[1:]:
        _link_or_copy(primary, extra)
        print(f"  -> {extra.relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="下载雀魂识图 ONNX 权重")
    parser.add_argument("--source", choices=["auto", "github", "hf"], default="auto")
    args = parser.parse_args()
    print(f"来源: {args.source}  标签: {TAG}")
    for name in FILES:
        print(name)
        fetch(name, args.source)
    print("完成。V3 与 HUD 可以直接启动。")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
