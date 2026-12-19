"""在 V3 分片的 test split 上计算 V2 读牌河同测试基线。

用途：V3 Stage 1 的读牌河头（aux_tenpai / aux_wait）必须与 V2 在同一
test 样本上比较，避免拿 smoke/全量 V2 报告的不同测试集数字对比。

实现与 `OppRiverEncoder` 的 V2 权重严格一致（`best_river_reader_static_v2.pt`），
只评估 `tenpai_auc_all`、`wait_top3_hit_rate`、`wait_top5_hit_rate`；不涉及策略头。

示例（Colab，15k formal）：
    python training/eval_v2_baseline_v3test.py \
      --v2-ckpt /content/best_river_reader_static_v2.pt \
      --data-dir /content/shards_v3_formal15k \
      --split test --batch-size 2048 \
      --out-json /content/ckpt_v3_15k/v2_baseline_15k_test.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT / "riichi_tactical_hud", REPO_ROOT / "training"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_v3 import _safe_roc_auc  # noqa: E402
from model_v3 import OppRiverEncoder  # noqa: E402


def evaluate_v2_on_v3_shards(
    v2_ckpt: str,
    data_dir: str,
    split: str = "test",
    batch_size: int = 2048,
    max_samples: int = 0,
    device: str = "",
) -> dict:
    if not device:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    data_path = Path(data_dir)
    files = sorted(data_path.glob(f"{split}_*.npz"))
    if not files:
        raise FileNotFoundError(f"未在 {data_path} 找到 {split}_*.npz")

    enc = OppRiverEncoder().to(dev).eval()
    ck = torch.load(v2_ckpt, map_location="cpu")
    state = ck.get("model", ck) if isinstance(ck, dict) else ck
    enc.load_state_dict(state, strict=True)

    tp_all = []
    tt_all = []
    wait_top3 = wait_top5 = wait_n = n_total = 0
    t0 = time.time()
    with torch.no_grad():
        for f in files:
            d = np.load(f)
            n = len(d["y_opp_tenpai"])
            take = n if max_samples <= 0 else min(n, max(0, max_samples - n_total))
            if take <= 0:
                break
            n_total += take
            for s in range(0, take, batch_size):
                e = min(take, s + batch_size)
                rt = torch.from_numpy(d["opp_river_tiles"][s:e]).long().to(dev).reshape(-1, 24)
                rm = torch.from_numpy(d["opp_river_meta"][s:e]).float().to(dev).reshape(-1, 24, 4)
                tp = torch.from_numpy(d["opp_tile_planes"][s:e]).float().to(dev).reshape(-1, 12, 34)
                gf = torch.from_numpy(d["opp_global_feats"][s:e]).float().to(dev).reshape(-1, 16)
                t_logit, w_logit, _, _ = enc(rt, rm, tp, gf)
                tp_all.append(torch.sigmoid(t_logit).cpu().numpy().reshape(-1))
                tt_all.append(d["y_opp_tenpai"][s:e].reshape(-1))

                yw = d["y_opp_waits"][s:e].reshape(-1, 34)
                has_w = yw.sum(axis=1) > 0
                if has_w.any():
                    wp = torch.sigmoid(w_logit).cpu().numpy().reshape(-1, 34)[has_w]
                    non_gb = d["opp_tile_planes"][s:e].reshape(-1, 12, 34)[has_w, 1, :] == 0
                    wpm = wp * non_gb
                    wt = yw[has_w]
                    top5 = np.argpartition(-wpm, 5, axis=1)[:, :5]
                    top3 = np.argpartition(-wpm, 3, axis=1)[:, :3]
                    rows = np.arange(len(wt))[:, None]
                    wait_top3 += int((wt[rows, top3].sum(axis=1) > 0).sum())
                    wait_top5 += int((wt[rows, top5].sum(axis=1) > 0).sum())
                    wait_n += len(wt)
            if max_samples > 0 and n_total >= max_samples:
                break

    tp_arr = np.concatenate(tp_all) if tp_all else np.zeros(0)
    tt_arr = np.concatenate(tt_all) if tt_all else np.zeros(0)
    return {
        "v2_ckpt": str(v2_ckpt),
        "data_dir": str(data_path),
        "split": split,
        "samples": int(n_total),
        "opp_rows": int(len(tp_arr)),
        "tenpai_auc_all": _safe_roc_auc(tt_arr, tp_arr) if len(tt_arr) else None,
        "wait_n": int(wait_n),
        "wait_top3_hit_rate": (wait_top3 / wait_n) if wait_n else None,
        "wait_top5_hit_rate": (wait_top5 / wait_n) if wait_n else None,
        "device": str(dev),
        "elapsed_sec": round(time.time() - t0, 1),
        "note": "Same-test V2 read-river baseline on V3 shards (OppRiverEncoder strict V2 weights).",
    }


def main():
    p = argparse.ArgumentParser(description="V2 read-river baseline on V3 test shards")
    p.add_argument("--v2-ckpt", type=str, required=True)
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--device", type=str, default="")
    p.add_argument("--out-json", type=str, default="")
    args = p.parse_args()
    res = evaluate_v2_on_v3_shards(
        v2_ckpt=args.v2_ckpt,
        data_dir=args.data_dir,
        split=args.split,
        batch_size=args.batch_size,
        max_samples=args.max_samples,
        device=args.device,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    if args.out_json:
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"written: {out}", flush=True)


if __name__ == "__main__":
    main()
