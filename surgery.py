#!/usr/bin/env python3
"""Octen Weight Surgery: Denoised Low-Rank Task-Vector Extrapolation.

model.surgery + XERJ Research (Apache-2.0)
https://github.com/xerj-team/octen-weight-surgery

Computes:
    W_surgery = W_Qwen3 + alpha * SVD_r(W_Octen - W_Qwen3)

with zero training data, zero gradients, and ~12 seconds on a single GPU
(or ~2-3 minutes on CPU).

Examples:
    # Build Octen-0.6B Weight Surgery (r=32, alpha=2.5 -> +3.28 pts RTEB-15)
    python surgery.py --scale 0.6b --out ./xerj-octen-0.6b-surgery

    # Build Octen-4B Weight Surgery (r=32, alpha=1.8 -> inverse scale law)
    python surgery.py --scale 4b --out ./xerj-octen-4b-surgery
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

PRESETS = {
    "0.6b": {
        "base_id": "Qwen/Qwen3-Embedding-0.6B",
        "octen_id": "Octen/Octen-Embedding-0.6B",
        "rank": 32,
        "alpha": 2.5,
    },
    "4b": {
        "base_id": "Qwen/Qwen3-Embedding-4B",
        "octen_id": "Octen/Octen-Embedding-4B",
        "rank": 32,
        "alpha": 1.8,
    },
}


def run_surgery(
    base_id: str,
    octen_id: str,
    rank: int,
    alpha: float,
    out_dir: Path,
    device: str = "auto",
    max_svd_dim: int = 4096,
) -> dict:
    t0 = time.time()
    if device == "auto":
        svd_dev = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        svd_dev = device

    print(f"[surgery] Base:  {base_id}", flush=True)
    print(f"[surgery] Octen: {octen_id}", flush=True)
    print(f"[surgery] Config: rank={rank}, alpha={alpha}, svd_device={svd_dev}", flush=True)

    base = AutoModel.from_pretrained(base_id, torch_dtype=torch.bfloat16)
    octen = AutoModel.from_pretrained(octen_id, torch_dtype=torch.bfloat16)

    bsd = {k: v.cpu() for k, v in base.state_dict().items()}
    osd = {k: v.cpu() for k, v in octen.state_dict().items()}
    del base

    new_sd = {}
    svd_count = 0
    linear_count = 0
    retained_energies = []

    with torch.no_grad():
        for k, wb in bsd.items():
            if k not in osd:
                new_sd[k] = wb
                continue
            dw = osd[k].float() - wb.float()
            norm = float(torch.linalg.norm(dw))
            if dw.ndim == 2 and min(dw.shape) <= max_svd_dim and norm > 1e-6:
                u, s, vh = torch.linalg.svd(dw.to(svd_dev), full_matrices=False)
                r = min(rank, int(s.shape[0]))
                total_e = float((s * s).sum().item())
                kept_e = float((s[:r] * s[:r]).sum().item())
                if total_e > 0:
                    retained_energies.append(kept_e / total_e)
                dw = ((u[:, :r] * s[:r]) @ vh[:r, :]).cpu()
                svd_count += 1
            else:
                linear_count += 1
            new_sd[k] = (wb.float() + alpha * dw).to(torch.bfloat16)

    octen.load_state_dict(new_sd, strict=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    octen.save_pretrained(out_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(octen_id, padding_side="left").save_pretrained(out_dir)

    elapsed = round(time.time() - t0, 2)
    meta = {
        "method": "denoised_low_rank_task_vector_extrapolation",
        "base_model": base_id,
        "octen_model": octen_id,
        "svd_rank": rank,
        "alpha": alpha,
        "svd_tensors": svd_count,
        "direct_tensors": linear_count,
        "mean_top_r_energy": round(sum(retained_energies) / max(1, len(retained_energies)), 4),
        "elapsed_seconds": elapsed,
    }
    (out_dir / "surgery_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[surgery] Saved {out_dir} in {elapsed}s ({svd_count} SVD tensors, mean top-{rank} energy={meta['mean_top_r_energy']:.2%})", flush=True)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Octen Weight Surgery checkpoints with zero training.")
    ap.add_argument("--scale", choices=sorted(PRESETS.keys()), default="0.6b", help="Model scale preset (default: 0.6b)")
    ap.add_argument("--base-id", default="", help="Override base HuggingFace model ID")
    ap.add_argument("--octen-id", default="", help="Override Octen HuggingFace model ID")
    ap.add_argument("--rank", type=int, default=0, help="Override SVD truncation rank r (default: 32)")
    ap.add_argument("--alpha", type=float, default=0.0, help="Override extrapolation factor alpha (default: 2.5 for 0.6b, 1.8 for 4b)")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="Device for thin SVD")
    ap.add_argument("--out", default="", help="Output directory for safetensors checkpoint")
    ap.add_argument("--push-to-hub", default="", help="Optional HuggingFace repo_id (requires HF_TOKEN)")
    args = ap.parse_args()

    cfg = PRESETS[args.scale]
    base_id = args.base_id or cfg["base_id"]
    octen_id = args.octen_id or cfg["octen_id"]
    rank = args.rank or cfg["rank"]
    alpha = args.alpha or cfg["alpha"]
    out_dir = Path(args.out or f"./xerj-octen-{args.scale}-surgery")

    run_surgery(base_id=base_id, octen_id=octen_id, rank=rank, alpha=alpha, out_dir=out_dir, device=args.device)

    card = Path(__file__).resolve().parent / "MODEL_CARD.md"
    if card.is_file():
        (out_dir / "README.md").write_text(card.read_text())

    if args.push_to_hub:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(repo_id=args.push_to_hub, repo_type="model", exist_ok=True)
        api.upload_folder(
            folder_path=str(out_dir),
            repo_id=args.push_to_hub,
            repo_type="model",
            commit_message=f"Upload Octen-{args.scale} Weight Surgery (r={rank}, alpha={alpha})",
        )
        print(f"[surgery] Uploaded to https://huggingface.co/{args.push_to_hub}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
