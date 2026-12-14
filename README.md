# Octen Weight Surgery: +3.28 Points on Qwen3-Backed Octen Embeddings

**Zero-training spectral weight surgery on `Octen-Embedding-0.6B` (Qwen3-Embedding-0.6B backbone) and `Octen-Embedding-4B` (Qwen3-Embedding-4B backbone) — `+3.28` NDCG@10 across all 15 official public RTEB benchmarks in 12 seconds.**

*Joint research release by **model.surgery + [XERJ](https://xerj.org)**. model.surgery recently joined XERJ to bring direct weight forensics, spectral editing, and surgical model compression into XERJ's local-first search research.*

---

## Summary

Comparing `Octen/Octen-Embedding-0.6B` tensor-by-tensor against its parent checkpoint `Qwen/Qwen3-Embedding-0.6B` (`ΔW = W_Octen − W_Qwen3`) revealed three structural facts:

1. **Tiny norm shift:** Even on the single most-modified matrix (`layers.26.mlp.gate_proj`), fine-tuning changed only **`1.324%`** of the base weight Frobenius norm.
2. **68.6× singular-value cliff:** **`91%–95%`** of the entire update energy lives inside the top 32 singular values across late SwiGLU (`gate_proj`, `up_proj`) and attention (`k_proj`, `q_proj`) matrices (`L20–L27`), while singular values past rank 32 form a flat stochastic noise floor (`σ_33 ≈ 0.008`). At `α = 1.0`, rank 16 alone recovers **`96.3%`** of Octen's gain over Qwen3.
3. **Under-stepped retrieval manifold:** Denoising `ΔW` via rank-32 SVD and extrapolating along that clean subspace — **zero gradients, zero training data, ~12 seconds on a single GPU**:

$$W_{\text{surgery}} = W_{\text{Qwen3}} + \alpha \cdot \operatorname{SVD}_{32}\!\left(W_{\text{Octen}} - W_{\text{Qwen3}}\right)$$

- **`+3.28` NDCG@10 on all 15 public RTEB benchmarks** (`0.7202 → 0.7530`, **13/15 benchmarks improved**), outperforming `Qwen3-Embedding-8B` (`0.7310`) by `+2.20` points at **13× fewer parameters**.
- **`0.7959` at `128 B/doc` 4-bit Nibble quantization (`256d`)** on RTEB-8 — beating stock **`Octen-Embedding-4B` 4-bit (`0.7799`)** at **7× fewer parameters** — and **`0.8089`** with `6×128d` 4-bit clause MaxSim (`384 B/doc`), beating even `4B Surgery + Clause` (`0.8046`).
- **Inverse scaling law on `Octen-Embedding-4B`:** optimal extrapolation drops from `α* = 2.5` (0.6B) to `α* = 1.8` (4B), improving full FP16 (`0.8184 → 0.8207`), 4-bit Nibble (`0.7799 → 0.7893`), and FinQA (`+4.31`), whereas `α = 2.5` overshoots (`0.8129`).

---

## Pre-Built Model Weights (GitHub Release `v1.0.0`)

Ready-to-load `bfloat16` `safetensors` + tokenizer + config for **`xerj-octen-0.6b-surgery`** (`svd32_alpha_2.50`) are published directly in **[Releases → `v1.0.0`](https://github.com/xerj-team/octen-weight-surgery/releases/tag/v1.0.0)**, or you can reproduce the exact weights from public checkpoints in 12 seconds:

```bash
pip install -r requirements.txt
python surgery.py --scale 0.6b --out ./xerj-octen-0.6b-surgery
# For Octen-4B (alpha=1.8):
python surgery.py --scale 4b --out ./xerj-octen-4b-surgery
```

### Quick Inference (`transformers`)

```python
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

model_dir = "./xerj-octen-0.6b-surgery"
tok = AutoTokenizer.from_pretrained(model_dir, padding_side="left")
model = AutoModel.from_pretrained(model_dir, torch_dtype=torch.bfloat16).eval()

query = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: What was FY2023 operating margin?"
doc = " Annual Report FY2023: Consolidated operating margin reached 24.8%."

with torch.no_grad():
    batch = tok([query, doc], padding=True, truncation=True, max_length=512, return_tensors="pt")
    emb = F.normalize(model(**batch).last_hidden_state[:, -1, :].float(), p=2, dim=-1)
    print(f"Cosine similarity: {(emb[0] @ emb[1]).item():.4f}")
```

---

## Benchmarks (Strict Zero-Leakage, Read-Only `torch.no_grad()`)

All raw evaluation logs live in [`results/`](./results/). Every losing row is preserved verbatim.

### 1. All 15 Official Public RTEB Benchmarks (`results/stage2_full_rteb.json`)

| Domain / Benchmark | `Octen-0.6B` Stock | **`Octen-0.6B Surgery (r=32, α=2.5)`** | **Zero-Training Δ** |
|---|---:|---:|---:|
| **Legal Mean (4)** | `0.6452` | **`0.6762`** | **`+3.10`** |
| · `AILACasedocs` | `0.4226` | **`0.4925`** | `+6.99` |
| · `LegalSummarization` | `0.7187` | **`0.7935`** | `+7.48` |
| · `LegalQuAD` | `0.5474` | **`0.5761`** | `+2.87` |
| · `AILAStatutes` | **`0.8919`** | `0.8429` | `-4.90` |
| **Finance Mean (3)** | `0.7230` | **`0.7706`** | **`+4.76`** |
| · `FinQA` | `0.7268` | **`0.7834`** | `+5.66` |
| · `FinanceBench` | `0.8315` | **`0.8811`** | `+4.96` |
| · `HC3Finance` | `0.6108` | **`0.6474`** | `+3.66` |
| **Code Mean (6)** | `0.8086` | **`0.8451`** | **`+3.65`** |
| · `FreshStack` | `0.4488` | **`0.5511`** | `+10.23` |
| · `Apps` | `0.9207` | **`0.9568`** | `+3.61` |
| · `WikiSQL` | `0.9449` | **`0.9736`** | `+2.87` |
| · `MBPP` | `0.9069` | **`0.9259`** | `+1.90` |
| · `DS1000` | `0.6501` | **`0.6679`** | `+1.78` |
| · `HumanEval` | `0.9804` | **`0.9953`** | `+1.49` |
| **Healthcare Mean (2)** | `0.6009` | **`0.6040`** | **`+0.31`** |
| · `ChatDoctor` | `0.6353` | **`0.6517`** | `+1.64` |
| · `CUREv1-Neuro` | **`0.5665`** | `0.5564` | `-1.01` |
| **ALL 15 PUBLIC RTEB MEAN** | **`0.7202`** | **`0.7530`** | **`+3.28` (13/15 UP)** |

### 2. Scaling to `Octen-4B` & 4-Bit Storage (`results/exp13_4b_surgery_results.json`, `results/exp14_06b_adaptive_clause_prf.json`)

| Model (RTEB-8 Suite) | Full FP16 | `128 B` 4-Bit (`256d`) | `+6×128d` Clause 4-Bit (`384 B`) |
|---|---:|---:|---:|
| `Octen-4B` Stock (`α=1.0`) | `0.8184` | `0.7799` | — |
| `Octen-4B` Surgery (`r=32, α=1.8`) | `0.8207` (`+0.23`) | `0.7893` (`+0.94`) | `0.8046` |
| `Octen-4B` Surgery (`r=32, α=2.5`, *overshoot*) | `0.8129` | `0.7723` | — |
| **`Octen-0.6B` Surgery (`r=32, α=2.5`)** | **`0.8263`** | **`0.7959`** | **`0.8089`** |

### 3. Leave-One-Out 28-Layer Anatomy (`results/exp15_zero_train_200m_layer_search.json`)

| Layer Perturbation (Zero Training, Fast-3) | Mean NDCG@10 | Δ vs 28L (`0.8130`) | Finding |
|---|---:|---:|---|
| Drop `{L21, L24}` (26L kept) | **`0.8193`** | **`+0.63`** | 26L beats full 28L zero-shot |
| Drop `L21` alone (27L kept) | **`0.8185`** | **`+0.55`** | Layer 21 is net-negative zero-shot |
| Drop `L27` alone | `0.8083` | `-0.47` | Surprisingly expendable |
| Drop `L0` / `L1` / `L2` | `0.0333` / `0.0160` / `0.0599` | `-77.97` / `-79.70` / `-75.31` | Catastrophic collapse |

---

## Repository Layout

- [`surgery.py`](./surgery.py) — Standalone CLI to construct `0.6B` (`r=32, α=2.5`) or `4B` (`r=32, α=1.8`) weight-surgery checkpoints in `bfloat16` `safetensors`.
- [`paper/octen_weight_surgery.tex`](./paper/octen_weight_surgery.tex) — Full arXiv-formatted LaTeX paper.
- [`MODEL_CARD.md`](./MODEL_CARD.md) — Model card for HuggingFace / local distribution.
- [`results/`](./results/) — All six verified raw JSON outputs (`track1_forensics.json`, `stage1_surgery.json`, `stage2_full_rteb.json`, `exp13_4b_surgery_results.json`, `exp14_06b_adaptive_clause_prf.json`, `exp15_zero_train_200m_layer_search.json`).

## License & Citation

Derived strictly from `Qwen/Qwen3-Embedding-0.6B` and `Octen/Octen-Embedding-0.6B` (and their `4B` counterparts) via zero-data linear algebra under **Apache-2.0**.

```bibtex
@misc{modelsurgeryxerj2026octensurgery,
  title={Octen Weight Surgery: Denoised Low-Rank Task-Vector Extrapolation for Zero-Training Gains on Specialized Retrieval},
  author={{model.surgery} and {XERJ Research}},
  year={2026},
  howpublished={\url{https://github.com/xerj-team/octen-weight-surgery}}
}
```
