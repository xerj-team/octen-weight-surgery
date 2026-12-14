---
license: apache-2.0
language:
- en
- multilingual
tags:
- sentence-transformers
- feature-extraction
- text-embeddings
- retrieval
- rteb
- weight-surgery
- task-arithmetic
- model-surgery
- xerj
base_model:
- Qwen/Qwen3-Embedding-0.6B
- Octen/Octen-Embedding-0.6B
pipeline_tag: feature-extraction
---

# Octen Weight Surgery on Qwen3-Backed Embeddings (`0.6B`, `svd32_alpha_2.50`)

**Zero-training spectral weight surgery on `Octen/Octen-Embedding-0.6B` (Qwen3-Embedding-0.6B backbone) by model.surgery + [XERJ](https://xerj.org) that gains `+3.28` NDCG@10 points across all 15 public RTEB benchmarks (`0.7202 → 0.7530`) — outperforming `Qwen3-Embedding-8B` (`0.7310`) at 13× fewer parameters.**

Built via **Denoised Low-Rank Task-Vector Extrapolation**:

$$W_{\text{surgery}} = W_{\text{Qwen3-0.6B}} + 2.5 \cdot \operatorname{SVD}_{32}\!\left(W_{\text{Octen-0.6B}} - W_{\text{Qwen3-0.6B}}\right)$$

- **Zero training data / zero gradients / zero benchmark leakage** (all 15 public RTEB benchmarks evaluated strictly read-only under `torch.no_grad()`).
- **12-second reproduction** on a single GPU (code, forensic JSONs, paper, and weights at [github.com/xerj-team/octen-weight-surgery](https://github.com/xerj-team/octen-weight-surgery)).
- **Local CPU friendly:** `~440M` active backbone parameters (`~340 MB` Q4), Matryoshka-compatible down to **`256d` 4-bit Nibble (`128 B/doc`)** where it hits **`0.7959`** on RTEB-8 — beating stock `Octen-Embedding-4B` 4-bit (`0.7799`) at 7× fewer parameters.
- **Drop-in replacement** for `Octen/Octen-Embedding-0.6B` (identical architecture, tokenizer, hidden size `1024`, and prompt format).

---

## Verified Benchmark Results (Strict Zero-Leakage NDCG@10)

### 1. All 15 Official Public RTEB Benchmarks (`stage2_full_rteb.json`)

Every losing row is preserved verbatim.

| Domain / Benchmark | `Octen-0.6B` Stock | **`Octen-0.6B Weight Surgery`** | **Zero-Training Δ** |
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

### 2. Compact 4-Bit Storage & 4B Scaling (`exp13` & `exp14`, RTEB-8)

| Model | Full FP16 | `128 B` 4-Bit (`256d`) | `+6×128d` Clause 4-Bit (`384 B`) |
|---|---:|---:|---:|
| `Octen-4B` Stock ($\alpha = 1.0$) | `0.8184` | `0.7799` | — |
| `Octen-4B` Surgery (`r=32, α=1.8`) | `0.8207` | `0.7893` | `0.8046` |
| `Octen-4B` Surgery (`r=32, α=2.5`, *overshoot*) | `0.8129` | `0.7723` | — |
| **`Octen-0.6B` Surgery (`r=32, α=2.5`)** | **`0.8263`** | **`0.7959`** | **`0.8089`** |

---

## Quick Usage (`transformers`)

```python
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

model_path = "./xerj-octen-0.6b-surgery"  # From GitHub Release v1.0.0 or `python surgery.py`
tok = AutoTokenizer.from_pretrained(model_path, padding_side="left")
model = AutoModel.from_pretrained(model_path, torch_dtype=torch.bfloat16).eval()

query = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: What was FY2023 operating margin?"
doc = " Annual Report FY2023: Consolidated operating margin reached 24.8%."

with torch.no_grad():
    batch = tok([query, doc], padding=True, truncation=True, max_length=512, return_tensors="pt")
    emb = F.normalize(model(**batch).last_hidden_state[:, -1, :].float(), p=2, dim=-1)
    sim = (emb[0] @ emb[1]).item()
print(f"Cosine similarity: {sim:.4f}")
```

## Citation

```bibtex
@misc{modelsurgeryxerj2026octensurgery,
  title={Octen Weight Surgery: Denoised Low-Rank Task-Vector Extrapolation for Zero-Training Gains on Specialized Retrieval},
  author={{model.surgery} and {XERJ Research}},
  year={2026},
  howpublished={\url{https://github.com/xerj-team/octen-weight-surgery}}
}
```
