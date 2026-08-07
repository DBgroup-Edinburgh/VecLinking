# VecLink

Cross-embedding vector correspondence via iterative geometric embedding hashing. Given two sets of embeddings (from different models) over the same data that are partially overlapping, VecLink identifies which vectors correspond to the same underlying entities using only a small set of seed anchors.

## Installation

Requires Python 3.10–3.13.

```bash
# Install dependencies
uv sync

# PyTorch Geometric extensions (must be installed separately)
uv pip install torch-cluster torch-scatter torch-sparse torch-spline-conv \
  -f https://data.pyg.org/whl/torch-2.8.0+cu128.html
```

## Quick Start

```bash
uv run veclink.py \
  --dataset scifact \
  --emb1 mistral \
  --emb2 openai \
  --overlap_ratio 0.3 \
  --n_seeds 15 \
  --seed 42
```

## Embeddings

Precomputed embeddings are published on the Hugging Face Hub:
**[DB-Edinburgh/VectorBenchmark](https://huggingface.co/datasets/DB-Edinburgh/VectorBenchmark)**

The dataset is gated. Request access on the dataset page, then authenticate:

```bash
hf auth login
```

(`hf` ships with `huggingface_hub`, pulled in by `uv sync`. On `huggingface_hub` older than 0.34, the command is `huggingface-cli` instead.)

The repository holds roughly 1.9 TB across 6,000+ files, so **do not download it in full.** Fetch only the model/dataset pairs you need with `--include`. The Quick Start above needs just two files (~106 MB):

```bash
hf download DB-Edinburgh/VectorBenchmark --repo-type dataset --local-dir . \
  --include "embeddings/corpus_embeddings_mistral_scifact.npy" \
            "embeddings/corpus_embeddings_openai_scifact.npy"
```

`--local-dir .` places the files under `embeddings/`, which is where `veclink.py` looks by default (`--base_dir embeddings`). Globs work too — every model for one dataset:

```bash
hf download DB-Edinburgh/VectorBenchmark --repo-type dataset --local-dir . \
  --include "embeddings/corpus_embeddings_*_scifact.npy"
```

Files follow the naming convention below, where `{model}` and `{dataset}` are exactly the values passed to `--emb1`/`--emb2` and `--dataset`:

```
corpus_embeddings_{model}_{dataset}.npy
```

For example: `corpus_embeddings_mistral_scifact.npy`, `corpus_embeddings_openai_scifact.npy`. The Hub repository also contains `query_embeddings_*` files, which VecLink does not use — leave them out of your `--include` patterns.

To use your own embeddings instead, place them in `embeddings/` following the same convention.

## Key Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--dataset` | `scifact` | Dataset name |
| `--emb1` / `--emb2` | `mistral` / `openai` | Embedding model names |
| `--overlap_ratio` | `0.3` | Fraction of data shared between the two sets |
| `--n_seeds` | `None` | Number of seed anchor pairs |
| `--max_iter` | `100` | Maximum refinement iterations |
| `--seed` | `None` | Random seed for reproducibility |
| `--use_gpu` | `True` | Enable GPU acceleration |

## Supported Datasets

BEIR benchmarks: scifact, scidocs, fiqa, nfcorpus, arguana.

## Notes

- `--cache_dir` (default `cache/ind`) must point somewhere writable. Partition indices, seed anchors, and the per-iteration CSV log are all written there and reused across runs. If the checkout itself is read-only, pass an absolute `--cache_dir` elsewhere.
- `--partition la2m` additionally downloads BEIR qrels at runtime from `https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset}.zip` and unpacks them into `{base_dir}/datasets/` (i.e. `embeddings/datasets/` by default). The default `--partition random` needs no extra download.
