<div align="center">
  <h1>CORA</h1>
  
<p>
  <a href="https://huggingface.co/datasets/msnowchanj/CORA"><img alt="CORA dataset on Hugging Face" src="https://img.shields.io/badge/CORA-Dataset-FFD21E?style=for-the-badge&amp;logo=huggingface&amp;logoColor=black"></a>
  <a href="https://huggingface.co/datasets/msnowchanj/cora_wodiv_rebuttal"><img alt="CORA without diversification on Hugging Face" src="https://img.shields.io/badge/CORA-No%20Diversification-34495E?style=for-the-badge&amp;logo=huggingface&amp;logoColor=white"></a>
</p>

<p><sub>Main CORA release · Queries without diversification</sub></p>

</div>

## Quickstart

Download the [CORA dataset](https://huggingface.co/datasets/msnowchanj/CORA) and the model repositories and checkpoints separately. Set the local model paths in `config.yaml`. Run the commands below from the repository root.

The evaluation expects the test split as `data/cora/test/eq_by_clip.jsonl`, with audio files under `data/cora/test/audio/`. Each JSONL row must contain `dataset`, `audio_id`, `source_caption`, and `generated_queries` with `key_phrase`, `statement`, `question`, `command`, and `indirect`. The included `scripts/setup_cora_test_split.py` can convert the Hugging Face test split into this layout.

```bash
uv sync
# Run once if the local test split has not been prepared:
uv run python scripts/setup_cora_test_split.py

# Retain items with a source caption and all five query forms.
uv run python scripts/prepare_complete_queries.py

# Build caches for LAION-CLAP, MS-CLAP, M2D, and MGA-CLAP.
uv run python scripts/embed_baseline_models.py --device cuda:0
```

## Retrieval experiments

After preparing the complete queries and baseline embedding caches, run experiments by name:

```bash
# Retrieval rank drops and metric correlations for global and local candidate pools.
uv run python scripts/evaluate_candidate_pools.py

# TBMD-guided query-view intervention.
uv run python scripts/evaluate_tbmd_view_intervention.py

# Source-caption projection diagnostics.
uv run python scripts/evaluate_source_caption_projection.py

# Source-caption anchor diagnostics.
uv run python scripts/evaluate_source_caption_anchor.py

# RankDrop-based token saliency.
uv run python scripts/evaluate_token_saliency.py

# Model, dataset, and query-form interaction analysis.
# Requires evaluate_candidate_pools.py to have completed first.
uv run python scripts/evaluate_rankdrop_interactions.py
```

The candidate-pool experiment computes the shared retrieval and correlation analyses in one run. The interaction experiment reads `results/candidate_pool_evaluation/pairwise_long.csv` by default; use `--input` to select a different result file.

For external retriever evaluation, prepare the OEA and RobustCLAP repositories and checkpoints at the paths in `config.yaml`, then run:

```bash
uv run python scripts/embed_external_retrievers.py --device cuda:0
uv run python scripts/evaluate_external_retrievers.py
```

## Query-set experiments

Query-set comparison and diversity evaluation use the original UIQ queries and CORA queries generated without diversification. Place the Parquet files from `msnowchanj/uiq_rebuttal` and [`msnowchanj/cora_wodiv_rebuttal`](https://huggingface.co/datasets/msnowchanj/cora_wodiv_rebuttal) under `data/query_sets/uiq/data/` and `data/query_sets/cora_wodiv/data/`, respectively. Diversity evaluation also requires a local copy of `sentence-transformers/all-MiniLM-L6-v2` at `models/all-MiniLM-L6-v2`.

Run these after preparing the complete queries and baseline embedding caches:

```bash
# Embed comparison queries, then compare query sets using the same candidate pool.
uv run python scripts/compare_query_sets.py

# Compare global and within-query-form semantic diversity.
uv run python scripts/evaluate_query_diversity.py
```

## Experiment outputs

The commands above write analysis results to the following directories. Evaluation commands accept `--output-dir` to override the destination.

| Experiment | Result directory |
| --- | --- |
| Candidate-pool evaluation | `results/candidate_pool_evaluation/` |
| TBMD-guided view intervention | `results/tbmd_view_intervention/` |
| Source-caption projection | `results/source_caption_projection/` |
| Source-caption anchor | `results/source_caption_anchor/` |
| Token saliency | `results/token_saliency/` |
| RankDrop interactions | `results/rankdrop_interactions/` |
| External retriever evaluation | `results/external_retriever_evaluation/` |
| Query-set comparison | `results/query_set_comparison/` |
| Query diversity | `results/query_diversity/` |

Embedding caches remain under `results/eq_renew/`. The score-fusion model is in `src/clap_eval/models/multiclap.py`.

## Folder structure

```text
CORA/
├── README.md
├── config.yaml                         # Dataset, model, and runtime paths
├── pyproject.toml
├── uv.lock
├── scripts/
│   ├── setup_cora_test_split.py         # Download and convert the test split
│   ├── prepare_complete_queries.py
│   ├── embed_baseline_models.py
│   ├── embed_external_retrievers.py
│   ├── evaluate_candidate_pools.py
│   ├── evaluate_tbmd_view_intervention.py
│   ├── evaluate_source_caption_projection.py
│   ├── evaluate_source_caption_anchor.py
│   ├── evaluate_token_saliency.py
│   ├── evaluate_rankdrop_interactions.py
│   ├── evaluate_external_retrievers.py
│   ├── compare_query_sets.py
│   ├── evaluate_query_diversity.py
│   ├── experiments/                     # Shared dispatch and analysis code
│   │   ├── __init__.py
│   │   ├── dispatch.py
│   │   ├── common.py
│   │   ├── candidate_pool_metrics.py
│   │   ├── embed_same_pool_queries.py
│   │   └── same_pool_comparison.py
│   └── ...                              # Embedding and diagnostic implementations
├── src/clap_eval/
│   ├── config.py
│   ├── dataset.py
│   ├── utils.py
│   └── models/                          # Model adapters and score fusion
├── data/                                # Downloaded separately
│   ├── cora/test/
│   │   ├── eq_by_clip.jsonl
│   │   ├── eq_by_clip.filtered.jsonl     # Generated by prepare_complete_queries.py
│   │   └── audio/
│   └── query_sets/
│       ├── uiq/data/
│       └── cora_wodiv/data/
├── models/                              # Local model weights and text encoder
├── models_third_party/                  # External model repositories
└── results/                             # Generated caches and analysis tables
    ├── eq_renew/
    └── <experiment_name>/
```

`data/`, `models/`, `models_third_party/`, and `results/` are local or generated directories. No data, model weights, or experiment outputs are included in this repository.
