# CORA

Code for the retrieval experiments in Sections 4.1–4.5 and the corresponding appendix analyses.

## Quickstart

Install the Python dependencies with `uv sync`. Download the [CORA dataset](https://huggingface.co/datasets/msnowchanj/CORA) and the model repositories and checkpoints separately. Set the local model paths in `config.yaml`.

The evaluation expects the test split as `data/cora/test/eq_by_clip.jsonl`, with audio files under `data/cora/test/audio/`. Each JSONL row must contain `dataset`, `audio_id`, `source_caption`, and `generated_queries` with `key_phrase`, `statement`, `question`, `command`, and `indirect`. The included `scripts/setup_cora_test_split.py` can convert the Hugging Face test split into this layout.

```bash
uv run python scripts/section_4_1.py
uv run python scripts/section_4_1_embeddings.py --device cuda:0
uv run python scripts/section_4_2.py
uv run python scripts/section_4_3_1.py
uv run python scripts/section_4_3_2.py
uv run python scripts/section_4_4.py
```

For Section 4.5, prepare the OEA and RobustCLAP repositories and checkpoints at the paths in `config.yaml`, then run:

```bash
uv run python scripts/section_4_5_embeddings.py --device cuda:0
uv run python scripts/section_4_5.py
```

## Appendix analyses

Appendix A.7 uses the original UIQ queries and CORA queries generated without diversification. Place the Parquet files from `msnowchanj/uiq_rebuttal` and `msnowchanj/cora_wodiv_rebuttal` under `data/query_sets/uiq/data/` and `data/query_sets/cora_wodiv/data/`, respectively. Appendix A.4–A.6 also require a local copy of `sentence-transformers/all-MiniLM-L6-v2` at `models/all-MiniLM-L6-v2`.

```bash
uv run python scripts/appendix_a_7.py
uv run python scripts/appendix_a_4.py
uv run python scripts/appendix_d.py
uv run python scripts/appendix_e.py
uv run python scripts/appendix_f.py
uv run python scripts/appendix_g.py
uv run python scripts/appendix_h.py
uv run python scripts/appendix_i.py
uv run python scripts/appendix_j.py
```

Appendix E reads the pairwise results from Section 4.2. Appendix K's score-fusion model is in `src/clap_eval/models/multiclap.py`.

Generated caches and tables are written to `results/`. No data, model weights, or experiment outputs are included in this repository.
