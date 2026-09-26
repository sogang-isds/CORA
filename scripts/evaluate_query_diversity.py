import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("audiocaps", "clotho", "mecat")
FORMS = {
    "cora": ("key_phrase", "statement", "question", "command", "indirect"),
    "cora_wodiv": ("key_phrase", "statement", "question", "command", "indirect"),
    "uiq": ("imperative", "paraphrase", "question", "tagging"),
}
WITHIN_FORMS = {
    "cora": {"command": "command", "question": "question", "indirect": "indirect"},
    "cora_wodiv": {"command": "command", "question": "question", "indirect": "indirect"},
    "uiq": {"command": "imperative", "question": "question"},
}


def read_cora(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        key = (str(record["dataset"]).lower(), str(record["audio_id"]))
        if key in rows:
            raise ValueError(f"Duplicate CORA item: {key}")
        rows[key] = {name: str(value).strip() for name, value in record["generated_queries"].items()}
    return rows


def read_query_set(pattern: str) -> dict[tuple[str, str], dict[str, str]]:
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(pattern)
    rows = {}
    for file in files:
        frame = pd.read_parquet(file, columns=["dataset", "audio_id", "generated_queries"])
        for record in frame.itertuples(index=False):
            key = (str(record.dataset).lower(), str(record.audio_id))
            if key in rows:
                raise ValueError(f"Duplicate query item: {key}")
            rows[key] = {name: str(value).strip() for name, value in dict(record.generated_queries).items()}
    return rows


def mean_cosine_distance(embeddings: np.ndarray) -> float:
    n = embeddings.shape[0]
    if n < 2:
        raise ValueError("At least two queries are required")
    similarities = embeddings @ embeddings.T
    return float(1.0 - ((similarities.sum(dtype=np.float64) - np.trace(similarities)) / (n * (n - 1))))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cora-jsonl", type=Path, default=ROOT / "data/cora/test/eq_by_clip.filtered.jsonl")
    parser.add_argument("--without-diversification", default=str(ROOT / "data/query_sets/cora_wodiv/data/*.parquet"))
    parser.add_argument("--uiq", default=str(ROOT / "data/query_sets/uiq/data/*.parquet"))
    parser.add_argument("--encoder", type=Path, default=ROOT / "models/all-MiniLM-L6-v2")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--items-per-dataset", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/query_diversity")
    args = parser.parse_args()
    if not args.encoder.is_dir():
        raise FileNotFoundError(args.encoder)

    sets = {
        "cora": read_cora(args.cora_jsonl),
        "cora_wodiv": read_query_set(args.without_diversification),
        "uiq": read_query_set(args.uiq),
    }
    shared = set.intersection(*(set(rows) for rows in sets.values()))
    rng = np.random.default_rng(args.seed)
    selected = []
    for dataset in DATASETS:
        candidates = sorted(key for key in shared if key[0] == dataset and all(
            all(sets[name][key].get(form) for form in forms) for name, forms in FORMS.items()
        ))
        if len(candidates) < args.items_per_dataset:
            raise ValueError(f"{dataset}: need {args.items_per_dataset} shared complete items, found {len(candidates)}")
        selected.extend(candidates[i] for i in sorted(rng.choice(len(candidates), size=args.items_per_dataset, replace=False)))

    model = SentenceTransformer(str(args.encoder), device=args.device)
    global_rows = []
    within_rows = []
    for name, forms in FORMS.items():
        texts = [sets[name][key][form] for key in selected for form in forms]
        embeddings = np.asarray(model.encode(texts, batch_size=args.batch_size, normalize_embeddings=True, convert_to_numpy=True))
        global_rows.append({"query_set": name, "n_items": len(selected), "n_queries": len(texts), "global_diversity": mean_cosine_distance(embeddings)})
        per_form = []
        for label, form in WITHIN_FORMS[name].items():
            idx = np.arange(forms.index(form), len(texts), len(forms))
            value = mean_cosine_distance(embeddings[idx])
            within_rows.append({"query_set": name, "query_form": label, "n_queries": len(idx), "within_diversity": value})
            per_form.append(value)
        global_rows[-1]["within_diversity"] = float(np.mean(per_form))
        global_rows[-1]["within_forms"] = len(per_form)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(global_rows).to_csv(args.output_dir / "global_diversity.csv", index=False)
    pd.DataFrame(within_rows).to_csv(args.output_dir / "within_type_diversity.csv", index=False)
    pd.DataFrame(selected, columns=["dataset", "audio_id"]).to_csv(args.output_dir / "sampled_items.csv", index=False)


if __name__ == "__main__":
    main()
