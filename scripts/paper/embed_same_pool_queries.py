                      

from __future__ import annotations

import argparse
import gc
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from common import DEFAULT_EQ_JSONL, MODELS, REPO_ROOT, l2, read_records

sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

QUERY_SETS = {
    "cora_wodiv": {
        "parquet_glob": "data/query_sets/cora_wodiv/data/*.parquet",
        "forms": ("key_phrase", "statement", "question", "command", "indirect"),
    },
    "uiq": {
        "parquet_glob": "data/query_sets/uiq/data/*.parquet",
        "forms": ("imperative", "paraphrase", "question", "tagging"),
    },
}
SHARED_DATASETS = ("audiocaps", "clotho", "mecat")
DEFAULT_FILTERED_JSONL = REPO_ROOT / "data" / "cora" / "test" / "eq_by_clip.filtered.jsonl"
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "eq_renew" / "query_set_caches"


def load_query_map(parquet_glob: str) -> dict[tuple[str, str], dict]:
    files = sorted(glob.glob(str(REPO_ROOT / parquet_glob)))
    if not files:
        raise FileNotFoundError(f"No parquet files match {parquet_glob}")
    cols = ["audio_id", "dataset", "source_caption", "generated_queries", "regen_model"]
    frames = [pd.read_parquet(f, columns=cols) for f in files]
    df = pd.concat(frames, ignore_index=True)
    mapping: dict[tuple[str, str], dict] = {}
    for row in df.itertuples(index=False):
        key = (str(row.dataset), str(row.audio_id))
        if key in mapping:
            raise ValueError(f"Duplicate (dataset, audio_id) in {parquet_glob}: {key}")
        mapping[key] = {
            "queries": dict(row.generated_queries),
            "source_caption": str(row.source_caption),
            "regen_model": str(row.regen_model),
        }
    return mapping


def intersection_rows(records: list[dict]) -> tuple[list[int], list[dict]]:
    idx, rows = [], []
    for i, r in enumerate(records):
        if str(r.get("dataset")) in SHARED_DATASETS:
            idx.append(i)
            rows.append(r)
    return idx, rows


def batched(items: list, batch_size: int):
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def embed_texts(model, texts: list[str], batch_size: int, desc: str) -> np.ndarray:
    chunks = []
    for batch in tqdm(list(batched(texts, batch_size)), desc=desc, unit="batch"):
        chunks.append(l2(model.get_text_embedding(batch)))
    return np.concatenate(chunks, axis=0).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed comparison query sets.")
    parser.add_argument("--filtered-jsonl", type=Path, default=DEFAULT_FILTERED_JSONL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "config.yaml")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.filtered_jsonl.resolve() == DEFAULT_EQ_JSONL.resolve():
        raise SystemExit("Pass the FILTERED jsonl (3,305 rows), not the raw one.")

    records = read_records(args.filtered_jsonl)
    idx, rows = intersection_rows(records)
    datasets = [str(r["dataset"]) for r in rows]
    ids = [str(r["audio_id"]) for r in rows]
    print(f"[data] intersection rows: {len(rows)} "
          f"({ {d: datasets.count(d) for d in SHARED_DATASETS} })", flush=True)
    if len(rows) != 2805:
        raise SystemExit(f"Expected 2,805 intersection rows, got {len(rows)}")

                                                                         
    texts_by_set: dict[str, dict[str, list[str]]] = {}
    regen_by_set: dict[str, str] = {}
    for set_name, spec in QUERY_SETS.items():
        qmap = load_query_map(spec["parquet_glob"])
        per_form: dict[str, list[str]] = {form: [] for form in spec["forms"]}
        regen = set()
        for r in rows:
            key = (str(r["dataset"]), str(r["audio_id"]))
            if key not in qmap:
                raise SystemExit(f"{set_name}: missing item {key}")
            entry = qmap[key]
            if entry["source_caption"].strip() != str(r["source_caption"]).strip():
                raise SystemExit(f"{set_name}: source_caption mismatch at {key}")
            regen.add(entry["regen_model"])
            for form in spec["forms"]:
                text = str(entry["queries"].get(form, "")).strip()
                if not text:
                    raise SystemExit(f"{set_name}: empty {form} at {key}")
                per_form[form].append(text)
        texts_by_set[set_name] = per_form
        regen_by_set[set_name] = ",".join(sorted(regen))
        print(f"[data] {set_name}: forms={list(spec['forms'])} generator={regen_by_set[set_name]}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    from clap_eval.models import get_model              

                                                                               
    from common import load_released_module

    released = load_released_module("embed_eq_renew_caches")

    config = released.load_config(args.config)

    for model_name in args.models:
        out_paths = {
            set_name: args.output_dir / f"{set_name}_text_{model_name}.npz" for set_name in QUERY_SETS
        }
        manifest_path = args.output_dir / f"{model_name}_manifest.json"
        if not args.overwrite and all(p.exists() and p.stat().st_size > 0 for p in out_paths.values()) and manifest_path.exists():
            print(f"[skip] {model_name}: caches already complete", flush=True)
            continue
        print(f"[load] {model_name} on {args.device}", flush=True)
        model = get_model(model_name, released.model_config(config, model_name), args.device)
        for set_name, spec_q in QUERY_SETS.items():
            arrays = {}
            for form in spec_q["forms"]:
                arrays[form] = embed_texts(
                    model, texts_by_set[set_name][form], args.batch_size, f"[{model_name}] {set_name} {form}"
                )
            released.atomic_save_npz(out_paths[set_name], arrays)
            print(f"[done] {model_name} {set_name} -> {out_paths[set_name]}", flush=True)
        released.atomic_write_json(
            manifest_path,
            {
                "model": model_name,
                "n_items": len(rows),
                "row_contract": "filtered jsonl order restricted to audiocaps/clotho/mecat",
                "filtered_jsonl": str(args.filtered_jsonl),
                "intersection_indices": idx,
                "audio_ids": ids,
                "datasets": datasets,
                "query_sets": {name: {"forms": list(s["forms"]), "generator": regen_by_set[name]} for name, s in QUERY_SETS.items()},
            },
        )
        del model
        gc.collect()
        try:
            import torch

            if "cuda" in str(args.device):
                torch.cuda.empty_cache()
        except Exception:
            pass
    print("[all done] query caches", flush=True)


if __name__ == "__main__":
    main()
