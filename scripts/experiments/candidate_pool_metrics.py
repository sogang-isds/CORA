                      
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from common import (
    DEFAULT_BASE_CACHE,
    DEFAULT_EQ_JSONL,
    DEFAULT_OUT_ROOT,
    DEFAULT_SOURCE_CACHE,
    EQ_FORMS,
    MODELS,
    audio_ids,
    dataset_labels,
    load_model_arrays,
    pearson,
    ranks_square,
    read_records,
    tbmd_components,
    top1_non_target,
)

METRICS = ("delta_move", "tal", "tbmd_at5", "tbmd_top1")


def margin_top1_delta(source_scores: np.ndarray, eq_scores: np.ndarray) -> np.ndarray:
    n = eq_scores.shape[0]
    rows = np.arange(n)
    form_hn = top1_non_target(eq_scores)
    form_target = eq_scores[rows, rows]
    anchor_target = source_scores[rows, rows]
    return (form_target - eq_scores[rows, form_hn]) - (anchor_target - source_scores[rows, form_hn])


def pool_rows(
    pool: str,
    model: str,
    labels: np.ndarray,
    ids: List[str],
    source_scores: np.ndarray,
    eq_scores: Dict[str, np.ndarray],
    move: Dict[str, np.ndarray],
) -> List[dict]:
    rows: List[dict] = []
    if pool == "global":
        index_sets = [np.arange(source_scores.shape[0])]
    else:
        index_sets = [np.flatnonzero(labels == ds) for ds in sorted(set(labels.tolist()))]
    for idx in index_sets:
        src_local = source_scores[np.ix_(idx, idx)]
        src_rank = ranks_square(src_local)
        for form in EQ_FORMS:
            eq_local = eq_scores[form][np.ix_(idx, idx)]
            eq_rank = ranks_square(eq_local)
            comp = tbmd_components(src_local, eq_local)
            top1 = margin_top1_delta(src_local, eq_local)
            for j, i in enumerate(idx):
                rows.append(
                    {
                        "pool": pool,
                        "model": model,
                        "dataset": labels[i],
                        "audio_id": ids[i],
                        "query_form": form,
                        "pool_size": int(idx.size),
                        "source_rank": int(src_rank[j]),
                        "eq_rank": int(eq_rank[j]),
                        "rank_drop": int(eq_rank[j] - src_rank[j]),
                        "delta_move": float(move[form][i]),
                        "tal": float(comp["tal"][j]),
                        "tbmd_at5": float(comp["tbmd"][j]),
                        "tbmd_top1": float(-top1[j]),
                        "source_hit_at5": bool(src_rank[j] <= 5),
                        "eq_hit_at5": bool(eq_rank[j] <= 5),
                    }
                )
    return rows


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = frame.groupby("pool", sort=True)
    return pd.DataFrame(
        {
            "N": grouped.size(),
            "mean_rank_drop": grouped["rank_drop"].mean(),
            "worsened_pct": 100.0 * grouped["rank_drop"].agg(lambda s: (s > 0).mean()),
            "source_R@5": 100.0 * grouped["source_hit_at5"].mean(),
            "eq_R@5": 100.0 * grouped["eq_hit_at5"].mean(),
        }
    ).reset_index()


def correlations(frame: pd.DataFrame, by: List[str]) -> pd.DataFrame:
    rows = []
    for keys, g in frame.groupby(by, sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        for metric in METRICS:
            rows.append(
                {
                    **dict(zip(by, keys)),
                    "metric": metric,
                    "N": len(g),
                    "pearson_r_with_rank_drop": pearson(g[metric].to_numpy(), g["rank_drop"].to_numpy()),
                }
            )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Recompute Mean RD and correlations under global vs local pools.")
    parser.add_argument("--eq-jsonl", type=Path, default=DEFAULT_EQ_JSONL)
    parser.add_argument("--base-cache-dir", type=Path, default=DEFAULT_BASE_CACHE)
    parser.add_argument("--source-cache-dir", type=Path, default=DEFAULT_SOURCE_CACHE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_ROOT / "candidate_pool_evaluation")
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = read_records(args.eq_jsonl)
    labels = dataset_labels(records)
    ids = audio_ids(records)

    all_rows: List[dict] = []
    for model in args.models:
        arrays = load_model_arrays(model, args.base_cache_dir, args.source_cache_dir, len(records))
        source_text = arrays["source_text"]
        eq_text = arrays["eq_text"]
        audio = arrays["audio"]
        source_scores = (source_text @ audio.T).astype(np.float32, copy=False)
        eq_scores = {form: (eq_text[form] @ audio.T).astype(np.float32, copy=False) for form in EQ_FORMS}
        move = {
            form: (1.0 - np.sum(source_text * eq_text[form], axis=1)).astype(np.float32)
            for form in EQ_FORMS
        }
        for pool in ("global", "local"):
            all_rows.extend(pool_rows(pool, model, labels, ids, source_scores, eq_scores, move))
        print(f"[done] {model}", flush=True)

    frame = pd.DataFrame(all_rows)
    frame.to_csv(args.output_dir / "pairwise_long.csv", index=False)

    summary = summarize(frame)
    by_form = correlations(frame, ["pool"])
    per_form_rd = (
        frame.groupby(["pool", "query_form"], sort=True)["rank_drop"].mean().reset_index(name="mean_rank_drop")
    )
    per_dataset_rd = (
        frame.groupby(["pool", "dataset"], sort=True)["rank_drop"].mean().reset_index(name="mean_rank_drop")
    )
    per_model_corr = correlations(frame, ["pool", "model"])
    per_dataset_form = (
        frame.groupby(["pool", "dataset", "query_form"], sort=True)
        .agg(mean_rank_drop=("rank_drop", "mean"), n=("rank_drop", "size"))
        .reset_index()
    )
    per_dataset_model = (
        frame.groupby(["pool", "dataset", "model"], sort=True)
        .agg(mean_rank_drop=("rank_drop", "mean"), n=("rank_drop", "size"))
        .reset_index()
    )
    per_dataset_model_form = (
        frame.groupby(["pool", "dataset", "model", "query_form"], sort=True)
        .agg(
            n=("rank_drop", "size"),
            mean_rank_drop=("rank_drop", "mean"),
            source_R_at_5=("source_hit_at5", "mean"),
            query_R_at_5=("eq_hit_at5", "mean"),
        )
        .reset_index()
    )
    per_dataset_model_form[["source_R_at_5", "query_R_at_5"]] *= 100
    per_dataset_model_form["delta_R_at_5"] = (
        per_dataset_model_form["query_R_at_5"] - per_dataset_model_form["source_R_at_5"]
    )
    per_dataset_corr = correlations(frame, ["pool", "dataset"])

    summary.to_csv(args.output_dir / "summary.csv", index=False)
    by_form.to_csv(args.output_dir / "correlations.csv", index=False)
    per_form_rd.to_csv(args.output_dir / "per_form_mean_rd.csv", index=False)
    per_dataset_rd.to_csv(args.output_dir / "per_dataset_mean_rd.csv", index=False)
    per_model_corr.to_csv(args.output_dir / "per_model_correlations.csv", index=False)
    per_dataset_form.to_csv(args.output_dir / "dataset_form.csv", index=False)
    per_dataset_model.to_csv(args.output_dir / "dataset_model.csv", index=False)
    per_dataset_model_form.to_csv(args.output_dir / "dataset_model_form.csv", index=False)
    per_dataset_corr.to_csv(args.output_dir / "dataset_correlations.csv", index=False)

if __name__ == "__main__":
    main()
