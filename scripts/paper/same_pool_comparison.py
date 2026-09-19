                      

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from common import (
    DEFAULT_BASE_CACHE,
    DEFAULT_OUT_ROOT,
    DEFAULT_SOURCE_CACHE,
    EQ_FORMS,
    MODELS,
    load_model_arrays,
    pearson,
    ranks_square,
    read_records,
    tbmd_components,
    top1_non_target,
)

DEFAULT_FILTERED_JSONL = Path(__file__).resolve().parents[2] / "data/cora/test/eq_by_clip.filtered.jsonl"
DEFAULT_QUERY_CACHE = Path(__file__).resolve().parents[2] / "results/eq_renew/query_set_caches"

SET_FORMS = {
    "cora": tuple(EQ_FORMS),
    "cora_wodiv": tuple(EQ_FORMS),
    "uiq": ("imperative", "paraphrase", "question", "tagging"),
}
MAPPED_FORMS = [
    ("question", "question"),
    ("command", "imperative"),
    ("key_phrase", "tagging"),
    ("statement", "paraphrase"),
]
METRICS = ("delta_move", "tal", "tbmd_at5", "tbmd_top1")
N_BOOT = 10_000
SEED = 20260709


def margin_top1_delta(source_scores: np.ndarray, eq_scores: np.ndarray) -> np.ndarray:
    n = eq_scores.shape[0]
    rows = np.arange(n)
    form_hn = top1_non_target(eq_scores)
    return (eq_scores[rows, rows] - eq_scores[rows, form_hn]) - (
        source_scores[rows, rows] - source_scores[rows, form_hn]
    )


def load_manifest(query_cache: Path, model: str) -> dict:
    return json.loads((query_cache / f"{model}_manifest.json").read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Same-pool paired comparison of CORA / CORA-wodiv / UIQ.")
    parser.add_argument("--filtered-jsonl", type=Path, default=DEFAULT_FILTERED_JSONL)
    parser.add_argument("--base-cache-dir", type=Path, default=DEFAULT_BASE_CACHE)
    parser.add_argument("--source-cache-dir", type=Path, default=DEFAULT_SOURCE_CACHE)
    parser.add_argument("--query-cache-dir", type=Path, default=DEFAULT_QUERY_CACHE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_ROOT / "query_set_comparison")
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    records = read_records(args.filtered_jsonl)
    rows_all: List[dict] = []

    for model in args.models:
        arrays = load_model_arrays(model, args.base_cache_dir, args.source_cache_dir, len(records))
        manifest = load_manifest(args.query_cache_dir, model)
        idx = np.asarray(manifest["intersection_indices"], dtype=np.int64)
        ids = manifest["audio_ids"]
        datasets = np.asarray(manifest["datasets"])
                                                                           
        for k in range(len(idx)):
            r = records[idx[k]]
            if str(r["audio_id"]) != ids[k] or str(r["dataset"]) != datasets[k]:
                raise SystemExit(f"Manifest/jsonl misalignment at {k}")

        audio = arrays["audio"][idx]
        source_text = arrays["source_text"][idx]
        set_text: Dict[str, Dict[str, np.ndarray]] = {
            "cora": {form: arrays["eq_text"][form][idx] for form in EQ_FORMS}
        }
        for set_name in ("cora_wodiv", "uiq"):
            with np.load(args.query_cache_dir / f"{set_name}_text_{model}.npz") as z:
                set_text[set_name] = {form: z[form] for form in SET_FORMS[set_name]}
                for form, arr in set_text[set_name].items():
                    if arr.shape[0] != len(idx):
                        raise SystemExit(f"{set_name}/{form}: rows {arr.shape[0]} != {len(idx)}")

        pools = [("local", np.flatnonzero(datasets == ds)) for ds in sorted(set(datasets.tolist()))]
        pools.append(("pooled3", np.arange(len(idx))))
        for pool_name, loc in pools:
            src_local = (source_text[loc] @ audio[loc].T).astype(np.float32)
            src_rank = ranks_square(src_local)
            for set_name, forms in SET_FORMS.items():
                for form in forms:
                    text = set_text[set_name][form][loc]
                    eq_local = (text @ audio[loc].T).astype(np.float32)
                    eq_rank = ranks_square(eq_local)
                    comp = tbmd_components(src_local, eq_local)
                    top1 = margin_top1_delta(src_local, eq_local)
                    move = 1.0 - np.sum(source_text[loc] * text, axis=1)
                    for j, gi in enumerate(loc):
                        rows_all.append(
                            {
                                "pool": pool_name,
                                "query_set": set_name,
                                "model": model,
                                "dataset": datasets[gi],
                                "audio_id": ids[gi],
                                "query_form": form,
                                "pool_size": int(loc.size),
                                "source_rank": int(src_rank[j]),
                                "eq_rank": int(eq_rank[j]),
                                "rank_drop": int(eq_rank[j] - src_rank[j]),
                                "delta_move": float(move[j]),
                                "tal": float(comp["tal"][j]),
                                "tbmd_at5": float(comp["tbmd"][j]),
                                "tbmd_top1": float(-top1[j]),
                                "source_hit_at5": bool(src_rank[j] <= 5),
                                "eq_hit_at5": bool(eq_rank[j] <= 5),
                            }
                        )
        print(f"[done] {model}", flush=True)

    frame = pd.DataFrame(rows_all)
    frame.to_csv(args.output_dir / "pairwise_long.csv", index=False)

                                                                            
    def agg(g: pd.DataFrame) -> pd.Series:
        src_hit = g["source_hit_at5"].to_numpy()
        rd = g["rank_drop"].to_numpy()
        return pd.Series(
            {
                "N": len(g),
                "mean_rank_drop": rd.mean(),
                "median_rank_drop": float(np.median(rd)),
                "rd_p90": float(np.percentile(rd, 90)),
                "worsened_pct": 100.0 * (rd > 0).mean(),
                "source_R@1": 100.0 * (g["source_rank"] <= 1).mean(),
                "source_R@5": 100.0 * src_hit.mean(),
                "source_R@10": 100.0 * (g["source_rank"] <= 10).mean(),
                "source_MRR": float((1.0 / g["source_rank"]).mean()),
                "eq_R@1": 100.0 * (g["eq_rank"] <= 1).mean(),
                "eq_R@5": 100.0 * g["eq_hit_at5"].mean(),
                "eq_R@10": 100.0 * (g["eq_rank"] <= 10).mean(),
                "eq_MRR": float((1.0 / g["eq_rank"]).mean()),
                "mean_rd_given_source_hit5": float(rd[src_hit].mean()) if src_hit.any() else float("nan"),
                "mean_rd_given_source_miss5": float(rd[~src_hit].mean()) if (~src_hit).any() else float("nan"),
            }
        )

    def summarize_pool(sub: pd.DataFrame, tag: str) -> dict[str, pd.DataFrame]:
        out = {
            "by_set": sub.groupby("query_set").apply(agg, include_groups=False).reset_index(),
            "by_set_form": sub.groupby(["query_set", "query_form"]).apply(agg, include_groups=False).reset_index(),
            "by_set_dataset": sub.groupby(["query_set", "dataset"]).apply(agg, include_groups=False).reset_index(),
            "by_set_model": sub.groupby(["query_set", "model"]).apply(agg, include_groups=False).reset_index(),
        }
        for name, table in out.items():
            table.to_csv(args.output_dir / f"summary_{name}_{tag}.csv", index=False)
        return out

    local = frame[frame["pool"] == "local"].reset_index(drop=True)
    pooled3 = frame[frame["pool"] == "pooled3"].reset_index(drop=True)
    sums_local = summarize_pool(local, "local")
    sums_pooled3 = summarize_pool(pooled3, "pooled3")

    def corr_tables(sub: pd.DataFrame, tag: str) -> pd.DataFrame:
        from common import spearman

        corr_rows = []
        groupings = [
            ("query_set", ["query_set"]),
            ("query_set_form", ["query_set", "query_form"]),
            ("query_set_dataset", ["query_set", "dataset"]),
            ("query_set_model", ["query_set", "model"]),
        ]
        for level, by in groupings:
            for keys, g in sub.groupby(by):
                keys = keys if isinstance(keys, tuple) else (keys,)
                for metric in METRICS:
                    corr_rows.append(
                        {
                            "level": level,
                            **dict(zip(by, keys)),
                            "metric": metric,
                            "N": len(g),
                            "pearson_r_with_rank_drop": pearson(g[metric].to_numpy(), g["rank_drop"].to_numpy()),
                            "spearman_r_with_rank_drop": spearman(g[metric].to_numpy(), g["rank_drop"].to_numpy()),
                        }
                    )
        table = pd.DataFrame(corr_rows)
        table.to_csv(args.output_dir / f"correlations_{tag}.csv", index=False)
        return table

    corr = corr_tables(local, "local")
    corr_tables(pooled3, "pooled3")

                                                                            
                                                                           
                                                                           
                                                                           
    rng = np.random.default_rng(SEED)
    from scipy.stats import wilcoxon

    def paired_table(sub: pd.DataFrame, tag: str) -> pd.DataFrame:
        item_macro = (
            sub.groupby(["query_set", "dataset", "audio_id"])["rank_drop"].mean().reset_index()
        )
        pivot = item_macro.pivot_table(
            index=["dataset", "audio_id"], columns="query_set", values="rank_drop"
        ).dropna()
        comparisons = [("cora", "uiq"), ("cora", "cora_wodiv"), ("cora_wodiv", "uiq")]
        paired_rows = []
        for a, b in comparisons:
            diff = (pivot[a] - pivot[b]).to_numpy()
            boots = np.array([rng.choice(diff, size=diff.size, replace=True).mean() for _ in range(N_BOOT)])
            lo, hi = np.percentile(boots, [2.5, 97.5])
            try:
                wp = float(wilcoxon(diff, zero_method="wilcox").pvalue)
            except ValueError:
                wp = float("nan")
            paired_rows.append(
                {
                    "comparison": f"{a} - {b}",
                    "N_item_clusters": diff.size,
                    "mean_diff_macro_rd": float(diff.mean()),
                    "boot95_lo": float(lo),
                    "boot95_hi": float(hi),
                    "wilcoxon_p": wp,
                }
            )
        table = pd.DataFrame(paired_rows)
                                                             
        order = np.argsort(table["wilcoxon_p"].to_numpy())
        m = len(table)
        holm = np.empty(m)
        running = 0.0
        for rank_i, oi in enumerate(order):
            adj = (m - rank_i) * table["wilcoxon_p"].iloc[oi]
            running = max(running, min(1.0, adj))
            holm[oi] = running
        table["wilcoxon_p_holm"] = holm
        table.to_csv(args.output_dir / f"paired_set_differences_{tag}.csv", index=False)
        return table

    paired_table(local, "local")
    paired_table(pooled3, "pooled3")

                                                                            
    mapped_rows = []
    for cora_form, uiq_form in MAPPED_FORMS:
        a = local[(local["query_set"] == "cora") & (local["query_form"] == cora_form)]
        b = local[(local["query_set"] == "uiq") & (local["query_form"] == uiq_form)]
        key = ["dataset", "audio_id"]
        am = a.groupby(key)["rank_drop"].mean().to_frame("cora_rd")
        bm = b.groupby(key)["rank_drop"].mean().to_frame("uiq_rd")
        m = am.join(bm, how="inner")
        diff = (m["cora_rd"] - m["uiq_rd"]).to_numpy()
        boots = np.array([rng.choice(diff, size=diff.size, replace=True).mean() for _ in range(N_BOOT)])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        mapped_rows.append(
            {
                "cora_form": cora_form,
                "uiq_form": uiq_form,
                "N_item_clusters": diff.size,
                "cora_mean_rd": float(m["cora_rd"].mean()),
                "uiq_mean_rd": float(m["uiq_rd"].mean()),
                "mean_diff": float(diff.mean()),
                "boot95_lo": float(lo),
                "boot95_hi": float(hi),
            }
        )
    pd.DataFrame(mapped_rows).to_csv(args.output_dir / "mapped_form_comparison.csv", index=False)



if __name__ == "__main__":
    main()
