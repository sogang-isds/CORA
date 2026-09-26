import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold


ROOT = Path(__file__).resolve().parents[1]
FEATURE_SETS = (
    ("additive", ()),
    ("model_dataset", ("model_dataset",)),
    ("pairwise", ("model_dataset", "model_query", "dataset_query")),
    ("full_cell", ("model_dataset", "model_query", "dataset_query", "model_dataset_query")),
)


def make_features(row: tuple, interactions: tuple[str, ...]) -> dict[str, str]:
    model, dataset, query = row
    features = {"model": model, "dataset": dataset, "query_form": query}
    values = {
        "model_dataset": f"{model}|{dataset}",
        "model_query": f"{model}|{query}",
        "dataset_query": f"{dataset}|{query}",
        "model_dataset_query": f"{model}|{dataset}|{query}",
    }
    features.update({key: values[key] for key in interactions})
    return features


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "results/candidate_pool_evaluation/pairwise_long.csv")
    parser.add_argument("--pool", choices=("global", "local"), default="global")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/rankdrop_interactions")
    args = parser.parse_args()

    frame = pd.read_csv(args.input)
    frame = frame.loc[frame["pool"] == args.pool].reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"No rows for candidate pool {args.pool}")
    target = frame["rank_drop"].to_numpy(dtype=np.float64)
    groups = (frame["dataset"].astype(str) + "::" + frame["audio_id"].astype(str)).to_numpy()
    if np.unique(groups).size < args.folds:
        raise ValueError("Not enough audio items for grouped cross-validation")
    categories = list(frame[["model", "dataset", "query_form"]].astype(str).itertuples(index=False, name=None))
    splits = list(GroupKFold(n_splits=args.folds).split(np.arange(len(frame)), target, groups))

    results = []
    predictions = frame[["pool", "model", "dataset", "audio_id", "query_form", "rank_drop"]].copy()
    for name, interactions in FEATURE_SETS:
        features = [make_features(row, interactions) for row in categories]
        predicted = np.empty(len(frame), dtype=np.float64)
        for train, test in splits:
            vectorizer = DictVectorizer(sparse=True)
            x_train = vectorizer.fit_transform([features[i] for i in train])
            x_test = vectorizer.transform([features[i] for i in test])
            estimator = Ridge(alpha=args.alpha, solver="lsqr")
            estimator.fit(x_train, target[train])
            predicted[test] = estimator.predict(x_test)
        pearson = float(np.corrcoef(target, predicted)[0, 1])
        spearman = float(spearmanr(target, predicted).statistic)
        results.append({"feature_set": name, "pool": args.pool, "n": len(frame), "pearson_r": pearson, "spearman_rho": spearman})
        predictions[name] = predicted

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(args.output_dir / "interaction_correlations.csv", index=False)
    predictions.to_csv(args.output_dir / "interaction_predictions.csv", index=False)


if __name__ == "__main__":
    main()
