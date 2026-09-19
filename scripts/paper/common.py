                      

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path
from typing import Dict, List, Mapping

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"

MODELS = ("laion", "msclap", "m2d", "mga")
EQ_FORMS = ("key_phrase", "statement", "question", "command", "indirect")
SOURCE = "source_caption"

DEFAULT_EQ_JSONL = REPO_ROOT / "data" / "cora" / "test" / "eq_by_clip.jsonl"
DEFAULT_AUDIO_DIR = REPO_ROOT / "data" / "cora" / "test" / "audio"
DEFAULT_BASE_CACHE = REPO_ROOT / "results" / "eq_renew" / "vanilla_multiclap_eq_embedding_cache"
DEFAULT_SOURCE_CACHE = REPO_ROOT / "results" / "eq_renew" / "single_model_invariance_embedding_cache"
DEFAULT_OUT_ROOT = REPO_ROOT / "results" / "sections"


def load_released_module(stem: str):
    path = SCRIPTS_DIR / f"{stem}.py"
    spec = importlib.util.spec_from_file_location(f"released_{stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load released script: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[f"released_{stem}"] = module
    spec.loader.exec_module(module)
    return module


_released_tbmd = load_released_module("run_tbmd_guided_view_intervention")
_released_anchor = load_released_module("run_source_caption_anchor_diagnostic")

l2 = _released_tbmd.l2
                                                                            
                                                                       
ranks_square = _released_tbmd.ranks_local
topk_non_target = _released_tbmd.topk_non_target
tbmd_components = _released_tbmd.tbmd_components
top1_non_target = _released_anchor.top1_non_target


def read_records(eq_jsonl: Path) -> List[dict]:
    return [json.loads(line) for line in eq_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]


def dataset_labels(records: List[dict]) -> np.ndarray:
    return np.asarray([str(r.get("dataset") or r.get("dataset_slug") or "unknown") for r in records])


def audio_ids(records: List[dict]) -> List[str]:
    return [str(r.get("audio_id", i)) for i, r in enumerate(records)]


def find_one(root: Path, pattern: str) -> Path:
    matches = sorted(root.glob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one {pattern} in {root}; found {len(matches)}")
    return matches[0]


def find_source(source_cache: Path, model: str, n: int) -> Path:
    matches = []
    for path in sorted(source_cache.glob(f"*text_{model}_*.npz")):
        with np.load(path) as z:
            if SOURCE in z.files and z[SOURCE].shape[0] == n:
                matches.append(path)
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one source cache for {model}, n={n}; found {len(matches)}")
    return matches[0]


def load_model_arrays(
    model: str,
    base_cache: Path,
    source_cache: Path,
    n_records: int,
    forms: tuple[str, ...] = EQ_FORMS,
) -> Dict[str, object]:
    text_path = find_one(base_cache, f"*text_{model}_*.npz")
    audio_path = find_one(base_cache, f"*audio_{model}_*.npy")
    with np.load(text_path) as z:
        eq_text = {form: l2(z[form]) for form in forms}
    audio = l2(np.load(audio_path))
    if audio.shape[0] != n_records:
        raise ValueError(
            f"Cache/record mismatch for {model}: audio rows {audio.shape[0]} != jsonl rows {n_records}. "
            "The embedding cache must be built from the same eq_by_clip.jsonl "
            "(the cache builder skips rows with empty query forms; regenerate a "
            "filtered jsonl or rebuild caches so both sides align)."
        )
    with np.load(find_source(source_cache, model, audio.shape[0])) as z:
        source_text = l2(z[SOURCE])
        statement_delta = float(np.max(np.abs(z["statement"] - eq_text["statement"])))
        if statement_delta > 1e-5:
            raise ValueError(f"Cache order mismatch for {model}: {statement_delta}")
    return {"source_text": source_text, "eq_text": eq_text, "audio": audio}


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    import pandas as pd

    xr = pd.Series(np.asarray(x, dtype=np.float64)).rank(method="average").to_numpy()
    yr = pd.Series(np.asarray(y, dtype=np.float64)).rank(method="average").to_numpy()
    return pearson(xr, yr)


def write_csv(path: Path, rows: List[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: List[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
