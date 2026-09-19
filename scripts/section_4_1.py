import argparse
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FORMS = ("key_phrase", "statement", "question", "command", "indirect")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "data/cora/test/eq_by_clip.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "data/cora/test/eq_by_clip.filtered.jsonl")
    args = parser.parse_args()
    records = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    kept = []
    excluded = Counter()
    for record in records:
        queries = record.get("generated_queries") or {}
        if str(record.get("source_caption") or "").strip() and all(
            str(queries.get(form) or "").strip() for form in FORMS
        ):
            kept.append(record)
        else:
            excluded[str(record.get("dataset") or record.get("dataset_slug") or "unknown")] += 1
    if len(records) != 3367 or len(kept) != 3305:
        raise ValueError(f"Expected 3,367 test items and 3,305 complete items; found {len(records)} and {len(kept)}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in kept),
        encoding="utf-8",
    )
    print({"test_items": len(records), "retained_items": len(kept), "excluded_by_dataset": dict(excluded)})


if __name__ == "__main__":
    main()
