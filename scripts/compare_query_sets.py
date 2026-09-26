from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
FILTERED = ROOT / "data/cora/test/eq_by_clip.filtered.jsonl"


def main() -> None:
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/experiments/embed_same_pool_queries.py"),
            "--filtered-jsonl",
            str(FILTERED),
        ],
        cwd=ROOT,
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/experiments/same_pool_comparison.py"),
            "--filtered-jsonl",
            str(FILTERED),
            "--output-dir",
            str(ROOT / "results/query_set_comparison"),
            *sys.argv[1:],
        ],
        cwd=ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()
