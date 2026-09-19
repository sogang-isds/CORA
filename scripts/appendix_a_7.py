from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
FILTERED = ROOT / "data/cora/test/eq_by_clip.filtered.jsonl"


def main() -> None:
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/paper/embed_same_pool_queries.py"),
            "--filtered-jsonl",
            str(FILTERED),
        ],
        cwd=ROOT,
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/paper/same_pool_comparison.py"),
            "--filtered-jsonl",
            str(FILTERED),
            "--output-dir",
            str(ROOT / "results/appendix_a_7"),
            *sys.argv[1:],
        ],
        cwd=ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()
