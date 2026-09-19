from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/embed_eq_renew_caches.py"),
            "--eq-jsonl",
            str(ROOT / "data/cora/test/eq_by_clip.filtered.jsonl"),
            "--audio-dir",
            str(ROOT / "data/cora/test/audio"),
            "--only",
            "laion",
            "msclap",
            "m2d",
            "mga",
            *sys.argv[1:],
        ],
        cwd=ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()
