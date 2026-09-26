from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
FILTERED = ROOT / "data/cora/test/eq_by_clip.filtered.jsonl"


def run(script: str, output: str, args: list[str], filtered: bool = False) -> None:
    command = [sys.executable, str(ROOT / script)]
    if filtered:
        command.extend(["--eq-jsonl", str(FILTERED)])
    command.extend(["--output-dir", str(ROOT / "results" / output)])
    command.extend(args)
    subprocess.run(command, cwd=ROOT, check=True)
