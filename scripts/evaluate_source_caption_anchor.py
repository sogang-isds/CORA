from experiments.dispatch import run
import sys


if __name__ == "__main__":
    run("scripts/run_source_caption_anchor_diagnostic.py", "source_caption_anchor", sys.argv[1:], filtered=True)
