from paper.dispatch import run
import sys


if __name__ == "__main__":
    run("scripts/run_source_caption_anchor_diagnostic.py", "appendix_f", sys.argv[1:], filtered=True)
