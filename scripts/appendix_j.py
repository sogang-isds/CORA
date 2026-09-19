from paper.dispatch import run
import sys


if __name__ == "__main__":
    run("scripts/run_source_caption_projection_analysis.py", "appendix_j", sys.argv[1:], filtered=True)
