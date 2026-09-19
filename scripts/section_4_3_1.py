from paper.dispatch import run
import sys


if __name__ == "__main__":
    run("scripts/paper/candidate_pool_metrics.py", "section_4_3_1", sys.argv[1:], filtered=True)
