from experiments.dispatch import run
import sys


if __name__ == "__main__":
    run("scripts/experiments/candidate_pool_metrics.py", "candidate_pool_evaluation", sys.argv[1:], filtered=True)
