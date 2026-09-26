from experiments.dispatch import run
import sys


if __name__ == "__main__":
    run("scripts/run_tbmd_guided_view_intervention.py", "tbmd_view_intervention", sys.argv[1:], filtered=True)
