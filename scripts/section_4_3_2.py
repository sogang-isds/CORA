from paper.dispatch import run
import sys


if __name__ == "__main__":
    run("scripts/run_tbmd_guided_view_intervention.py", "section_4_3_2", sys.argv[1:], filtered=True)
