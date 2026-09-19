from paper.dispatch import run
import sys


if __name__ == "__main__":
    run("scripts/run_rankdrop_token_saliency.py", "appendix_h", sys.argv[1:], filtered=True)
