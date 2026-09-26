from experiments.dispatch import run
import sys


if __name__ == "__main__":
    run("scripts/run_external_core_diagnostic.py", "external_retriever_evaluation", sys.argv[1:])
