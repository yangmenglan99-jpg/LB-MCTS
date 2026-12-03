"""Run the LB-MCTS implementation through the shared CASH experiment runner.

Phase one validates the tree state and ask/tell integration with a random legal
proposer.  It intentionally does not call an LLM yet.
"""

import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SHARED_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR), "_shared")
sys.path.insert(0, _SHARED_DIR)

from baselines.core.config import run_method_cli


if __name__ == "__main__":
    run_method_cli("LBMCTS")
