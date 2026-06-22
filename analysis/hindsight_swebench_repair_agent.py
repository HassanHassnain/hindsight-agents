"""Run Hindsight's general SWE-bench repair agent.

This is a thin wrapper around ``python -m hindsight.eval.swebench_repair_agent`` so the
analysis commands live next to the existing SWE-bench forensic scripts.
"""

from hindsight.eval.swebench_repair_agent import main


if __name__ == "__main__":
    main()
