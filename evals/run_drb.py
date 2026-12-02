"""Deep Research Bench runner wrapper using Open Deep Research harness (T4.5).

Warning: Running the full 100-task Deep Research Bench costs ~$20-$100+ depending on models.
Only execute after explicit user approval (Section 8 Rule 5).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ODR_DIR = Path(__file__).resolve().parent.parent / "baselines" / "open_deep_research"


def main() -> None:
    """Invoke Open Deep Research's Deep Research Bench harness when explicitly requested."""
    parser = argparse.ArgumentParser(
        description="Run Deep Research Bench via Open Deep Research (explicit opt-in)."
    )
    parser.add_argument(
        "--confirm-spend",
        action="store_true",
        help="Required flag confirming user approval for benchmark API spend.",
    )
    args = parser.parse_args()
    if not args.confirm_spend:
        print(
            "Aborted: Deep Research Bench incurs significant API cost ($20-$100+). "
            "Pass --confirm-spend after explicit user approval."
        )
        sys.exit(2)

    eval_script = ODR_DIR / "tests" / "run_evaluate.py"
    if not eval_script.is_file():
        raise FileNotFoundError(f"Open Deep Research harness not found at {eval_script}")

    subprocess.run([sys.executable, str(eval_script)], cwd=str(ODR_DIR), check=True)


if __name__ == "__main__":
    main()
