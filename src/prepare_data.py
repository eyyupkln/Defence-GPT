"""Run all data preparation steps in order.

Run: python -m src.prepare_data --seed 42
"""

import argparse
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed = str(args.seed)
    steps = [
        ["src.generate_data", "--seed", seed],
        ["src.add_noise", "--seed", seed],
        ["src.clean_data"],
        ["src.measure_cleaning"],
        ["src.split_data", "--seed", seed],
        ["src.data_stats", "--seed", seed],
    ]
    for step in steps:
        print(f"\n== python -m {' '.join(step)}", flush=True)
        subprocess.run([sys.executable, "-m", *step], check=True)  # stop if a step fails


if __name__ == "__main__":
    main()
