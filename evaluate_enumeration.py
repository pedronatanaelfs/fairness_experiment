import argparse
import json
from pathlib import Path

import pandas as pd

from evaluation import evaluate_run_directory
from main import load_config


def evaluate_case(batch_directory: Path, record: dict) -> dict:
    """Build one evaluation row from a recorded simulation attempt."""
    row = {
        "decision_id": record["decision_id"],
        "status": record["status"],
        "result_directory": record["result_directory"],
        "error": record["error"],
    }

    # Store the pump commands in block order and each valve position by ID.
    for block, command in enumerate(record["pump_schedule_by_block"], start=1):
        row[f"pump_block_{block}"] = command

    for valve_id, position in record["valve_positions"].items():
        row[f"valve_{valve_id}"] = position

    if record["status"] != "simulated":
        return row

    run_directory = batch_directory / record["result_directory"]
    config = load_config(run_directory / "config.json")

    # Use the same row builder as the in-memory optimization evaluator.
    row.update(evaluate_run_directory(run_directory, config))

    return row


def main() -> None:
    """Evaluate the cases listed in an enumeration batch manifest."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument(
        "batch_directory",
        type=Path,
        help="Enumeration batch directory containing manifest.jsonl.",
    )
    args = parser.parse_args()

    manifest_path = args.batch_directory / "manifest.jsonl"

    with manifest_path.open(encoding="utf-8") as manifest:
        rows = [
            evaluate_case(args.batch_directory, json.loads(line))
            for line in manifest
            if line.strip()
        ]

    if not rows:
        parser.error("The manifest contains no simulation attempts.")

    output_path = args.batch_directory / "enumeration_summary.csv"
    pd.DataFrame(rows).to_csv(output_path, index=False)

    print(f"Cases recorded: {len(rows)}")
    print(f"Summary saved to: {output_path}")


if __name__ == "__main__":
    main()