import argparse
import json
from copy import deepcopy
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path

from decisions import MAX_EXHAUSTIVE_DECISIONS, count_decisions, enumerate_decisions
from main import load_config
from network import build_network
from simulation import run_simulation, save_results


def apply_decision(base_config: dict, decision: dict) -> dict:
    """Create an independent simulation configuration for one decision."""
    config = deepcopy(base_config)
    network_config = config["network"]

    # Apply the pump commands in chronological block order.
    network_config["pump"]["schedule_by_block"] = list(
        decision["pump_schedule_by_block"]
    )

    # Match each valve position to its valve identifier.
    for valve in network_config.get("valves", {}).get("items", []):
        valve["position"] = decision["valve_positions"][valve["id"]]

    return config


def main() -> None:
    """Simulate candidate decisions and record the outcome of each attempt."""
    project_directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument(
        "--limit",
        type=int,
        help="Maximum number of decisions to simulate.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=project_directory / "config.json",
        help="Experiment configuration file.",
    )
    parser.add_argument(
        "--allow-large",
        action="store_true",
        help=f"Allow exhaustive runs above {MAX_EXHAUSTIVE_DECISIONS} decisions.",
    )
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer.")

    base_config = load_config(args.config)
    total_decisions = count_decisions(base_config)

    if (
        args.limit is None
        and total_decisions > MAX_EXHAUSTIVE_DECISIONS
        and not args.allow_large
    ):
        parser.error(
            f"{args.config} defines {total_decisions:,} decisions. "
            "Use --limit, --allow-large, or estimate the cost with "
            "'python run_optimization.py --config ... --benchmark 20'."
        )

    decisions = enumerate_decisions(base_config)

    if args.limit is not None:
        decisions = islice(decisions, args.limit)

    # Give each batch a separate directory for its manifest and results.
    batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    batch_directory = project_directory / "results" / f"enumeration_{batch_id}"
    batch_directory.mkdir(parents=True, exist_ok=False)

    manifest_path = batch_directory / "manifest.jsonl"

    with manifest_path.open("w", encoding="utf-8") as manifest:
        for index, decision in enumerate(decisions, start=1):
            decision_id = f"case_{index:03d}"
            config = apply_decision(base_config, decision)
            network = build_network(config)

            # Keep the decision and its outcome together for later evaluation.
            record = {
                "decision_id": decision_id,
                **decision,
                "status": "simulated",
                "result_directory": None,
                "error": None,
            }

            # Record solver runtime errors and continue with the next decision.
            try:
                results = run_simulation(network)
            except RuntimeError as error:
                record["status"] = "simulation_error"
                record["error"] = str(error)
            else:
                run_directory = save_results(
                    network=network,
                    results=results,
                    config=config,
                    output_root=batch_directory / decision_id,
                )
                record["result_directory"] = (
                    run_directory.relative_to(batch_directory).as_posix()
                )

            manifest.write(json.dumps(record) + "\n")
            manifest.flush()
            print(f"{decision_id}: {record['status']}", flush=True)

    print(f"Manifest saved to: {manifest_path}")


if __name__ == "__main__":
    main()