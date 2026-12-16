import json
import subprocess
import sys
from copy import deepcopy
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from statistics import mean, pstdev

import pandas as pd

from decisions import enumerate_decisions
from main import load_config
from network import build_network
from run_enumeration import apply_decision
from simulation import run_simulation, save_results


BASE_ELEVATIONS = {
    "A1": 5.0, "A2": 12.0, "A3": 18.0,
    "B1": 5.0, "B2": 12.0, "B3": 18.0,
}
ELEVATION_STEPS_M = (0, 1, 2, 3, 4, 6, 8)
VARIATION_LEVELS = {
    0: "reference",
    1: "low", 2: "low",
    3: "medium", 4: "medium",
    6: "high", 8: "high",
}


def max_elevation_increase(elevations: dict[str, float]) -> float:
    """Return the largest increase from the reference elevation at any point."""
    return max(
        elevations[node_id] - BASE_ELEVATIONS[node_id]
        for node_id in BASE_ELEVATIONS
    )


def make_scenarios() -> dict[str, dict[str, float]]:
    """Build the elevation scenarios in increasing order of maximum uplift."""
    scenarios = {"reference": BASE_ELEVATIONS.copy()}

    # Raise the two high points independently across the full grid.
    for delta_a, delta_b in product(ELEVATION_STEPS_M, repeat=2):
        if delta_a == delta_b == 0:
            continue

        scenario = f"uplift_A3_{delta_a}_B3_{delta_b}"
        scenarios[scenario] = dict(
            BASE_ELEVATIONS,
            A3=BASE_ELEVATIONS["A3"] + delta_a,
            B3=BASE_ELEVATIONS["B3"] + delta_b,
        )

    # Raise each target while preserving its group's mean elevation.
    target_sets = (
        ("A2",), ("B2",), ("A2", "B2"),
        ("A3",), ("B3",), ("A3", "B3"),
    )
    for targets in target_sets:
        for delta in ELEVATION_STEPS_M[1:]:
            elevations = BASE_ELEVATIONS.copy()

            for target in targets:
                group = target[0]
                for index in (1, 2, 3):
                    node_id = f"{group}{index}"
                    elevations[node_id] += delta if node_id == target else -delta / 2

            target_label = "_".join(targets)
            scenarios[f"redistribute_{target_label}_{delta}"] = elevations

    return dict(sorted(
        scenarios.items(),
        key=lambda item: max_elevation_increase(item[1]),
    ))


def simulate_scenario(config: dict, directory: Path) -> None:
    """Run every decision and write the manifest used by the evaluators."""
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )

    with (directory / "manifest.jsonl").open("w", encoding="utf-8") as manifest:
        for index, decision in enumerate(enumerate_decisions(config), start=1):
            case_id = f"case_{index:03d}"
            case_config = apply_decision(config, decision)
            network = build_network(case_config)
            record = {
                "decision_id": case_id,
                **decision,
                "status": "simulated",
                "result_directory": None,
                "error": None,
            }

            try:
                results = run_simulation(network)
            except RuntimeError as error:
                record["status"] = "simulation_error"
                record["error"] = str(error)
            else:
                result_directory = save_results(
                    network=network,
                    results=results,
                    config=case_config,
                    output_root=directory / case_id,
                )
                record["result_directory"] = result_directory.relative_to(
                    directory
                ).as_posix()

            manifest.write(json.dumps(record) + "\n")


def run_analysis(project: Path, script: str, directory: Path, *options: str) -> None:
    """Run an existing analysis command with the current Python environment."""
    subprocess.run(
        [sys.executable, str(project / script), str(directory), *options],
        check=True,
    )


def main() -> None:
    project = Path(__file__).resolve().parent
    base_config = load_config(project / "config.json")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    campaign = project / "results" / f"campaign_{timestamp}"

    for scenario, elevations in make_scenarios().items():
        print(f"\nScenario: {scenario}", flush=True)
        config = deepcopy(base_config)
        nodes = {node["id"]: node for node in config["network"]["junctions"]["items"]}

        for node_id, elevation in elevations.items():
            nodes[node_id]["elevation_m"] = elevation

        directory = campaign / scenario
        simulate_scenario(config, directory)
        run_analysis(project, "evaluate_enumeration.py", directory)

        evaluated = pd.read_csv(directory / "enumeration_summary.csv")
        terminal_storage = evaluated.get(
            "meets_terminal_storage_requirement", pd.Series(dtype=bool)
        )
        eligible_count = int(terminal_storage.eq(True).sum())
        protected_count = 0

        if eligible_count:
            run_analysis(project, "analyze_pareto.py", directory)
            run_analysis(project, "rank_decisions.py", directory)
            run_analysis(
                project, "compare_local_service.py", directory,
                "--pressure-floor", "0.55", "--volume-floor", "0.85",
            )

            local = pd.read_csv(directory / "local_service_analysis.csv")
            protected_count = int(local["meets_all_local_floors"].eq(True).sum())
            selection = pd.read_csv(directory / "selection_comparison.csv")
            selection["selection_status"] = "selected"

            # Record the absence of a protected operation explicitly.
            if protected_count == 0:
                selection = pd.concat(
                    [selection, pd.DataFrame([{
                        "method": "nash_with_floors",
                        "selection_status": "no_operation_meets_floors",
                    }])],
                    ignore_index=True,
                )
        else:
            selection = pd.DataFrame([{
                "selection_status": "no_eligible_operations",
            }])

        selection.insert(0, "scenario", scenario)
        selection["attempted_operations"] = len(evaluated)
        selection["simulated_operations"] = int(evaluated["status"].eq("simulated").sum())
        selection["eligible_operations"] = eligible_count
        selection["operations_meeting_floors"] = protected_count

        # Record the scenario intensity and the actual elevation distribution.
        max_increase_m = max_elevation_increase(elevations)
        selection["scenario_family"] = scenario.split("_", maxsplit=1)[0]
        selection["variation_level"] = VARIATION_LEVELS[max_increase_m]
        selection["max_elevation_increase_m"] = max_increase_m
        selection["mean_elevation_m"] = mean(elevations.values())
        selection["elevation_std_m"] = pstdev(elevations.values())

        for node_id, elevation in elevations.items():
            selection[f"elevation_{node_id}_m"] = elevation

        # Save each completed scenario so its comparison can be recovered.
        selection.to_csv(directory / "scenario_summary.csv", index=False)

    summaries = [
        pd.read_csv(campaign / scenario / "scenario_summary.csv")
        for scenario in make_scenarios()
    ]
    output = campaign / "campaign_summary.csv"
    pd.concat(summaries, ignore_index=True).to_csv(output, index=False)
    print(f"\nCampaign summary saved to: {output}")


if __name__ == "__main__":
    main()