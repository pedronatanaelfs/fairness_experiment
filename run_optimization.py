"""Run evolutionary search, in-memory enumeration or an enumeration cost benchmark."""

import argparse
import json
import platform
import time
from copy import deepcopy
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_pareto import nondominated_mask
from decisions import MAX_EXHAUSTIVE_DECISIONS, enumerate_decisions
from evaluation import evaluate_run_directory
from main import load_config
from network import build_network
from optimization import (
    Evaluator,
    ScheduleEncoding,
    benchmark,
    describe_duration,
    effective_gene_probability,
    objective_columns,
    objective_differences,
    run_search,
    select_final,
    validate_settings,
)
from run_enumeration import apply_decision
from simulation import run_simulation, save_results


def package_versions() -> dict:
    return {
        "python": platform.python_version(),
        **{name: version(name) for name in ("numpy", "pandas", "wntr", "pymoo")},
    }


def final_population_table(algorithm, encoding: ScheduleEncoding, archive: pd.DataFrame) -> pd.DataFrame:
    """List the final population with feasibility and nondominance among feasible members."""
    keys = [encoding.key(x) for x in algorithm.pop.get("X")]
    violation = algorithm.pop.get("CV")[:, 0]
    feasible = violation <= 0.0
    nondominated = np.zeros(len(keys), dtype=bool)

    if feasible.any():
        nondominated[feasible] = nondominated_mask(algorithm.pop.get("F")[feasible])

    ids = archive.set_index("chromosome")["decision_id"]
    return pd.DataFrame({
        "decision_id": [ids[key] for key in keys],
        "chromosome": keys,
        "constraint_violation": violation,
        "feasible_in_search": feasible,
        "nondominated_feasible": nondominated,
    })


def save_selected_outputs(
    directory: Path,
    config: dict,
    encoding: ScheduleEncoding,
    archive: pd.DataFrame,
    selection: pd.DataFrame,
) -> list[dict]:
    """Re-simulate selected candidates, save detailed outputs and check reproduction."""
    stored_rows = archive.set_index("decision_id")
    selected_ids = selection.loc[
        selection["selection_status"].eq("selected"), "decision_id"
    ].unique()
    checks = []

    for decision_id in selected_ids:
        stored = stored_rows.loc[decision_id]
        case_config = apply_decision(config, encoding.decode(stored["chromosome"]))
        network = build_network(case_config)
        run_directory = save_results(
            network=network,
            results=run_simulation(network),
            config=case_config,
            output_root=directory / "selected" / decision_id,
        )

        # Saved files must reproduce the in-memory row used during search.
        saved = evaluate_run_directory(run_directory, case_config)
        differences = [
            abs(float(value) - float(stored[column]))
            for column, value in saved.items()
            if isinstance(value, float)
        ]
        checks.append({
            "decision_id": decision_id,
            "result_directory": run_directory.relative_to(directory).as_posix(),
            "max_abs_difference": max(differences),
            "reproduced": max(differences) <= 1e-9,
        })

    return checks


def main() -> None:
    project_directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=project_directory / "config.json",
        help="Experiment configuration file with an 'optimization' section.",
    )
    parser.add_argument("--seed", type=int, help="Override optimization.seed.")
    parser.add_argument("--budget", type=int, help="Override optimization.termination.budget.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--benchmark",
        type=int,
        metavar="N",
        help="Time N random decisions, estimate enumeration cost and exit.",
    )
    mode.add_argument(
        "--enumerate",
        action="store_true",
        help="Evaluate every decision in memory with the shared evaluator.",
    )
    parser.add_argument(
        "--allow-large",
        action="store_true",
        help=f"Allow --enumerate above {MAX_EXHAUSTIVE_DECISIONS} decisions.",
    )
    args = parser.parse_args()

    config = load_config(args.config)

    if "optimization" not in config:
        parser.error(f"{args.config} has no 'optimization' section.")

    # Record command-line overrides in the configuration snapshot.
    settings = deepcopy(config["optimization"])

    if args.seed is not None:
        settings["seed"] = args.seed

    if args.budget is not None:
        settings["termination"]["budget"] = args.budget

    config["optimization"] = settings

    try:
        validate_settings(settings)
        encoding = ScheduleEncoding(config)
    except ValueError as error:
        parser.error(str(error))

    evaluator = Evaluator(config, encoding, settings["fairness"])
    objectives_by_dm = settings["objectives_by_dm"]
    objectives = objective_columns(objectives_by_dm)
    differences = objective_differences(config, objectives_by_dm)

    print(f"Configuration: {args.config}")
    print(f"Decision space: {encoding.size:,} decisions ({encoding.n_var} binary genes)")
    print(
        f"Objectives: {len(objectives)} across {len(objectives_by_dm)} DMs "
        f"({', '.join(f'{dm}: {len(columns)}' for dm, columns in objectives_by_dm.items())})"
    )

    for label in ("omitted", "added"):
        if differences[label]:
            print(f"Note: objectives {label} relative to the default set: {differences[label]}")

    print(f"Search constraints: {len(evaluator.constraint_names)} "
          f"(fairness mode: {settings['fairness']['search_mode']})")

    if args.benchmark is not None:
        if args.benchmark < 1:
            parser.error("--benchmark must be a positive integer.")

        result = benchmark(evaluator, args.benchmark, settings["seed"])
        print(json.dumps(result, indent=2))
        print(
            "Estimated serial enumeration time: "
            f"{describe_duration(result['estimated_serial_enumeration_seconds'])}"
        )
        return

    if args.enumerate and encoding.size > MAX_EXHAUSTIVE_DECISIONS and not args.allow_large:
        parser.error(
            f"{encoding.size:,} decisions exceed {MAX_EXHAUSTIVE_DECISIONS}. "
            "Use --benchmark to estimate the cost or pass --allow-large."
        )

    if settings["algorithm"]["name"] == "nsga2" and len(objectives) > 3 and not args.enumerate:
        print(
            f"Note: NSGA-II ranks by Pareto dominance and crowding; with {len(objectives)} "
            "objectives most candidates become mutually nondominated (see README)."
        )

    started = datetime.now(timezone.utc)
    start = time.perf_counter()
    algorithm = None
    history = pd.DataFrame()

    if args.enumerate:
        run_mode = "enumeration"

        for index, decision in enumerate(enumerate_decisions(config), start=1):
            evaluator.evaluate(encoding.encode(decision), decision_id=f"case_{index:03d}")
    else:
        run_mode = "search"
        algorithm, history = run_search(evaluator, settings)

    archive = evaluator.archive_table()
    selection_settings = settings["final_selection"]
    candidates = archive
    reference_set = "all_evaluated" if args.enumerate else "archive"

    if algorithm is not None:
        population = final_population_table(algorithm, encoding, archive)

        if selection_settings["candidate_set"] == "final_population":
            candidates = archive.loc[archive["chromosome"].isin(population["chromosome"])]
            reference_set = "final_population"

    selection = select_final(
        candidates,
        objectives_by_dm,
        selection_settings["methods"],
        reference_set,
    )

    timestamp = started.strftime("%Y%m%dT%H%M%S_%fZ")
    prefix = "memory_enumeration" if args.enumerate else "optimization"
    directory = project_directory / "results" / f"{prefix}_{timestamp}"
    directory.mkdir(parents=True, exist_ok=False)

    archive.to_csv(directory / "evaluated_candidates.csv", index=False)
    selection.to_csv(directory / "final_selection.csv", index=False)

    if algorithm is not None:
        population.to_csv(directory / "final_population.csv", index=False)
        history.to_csv(directory / "history.csv", index=False)

    with (directory / "config.json").open("w", encoding="utf-8") as config_file:
        json.dump(config, config_file, indent=2, ensure_ascii=False)

    selected_outputs = []

    if settings["detailed_outputs"] == "selected":
        selected_outputs = save_selected_outputs(
            directory, config, encoding, archive, selection
        )

    run_info = {
        "mode": run_mode,
        "config_path": str(args.config),
        "started_utc": started.isoformat(),
        "wall_seconds": time.perf_counter() - start,
        "decision_space_size": encoding.size,
        "genes": encoding.gene_names,
        "fixed_valves": encoding.fixed_valves,
        "objectives_by_dm": objectives_by_dm,
        "objective_differences_from_default": differences,
        "search_constraints": evaluator.constraint_names,
        "constraint_scales": evaluator.constraint_scales,
        "fairness": settings["fairness"],
        "algorithm": settings["algorithm"],
        "crossover": settings["crossover"],
        "mutation": {
            **settings["mutation"],
            "effective_gene_probability": effective_gene_probability(settings, encoding.n_var),
        },
        "termination": settings["termination"],
        "seed": settings["seed"],
        "generations": len(history),
        "stats": evaluator.stats,
        "final_selection": {**selection_settings, "reference_set": reference_set},
        "selected_outputs": selected_outputs,
        "versions": package_versions(),
    }

    with (directory / "run_info.json").open("w", encoding="utf-8") as info_file:
        json.dump(run_info, info_file, indent=2)

    stats = evaluator.stats
    print(
        f"\n{stats['evaluation_requests']} evaluation requests, "
        f"{stats['unique_simulations']} unique simulations, "
        f"{stats['cache_hits']} cache hits, "
        f"{stats['simulation_failures']} simulation failures, "
        f"{stats['evaluation_seconds']:.1f} s evaluating"
    )
    print(f"Feasible candidates in search: {int(archive['feasible_in_search'].sum())}/{len(archive)}")
    print(f"\nFinal selection ({reference_set}):")
    shown = [column for column in ("method", "selection_status", "decision_id", "score_nash",
                                   "meets_all_local_floors") if column in selection.columns]
    print(selection[shown].to_string(index=False))
    print(f"\nResults saved to: {directory}")


if __name__ == "__main__":
    main()
