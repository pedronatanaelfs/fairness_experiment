"""Compare baseline search, post-hoc floor selection and floor-constrained search across scenarios."""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_concessions import concession_components
from analyze_pareto import nondominated_mask
from compare_local_service import best_score_mask
from decisions import enumerate_decisions
from main import load_config
from optimization import (
    Evaluator,
    ScheduleEncoding,
    objective_columns,
    run_search,
    select_final,
    validate_settings,
)
from rank_decisions import gains_from_front
from run_campaign import make_scenarios


PROJECT = Path(__file__).resolve().parent

# Search runs: each mode is searched once per scenario, algorithm and seed.
SEARCH_MODES = {
    "baseline": "diagnostic",
    "search_floors": "local_floor_constraints",
}

# Compared variants: (archive of the search mode, final-selection rule).
# posthoc_floors reuses the baseline archive, so it costs no extra simulations.
VARIANTS = {
    "baseline": ("baseline", "nash"),
    "posthoc_floors": ("baseline", "nash_with_floors"),
    "search_floors": ("search_floors", "nash_with_floors"),
    "search_floors_nash": ("search_floors", "nash"),
}

SERVICE_COLUMNS = [
    "meets_all_local_floors",
    "points_below_floor",
    "worst_pressure_availability_ratio",
    "worst_volume_service_ratio",
    "score_local_max_min",
]


def apply_scenario(config: dict, scenario: dict) -> dict:
    """Set the scenario elevations and demand scale; leave every other setting unchanged."""
    config = deepcopy(config)
    elevations = make_scenarios()[scenario["elevations"]]

    for junction in config["network"]["junctions"]["items"]:
        junction["elevation_m"] = elevations[junction["id"]]
        junction["base_demand_lps"] *= scenario.get("demand_scale", 1.0)

    config["experiment"]["scenario"] = scenario
    return config


def write_run(directory: Path, config: dict, archive: pd.DataFrame, info: dict, history=None) -> None:
    directory.mkdir(parents=True, exist_ok=False)
    archive.to_csv(directory / "evaluated_candidates.csv", index=False)

    if history is not None:
        history.to_csv(directory / "history.csv", index=False)

    (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (directory / "run_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def screen_job(job: dict) -> dict:
    """Enumerate the small instance of one scenario exactly with the shared evaluator."""
    config = apply_scenario(load_config(PROJECT / job["screen_config"]), job["scenario"])
    encoding = ScheduleEncoding(config)
    evaluator = Evaluator(config, encoding, {**config["optimization"]["fairness"], "search_mode": "diagnostic"})
    start = time.perf_counter()

    for index, decision in enumerate(enumerate_decisions(config), start=1):
        evaluator.evaluate(encoding.encode(decision), decision_id=f"case_{index:03d}")

    archive = evaluator.archive_table()
    info = {"stats": evaluator.stats, "wall_seconds": time.perf_counter() - start}
    directory = Path(job["directory"])
    write_run(directory, config, archive, info)
    # Return only the path; archives are large and are reloaded by the parent.
    return {"scenario": job["scenario"]["name"], "directory": str(directory)}


def search_job(job: dict) -> dict:
    """Run one search with the scenario, algorithm, fairness mode, seed and budget of the job."""
    config = apply_scenario(load_config(PROJECT / job["search_config"]), job["scenario"])
    settings = deepcopy(config["optimization"])
    settings["algorithm"].update(job["algorithm_settings"])
    settings["fairness"]["search_mode"] = SEARCH_MODES[job["mode"]]
    settings["termination"] = dict(job["termination"])
    settings["seed"] = job["seed"]
    config["optimization"] = settings
    validate_settings(settings)

    evaluator = Evaluator(config, ScheduleEncoding(config), settings["fairness"])
    start = time.perf_counter()
    _, history = run_search(evaluator, settings, report=lambda message: None)
    archive = evaluator.archive_table()
    info = {
        "stats": evaluator.stats,
        "wall_seconds": time.perf_counter() - start,
        "generations": len(history),
        "search_constraints": evaluator.constraint_names,
    }
    directory = Path(job["directory"])
    write_run(directory, config, archive, info, history)
    return {key: job[key] for key in ("scenario_name", "algorithm", "mode", "seed")} | {
        "directory": str(directory),
        **info,
    }


def feasibility_counts(table: pd.DataFrame) -> dict:
    simulated = table["status"].eq("simulated")
    tank = simulated & table["meets_terminal_storage_requirement"].eq(True)
    floors = table["meets_all_local_floors"].eq(True)
    acceptable = tank & floors
    first = np.flatnonzero(acceptable.to_numpy())
    return {
        "candidates": len(table),
        "simulation_failures": int((~simulated).sum()),
        "tank_feasible": int(tank.sum()),
        "tank_feasible_below_floor": int((tank & ~floors).sum()),
        "acceptable": int(acceptable.sum()),
        # Archive rows are in evaluation order, so this counts unique simulations.
        "simulations_to_first_acceptable": int(first[0]) + 1 if len(first) else None,
    }


def screen_summary(scenario: dict, archive: pd.DataFrame, objectives_by_dm: dict) -> dict:
    """Summarize the exact small-instance outcome of one scenario."""
    row = {"scenario": scenario["name"], **scenario, **feasibility_counts(archive)}
    row.pop("simulations_to_first_acceptable")
    row.pop("name")
    selection = select_final(archive, objectives_by_dm, ["nash", "nash_with_floors"], "all_evaluated")

    for method in ("nash", "nash_with_floors"):
        chosen = selection.loc[selection["method"].eq(method)]
        first = chosen.iloc[0]
        row[f"{method}_status"] = first["selection_status"]

        if first["selection_status"] != "selected":
            continue

        row[f"{method}_winners"] = "|".join(chosen["decision_id"])
        row[f"{method}_score_nash"] = first["score_nash"]

        for column in SERVICE_COLUMNS + ["pumping_cost_usd", "leakage_volume_m3"]:
            row[f"{method}_{column}"] = first[column]

    nash_meets = row.get("nash_meets_all_local_floors")
    row["posthoc_floors_change_selection"] = bool(
        row["nash_with_floors_status"] == "selected" and nash_meets is not None and not nash_meets
    )
    return row


def shared_reference(archives: list[pd.DataFrame], objectives_by_dm: dict):
    """Score the pooled tank-feasible candidates of one scenario on fixed shared references."""
    pooled = pd.concat(archives, ignore_index=True).drop_duplicates("chromosome")
    eligible = pooled.loc[
        pooled["status"].eq("simulated") & pooled["meets_terminal_storage_requirement"].eq(True)
    ].reset_index(drop=True)
    scores = eligible[["chromosome", *SERVICE_COLUMNS, *objective_columns(objectives_by_dm)]].copy()
    summary = {"pooled_candidates": len(pooled), "reference_candidates": len(eligible)}

    if eligible.empty:
        return scores, summary

    values_by_dm = {dm: eligible[columns].to_numpy(dtype=float) for dm, columns in objectives_by_dm.items()}
    fronts = {dm: nondominated_mask(values) for dm, values in values_by_dm.items()}

    for dm, values in values_by_dm.items():
        others = np.logical_or.reduce([front for other, front in fronts.items() if other != dm])
        scores[f"gain_{dm}"] = gains_from_front(values, fronts[dm])
        _, delta, gamma, _ = concession_components(values, fronts[dm], others)
        scores[f"concession_gamma_{dm}"] = gamma
        summary[f"front_size_{dm}"] = int(fronts[dm].sum())
        summary[f"concession_delta_{dm}"] = delta

    scores["score_nash"] = scores[[f"gain_{dm}" for dm in objectives_by_dm]].prod(axis=1)
    scores["max_concession_gamma"] = scores[[f"concession_gamma_{dm}" for dm in objectives_by_dm]].max(axis=1)

    for column in objective_columns(objectives_by_dm):
        summary[f"ideal__{column}"] = float(eligible[column].min())
        summary[f"nadir__{column}"] = float(eligible[column].max())

    return scores, summary


def select_with_reference(archive: pd.DataFrame, reference: pd.DataFrame, rule: str) -> dict:
    """Pick a run's winner among its own candidates using the shared reference scores."""
    tank = archive.loc[
        archive["status"].eq("simulated") & archive["meets_terminal_storage_requirement"].eq(True)
    ]
    pool = tank.loc[tank["meets_all_local_floors"].eq(True)] if rule == "nash_with_floors" else tank

    if tank.empty:
        return {"selection_status": "no_tank_feasible_found"}

    if pool.empty:
        return {"selection_status": "no_acceptable_found"}

    scored = pool[["decision_id", "chromosome"]].merge(reference, on="chromosome")
    winners = scored.loc[best_score_mask(scored["score_nash"])].sort_values("decision_id")
    return {"selection_status": "selected", "tied_winners": len(winners), **winners.iloc[0].to_dict()}


def summarize_variants(comparison: pd.DataFrame, dms: list[str]) -> pd.DataFrame:
    """Aggregate each variant across seeds and compare it with the baseline of the same seed."""
    baseline = comparison.loc[comparison["variant"].eq("baseline")].set_index(
        ["scenario", "algorithm", "seed"]
    )
    rows = []

    for (scenario, algorithm, variant), group in comparison.groupby(
        ["scenario", "algorithm", "variant"], sort=False
    ):
        selected = group.loc[group["selection_status"].eq("selected")]
        paired = baseline.loc[[(scenario, algorithm, seed) for seed in group["seed"]]]
        same_seed = group.set_index(["scenario", "algorithm", "seed"])
        both = same_seed["selection_status"].eq("selected") & paired["selection_status"].eq("selected")
        row = {
            "scenario": scenario,
            "algorithm": algorithm,
            "variant": variant,
            "seeds": len(group),
            "selected": len(selected),
            "no_acceptable_found": int(group["selection_status"].eq("no_acceptable_found").sum()),
            "no_tank_feasible_found": int(group["selection_status"].eq("no_tank_feasible_found").sum()),
            "winners_meeting_floors": int(selected["meets_all_local_floors"].eq(True).sum()),
            "winner_differs_from_baseline": int(
                (same_seed.loc[both, "chromosome"] != paired.loc[both, "chromosome"]).sum()
            ),
            "mean_acceptable_in_archive": group["acceptable"].mean(),
            "mean_unique_simulations": group["unique_simulations"].mean(),
            "mean_evaluation_seconds": group["evaluation_seconds"].mean(),
        }

        for column in ("score_nash", *[f"gain_{dm}" for dm in dms], "max_concession_gamma",
                       "worst_pressure_availability_ratio", "worst_volume_service_ratio",
                       "pumping_cost_usd", "leakage_volume_m3"):
            row[f"mean_{column}"] = selected[column].mean() if len(selected) else None

        row["min_score_nash"] = selected["score_nash"].min() if len(selected) else None
        row["max_score_nash"] = selected["score_nash"].max() if len(selected) else None
        rows.append(row)

    return pd.DataFrame(rows)


def load_completed_run(path: Path) -> dict:
    """Rebuild one search-job result from files written by search_job."""
    info = json.loads((path / "run_info.json").read_text(encoding="utf-8"))
    stem, seed_text = path.name.rsplit("_seed", maxsplit=1)
    algorithm, mode = stem.split("_", maxsplit=1)
    return {
        "scenario_name": path.parent.name,
        "algorithm": algorithm,
        "mode": mode,
        "seed": int(seed_text),
        "directory": str(path),
        "archive": pd.read_csv(path / "evaluated_candidates.csv"),
        "stats": info["stats"],
        "wall_seconds": info["wall_seconds"],
        "generations": info.get("generations"),
        "search_constraints": info.get("search_constraints"),
    }


def write_screen_summary(directory: Path, scenarios: list[dict], objectives_by_dm: dict) -> pd.DataFrame:
    screen_rows = [
        screen_summary(
            scenario,
            pd.read_csv(directory / "screen" / scenario["name"] / "evaluated_candidates.csv"),
            objectives_by_dm,
        )
        for scenario in scenarios
    ]
    screen_table = pd.DataFrame(screen_rows)
    screen_table.to_csv(directory / "screen_summary.csv", index=False)
    print(f"\nScreen (exact enumeration):")
    print(screen_table[[
        "scenario", "tank_feasible", "tank_feasible_below_floor", "acceptable",
        "nash_meets_all_local_floors", "posthoc_floors_change_selection",
    ]].to_string(index=False))
    return screen_table


def write_comparison(
    directory: Path,
    scenarios: list[dict],
    searches: list[dict],
    screen_table: pd.DataFrame,
    objectives_by_dm: dict,
) -> pd.DataFrame:
    """Build shared references and variant comparison from completed search archives."""
    dms = list(objectives_by_dm)
    comparison_rows = []
    reference_rows = []
    screen_by_name = screen_table.set_index("scenario")

    for scenario in scenarios:
        name = scenario["name"]
        runs = [run for run in searches if run["scenario_name"] == name]
        reference, reference_summary = shared_reference([run["archive"] for run in runs], objectives_by_dm)
        (directory / "runs" / name).mkdir(parents=True, exist_ok=True)
        reference.to_csv(directory / "runs" / name / "shared_reference.csv", index=False)
        found_acceptable = any(feasibility_counts(run["archive"])["acceptable"] for run in runs)
        small_acceptable = int(screen_by_name.loc[name, "acceptable"])

        # Small decisions embed in the medium instance, so a small acceptable decision proves existence.
        if found_acceptable:
            existence = "exists_found_by_search"
        elif small_acceptable:
            existence = "exists_by_small_enumeration"
        else:
            existence = "unknown_not_proven_infeasible"

        reference_rows.append({"scenario": name, "acceptable_existence": existence, **reference_summary})
        by_mode = {(run["algorithm"], run["mode"], run["seed"]): run for run in runs}

        for (algorithm, mode, seed), run in by_mode.items():
            if mode != "baseline":
                continue

            for variant, (variant_mode, rule) in VARIANTS.items():
                source = by_mode[(algorithm, variant_mode, seed)]
                comparison_rows.append({
                    "scenario": name,
                    "algorithm": algorithm,
                    "seed": seed,
                    "variant": variant,
                    "search_mode": variant_mode,
                    "selection_rule": rule,
                    "acceptable_existence": existence,
                    **feasibility_counts(source["archive"]),
                    **{key: source["stats"][key] for key in (
                        "unique_simulations", "evaluation_requests", "cache_hits", "evaluation_seconds")},
                    "wall_seconds": source["wall_seconds"],
                    # Variants that only change the selection rule reuse an existing archive.
                    "extra_simulations": (
                        source["stats"]["unique_simulations"] if variant == variant_mode else 0
                    ),
                    **select_with_reference(source["archive"], reference, rule),
                })

    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(directory / "comparison.csv", index=False)
    pd.DataFrame(reference_rows).to_csv(directory / "shared_references.csv", index=False)
    summary = summarize_variants(comparison, dms)
    summary.to_csv(directory / "variant_summary.csv", index=False)
    print("\nVariants across seeds (scores on each scenario's shared reference):")
    print(summary[[
        "scenario", "algorithm", "variant", "selected", "no_acceptable_found", "winners_meeting_floors",
        "winner_differs_from_baseline", "mean_score_nash", "mean_worst_pressure_availability_ratio",
        "mean_worst_volume_service_ratio", "mean_pumping_cost_usd",
    ]].to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    return summary


def expand_scenarios(campaign: dict) -> list[dict]:
    scenarios = campaign["scenarios"]

    if scenarios == "all_elevation_scenarios":
        return [{"name": name, "elevations": name, "demand_scale": 1.0} for name in make_scenarios()]

    return scenarios


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "campaign",
        type=Path,
        nargs="?",
        help="Campaign definition (see configs/campaign_pilot.json).",
    )
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--screen-only", action="store_true", help="Only enumerate the small instance.")
    parser.add_argument(
        "--finalize",
        type=Path,
        help="Finish missing searches in an existing campaign directory and rebuild the summaries.",
    )
    args = parser.parse_args()

    if args.finalize is None and args.campaign is None:
        parser.error("Provide a campaign definition, or --finalize with an existing campaign directory.")

    campaign = load_config(args.finalize / "campaign.json" if args.finalize else args.campaign)
    scenarios = expand_scenarios(campaign)
    screen_config = load_config(PROJECT / campaign["screen_config"])
    search_config = load_config(PROJECT / campaign["search_config"])

    # Every comparison must share objectives, floors and constraint scales.
    for key in ("objectives_by_dm", "fairness", "constraint_scales"):
        if screen_config["optimization"][key] != search_config["optimization"][key]:
            parser.error(f"screen and search configurations differ in optimization.{key}.")

    objectives_by_dm = search_config["optimization"]["objectives_by_dm"]

    if args.finalize is not None:
        directory = args.finalize
        start = time.perf_counter()
    else:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        directory = PROJECT / "results" / f"search_campaign_{timestamp}"
        directory.mkdir(parents=True)
        (directory / "campaign.json").write_text(
            json.dumps({**campaign, "scenarios": scenarios}, indent=2) + "\n", encoding="utf-8"
        )
        start = time.perf_counter()

    screen_jobs = [
        {"screen_config": campaign["screen_config"], "scenario": scenario,
         "directory": str(directory / "screen" / scenario["name"])}
        for scenario in scenarios
        if not (directory / "screen" / scenario["name"] / "evaluated_candidates.csv").exists()
    ]
    search_jobs = [] if args.screen_only else [
        {
            "search_config": campaign["search_config"],
            "scenario": scenario,
            "scenario_name": scenario["name"],
            "algorithm": algorithm,
            "algorithm_settings": algorithm_settings,
            "mode": mode,
            "seed": seed,
            "termination": campaign["termination"],
            "directory": str(directory / "runs" / scenario["name"] / f"{algorithm}_{mode}_seed{seed}"),
        }
        for scenario in scenarios
        for algorithm, algorithm_settings in campaign["algorithms"].items()
        for mode in SEARCH_MODES
        for seed in campaign["seeds"]
        if not (
            directory / "runs" / scenario["name"] / f"{algorithm}_{mode}_seed{seed}" / "run_info.json"
        ).exists()
    ]
    print(f"{len(screen_jobs)} screening enumerations and {len(search_jobs)} searches remaining "
          f"on {args.workers} workers; output: {directory}", flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if screen_jobs:
            list(pool.map(screen_job, screen_jobs))
            print(f"screening done after {time.perf_counter() - start:.0f} s", flush=True)

        if search_jobs:
            list(pool.map(search_job, search_jobs))

    screen_table = write_screen_summary(directory, scenarios, objectives_by_dm)

    if args.screen_only:
        print(f"\nSaved to: {directory}")
        return

    expected = [
        directory / "runs" / scenario["name"] / f"{algorithm}_{mode}_seed{seed}"
        for scenario in scenarios
        for algorithm in campaign["algorithms"]
        for mode in SEARCH_MODES
        for seed in campaign["seeds"]
    ]
    missing = [path for path in expected if not (path / "run_info.json").exists()]

    if missing:
        raise SystemExit(f"{len(missing)} searches are still incomplete, for example {missing[0]}.")

    searches = [load_completed_run(path) for path in expected]
    write_comparison(directory, scenarios, searches, screen_table, objectives_by_dm)
    print(f"\nFinished in {time.perf_counter() - start:.0f} s. Saved to: {directory}")


if __name__ == "__main__":
    main()
