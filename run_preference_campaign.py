"""Run the frozen preference/concession/floor confirmation campaign.

Reuses completed pilot NSGA-II archives where declared. New searches use the
same objectives, operators, physical evaluator and unique-simulation budget.
Conventional pymoo constraint handling is the baseline implementation.
"""

from __future__ import annotations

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

from main import load_config
from optimization import Evaluator, ScheduleEncoding, run_search, validate_settings
from preferences import (
    SELECTION_RULES,
    eligible_mask,
    load_spec,
    score_table,
    select_with_preferences,
)
from run_search_campaign import apply_scenario, feasibility_counts, write_run


PROJECT = Path(__file__).resolve().parent

SEARCH_MODES = {
    "baseline": "diagnostic",
    "search_floors": "local_floor_constraints",
    "search_concessions": "dm_concession_constraints",
    "search_both": "floors_and_concessions",
}

# Compared variants: (archive search mode, final-selection rule).
# Placement comparisons share the same eligibility and score.
VARIANTS = {
    "select_pref": ("baseline", "pref_nash"),
    "select_concessions": ("baseline", "pref_nash_concessions"),
    "select_floors": ("baseline", "pref_nash_floors"),
    "select_both": ("baseline", "pref_nash_both"),
    "search_floors": ("search_floors", "pref_nash_floors"),
    "search_both": ("search_both", "pref_nash_both"),
}

SERVICE_COLUMNS = [
    "meets_all_local_floors",
    "points_below_floor",
    "worst_pressure_availability_ratio",
    "worst_volume_service_ratio",
    "score_local_max_min",
]


def coerce_archive(table: pd.DataFrame) -> pd.DataFrame:
    table = table.copy()
    for column in ("meets_terminal_storage_requirement", "meets_all_local_floors", "feasible_in_search"):
        if column in table.columns:
            table[column] = table[column].replace(
                {"True": True, "False": False, True: True, False: False}
            ).astype("boolean")
    return table


def overlay_preferences(config: dict, campaign: dict, spec, mode: str) -> dict:
    """Attach the frozen spec and documented constraint scale without editing medium.json."""
    config = deepcopy(config)
    settings = config["optimization"]
    settings["fairness"]["search_mode"] = SEARCH_MODES[mode]
    settings["fairness"]["local_service_floors"] = dict(campaign["primary_floors"])
    settings["constraint_scales"]["dm_utility"] = campaign["constraint_scale_dm_utility"]
    settings["preferences"] = {
        "spec_path": str(PROJECT / campaign["preference_spec"]),
        "concessions": dict(campaign["primary_concessions"]),
        "profile_id": spec.profile_id,
    }
    settings["termination"] = dict(campaign["termination"])
    return config


def reused_source(campaign: dict, scenario: str, algorithm: str, mode: str, seed: int) -> Path | None:
    if (
        algorithm == campaign.get("reuse_algorithm", "nsga2")
        and mode in campaign.get("reuse_modes", [])
        and seed in campaign.get("reuse_seeds", [])
    ):
        return PROJECT / campaign["reuse_campaign"] / "runs" / scenario / f"{algorithm}_{mode}_seed{seed}"
    return None


def search_job(job: dict) -> dict:
    """Run one search with the frozen preference spec and the job's mode/seed/budget."""
    spec = load_spec(PROJECT / job["preference_spec"])
    campaign = job["campaign"]
    config = overlay_preferences(
        apply_scenario(load_config(PROJECT / job["search_config"]), job["scenario"]),
        campaign,
        spec,
        job["mode"],
    )
    settings = config["optimization"]
    settings["algorithm"].update(job["algorithm_settings"])
    settings["seed"] = job["seed"]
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
        "search_mode": job["mode"],
        "fairness_search_mode": settings["fairness"]["search_mode"],
        "preference_spec": job["preference_spec"],
        "reused": False,
        "constraint_scale_dm_utility": campaign["constraint_scale_dm_utility"],
    }
    write_run(Path(job["directory"]), config, archive, info, history)
    return {key: job[key] for key in ("scenario_name", "algorithm", "mode", "seed")} | {
        "directory": str(job["directory"]),
        **info,
    }


def load_completed_run(path: Path, reused: bool = False, source: Path | None = None) -> dict:
    info = json.loads((path / "run_info.json").read_text(encoding="utf-8"))
    stem, seed_text = path.name.rsplit("_seed", maxsplit=1)
    algorithm, mode = stem.split("_", maxsplit=1)
    return {
        "scenario_name": path.parent.name,
        "algorithm": algorithm,
        "mode": mode,
        "seed": int(seed_text),
        "directory": str(path),
        "archive": coerce_archive(pd.read_csv(path / "evaluated_candidates.csv")),
        "stats": info["stats"],
        "wall_seconds": info["wall_seconds"],
        "generations": info.get("generations"),
        "search_constraints": info.get("search_constraints"),
        "reused": reused or bool(info.get("reused", False)),
        "source": str(source or path),
    }


def copy_reused_run(source: Path, destination: Path) -> None:
    """Materialize a reused archive without resimulating it."""
    destination.mkdir(parents=True, exist_ok=False)
    for name in ("evaluated_candidates.csv", "history.csv", "config.json"):
        src = source / name
        if src.exists():
            (destination / name).write_bytes(src.read_bytes())
    info = json.loads((source / "run_info.json").read_text(encoding="utf-8"))
    info["reused"] = True
    info["reused_from"] = str(source)
    (destination / "run_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def selection_record(archive: pd.DataFrame, spec, rule: str) -> dict:
    result = select_with_preferences(archive, spec, rule)
    keep = [
        "selection_status", "selection_rule", "tied_winners", "decision_id", "chromosome",
        *SERVICE_COLUMNS, "pumping_cost_usd", "leakage_volume_m3",
        "score_pref_nash", "max_utility_shortfall", "meets_dm_concessions",
        "utility_outside_calibration",
        "u_utility", "u_group_A", "u_group_B",
        "shortfall_utility", "shortfall_group_A", "shortfall_group_B",
        "group_A__relative_volume_deficit", "group_B__relative_volume_deficit",
        "group_A__longest_low_pressure_episode_hours", "group_B__longest_low_pressure_episode_hours",
        "group_A__low_pressure_exposure_ratio", "group_B__low_pressure_exposure_ratio",
    ]
    return {key: result[key] for key in keep if key in result}


def write_comparison(directory: Path, campaign: dict, searches: list[dict], spec) -> pd.DataFrame:
    rows = []
    for scenario in campaign["scenarios"]:
        name = scenario["name"]
        by_key = {(run["algorithm"], run["mode"], run["seed"]): run
                  for run in searches if run["scenario_name"] == name}
        for (algorithm, mode, seed), run in by_key.items():
            if mode != "baseline":
                continue
            for variant, (variant_mode, rule) in VARIANTS.items():
                if (algorithm, variant_mode, seed) not in by_key:
                    continue
                source = by_key[(algorithm, variant_mode, seed)]
                extra = 0 if variant_mode == "baseline" and variant != "select_pref" else source["stats"]["unique_simulations"]
                if variant in ("select_concessions", "select_floors", "select_both"):
                    extra = 0
                rows.append({
                    "scenario": name,
                    "algorithm": algorithm,
                    "seed": seed,
                    "variant": variant,
                    "search_mode": variant_mode,
                    "selection_rule": rule,
                    "reused": source["reused"],
                    **feasibility_counts(source["archive"]),
                    **{key: source["stats"][key] for key in (
                        "unique_simulations", "evaluation_requests", "cache_hits", "evaluation_seconds")},
                    "wall_seconds": source["wall_seconds"],
                    "extra_simulations": extra,
                    "search_budget": campaign["termination"]["budget"],
                    **selection_record(source["archive"], spec, rule),
                })
    comparison = pd.DataFrame(rows)
    comparison.to_csv(directory / "comparison.csv", index=False)
    return comparison


def write_sensitivity(directory: Path, campaign: dict, searches: list[dict], spec) -> pd.DataFrame:
    """Re-score completed archives under the declared concession/floor grid.

    Search-time constraints stay at the primary profile. This table is final
    selection only, so it does not confound a different search with a different
    decision rule except where the archive itself came from a constrained search.
    """
    rows = []
    for run in searches:
        scored = score_table(run["archive"], spec)
        for concession in campaign["sensitivity"]["concessions"]:
            for floors in campaign["sensitivity"]["floors"]:
                varied = spec.with_concessions(
                    {dm: concession for dm in spec.dms()}
                ).with_floors(floors["pressure_availability_ratio"], floors["volume_service_ratio"])
                eligible = eligible_mask(scored, varied, "pref_nash_both")
                found = bool(eligible.any())
                first = np.flatnonzero(eligible.to_numpy())
                rows.append({
                    "scenario": run["scenario_name"],
                    "algorithm": run["algorithm"],
                    "mode": run["mode"],
                    "seed": run["seed"],
                    "reused": run["reused"],
                    "concession": concession,
                    "pressure_floor": floors["pressure_availability_ratio"],
                    "volume_floor": floors["volume_service_ratio"],
                    "unique_simulations": run["stats"]["unique_simulations"],
                    "simulation_failures": int(run["archive"]["status"].ne("simulated").sum()),
                    "found_jointly_eligible": found,
                    "n_eligible": int(eligible.sum()),
                    "simulations_to_first_eligible": int(first[0]) + 1 if len(first) else None,
                    "status": (
                        "found" if found
                        else "simulator_failure_only" if run["stats"]["unique_simulations"] == 0
                        else "not_found_within_budget"
                    ),
                })
    table = pd.DataFrame(rows)
    table.to_csv(directory / "sensitivity.csv", index=False)
    return table


def expected_paths(directory: Path, campaign: dict) -> list[Path]:
    return [
        directory / "runs" / scenario["name"] / f"{algorithm}_{mode}_seed{seed}"
        for scenario in campaign["scenarios"]
        for algorithm in campaign["algorithms"]
        for mode in SEARCH_MODES
        if mode in campaign.get("active_search_modes", list(SEARCH_MODES))
        for seed in campaign["seeds"]
    ]


def freeze_design(directory: Path, campaign: dict, spec) -> None:
    payload = {
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "campaign": campaign,
        "preference_spec": spec.to_json(),
        "search_modes": SEARCH_MODES,
        "variants": VARIANTS,
        "selection_rules": SELECTION_RULES,
        "note": (
            "This design was frozen before confirmation searches. "
            "Synthetic utilities are assumed experimental inputs."
        ),
    }
    (directory / "FROZEN_DESIGN.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def run_benchmark(campaign: dict, spec, workers: int) -> dict:
    """Time one short search_both run before launching the confirmation jobs."""
    scenario = campaign["scenarios"][0]
    config = overlay_preferences(
        apply_scenario(load_config(PROJECT / campaign["search_config"]), scenario),
        campaign,
        spec,
        "search_both",
    )
    settings = config["optimization"]
    settings["algorithm"].update(campaign["algorithms"]["nsga2"])
    settings["seed"] = 0
    settings["termination"] = {"budget_type": "unique_simulations", "budget": 40, "max_generations": None}
    validate_settings(settings)
    evaluator = Evaluator(config, ScheduleEncoding(config), settings["fairness"])
    start = time.perf_counter()
    run_search(evaluator, settings, report=lambda message: None)
    elapsed = time.perf_counter() - start
    unique = evaluator.stats["unique_simulations"]
    seconds_per_sim = elapsed / max(unique, 1)
    remaining = (
        len(campaign["scenarios"])
        * len(campaign["algorithms"])
        * len(campaign.get("active_search_modes", ["baseline", "search_floors", "search_both"]))
        * len(campaign["seeds"])
        - len(campaign["scenarios"]) * len(campaign.get("reuse_modes", [])) * len(campaign.get("reuse_seeds", []))
    )
    estimate = {
        "benchmark_scenario": scenario["name"],
        "benchmark_unique_simulations": unique,
        "benchmark_wall_seconds": elapsed,
        "seconds_per_unique_simulation": seconds_per_sim,
        "workers": workers,
        "new_searches_if_all_run": remaining,
        "budget": campaign["termination"]["budget"],
        "estimated_serial_hours": remaining * campaign["termination"]["budget"] * seconds_per_sim / 3600,
        "estimated_parallel_hours": remaining * campaign["termination"]["budget"] * seconds_per_sim / 3600 / max(workers, 1),
        "note": "Estimate from one 40-evaluation search_both run on the first scenario. Not a confirmation result.",
    }
    return estimate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path, nargs="?", default=PROJECT / "configs" / "campaign_preference.json")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--finalize", type=Path, help="Finish missing searches and rebuild summaries.")
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--skip-benchmark", action="store_true")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["baseline", "search_floors", "search_both"],
        help="Search modes to run. search_concessions is optional and off by default.",
    )
    args = parser.parse_args()

    if args.finalize is not None:
        directory = args.finalize
        campaign = load_config(directory / "campaign.json")
    else:
        campaign = load_config(args.campaign)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        directory = PROJECT / "results" / f"preference_campaign_{timestamp}"
        directory.mkdir(parents=True)
        campaign = {**campaign, "active_search_modes": args.modes}
        (directory / "campaign.json").write_text(json.dumps(campaign, indent=2) + "\n", encoding="utf-8")

    spec = load_spec(PROJECT / campaign["preference_spec"])
    if args.finalize is None:
        freeze_design(directory, campaign, spec)

    if not args.skip_benchmark and args.finalize is None:
        estimate = run_benchmark(campaign, spec, args.workers)
        (directory / "benchmark.json").write_text(json.dumps(estimate, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(estimate, indent=2), flush=True)
        if args.benchmark_only:
            print(f"Benchmark saved to {directory}")
            return

    start = time.perf_counter()
    reused_rows = []
    search_jobs = []
    for scenario in campaign["scenarios"]:
        for algorithm, algorithm_settings in campaign["algorithms"].items():
            for mode in campaign["active_search_modes"]:
                for seed in campaign["seeds"]:
                    dest = directory / "runs" / scenario["name"] / f"{algorithm}_{mode}_seed{seed}"
                    if (dest / "run_info.json").exists():
                        continue
                    source = reused_source(campaign, scenario["name"], algorithm, mode, seed)
                    if source is not None and (source / "run_info.json").exists():
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        copy_reused_run(source, dest)
                        reused_rows.append({
                            "scenario": scenario["name"], "algorithm": algorithm,
                            "mode": mode, "seed": seed, "source": str(source),
                        })
                        continue
                    search_jobs.append({
                        "campaign": campaign,
                        "search_config": campaign["search_config"],
                        "preference_spec": campaign["preference_spec"],
                        "scenario": scenario,
                        "scenario_name": scenario["name"],
                        "algorithm": algorithm,
                        "algorithm_settings": algorithm_settings,
                        "mode": mode,
                        "seed": seed,
                        "directory": str(dest),
                    })

    if reused_rows:
        pd.DataFrame(reused_rows).to_csv(directory / "reused_runs.csv", index=False)
        print(f"reused {len(reused_rows)} completed pilot archives", flush=True)

    print(f"{len(search_jobs)} searches remaining on {args.workers} workers; output: {directory}", flush=True)
    if search_jobs:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(search_job, search_jobs))

    expected = [
        directory / "runs" / scenario["name"] / f"{algorithm}_{mode}_seed{seed}"
        for scenario in campaign["scenarios"]
        for algorithm in campaign["algorithms"]
        for mode in campaign["active_search_modes"]
        for seed in campaign["seeds"]
    ]
    missing = [path for path in expected if not (path / "run_info.json").exists()]
    if missing:
        (directory / "INCOMPLETE.txt").write_text(
            "\n".join(str(path) for path in missing) + "\n", encoding="utf-8"
        )
        print(f"{len(missing)} searches still incomplete, for example {missing[0]}", flush=True)
        completed = [path for path in expected if (path / "run_info.json").exists()]
    else:
        completed = expected
        incomplete = directory / "INCOMPLETE.txt"
        if incomplete.exists():
            incomplete.unlink()

    searches = []
    for path in completed:
        source = reused_source(
            campaign, path.parent.name, *path.name.rsplit("_seed", maxsplit=1)[0].split("_", maxsplit=1),
            int(path.name.rsplit("_seed", maxsplit=1)[1]),
        )
        reused = source is not None
        searches.append(load_completed_run(path, reused=reused, source=source or path))

    if searches:
        write_comparison(directory, campaign, searches, spec)
        write_sensitivity(directory, campaign, searches, spec)
        print(f"Wrote comparison for {len(searches)} completed searches.", flush=True)

    print(f"Finished in {time.perf_counter() - start:.0f} s. Saved to: {directory}", flush=True)


if __name__ == "__main__":
    main()
