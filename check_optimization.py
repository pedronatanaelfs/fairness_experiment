"""Run quick consistency checks for the optimization extension."""

import argparse
import json
import sys
import tempfile
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
from pymoo.core.population import Population
from pymoo.core.problem import Problem

from analyse_baseline import analyze_baseline
from decisions import count_decisions, enumerate_decisions
from evaluation import evaluate_run_directory, evaluate_tables
from main import load_config
from network import build_network
from optimization import (
    CROSSOVERS,
    Evaluator,
    SEARCH_MODE_FLAGS,
    ScheduleEncoding,
    BitflipMutation,
    default_objectives_by_dm,
    objective_columns,
    objective_vector,
    run_search,
    select_final,
    tariff_profile,
    validate_timing,
)
from preferences import (
    DEFAULT_OBJECTIVES_BY_DM,
    build_spec,
    concession_constraint_terms,
    eligible_mask,
    score_table,
    select_with_preferences,
)
from run_enumeration import apply_decision
from simulation import result_tables, run_simulation, save_results


PROJECT = Path(__file__).resolve().parent
CONFIG_PATHS = {
    "small": PROJECT / "config.json",
    "medium": PROJECT / "configs" / "medium.json",
    "large": PROJECT / "configs" / "large.json",
}
TOLERANCE = 1e-9
failures = []


def report(name: str, passed: bool, detail: str = "") -> None:
    print(f"{'PASS' if passed else 'FAIL'} {name}{': ' + detail if detail else ''}", flush=True)

    if not passed:
        failures.append(name)


def physical_sections(config: dict) -> dict:
    """Drop the keys allowed to differ between resolutions before comparing networks."""
    def strip(value):
        if isinstance(value, dict):
            return {key: strip(item) for key, item in value.items() if key != "_comments"}
        if isinstance(value, list):
            return [strip(item) for item in value]
        return value

    sections = strip({key: config[key] for key in ("network", "hydraulics", "evaluation")})
    pump = sections["network"]["pump"]
    pump.pop("schedule_by_block", None)
    pump.pop("energy_price_block_hours", None)

    for valve in sections["network"]["valves"]["items"]:
        valve.pop("decision_variable", None)

    return sections


def max_difference(left: dict, right: dict, columns) -> float:
    return max(abs(float(left[column]) - float(right[column])) for column in columns)


def check_sizes_and_timing(configs: dict) -> None:
    small = configs["small"]

    for name, config in configs.items():
        encoding = ScheduleEncoding(config)
        report(
            f"{name}: decision space",
            encoding.size == count_decisions(config),
            f"{encoding.n_blocks} pump blocks, {len(encoding.valve_genes)} valve genes, "
            f"{encoding.size:,} decisions",
        )
        report(f"{name}: same network, hydraulics and evaluation as config.json",
               physical_sections(config) == physical_sections(small))
        report(f"{name}: same 15-minute tariff profile as config.json",
               tariff_profile(config) == tariff_profile(small))

    report("small: enumeration count matches",
           len(list(enumerate_decisions(small))) == count_decisions(small) == 64)

    invalid_cases = {
        "pump block not a multiple of the 15-minute timesteps": ("simulation", "pump_decision_block_hours", 0.4),
        "tariff periods do not cover the day": ("network", "pump", "energy_price_block_hours", 5),
        "schedule length differs from the block count": ("network", "pump", "schedule_by_block", [1] * 5),
    }

    for label, path in invalid_cases.items():
        config = deepcopy(configs["medium"])
        target = config

        for key in path[:-2]:
            target = target[key]

        target[path[-2]] = path[-1]

        try:
            validate_timing(config)
        except ValueError:
            report(f"timing validation rejects: {label}", True)
        else:
            report(f"timing validation rejects: {label}", False)


def check_encoding(configs: dict) -> None:
    small = configs["small"]
    encoding = ScheduleEncoding(small)
    decisions = list(enumerate_decisions(small))
    keys = [encoding.key(encoding.encode(decision)) for decision in decisions]
    round_trip = all(
        encoding.decode(encoding.encode(decision)) == decision
        and encoding.decode(key) == decision
        for decision, key in zip(decisions, keys)
    )
    report("small: encoding is a bijection onto the 64 enumerated decisions",
           round_trip and len(set(keys)) == len(decisions) == encoding.size)

    rng = np.random.default_rng(0)

    for name in ("medium", "large"):
        for valve_mode in ("free", "fixed"):
            config = deepcopy(configs[name])
            valves = config["network"]["valves"]["items"]

            for valve in valves:
                valve["decision_variable"] = valve_mode == "free"

            encoding = ScheduleEncoding(config)
            fixed = {valve["id"]: valve["position"] for valve in valves}
            seen_positions = set()
            ok = encoding.n_var == encoding.n_blocks + (len(valves) if valve_mode == "free" else 0)

            for _ in range(200):
                x = rng.integers(0, 2, encoding.n_var).astype(bool)
                decision = encoding.decode(x)
                seen_positions.add(tuple(decision["valve_positions"].values()))
                ok &= (
                    np.array_equal(encoding.encode(decision), x)
                    and len(decision["pump_schedule_by_block"]) == encoding.n_blocks
                    and (valve_mode == "free" or decision["valve_positions"] == fixed)
                )

            # Free valves must reach all four position combinations.
            ok &= len(seen_positions) == (4 if valve_mode == "free" else 1)
            report(f"{name}: 200 random chromosomes round-trip with {valve_mode} valves", ok,
                   f"{encoding.n_var} genes, {encoding.size:,} decisions")


def check_operators(n_var: int) -> None:
    problem = Problem(n_var=n_var, n_obj=1, xl=0, xu=1, vtype=bool)
    rng = np.random.default_rng(1)
    np.random.seed(1)
    population = Population.new(X=rng.integers(0, 2, (40, n_var)).astype(bool))
    parents = rng.integers(0, 40, (20, 2))

    for name, crossover_class in CROSSOVERS.items():
        offspring = crossover_class(prob=1.0).do(problem, population, parents)
        X = offspring.get("X")
        report(f"crossover {name} keeps binary genes",
               X.dtype == bool and X.shape[1] == n_var and len(X) > 0,
               f"{len(X)} offspring")

    # Per-gene probability: every individual is mutated, each gene flips with p = 0.1.
    zeros = Population.new(X=np.zeros((4000, n_var), dtype=bool))
    flipped = BitflipMutation(prob=1.0, prob_var=0.1).do(problem, zeros).get("X")
    gene_rate = flipped.mean()
    report("bitflip gene_probability is a per-gene rate",
           flipped.dtype == bool and abs(gene_rate - 0.1) < 0.01, f"observed {gene_rate:.4f}")

    # Individual probability: 30% of individuals are mutated, all of their genes flip.
    zeros = Population.new(X=np.zeros((4000, n_var), dtype=bool))
    flipped = BitflipMutation(prob=0.3, prob_var=1.0).do(problem, zeros).get("X")
    individual_rate = flipped.any(axis=1).mean()
    report("bitflip individual_probability is a per-offspring rate",
           abs(individual_rate - 0.3) < 0.03, f"observed {individual_rate:.4f}")


def check_tariff(medium: dict) -> None:
    rng = np.random.default_rng(2)
    decision = {
        "pump_schedule_by_block": [int(bit) for bit in rng.integers(0, 2, 24)],
        "valve_positions": {valve["id"]: valve["position"] for valve in medium["network"]["valves"]["items"]},
    }
    config = apply_decision(medium, decision)
    network = build_network(config)
    tables = result_tables(network, run_simulation(network), config)

    # The same tariff written as 24 hourly prices must give the same cost.
    hourly = deepcopy(config)
    pump = hourly["network"]["pump"]
    pump["energy_price_usd_per_kwh_by_block"] = [
        price for price in pump["energy_price_usd_per_kwh_by_block"] for _ in range(6)
    ]
    pump["energy_price_block_hours"] = 1
    cost_six_hour = evaluate_tables(tables, config)["pumping_cost_usd"]
    cost_hourly = evaluate_tables(tables, hourly)["pumping_cost_usd"]
    report("tariff periods are independent of decision blocks",
           abs(cost_six_hour - cost_hourly) <= TOLERANCE and cost_six_hour > 0,
           f"{cost_six_hour:.6f} vs {cost_hourly:.6f} USD")

    # Pump status at each reporting time must follow the commanded block.
    flow = tables["pump_flowrate_lps.csv"][config["network"]["pump"]["id"]]
    commands = decision["pump_schedule_by_block"]
    mismatches = sum(
        (flow.loc[time] > 1e-6) != bool(commands[int(time // 3600)])
        for time in flow.index[:-1]
    )
    report("simulated pump status follows hourly blocks at every reporting time",
           mismatches == 0, f"{mismatches} mismatches")


def check_constraints(rows: list[dict], floors: dict, consumer_ids: list[str]) -> None:
    simulated = [row for row in rows if row["status"] == "simulated"]
    tank_ok = all(
        (row["constraint_terminal_storage_m"] <= 0.0) == bool(row["meets_terminal_storage_requirement"])
        for row in simulated
    )
    report("terminal tank constraint matches meets_terminal_storage_requirement", tank_ok,
           f"{len(simulated)} rows")

    floor_ok = True

    for row in simulated:
        # Independent restatement of compare_local_service.py: both ratios >= floor.
        meets = all(
            row[f"node_{point}__pressure_availability_ratio"] >= floors["pressure_availability_ratio"]
            and row[f"node_{point}__volume_service_ratio"] >= floors["volume_service_ratio"]
            for point in consumer_ids
        )
        constraints = [value for name, value in row.items()
                       if name.startswith(("constraint_pressure_floor_", "constraint_volume_floor_"))]
        floor_ok &= meets == bool(row["meets_all_local_floors"])

        if constraints:
            floor_ok &= meets == all(value <= 0.0 for value in constraints)

    has_constraints = any(name.startswith("constraint_pressure_floor_") for name in simulated[0])
    label = "local floor constraints" if has_constraints else "local floor flags"
    report(f"{label} match the floor rule of compare_local_service.py", floor_ok)


def check_failure_handling(evaluator: Evaluator) -> None:
    row = {"status": "simulation_error", "decision_id": "synthetic"}
    constraints = evaluator.constraints(row)
    objectives = objective_vector(row, ["pumping_cost_usd"])
    report("failed simulations are infeasible with finite penalties",
           not constraints["feasible_in_search"]
           and np.isfinite(objectives).all()
           and all(np.isfinite(constraints[name]) for name in evaluator.constraint_names))


def feasibility_counts(rows: list[dict]) -> dict:
    """Count tank feasibility and local floor compliance in one evaluated set."""
    simulated = [row for row in rows if row["status"] == "simulated"]
    tank = [bool(row["meets_terminal_storage_requirement"]) for row in simulated]
    floors = [bool(row["meets_all_local_floors"]) for row in simulated]
    return {
        "simulated": len(simulated),
        "tank_feasible": sum(tank),
        "tank_feasible_below_floor": sum(t and not f for t, f in zip(tank, floors)),
        "tank_and_floor_feasible": sum(t and f for t, f in zip(tank, floors)),
    }


def check_feasibility_counts(label: str, config: dict, fairness: dict, scales: dict) -> None:
    """Enumerate one small configuration under strict search constraints and reconcile counts."""
    encoding = ScheduleEncoding(config)
    strict = Evaluator(config, encoding, {**fairness, "search_mode": "local_floor_constraints"}, scales)

    for index, decision in enumerate(enumerate_decisions(config), start=1):
        strict.evaluate(encoding.encode(decision), decision_id=f"case_{index:03d}")

    counts = feasibility_counts(strict.archive)
    feasible = sum(row["feasible_in_search"] for row in strict.archive)
    report(
        f"{label}: strict search feasibility = tank feasible - tank feasible below a floor",
        feasible == counts["tank_and_floor_feasible"]
        == counts["tank_feasible"] - counts["tank_feasible_below_floor"],
        ", ".join(f"{key} {value}" for key, value in counts.items()),
    )
    check_constraints(strict.archive, fairness["local_service_floors"], strict.consumer_ids)
    check_scaling(strict)


def check_scaling(evaluator: Evaluator) -> None:
    """Scaled constraints are raw values over fixed scales; only they are summed."""
    ok = True

    for row in evaluator.archive:
        if row["status"] != "simulated":
            continue

        terms = evaluator.constraint_terms(row)
        scaled = [row[name] / evaluator.constraint_scales[key] for name, (_, key) in terms.items()]
        ok &= all(row[f"scaled_{name}"] == value for name, value in zip(terms, scaled))
        ok &= abs(row["constraint_violation"] - sum(max(0.0, value) for value in scaled)) <= 1e-12

    report("constraint violation sums raw constraints divided by fixed scales", ok,
           f"scales {evaluator.constraint_scales}")


def check_budget(medium: dict) -> None:
    """The declared budget is reached exactly, even when it is not a multiple of the offspring."""
    for budget_type in ("unique_simulations", "evaluation_requests"):
        settings = deepcopy(medium["optimization"])
        settings["termination"] = {"budget_type": budget_type, "budget": 55, "max_generations": None}
        evaluator = Evaluator(medium, ScheduleEncoding(medium), settings["fairness"])
        _, history = run_search(evaluator, settings, report=lambda message: None)
        used = evaluator.stats[budget_type]
        report(f"{budget_type} budget is not exceeded", used == 55,
               f"used {used} of 55 in {len(history)} generations, last offspring "
               f"{int(history['offspring_requested'].iloc[-1])}")


def check_embedding(small: dict, medium: dict, fairness: dict) -> None:
    """A small decision repeated hourly in the medium instance gives the same evaluation."""
    small_encoding = ScheduleEncoding(small)
    medium_encoding = ScheduleEncoding(medium)
    small_evaluator = Evaluator(small, small_encoding, fairness)
    medium_evaluator = Evaluator(medium, medium_encoding, fairness)
    repeat = medium_encoding.n_blocks // small_encoding.n_blocks
    decisions = list(enumerate_decisions(small))
    worst = 0.0

    for decision in (decisions[5], decisions[22], decisions[47]):
        embedded = {
            "pump_schedule_by_block": [bit for bit in decision["pump_schedule_by_block"] for _ in range(repeat)],
            "valve_positions": decision["valve_positions"],
        }
        left = small_evaluator.evaluate(small_encoding.encode(decision))
        right = medium_evaluator.evaluate(medium_encoding.encode(embedded))
        numeric = [key for key, value in left.items() if isinstance(value, float)
                   and key in right and key != "evaluation_seconds"]
        worst = max(worst, max_difference(left, right, numeric))

    report("small decisions embedded in the medium instance evaluate identically",
           worst <= 1e-9, f"max abs difference {worst:.3g} over 3 decisions")


def check_consistency_with_files(config: dict, fairness: dict) -> list[dict]:
    """Compare in-memory rows with the saved-file workflow on a few decisions."""
    encoding = ScheduleEncoding(config)
    evaluator = Evaluator(config, encoding, fairness)
    decisions = list(enumerate_decisions(config))
    chosen = [decisions[index] for index in (0, 21, 42, 63)]
    rows = []
    worst = 0.0

    with tempfile.TemporaryDirectory() as temporary:
        for decision in chosen:
            row = evaluator.evaluate(encoding.encode(decision))
            case_config = apply_decision(config, decision)
            network = build_network(case_config)
            run_directory = save_results(network, run_simulation(network), case_config, Path(temporary))
            saved = evaluate_run_directory(run_directory, case_config)
            numeric = [key for key, value in saved.items() if isinstance(value, float)]
            worst = max(worst, max_difference(row, saved, numeric))
            rows.append(row)

    report("in-memory evaluation matches saved CSV evaluation", worst <= TOLERANCE,
           f"max abs difference {worst:.3g} over {len(chosen)} decisions")

    hits_before = evaluator.stats["cache_hits"]
    simulations_before = evaluator.stats["unique_simulations"]
    repeated = evaluator.evaluate(encoding.encode(chosen[0]))
    report("cache returns repeated chromosomes without simulating",
           evaluator.stats["cache_hits"] == hits_before + 1
           and evaluator.stats["unique_simulations"] == simulations_before
           and repeated["request_count"] == 2)

    check_failure_handling(evaluator)
    return rows


def check_reference_batch(batch: Path, fairness: dict, scales: dict) -> None:
    """Re-evaluate an evaluated enumeration batch in memory and compare all rows."""
    summary = pd.read_csv(batch / "enumeration_summary.csv")
    records = [json.loads(line) for line in (batch / "manifest.jsonl").read_text().splitlines() if line.strip()]
    base_config = load_config(next((batch / records[0]["result_directory"]).glob("config.json")))
    encoding = ScheduleEncoding(base_config)
    evaluator = Evaluator(base_config, encoding, fairness, scales)

    for record in records:
        decision = {key: record[key] for key in ("pump_schedule_by_block", "valve_positions")}
        evaluator.evaluate(encoding.encode(decision), decision_id=record["decision_id"])

    memory = evaluator.archive_table().set_index("decision_id")
    saved = summary.set_index("decision_id")
    numeric = [column for column in saved.select_dtypes("number").columns if column in memory.columns]
    worst = float((memory.loc[saved.index, numeric] - saved[numeric]).abs().max().max())
    flags_equal = (
        memory.loc[saved.index, "meets_terminal_storage_requirement"].astype(bool)
        == saved["meets_terminal_storage_requirement"].astype(bool)
    ).all()
    report(f"in-memory evaluation reproduces {batch.name}",
           worst <= TOLERANCE and flags_equal,
           f"{len(saved)} cases, {len(numeric)} numeric columns, max abs difference {worst:.3g}")

    check_constraints(evaluator.archive, fairness["local_service_floors"], evaluator.consumer_ids)

    strict = Evaluator(base_config, encoding, {**fairness, "search_mode": "local_floor_constraints"}, scales)
    report("local_floor_constraints adds two constraints per consumer point",
           len(strict.constraint_names) == 1 + 2 * len(strict.consumer_ids),
           f"{len(strict.constraint_names)} constraints")

    elevation = {item["id"]: item["elevation_m"] for item in base_config["network"]["junctions"]["items"]}["B3"]
    check_feasibility_counts(f"{batch.name} (B3 at {elevation:g} m)", base_config, fairness, scales)

    # Final selection must reproduce the existing baseline script on the same table.
    floors = fairness["local_service_floors"]
    baseline = analyze_baseline(
        batch / "enumeration_summary.csv",
        floors["pressure_availability_ratio"],
        floors["volume_service_ratio"],
    )
    selection = select_final(
        evaluator.archive_table(),
        default_objectives_by_dm(base_config),
        ["nash", "nash_with_floors"],
        "all_evaluated",
    )

    for method, key in (("nash", "nash_winners"), ("nash_with_floors", "nash_with_floors_winners")):
        chosen = selection.loc[selection["method"].eq(method)]
        expected_ids = [winner["decision_id"] for winner in baseline[key]]
        expected_scores = [winner["score_nash"] for winner in baseline[key]]
        same = (
            chosen["decision_id"].tolist() == expected_ids
            and np.allclose(chosen["score_nash"], expected_scores, rtol=0, atol=1e-12)
        ) if expected_ids else chosen["selection_status"].ne("selected").all()
        report(f"final selection {method} matches analyse_baseline.py", same,
               f"{expected_ids or 'no winner'}")


def check_reproducibility(config: dict) -> None:
    settings = deepcopy(config["optimization"])
    settings["termination"] = {"budget_type": "unique_simulations", "budget": 20, "max_generations": 10}

    def search(seed: int):
        run_settings = {**settings, "seed": seed}
        evaluator = Evaluator(config, ScheduleEncoding(config), run_settings["fairness"])
        run_search(evaluator, run_settings, report=lambda message: None)
        table = evaluator.archive_table()
        columns = objective_columns(default_objectives_by_dm(config))
        return table[["chromosome", "first_generation"]].values.tolist(), table[columns].to_numpy(float)

    first, first_objectives = search(7)
    second, second_objectives = search(7)
    other, _ = search(8)
    # Repeated WNTR runs of one schedule can differ by floating-point rounding only.
    difference = float(np.abs(first_objectives - second_objectives).max())
    report("same seed reproduces the evaluated sequence and objectives",
           first == second and difference <= 1e-12,
           f"{len(first)} candidates, max objective difference {difference:.3g}")
    print(f"INFO a different seed gives a {'different' if other != first else 'identical'} sequence")


def synthetic_preference_row(objectives: dict, pressure: float, volume: float) -> dict:
    row = {
        "status": "simulated",
        "decision_id": "case_a",
        "meets_terminal_storage_requirement": True,
        "meets_all_local_floors": pressure >= 0.55 and volume >= 0.85,
        "terminal_shortfall_m": 0.0,
        **objectives,
    }
    for node in ("A1", "A2", "A3", "B1", "B2", "B3"):
        row[f"node_{node}__pressure_availability_ratio"] = pressure
        row[f"node_{node}__volume_service_ratio"] = volume
    return row


def check_preferences() -> None:
    columns = [column for group in DEFAULT_OBJECTIVES_BY_DM.values() for column in group]
    spec = build_spec(
        profile_id="unit_test",
        ideal={column: 0.0 for column in columns},
        nadir={column: 10.0 for column in columns},
        concessions={dm: 0.30 for dm in DEFAULT_OBJECTIVES_BY_DM},
        pressure_floor=0.55,
        volume_floor=0.85,
    )
    ideal_row = synthetic_preference_row({column: 0.0 for column in columns}, 1.0, 1.0)
    nadir_row = synthetic_preference_row({column: 10.0 for column in columns}, 0.0, 0.0)
    mid_row = synthetic_preference_row({column: 5.0 for column in columns}, 0.60, 0.90)
    outside_row = synthetic_preference_row({column: 12.0 for column in columns}, 0.60, 0.90)
    table = pd.DataFrame([
        {**ideal_row, "decision_id": "a"},
        {**mid_row, "decision_id": "b"},
        {**nadir_row, "decision_id": "c"},
        {**outside_row, "decision_id": "d"},
    ])
    scored = score_table(table, spec)
    report("ideal maps to u_m = 1", np.allclose(scored.loc[0, ["u_utility", "u_group_A", "u_group_B"]], 1.0))
    report("nadir maps to u_m = 0", np.allclose(scored.loc[2, ["u_utility", "u_group_A", "u_group_B"]], 0.0))
    report("midpoint maps to u_m = 0.5", np.allclose(scored.loc[1, ["u_utility", "u_group_A", "u_group_B"]], 0.5))
    report("outside calibration is clipped and flagged",
           bool(scored.loc[3, "utility_outside_calibration"])
           and np.allclose(scored.loc[3, "u_utility"], 0.0))
    report("reservation is r_m - c_m = 0.7", abs(spec.reservation("utility") - 0.7) <= TOLERANCE)
    g_mid = concession_constraint_terms(mid_row, spec)
    report("online concession g_m matches 0.7 - u_m",
           abs(g_mid["constraint_concession_utility"][0] - 0.2) <= TOLERANCE)
    report("g_m <= 0 iff the DM meets the concession",
           (g_mid["constraint_concession_utility"][0] <= 0.0) == bool(scored.loc[1, "meets_concession_utility"]))
    report("pref_nash selects the ideal among tank-feasible rows",
           select_with_preferences(table, spec, "pref_nash")["decision_id"] == "a")
    report("pref_nash_both rejects the nadir on floors and concessions",
           not eligible_mask(scored, spec, "pref_nash_both").iloc[2])
    report("no eligible candidate is not replaced by a zero score",
           select_with_preferences(table.iloc[[2]], spec, "pref_nash_both")["selection_status"]
           == "no_eligible_found")
    report("search mode flags keep diagnostic as unconstrained except the tank",
           SEARCH_MODE_FLAGS["diagnostic"] == {"floors": False, "concessions": False})
    loose = spec.with_concessions({dm: 1.0 for dm in spec.dms()})
    report("eligibility is recomputed from the spec, not a stale concession flag",
           bool(eligible_mask(score_table(table, spec), loose, "pref_nash_concessions").iloc[0])
           and not bool(eligible_mask(score_table(table, spec), spec, "pref_nash_concessions").iloc[2]))


def check_nsga3(medium: dict) -> None:
    settings = deepcopy(medium["optimization"])
    settings["algorithm"].update(name="nsga3", pop_size=36, reference_partitions=2)
    settings["termination"] = {"budget_type": "generations", "budget": 1, "max_generations": None}
    evaluator = Evaluator(medium, ScheduleEncoding(medium), settings["fairness"])
    algorithm, history = run_search(evaluator, settings, report=lambda message: None)
    report("nsga3 runs through the same evaluator", len(history) == 1 and len(algorithm.pop) > 0,
           f"{evaluator.stats['unique_simulations']} simulations")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference-batch",
        type=Path,
        help="Evaluated enumeration batch with enumeration_summary.csv to reproduce in memory.",
    )
    args = parser.parse_args()

    configs = {name: load_config(path) for name, path in CONFIG_PATHS.items()}
    fairness = configs["small"]["optimization"]["fairness"]
    scales = configs["small"]["optimization"]["constraint_scales"]

    check_sizes_and_timing(configs)
    check_encoding(configs)
    check_operators(ScheduleEncoding(configs["large"]).n_var)
    check_tariff(configs["medium"])
    rows = check_consistency_with_files(configs["small"], fairness)
    check_constraints(rows, fairness["local_service_floors"], Evaluator(
        configs["small"], ScheduleEncoding(configs["small"]), fairness).consumer_ids)
    elevation = {item["id"]: item["elevation_m"] for item in configs["small"]["network"]["junctions"]["items"]}["B3"]
    check_feasibility_counts(f"config.json (B3 at {elevation:g} m)", configs["small"], fairness, scales)

    if args.reference_batch is not None:
        check_reference_batch(args.reference_batch, fairness, scales)

    check_embedding(configs["small"], configs["medium"], fairness)
    check_budget(configs["medium"])
    check_reproducibility(configs["small"])
    check_preferences()
    check_nsga3(configs["medium"])

    print(f"\n{len(failures)} failed checks" + (f": {failures}" if failures else ""))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
