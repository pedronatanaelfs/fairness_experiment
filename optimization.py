"""Shared in-memory evaluator, binary encoding and pymoo search components."""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.core.problem import ElementwiseProblem
from pymoo.core.termination import Termination
from pymoo.operators.crossover.hux import HalfUniformCrossover
from pymoo.operators.crossover.pntx import SinglePointCrossover, TwoPointCrossover
from pymoo.operators.crossover.ux import UniformCrossover
from pymoo.operators.mutation.bitflip import BitflipMutation
from pymoo.operators.sampling.rnd import BinaryRandomSampling
from pymoo.util.ref_dirs import get_reference_directions

from analyze_pareto import nondominated_mask
from compare_local_service import best_score_mask
from decisions import count_decisions, pump_block_count, valve_options
from evaluation import (
    TERMINAL_LEVEL_TOLERANCE_M,
    energy_price_block_seconds,
    evaluate_tables,
)
from network import build_network
from preferences import concession_constraint_terms, load_spec
from rank_decisions import gains_from_front
from run_enumeration import apply_decision
from simulation import get_consumer_node_ids, result_tables, run_simulation


# Objectives used by the existing enumeration analysis scripts.
UTILITY_OBJECTIVES = ("pumping_cost_usd", "leakage_volume_m3")
GROUP_OBJECTIVES = (
    "relative_volume_deficit",
    "longest_low_pressure_episode_hours",
    "low_pressure_exposure_ratio",
)

# Finite placeholders keep failed simulations comparable without NaN values.
FAILED_OBJECTIVE_VALUE = 1e12
FAILED_CONSTRAINT_VALUE = 1e6

BUDGET_TYPES = ("unique_simulations", "evaluation_requests", "generations")
CANDIDATE_SETS = ("archive", "final_population")
SELECTION_METHODS = ("nash", "nash_with_floors", "local_max_min")


def validate_timing(config: dict) -> int:
    """Check pump blocks, tariff periods and simulator timesteps; return the block count."""
    simulation = config["simulation"]
    duration_seconds = round(simulation["duration_hours"] * 3600)
    block_seconds = round(simulation["pump_decision_block_hours"] * 3600)
    number_of_blocks = pump_block_count(config)

    # Pump switches must fall on hydraulic and reporting times, because
    # energy is integrated from the reading at each interval start.
    for key in ("hydraulic_timestep_minutes", "report_timestep_minutes"):
        step_seconds = round(simulation[key] * 60)

        if step_seconds <= 0 or block_seconds % step_seconds:
            raise ValueError(f"Pump blocks must be a whole multiple of {key}.")

    pump = config["network"]["pump"]
    schedule = pump.get("schedule_by_block")

    if schedule is not None and len(schedule) != number_of_blocks:
        raise ValueError(
            f"schedule_by_block needs {number_of_blocks} commands, found {len(schedule)}."
        )

    tariff_seconds = energy_price_block_seconds(config)
    prices = pump["energy_price_usd_per_kwh_by_block"]

    if tariff_seconds <= 0 or tariff_seconds * len(prices) != duration_seconds:
        raise ValueError("Electricity price blocks must cover the simulation period.")

    return number_of_blocks


def tariff_profile(config: dict, step_seconds: int = 900) -> list[float]:
    """Return the electricity price at the start of each fixed time step."""
    duration_seconds = round(config["simulation"]["duration_hours"] * 3600)
    period_seconds = energy_price_block_seconds(config)
    prices = config["network"]["pump"]["energy_price_usd_per_kwh_by_block"]

    return [
        prices[int(start // period_seconds)]
        for start in range(0, duration_seconds, step_seconds)
    ]


class ScheduleEncoding:
    """Binary chromosome: one gene per pump block, then one gene per decision valve."""

    def __init__(self, config: dict):
        self.n_blocks = validate_timing(config)
        options = valve_options(config)
        self.valve_ids = list(options)
        self.fixed_valves = {
            valve_id: positions[0]
            for valve_id, positions in options.items()
            if len(positions) == 1
        }
        self.valve_genes = {
            valve_id: positions
            for valve_id, positions in options.items()
            if len(positions) > 1
        }

        # Gene 0 selects the first profile position and gene 1 the second.
        for valve_id, positions in self.valve_genes.items():
            if len(positions) != 2:
                raise ValueError(
                    f"The binary encoding needs two-position profiles; "
                    f"valve {valve_id!r} has {len(positions)}."
                )

        self.n_var = self.n_blocks + len(self.valve_genes)
        self.gene_names = [
            f"pump_block_{block}" for block in range(1, self.n_blocks + 1)
        ] + [f"valve_{valve_id}" for valve_id in self.valve_genes]
        self.size = 2 ** self.n_var

        if self.size != count_decisions(config):
            raise ValueError("The encoding does not cover the enumerated decision space.")

    def decode(self, x) -> dict:
        """Convert a chromosome or its key into the decision format used by enumeration."""
        if isinstance(x, str):
            x = x.removeprefix("b")

        bits = [int(gene) for gene in x]

        if len(bits) != self.n_var or any(bit not in (0, 1) for bit in bits):
            raise ValueError(f"Expected {self.n_var} binary genes.")

        positions = {}
        gene = self.n_blocks

        for valve_id in self.valve_ids:
            if valve_id in self.valve_genes:
                positions[valve_id] = self.valve_genes[valve_id][bits[gene]]
                gene += 1
            else:
                positions[valve_id] = self.fixed_valves[valve_id]

        return {
            "pump_schedule_by_block": bits[:self.n_blocks],
            "valve_positions": positions,
        }

    def encode(self, decision: dict) -> np.ndarray:
        """Convert an enumeration decision into a boolean chromosome."""
        schedule = list(decision["pump_schedule_by_block"])

        if len(schedule) != self.n_blocks:
            raise ValueError(f"Expected {self.n_blocks} pump commands.")

        positions = decision["valve_positions"]

        for valve_id, position in self.fixed_valves.items():
            if positions[valve_id] != position:
                raise ValueError(f"Valve {valve_id!r} is fixed at {position!r}.")

        valve_bits = [
            self.valve_genes[valve_id].index(positions[valve_id])
            for valve_id in self.valve_genes
        ]
        return np.array(schedule + valve_bits, dtype=bool)

    def key(self, x) -> str:
        """Return a compact text identifier for a chromosome."""
        # The prefix keeps CSV readers from parsing the genes as one number.
        return "b" + "".join("1" if gene else "0" for gene in x)


def default_objectives_by_dm(config: dict) -> dict[str, list[str]]:
    """Return the objectives grouped by DM as in the enumeration analysis scripts."""
    groups = sorted({
        junction["group"] for junction in config["network"]["junctions"]["items"]
    })
    objectives = {"utility": list(UTILITY_OBJECTIVES)}

    for group in groups:
        objectives[f"group_{group}"] = [
            f"group_{group}__{name}" for name in GROUP_OBJECTIVES
        ]

    return objectives


def objective_columns(objectives_by_dm: dict[str, list[str]]) -> list[str]:
    """Flatten the configured objectives in DM order without aggregating them."""
    columns = [column for columns in objectives_by_dm.values() for column in columns]

    if len(objectives_by_dm) < 2 or any(not columns for columns in objectives_by_dm.values()):
        raise ValueError("Configure at least two DMs, each with at least one objective.")

    if len(set(columns)) != len(columns):
        raise ValueError("Each objective column may belong to only one DM.")

    return columns


def objective_differences(config: dict, objectives_by_dm: dict) -> dict[str, list[str]]:
    """List objectives omitted from or added to the default eight-objective set."""
    default = objective_columns(default_objectives_by_dm(config))
    configured = objective_columns(objectives_by_dm)

    return {
        "omitted": [column for column in default if column not in configured],
        "added": [column for column in configured if column not in default],
    }


def local_service_indicators(row: dict, consumer_ids: list[str], floors: dict) -> dict:
    """Compute point-level floor indicators with the rules of compare_local_service.py."""
    pressure = np.array([
        row[f"node_{consumer_id}__pressure_availability_ratio"]
        for consumer_id in consumer_ids
    ], dtype=float)
    volume = np.array([
        row[f"node_{consumer_id}__volume_service_ratio"]
        for consumer_id in consumer_ids
    ], dtype=float)

    if not np.isfinite(pressure).all() or not np.isfinite(volume).all():
        raise ValueError("Every simulated candidate needs defined service ratios at each point.")

    pressure_floor = floors["pressure_availability_ratio"]
    volume_floor = floors["volume_service_ratio"]
    below_floor = (pressure < pressure_floor) | (volume < volume_floor)
    shortfalls = np.concatenate([pressure_floor - pressure, volume_floor - volume])

    return {
        "worst_pressure_availability_ratio": float(pressure.min()),
        "worst_volume_service_ratio": float(volume.min()),
        "points_below_floor": int(below_floor.sum()),
        "meets_all_local_floors": bool(not below_floor.any()),
        "max_shortfall_pp": float(100 * max(shortfalls.max(), 0.0)),
        "score_local_max_min": float(min(
            (pressure / pressure_floor).min(),
            (volume / volume_floor).min(),
        )),
    }


def terminal_storage_constraint(row: dict) -> dict:
    """Express the terminal tank requirement as g <= 0, with its scale key."""
    return {
        "constraint_terminal_storage_m": (
            row["terminal_shortfall_m"] - TERMINAL_LEVEL_TOLERANCE_M,
            "terminal_storage_m",
        ),
    }


def no_search_constraints(row: dict, consumer_ids: list[str], floors: dict) -> dict:
    """Leave fairness out of the search; indicators are still recorded."""
    return {}


def local_floor_constraints(row: dict, consumer_ids: list[str], floors: dict) -> dict:
    """Require every point to meet both local service floors, as g <= 0."""
    values = {}

    for consumer_id in consumer_ids:
        values[f"constraint_pressure_floor_{consumer_id}"] = (
            floors["pressure_availability_ratio"]
            - row[f"node_{consumer_id}__pressure_availability_ratio"],
            "pressure_availability_ratio",
        )
        values[f"constraint_volume_floor_{consumer_id}"] = (
            floors["volume_service_ratio"]
            - row[f"node_{consumer_id}__volume_service_ratio"],
            "volume_service_ratio",
        )

    return values


# Fairness mechanisms applied during search. These are standard pymoo
# inequality constraints (g <= 0), not a novel algorithm. Any reference they
# use must be fixed in the configuration rather than derived from the current
# population or the evaluated archive.
SEARCH_MODE_FLAGS = {
    "diagnostic": {"floors": False, "concessions": False},
    "local_floor_constraints": {"floors": True, "concessions": False},
    "dm_concession_constraints": {"floors": False, "concessions": True},
    "floors_and_concessions": {"floors": True, "concessions": True},
}
SEARCH_FAIRNESS_MODES = SEARCH_MODE_FLAGS


class Evaluator:
    """Simulate decisions in memory, cache repeated chromosomes and keep an archive."""

    def __init__(
        self,
        config: dict,
        encoding: ScheduleEncoding,
        fairness: dict,
        constraint_scales: dict | None = None,
    ):
        if fairness["search_mode"] not in SEARCH_MODE_FLAGS:
            raise ValueError(f"Unknown fairness search mode {fairness['search_mode']!r}.")

        self.config = config
        self.encoding = encoding
        self.consumer_ids = get_consumer_node_ids(config)
        self.floors = fairness["local_service_floors"]
        self.search_mode = fairness["search_mode"]
        self.search_flags = SEARCH_MODE_FLAGS[fairness["search_mode"]]
        self.preference_spec = self._load_preference_spec(config, fairness)
        self.constraint_scales = (
            config["optimization"]["constraint_scales"]
            if constraint_scales is None else constraint_scales
        )
        terms = self.constraint_terms(self.placeholder_row())
        self.constraint_names = list(terms)
        scale_keys = sorted({key for _, key in terms.values()})

        if any(self.constraint_scales.get(key, 0) <= 0 for key in scale_keys):
            raise ValueError(f"constraint_scales needs positive values for {scale_keys}.")
        self.cache = {}
        self.archive = []
        self.generation = 0
        self.stats = {
            "evaluation_requests": 0,
            "unique_simulations": 0,
            "cache_hits": 0,
            "simulation_failures": 0,
            "evaluation_seconds": 0.0,
        }

    def _load_preference_spec(self, config: dict, fairness: dict):
        """Load a frozen preference spec when concession constraints are active."""
        if not self.search_flags["concessions"]:
            return None

        preferences = config["optimization"].get("preferences")
        if not preferences:
            raise ValueError(
                "search_mode requires optimization.preferences with a frozen spec_path."
            )
        spec_path = Path(preferences["spec_path"])
        if not spec_path.is_absolute():
            spec_path = Path(__file__).resolve().parent / spec_path
        spec = load_spec(spec_path)
        if abs(spec.pressure_floor - fairness["local_service_floors"]["pressure_availability_ratio"]) > 1e-12:
            raise ValueError("Preference spec pressure floor does not match fairness.local_service_floors.")
        if abs(spec.volume_floor - fairness["local_service_floors"]["volume_service_ratio"]) > 1e-12:
            raise ValueError("Preference spec volume floor does not match fairness.local_service_floors.")
        for dm, cap in spec.concessions.items():
            if abs(cap - preferences["concessions"][dm]) > 1e-12:
                raise ValueError(f"Configured concession for {dm} does not match the frozen spec.")
        return spec

    def placeholder_row(self) -> dict:
        """Return a simulated-looking row used only to list constraint names."""
        row = {"status": "simulated", "terminal_shortfall_m": 0.0}

        for consumer_id in self.consumer_ids:
            row[f"node_{consumer_id}__pressure_availability_ratio"] = 1.0
            row[f"node_{consumer_id}__volume_service_ratio"] = 1.0

        if self.preference_spec is not None:
            for column in self.preference_spec.columns():
                row[column] = self.preference_spec.ideal[column]

        return row

    def constraint_terms(self, row: dict) -> dict[str, tuple[float, str]]:
        """Return each active constraint of a simulated row as (raw g, scale key)."""
        terms = dict(terminal_storage_constraint(row))
        if self.search_flags["floors"]:
            terms.update(local_floor_constraints(row, self.consumer_ids, self.floors))
        if self.search_flags["concessions"]:
            terms.update(concession_constraint_terms(row, self.preference_spec))
        return terms

    def constraints(self, row: dict) -> dict:
        """Return raw and scaled constraints, g <= 0, and the scaled total violation."""
        if row["status"] == "simulated":
            terms = self.constraint_terms(row)
            raw = {name: value for name, (value, _) in terms.items()}
            scaled = {
                name: value / self.constraint_scales[key]
                for name, (value, key) in terms.items()
            }
        else:
            raw = dict.fromkeys(self.constraint_names, FAILED_CONSTRAINT_VALUE)
            scaled = dict(raw)

        # Raw values keep their units for reporting; only scaled values are summed.
        violation = sum(max(0.0, value) for value in scaled.values())
        return {
            **raw,
            **{f"scaled_{name}": value for name, value in scaled.items()},
            "constraint_violation": violation,
            "feasible_in_search": violation <= 0.0,
        }

    def evaluate(self, x, decision_id: str | None = None) -> dict:
        """Return the evaluation row for one chromosome, simulating it at most once."""
        key = self.encoding.key(x)
        self.stats["evaluation_requests"] += 1

        if key in self.cache:
            row = self.cache[key]
            row["request_count"] += 1
            self.stats["cache_hits"] += 1
            return row

        decision = self.encoding.decode(x)
        row = {
            "decision_id": decision_id or f"eval_{len(self.archive) + 1:06d}",
            "chromosome": key,
            "first_generation": self.generation,
            "request_count": 1,
            "status": "simulated",
            "error": None,
            "evaluation_seconds": None,
        }

        for block, command in enumerate(decision["pump_schedule_by_block"], start=1):
            row[f"pump_block_{block}"] = command

        for valve_id, position in decision["valve_positions"].items():
            row[f"valve_{valve_id}"] = position

        start = time.perf_counter()
        case_config = apply_decision(self.config, decision)
        network = build_network(case_config)

        # Record solver failures as in run_enumeration.py and keep searching.
        try:
            results = run_simulation(network)
        except RuntimeError as error:
            row["status"] = "simulation_error"
            row["error"] = str(error)
            self.stats["simulation_failures"] += 1
        else:
            tables = result_tables(network, results, case_config)
            row.update(evaluate_tables(tables, case_config))
            row.update(local_service_indicators(row, self.consumer_ids, self.floors))

        row["evaluation_seconds"] = time.perf_counter() - start
        row.update(self.constraints(row))

        self.stats["unique_simulations"] += 1
        self.stats["evaluation_seconds"] += row["evaluation_seconds"]
        self.cache[key] = row
        self.archive.append(row)
        return row

    def archive_table(self) -> pd.DataFrame:
        """Return one compact row per unique evaluated candidate."""
        return pd.DataFrame(self.archive)


def objective_vector(row: dict, columns: list[str]) -> np.ndarray:
    """Return the minimization objectives for one evaluated row."""
    if row["status"] != "simulated":
        return np.full(len(columns), FAILED_OBJECTIVE_VALUE)

    missing = [column for column in columns if column not in row]

    if missing:
        raise KeyError(f"The evaluator does not produce objective columns: {missing}")

    values = np.array([row[column] for column in columns], dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(f"Candidate {row['decision_id']} has nonfinite objectives.")

    return values


class ScheduleProblem(ElementwiseProblem):
    """Expose the shared evaluator to pymoo with boolean decision variables."""

    def __init__(self, evaluator: Evaluator, objectives: list[str]):
        self.evaluator = evaluator
        self.objectives = objectives
        super().__init__(
            n_var=evaluator.encoding.n_var,
            n_obj=len(objectives),
            n_ieq_constr=len(evaluator.constraint_names),
            xl=0,
            xu=1,
            vtype=bool,
        )

    def _evaluate(self, x, out, *args, **kwargs):
        row = self.evaluator.evaluate(x)
        out["F"] = objective_vector(row, self.objectives)
        out["G"] = np.array(
            [row[f"scaled_{name}"] for name in self.evaluator.constraint_names],
            dtype=float,
        )


CROSSOVERS = {
    "one_point": SinglePointCrossover,
    "two_point": TwoPointCrossover,
    "uniform": UniformCrossover,
    "half_uniform": HalfUniformCrossover,
}

MUTATIONS = {
    "bitflip": BitflipMutation,
}


def build_operators(settings: dict) -> dict:
    """Create binary sampling, crossover and mutation operators from the settings."""
    crossover = settings["crossover"]
    mutation = settings["mutation"]

    return {
        "sampling": BinaryRandomSampling(),
        "crossover": CROSSOVERS[crossover["name"]](prob=crossover["probability"]),
        # prob is the chance that an offspring is mutated at all; prob_var is
        # the chance that each gene of a mutated offspring is flipped.
        "mutation": MUTATIONS[mutation["name"]](
            prob=mutation["individual_probability"],
            prob_var=mutation["gene_probability"],
        ),
    }


def effective_gene_probability(settings: dict, n_var: int) -> float:
    """Return the per-gene flip probability actually used by the mutation."""
    gene_probability = settings["mutation"]["gene_probability"]

    # pymoo uses min(0.5, 1 / n_var) when no per-gene probability is given.
    return min(0.5, 1 / n_var) if gene_probability is None else gene_probability


def build_nsga2(settings: dict, n_obj: int):
    algorithm = settings["algorithm"]
    return NSGA2(
        pop_size=algorithm["pop_size"],
        n_offsprings=algorithm["n_offsprings"],
        eliminate_duplicates=algorithm["eliminate_duplicates"],
        **build_operators(settings),
    )


def build_nsga3(settings: dict, n_obj: int):
    algorithm = settings["algorithm"]
    reference_directions = get_reference_directions(
        "das-dennis",
        n_obj,
        n_partitions=algorithm["reference_partitions"],
    )
    return NSGA3(
        ref_dirs=reference_directions,
        pop_size=algorithm["pop_size"],
        n_offsprings=algorithm["n_offsprings"],
        eliminate_duplicates=algorithm["eliminate_duplicates"],
        **build_operators(settings),
    )


# Add another pymoo algorithm by registering a builder with the same signature.
ALGORITHMS = {
    "nsga2": build_nsga2,
    "nsga3": build_nsga3,
}


def validate_settings(settings: dict) -> None:
    """Reject incomplete or inconsistent optimization settings before simulating."""
    algorithm = settings["algorithm"]
    crossover = settings["crossover"]
    mutation = settings["mutation"]
    termination = settings["termination"]
    fairness = settings["fairness"]
    selection = settings["final_selection"]
    floors = fairness["local_service_floors"]

    checks = [
        (algorithm["name"] in ALGORITHMS, f"algorithm.name must be one of {list(ALGORITHMS)}"),
        (algorithm["pop_size"] >= 2, "algorithm.pop_size must be at least 2"),
        (
            algorithm["n_offsprings"] is None or algorithm["n_offsprings"] >= 1,
            "algorithm.n_offsprings must be null or positive",
        ),
        (
            algorithm["name"] != "nsga3" or algorithm.get("reference_partitions"),
            "nsga3 needs algorithm.reference_partitions",
        ),
        (crossover["name"] in CROSSOVERS, f"crossover.name must be one of {list(CROSSOVERS)}"),
        (0.0 <= crossover["probability"] <= 1.0, "crossover.probability must be in [0, 1]"),
        (mutation["name"] in MUTATIONS, f"mutation.name must be one of {list(MUTATIONS)}"),
        (
            0.0 <= mutation["individual_probability"] <= 1.0,
            "mutation.individual_probability must be in [0, 1]",
        ),
        (
            mutation["gene_probability"] is None
            or 0.0 <= mutation["gene_probability"] <= 1.0,
            "mutation.gene_probability must be null or in [0, 1]",
        ),
        (termination["budget_type"] in BUDGET_TYPES, f"termination.budget_type must be one of {BUDGET_TYPES}"),
        (termination["budget"] >= 1, "termination.budget must be positive"),
        (
            termination["budget_type"] == "generations"
            or termination["budget"] >= algorithm["pop_size"],
            "termination.budget must cover the initial population",
        ),
        (
            all(value > 0 for value in settings.get("constraint_scales", {}).values()),
            "constraint_scales must be positive",
        ),
        (
            termination["max_generations"] is None or termination["max_generations"] >= 1,
            "termination.max_generations must be null or positive",
        ),
        (
            fairness["search_mode"] in SEARCH_FAIRNESS_MODES,
            f"fairness.search_mode must be one of {list(SEARCH_FAIRNESS_MODES)}",
        ),
        (
            0 < floors["pressure_availability_ratio"] <= 1
            and 0 < floors["volume_service_ratio"] <= 1,
            "local service floors must be in (0, 1]",
        ),
        (selection["candidate_set"] in CANDIDATE_SETS, f"final_selection.candidate_set must be one of {CANDIDATE_SETS}"),
        (
            set(selection["methods"]) <= set(SELECTION_METHODS),
            f"final_selection.methods must be among {SELECTION_METHODS}",
        ),
        (
            settings["detailed_outputs"] in ("selected", "none"),
            "detailed_outputs must be 'selected' or 'none'",
        ),
    ]

    problems = [message for passed, message in checks if not passed]

    if problems:
        raise ValueError("Invalid optimization settings: " + "; ".join(problems) + ".")

    objective_columns(settings["objectives_by_dm"])


class BudgetTermination(Termination):
    """Stop after a budget of unique simulations, evaluation requests or generations."""

    def __init__(self, budget_type: str, budget: int, max_generations: int | None = None):
        super().__init__()
        self.budget_type = budget_type
        self.budget = budget
        self.max_generations = max_generations

    def _update(self, algorithm):
        stats = algorithm.problem.evaluator.stats
        used = {
            "unique_simulations": stats["unique_simulations"],
            "evaluation_requests": stats["evaluation_requests"],
            "generations": algorithm.n_gen,
        }[self.budget_type]
        progress = used / self.budget

        if self.max_generations is not None:
            progress = max(progress, algorithm.n_gen / self.max_generations)

        return progress


def population_summary(algorithm) -> dict:
    """Count feasible and nondominated feasible members of the current population."""
    objectives = algorithm.pop.get("F")
    feasible = algorithm.pop.get("CV")[:, 0] <= 0.0
    nondominated = (
        int(nondominated_mask(objectives[feasible]).sum()) if feasible.any() else 0
    )

    return {
        "population_size": len(algorithm.pop),
        "population_feasible": int(feasible.sum()),
        "population_nondominated_feasible": nondominated,
    }


def run_search(evaluator: Evaluator, settings: dict, report=print):
    """Run the configured pymoo algorithm and return it with a per-generation history."""
    problem = ScheduleProblem(evaluator, objective_columns(settings["objectives_by_dm"]))
    algorithm = ALGORITHMS[settings["algorithm"]["name"]](settings, problem.n_obj)
    algorithm.setup(
        problem,
        termination=BudgetTermination(**settings["termination"]),
        seed=settings["seed"],
        verbose=False,
    )

    history = []
    start = time.perf_counter()
    termination = settings["termination"]
    full_offsprings = algorithm.n_offsprings

    while algorithm.has_next():
        # pymoo advances n_gen after each generation, so it already names the next one.
        evaluator.generation = algorithm.n_gen or 1

        # Each offspring costs at most one request and one simulation, so the
        # last generation is shortened to stay within the declared budget.
        if algorithm.is_initialized and termination["budget_type"] != "generations":
            used = evaluator.stats[termination["budget_type"]]
            algorithm.n_offsprings = min(full_offsprings, termination["budget"] - used)

        algorithm.next()

        record = {
            "generation": evaluator.generation,
            "offspring_requested": algorithm.n_offsprings if evaluator.generation > 1 else algorithm.pop_size,
            **evaluator.stats,
            **population_summary(algorithm),
            "elapsed_seconds": time.perf_counter() - start,
        }
        history.append(record)
        report(
            f"generation {record['generation']}: "
            f"{record['unique_simulations']} unique simulations, "
            f"{record['cache_hits']} cache hits, "
            f"{record['population_feasible']}/{record['population_size']} feasible, "
            f"{record['population_nondominated_feasible']} nondominated feasible",
        )

    return algorithm, pd.DataFrame(history)


def select_final(
    candidates: pd.DataFrame,
    objectives_by_dm: dict[str, list[str]],
    methods: list[str],
    reference_set: str,
) -> pd.DataFrame:
    """Apply final selection rules to one declared candidate set.

    Gains are normalized on the eligible candidates of this set and measured
    against individual fronts found within it, so they are not comparable
    across sets that contain different candidates.
    """
    eligible = candidates.loc[
        candidates["status"].eq("simulated")
        & candidates["meets_terminal_storage_requirement"].eq(True)
    ].copy()

    if eligible.empty:
        return pd.DataFrame([
            {"method": method, "selection_status": "no_eligible_candidates",
             "reference_set": reference_set, "reference_set_size": 0}
            for method in methods
        ])

    gains = {}

    for dm, columns in objectives_by_dm.items():
        values = eligible[columns].to_numpy(dtype=float)
        gains[f"gain_{dm}"] = gains_from_front(values, nondominated_mask(values))

    gains = pd.DataFrame(gains, index=eligible.index)
    eligible = eligible.join(gains)
    eligible["score_nash"] = gains.prod(axis=1)
    meets_floors = eligible["meets_all_local_floors"].astype(bool)

    pools = {
        "nash": (eligible, "score_nash"),
        "nash_with_floors": (eligible.loc[meets_floors], "score_nash"),
        "local_max_min": (eligible, "score_local_max_min"),
    }
    report_columns = [
        "decision_id",
        "chromosome",
        "score_nash",
        "score_local_max_min",
        *gains.columns,
        "meets_all_local_floors",
        "points_below_floor",
        "worst_pressure_availability_ratio",
        "worst_volume_service_ratio",
        *objective_columns(objectives_by_dm),
        "pumping_energy_kwh",
        "final_level_m",
    ]
    rows = []

    for method in methods:
        pool, score = pools[method]

        if pool.empty:
            rows.append({"method": method, "selection_status": "no_candidate_meets_floors"})
            continue

        winners = pool.loc[best_score_mask(pool[score])].sort_values("decision_id")

        for _, winner in winners.iterrows():
            rows.append({
                "method": method,
                "selection_status": "selected",
                **winner[report_columns].to_dict(),
            })

    selection = pd.DataFrame(rows)
    selection["reference_set"] = reference_set
    selection["reference_set_size"] = len(eligible)
    return selection


def benchmark(evaluator: Evaluator, sample_size: int, seed: int) -> dict:
    """Time random unique decisions and extrapolate the cost of full enumeration."""
    rng = np.random.default_rng(seed)
    encoding = evaluator.encoding
    sample_size = min(sample_size, encoding.size - 1)
    keys = set()
    sample = []

    while len(sample) < sample_size + 1:
        x = rng.integers(0, 2, encoding.n_var).astype(bool)

        if encoding.key(x) not in keys:
            keys.add(encoding.key(x))
            sample.append(x)

    # The first simulation includes one-off start-up costs and is reported apart.
    warm_up_seconds = evaluator.evaluate(sample[0])["evaluation_seconds"]
    rows = [evaluator.evaluate(x) for x in sample[1:]]
    seconds = np.array([row["evaluation_seconds"] for row in rows])
    mean_seconds = float(seconds.mean())

    return {
        "decision_space_size": encoding.size,
        "genes": encoding.n_var,
        "sampled_decisions": len(rows),
        "warm_up_seconds": warm_up_seconds,
        "mean_seconds": mean_seconds,
        "median_seconds": float(np.median(seconds)),
        "max_seconds": float(seconds.max()),
        "simulation_failures": sum(row["status"] != "simulated" for row in rows),
        "estimated_serial_enumeration_seconds": encoding.size * mean_seconds,
    }


def describe_duration(seconds: float) -> str:
    """Express a duration in the largest convenient unit."""
    for unit, size in (("years", 365.25 * 86400), ("days", 86400), ("hours", 3600), ("minutes", 60)):
        if seconds >= size:
            return f"{seconds / size:,.1f} {unit}"

    return f"{seconds:.1f} seconds"
