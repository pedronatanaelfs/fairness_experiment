# Fairness Experiment

A multi-objective optimization experiment investigating preferences
and fairness among multiple decision makers (DMs).

## Objective

Investigate when protecting one aspect of fairness leaves
other criteria, DMs, or affected sectors insufficiently protected.

Evaluate whether integrating protection mechanisms during search
and final selection reduces these violations.

## Initial Application

Operational scheduling of a synthetic water distribution network.

Operational decisions affect the water utility's costs
and the service provided to consumer sectors.

The network, participants, decisions, and parameters will be
defined progressively.

## Protection Levels

1. Within-DM protection:
   prevent aggregated satisfaction from hiding poorly satisfied criteria.

2. Between-DM protection:
   prevent excessively unfavorable compromises for individual DMs.

3. Affected-sector protection:
   verify service requirements for each sector represented by the DMs.

## Planned Comparisons

- Baseline search without preference or fairness guidance.
- Preference-guided search.
- Fairness-guided search.
- Search guided by both preferences and fairness.

Fairness mechanisms applied during search will also be compared
with their application only during final selection.

Comparisons will use the same physical model, evaluator,
and computational budget.

## Research Questions

- Which violations remain when each protection is applied separately?
- Does joint protection provide benefits beyond individual mechanisms?
- Does fairness guidance during search help find acceptable solutions?
- What happens when the requirements cannot be satisfied simultaneously?

## Scope of Conclusions

Protection will be assessed against explicitly declared requirements.

Failure to find an acceptable solution during search does not prove
that no acceptable solution exists.

The superiority of any variant is a hypothesis to test,
not an assumption of the experiment.

## Structure

- `config.json`: small instance (4 pump blocks of 6 h, 2 valve genes, 64 decisions).
- `configs/medium.json`, `configs/large.json`: hourly and half-hourly pump schedules
  on the same network, with one position per valve for the whole horizon.
- `network.py`, `simulation.py`: WNTR network construction and simulation.
- `evaluation.py`: objectives and indicators, shared by every workflow.
- `decisions.py`, `run_enumeration.py`, `evaluate_enumeration.py`: exhaustive enumeration.
- `analyze_pareto.py`, `rank_decisions.py`, `compare_local_service.py`,
  `analyse_baseline.py`, `analyze_concessions.py`: analyses of an enumerated batch.
- `optimization.py`, `run_optimization.py`: evolutionary search with pymoo.
- `check_optimization.py`: quick consistency checks of the optimization extension.
- `run_search_campaign.py`, `configs/campaign_*.json`: scenario campaign comparing baseline
  search, post-hoc floor selection and floor-constrained search.
- `preferences.py`, `calibrate_preferences.py`, `run_preference_campaign.py`,
  `make_preference_evidence.py`, `configs/campaign_preference.json`: synthetic DM utilities,
  admissible concessions, and the confirmation campaign. Evidence is written to
  `preference_evidence/` and does not overwrite `paper_evidence/`.
- `results/`: generated outputs (not versioned).

## Setup

```bash
conda env create -f environment.yml   # or: conda env update -f environment.yml
conda activate fairness_experiment
```

## Instances

| Instance | Config | Pump genes | Valve genes | Decisions |
|---|---|---|---|---|
| small | `config.json` | 4 (6 h) | 2 | 64 |
| medium | `configs/medium.json` | 24 (1 h) | 2 | 67,108,864 |
| large | `configs/large.json` | 48 (30 min) | 2 | 1,125,899,906,842,624 |

The network, hydraulics, leak, tank, valve profiles and evaluation threshold are identical.
Only `simulation.pump_decision_block_hours` and the pump schedule length change. Each valve
takes one position (`open` or `restricted`) for the whole horizon in every instance.
The daily tariff stays physical: `network.pump.energy_price_block_hours` (6 h) defines the
price periods independently of the decision blocks, so every instance prices the same
15-minute step at the same rate.

Fixed-valve mode remains available: set `"decision_variable": false` on a valve and it keeps
its configured `position` (medium with both valves fixed has 24 genes and 16,777,216 decisions;
large has 48 genes and 281,474,976,710,656 decisions). Valves without the key are decision
variables.

Every small decision embeds in the medium and large instances (repeat each 6 h command over
its hourly or half-hourly blocks, keep the valve positions), and `check_optimization.py`
verifies that the embedded decision evaluates identically. An acceptable decision found by
enumerating the small instance therefore proves that one exists in the larger instances; the
converse does not hold.

`validate_timing` (called by every optimization command) requires the decision block to be a
multiple of the hydraulic and report timesteps, the schedule length to match the number of
blocks, and the tariff periods to cover the simulated duration exactly.

## Enumeration (unchanged workflow)

```bash
python run_enumeration.py                     # default config.json, 64 cases
python evaluate_enumeration.py results/enumeration_<timestamp>
python analyse_baseline.py results/enumeration_<timestamp>
python run_enumeration.py --config configs/medium.json --limit 10   # partial runs only
```

`run_enumeration.py` refuses more than 4,096 decisions unless `--limit` or `--allow-large`
is given.

## Optimization

```bash
# NSGA-II search with the settings in the "optimization" section
python run_optimization.py                                  # small
python run_optimization.py --config configs/medium.json
python run_optimization.py --config configs/large.json --seed 2 --budget 500

# Time random simulations and extrapolate the cost of full enumeration
python run_optimization.py --config configs/large.json --benchmark 20

# Enumerate a small space in memory with the same evaluator (case ids match run_enumeration.py)
python run_optimization.py --enumerate

# Consistency checks (about one minute)
python check_optimization.py --reference-batch results/enumeration_<timestamp>
```

`--seed` and `--budget` override the config and are recorded in the saved `config.json`.
`--enumerate` also refuses more than 4,096 decisions unless `--allow-large` is given.

`--benchmark` only prints its estimate. Searches write `results/optimization_<timestamp>/` and
`--enumerate` writes `results/memory_enumeration_<timestamp>/`:

- `evaluated_candidates.csv`: one compact row per unique simulated chromosome (all objectives,
  point-level indicators, tank check, constraint values, `first_generation`, `request_count`).
  It has the columns expected by `analyse_baseline.py`.
- `final_population.csv`, `history.csv`: last population and per-generation counters (search only).
- `final_selection.csv`: winners of each final-selection rule and the candidate set used.
- `selected/<decision_id>/`: full hydraulic tables of the selected solutions, re-simulated and
  checked against their archived rows (`reproduced` in `run_info.json`).
- `run_info.json`: decision space, genes, objectives, constraints, operators, effective mutation
  rates, termination, seed, evaluation statistics, and package versions.
- `config.json`: the configuration actually used.

Evaluations run in memory; results are not written per candidate. Repeated chromosomes are
served from a cache, and the run reports evaluation requests, unique simulations, cache hits,
simulation failures, and evaluation time. A failed simulation is kept in the archive with its
error and receives large finite objective and constraint values, so it is never feasible.

## Changing the search

All settings live in the `"optimization"` section of the chosen config:

```json
"algorithm": {"name": "nsga2", "pop_size": 40, "n_offsprings": null,
              "eliminate_duplicates": true, "reference_partitions": null},
"crossover": {"name": "two_point", "probability": 0.9},
"mutation": {"name": "bitflip", "individual_probability": 1.0, "gene_probability": null},
"termination": {"budget_type": "unique_simulations", "budget": 2000, "max_generations": 500},
"seed": 1
```

- Algorithm: `nsga2` or `nsga3`. NSGA-III needs `reference_partitions` (Das-Dennis directions;
  8 objectives with 2 partitions give 36 directions; `pop_size` should be at least that).
  New algorithms are added as builder functions in `ALGORITHMS` in `optimization.py`.
- Crossover: `one_point`, `two_point`, `uniform`, `half_uniform`; `probability` applies per
  mating pair. Registry: `CROSSOVERS`.
- Mutation: `bitflip`. `individual_probability` is the chance that an offspring is mutated at
  all; `gene_probability` is the chance that each gene of a mutated offspring flips
  (`null` uses `min(0.5, 1 / genes)`). The expected number of flipped genes per offspring is
  `individual_probability * gene_probability * genes`. Registry: `MUTATIONS`.
- Termination: `unique_simulations` (default; cache hits are free), `evaluation_requests`, or
  `generations`, plus an optional `max_generations` cap. The budget is never exceeded: before
  each generation the number of offspring is cut to the remaining budget, so the last
  generation can be shorter (`offspring_requested` in `history.csv`). Simulation and request
  budgets must be at least `pop_size`. A run can stop below its budget only if pymoo cannot
  generate new unique offspring or `max_generations` is reached.
- Duplicates: `eliminate_duplicates` removes repeated chromosomes within and against the
  population; the cache avoids re-simulating any chromosome seen earlier.

The chromosome is one boolean per pump block (1 = pump on), followed by one boolean per valve
that is a decision variable (1 = second position in its `positions` list). All operators are
binary and keep this encoding valid.

## Objectives

`objectives_by_dm` lists, for each DM, the minimized evaluation columns. Each listed column is a
separate objective; nothing is aggregated or dropped. The default matches the enumeration
analyses: utility (`pumping_cost_usd`, `leakage_volume_m3`) and three objectives for each
consumer group. Any column of the evaluation row can be used (for example
`pumping_energy_kwh`). Each run prints, and saves in `run_info.json`, the columns that differ
from the default discovery used by `rank_decisions.py`.

With 8 objectives NSGA-II loses selection pressure: Pareto ranking rarely separates candidates
and crowding distance becomes the main criterion. In the smoke runs below, every member of the
population was mutually nondominated from the second generation on (40/40 for medium, 60/60
for large). NSGA-III is available for comparison; no evidence is claimed here that it performs
better on this problem.

## Fairness settings

```json
"fairness": {
  "search_mode": "diagnostic",
  "local_service_floors": {"pressure_availability_ratio": 0.55, "volume_service_ratio": 0.85}
},
"final_selection": {"candidate_set": "archive", "methods": ["nash", "nash_with_floors"]}
```

Search guidance and final selection are configured separately.

- `search_mode: diagnostic`: the only search constraint is the terminal tank level
  (`final_level >= initial_level`). Local service indicators are recorded for every candidate.
- `search_mode: local_floor_constraints`: adds two constraints per consumer point,
  `floor - ratio <= 0` for pressure availability and for volume service. Feasibility is then
  equivalent to `meets_terminal_storage_requirement and meets_all_local_floors`, the same rule
  used by `compare_local_service.py`.
- New modes are added to `SEARCH_FAIRNESS_MODES` in `optimization.py` as functions that map an
  evaluation row to named `(raw g, scale key)` pairs (`g <= 0` is feasible). They must use fixed
  references (see below).

Constraint violations are normalized with explicit, fixed scales before they are summed:

```json
"constraint_scales": {"terminal_storage_m": 1.6, "pressure_availability_ratio": 0.55, "volume_service_ratio": 0.85}
```

The tank scale is the usable initial storage (initial minus minimum level, 2.0 - 0.4 m); each
floor is scaled by its own value, so a scaled violation of 1.0 means the protected quantity is
entirely lost. pymoo receives `g / scale`, and `constraint_violation` is the sum of the positive
scaled values. The archive keeps both the raw values in their units (`constraint_*`) and the
scaled values (`scaled_constraint_*`). Feasibility is unaffected by the scales; only the ranking
of infeasible candidates changes.

Feasibility counts on the small instance (exact enumeration of 64 decisions; checked by
`check_optimization.py`). They depend on the elevation of B3, which changed between batches:

| Configuration | Tank-feasible | Tank-feasible below a floor | Tank- and floor-feasible |
|---|---|---|---|
| `config.json` (B3 at 20 m) | 44 | 6 | 38 |
| earlier batch `enumeration_20261112T140043_744928Z` (B3 at 18 m) | 44 | 4 | 40 |

Final selection is applied after the search to `archive` (every evaluated candidate) or
`final_population`, with any of:

- `nash`: highest product of DM gains among candidates that meet the tank requirement;
- `nash_with_floors`: the same, restricted to candidates that meet all local floors;
- `local_max_min`: highest worst-case local service score, as in `compare_local_service.py`.

## Satisfaction and concession references

The gains used by `rank_decisions.py`, `analyse_baseline.py`, and `select_final`, and the
concessions of `analyze_concessions.py`, depend on the candidate set they are computed on:

- each objective is rescaled by its minimum and maximum over the eligible candidates;
- the loss of a candidate is its distance to that DM's individual Pareto front within the set;
- gains divide by the worst loss in the set, and concessions use the largest distance among the
  other DMs' front members.

In the small instance the set is the full enumeration, so the fronts are exact. In medium and
large instances no exhaustive front exists; gains are relative to the declared candidate set
(`reference_set` in `final_selection.csv`) and change if candidates are added. They are not
comparable between runs, seeds, or algorithms unless computed on a common pooled set. For this
reason none of these measures is used during search. An online fairness mode based on them would
need fixed, documented references shared by all compared runs (for example ideal and nadir
values or a reference front fixed before the search) instead of values taken from the current
population.

## Scenario search campaign

`run_search_campaign.py` compares three variants under identical objectives, floors,
constraint scales, final-selection rules and budgets:

1. **baseline**: diagnostic search (tank constraint only) and Nash selection among tank-feasible
   candidates;
2. **posthoc_floors**: the same baseline archive, with Nash restricted to candidates that also
   meet all local floors (no extra simulations);
3. **search_floors**: floors enforced as search constraints, then Nash among tank- and
   floor-feasible candidates.

Elevation scenarios come from `run_campaign.make_scenarios()` (independent A3/B3 uplifts and
mean-preserving redistributions). An optional `demand_scale` multiplies every junction base
demand; tariffs and all other settings stay unchanged. Every scenario is first enumerated on
the small instance (`screen_config`). Searches use `search_config` (medium by default). Scores
that depend on candidate-set normalization (Nash gains, concessions) are recomputed on a
**shared reference** pooled across all runs of that scenario before variants are compared.

```bash
# Exact screen of every elevation scenario (about 85 × 64 simulations)
python run_search_campaign.py configs/campaign_screen.json --screen-only

# Pilot: 7 scenarios × {NSGA-II, NSGA-III} × {baseline, search_floors} × 3 seeds, budget 800
python run_search_campaign.py configs/campaign_pilot.json --workers 16

# Resume or rebuild summaries from an existing campaign directory
python run_search_campaign.py --finalize results/search_campaign_<timestamp>
```

Each campaign writes `screen_summary.csv`, per-run archives under `runs/`,
`shared_references.csv`, `comparison.csv` and `variant_summary.csv`. Selection statuses are
`selected`, `no_acceptable_found` or `no_tank_feasible_found`. Acceptable existence is labelled
`exists_found_by_search`, `exists_by_small_enumeration` (small decisions embed in medium) or
`unknown_not_proven_infeasible`. Absence of an acceptable candidate is never reported as proven
infeasibility.

### Pilot results (`results/search_campaign_20261209T133600_246030Z`)

Seven scenarios, seeds `{1,2,3}`, budget 800 unique simulations per search, wall time about
50 minutes with 16 workers. Every search used exactly 800 unique simulations (last generation
shortened when needed). NSGA-II is the baseline; NSGA-III used the same eight objectives and
budget.

| Scenario (small screen) | Tank-feasible | Below a floor | Acceptable | Post-hoc changes Nash on screen |
|---|---|---|---|---|
| reference (B3 at 18 m) | 44 | 4 | 40 | no |
| uplift_A3_0_B3_2 | 44 | 6 | 38 | no |
| redistribute_B3_4 | 44 | 30 | 14 | no |
| redistribute_B3_4 + demand ×1.1 | 40 | 26 | 14 | yes |
| redistribute_B3_6 | 44 | 40 | 4 | yes |
| redistribute_A3_B3_6 | 44 | 40 | 4 | yes |
| redistribute_B3_8 | 44 | 44 | 0 | n/a (no acceptable) |

Informative fairness trade-offs under NSGA-II (shared-reference scores; 3 seeds):

- **reference**, **uplift_A3_0_B3_2**: baseline winners already meet floors. Post-hoc selection
  is identical. Floor-constrained search is unnecessary for selection on reference; on the
  uplift it can change the winner without improving the shared Nash score.
- **redistribute_B3_4**: baseline meets floors for 2/3 seeds. Post-hoc changes 1/3 seeds.
  Floor-constrained search roughly doubles the number of acceptable candidates in the archive
  (230 → 512) and changes the winner on every seed.
- **redistribute_B3_4_demand_1.1**: on the small screen the unrestricted Nash winner fails the
  floors, but medium baseline winners already meet them (3/3), so post-hoc does not change
  them. Floor-constrained search still changes winners and finds more acceptable candidates
  (202 → 510).
- **redistribute_B3_6** and **redistribute_A3_B3_6**: baseline winners fail the floors on every
  seed. Post-hoc and floor-constrained search both return floor-feasible winners, at higher
  pumping cost and lower shared Nash score than the unrestricted baseline. Floor-constrained
  search finds more acceptable candidates than the baseline archive (about 2–3 → 8–10).
- **redistribute_B3_8**: the small instance has no acceptable decision, and no search found
  one (`unknown_not_proven_infeasible`). Baseline still returns tank-feasible winners that
  violate floors; post-hoc and floor-constrained search report `no_acceptable_found`.

Optional NSGA-III note: on `redistribute_B3_6`, NSGA-III baseline archives had no acceptable
candidate for post-hoc selection (0/3), while NSGA-II baseline had 2–4; floor-constrained
NSGA-III did find acceptable winners. That is an observation under this budget, not evidence
that either algorithm is superior.

## Preference, concession and local-floor campaign

Synthetic DM utilities are **assumed experimental inputs**, not elicited stakeholder
preferences. They are distinct from the retrospective concession-γ indicator computed on
pooled archives. Calibration freezes ideal/nadir from the completed small screens and the
pilot medium archives; confirmation searches do not rebuild those references.

```bash
python calibrate_preferences.py
python make_preference_evidence.py --exploratory-only
python run_preference_campaign.py configs/campaign_preference.json --benchmark-only
python run_preference_campaign.py configs/campaign_preference.json --workers 16
python run_preference_campaign.py --finalize results/preference_campaign_<timestamp>
python make_preference_evidence.py --campaign results/preference_campaign_<timestamp>
```

NSGA-II remains the primary optimizer. Constraint handling is ordinary pymoo `g <= 0`
(tank, optional local floors, optional DM utility reservations). Search-time enforcement
uses the primary profile (`c_m = 0.30`, floors 0.55/0.85). Sensitivity over concession
caps and coupled floors is applied only at final selection. Resume with `--finalize`.
Do not overwrite `paper_evidence/`.

## Validation and timing

`check_optimization.py` verifies decision-space sizes (free and fixed valves), timing
validation, tariff preservation, pump status at every report time, encoding round trips,
binary operators and empirical mutation rates, in-memory against file-based evaluation,
reproduction of an earlier 64-case enumeration batch, the reconciled feasibility counts above,
constraint scaling, exact budget enforcement, embedding of small decisions into medium, the
cache, failed-simulation handling, seed reproducibility, agreement of final selection with
`analyse_baseline.py`, and an NSGA-III generation. The latest run reported 0 failures.

Measured on the development machine (serial, 20 random decisions each, `--benchmark 20`;
medium/large with free valves are slower than the earlier fixed-valve sample):

| Instance | Mean s / simulation | Notes |
|---|---|---|
| small | ~0.05–0.20 | some restricted-valve cases take up to ~1 s |
| medium (pilot searches) | ~0.23–1.4 | depends on scenario; 800 simulations took ~3–19 minutes each |
| large | similar order to medium per simulation | full enumeration is impractical |

## Limitations

- A single search evaluates serially; the campaign runs separate searches in parallel processes.
- Only two-position valves can be decision variables.
- The constraint scales are a declared modelling choice; other fixed scales would rank
  infeasible candidates differently during search.
- Repeated WNTR simulations of the same schedule can differ by floating-point rounding
  (about 1e-14); selection ties use a 1e-12 tolerance.
- Pilot budgets are short (800 unique simulations). Results show workflow behaviour and
  scenario-dependent trade-offs, not optimality or a general advantage of fairness guidance.
- Failing to find a feasible or acceptable solution does not prove that none exists.