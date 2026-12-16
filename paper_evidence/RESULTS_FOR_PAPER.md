# Results for the paper (pilot campaign)

Source campaign: `/media/pedro/Acer/Users/pedro/Documents/Doutorado/Projeto de Pesquisa/fairness_experiment/results/search_campaign_20261209T133600_246030Z`.
Generator: `python make_paper_evidence.py`.
Representative seed rule: Declared representative seed = 1, the first seed listed in campaign.json. It is not chosen by outcome.
Figures A and B use seed 1 for `redistribute_B3_6` and `redistribute_A3_B3_6`; seeds 2 and 3 are supplementary.

This note reports what the completed pilot actually produced. It does not claim optimality, statistical superiority, or that fairness guidance must improve results.

## Audit of the comparisons

### Shared references, gains and concessions

Per scenario, concatenate the 12 search archives (2 algorithms x 2 search modes x 3 seeds), drop duplicate chromosomes (first occurrence kept), keep tank-feasible rows, then compute per-DM min/max scaling, individual Pareto fronts, gains_from_front and concession_components.

The pooled sizes for the two focus scenarios are in `tables/shared_references.csv`. For `redistribute_B3_6` the pool has 6951 unique chromosomes and 6783 tank-feasible reference candidates. Individual fronts inside that set are small (utility 2, group A 1, group B 1).

These references are **retrospective**, not fixed before search. Adding or removing a run, algorithm or seed changes min/max scaling, fronts, gains, concessions and Nash scores. **Do not compare Nash values across scenarios.** Within a scenario, all four variants and both algorithms share the same reference, which is the only reason their gains are comparable to each other.

### Archive versus final population

evaluated_candidates.csv holds every unique simulated chromosome in evaluation order, not a nondominated subset.
Final selection in this campaign is applied to that full archive, not to the last population and not to a stored nondominated subset. `feasible_in_search` is recorded but is not the selection pool for `search_floors_nash`.

### posthoc_floors reuses baseline candidates

`posthoc_floors` is the baseline search archive with the `nash_with_floors` rule. `extra_simulations = 0` on every row. It is not an independent search. Computational cost of post-hoc protection is the cost of the baseline search only.

### search_floors_nash is an intentional diagnostic, not a bug

Variant mapping in `run_search_campaign.py`:

- `baseline`: diagnostic search (tank constraint only) + Nash on tank-feasible archive members
- `posthoc_floors`: same archive + Nash restricted to tank-feasible **and** floor-compliant members
- `search_floors`: floor-constrained search + Nash restricted to tank-feasible **and** floor-compliant members
- `search_floors_nash`: **same floor-constrained search archive** + unrestricted Nash on tank-feasible members

Selection is over the **complete evaluation history** of that run (unique simulated chromosomes that recover the tank), including chromosomes that were infeasible under the floor constraints. pymoo still evaluates infeasible offspring; they remain in `evaluated_candidates.csv`. On `redistribute_B3_6` / `redistribute_A3_B3_6` / `redistribute_B3_8`, `search_floors_nash` therefore selects floor-violating schedules. That is the diagnostic: floor-constrained search still **evaluates** many violating chromosomes, and unrestricted Nash on that history still prefers them. It is **not** “protection during search plus Nash among feasible survivors”; that combination is `search_floors` (and would coincide with Nash among `feasible_in_search` rows, which equal tank ∩ floors).

### Floors, tolerances, budget, feasibility

- Local floors: pressure availability ≥ 0.55 and volume service ≥ 0.85 at **every** consumer point. Point-level `<` is a violation (equality meets the floor).
- Tank: `final_level >= initial_level` with tolerance 1e-06 m.
- Constraint scales (ranking of infeasible individuals only): tank 1.6 m; floors equal to the floor values themselves. Feasibility is `g <= 0` after scaling, equivalent to the raw flags.
- Budget: 800 unique simulations, checked by shortening the last offspring batch. Every search in this campaign used exactly 800 unique simulations.
- Physical feasibility here means simulated with terminal tank recovered. Floor-compliant means every point meets both floors. Search-feasible under `local_floor_constraints` is the intersection of those two.

### Concession limits

None are specified in the configuration. Gains and concession γ are **descriptive scores** on the retrospective reference, not constraints. **Physically feasible and floor-compliant is not the same as acceptable to all DMs.** No reservation utility, concession cap, or bargaining limit was enforced.

## Numerical findings (NSGA-II, three seeds)

Seed-level values are listed as seed 1, 2, 3. `---` means that seed produced no selected solution. Failures are never averaged as zeros.

### Easy scenarios, floors already met

On `reference` (small-instance screen: 44 tank-feasible, 40 acceptable of 64) the three variants that keep or add floors select the same winners as baseline (selected 3/3, floor-compliant 3/3; post-hoc identical; search floors also selected 3/3, floor-compliant 3/3). Worst pressure of the selected solutions is 1.000 on every seed. Floor protection does not change the reported selection.

On `uplift_A3_0_B3_2`, baseline winners already meet floors (selected 3/3, floor-compliant 3/3). Post-hoc is identical. Search floors can change the chromosome while the shared Nash score stays at the same reported value on these three seeds.

On `redistribute_B3_4`, baseline winners meet floors on 2/3 seeds (seed 1 fails the pressure floor). Post-hoc changes that one seed. Search floors changes all three seeds and roughly doubles acceptable archive members (baseline 223/272/195 versus search floors 502/529/506).

On `redistribute_B3_4_demand_1.1` the **small screen** Nash winner fails the floors, but the **medium baseline** winners already meet them (3/3). Post-hoc therefore does not change selection. Search floors still changes winners and increases acceptable archive size. Screen-level post-hoc behaviour does not automatically transfer to the searched instance.

### Informative trade-offs: redistribute_B3_6 and redistribute_A3_B3_6

Small-instance screen: `redistribute_B3_6` has 44 tank-feasible, 40 below a floor, 4 acceptable, and post-hoc **does** change the enumerated Nash winner. `redistribute_A3_B3_6` is the same pattern (4 acceptable of 64).

NSGA-II search, `redistribute_B3_6`:

- Baseline selected 3/3, floor-compliant 0/3. Winners **fail** the floors on every seed (worst pressure 0.094, 0.250, 0.094; cost 0.250, 0.270, 0.245 USD). Floor-compliant archive members: 2/1/4 of 800 unique simulations. Evaluations to first compliant candidate: 592, 730, 436. Wall time 705, 650, 746 s.
- Post-hoc selected 3/3, floor-compliant 3/3, by restricting the **same** archives (no extra hydraulic simulations). Winners meet floors (worst pressure 0.552, 0.625, 0.552) at higher cost (0.327, 0.330, 0.327 USD) and lower shared Nash (0.01558, 9.331e-07, 0.01558 versus baseline 0.09234, 0.1312, 0.09373).
- Search floors selected 3/3, floor-compliant 3/3, also 800 unique simulations (wall time 1335, 795, 735 s; runtime is not a second evaluation budget). Costs 0.327, 0.327, 0.327 USD. Compliant members rise to 8/9/8. First compliant candidate is found earlier than baseline on every seed (296, 386, 396).
- Search floors + Nash selected 3/3, floor-compliant 0/3: winners **violate** floors on every seed — diagnostic over the full tank-feasible history, not a failure of selection among feasible survivors.

`redistribute_A3_B3_6` repeats the pattern: baseline selected 3/3 with floor-compliant 0/3; post-hoc and search floors recover floor-compliant winners (3/3, 3/3) at higher pumping cost. Search floors holds more compliant members (10/11/9 versus baseline 1/5/4). Both searches use 800 unique simulations.

### Negative result: redistribute_B3_8

Small screen: 0 acceptable of 64. Search: baseline selected 3/3 with floor-compliant 0/3; post-hoc selected 0/3 (`no_acceptable_found`); search floors selected 0/3 (`no_acceptable_found`). Existence label: `unknown_not_proven_infeasible`. Not finding a compliant chromosome in 800 evaluations (or in the 64-decision screen) does **not** prove that none exists in the $2^{26}$ medium space.

### Paired differences (search floors minus post-hoc)

See `tables/paired_posthoc_vs_search_floors_nsga2.csv` for all three seeds. These are paired on the same scenario and seed. Post-hoc is not an independent search.

On `redistribute_B3_6`, when both select, search floors does not uniformly dominate post-hoc on cost or Nash: seed 2 post-hoc cost is higher than search floors, while seeds 1 and 3 are nearly tied on cost. Worst-pressure differences are within a few hundredths. The consistent difference is the **archive composition** (more compliant candidates under search floors) and wall-clock time, not a second evaluation budget and not a guaranteed improvement of the selected point. Both modes used 800 unique simulations.

On `reference`, paired selected chromosomes can be identical (Δ = 0).

### Trade-offs affecting each DM

On the informative scenarios, moving from baseline to either floor-protecting rule:

- **Utility**: pumping cost rises (B3_6 baseline about 0.25 USD versus post-hoc/search about 0.33 USD). Shared `gain_utility` falls (baseline concessions on utility are smaller than those of the floor-compliant winners). Leakage changes little relative to cost.
- **Group B** (the raised / redistributed high point): worst pressure availability is the binding local indicator. Baseline winners sit well below 0.55 at B3; protected winners sit just above 0.55. Group B gains increase when floors bind.
- **Group A**: on `redistribute_B3_6` group A is not the raised target; both protected rules keep high group-A gains. On `redistribute_A3_B3_6` both high points are raised, so both groups are in the local-service conflict.

Concession γ is a normalized distance to the DM's own front relative to a conflict reference taken from other DMs' fronts **inside the retrospective pool**. No γ threshold was enforced. Large γ means a large descriptive concession, not a violated DM limit.

## NSGA-III (complementary)

Same eight objectives, population 40, Das–Dennis partitions 2, budget 800. Not a claim that NSGA-III is better or worse.

On `redistribute_B3_6`, NSGA-III **baseline** archives had **no** floor-compliant candidate for post-hoc selection (selected 0/3, floor-compliant 0/3); NSGA-II baseline had 1–4 compliant members and post-hoc selected 3/3 floor-compliant winners. Floor-constrained NSGA-III selected floor-compliant winners on all three seeds (3/3). The same pattern holds on `redistribute_A3_B3_6`. With three seeds and a short budget this is complementary pilot evidence about archive contents, not an algorithm ranking. NSGA-III scores sit on the **same retrospective reference** as NSGA-II (the pool includes both algorithms).

## What this pilot supports

- The workflow can compare baseline search, post-hoc floor selection on the **same** candidates, and floor-constrained search under a common retrospective reference.
- Local floors at 0.55 / 0.85 bind in some elevation redistributions and not others. Easy scenarios show **no material selection change**.
- Where they bind (`redistribute_B3_6`, `redistribute_A3_B3_6`), unrestricted Nash prefers cheaper, floor-violating schedules; restricting selection or the search recovers floor-compliant schedules at higher pumping cost.
- Floor-constrained search can increase the number of acceptable archive members and find the first acceptable chromosome earlier, without guaranteeing a better selected point than post-hoc on the same budget.
- `search_floors_nash` shows that evaluating infeasible offspring still fills the archive with floor-violating chromosomes that unrestricted Nash would pick.
- Failure to find an acceptable solution (`redistribute_B3_8`) is not a proof of infeasibility.

## What this pilot does not support

- Statistical superiority of any variant (n = 3 seeds, no hypothesis test).
- Comparison of Nash or concession values **across** scenarios.
- Claims about DM-acceptable bargains: no concession limits were used.
- Claims that eight-objective NSGA-II (or NSGA-III) approximates the Pareto set; from generation 2 the population is typically fully mutually nondominated.
- Claims about large-instance completeness; 800 unique evaluations is a tiny sample of 67,108,864 decisions.
- Causal claims that “fairness guidance improves fairness” in general.

## Remaining checks before stronger conclusions

1. Freeze the shared reference **before** new searches (the CSVs in `references/`) and score confirmation seeds against it; do not rebuild min/max/fronts.
2. Run the confirmation configuration (`configs/campaign_confirm.json`, seeds 4–8, NSGA-II only, budget 800). Do not treat a new pooled reference as comparable to this package.
3. If DM acceptability is in scope, declare concession caps or reservation utilities **before** search and enforce or report them explicitly.
4. Longer budgets or a designed initial sample that includes known small-instance acceptable embeddings would test whether `redistribute_B3_8` is hard or the budget is simply too small.
5. Optional: score Nash among `feasible_in_search` only, to confirm it matches `search_floors` (it should, given feasible_in_search ≡ tank ∩ floors).

## Extra simulations for the figures

None. Point-level pressure availability and volume service of selected solutions were read from `evaluated_candidates.csv`. Archived worst-pressure values were checked against `comparison.csv` (tolerance 1e-9). Hydraulic time series were not regenerated.

## Reproduction

See `README.md` in this directory.
