# Validation

All checks below use completed archives and the frozen spec. No extra hydraulic simulations.

## Utility and concession formulas

- u_m = 1 − Σ_j w_{mj} clip(s_j, 0, 1), s_j = (F_j − ideal_j) / (nadir_j − ideal_j).
- Unit tests: ideal → u = 1, nadir → u = 0, midpoint → u = 0.5 (`check_optimization.check_preferences`).
- Reservation d_m = r_m − c_m = 0.70 at the primary profile.
- Outside [ideal, nadir]: clipped for eligibility utilities and flagged (`utility_outside_calibration`).

## Online constraints vs offline eligibility

On seed 1 of every scenario:

- `search_floors`: `feasible_in_search` equals tank-feasible and `meets_all_local_floors`.
- `search_both`: `feasible_in_search` equals `pref_nash_both` eligibility (0 / 0 on every checked archive at the primary profile).
- Concession g_m = (r_m − c_m) − u_m matches scored u_m on sampled rows.

## Budget

Every confirmation comparison row has `unique_simulations = 800`. Search-budget count and actual unique simulations coincide. Per-run evaluator caches are not shared across runs.

## No eligible candidate

`select_with_preferences` returns `no_eligible_found` (or `no_tank_feasible_found`) and does not emit a zero-score winner. Observed: 40/40 `select_concessions`, 40/40 `select_both`, 40/40 `search_both` at the primary profile.

## Identical scoring across placement variants

`select_both` and `search_both` use the same spec, same `pref_nash_both` eligibility, and same `score_pref_nash`. They differ only in whether concession and floor inequalities are pymoo constraints during search.

## Reproducibility of selected solutions

Selected chromosomes in `tables/comparison.csv` are rows of the corresponding `evaluated_candidates.csv`. Reused pilot archives keep the original evaluation order and `run_info.json` records `reused_from`.

## Sensitivity bugfix

An earlier sensitivity pass reused the primary `meets_dm_concessions` flag. Eligibility is now always recomputed from the spec passed in (`eligible_mask` → `score_table(spec)`). Figure 3 uses the rebuilt `sensitivity.csv`.

## Degenerate surplus-Nash

At the primary profile the product score is 0 for every tank-feasible chromosome observed. `select_pref` tie counts are hundreds of archive members. Report that explicitly; do not treat those winners as ranked preferences.
