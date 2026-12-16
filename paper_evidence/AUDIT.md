# Comparison audit

- posthoc_floors extra_simulations are 0 on every row (reuses the baseline archive).
- search_floors_nash extra_simulations are 0 on every row (reuses the search_floors archive).
- Every search used exactly 800 unique simulations.
- posthoc_floors selected the same chromosome as baseline in 21 of 42 algorithm–scenario–seed cells (only when unrestricted Nash already met the floors).
- search_floors_nash selected a floor-violating chromosome in 18 of 42 successful selections. This follows from applying unrestricted Nash to the complete evaluation history (tank-feasible rows), not only to search-feasible individuals.
- Local floors used in search and selection: pressure availability >= 0.55, volume service >= 0.85.
- Tank feasibility is final_level >= initial_level with tolerance 1e-6 m. No DM concession limits are configured.
- Shared references are retrospective: after all searches of a scenario finish, unique chromosomes from NSGA-II and NSGA-III, both search modes and all three seeds are pooled; gains and concessions are computed on the tank-feasible subset. They were not fixed before search.

- Archive: evaluated_candidates.csv holds every unique simulated chromosome in evaluation order, not a nondominated subset.
- Acceptable: physically feasible (simulated and terminal tank recovered) and floor-compliant (every consumer point meets both local floors). This is not 'acceptable to all DMs': no concession caps or DM reservation levels are specified.
- search_floors_nash: intentional_diagnostic
- Concession limits: None
- Representative seed: Declared representative seed = 1, the first seed listed in campaign.json. It is not chosen by outcome.
