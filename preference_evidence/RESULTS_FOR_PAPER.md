# RESULTS_FOR_PAPER

Evidence for integrating **synthetic DM preferences**, **admissible utility concessions**, and **local service floors**. Numbers below come from the CSVs in this package, not from illustrative cases. The manuscript was not modified.

Synthetic utilities are **assumed experimental inputs**, not preferences elicited from stakeholders. They are distinct from the retrospective concession-γ indicator.

## Campaign

- Instance: current medium network (26 bits). Not enlarged; it supports the intended comparisons.
- Optimizer: NSGA-II only (pymoo). Same eight minimized objectives, two-point crossover, bit-flip mutation, population 40.
- Budget: **800 unique hydraulic simulations** on every search (observed min=max=800). Last generation shortened as before.
- Seeds: **1–10**, declared in `configs/campaign_preference.json` before confirmation. Seeds 1–3 of `baseline` and `search_floors` were reused from the 2026-12-09 pilot (24 archives, 0 extra simulations). Seeds were not chosen for favorable outcomes.
- Scenarios: `reference` (easy), `redistribute_B3_6`, `redistribute_A3_B3_6` (difficult), `redistribute_B3_8` (stress; small screen has no floor-compliant decision).
- Confirmation directory: `results/preference_campaign_20261214T143128_162171Z` (120 searches completed; 96 new). Wall time 4197 s with 16 workers.
- Calibration: `preference_evidence/references/` — 13 544 unique tank-feasible chromosomes from small screens + pilot medium NSGA-II archives. **0 new simulations.** Confirmation runs were not used to rebuild ideal/nadir.

## Implemented versus planned

| Mechanism | Status |
| --- | --- |
| Existing objectives, operators, WNTR PDD evaluator, NSGA-II | Unchanged |
| Frozen synthetic utilities (equal weights, r_m = 1, clip-and-flag outside [ideal, nadir]) | Implemented |
| Admissible concessions u_m ≥ r_m − c_m, c_m = 0.30 primary | Implemented |
| Distinct from retrospective γ | Implemented |
| Final score: Π_m max(u_m − d_m, 0), d_m = r_m − c_m; ties 1e-12 then smallest `decision_id` | Implemented |
| Preference-only / concessions / floors / both at **selection** | Implemented (`select_pref`, `select_concessions`, `select_floors`, `select_both`) |
| Same floors during search and selection | Implemented (`search_floors`); ordinary pymoo g ≤ 0 |
| Same floors **and** concessions during search and selection | Implemented (`search_both`); ordinary pymoo g ≤ 0 |
| Constraint scale `dm_utility` = 1.0 | Documented |
| NSGA-III | Complementary only (pilot); not in this comparison |
| Elicited stakeholder preferences | Not implemented |
| Network enlargement | Not done |

## Exploratory plots (pilot archives, 0 new simulations)

**Exploratory A** (`exploratory/exploratory_A_tradeoff.*`): worst local pressure and volume versus **retrospective** max γ, colored by pumping cost. γ is a pooled, scenario-dependent indicator, **not** an elicited preference or an enforced cap. Baseline Nash, post-hoc floors, and search floors are marked.

**Exploratory B** (`exploratory/exploratory_B_discovery_fraction.*`): fraction of NSGA-II runs (3 seeds, unsuccessful retained) that have found a tank-feasible, floor-compliant candidate versus unique simulations. On `redistribute_B3_6` / `A3_B3_6`, floor-constrained search finds one earlier; on `redistribute_B3_8` **no run** of either mode finds one. Incumbent quality is undefined until a run finds one.

These plots **do not** answer declared-utility questions. They motivate the confirmation campaign.

## Confirmation findings (10 seeds, frozen spec)

Primary profile: r_m = 1, c_m = 0.30, d_m = 0.70, floors 0.55 / 0.85.

1. **No jointly eligible candidate at the primary profile.** Every `select_concessions`, `select_both`, and `search_both` run reports `no_eligible_found` (40/40, 40/40, 40/40). This is not replaced by a zero-score winner.

2. **The surplus-Nash score is identically 0** on every selected row, because at least one DM is always below d_m = 0.70. `select_pref` therefore ties hundreds of tank-feasible chromosomes (median ~719–768) and reports the smallest `decision_id`. That is the declared tie rule operating on a flat score, **not** a preference ranking. Do not interpret `select_pref` winners as preferred compromises.

3. **Utility DM is the binding shortfall on the easy scenario.** On `reference`, selected u_utility ≈ 0.29 while group utilities ≈ 0.99. The global calibration span (cheap/leaky extremes from mixed scenarios and the small screen) places typical medium pumping/leakage near the nadir of the utility DM.

4. **Local floors remain a binding, scenario-dependent constraint**, independently of concessions:
   - `reference`: floors met; `select_floors` = `select_pref` (10/10).
   - `redistribute_B3_6` and `A3_B3_6`: `select_pref` winners have worst pressure 0 and cheap cost (~0.204 USD); `select_floors` / `search_floors` winners meet floors (median worst pressure 0.58–0.63) at higher cost (~0.328–0.330 USD) and near-zero u_utility. One seed of `select_floors` in each of these two scenarios found **no** floor-compliant archive member (9/10 selected).
   - `redistribute_B3_8`: no floor-compliant candidate in any of 10 `select_floors` or `search_floors` archives (`no_eligible_found`). Existence remains unproven in the medium instance.

5. **Placement of the same joint rule** (floors + concessions) at selection vs during search does not change discovery at the primary profile: both are empty. Conventional NSGA-II constraint handling is **not** a novel algorithm; with an empty feasible set it still spends the 800-evaluation budget.

6. **Sensitivity (post-hoc, coupled floors).** Joint eligibility appears only on `reference` at c_m = 0.50 with the looser floors (0.80 of searches at 0.55/0.85; 0.80–0.90 at 0.45/0.75). It is **0** at c_m ∈ {0.15, 0.30} on every scenario, and **0** on all three redistribution scenarios even at c_m = 0.50. Tightening the pressure floor to 0.65 (volume 0.95) empties `reference` as well. Best observed max-shortfall on `reference` is about 0.305, so c_m = 0.30 is just tighter than the best archive member; hard scenarios need c_m ≳ 0.64–0.72 for any tank-feasible chromosome on this scale.

7. **Similar DM utilities need not imply similar local outcomes — and here they do not.** On `redistribute_B3_6`, `select_pref` and floor-restricted winners have very different u_utility / u_group_B and different B3 pressure (≈0 vs ≈0.6). Figure 4 is diagnostic, not a claim of hidden local harm under equal u_m.

8. **Outside-calibration flags** occur on some redistribution archives; they are clipped for u_m and counted, not dropped.

## Proposed captions

**Figure 1.** Tank-feasible candidates on the frozen utility scale. x: maximum positive shortfall from r_m = 1. y: worst local pressure availability and worst volumetric service. Color: pumping cost. Dashed lines: declared service floors. Dotted vertical line: primary concession cap c_m = 0.30. Markers: selected rows under variants that found a candidate. No jointly eligible marker exists at the primary profile.

**Figure 2.** Fraction of NSGA-II runs (10 seeds) with at least one **jointly** eligible candidate (floors and u_m ≥ r_m − c_m) versus unique simulations. Unsuccessful runs are retained. At the primary profile the fraction is 0 for diagnostic search, floor-constrained search, and jointly constrained search. Shaded bands are Bernoulli standard errors (degenerate at 0).

**Figure 3.** Post-hoc compatibility of concession caps and coupled (pressure, volume) floors. Color: fraction of searches whose archive contains a jointly eligible chromosome. Search-time constraints stay at the primary profile. Joint eligibility is found only on `reference` at c_m = 0.50 with the two looser floor pairs.

**Figure 4.** Declared DM utilities and node-level pressure/volume of selected solutions on `redistribute_B3_6` and `redistribute_A3_B3_6`. Group and node identities are preserved. Floor-restricted winners protect B3 (and A3) that `select_pref` leaves at ~0 pressure, at the cost of collapsing u_utility.

**Exploratory B** may replace Figure 2 in the paper if the joint-eligibility curve (all zeros) is too uninformative; it shows floor discovery under the previous three-seed pilot.

## Recommended pair for the paper

1. **Figure 1** — declared concession–service trade-off on a common utility scale.
2. **Figure 3** — requirement compatibility, including the empty cells.

Figure 4 is the better companion if the narrative is local outcomes vs DM utilities. Figure 2 is a valid null result but is visually redundant with the primary column of Figure 3. Preserve the empty cells and the `redistribute_B3_8` failures.

## Limitations

- Utilities are synthetic and globally calibrated; a different independent calibration would move c_m.
- Surplus-Nash relative to d_m = 0.70 cannot rank solutions when the feasible surplus set is empty.
- Sensitivity of search-time concessions uses only the primary c_m; looser c_m is selection-only.
- Ten seeds on the medium instance; no claim about a larger network.
- Failure to find a jointly eligible point does not prove none exists.
- `select_pref` winners at a flat zero score should not be cited as preference-optimal.

## Commands

```
python calibrate_preferences.py
python make_preference_evidence.py --exploratory-only
python run_preference_campaign.py configs/campaign_preference.json --benchmark-only
python run_preference_campaign.py configs/campaign_preference.json --skip-benchmark --workers 16
python run_preference_campaign.py --finalize results/preference_campaign_20261214T143128_162171Z
python make_preference_evidence.py --campaign results/preference_campaign_20261214T143128_162171Z
```

## Source files

- Per-seed confirmation: `tables/comparison.csv`
- Sensitivity grid: `tables/sensitivity.csv`
- Best shortfall per seed: `tables/per_seed_best_shortfall.csv`
- Figure source CSVs: `figures/source/`, `exploratory/source/`
- Frozen spec and calibration: `references/`
- Design freeze: `FROZEN_DESIGN.json`, `configs/campaign_preference.json`
- Software: `PROVENANCE.json` (Python 3.11.18, numpy 2.4.6, pandas 3.1.1, pymoo 0.6.1.5, wntr 1.5.0, matplotlib 3.11.2)
