# Exploratory archive analysis (no new hydraulic simulations)

These plots reuse the completed 2026-12-09 pilot campaign
(NSGA-II, seeds 1–3). They are **exploratory**. They do not use the
declared synthetic utilities of the confirmation campaign.

## Figure A — retrospective concession versus local service

- x is `max_concession_gamma` from the pooled tank-feasible unique
  chromosomes of each scenario. This is a **retrospective,
  pool-dependent indicator**, not an elicited preference and not an
  enforced concession limit.
- The γ scale is **not comparable across scenarios**, because each
  scenario rebuilds its own pooled reference.
- Color is pumping cost. Selected points distinguish baseline Nash,
  post-hoc floors, and search floors.

## Figure B — discovery of tank-feasible, floor-compliant candidates

- Every NSGA-II run of every scenario is retained, including runs
  that never find a compliant candidate.
- Baseline discovery is post-hoc filtering of the diagnostic archive.
- Search-floors discovery uses the same floors during search.
- Incumbent quality is the best worst-pressure among eligible
  candidates found so far; it is undefined until a run finds one.

## What these plots establish

- Unrestricted Nash can select locally unprotected points on the
  same archive that also contains floor-compliant members.
- Floor-constrained search changes which region is visited; it is
  not the same comparison as post-hoc filtering of a diagnostic archive.
- Three seeds are too few to estimate discovery rates with useful
  uncertainty. Treat the fraction curves as exploratory.

## Questions that require the new experiment

1. Do **declared** DM utilities and admissible concessions `c_m`
   (frozen before search) change selection relative to retrospective γ?
2. Can concession limits and local floors be met jointly, and how
   often is that set empty within an 800-evaluation budget?
3. Does enforcing the **same** eligibility during search, rather than
   only at selection, change discovery under equal unique-simulation budgets?
4. Can similar DM utilities coexist with different local node outcomes?
