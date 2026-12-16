# Paper evidence package

Frozen source campaign: `/media/pedro/Acer/Users/pedro/Documents/Doutorado/Projeto de Pesquisa/fairness_experiment/results/search_campaign_20261209T133600_246030Z`.

This directory holds tables, figures and the results note for manuscript integration. It does **not** include the 84 full evaluation archives (about 1 MB CSV each). Those remain under `results/search_campaign_20261209T133600_246030Z/runs/`.

## Regenerate (from the repository root)

```bash
conda activate fairness_experiment
python make_paper_evidence.py --campaign-dir /media/pedro/Acer/Users/pedro/Documents/Doutorado/Projeto de Pesquisa/fairness_experiment/results/search_campaign_20261209T133600_246030Z
```

Requires the completed campaign directory. Does not re-run searches.

## Confirmation campaign (not launched)

```bash
python run_search_campaign.py configs/campaign_confirm.json --workers 16
```

Seeds 4–8, NSGA-II only, same seven scenarios and 800 unique simulations. To keep Nash/concession numbers comparable to this package, score new archives against `references/*.csv` rather than rebuilding fronts:

```bash
python make_paper_evidence.py --score-against paper_evidence/references --campaign-dir results/search_campaign_<new>
```

## Contents

- `RESULTS_FOR_PAPER.md` — findings, limitations, claims supported and not supported
- `AUDIT.md` / `audit.json` — comparison audit
- `tables/` — CSV and compact LaTeX snippets
- `figures/` — PDF (fonttype 42) and 300 dpi PNG; `source/` CSVs
- `references/` — frozen shared-reference tables used by the pilot
- `configs/` — campaign, medium search, and confirmation JSON

Representative seed for the main figures: **1** (first declared campaign seed).
