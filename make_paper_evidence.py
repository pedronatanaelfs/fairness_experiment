"""Build a paper evidence package from a completed search campaign.

Reads saved archives only. Does not re-run the campaign. Extra hydraulic
simulations are not required: point-level service is already in each archive.
"""

from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from main import load_config
from run_campaign import make_scenarios
from run_search_campaign import (
    SEARCH_MODES,
    VARIANTS,
    feasibility_counts,
    select_with_reference,
)


PROJECT = Path(__file__).resolve().parent
DEFAULT_CAMPAIGN = PROJECT / "results" / "search_campaign_20261209T133600_246030Z"
REPRESENTATIVE_SEED = 1
FOCUS_SCENARIOS = ("redistribute_B3_6", "redistribute_A3_B3_6")
PRESSURE_FLOOR = 0.55
VOLUME_FLOOR = 0.85
CONSUMERS = ("A1", "A2", "A3", "B1", "B2", "B3")
VARIANT_ORDER = ("baseline", "posthoc_floors", "search_floors", "search_floors_nash")
PAPER_VARIANTS = ("baseline", "posthoc_floors", "search_floors")
VARIANT_LABELS = {
    "baseline": "Baseline",
    "posthoc_floors": "Post-hoc floors",
    "search_floors": "Search floors",
    "search_floors_nash": "Search floors + Nash",
}
PAPER_VARIANT_LABELS = {
    "baseline": "Baseline + unrestricted Nash",
    "posthoc_floors": "Same archive + restricted Nash",
    "search_floors": "Floor-constrained search + restricted Nash",
}
VARIANT_COLORS = {
    "baseline": "#4C78A8",
    "posthoc_floors": "#F58518",
    "search_floors": "#54A24B",
    "search_floors_nash": "#B279A2",
}
MODE_COLORS = {"baseline": "#4C78A8", "search_floors": "#54A24B"}


def as_bool(series: pd.Series) -> pd.Series:
    """Map truthy labels to pandas nullable booleans. Missing values stay missing.

    ``astype(bool)`` would turn NaN into True, which incorrectly marked
    ``no_acceptable_found`` rows as floor-compliant.
    """
    return series.replace({"True": True, "False": False, True: True, False: False}).astype("boolean")


def three(values, fmt: str = "{:.3f}", empty: str = "---") -> str:
    """Format up to three seed values without substituting zeros for missing ones."""
    parts = []
    for value in values:
        try:
            missing = value is None or pd.isna(value)
        except (TypeError, ValueError):
            missing = False
        if missing or (isinstance(value, float) and not np.isfinite(value)):
            parts.append(empty)
        else:
            parts.append(fmt.format(value))
    return ", ".join(parts)


def latex_escape(text) -> str:
    return str(text).replace("_", r"\_")


def run_directory(campaign: Path, scenario: str, algorithm: str, mode: str, seed: int) -> Path:
    return campaign / "runs" / scenario / f"{algorithm}_{mode}_seed{seed}"


def load_archive(campaign: Path, scenario: str, algorithm: str, mode: str, seed: int) -> pd.DataFrame:
    table = pd.read_csv(run_directory(campaign, scenario, algorithm, mode, seed) / "evaluated_candidates.csv")
    table["meets_all_local_floors"] = as_bool(table["meets_all_local_floors"])
    table["meets_terminal_storage_requirement"] = as_bool(table["meets_terminal_storage_requirement"])
    table["feasible_in_search"] = as_bool(table["feasible_in_search"])
    return table


def variant_mode(variant: str) -> str:
    return VARIANTS[variant][0]


def selected_row(archive: pd.DataFrame, chromosome: str) -> pd.Series:
    matches = archive.loc[archive["chromosome"].eq(chromosome)]
    if len(matches) != 1:
        raise ValueError(f"Expected one archive row for {chromosome!r}, found {len(matches)}.")
    return matches.iloc[0]


def audit(campaign: Path, comparison: pd.DataFrame) -> dict:
    """Check the comparisons that the paper evidence relies on. Raise on a substantive bug."""
    findings = []
    issues = []

    extra_posthoc = comparison.loc[comparison["variant"].eq("posthoc_floors"), "extra_simulations"]
    extra_sfn = comparison.loc[comparison["variant"].eq("search_floors_nash"), "extra_simulations"]
    if not extra_posthoc.eq(0).all():
        issues.append("posthoc_floors recorded extra simulations; it must reuse the baseline archive.")
    findings.append("posthoc_floors extra_simulations are 0 on every row (reuses the baseline archive).")

    if not extra_sfn.eq(0).all():
        issues.append("search_floors_nash recorded extra simulations; it must reuse the search_floors archive.")
    findings.append("search_floors_nash extra_simulations are 0 on every row (reuses the search_floors archive).")

    searches = comparison.loc[comparison["variant"].isin(("baseline", "search_floors"))]
    if not searches["unique_simulations"].eq(800).all():
        issues.append("A search used a unique-simulation count other than 800.")
    findings.append("Every search used exactly 800 unique simulations.")

    paired = comparison.pivot_table(
        index=["scenario", "algorithm", "seed"],
        columns="variant",
        values="chromosome",
        aggfunc="first",
    )
    same = paired["baseline"].eq(paired["posthoc_floors"])
    findings.append(
        f"posthoc_floors selected the same chromosome as baseline in {int(same.sum())} of "
        f"{int(same.notna().sum())} algorithm–scenario–seed cells (only when unrestricted Nash already met the floors)."
    )

    # search_floors_nash may pick floor violators because selection uses the full tank-feasible archive.
    sfn = comparison.loc[comparison["variant"].eq("search_floors_nash") & comparison["selection_status"].eq("selected")]
    violating = ~as_bool(sfn["meets_all_local_floors"])
    findings.append(
        f"search_floors_nash selected a floor-violating chromosome in {int(violating.sum())} of "
        f"{len(sfn)} successful selections. This follows from applying unrestricted Nash to the "
        "complete evaluation history (tank-feasible rows), not only to search-feasible individuals."
    )

    campaign_cfg = json.loads((campaign / "campaign.json").read_text(encoding="utf-8"))
    medium = load_config(PROJECT / campaign_cfg["search_config"])
    floors = medium["optimization"]["fairness"]["local_service_floors"]
    if floors != {"pressure_availability_ratio": PRESSURE_FLOOR, "volume_service_ratio": VOLUME_FLOOR}:
        issues.append(f"Unexpected floors: {floors}")
    findings.append(
        f"Local floors used in search and selection: pressure availability >= {PRESSURE_FLOOR}, "
        f"volume service >= {VOLUME_FLOOR}."
    )
    findings.append(
        "Tank feasibility is final_level >= initial_level with tolerance 1e-6 m. "
        "No DM concession limits are configured."
    )
    findings.append(
        "Shared references are retrospective: after all searches of a scenario finish, unique "
        "chromosomes from NSGA-II and NSGA-III, both search modes and all three seeds are pooled; "
        "gains and concessions are computed on the tank-feasible subset. They were not fixed before search."
    )

    if issues:
        raise RuntimeError("Audit failed: " + " ".join(issues))

    return {
        "campaign": str(campaign),
        "representative_seed_rule": (
            f"Declared representative seed = {REPRESENTATIVE_SEED}, the first seed listed in "
            "campaign.json. It is not chosen by outcome."
        ),
        "search_floors_nash": "intentional_diagnostic",
        "concession_limits": None,
        "acceptable_definition": (
            "physically feasible (simulated and terminal tank recovered) and floor-compliant "
            "(every consumer point meets both local floors). This is not 'acceptable to all DMs': "
            "no concession caps or DM reservation levels are specified."
        ),
        "archive_definition": (
            "evaluated_candidates.csv holds every unique simulated chromosome in evaluation order, "
            "not a nondominated subset."
        ),
        "reference_construction": (
            "Per scenario, concatenate the 12 search archives (2 algorithms x 2 search modes x 3 seeds), "
            "drop duplicate chromosomes (first occurrence kept), keep tank-feasible rows, then compute "
            "per-DM min/max scaling, individual Pareto fronts, gains_from_front and concession_components."
        ),
        "findings": findings,
        "issues": issues,
    }


def design_table(campaign: Path) -> pd.DataFrame:
    campaign_cfg = json.loads((campaign / "campaign.json").read_text(encoding="utf-8"))
    medium = load_config(PROJECT / campaign_cfg["search_config"])
    small = load_config(PROJECT / campaign_cfg["screen_config"])
    elevations = make_scenarios()
    opt = medium["optimization"]
    gene_p = opt["mutation"]["gene_probability"]
    n_var = 26
    effective_gene_p = min(0.5, 1 / n_var) if gene_p is None else gene_p
    rows = []

    for scenario in campaign_cfg["scenarios"]:
        elev = elevations[scenario["elevations"]]
        rows.append({
            "scenario": scenario["name"],
            "elevations": scenario["elevations"],
            "demand_scale": scenario["demand_scale"],
            "elevation_m": "; ".join(f"{node}={elev[node]:g}" for node in CONSUMERS),
            "screen_instance": "small (4 pump blocks + 2 valves, 64 decisions)",
            "search_instance": "medium (24 hourly pump blocks + 2 valves, 67,108,864 decisions)",
            "algorithms": "NSGA-II (primary), NSGA-III (complementary)",
            "pop_size": 40,
            "nsga3_reference_partitions": 2,
            "crossover": f"{opt['crossover']['name']} p={opt['crossover']['probability']}",
            "mutation": (
                f"bitflip individual_probability={opt['mutation']['individual_probability']}, "
                f"gene_probability=min(0.5, 1/26)={effective_gene_p:.4f}"
            ),
            "seeds": "1, 2, 3",
            "budget": "800 unique simulations (never exceeded; last generation shortened)",
            "pressure_floor": PRESSURE_FLOOR,
            "volume_floor": VOLUME_FLOOR,
            "tank_tolerance_m": 1e-6,
            "reference": (
                "retrospective pooled tank-feasible unique chromosomes from all 12 searches of the scenario"
            ),
            "screen_config": campaign_cfg["screen_config"],
            "search_config": campaign_cfg["search_config"],
            "small_B3_elevation_m": small["network"]["junctions"]["items"][5]["elevation_m"],
            "medium_B3_before_scenario_m": medium["network"]["junctions"]["items"][5]["elevation_m"],
        })
    return pd.DataFrame(rows)


def seed_results(comparison: pd.DataFrame) -> pd.DataFrame:
    table = comparison.copy()
    if "meets_all_local_floors" in table:
        table["meets_all_local_floors"] = as_bool(table["meets_all_local_floors"])
        # A missing selection has no winner; do not inherit a floor flag.
        table.loc[table["selection_status"].ne("selected"), "meets_all_local_floors"] = pd.NA
    table["selected"] = table["selection_status"].eq("selected")
    table["selected_meets_floors"] = table["selected"] & table["meets_all_local_floors"].eq(True)
    return table.sort_values(["algorithm", "scenario", "variant", "seed"])


def summarize_nsga2(seed_table: pd.DataFrame) -> pd.DataFrame:
    nsga2 = seed_table.loc[seed_table["algorithm"].eq("nsga2")]
    rows = []

    for (scenario, variant), group in nsga2.groupby(["scenario", "variant"], sort=False):
        rows.append({
            "scenario": scenario,
            "variant": variant,
            "search_mode": group["search_mode"].iloc[0],
            "selection_rule": group["selection_rule"].iloc[0],
            "unique_simulations": int(group["unique_simulations"].iloc[0]),
            "wall_seconds_s1": float(group.loc[group["seed"].eq(1), "wall_seconds"].iloc[0]),
            "wall_seconds_s2": float(group.loc[group["seed"].eq(2), "wall_seconds"].iloc[0]),
            "wall_seconds_s3": float(group.loc[group["seed"].eq(3), "wall_seconds"].iloc[0]),
            "selected_count": f"{int(group['selected'].sum())}/3",
            "selected_meeting_floors": f"{int(group['selected_meets_floors'].sum())}/3",
            "failures": int((~group["selected"]).sum()),
            "failure_status": (
                group.loc[~group["selected"], "selection_status"].unique().tolist() or ""
            ),
            "acceptable_out_of_800_s1": group.loc[group["seed"].eq(1), "acceptable"].iloc[0],
            "acceptable_out_of_800_s2": group.loc[group["seed"].eq(2), "acceptable"].iloc[0],
            "acceptable_out_of_800_s3": group.loc[group["seed"].eq(3), "acceptable"].iloc[0],
            "evals_to_first_acceptable_s1": group.loc[group["seed"].eq(1), "simulations_to_first_acceptable"].iloc[0],
            "evals_to_first_acceptable_s2": group.loc[group["seed"].eq(2), "simulations_to_first_acceptable"].iloc[0],
            "evals_to_first_acceptable_s3": group.loc[group["seed"].eq(3), "simulations_to_first_acceptable"].iloc[0],
            "worst_pressure_s1": selected_metric(group, 1, "worst_pressure_availability_ratio"),
            "worst_pressure_s2": selected_metric(group, 2, "worst_pressure_availability_ratio"),
            "worst_pressure_s3": selected_metric(group, 3, "worst_pressure_availability_ratio"),
            "worst_volume_s1": selected_metric(group, 1, "worst_volume_service_ratio"),
            "worst_volume_s2": selected_metric(group, 2, "worst_volume_service_ratio"),
            "worst_volume_s3": selected_metric(group, 3, "worst_volume_service_ratio"),
            "pumping_cost_s1": selected_metric(group, 1, "pumping_cost_usd"),
            "pumping_cost_s2": selected_metric(group, 2, "pumping_cost_usd"),
            "pumping_cost_s3": selected_metric(group, 3, "pumping_cost_usd"),
            "leakage_s1": selected_metric(group, 1, "leakage_volume_m3"),
            "leakage_s2": selected_metric(group, 2, "leakage_volume_m3"),
            "leakage_s3": selected_metric(group, 3, "leakage_volume_m3"),
            "gain_utility_s1": selected_metric(group, 1, "gain_utility"),
            "gain_utility_s2": selected_metric(group, 2, "gain_utility"),
            "gain_utility_s3": selected_metric(group, 3, "gain_utility"),
            "gain_group_A_s1": selected_metric(group, 1, "gain_group_A"),
            "gain_group_A_s2": selected_metric(group, 2, "gain_group_A"),
            "gain_group_A_s3": selected_metric(group, 3, "gain_group_A"),
            "gain_group_B_s1": selected_metric(group, 1, "gain_group_B"),
            "gain_group_B_s2": selected_metric(group, 2, "gain_group_B"),
            "gain_group_B_s3": selected_metric(group, 3, "gain_group_B"),
            "concession_utility_s1": selected_metric(group, 1, "concession_gamma_utility"),
            "concession_utility_s2": selected_metric(group, 2, "concession_gamma_utility"),
            "concession_utility_s3": selected_metric(group, 3, "concession_gamma_utility"),
            "concession_group_A_s1": selected_metric(group, 1, "concession_gamma_group_A"),
            "concession_group_A_s2": selected_metric(group, 2, "concession_gamma_group_A"),
            "concession_group_A_s3": selected_metric(group, 3, "concession_gamma_group_A"),
            "concession_group_B_s1": selected_metric(group, 1, "concession_gamma_group_B"),
            "concession_group_B_s2": selected_metric(group, 2, "concession_gamma_group_B"),
            "concession_group_B_s3": selected_metric(group, 3, "concession_gamma_group_B"),
            "nash_s1": selected_metric(group, 1, "score_nash"),
            "nash_s2": selected_metric(group, 2, "score_nash"),
            "nash_s3": selected_metric(group, 3, "score_nash"),
            "winner_meets_floors_s1": selected_metric(group, 1, "meets_all_local_floors"),
            "winner_meets_floors_s2": selected_metric(group, 2, "meets_all_local_floors"),
            "winner_meets_floors_s3": selected_metric(group, 3, "meets_all_local_floors"),
        })
    return pd.DataFrame(rows)


def selected_metric(group: pd.DataFrame, seed: int, column: str):
    row = group.loc[group["seed"].eq(seed)].iloc[0]
    if row["selection_status"] != "selected":
        return np.nan
    return row[column]


def paired_differences(seed_table: pd.DataFrame) -> pd.DataFrame:
    """Seed-level posthoc_floors minus search_floors, NSGA-II. Missing selections stay missing."""
    nsga2 = seed_table.loc[seed_table["algorithm"].eq("nsga2")]
    metrics = [
        "pumping_cost_usd",
        "leakage_volume_m3",
        "worst_pressure_availability_ratio",
        "worst_volume_service_ratio",
        "gain_utility",
        "gain_group_A",
        "gain_group_B",
        "concession_gamma_utility",
        "concession_gamma_group_A",
        "concession_gamma_group_B",
        "score_nash",
        "acceptable",
        "simulations_to_first_acceptable",
    ]
    rows = []

    for (scenario, seed), group in nsga2.groupby(["scenario", "seed"]):
        post = group.loc[group["variant"].eq("posthoc_floors")].iloc[0]
        search = group.loc[group["variant"].eq("search_floors")].iloc[0]
        both = bool(post["selected"]) and bool(search["selected"])
        row = {
            "scenario": scenario,
            "seed": int(seed),
            "posthoc_status": post["selection_status"],
            "search_floors_status": search["selection_status"],
            "both_selected": both,
            "same_chromosome": (
                post["chromosome"] == search["chromosome"] if both else pd.NA
            ),
        }
        for metric in metrics:
            if metric in ("acceptable", "simulations_to_first_acceptable"):
                row[f"posthoc_{metric}"] = post[metric]
                row[f"search_{metric}"] = search[metric]
                row[f"delta_search_minus_posthoc_{metric}"] = search[metric] - post[metric]
            elif both:
                row[f"posthoc_{metric}"] = post[metric]
                row[f"search_{metric}"] = search[metric]
                row[f"delta_search_minus_posthoc_{metric}"] = search[metric] - post[metric]
            else:
                row[f"posthoc_{metric}"] = post[metric] if post["selected"] else np.nan
                row[f"search_{metric}"] = search[metric] if search["selected"] else np.nan
                row[f"delta_search_minus_posthoc_{metric}"] = np.nan
        rows.append(row)

    return pd.DataFrame(rows).sort_values(["scenario", "seed"])


def nsga3_summary(seed_table: pd.DataFrame) -> pd.DataFrame:
    nsga3 = seed_table.loc[seed_table["algorithm"].eq("nsga3")]
    rows = []

    for (scenario, variant), group in nsga3.groupby(["scenario", "variant"], sort=False):
        rows.append({
            "scenario": scenario,
            "variant": variant,
            "selected_count": f"{int(group['selected'].sum())}/3",
            "selected_meeting_floors": f"{int(group['selected_meets_floors'].sum())}/3",
            "failures": int((~group["selected"]).sum()),
            "acceptable_s1": group.loc[group["seed"].eq(1), "acceptable"].iloc[0],
            "acceptable_s2": group.loc[group["seed"].eq(2), "acceptable"].iloc[0],
            "acceptable_s3": group.loc[group["seed"].eq(3), "acceptable"].iloc[0],
            "winner_meets_floors": three(
                [selected_metric(group, seed, "meets_all_local_floors") for seed in (1, 2, 3)],
                fmt="{}",
            ),
            "pumping_cost": three([selected_metric(group, seed, "pumping_cost_usd") for seed in (1, 2, 3)]),
            "worst_pressure": three(
                [selected_metric(group, seed, "worst_pressure_availability_ratio") for seed in (1, 2, 3)]
            ),
            "nash": three([selected_metric(group, seed, "score_nash") for seed in (1, 2, 3)], fmt="{:.4g}"),
        })
    return pd.DataFrame(rows)


def latex_design(design: pd.DataFrame) -> str:
    first = design.iloc[0]
    scenario_lines = " \\\\\n".join(
        f"{latex_escape(row.scenario)} & {latex_escape(row.elevation_m)} & {row.demand_scale:g}"
        for row in design.itertuples()
    )
    return f"""% Campaign design. Generated by make_paper_evidence.py.
\\begin{{tabular}}{{ll}}
\\hline
Screen instance & {latex_escape(first.screen_instance)} \\\\
Search instance & {latex_escape(first.search_instance)} \\\\
Algorithms & {first.algorithms} \\\\
Population size & {first.pop_size} (NSGA-III Das--Dennis partitions = {first.nsga3_reference_partitions}) \\\\
Operators & {latex_escape(first.crossover)}; {latex_escape(first.mutation)} \\\\
Seeds & {first.seeds} \\\\
Budget & {first.budget} \\\\
Local floors & pressure availability $\\ge$ {first.pressure_floor:g}; volume service $\\ge$ {first.volume_floor:g} \\\\
Tank tolerance & {first.tank_tolerance_m:g} m \\\\
Shared reference & {first.reference} \\\\
\\hline
\\end{{tabular}}

% Scenarios
\\begin{{tabular}}{{llc}}
\\hline
Scenario & Elevations (m) & Demand scale \\\\
\\hline
{scenario_lines} \\\\
\\hline
\\end{{tabular}}
"""


def latex_nsga2_results(summary: pd.DataFrame) -> str:
    lines = []
    for row in summary.itertuples():
        first = three(
            [row.evals_to_first_acceptable_s1, row.evals_to_first_acceptable_s2, row.evals_to_first_acceptable_s3],
            fmt="{:.0f}",
        )
        acceptable = three(
            [row.acceptable_out_of_800_s1, row.acceptable_out_of_800_s2, row.acceptable_out_of_800_s3],
            fmt="{:.0f}",
        )
        lines.append(
            f"{latex_escape(row.scenario)} & {latex_escape(row.variant)} & {row.selected_count} & "
            f"{row.selected_meeting_floors} & {acceptable} & {first} & "
            f"{three([row.worst_pressure_s1, row.worst_pressure_s2, row.worst_pressure_s3])} & "
            f"{three([row.worst_volume_s1, row.worst_volume_s2, row.worst_volume_s3])} & "
            f"{three([row.pumping_cost_s1, row.pumping_cost_s2, row.pumping_cost_s3])} & "
            f"{three([row.leakage_s1, row.leakage_s2, row.leakage_s3])} & "
            f"{three([row.nash_s1, row.nash_s2, row.nash_s3], fmt='{:.4g}')} \\\\"
        )
    body = "\n".join(lines)
    return f"""% NSGA-II seed-level results (seeds 1, 2, 3). --- = no selected solution.
% Do not compare Nash scores across scenarios (different retrospective references).
\\begin{{tabular}}{{llccccccccc}}
\\hline
Scenario & Variant & Selected & Floor-compliant sel. & Acceptable/800 & Evals to first acc. & Worst press. & Worst vol. & Cost (USD) & Leakage (m$^3$) & Nash \\\\
\\hline
{body}
\\hline
\\end{{tabular}}
"""


def latex_nsga2_gains(summary: pd.DataFrame) -> str:
    lines = []
    for row in summary.itertuples():
        lines.append(
            f"{latex_escape(row.scenario)} & {latex_escape(row.variant)} & {row.selected_count} & "
            f"{row.selected_meeting_floors} & "
            f"{three([row.gain_utility_s1, row.gain_utility_s2, row.gain_utility_s3])} & "
            f"{three([row.gain_group_A_s1, row.gain_group_A_s2, row.gain_group_A_s3])} & "
            f"{three([row.gain_group_B_s1, row.gain_group_B_s2, row.gain_group_B_s3])} & "
            f"{three([row.concession_utility_s1, row.concession_utility_s2, row.concession_utility_s3])} & "
            f"{three([row.concession_group_A_s1, row.concession_group_A_s2, row.concession_group_A_s3])} & "
            f"{three([row.concession_group_B_s1, row.concession_group_B_s2, row.concession_group_B_s3])} \\\\"
        )
    body = "\n".join(lines)
    return f"""% NSGA-II per-DM gains and concession gamma (seeds 1, 2, 3) on the retrospective shared reference.
% Do not compare these values across scenarios.
\\begin{{tabular}}{{llcccccccc}}
\\hline
Scenario & Variant & Selected & Floor-compliant sel. & Gain util. & Gain A & Gain B & Conc. util. & Conc. A & Conc. B \\\\
\\hline
{body}
\\hline
\\end{{tabular}}
"""


def latex_nsga3(summary: pd.DataFrame) -> str:
    lines = []
    for row in summary.itertuples():
        lines.append(
            f"{latex_escape(row.scenario)} & {latex_escape(row.variant)} & {row.selected_count} & "
            f"{row.selected_meeting_floors} & "
            f"{int(row.acceptable_s1)}, {int(row.acceptable_s2)}, {int(row.acceptable_s3)} & "
            f"{row.worst_pressure} & {row.pumping_cost} & {row.nash} \\\\"
        )
    body = "\n".join(lines)
    return f"""% NSGA-III complementary (same eight objectives and budget). Seeds 1, 2, 3.
\\begin{{tabular}}{{llcccccc}}
\\hline
Scenario & Variant & Selected & Floor-compliant sel. & Acceptable/800 & Worst press. & Cost (USD) & Nash \\\\
\\hline
{body}
\\hline
\\end{{tabular}}
"""


def paper_results_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Compact NSGA-II table for the two difficult scenarios in the main paper."""
    rows = []
    for scenario in FOCUS_SCENARIOS:
        for variant in PAPER_VARIANTS:
            row = summary.loc[summary["scenario"].eq(scenario) & summary["variant"].eq(variant)].iloc[0]
            rows.append({
                "scenario": scenario,
                "variant": variant,
                "variant_label": PAPER_VARIANT_LABELS[variant],
                "selected_meeting_floors": row.selected_meeting_floors,
                "compliant_candidates": three(
                    [
                        row.acceptable_out_of_800_s1,
                        row.acceptable_out_of_800_s2,
                        row.acceptable_out_of_800_s3,
                    ],
                    fmt="{:.0f}",
                ),
                "sims_to_first_compliant": three(
                    [
                        row.evals_to_first_acceptable_s1,
                        row.evals_to_first_acceptable_s2,
                        row.evals_to_first_acceptable_s3,
                    ],
                    fmt="{:.0f}",
                ),
                "selected_pumping_cost_usd": three(
                    [row.pumping_cost_s1, row.pumping_cost_s2, row.pumping_cost_s3]
                ),
            })
    return pd.DataFrame(rows)


def latex_paper_results(table: pd.DataFrame) -> str:
    scenario_short = {
        "redistribute_B3_6": r"B3$+$6\,m",
        "redistribute_A3_B3_6": r"A3\&B3$+$6\,m",
    }
    variant_short = {
        "baseline": "Baseline + unrestricted Nash",
        "posthoc_floors": "Same archive + restricted Nash",
        "search_floors": "Floor-constrained + restricted Nash",
    }
    lines = []
    for row in table.itertuples():
        lines.append(
            f"{scenario_short[row.scenario]} & {variant_short[row.variant]} & "
            f"{row.selected_meeting_floors} & {row.compliant_candidates} & "
            f"{row.sims_to_first_compliant} & {row.selected_pumping_cost_usd} \\\\"
        )
    body = "\n".join(lines)
    return f"""% Compact NSGA-II results for the main paper. Seed-level values are 1, 2, 3.
% --- = no selected solution. Do not replace missing selections with zeros.
\\begin{{tabular}}{{@{{}}llcccc@{{}}}}
\\toprule
Scenario & Variant & Floors met & Compliant cand. & First compliant & Cost (USD) \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
"""


def latex_paired(paired: pd.DataFrame) -> str:
    lines = []
    for row in paired.itertuples():
        delta_cost = "---" if not row.both_selected else f"{row.delta_search_minus_posthoc_pumping_cost_usd:.4f}"
        delta_p = "---" if not row.both_selected else f"{row.delta_search_minus_posthoc_worst_pressure_availability_ratio:.4f}"
        delta_v = "---" if not row.both_selected else f"{row.delta_search_minus_posthoc_worst_volume_service_ratio:.4f}"
        delta_n = "---" if not row.both_selected else f"{row.delta_search_minus_posthoc_score_nash:.4g}"
        lines.append(
            f"{latex_escape(row.scenario)} & {row.seed} & {latex_escape(row.posthoc_status)} & "
            f"{latex_escape(row.search_floors_status)} & {delta_cost} & {delta_p} & {delta_v} & {delta_n} \\\\"
        )
    body = "\n".join(lines)
    return f"""% Paired differences: search_floors minus posthoc_floors, NSGA-II, all three seeds.
% Positive cost means search floors selected a more expensive schedule.
\\begin{{tabular}}{{llcccccc}}
\\hline
Scenario & Seed & Post-hoc status & Search-floors status & $\\Delta$ cost & $\\Delta$ worst press. & $\\Delta$ worst vol. & $\\Delta$ Nash \\\\
\\hline
{body}
\\hline
\\end{{tabular}}
"""


def style_figures() -> None:
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 9,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def figure_a_data(campaign: Path, comparison: pd.DataFrame, scenario: str, seed: int) -> pd.DataFrame:
    rows = []
    subset = comparison.loc[
        comparison["scenario"].eq(scenario)
        & comparison["algorithm"].eq("nsga2")
        & comparison["seed"].eq(seed)
    ]

    for variant in VARIANT_ORDER:
        row = subset.loc[subset["variant"].eq(variant)].iloc[0]
        record = {
            "scenario": scenario,
            "seed": seed,
            "variant": variant,
            "selection_status": row["selection_status"],
            "chromosome": row.get("chromosome"),
            "meets_all_local_floors": row.get("meets_all_local_floors"),
        }
        if row["selection_status"] != "selected":
            for node in CONSUMERS:
                record[f"{node}_pressure"] = np.nan
                record[f"{node}_volume"] = np.nan
            rows.append(record)
            continue

        archive = load_archive(campaign, scenario, "nsga2", variant_mode(variant), seed)
        chosen = selected_row(archive, row["chromosome"])
        if abs(chosen["worst_pressure_availability_ratio"] - row["worst_pressure_availability_ratio"]) > 1e-9:
            raise ValueError("Archived worst pressure disagrees with comparison.csv.")
        for node in CONSUMERS:
            record[f"{node}_pressure"] = chosen[f"node_{node}__pressure_availability_ratio"]
            record[f"{node}_volume"] = chosen[f"node_{node}__volume_service_ratio"]
        rows.append(record)

    return pd.DataFrame(rows)


def plot_figure_a(data: pd.DataFrame, scenario: str, seed: int, destination: Path) -> None:
    x = np.arange(len(CONSUMERS))
    width = 0.18
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.6), sharex=True)

    for axis, kind, floor, ylabel in (
        (axes[0], "pressure", PRESSURE_FLOOR, "Pressure availability ratio"),
        (axes[1], "volume", VOLUME_FLOOR, "Volume service ratio"),
    ):
        for index, variant in enumerate(VARIANT_ORDER):
            row = data.loc[data["variant"].eq(variant)].iloc[0]
            values = [row[f"{node}_{kind}"] for node in CONSUMERS]
            offset = (index - 1.5) * width
            axis.bar(
                x + offset,
                values,
                width=width,
                color=VARIANT_COLORS[variant],
                label=VARIANT_LABELS[variant] if axis is axes[0] else None,
                zorder=2,
            )
        axis.axhline(floor, color="#333333", linestyle="--", linewidth=1, zorder=3, label=f"Floor ({floor:g})" if axis is axes[0] else None)
        axis.set_ylabel(ylabel)
        axis.set_ylim(0, 1.05)
        axis.set_axisbelow(True)
        axis.yaxis.grid(True, linestyle=":", alpha=0.6)

    axes[1].set_xticks(x, CONSUMERS)
    axes[1].set_xlabel("Consumption point")
    axes[0].set_title(
        f"{scenario}, NSGA-II, seed {seed} (declared representative seed)"
        if seed == REPRESENTATIVE_SEED
        else f"{scenario}, NSGA-II, seed {seed} (supplementary)"
    )
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles, labels, loc="lower left", ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(destination.with_suffix(".pdf"))
    fig.savefig(destination.with_suffix(".png"))
    plt.close(fig)


def plot_paper_figure_a(data: pd.DataFrame, destination: Path) -> None:
    """Main-paper figure: three variants, separate service panels, floors, no title."""
    paper = data.loc[data["variant"].isin(PAPER_VARIANTS)].copy()
    x = np.arange(len(CONSUMERS))
    width = 0.24
    fig, axes = plt.subplots(2, 1, figsize=(6.2, 3.55), sharex=True)

    for axis, kind, floor, ylabel in (
        (axes[0], "pressure", PRESSURE_FLOOR, "Pressure\navailability"),
        (axes[1], "volume", VOLUME_FLOOR, "Volume\nservice"),
    ):
        for index, variant in enumerate(PAPER_VARIANTS):
            row = paper.loc[paper["variant"].eq(variant)].iloc[0]
            values = [row[f"{node}_{kind}"] for node in CONSUMERS]
            offset = (index - 1) * width
            axis.bar(
                x + offset,
                values,
                width=width,
                color=VARIANT_COLORS[variant],
                label=VARIANT_LABELS[variant],
                zorder=2,
            )
        axis.axhline(floor, color="#333333", linestyle="--", linewidth=1, zorder=3)
        axis.text(
            1.01,
            floor,
            f"{floor:g}",
            transform=axis.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=7,
            color="#333333",
            clip_on=False,
        )
        axis.set_ylabel(ylabel, fontsize=10)
        axis.tick_params(labelsize=9)
        axis.set_ylim(0, 1.08)
        axis.set_axisbelow(True)
        axis.yaxis.grid(True, linestyle=":", alpha=0.55)

    axes[1].set_xticks(x, CONSUMERS)
    axes[1].set_xlabel("Consumption point", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.54, 1.02),
    )
    fig.tight_layout(rect=(0.0, 0.0, 0.97, 0.92))
    fig.savefig(destination.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(destination.with_suffix(".png"), bbox_inches="tight")
    plt.close(fig)


def figure_b_data(campaign: Path, comparison: pd.DataFrame, scenario: str, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    clouds = []
    for mode in SEARCH_MODES:
        archive = load_archive(campaign, scenario, "nsga2", mode, seed)
        tank = archive.loc[
            archive["status"].eq("simulated") & archive["meets_terminal_storage_requirement"]
        ].copy()
        tank["search_mode"] = mode
        tank["seed"] = seed
        tank["scenario"] = scenario
        clouds.append(tank[[
            "scenario", "seed", "search_mode", "chromosome", "decision_id",
            "meets_all_local_floors", "feasible_in_search",
            "pumping_cost_usd", "worst_pressure_availability_ratio", "worst_volume_service_ratio",
            "leakage_volume_m3",
        ]])
    cloud = pd.concat(clouds, ignore_index=True)

    winners = comparison.loc[
        comparison["scenario"].eq(scenario)
        & comparison["algorithm"].eq("nsga2")
        & comparison["seed"].eq(seed)
    ][[
        "variant", "selection_status", "chromosome", "search_mode",
        "pumping_cost_usd", "worst_pressure_availability_ratio", "worst_volume_service_ratio",
        "meets_all_local_floors",
    ]].copy()
    return cloud, winners


def plot_figure_b(cloud: pd.DataFrame, winners: pd.DataFrame, scenario: str, seed: int, destination: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=False)
    panels = (
        (axes[0], "worst_pressure_availability_ratio", PRESSURE_FLOOR, "Worst pressure availability ratio"),
        (axes[1], "worst_volume_service_ratio", VOLUME_FLOOR, "Worst volume service ratio"),
    )

    for axis, column, floor, xlabel in panels:
        for mode, marker, alpha in (("baseline", "o", 0.22), ("search_floors", "s", 0.22)):
            points = cloud.loc[cloud["search_mode"].eq(mode)]
            axis.scatter(
                points[column],
                points["pumping_cost_usd"],
                s=12,
                marker=marker,
                facecolors="none" if mode == "search_floors" else MODE_COLORS[mode],
                edgecolors=MODE_COLORS[mode],
                linewidths=0.4,
                alpha=alpha,
                label=f"{mode} archive" if axis is axes[0] else None,
            )
        axis.axvline(floor, color="#333333", linestyle="--", linewidth=1, zorder=3)

        for variant in VARIANT_ORDER:
            row = winners.loc[winners["variant"].eq(variant)].iloc[0]
            if row["selection_status"] != "selected":
                continue
            axis.scatter(
                [row[column]],
                [row["pumping_cost_usd"]],
                s=70,
                marker="D",
                color=VARIANT_COLORS[variant],
                edgecolors="black",
                linewidths=0.6,
                zorder=5,
                label=VARIANT_LABELS[variant] if axis is axes[0] else None,
            )
        axis.set_xlabel(xlabel)
        axis.set_axisbelow(True)
        axis.yaxis.grid(True, linestyle=":", alpha=0.5)

    axes[0].set_ylabel("Pumping cost (USD)")
    title = (
        f"{scenario}, NSGA-II, seed {seed} (declared representative seed)"
        if seed == REPRESENTATIVE_SEED
        else f"{scenario}, NSGA-II, seed {seed} (supplementary)"
    )
    fig.suptitle(title, fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    axes[1].legend(handles, labels, loc="upper left", frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(destination.with_suffix(".pdf"))
    fig.savefig(destination.with_suffix(".png"))
    plt.close(fig)


def write_results_markdown(
    path: Path,
    audit_report: dict,
    design: pd.DataFrame,
    summary: pd.DataFrame,
    paired: pd.DataFrame,
    nsga3: pd.DataFrame,
    screen: pd.DataFrame,
    references: pd.DataFrame,
) -> None:
    def row(scenario, variant):
        return summary.loc[summary["scenario"].eq(scenario) & summary["variant"].eq(variant)].iloc[0]

    def screen_row(scenario):
        return screen.loc[screen["scenario"].eq(scenario)].iloc[0]

    b36 = row("redistribute_B3_6", "baseline")
    p36 = row("redistribute_B3_6", "posthoc_floors")
    s36 = row("redistribute_B3_6", "search_floors")
    n36 = row("redistribute_B3_6", "search_floors_nash")
    b_ab = row("redistribute_A3_B3_6", "baseline")
    p_ab = row("redistribute_A3_B3_6", "posthoc_floors")
    s_ab = row("redistribute_A3_B3_6", "search_floors")
    b8 = row("redistribute_B3_8", "baseline")
    p8 = row("redistribute_B3_8", "posthoc_floors")
    s8 = row("redistribute_B3_8", "search_floors")
    ref = row("reference", "baseline")
    ref_p = row("reference", "posthoc_floors")
    ref_s = row("reference", "search_floors")

    nsga3_b36_post = nsga3.loc[
        nsga3["scenario"].eq("redistribute_B3_6") & nsga3["variant"].eq("posthoc_floors")
    ].iloc[0]
    nsga3_b36_search = nsga3.loc[
        nsga3["scenario"].eq("redistribute_B3_6") & nsga3["variant"].eq("search_floors")
    ].iloc[0]

    ref_b36 = references.loc[references["scenario"].eq("redistribute_B3_6")].iloc[0]
    path.write_text(f"""# Results for the paper (pilot campaign)

Source campaign: `{audit_report['campaign']}`.
Generator: `python make_paper_evidence.py`.
Representative seed rule: {audit_report['representative_seed_rule']}
Figures A and B use seed {REPRESENTATIVE_SEED} for `{FOCUS_SCENARIOS[0]}` and `{FOCUS_SCENARIOS[1]}`; seeds 2 and 3 are supplementary.

This note reports what the completed pilot actually produced. It does not claim optimality, statistical superiority, or that fairness guidance must improve results.

## Audit of the comparisons

### Shared references, gains and concessions

{audit_report['reference_construction']}

The pooled sizes for the two focus scenarios are in `tables/shared_references.csv`. For `redistribute_B3_6` the pool has {int(ref_b36.pooled_candidates)} unique chromosomes and {int(ref_b36.reference_candidates)} tank-feasible reference candidates. Individual fronts inside that set are small (utility {int(ref_b36.front_size_utility)}, group A {int(ref_b36.front_size_group_A)}, group B {int(ref_b36.front_size_group_B)}).

These references are **retrospective**, not fixed before search. Adding or removing a run, algorithm or seed changes min/max scaling, fronts, gains, concessions and Nash scores. **Do not compare Nash values across scenarios.** Within a scenario, all four variants and both algorithms share the same reference, which is the only reason their gains are comparable to each other.

### Archive versus final population

{audit_report['archive_definition']}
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

- Local floors: pressure availability ≥ {PRESSURE_FLOOR} and volume service ≥ {VOLUME_FLOOR} at **every** consumer point. Point-level `<` is a violation (equality meets the floor).
- Tank: `final_level >= initial_level` with tolerance {1e-6:g} m.
- Constraint scales (ranking of infeasible individuals only): tank 1.6 m; floors equal to the floor values themselves. Feasibility is `g <= 0` after scaling, equivalent to the raw flags.
- Budget: 800 unique simulations, checked by shortening the last offspring batch. Every search in this campaign used exactly 800 unique simulations.
- Physical feasibility here means simulated with terminal tank recovered. Floor-compliant means every point meets both floors. Search-feasible under `local_floor_constraints` is the intersection of those two.

### Concession limits

None are specified in the configuration. Gains and concession γ are **descriptive scores** on the retrospective reference, not constraints. **Physically feasible and floor-compliant is not the same as acceptable to all DMs.** No reservation utility, concession cap, or bargaining limit was enforced.

## Numerical findings (NSGA-II, three seeds)

Seed-level values are listed as seed 1, 2, 3. `---` means that seed produced no selected solution. Failures are never averaged as zeros.

### Easy scenarios, floors already met

On `reference` (small-instance screen: {int(screen_row('reference').tank_feasible)} tank-feasible, {int(screen_row('reference').acceptable)} acceptable of 64) the three variants that keep or add floors select the same winners as baseline (selected {ref.selected_count}, floor-compliant {ref.selected_meeting_floors}; post-hoc identical; search floors also selected {ref_s.selected_count}, floor-compliant {ref_s.selected_meeting_floors}). Worst pressure of the selected solutions is 1.000 on every seed. Floor protection does not change the reported selection.

On `uplift_A3_0_B3_2`, baseline winners already meet floors (selected {row('uplift_A3_0_B3_2','baseline').selected_count}, floor-compliant {row('uplift_A3_0_B3_2','baseline').selected_meeting_floors}). Post-hoc is identical. Search floors can change the chromosome while the shared Nash score stays at the same reported value on these three seeds.

On `redistribute_B3_4`, baseline winners meet floors on 2/3 seeds (seed 1 fails the pressure floor). Post-hoc changes that one seed. Search floors changes all three seeds and roughly doubles acceptable archive members (baseline {int(row('redistribute_B3_4','baseline').acceptable_out_of_800_s1)}/{int(row('redistribute_B3_4','baseline').acceptable_out_of_800_s2)}/{int(row('redistribute_B3_4','baseline').acceptable_out_of_800_s3)} versus search floors {int(row('redistribute_B3_4','search_floors').acceptable_out_of_800_s1)}/{int(row('redistribute_B3_4','search_floors').acceptable_out_of_800_s2)}/{int(row('redistribute_B3_4','search_floors').acceptable_out_of_800_s3)}).

On `redistribute_B3_4_demand_1.1` the **small screen** Nash winner fails the floors, but the **medium baseline** winners already meet them (3/3). Post-hoc therefore does not change selection. Search floors still changes winners and increases acceptable archive size. Screen-level post-hoc behaviour does not automatically transfer to the searched instance.

### Informative trade-offs: redistribute_B3_6 and redistribute_A3_B3_6

Small-instance screen: `redistribute_B3_6` has {int(screen_row('redistribute_B3_6').tank_feasible)} tank-feasible, {int(screen_row('redistribute_B3_6').tank_feasible_below_floor)} below a floor, {int(screen_row('redistribute_B3_6').acceptable)} acceptable, and post-hoc **does** change the enumerated Nash winner. `redistribute_A3_B3_6` is the same pattern ({int(screen_row('redistribute_A3_B3_6').acceptable)} acceptable of 64).

NSGA-II search, `redistribute_B3_6`:

- Baseline selected {b36.selected_count}, floor-compliant {b36.selected_meeting_floors}. Winners **fail** the floors on every seed (worst pressure {three([b36.worst_pressure_s1, b36.worst_pressure_s2, b36.worst_pressure_s3])}; cost {three([b36.pumping_cost_s1, b36.pumping_cost_s2, b36.pumping_cost_s3])} USD). Floor-compliant archive members: {int(b36.acceptable_out_of_800_s1)}/{int(b36.acceptable_out_of_800_s2)}/{int(b36.acceptable_out_of_800_s3)} of 800 unique simulations. Evaluations to first compliant candidate: {three([b36.evals_to_first_acceptable_s1, b36.evals_to_first_acceptable_s2, b36.evals_to_first_acceptable_s3], fmt='{:.0f}')}. Wall time {three([b36.wall_seconds_s1, b36.wall_seconds_s2, b36.wall_seconds_s3], fmt='{:.0f}')} s.
- Post-hoc selected {p36.selected_count}, floor-compliant {p36.selected_meeting_floors}, by restricting the **same** archives (no extra hydraulic simulations). Winners meet floors (worst pressure {three([p36.worst_pressure_s1, p36.worst_pressure_s2, p36.worst_pressure_s3])}) at higher cost ({three([p36.pumping_cost_s1, p36.pumping_cost_s2, p36.pumping_cost_s3])} USD) and lower shared Nash ({three([p36.nash_s1, p36.nash_s2, p36.nash_s3], fmt='{:.4g}')} versus baseline {three([b36.nash_s1, b36.nash_s2, b36.nash_s3], fmt='{:.4g}')}).
- Search floors selected {s36.selected_count}, floor-compliant {s36.selected_meeting_floors}, also 800 unique simulations (wall time {three([s36.wall_seconds_s1, s36.wall_seconds_s2, s36.wall_seconds_s3], fmt='{:.0f}')} s; runtime is not a second evaluation budget). Costs {three([s36.pumping_cost_s1, s36.pumping_cost_s2, s36.pumping_cost_s3])} USD. Compliant members rise to {int(s36.acceptable_out_of_800_s1)}/{int(s36.acceptable_out_of_800_s2)}/{int(s36.acceptable_out_of_800_s3)}. First compliant candidate is found earlier than baseline on every seed ({three([s36.evals_to_first_acceptable_s1, s36.evals_to_first_acceptable_s2, s36.evals_to_first_acceptable_s3], fmt='{:.0f}')}).
- Search floors + Nash selected {n36.selected_count}, floor-compliant {n36.selected_meeting_floors}: winners **violate** floors on every seed — diagnostic over the full tank-feasible history, not a failure of selection among feasible survivors.

`redistribute_A3_B3_6` repeats the pattern: baseline selected {b_ab.selected_count} with floor-compliant {b_ab.selected_meeting_floors}; post-hoc and search floors recover floor-compliant winners ({p_ab.selected_meeting_floors}, {s_ab.selected_meeting_floors}) at higher pumping cost. Search floors holds more compliant members ({int(s_ab.acceptable_out_of_800_s1)}/{int(s_ab.acceptable_out_of_800_s2)}/{int(s_ab.acceptable_out_of_800_s3)} versus baseline {int(b_ab.acceptable_out_of_800_s1)}/{int(b_ab.acceptable_out_of_800_s2)}/{int(b_ab.acceptable_out_of_800_s3)}). Both searches use 800 unique simulations.

### Negative result: redistribute_B3_8

Small screen: {int(screen_row('redistribute_B3_8').acceptable)} acceptable of 64. Search: baseline selected {b8.selected_count} with floor-compliant {b8.selected_meeting_floors}; post-hoc selected {p8.selected_count} (`no_acceptable_found`); search floors selected {s8.selected_count} (`no_acceptable_found`). Existence label: `unknown_not_proven_infeasible`. Not finding a compliant chromosome in 800 evaluations (or in the 64-decision screen) does **not** prove that none exists in the $2^{{26}}$ medium space.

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

On `redistribute_B3_6`, NSGA-III **baseline** archives had **no** floor-compliant candidate for post-hoc selection (selected {nsga3_b36_post.selected_count}, floor-compliant {nsga3_b36_post.selected_meeting_floors}); NSGA-II baseline had 1–4 compliant members and post-hoc selected 3/3 floor-compliant winners. Floor-constrained NSGA-III selected floor-compliant winners on all three seeds ({nsga3_b36_search.selected_meeting_floors}). The same pattern holds on `redistribute_A3_B3_6`. With three seeds and a short budget this is complementary pilot evidence about archive contents, not an algorithm ranking. NSGA-III scores sit on the **same retrospective reference** as NSGA-II (the pool includes both algorithms).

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
""", encoding="utf-8")


def write_readme(path: Path, campaign: Path) -> None:
    path.write_text(f"""# Paper evidence package

Frozen source campaign: `{campaign}`.

This directory holds tables, figures and the results note for manuscript integration. It does **not** include the 84 full evaluation archives (about 1 MB CSV each). Those remain under `results/search_campaign_20261209T133600_246030Z/runs/`.

## Regenerate (from the repository root)

```bash
conda activate fairness_experiment
python make_paper_evidence.py --campaign-dir {campaign}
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
""", encoding="utf-8")


def write_audit_md(path: Path, report: dict) -> None:
    bullets = "\n".join(f"- {item}" for item in report["findings"])
    path.write_text(
        "# Comparison audit\n\n"
        + bullets
        + "\n\n"
        + f"- Archive: {report['archive_definition']}\n"
        + f"- Acceptable: {report['acceptable_definition']}\n"
        + f"- search_floors_nash: {report['search_floors_nash']}\n"
        + f"- Concession limits: {report['concession_limits']}\n"
        + f"- Representative seed: {report['representative_seed_rule']}\n",
        encoding="utf-8",
    )


def score_against_frozen(campaign: Path, reference_dir: Path, output: Path) -> None:
    """Score each completed search against frozen shared-reference CSVs (no front rebuild)."""
    campaign_cfg = json.loads((campaign / "campaign.json").read_text(encoding="utf-8"))
    rows = []

    for scenario in campaign_cfg["scenarios"]:
        name = scenario["name"] if isinstance(scenario, dict) else scenario
        reference = pd.read_csv(reference_dir / f"{name}.csv")
        for algorithm in campaign_cfg["algorithms"]:
            for seed in campaign_cfg["seeds"]:
                by_mode = {}
                for mode in SEARCH_MODES:
                    archive = load_archive(campaign, name, algorithm, mode, seed)
                    info = json.loads(
                        (run_directory(campaign, name, algorithm, mode, seed) / "run_info.json").read_text()
                    )
                    by_mode[mode] = (archive, info)
                for variant, (mode, rule) in VARIANTS.items():
                    archive, info = by_mode[mode]
                    rows.append({
                        "scenario": name,
                        "algorithm": algorithm,
                        "seed": seed,
                        "variant": variant,
                        "search_mode": mode,
                        "selection_rule": rule,
                        "reference_source": str(reference_dir / f"{name}.csv"),
                        **feasibility_counts(archive),
                        **{key: info["stats"][key] for key in (
                            "unique_simulations", "evaluation_requests", "cache_hits", "evaluation_seconds")},
                        **select_with_reference(archive, reference, rule),
                    })

    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"Scored against frozen references: {output}")


def zip_package(directory: Path, zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(directory.rglob("*")):
            if file.is_file():
                archive.write(file, file.relative_to(directory.parent))
    print(f"Wrote {zip_path} ({zip_path.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-dir", type=Path, default=DEFAULT_CAMPAIGN)
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "paper_evidence")
    parser.add_argument(
        "--score-against",
        type=Path,
        help="Score an existing campaign against frozen reference CSVs; write comparison CSV and exit.",
    )
    args = parser.parse_args()
    campaign = args.campaign_dir.resolve()

    if args.score_against is not None:
        score_against_frozen(
            campaign,
            args.score_against.resolve(),
            campaign / "comparison_frozen_reference.csv",
        )
        return

    comparison = pd.read_csv(campaign / "comparison.csv")
    screen = pd.read_csv(campaign / "screen_summary.csv")
    references = pd.read_csv(campaign / "shared_references.csv")
    audit_report = audit(campaign, comparison)

    output = args.output_dir
    if output.exists():
        shutil.rmtree(output)
    for sub in ("tables", "figures/source", "figures/supplementary", "references", "configs", "latex"):
        (output / sub).mkdir(parents=True)

    seed_table = seed_results(comparison)
    design = design_table(campaign)
    nsga2 = summarize_nsga2(seed_table)
    paired = paired_differences(seed_table)
    nsga3 = nsga3_summary(seed_table)

    design.to_csv(output / "tables" / "campaign_design.csv", index=False)
    nsga2.to_csv(output / "tables" / "nsga2_results_by_scenario_variant.csv", index=False)
    nsga2_seeds = seed_table.loc[seed_table["algorithm"].eq("nsga2")].copy()
    nsga2_seeds.drop(columns=[c for c in ("success", "extra_search") if c in nsga2_seeds.columns]).to_csv(
        output / "tables" / "nsga2_seed_level.csv", index=False
    )
    paired.to_csv(output / "tables" / "paired_posthoc_vs_search_floors_nsga2.csv", index=False)
    nsga3.to_csv(output / "tables" / "nsga3_complementary.csv", index=False)
    screen.to_csv(output / "tables" / "small_instance_screen.csv", index=False)
    references.to_csv(output / "tables" / "shared_references.csv", index=False)
    seed_table.loc[seed_table["algorithm"].eq("nsga2") & seed_table["scenario"].isin(FOCUS_SCENARIOS)].drop(
        columns=[c for c in ("success", "extra_search") if c in seed_table.columns]
    ).to_csv(output / "tables" / "nsga2_focus_scenarios_seed_level.csv", index=False)
    paper_table = paper_results_table(nsga2)
    paper_table.to_csv(output / "tables" / "nsga2_paper_compact.csv", index=False)

    (output / "latex" / "campaign_design.tex").write_text(latex_design(design), encoding="utf-8")
    (output / "latex" / "paper_results.tex").write_text(latex_paper_results(paper_table), encoding="utf-8")
    (output / "latex" / "nsga2_results.tex").write_text(latex_nsga2_results(nsga2), encoding="utf-8")
    (output / "latex" / "nsga2_gains_concessions.tex").write_text(latex_nsga2_gains(nsga2), encoding="utf-8")
    (output / "latex" / "paired_differences.tex").write_text(latex_paired(paired), encoding="utf-8")
    (output / "latex" / "nsga3_complementary.tex").write_text(latex_nsga3(nsga3), encoding="utf-8")

    for scenario in json.loads((campaign / "campaign.json").read_text())["scenarios"]:
        name = scenario["name"]
        shutil.copy(
            campaign / "runs" / name / "shared_reference.csv",
            output / "references" / f"{name}.csv",
        )

    campaign_cfg = json.loads((campaign / "campaign.json").read_text())
    shutil.copy(campaign / "campaign.json", output / "configs" / "campaign_pilot_frozen.json")
    shutil.copy(PROJECT / campaign_cfg["search_config"], output / "configs" / "medium.json")
    shutil.copy(PROJECT / campaign_cfg["screen_config"], output / "configs" / "small.json")
    shutil.copy(PROJECT / "configs" / "campaign_confirm.json", output / "configs" / "campaign_confirm.json")
    resolved = run_directory(campaign, FOCUS_SCENARIOS[0], "nsga2", "baseline", REPRESENTATIVE_SEED) / "config.json"
    shutil.copy(resolved, output / "configs" / f"{FOCUS_SCENARIOS[0]}_nsga2_baseline_seed{REPRESENTATIVE_SEED}.json")
    resolved_sf = run_directory(campaign, FOCUS_SCENARIOS[0], "nsga2", "search_floors", REPRESENTATIVE_SEED) / "config.json"
    shutil.copy(resolved_sf, output / "configs" / f"{FOCUS_SCENARIOS[0]}_nsga2_search_floors_seed{REPRESENTATIVE_SEED}.json")

    (output / "audit.json").write_text(json.dumps(audit_report, indent=2) + "\n", encoding="utf-8")
    write_audit_md(output / "AUDIT.md", audit_report)
    write_results_markdown(
        output / "RESULTS_FOR_PAPER.md",
        audit_report, design, nsga2, paired, nsga3, screen, references,
    )
    write_readme(output / "README.md", campaign)

    provenance = {
        "campaign": str(campaign),
        "reference_rule": audit_report["reference_construction"],
        "retrospective": True,
        "runs_per_scenario": "2 algorithms x 2 search modes x 3 seeds = 12 archives",
        "duplicate_chromosomes": "drop_duplicates keeps the first concatenated occurrence",
        "eligible_rows": "status == simulated and meets_terminal_storage_requirement",
        "gains": "rank_decisions.gains_from_front on each DM's individual front in the eligible set",
        "concessions": "analyze_concessions.concession_components; delta from other DMs' fronts",
        "not_used_during_search": True,
        "files": {name: f"references/{name}.csv" for name in [s["name"] for s in campaign_cfg["scenarios"]]},
    }
    (output / "references" / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")

    style_figures()
    extra_simulations = 0
    for scenario in FOCUS_SCENARIOS:
        for seed in (1, 2, 3):
            node_data = figure_a_data(campaign, comparison, scenario, seed)
            cloud, winners = figure_b_data(campaign, comparison, scenario, seed)
            node_data.to_csv(output / "figures" / "source" / f"figure_a_{scenario}_seed{seed}.csv", index=False)
            cloud.to_csv(output / "figures" / "source" / f"figure_b_{scenario}_seed{seed}_cloud.csv", index=False)
            winners.to_csv(output / "figures" / "source" / f"figure_b_{scenario}_seed{seed}_selected.csv", index=False)
            folder = output / "figures" if seed == REPRESENTATIVE_SEED else output / "figures" / "supplementary"
            plot_figure_a(node_data, scenario, seed, folder / f"figure_a_{scenario}_seed{seed}")
            plot_figure_b(cloud, winners, scenario, seed, folder / f"figure_b_{scenario}_seed{seed}")
            if scenario == FOCUS_SCENARIOS[0] and seed == REPRESENTATIVE_SEED:
                plot_paper_figure_a(
                    node_data,
                    output / "figures" / f"paper_figure_a_{scenario}_seed{seed}",
                )

    (output / "figures" / "FIGURE_NOTES.md").write_text(
        f"Main figures use NSGA-II seed {REPRESENTATIVE_SEED} (first declared campaign seed).\n"
        "Supplementary figures: seeds 2 and 3, same scenarios and variants.\n"
        "paper_figure_a shows baseline, posthoc_floors, and search_floors only; no embedded title.\n"
        f"Extra hydraulic simulations for figures: {extra_simulations}.\n"
        "Point-level series come from evaluated_candidates.csv.\n"
        "Figure B shows physically feasible (tank-recovered) evaluated chromosomes of each search mode.\n",
        encoding="utf-8",
    )

    zip_package(output, PROJECT / "paper_evidence.zip")
    print(f"Evidence package written to {output}")


if __name__ == "__main__":
    main()
