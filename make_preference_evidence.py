"""Build the preference evidence package from real archives only.

Exploratory figures use the completed 2026-12-09 pilot campaign and do not
run hydraulic simulations. Confirmation figures are generated only from
completed preference-campaign outputs.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from preferences import (
    CONSUMERS,
    as_bool,
    eligible_mask,
    load_spec,
    score_table,
    tank_feasible,
)


PROJECT = Path(__file__).resolve().parent
PILOT = PROJECT / "results" / "search_campaign_20261209T133600_246030Z"
PRIORITY = ("reference", "redistribute_B3_6", "redistribute_A3_B3_6", "redistribute_B3_8")
PRESSURE_FLOOR = 0.55
VOLUME_FLOOR = 0.85
VARIANT_COLORS = {
    "baseline": "#4C78A8",
    "posthoc_floors": "#F58518",
    "search_floors": "#54A24B",
    "select_pref": "#4C78A8",
    "select_concessions": "#E45756",
    "select_floors": "#F58518",
    "select_both": "#72B7B2",
    "search_both": "#B279A2",
}
VARIANT_MARKERS = {
    "baseline": "o",
    "posthoc_floors": "D",
    "search_floors": "s",
    "select_pref": "o",
    "select_concessions": "^",
    "select_floors": "D",
    "select_both": "P",
    "search_both": "s",
}
GROUP_NODES = {"group_A": ("A1", "A2", "A3"), "group_B": ("B1", "B2", "B3")}


def save_figure(fig, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(destination.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def load_archive(campaign: Path, scenario: str, algorithm: str, mode: str, seed: int) -> pd.DataFrame:
    path = campaign / "runs" / scenario / f"{algorithm}_{mode}_seed{seed}" / "evaluated_candidates.csv"
    table = pd.read_csv(path)
    for column in ("meets_terminal_storage_requirement", "meets_all_local_floors", "feasible_in_search"):
        if column in table.columns:
            table[column] = as_bool(table[column])
    return table


def exploratory_tradeoff(output: Path) -> pd.DataFrame:
    comparison = pd.read_csv(PILOT / "comparison.csv")
    comparison = comparison.loc[comparison["algorithm"].eq("nsga2")].copy()
    comparison["meets_all_local_floors"] = as_bool(comparison["meets_all_local_floors"])
    clouds = []
    for scenario in comparison["scenario"].unique():
        reference = pd.read_csv(PILOT / "runs" / scenario / "shared_reference.csv")
        reference["meets_all_local_floors"] = as_bool(reference["meets_all_local_floors"])
        reference["scenario"] = scenario
        clouds.append(reference)
    cloud = pd.concat(clouds, ignore_index=True)
    cloud.to_csv(output / "source" / "exploratory_tradeoff_cloud.csv", index=False)
    comparison.to_csv(output / "source" / "exploratory_tradeoff_selected.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8), sharex=True)
    panels = (
        (axes[0], "worst_pressure_availability_ratio", PRESSURE_FLOOR, "Worst local pressure availability"),
        (axes[1], "worst_volume_service_ratio", VOLUME_FLOOR, "Worst local volumetric service"),
    )
    cost = cloud["pumping_cost_usd"]
    norm = plt.Normalize(cost.min(), cost.max())
    cmap = plt.cm.viridis

    for axis, column, floor, ylabel in panels:
        points = axis.scatter(
            cloud["max_concession_gamma"],
            cloud[column],
            c=cloud["pumping_cost_usd"],
            cmap=cmap,
            norm=norm,
            s=8,
            alpha=0.25,
            linewidths=0,
            zorder=1,
        )
        axis.axhline(floor, color="#333333", linestyle="--", linewidth=1, zorder=2)
        for variant, label in (
            ("baseline", "Baseline Nash"),
            ("posthoc_floors", "Post-hoc floors"),
            ("search_floors", "Search floors"),
        ):
            chosen = comparison.loc[
                comparison["variant"].eq(variant) & comparison["selection_status"].eq("selected")
            ]
            axis.scatter(
                chosen["max_concession_gamma"],
                chosen[column],
                s=42,
                marker=VARIANT_MARKERS[variant],
                facecolors="none",
                edgecolors=VARIANT_COLORS[variant],
                linewidths=1.4,
                label=label,
                zorder=3,
            )
        axis.set_xlabel("Maximum retrospective concession γ")
        axis.set_ylabel(ylabel)
        axis.set_xlim(-0.02, 1.02)
        axis.set_ylim(-0.02, 1.08)
        axis.set_axisbelow(True)
        axis.grid(True, linestyle=":", alpha=0.45)

    axes[1].legend(frameon=False, fontsize=8, loc="lower left")
    fig.colorbar(points, ax=axes, fraction=0.03, pad=0.02, label="Pumping cost (USD)")
    fig.suptitle(
        "Exploratory: retrospective γ on pooled tank-feasible archives (NSGA-II, 3 seeds)",
        fontsize=10,
    )
    save_figure(fig, output / "exploratory_A_tradeoff")
    return cloud


def discovery_curves(campaign: Path, scenarios: list[str], algorithm: str, seeds: list[int]) -> pd.DataFrame:
    rows = []
    for scenario in scenarios:
        for mode in ("baseline", "search_floors"):
            for seed in seeds:
                path = campaign / "runs" / scenario / f"{algorithm}_{mode}_seed{seed}" / "evaluated_candidates.csv"
                if not path.exists():
                    continue
                archive = load_archive(campaign, scenario, algorithm, mode, seed)
                tank = tank_feasible(archive).to_numpy()
                floors = as_bool(archive["meets_all_local_floors"]).eq(True).to_numpy()
                eligible = tank & floors
                cost = archive["pumping_cost_usd"].to_numpy(dtype=float)
                pressure = archive["worst_pressure_availability_ratio"].to_numpy(dtype=float)
                found = False
                best_pressure = np.nan
                best_cost = np.nan
                for index, is_eligible in enumerate(eligible, start=1):
                    if is_eligible:
                        found = True
                        if np.isnan(best_pressure) or pressure[index - 1] > best_pressure:
                            best_pressure = pressure[index - 1]
                            best_cost = cost[index - 1]
                        elif pressure[index - 1] == best_pressure and cost[index - 1] < best_cost:
                            best_cost = cost[index - 1]
                    rows.append({
                        "scenario": scenario,
                        "algorithm": algorithm,
                        "mode": mode,
                        "seed": seed,
                        "unique_simulations": index,
                        "found_eligible": found,
                        "incumbent_worst_pressure": best_pressure,
                        "incumbent_pumping_cost": best_cost,
                    })
                if len(archive) == 0:
                    rows.append({
                        "scenario": scenario, "algorithm": algorithm, "mode": mode, "seed": seed,
                        "unique_simulations": 0, "found_eligible": False,
                        "incumbent_worst_pressure": np.nan, "incumbent_pumping_cost": np.nan,
                    })
    return pd.DataFrame(rows)


def plot_exploratory_discovery(output: Path) -> pd.DataFrame:
    comparison = pd.read_csv(PILOT / "comparison.csv")
    scenarios = sorted(comparison["scenario"].unique())
    curves = discovery_curves(PILOT, scenarios, "nsga2", [1, 2, 3])
    curves.to_csv(output / "source" / "exploratory_discovery_per_eval.csv", index=False)

    checkpoints = list(range(40, 801, 40))
    if 800 not in checkpoints:
        checkpoints.append(800)
    summary_rows = []
    for scenario in scenarios:
        for mode in ("baseline", "search_floors"):
            group = curves.loc[curves["scenario"].eq(scenario) & curves["mode"].eq(mode)]
            seeds = sorted(group["seed"].unique())
            for k in checkpoints:
                at_k = group.loc[group["unique_simulations"].eq(k)]
                # Include runs that ended before k without finding anyone: they stay False.
                present = set(at_k["seed"])
                missing = [seed for seed in seeds if seed not in present]
                found = list(at_k["found_eligible"].astype(bool))
                found.extend([False] * len(missing))
                incumbents = at_k.loc[at_k["found_eligible"].eq(True), "incumbent_worst_pressure"]
                summary_rows.append({
                    "scenario": scenario,
                    "mode": mode,
                    "unique_simulations": k,
                    "n_runs": len(seeds),
                    "n_found": int(sum(found)),
                    "fraction_found": float(np.mean(found)) if found else 0.0,
                    "median_incumbent_worst_pressure": float(incumbents.median()) if len(incumbents) else np.nan,
                })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output / "source" / "exploratory_discovery_summary.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.4), sharex=True, sharey=True)
    focus = [name for name in PRIORITY if name in scenarios]
    for axis, scenario in zip(axes.ravel(), focus):
        for mode, color, label in (
            ("baseline", VARIANT_COLORS["baseline"], "Baseline archive, post-hoc floors"),
            ("search_floors", VARIANT_COLORS["search_floors"], "Floor-constrained search"),
        ):
            series = summary.loc[summary["scenario"].eq(scenario) & summary["mode"].eq(mode)]
            axis.plot(
                series["unique_simulations"],
                series["fraction_found"],
                color=color,
                marker="o",
                markersize=3.5,
                label=label,
            )
        axis.set_title(scenario, fontsize=9)
        axis.set_ylim(-0.05, 1.05)
        axis.set_xlim(0, 820)
        axis.grid(True, linestyle=":", alpha=0.45)
        axis.set_axisbelow(True)
    for axis in axes[1]:
        axis.set_xlabel("Unique hydraulic simulations")
    fig.supylabel("Fraction of runs with a tank-feasible, floor-compliant candidate", fontsize=9)
    axes[0, 1].legend(frameon=False, fontsize=8)
    fig.suptitle("Exploratory discovery (NSGA-II, 3 seeds; unsuccessful runs retained)", fontsize=10)
    fig.tight_layout()
    save_figure(fig, output / "exploratory_B_discovery_fraction")

    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.4), sharex=True)
    for axis, scenario in zip(axes.ravel(), focus):
        for mode, color, label in (
            ("baseline", VARIANT_COLORS["baseline"], "Baseline archive, post-hoc floors"),
            ("search_floors", VARIANT_COLORS["search_floors"], "Floor-constrained search"),
        ):
            series = summary.loc[summary["scenario"].eq(scenario) & summary["mode"].eq(mode)]
            axis.plot(
                series["unique_simulations"],
                series["median_incumbent_worst_pressure"],
                color=color,
                marker="o",
                markersize=3.5,
                label=label,
            )
        axis.axhline(PRESSURE_FLOOR, color="#333333", linestyle="--", linewidth=1)
        axis.set_title(scenario, fontsize=9)
        axis.set_ylim(-0.05, 1.05)
        axis.set_xlim(0, 820)
        axis.grid(True, linestyle=":", alpha=0.45)
    for axis in axes[1]:
        axis.set_xlabel("Unique hydraulic simulations")
    fig.supylabel("Median incumbent worst pressure (runs that found one)", fontsize=9)
    axes[0, 1].legend(frameon=False, fontsize=8)
    fig.suptitle(
        "Exploratory incumbent quality (undefined until a run finds an eligible candidate)",
        fontsize=10,
    )
    fig.tight_layout()
    save_figure(fig, output / "exploratory_B_incumbent")
    return summary


def plot_figure1(output: Path, campaign: Path, spec) -> None:
    comparison = pd.read_csv(campaign / "comparison.csv")
    comparison = comparison.loc[comparison["algorithm"].eq("nsga2")]
    clouds = []
    for scenario in comparison["scenario"].unique():
        for mode in comparison.loc[comparison["scenario"].eq(scenario), "search_mode"].unique():
            for seed in sorted(comparison.loc[comparison["scenario"].eq(scenario), "seed"].unique()):
                path = campaign / "runs" / scenario / f"nsga2_{mode}_seed{seed}" / "evaluated_candidates.csv"
                if not path.exists():
                    continue
                archive = load_archive(campaign, scenario, "nsga2", mode, seed)
                tank = archive.loc[tank_feasible(archive)].copy()
                if tank.empty:
                    continue
                scored = score_table(tank, spec)
                scored["scenario"] = scenario
                scored["search_mode"] = mode
                scored["seed"] = seed
                clouds.append(scored[[
                    "scenario", "search_mode", "seed", "chromosome",
                    "max_utility_shortfall", "worst_pressure_availability_ratio",
                    "worst_volume_service_ratio", "pumping_cost_usd",
                    "meets_dm_concessions", "meets_all_local_floors",
                    "score_pref_nash", "utility_outside_calibration",
                ]])
    if not clouds:
        return
    cloud = pd.concat(clouds, ignore_index=True)
    cloud.to_csv(output / "source" / "figure1_cloud.csv", index=False)
    comparison.to_csv(output / "source" / "figure1_selected.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9), sharex=True)
    panels = (
        (axes[0], "worst_pressure_availability_ratio", spec.pressure_floor, "Worst local pressure availability"),
        (axes[1], "worst_volume_service_ratio", spec.volume_floor, "Worst local volumetric service"),
    )
    cmap = plt.cm.viridis
    norm = plt.Normalize(cloud["pumping_cost_usd"].min(), cloud["pumping_cost_usd"].max())
    for axis, column, floor, ylabel in panels:
        points = axis.scatter(
            cloud["max_utility_shortfall"],
            cloud[column],
            c=cloud["pumping_cost_usd"],
            cmap=cmap,
            norm=norm,
            s=8,
            alpha=0.22,
            linewidths=0,
        )
        axis.axhline(floor, color="#333333", linestyle="--", linewidth=1, label="Service floor")
        axis.axvline(spec.concessions["utility"], color="#9A3B3B", linestyle=":", linewidth=1,
                     label="Primary concession cap")
        selected = comparison.loc[comparison["selection_status"].eq("selected")]
        for variant in selected["variant"].unique():
            chosen = selected.loc[selected["variant"].eq(variant)]
            axis.scatter(
                chosen["max_utility_shortfall"],
                chosen[column],
                s=46,
                marker=VARIANT_MARKERS.get(variant, "o"),
                facecolors="none",
                edgecolors=VARIANT_COLORS.get(variant, "#333333"),
                linewidths=1.3,
                label=variant,
                zorder=3,
            )
        axis.set_xlabel("Maximum positive utility shortfall from r_m = 1")
        axis.set_ylabel(ylabel)
        axis.set_ylim(-0.02, 1.08)
        axis.grid(True, linestyle=":", alpha=0.45)
    axes[1].legend(frameon=False, fontsize=7, loc="best")
    fig.colorbar(points, ax=axes, fraction=0.03, pad=0.02, label="Pumping cost (USD)")
    save_figure(fig, output / "figure1_concession_service")


def plot_figure2(output: Path, campaign: Path, spec) -> None:
    comparison = pd.read_csv(campaign / "comparison.csv")
    scenarios = sorted(comparison["scenario"].unique())
    rows = []
    modes = sorted(comparison["search_mode"].unique())
    seeds = sorted(comparison["seed"].unique())
    checkpoints = list(range(40, 801, 40))
    for scenario in scenarios:
        for mode in modes:
            for seed in seeds:
                path = campaign / "runs" / scenario / f"nsga2_{mode}_seed{seed}" / "evaluated_candidates.csv"
                if not path.exists():
                    for k in checkpoints:
                        rows.append({
                            "scenario": scenario, "mode": mode, "seed": seed,
                            "unique_simulations": k, "found_eligible": False,
                            "best_score": np.nan, "run_status": "missing_run",
                        })
                    continue
                archive = load_archive(campaign, scenario, "nsga2", mode, seed)
                scored = score_table(archive, spec)
                # Joint eligibility is the same final rule for every placement comparison.
                mask = eligible_mask(scored, spec, "pref_nash_both").to_numpy()
                scores = scored[spec.score_name].to_numpy(dtype=float)
                found = False
                best = np.nan
                failures = archive["status"].ne("simulated").all()
                history = []
                for index, ok in enumerate(mask, start=1):
                    if ok:
                        found = True
                        best = scores[index - 1] if np.isnan(best) else max(best, scores[index - 1])
                    history.append((index, found, best))
                lookup = {index: (found_flag, best_val) for index, found_flag, best_val in history}
                last = history[-1] if history else (0, False, np.nan)
                for k in checkpoints:
                    if k in lookup:
                        found_k, best_k = lookup[k]
                    elif history:
                        found_k, best_k = last[1], last[2]
                    else:
                        found_k, best_k = False, np.nan
                    rows.append({
                        "scenario": scenario, "mode": mode, "seed": seed,
                        "unique_simulations": k, "found_eligible": found_k,
                        "best_score": best_k,
                        "run_status": "simulator_failure_only" if failures else "observed",
                    })
    curves = pd.DataFrame(rows)
    curves.to_csv(output / "source" / "figure2_discovery.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.4), sharex=True, sharey=True)
    mode_labels = {
        "baseline": "Diagnostic search + both at selection",
        "search_floors": "Floors during search + floors at selection",
        "search_both": "Floors and concessions during search + both at selection",
    }
    for axis, scenario in zip(axes.ravel(), [name for name in PRIORITY if name in scenarios] or scenarios[:4]):
        for mode, color, ls in (
            ("baseline", VARIANT_COLORS["select_both"], "-"),
            ("search_floors", VARIANT_COLORS["search_floors"], "--"),
            ("search_both", VARIANT_COLORS["search_both"], ":"),
        ):
            series = curves.loc[curves["scenario"].eq(scenario) & curves["mode"].eq(mode)]
            if series.empty:
                continue
            grouped = series.groupby("unique_simulations")["found_eligible"]
            mean = grouped.mean()
            n = grouped.count()
            se = np.sqrt(mean * (1 - mean) / n.clip(lower=1))
            axis.plot(mean.index, mean.values, color=color, linestyle=ls, label=mode_labels.get(mode, mode))
            axis.fill_between(mean.index, (mean - se).clip(0, 1), (mean + se).clip(0, 1),
                              color=color, alpha=0.18, linewidth=0)
        axis.set_title(scenario, fontsize=9)
        axis.set_ylim(-0.05, 1.05)
        axis.set_xlim(0, 820)
        axis.grid(True, linestyle=":", alpha=0.45)
    for axis in axes[1]:
        axis.set_xlabel("Unique hydraulic simulations")
    fig.supylabel("Fraction of runs with a jointly eligible candidate", fontsize=9)
    axes[0, 1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save_figure(fig, output / "figure2_discovery")


def plot_figure3(output: Path, campaign: Path) -> None:
    path = campaign / "sensitivity.csv"
    if not path.exists():
        return
    table = pd.read_csv(path)
    table.to_csv(output / "source" / "figure3_sensitivity.csv", index=False)
    modes = [mode for mode in ("baseline", "search_floors", "search_both") if mode in set(table["mode"])]
    scenarios = [name for name in PRIORITY if name in set(table["scenario"])]
    concessions = sorted(table["concession"].unique())
    floors = sorted(table["pressure_floor"].unique())
    fig, axes = plt.subplots(len(scenarios), len(modes), figsize=(3.2 * max(len(modes), 1), 2.6 * max(len(scenarios), 1)),
                             squeeze=False, sharex=True, sharey=True)
    cmap = plt.cm.viridis
    for row, scenario in enumerate(scenarios):
        for col, mode in enumerate(modes):
            axis = axes[row][col]
            subset = table.loc[table["scenario"].eq(scenario) & table["mode"].eq(mode)]
            grid = np.full((len(floors), len(concessions)), np.nan)
            hatch = np.zeros_like(grid, dtype=bool)
            for i, pressure in enumerate(floors):
                for j, concession in enumerate(concessions):
                    cell = subset.loc[
                        subset["pressure_floor"].eq(pressure) & subset["concession"].eq(concession)
                    ]
                    if cell.empty:
                        hatch[i, j] = True
                        continue
                    if set(cell["status"]) == {"missing_run"}:
                        hatch[i, j] = True
                        continue
                    grid[i, j] = cell["found_jointly_eligible"].mean()
            image = axis.imshow(grid, origin="lower", vmin=0, vmax=1, cmap=cmap, aspect="auto")
            axis.set_xticks(range(len(concessions)), [f"{value:.2f}" for value in concessions])
            axis.set_yticks(range(len(floors)), [f"{value:.2f}" for value in floors])
            if row == 0:
                axis.set_title(mode, fontsize=9)
            if col == 0:
                axis.set_ylabel(f"{scenario}\nP floor (V coupled)")
            if row == len(scenarios) - 1:
                axis.set_xlabel("Concession cap c_m")
            for i in range(len(floors)):
                for j in range(len(concessions)):
                    if hatch[i, j]:
                        axis.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch="///", edgecolor="0.4"))
                    elif np.isfinite(grid[i, j]):
                        axis.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", fontsize=7,
                                  color="white" if grid[i, j] < 0.5 else "black")
    fig.colorbar(image, ax=axes, fraction=0.03, pad=0.02, label="Fraction of searches finding a jointly eligible solution")
    save_figure(fig, output / "figure3_compatibility")


def plot_figure4(output: Path, campaign: Path, spec) -> None:
    comparison = pd.read_csv(campaign / "comparison.csv")
    selected = comparison.loc[
        comparison["algorithm"].eq("nsga2") & comparison["selection_status"].eq("selected")
    ].copy()
    if selected.empty:
        return
    node_rows = []
    for row in selected.itertuples():
        path = campaign / "runs" / row.scenario / f"nsga2_{row.search_mode}_seed{int(row.seed)}" / "evaluated_candidates.csv"
        if not path.exists():
            continue
        archive = load_archive(campaign, row.scenario, "nsga2", row.search_mode, int(row.seed))
        match = archive.loc[archive["chromosome"].eq(row.chromosome)]
        if match.empty:
            continue
        chosen = match.iloc[0]
        record = {
            "scenario": row.scenario, "variant": row.variant, "seed": row.seed,
            "u_utility": row.u_utility, "u_group_A": row.u_group_A, "u_group_B": row.u_group_B,
            "score_pref_nash": row.score_pref_nash,
        }
        for node in CONSUMERS:
            record[f"{node}_pressure"] = chosen[f"node_{node}__pressure_availability_ratio"]
            record[f"{node}_volume"] = chosen[f"node_{node}__volume_service_ratio"]
        node_rows.append(record)
    if not node_rows:
        return
    table = pd.DataFrame(node_rows)
    table.to_csv(output / "source" / "figure4_selected_nodes.csv", index=False)

    focus = [name for name in ("redistribute_B3_6", "redistribute_A3_B3_6") if name in set(table["scenario"])]
    if not focus:
        focus = sorted(table["scenario"].unique())[:2]
    fig, axes = plt.subplots(len(focus), 3, figsize=(9.2, 3.1 * len(focus)), squeeze=False)
    dms = ("utility", "group_A", "group_B")
    for row, scenario in enumerate(focus):
        subset = table.loc[table["scenario"].eq(scenario)]
        axis = axes[row][0]
        x = np.arange(len(dms))
        variants = list(dict.fromkeys(subset["variant"]))
        width = 0.8 / max(len(variants), 1)
        for index, variant in enumerate(variants):
            points = subset.loc[subset["variant"].eq(variant)]
            means = [points[f"u_{dm}"].mean() for dm in dms]
            axis.bar(x + (index - (len(variants) - 1) / 2) * width, means, width=width,
                     color=VARIANT_COLORS.get(variant, "#333333"), label=variant, alpha=0.9)
        axis.set_xticks(x, dms)
        axis.set_ylim(0, 1.05)
        axis.set_ylabel("Declared utility u_m")
        axis.set_title(scenario, fontsize=9)
        axis.axhline(1.0 - spec.concessions["utility"], color="#9A3B3B", linestyle=":", linewidth=1)
        axis.grid(True, axis="y", linestyle=":", alpha=0.45)
        for col, (group, nodes) in enumerate(GROUP_NODES.items(), start=1):
            axis = axes[row][col]
            positions = np.arange(len(nodes))
            for index, variant in enumerate(variants):
                points = subset.loc[subset["variant"].eq(variant)]
                for offset, metric, marker in ((-0.12, "pressure", "o"), (0.12, "volume", "s")):
                    values = [points[f"{node}_{metric}"].mean() for node in nodes]
                    axis.scatter(
                        positions + offset + (index - (len(variants) - 1) / 2) * 0.04,
                        values,
                        marker=marker,
                        color=VARIANT_COLORS.get(variant, "#333333"),
                        s=28,
                        label=f"{variant} {metric}" if row == 0 and col == 1 else None,
                    )
            axis.set_xticks(positions, nodes)
            axis.set_ylim(-0.02, 1.08)
            axis.axhline(spec.pressure_floor, color="#333333", linestyle="--", linewidth=0.8)
            axis.axhline(spec.volume_floor, color="#666666", linestyle=":", linewidth=0.8)
            axis.set_title(f"{group} local service", fontsize=9)
            axis.grid(True, linestyle=":", alpha=0.45)
    axes[0][0].legend(frameon=False, fontsize=7)
    save_figure(fig, output / "figure4_dm_and_local")


def software_versions() -> dict:
    packages = {}
    for name in ("numpy", "pandas", "pymoo", "wntr", "matplotlib"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": packages,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }


def write_exploratory_notes(output: Path, discovery: pd.DataFrame) -> None:
    lines = [
        "# Exploratory archive analysis (no new hydraulic simulations)",
        "",
        "These plots reuse the completed 2026-12-09 pilot campaign",
        "(NSGA-II, seeds 1–3). They are **exploratory**. They do not use the",
        "declared synthetic utilities of the confirmation campaign.",
        "",
        "## Figure A — retrospective concession versus local service",
        "",
        "- x is `max_concession_gamma` from the pooled tank-feasible unique",
        "  chromosomes of each scenario. This is a **retrospective,",
        "  pool-dependent indicator**, not an elicited preference and not an",
        "  enforced concession limit.",
        "- The γ scale is **not comparable across scenarios**, because each",
        "  scenario rebuilds its own pooled reference.",
        "- Color is pumping cost. Selected points distinguish baseline Nash,",
        "  post-hoc floors, and search floors.",
        "",
        "## Figure B — discovery of tank-feasible, floor-compliant candidates",
        "",
        "- Every NSGA-II run of every scenario is retained, including runs",
        "  that never find a compliant candidate.",
        "- Baseline discovery is post-hoc filtering of the diagnostic archive.",
        "- Search-floors discovery uses the same floors during search.",
        "- Incumbent quality is the best worst-pressure among eligible",
        "  candidates found so far; it is undefined until a run finds one.",
        "",
        "## What these plots establish",
        "",
        "- Unrestricted Nash can select locally unprotected points on the",
        "  same archive that also contains floor-compliant members.",
        "- Floor-constrained search changes which region is visited; it is",
        "  not the same comparison as post-hoc filtering of a diagnostic archive.",
        "- Three seeds are too few to estimate discovery rates with useful",
        "  uncertainty. Treat the fraction curves as exploratory.",
        "",
        "## Questions that require the new experiment",
        "",
        "1. Do **declared** DM utilities and admissible concessions `c_m`",
        "   (frozen before search) change selection relative to retrospective γ?",
        "2. Can concession limits and local floors be met jointly, and how",
        "   often is that set empty within an 800-evaluation budget?",
        "3. Does enforcing the **same** eligibility during search, rather than",
        "   only at selection, change discovery under equal unique-simulation budgets?",
        "4. Can similar DM utilities coexist with different local node outcomes?",
        "",
    ]
    (output / "EXPLORATORY_NOTES.md").write_text("\n".join(lines), encoding="utf-8")


def write_results_for_paper(output: Path, campaign: Path | None, spec_path: Path) -> None:
    spec = load_spec(spec_path) if spec_path.exists() else None
    comparison = pd.read_csv(campaign / "comparison.csv") if campaign and (campaign / "comparison.csv").exists() else None
    lines = [
        "# RESULTS_FOR_PAPER",
        "",
        "Evidence package for the synthetic preference / concession / local-floor",
        "integration. **Do not treat this file as a source of numbers independent",
        "of the CSVs.** Captions below are proposals. Null and unfavorable",
        "outcomes are retained.",
        "",
        "## Implemented versus planned",
        "",
        "| Mechanism | Status |",
        "| --- | --- |",
        "| Eight existing minimized objectives, NSGA-II, operators, WNTR PDD evaluator | Unchanged |",
        "| Synthetic DM utilities with frozen ideal/nadir from an independent calibration set | Implemented |",
        "| Aspirations r_m = 1 and admissible concessions c_m with u_m >= r_m - c_m | Implemented |",
        "| Distinct from retrospective γ | Implemented |",
        "| Preference-based final selection (surplus-Nash product) | Implemented |",
        "| DM concession limits at selection | Implemented |",
        "| Local service floors at selection | Implemented |",
        "| Both at selection | Implemented |",
        "| Same requirements during search and selection (floors; floors+concessions) | Implemented as conventional pymoo g≤0 constraints |",
        "| NSGA-III | Not in the confirmation comparison (pilot-only, complementary) |",
        "| Elicited stakeholder preferences | Not implemented; utilities are assumed experimental inputs |",
        "| Network enlargement | Not done; medium instance supports the comparisons |",
        "",
        "## Proposed captions",
        "",
        "**Figure 1.** Tank-feasible candidates on the declared utility scale.",
        "The horizontal axis is the maximum positive shortfall from r_m = 1.",
        "The vertical axes are worst local pressure availability and worst",
        "volumetric service. Color is pumping cost. Dashed lines are the",
        "declared service floors; the dotted vertical line is the primary",
        "concession cap. Markers are selected compromises under each variant.",
        "Synthetic utilities are experimental inputs, not elicited preferences.",
        "",
        "**Figure 2.** Fraction of NSGA-II runs that have found at least one",
        "jointly eligible candidate versus unique hydraulic simulations, with",
        "unsuccessful and missing runs retained. Shaded bands are Bernoulli",
        "standard errors across the declared seeds. Eligibility and score are",
        "identical for placement comparisons; only the search constraints differ.",
        "",
        "**Figure 3.** Post-hoc compatibility of concession caps and coupled",
        "(pressure, volume) service floors. Color is the fraction of searches",
        "whose archive contains a jointly eligible solution. Hatched cells are",
        "missing runs. Search-time constraints remain at the primary profile.",
        "",
        "**Figure 4.** Declared DM utilities and node-level pressure/volume",
        "service of selected solutions. Group and node identities are preserved.",
        "The figure is diagnostic: similar u_m values may or may not coexist",
        "with different local outcomes.",
        "",
        "## Recommended pair for the paper",
        "",
        "Use **Figure 1** and **Figure 2** if both can be generated from completed",
        "runs: Figure 1 shows the declared concession–service trade-off, Figure 2",
        "shows whether search placement changes discovery under equal budgets.",
        "If jointly eligible solutions are rare, Figure 3 is the more honest",
        "companion because it reports emptiness of the feasible set.",
        "",
        "## Supported findings",
        "",
        "Fill only from comparison.csv and source CSVs after confirmation runs.",
        "Do not claim superiority from exploratory three-seed plots.",
        "",
    ]
    if comparison is not None:
        lines += [
            f"Completed comparison rows: {len(comparison)}.",
            f"Selected: {int(comparison['selection_status'].eq('selected').sum())}.",
            f"No eligible found: {int(comparison['selection_status'].eq('no_eligible_found').sum())}.",
            f"Seeds present: {sorted(comparison['seed'].unique().tolist())}.",
            f"Scenarios present: {sorted(comparison['scenario'].unique().tolist())}.",
            "",
        ]
    else:
        lines += [
            "Confirmation comparison is not yet available. Exploratory figures",
            "from the pilot archives are in exploratory/.",
            "",
        ]
    lines += [
        "## Limitations",
        "",
        "- Utilities are synthetic and equal-weighted; they are not stakeholder preferences.",
        "- Calibration ideal/nadir come from small screens plus pilot medium archives;",
        "  confirmation searches can fall outside that range and are flagged, not dropped.",
        "- Retrospective γ remains a pooled, scenario-dependent diagnostic.",
        "- Ten seeds are declared; report the number actually completed.",
        "- Conventional NSGA-II constraint handling is not a novel algorithm.",
        "- The medium network is retained; conclusions do not extend to a larger instance.",
        "",
        "## Commands",
        "",
        "```",
        "python calibrate_preferences.py",
        "python make_preference_evidence.py --exploratory-only",
        "python run_preference_campaign.py configs/campaign_preference.json --benchmark-only",
        "python run_preference_campaign.py configs/campaign_preference.json",
        "python run_preference_campaign.py --finalize results/preference_campaign_<stamp>",
        "python make_preference_evidence.py --campaign results/preference_campaign_<stamp>",
        "```",
        "",
    ]
    (output / "RESULTS_FOR_PAPER.md").write_text("\n".join(lines), encoding="utf-8")


def copy_provenance(output: Path, campaign: Path | None, spec_path: Path) -> None:
    (output / "configs").mkdir(parents=True, exist_ok=True)
    shutil.copy2(PROJECT / "configs" / "campaign_preference.json", output / "configs" / "campaign_preference.json")
    shutil.copy2(PROJECT / "configs" / "medium.json", output / "configs" / "medium.json")
    dest_spec = output / "references" / "preference_spec.json"
    if spec_path.exists() and spec_path.resolve() != dest_spec.resolve():
        shutil.copy2(spec_path, dest_spec)
    calib = spec_path.parent / "CALIBRATION_PROVENANCE.json"
    dest_calib = output / "references" / "CALIBRATION_PROVENANCE.json"
    if calib.exists() and calib.resolve() != dest_calib.resolve():
        shutil.copy2(calib, dest_calib)
    if campaign is not None:
        for name in ("campaign.json", "FROZEN_DESIGN.json", "benchmark.json", "comparison.csv",
                     "sensitivity.csv", "reused_runs.csv"):
            src = campaign / name
            if src.exists():
                shutil.copy2(src, output / name)
    (output / "PROVENANCE.json").write_text(json.dumps({
        "pilot_campaign": str(PILOT),
        "preference_campaign": str(campaign) if campaign else None,
        "software": software_versions(),
        "paper_evidence_untouched": True,
        "manuscript_untouched": True,
    }, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "preference_evidence")
    parser.add_argument("--campaign", type=Path, default=None)
    parser.add_argument("--exploratory-only", action="store_true")
    args = parser.parse_args()

    output = args.output_dir
    (output / "exploratory" / "source").mkdir(parents=True, exist_ok=True)
    (output / "figures" / "source").mkdir(parents=True, exist_ok=True)
    (output / "references").mkdir(parents=True, exist_ok=True)
    (output / "tables").mkdir(parents=True, exist_ok=True)

    print("Building exploratory figures from the pilot archives...", flush=True)
    exploratory_tradeoff(output / "exploratory")
    discovery = plot_exploratory_discovery(output / "exploratory")
    write_exploratory_notes(output / "exploratory", discovery)

    spec_path = output / "references" / "preference_spec.json"
    campaign = args.campaign
    if not args.exploratory_only and campaign is not None:
        spec = load_spec(spec_path)
        print(f"Building confirmation figures from {campaign}...", flush=True)
        if (campaign / "comparison.csv").exists():
            shutil.copy2(campaign / "comparison.csv", output / "tables" / "comparison.csv")
            plot_figure1(output / "figures", campaign, spec)
            plot_figure2(output / "figures", campaign, spec)
            plot_figure4(output / "figures", campaign, spec)
        if (campaign / "sensitivity.csv").exists():
            plot_figure3(output / "figures", campaign)

    write_results_for_paper(output, campaign, spec_path)
    copy_provenance(output, campaign, spec_path)
    print(f"Wrote {output}", flush=True)


if __name__ == "__main__":
    main()
