import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def best_score_mask(scores: pd.Series) -> pd.Series:
    """Mark every candidate tied for the highest score."""
    return pd.Series(
        np.isclose(scores, scores.max(), rtol=0.0, atol=1e-12),
        index=scores.index,
    )


def main() -> None:
    """Compare decision selection rules using point-level service floors."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("batch_directory", type=Path)
    parser.add_argument(
        "--pressure-floor",
        type=float,
        required=True,
        help="Minimum share of time with sufficient pressure at each point.",
    )
    parser.add_argument(
        "--volume-floor",
        type=float,
        required=True,
        help="Minimum share of requested volume delivered at each point.",
    )
    args = parser.parse_args()

    if not (0 < args.pressure_floor <= 1 and 0 < args.volume_floor <= 1):
        parser.error("Both service floors must be in the interval (0, 1].")

    input_path = args.batch_directory / "decision_rankings.csv"
    table = pd.read_csv(input_path)
    eligible = table.loc[table["pareto_eligible"].eq(True)].copy()

    if eligible.empty:
        parser.error("No cases are eligible for comparison.")

    pressure_suffix = "__pressure_availability_ratio"
    volume_suffix = "__volume_service_ratio"

    # Pair the pressure and volume indicators by consumption point.
    points = [
        column.removeprefix("node_").removesuffix(pressure_suffix)
        for column in eligible.columns
        if column.startswith("node_") and column.endswith(pressure_suffix)
    ]
    if not points:
        parser.error("No point-level pressure indicators were found.")

    pressure_columns = [f"node_{point}{pressure_suffix}" for point in points]
    volume_columns = [f"node_{point}{volume_suffix}" for point in points]
    pressure = eligible[pressure_columns].set_axis(points, axis=1)
    volume = eligible[volume_columns].set_axis(points, axis=1)

    if not np.isfinite(pressure.to_numpy()).all() or not np.isfinite(
        volume.to_numpy()
    ).all():
        parser.error("Every eligible case must have defined service ratios at each point.")

    # Count each point once, even if it fails both service floors.
    below_floor = pressure.lt(args.pressure_floor) | volume.lt(args.volume_floor)
    eligible["pressure_floor"] = args.pressure_floor
    eligible["volume_floor"] = args.volume_floor
    eligible["points_below_floor"] = below_floor.sum(axis=1)
    eligible["meets_all_local_floors"] = ~below_floor.any(axis=1)

    # Measure the largest service deficit in percentage points.
    shortfalls = pd.concat(
        [args.pressure_floor - pressure, args.volume_floor - volume], axis=1
    )
    eligible["max_shortfall_pp"] = 100 * shortfalls.max(axis=1).clip(lower=0)

    # Score each case by its weakest service ratio relative to its floor.
    relative_service = pd.concat(
        [pressure / args.pressure_floor, volume / args.volume_floor], axis=1
    )
    eligible["score_local_max_min"] = relative_service.min(axis=1)
    eligible["winner_local_max_min"] = best_score_mask(
        eligible["score_local_max_min"]
    )

    # Reuse the original Nash scores after applying the local floors.
    protected = eligible.loc[eligible["meets_all_local_floors"]]
    eligible["winner_nash_with_floors"] = False
    if not protected.empty:
        eligible.loc[protected.index, "winner_nash_with_floors"] = best_score_mask(
            protected["score_nash"]
        )

    analysis_path = args.batch_directory / "local_service_analysis.csv"
    eligible.to_csv(analysis_path, index=False)

    comparison_columns = [
        "decision_id",
        "pressure_floor",
        "volume_floor",
        "meets_all_local_floors",
        "points_below_floor",
        "max_shortfall_pp",
        "score_nash",
        "score_local_max_min",
        "pumping_cost_usd",
        *[column for column in eligible.columns if column.startswith("gain_")],
        *pressure_columns,
        *volume_columns,
    ]

    # Export every winner, including ties, with its service at each point.
    selected_by_rule = []
    for rule in ("sum", "nash", "max_min", "local_max_min", "nash_with_floors"):
        selected = eligible.loc[
            eligible[f"winner_{rule}"].eq(True), comparison_columns
        ].copy()
        selected.insert(0, "method", rule)
        selected_by_rule.append(selected)

        winner_ids = ", ".join(selected["decision_id"])
        print(f"{rule}: {winner_ids or 'no operation meets all local floors'}")

    comparison_path = args.batch_directory / "selection_comparison.csv"
    pd.concat(selected_by_rule, ignore_index=True).to_csv(
        comparison_path, index=False
    )

    print(f"Operations meeting all local floors: {len(protected)}/{len(eligible)}")
    print(f"Full analysis saved to: {analysis_path}")
    print(f"Selection comparison saved to: {comparison_path}")


if __name__ == "__main__":
    main()