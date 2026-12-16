"""Reproduce the current repository's Nash baseline from saved results."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_pareto import nondominated_mask
from compare_local_service import best_score_mask
from rank_decisions import gains_from_front


def analyze_baseline(
    input_path,
    pressure_floor=0.55,
    volume_floor=0.85,
):
    if not (
        0 < pressure_floor <= 1
        and 0 < volume_floor <= 1
    ):
        raise ValueError(
            "Both service floors must be in (0, 1]."
        )

    csv_path = input_path
    if input_path.is_dir():
        csv_path = input_path / "enumeration_summary.csv"

    table = pd.read_csv(csv_path)

    required = {
        "decision_id",
        "status",
        "meets_terminal_storage_requirement",
        "pumping_cost_usd",
        "leakage_volume_m3",
    }
    missing = required.difference(table.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {', '.join(sorted(missing))}"
        )

    if (
        table["decision_id"].isna().any()
        or table["decision_id"].duplicated().any()
    ):
        raise ValueError(
            "Each operation must have a unique, "
            "nonempty decision_id."
        )

    if table["decision_id"].astype(str).str.strip().eq("").any():
        raise ValueError("Empty decision_id.")

    simulated = table["status"].eq("simulated")
    tank_met = table["meets_terminal_storage_requirement"]

    if not tank_met.loc[simulated].isin([True, False]).all():
        raise ValueError(
            "Simulated cases require a Boolean "
            "terminal storage flag."
        )

    eligible = table.loc[
        simulated & tank_met.eq(True)
    ].copy()

    # Discover the same objective groups used by rank_decisions.py.
    objectives_by_dm = {
        "utility": [
            "pumping_cost_usd",
            "leakage_volume_m3",
        ]
    }

    for column in table.columns:
        if column.startswith("group_") and "__" in column:
            dm = column.split("__", maxsplit=1)[0]
            objectives_by_dm.setdefault(dm, []).append(column)

    if len(objectives_by_dm) < 2:
        raise ValueError(
            "No consumer group objectives were found."
        )

    pressure_columns = [
        column
        for column in table.columns
        if column.startswith("node_")
        and column.endswith("__pressure_availability_ratio")
    ]

    volume_columns = [
        column.replace(
            "__pressure_availability_ratio",
            "__volume_service_ratio",
        )
        for column in pressure_columns
    ]

    if not pressure_columns:
        raise ValueError(
            "No point-level pressure indicators were found."
        )

    missing_volume = set(volume_columns).difference(table.columns)

    if missing_volume:
        raise ValueError(
            f"Missing volume indicators: {sorted(missing_volume)}"
        )

    # Compute each DM's front and gains on all eligible operations.
    gains = pd.DataFrame(index=eligible.index)

    for dm, columns in objectives_by_dm.items():
        values = eligible[columns].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"Nonfinite objectives for {dm}."
            )

        if not eligible.empty:
            gains[f"gain_{dm}"] = gains_from_front(
                values,
                nondominated_mask(values),
            )

    service = eligible[
        pressure_columns + volume_columns
    ].to_numpy(dtype=float)

    if not np.isfinite(service).all():
        raise ValueError(
            "Nonfinite point-level service indicators."
        )

    eligible["score_nash"] = gains.prod(axis=1)

    eligible["worst_pressure_availability_ratio"] = (
        eligible[pressure_columns].min(axis=1)
    )
    eligible["worst_volume_service_ratio"] = (
        eligible[volume_columns].min(axis=1)
    )

    eligible["meets_all_local_floors"] = (
        eligible["worst_pressure_availability_ratio"].ge(
            pressure_floor
        )
        & eligible["worst_volume_service_ratio"].ge(
            volume_floor
        )
    )

    eligible = eligible.join(gains)

    # Both variants use the same previously calculated Nash scores.
    candidates_by_rule = {
        "nash": eligible,
        "nash_with_floors": eligible.loc[
            eligible["meets_all_local_floors"]
        ],
    }

    winners = {}

    for rule, candidates in candidates_by_rule.items():
        selected = candidates.loc[
            best_score_mask(candidates["score_nash"])
        ]

        winners[rule] = []

        for _, row in selected.sort_values("decision_id").iterrows():
            winners[rule].append({
                "decision_id": row["decision_id"],
                "gains": {
                    dm: float(row[f"gain_{dm}"])
                    for dm in objectives_by_dm
                },
                "score_nash": float(row["score_nash"]),
                "meets_all_local_floors": bool(
                    row["meets_all_local_floors"]
                ),
                "worst_pressure_availability_ratio": float(
                    row["worst_pressure_availability_ratio"]
                ),
                "worst_volume_service_ratio": float(
                    row["worst_volume_service_ratio"]
                ),
            })

    return {
        "attempted_operations": len(table),
        "simulated_operations": int(simulated.sum()),
        "eligible_operations": len(eligible),
        "operations_meeting_floors": int(
            eligible["meets_all_local_floors"].sum()
        ),
        "pressure_floor": pressure_floor,
        "volume_floor": volume_floor,
        "nash_winners": winners["nash"],
        "nash_with_floors_winners": winners["nash_with_floors"],
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__
    )
    parser.add_argument(
        "input_path",
        type=Path,
    )
    parser.add_argument(
        "--pressure-floor",
        type=float,
        default=0.55,
    )
    parser.add_argument(
        "--volume-floor",
        type=float,
        default=0.85,
    )
    args = parser.parse_args()

    try:
        result = analyze_baseline(
            args.input_path,
            args.pressure_floor,
            args.volume_floor,
        )
    except (OSError, ValueError, pd.errors.ParserError) as error:
        parser.error(str(error))

    print(json.dumps(
        result,
        indent=2,
        allow_nan=False,
    ))


if __name__ == "__main__":
    main()