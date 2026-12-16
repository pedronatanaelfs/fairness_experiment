"""Calculate DM concessions from an existing local service analysis."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_pareto import nondominated_mask


def concession_components(values, own_front, other_fronts):
    """Calculate normalized deviation, conflict reference and concession."""
    lower = values.min(axis=0)
    ranges = values.max(axis=0) - lower

    # Constant objectives contribute zero to every comparison.
    scaled = (values - lower) / np.where(ranges > 0, ranges, 1.0)

    # For each operation, find its smallest worst loss relative
    # to this DM's individual Pareto front.
    differences = (
        scaled[:, None, :]
        - scaled[own_front][None, :, :]
    )
    distances = np.maximum(
        differences.max(axis=2).min(axis=1),
        0.0,
    )

    # The conflict reference uses operations on the other DMs' fronts.
    delta = float(distances[other_fronts].max())

    if delta > 0.0:
        concessions = distances / delta
        statuses = np.full(len(values), "defined", dtype=object)
    else:
        # Explicit convention for a zero conflict reference.
        # Positive loss with a zero reference requires an unbounded concession.
        concessions = np.where(distances == 0.0, 0.0, np.inf)
        statuses = np.where(
            distances == 0.0,
            "zero_reference_no_loss",
            "zero_reference_positive_loss",
        )

    return distances, delta, concessions, statuses


def analyze_concessions(batch_directory):
    input_path = batch_directory / "local_service_analysis.csv"
    table = pd.read_csv(input_path)

    required = {
        "decision_id",
        "pareto_eligible",
        "score_nash",
        "meets_all_local_floors",
        "pumping_cost_usd",
        "leakage_volume_m3",
    }
    missing = required.difference(table.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {', '.join(sorted(missing))}"
        )

    table = table.loc[
        table["pareto_eligible"].eq(True)
    ].copy().reset_index(drop=True)

    if table.empty:
        raise ValueError("No eligible operations were found.")

    if (
        table["decision_id"].isna().any()
        or table["decision_id"].duplicated().any()
        or table["decision_id"].astype(str).str.strip().eq("").any()
    ):
        raise ValueError(
            "Each operation must have a unique, nonempty decision_id."
        )

    # Use the same objective grouping as the existing ranking script.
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
            "At least two decision makers are required."
        )

    values_by_dm = {}
    fronts_by_dm = {}

    # Fix all individual fronts before calculating concessions.
    for dm, columns in objectives_by_dm.items():
        values = table[columns].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"Nonfinite objective values for {dm}."
            )

        values_by_dm[dm] = values
        fronts_by_dm[dm] = nondominated_mask(values)

    reference_rows = []

    for dm, values in values_by_dm.items():
        other_fronts = np.logical_or.reduce([
            front
            for other_dm, front in fronts_by_dm.items()
            if other_dm != dm
        ])

        distances, delta, concessions, statuses = (
            concession_components(
                values,
                fronts_by_dm[dm],
                other_fronts,
            )
        )

        table[f"concession_distance_{dm}"] = distances
        table[f"concession_delta_{dm}"] = delta
        table[f"concession_gamma_{dm}"] = concessions
        table[f"concession_status_{dm}"] = statuses

        reference_rows.append({
            "decision_maker": dm,
            "objectives": "|".join(objectives_by_dm[dm]),
            "eligible_operations": len(table),
            "individual_front_operations": int(
                fronts_by_dm[dm].sum()
            ),
            "other_front_operations": int(other_fronts.sum()),
            "delta": delta,
            "operations_with_gamma_above_one": int(
                (concessions > 1.0).sum()
            ),
            "operations_with_unbounded_gamma": int(
                np.isinf(concessions).sum()
            ),
        })

    return table, pd.DataFrame(reference_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch_directory", type=Path)
    args = parser.parse_args()

    try:
        table, references = analyze_concessions(
            args.batch_directory
        )

        analysis_path = (
            args.batch_directory / "concessions_analysis.csv"
        )
        reference_path = (
            args.batch_directory / "concession_references.csv"
        )

        table.to_csv(analysis_path, index=False)
        references.to_csv(reference_path, index=False)

    except (OSError, ValueError, pd.errors.ParserError) as error:
        parser.error(str(error))

    print("\nConcession references:")
    print(references.to_string(index=False))

    gamma_columns = [
        column
        for column in table.columns
        if column.startswith("concession_gamma_")
    ]

    # Show the original Nash winners and every floor-compliant alternative.
    highlighted = table["meets_all_local_floors"].eq(True)

    if "winner_nash" in table.columns:
        highlighted = highlighted | table["winner_nash"].eq(True)

    display_columns = [
        "decision_id",
        "score_nash",
        "meets_all_local_floors",
        *gamma_columns,
    ]

    print("\nNash winners and floor-compliant alternatives:")
    print(
        table.loc[highlighted, display_columns]
        .sort_values("decision_id")
        .to_string(index=False)
    )

    print(f"\nFull analysis saved to: {analysis_path}")
    print(f"References saved to: {reference_path}")


if __name__ == "__main__":
    main()