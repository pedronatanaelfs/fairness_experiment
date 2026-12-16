import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def nondominated_mask(values: np.ndarray) -> np.ndarray:
    """Return one flag per row for a set of minimization objectives."""
    # Compare every candidate with every other candidate.
    no_worse = (values[:, None, :] <= values[None, :, :]).all(axis=2)
    strictly_better = (values[:, None, :] < values[None, :, :]).any(axis=2)

    # Entry [i, j] is true when candidate i dominates candidate j.
    dominates = no_worse & strictly_better
    return ~dominates.any(axis=0)


def main() -> None:
    """Mark joint and individual Pareto sets in an enumeration summary."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument(
        "batch_directory",
        type=Path,
        help="Enumeration batch directory containing enumeration_summary.csv.",
    )
    args = parser.parse_args()

    input_path = args.batch_directory / "enumeration_summary.csv"
    table = pd.read_csv(input_path)

    # Require a successful simulation and satisfaction of the terminal constraint.
    eligible = (
        table["status"].eq("simulated")
        & table["meets_terminal_storage_requirement"].eq(True)
    )
    table["pareto_eligible"] = eligible

    # Group objective columns encode the group ID before the double underscore.
    fronts = {"pareto_utility": ["pumping_cost_usd", "leakage_volume_m3"]}
    for column in table.columns:
        if column.startswith("group_") and "__" in column:
            group_label = column.split("__", maxsplit=1)[0]
            fronts.setdefault(f"pareto_{group_label}", []).append(column)

    # The joint set uses the objectives from all decision makers.
    fronts["pareto_joint"] = [
        column for columns in fronts.values() for column in columns
    ]

    for flag, columns in fronts.items():
        values = table.loc[eligible, columns].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(f"Eligible cases contain non-finite objectives for {flag}.")

        table[flag] = False
        table.loc[eligible, flag] = nondominated_mask(values)

    output_path = args.batch_directory / "pareto_analysis.csv"
    table.to_csv(output_path, index=False)

    print(f"Cases evaluated: {len(table)}")
    print(f"Cases eligible for Pareto analysis: {eligible.sum()}")
    for flag in fronts:
        print(f"{flag}: {table[flag].sum()}")
    print(f"Pareto analysis saved to: {output_path}")


if __name__ == "__main__":
    main()