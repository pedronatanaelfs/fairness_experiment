import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def gains_from_front(values: np.ndarray, on_front: np.ndarray) -> np.ndarray:
    """Compute gains relative to one decision maker's Pareto set."""
    lower = values.min(axis=0)
    ranges = values.max(axis=0) - lower

    # Constant objectives contribute zero to every comparison.
    scaled = (values - lower) / np.where(ranges > 0, ranges, 1.0)

    # For each candidate, find the reference with the smallest worst loss.
    differences = scaled[:, None, :] - scaled[on_front][None, :, :]
    losses = np.maximum(differences.max(axis=2).min(axis=1), 0.0)

    # Use the largest observed loss as the zero-gain reference.
    worst_loss = losses.max()
    if worst_loss == 0.0:
        return np.ones(len(values))

    return 1.0 - losses / worst_loss


def main() -> None:
    """Compare decision selection rules on the same eligible cases."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument(
        "batch_directory",
        type=Path,
        help="Enumeration batch directory containing pareto_analysis.csv.",
    )
    args = parser.parse_args()

    table = pd.read_csv(args.batch_directory / "pareto_analysis.csv")
    eligible = table.loc[table["pareto_eligible"].eq(True)]

    if eligible.empty:
        parser.error("No cases meet the terminal storage requirement.")

    # Map each decision maker to the objectives used in their Pareto set.
    objectives_by_dm = {"utility": ["pumping_cost_usd", "leakage_volume_m3"]}
    for column in table.columns:
        if column.startswith("group_") and "__" in column:
            group_label = column.split("__", maxsplit=1)[0]
            objectives_by_dm.setdefault(group_label, []).append(column)

    gains = pd.DataFrame(index=eligible.index)
    for dm, columns in objectives_by_dm.items():
        values = eligible[columns].to_numpy(dtype=float)
        on_front = eligible[f"pareto_{dm}"].eq(True).to_numpy(dtype=bool)

        if not on_front.any() or not np.isfinite(values).all():
            raise ValueError(f"Invalid objectives or missing Pareto set for {dm}.")

        gains[f"gain_{dm}"] = gains_from_front(values, on_front)

    table = table.join(gains)

    # Apply all selection rules to the same decision maker gains.
    scores_by_rule = {
        "sum": gains.sum(axis=1),
        "nash": gains.prod(axis=1),
        "max_min": gains.min(axis=1),
    }

    for rule, scores in scores_by_rule.items():
        score_column = f"score_{rule}"
        winner_column = f"winner_{rule}"
        best_score = scores.max()

        # Preserve every winner within the numerical tie tolerance.
        table[score_column] = scores
        table[winner_column] = False
        table.loc[eligible.index, winner_column] = np.isclose(
            scores, best_score, rtol=0.0, atol=1e-12
        )

        winner_ids = table.loc[table[winner_column], "decision_id"]
        print(f"{rule}: {', '.join(winner_ids)} (score: {best_score:.6g})")

    output_path = args.batch_directory / "decision_rankings.csv"
    table.to_csv(output_path, index=False)
    print(f"Rankings saved to: {output_path}")


if __name__ == "__main__":
    main()