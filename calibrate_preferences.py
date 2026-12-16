"""Freeze synthetic DM utility scales from an independent calibration set.

Uses already-simulated small-instance screens and the completed pilot medium
archives. It does not run confirmation seeds and does not simulate new
hydraulic cases unless --extra-medium-samples is set.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from preferences import DEFAULT_OBJECTIVES_BY_DM, build_spec, save_spec
from run_search_campaign import apply_scenario
from main import load_config
from optimization import Evaluator, ScheduleEncoding, objective_columns


PROJECT = Path(__file__).resolve().parent
PILOT = PROJECT / "results" / "search_campaign_20261209T133600_246030Z"
DEFAULT_SCENARIOS = (
    "reference",
    "redistribute_B3_6",
    "redistribute_A3_B3_6",
    "redistribute_B3_8",
)
OBJECTIVE_COLUMNS = objective_columns(DEFAULT_OBJECTIVES_BY_DM)


def as_bool(series: pd.Series) -> pd.Series:
    return series.replace({"True": True, "False": False, True: True, False: False}).astype("boolean")


def load_tank_feasible(path: Path) -> pd.DataFrame:
    table = pd.read_csv(path)
    table["meets_terminal_storage_requirement"] = as_bool(table["meets_terminal_storage_requirement"])
    tank = table.loc[table["status"].eq("simulated") & table["meets_terminal_storage_requirement"]]
    return tank[["chromosome", *OBJECTIVE_COLUMNS]].copy()


def collect_calibration(scenarios: list[str], extra_samples: int, extra_seed: int) -> tuple[pd.DataFrame, dict]:
    """Assemble the frozen calibration table and record where every row came from."""
    frames = []
    sources = []
    extra_simulations = 0
    extra_seconds = 0.0

    for name in scenarios:
        screen = PILOT / "screen" / name / "evaluated_candidates.csv"
        table = load_tank_feasible(screen)
        table["source"] = f"small_screen:{name}"
        table["scenario"] = name
        frames.append(table)
        sources.append({
            "path": str(screen),
            "kind": "small_screen",
            "scenario": name,
            "tank_feasible_rows": int(len(table)),
            "new_simulations": 0,
        })

        for mode in ("baseline", "search_floors"):
            for seed in (1, 2, 3):
                archive = PILOT / "runs" / name / f"nsga2_{mode}_seed{seed}" / "evaluated_candidates.csv"
                table = load_tank_feasible(archive)
                table["source"] = f"pilot_medium:{name}:{mode}:seed{seed}"
                table["scenario"] = name
                frames.append(table)
                sources.append({
                    "path": str(archive),
                    "kind": "pilot_medium_archive",
                    "scenario": name,
                    "mode": mode,
                    "seed": seed,
                    "tank_feasible_rows": int(len(table)),
                    "new_simulations": 0,
                })

    pooled = pd.concat(frames, ignore_index=True)
    unique = pooled.drop_duplicates("chromosome", keep="first")

    if extra_samples:
        campaign = json.loads((PILOT / "campaign.json").read_text(encoding="utf-8"))
        medium = load_config(PROJECT / campaign["search_config"])
        # Sample extra medium chromosomes on the reference network only.
        config = apply_scenario(
            medium,
            {"name": "reference", "elevations": "reference", "demand_scale": 1.0},
        )
        encoding = ScheduleEncoding(config)
        evaluator = Evaluator(config, encoding, {**config["optimization"]["fairness"], "search_mode": "diagnostic"})
        seen = set(unique["chromosome"])
        generator = np.random.default_rng(extra_seed)
        added = []
        while len(added) < extra_samples:
            bits = generator.integers(0, 2, encoding.n_var).astype(bool)
            key = encoding.key(bits)
            if key in seen:
                continue
            row = evaluator.evaluate(bits, decision_id=f"calib_{len(added)+1:04d}")
            extra_simulations += 1
            extra_seconds += row["evaluation_seconds"]
            seen.add(key)
            if row["status"] == "simulated" and row["meets_terminal_storage_requirement"]:
                added.append({"chromosome": key, **{column: row[column] for column in OBJECTIVE_COLUMNS},
                              "source": "extra_medium_sample:reference", "scenario": "reference"})
        if added:
            extra = pd.DataFrame(added)
            unique = pd.concat([unique, extra], ignore_index=True)
        sources.append({
            "kind": "extra_medium_sample",
            "scenario": "reference",
            "requested": extra_samples,
            "tank_feasible_rows": len(added),
            "new_simulations": extra_simulations,
            "evaluation_seconds": extra_seconds,
            "seed": extra_seed,
        })

    provenance = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "pilot_campaign": str(PILOT),
        "scenarios": scenarios,
        "rows_before_dedup": int(len(pooled) + extra_simulations),
        "unique_chromosomes": int(len(unique)),
        "new_simulations": extra_simulations,
        "new_evaluation_seconds": extra_seconds,
        "confirmation_runs_used": False,
        "sources": sources,
        "note": (
            "Calibration reuses completed small screens and pilot medium archives. "
            "It is independent of any later confirmation search. Synthetic utilities "
            "are assumed experimental inputs, not elicited stakeholder preferences."
        ),
    }
    return unique, provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "preference_evidence")
    parser.add_argument("--extra-medium-samples", type=int, default=0)
    parser.add_argument("--extra-seed", type=int, default=0)
    parser.add_argument("--concession", type=float, default=0.30)
    parser.add_argument("--pressure-floor", type=float, default=0.55)
    parser.add_argument("--volume-floor", type=float, default=0.85)
    args = parser.parse_args()

    table, provenance = collect_calibration(
        list(DEFAULT_SCENARIOS), args.extra_medium_samples, args.extra_seed
    )
    missing = [column for column in OBJECTIVE_COLUMNS if table[column].isna().any()]
    if missing:
        raise SystemExit(f"Calibration table has missing objectives: {missing}")

    ideal = {column: float(table[column].min()) for column in OBJECTIVE_COLUMNS}
    nadir = {column: float(table[column].max()) for column in OBJECTIVE_COLUMNS}
    concessions = {dm: args.concession for dm in DEFAULT_OBJECTIVES_BY_DM}

    spec = build_spec(
        profile_id="equal_weight_r1_c030",
        ideal=ideal,
        nadir=nadir,
        concessions=concessions,
        pressure_floor=args.pressure_floor,
        volume_floor=args.volume_floor,
        notes=(
            "Equal weights within each DM. Aspiration r_m = 1 for every DM (best on the "
            "clipped calibration scale). Admissible concession c_m is the same for every DM. "
            "Disagreement d_m = r_m - c_m. Selection score is the product of max(u_m - d_m, 0). "
            "Values outside [ideal, nadir] are clipped to the scale and flagged."
        ),
    )

    output = args.output_dir
    (output / "references").mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "references" / "calibration_set.csv", index=False)
    save_spec(spec, output / "references" / "preference_spec.json")
    (output / "references" / "CALIBRATION_PROVENANCE.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {output / 'references' / 'preference_spec.json'}")
    print(f"unique chromosomes: {len(table)}; new simulations: {provenance['new_simulations']}")
    print("ideal", {key: f"{value:.6g}" for key, value in ideal.items()})
    print("nadir", {key: f"{value:.6g}" for key, value in nadir.items()})


if __name__ == "__main__":
    main()
