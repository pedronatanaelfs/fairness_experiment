"""Declared synthetic DM utilities, aspirations and admissible concessions.

These mappings are experimental inputs, not preferences elicited from
stakeholders. They are distinct from the retrospective concession-gamma
indicator computed on pooled search archives.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from compare_local_service import best_score_mask


DEFAULT_OBJECTIVES_BY_DM = {
    "utility": ["pumping_cost_usd", "leakage_volume_m3"],
    "group_A": [
        "group_A__relative_volume_deficit",
        "group_A__longest_low_pressure_episode_hours",
        "group_A__low_pressure_exposure_ratio",
    ],
    "group_B": [
        "group_B__relative_volume_deficit",
        "group_B__longest_low_pressure_episode_hours",
        "group_B__low_pressure_exposure_ratio",
    ],
}

CONSUMERS = ("A1", "A2", "A3", "B1", "B2", "B3")
SCALE_KEY_CONCESSION = "dm_utility"
SELECTION_RULES = (
    "pref_nash",
    "pref_nash_concessions",
    "pref_nash_floors",
    "pref_nash_both",
)
TIE_TOLERANCE = 1e-12


def equal_weights(objectives_by_dm: dict[str, list[str]]) -> dict[str, dict[str, float]]:
    """Give every objective of a DM the same weight; weights within a DM sum to 1."""
    return {
        dm: {column: 1.0 / len(columns) for column in columns}
        for dm, columns in objectives_by_dm.items()
    }


@dataclass(frozen=True)
class PreferenceSpec:
    """Frozen synthetic preference profile used for search constraints and selection."""

    profile_id: str
    objectives_by_dm: dict
    weights: dict
    ideal: dict
    nadir: dict
    aspirations: dict
    concessions: dict
    pressure_floor: float
    volume_floor: float
    outside_policy: str
    score_name: str
    disagreement_rule: str
    tie_break: str
    notes: str

    def dms(self) -> list[str]:
        return list(self.objectives_by_dm)

    def columns(self) -> list[str]:
        return [column for columns in self.objectives_by_dm.values() for column in columns]

    def reservation(self, dm: str) -> float:
        """Lowest admissible utility: r_m - c_m."""
        return self.aspirations[dm] - self.concessions[dm]

    def disagreement(self, dm: str) -> float:
        if self.disagreement_rule != "reservation":
            raise ValueError(f"Unknown disagreement_rule {self.disagreement_rule!r}.")
        return self.reservation(dm)

    def with_concessions(self, concessions: dict[str, float]) -> "PreferenceSpec":
        return PreferenceSpec(**{**asdict(self), "concessions": dict(concessions)})

    def with_floors(self, pressure_floor: float, volume_floor: float) -> "PreferenceSpec":
        return PreferenceSpec(
            **{**asdict(self), "pressure_floor": pressure_floor, "volume_floor": volume_floor}
        )

    def to_json(self) -> dict:
        payload = asdict(self)
        payload["reservations"] = {dm: self.reservation(dm) for dm in self.dms()}
        payload["disagreements"] = {dm: self.disagreement(dm) for dm in self.dms()}
        return payload

    @classmethod
    def from_json(cls, payload: dict) -> "PreferenceSpec":
        known = {key: payload[key] for key in cls.__dataclass_fields__}
        return cls(**known)


def load_spec(path: Path) -> PreferenceSpec:
    return PreferenceSpec.from_json(json.loads(Path(path).read_text(encoding="utf-8")))


def save_spec(spec: PreferenceSpec, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spec.to_json(), indent=2) + "\n", encoding="utf-8")


def _series(table: pd.DataFrame, column: str):
    if isinstance(table, pd.DataFrame):
        return table[column]
    return table[column]


def scaled_objectives(table: pd.DataFrame, spec: PreferenceSpec) -> pd.DataFrame:
    """Map each minimized objective onto the frozen calibration scale.

    s = (F - ideal) / (nadir - ideal). Smaller F is better, so s = 0 at the
    calibration ideal. Values outside [ideal, nadir] are not clipped here.
    A constant calibration range yields s = 0 when F equals the ideal and
    leaves other values flagged as outside calibration.
    """
    scaled = pd.DataFrame(index=table.index)
    for column in spec.columns():
        ideal = spec.ideal[column]
        span = spec.nadir[column] - ideal
        values = table[column].astype(float)
        if span == 0.0:
            scaled[column] = np.where(np.isclose(values, ideal), 0.0, np.nan)
        else:
            scaled[column] = (values - ideal) / span
    return scaled


def score_table(table: pd.DataFrame, spec: PreferenceSpec) -> pd.DataFrame:
    """Add declared utilities, shortfalls, eligibility flags and the selection score.

    outside_policy='clip_and_flag': eligibility utilities clip each scaled
    objective to [0, 1], so u_m stays in [0, 1]. Rows with any raw scale
    outside [0, 1] (or a constant-range mismatch) are flagged
    utility_outside_calibration=True. They remain scorable; the flag must be
    reported, not dropped.
    """
    if spec.outside_policy != "clip_and_flag":
        raise ValueError(f"Unknown outside_policy {spec.outside_policy!r}.")

    scored = table.copy()
    raw = scaled_objectives(scored, spec)
    clipped = raw.clip(lower=0.0, upper=1.0)
    outside = raw.isna() | (raw < 0.0) | (raw > 1.0)
    scored["utility_outside_calibration"] = outside.any(axis=1)

    for dm, columns in spec.objectives_by_dm.items():
        loss = sum(spec.weights[dm][column] * clipped[column] for column in columns)
        scored[f"u_{dm}"] = 1.0 - loss
        scored[f"u_{dm}_unclipped"] = 1.0 - sum(
            spec.weights[dm][column] * raw[column].fillna(np.inf) for column in columns
        )
        scored[f"shortfall_{dm}"] = np.maximum(spec.aspirations[dm] - scored[f"u_{dm}"], 0.0)
        scored[f"surplus_{dm}"] = scored[f"u_{dm}"] - spec.disagreement(dm)
        scored[f"meets_concession_{dm}"] = scored[f"u_{dm}"] >= spec.reservation(dm) - 1e-12

    scored["max_utility_shortfall"] = scored[[f"shortfall_{dm}" for dm in spec.dms()]].max(axis=1)
    scored["meets_dm_concessions"] = scored[[f"meets_concession_{dm}" for dm in spec.dms()]].all(axis=1)
    surplus = scored[[f"surplus_{dm}" for dm in spec.dms()]].clip(lower=0.0)
    scored[spec.score_name] = surplus.prod(axis=1)
    return scored


def meets_floors_from_nodes(
    table: pd.DataFrame,
    pressure_floor: float,
    volume_floor: float,
    consumers: tuple[str, ...] = CONSUMERS,
) -> pd.Series:
    """Recompute floor compliance from node columns (for sensitivity thresholds)."""
    pressure = pd.concat(
        [table[f"node_{node}__pressure_availability_ratio"] for node in consumers],
        axis=1,
    )
    volume = pd.concat(
        [table[f"node_{node}__volume_service_ratio"] for node in consumers],
        axis=1,
    )
    return (pressure >= pressure_floor).all(axis=1) & (volume >= volume_floor).all(axis=1)


def as_bool(series: pd.Series) -> pd.Series:
    """Map truthy labels to pandas nullable booleans. Missing values stay missing."""
    return series.replace({"True": True, "False": False, True: True, False: False}).astype("boolean")


def tank_feasible(table: pd.DataFrame) -> pd.Series:
    return table["status"].eq("simulated") & as_bool(table["meets_terminal_storage_requirement"]).eq(True)


def eligible_mask(table: pd.DataFrame, spec: PreferenceSpec, rule: str) -> pd.Series:
    """Final eligibility used by every compared variant that shares this rule."""
    if rule not in SELECTION_RULES:
        raise ValueError(f"Unknown selection rule {rule!r}.")

    scored = score_table(table, spec)
    mask = tank_feasible(scored)
    if rule in ("pref_nash_floors", "pref_nash_both"):
        if all(f"node_{node}__pressure_availability_ratio" in scored.columns for node in CONSUMERS):
            mask = mask & meets_floors_from_nodes(scored, spec.pressure_floor, spec.volume_floor)
        else:
            mask = mask & as_bool(scored["meets_all_local_floors"]).eq(True)
    if rule in ("pref_nash_concessions", "pref_nash_both"):
        mask = mask & scored["meets_dm_concessions"]
    return mask


def select_with_preferences(archive: pd.DataFrame, spec: PreferenceSpec, rule: str) -> dict:
    """Pick winners by the declared surplus-Nash score among eligible rows.

    Score: product over DMs of max(u_m - d_m, 0), with d_m = r_m - c_m.
    Ties: every row within 1e-12 of the maximum score; the reported winner is
    the tied row with the smallest decision_id. Missing eligibility is not
    replaced by a zero score.
    """
    scored = score_table(archive, spec)
    pool = scored.loc[eligible_mask(scored, spec, rule)]

    if not tank_feasible(scored).any():
        return {"selection_status": "no_tank_feasible_found", "selection_rule": rule}

    if pool.empty:
        return {"selection_status": "no_eligible_found", "selection_rule": rule}

    winners = pool.loc[best_score_mask(pool[spec.score_name])].sort_values("decision_id")
    winner = winners.iloc[0]
    return {
        "selection_status": "selected",
        "selection_rule": rule,
        "tied_winners": int(len(winners)),
        **winner.to_dict(),
    }


def concession_constraint_terms(row: dict, spec: PreferenceSpec) -> dict[str, tuple[float, str]]:
    """Return g_m = (r_m - c_m) - u_m, g <= 0, one constraint per DM."""
    frame = pd.DataFrame([row])
    scored = score_table(frame, spec).iloc[0]
    return {
        f"constraint_concession_{dm}": (
            float(spec.reservation(dm) - scored[f"u_{dm}"]),
            SCALE_KEY_CONCESSION,
        )
        for dm in spec.dms()
    }


def build_spec(
    *,
    profile_id: str,
    ideal: dict,
    nadir: dict,
    concessions: dict,
    pressure_floor: float,
    volume_floor: float,
    aspirations: dict | None = None,
    weights: dict | None = None,
    objectives_by_dm: dict | None = None,
    notes: str = "",
) -> PreferenceSpec:
    objectives_by_dm = objectives_by_dm or DEFAULT_OBJECTIVES_BY_DM
    aspirations = aspirations or {dm: 1.0 for dm in objectives_by_dm}
    return PreferenceSpec(
        profile_id=profile_id,
        objectives_by_dm=objectives_by_dm,
        weights=weights or equal_weights(objectives_by_dm),
        ideal=ideal,
        nadir=nadir,
        aspirations=aspirations,
        concessions=concessions,
        pressure_floor=pressure_floor,
        volume_floor=volume_floor,
        outside_policy="clip_and_flag",
        score_name="score_pref_nash",
        disagreement_rule="reservation",
        tie_break="smallest_decision_id_among_tied_max_score",
        notes=notes,
    )
