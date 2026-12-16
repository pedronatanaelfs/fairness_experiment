import json
import argparse
from pathlib import Path

import pandas as pd


# Allowed numerical rounding when checking the terminal tank level.
TERMINAL_LEVEL_TOLERANCE_M = 1e-6

RESULT_TABLE_FILES = (
    "requested_demand_lps.csv",
    "delivered_demand_lps.csv",
    "consumer_pressure_m.csv",
    "node_head_m.csv",
    "leak_flowrate_lps.csv",
    "pump_flowrate_lps.csv",
    "pump_head_gain_m.csv",
)


def summarize_service(
    requested: pd.DataFrame,
    delivered: pd.DataFrame,
    pressure: pd.DataFrame,
    pressure_threshold: float,
) -> pd.DataFrame:
    """Summarize consumer service from requested demand, delivered demand and pressure."""
    # Require matching consumers and reporting times.
    if not requested.index.equals(delivered.index):
        raise ValueError("Requested and delivered demand times must match.")

    if not requested.columns.equals(delivered.columns):
        raise ValueError("Requested and delivered demand consumers must match.")

    if len(requested) < 2:
        raise ValueError("At least two reporting times are required.")

    if not pressure.index.equals(requested.index):
        raise ValueError("Pressure and demand reporting times must match.")

    if not pressure.columns.equals(requested.columns):
        raise ValueError("Pressure and demand consumers must match.")

    if pressure.isna().any().any():
        raise ValueError("Pressure tables must not contain missing values.")

    # Associate each reporting time with the duration until the next record.
    interval_seconds = pd.Series(
        requested.index[1:] - requested.index[:-1],
        index=requested.index[:-1],
    )

    if (interval_seconds <= 0).any():
        raise ValueError("Reporting times must be strictly increasing.")

    if requested.isna().any().any() or delivered.isna().any().any():
        raise ValueError("Demand tables must not contain missing values.")

    # Approximate each interval using its starting flow rate.
    # Convert liters to cubic meters after integrating flow over time.
    requested_volume = (
        requested.iloc[:-1]
        .mul(interval_seconds, axis=0)
        .sum(axis=0)
        / 1000.0
    )
    delivered_volume = (
        delivered.iloc[:-1]
        .mul(interval_seconds, axis=0)
        .sum(axis=0)
        / 1000.0
    )

    # Leave the ratio undefined for consumers with no requested volume.
    volume_service_ratio = delivered_volume.div(
        requested_volume.where(requested_volume > 0.0)
    )

    # Classify each interval using pressure at its starting time.
    low_pressure = pressure.iloc[:-1] < pressure_threshold

    # Weight insufficient-pressure intervals by their duration.
    low_pressure_seconds = (
        low_pressure.mul(interval_seconds, axis=0).sum(axis=0)
    )
    total_seconds = interval_seconds.sum()

    pressure_availability = (
        1.0 - low_pressure_seconds / total_seconds
    )

    # Accumulate consecutive insufficient-pressure intervals per consumer.
    longest_episodes_hours = {}

    for consumer_id in pressure.columns:
        current_episode_seconds = 0.0
        longest_episode_seconds = 0.0

        for is_low, duration_seconds in zip(
            low_pressure[consumer_id],
            interval_seconds,
        ):
            if is_low:
                current_episode_seconds += duration_seconds
                longest_episode_seconds = max(
                    longest_episode_seconds,
                    current_episode_seconds,
                )
            else:
                current_episode_seconds = 0.0

        longest_episodes_hours[consumer_id] = (
            longest_episode_seconds / 3600.0
        )

    summary = pd.DataFrame({
        "requested_volume_m3": requested_volume,
        "delivered_volume_m3": delivered_volume,
        "volume_service_ratio": volume_service_ratio,
    })

    # Append pressure-based service indicators to the consumer summary.
    summary["pressure_availability_ratio"] = pressure_availability
    summary["low_pressure_duration_hours"] = (
        low_pressure_seconds / 3600.0
    )
    summary["longest_low_pressure_episode_hours"] = pd.Series(
        longest_episodes_hours
    )

    summary.index.name = "consumer_id"

    return summary

def evaluate_service(run_directory: Path) -> pd.DataFrame:
    """Summarize consumer service from saved simulation results."""
    requested = pd.read_csv(
        run_directory / "requested_demand_lps.csv",
        index_col="time_seconds",
    )
    delivered = pd.read_csv(
        run_directory / "delivered_demand_lps.csv",
        index_col="time_seconds",
    )

    # Read the pressure threshold used for this simulation run.
    with (run_directory / "config.json").open(
        "r", encoding="utf-8"
    ) as config_file:
        config = json.load(config_file)

    pressure_threshold = config["evaluation"]["service_pressure_threshold_m"]

    # Load recorded consumer pressures.
    pressure = pd.read_csv(
        run_directory / "consumer_pressure_m.csv",
        index_col="time_seconds",
    )

    return summarize_service(requested, delivered, pressure, pressure_threshold)

def evaluate_consumer_objectives(
    summary: pd.DataFrame,
    config: dict,
) -> pd.DataFrame:
    """Aggregate consumer service indicators into objectives for each group."""
    junctions = config["network"]["junctions"]["items"]

    # Associate each evaluated consumer with its configured group.
    group_by_consumer = {
        junction["id"]: junction["group"] for junction in junctions
    }
    grouped_summary = summary.copy()
    grouped_summary["consumer_group"] = summary.index.map(group_by_consumer)

    if grouped_summary["consumer_group"].isna().any():
        raise ValueError("Every evaluated consumer must have a group.")

    groups = grouped_summary.groupby("consumer_group")

    # Compute the volume deficit from group totals.
    requested_volume = groups["requested_volume_m3"].sum()
    delivered_volume = groups["delivered_volume_m3"].sum()
    volume_deficit = 1.0 - delivered_volume.div(
        requested_volume.where(requested_volume > 0.0)
    )

    # Use the worst episode among consumers in each group.
    longest_episode = groups["longest_low_pressure_episode_hours"].max()

    # Give each consumer equal weight when aggregating pressure exposure.
    pressure_exposure = 1.0 - groups["pressure_availability_ratio"].mean()

    return pd.DataFrame({
        "relative_volume_deficit": volume_deficit,
        "longest_low_pressure_episode_hours": longest_episode,
        "low_pressure_exposure_ratio": pressure_exposure,
    })

def leakage_volume(leak_flowrate: pd.DataFrame) -> float:
    """Integrate leakage flow rates in liters per second into cubic meters."""
    if len(leak_flowrate) < 2:
        raise ValueError("At least two leakage reporting times are required.")

    if leak_flowrate.isna().any().any():
        raise ValueError("Leakage flow rates must not contain missing values.")

    # Measure the duration from each record to the next one.
    times = leak_flowrate.index
    interval_seconds = times[1:] - times[:-1]

    if (interval_seconds <= 0).any():
        raise ValueError("Leakage reporting times must be strictly increasing.")

    # Sum leakage across all nodes at the start of each interval.
    total_flowrate_lps = leak_flowrate.iloc[:-1].sum(axis=1)

    # Integrate flow over time and convert liters to cubic meters.
    total_volume_liters = (total_flowrate_lps * interval_seconds).sum()

    return float(total_volume_liters / 1000.0)

def evaluate_leakage_volume(run_directory: Path) -> float:
    """Estimate total leaked volume in cubic meters."""
    leak_flowrate = pd.read_csv(
        run_directory / "leak_flowrate_lps.csv",
        index_col="time_seconds",
    )

    return leakage_volume(leak_flowrate)

def energy_price_block_seconds(config: dict) -> float:
    """Return the duration of each electricity price period, in seconds."""
    # The tariff keeps its own period so it can differ from the decision blocks.
    block_hours = config["network"]["pump"].get(
        "energy_price_block_hours",
        config["simulation"]["pump_decision_block_hours"],
    )
    return block_hours * 3600

def pumping_energy_and_cost(
    flow_lps: pd.Series,
    head_gain_m: pd.Series,
    config: dict,
) -> tuple[float, float]:
    """Return pumping energy in kWh and cost in USD from pump flow and head gain."""
    pump_config = config["network"]["pump"]
    efficiency = pump_config["efficiency_ratio"]
    prices = pump_config["energy_price_usd_per_kwh_by_block"]

    if not 0.0 < efficiency <= 1.0:
        raise ValueError("Pump efficiency must be greater than 0 and at most 1.")

    if not flow_lps.index.equals(head_gain_m.index):
        raise ValueError("Pump flow and head gain reporting times must match.")

    if len(flow_lps) < 2 or flow_lps.isna().any() or head_gain_m.isna().any():
        raise ValueError("Pump records must contain at least two complete readings.")

    # Pair each reading with the end of its reporting interval.
    times = flow_lps.index
    starts = pd.Series(times[:-1], index=times[:-1])
    ends = pd.Series(times[1:], index=times[:-1])
    interval_seconds = ends - starts

    if (interval_seconds <= 0).any():
        raise ValueError("Pump reporting times must be strictly increasing.")

    duration_seconds = config["simulation"]["duration_hours"] * 3600
    block_seconds = energy_price_block_seconds(config)

    if times[0] != 0 or times[-1] != duration_seconds:
        raise ValueError("Pump records must cover the full simulation period.")

    if block_seconds <= 0 or block_seconds * len(prices) != duration_seconds:
        raise ValueError("Electricity price blocks must cover the simulation period.")

    # Convert forward flow to cubic meters per second.
    flow_m3s = flow_lps.iloc[:-1].clip(lower=0.0) / 1000.0
    positive_head_gain_m = head_gain_m.iloc[:-1].clip(lower=0.0)

    # Calculate electrical input power in kW at each interval start.
    water_density_kg_m3 = 1000.0
    gravity_m_s2 = 9.81
    power_kw = (
        water_density_kg_m3 * gravity_m_s2 * flow_m3s * positive_head_gain_m
        / efficiency
        / 1000.0
    )

    total_energy_kwh = (power_kw * interval_seconds / 3600.0).sum()

    # Charge only the portion of each interval within each price block.
    total_cost_usd = 0.0

    for block_index, price in enumerate(prices):
        block_start = block_index * block_seconds
        block_end = block_start + block_seconds
        overlap_seconds = (
            ends.clip(upper=block_end) - starts.clip(lower=block_start)
        ).clip(lower=0.0)

        block_energy_kwh = (power_kw * overlap_seconds / 3600.0).sum()
        total_cost_usd += block_energy_kwh * price

    return float(total_energy_kwh), float(total_cost_usd)

def evaluate_pumping(
    run_directory: Path,
    config: dict,
) -> tuple[float, float]:
    """Return total pumping energy in kWh and total cost in USD."""
    pump_id = config["network"]["pump"]["id"]

    flow_lps = pd.read_csv(
        run_directory / "pump_flowrate_lps.csv",
        index_col="time_seconds",
    )[pump_id]
    head_gain_m = pd.read_csv(
        run_directory / "pump_head_gain_m.csv",
        index_col="time_seconds",
    )[pump_id]

    return pumping_energy_and_cost(flow_lps, head_gain_m, config)

def tank_storage(head: pd.DataFrame, config: dict) -> dict:
    """Check from hydraulic heads whether the tank recovers its initial level."""
    tank_config = config["network"]["tank"]
    tank_id = tank_config["id"]
    initial_level_m = tank_config["initial_level_m"]
    final_time_seconds = round(config["simulation"]["duration_hours"] * 3600)

    if final_time_seconds not in head.index:
        raise ValueError("The final simulation time is missing from the head records.")

    # Convert hydraulic head to water depth above the tank bottom.
    final_head_m = float(head.loc[final_time_seconds, tank_id])
    final_level_m = final_head_m - tank_config["elevation_m"]

    if not float("-inf") < final_level_m < float("inf"):
        raise ValueError("The final tank level must be finite.")

    shortfall_m = max(0.0, initial_level_m - final_level_m)

    return {
        "tank_id": tank_id,
        "initial_level_m": initial_level_m,
        "final_level_m": final_level_m,
        "terminal_shortfall_m": shortfall_m,
        "meets_terminal_storage_requirement": (
            shortfall_m <= TERMINAL_LEVEL_TOLERANCE_M
        ),
    }

def evaluate_tank_storage(run_directory: Path, config: dict) -> dict:
    """Check whether the tank recovers its initial water level."""
    head = pd.read_csv(
        run_directory / "node_head_m.csv",
        index_col="time_seconds",
    )

    return tank_storage(head, config)

def load_result_tables(run_directory: Path) -> dict[str, pd.DataFrame]:
    """Read the saved result tables used to build an evaluation row."""
    return {
        filename: pd.read_csv(
            run_directory / filename,
            index_col="time_seconds",
        )
        for filename in RESULT_TABLE_FILES
    }

def evaluate_tables(tables: dict[str, pd.DataFrame], config: dict) -> dict:
    """Build the flat evaluation row shared by enumeration and optimization."""
    service = summarize_service(
        tables["requested_demand_lps.csv"],
        tables["delivered_demand_lps.csv"],
        tables["consumer_pressure_m.csv"],
        config["evaluation"]["service_pressure_threshold_m"],
    )
    consumer_objectives = evaluate_consumer_objectives(service, config)
    row = {}

    # Preserve both local service indicators and group-level objectives.
    for consumer_id, metrics in service.iterrows():
        for metric, value in metrics.items():
            row[f"node_{consumer_id}__{metric}"] = value

    for group, objectives in consumer_objectives.iterrows():
        for objective, value in objectives.items():
            row[f"group_{group}__{objective}"] = value

    # Keep energy as a diagnostic and cost and leakage as utility objectives.
    pump_id = config["network"]["pump"]["id"]
    energy_kwh, cost_usd = pumping_energy_and_cost(
        tables["pump_flowrate_lps.csv"][pump_id],
        tables["pump_head_gain_m.csv"][pump_id],
        config,
    )
    row["pumping_energy_kwh"] = energy_kwh
    row["pumping_cost_usd"] = cost_usd
    row["leakage_volume_m3"] = leakage_volume(tables["leak_flowrate_lps.csv"])

    # Record the terminal storage constraint separately from the objectives.
    row.update(tank_storage(tables["node_head_m.csv"], config))

    return row

def evaluate_run_directory(run_directory: Path, config: dict) -> dict:
    """Build the evaluation row from a saved simulation run."""
    return evaluate_tables(load_result_tables(run_directory), config)

def main() -> None:
    """Evaluate a simulation output directory and save its service summary."""
    parser = argparse.ArgumentParser(
        description="Evaluate consumer water service for a simulation run."
    )
    parser.add_argument(
        "run_directory",
        type=Path,
        help="Directory containing the saved simulation results.",
    )
    arguments = parser.parse_args()

    summary = evaluate_service(arguments.run_directory)
    output_path = arguments.run_directory / "service_summary.csv"

    summary.to_csv(output_path)

    print(summary.round(4))
    print(f"\nService summary saved to: {output_path}")

    # Use the group assignments saved with the simulation run.
    with (arguments.run_directory / "config.json").open(
        "r", encoding="utf-8"
    ) as config_file:
        config = json.load(config_file)

    consumer_objectives = evaluate_consumer_objectives(summary, config)
    objectives_path = arguments.run_directory / "consumer_objectives.csv"
    consumer_objectives.to_csv(objectives_path)

    print("\nConsumer group objectives:")
    print(consumer_objectives.round(4))
    print(f"\nConsumer objectives saved to: {objectives_path}")

    utility_results = {}

    leakage_path = arguments.run_directory / "leak_flowrate_lps.csv"
    if leakage_path.is_file():
        utility_results["leakage_volume_m3"] = evaluate_leakage_volume(
            arguments.run_directory
        )

    pump_flow_path = arguments.run_directory / "pump_flowrate_lps.csv"
    pump_head_path = arguments.run_directory / "pump_head_gain_m.csv"

    if pump_flow_path.is_file() or pump_head_path.is_file():
        energy_kwh, cost_usd = evaluate_pumping(arguments.run_directory, config)
        utility_results["pumping_energy_kwh"] = energy_kwh
        utility_results["pumping_cost_usd"] = cost_usd

    if utility_results:
        utility_objectives = pd.DataFrame([utility_results])
        utility_path = arguments.run_directory / "utility_objectives.csv"
        utility_objectives.to_csv(utility_path, index=False)

        print("\nWater utility results:")
        print(utility_objectives.round(4).to_string(index=False))
        print(f"\nUtility results saved to: {utility_path}")

    if config["network"].get("tank") is not None:
        tank_storage_result = evaluate_tank_storage(arguments.run_directory, config)
        constraints = pd.DataFrame([tank_storage_result])
        constraints_path = arguments.run_directory / "operational_constraints.csv"
        constraints.to_csv(constraints_path, index=False)

        print("\nTank storage constraint:")
        print(constraints.round(4).to_string(index=False))
        print(f"\nOperational constraints saved to: {constraints_path}")

if __name__ == "__main__":
    main()
