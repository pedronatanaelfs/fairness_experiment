import json
from datetime import datetime, timezone

from pathlib import Path

import wntr

from main import load_config
from network import build_network


def run_simulation(network: wntr.network.WaterNetworkModel):
    """Run a hydraulic simulation and return its results."""
    simulator = wntr.sim.WNTRSimulator(network)

    # Raise an error if the hydraulic solver fails to converge.
    return simulator.run_sim(convergence_error=True)

def get_consumer_node_ids(config: dict) -> list[str]:
    """Return the identifiers of configured consumer nodes."""
    return [
        junction["id"]
        for junction in config["network"]["junctions"]["items"]
    ]

def result_tables(
    network: wntr.network.WaterNetworkModel,
    results,
    config: dict,
) -> dict:
    """Build the hydraulic result tables keyed by their output file names."""
    consumer_node_ids = get_consumer_node_ids(config)

    # Select consumer pressure and hydraulic head in meters.
    pressure = results.node["pressure"][consumer_node_ids]
    hydraulic_head = results.node["head"]

    # Convert delivered demand and pipe flow rates to liters per second.
    delivered_demand = (
        results.node["demand"][consumer_node_ids] * 1000.0
    )
    # Calculate requested demand from base demands and demand patterns.
    requested_demand = (
        wntr.metrics.expected_demand(network) * 1000.0
    )

    # Align requested demand with the recorded simulation times and consumers.
    requested_demand = requested_demand.loc[
        delivered_demand.index,
        delivered_demand.columns,
    ]

    # Leave the service ratio undefined when requested demand is zero.
    service_ratio = delivered_demand.div(
        requested_demand.where(requested_demand > 0.0)
    )
    pipe_flowrate = (
        results.link["flowrate"][network.pipe_name_list] * 1000.0
    )

    # Convert simulated leakage from cubic meters per second to liters per second.
    leak_flowrate = results.node["leak_demand"] * 1000.0

    # Preserve simulation time in seconds as the first column of each CSV.
    tables = {
        "consumer_pressure_m.csv": pressure,
        "node_head_m.csv": hydraulic_head,
        "requested_demand_lps.csv": requested_demand,
        "delivered_demand_lps.csv": delivered_demand,
        "consumer_service_ratio.csv": service_ratio,
        "pipe_flowrate_lps.csv": pipe_flowrate,
        "leak_flowrate_lps.csv": leak_flowrate,
    }

    # Export pump operating data when the network contains pumps.
    pump_ids = network.pump_name_list

    if pump_ids:
        pump_flowrate = results.link["flowrate"][pump_ids] * 1000.0
        pump_head_gain = pump_flowrate.copy()

        # Calculate the head gain from inlet to outlet at each reporting time.
        for pump_id in pump_ids:
            pump = network.get_link(pump_id)
            pump_head_gain[pump_id] = (
                hydraulic_head[pump.end_node_name]
                - hydraulic_head[pump.start_node_name]
            )

        tables["pump_flowrate_lps.csv"] = pump_flowrate
        tables["pump_head_gain_m.csv"] = pump_head_gain

    # Export valve flow rates when the network contains valves.
    valve_ids = network.valve_name_list

    if valve_ids:
        tables["valve_flowrate_lps.csv"] = (
            results.link["flowrate"][valve_ids] * 1000.0
        )

    return tables

def save_results(
    network: wntr.network.WaterNetworkModel,
    results,
    config: dict,
    output_root: Path,
) -> Path:
    """Save hydraulic results and the configuration used for the run."""
    # Create a separate output directory for each simulation run.
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output_directory = output_root / run_id
    output_directory.mkdir(parents=True, exist_ok=False)

    tables = result_tables(network, results, config)

    for filename, table in tables.items():
        table.to_csv(
            output_directory / filename,
            index_label="time_seconds",
        )

    # Preserve the input configuration associated with these results.
    with (output_directory / "config.json").open(
        "w", encoding="utf-8"
    ) as config_file:
        json.dump(config, config_file, indent=2, ensure_ascii=False)

    return output_directory

def main() -> None:
    """Build the configured network and inspect hydraulic results."""
    project_directory = Path(__file__).resolve().parent
    config = load_config(project_directory / "config.json")

    network = build_network(config)

    results = run_simulation(network)

    output_directory = save_results(
        network=network,
        results=results,
        config=config,
        output_root=project_directory / "results",
    )

    print(f"Results saved to: {output_directory}\n")

    consumer_node_ids = get_consumer_node_ids(config)

    # Select pressures at consumption nodes, expressed in meters of water head.
    pressure = results.node["pressure"][consumer_node_ids]

    # Convert pipe flow rates from cubic meters per second to liters per second.
    flowrate = results.link["flowrate"][network.pipe_name_list] * 1000.0

    print("Consumer pressure (m) — first reporting times:")
    print(pressure.head().round(4))

    print("\nPipe flow rate (L/s) — first reporting times:")
    print(flowrate.head().round(4))

    # Convert delivered consumer demand to liters per second.
    delivered_demand = (
        results.node["demand"][consumer_node_ids] * 1000.0
    )

    print("\nDelivered consumer demand (L/s) — first reporting times:")
    print(delivered_demand.head().round(4))

    # Compute pipe head loss from endpoint hydraulic heads at the initial time.
    initial_head = results.node["head"].iloc[0]

    print("\nPipe head loss magnitude (m) — initial reporting time:")

    for pipe_name, pipe in network.pipes():
        head_difference = (
            initial_head[pipe.start_node_name]
            - initial_head[pipe.end_node_name]
        )

        print(f"  {pipe_name}: {abs(head_difference):.4f}")


if __name__ == "__main__":
    main()