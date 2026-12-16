import wntr
from wntr.network.base import LinkStatus
from wntr.network.controls import Control, ControlAction, SimTimeCondition


def build_network(config: dict) -> wntr.network.WaterNetworkModel:
    """Build a water network model from the experiment configuration."""
    simulation = config["simulation"]
    physical_network = config["network"]

    network = wntr.network.WaterNetworkModel()

    # Convert simulation time settings to seconds.
    network.options.time.duration = (
        simulation["duration_hours"] * 3600
    )
    network.options.time.hydraulic_timestep = (
        simulation["hydraulic_timestep_minutes"] * 60
    )
    network.options.time.report_timestep = (
        simulation["report_timestep_minutes"] * 60
    )
    network.options.time.pattern_timestep = (
        simulation["demand_pattern_timestep_minutes"] * 60
    )

    hydraulics = config["hydraulics"]

    # Configure the equation used for distributed pipe head losses.
    network.options.hydraulic.headloss = hydraulics["headloss_model"]

    # Configure how delivered demand responds to pressure.
    network.options.hydraulic.demand_model = hydraulics["demand_model"]

    # Configure the pressure thresholds and pressure-demand relationship.
    network.options.hydraulic.minimum_pressure = (
        hydraulics["minimum_pressure_m"]
    )
    network.options.hydraulic.required_pressure = (
        hydraulics["required_pressure_m"]
    )
    network.options.hydraulic.pressure_exponent = (
        hydraulics["pressure_exponent"]
    )

    # Create the water source with a prescribed hydraulic head.
    reservoir = physical_network["reservoir"]

    network.add_reservoir(
        name=reservoir["id"],
        base_head=reservoir["head_m"],
    )

    # Register demand multipliers before assigning the pattern to consumers.
    demand_pattern = physical_network["demand_pattern"]

    network.add_pattern(
        name=demand_pattern["id"],
        pattern=demand_pattern["multipliers"],
    )

    # Create consumption nodes and assign their demand pattern.
    for junction in physical_network["junctions"]["items"]:
        network.add_junction(
            name=junction["id"],
            base_demand=junction["base_demand_lps"] / 1000.0,
            demand_pattern=demand_pattern["id"],
            elevation=junction["elevation_m"],
        )

    # Add a pump and a shared supply junction when configured.
    pump_config = physical_network.get("pump")
    supply_node_id = reservoir["id"]

    if pump_config is not None:
        supply_node_id = "SUPPLY"
        network.add_junction(supply_node_id, base_demand=0.0)

        # Convert pump curve flow rates to cubic meters per second.
        curve_points = [
            (flow_lps / 1000.0, head_gain_m)
            for flow_lps, head_gain_m in pump_config["head_curve_points_lps_m"]
        ]
        curve_id = f"{pump_config['id']}_HEAD_CURVE"
        network.add_curve(curve_id, "HEAD", curve_points)

        # Validate that the pump commands cover the simulation period.
        schedule = pump_config.get("schedule_by_block")
        block_seconds = round(simulation["pump_decision_block_hours"] * 3600)
        initial_pump_status = "OPEN"

        if schedule is not None:
            if (
                not schedule
                or block_seconds <= 0
                or len(schedule) * block_seconds != network.options.time.duration
                or any(command not in (0, 1) for command in schedule)
            ):
                raise ValueError(
                    "Provide one binary pump command for each simulation block."
                )

            initial_pump_status = "OPEN" if schedule[0] == 1 else "CLOSED"

        network.add_pump(
            name=pump_config["id"],
            start_node_name=reservoir["id"],
            end_node_name=supply_node_id,
            pump_type="HEAD",
            pump_parameter=curve_id,
            initial_status=initial_pump_status,
        )

        # Apply a timed control whenever the pump command changes.
        if schedule is not None:
            pump = network.get_link(pump_config["id"])

            for block_index in range(1, len(schedule)):
                command = schedule[block_index]

                if command == schedule[block_index - 1]:
                    continue

                switch_time = block_index * block_seconds
                status = LinkStatus.Open if command == 1 else LinkStatus.Closed

                condition = SimTimeCondition(network, None, switch_time)
                action = ControlAction(pump, "status", status)
                control = Control(condition, action)

                network.add_control(
                    f"{pump_config['id']}_block_{block_index}",
                    control,
                )

    # Create distribution nodes with no consumer demand.
    for junction in physical_network.get("distribution_junctions", []):
        network.add_junction(
            name=junction["id"],
            base_demand=0.0,
            elevation=junction["elevation_m"],
        )

    # Create pipes after all their endpoint nodes have been added.
    for pipe in physical_network["pipes"]["items"]:
        # Route pipes fed directly by the reservoir through the pump outlet.
        start_node_id = pipe["start_node"]

        if start_node_id == reservoir["id"]:
            start_node_id = supply_node_id

        network.add_pipe(
            name=pipe["id"],
            start_node_name=start_node_id,
            end_node_name=pipe["end_node"],
            length=pipe["length_m"],
            diameter=pipe["diameter_m"],
            roughness=pipe["roughness_hw"],
            minor_loss=0.0,
            initial_status="OPEN",
        )

    # Add the storage tank and connect it to the pump outlet.
    tank_config = physical_network.get("tank")

    if tank_config is not None:
        if pump_config is None:
            raise ValueError("The configured tank requires a pump outlet.")

        tank_id = tank_config["id"]

        network.add_tank(
            name=tank_id,
            elevation=tank_config["elevation_m"],
            init_level=tank_config["initial_level_m"],
            min_level=tank_config["minimum_level_m"],
            max_level=tank_config["maximum_level_m"],
            diameter=tank_config["diameter_m"],
        )

        # Allow the tank to fill from the network and discharge back into it.
        connection = tank_config["connection_pipe"]

        network.add_pipe(
            name=connection["id"],
            start_node_name=supply_node_id,
            end_node_name=tank_id,
            length=connection["length_m"],
            diameter=connection["diameter_m"],
            roughness=connection["roughness_hw"],
            initial_status="OPEN",
            check_valve=False,
        )

    # Build throttling valves from the configured network topology.
    valve_config = physical_network.get("valves", {})
    position_profiles = valve_config.get("position_profiles", {})

    for valve in valve_config.get("items", []):
        valve_id = valve["id"]
        profile_name = valve["position_profile"]
        position = valve["position"]

        if profile_name not in position_profiles:
            raise ValueError(
                f"Unknown position profile {profile_name!r} for valve {valve_id!r}."
            )

        profile = position_profiles[profile_name]

        if position not in profile:
            raise ValueError(
                f"Unknown position {position!r} for valve {valve_id!r}. "
                f"Available positions: {', '.join(profile)}."
            )

        # For TCVs, WNTRSimulator applies the loss coefficient through
        # the valve setting while the valve remains ACTIVE.
        network.add_valve(
            name=valve_id,
            start_node_name=valve["start_node"],
            end_node_name=valve["end_node"],
            diameter=valve["diameter_m"],
            valve_type="TCV",
            initial_setting=profile[position],
            initial_status="ACTIVE",
        )

    # Register the configured leak after creating the network nodes.
    leak = physical_network.get("leak")

    if leak is not None:
        leak_node = network.get_node(leak["node_id"])

        # Convert elapsed simulation hours to seconds for WNTR controls.
        leak_node.add_leak(
            network,
            area=leak["area_m2"],
            discharge_coeff=leak["discharge_coefficient"],
            start_time=round(leak["start_hour"] * 3600),
            end_time=round(leak["end_hour"] * 3600),
        )

    return network