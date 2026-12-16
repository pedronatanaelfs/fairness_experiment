from collections.abc import Iterator
from itertools import product
from math import prod


# Larger decision spaces require an explicit request to enumerate exhaustively.
MAX_EXHAUSTIVE_DECISIONS = 4096


def pump_block_count(config: dict) -> int:
    """Return the number of pump scheduling blocks in the simulation period."""
    simulation = config["simulation"]
    duration_seconds = simulation["duration_hours"] * 3600
    block_seconds = round(simulation["pump_decision_block_hours"] * 3600)

    # Each pump command applies to one complete scheduling block.
    if duration_seconds <= 0 or block_seconds <= 0 or duration_seconds % block_seconds:
        raise ValueError("Simulation duration must cover a whole number of pump blocks.")

    return int(duration_seconds // block_seconds)


def valve_options(config: dict) -> dict[str, tuple[str, ...]]:
    """Return the positions each valve may take, in profile order."""
    valve_config = config["network"].get("valves", {})
    profiles = valve_config.get("position_profiles", {})
    options_by_valve = {}

    for valve in valve_config.get("items", []):
        valve_id = valve["id"]
        profile_name = valve["position_profile"]
        positions = tuple(profiles[profile_name])

        if not positions or valve_id in options_by_valve:
            raise ValueError(f"Valve {valve_id!r} must have a unique ID and a nonempty profile.")

        # A fixed valve keeps its configured position in every decision.
        if not valve.get("decision_variable", True):
            if valve["position"] not in positions:
                raise ValueError(f"Fixed valve {valve_id!r} uses an unknown position.")

            positions = (valve["position"],)

        options_by_valve[valve_id] = positions

    return options_by_valve


def count_decisions(config: dict) -> int:
    """Return the number of distinct pump schedule and valve position combinations."""
    valve_combinations = prod(len(positions) for positions in valve_options(config).values())
    return 2 ** pump_block_count(config) * valve_combinations


def enumerate_decisions(config: dict) -> Iterator[dict]:
    """Yield each pump schedule and valve position combination once."""
    number_of_blocks = pump_block_count(config)
    options_by_valve = valve_options(config)

    # Combine the pump commands with one position per valve.
    for pump_schedule in product((0, 1), repeat=number_of_blocks):
        for valve_positions in product(*options_by_valve.values()):
            yield {
                "pump_schedule_by_block": list(pump_schedule),
                "valve_positions": dict(zip(options_by_valve, valve_positions, strict=True)),
            }
