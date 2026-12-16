"""Render the configured hydraulic network as a PNG or SVG diagram."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess


GROUP_COLORS = (
    ("#DBEAFE", "#1D4ED8"),
    ("#DCFCE7", "#15803D"),
    ("#FEF3C7", "#B45309"),
    ("#FAE8FF", "#A21CAF"),
    ("#FFE4E6", "#BE123C"),
    ("#CCFBF1", "#0F766E"),
)


def quote(value):
    """Escape a string for use as a quoted DOT value."""
    return json.dumps(str(value), ensure_ascii=False)


def attributes(**values):
    return ", ".join(f"{key}={quote(value)}" for key, value in values.items())


def build_diagram(network, config):
    """Describe the constructed topology without running the hydraulic solver."""
    physical = config["network"]
    timing = config["simulation"]
    hydraulics = config["hydraulics"]
    consumers = {
        item["id"]: item for item in physical["junctions"]["items"]
    }
    groups = sorted({item["group"] for item in consumers.values()})
    group_styles = {
        group: GROUP_COLORS[index % len(GROUP_COLORS)]
        for index, group in enumerate(groups)
    }
    valves = physical.get("valves", {})
    valves_by_id = {item["id"]: item for item in valves.get("items", [])}
    tank_config = physical.get("tank") or {}
    leak = physical.get("leak") or {}
    pump = physical.get("pump") or {}
    pump_ids = set(network.pump_name_list)
    valve_ids = set(network.valve_name_list)
    tank_ids = set(network.tank_name_list)
    reservoir_ids = set(network.reservoir_name_list)
    schedule = pump.get("schedule_by_block")
    settings = (
        f"{timing['duration_hours']:g} h simulation | "
        f"{timing['report_timestep_minutes']:g} min reporting | "
        f"{hydraulics['demand_model']} demand model"
    )
    threshold = config.get("evaluation", {}).get("service_pressure_threshold_m")
    if threshold is not None:
        settings += f" | Pressure service threshold: {threshold:g} m"
    footer = (
        "Gray: pipes    |    Blue: pump    |    Purple: valves    |    "
        "Dashed red: leakage\n"
        "Double arrows show bidirectional tank connections. "
        "Single arrows show configured link orientation."
    )
    lines = [
        "digraph WaterNetwork {",
        '  graph [rankdir=LR, bgcolor="#F8FAFC", pad=0.35, nodesep=0.55, '
        'ranksep=0.85, fontname="DejaVu Sans", dpi=160, labelloc=t, fontsize=16];',
        '  node [fontname="DejaVu Sans", fontsize=11, penwidth=1.4, margin="0.16,0.11"];',
        '  edge [fontname="DejaVu Sans", fontsize=10, arrowsize=0.7];',
        f"  label={quote('Water distribution experiment' + chr(10) + settings)};",
    ]

    for node_id, node in network.nodes():
        label = node_id
        shape, fill, color = "box", "#F1F5F9", "#64748B"
        if node_id in consumers:
            consumer = consumers[node_id]
            group = consumer["group"]
            label += f"\nConsumer group {group}"
            label += f"\nBase demand: {consumer['base_demand_lps']:g} L/s"
            label += f"\nElevation: {node.elevation:g} m"
            fill, color = group_styles[group]
        elif node_id in reservoir_ids:
            shape, fill, color = "box", "#CFFAFE", "#0E7490"
            label += f"\nReservoir | Head: {node.base_head:g} m"
        elif node_id in tank_ids:
            shape, fill, color = "cylinder", "#CCFBF1", "#0F766E"
            label += f"\nTank | Initial level: {node.init_level:g} m"
            label += f"\nRange: {node.min_level:g} to {node.max_level:g} m"
        else:
            label += "\nDistribution junction"
        style = "filled,rounded" if shape == "box" else "filled"
        props = attributes(label=label, shape=shape, style=style, fillcolor=fill, color=color)
        lines.append(f"  {quote(node_id)} [{props}];")

    for link_id, link in network.links():
        color = "#64748B"
        label = link_id
        if link_id in pump_ids:
            color = "#1D4ED8"
            if link_id == pump.get("id"):
                if schedule is not None:
                    commands = " / ".join("ON" if bit else "OFF" for bit in schedule)
                    label += f"\n{commands} ({timing['pump_decision_block_hours']:g} h blocks)"
                else:
                    label += "\nNo schedule configured"
        elif link_id in valve_ids:
            color = "#7E22CE"
            if link_id in valves_by_id:
                valve = valves_by_id[link_id]
                position = valve["position"]
                coefficient = valves["position_profiles"][valve["position_profile"]][position]
                label += f"\n{position} | K={coefficient:g}"
            label += f" | diameter {link.diameter:g} m"
        else:
            label += f"\n{link.length:g} m | diameter {link.diameter:g} m"
        # Show both directions on tank pipes without a check valve.
        connects_to_tank = (
            link.start_node_name in tank_ids
            or link.end_node_name in tank_ids
        )
        is_bidirectional_tank_pipe = (
            link_id in network.pipe_name_list
            and connects_to_tank
            and not link.check_valve
        )

        props = attributes(
            label=label,
            color=color,
            fontcolor=color,
            penwidth=1.7,
            dir="both" if is_bidirectional_tank_pipe else "forward",
        )
        lines.append(
            f"  {quote(link.start_node_name)} -> {quote(link.end_node_name)} [{props}];"
        )

    # Use a dedicated node identifier for the external leak destination.
    if leak:
        leak_target = "__diagram_leak__"
        while leak_target in network.node_name_list:
            leak_target += "_"
        leak_label = f"Leak to environment\n{leak['start_hour']:g} to {leak['end_hour']:g} h"
        props = attributes(label=leak_label, shape="note", style="filled", fillcolor="#FEE2E2", color="#B91C1C")
        lines.append(f"  {quote(leak_target)} [{props}];")
        lines.append(
            f"  {quote(leak['node_id'])} -> {quote(leak_target)} "
            '[style=dashed, color="#B91C1C", penwidth=1.5];'
        )

    lines.extend([f'  subgraph cluster_legend {{ label={quote(footer)}; color="#CBD5E1"; fontsize=10; "__diagram_legend_space__" [shape=point, width=0, style=invis]; }}', "}"])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    project_root = Path(__file__).resolve().parent
    parser.add_argument("--config", type=Path, default=project_root / "config.json")
    parser.add_argument("--output", type=Path, default=project_root / "results" / "network_configuration.png")
    args = parser.parse_args()

    image_format = args.output.suffix.lower().lstrip(".")
    if image_format not in {"png", "svg"}:
        parser.error("--output must end in .png or .svg.")

    dot = shutil.which("dot")
    if dot is None:
        parser.error("Graphviz executable 'dot' was not found. Install Graphviz in the project environment.")

    from network import build_network

    with args.config.open(encoding="utf-8") as config_file:
        config = json.load(config_file)

    diagram = build_diagram(build_network(config), config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            [dot, f"-T{image_format}", "-o", str(args.output)],
            input=diagram,
            text=True,
            encoding="utf-8",
            check=True,
        )
    except subprocess.CalledProcessError as error:
        parser.exit(1, f"Graphviz failed to render the network (exit code {error.returncode}).\n")

    print(f"Network diagram saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
