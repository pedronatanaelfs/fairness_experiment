import json
from pathlib import Path


def load_config(config_path: Path) -> dict:
    """Load experiment settings from a JSON file."""
    with config_path.open("r", encoding="utf-8") as config_file:
        return json.load(config_file)


def main() -> None:
    """Load and display the experiment configuration."""
    project_directory = Path(__file__).resolve().parent
    config_path = project_directory / "config.json"

    config = load_config(config_path)

    experiment = config["experiment"]
    simulation = config["simulation"]

    print(f"Experiment: {experiment['name']}")
    print(f"Description: {experiment['description']}")
    print()

    print("Simulation settings:")

    for parameter, value in simulation.items():
        if parameter.startswith("_"):
            continue

        print(f"  {parameter}: {value}")


if __name__ == "__main__":
    main()