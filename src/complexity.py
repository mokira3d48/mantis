"""Count the additions and multiplications of the model for one picture.

    cleaning + backbone + neck + box head + classifier  <=  50 million

Run it with: python src/complexity.py --config configs/numpr.yaml

One "multiply-add" counts as two operations. Comparisons are not counted. The
classifier is counted for the largest possible number of characters. The
resizing is counted as a simple bilinear one, so a very large photo should
first be reduced by the camera or by the decoder.
"""

import argparse

import torch
from loguru import logger

from config import load_config
from console import use_loguru
from model import POINT_STEPS, build_model, fuse_model

LIMIT = 50_000_000
# Per pixel: resizing (8), grey levels (5), blur (10) and threshold (20).
PREPARATION_PER_PIXEL = 43
# Reading one value between four cells needs 4 multiplications and 3 additions.
SAMPLING_PER_VALUE = 7


def layer_macs(layer: torch.nn.Module, output: torch.Tensor) -> int:
    """Count the multiply-adds of one convolution or linear layer."""
    if isinstance(layer, torch.nn.Conv2d):
        return (output.numel() * layer.in_channels // layer.groups
                * layer.kernel_size[0] * layer.kernel_size[1])
    return output.numel() * layer.in_features


def watch_layers(model: torch.nn.Module, totals: dict) -> None:
    """Add to "totals" the cost of each layer when the model runs."""
    name: str = ""
    layer: torch.nn.Module = model
    part: str = ""

    for name, layer in model.named_modules():
        if isinstance(layer, (torch.nn.Conv2d, torch.nn.Linear)):
            part = name.split(".")[0]
            layer.register_forward_hook(
                lambda module, _, output, part=part:
                totals.update({part: totals.get(part, 0) + layer_macs(module, output)})
            )


@torch.no_grad()
def count_network(config: dict) -> dict:
    """Run the fused model once and give the multiply-adds of each part."""
    size: int = config["data"]["preprocess"]["input_size"]
    characters: int = config["model"]["max_detections"]
    model: torch.nn.Module = fuse_model(build_model(config))
    totals: dict = {}
    boxes: torch.Tensor = torch.tensor([[8.0, 8.0, 40.0, 40.0]]).repeat(characters, 1)

    watch_layers(model, totals)
    model.classify(model(torch.zeros(1, 1, size, size))["features"], [boxes])
    return totals


def other_operations(config: dict) -> int:
    """Count the additions of the neck and the reading of the points."""
    size: int = config["data"]["preprocess"]["input_size"]
    width: int = config["model"]["neck_channels"]
    stages: int = len(config["model"]["blocks"])
    # The neck adds one view at every stage but the last one, from 1/4 of the size.
    additions: int = sum(width * (size // 4 // 2**level) ** 2 for level in range(stages - 1))
    points: int = len(POINT_STEPS) ** 2 * width * config["model"]["max_detections"]

    return additions + points * SAMPLING_PER_VALUE


def count_operations(config: dict) -> dict:
    """Give the operations of each part and their total, for one picture."""
    size: int = config["data"]["preprocess"]["input_size"]
    report: dict = {"cleaning": PREPARATION_PER_PIXEL * size * size}

    report.update({name: 2 * macs for name, macs in count_network(config).items()})
    report["additions and point reading"] = other_operations(config)
    report["total"] = sum(report.values())
    return report


def count_parameters(config: dict) -> int:
    """Give the number of values that the model learns."""
    return sum(value.numel() for value in build_model(config).parameters())


def main() -> None:
    """Show the cost of the model described by a settings file."""
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    arguments: argparse.Namespace = argparse.Namespace()
    config: dict = {}
    lines: list = []

    parser.add_argument("--config", default="configs/numpr.yaml")
    arguments = parser.parse_args()
    config = load_config(arguments.config)
    lines = [f"The part '{name}' needs {value / 1e6:.2f} million operations."
             for name, value in count_operations(config).items()]
    lines.append(f"The model learns {count_parameters(config)} parameters.")
    logger.info("The cost of the model for one picture follows.\n" + "\n".join(lines))


if __name__ == "__main__":
    use_loguru()
    main()
