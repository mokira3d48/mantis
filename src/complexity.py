"""Count the additions and multiplications of the model for one picture.

    cleaning + backbone + neck + box head + classifier  <=  50 million

Run it with: python src/complexity.py --config configs/numpr.yaml

One "multiply-add" counts as two operations. Comparisons are not counted. The
classifier is counted for the largest possible number of characters. The
resizing is counted as a simple bilinear one, so a very large photo should
first be reduced by the camera or by the decoder.
"""

import argparse
import math

import torch
from loguru import logger

from config import load_config
from console import use_loguru
from model import POINT_STEPS, build_model, classifier_settings, fuse_model
from preprocess import circle_offsets, cleaning_size

LIMIT = 50_000_000
# Per pixel of the cleaning: resizing (8) and grey levels (5).
PREPARATION_PER_PIXEL = 13
# Per pixel of the model: two running sums, the mean and the comparison with it.
THRESHOLD_PER_PIXEL = 20
# Per pixel: the 3 x 3 Gaussian filter of the models saved without "denoise".
BLUR_PER_PIXEL = 10
# Per pixel and neighbour of the bilateral filter: a difference, the product of the
# two weights, the product with the pixel and two sums. The weights come from tables.
BILATERAL_PER_NEIGHBOUR = 5
# Per pixel of CLAHE: a count, then 6 products and 3 sums between four tables.
CLAHE_PER_PIXEL = 10
# Per tile of CLAHE: the 256 counts are clipped, shared and added up.
CLAHE_PER_TILE = 768
# Per pixel: the two products and the difference of the unsharp masking.
UNSHARP_PER_PIXEL = 3
# Per pixel of the model: two running sums, the mean, the spread and the division.
CONTRAST_PER_PIXEL = 20
# Per pixel of the model: the two slopes of the Sobel filter and their length.
EDGES_PER_PIXEL = 19
# Reading one value between four cells needs 4 multiplications and 3 additions.
SAMPLING_PER_VALUE = 7
# A box needs two sizes and two corrections, read in the cell of its centre.
BOX_VALUES = 4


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
    model.classify(model(torch.zeros(1, model.views, size, size))["features"], [boxes])
    return totals


def other_operations(config: dict) -> int:
    """Count the additions of the neck and the reading of the points."""
    size: int = config["data"]["preprocess"]["input_size"]
    width: int = config["model"]["neck_channels"]
    stages: int = len(config["model"]["blocks"])
    classifier: dict = classifier_settings(config["model"])
    # The first stage halves the size which the first layer gives.
    side: int = size // config["model"].get("stem_stride", 2) // 2
    # The neck adds one view at every stage but the last one.
    additions: int = sum(width * (side // 2**level) ** 2 for level in range(stages - 1))
    points: int = len(POINT_STEPS) ** 2 * width * config["model"]["max_detections"]

    if len(config["data"]["preprocess"].get("channels", ["ink"])) > 1:
        # The maps of the other views are added to those of the first one.
        additions += config["model"]["channels"][0] * (size // config["model"].get("stem_stride", 2)) ** 2
    if classifier["leak"] > 0:
        # A silent neuron of the classifier multiplies its number by the leak.
        additions += classifier["hidden"] * config["model"]["max_detections"]
    return additions + points * SAMPLING_PER_VALUE


def box_operations(config: dict) -> int:
    """Count the sizes and corrections, read only at the cells of the characters."""
    model: dict = config["model"]

    return 2 * BOX_VALUES * model["neck_channels"] * model["max_detections"]


def noise_operations(steps: dict | None) -> int:
    """Count the operations per pixel of the noise removal (see "preprocess.py")."""
    taps: int = 0
    neighbours: int = 0

    if not steps:
        return BLUR_PER_PIXEL
    taps = 2 * math.ceil(3 * steps["sigma_blur"]) + 1
    neighbours = len(circle_offsets(max(steps["diameter"] // 2, 1)))
    # The bilateral filter ends with one division. The Gaussian filter needs "taps"
    # products and "taps - 1" sums, for the rows and then for the columns.
    return BILATERAL_PER_NEIGHBOUR * neighbours + 1 + 2 * (2 * taps - 1) + UNSHARP_PER_PIXEL


def cleaning_operations(settings: dict) -> int:
    """Count the operations of the cleaning, and of the reduction which follows it."""
    size: int = cleaning_size(settings)
    reduction: int = size * size if settings.get("detail", 1) > 1 else 0
    contrast: dict = settings.get("clahe")
    total: int = (PREPARATION_PER_PIXEL + noise_operations(settings.get("denoise"))) * size * size

    total += THRESHOLD_PER_PIXEL * settings["input_size"] ** 2
    if contrast:
        total += CLAHE_PER_PIXEL * size * size + CLAHE_PER_TILE * contrast["tiles"] ** 2
    return total + reduction


def view_operations(settings: dict) -> int:
    """Count the operations of the views which are added to the ink."""
    pixels: int = settings["input_size"] ** 2
    names: set = set(settings.get("channels", ["ink"]))
    total: int = 0

    if names - {"ink"}:
        # The grey picture is reduced, then its local contrast is computed.
        total = cleaning_size(settings) ** 2 + CONTRAST_PER_PIXEL * pixels
    if "edges" in names:
        total += EDGES_PER_PIXEL * pixels
    return total


def count_operations(config: dict) -> dict:
    """Give the operations of each part and their total, for one picture."""
    report: dict = {"cleaning": cleaning_operations(config["data"]["preprocess"]),
                    "views": view_operations(config["data"]["preprocess"])}

    report.update({name: 2 * macs for name, macs in count_network(config).items()})
    report["box_head"] += box_operations(config)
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
