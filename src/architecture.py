"""Show every layer of the model, with the sizes that it receives and gives.

    python src/architecture.py --config configs/numpr.yaml

    picture of the data --> forward (where?) --> classify (which ones?)
    its true boxes -------------------------------^
                            \\______ one single table by torchinfo ______/

torchinfo receives the picture and its boxes as "input_data", so every size in
the table is a real one. torchinfo only follows the "forward" method of a module, but the characters are
named by "classify". "MantisDetector" chains the two, so that no layer is missing.
Steps which are not layers (enlarging and adding in the neck, reading nine
points in each box) have no line in the table.
"""

import argparse
from pathlib import Path

import torch
from loguru import logger
from torch import nn
from torchinfo import summary

from config import load_config
from console import use_loguru
from dataset import CharDataset, split_test_set
from hardware import device_of
from model import CharNet, build_model

COLUMNS = ("input_size", "output_size", "num_params", "kernel_size")
# Deep enough to reach the last layer inside the last block.
DEPTH = 10


class MantisDetector(nn.Module):
    """Chain the two steps of the detector, so that torchinfo sees all of it."""

    def __init__(self, char_net: CharNet) -> None:
        """Keep the detector."""
        super().__init__()
        self.char_net = char_net

    def forward(self, images: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
        """Study one picture, then name the characters of its boxes."""
        features: torch.Tensor = self.char_net(images)["features"]

        return self.char_net.classify(features, [boxes])


def real_sample(dataset: CharDataset) -> dict:
    """Give the first picture of the dataset which holds a character."""
    place: int = next((index for index, label in enumerate(dataset.labels) if len(label)), 0)

    return dataset[place]


def describe_model(model: CharNet, sample: dict) -> str:
    """Give the table of all the layers of the model, for one picture of the data.

    "sample" is one element of a "CharDataset". torchinfo receives its views and
    its true boxes as "input_data". The model is not changed: torchinfo runs it
    in evaluation mode, and then gives it back its former mode.
    """
    whole: MantisDetector = MantisDetector(model)
    data: list = [sample["image"][None], sample["boxes"]]
    table: str = ""

    # The new wrapper takes the mode of the model, so that this mode comes back.
    whole.train(model.training)
    table = str(summary(
        whole, input_data=data, depth=DEPTH, col_names=COLUMNS,
        col_width=18, row_settings=("var_names",), device=device_of(model), verbose=0,
    ))
    return (f"The table is measured on the picture {Path(sample['path']).name}, "
            f"which holds {len(sample['boxes'])} characters.\n{table}")


def main() -> None:
    """Print the architecture of the model described by a settings file."""
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    arguments: argparse.Namespace = argparse.Namespace()
    config: dict = {}
    sample: dict = {}

    parser.add_argument("--config", default="configs/numpr.yaml", help="The settings file.")
    arguments = parser.parse_args()
    config = load_config(arguments.config)
    sample = real_sample(CharDataset(split_test_set(config["data"])[1], config, False))
    logger.info(f"The layers of the model follow.\n{describe_model(build_model(config), sample)}")


if __name__ == "__main__":
    use_loguru()
    main()
