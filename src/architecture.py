"""Show every layer of the model, with the sizes that it receives and gives.

    python src/architecture.py --config configs/numpr.yaml

    picture --> forward (where are the characters?) --> classify (which ones?)
                \\________________ one single table by torchinfo ______________/

torchinfo only follows the "forward" method of a module, but the characters are
named by "classify". "WholeDetector" chains the two, so that no layer is missing.
Steps which are not layers (enlarging and adding in the neck, reading nine
points in each box) have no line in the table.
"""

import argparse

import torch
from loguru import logger
from torch import nn
from torchinfo import summary

from config import load_config
from console import use_loguru
from model import CharNet, build_model

COLUMNS = ("input_size", "output_size", "num_params", "kernel_size")
# Deep enough to reach the last layer inside the last block.
DEPTH = 10


class WholeDetector(nn.Module):
    """Chain the two steps of the detector, so that torchinfo sees all of it."""

    def __init__(self, char_net: CharNet, characters: int) -> None:
        """Keep the detector and the number of boxes that it will name."""
        super().__init__()
        self.char_net = char_net
        self.characters = characters

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Study one picture, then name as many boxes as the settings allow.

        The boxes are made up, because only the shapes matter for the table.
        """
        features: torch.Tensor = self.char_net(images)["features"]
        box: torch.Tensor = images.new_tensor([[8.0, 8.0, 40.0, 40.0]])

        return self.char_net.classify(features, [box.repeat(self.characters, 1)])


def describe_model(model: CharNet, config: dict) -> str:
    """Give the table of all the layers of the model, for one picture.

    The model is not changed: torchinfo runs it in evaluation mode, on an empty
    picture, and then gives it back its former mode.
    """
    size: int = config["data"]["preprocess"]["input_size"]
    whole: WholeDetector = WholeDetector(model, config["model"]["max_detections"])

    # The new wrapper takes the mode of the model, so that this mode comes back.
    whole.train(model.training)
    return str(summary(
        whole, input_data=torch.zeros(1, 1, size, size), depth=DEPTH, col_names=COLUMNS,
        col_width=18, row_settings=("var_names",), device="cpu", verbose=0,
    ))


def main() -> None:
    """Print the architecture of the model described by a settings file."""
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    arguments: argparse.Namespace = argparse.Namespace()
    config: dict = {}

    parser.add_argument("--config", default="configs/numpr.yaml", help="The settings file.")
    arguments = parser.parse_args()
    config = load_config(arguments.config)
    logger.info(f"The layers of the model follow.\n{describe_model(build_model(config), config)}")


if __name__ == "__main__":
    use_loguru()
    main()
