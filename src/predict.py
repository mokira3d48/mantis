"""Read the characters of pictures with the saved model, as in real use.

    python src/predict.py --config configs/numpr.yaml photo.jpg other.png

    photo --> resized --> cleaned, with margins --> model --> boxes on the photo
                                                    ^
                     a nearly square photo is also read widened (see "reading.py")

The settings file only gives the section "eval" and the output folder. All the
rest comes from the saved model, so no dataset is needed. The pictures are
prepared exactly as in the validation and the final test. The training adds its
random changes before these steps, and only the training does.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from loguru import logger
from PIL import Image

from checkpoint import load_file, load_model
from config import read_yaml
from console import use_loguru
from decode import detect
from hardware import as_input, choose_device
from plots import draw_found
from preprocess import (fit_picture, frame_of, load_picture, move_boxes,
                        prepare_picture)
from reading import surer_reading
from speed import Stopwatch


def parse_arguments(words: list | None = None) -> argparse.Namespace:
    """Read the options given on the command line."""
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description="Read characters.")

    parser.add_argument("pictures", nargs="+", help="The pictures to read.")
    parser.add_argument("-c", "--config", default="configs/numpr.yaml", help="The settings file.")
    parser.add_argument("--weights", help="The saved model (best.pt by default).")
    return parser.parse_args(words)


def load_reader(settings: dict, weights: Path) -> tuple:
    """Load a saved model, with the cleaning of the pictures it was trained with.

    "settings" is the content of the settings file. The model is placed on the
    device named by its "train.device".
    """
    saved: dict = load_file(weights)["config"]
    device: torch.device = choose_device(settings["train"].get("device", "auto"))
    model: torch.nn.Module
    config: dict

    model, config = load_model(weights, {**saved, "eval": settings["eval"],
                                         "output": settings["output"]})
    return model.to(device), config


@torch.no_grad()
def read_characters(model: torch.nn.Module, path: str, config: dict) -> dict:
    """Give what is found in one picture file.

    The result holds "boxes" in pixels of the picture, "scores" and "names",
    from the left to the right. Only the sure characters are kept.
    """
    settings: dict = config["data"]["preprocess"]
    image: Image.Image = fit_picture(load_picture(path, settings), settings)
    views: torch.Tensor = as_input(prepare_picture(image, settings), model)
    frame: np.ndarray = frame_of(image.size[::-1], settings)
    first: dict = detect(model, model(views), config)[0]
    found: dict = surer_reading(model, path, first, frame, config, Stopwatch())
    width, height = Image.open(path).size
    sure: np.ndarray = np.flatnonzero(found["scores"] >= config["eval"]["score_threshold"])
    order: np.ndarray = sure[np.argsort(found["boxes"][sure, 0])]

    return {
        "boxes": move_boxes(found["boxes"][order], frame, np.array([0, 0, width, height])),
        "scores": found["scores"][order],
        "names": [config["data"]["class_names"][label] for label in found["labels"][order]],
    }


def main() -> None:
    """Read each picture of the command line, tell its characters and draw them."""
    arguments: argparse.Namespace = parse_arguments()
    settings: dict = read_yaml(Path(arguments.config))
    folder: Path = Path(settings["output"]["folder"])
    model, config = load_reader(settings, Path(arguments.weights or folder / "best.pt"))
    path: str = ""
    found: dict = {}

    torch.set_num_threads(settings["train"]["threads"])
    for path in arguments.pictures:
        found = read_characters(model, path, config)
        draw_found(path, found, folder / "predictions" / f"{Path(path).stem}.png")
        logger.info(f"In {path}, the model finds {len(found['names'])} characters. From the "
                    f"left to the right, they are: {' '.join(found['names'])}")
    logger.info(f"The pictures with their boxes are in {folder / 'predictions'}.")


if __name__ == "__main__":
    use_loguru()
    main()
