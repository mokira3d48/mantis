"""Read a picture a second time when it may have been squashed.

Most NumPR training pictures were squashed into squares before we received them,
and such pictures may also arrive in use. The model draws boxes of a natural
shape even around squashed characters, so the boxes do not betray them. But the
model is less sure of what it reads. So:

    square picture --+--> reading as it is --------------+--> keep the reading of
                     |                                   |    which the model is
                     +--> reading of a widened picture --+    the surer

Other pictures are read only once. The validation, the final test and the final
machine all use these steps, and none of them needs to know the true boxes.
"""

import numpy as np
import torch
from PIL import Image

from decode import detect
from preprocess import (cleaning_size, frame_of, move_boxes, prepare_picture,
                        read_grey)
from speed import Stopwatch


def may_be_squashed(path: str, limit: float) -> bool:
    """Tell whether a picture is square enough to have been squashed.

    The long side must be at most "limit" times the short side. Only the head of
    the file is read.
    """
    width: int = 0
    height: int = 0

    with Image.open(path) as image:
        width, height = image.size
    return max(width, height) <= limit * min(width, height)


def sureness(found: dict, threshold: float) -> float:
    """Add up the scores of the boxes of which the model is sure.

    A reading with more boxes, or with surer ones, gets a larger number.
    """
    scores: np.ndarray = found["scores"]

    return float(scores[scores >= threshold].sum())


def read_widened(model: torch.nn.Module, path: str, config: dict, clock: Stopwatch) -> tuple:
    """Read one picture after widening it; give what was found, and its frame.

    The frame tells where the widened picture was in the square (see "frame_of").
    """
    settings: dict = config["data"]["preprocess"]
    widen: float = config["eval"]["restore"]["widen"]
    image: Image.Image = clock.measure("prepare", read_grey, path, cleaning_size(settings), widen)
    views: np.ndarray = clock.measure("prepare", prepare_picture, image, settings)
    outputs: dict = clock.measure("model", model, torch.from_numpy(views)[None])
    found: list = clock.measure("decode", detect, model, outputs, config, clock)

    return found[0], frame_of(image.size[::-1], settings)


@torch.no_grad()
def surer_reading(model: torch.nn.Module, path: str, first: dict, frame: np.ndarray,
                  config: dict, clock: Stopwatch) -> dict:
    """Give the first reading, or the widened one when the model is surer of it.

    "first" is what was found in the picture as it is, and "frame" tells where
    that picture was in the square. The boxes of the result are always in this
    first square, so nothing else needs to know that a picture was widened.
    """
    restore: dict | None = config["eval"].get("restore")
    threshold: float = config["eval"]["score_threshold"]
    second: dict = {}
    wide: np.ndarray = np.empty(0)

    if not restore or not may_be_squashed(path, restore["square"]):
        return first
    second, wide = read_widened(model, path, config, clock)
    if sureness(second, threshold) <= sureness(first, threshold):
        return first
    return {**second, "boxes": move_boxes(second["boxes"], wide, frame)}
