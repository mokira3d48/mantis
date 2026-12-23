"""Read a picture a second time when it may have been squashed.

Most NumPR training pictures were squashed into squares before we received them,
and such pictures may also arrive in use. The model draws boxes of a natural
shape even around squashed characters, so the boxes do not betray them. But the
model is less sure of what it reads. So:

    nearly square --+--> reading as it is ----------------+--> keep the reading of
                    |                                     |    which the model is
                    +--> reading of the widened picture --+    the surer

Other pictures are read only once. The validation, the final test and the final
machine all use these steps, and none of them needs to know the true boxes. The
training knows them, so it computes the widening of each picture and reads it
once (see "dataset.py"). "data.preprocess.widen" sets the widening of the second
reading, and it is saved with the model.
"""

import numpy as np
import torch
from PIL import Image

from decode import detect
from hardware import as_input
from preprocess import (WIDENING, fit_picture, frame_of, load_picture, move_boxes,
                        prepare_picture)
from speed import Stopwatch


def sureness(found: dict, threshold: float) -> float:
    """Add up the scores of the boxes of which the model is sure.

    A reading with more boxes, or with surer ones, gets a larger number.
    """
    scores: np.ndarray = found["scores"]

    return float(scores[scores >= threshold].sum())


def read_widened(model: torch.nn.Module, path: str, config: dict, clock: Stopwatch) -> tuple:
    """Read one picture in its second shape; give what was found, and its frame.

    The frame tells where the widened picture was in the square (see "frame_of").
    """
    settings: dict = config["data"]["preprocess"]
    widen: float = settings.get("widen", WIDENING)
    loaded: Image.Image = clock.measure("prepare", load_picture, path, settings)
    image: Image.Image = clock.measure("prepare", fit_picture, loaded, settings, widen)
    views: np.ndarray = clock.measure("prepare", prepare_picture, image, settings)
    outputs: dict = clock.measure("model", model, as_input(views, model))
    found: list = clock.measure("decode", detect, model, outputs, config, clock)

    return found[0], frame_of(image.size[::-1], settings)


@torch.no_grad()
def surer_reading(model: torch.nn.Module, path: str, first: dict, frame: np.ndarray,
                  config: dict, clock: Stopwatch) -> dict:
    """Give the first reading, or the widened one when the model is surer of it.

    "first" is what was found in the picture as it is, and "frame" tells where
    that picture was in the square. Only a nearly square picture fills the whole
    square, so the frame tells whether there is a second shape. The boxes of the
    result are always in the first frame, so nothing else needs to know that a
    picture was widened.
    """
    settings: dict = config["data"]["preprocess"]
    threshold: float = config["eval"]["score_threshold"]
    second: dict = {}
    wide: np.ndarray = np.empty(0)

    if settings.get("widen", WIDENING) == 1 or min(frame[2:]) < settings["input_size"]:
        return first
    second, wide = read_widened(model, path, config, clock)
    if sureness(second, threshold) <= sureness(first, threshold):
        return first
    return {**second, "boxes": move_boxes(second["boxes"], wide, frame)}
