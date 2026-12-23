"""Change the training pictures, so the model meets many situations.

    one picture --> turn, stretch, shrink, move --> light, noise --> new lesson
    its boxes  ----- follow the same movement -------------------->  new boxes

A movement is written as a 3 x 3 matrix which sends a point of the source
picture to a point of the square seen by the model.
"""

import math

import numpy as np
from PIL import Image


# A squashed picture is widened at most this many times.
WIDEST = 5.0


def widening(label: np.ndarray, width: int, height: int, shape: float | None) -> float:
    """Tell how many times a training picture must be widened.

    Most NumPR training pictures were squashed into squares, so their characters
    are very narrow. The boxes of a picture tell how narrow they are:

        squashed                    widened 2.5 times
        +----------+                +-------------------------+
        | || || || |     --->       |  [ ]     [ ]     [ ]    |
        +----------+                +-------------------------+
        width / height = 0.26       width / height = 0.65

    "label" has one line per character: class, left, top, right and bottom, with
    values between 0 and 1. "width" and "height" are those of the picture file.
    "shape" is the wanted width / height of a character, and null changes nothing.
    A picture is never made narrower.
    """
    ratios: np.ndarray = np.empty(0)

    if not shape or len(label) == 0:
        return 1.0
    ratios = (label[:, 3] - label[:, 1]) * width
    ratios = ratios / np.maximum((label[:, 4] - label[:, 2]) * height, 1e-6)
    return float(np.clip(shape / max(float(np.median(ratios)), 1e-6), 1.0, WIDEST))


def linear_part(rng: np.random.Generator, settings: dict, fit: tuple) -> np.ndarray:
    """Draw a random turn, shear, stretch and zoom as a 2 x 2 matrix.

    "fit" holds the width and height of the source and the side of the square.
    """
    width, height, size = fit
    stretch: float = math.exp(rng.uniform(*np.log(settings["stretch"])))
    scale: float = size / max(width * stretch, height) * rng.uniform(*settings["scale"])
    angle: float = math.radians(rng.uniform(-settings["rotation"], settings["rotation"]))
    shear: float = math.tan(math.radians(rng.uniform(-settings["shear"], settings["shear"])))
    turn: np.ndarray = np.array(
        [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
    )

    return turn @ np.array([[1.0, shear], [0.0, 1.0]]) @ np.diag([scale * stretch, scale])


def random_matrix(rng: np.random.Generator, settings: dict, width: int, height: int) -> np.ndarray:
    """Draw a full random movement, including the position in the square.

    A small picture stays entirely inside the square. A large picture covers
    the square, and a random part of it is cut off.
    """
    size: int = settings["size"]
    linear: np.ndarray = linear_part(rng, settings, (width, height, size))
    source_centre: np.ndarray = np.array([width / 2, height / 2])
    extent: np.ndarray = np.abs(linear) @ source_centre
    low: np.ndarray = np.minimum(extent, size - extent)
    high: np.ndarray = np.maximum(extent, size - extent)
    matrix: np.ndarray = np.eye(3)

    matrix[:2, :2] = linear
    matrix[:2, 2] = rng.uniform(low, high) - linear @ source_centre
    return matrix


def warp_image(image: Image.Image, matrix: np.ndarray, size: int, fill: int) -> np.ndarray:
    """Move a grey picture into a square and give values between 0 and 1."""
    # Pillow asks for the movement in the opposite direction, hence the inverse.
    inverse: np.ndarray = np.linalg.inv(matrix)
    moved: Image.Image = image.transform(
        (size, size),
        Image.AFFINE,
        data=tuple(inverse[:2].ravel()),
        resample=Image.BILINEAR,
        fillcolor=fill,
    )

    return np.asarray(moved, dtype=np.float32) / 255.0


def transform_boxes(boxes: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Move boxes written as (left, top, right, bottom).

    A turned rectangle needs a box that is too large for a letter, whereas an
    ellipse gives one that is often too small. We take the middle of the two.
    """
    linear: np.ndarray = matrix[:2, :2]
    centres: np.ndarray = (boxes[:, :2] + boxes[:, 2:]) / 2 @ linear.T + matrix[:2, 2]
    halves: np.ndarray = (boxes[:, 2:] - boxes[:, :2]) / 2
    rectangle: np.ndarray = halves @ np.abs(linear).T
    ellipse: np.ndarray = np.sqrt(halves**2 @ (linear**2).T)
    extent: np.ndarray = (rectangle + ellipse) / 2

    return np.concatenate([centres - extent, centres + extent], axis=1).astype(np.float32)


# A character keeps its box when its sides reach these shares of the square. It
# is 3 x 6 pixels at 256, and the same character counts at every size.
SMALLEST_BOX = (3 / 256, 6 / 256)


def clip_boxes(boxes: np.ndarray, size: int) -> tuple:
    """Cut the boxes at the edges of the square.

    The second result tells which boxes keep at least half of their surface
    and are still large enough to be read.
    """
    clipped: np.ndarray = boxes.clip(0, size)
    sides: np.ndarray = clipped[:, 2:] - clipped[:, :2]
    full: np.ndarray = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    visible: np.ndarray = np.prod(sides, axis=1) / np.maximum(full, 1e-6)
    keep: np.ndarray = (visible >= 0.5) & (sides >= np.multiply(SMALLEST_BOX, size)).all(axis=1)

    return clipped, keep


def lose_details(grey: np.ndarray, rng: np.random.Generator, settings: dict) -> np.ndarray:
    """Sometimes shrink a picture and enlarge it again, which blurs it."""
    factor: float = rng.uniform(*settings["blur_factor"])
    side: int = max(8, round(grey.shape[0] / factor))
    small: Image.Image = Image.fromarray((grey * 255).astype(np.uint8))

    if rng.random() >= settings["blur_probability"]:
        return grey
    small = small.resize((side, side), Image.BILINEAR)
    small = small.resize(grey.shape[::-1], Image.BILINEAR)
    return np.asarray(small, dtype=np.float32) / 255.0


def change_light(grey: np.ndarray, rng: np.random.Generator, settings: dict) -> np.ndarray:
    """Change the contrast and the brightness, add noise and sometimes invert."""
    gain: float = 1.0 + rng.uniform(-settings["contrast"], settings["contrast"])
    shift: float = rng.uniform(-settings["brightness"], settings["brightness"])
    sigma: float = rng.uniform(0.0, settings["noise"])
    noise: np.ndarray = rng.standard_normal(grey.shape, dtype=np.float32) * sigma
    result: np.ndarray = ((grey - 0.5) * gain + 0.5 + shift + noise).clip(0.0, 1.0)

    if rng.random() < settings["invert_probability"]:
        result = 1.0 - result
    return result.astype(np.float32)
