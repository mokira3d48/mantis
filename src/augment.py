"""Change the training pictures, so the model meets many situations.

    loaded picture --> shear, zoom, place --------> blur, light, noise --> new photo
    its boxes      ----- follow the same movement -------------------->  new boxes

This is only done by the training, and before any preprocessing. The new photo is
a grey picture like any other: the same preprocessing as everywhere follows
("preprocess.py").

A movement is written as a 3 x 3 matrix which sends a point of the source
picture to a point of the new photo.

No picture is turned, so the lines of writing stay as level as they were and an
upright box stays on its character.

Some pictures were squashed before we received them, and the preprocessing will
widen their new photo, which would also strengthen a slant. So the slant is
divided by this widening, given by "settings['widen']" (see "linear_part").
"""

import math

import numpy as np
from PIL import Image

from preprocess import is_nearly_square


def linear_part(rng: np.random.Generator, settings: dict) -> np.ndarray:
    """Draw a random shear and stretch as a 2 x 2 matrix. Nothing is turned.

        upright letter      shear       the top and the bottom stay level,
           |""|            /""/         and the upright strokes lean
           |__|   ---->   /__/

    "settings['widen']" says how many times the preprocessing will widen the new
    photo: 1, the default, for a picture which was not squashed. The shear is
    divided by it, so it has the drawn angle once the photo is widened.
    """
    widen: float = settings.get("widen", 1.0)
    stretch: float = math.exp(rng.uniform(*np.log(settings["stretch"])))
    shear: float = math.tan(math.radians(rng.uniform(-settings["shear"], settings["shear"])))

    return np.array([[stretch, shear / widen], [0.0, 1.0]])


def new_frame(half: np.ndarray, zoom: float, source: tuple, settings: dict) -> np.ndarray:
    """Give the size of the frame of a new photo, before it is reduced.

    "half" is half the size of the moved picture, and "source" is (width, height)
    of the picture. A nearly square picture gives a photo of the same
    proportions, so that it still fills the square. Another one, or one which
    will be widened, gets a frame which holds the whole moved picture.
    """
    frame: np.ndarray = 2 * half / zoom
    shape: np.ndarray = np.array(source, dtype=np.float64)

    if settings.get("widen", 1.0) == 1 and is_nearly_square(source, settings):
        return frame.max() * shape / shape.max()
    return frame


def random_matrix(rng: np.random.Generator, settings: dict, width: int, height: int) -> tuple:
    """Draw a random movement of a picture into the frame of a new photo.

    The picture is slanted, stretched, zoomed and placed, but never turned.

    With a zoom below 1, the frame is larger than the picture, which lands
    somewhere inside. With a zoom above 1, it is smaller, and a random part of
    the picture is cut off:

        zoom below 1                zoom above 1
        +-----------------+            +---------+
        |   +---------+   |         +--|---------|--+
        |   | picture |   |         |  |  frame  |  |  picture
        |   +---------+   |         +--|---------|--+
        +-----------------+            +---------+

    The result is (matrix, (width, height) of the frame). The longest side of
    the frame is "settings['size']", as for a loaded picture.
    """
    linear: np.ndarray = linear_part(rng, settings)
    centre: np.ndarray = np.array([width / 2, height / 2])
    half: np.ndarray = np.abs(linear) @ centre
    frame: np.ndarray = new_frame(half, rng.uniform(*settings["scale"]), (width, height), settings)
    factor: float = settings["size"] / frame.max()
    size: np.ndarray = np.maximum(np.round(frame * factor), 1)
    low: np.ndarray = np.minimum(half * factor, size - half * factor)
    high: np.ndarray = np.maximum(half * factor, size - half * factor)
    matrix: np.ndarray = np.eye(3)

    matrix[:2, :2] = linear * factor
    matrix[:2, 2] = rng.uniform(low, high) - matrix[:2, :2] @ centre
    return matrix, (int(size[0]), int(size[1]))


def warp_image(image: Image.Image, matrix: np.ndarray, size: tuple, fill: int) -> np.ndarray:
    """Move a grey picture into a new one and give values between 0 and 1.

    "size" is (width, height) of the new picture, and "fill" is the grey of the
    places which the old picture does not reach.
    """
    # Pillow asks for the movement in the opposite direction, hence the inverse.
    inverse: np.ndarray = np.linalg.inv(matrix)
    moved: Image.Image = image.transform(
        size,
        Image.AFFINE,
        data=tuple(inverse[:2].ravel()),
        resample=Image.BILINEAR,
        fillcolor=fill,
    )

    return np.asarray(moved, dtype=np.float32) / 255.0


def border_grey(image: Image.Image) -> int:
    """Give the middle grey of the edge of a picture.

    It fills what a movement uncovers. It looks like the area around, so the
    threshold finds no false writing there.
    """
    values: np.ndarray = np.asarray(image)
    edge: np.ndarray = np.concatenate([values[0], values[-1], values[:, 0], values[:, -1]])

    return int(np.median(edge))


def transform_boxes(boxes: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Move boxes written as (left, top, right, bottom).

    A slanted rectangle needs a box that is too large for a letter, whereas an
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


def clip_boxes(boxes: np.ndarray, size: int, limits: np.ndarray | None = None) -> tuple:
    """Cut the boxes at the edges of the picture.

    "size" is the side of the square, which gives the smallest box. "limits" is
    (width, height) of the picture, which is the whole square by default. The
    second result tells which boxes keep at least half of their surface and are
    still large enough to be read.
    """
    sides_of: tuple = (size, size) if limits is None else limits
    edges: np.ndarray = np.tile(np.asarray(sides_of, dtype=np.float32), 2)
    clipped: np.ndarray = np.clip(boxes, 0, edges)
    sides: np.ndarray = clipped[:, 2:] - clipped[:, :2]
    full: np.ndarray = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    visible: np.ndarray = np.prod(sides, axis=1) / np.maximum(full, 1e-6)
    keep: np.ndarray = (visible >= 0.5) & (sides >= np.multiply(SMALLEST_BOX, size)).all(axis=1)

    return clipped, keep


def lose_details(grey: np.ndarray, rng: np.random.Generator, settings: dict) -> np.ndarray:
    """Sometimes shrink a picture and enlarge it again, which blurs it."""
    factor: float = rng.uniform(*settings["blur_factor"])
    height, width = grey.shape
    small: Image.Image = Image.fromarray((grey * 255).astype(np.uint8))

    if rng.random() >= settings["blur_probability"]:
        return grey
    small = small.resize((max(8, round(width / factor)), max(8, round(height / factor))),
                         Image.BILINEAR)
    small = small.resize((width, height), Image.BILINEAR)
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


def new_photo(picture: Image.Image, boxes: np.ndarray, rng: np.random.Generator,
              settings: dict) -> tuple:
    """Make a random new photo of the writing of a loaded grey picture.

    "boxes" are shares of the picture, between 0 and 1. The result is (photo,
    boxes of the photo as shares, not yet cut at its edges).
    """
    matrix, size = random_matrix(rng, settings, *picture.size)
    grey: np.ndarray = warp_image(picture, matrix, size, border_grey(picture))
    lit: np.ndarray = change_light(lose_details(grey, rng, settings), rng, settings)
    photo: Image.Image = Image.fromarray(np.round(lit * 255).astype(np.uint8))
    moved: np.ndarray = transform_boxes(boxes * np.array(picture.size * 2, np.float32), matrix)

    return photo, moved / np.array(size * 2, np.float32)
