"""Clean a picture so that only the shape of the writing remains.

    picture --> [resize] --> [grey levels] --> [Gaussian blur] --> [threshold]
                                                                       |
                                  a square of ink (1) and paper (0) <--+

A nearly square picture is enlarged or reduced to the whole square. A rectangular
one keeps its proportions, so that it is not deformed, and margins fill the rest:

     nearly square                      rectangular
    +-----------------------+          +-----------------------+
    |                       |          |        margin         |
    |        picture        |          |  +-----------------+  |
    |       fills the       |          |  |     picture     |  |
    |     whole square      |          |  +-----------------+  |
    |                       |          |        margin         |
    +-----------------------+          +-----------------------+

Most NumPR training pictures were squashed into squares before we received them,
and such pictures may also arrive in use. So a nearly square picture has a second
shape, which is widened "widen" times:

    nearly square --+--> first reading:  as it is, it fills the square
                    +--> second reading: widened, so it gets margins

The validation, the final test and the final machine read both, and keep the one
of which the model is surer (see "reading.py"). The training knows the answers, so
it computes the widening of each picture from its boxes (see "dataset.py"). The
steps themselves are the same, and they are all here. This module never uses a box
of the answers.

With "detail" set to 2, the picture is cleaned at twice the size of the model,
then each group of 2 x 2 pixels becomes their mean. A thin stroke survives as a
pale value, instead of being lost or broken.

The network can receive up to three views of the same picture:

    "ink"       the threshold above: simple, but a faint stroke can be lost
    "contrast"  each pixel compared with its area: shadows and faint ink disappear
    "edges"     how fast the contrast changes: the same for dark or pale writing

The training, the validation, the final test and the final machine all use the
same steps:

    file --> load_picture --> fit_picture --> prepare_picture --> views
             (grey)           (the shape)     (blur, threshold, margins)

Only the training adds its random new photo, between the first two steps, before
all the preprocessing (see "augment.py").
"""

import numpy as np
from PIL import Image

# This small amount stops a flat area, which only holds noise, from being enlarged.
CONTRAST_FLOOR = 0.03
# Unless "square" says otherwise in the settings, a picture whose long side is at
# most this many times the short one is nearly square.
NEARLY_SQUARE = 1.05
# Unless "widen" says otherwise, the second shape of a nearly square picture is
# this many times wider. 1 gives no second shape.
WIDENING = 2.5


def fit_size(width: int, height: int, size: int) -> tuple:
    """Give the scale and the new size that fit a picture inside a square.

    The picture keeps its proportions, so its longest side becomes "size".
    """
    scale: float = size / max(width, height)

    return scale, max(1, round(width * scale)), max(1, round(height * scale))


def read_grey(path: str, size: int) -> Image.Image:
    """Open a picture in grey levels and resize it to fit inside the square."""
    image: Image.Image = Image.open(path)
    new_size: tuple = ()

    # A JPEG file can be decoded directly at a smaller size, which saves time.
    image.draft("L", (size, size))
    image = image.convert("L")
    new_size = fit_size(image.width, image.height, size)[1:]
    return image.resize(new_size, Image.BILINEAR)


def is_nearly_square(size: tuple, settings: dict) -> bool:
    """Tell whether a picture of this (width, height) is nearly square."""
    return max(size) <= settings.get("square", NEARLY_SQUARE) * min(size)


def load_size(settings: dict) -> int:
    """Give the longest side of a loaded picture.

    It is half as large again as the cleaning square, so that a new photo of the
    training loses few details.
    """
    return cleaning_size(settings) * 3 // 2


def load_picture(path: str, settings: dict) -> Image.Image:
    """Open a picture file in grey levels: the first step, everywhere."""
    return read_grey(path, load_size(settings))


def fit_picture(picture: Image.Image, settings: dict, widen: float = 1.0) -> Image.Image:
    """Resize a loaded picture for the cleaning square.

    A nearly square picture takes the whole square, without any margin. Another
    one keeps its proportions, and its longest side takes the side of the square.
    "widen" other than 1 asks for the second shape: the picture is first widened
    this many times, so it gets margins as any rectangular picture does.
    """
    size: int = cleaning_size(settings)
    new_size: tuple = fit_size(round(picture.width * widen), picture.height, size)[1:]

    if widen == 1 and is_nearly_square(picture.size, settings):
        new_size = (size, size)
    return picture.resize(new_size, Image.BILINEAR)


def gaussian_blur(grey: np.ndarray) -> np.ndarray:
    """Soften small specks with a 3 x 3 Gaussian filter.

    The filter is applied to the rows and then to the columns with the
    weights 1/4, 1/2 and 1/4, which needs very few operations.
    """
    padded: np.ndarray = np.pad(grey, 1, mode="edge")
    rows: np.ndarray = (padded[:-2] + 2 * padded[1:-1] + padded[2:]) / 4

    return (rows[:, :-2] + 2 * rows[:, 1:-1] + rows[:, 2:]) / 4


def box_mean(grey: np.ndarray, window: int) -> np.ndarray:
    """Give the mean of the square window around each pixel.

    A table of running sums (an integral image) gives each mean with only
    four look-ups, whatever the size of the window. The window must be odd.
    """
    radius: int = window // 2
    padded: np.ndarray = np.pad(grey, ((radius + 1, radius), (radius + 1, radius)), mode="edge")
    total: np.ndarray = padded.astype(np.float64).cumsum(0).cumsum(1)
    sums: np.ndarray = total[window:, window:] - total[:-window, window:]

    sums += total[:-window, :-window] - total[window:, :-window]
    return (sums / (window * window)).astype(np.float32)


def extract_ink(grey: np.ndarray, settings: dict) -> np.ndarray:
    """Turn grey levels between 0 and 1 into ink values between 0 and 1.

    With the threshold, a pixel is ink (1) when it is darker than its local
    mean. Without the threshold, the value is simply the darkness of the pixel.
    """
    smooth: np.ndarray = gaussian_blur(grey)

    if not settings["threshold"]:
        return (1.0 - smooth).astype(np.float32)
    return (smooth < box_mean(smooth, settings["window"]) - settings["offset"]).astype(np.float32)


def pad_to_square(ink: np.ndarray, size: int, fill: float = 0.0, step: int = 1) -> np.ndarray:
    """Place the picture in the middle of a square, with margins all around.

    The margins are filled with "fill", which is paper (0) by default. The left
    and top margins are multiples of "step", so that "shrink" keeps them whole.
    """
    canvas: np.ndarray = np.full((size, size), fill, dtype=np.float32)
    height, width = ink.shape
    top: int = (size - height) // (2 * step) * step
    left: int = (size - width) // (2 * step) * step

    canvas[top : top + height, left : left + width] = ink
    return canvas


def frame_of(shape: tuple, settings: dict) -> np.ndarray:
    """Tell where a cleaned picture is in the square of the model.

    "shape" is (rows, columns) of the grey picture at the cleaning size. The
    result is (left, top, width, height) in pixels of the model. It follows the
    same rule as "pad_to_square".
    """
    detail: int = settings.get("detail", 1)
    side: int = cleaning_size(settings)
    height, width = shape
    left: int = (side - width) // (2 * detail)
    top: int = (side - height) // (2 * detail)

    return np.array([left, top, width / detail, height / detail], dtype=np.float32)


def frame_for(path: str, settings: dict) -> np.ndarray:
    """Tell where a picture file goes in the square of the model (see "frame_of")."""
    fitted: Image.Image = fit_picture(load_picture(path, settings), settings)

    return frame_of(fitted.size[::-1], settings)


def move_boxes(boxes: np.ndarray, source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Move boxes from one frame of a picture to another frame of the same picture.

    A frame is (left, top, width, height), as given by "frame_of". The two frames
    may have different proportions, so this also undoes a widening:

        square seen by the model  --source-->  shares of the picture  --target-->  new place
    """
    shares: np.ndarray = (boxes - np.tile(source[:2], 2)) / np.tile(source[2:], 2)

    return (shares.clip(0, 1) * np.tile(target[2:], 2) + np.tile(target[:2], 2)).astype(np.float32)


def cleaning_size(settings: dict) -> int:
    """Give the side of the square in which the picture is cleaned."""
    return settings["input_size"] * settings.get("detail", 1)


def shrink(values: np.ndarray, detail: int) -> np.ndarray:
    """Give one value for each block of "detail" x "detail" pixels: their mean.

    Both sides of "values" must be multiples of "detail".
    """
    if detail == 1:
        return values
    # Adding the shifted grids of pixels is much faster than a mean of blocks.
    return sum(values[line::detail, column::detail]
               for line in range(detail) for column in range(detail)) / detail**2


def local_contrast(grey: np.ndarray, window: int) -> np.ndarray:
    """Compare each pixel with the mean and the spread of its square window.

    The result is between -1 and 1: 0 is like the area around, a negative value
    is darker. Making the whole picture darker, paler or less contrasted hardly
    changes it, so it keeps the shapes under any light.
    """
    mean: np.ndarray = box_mean(grey, window)
    spread: np.ndarray = np.sqrt(np.maximum(box_mean(grey * grey, window) - mean * mean, 0.0))

    return np.clip((grey - mean) / (3 * (spread + CONTRAST_FLOOR)), -1.0, 1.0)


def edge_strength(values: np.ndarray) -> np.ndarray:
    """Give the strength of the edges, between 0 and 1 (the Sobel filter).

        -1  0  1          -1 -2 -1
        -2  0  2   and     0  0  0    measure the slope across and down
        -1  0  1           1  2  1
    """
    padded: np.ndarray = np.pad(values, 1, mode="edge")
    smooth_down: np.ndarray = padded[:-2] + 2 * padded[1:-1] + padded[2:]
    smooth_across: np.ndarray = padded[:, :-2] + 2 * padded[:, 1:-1] + padded[:, 2:]
    across: np.ndarray = smooth_down[:, 2:] - smooth_down[:, :-2]
    down: np.ndarray = smooth_across[2:] - smooth_across[:-2]

    return np.minimum(np.sqrt(across * across + down * down) / 4, 1.0)


def stack_views(grey: np.ndarray, inside: np.ndarray, ink: np.ndarray,
                settings: dict) -> np.ndarray:
    """Gather the views of one picture which enter the network.

    "grey" holds the grey values at the cleaning size, with sides which are
    multiples of "detail". "inside" has the same shape and is 1 where the picture
    is. "ink" already has the size of the model.
    The result has one layer for each name of "settings['channels']", and paper
    or 0 outside the picture.
    """
    detail: int = settings.get("detail", 1)
    size: int = settings["input_size"]
    names: list = settings.get("channels", ["ink"])
    views: dict = {"ink": ink}
    contrast: np.ndarray = np.empty(0)
    mask: np.ndarray = np.empty(0)

    if set(names) - {"ink"}:
        contrast = local_contrast(shrink(grey, detail), settings["window"] // detail | 1)
        mask = shrink(inside, detail) > 0.5
        views.update(contrast=pad_to_square(contrast * mask, size),
                     edges=pad_to_square(edge_strength(contrast) * mask, size))
    return np.stack([views[name] for name in names]).astype(np.float32)


def prepare_picture(image: Image.Image, settings: dict) -> np.ndarray:
    """Apply all the steps to a grey picture that already fits the cleaning square.

    The picture comes from "fit_picture(load_picture(path, settings), settings)". The result
    has one square of "input_size" pixels for each view, ready for the model.
    """
    grey: np.ndarray = np.asarray(image, dtype=np.float32) / 255.0
    detail: int = settings.get("detail", 1)
    ink: np.ndarray = pad_to_square(extract_ink(grey, settings), cleaning_size(settings),
                                    step=detail)
    # The few pixels which make each side a multiple of "detail".
    extra: list = [(0, -side % detail) for side in grey.shape]

    # The last grey pixels are repeated there, so the edge of the picture is quiet.
    return stack_views(np.pad(grey, extra, mode="edge"), np.pad(np.ones_like(grey), extra),
                       shrink(ink, detail), settings)
