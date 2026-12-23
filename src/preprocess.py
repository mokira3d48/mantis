"""Clean a picture so that only the shape of the writing remains.

    picture --> [resize] --> [grey levels] --> [Gaussian blur] --> [threshold]
                                                                       |
                                  a square of ink (1) and paper (0) <--+

The same steps are used for training, for tests and on the final machine.
"""

import numpy as np
from PIL import Image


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


def pad_to_square(ink: np.ndarray, size: int, fill: float = 0.0) -> np.ndarray:
    """Place the picture at the top left of a square.

    The rest of the square is filled with "fill", which is paper (0) by default.
    """
    canvas: np.ndarray = np.full((size, size), fill, dtype=np.float32)

    canvas[: ink.shape[0], : ink.shape[1]] = ink
    return canvas


def prepare_picture(image: Image.Image, settings: dict) -> np.ndarray:
    """Apply all the steps to a grey picture that already fits the square."""
    grey: np.ndarray = np.asarray(image, dtype=np.float32) / 255.0

    return pad_to_square(extract_ink(grey, settings), settings["input_size"])
