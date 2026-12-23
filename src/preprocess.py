"""Clean a picture so that only the shape of the writing remains.

    picture --> [resize] --> [grey levels] --> [noise removal] --> [threshold]
                                                                       |
                                  a square of ink (1) and paper (0) <--+

Before the threshold, the grey picture follows the steps of this OpenCV code, which
are written here with NumPy ("data.preprocess.clahe" and "data.preprocess.denoise"):

    clahe     = createCLAHE(clip_limit, tiles).apply(grey)     contrast of each area
    denoised  = bilateralFilter(clahe, 5, 25, 25)              less grain, same edges
    blur      = GaussianBlur(denoised, (0, 0), sigmaX=1.1)
    sharpened = addWeighted(denoised, 1.65, blur, -0.65, 0)    stronger edges

A model saved before these steps has neither setting, so it keeps the 3 x 3
Gaussian filter with which it was trained.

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

The grey picture is cleaned at the size of the model, without any upscaling. The
threshold comes after the cleaning, so the network only receives 0 and 1:

    grey --> CLAHE --> bilateral --> unsharp --> threshold --> closing --> network

A model may have been saved with "detail" set to 2. It learned from pictures which
were cleaned at twice its size, so it is still read in that way.

The network can receive up to three views of the same picture:

    "ink"       the threshold above: simple, but a faint stroke can be lost
    "contrast"  each pixel compared with its area: shadows and faint ink disappear
    "edges"     how fast the contrast changes: the same for dark or pale writing

The training, the validation, the final test and the final machine all use the
same steps:

    file --> load_picture --> fit_picture --> prepare_picture --> views
             (grey)           (the shape)     (cleaning, threshold, margins)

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


def resampling(settings: dict) -> int:
    """Choose how the pictures are resized.

    The method is bilinear. Only a model which was saved with "detail" above 1
    keeps the bicubic method, with which it learned.
    """
    return Image.BICUBIC if settings.get("detail", 1) > 1 else Image.BILINEAR


def read_grey(path: str, size: int, method: int = Image.BILINEAR) -> Image.Image:
    """Open a picture in grey levels and resize it to fit inside the square."""
    image: Image.Image = Image.open(path)
    new_size: tuple = ()

    # A JPEG file can be decoded directly at a smaller size, which saves time.
    image.draft("L", (size, size))
    image = image.convert("L")
    new_size = fit_size(image.width, image.height, size)[1:]
    return image.resize(new_size, method)


def is_nearly_square(size: tuple, settings: dict) -> bool:
    """Tell whether a picture of this (width, height) is nearly square."""
    return max(size) <= settings.get("square", NEARLY_SQUARE) * min(size)


def load_size(settings: dict) -> int:
    """Give the longest side of a loaded picture.

    It is half as large again as the square of the model, so that a new photo of
    the training loses few details, and never smaller than the cleaning square.
    """
    return max(cleaning_size(settings), settings["input_size"] * 3 // 2)


def load_picture(path: str, settings: dict) -> Image.Image:
    """Open a picture file in grey levels: the first step, everywhere."""
    return read_grey(path, load_size(settings), resampling(settings))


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
    return picture.resize(new_size, resampling(settings))


def gaussian_blur(grey: np.ndarray) -> np.ndarray:
    """Soften small specks with a 3 x 3 Gaussian filter.

    The filter is applied to the rows and then to the columns with the
    weights 1/4, 1/2 and 1/4, which needs very few operations. Only the models
    saved without the "denoise" setting still use it (see "clean_grey").
    """
    padded: np.ndarray = np.pad(grey, 1, mode="edge")
    rows: np.ndarray = (padded[:-2] + 2 * padded[1:-1] + padded[2:]) / 4

    return (rows[:, :-2] + 2 * rows[:, 1:-1] + rows[:, 2:]) / 4


def clip_histograms(counts: np.ndarray, limit: int) -> np.ndarray:
    """Cut the tall bars of histograms and share what was cut among all the greys.

    "counts" holds one row of 256 counts for each tile. Each grey receives the same
    part of what was cut, and the few units which remain are spread evenly.
    """
    over: np.ndarray = np.maximum(counts - limit, 0).sum(axis=1)
    left: np.ndarray = over % 256
    step: np.ndarray = 256 // np.maximum(left, 1)
    greys: np.ndarray = np.arange(256)
    extra: np.ndarray = (greys % step[:, None] == 0) & (greys // step[:, None] < left[:, None])

    return np.minimum(counts, limit) + over[:, None] // 256 + extra


def tile_histograms(grey: np.ndarray, tiles: int) -> tuple:
    """Count the greys of each tile of an 8-bit picture.

    When a side cannot be cut in equal tiles, the last rows and columns are first
    mirrored, as OpenCV does. The result is (counts, height of a tile, width of a
    tile), and "counts" holds one row of 256 counts for each tile.
    """
    padded: np.ndarray = grey
    height: int = 0
    width: int = 0
    keys: np.ndarray = grey

    if grey.shape[0] % tiles or grey.shape[1] % tiles:
        padded = np.pad(grey, [(0, tiles - side % tiles) for side in grey.shape], mode="reflect")
    height, width = padded.shape[0] // tiles, padded.shape[1] // tiles
    keys = padded.reshape(tiles, height, tiles, width).swapaxes(1, 2).reshape(tiles**2, -1)
    keys = keys + 256 * np.arange(tiles**2)[:, None]
    return np.bincount(keys.ravel(), minlength=256 * tiles**2).reshape(-1, 256), height, width


def tile_tables(grey: np.ndarray, settings: dict) -> tuple:
    """Give for each tile the table which gives every grey its new value.

    The result is (tables, height of a tile, width of a tile), and "tables" has the
    shape (tiles, tiles, 256).
    """
    tiles: int = settings["tiles"]
    counts, height, width = tile_histograms(grey, tiles)
    scale: np.float32 = np.float32(255) / np.float32(height * width)

    if settings["clip_limit"] > 0:
        counts = clip_histograms(counts, max(int(settings["clip_limit"] * height * width / 256), 1))
    counts = np.rint(counts.cumsum(axis=1).astype(np.float32) * scale).clip(0, 255)
    return counts.reshape(tiles, tiles, 256), height, width


def tile_places(length: int, side: int, tiles: int) -> tuple:
    """Give, along one side, the two tiles around each pixel and the share of the second.

        |   tile 0   |   tile 1   |      a pixel x between two centres takes
              o----x-------o             a part of the table of each tile
    """
    places: np.ndarray = (np.arange(length, dtype=np.float32) * (np.float32(1) / np.float32(side))
                          - np.float32(0.5))
    first: np.ndarray = np.floor(places).astype(np.int32)
    share: np.ndarray = places - first.astype(np.float32)

    return np.maximum(first, 0), np.minimum(first + 1, tiles - 1), share


def equalise_contrast(grey: np.ndarray, settings: dict) -> np.ndarray:
    """Strengthen the contrast of each area of an 8-bit picture (CLAHE).

    This is "cv2.createCLAHE(clip_limit, (tiles, tiles)).apply(grey)". The picture
    is cut in tiles, each tile spreads its own greys, and each pixel mixes the
    answers of the four nearest tiles, so that no border can be seen.
    """
    tables, height, width = tile_tables(grey, settings)
    top, bottom, down = tile_places(grey.shape[0], height, settings["tiles"])
    left, right, across = tile_places(grey.shape[1], width, settings["tiles"])
    above: np.ndarray = (tables[top[:, None], left, grey] * (1 - across)
                         + tables[top[:, None], right, grey] * across).astype(np.float32)
    below: np.ndarray = (tables[bottom[:, None], left, grey] * (1 - across)
                         + tables[bottom[:, None], right, grey] * across).astype(np.float32)

    return np.rint(above * (1 - down[:, None]) + below * down[:, None]).astype(np.uint8)


def circle_offsets(radius: int) -> list:
    """Give the places (down, across) which are at most "radius" pixels away."""
    steps: range = range(-radius, radius + 1)

    return [(down, across) for down in steps for across in steps
            if down**2 + across**2 <= radius**2]


def bilateral_filter(grey: np.ndarray, steps: dict) -> np.ndarray:
    """Remove the grain of an 8-bit picture without softening the edges of the writing.

    This is "cv2.bilateralFilter(grey, diameter, sigma_colour, sigma_space)". Each
    pixel becomes a mean of the pixels of a disc. A pixel counts less when it is
    far away ("sigma_space", in pixels), and much less when its grey is very
    different ("sigma_colour", in grey levels), so the two sides of an edge are
    not mixed.
    """
    radius: int = max(steps["diameter"] // 2, 1)
    values: np.ndarray = grey.astype(np.int32)
    padded: np.ndarray = np.pad(values, radius, mode="reflect")
    colour: np.ndarray = np.exp(np.arange(256.0)**2 * (-0.5 / steps["sigma_colour"]**2))
    total: np.ndarray = np.zeros(grey.shape, np.float32)
    weights: np.ndarray = np.zeros(grey.shape, np.float32)
    near: np.ndarray = values
    weight: np.ndarray = total

    for down, across in circle_offsets(radius):
        near = padded[radius + down:radius + down + grey.shape[0],
                      radius + across:radius + across + grey.shape[1]]
        weight = colour.astype(np.float32)[np.abs(near - values)] * np.float32(
            np.exp((down**2 + across**2) * (-0.5 / steps["sigma_space"]**2)))
        total += weight * near.astype(np.float32)
        weights += weight
    return np.rint(total / weights).astype(np.uint8)


def gaussian_weights(sigma: float) -> np.ndarray:
    """Give the weights of "cv2.GaussianBlur" for 8-bit pictures, in 256ths.

    There are "round(6 sigma + 1) | 1" weights. Each one is rounded, what is lost
    goes to the next one, and the centre takes what remains: the sum is 256.
    """
    radius: int = (round(6 * sigma + 1) | 1) // 2
    exact: np.ndarray = np.exp(-np.arange(-radius, radius + 1)**2 / (2 * sigma**2))
    weights: np.ndarray = np.zeros(2 * radius + 1, dtype=np.int32)
    wanted: float = 0.0
    lost: float = 0.0
    index: int = 0

    exact *= 256 / exact.sum()
    for index in range(radius):
        wanted = exact[index] + lost
        weights[index] = weights[-1 - index] = round(float(wanted))
        lost = wanted - weights[index]
    weights[radius] = 256 - weights.sum()
    return weights


def gaussian_filter(grey: np.ndarray, sigma: float) -> np.ndarray:
    """Blur an 8-bit picture, as "cv2.GaussianBlur(grey, (0, 0), sigmaX=sigma)".

    The filter is applied to the rows and then to the columns, with whole numbers
    only. The picture is mirrored beyond its edges.
    """
    weights: np.ndarray = gaussian_weights(sigma)
    radius: int = weights.size // 2
    padded: np.ndarray = np.pad(grey.astype(np.int32), radius, mode="reflect")
    rows: np.ndarray = sum(weight * padded[:, start:start + grey.shape[1]]
                           for start, weight in enumerate(weights))
    columns: np.ndarray = sum(weight * rows[start:start + grey.shape[0]]
                              for start, weight in enumerate(weights))

    # Both passes counted in 256ths, so the sum is divided by 65536 and rounded.
    return ((columns + 32768) >> 16).astype(np.uint8)


def unsharp_mask(grey: np.ndarray, sigma: float, amount: float) -> np.ndarray:
    """Sharpen the edges: add back what a Gaussian blur takes away.

        sharp = (1 + amount) x grey - amount x blurred

    With an amount of 0.65, this is "cv2.addWeighted(grey, 1.65, blur, -0.65, 0)".
    The result is rounded and kept between 0 and 255.
    """
    blurred: np.ndarray = gaussian_filter(grey, sigma)
    mixed: np.ndarray = grey * np.float32(1 + amount) + blurred * np.float32(-amount)

    return np.rint(mixed).clip(0, 255).astype(np.uint8)


def clean_grey(grey: np.ndarray, settings: dict) -> np.ndarray:
    """Clean a grey picture between 0 and 1, before the threshold.

        CLAHE --> bilateral filter --> unsharp masking (with a Gaussian blur)

    The first step follows "settings['clahe']" and the others "settings['denoise']".
    The steps work on 8-bit values, as OpenCV does. A model saved before them has
    neither setting, so it keeps the 3 x 3 Gaussian filter.
    """
    contrast: dict = settings.get("clahe")
    steps: dict = settings.get("denoise")
    pixels: np.ndarray = np.rint(grey * 255).astype(np.uint8)

    if contrast:
        pixels = equalise_contrast(pixels, contrast)
    if not steps:
        return gaussian_blur(pixels.astype(np.float32) / 255 if contrast else grey)
    pixels = unsharp_mask(bilateral_filter(pixels, steps), steps["sigma_blur"], steps["sharpen"])
    return pixels.astype(np.float32) / 255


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


def pick_in_squares(values: np.ndarray, side: int, pick: np.ufunc) -> np.ndarray:
    """Give one value for every square of "side" x "side" pixels.

    "pick" is np.maximum or np.minimum. The rows are read first, then the columns,
    which gives the same result as the whole square and is much quicker:

        square      -->   best of each column   -->   best of that line
        # # #                    # # #                        #
        # # #
        # # #

    The result is "side" - 1 pixels smaller in each direction.
    """
    for _ in range(2):
        values = pick.reduce([values[shift:len(values) - side + 1 + shift]
                              for shift in range(side)]).T
    return values


def close_gaps(ink: np.ndarray, side: int) -> np.ndarray:
    """Morphological closing of the ink: a dilation, then an erosion.

        broken stroke          the ink grows          the ink shrinks back
         ###  ###      -->     ##########     -->      ########
                                                       the break stays filled

    The window is a square of side "side", and 1 changes nothing. As in OpenCV,
    the outside of the picture never adds ink, and never removes any.
    """
    before: int = side // 2
    after: int = side - 1 - before
    grown: np.ndarray = ink

    if side <= 1:
        return ink
    grown = pick_in_squares(np.pad(ink, (before, after)), side, np.maximum)
    return pick_in_squares(np.pad(grown, (after, before), constant_values=1), side, np.minimum)


def extract_ink(grey: np.ndarray, settings: dict) -> np.ndarray:
    """Turn a grey picture, at the cleaning size, into ink at the size of the model.

        grey --> cleaning --> threshold --> closing

    Only a model saved with "detail" above 1 reduces the picture before the
    threshold, by taking the mean of each block of pixels.

    The threshold comes after all the cleaning, so the result is binary. A pixel
    is ink (1) when it is darker than its local mean, and paper (0) otherwise. The
    morphological closing then fills small breaks (see "close_gaps"). Without the
    threshold, the value is simply the darkness of the pixel.
    """
    detail: int = settings.get("detail", 1)
    smooth: np.ndarray = clean_grey(grey, settings)

    # The last pixels are repeated, so that each side is a multiple of "detail".
    smooth = shrink(np.pad(smooth, [(0, -side % detail) for side in smooth.shape], mode="edge"),
                    detail)
    if not settings["threshold"]:
        return (1.0 - smooth).astype(np.float32)
    return close_gaps((smooth < box_mean(smooth, settings["window"]) - settings["offset"])
                      .astype(np.float32), settings.get("closing", 1))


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
    ink: np.ndarray = pad_to_square(extract_ink(grey, settings), settings["input_size"])
    # The few pixels which make each side a multiple of "detail".
    extra: list = [(0, -side % detail) for side in grey.shape]

    # The last grey pixels are repeated there, so the edge of the picture is quiet.
    return stack_views(np.pad(grey, extra, mode="edge"), np.pad(np.ones_like(grey), extra),
                       ink, settings)
