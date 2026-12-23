"""Draw a few pictures as the model receives them, before any work starts.

    file --> [framing] --> grey square of "input_size" pixels  --> <group>_framed.png
                                        |
                                   [cleaning]
                                        |
                                        +--> ink of the threshold  --> <group>_ready.png
                                        +--> local contrast        --> <group>_contrast.png
                                        +--> edges                 --> <group>_edges.png

All the sheets show the same pictures at the same places, with the boxes of
their labels, so that every change of the pictures can be checked by eye. Only
the views named in "data.preprocess.channels" are drawn.
"""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from loguru import logger
from matplotlib.patches import Rectangle

from dataset import CharDataset
from plots import save_figure
from preprocess import cleaning_size, pad_to_square, shrink

SAMPLES = 8
COLUMNS = 4
# How grey values are shown. "Not a number" marks the part outside the picture.
GREY_COLOURS = plt.get_cmap("gray").with_extremes(bad="lightsteelblue")
# The ink is shown as on paper: 1 is black and 0 is white.
INK_COLOURS = plt.get_cmap("gray_r")
# For each view: the end of the file name, the colours and the sentence of the title.
VIEWS = {
    "ink": ("ready", INK_COLOURS, "Black is ink (1) and white is paper (0)."),
    "contrast": ("contrast", GREY_COLOURS, "Mid grey is like the area around."),
    "edges": ("edges", INK_COLOURS, "Black is a strong edge."),
}


def take_samples(dataset: CharDataset, count: int) -> list:
    """Prepare a few pictures spread over a group, exactly as the loader does.

    Each sample is (file name, grey picture, views, boxes, classes). Training
    pictures are changed at random. The random state of PyTorch is put back
    afterwards, so these drawings change nothing in the training.
    """
    total: int = len(dataset)
    places: list = []

    count = min(count, total)
    places = [number * total // count for number in range(count)]
    with torch.random.fork_rng(devices=[]):
        return [(Path(dataset.paths[place]).name, *dataset.read_stages(place)) for place in places]


def describe_boxes(boxes: np.ndarray) -> str:
    """Say how many characters a picture holds and how small the smallest is."""
    sides: np.ndarray = boxes[:, 2:] - boxes[:, :2]
    width: float = 0.0
    height: float = 0.0

    if not len(boxes):
        return "no character"
    width, height = sides[np.argmin(sides.prod(axis=1))]
    return f"characters: {len(boxes)}, smallest: {width:.0f} x {height:.0f} pixels"


def draw_square(axis: plt.Axes, sample: tuple, colours: object, names: list) -> None:
    """Draw one square picture with the boxes and the names of its characters.

    "sample" is (file name, square, boxes, classes). One pixel of the square is
    shown as one small block, without any smoothing.
    """
    name, square, boxes, classes = sample
    size: int = len(square)
    box: np.ndarray = np.empty(0)
    label: int = 0

    # With this extent, the edges of the boxes fall between two pixels.
    axis.imshow(square, cmap=colours, vmin=0, vmax=1, interpolation="nearest",
                extent=(0, size, size, 0))
    for box, label in zip(boxes, classes):
        axis.add_patch(Rectangle(box[:2], box[2] - box[0], box[3] - box[1], fill=False,
                                 color="red", linewidth=1))
        axis.text(box[0], box[1], names[label], color="red", fontsize=9, fontweight="bold",
                  va="bottom")
    axis.set_xticks([0, size])
    axis.set_yticks([0, size])
    axis.set_title(f"{name[:40]}\n{describe_boxes(boxes)}", fontsize=8)


def plot_sheet(samples: list, colours: object, names: list, title: str, path: Path) -> None:
    """Draw one sheet of square pictures, four in each line."""
    columns: int = min(COLUMNS, len(samples))
    lines: int = math.ceil(len(samples) / columns)
    figure, axes = plt.subplots(lines, columns, figsize=(4.5 * columns, 4.6 * lines + 0.8),
                                squeeze=False)
    axis: plt.Axes = None
    sample: tuple = ()

    for axis in axes.flat:
        axis.axis("off")
    for axis, sample in zip(axes.flat, samples):
        axis.axis("on")
        draw_square(axis, sample, colours, names)
    figure.suptitle(title)
    save_figure(figure, path)


def draw_views(samples: list, config: dict, folder: Path, group: str) -> None:
    """Draw one sheet for each view which the network receives."""
    size: int = config["data"]["preprocess"]["input_size"]
    names: list = config["data"]["class_names"]
    views: list = config["data"]["preprocess"].get("channels", ["ink"])
    sheet: list = []
    number: int = 0
    view: str = ""

    for number, view in enumerate(views):
        # The contrast lies between -1 and 1, so it is moved between 0 and 1.
        sheet = [(name, (stack[number] + 1) / 2 if view == "contrast" else stack[number],
                  boxes, classes) for name, _, stack, boxes, classes in samples]
        plot_sheet(sheet, VIEWS[view][1], names,
                   f"{group}: view '{view}' for the network, {size} x {size} values\n"
                   f"{VIEWS[view][2]}", folder / f"{group}_{VIEWS[view][0]}.png")


def draw_samples(dataset: CharDataset, config: dict, folder: Path, group: str) -> None:
    """Draw the sheets of one group of pictures: framed, then each view.

    Setting "data.sample_pictures" to 0 switches these drawings off.
    """
    size: int = config["data"]["preprocess"]["input_size"]
    detail: int = config["data"]["preprocess"].get("detail", 1)
    large: int = cleaning_size(config["data"]["preprocess"])
    names: list = config["data"]["class_names"]
    count: int = config["data"].get("sample_pictures", SAMPLES)
    samples: list = []
    framed: list = []

    if count < 1:
        return
    samples = take_samples(dataset, count)
    framed = [(name, shrink(pad_to_square(grey, large, np.nan, detail), detail), boxes, classes)
              for name, grey, _, boxes, classes in samples]
    plot_sheet(framed, GREY_COLOURS, names,
               f"{group}: framed in {size} x {size} pixels, before the cleaning\n"
               "Pale blue is outside the picture.", folder / f"{group}_framed.png")
    draw_views(samples, config, folder, group)
    logger.info(f"Some {group} pictures were drawn in {folder}, before and after the cleaning.")
