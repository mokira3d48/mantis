"""Draw the curves of the training, the renders of the best epochs and the final test.

    history rows       --> losses.png, scores.png, learning_rate.png
    validation results --> renders/epoch_001/pictures/, pr_curve.png,
                           class_ap.png, confusion.png
    test results       --> pr_curve.png, class_ap.png, confusion.png, examples/

A picture with its boxes is written at the size of its file: nothing is resized,
and no border or title is added.
"""

from pathlib import Path

import matplotlib

# This backend draws into files and needs no screen.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from metrics import confusion_matrix
from preprocess import frame_for, move_boxes

LOSS_NAMES = {"loss": "total", "heat": "centres", "size": "sizes",
              "offset": "corrections", "class": "names"}


def save_figure(figure: plt.Figure, path: Path) -> None:
    """Write a figure to a file and free its memory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def draw_lines(axis: plt.Axes, rows: list, series: dict, title: str) -> None:
    """Draw several values of the history against the epochs.

    "series" links the text of the legend to the name of a column.
    """
    epochs: list = [row["epoch"] for row in rows]
    label: str = ""
    key: str = ""

    for label, key in series.items():
        axis.plot(epochs, [row[key] for row in rows], label=label, marker=".")
    axis.set_title(title)
    axis.set_xlabel("Epoch")
    axis.grid(alpha=0.3)
    axis.legend()


def plot_losses(rows: list, path: Path) -> None:
    """Draw the training and validation losses, one small graph per loss."""
    figure, axes = plt.subplots(2, 3, figsize=(13, 7))
    name: str = ""
    title: str = ""
    series: dict = {}

    for axis, (name, title) in zip(axes.flat, LOSS_NAMES.items()):
        series = {"training": f"train_{name}", "validation": f"val_{name}"}
        draw_lines(axis, rows, series, f"Loss: {title}")
    axes.flat[-1].axis("off")
    save_figure(figure, path)


def plot_scores(rows: list, path: Path) -> None:
    """Draw the measures of the validation against the epochs."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))

    draw_lines(axes[0], rows, {"mAP@0.5": "map50", "mAP@0.5:0.95": "map50_95"},
               "Validation mAP")
    draw_lines(axes[1], rows, {"precision": "precision", "recall": "recall", "F1": "f1"},
               "Validation precision and recall")
    save_figure(figure, path)


def plot_learning_rate(rows: list, path: Path) -> None:
    """Draw the learning rate used at the end of every epoch."""
    figure, axis = plt.subplots(figsize=(6, 4))

    draw_lines(axis, rows, {"learning rate": "learning_rate"}, "Learning rate")
    save_figure(figure, path)


def plot_history(rows: list, folder: Path) -> None:
    """Draw all the curves of a training."""
    plot_losses(rows, folder / "losses.png")
    plot_scores(rows, folder / "scores.png")
    plot_learning_rate(rows, folder / "learning_rate.png")


def plot_pr_curve(curve: list, path: Path) -> None:
    """Draw the mean precision against the recall, at the IoU level 0.5."""
    figure, axis = plt.subplots(figsize=(6, 5))

    axis.plot(np.linspace(0, 1, len(curve)), curve)
    axis.set(title="Mean precision-recall curve (IoU 0.5)", xlabel="Recall",
             ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02))
    axis.grid(alpha=0.3)
    save_figure(figure, path)


def plot_class_ap(names: list, summary: dict, path: Path) -> None:
    """Draw the average precision of each class which appears in the test."""
    shown: list = [index for index, count in enumerate(summary["support"]) if count]
    values: list = [summary["class_ap50"][index] for index in shown]
    labels: list = [f"{names[index]} ({summary['support'][index]})" for index in shown]
    figure, axis = plt.subplots(figsize=(12, 4))

    axis.bar(range(len(shown)), values)
    axis.set_xticks(range(len(shown)), labels, rotation=90)
    axis.set(title="Average precision per class (number of true boxes)", ylim=(0, 1))
    save_figure(figure, path)


def plot_confusion(matrix: np.ndarray, names: list, path: Path) -> None:
    """Draw the confusion matrix, where each line is scaled to a total of 1."""
    shares: np.ndarray = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    columns: list = [*names, "missed"]
    lines: list = [*names, "extra box"]
    figure, axis = plt.subplots(figsize=(11, 10))
    image = axis.imshow(shares, cmap="Blues", vmin=0, vmax=1)

    axis.set_xticks(range(len(columns)), columns, rotation=90)
    axis.set_yticks(range(len(lines)), lines)
    axis.set(title="Confusion matrix", xlabel="Found", ylabel="True")
    figure.colorbar(image, ax=axis)
    save_figure(figure, path)


def pen_sizes(image: Image.Image) -> tuple:
    """Give the width of the lines and the size of the letters which suit a picture."""
    side: int = max(image.size)

    return max(1, round(side / 320)), min(max(round(side / 40), 9), 48)


def tag_top(box: list, tall: int, height: int) -> float:
    """Choose where the name of a box goes: above it, else below it, else inside."""
    if box[1] >= tall:
        return box[1] - tall
    if box[3] + tall <= height:
        return box[3]
    return box[1]


def draw_tag(image: Image.Image, box: list, texts: tuple) -> None:
    """Write the name of a box in black on yellow.

    "texts" goes from the longest to the shortest. The first one which is not
    wider than the box is written, and the last one otherwise.
    """
    pen: ImageDraw.ImageDraw = ImageDraw.Draw(image)
    font: ImageFont.FreeTypeFont = ImageFont.load_default(pen_sizes(image)[1])
    text: str = next((one for one in texts if pen.textlength(one, font=font) <= box[2] - box[0]),
                     texts[-1])
    right, bottom = pen.textbbox((0, 0), text, font=font)[2:]
    left: float = max(0, min(box[0], image.width - right - 1))
    top: float = tag_top(box, bottom + 1, image.height)

    pen.rectangle([left, top, left + right, top + bottom], fill="yellow")
    pen.text((left, top), text, fill="black", font=font)


def draw_boxes(image: Image.Image, boxes: np.ndarray, texts: list, colour: str,
               thickness: int) -> None:
    """Draw boxes, given in pixels of the picture, on the picture itself.

    "texts" gives the possible names of each box (see "draw_tag"). A box without
    any name is drawn alone.
    """
    pen: ImageDraw.ImageDraw = ImageDraw.Draw(image)
    box: list = []
    choices: tuple = ()

    for box, choices in zip(boxes.tolist(), texts):
        pen.rectangle(box, outline=colour, width=thickness)
        if choices:
            draw_tag(image, box, choices)


def save_picture(image: Image.Image, path: Path) -> None:
    """Write a picture to a file, without changing its size."""
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, quality=95)


def draw_found(picture: str, found: dict, path: Path) -> None:
    """Draw boxes on the original picture, with their names and scores.

    "found" holds "boxes" in pixels of the picture, "scores" and "names". The
    score is left out when the box is too narrow for it.
    """
    image: Image.Image = Image.open(picture).convert("RGB")
    texts: list = [(f"{name} {score:.2f}", name)
                   for name, score in zip(found["names"], found["scores"])]

    draw_boxes(image, found["boxes"], texts, "red", pen_sizes(image)[0])
    save_picture(image, path)


def draw_example(picture: str, prediction: dict, settings: dict, names: list, path: Path) -> None:
    """Draw the sure boxes of a test picture on the original picture.

    The boxes of "prediction" are in the square of the model. "settings" gives
    the framing of the pictures and the minimum score to show.
    """
    width, height = Image.open(picture).size
    shown: np.ndarray = prediction["scores"] >= settings["score_threshold"]
    boxes: np.ndarray = move_boxes(prediction["boxes"][shown],
                                   frame_for(width, height, settings),
                                   np.array([0, 0, width, height]))

    draw_found(picture, {"boxes": boxes, "scores": prediction["scores"][shown],
                         "names": [names[label] for label in prediction["labels"][shown]]}, path)


def render_picture(picture: str, prediction: dict, truth: dict, config: dict,
                   path: Path) -> None:
    """Draw the truth and the sure boxes on one validation picture.

    The true boxes are wide and green. The found boxes are thin and red, with
    their names, and they are drawn on top. Boxes whose score is under
    "eval.score_threshold" are hidden.
    """
    image: Image.Image = Image.open(picture).convert("RGB")
    frame: np.ndarray = frame_for(*image.size, config["data"]["preprocess"])
    target: np.ndarray = np.array([0, 0, *image.size])
    shown: np.ndarray = prediction["scores"] >= config["eval"]["score_threshold"]
    names: list = [(config["data"]["class_names"][label],) for label in prediction["labels"][shown]]
    thickness: int = pen_sizes(image)[0]

    draw_boxes(image, move_boxes(truth["boxes"], frame, target), [()] * len(truth["boxes"]),
               "lime", 2 * thickness + 1)
    draw_boxes(image, move_boxes(prediction["boxes"][shown], frame, target), names, "red",
               thickness)
    save_picture(image, path)


def render_pictures(paths: list, found: tuple, config: dict, folder: Path) -> None:
    """Draw some validation pictures, each one in its own file.

    "found" holds the predictions and the truths of all the pictures. The same
    pictures are chosen every time, so that the progress can be seen.
    """
    predictions, truths = found
    count: int = min(config["eval"].get("epoch_pictures", 12), len(paths))
    index: int = 0
    chosen: int = 0

    for index in range(count):
        chosen = index * len(paths) // count
        render_picture(str(paths[chosen]), predictions[chosen], truths[chosen], config,
                       folder / f"{index:03d}.jpg")


def render_epoch(paths: list, found: tuple, summary: dict, config: dict, epoch: int) -> None:
    """Draw the results of one validation in "renders/epoch_<number>/".

    Setting "eval.epoch_pictures" to 0 switches these drawings off.
    """
    folder: Path = Path(config["output"]["folder"]) / "renders" / f"epoch_{epoch:03d}"
    names: list = config["data"]["class_names"]
    threshold: float = config["eval"]["score_threshold"]

    if config["eval"].get("epoch_pictures", 12) < 1:
        return
    render_pictures(paths, found, config, folder / "pictures")
    plot_pr_curve(summary["curve"], folder / "pr_curve.png")
    plot_class_ap(names, summary, folder / "class_ap.png")
    plot_confusion(confusion_matrix(*found, len(names), threshold), names,
                   folder / "confusion.png")
