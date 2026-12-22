"""Draw the curves of the training, the renders of the best epochs and the final test.

    history rows       --> losses.png, scores.png, learning_rate.png
    validation results --> renders/epoch_001/pictures.jpg, pr_curve.png,
                           class_ap.png, confusion.png
    test results       --> pr_curve.png, class_ap.png, confusion.png, examples/
"""

import math
from pathlib import Path

import matplotlib

# This backend draws into files and needs no screen.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

from metrics import confusion_matrix
from preprocess import fit_size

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


def draw_box(axis: plt.Axes, box: np.ndarray, text: str) -> None:
    """Draw one box with its name above it."""
    width: float = box[2] - box[0]
    height: float = box[3] - box[1]

    axis.add_patch(Rectangle(box[:2], width, height, fill=False, color="red", linewidth=1.5))
    axis.text(box[0], box[1], text, color="black", backgroundcolor="yellow", fontsize=8,
              va="bottom")


def draw_example(picture: str, prediction: dict, settings: dict, names: list, path: Path) -> None:
    """Draw the found boxes on the original picture.

    "settings" gives the side of the square and the minimum score to show.
    """
    image: Image.Image = Image.open(picture).convert("RGB")
    _, width, height = fit_size(image.width, image.height, settings["input_size"])
    scale: np.ndarray = np.array([image.width / width, image.height / height] * 2)
    figure, axis = plt.subplots(figsize=(5, 5 * image.height / image.width))
    box: np.ndarray = np.empty(0)

    axis.imshow(image)
    for box, score, label in zip(*(prediction[key] for key in ("boxes", "scores", "labels"))):
        if score >= settings["score_threshold"]:
            draw_box(axis, box * scale, f"{names[label]} {score:.2f}")
    axis.axis("off")
    save_figure(figure, path)


def draw_panel(axis: plt.Axes, picture: str, prediction: dict, truth: dict,
               config: dict) -> None:
    """Draw one picture with the truth and with what the model found.

    The true boxes are green and dashed. The found boxes are red, with their
    names. Boxes whose score is under "eval.score_threshold" are hidden.
    """
    names: list = config["data"]["class_names"]
    image: Image.Image = Image.open(picture)
    _, width, height = fit_size(image.width, image.height, config["data"]["preprocess"]["input_size"])
    shown: np.ndarray = prediction["scores"] >= config["eval"]["score_threshold"]
    scale: np.ndarray = np.empty(0)
    box: np.ndarray = np.empty(0)

    # A small copy is enough on the screen, and it is drawn much faster.
    image.thumbnail((480, 480))
    scale = np.array([image.width / width, image.height / height] * 2)
    axis.imshow(image.convert("RGB"))
    for box in truth["boxes"] * scale:
        axis.add_patch(Rectangle(box[:2], box[2] - box[0], box[3] - box[1], fill=False,
                                 color="lime", linewidth=2.5, linestyle="--"))
    for box, label in zip(prediction["boxes"][shown] * scale, prediction["labels"][shown]):
        draw_box(axis, box, names[label])
    axis.set_title(f"found {shown.sum()}, true {len(truth['boxes'])}", fontsize=10)


def plot_pictures(paths: list, found: tuple, config: dict, title: str, path: Path) -> None:
    """Draw a sheet of validation pictures, four in each line.

    "found" holds the predictions and the truths of all the pictures. The same
    pictures are chosen every time, so that the progress can be seen.
    """
    predictions, truths = found
    count: int = min(config["eval"].get("epoch_pictures", 12), len(paths))
    columns: int = min(4, count)
    lines: int = math.ceil(count / columns)
    figure, axes = plt.subplots(lines, columns, figsize=(4.5 * columns, 3.4 * lines),
                                squeeze=False)
    index: int = 0
    chosen: int = 0

    for axis in axes.flat:
        axis.axis("off")
    for index in range(count):
        chosen = index * len(paths) // count
        draw_panel(axes.flat[index], str(paths[chosen]), predictions[chosen], truths[chosen],
                   config)
    figure.suptitle(f"{title}\nGreen dashed boxes are the truth. "
                    "Red boxes are what the model found.")
    save_figure(figure, path)


def render_epoch(paths: list, found: tuple, summary: dict, config: dict, epoch: int) -> None:
    """Draw the results of one validation in "renders/epoch_<number>/".

    Setting "eval.epoch_pictures" to 0 switches these drawings off.
    """
    folder: Path = Path(config["output"]["folder"]) / "renders" / f"epoch_{epoch:03d}"
    names: list = config["data"]["class_names"]
    threshold: float = config["eval"]["score_threshold"]
    title: str = f"Epoch {epoch}, validation: mAP@0.5 = {summary['map50']:.3f}"

    if config["eval"].get("epoch_pictures", 12) < 1:
        return
    plot_pictures(paths, found, config, title, folder / "pictures.jpg")
    plot_pr_curve(summary["curve"], folder / "pr_curve.png")
    plot_class_ap(names, summary, folder / "class_ap.png")
    plot_confusion(confusion_matrix(*found, len(names), threshold), names,
                   folder / "confusion.png")
