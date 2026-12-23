"""Read the pictures and the labels, and build the batches.

    train/images, train/labels --> filter ---------> training (all which is kept)

    test/images, test/labels   --> split, filter --+--> validation (a share)
                                                   +--> final test (the others)

The filter is written in "filtering.py" and the label files are read by "labels.py".
"""

import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from augment import clip_boxes, new_photo
from filtering import filter_folder
from hardware import choose_device
from labels import label_path, read_label
from preprocess import (NEARLY_SQUARE, WIDENING, fit_picture, frame_of, is_nearly_square,
                        load_picture, load_size, prepare_picture)

# The width of an upright character is about this share of its height.
NATURAL_SHAPE = 0.55
# A nearly square picture is never widened more than this many times.
WIDEST = 5.0
# Below this widening, a square picture looks natural enough to stay as it is.
ALMOST_NATURAL = 1.2


def line_slope(boxes: np.ndarray) -> float:
    """Give the usual slope of the lines of writing, without its sign.

    Each box is joined to the next box on its right on the same line:

        [B]--[G]--[6]            a level line: the slope is 0

        [B]
           `--[G]                a tilted line: the slope is not 0
                 `--[6]
    """
    centres: np.ndarray = (boxes[:, :2] + boxes[:, 2:]) / 2
    height: float = float(np.median(boxes[:, 3] - boxes[:, 1]))
    # "steps[i, j]" goes from the centre of box i to the centre of box j.
    steps: np.ndarray = centres[None] - centres[:, None]
    right: np.ndarray = (steps[..., 0] > 0) & (np.abs(steps[..., 1]) < 0.6 * height)
    nearest: np.ndarray = np.where(right, steps[..., 0], np.inf).argmin(axis=1)
    chosen: np.ndarray = steps[np.arange(len(boxes)), nearest][right.any(axis=1)]

    return abs(float(np.median(chosen[:, 1] / chosen[:, 0]))) if len(chosen) else 0.0


def squash_factor(boxes: np.ndarray) -> float:
    """Estimate how many times a picture was made narrower, from its boxes.

    "boxes" are in pixels. An upright character has the natural shape. The box of
    a tilted character is wider, so the tilt must be taken into account:

        upright (w x h)      tilted by the angle a
          +----+               +--------+
          | B  |               |   / B /|     width  = w cos a + h sin a
          |    |               |  /   / |     height = w sin a + h cos a
          +----+               +--------+
    """
    sides: np.ndarray = np.maximum(boxes[:, 2:] - boxes[:, :2], 1e-6)
    shape: float = float(np.median(sides[:, 0] / sides[:, 1]))
    slope: float = line_slope(boxes)
    factor: float = NATURAL_SHAPE / shape
    angle: float = 0.0
    expected: float = 0.0

    # The angle depends on the factor, so both are refined a few times.
    for _ in range(6):
        # Widening a picture flattens the slopes of its lines.
        angle = math.atan(min(slope / max(factor, 1.0), 0.8))
        expected = ((NATURAL_SHAPE * math.cos(angle) + math.sin(angle))
                    / (NATURAL_SHAPE * math.sin(angle) + math.cos(angle)))
        factor = expected / shape
    return factor


def natural_widening(size: tuple, shares: np.ndarray, settings: dict) -> float:
    """Choose how much to widen a training picture: only the training can.

    "size" is (width, height) of the loaded picture, and "shares" holds its boxes
    as shares of it. The result is between 1 and "WIDEST":

        narrow characters, as squashed       ||||   -->  B G 6 1   widened
        characters of a natural shape        B G 6 1             left as they are

    Pictures were squashed by very different amounts, so each one gets its own
    value. Only a nearly square picture can be widened.
    """
    factor: float = 1.0

    if (settings.get("widen", WIDENING) == 1 or not len(shares)
            or not is_nearly_square(size, settings)):
        return 1.0
    factor = min(squash_factor(shares * np.tile(size, 2)), WIDEST)
    return factor if factor >= ALMOST_NATURAL else 1.0


def source_name(path: Path) -> str:
    """Give the name of the original photo of a picture.

    The part after ".rf." only tells apart several copies of the same photo.
    """
    return path.stem.split(".rf.")[0]


def split_by_source(paths: list, fraction: float, seed: int) -> tuple:
    """Separate the pictures into two groups: the others, and a chosen share.

    All the copies of one photo go to the same group, so that a photo which
    chooses the model is never used again to test it.
    """
    sources: list = sorted({source_name(path) for path in paths})
    order: np.ndarray = np.random.default_rng(seed).permutation(len(sources))
    count: int = max(1, round(len(sources) * fraction))
    chosen: set = {sources[index] for index in order[:count]}

    return ([path for path in paths if source_name(path) not in chosen],
            [path for path in paths if source_name(path) in chosen])


def split_test_set(data: dict) -> tuple:
    """Share the test folder between the final test and the validation.

        test folder --+--> validation: the share "val_from_test", used in training
                      +--> final test: all the other pictures, kept until the end

    The result is (final test pictures, validation pictures). The training and
    the final test both call this function, so the two lists never overlap. The
    photos are shared first and filtered afterwards, so the filter moves none.
    """
    readable, kept = filter_folder(data["test_data"], data)
    good: set = set(kept)
    final, validation = split_by_source(readable, data["val_from_test"], data["split_seed"])
    final = [path for path in final if path in good]
    validation = [path for path in validation if path in good]

    if not final or not validation:
        raise ValueError(f"data.val_from_test = {data['val_from_test']} leaves no picture "
                         "for the final test or for the validation. Choose another value.")
    return final, validation


class CharDataset(Dataset):
    """Give cleaned pictures with the boxes and the classes of their characters."""

    def __init__(self, paths: list, config: dict, training: bool) -> None:
        """Keep the list of pictures and read all their labels once.

        When "training" is true, each picture is changed at random.
        """
        self.paths = list(paths)
        self.training = training
        self.settings = config["data"]["preprocess"]
        # The new photos of the training have the size of a loaded picture.
        self.augment = {**config["data"]["augment"], "size": load_size(self.settings),
                        "square": self.settings.get("square", NEARLY_SQUARE)}
        self.labels = [read_label(label_path(path)) for path in self.paths]

    def __len__(self) -> int:
        """Give the number of pictures."""
        return len(self.paths)

    def __getitem__(self, index: int) -> dict:
        """Give one picture, its boxes in pixels of the square and its classes.

        "frame" tells where the picture is in the square (see "frame_of").
        "seconds" is the time used to read and clean this picture.
        """
        start: float = time.perf_counter()
        grey, views, boxes, classes = self.read_stages(index)

        return {"image": torch.from_numpy(views), "boxes": torch.from_numpy(boxes),
                "labels": torch.from_numpy(classes), "path": str(self.paths[index]),
                "frame": frame_of(grey.shape, self.settings),
                "seconds": time.perf_counter() - start}

    def read_stages(self, index: int) -> tuple:
        """Give the two stages of one picture, with its boxes and its classes.

            file --> loaded grey --> [new photo] --> preprocessing --> views
                                     training only   shape, cleaning,
                                                     threshold, margins

        The result is (grey picture, views, boxes, classes). The grey picture fits the
        square of the cleaning: it fills it when the picture is nearly square, and
        one of its sides is shorter otherwise. The views are full squares of the
        size of the model, with the picture in the middle, and the boxes are given
        in their pixels.

        Only the new photo is special to the training. It comes before all the
        preprocessing, which is the same everywhere. A nearly square picture may
        have been squashed (see "preprocess.py"): the training computes its
        widening from its boxes (see "natural_widening"), and the others start
        with the picture as it is. The new photo is told that widening, so that
        it slants the writing as it would slant a real plate.
        """
        picture: Image.Image = load_picture(self.paths[index], self.settings)
        shares: np.ndarray = self.labels[index][:, 1:]
        classes: np.ndarray = self.labels[index][:, 0].astype(np.int64)
        # The boxes of the file tell the shape before the new photo turns them.
        widen: float = (natural_widening(picture.size, shares, self.settings)
                        if self.training else 1.0)
        fitted: Image.Image = None
        frame: np.ndarray = None
        boxes: np.ndarray = None

        if self.training:
            picture, shares = self.changed_picture(picture, shares, widen)
        fitted = fit_picture(picture, self.settings, widen)
        frame = frame_of(fitted.size[::-1], self.settings)
        boxes = (shares * np.tile(frame[2:], 2)).astype(np.float32)
        if self.training:
            boxes, classes = self.visible_boxes(boxes, classes, frame)
        # The boxes follow the picture into the middle of the square.
        return (np.asarray(fitted, dtype=np.float32) / 255.0,
                prepare_picture(fitted, self.settings), boxes + np.tile(frame[:2], 2), classes)

    def changed_picture(self, picture: Image.Image, shares: np.ndarray, widen: float) -> tuple:
        """Make a random new photo of a loaded picture, before any preprocessing.

        "widen" is the widening which the preprocessing will give to the photo.
        The photo is not widened here: the value only guides its slant (see
        "linear_part" in "augment.py").
        The result is (photo, boxes as shares of the photo).
        """
        # The seed comes from PyTorch, so each worker and each epoch differ.
        rng: np.random.Generator = np.random.default_rng(int(torch.randint(2**31, (1,))))

        return new_photo(picture, shares, rng, {**self.augment, "widen": widen})

    def visible_boxes(self, boxes: np.ndarray, classes: np.ndarray, frame: np.ndarray) -> tuple:
        """Keep the characters which can still be read in a new photo.

        "boxes" are in pixels of the model, counted from the corner of the picture.
        """
        clipped, keep = clip_boxes(boxes, self.settings["input_size"], frame[2:])

        return clipped[keep], classes[keep]


def collate(samples: list) -> dict:
    """Group several samples into one batch.

    The pictures are stacked, but the boxes stay in lists because every
    picture has its own number of characters.
    """
    return {
        "images": torch.stack([sample["image"] for sample in samples]),
        "boxes": [sample["boxes"] for sample in samples],
        "labels": [sample["labels"] for sample in samples],
        "paths": [sample["path"] for sample in samples],
        "frames": [sample["frame"] for sample in samples],
        "seconds": sum(sample["seconds"] for sample in samples),
    }


def build_loader(paths: list, config: dict, training: bool) -> DataLoader:
    """Create the loader that serves the batches.

    The training loader mixes the pictures and drops the last small batch.
    """
    dataset: CharDataset = CharDataset(paths, config, training)
    batch_size: int = config["train"]["loader"]["batch_size"]
    workers: int = config["train"]["loader"]["workers"]

    return DataLoader(
        dataset, batch_size=batch_size, shuffle=training, num_workers=workers,
        collate_fn=collate, drop_last=training and len(dataset) > batch_size,
        persistent_workers=workers > 0,
        # Memory which the system cannot move is copied faster to a graphics card.
        pin_memory=choose_device(config["train"].get("device", "auto")).type == "cuda",
    )
