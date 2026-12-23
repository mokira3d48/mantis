"""Read the pictures and the labels, and build the batches.

    train/images, train/labels --> filter ---------> training (all which is kept)

    test/images, test/labels   --> split, filter --+--> validation (a share)
                                                   +--> final test (the others)

The filter is written in "filtering.py" and the label files are read by "labels.py".
"""

import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from augment import (change_light, clip_boxes, lose_details, random_matrix,
                     transform_boxes, warp_image, widening)
from filtering import filter_folder
from labels import label_path, read_label
from preprocess import (cleaning_size, extract_ink, frame_of, prepare_picture, read_grey,
                        shrink, stack_views)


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


def widening_of(path: Path, label: np.ndarray, shape: float | None) -> float:
    """Tell how many times one training picture must be widened.

    Only the head of the file is read, which gives the size of the picture.
    """
    if not shape:
        return 1.0
    with Image.open(path) as image:
        return widening(label, *image.size, shape)


class CharDataset(Dataset):
    """Give cleaned pictures with the boxes and the classes of their characters."""

    def __init__(self, paths: list, config: dict, training: bool) -> None:
        """Keep the list of pictures and read all their labels once.

        When "training" is true, each picture is changed at random.
        """
        self.paths = list(paths)
        self.training = training
        self.settings = config["data"]["preprocess"]
        self.augment = {**config["data"]["augment"], "size": cleaning_size(self.settings)}
        self.labels = [read_label(label_path(path)) for path in self.paths]
        # Only the training widens the pictures: the final machine has no boxes.
        shape: float | None = self.augment.get("character_shape") if training else None
        self.widen = [widening_of(path, label, shape)
                      for path, label in zip(self.paths, self.labels)]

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

            file --> [framing] --> grey picture --> [cleaning] --> views for the network

        The result is (grey picture, views, boxes, classes). The grey picture has the
        size of the cleaning, which is "detail" times the size of the model. A
        training picture is changed at random during the framing, and its grey
        picture fills the whole square. Another grey picture is only resized, so one
        of its sides can be shorter than the square. The views are full squares of
        the size of the model, and the boxes are given in their pixels.
        """
        image: Image.Image = read_grey(self.paths[index], cleaning_size(self.settings),
                                       self.widen[index])
        label: np.ndarray = self.labels[index]
        boxes: np.ndarray = label[:, 1:] * np.array(image.size * 2, dtype=np.float32)
        classes: np.ndarray = label[:, 0].astype(np.int64)
        grey: np.ndarray = np.empty(0)

        if self.training:
            return self.changed_sample(image, boxes, classes)
        grey = np.asarray(image, dtype=np.float32) / 255.0
        # The boxes follow the picture into the middle of the square.
        boxes = boxes / self.settings.get("detail", 1)
        boxes = boxes + np.tile(frame_of(grey.shape, self.settings)[:2], 2)
        return grey, prepare_picture(image, self.settings), boxes, classes

    def changed_sample(self, image: Image.Image, boxes: np.ndarray, classes: np.ndarray) -> tuple:
        """Make a new random version of a picture and of its boxes.

        The result has the same four parts as the one of "read_stages".
        """
        # The seed comes from PyTorch, so each worker and each epoch differ.
        rng: np.random.Generator = np.random.default_rng(int(torch.randint(2**31, (1,))))
        size: int = cleaning_size(self.settings)
        detail: int = self.settings.get("detail", 1)
        matrix: np.ndarray = random_matrix(rng, self.augment, *image.size)
        grey: np.ndarray = warp_image(image, matrix, size, int(rng.integers(0, 256)))
        inside: np.ndarray = warp_image(Image.new("L", image.size, 255), matrix, size, 0)
        lit: np.ndarray = change_light(lose_details(grey, rng, self.augment), rng, self.augment)
        paper: np.ndarray = (inside > 0.5).astype(np.float32)
        ink: np.ndarray = shrink(extract_ink(lit, self.settings) * paper, detail)
        moved, keep = clip_boxes(transform_boxes(boxes, matrix) / detail,
                                 self.settings["input_size"])

        # Everything outside the moved picture is paper, as during the tests.
        return lit, stack_views(lit, paper, ink, self.settings), moved[keep], classes[keep]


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
    )
