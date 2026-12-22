"""Read the pictures and the labels, and build the batches.

    train/images, train/labels --> healthy pictures -----> training (all of them)

    test/images, test/labels   --> healthy pictures --+--> validation (a share)
                                                      +--> final test (the others)

A label file has one line per character, in the YOLO form:
"class centre_x centre_y width height", with values between 0 and 1.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from loguru import logger
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from augment import (change_light, clip_boxes, lose_details, random_matrix,
                     transform_boxes, warp_image)
from preprocess import extract_ink, prepare_picture, read_grey
from progress import progress_bar

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp")


def label_path(image_path: Path) -> Path:
    """Give the label file that belongs to a picture."""
    return image_path.parent.parent / "labels" / f"{image_path.stem}.txt"


def parse_line(line: str) -> list:
    """Read one label line as [class, left, top, right, bottom].

    A few lines of NumPR describe a polygon (a list of corners). In that case
    we take the smallest upright box which holds all the corners.
    """
    parts: list = line.split()
    values: list = [float(value) for value in parts[1:]]
    half_width: float = 0.0
    half_height: float = 0.0

    if len(values) == 4:
        half_width, half_height = values[2] / 2, values[3] / 2
        values = [values[0] - half_width, values[1] - half_height,
                  values[0] + half_width, values[1] + half_height]
    else:
        values = [min(values[0::2]), min(values[1::2]), max(values[0::2]), max(values[1::2])]
    return [float(parts[0]), *values]


def read_label(path: Path) -> np.ndarray:
    """Read a label file as an array with one row per character."""
    rows: list = [parse_line(line) for line in path.read_text().splitlines() if line.strip()]

    return np.array(rows, dtype=np.float32).reshape(-1, 5)


def is_healthy(path: Path) -> bool:
    """Tell whether a picture has a label and can be fully decoded."""
    if not label_path(path).is_file():
        return False
    try:
        with Image.open(path) as image:
            image.draft("L", (256, 256))
            image.load()
    except OSError:
        return False
    return True


def list_samples(folder: Path) -> list:
    """List the healthy pictures of a folder that contains "images" and "labels"."""
    paths: list = sorted(
        path for path in (folder / "images").glob("*") if path.suffix.lower() in IMAGE_SUFFIXES
    )
    checks: list = []
    healthy: list = []

    with ThreadPoolExecutor(max_workers=4) as pool:
        checks = list(progress_bar(pool.map(is_healthy, paths), "Reading pictures", len(paths)))
    healthy = [path for path, good in zip(paths, checks) if good]
    if len(healthy) < len(paths):
        logger.warning(
            f"We skip {len(paths) - len(healthy)} pictures of {folder}, "
            "which are damaged or have no label."
        )
    if not healthy:
        raise FileNotFoundError(f"There is no readable picture in {folder}.")
    return healthy


def read_dataset(folder: str) -> list:
    """List the healthy pictures of a folder named in the settings.

    The path may start with "~", which means the home folder.
    """
    logger.info(f"We read the dataset in {folder}.")
    return list_samples(Path(folder).expanduser())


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
    the final test both call this function, so the two lists never overlap.
    """
    final, validation = split_by_source(read_dataset(data["test_data"]), data["val_from_test"],
                                        data["split_seed"])

    if not final:
        raise ValueError(f"data.val_from_test = {data['val_from_test']} leaves no picture "
                         "for the final test. Use a smaller value.")
    return final, validation


class CharDataset(Dataset):
    """Give cleaned pictures with the boxes and the classes of their characters."""

    def __init__(self, paths: list, config: dict, training: bool) -> None:
        """Keep the list of pictures and read all their labels once.

        When "training" is true, each picture is changed at random.
        """
        self.paths = list(paths)
        self.training = training
        self.settings = config["preprocess"]
        self.augment = {**config["augment"], "size": config["preprocess"]["input_size"]}
        self.labels = [read_label(label_path(path)) for path in self.paths]

    def __len__(self) -> int:
        """Give the number of pictures."""
        return len(self.paths)

    def __getitem__(self, index: int) -> dict:
        """Give one picture, its boxes in pixels of the square and its classes.

        "seconds" is the time used to read and clean this picture.
        """
        start: float = time.perf_counter()
        image: Image.Image = read_grey(self.paths[index], self.settings["input_size"])
        label: np.ndarray = self.labels[index]
        boxes: np.ndarray = label[:, 1:] * np.array(image.size * 2, dtype=np.float32)
        classes: np.ndarray = label[:, 0].astype(np.int64)
        ink: np.ndarray = np.empty(0)

        if self.training:
            ink, boxes, classes = self.changed_sample(image, boxes, classes)
        else:
            ink = prepare_picture(image, self.settings)
        return {"image": torch.from_numpy(ink)[None], "boxes": torch.from_numpy(boxes),
                "labels": torch.from_numpy(classes), "path": str(self.paths[index]),
                "seconds": time.perf_counter() - start}

    def changed_sample(self, image: Image.Image, boxes: np.ndarray, classes: np.ndarray) -> tuple:
        """Make a new random version of a picture and of its boxes."""
        # The seed comes from PyTorch, so each worker and each epoch differ.
        rng: np.random.Generator = np.random.default_rng(int(torch.randint(2**31, (1,))))
        size: int = self.settings["input_size"]
        matrix: np.ndarray = random_matrix(rng, self.augment, *image.size)
        grey: np.ndarray = warp_image(image, matrix, size, int(rng.integers(0, 256)))
        inside: np.ndarray = warp_image(Image.new("L", image.size, 255), matrix, size, 0)
        lit: np.ndarray = change_light(lose_details(grey, rng, self.augment), rng, self.augment)
        ink: np.ndarray = extract_ink(lit, self.settings)
        moved, keep = clip_boxes(transform_boxes(boxes, matrix), size)

        # Everything outside the moved picture is paper, as during the tests.
        return ink * (inside > 0.5), moved[keep], classes[keep]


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
        "seconds": sum(sample["seconds"] for sample in samples),
    }


def build_loader(paths: list, config: dict, training: bool) -> DataLoader:
    """Create the loader that serves the batches.

    The training loader mixes the pictures and drops the last small batch.
    """
    dataset: CharDataset = CharDataset(paths, config, training)
    batch_size: int = config["train"]["batch_size"]
    workers: int = config["train"]["workers"]

    return DataLoader(
        dataset, batch_size=batch_size, shuffle=training, num_workers=workers,
        collate_fn=collate, drop_last=training and len(dataset) > batch_size,
        persistent_workers=workers > 0,
    )
