"""Test the two shapes of the pictures which may have been squashed."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import dataset
import reading
from config import load_config
from dataset import CharDataset, natural_widening, squash_factor
from predict import load_reader, read_characters
from preprocess import fit_picture, load_picture, prepare_picture
from reading import surer_reading, sureness
from speed import Stopwatch
from train import fit

FULL = np.array([0, 0, 128, 128], dtype=np.float32)
# With these settings, the training makes no random change to a picture.
STILL = tuple(f"data.augment.{name}" for name in (
    "scale=[1, 1]", "stretch=[1, 1]", "shear=0", "brightness=0", "contrast=0",
    "noise=0", "invert_probability=0", "blur_probability=0"))


def make_found(*scores: float) -> dict:
    """Make a reading with one box for each score."""
    return {"boxes": np.zeros((len(scores), 4), dtype=np.float32),
            "scores": np.array(scores, dtype=np.float32),
            "labels": np.zeros(len(scores), dtype=np.int64)}


def make_config(widen: float) -> dict:
    """Give the few settings which "surer_reading" looks at."""
    return {"eval": {"score_threshold": 0.3},
            "data": {"preprocess": {"input_size": 128, "widen": widen}}}


def test_the_sureness_counts_the_sure_boxes() -> None:
    """A score below the threshold adds nothing."""
    assert sureness(make_found(0.9, 0.5, 0.1), 0.3) == pytest.approx(1.4)
    assert sureness(make_found(), 0.3) == 0


@pytest.mark.parametrize("second, taken", [((0.9, 0.8), True), ((0.4,), False)])
def test_the_surer_reading_is_kept(monkeypatch: pytest.MonkeyPatch, second: tuple,
                                   taken: bool) -> None:
    """The widened reading wins only when the model is surer of it."""
    first: dict = make_found(0.7)
    kept: dict = {}

    monkeypatch.setattr(reading, "read_widened", lambda *values: (make_found(*second), FULL))
    kept = surer_reading(None, "square.png", first, FULL, make_config(2.5), Stopwatch())
    assert (kept is not first) == taken


@pytest.mark.parametrize("widen, frame", [(1.0, FULL), (2.5, np.array([0, 38, 128, 51]))])
def test_some_pictures_are_read_only_once(widen: float, frame: np.ndarray) -> None:
    """Nothing more is read when switched off, or for a rectangular picture."""
    first: dict = make_found(0.7)

    assert surer_reading(None, "none", first, frame, make_config(widen), Stopwatch()) is first


@pytest.mark.parametrize("size, width, widened", [
    ((192, 192), 0.06, True), ((192, 186), 0.06, True),     # narrow characters
    ((192, 192), 0.3, False),                                # natural characters
    ((192, 72), 0.02, False),                                # a rectangular picture
])
def test_the_training_takes_the_natural_shape(size: tuple, width: float, widened: bool) -> None:
    """Only a nearly square picture with narrow characters is widened."""
    shares: np.ndarray = np.array([[0.1, 0.2, 0.1 + width, 0.7]], dtype=np.float32)

    # The box is "width" x 0.5 of the picture.
    expected: float = 0.55 * (0.5 * size[1]) / (width * size[0]) if widened else 1.0

    assert natural_widening(size, shares, {"input_size": 128}) == pytest.approx(expected)
    assert natural_widening(size, shares[:0], {"input_size": 128}) == 1.0
    assert natural_widening(size, shares, {"input_size": 128, "widen": 1.0}) == 1.0


def make_line(angle: float, squash: float) -> np.ndarray:
    """Give the boxes of six characters on a line, tilted and then squashed.

    Each upright character is 11 pixels wide and 20 pixels high.
    """
    cosine: float = np.cos(np.radians(angle))
    sine: float = np.sin(np.radians(angle))
    along: np.ndarray = 14.0 * np.arange(6)
    centres: np.ndarray = 20 + np.stack([along * cosine, along * sine], axis=1)
    half: np.ndarray = np.array([11 * cosine + 20 * sine, 11 * sine + 20 * cosine]) / 2

    return np.concatenate([centres - half, centres + half], axis=1) / [squash, 1, squash, 1]


@pytest.mark.parametrize("angle", [0, 10, 25])
@pytest.mark.parametrize("squash", [1.5, 2.5, 4.0])
def test_the_squash_is_found_from_the_boxes(angle: float, squash: float) -> None:
    """The estimate stays right when the line of writing is tilted."""
    assert squash_factor(make_line(angle, squash)) == pytest.approx(squash, rel=0.02)


@pytest.mark.parametrize("squash, expected", [(1.1, 1.0), (1.3, 1.3), (8.0, 5.0)])
def test_the_widening_stays_within_its_limits(squash: float, expected: float) -> None:
    """An almost natural picture is left as it is, and none is widened too much."""
    shares: np.ndarray = make_line(0, squash) / 200
    size: tuple = (200, 200)

    assert natural_widening(size, shares, {"input_size": 128}) == pytest.approx(expected)


def write_square(folder: Path) -> Path:
    """Write a square picture of noise with one narrow character, as squashed."""
    path: Path = folder / "images" / "square.png"
    noise: np.ndarray = np.random.default_rng(0).integers(0, 256, (640, 640)).astype(np.uint8)

    path.parent.mkdir()
    (folder / "labels").mkdir()
    Image.fromarray(noise).save(path)
    (folder / "labels" / "square.txt").write_text("0 0.5 0.5 0.11 0.5")
    return path


def test_the_new_photo_is_told_the_shape(toy_config_file: Path, tmp_path: Path,
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """The movement of the augmentation follows the widening which is to come."""
    config: dict = load_config(str(toy_config_file), STILL)
    path: Path = write_square(tmp_path)
    real: object = dataset.new_photo
    told: list = []

    monkeypatch.setattr(dataset, "new_photo",
                        lambda *values: told.append(values[3]["widen"]) or real(*values))
    assert CharDataset([path], config, True)[0]["frame"].tolist() == [0, 38, 128, 51]
    assert told == pytest.approx([2.5])


def test_the_training_and_the_second_reading_see_the_same(toy_config_file: Path,
                                                          tmp_path: Path) -> None:
    """A squashed picture is widened in the same way in training and in use."""
    config: dict = load_config(str(toy_config_file), STILL)
    settings: dict = config["data"]["preprocess"]
    path: Path = write_square(tmp_path)
    studied: dict = {}
    wide: Image.Image = None

    studied = CharDataset([path], config, True)[0]
    wide = fit_picture(load_picture(path, settings), settings, 2.5)
    # The picture is cleaned at the size of the model, without any upscaling.
    assert wide.size == (128, 51)
    assert np.array_equal(studied["image"].numpy(), prepare_picture(wide, settings))
    assert studied["frame"].tolist() == [0, 38, 128, 51]
    # Outside the training, the first reading fills the square.
    assert CharDataset([path], config, False)[0]["frame"].tolist() == [0, 0, 128, 128]


def test_a_square_picture_is_read_twice(toy_config_file: Path, toy_root: Path,
                                        tmp_path: Path,
                                        monkeypatch: pytest.MonkeyPatch) -> None:
    """The final machine also reads the second shape, and keeps boxes inside."""
    config: dict = load_config(str(toy_config_file), ("train.epochs=1",))
    path: str = str(tmp_path / "square.png")
    calls: list = []
    real: object = reading.read_widened
    model: torch.nn.Module
    ready: dict = {}

    fit(config)
    Image.open(toy_root / "test" / "images" / "picture_00.png").resize((200, 200)).save(path)
    # A very low score shows boxes even after such a short training.
    config["eval"].update(score_threshold=0.0)
    model, ready = load_reader(config, Path(config["output"]["folder"]) / "best.pt")
    monkeypatch.setattr(reading, "read_widened",
                        lambda *values: calls.append(values) or real(*values))
    assert np.all(read_characters(model, path, ready)["boxes"] <= 200) and len(calls) == 1
