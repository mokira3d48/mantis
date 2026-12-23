"""Test the drawings of the pictures which enter the model."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from config import load_config
from dataset import CharDataset
from preprocess import cleaning_size
from samples import describe_boxes, draw_samples, draw_square, take_samples


def toy_dataset(toy_config_file: Path, toy_root: Path, training: bool) -> CharDataset:
    """Give a group of the tiny pictures, for training or not."""
    config: dict = load_config(str(toy_config_file))
    paths: list = sorted((toy_root / "train" / "images").glob("*.png"))

    return CharDataset(paths, config, training)


def test_the_drawn_ink_is_what_the_loader_gives(toy_config_file: Path, toy_root: Path) -> None:
    """Outside training, the drawing shows exactly the values sent to the model."""
    dataset: CharDataset = toy_dataset(toy_config_file, toy_root, False)
    samples: list = take_samples(dataset, 3)
    given: dict = dataset[8]

    name, grey, views, boxes, _ = samples[1]
    assert name == "picture_08.png" and views.shape[1:] == (128, 128)
    assert grey.shape == (cleaning_size(dataset.settings),) * 2
    assert np.array_equal(views, given["image"].numpy())
    assert np.array_equal(boxes, given["boxes"].numpy())


def test_the_drawings_do_not_change_the_training(toy_config_file: Path, toy_root: Path) -> None:
    """The random numbers of the training are the same with or without drawings."""
    dataset: CharDataset = toy_dataset(toy_config_file, toy_root, True)
    before: torch.Tensor = torch.get_rng_state()

    assert len(take_samples(dataset, 40)) == len(dataset)
    assert torch.equal(torch.get_rng_state(), before)


def test_a_square_shows_one_box_for_each_character() -> None:
    """The boxes and the names are drawn, and the smallest box is told."""
    boxes: np.ndarray = np.array([[4.0, 4.0, 10.0, 24.0], [20.0, 4.0, 23.0, 9.0]])
    figure, axis = plt.subplots()

    draw_square(axis, ("one.png", np.zeros((32, 32)), boxes, np.array([1, 0])), "gray", ["0", "1"])
    assert len(axis.patches) == 2
    assert [text.get_text() for text in axis.texts] == ["1", "0"]
    assert axis.get_title() == "one.png\ncharacters: 2, smallest: 3 x 5 pixels"
    assert describe_boxes(np.empty((0, 4))) == "no character"
    plt.close(figure)


@pytest.mark.parametrize("training", [False, True])
def test_the_sheets_are_written(toy_config_file: Path, toy_root: Path, tmp_path: Path,
                                training: bool) -> None:
    """Each group gives one sheet before the cleaning and one for each view."""
    config: dict = load_config(str(toy_config_file),
                               ("data.preprocess.channels=[ink, contrast, edges]",))
    paths: list = sorted((toy_root / "train" / "images").glob("*.png"))
    dataset: CharDataset = CharDataset(paths, config, training)

    draw_samples(dataset, config, tmp_path / "samples", "some")
    assert sorted(path.name for path in (tmp_path / "samples").iterdir()) == [
        "some_contrast.png", "some_edges.png", "some_framed.png", "some_ready.png"]


def test_the_sheets_can_be_switched_off(toy_config_file: Path, toy_root: Path,
                                        tmp_path: Path) -> None:
    """With no picture asked for, nothing at all is written."""
    config: dict = load_config(str(toy_config_file), ("data.sample_pictures=0",))
    dataset: CharDataset = toy_dataset(toy_config_file, toy_root, False)

    draw_samples(dataset, config, tmp_path / "samples", "some")
    assert not (tmp_path / "samples").exists()
