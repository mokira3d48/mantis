"""Test the reading of the labels, the splits and the batches."""

from pathlib import Path

import numpy as np
import pytest

from augment import widening
from config import load_config
from dataset import CharDataset, build_loader, split_by_source, split_test_set
from filtering import filter_folder
from labels import parse_line, read_label


def test_a_box_line_is_read() -> None:
    """A centre and a size become the four edges."""
    assert np.allclose(parse_line("3 0.5 0.5 0.2 0.4"), [3, 0.4, 0.3, 0.6, 0.7])


def test_a_polygon_line_becomes_a_box() -> None:
    """The box holds all the corners of the polygon."""
    line: str = "1 0.1 0.2 0.5 0.1 0.6 0.7 0.2 0.8"

    assert np.allclose(parse_line(line), [1, 0.1, 0.1, 0.6, 0.8])


def test_an_empty_label_has_no_row(tmp_path: Path) -> None:
    """A picture without any character is accepted."""
    path: Path = tmp_path / "empty.txt"

    path.write_text("\n")
    assert read_label(path).shape == (0, 5)


def test_copies_of_a_photo_stay_together() -> None:
    """No photo is shared between the two groups."""
    paths: list = [Path(f"photo{index // 3}.rf.{index}.jpg") for index in range(30)]
    training, validation = split_by_source(paths, 0.3, 1)
    seen: set = {path.stem.split(".rf.")[0] for path in training}

    assert len(validation) == 9 and len(training) == 21
    assert not seen & {path.stem.split(".rf.")[0] for path in validation}


def test_a_share_which_leaves_no_final_test_is_refused(toy_root: Path) -> None:
    """With almost the whole test folder for validation, the program stops."""
    data: dict = {"test_data": str(toy_root / "test"), "val_from_test": 0.99, "split_seed": 1,
                  "class_names": ["0", "1"], "filter": {"keep_empty": False}}

    with pytest.raises(ValueError, match="final test"):
        split_test_set(data)


def test_batches_have_the_right_shape(toy_config_file: Path, toy_root: Path) -> None:
    """A batch stacks the pictures and keeps one list of boxes per picture."""
    config: dict = load_config(str(toy_config_file))
    _, paths = filter_folder(config["data"]["train_data"], config["data"])
    batch: dict = next(iter(build_loader(paths, config, False)))

    assert batch["images"].shape == (6, len(config["data"]["preprocess"]["channels"]), 128, 128)
    assert batch["boxes"][0].shape == (2, 4) and batch["labels"][0].shape == (2,)
    assert batch["images"].max() == 1


def test_training_pictures_change(toy_config_file: Path, toy_root: Path) -> None:
    """The same picture is different each time the model studies it."""
    config: dict = load_config(str(toy_config_file))
    _, paths = filter_folder(config["data"]["train_data"], config["data"])
    dataset = build_loader(paths, config, True).dataset

    assert not np.array_equal(dataset[0]["image"].numpy(), dataset[0]["image"].numpy())


def test_a_squashed_picture_is_widened_until_its_characters_look_natural() -> None:
    """In a square picture, characters of width / height 0.25 are widened 2.6 times."""
    label: np.ndarray = np.array([[0, 0.1, 0.3, 0.15, 0.5], [1, 0.4, 0.3, 0.45, 0.5]])

    assert widening(label, 640, 640, 0.65) == pytest.approx(2.6)
    # The same boxes in a wide picture are already natural, and nothing is narrowed.
    assert widening(label, 1920, 640, 0.65) == 1.0
    # A very narrow file is widened 5 times at most.
    assert widening(label, 100, 640, 0.65) == 5.0
    assert widening(label, 640, 640, None) == 1.0
    assert widening(label[:0], 640, 640, 0.65) == 1.0


def test_only_the_training_widens_its_pictures(toy_config_file: Path, toy_root: Path) -> None:
    """The final machine has no boxes, so the validation keeps the pictures."""
    paths: list = sorted((toy_root / "train" / "images").iterdir())
    wanted: tuple = ("data.augment.character_shape=0.65",)
    config: dict = load_config(str(toy_config_file), wanted)
    training: CharDataset = CharDataset(paths, config, True)

    assert max(training.widen) > 1.5 and min(training.widen) >= 1.0
    assert set(CharDataset(paths, config, False).widen) == {1.0}
