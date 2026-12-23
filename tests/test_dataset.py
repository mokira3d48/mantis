"""Test the reading of the labels, the splits and the batches."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import dataset
from config import load_config
from dataset import CharDataset, build_loader, split_by_source, split_test_set
from filtering import filter_folder
from labels import parse_line, read_label
from preprocess import fit_picture, load_picture, prepare_picture

# With these settings, the training makes no random change to a picture.
STILL = tuple(f"data.augment.{name}" for name in (
    "scale=[1, 1]", "stretch=[1, 1]", "shear=0", "brightness=0", "contrast=0",
    "noise=0", "invert_probability=0", "blur_probability=0"))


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


def write_one_picture(folder: Path, size: tuple) -> Path:
    """Write one noisy picture of this size, with its label file."""
    path: Path = folder / "images" / "one.png"
    noise: np.ndarray = np.random.default_rng(0).integers(0, 256, size[::-1]).astype(np.uint8)

    path.parent.mkdir()
    (folder / "labels").mkdir()
    Image.fromarray(noise).save(path)
    (folder / "labels" / "one.txt").write_text("0 0.5 0.5 0.25 0.5")
    return path


@pytest.mark.parametrize("size", [(300, 90), (90, 300), (200, 200), (640, 640), (200, 195),
                                  (60, 60), (60, 20)])
def test_the_preprocessing_is_the_same_everywhere(toy_config_file: Path, tmp_path: Path,
                                                  size: tuple) -> None:
    """Without random changes, the training gives exactly the values of the tests."""
    config: dict = load_config(str(toy_config_file), STILL)
    settings: dict = config["data"]["preprocess"]
    path: Path = write_one_picture(tmp_path, size)
    studied: dict = CharDataset([path], config, True)[0]
    tested: dict = CharDataset([path], config, False)[0]
    # The steps of the final machine.
    used: np.ndarray = prepare_picture(fit_picture(load_picture(path, settings), settings),
                                       settings)

    assert np.array_equal(studied["image"].numpy(), used)
    assert np.array_equal(tested["image"].numpy(), used)
    assert np.allclose(studied["boxes"].numpy(), tested["boxes"].numpy(), atol=1e-4)
    assert np.array_equal(studied["frame"], tested["frame"])


def test_only_the_training_makes_new_photos(toy_config_file: Path, toy_root: Path,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    """The validation and the final test never call the augmentation."""
    config: dict = load_config(str(toy_config_file))
    paths: list = sorted((toy_root / "train" / "images").iterdir())
    calls: list = []

    monkeypatch.setattr(dataset, "new_photo", lambda *values: calls.append(values) or values)
    assert CharDataset(paths, config, False)[0]["image"].shape == (1, 128, 128)
    assert not calls
