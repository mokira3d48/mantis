"""Test the reading of the labels, the splits and the batches."""

from pathlib import Path

import numpy as np
import pytest

from config import load_config
from dataset import (build_loader, list_samples, parse_line, read_label,
                     split_by_source, split_test_set)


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


def test_damaged_pictures_are_skipped(tmp_path: Path) -> None:
    """A broken file, or a picture without label, does not stop the work."""
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    (tmp_path / "images" / "broken.jpg").write_bytes(b"not a picture")
    (tmp_path / "labels" / "broken.txt").write_text("")
    (tmp_path / "images" / "alone.jpg").write_bytes(b"no label")
    (tmp_path / "images" / "good.png").write_bytes(
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x00"
        b"\x00\x00\x00:~\x9bU\x00\x00\x00\nIDATx\x9cc`\x00\x00\x00\x02\x00\x01H\xaf\xa4q"
        b"\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    (tmp_path / "labels" / "good.txt").write_text("")
    assert [path.name for path in list_samples(tmp_path)] == ["good.png"]


def test_copies_of_a_photo_stay_together() -> None:
    """No photo is shared between the two groups."""
    paths: list = [Path(f"photo{index // 3}.rf.{index}.jpg") for index in range(30)]
    training, validation = split_by_source(paths, 0.3, 1)
    seen: set = {path.stem.split(".rf.")[0] for path in training}

    assert len(validation) == 9 and len(training) == 21
    assert not seen & {path.stem.split(".rf.")[0] for path in validation}


def test_a_share_which_leaves_no_final_test_is_refused(toy_root: Path) -> None:
    """With almost the whole test folder for validation, the program stops."""
    data: dict = {"test_data": str(toy_root / "test"), "val_from_test": 0.99, "split_seed": 1}

    with pytest.raises(ValueError, match="final test"):
        split_test_set(data)


def test_batches_have_the_right_shape(toy_config_file: Path, toy_root: Path) -> None:
    """A batch stacks the pictures and keeps one list of boxes per picture."""
    config: dict = load_config(str(toy_config_file))
    paths: list = list_samples(toy_root / "train")
    batch: dict = next(iter(build_loader(paths, config, False)))

    assert batch["images"].shape == (6, 1, 128, 128)
    assert batch["boxes"][0].shape == (2, 4) and batch["labels"][0].shape == (2,)
    assert batch["images"].max() == 1


def test_training_pictures_change(toy_config_file: Path, toy_root: Path) -> None:
    """The same picture is different each time the model studies it."""
    config: dict = load_config(str(toy_config_file))
    loader = build_loader(list_samples(toy_root / "train"), config, True)
    dataset = loader.dataset

    assert not np.array_equal(dataset[0]["image"].numpy(), dataset[0]["image"].numpy())
