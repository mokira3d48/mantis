"""Test the rotation of the checkpoints: only the newest numbered files stay.

    epoch_001  epoch_002  |  epoch_003  epoch_004     last.pt
    <---- deleted ---->   |  <------ kept ------>     always kept
"""

from pathlib import Path

import pytest
import torch

from checkpoint import load_file, remove_old_checkpoints
from config import load_config
from train import fit

NUMBERED = ("epoch_001.pt", "epoch_002.pt", "epoch_003.pt", "epoch_004.pt")
# These files are not numbered checkpoints, so they must never be deleted.
OTHERS = ("last.pt", "epoch_notes.pt")


def files_left(folder: Path, newest: int, keep: int | None) -> set:
    """Create empty files, rotate them and give the names which remain."""
    name: str = ""

    for name in (*NUMBERED, *OTHERS):
        (folder / name).touch()
    remove_old_checkpoints(folder, newest, keep)
    return {path.name for path in folder.iterdir()}


@pytest.mark.parametrize("newest, keep, kept", [
    (4, 2, NUMBERED[2:]),
    (4, 0, ()),
    (4, 9, NUMBERED),
    (4, None, NUMBERED),
    # A file with a higher number than the current epoch is left alone.
    (2, 1, NUMBERED[1:]),
])
def test_only_the_oldest_files_are_deleted(tmp_path: Path, newest: int, keep: int | None,
                                           kept: tuple) -> None:
    """The newest files stay, as do the files which are not numbered."""
    assert files_left(tmp_path, newest, keep) == {*kept, *OTHERS}


def test_a_training_rotates_its_checkpoints(toy_config_file: Path) -> None:
    """After three epochs with two files kept, the first one is gone."""
    config: dict = load_config(str(toy_config_file),
                               ("train.epochs=3", "train.checkpoint.keep=2"))
    folder: Path = Path(config["output"]["folder"]) / "checkpoints"

    fit(config)
    assert sorted(path.name for path in folder.iterdir()) == [
        "epoch_002.pt", "epoch_003.pt", "last.pt"]


@pytest.mark.parametrize("value", ["-1", "many", "true"])
def test_a_wrong_number_is_refused(toy_config_file: Path, value: str) -> None:
    """A wrong value could delete files, so the program stops before training."""
    with pytest.raises(ValueError, match="train.checkpoint.keep"):
        load_config(str(toy_config_file), (f"train.checkpoint.keep={value}",))


def test_an_older_saved_model_is_still_read(tmp_path: Path) -> None:
    """Its cleaning settings are found under "data", as in a new file."""
    path: Path = tmp_path / "old.pt"

    torch.save({"config": {"data": {"split_seed": 42}, "preprocess": {"input_size": 256}}}, path)
    assert load_file(path)["config"] == {
        "data": {"split_seed": 42, "preprocess": {"input_size": 256}}
    }
