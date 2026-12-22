"""Test the reading of the settings file."""

from pathlib import Path

import pytest
import yaml

from config import load_config


def test_settings_and_class_names_are_read(toy_config_file: Path) -> None:
    """The classes come from the classes file and each dataset is one folder."""
    config: dict = load_config(str(toy_config_file))

    assert config["data"]["class_names"] == ["0", "1"]
    assert config["data"]["train_data"].endswith("train")
    assert config["data"]["test_data"].endswith("test")


def test_a_list_of_datasets_is_refused(toy_config_file: Path) -> None:
    """A dataset setting which is not one path gives a clear message."""
    with pytest.raises(ValueError, match="path of one folder"):
        load_config(str(toy_config_file), ("data.train_data={toy: somewhere}",))


def test_a_setting_can_be_changed(toy_config_file: Path) -> None:
    """A value given on the command line replaces the value of the file."""
    config: dict = load_config(str(toy_config_file), ("train.epochs=7",))

    assert config["train"]["epochs"] == 7


def test_unknown_setting_is_refused(toy_config_file: Path) -> None:
    """A spelling mistake does not pass silently."""
    with pytest.raises(ValueError, match="does not exist"):
        load_config(str(toy_config_file), ("train.epoch=7",))


def test_missing_section_is_refused(tmp_path: Path) -> None:
    """A file without all its sections gives a clear message."""
    path: Path = tmp_path / "short.yaml"

    path.write_text("data: {}\n")
    with pytest.raises(ValueError, match="lacks these sections"):
        load_config(str(path))


def test_datasets_with_other_classes_are_refused(toy_config_file: Path, tmp_path: Path) -> None:
    """A dataset which numbers its classes in another way is rejected."""
    other: Path = tmp_path / "other" / "train"
    text: str = toy_config_file.read_text()
    config: dict = yaml.safe_load(text)

    other.mkdir(parents=True)
    (other.parent / "data.yaml").write_text("names: ['1', '0']\n")
    config["data"]["test_data"] = str(other)
    toy_config_file.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="differ"):
        load_config(str(toy_config_file))


@pytest.mark.parametrize("value", ["0", "1", "1.5", "-0.2", "half", "true"])
def test_a_wrong_validation_share_is_refused(toy_config_file: Path, value: str) -> None:
    """The share must be a number between 0 and 1, without the two ends."""
    with pytest.raises(ValueError, match="val_from_test"):
        load_config(str(toy_config_file), (f"data.val_from_test={value}",))
