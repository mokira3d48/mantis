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


def test_a_dataset_may_know_only_the_first_classes(toy_config_file: Path,
                                                   tmp_path: Path) -> None:
    """A model may have more outputs than the classes of its pictures."""
    names: Path = tmp_path / "characters.yaml"
    config: dict = {}

    names.write_text("names: ['0', '1', 'a']\n")
    config = load_config(str(toy_config_file), (f"data.classes_file={names}",))
    assert config["data"]["class_names"] == ["0", "1", "a"]


@pytest.mark.parametrize("value", ["0", "1", "1.5", "-0.2", "half", "true"])
def test_a_wrong_validation_share_is_refused(toy_config_file: Path, value: str) -> None:
    """The share must be a number between 0 and 1, without the two ends."""
    with pytest.raises(ValueError, match="val_from_test"):
        load_config(str(toy_config_file), (f"data.val_from_test={value}",))


def test_each_part_of_the_training_has_its_section(toy_config_file: Path) -> None:
    """A setting of the optimiser is changed in the section of the optimiser."""
    change: str = "train.optimizer.learning_rate=0.5"
    config: dict = load_config(str(toy_config_file), (change,))

    assert config["train"]["optimizer"]["learning_rate"] == 0.5


@pytest.mark.parametrize("name", ["train.learning_rate", "train.optimizer.speed", "epochs",
                                  "train.epochs.first", "optimizer.learning_rate"])
def test_a_name_which_leads_nowhere_is_refused(toy_config_file: Path, name: str) -> None:
    """Every part of the name must exist."""
    with pytest.raises(ValueError, match="does not exist"):
        load_config(str(toy_config_file), (f"{name}=1",))


def test_a_setting_left_in_train_is_refused(toy_config_file: Path) -> None:
    """An old line must not be ignored without a word."""
    config: dict = yaml.safe_load(toy_config_file.read_text())

    config["train"]["learning_rate"] = 0.5
    toy_config_file.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="learning_rate"):
        load_config(str(toy_config_file))


def test_a_missing_part_of_the_training_is_named(toy_config_file: Path) -> None:
    """A file without the section of the optimiser gives a clear message."""
    config: dict = yaml.safe_load(toy_config_file.read_text())

    del config["train"]["optimizer"]
    toy_config_file.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="lacks these sections: optimizer"):
        load_config(str(toy_config_file))


def test_the_picture_settings_are_inside_data(toy_config_file: Path) -> None:
    """The cleaning and the random changes are parts of the section "data"."""
    change: str = "data.preprocess.threshold=false"
    config: dict = load_config(str(toy_config_file), (change,))

    assert config["data"]["preprocess"]["threshold"] is False
    assert "shear" in config["data"]["augment"]


def test_a_missing_part_of_data_is_named(toy_config_file: Path) -> None:
    """A file without the section of the cleaning gives a clear message."""
    config: dict = yaml.safe_load(toy_config_file.read_text())

    del config["data"]["preprocess"]
    toy_config_file.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="lacks these sections: preprocess"):
        load_config(str(toy_config_file))


def test_the_choice_about_empty_labels_is_true_or_false(toy_config_file: Path) -> None:
    """Another word would be read as true, so it is refused."""
    with pytest.raises(ValueError, match="keep_empty"):
        load_config(str(toy_config_file), ("data.filter.keep_empty=maybe",))


def test_the_dropout_of_the_classifier_can_be_changed(toy_config_file: Path) -> None:
    """The command line reaches the settings of the classifier."""
    config: dict = load_config(str(toy_config_file), ("model.classifier.dropout=0.3",))

    assert config["model"]["classifier"]["dropout"] == 0.3


@pytest.mark.parametrize("value", ["1", "-0.1", "half", "null"])
def test_a_wrong_dropout_is_refused(toy_config_file: Path, value: str) -> None:
    """The dropout is a share of the neurons, which cannot be all of them."""
    with pytest.raises(ValueError, match="model.classifier.dropout"):
        load_config(str(toy_config_file), (f"model.classifier.dropout={value}",))


def test_the_old_place_of_hidden_is_refused(toy_config_file: Path) -> None:
    """A setting left at its former place is not ignored in silence."""
    config: dict = yaml.safe_load(toy_config_file.read_text())

    config["model"]["hidden"] = 32
    toy_config_file.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="model.classifier.hidden"):
        load_config(str(toy_config_file))


@pytest.mark.parametrize("value", ["1", "-0.1", "half"])
def test_a_wrong_leak_is_refused(toy_config_file: Path, value: str) -> None:
    """The leak is a small share of the number of a neuron."""
    with pytest.raises(ValueError, match="model.classifier.leak"):
        load_config(str(toy_config_file), (f"model.classifier.leak={value}",))


@pytest.mark.parametrize("change", ["train.loss.box_radius=-1", "train.loss.box_radius=1.5"])
def test_a_wrong_learning_help_is_refused(toy_config_file: Path, change: str) -> None:
    """The radius around the centres is checked at the start."""
    with pytest.raises(ValueError, match="box_radius"):
        load_config(str(toy_config_file), (change,))


@pytest.mark.parametrize("value", ["0.5", "wide"])
def test_a_wrong_square_limit_is_refused(toy_config_file: Path, value: str) -> None:
    """The limit of a nearly square picture is a ratio of 1 or more."""
    with pytest.raises(ValueError, match="data.preprocess.square"):
        load_config(str(toy_config_file), (f"data.preprocess.square={value}",))


@pytest.mark.parametrize("value", ["0.5", "wide", "true"])
def test_a_wrong_widening_is_refused(toy_config_file: Path, value: str) -> None:
    """The second shape of a picture is 1 or more times wider."""
    with pytest.raises(ValueError, match="data.preprocess.widen"):
        load_config(str(toy_config_file), (f"data.preprocess.widen={value}",))


@pytest.mark.parametrize("change", [
    "data.preprocess.denoise.diameter=4", "data.preprocess.denoise.diameter=5.0",
    "data.preprocess.denoise.sigma_colour=0", "data.preprocess.denoise.sharpen=-1",
    "data.preprocess.denoise={diameter: 5}", "data.preprocess.clahe.tiles=0",
    "data.preprocess.clahe.clip_limit=-1", "data.preprocess.clahe={tiles: 8}",
    "data.preprocess.closing=0", "data.preprocess.closing=2.5",
])
def test_a_wrong_cleaning_is_refused(toy_config_file: Path, change: str) -> None:
    """The disc of the bilateral filter has an odd side, and no value is too small."""
    with pytest.raises(ValueError, match="data.preprocess.(denoise|clahe|closing)"):
        load_config(str(toy_config_file), (change,))


@pytest.mark.parametrize("change", [
    "train.scheduler.min_learning_rate=4e-5", "train.scheduler.min_learning_rate=1.0",
    "train.scheduler.warmup_start_learning_rate=-0.1", "train.scheduler.warmup_epochs=1.5",
])
def test_a_wrong_scheduler_value_is_refused(toy_config_file: Path, change: str) -> None:
    """The learning rates are between 0 and the highest one, written as numbers."""
    with pytest.raises(ValueError, match="train.scheduler."):
        load_config(str(toy_config_file), (change,))
