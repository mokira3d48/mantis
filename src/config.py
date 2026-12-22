"""Read the settings of an experiment from a YAML file.

    configs/numpr.yaml --->  load_config()  --->  one dictionary for all modules
    classes file ------------------^              (it also holds the class names)

The training pictures and the test pictures are in two folders:

    data:
      train_data: "a folder which holds images and labels"
      test_data:  "another folder of the same kind"
      val_from_test: 0.5   # the share of the test folder used for validation
"""

from pathlib import Path

import yaml

SECTIONS = ("data", "preprocess", "augment", "model", "train", "loss", "eval", "output")


def read_yaml(path: Path) -> dict:
    """Return the content of one YAML file, which must be a dictionary."""
    content: object = yaml.safe_load(path.read_text(encoding="utf-8"))

    if not isinstance(content, dict):
        raise ValueError(f"The file {path} does not contain a dictionary.")
    return content


def check_sections(config: dict, path: Path) -> None:
    """Stop with a clear message when a section of the settings is missing."""
    missing: list = [name for name in SECTIONS if name not in config]

    if missing:
        raise ValueError(f"The file {path} lacks these sections: {', '.join(missing)}.")


def apply_override(config: dict, override: str) -> None:
    """Change one setting from a text such as "train.epochs=5"."""
    name, _, text = override.partition("=")
    section, _, key = name.partition(".")

    if section not in config or key not in config[section]:
        raise ValueError(f"The setting '{name}' does not exist.")
    config[section][key] = yaml.safe_load(text)


def read_class_names(path: Path) -> list:
    """Read the list of class names of a "data.yaml" file."""
    return [str(name) for name in read_yaml(path)["names"]]


def check_datasets(data: dict) -> None:
    """Check that both folders exist and number their classes in the same way.

    A dataset may bring its own "data.yaml" next to its folder. If its names
    differ, its labels would be read wrongly, so we stop.
    """
    key: str = ""
    folder: Path = Path()
    own_file: Path = Path()

    for key in ("train_data", "test_data"):
        if not isinstance(data[key], str):
            raise ValueError(f"The setting data.{key} must be the path of one folder.")
        folder = Path(data[key]).expanduser()
        if not folder.is_dir():
            raise FileNotFoundError(f"The dataset folder {folder} does not exist.")
        own_file = folder.parent / "data.yaml"
        if own_file.is_file() and read_class_names(own_file) != data["class_names"]:
            raise ValueError(f"The class names of {own_file} differ from the classes file.")


def check_rotation(train: dict) -> None:
    """Check how many checkpoints to keep, because a wrong value deletes files."""
    keep: object = train.get("keep_checkpoints")

    if keep is not None and (type(keep) is not int or keep < 0):
        raise ValueError("The setting train.keep_checkpoints must be null or a whole "
                         "number which is 0 or more.")


def check_split(data: dict) -> None:
    """Check the share of the test pictures which is used for validation.

    0 and 1 are refused, because one of the two groups would have no picture.
    """
    share: object = data.get("val_from_test")

    if type(share) not in (int, float) or not 0 < share < 1:
        raise ValueError("The setting data.val_from_test must be a number between 0 and 1, "
                         "such as 0.5.")


def load_config(path: str, overrides: tuple = ()) -> dict:
    """Load the settings, apply the overrides and add the class names.

    The class names come from the file named by "data.classes_file", so the
    number of classes always agrees with the labels.
    """
    config: dict = read_yaml(Path(path))
    override: str = ""

    check_sections(config, Path(path))
    for override in overrides:
        apply_override(config, override)
    check_rotation(config["train"])
    check_split(config["data"])
    config["data"]["class_names"] = read_class_names(
        Path(config["data"]["classes_file"]).expanduser()
    )
    check_datasets(config["data"])
    return config
