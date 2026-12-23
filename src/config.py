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

from hardware import NAMES as DEVICES

SECTIONS = ("data", "model", "train", "eval", "output")
# The section "data" also holds one section for each thing done with the pictures.
DATA_PARTS = ("preprocess", "augment", "filter")
# The section "train" holds these values, and one section for each of its parts.
TRAIN_VALUES = ("epochs", "threads", "seed", "device")
TRAIN_PARTS = ("loader", "optimizer", "scheduler", "ema", "loss", "checkpoint")
# The values of "data.preprocess.denoise" and "clahe" (see "preprocess.py").
DENOISE_VALUES = ("diameter", "sigma_colour", "sigma_space", "sigma_blur", "sharpen")
CLAHE_VALUES = ("clip_limit", "tiles")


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


def check_denoise(steps: object) -> None:
    """Check the settings of the noise removal, which can be left out.

    All the values are above 0, except "sharpen", which may be 0.
    """
    names: str = ", ".join(DENOISE_VALUES)
    wrong: list = []

    if steps is None:
        return
    if not isinstance(steps, dict) or set(steps) != set(DENOISE_VALUES):
        raise ValueError(f"The setting data.preprocess.denoise must hold: {names}.")
    wrong = [name for name, value in steps.items() if type(value) not in (int, float)
             or value < 0 or (value == 0 and name != "sharpen")]
    if wrong:
        raise ValueError("These settings of data.preprocess.denoise are not numbers, or "
                         f"are too small: {', '.join(wrong)}.")
    if type(steps["diameter"]) is not int or steps["diameter"] % 2 == 0:
        raise ValueError("The setting data.preprocess.denoise.diameter must be an odd "
                         "whole number.")


def check_clahe(contrast: object) -> None:
    """Check the settings of the contrast of each area, which can be left out."""
    if contrast is None:
        return
    if not isinstance(contrast, dict) or set(contrast) != set(CLAHE_VALUES):
        raise ValueError(f"The setting data.preprocess.clahe must hold: {', '.join(CLAHE_VALUES)}.")
    if type(contrast["clip_limit"]) not in (int, float) or contrast["clip_limit"] < 0:
        raise ValueError("The setting data.preprocess.clahe.clip_limit must be 0 or more.")
    if type(contrast["tiles"]) is not int or contrast["tiles"] < 1:
        raise ValueError("The setting data.preprocess.clahe.tiles must be a whole number "
                         "which is 1 or more.")


def check_data(data: dict) -> None:
    """Check that the sections about the pictures are inside "data"."""
    missing: list = [name for name in DATA_PARTS if not isinstance(data.get(name), dict)]
    ratio: object = None
    name: str = ""

    if missing:
        raise ValueError(f"The section data lacks these sections: {', '.join(missing)}.")
    if type(data["filter"].get("keep_empty")) is not bool:
        raise ValueError("The setting data.filter.keep_empty must be true or false.")
    if type(data["preprocess"].get("closing", 1)) is not int or data["preprocess"].get("closing", 1) < 1:
        raise ValueError("The setting data.preprocess.closing must be a whole number from 1.")
    check_clahe(data["preprocess"].get("clahe"))
    check_denoise(data["preprocess"].get("denoise"))
    # Both can be left out (see "preprocess.py").
    for name in ("square", "widen"):
        ratio = data["preprocess"].get(name, 1)
        if type(ratio) not in (int, float) or ratio < 1:
            raise ValueError(f"The setting data.preprocess.{name} must be a number which "
                             "is 1 or more.")


def check_learning(loss: dict) -> None:
    """Check the setting which helps the model to give exact boxes.

    "box_radius" can be left out, and it is then 0.
    """
    radius: object = loss.get("box_radius", 0)

    if type(radius) is not int or radius < 0:
        raise ValueError("The setting train.loss.box_radius must be a whole number which "
                         "is 0 or more.")


def check_scheduler(scheduler: dict, highest: float) -> None:
    """Check the settings of the scheduler.

    "highest" is "train.optimizer.learning_rate". The two other learning rates
    can be left out.
    """
    epochs: object = scheduler.get("warmup_epochs")
    rate: object = None
    name: str = ""

    if type(epochs) is not int or epochs < 0:
        raise ValueError("The setting train.scheduler.warmup_epochs must be a whole number "
                         "which is 0 or more.")
    for name in ("warmup_start_learning_rate", "min_learning_rate"):
        rate = scheduler.get(name, 0)
        if type(rate) not in (int, float) or not 0 <= rate <= highest:
            raise ValueError(f"The setting train.scheduler.{name} must be a number between 0 "
                             f"and train.optimizer.learning_rate ({highest}). Write 0.00004 "
                             "or 4.0e-5, because 4e-5 is read as a text.")


def check_classifier(model: dict) -> None:
    """Check the settings of the classifier, which have their own section."""
    classifier: object = model.get("classifier")
    share: object = classifier.get("dropout") if isinstance(classifier, dict) else None
    leak: object = classifier.get("leak", 0.0) if isinstance(classifier, dict) else None

    if "hidden" in model:
        raise ValueError("The setting model.hidden is now model.classifier.hidden.")
    if not isinstance(classifier, dict) or "hidden" not in classifier:
        raise ValueError("The section model.classifier must give hidden and dropout.")
    if type(share) not in (int, float) or not 0 <= share < 1:
        raise ValueError("The setting model.classifier.dropout must be 0 or more, "
                         "and less than 1.")
    if type(leak) not in (int, float) or not 0 <= leak < 1:
        raise ValueError("The setting model.classifier.leak must be 0 or more, "
                         "and less than 1.")


def apply_override(config: dict, override: str) -> None:
    """Change one setting from a text such as "train.optimizer.learning_rate=0.1".

    The dots of the name lead from a section to the sections inside it.
    """
    name, _, text = override.partition("=")
    *sections, key = name.split(".")
    place: object = config
    section: str = ""

    for section in sections:
        place = place.get(section) if isinstance(place, dict) else None
    if not sections or not isinstance(place, dict) or key not in place:
        raise ValueError(f"The setting '{name}' does not exist.")
    place[key] = yaml.safe_load(text)


def read_class_names(path: Path) -> list:
    """Read the list of class names of a "data.yaml" file."""
    return [str(name) for name in read_yaml(path)["names"]]


def check_datasets(data: dict) -> None:
    """Check that both folders exist and number their classes in the same way.

    A dataset may bring its own "data.yaml" next to its folder. Its names must be
    the first names of the classes file, in the same order. Otherwise its labels
    would be read wrongly, so we stop.
    """
    key: str = ""
    folder: Path = Path()
    own_file: Path = Path()
    own: list = []

    for key in ("train_data", "test_data"):
        if not isinstance(data[key], str):
            raise ValueError(f"The setting data.{key} must be the path of one folder.")
        folder = Path(data[key]).expanduser()
        if not folder.is_dir():
            raise FileNotFoundError(f"The dataset folder {folder} does not exist.")
        own_file = folder.parent / "data.yaml"
        own = read_class_names(own_file) if own_file.is_file() else []
        if own != data["class_names"][: len(own)]:
            raise ValueError(f"The class names of {own_file} differ from the classes file.")


def check_train(train: dict) -> None:
    """Check that each part of the training has its section.

    A setting which has no place in "train" is refused, instead of being ignored.
    A learning rate, for example, belongs to "train.optimizer".
    """
    extra: list = [name for name in train if name not in TRAIN_VALUES + TRAIN_PARTS]
    missing: list = [name for name in TRAIN_PARTS if not isinstance(train.get(name), dict)]

    if extra:
        raise ValueError(f"The section train has unknown settings: {', '.join(extra)}.")
    if missing:
        raise ValueError(f"The section train lacks these sections: {', '.join(missing)}.")
    # It can be left out, and it is then "auto".
    if train.get("device", "auto") not in DEVICES:
        raise ValueError(f"The setting train.device must be one of: {', '.join(DEVICES)}.")


def check_rotation(checkpoint: dict) -> None:
    """Check how many checkpoints to keep, because a wrong value deletes files."""
    keep: object = checkpoint.get("keep")

    if keep is not None and (type(keep) is not int or keep < 0):
        raise ValueError("The setting train.checkpoint.keep must be null or a whole "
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
    check_data(config["data"])
    check_classifier(config["model"])
    check_train(config["train"])
    check_scheduler(config["train"]["scheduler"], config["train"]["optimizer"]["learning_rate"])
    check_learning(config["train"]["loss"])
    check_rotation(config["train"]["checkpoint"])
    check_split(config["data"])
    config["data"]["class_names"] = read_class_names(
        Path(config["data"]["classes_file"]).expanduser()
    )
    check_datasets(config["data"])
    return config
