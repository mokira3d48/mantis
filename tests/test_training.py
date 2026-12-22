"""Test a whole small training, from the settings file to the final test.

    toy pictures --> train 2 epochs --> resume for a 3rd --> final test
"""

import json
from pathlib import Path

import pytest
import torch
from loguru import logger

from checkpoint import load_file
from config import load_config
from evaluate import run_test
from history import read_history
from train import fit


def test_every_file_of_a_training_is_written(toy_config_file: Path,
                                             capsys: pytest.CaptureFixture) -> None:
    """Checkpoints, best model, history and curves appear, and the screen informs."""
    config: dict = load_config(str(toy_config_file))
    folder: Path = Path(config["output"]["folder"])
    messages: list = []
    listener: int = logger.add(messages.append)
    history: list = fit(config)
    shown: str = capsys.readouterr().err
    expected: list = [
        "best.pt", "history.csv", "history.json", "config.yaml", "checkpoints/last.pt",
        "checkpoints/epoch_001.pt", "checkpoints/epoch_002.pt", "plots/losses.png",
        "plots/scores.png", "plots/learning_rate.png",
    ]

    logger.remove(listener)
    assert len(history) == 2 and history == read_history(folder)
    assert "(classifier)" in "".join(messages)
    assert all(label in shown for label in
               ("Reading pictures", "Epoch 1/2 train", "Epoch 2/2 valid"))
    assert all((folder / name).is_file() for name in expected)


def test_a_training_can_be_continued(toy_config_file: Path) -> None:
    """A third epoch starts from the state of the second one."""
    config: dict = load_config(str(toy_config_file))
    folder: Path = Path(config["output"]["folder"])
    state: dict = {}

    fit(config)
    with pytest.raises(FileExistsError):
        fit(config)
    config["train"].update(epochs=3, resume=True)
    assert [row["epoch"] for row in fit(config)] == [1, 2, 3]
    state = load_file(folder / "checkpoints" / "epoch_003.pt")
    assert state["epoch"] == 3 and len(state["history"]) == 3


def test_there_must_be_a_training_to_continue(toy_config_file: Path) -> None:
    """Asking to continue an empty folder gives a clear message."""
    config: dict = load_config(str(toy_config_file), ("train.resume=true",))

    assert config["train"]["resume"] is True
    with pytest.raises(FileNotFoundError, match="train.resume"):
        fit(config)


def test_the_model_learns_the_toy_shapes(toy_config_file: Path) -> None:
    """After a short training, the best model reads the toy pictures.

    This checks that the targets, the decoding and the measures agree.
    """
    config: dict = load_config(str(toy_config_file), ("train.epochs=50",))
    folder: Path = Path(config["output"]["folder"])
    report: dict = {}

    config["augment"].update(scale=[0.9, 1.0], stretch=[1.0, 1.0], rotation=3, shear=0,
                             invert_probability=0.0)
    config["train"].update(ema_decay=0.95, learning_rate=0.01)
    fit(config)
    report = run_test(config, folder / "best.pt")
    assert report["map50"] > 0.7
    assert json.loads((folder / "test" / "report.json").read_text()) == report
    assert (folder / "test" / "confusion.png").is_file()
    assert (folder / "test" / "examples" / "001.png").is_file()


def test_a_saved_file_holds_only_plain_data(toy_config_file: Path) -> None:
    """The best model can be read with the safe loader of PyTorch."""
    config: dict = load_config(str(toy_config_file), ("train.epochs=1",))
    path: Path = Path(config["output"]["folder"]) / "best.pt"

    fit(config)
    assert torch.load(path, weights_only=True)["epoch"] == 1
