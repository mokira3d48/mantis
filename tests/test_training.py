"""Test a whole small training, from the settings file to the final test.

    toy pictures --> train 2 epochs --> resume for a 3rd --> final test
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger

import train
from checkpoint import load_file
from config import load_config
from dataset import split_test_set
from engine import truths_of
from evaluate import run_test
from history import read_history
from train import fit, prepare_data


def fit_from_scratch(config: dict, root: Path) -> list:
    """Train after removing the caches of the pictures.

    So the pictures are read again, with their progress bar, even when an earlier
    test has already written the caches.
    """
    cache: Path = Path()

    for cache in root.glob("*/cache.json"):
        cache.unlink()
    return fit(config)


def test_every_file_of_a_training_is_written(toy_config_file: Path, toy_root: Path,
                                             capsys: pytest.CaptureFixture) -> None:
    """Checkpoints, best model, history and curves appear, and the screen informs."""
    config: dict = load_config(str(toy_config_file))
    folder: Path = Path(config["output"]["folder"])
    messages: list = []
    listener: int = logger.add(messages.append)
    history: list = fit_from_scratch(config, toy_root)
    shown: str = capsys.readouterr().err
    expected: list = [
        "best.pt", "history.csv", "history.json", "config.yaml", "checkpoints/last.pt",
        "checkpoints/epoch_001.pt", "checkpoints/epoch_002.pt", "plots/losses.png",
        "plots/scores.png", "plots/learning_rate.png",
    ]
    # The first epoch is always the best so far, so it is always drawn.
    renders: list = [f"renders/epoch_001/{name}" for name in
                     ("pictures/000.jpg", "pr_curve.png", "class_ap.png", "confusion.png")]

    logger.remove(listener)
    assert len(history) == 2 and history == read_history(folder)
    assert "(classifier)" in "".join(messages)
    assert all(label in shown for label in
               ("Reading pictures", "Epoch 1/2 train", "Epoch 2/2 valid", "fps="))
    assert history[0]["train_fps"] > 0 and history[0]["train_decode_ms"] == 0
    assert min(history[0][f"val_{name}"] for name in
               ("fps", "prepare_ms", "model_ms", "decode_ms")) > 0
    assert all((folder / name).is_file() for name in expected + renders)


def test_a_training_can_be_continued(toy_config_file: Path) -> None:
    """A third epoch starts from the state of the second one."""
    config: dict = load_config(str(toy_config_file))
    folder: Path = Path(config["output"]["folder"])
    state: dict = {}

    fit(config)
    with pytest.raises(FileExistsError):
        fit(config)
    config["train"]["epochs"], config["train"]["checkpoint"]["resume"] = 3, True
    assert [row["epoch"] for row in fit(config)] == [1, 2, 3]
    state = load_file(folder / "checkpoints" / "epoch_003.pt")
    assert state["epoch"] == 3 and len(state["history"]) == 3


def test_a_new_training_starts_when_there_is_none(toy_config_file: Path) -> None:
    """Asking to continue an empty folder gives a warning, not an error."""
    changes: tuple = ("train.checkpoint.resume=true", "train.epochs=1")
    config: dict = load_config(str(toy_config_file), changes)
    messages: list = []
    listener: int = logger.add(messages.append)
    history: list = fit(config)

    logger.remove(listener)
    assert [row["epoch"] for row in history] == [1]
    assert "so a new training starts" in "".join(messages)


@pytest.mark.parametrize("resume", ["true", "false"])
def test_results_without_a_checkpoint_are_kept(toy_config_file: Path, resume: str) -> None:
    """A new training starts, and the older best model is moved aside."""
    changes: tuple = (f"train.checkpoint.resume={resume}", "train.epochs=1")
    config: dict = load_config(str(toy_config_file), changes)
    folder: Path = Path(config["output"]["folder"])
    history: list = []

    (folder / "test").mkdir(parents=True)
    (folder / "best.pt").write_text("precious")
    history = fit(config)
    # The final tests of the older model move away with it.
    assert not (folder / "test").exists() and len(list(folder.glob("previous_*/test"))) == 1
    assert [row["epoch"] for row in history] == [1] and (folder / "best.pt").is_file()
    assert [path.read_text() for path in folder.glob("previous_*/best.pt")] == ["precious"]


def test_a_numbered_checkpoint_is_enough_to_continue(toy_config_file: Path) -> None:
    """Without "last.pt", the newest numbered file is used."""
    config: dict = load_config(str(toy_config_file))

    fit(config)
    (Path(config["output"]["folder"]) / "checkpoints" / "last.pt").unlink()
    config["train"]["epochs"], config["train"]["checkpoint"]["resume"] = 3, True
    assert [row["epoch"] for row in fit(config)] == [1, 2, 3]


def test_the_validation_comes_from_the_test_folder(toy_config_file: Path,
                                                   toy_root: Path) -> None:
    """Every training picture is learned, and the test folder is shared in two."""
    config: dict = load_config(str(toy_config_file))
    training, validation = prepare_data(config)
    final, chosen = split_test_set(config["data"])

    assert len(training.dataset) == 24 and len(validation.dataset) == len(final) == 8
    assert all(path.parent.parent == toy_root / "train" for path in training.dataset.paths)
    assert all(path.parent.parent == toy_root / "test" for path in chosen)
    assert validation.dataset.paths == chosen
    assert not set(final) & set(chosen)


def test_the_renders_show_the_validation_pictures(toy_config_file: Path, toy_root: Path,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    """The pictures which are drawn are those taken from the test folder."""
    config: dict = load_config(str(toy_config_file), ("train.epochs=1",))
    drawn: list = []

    monkeypatch.setattr(train, "render_epoch", lambda paths, *others: drawn.extend(paths))
    fit(config)
    assert drawn == split_test_set(config["data"])[1]
    assert all(path.parent.parent == toy_root / "test" for path in drawn)


class ChosenScores:
    """Replace "validate", and give to each epoch a score chosen by a test."""

    def __init__(self, scores: list) -> None:
        """Remember the scores, and the real validation."""
        self.scores: list = list(scores)
        self.real = train.validate

    def __call__(self, *arguments) -> tuple:
        """Run the real validation, then give it the next score of the list."""
        results: tuple = self.real(*arguments)

        results[1]["map50_95"] = self.scores.pop(0)
        return results


def test_the_renders_are_drawn_only_after_a_gain(toy_config_file: Path,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """An epoch which does not beat the best score draws nothing."""
    config: dict = load_config(str(toy_config_file), ("train.epochs=4",))
    best: Path = Path(config["output"]["folder"]) / "best.pt"
    drawn: list = []
    successes: list = []
    listener: int = logger.add(successes.append, format="{message}",
                               filter=lambda record: record["level"].name == "SUCCESS")

    # Epoch 2 only equals the best score, and epoch 4 is worse.
    monkeypatch.setattr(train, "validate", ChosenScores([0.2, 0.2, 0.3, 0.1]))
    monkeypatch.setattr(train, "render_epoch", lambda *values: drawn.append(values[-1]))
    fit(config)
    logger.remove(listener)
    assert drawn == [1, 3] and len(successes) == 2
    assert load_file(best)["epoch"] == 3


def test_the_training_command_keeps_a_dated_log(toy_config_file: Path,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    """"train.log" holds the messages, each one with its date and time."""
    config: dict = load_config(str(toy_config_file))
    record: Path = Path(config["output"]["folder"]) / "train.log"
    words: list = ["train.py", "--config", str(toy_config_file), "--set", "train.epochs=1"]
    line: str = (r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d info    \[checkpoint\]: "
                 r"The checkpoint of epoch 1 was saved successfully\.$")

    monkeypatch.setattr(sys, "argv", words)
    train.main()
    assert re.search(line, record.read_text(encoding="utf-8"), re.MULTILINE)


def test_a_training_can_start_from_a_saved_model(toy_config_file: Path,
                                                 tmp_path: Path) -> None:
    """The start is measured and saved in best.pt before any learning."""
    config: dict = load_config(str(toy_config_file), ("train.epochs=1",))
    first: Path = Path(config["output"]["folder"]) / "best.pt"
    messages: list = []
    listener: int = 0

    fit(config)
    config["train"]["checkpoint"]["start_from"] = str(first)
    config["output"]["folder"] = str(tmp_path / "second")
    listener = logger.add(messages.append)
    fit(config)
    logger.remove(listener)
    assert "The model starts with the numbers learned in" in "".join(messages)
    assert "Before any learning" in "".join(messages)
    assert (tmp_path / "second" / "best.pt").is_file()


def test_a_new_share_is_handled_after_a_training(toy_config_file: Path) -> None:
    """The old best score is forgotten, and the final test follows best.pt."""
    config: dict = load_config(str(toy_config_file), ("train.epochs=1",))
    best: Path = Path(config["output"]["folder"]) / "best.pt"
    messages: list = []
    listener: int = 0

    fit(config)
    # best.pt remembers a share of 0.5, so 8 pictures are left and not 12.
    config["data"]["val_from_test"] = 0.25
    assert run_test(config, best)["pictures"] == 8
    config["train"]["epochs"], config["train"]["checkpoint"]["resume"] = 2, True
    listener = logger.add(messages.append)
    fit(config)
    logger.remove(listener)
    assert "best score is forgotten" in "".join(messages)
    assert load_file(best)["epoch"] == 2


def test_the_model_learns_the_toy_shapes(toy_config_file: Path) -> None:
    """After a short training, the best model reads the toy pictures.

    This checks that the targets, the decoding and the measures agree.
    """
    config: dict = load_config(str(toy_config_file), ("train.epochs=50",))
    folder: Path = Path(config["output"]["folder"])
    report: dict = {}

    config["data"]["augment"].update(scale=[0.9, 1.0], stretch=[1.0, 1.0], shear=0,
                             invert_probability=0.0)
    config["train"]["ema"]["decay"] = 0.95
    config["train"]["optimizer"]["learning_rate"] = 0.01
    fit(config)
    report = run_test(config, folder / "best.pt")
    assert report["map50"] > 0.7 and report["speed"]["fps"] > 0
    assert json.loads((folder / "test" / "report.json").read_text()) == report
    assert (folder / "test" / "confusion.png").is_file()
    assert (folder / "test" / "examples" / "001.png").is_file()
    assert (folder / "samples" / "training_ready.png").is_file()
    assert (folder / "samples" / "validation_framed.png").is_file()
    assert (folder / "test" / "samples" / "test_ready.png").is_file()


def test_the_final_test_shows_the_gap_with_the_validation(toy_config_file: Path) -> None:
    """The column "valid" holds the validation of best.pt, and "gap" the gap."""
    config: dict = load_config(str(toy_config_file), ("train.epochs=1",))
    path: Path = Path(config["output"]["folder"]) / "best.pt"
    messages: list = []
    listener: int = 0
    report: dict = {}
    best: float = 0.0
    gap: float = 0.0

    fit(config)
    listener = logger.add(messages.append)
    report = run_test(config, path)
    logger.remove(listener)
    best = load_file(path)["metrics"]["map50"]
    gap = round(report["map50"], 3) - round(best, 3)
    assert f"{report['map50']:>9.3f}{gap:>+9.3f}{best:>9.3f}   (epoch 1)" in "".join(messages)


def test_a_saved_file_holds_only_plain_data(toy_config_file: Path) -> None:
    """The best model can be read with the safe loader of PyTorch."""
    config: dict = load_config(str(toy_config_file), ("train.epochs=1",))
    path: Path = Path(config["output"]["folder"]) / "best.pt"

    fit(config)
    assert torch.load(path, weights_only=True)["epoch"] == 1


def test_the_kept_truths_do_not_hold_the_batch() -> None:
    """The truths are copies, so the shared memory of each batch can be freed."""
    batch: dict = {"boxes": [torch.ones(2, 4).share_memory_()],
                   "labels": [torch.zeros(2, dtype=torch.int64).share_memory_()]}
    truths: list = truths_of(batch)

    assert not np.shares_memory(truths[0]["boxes"], batch["boxes"][0].numpy())
    assert not np.shares_memory(truths[0]["labels"], batch["labels"][0].numpy())
