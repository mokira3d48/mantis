"""Test the tables which show how the training moves forward."""

from pathlib import Path

from history import read_history, write_history
from progress import LOSSES, MEASURES, epoch_report, format_duration


def make_row(epoch: int, score: float) -> dict:
    """Build a line of history in which every measure has the same value."""
    row: dict = {"epoch": epoch, "seconds": 81.0, "learning_rate": 0.001}

    row.update({f"{side}_{name}": 1.5 for side in ("train", "val") for name, _ in LOSSES})
    row.update({name: score for name, _ in MEASURES})
    row.update(train_prepare_ms=4.1, train_model_ms=11.0, train_decode_ms=0.0, train_fps=66.2,
               val_prepare_ms=2.9, val_model_ms=5.1, val_decode_ms=1.2, val_fps=108.7)
    return row


def test_durations_are_readable() -> None:
    """Seconds, minutes and hours are written in a short way."""
    assert format_duration(45.2) == "45 s"
    assert format_duration(81) == "1 min 21 s"
    assert format_duration(7500) == "2 h 05 min"


def test_the_report_shows_the_change_and_the_best_value() -> None:
    """A worse epoch shows a negative change and keeps the earlier best."""
    text: str = epoch_report([make_row(1, 0.5), make_row(2, 0.4)], 10)

    assert "Epoch 2 of 10 took 1 min 21 s. About 10 min 48 s remain." in text
    assert "-0.100" in text and "(epoch 1)" in text
    assert "training" in text and "validation" in text


def test_the_first_and_the_last_epoch() -> None:
    """The first epoch has no change, and the last one has nothing left to do."""
    text: str = epoch_report([make_row(1, 0.5)], 1)

    assert "This was the last epoch." in text and "+0." not in text


def test_the_report_shows_the_speed_of_each_part() -> None:
    """The training has no decoding, so its column shows a dash."""
    lines: list = epoch_report([make_row(1, 0.5)], 1).splitlines()

    assert lines[-3].split() == ["speed", "prepare", "model", "decode", "fps"]
    assert lines[-2].split() == ["training", "4.1", "ms", "11.0", "ms", "-", "66.2"]
    assert lines[-1].split() == ["validation", "2.9", "ms", "5.1", "ms", "1.2", "ms", "108.7"]


def test_an_older_history_accepts_new_columns(tmp_path: Path) -> None:
    """A training saved before the speed was measured can still be continued."""
    rows: list = [{"epoch": 1}, {"epoch": 2, "val_fps": 50.0}]
    table: str = ""

    write_history(rows, tmp_path)
    table = (tmp_path / "history.csv").read_text(encoding="utf-8")
    assert table.splitlines() == ["epoch,val_fps", "1,", "2,50.0"]
    assert read_history(tmp_path) == rows
