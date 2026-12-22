"""Test the tables which show how the training moves forward."""

from progress import LOSSES, MEASURES, epoch_report, format_duration


def make_row(epoch: int, score: float) -> dict:
    """Build a line of history in which every measure has the same value."""
    row: dict = {"epoch": epoch, "seconds": 81.0, "learning_rate": 0.001}

    row.update({f"{side}_{name}": 1.5 for side in ("train", "val") for name, _ in LOSSES})
    row.update({name: score for name, _ in MEASURES})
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
