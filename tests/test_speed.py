"""Test the measure of the speed, with a clock which the test moves by hand."""

import pytest

import speed
from speed import Stopwatch


@pytest.fixture
def now(monkeypatch: pytest.MonkeyPatch) -> list:
    """Replace the clock of the computer by a number which the test can change."""
    value: list = [0.0]

    monkeypatch.setattr(speed.time, "perf_counter", lambda: value[0])
    return value


def wait(now: list, seconds: float) -> None:
    """Move the clock forward."""
    now[0] += seconds


def test_a_part_inside_another_is_counted_once(now: list) -> None:
    """The model which runs inside the decoding is not decoding."""
    clock: Stopwatch = Stopwatch()

    def decode() -> str:
        """Decode for 1 second, then let the model work for 3 seconds."""
        wait(now, 1.0)
        clock.measure("model", wait, now, 3.0)
        return "boxes"

    assert clock.measure("decode", decode) == "boxes"
    assert clock.seconds == {"prepare": 0.0, "model": 3.0, "decode": 1.0}


def test_the_speed_covers_the_three_parts(now: list) -> None:
    """Ten pictures in 2 seconds make 5 pictures per second."""
    clock: Stopwatch = Stopwatch()

    clock.measure("model", wait, now, 1.0)
    clock.measure("decode", wait, now, 0.5)
    clock.add_batch({"images": range(10), "seconds": 0.5})
    assert clock.speed() == {"prepare_ms": 50.0, "model_ms": 100.0, "decode_ms": 50.0,
                             "fps": 5.0}


def test_the_live_speed_follows_the_latest_batch(now: list) -> None:
    """A slow second batch gives a low live speed at once."""
    clock: Stopwatch = Stopwatch()
    seen: list = []
    seconds: float = 0.0

    for seconds in (1.0, 4.0):
        clock.measure("model", wait, now, seconds)
        clock.add_batch({"images": range(8), "seconds": 0.0})
        seen.append(clock.live_fps())
    assert seen == [8.0, 2.0]
    assert clock.speed()["fps"] == 3.2


def test_no_picture_gives_no_speed() -> None:
    """An empty stopwatch answers zero instead of failing."""
    assert Stopwatch().live_fps() == 0.0 and Stopwatch().speed()["fps"] == 0.0
