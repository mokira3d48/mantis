"""Measure how many pictures are processed each second (fps).

    one picture:   preparation    -->     model     -->     decoding
                   read and clean         network           keep the boxes and
                                          and names         remove the doubles
                   <----------------- time of one picture ----------------->

    fps = number of pictures / time spent in the three parts

The times are added as if the parts ran one after another.
"""

import time

import torch

PARTS = ("prepare", "model", "decode")


def exact_time() -> float:
    """Give the time, after the graphics card has finished what it was asked.

    A card works on its own: the program goes on before the card has finished.
    Without this wait, a part would look faster than it is.

        program:  ask the card --> wait here --> read the clock
        card:          <------ computes ------>
    """
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()
    return time.perf_counter()


class Stopwatch:
    """Add up the time spent in each part of the work, and count the pictures."""

    def __init__(self) -> None:
        """Start with no picture and no time."""
        self.seconds: dict = dict.fromkeys(PARTS, 0.0)
        self.pictures: int = 0
        # The number of pictures and the time at the last call of "live_fps".
        self.seen: tuple = (0, 0.0)

    def add_batch(self, batch: dict) -> None:
        """Count the pictures of a batch and the time used to prepare them."""
        self.pictures += len(batch["images"])
        self.seconds["prepare"] += batch["seconds"]

    def measure(self, part: str, function, *values):
        """Run a function, add its time to one part and give its result.

        When the function measures another part itself, that time is not
        counted twice.
        """
        start: float = exact_time()
        before: float = sum(self.seconds.values())
        result = function(*values)
        spent: float = exact_time() - start
        inner: float = sum(self.seconds.values()) - before

        self.seconds[part] += spent - inner
        return result

    def live_fps(self) -> float:
        """Give the speed of the pictures counted since the last call."""
        total: float = sum(self.seconds.values())
        seconds: float = total - self.seen[1]
        fps: float = (self.pictures - self.seen[0]) / seconds if seconds else 0.0

        self.seen = (self.pictures, total)
        return fps

    def speed(self) -> dict:
        """Give the mean milliseconds per picture of each part, and the fps."""
        count: int = max(1, self.pictures)
        total: float = sum(self.seconds.values())
        values: dict = {f"{part}_ms": 1000 * self.seconds[part] / count for part in PARTS}

        values["fps"] = self.pictures / total if total else 0.0
        return values
