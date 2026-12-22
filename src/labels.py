"""Read the label files, and find the mistakes which they may hold.

A label file has one line per character, in the YOLO form:

    class   centre_x   centre_y   width   height        (values from 0 to 1)

    (0, 0) +---------------------------+
           |      +---------+          |
           |      |    A    | height   |   <-- the picture
           |      +---------+          |
           |         width             |
           +---------------------------+ (1, 1)

A few lines of NumPR describe a polygon (a list of corners) instead.
"""

import math
from itertools import combinations
from pathlib import Path

import numpy as np

# A box may pass the edge of its picture by this share, because of rounding.
MARGIN = 0.01
# Two boxes which share more than this part of their area mark the same character.
SAME_PLACE = 0.9


def label_path(image_path: Path) -> Path:
    """Give the label file that belongs to a picture."""
    return image_path.parent.parent / "labels" / f"{image_path.stem}.txt"


def parse_line(line: str) -> list:
    """Read one label line as [class, left, top, right, bottom].

    For a polygon, we take the smallest upright box which holds all the corners.
    """
    parts: list = line.split()
    values: list = [float(value) for value in parts[1:]]
    half_width: float = 0.0
    half_height: float = 0.0

    if len(values) == 4:
        half_width, half_height = values[2] / 2, values[3] / 2
        values = [values[0] - half_width, values[1] - half_height,
                  values[0] + half_width, values[1] + half_height]
    else:
        values = [min(values[0::2]), min(values[1::2]), max(values[0::2]), max(values[1::2])]
    return [float(parts[0]), *values]


def overlap(first: list, second: list) -> float:
    """Give the shared part of two boxes (the IoU), from 0 (apart) to 1 (identical).

    Each box is a row [class, left, top, right, bottom].
    """
    width: float = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    height: float = max(0.0, min(first[4], second[4]) - max(first[2], second[2]))
    shared: float = width * height
    total: float = ((first[3] - first[1]) * (first[4] - first[2])
                    + (second[3] - second[1]) * (second[4] - second[2]) - shared)

    return shared / total if total > 0 else 0.0


def read_label(path: Path) -> np.ndarray:
    """Read a label file as an array with one row per character.

    A line which marks the same character again, with the same class, is ignored.
    """
    rows: list = [parse_line(line) for line in path.read_text().splitlines() if line.strip()]
    kept: list = []
    row: list = []

    for row in rows:
        if not any(row[0] == other[0] and overlap(row, other) > SAME_PLACE for other in kept):
            kept.append(row)
    return np.array(kept, dtype=np.float32).reshape(-1, 5)


def box_problem(box: list) -> str:
    """Tell what is wrong with the edges [left, top, right, bottom] of a box."""
    if not all(-MARGIN <= value <= 1 + MARGIN for value in box):
        return "a box which leaves the picture"
    if not (box[0] < box[2] and box[1] < box[3]):
        return "a box without any area"
    return ""


def line_problem(line: str, classes: int) -> str:
    """Tell what is wrong in one label line, or give "" when the line is correct.

    A box has 5 numbers. A polygon has a class and at least 3 corners: 7, 9, 11...
    """
    numbers: list = []

    try:
        numbers = [float(part) for part in line.split()]
    except ValueError:
        numbers = [math.nan]
    if not all(map(math.isfinite, numbers)):
        return "a label line which is not made of numbers"
    if len(numbers) != 5 and (len(numbers) < 7 or len(numbers) % 2 == 0):
        return "a label line with a wrong number of values"
    if numbers[0] not in range(classes):
        return "an unknown class"
    return box_problem(parse_line(line)[1:])


def label_problem(path: Path, classes: int) -> str:
    """Tell what is wrong in a label file, or give "" when the file is correct."""
    lines: list = path.read_text(errors="replace").splitlines()
    problems: list = [line_problem(line, classes) for line in lines if line.strip()]
    problem: str = next(filter(None, problems), "")

    # Repeated lines are already removed, so two boxes at one place differ in class.
    if not problem and any(overlap(one, two) > SAME_PLACE
                           for one, two in combinations(read_label(path), 2)):
        problem = "two different classes for one character"
    return problem
