"""Test the measures on small cases that can be checked by hand."""

import numpy as np

from metrics import average_precision, confusion_matrix, evaluate, iou_matrix

BOXES = np.array([[0, 0, 10, 10], [20, 0, 30, 10]], dtype=np.float32)


def answer(boxes: np.ndarray, labels: list, scores: list) -> dict:
    """Build a prediction by hand."""
    return {"boxes": boxes, "labels": np.array(labels), "scores": np.array(scores)}


def test_iou_of_two_half_covering_boxes() -> None:
    """The shared half gives one third of the total surface."""
    other: np.ndarray = np.array([[5, 0, 15, 10]], dtype=np.float32)

    assert np.allclose(iou_matrix(BOXES[:1], other), 1 / 3)


def test_perfect_answers_give_one() -> None:
    """All the measures reach their best value."""
    truth: dict = {"boxes": BOXES, "labels": np.array([0, 1])}
    summary: dict = evaluate([answer(BOXES, [0, 1], [0.9, 0.8])], [truth], 3, 0.3)

    assert summary["map50"] == 1 and summary["map50_95"] == 1
    assert summary["precision"] == 1 and summary["recall"] == 1
    assert np.isnan(summary["class_ap50"][2])


def test_a_wrong_name_counts_as_a_mistake() -> None:
    """A good box with a bad class brings nothing."""
    truth: dict = {"boxes": BOXES[:1], "labels": np.array([0])}
    summary: dict = evaluate([answer(BOXES[:1], [1], [0.9])], [truth], 2, 0.3)

    assert summary["map50"] == 0 and summary["precision"] == 0


def test_a_double_box_lowers_the_precision() -> None:
    """Only one box can match each true character."""
    truth: dict = {"boxes": BOXES[:1], "labels": np.array([0])}
    found: dict = answer(np.repeat(BOXES[:1], 2, axis=0), [0, 0], [0.9, 0.8])
    summary: dict = evaluate([found], [truth], 1, 0.3)

    assert summary["precision"] == 0.5 and summary["recall"] == 1


def test_average_precision_by_hand() -> None:
    """One miss between two hits gives a known area.

    The precision is 1 up to a recall of 0.5 and then 2/3 up to 1.
    """
    value, _ = average_precision(np.array([True, False, True]), 2)

    assert np.isclose(value, (51 + 50 * 2 / 3) / 101)


def test_no_box_at_all_gives_zero() -> None:
    """A silent model has no score."""
    truth: dict = {"boxes": BOXES, "labels": np.array([0, 1])}
    silent: dict = answer(np.zeros((0, 4), np.float32), np.zeros(0, np.int64), [])
    summary: dict = evaluate([silent], [truth], 2, 0.3)

    assert summary["map50"] == 0 and summary["recall"] == 0


def test_confusion_matrix_counts_every_case() -> None:
    """It shows a confusion, a missed character and an extra box."""
    truth: dict = {"boxes": BOXES, "labels": np.array([0, 1])}
    extra: np.ndarray = np.array([[0, 0, 10, 10], [50, 50, 60, 60]], dtype=np.float32)
    matrix: np.ndarray = confusion_matrix([answer(extra, [1, 0], [0.9, 0.8])], [truth], 2, 0.3)

    assert matrix[0, 1] == 1 and matrix[1, 2] == 1 and matrix[2, 0] == 1
    assert matrix.sum() == 3
