"""Measure how good the boxes and the names are.

        true box
       +--------+
       |   +----+---+        IoU = shared surface / total surface
       |   |####|   |        A box is right when its class is right and its
       +---+----+   |        IoU with a true box reaches a given level.
           +--------+
            found box

The mAP is the mean of the "average precision" of all the classes. The value
"map50" uses the level 0.5. The value "map50_95" is the mean over the levels
0.50, 0.55 and so on up to 0.95, as for the COCO dataset.

A prediction is a dictionary of arrays "boxes", "scores" and "labels". A truth
is a dictionary of arrays "boxes" and "labels". There is one per picture.
"""

import numpy as np

LEVELS = np.arange(0.5, 0.96, 0.05).round(2)
RECALL_POINTS = np.linspace(0.0, 1.0, 101)


def iou_matrix(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Give the IoU of every box of "first" with every box of "second"."""
    low: np.ndarray = np.maximum(first[:, None, :2], second[None, :, :2])
    high: np.ndarray = np.minimum(first[:, None, 2:], second[None, :, 2:])
    shared: np.ndarray = np.prod((high - low).clip(0), axis=2)
    first_area: np.ndarray = np.prod(first[:, 2:] - first[:, :2], axis=1)
    second_area: np.ndarray = np.prod(second[:, 2:] - second[:, :2], axis=1)

    return shared / np.maximum(first_area[:, None] + second_area[None] - shared, 1e-9)


def greedy_match(overlaps: np.ndarray, level: float) -> np.ndarray:
    """Give to each found box the best true box that is still free, or -1.

    The rows of "overlaps" must be sorted from the best score to the worst.
    """
    matched: np.ndarray = np.full(overlaps.shape[0], -1)
    free: np.ndarray = np.ones(overlaps.shape[1], dtype=bool)
    row: int = 0
    best: int = 0

    for row in range(overlaps.shape[0] if overlaps.shape[1] else 0):
        best = int(np.argmax(overlaps[row] * free))
        if free[best] and overlaps[row, best] >= level:
            matched[row], free[best] = best, False
    return matched


def picture_hits(prediction: dict, truth: dict) -> tuple:
    """Tell, for each level, which boxes of one picture are right.

    The result holds the scores, the classes and a table of booleans with one
    row per found box and one column per level.
    """
    order: np.ndarray = np.argsort(-prediction["scores"], kind="stable")
    labels: np.ndarray = prediction["labels"][order]
    same: np.ndarray = labels[:, None] == truth["labels"][None]
    overlaps: np.ndarray = iou_matrix(prediction["boxes"][order], truth["boxes"]) * same
    hits: np.ndarray = np.stack(
        [greedy_match(overlaps, level) >= 0 for level in LEVELS], axis=1
    )

    return prediction["scores"][order], labels, hits


def average_precision(hits: np.ndarray, total: int) -> tuple:
    """Give the average precision of one class and its precision-recall curve.

    "hits" must be sorted by score, and "total" counts the true boxes.
    """
    found: np.ndarray = np.cumsum(hits)
    recall: np.ndarray = found / total
    precision: np.ndarray = found / np.arange(1, len(hits) + 1)
    envelope: np.ndarray = np.maximum.accumulate(precision[::-1])[::-1]
    positions: np.ndarray = np.searchsorted(recall, RECALL_POINTS, side="left")
    curve: np.ndarray = np.append(envelope, 0.0)[positions]

    return float(curve.mean()), curve


def class_row(hits: np.ndarray, total: int) -> tuple:
    """Give the AP of one class at every level, and its curve at level 0.5."""
    results: list = [average_precision(hits[:, level], total) for level in range(len(LEVELS))]

    return [value for value, _ in results], results[0][1]


def class_tables(records: tuple, support: np.ndarray) -> tuple:
    """Build the AP of every class at every level, and the curves at level 0.5.

    A class without any true box has no AP, so its row keeps the value "nan".
    """
    scores, labels, hits = records
    table: np.ndarray = np.full((len(support), len(LEVELS)), np.nan)
    curves: np.ndarray = np.full((len(support), len(RECALL_POINTS)), np.nan)
    order: np.ndarray = np.argsort(-scores, kind="stable")
    index: int = 0

    for index in np.flatnonzero(support):
        table[index], curves[index] = class_row(hits[order[labels[order] == index]],
                                                support[index])
    return table, curves


def threshold_scores(records: tuple, total: int, threshold: float) -> dict:
    """Give the precision, the recall and the F1 score above a minimum score."""
    scores, _, hits = records
    kept: np.ndarray = scores >= threshold
    right: int = int(hits[kept, 0].sum())
    precision: float = right / max(1, int(kept.sum()))
    recall: float = right / max(1, total)
    f1: float = 2 * precision * recall / max(1e-9, precision + recall)

    return {"precision": precision, "recall": recall, "f1": f1}


def evaluate(predictions: list, truths: list, classes: int, threshold: float) -> dict:
    """Compute all the measures for a list of pictures."""
    parts: list = [picture_hits(found, truth) for found, truth in zip(predictions, truths)]
    records: tuple = tuple(np.concatenate(column) for column in zip(*parts))
    labels: np.ndarray = np.concatenate([truth["labels"] for truth in truths])
    support: np.ndarray = np.bincount(labels, minlength=classes)
    table, curves = class_tables(records, support)
    present: np.ndarray = table[support > 0] if support.sum() else np.zeros((1, len(LEVELS)))

    return {
        "map50": float(present[:, 0].mean()),
        "map50_95": float(present.mean()),
        **threshold_scores(records, len(labels), threshold),
        "class_ap50": table[:, 0].tolist(),
        "support": support.tolist(),
        "curve": np.nan_to_num(curves[support > 0]).mean(axis=0).tolist() if support.sum() else [],
    }


def add_picture(matrix: np.ndarray, prediction: dict, truth: dict, threshold: float) -> None:
    """Count one picture in the confusion matrix, whatever the classes."""
    kept: np.ndarray = prediction["scores"] >= threshold
    order: np.ndarray = np.argsort(-prediction["scores"][kept], kind="stable")
    boxes: np.ndarray = prediction["boxes"][kept][order]
    labels: np.ndarray = prediction["labels"][kept][order]
    matched: np.ndarray = greedy_match(iou_matrix(boxes, truth["boxes"]), 0.5)
    none: int = len(matrix) - 1
    target: np.ndarray = np.append(truth["labels"], none)[matched]
    missed: np.ndarray = np.setdiff1d(np.arange(len(truth["labels"])), matched)

    np.add.at(matrix, (target, labels), 1)
    np.add.at(matrix, (truth["labels"][missed], none), 1)


def confusion_matrix(predictions: list, truths: list, classes: int, threshold: float) -> np.ndarray:
    """Count which names the model gives to the true characters.

    The lines are the true classes and the columns are the found classes. The
    last column counts the missed characters, and the last line counts the
    boxes that match nothing.
    """
    matrix: np.ndarray = np.zeros((classes + 1, classes + 1), dtype=np.int64)
    found: dict = {}
    truth: dict = {}

    for found, truth in zip(predictions, truths):
        add_picture(matrix, found, truth, threshold)
    return matrix
