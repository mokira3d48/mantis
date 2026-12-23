"""Measure the mistakes of the model, which training then reduces.

    true boxes --> build_targets() --> what the maps should show
                                            |
    model maps -----------------------------+--> focal loss (centres)
                                            +--> L1 losses (sizes, corrections)
    true classes ---------------------------+--> cross-entropy (names)
"""

import torch
import torch.nn.functional as F

from model import STRIDE


def encode_boxes(boxes: torch.Tensor, side: int, stride: int = STRIDE) -> tuple:
    """Turn boxes into map cells, position corrections and logarithms of sizes."""
    centres: torch.Tensor = (boxes[:, :2] + boxes[:, 2:]) / 2 / stride
    cells: torch.Tensor = centres.long().clamp(0, side - 1)
    sizes: torch.Tensor = ((boxes[:, 2:] - boxes[:, :2]) / stride).clamp(min=0.25)

    return cells, centres - cells, sizes.log()


def heat_target(cells: torch.Tensor, boxes: torch.Tensor, side: int,
                stride: int = STRIDE) -> torch.Tensor:
    """Draw a soft spot around the centre of every character.

    The spot is worth 1 at the centre and fades with the distance. A larger
    character receives a larger spot.
    """
    spreads: torch.Tensor = ((boxes[:, 2:] - boxes[:, :2]) / stride / 6).clamp(min=0.8)
    axis: torch.Tensor = torch.arange(side, dtype=torch.float32, device=boxes.device)
    across: torch.Tensor = ((axis - cells[:, 0:1]) / spreads[:, 0:1]) ** 2
    down: torch.Tensor = ((axis - cells[:, 1:2]) / spreads[:, 1:2]) ** 2

    if len(boxes) == 0:
        return boxes.new_zeros((side, side))
    return torch.exp(-(across[:, None, :] + down[:, :, None]) / 2).amax(dim=0)


def build_targets(boxes: list, side: int, stride: int = STRIDE) -> dict:
    """Prepare what the maps of a whole batch should show."""
    encoded: list = [encode_boxes(picture, side, stride) for picture in boxes]
    heat: torch.Tensor = torch.stack(
        [heat_target(item[0], picture, side, stride) for item, picture in zip(encoded, boxes)]
    )
    rows: torch.Tensor = torch.cat(
        [torch.full((len(picture),), index) for index, picture in enumerate(boxes)]
    )
    cells, offsets, sizes = (torch.cat(parts) for parts in zip(*encoded))

    return {"heat": heat[:, None], "rows": rows, "cells": cells,
            "offset": offsets, "size": sizes}


def focal_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Compare the map of centres with its target (penalty-reduced focal loss).

    It gives little weight to the many easy empty cells, and it forgives a
    detection that falls very close to a true centre.
    """
    probability: torch.Tensor = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    centre: torch.Tensor = target.eq(1).float()
    found: torch.Tensor = torch.log(probability) * (1 - probability) ** 2 * centre
    empty: torch.Tensor = torch.log(1 - probability) * probability**2
    total: torch.Tensor = found + empty * (1 - target) ** 4 * (1 - centre)

    return -total.sum() / centre.sum().clamp(min=1)


def cell_loss(values: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    """Compute the L1 loss of one pair of numbers read at the true centres."""
    return (values - truth).abs().sum() / max(1, len(values))


def jitter_boxes(boxes: torch.Tensor, amount: float) -> torch.Tensor:
    """Move and resize boxes a little, like the imperfect boxes of the model."""
    sizes: torch.Tensor = boxes[:, 2:] - boxes[:, :2]
    shift: torch.Tensor = (torch.rand_like(sizes) * 2 - 1) * amount * sizes
    scale: torch.Tensor = 1 + (torch.rand_like(sizes) * 2 - 1) * amount
    centres: torch.Tensor = (boxes[:, :2] + boxes[:, 2:]) / 2 + shift
    halves: torch.Tensor = sizes * scale / 2

    return torch.cat([centres - halves, centres + halves], dim=1)


def class_loss(model: torch.nn.Module, features: torch.Tensor, batch: dict,
               settings: dict) -> torch.Tensor:
    """Compute the cross-entropy of the names, read at the true boxes.

    During training, the boxes are slightly moved, so that the classifier also
    works with the boxes that the box head will propose.
    """
    boxes: list = batch["boxes"]
    truth: torch.Tensor = torch.cat(batch["labels"])
    logits: torch.Tensor = features.new_empty(0)

    if model.training:
        boxes = [jitter_boxes(picture, settings["box_jitter"]) for picture in boxes]
    logits = model.classify(features, boxes)
    if len(truth) == 0:
        return logits.sum()
    return F.cross_entropy(logits, truth, label_smoothing=settings["label_smoothing"])


def compute_loss(model: torch.nn.Module, outputs: dict, batch: dict, config: dict) -> tuple:
    """Give the weighted total loss and each of its four parts."""
    side: int = outputs["heat"].shape[-1]
    targets: dict = build_targets(batch["boxes"], side, batch["images"].shape[-1] // side)
    sizes, offsets = model.read_boxes(outputs["local"], targets["rows"], targets["cells"])
    parts: dict = {
        "heat": focal_loss(outputs["heat"], targets["heat"]),
        "size": cell_loss(sizes, targets["size"]),
        "offset": cell_loss(offsets, targets["offset"]),
        "class": class_loss(model, outputs["features"], batch, config["train"]["loss"]),
    }
    total: torch.Tensor = sum(config["train"]["loss"][name] * value for name, value in parts.items())

    return total, parts
