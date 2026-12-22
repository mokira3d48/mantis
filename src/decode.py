"""Turn the maps of the model into a list of named boxes.

    map of centres --> keep the peaks --> read the sizes --> classify each box
                                                                   |
                          boxes, scores, names  <--  remove doubles
"""

import torch
import torch.nn.functional as F
from torchvision.ops import nms

from model import STRIDE
from speed import Stopwatch


def find_peaks(heat: torch.Tensor, count: int) -> tuple:
    """Keep the cells that are brighter than their eight neighbours.

    The result holds at most "count" scores and their (column, line) cells.
    """
    local: torch.Tensor = F.max_pool2d(heat[None, None], 3, stride=1, padding=1)[0, 0]
    peaks: torch.Tensor = (heat * (heat == local)).flatten()
    scores, order = peaks.topk(min(count, peaks.numel()))
    width: int = heat.shape[1]

    return scores, torch.stack([order % width, order // width], dim=1)


def boxes_at(outputs: dict, index: int, cells: torch.Tensor) -> torch.Tensor:
    """Build the boxes of one picture from its chosen cells."""
    columns: torch.Tensor = cells[:, 0]
    lines: torch.Tensor = cells[:, 1]
    centres: torch.Tensor = (cells + outputs["offset"][index][:, lines, columns].T) * STRIDE
    # The limit avoids huge numbers before the model is trained.
    sizes: torch.Tensor = outputs["size"][index][:, lines, columns].T.clamp(max=7).exp() * STRIDE

    return torch.cat([centres - sizes / 2, centres + sizes / 2], dim=1)


def decode_picture(model: torch.nn.Module, outputs: dict, index: int, config: dict,
                   clock: Stopwatch) -> dict:
    """Give the boxes, scores and classes found in one picture of a batch.

    "clock" counts the time of the names with the model, not with the decoding.
    """
    size: int = config["data"]["preprocess"]["input_size"]
    scores, cells = find_peaks(outputs["heat"][index, 0].sigmoid(),
                               config["model"]["max_detections"])
    keep: torch.Tensor = scores >= config["eval"]["score_minimum"]
    boxes: torch.Tensor = boxes_at(outputs, index, cells[keep]).clamp(0, size)
    logits: torch.Tensor = clock.measure(
        "model", model.classify, outputs["features"][index : index + 1], [boxes])
    best, labels = logits.softmax(dim=1).max(dim=1)

    scores = scores[keep] * best
    chosen: torch.Tensor = nms(boxes, scores, config["eval"]["nms_iou"])
    return {"boxes": boxes[chosen], "scores": scores[chosen], "labels": labels[chosen]}


@torch.no_grad()
def detect(model: torch.nn.Module, outputs: dict, config: dict,
           clock: Stopwatch | None = None) -> list:
    """Decode every picture of a batch and give NumPy arrays.

    "clock" is only given by a caller which wants to measure the speed.
    """
    clock = clock or Stopwatch()
    found: list = [
        decode_picture(model, outputs, index, config, clock)
        for index in range(len(outputs["heat"]))
    ]

    return [{name: value.cpu().numpy() for name, value in picture.items()} for picture in found]
