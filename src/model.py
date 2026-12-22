"""The character detector: a small backbone, a neck and two specialists.

    clean picture, 1 x 256 x 256
          |
        stem          8 maps, 128 x 128
        stage 1      16 maps,  64 x 64  ---+
        stage 2      32 maps,  32 x 32  ---+---> neck ---> 24 maps, 64 x 64
        stage 3      64 maps,  16 x 16  ---+                     |
        stage 4      64 maps,   8 x 8   ---+          +----------+----------+
                                                      |                     |
                                                  box head --- boxes --> classifier
                                                  "where?"               "which one?"

Stage 4 gives a wide view, because the characters of number plates are large.
"""

import copy

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

# One cell of the output maps covers a square of 4 x 4 pixels.
STRIDE = 4
# The classifier looks at these places along the width and along the height.
POINT_STEPS = (1 / 6, 1 / 2, 5 / 6)


def conv_norm(inputs: int, outputs: int, kernel: int = 1, stride: int = 1,
              groups: int = 1) -> nn.Sequential:
    """Build a convolution followed by a normalisation and a ReLU."""
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel, stride, kernel // 2, groups=groups, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(),
    )


def sep_block(inputs: int, outputs: int, stride: int = 1) -> nn.Sequential:
    """Build a depthwise separable block, which needs few operations.

    Each map first gets its own 3 x 3 window, then a 1 x 1 window mixes them.
    """
    return nn.Sequential(
        conv_norm(inputs, inputs, 3, stride, groups=inputs),
        conv_norm(inputs, outputs),
    )


def make_stage(inputs: int, outputs: int, blocks: int) -> nn.Sequential:
    """Build a stage, whose first block halves the width and the height."""
    others: list = [sep_block(outputs, outputs) for _ in range(blocks - 1)]

    return nn.Sequential(sep_block(inputs, outputs, stride=2), *others)


class Backbone(nn.Module):
    """Look for strokes, then curves, then whole shapes, at four sizes."""

    def __init__(self, channels: list, blocks: list) -> None:
        """Create the first layer and one stage for each entry of "blocks"."""
        super().__init__()
        self.stem = conv_norm(1, channels[0], 3, 2)
        self.stages = nn.ModuleList(
            make_stage(channels[index], channels[index + 1], count)
            for index, count in enumerate(blocks)
        )

    def forward(self, images: torch.Tensor) -> list:
        """Give the maps produced at the end of every stage."""
        maps: torch.Tensor = self.stem(images)
        outputs: list = []

        for stage in self.stages:
            maps = stage(maps)
            outputs.append(maps)
        return outputs


class Neck(nn.Module):
    """Mix the views of all the stages into one detailed set of maps."""

    def __init__(self, channels: list, width: int) -> None:
        """Create one 1 x 1 convolution per view and a final block."""
        super().__init__()
        self.laterals = nn.ModuleList(nn.Conv2d(count, width, 1) for count in channels)
        self.smooth = sep_block(width, width)

    def forward(self, views: list) -> torch.Tensor:
        """Start with the widest view, enlarge it and add the finer ones."""
        total: torch.Tensor = self.laterals[-1](views[-1])
        index: int = 0

        for index in range(len(views) - 2, -1, -1):
            total = F.interpolate(total, scale_factor=2, mode="nearest")
            total = total + self.laterals[index](views[index])
        return self.smooth(total)


def box_head(width: int) -> nn.Sequential:
    """Build the head that answers the question "where?".

    It gives five maps: one for the centres, two for the sizes and two for a
    small correction of the position.
    """
    head: nn.Sequential = nn.Sequential(
        conv_norm(width, width, 3, groups=width), nn.Conv2d(width, 5, 1)
    )

    # At the start, the model believes that a centre is rare (1 chance in 100).
    with torch.no_grad():
        head[1].bias.zero_()
        head[1].bias[0] = -4.6
    return head


def point_grid(boxes: torch.Tensor, size: int) -> torch.Tensor:
    """Give nine points inside each box, with values between -1 and 1.

        o   o   o
        o   o   o      The values -1 and 1 are the edges of the picture.
        o   o   o
    """
    steps: torch.Tensor = boxes.new_tensor(POINT_STEPS)
    across: torch.Tensor = boxes[:, 0:1] + (boxes[:, 2:3] - boxes[:, 0:1]) * steps
    down: torch.Tensor = boxes[:, 1:2] + (boxes[:, 3:4] - boxes[:, 1:2]) * steps
    points: torch.Tensor = torch.stack(
        [across.repeat(1, 3), down.repeat_interleave(3, dim=1)], dim=2
    )

    return points / size * 2 - 1


def sample_points(maps: torch.Tensor, boxes: torch.Tensor, size: int) -> torch.Tensor:
    """Read the values of the maps of one picture at the points of each box."""
    values: torch.Tensor = maps.new_zeros((0, maps.shape[0] * len(POINT_STEPS) ** 2))

    if len(boxes) == 0:
        return values
    values = F.grid_sample(maps[None], point_grid(boxes, size)[None], align_corners=False)
    return values[0].permute(1, 0, 2).flatten(1)


class CharNet(nn.Module):
    """The whole detector, from the clean picture to the names."""

    def __init__(self, classes: int, settings: dict, input_size: int) -> None:
        """Assemble the backbone, the neck, the box head and the classifier."""
        super().__init__()
        self.input_size = input_size
        self.backbone = Backbone(settings["channels"], settings["blocks"])
        self.neck = Neck(settings["channels"][1:], settings["neck_channels"])
        self.box_head = box_head(settings["neck_channels"])
        self.classifier = nn.Sequential(
            nn.Linear(settings["neck_channels"] * len(POINT_STEPS) ** 2, settings["hidden"]),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(settings["hidden"], classes),
        )
        # This order of the numbers in memory is much faster on a processor.
        self.to(memory_format=torch.channels_last)

    def forward(self, images: torch.Tensor) -> dict:
        """Give the maps of centres, sizes, corrections and features."""
        features: torch.Tensor = self.neck(
            self.backbone(images.contiguous(memory_format=torch.channels_last))
        )
        boxes: torch.Tensor = self.box_head(features)

        return {"heat": boxes[:, :1], "size": boxes[:, 1:3],
                "offset": boxes[:, 3:5], "features": features}

    def classify(self, features: torch.Tensor, boxes: list) -> torch.Tensor:
        """Give the class scores of the boxes of every picture of a batch.

        "boxes" holds one tensor per picture, in pixels of the square. The
        rows of the result follow the same order.
        """
        samples: list = [
            sample_points(maps, picture_boxes, self.input_size)
            for maps, picture_boxes in zip(features, boxes)
        ]

        return self.classifier(torch.cat(samples))


def build_model(config: dict) -> CharNet:
    """Create the detector described by the settings."""
    classes: int = len(config["data"]["class_names"])

    return CharNet(classes, config["model"], config["data"]["preprocess"]["input_size"])


def fuse_model(model: nn.Module) -> nn.Module:
    """Give a copy in which each normalisation is folded into its convolution.

    The answers stay the same, but the model needs fewer operations.
    """
    fused: nn.Module = copy.deepcopy(model).eval()
    module: nn.Module = fused

    for module in fused.modules():
        if isinstance(module, nn.Sequential) and isinstance(module[0], nn.Conv2d) \
                and isinstance(module[1], nn.BatchNorm2d):
            module[0] = fuse_conv_bn_eval(module[0], module[1])
            module[1] = nn.Identity()
    return fused
