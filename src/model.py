"""The character detector: a small backbone, a neck and two specialists.

    views of the picture      S = 256, stem_stride 2     S = 128, stem_stride 1
          |
        stem          8 maps,          128 x 128                  128 x 128
        stage 1      16 maps,           64 x 64  ---+              64 x 64
        stage 2      32 maps,           32 x 32  ---+---> neck ---> 24 maps, 64 x 64
        stage 3      64 maps,           16 x 16  ---+                     |
        stage 4      64 maps,            8 x 8   ---+          +----------+----------+
                                                               |                     |
                                                           box head --- boxes --> classifier
                                                           "where?"               "which one?"

Stage 4 gives a wide view, because the characters of number plates are large.
A small picture keeps all its pixels in the first layer (stem_stride 1). Its maps
then have the same sizes as those of a picture twice as large.
"""

import copy

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

# With a stem stride of 2, one cell of the output maps covers 4 x 4 pixels.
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

    def __init__(self, channels: list, blocks: list, stem_stride: int = 2,
                 views: int = 1) -> None:
        """Create the first layer and one stage for each entry of "blocks".

        "stem_stride" is 2 to halve the picture at once, or 1 to keep its size.
        "views" is the number of views of the picture which come in.
        """
        super().__init__()
        self.stem = conv_norm(1, channels[0], 3, stem_stride)
        self.stages = nn.ModuleList(
            make_stage(channels[index], channels[index + 1], count)
            for index, count in enumerate(blocks)
        )
        # The other views get a window as small as the stride, which costs little.
        # It starts at 0, so at first only the first view counts.
        self.mix = None
        if views > 1:
            self.mix = nn.Conv2d(views - 1, channels[0], stem_stride, stem_stride, bias=False)
            nn.init.zeros_(self.mix.weight)

    def first_maps(self, images: torch.Tensor) -> torch.Tensor:
        """Give the maps of the first layer, to which the other views are added."""
        first: torch.Tensor = images[:, :1]

        if self.mix is None:
            return self.stem(first)
        return self.stem[2](self.stem[1](self.stem[0](first)) + self.mix(images[:, 1:]))

    def forward(self, images: torch.Tensor) -> list:
        """Give the maps produced at the end of every stage."""
        maps: torch.Tensor = self.first_maps(images)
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


class BoxOutput(nn.Conv2d):
    """The last layer of the box head, which works only where it is read.

    The centres are needed in every cell, but the size and the correction of a
    box only in the few cells which hold a centre:

        all the cells  ---> forward() ---> the map of centres
        chosen cells   ---> at_cells() --> 2 sizes and 2 corrections

    Its weights have the shape of one 1 x 1 convolution with five outputs.
    """

    def forward(self, maps: torch.Tensor) -> torch.Tensor:
        """Give the map of centres, which is the first of the five outputs."""
        return F.conv2d(maps, self.weight[:1], self.bias[:1])

    def at_cells(self, values: torch.Tensor) -> torch.Tensor:
        """Give the four other outputs for some cells, one row per cell."""
        return F.linear(values, self.weight[1:].flatten(1), self.bias[1:])


def box_head(width: int) -> nn.Sequential:
    """Build the head that answers the question "where?".

    It gives five maps: one for the centres, two for the sizes and two for a
    small correction of the position.
    """
    head: nn.Sequential = nn.Sequential(
        conv_norm(width, width, 3, groups=width), BoxOutput(width, 5, 1)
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


def classifier_settings(settings: dict) -> dict:
    """Give the neurons, the dropout and the leak of the classifier.

    "settings" is the section "model". A model saved before the section
    "classifier" existed kept "hidden" in "model", with a dropout of 0.1 and no
    leak.
    """
    return {"hidden": settings.get("hidden"), "dropout": 0.1, "leak": 0.0,
            **settings.get("classifier", {})}


class CharNet(nn.Module):
    """The whole detector, from the clean picture to the names."""

    def __init__(self, classes: int, settings: dict, input_size: int, views: int = 1) -> None:
        """Assemble the backbone, the neck, the box head and the classifier."""
        choice: dict = classifier_settings(settings)

        super().__init__()
        self.input_size = input_size
        self.views = views
        self.backbone = Backbone(settings["channels"], settings["blocks"],
                                 settings.get("stem_stride", 2), views)
        self.neck = Neck(settings["channels"][1:], settings["neck_channels"])
        self.box_head = box_head(settings["neck_channels"])
        self.classifier = nn.Sequential(
            nn.Linear(settings["neck_channels"] * len(POINT_STEPS) ** 2, choice["hidden"]),
            # A small leak lets a silent neuron learn again. With 0, it is a ReLU.
            nn.LeakyReLU(choice["leak"]),
            nn.Dropout(choice["dropout"]),
            nn.Linear(choice["hidden"], classes),
        )
        # This order of the numbers in memory is much faster on a processor.
        self.to(memory_format=torch.channels_last)

    def forward(self, images: torch.Tensor) -> dict:
        """Give the map of centres, the features and the maps of the box head.

        "read_boxes" reads the last maps at the cells which hold a centre.
        """
        features: torch.Tensor = self.neck(
            self.backbone(images.contiguous(memory_format=torch.channels_last))
        )
        local: torch.Tensor = self.box_head[0](features)

        return {"heat": self.box_head[1](local), "features": features, "local": local}

    def read_boxes(self, local: torch.Tensor, rows: torch.Tensor,
                   cells: torch.Tensor) -> tuple:
        """Give the sizes and the corrections of the boxes of some cells.

        "rows" gives the picture of each cell in the batch, and "cells" gives its
        column and its line. Both results have one row per cell.
        """
        found: torch.Tensor = self.box_head[1].at_cells(local[rows, :, cells[:, 1], cells[:, 0]])

        return found[:, :2], found[:, 2:]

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
    pictures: dict = config["data"]["preprocess"]

    return CharNet(classes, config["model"], pictures["input_size"],
                   len(pictures.get("channels", ["ink"])))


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
