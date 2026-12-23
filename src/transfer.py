"""Start a new training from the numbers that a saved model has already learned.

    saved "best.pt"  --->  adapt the first layer  --->  starting model

Only the first layer depends on the size of the pictures and on the number of
views, and only the classifier on the number of characters. All the other numbers
are copied as they are. Four changes are possible:

    stem stride 2 -> 1   the 3 x 3 window is rewritten, so that a picture of
                         128 pixels is read like the same picture enlarged to 256
    new views            their small windows start at 0, so they change nothing at first
    new characters       they stay silent until the training shows some of them
    wider classifier     the new neurons count for nothing until they have learned

A fifth change needs pictures. Some neurons of the saved classifier may never
fire. "revive_neurons" gives them new numbers, so that they can learn again.
"""

import math
from pathlib import Path

import torch
from loguru import logger

from checkpoint import load_file
from hardware import device_of
from model import classifier_settings, sample_points

# The numbers of the windows of the first layer, and of the other views.
STEM = "backbone.stem.0.weight"
MIX = "backbone.mix.weight"
# The numbers of the hidden layer of the classifier.
HIDDEN_WEIGHT = "classifier.0.weight"
HIDDEN_BIAS = "classifier.0.bias"
# The numbers of the last layer, which gives one score for each character.
NAMES_WEIGHT = "classifier.3.weight"
NAMES_BIAS = "classifier.3.bias"
# A new character starts with this low score, so the model does not propose it.
SILENT = -10.0


def fold_window(window: torch.Tensor) -> torch.Tensor:
    """Rewrite a 3 x 3 window of stride 2 as a window of stride 1.

    The new window on a picture gives exactly what the old one gives on the same
    picture enlarged twice by repeating each pixel. Along one direction:

        old numbers  a  b  c      new numbers  a, b + c, 0
    """
    zero: torch.Tensor = torch.zeros_like(window[..., 0, :])
    rows: torch.Tensor = torch.stack(
        [window[..., 0, :], window[..., 1, :] + window[..., 2, :], zero], dim=-2
    )

    return torch.stack(
        [rows[..., 0], rows[..., 1] + rows[..., 2], torch.zeros_like(rows[..., 0])], dim=-1
    )


def adapt_mix(mix: torch.Tensor, views: int, maps: int, stride: int) -> torch.Tensor:
    """Give the windows of the other views for a model with "views" views.

    Numbers which were already learned are kept. New views start at 0.
    """
    kept: torch.Tensor = mix if mix is not None else torch.zeros(maps, 0, stride, stride)

    if kept.shape[-1] != stride:
        kept = kept.sum(dim=(-2, -1), keepdim=True)
    return torch.cat([kept, kept.new_zeros(maps, views - 1 - kept.shape[1], stride, stride)], dim=1)


def widen_hidden(weights: dict, neurons: int) -> dict:
    """Give the classifier "neurons" hidden neurons without changing its answers.

    A new neuron reads the picture with random numbers, so that it can learn. Its
    outgoing numbers are 0, so at first nothing listens to it.
    """
    weight: torch.Tensor = weights[HIDDEN_WEIGHT]
    bias: torch.Tensor = weights[HIDDEN_BIAS]
    names: torch.Tensor = weights[NAMES_WEIGHT]
    extra: int = neurons - len(bias)
    fresh: torch.Tensor = torch.empty(0)

    if extra < 0:
        raise ValueError(f"model.classifier.hidden cannot be smaller than the {len(bias)} of the saved model.")
    fresh = weight.new_empty(extra, weight.shape[1])
    # This is how PyTorch starts the numbers of a new linear layer.
    torch.nn.init.kaiming_uniform_(fresh, a=math.sqrt(5))
    return {
        HIDDEN_WEIGHT: torch.cat([weight, fresh]),
        HIDDEN_BIAS: torch.cat([bias, bias.new_zeros(extra)]),
        NAMES_WEIGHT: torch.cat([names, names.new_zeros(len(names), extra)], dim=1),
    }


def add_names(weights: dict, count: int) -> dict:
    """Give the last layer of a model "count" scores, one for each character.

    The scores which were already learned are kept. The new ones come after them.
    """
    weight: torch.Tensor = weights[NAMES_WEIGHT]
    bias: torch.Tensor = weights[NAMES_BIAS]
    extra: int = count - len(bias)

    return {
        NAMES_WEIGHT: torch.cat([weight, weight.new_zeros(extra, weight.shape[1])]),
        NAMES_BIAS: torch.cat([bias, bias.new_full((extra,), SILENT)]),
    }


@torch.no_grad()
def box_samples(model: torch.nn.Module, dataset, count: int) -> torch.Tensor:
    """Give what the classifier reads in the true boxes of "count" pictures.

    The pictures are taken at regular places of the dataset. The result has one
    row for each box.
    """
    step: int = max(1, len(dataset) // count)
    rows: list = []
    sample: dict = {}
    features: torch.Tensor = torch.empty(0)
    device: torch.device = device_of(model)

    for index in range(0, len(dataset), step)[:count]:
        sample = dataset[index]
        features = model(sample["image"][None].to(device))["features"]
        rows.append(sample_points(features[0], sample["boxes"].to(device), model.input_size))
    return torch.cat(rows)


@torch.no_grad()
def revive_neurons(model: torch.nn.Module, samples: torch.Tensor) -> int:
    """Give new numbers to the neurons of the classifier which never fire.

    Such a neuron adds nothing to the answers, and it cannot learn any more.
    "samples" holds what is read in many boxes. A new neuron fires on half of
    them, and its outgoing numbers are 0. So the answers stay the same with a ReLU, and hardly change with a leak:

        box --> [ new incoming numbers ] --> neuron --> [ 0 ] --> names

    The result is the number of neurons which were changed.
    """
    first: torch.nn.Linear = model.classifier[0]
    silent: torch.Tensor = (first(samples) <= 0).all(dim=0)
    fresh: torch.Tensor = torch.empty_like(first.weight)

    torch.nn.init.kaiming_uniform_(fresh, a=math.sqrt(5))
    first.weight[silent] = fresh[silent]
    first.bias[silent] = -(samples @ fresh[silent].T).median(dim=0).values
    model.classifier[3].weight[:, silent] = 0.0
    return int(silent.sum())


def check_start(saved: dict, config: dict) -> None:
    """Check that the saved model can become the model of "config".

    Its views and its characters must be the first ones of the new model.
    """
    views: list = saved["data"]["preprocess"].get("channels", ["ink"])
    names: list = saved["data"]["class_names"]

    if config["data"]["preprocess"].get("channels", ["ink"])[: len(views)] != views:
        raise ValueError(f"data.preprocess.channels must begin with {views}, as the saved model.")
    if config["data"]["class_names"][: len(names)] != names:
        raise ValueError("The classes of the saved model are not the first ones of the datasets.")


def adapt_weights(weights: dict, saved: dict, config: dict) -> dict:
    """Give the numbers of a saved model, shaped for the model of "config".

    "saved" holds the settings of the saved model.
    """
    new: list = config["data"]["preprocess"].get("channels", ["ink"])
    strides: tuple = (saved["model"].get("stem_stride", 2), config["model"].get("stem_stride", 2))
    adapted: dict = dict(weights)
    count: int = len(config["data"]["class_names"])
    neurons: int = classifier_settings(config["model"])["hidden"]

    check_start(saved, config)
    if neurons != len(weights[HIDDEN_BIAS]):
        adapted.update(widen_hidden(adapted, neurons))
    if count > len(saved["data"]["class_names"]):
        adapted.update(add_names(adapted, count))
    if strides == (2, 1):
        adapted[STEM] = fold_window(weights[STEM])
    if len(new) > 1:
        adapted[MIX] = adapt_mix(weights.get(MIX), len(new), weights[STEM].shape[0], strides[1])
    return adapted


def load_weights(run: dict, path: Path, config: dict) -> None:
    """Give a new training the numbers learned by a saved model, such as "best.pt".

    Only the model and its smooth copy are loaded. The epochs, the optimiser and
    the history start from the beginning.
    """
    state: dict = load_file(path)
    weights: dict = {}
    name: str = ""

    weights = adapt_weights(state.get("ema", state["model"]), state["config"], config)
    for name in ("model", "ema"):
        run[name].load_state_dict(weights)
    logger.info(f"The model starts with the numbers learned in {path}.")
