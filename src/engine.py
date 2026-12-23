"""Run one pass of training or of validation.

    one epoch of training          one validation
    ---------------------          --------------
    batch --> loss --> step        batch --> loss and boxes --> measures
                  |                (with the smooth copy of the model)
                  +--> update the smooth copy (EMA) of the model
"""

import copy
import math

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from decode import detect
from hardware import device_of, move_batch
from losses import compute_loss
from metrics import evaluate
from progress import progress_bar, show_losses
from reading import surer_reading
from speed import Stopwatch


def make_optimizer(model: torch.nn.Module, settings: dict) -> torch.optim.Optimizer:
    """Create the AdamW optimiser.

    The weight decay is not applied to the biases and to the normalisations.
    """
    weights: list = [value for value in model.parameters() if value.ndim > 1]
    others: list = [value for value in model.parameters() if value.ndim <= 1]
    groups: list = [
        {"params": weights, "weight_decay": settings["weight_decay"]},
        {"params": others, "weight_decay": 0.0},
    ]

    return torch.optim.AdamW(groups, lr=settings["learning_rate"])


def rate_factor(step: int, warmup: int, total: int, start: float, floor: float) -> float:
    """Give the share of the learning rate to use at one step.

    "start" is the share before the first batch, and "floor" the lowest share,
    reached at the end:

        share
          1 |           .--.
            |          /    `--.
            |         /         `--._
      start |--------'               `---.___  floor
            +------------------------------------> steps
             <warm-up><-------- cosine -------->
    """
    progress: float = min(1.0, max(0.0, (step - warmup) / max(1, total - warmup)))

    if step < warmup:
        return start + (1 - start) * (step + 1) / warmup
    return floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2


def make_scheduler(optimizer: torch.optim.Optimizer, settings: dict,
                   steps: int) -> torch.optim.lr_scheduler.LambdaLR:
    """Create the schedule, where "steps" is the number of batches per epoch.

    "settings" is the section "train". Its learning rates become shares of
    "optimizer.learning_rate", which is the highest one.
    """
    values: dict = settings["scheduler"]
    highest: float = settings["optimizer"]["learning_rate"]
    warmup: int = values["warmup_epochs"] * steps
    total: int = settings["epochs"] * steps
    start: float = values.get("warmup_start_learning_rate", 0.0) / highest
    floor: float = values.get("min_learning_rate", 0.01 * highest) / highest

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: rate_factor(step, warmup, total, start, floor)
    )


def make_ema(model: torch.nn.Module) -> torch.nn.Module:
    """Create the smooth copy of the model, which is the one we keep and test."""
    smooth: torch.nn.Module = copy.deepcopy(model).eval()

    return smooth.requires_grad_(False)


@torch.no_grad()
def update_ema(smooth: torch.nn.Module, model: torch.nn.Module, updates: int,
               decay: float) -> None:
    """Move the smooth copy a little towards the current model.

    The copy follows the model quickly at the start and more slowly later.
    """
    rate: float = decay * (1 - math.exp(-updates / 200))
    average: torch.Tensor = torch.empty(0)
    current: torch.Tensor = torch.empty(0)

    for average, current in zip(smooth.state_dict().values(), model.state_dict().values()):
        if average.dtype.is_floating_point:
            average.mul_(rate).add_(current, alpha=1 - rate)
        else:
            average.copy_(current)


def train_step(run: dict, batch: dict, config: dict) -> dict:
    """Learn from one batch and give the losses as plain numbers."""
    model: torch.nn.Module = run["model"]
    loss, parts = compute_loss(model, model(batch["images"]), batch, config)

    if not torch.isfinite(loss):
        raise RuntimeError("The loss is no longer a finite number, so training stops.")
    run["optimizer"].zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
    run["optimizer"].step()
    run["scheduler"].step()
    run["updates"] += 1
    update_ema(run["ema"], model, run["updates"], config["train"]["ema"]["decay"])
    return {"loss": loss.item(), **{name: value.item() for name, value in parts.items()}}


def average(records: list) -> dict:
    """Give the mean of each value over a list of dictionaries."""
    names: list = list(records[0])

    return {name: sum(record[name] for record in records) / len(records) for name in names}


def train_one_epoch(run: dict, loader: DataLoader, config: dict) -> dict:
    """Show all the training pictures once; give the mean losses and the speed.

    The speed of the model covers the whole learning step.
    """
    bar: tqdm = progress_bar(loader, f"Epoch {run['epoch']}/{config['train']['epochs']} train")
    clock: Stopwatch = Stopwatch()
    records: list = []
    batch: dict = {}
    device: torch.device = device_of(run["model"])
    moved: dict = {}

    run["model"].train()
    for batch in bar:
        moved = clock.measure("prepare", move_batch, batch, device)
        records.append(clock.measure("model", train_step, run, moved, config))
        clock.add_batch(batch)
        show_losses(bar, average(records), clock.live_fps())
    return {**average(records), **clock.speed()}


def truths_of(batch: dict) -> list:
    """Give the true boxes and classes of a batch as NumPy arrays.

    The arrays are copies. A tensor made by a helper of the loader lives in
    shared memory, and it holds one open file as long as it is used. The truths
    are kept until the end of a validation, so without a copy a large dataset
    passes the limit of open files of the system, and the program stops with
    "received 0 items of ancdata".

        helper --> tensor + 1 open file --> copy --> kept until the measures
                                    |
                                    +--> the tensor is freed with its batch,
                                         and its file is closed
    """
    return [
        {"boxes": boxes.numpy().copy(), "labels": labels.numpy().copy()}
        for boxes, labels in zip(batch["boxes"], batch["labels"])
    ]


def collect_batch(model: torch.nn.Module, batch: dict, config: dict,
                  clock: Stopwatch) -> tuple:
    """Give the losses, the predictions and the truths of one batch.

    A nearly square picture is read a second time, widened, as on the final
    machine (see "reading.py"). The computation of the losses is not timed,
    because the final machine does not need it.

    The model receives the tensors on its device. The truths come from the batch
    as it was, which stays on the processor.
    """
    moved: dict = clock.measure("prepare", move_batch, batch, device_of(model))
    outputs: dict = clock.measure("model", model, moved["images"])
    loss, parts = compute_loss(model, outputs, moved, config)
    values: dict = {"loss": loss.item(), **{key: value.item() for key, value in parts.items()}}

    found: list = clock.measure("decode", detect, model, outputs, config, clock)
    found = [surer_reading(model, path, first, frame, config, clock)
             for path, first, frame in zip(batch["paths"], found, batch["frames"])]

    clock.add_batch(batch)
    return values, found, truths_of(batch)


@torch.no_grad()
def collect(model: torch.nn.Module, loader: DataLoader, config: dict, label: str) -> tuple:
    """Run the model on all the pictures of a loader.

    The result holds the mean losses and the speed, the predictions and the
    truths. The "label" is the text shown in front of the progress bar.
    """
    bar: tqdm = progress_bar(loader, label)
    clock: Stopwatch = Stopwatch()
    records: list = []
    batch: dict = {}

    model.eval()
    for batch in bar:
        records.append(collect_batch(model, batch, config, clock))
        show_losses(bar, average([losses for losses, _, _ in records]), clock.live_fps())
    return ({**average([losses for losses, _, _ in records]), **clock.speed()},
            [picture for _, found, _ in records for picture in found],
            [picture for _, _, truth in records for picture in truth])


def validate(model: torch.nn.Module, loader: DataLoader, config: dict, label: str) -> tuple:
    """Give the mean validation losses and speed, the measures and what was found.

    The third result holds the predictions and the truths, which are drawn later.
    """
    losses, predictions, truths = collect(model, loader, config, label)
    classes: int = len(config["data"]["class_names"])
    threshold: float = config["eval"]["score_threshold"]

    return losses, evaluate(predictions, truths, classes, threshold), (predictions, truths)
