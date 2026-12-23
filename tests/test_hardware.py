"""Test that the model can compute on a graphics card as well as on the processor.

A test machine often has no graphics card. PyTorch offers the device "meta",
which keeps the shapes of the tensors but no numbers. We make it the default
device, while the data and the model stay on the processor. So a tensor which is
created without the device of its data appears on "meta", and we note it.
"""

from pathlib import Path

import numpy as np
import pytest
import torch
from torch.overrides import TorchFunctionMode

import checkpoint
import dataset
import speed
from config import load_config
from dataset import build_loader, split_test_set
from decode import detect
from hardware import as_input, choose_device, describe_device, device_of, move_batch
from losses import compute_loss
from model import build_model


class Strays(TorchFunctionMode):
    """Note the name of every function which gives a tensor on "meta"."""

    def __init__(self) -> None:
        """Start with an empty list."""
        super().__init__()
        self.names: list = []

    def __torch_function__(self, function, types, args=(), kwargs=None):
        """Run one function of PyTorch and look at where its results are."""
        result = function(*args, **(kwargs or {}))
        values: list = list(result) if isinstance(result, (tuple, list)) else [result]

        if any(isinstance(value, torch.Tensor) and value.is_meta for value in values):
            self.names.append(function.__name__)
        return result


def toy_batch(config: dict) -> dict:
    """Give one batch of the tiny dataset, on the processor."""
    paths: list = split_test_set(config["data"])[1]

    return next(iter(build_loader(paths, config, False)))


def test_every_new_tensor_follows_the_data(toy_config_file: Path) -> None:
    """The losses and the decoding never leave a tensor on the default device.

        default device: "meta"           data and model: processor

        torch.full(...)                     --> appears on "meta"    wrong
        torch.full(..., device=boxes.device) --> stays with the data  right
    """
    config: dict = load_config(str(toy_config_file))
    batch: dict = toy_batch(config)
    model: torch.nn.Module = build_model(config)
    strays: Strays = Strays()
    loss: torch.Tensor = torch.empty(0)
    found: list = []

    # With 0, the model which has not learned yet still finds some boxes.
    config["eval"]["score_minimum"] = 0.0
    with torch.device("meta"), strays:
        loss = compute_loss(model, model(batch["images"]), batch, config)[0]
        loss.backward()
        found = detect(model.eval(), model(batch["images"]), config)
    assert strays.names == []
    assert sum(len(picture["boxes"]) for picture in found) > 0


@pytest.mark.parametrize("card", [True, False])
def test_auto_takes_the_card_when_there_is_one(monkeypatch: pytest.MonkeyPatch,
                                               card: bool) -> None:
    """"auto" follows the machine, and "cpu" never takes the card."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: card)
    assert choose_device("auto").type == ("cuda" if card else "cpu")
    assert choose_device("cpu").type == "cpu"


@pytest.mark.parametrize("name", ["cuda", "rocm"])
def test_a_card_which_is_asked_for_must_be_there(monkeypatch: pytest.MonkeyPatch,
                                                 name: str) -> None:
    """Both names give the card, and stop the program when there is none."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert choose_device(name).type == "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="sees no graphics card"):
        choose_device(name)


def test_an_unknown_device_is_refused(toy_config_file: Path) -> None:
    """A wrong name is found when the settings are read."""
    with pytest.raises(ValueError, match="train.device"):
        choose_device("tpu")
    with pytest.raises(ValueError, match="train.device"):
        load_config(str(toy_config_file), ("train.device=tpu",))


@pytest.mark.parametrize("hip, system", [(None, "CUDA"), ("7.2", "ROCm")])
def test_the_device_is_described_in_words(monkeypatch: pytest.MonkeyPatch, hip: str | None,
                                          system: str) -> None:
    """The message names the card and the system which drives it."""
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "Card")
    assert describe_device(torch.device("cuda")) == f"the graphics card Card ({system})"
    assert describe_device(torch.device("cpu")) == "the processor"


def test_a_batch_moves_to_the_model() -> None:
    """The tensors follow the model, and the rest of the batch stays."""
    batch: dict = {"images": torch.zeros(2, 1, 4, 4), "boxes": [torch.zeros(3, 4)],
                   "labels": [torch.zeros(3)], "paths": ["a"], "seconds": 1.0}
    moved: dict = move_batch(batch, torch.device("meta"))

    assert moved["images"].is_meta and moved["boxes"][0].is_meta and moved["labels"][0].is_meta
    assert moved["paths"] is batch["paths"] and moved["seconds"] == 1.0
    assert batch["images"].device.type == "cpu"


def test_one_picture_is_sent_to_the_model() -> None:
    """The views of a new picture go where the numbers of the model are."""
    model: torch.nn.Module = torch.nn.Linear(2, 2).to("meta")
    views: np.ndarray = np.zeros((1, 4, 4), dtype=np.float32)

    assert device_of(model).type == "meta"
    assert as_input(views, model).shape == (1, 1, 4, 4) and as_input(views, model).is_meta
    assert device_of(torch.nn.ReLU()).type == "cpu"


def test_the_clock_waits_for_the_card(monkeypatch: pytest.MonkeyPatch) -> None:
    """A time is read only when the card has finished, before and after a part."""
    waits: list = []

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: waits.append(True))
    speed.Stopwatch().measure("model", len, "ab")
    assert len(waits) == 2


def test_a_card_gets_memory_which_is_copied_fast(toy_config_file: Path,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """The loader pins its memory only when the model computes on a card."""
    config: dict = load_config(str(toy_config_file))
    paths: list = split_test_set(config["data"])[1]

    monkeypatch.setattr(dataset, "choose_device", lambda name: torch.device("cuda"))
    assert build_loader(paths, config, False).pin_memory
    monkeypatch.setattr(dataset, "choose_device", lambda name: torch.device("cpu"))
    assert not build_loader(paths, config, False).pin_memory


def small_run() -> dict:
    """Give the smallest thing which can be saved as a training."""
    model: torch.nn.Module = torch.nn.Linear(2, 2)
    optimizer: torch.optim.Optimizer = torch.optim.AdamW(model.parameters())

    return {"model": model, "ema": torch.nn.Linear(2, 2), "optimizer": optimizer,
            "scheduler": torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0),
            "epoch": 1, "best": 0.5, "updates": 3, "history": []}


def test_a_checkpoint_keeps_the_random_numbers_of_the_card(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A training on a card continues with the same random draws."""
    config: dict = {"train": {"optimizer": {"learning_rate": 0.001}},
                    "data": {"test_data": "test", "val_from_test": 0.5, "split_seed": 1}}
    path: Path = tmp_path / "last.pt"
    drawn: torch.Tensor = torch.tensor([1, 2, 3], dtype=torch.uint8)
    given: list = []

    monkeypatch.setattr(checkpoint, "device_of", lambda model: torch.device("cuda"))
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda: drawn)
    monkeypatch.setattr(torch.cuda, "set_rng_state", given.append)
    checkpoint.save_file(checkpoint.run_state(small_run(), config), path)
    checkpoint.restore(small_run(), path, config)
    assert len(given) == 1 and torch.equal(given[0], drawn)
