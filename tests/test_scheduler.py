"""Test how the learning rate changes during a training."""

from pathlib import Path

import pytest
import torch

from config import load_config
from engine import make_scheduler, rate_factor
from train import fit

# Ten epochs of five batches, with two epochs of warm-up.
TRAIN = {"epochs": 10, "optimizer": {"learning_rate": 0.004},
         "scheduler": {"warmup_epochs": 2, "warmup_start_learning_rate": 0.001,
                       "min_learning_rate": 0.0002}}


def rates_of(settings: dict) -> list:
    """Give the learning rate of each batch, then the rate after the last one."""
    weight: torch.nn.Parameter = torch.nn.Parameter(torch.zeros(1))
    optimizer: torch.optim.Optimizer = torch.optim.AdamW(
        [weight], lr=settings["optimizer"]["learning_rate"])
    scheduler: object = make_scheduler(optimizer, settings, 5)
    rates: list = []

    for _ in range(settings["epochs"] * 5):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    return rates + [optimizer.param_groups[0]["lr"]]


def test_the_rate_goes_from_the_start_to_the_minimum() -> None:
    """It rises to the highest value, then falls to the chosen minimum."""
    rates: list = rates_of(TRAIN)

    assert rates[0] == pytest.approx(0.001 + 0.003 / 10)
    assert max(rates) == pytest.approx(0.004) and rates.index(max(rates)) == 9
    assert rates[-1] == pytest.approx(0.0002)
    assert min(rates[10:]) == pytest.approx(0.0002)


def test_the_two_rates_can_be_left_out() -> None:
    """The warm-up then starts near 0, and the minimum is 1 % of the highest rate."""
    rates: list = rates_of({**TRAIN, "scheduler": {"warmup_epochs": 2}})

    assert rates[0] == pytest.approx(0.0004) and rates[-1] == pytest.approx(0.00004)
    assert rate_factor(0, 0, 50, 0.0, 0.01) == 1


def test_a_continued_training_takes_the_new_rates(toy_config_file: Path) -> None:
    """The settings win over the learning rates which were saved."""
    config: dict = load_config(str(toy_config_file), ("train.epochs=1",))
    history: list = []

    fit(config)
    config = load_config(str(toy_config_file), (
        "train.epochs=2", "train.checkpoint.resume=true",
        "train.optimizer.learning_rate=0.002", "train.scheduler.min_learning_rate=0.001"))
    history = fit(config)
    assert history[-1]["learning_rate"] == pytest.approx(0.001)
