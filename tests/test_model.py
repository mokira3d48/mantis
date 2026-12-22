"""Test the shapes, the cost and the losses of the model."""

from pathlib import Path

import pytest
import torch
import yaml

from architecture import describe_model
from complexity import LIMIT, count_operations
from decode import boxes_at, find_peaks
from losses import build_targets, compute_loss, encode_boxes, focal_loss, heat_target
from model import build_model, fuse_model

ROOT = Path(__file__).resolve().parents[1]


def real_config(classes: int) -> dict:
    """Read the real settings, with a chosen number of classes."""
    config: dict = yaml.safe_load((ROOT / "configs" / "numpr.yaml").read_text())

    config["data"]["class_names"] = [str(index) for index in range(classes)]
    return config


@pytest.mark.parametrize("classes", [36, 62])
def test_the_model_stays_under_the_limit(classes: int) -> None:
    """One picture costs at most 50 million additions and multiplications."""
    assert count_operations(real_config(classes))["total"] <= LIMIT


def test_the_maps_have_the_right_shape() -> None:
    """A picture of 256 pixels gives maps of 64 cells."""
    model: torch.nn.Module = build_model(real_config(36)).eval()
    outputs: dict = model(torch.zeros(2, 1, 256, 256))
    boxes: list = [torch.tensor([[4.0, 4.0, 40.0, 60.0]]), torch.zeros(0, 4)]

    assert outputs["heat"].shape == (2, 1, 64, 64)
    assert outputs["size"].shape == outputs["offset"].shape == (2, 2, 64, 64)
    assert model.classify(outputs["features"], boxes).shape == (1, 36)


def test_folding_keeps_the_answers() -> None:
    """The lighter model used for tests answers like the trained one."""
    model: torch.nn.Module = build_model(real_config(36)).eval()
    images: torch.Tensor = torch.rand(1, 1, 256, 256)
    expected: dict = model(images)
    found: dict = fuse_model(model)(images)

    assert torch.allclose(found["heat"], expected["heat"], atol=1e-4)
    assert torch.allclose(found["features"], expected["features"], atol=1e-4)


def test_the_table_shows_every_layer() -> None:
    """The architecture table has all the layers, the classifier included."""
    config: dict = real_config(36)
    model: torch.nn.Module = build_model(config)
    count: int = sum(value.numel() for value in model.parameters())
    layers: list = [type(layer).__name__ for layer in model.modules()]
    table: str = describe_model(model, config)
    kind: str = ""

    for kind in ("Conv2d", "BatchNorm2d", "Linear"):
        assert table.count(f"\u2500{kind} (") == layers.count(kind) > 0
    assert f"Total params: {count:,}" in table
    assert "(classifier)" in table


@pytest.mark.parametrize("training", [True, False])
def test_the_table_leaves_the_model_as_it_was(training: bool) -> None:
    """Showing the layers changes neither the mode nor the random numbers."""
    config: dict = real_config(36)
    model: torch.nn.Module = build_model(config).train(training)
    state: torch.Tensor = torch.get_rng_state()

    describe_model(model, config)
    assert all(layer.training == training for layer in model.modules())
    assert torch.equal(state, torch.get_rng_state())


def test_the_target_is_one_at_the_centre() -> None:
    """The soft spot of a character peaks on the cell of its centre."""
    boxes: torch.Tensor = torch.tensor([[20.0, 40.0, 60.0, 100.0]])
    cells, _, _ = encode_boxes(boxes, 64)
    heat: torch.Tensor = heat_target(cells, boxes, 64)

    assert cells.tolist() == [[10, 17]]
    assert heat[17, 10] == 1 and heat.sum() > 1
    assert heat_target(cells[:0], boxes[:0], 64).sum() == 0


def test_a_good_map_has_a_smaller_loss() -> None:
    """The focal loss rewards the right map."""
    target: torch.Tensor = torch.zeros(1, 1, 8, 8)
    good: torch.Tensor = torch.full((1, 1, 8, 8), -9.0)

    target[0, 0, 3, 3] = 1
    good[0, 0, 3, 3] = 9
    assert focal_loss(good, target) < 0.01 < focal_loss(-good, target)


def test_every_weight_receives_a_gradient() -> None:
    """The four losses together train all the parts of the model."""
    config: dict = real_config(36)
    model: torch.nn.Module = build_model(config)
    batch: dict = {"images": torch.rand(2, 1, 256, 256),
                   "boxes": [torch.tensor([[10.0, 10, 60, 90]]), torch.zeros(0, 4)],
                   "labels": [torch.tensor([5]), torch.zeros(0, dtype=torch.long)]}
    loss, parts = compute_loss(model, model(batch["images"]), batch, config)

    loss.backward()
    assert set(parts) == {"heat", "size", "offset", "class"}
    assert all(value.grad is not None for value in model.parameters())


def test_perfect_maps_give_back_the_boxes() -> None:
    """Reading the targets returns the boxes which made them."""
    boxes: torch.Tensor = torch.tensor([[21.0, 40.0, 63.0, 101.0], [130.0, 8.0, 150.0, 50.0]])
    targets: dict = build_targets([boxes], 64)
    outputs: dict = {name: torch.zeros(1, 2, 64, 64) for name in ("size", "offset")}
    scores, cells = find_peaks(targets["heat"][0, 0], 2)
    name: str = ""

    for name in outputs:
        outputs[name][0, :, targets["cells"][:, 1], targets["cells"][:, 0]] = targets[name].T
    assert scores.tolist() == [1.0, 1.0]
    assert torch.allclose(boxes_at(outputs, 0, cells).sort(dim=0).values,
                          boxes.sort(dim=0).values, atol=1e-4)
