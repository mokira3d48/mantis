"""Test the shapes, the cost and the losses of the model."""

from pathlib import Path

import pytest
import torch
import yaml

from architecture import describe_model
from complexity import LIMIT, count_operations
from decode import boxes_at, find_peaks
from losses import (build_targets, compute_loss, encode_boxes, focal_loss, heat_target,
                    spread_cells)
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
    """One cell of the maps covers "stem_stride" times 2 pixels of the picture."""
    config: dict = real_config(36)
    cells: int = 128 // config["model"]["stem_stride"] // 2
    width: int = config["model"]["neck_channels"]
    model: torch.nn.Module = build_model(config).eval()
    outputs: dict = model(torch.zeros(2, model.views, 128, 128))
    boxes: list = [torch.tensor([[4.0, 4.0, 40.0, 60.0]]), torch.zeros(0, 4)]

    assert outputs["heat"].shape == (2, 1, cells, cells)
    assert outputs["local"].shape == (2, width, cells, cells)
    assert model.classify(outputs["features"], boxes).shape == (1, 36)


def test_reading_some_cells_equals_reading_every_cell() -> None:
    """The lighter box head gives what one whole convolution would give."""
    model: torch.nn.Module = build_model(real_config(36)).eval()
    local: torch.Tensor = torch.rand(2, 24, 64, 64)
    rows: torch.Tensor = torch.tensor([0, 1, 1])
    cells: torch.Tensor = torch.tensor([[3, 5], [60, 0], [7, 63]])
    last: torch.nn.Conv2d = model.box_head[1]
    whole: torch.Tensor = torch.nn.functional.conv2d(local, last.weight, last.bias)
    expected: torch.Tensor = whole[rows, :, cells[:, 1], cells[:, 0]]
    sizes, offsets = model.read_boxes(local, rows, cells)

    assert torch.allclose(last(local), whole[:, :1], atol=1e-5)
    assert torch.allclose(sizes, expected[:, 1:3], atol=1e-5)
    assert torch.allclose(offsets, expected[:, 3:], atol=1e-5)


def test_folding_keeps_the_answers() -> None:
    """The lighter model used for tests answers like the trained one."""
    model: torch.nn.Module = build_model(real_config(36)).eval()
    images: torch.Tensor = torch.rand(1, model.views, 128, 128)
    expected: dict = model(images)
    found: dict = fuse_model(model)(images)

    assert torch.allclose(found["heat"], expected["heat"], atol=1e-4)
    assert torch.allclose(found["features"], expected["features"], atol=1e-4)


def sample_of(model: torch.nn.Module, count: int) -> dict:
    """Give a made-up element of a dataset, which holds "count" boxes."""
    boxes: torch.Tensor = torch.tensor([[8.0, 8.0, 40.0, 40.0]]).repeat(count, 1)

    return {"image": torch.rand(model.views, 128, 128), "boxes": boxes, "path": "folder/a.png"}


def test_the_table_shows_every_layer() -> None:
    """The architecture table has all the layers, the classifier included."""
    config: dict = real_config(36)
    model: torch.nn.Module = build_model(config)
    count: int = sum(value.numel() for value in model.parameters())
    layers: list = [type(layer).__name__ for layer in model.modules()]
    table: str = describe_model(model, sample_of(model, 3))
    kind: str = ""

    for kind in ("Conv2d", "BatchNorm2d", "Linear"):
        assert table.count(f"\u2500{kind} (") == layers.count(kind) > 0
    assert f"Total params: {count:,}" in table
    assert "(classifier)" in table
    # The sizes come from the data: this picture and its three boxes.
    assert "a.png, which holds 3 characters" in table
    assert "[3, 216]" in table


@pytest.mark.parametrize("training", [True, False])
def test_the_table_leaves_the_model_as_it_was(training: bool) -> None:
    """Showing the layers changes neither the mode nor the random numbers."""
    config: dict = real_config(36)
    model: torch.nn.Module = build_model(config).train(training)
    sample: dict = sample_of(model, 2)
    state: torch.Tensor = torch.get_rng_state()

    describe_model(model, sample)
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
    batch: dict = {"images": torch.rand(2, model.views, 128, 128),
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
    model: torch.nn.Module = build_model(real_config(36)).eval()
    local: torch.Tensor = torch.zeros(1, 24, 64, 64)
    found: torch.Tensor = torch.empty(0)
    scores, cells = find_peaks(targets["heat"][0, 0], 2)

    # The last layer copies the four first maps, which hold the targets.
    with torch.no_grad():
        model.box_head[1].weight.zero_()
        model.box_head[1].weight[1:, :4, 0, 0] = torch.eye(4)
        model.box_head[1].bias.zero_()
    local[0, :4, targets["cells"][:, 1], targets["cells"][:, 0]] = torch.cat(
        [targets["size"], targets["offset"]], dim=1).T
    assert scores.tolist() == [1.0, 1.0]
    with torch.no_grad():
        found = boxes_at(model, {"local": local}, 0, cells)
    assert torch.allclose(found.sort(dim=0).values, boxes.sort(dim=0).values, atol=1e-4)


def test_the_dropout_comes_from_the_settings() -> None:
    """The share of neurons which training switches off can be chosen."""
    config: dict = real_config(36)
    config["model"]["classifier"] = {"hidden": 40, "dropout": 0.35}
    model: torch.nn.Module = build_model(config)

    assert model.classifier[1].negative_slope == 0.0
    assert model.classifier[2].p == 0.35
    assert model.classifier[0].out_features == 40


def test_an_older_saved_model_keeps_its_classifier() -> None:
    """Models saved before the section "classifier" are still built."""
    config: dict = real_config(36)
    model: torch.nn.Module = None

    del config["model"]["classifier"]
    config["model"]["hidden"] = 24
    model = build_model(config)

    assert model.classifier[0].out_features == 24
    assert model.classifier[2].p == 0.1


def test_the_leak_comes_from_the_settings() -> None:
    """A silent neuron can still pass a small share of its number."""
    config: dict = real_config(36)
    config["model"]["classifier"]["leak"] = 0.2
    model: torch.nn.Module = build_model(config)

    assert model.classifier[1].negative_slope == 0.2


def test_the_neighbours_of_a_centre_learn_the_same_box() -> None:
    """Each neighbour cell gives the same centre as the true cell."""
    targets: dict = build_targets([torch.tensor([[21.0, 40.0, 63.0, 101.0]])], 32)
    spread: dict = spread_cells(targets, 1, 32)
    centres: torch.Tensor = spread["cells"] + spread["offset"]
    alone: dict = spread_cells(targets, 0, 32)

    assert len(spread["cells"]) == 9
    assert torch.allclose(centres, (targets["cells"] + targets["offset"]).expand(9, 2))
    assert spread["weight"].max() == 1 and spread["weight"].min() > 0
    assert torch.equal(alone["cells"], targets["cells"]) and alone["weight"].tolist() == [1.0]


def test_a_neighbour_outside_the_map_is_left_out() -> None:
    """A character in a corner has only the neighbours which exist."""
    targets: dict = build_targets([torch.tensor([[0.0, 0.0, 6.0, 6.0]]), torch.zeros(0, 4)], 32)

    assert len(spread_cells(targets, 1, 32)["cells"]) == 4
