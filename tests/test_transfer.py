"""Test how a new model starts from the numbers of a saved one."""

from pathlib import Path

import pytest
import torch
import yaml

from model import build_model
from transfer import adapt_weights, load_weights, revive_neurons

ROOT = Path(__file__).resolve().parents[1]


def settings(size: int, stem_stride: int, views: list) -> dict:
    """Read the real settings, then choose the size, the first layer and the views."""
    config: dict = yaml.safe_load((ROOT / "configs" / "numpr.yaml").read_text())

    config["data"]["class_names"] = ["0", "1"]
    config["data"]["preprocess"].update(input_size=size, channels=views)
    config["model"]["stem_stride"] = stem_stride
    return config


def adapted_model(source: torch.nn.Module, saved: dict, config: dict) -> torch.nn.Module:
    """Build the model of "config" with the numbers of "source"."""
    model: torch.nn.Module = build_model(config)

    model.load_state_dict(adapt_weights(source.state_dict(), saved, config))
    return model.eval()


def test_a_small_picture_is_read_like_the_enlarged_one() -> None:
    """The stem stride 1 gives the answers of the stride 2 on the doubled picture."""
    saved: dict = settings(128, 2, ["ink"])
    source: torch.nn.Module = build_model(saved).eval()
    picture: torch.Tensor = torch.rand(1, 1, 64, 64)
    doubled: torch.Tensor = picture.repeat_interleave(2, 2).repeat_interleave(2, 3)
    model: torch.nn.Module = adapted_model(source, saved, settings(64, 1, ["ink"]))

    expected: dict = source(doubled)
    found: dict = model(picture)
    assert torch.allclose(found["features"], expected["features"], atol=1e-4)
    assert torch.allclose(found["heat"], expected["heat"], atol=1e-4)


def test_the_new_views_change_nothing_at_first() -> None:
    """Their windows start at 0, so the model answers as before."""
    saved: dict = settings(64, 1, ["ink"])
    source: torch.nn.Module = build_model(saved).eval()
    views: torch.Tensor = torch.rand(1, 3, 64, 64)
    model: torch.nn.Module = adapted_model(source, saved,
                                           settings(64, 1, ["ink", "contrast", "edges"]))

    assert torch.allclose(model(views)["features"], source(views[:, :1])["features"], atol=1e-6)


def test_learned_views_are_kept() -> None:
    """Numbers learned for the other views are copied, not erased."""
    saved: dict = settings(64, 1, ["ink", "contrast"])
    source: torch.nn.Module = build_model(saved)
    wanted: dict = settings(64, 1, ["ink", "contrast", "edges"])
    mix: torch.Tensor = torch.empty(0)

    torch.nn.init.ones_(source.backbone.mix.weight)
    mix = adapt_weights(source.state_dict(), saved, wanted)["backbone.mix.weight"]
    assert mix[:, 0].eq(1).all() and mix[:, 1].eq(0).all()


def test_the_views_must_begin_as_before() -> None:
    """A model which learned the ink cannot read the contrast in its place."""
    saved: dict = settings(64, 1, ["ink"])

    with pytest.raises(ValueError, match="must begin with"):
        adapt_weights(build_model(saved).state_dict(), saved, settings(64, 1, ["contrast"]))


def test_other_classes_are_refused(tmp_path: Path) -> None:
    """A model which names other characters cannot be used as a start."""
    saved: dict = settings(64, 1, ["ink"])
    wanted: dict = settings(64, 1, ["ink"])
    path: Path = tmp_path / "best.pt"

    wanted["data"]["class_names"] = ["A", "B"]
    torch.save({"config": saved, "model": build_model(saved).state_dict()}, path)
    with pytest.raises(ValueError, match="classes"):
        load_weights({}, path, wanted)


def test_new_characters_stay_silent() -> None:
    """The old scores are unchanged, and a new character is not proposed."""
    saved: dict = settings(64, 1, ["ink"])
    wanted: dict = settings(64, 1, ["ink"])
    source: torch.nn.Module = build_model(saved).eval()
    values: torch.Tensor = torch.rand(4, source.classifier[0].in_features)
    model: torch.nn.Module = None

    wanted["data"]["class_names"] = ["0", "1", "a", "b"]
    model = adapted_model(source, saved, wanted)
    assert model.classifier(values).shape == (4, 4)
    assert torch.equal(model.classifier(values)[:, :2], source.classifier(values))
    assert model.classifier(values).softmax(dim=1)[:, 2:].max() < 1e-3


def test_a_wider_classifier_answers_the_same() -> None:
    """The new neurons change nothing until they have learned."""
    saved: dict = settings(64, 1, ["ink"])
    wanted: dict = settings(64, 1, ["ink"])
    source: torch.nn.Module = None
    model: torch.nn.Module = None
    values: torch.Tensor = torch.empty(0)

    saved["model"]["classifier"]["hidden"], wanted["model"]["classifier"]["hidden"] = 8, 20
    source = build_model(saved).eval()
    model = adapted_model(source, saved, wanted)
    values = torch.rand(4, source.classifier[0].in_features)
    assert model.classifier[0].out_features == 20
    assert torch.allclose(model.classifier(values), source.classifier(values), atol=1e-6)


def test_a_narrower_classifier_is_refused() -> None:
    """Learned neurons cannot be thrown away."""
    saved: dict = settings(64, 1, ["ink"])
    wanted: dict = settings(64, 1, ["ink"])

    saved["model"]["classifier"]["hidden"], wanted["model"]["classifier"]["hidden"] = 20, 8
    with pytest.raises(ValueError, match="model.classifier.hidden"):
        adapt_weights(build_model(saved).state_dict(), saved, wanted)


def test_silent_neurons_fire_again_and_change_no_answer() -> None:
    """A neuron which never fired gets new numbers, and the names stay the same."""
    config: dict = yaml.safe_load((ROOT / "configs" / "numpr.yaml").read_text())
    config["data"]["class_names"] = ["0", "1"]
    # With a plain ReLU, a silent neuron adds nothing at all to the answers.
    config["model"]["classifier"]["leak"] = 0.0
    model: torch.nn.Module = build_model(config).eval()
    samples: torch.Tensor = torch.rand(40, model.classifier[0].in_features)
    before: torch.Tensor = torch.empty(0)

    with torch.no_grad():
        model.classifier[0].bias[:5] = -1000.0
        before = model.classifier(samples)
    assert revive_neurons(model, samples) >= 5
    with torch.no_grad():
        assert torch.allclose(model.classifier(samples), before, atol=1e-5)
        assert (model.classifier[0](samples) > 0).any(dim=0).all()
    assert revive_neurons(model, samples) == 0
