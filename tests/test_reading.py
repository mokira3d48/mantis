"""Test the second reading of the pictures which may have been squashed."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import reading
from config import load_config
from dataset import CharDataset
from predict import load_reader, read_characters
from reading import may_be_squashed, surer_reading, sureness
from speed import Stopwatch
from train import fit


def make_found(*scores: float) -> dict:
    """Make a reading with one box for each score."""
    return {"boxes": np.zeros((len(scores), 4), dtype=np.float32),
            "scores": np.array(scores, dtype=np.float32),
            "labels": np.zeros(len(scores), dtype=np.int64)}


@pytest.mark.parametrize("size, answer", [((640, 640), True), ((100, 104), True),
                                          ((200, 100), False), ((100, 200), False)])
def test_only_a_nearly_square_picture_may_be_squashed(tmp_path: Path, size: tuple,
                                                      answer: bool) -> None:
    """The long side is at most 1.05 times the short one."""
    Image.new("L", size).save(tmp_path / "picture.png")
    assert may_be_squashed(str(tmp_path / "picture.png"), 1.05) is answer


def test_the_sureness_counts_the_sure_boxes() -> None:
    """A score below the threshold adds nothing."""
    assert sureness(make_found(0.9, 0.5, 0.1), 0.3) == pytest.approx(1.4)
    assert sureness(make_found(), 0.3) == 0


@pytest.mark.parametrize("second, taken", [((0.9, 0.8), True), ((0.4,), False)])
def test_the_surer_reading_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                   second: tuple, taken: bool) -> None:
    """The widened reading wins only when the model is surer of it."""
    path: str = str(tmp_path / "square.png")
    frame: np.ndarray = np.array([0, 0, 128, 128], dtype=np.float32)
    config: dict = {"eval": {"score_threshold": 0.3, "restore": {"widen": 2.5, "square": 1.05}}}
    first: dict = make_found(0.7)
    kept: dict = {}

    Image.new("L", (64, 64)).save(path)
    monkeypatch.setattr(reading, "read_widened", lambda *values: (make_found(*second), frame))
    kept = surer_reading(None, path, first, frame, config, Stopwatch())
    assert (kept is not first) == taken


def test_it_can_be_switched_off(tmp_path: Path) -> None:
    """With "restore: null", a picture is read only once."""
    first: dict = make_found(0.7)
    config: dict = {"eval": {"score_threshold": 0.3, "restore": None}}

    assert surer_reading(None, str(tmp_path), first, None, config, Stopwatch()) is first


def test_a_wide_picture_is_read_in_its_own_pixels(toy_config_file: Path, toy_root: Path,
                                                  tmp_path: Path) -> None:
    """The boxes of the final machine stay inside the picture."""
    config: dict = load_config(str(toy_config_file), ("train.epochs=1",))
    path: str = str(tmp_path / "wide.png")
    picture: Path = toy_root / "test" / "images" / "picture_00.png"
    model: torch.nn.Module
    ready: dict = {}
    found: dict = {}

    fit(config)
    Image.open(picture).resize((300, 100)).save(path)
    # A very low score shows boxes even after such a short training.
    config["eval"].update(score_threshold=0.0)
    model, ready = load_reader(config, Path(config["output"]["folder"]) / "best.pt")
    found = read_characters(model, path, ready)
    assert len(found["names"]) == len(found["boxes"]) == len(found["scores"]) > 0
    assert set(found["names"]) <= {"0", "1"}
    assert np.all(found["boxes"] >= 0) and np.all(found["boxes"] <= [300, 100, 300, 100])
    # The characters are given from the left to the right.
    assert np.all(np.diff(found["boxes"][:, 0]) >= 0)


def test_the_boxes_of_a_dataset_follow_the_margins(toy_config_file: Path,
                                                   tmp_path: Path) -> None:
    """A wide picture is in the middle of the square, and so are its boxes."""
    config: dict = load_config(str(toy_config_file))
    path: Path = tmp_path / "images" / "wide.png"
    sample: dict = {}

    path.parent.mkdir()
    (tmp_path / "labels").mkdir()
    Image.new("L", (256, 128), 230).save(path)
    (tmp_path / "labels" / "wide.txt").write_text("0 0.5 0.5 0.25 0.5")
    sample = CharDataset([path], config, False)[0]
    assert sample["frame"].tolist() == [0, 32, 128, 64]
    assert torch.equal(sample["boxes"], torch.tensor([[48.0, 48.0, 80.0, 80.0]]))
