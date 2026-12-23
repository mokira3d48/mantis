"""Test the drawings of a validation."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from config import load_config
from plots import draw_found, render_epoch, render_picture


def test_a_render_keeps_the_size_of_the_picture(toy_config_file: Path,
                                                tmp_path: Path) -> None:
    """The boxes are placed on the picture at its own size, and a doubt is hidden."""
    config: dict = load_config(str(toy_config_file))
    picture: str = str(tmp_path / "wide.png")
    drawn: np.ndarray = np.empty(0)
    # In the square of the model, this picture covers the lines 42 to 85.
    boxes: np.ndarray = np.array([[0.0, 42.0, 64.0, 85.0], [96.0, 42.0, 128.0, 85.0]])
    prediction: dict = {"boxes": boxes, "scores": np.array([0.9, 0.05]),
                        "labels": np.array([0, 1])}
    truth: dict = {"boxes": boxes[:1], "labels": np.array([0])}

    Image.new("L", (300, 100), 128).save(picture)
    render_picture(picture, prediction, truth, config, tmp_path / "drawn.png")
    drawn = np.asarray(Image.open(tmp_path / "drawn.png"))
    assert drawn.shape == (100, 300, 3)
    # The red line is on the left edge, and the green one just inside.
    assert drawn[50, 0].tolist() == [255, 0, 0] and drawn[50, 2].tolist() == [0, 255, 0]
    assert drawn[50, 149].tolist() != [128, 128, 128]
    assert np.all(drawn[:, 160:] == 128)


@pytest.mark.parametrize("size", [(49, 33), (640, 640), (2377, 900)])
def test_a_found_box_is_drawn_at_any_size(tmp_path: Path, size: tuple) -> None:
    """A tiny and a large picture keep their size, with their box and their name."""
    picture: str = str(tmp_path / "picture.png")
    width, height = size
    drawn: np.ndarray = np.empty(0)
    box: list = [0, 0, width // 2, height]
    found: dict = {"boxes": np.array([box], dtype=np.float32), "scores": np.array([0.5]),
                   "names": ["A"]}

    Image.new("L", size, 128).save(picture)
    draw_found(picture, found, tmp_path / "drawn.png")
    drawn = np.asarray(Image.open(tmp_path / "drawn.png"))
    assert drawn.shape == (height, width, 3)
    assert drawn[height - 1, 0].tolist() == [255, 0, 0]
    # The name is written on a yellow ground.
    assert (drawn == [255, 255, 0]).all(axis=2).any()


@pytest.mark.parametrize("pictures", [0, -1])
def test_the_drawings_can_be_switched_off(toy_config_file: Path, pictures: int) -> None:
    """With no picture asked for, nothing at all is written."""
    config: dict = load_config(str(toy_config_file), (f"eval.epoch_pictures={pictures}",))

    render_epoch([], ([], []), {"map50": 0.0}, config, 1)
    assert not (Path(config["output"]["folder"]) / "renders").exists()
