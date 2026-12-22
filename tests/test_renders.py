"""Test the drawings of a validation."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from config import load_config
from plots import draw_panel, render_epoch


def test_a_panel_shows_the_truth_and_the_sure_boxes(toy_config_file: Path,
                                                    toy_root: Path) -> None:
    """A box with a low score is hidden, and every true box is drawn."""
    config: dict = load_config(str(toy_config_file))
    picture: str = str(toy_root / "train" / "images" / "picture_00.png")
    boxes: np.ndarray = np.array([[5.0, 5.0, 20.0, 40.0], [60.0, 5.0, 90.0, 40.0]])
    prediction: dict = {"boxes": boxes, "scores": np.array([0.9, 0.05]),
                        "labels": np.array([0, 1])}
    truth: dict = {"boxes": boxes, "labels": np.array([0, 1])}
    figure, axis = plt.subplots()

    draw_panel(axis, picture, prediction, truth, config)
    assert axis.get_title() == "found 1, true 2"
    # There are two green boxes and one red box.
    assert len(axis.patches) == 3
    plt.close(figure)


@pytest.mark.parametrize("pictures", [0, -1])
def test_the_drawings_can_be_switched_off(toy_config_file: Path, pictures: int) -> None:
    """With no picture asked for, nothing at all is written."""
    config: dict = load_config(str(toy_config_file), (f"eval.epoch_pictures={pictures}",))

    render_epoch([], ([], []), {"map50": 0.0}, config, 1)
    assert not (Path(config["output"]["folder"]) / "renders").exists()
