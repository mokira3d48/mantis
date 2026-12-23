"""Shared tools of the tests: a tiny dataset which is drawn by the computer.

    class "0": a full upright bar          class "1": an empty square
          ##                                    #####
          ##                                    #   #
          ##                                    #####

No font and no outside picture is used.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def draw_shape(pen: ImageDraw.ImageDraw, kind: int, left: int, top: int) -> str:
    """Draw one character and give its label line for a picture of 128 pixels."""
    width: int = 10 if kind == 0 else 24
    box: list = [left, top, left + width, top + 28]
    centre_x: float = (left + width / 2) / 128
    centre_y: float = (top + 14) / 128

    if kind == 0:
        pen.rectangle(box, fill=20)
    else:
        pen.rectangle(box, outline=20, width=5)
    return f"{kind} {centre_x} {centre_y} {width / 128} {28 / 128}"


def draw_picture(rng: np.random.Generator, path: Path) -> None:
    """Draw one picture with two characters and write its label file."""
    image: Image.Image = Image.new("L", (128, 128), 230)
    pen: ImageDraw.ImageDraw = ImageDraw.Draw(image)
    lines: list = [
        draw_shape(pen, int(rng.integers(2)), left + int(rng.integers(20)),
                   int(rng.integers(10, 80)))
        for left in (8, 72)
    ]

    image.save(path)
    (path.parent.parent / "labels" / f"{path.stem}.txt").write_text("\n".join(lines))


def draw_folder(folder: Path, count: int, seed: int) -> None:
    """Fill a folder with "images" and "labels"."""
    rng: np.random.Generator = np.random.default_rng(seed)
    index: int = 0

    (folder / "images").mkdir(parents=True)
    (folder / "labels").mkdir()
    for index in range(count):
        draw_picture(rng, folder / "images" / f"picture_{index:02d}.png")


@pytest.fixture(scope="session")
def toy_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create the tiny dataset once for all the tests."""
    root: Path = tmp_path_factory.mktemp("toy")

    (root / "data.yaml").write_text("names: ['0', '1']\n")
    draw_folder(root / "train", 24, 1)
    draw_folder(root / "test", 16, 2)
    return root


def shrink_settings(config: dict, root: Path, output: Path) -> dict:
    """Turn the real settings into very small ones for quick tests."""
    config["data"].update(classes_file=str(root / "data.yaml"), val_from_test=0.5,
                          train_data=str(root / "train"),
                          test_data=str(root / "test"), sample_pictures=2)
    config["data"]["preprocess"].update(input_size=128, window=31)
    # The toy bars are narrow on purpose, so they must not be widened.
    config["data"]["augment"].update(character_shape=None)
    config["model"].update(channels=[8, 16, 16, 32, 32], blocks=[1, 2, 2, 1],
                           neck_channels=16, max_detections=16,
                           classifier={"hidden": 32, "dropout": 0.1})
    config["train"].update(epochs=2)
    config["train"]["loader"].update(batch_size=6, workers=0)
    config["train"]["scheduler"].update(warmup_epochs=1)
    config["train"]["checkpoint"].update(resume=False, keep=3, start_from=None)
    config["eval"].update(examples=2, epoch_pictures=2)
    config["output"]["folder"] = str(output)
    return config


@pytest.fixture
def toy_config_file(toy_root: Path, tmp_path: Path) -> Path:
    """Write a settings file which uses the tiny dataset."""
    text: str = (ROOT / "configs" / "numpr.yaml").read_text(encoding="utf-8")
    config: dict = shrink_settings(yaml.safe_load(text), toy_root, tmp_path / "run")
    path: Path = tmp_path / "toy.yaml"

    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path
