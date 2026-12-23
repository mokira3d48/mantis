"""Test the reading of pictures as in real use, and where the boxes are."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from config import load_config
from dataset import CharDataset
from predict import load_reader, read_characters
from preprocess import frame_for
from train import fit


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
    assert frame_for(path, config["data"]["preprocess"]).tolist() == [0, 32, 128, 64]
    assert torch.equal(sample["boxes"], torch.tensor([[48.0, 48.0, 80.0, 80.0]]))


def test_the_final_machine_loads_no_training_code() -> None:
    """The augmentation is not deployed with the model, only the preprocessing."""
    program: str = "import sys; import predict; print(*sys.modules)"
    folder: Path = Path(__file__).parents[1] / "src"
    loaded: set = set(subprocess.run([sys.executable, "-c", program], cwd=folder, check=True,
                                     capture_output=True, text=True).stdout.split())

    assert {"predict", "preprocess"} <= loaded
    assert not loaded & {"augment", "dataset", "engine", "losses"}
