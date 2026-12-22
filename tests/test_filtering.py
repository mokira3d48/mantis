"""Test the choice of the pictures, and the cache which remembers it.

    a small folder, one mistake per picture --> filter_folder --> the good ones
                                                      |
                                                 "cache.json"
"""

import json
import shutil
from pathlib import Path

import pytest
from PIL import Image

import filtering
from dataset import split_test_set
from filtering import CACHE_NAME, filter_folder
from labels import read_label

DATA = {"class_names": ["0", "1"], "filter": {"keep_empty": False}}
GOOD = "0 0.5 0.5 0.2 0.4"
# The name of a picture, the text of its label file and why it is left out.
CASES = (
    ("good", GOOD, ""),
    ("twice", f"{GOOD}\n{GOOD}", ""),
    ("polygon", "1 0.1 0.2 0.5 0.1 0.6 0.7", ""),
    ("empty", "", "an empty label file"),
    ("words", "zero 0.5 0.5 0.2 0.4", "a label line which is not made of numbers"),
    ("short", "0 0.5 0.5", "a label line with a wrong number of values"),
    ("class", "7 0.5 0.5 0.2 0.4", "an unknown class"),
    ("outside", "0 0.95 0.5 0.4 0.4", "a box which leaves the picture"),
    ("flat", "0 0.5 0.5 0.0 0.4", "a box without any area"),
    ("both", f"{GOOD}\n1 0.5 0.5 0.2 0.4", "two different classes for one character"),
)


def add_picture(folder: Path, name: str, label: str, shade: int) -> None:
    """Draw a plain grey picture, and write its label file."""
    Image.new("L", (32, 32), shade).save(folder / "images" / f"{name}.png")
    (folder / "labels" / f"{name}.txt").write_text(label)


@pytest.fixture
def mistakes(tmp_path: Path) -> Path:
    """Create a folder which holds one example of each problem."""
    folder: Path = tmp_path / "train"
    shade: int = 0

    (folder / "images").mkdir(parents=True)
    (folder / "labels").mkdir()
    for shade, (name, label, _) in enumerate(CASES):
        add_picture(folder, name, label, shade)
    add_picture(folder, "alone", GOOD, 100)
    (folder / "labels" / "alone.txt").unlink()
    add_picture(folder, "broken", GOOD, 101)
    (folder / "images" / "broken.png").write_bytes(b"not a picture")
    # This file is the same, byte for byte, as the picture "good".
    add_picture(folder, "zz_copy", GOOD, 0)
    (folder / "labels" / "nothing.txt").write_text(GOOD)
    return folder


def stems(paths: list) -> list:
    """Give the names of some pictures, without folder and without suffix."""
    return [path.stem for path in paths]


def test_each_mistake_is_named_in_the_cache(mistakes: Path) -> None:
    """The cache lists the pictures which work, and why the others do not."""
    readable, kept = filter_folder(str(mistakes), DATA)
    content: dict = json.loads((mistakes / CACHE_NAME).read_text())
    expected: dict = {f"images/{name}.png": reason for name, _, reason in CASES if reason}

    expected.update({"images/alone.png": "no label file",
                     "images/broken.png": "a damaged picture",
                     "images/zz_copy.png": "a copy of another picture"})
    assert content["left_out"] == expected
    assert content["pictures"] == ["images/good.png", "images/polygon.png", "images/twice.png"]
    assert content["labels_without_picture"] == ["labels/nothing.txt"]
    assert stems(kept) == ["good", "polygon", "twice"]
    assert set(stems(readable)) == {*(name for name, _, _ in CASES), "zz_copy"}
    assert read_label(mistakes / "labels" / "twice.txt").shape == (1, 5)


def test_the_cache_spares_a_second_check(mistakes: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """When nothing has changed, the pictures are not examined again."""
    first: tuple = filter_folder(str(mistakes), DATA)

    # A second examination would now stop the test with an error.
    monkeypatch.setattr(filtering, "check_folder", None)
    assert filter_folder(str(mistakes), DATA) == first


def test_a_corrected_label_is_seen(mistakes: Path) -> None:
    """A label which changes makes the cache out of date."""
    kept: list = []

    filter_folder(str(mistakes), DATA)
    (mistakes / "labels" / "empty.txt").write_text(GOOD)
    kept = filter_folder(str(mistakes), DATA)[1]
    assert "empty" in stems(kept)


def test_empty_label_files_can_be_kept(mistakes: Path) -> None:
    """A change of the settings also makes the cache out of date."""
    kept: list = []

    filter_folder(str(mistakes), DATA)
    kept = filter_folder(str(mistakes), {**DATA, "filter": {"keep_empty": True}})[1]
    assert "empty" in stems(kept)


def test_a_broken_cache_is_written_again(mistakes: Path) -> None:
    """A half written cache does not stop the program."""
    kept: list = []

    (mistakes / CACHE_NAME).write_text("{ half a file")
    kept = filter_folder(str(mistakes), DATA)[1]
    assert len(kept) == 3
    assert json.loads((mistakes / CACHE_NAME).read_text())["pictures"]


def test_the_filter_moves_no_photo_to_the_other_group(toy_root: Path, tmp_path: Path) -> None:
    """A picture which is left out changes nothing for the other pictures."""
    folder: Path = tmp_path / "test"
    data: dict = {**DATA, "test_data": str(folder), "val_from_test": 0.5, "split_seed": 1}
    before: tuple = ()
    after: tuple = ()

    shutil.copytree(toy_root / "test", folder)
    before = split_test_set(data)
    (folder / "labels" / "picture_00.txt").write_text("")
    after = split_test_set(data)
    assert [stems(group) for group in after] == [
        [name for name in stems(group) if name != "picture_00"] for group in before]
