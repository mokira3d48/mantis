"""Choose the pictures of a dataset folder, and remember the choice in a cache.

    train/   (and the same for test/)
      |-- images/
      |-- labels/
      `-- cache.json   <-- the pictures which work, and the others with a reason

    start of a program
          |
    is "cache.json" up to date? ---- yes ----> use its list, which is quick
          |
          no ----> check every picture ----> write "cache.json" again

A picture is left out when it has no label file, when it is damaged, when its
label is wrong or empty, or when it copies another picture. No picture and no
label is ever changed or deleted.
"""

import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from loguru import logger
from PIL import Image

from labels import label_path, label_problem, read_label
from progress import progress_bar

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp")
CACHE_NAME = "cache.json"
# Raise this number when a rule of this file or of "labels.py" changes, so that
# the caches which were written before are built again.
RULES_VERSION = 1
# The pictures left out for these reasons cannot be used at all.
UNREADABLE = ("no label file", "a damaged picture")


def list_pictures(folder: Path) -> list:
    """List every picture file of the "images" folder, in the order of the names."""
    return sorted(path for path in (folder / "images").glob("*")
                  if path.suffix.lower() in IMAGE_SUFFIXES)


def is_healthy(path: Path) -> bool:
    """Tell whether a picture can be fully decoded."""
    try:
        with Image.open(path) as image:
            image.draft("L", (256, 256))
            image.load()
    except (OSError, ValueError, SyntaxError):
        return False
    return True


def picture_problem(path: Path, data: dict) -> str:
    """Tell why a picture cannot be used, or give "" when it can."""
    label: Path = label_path(path)
    problem: str = ""

    if not label.is_file():
        return "no label file"
    if not is_healthy(path):
        return "a damaged picture"
    problem = label_problem(label, len(data["class_names"]))
    if not problem and not data["filter"]["keep_empty"] and not len(read_label(label)):
        problem = "an empty label file"
    return problem


def find_problems(pictures: list, data: dict) -> list:
    """Examine all the pictures, several at the same time, with a progress bar."""
    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(progress_bar(pool.map(lambda path: picture_problem(path, data), pictures),
                                 "Reading pictures", len(pictures)))


def mark_copies(pictures: list, problems: list) -> list:
    """Also leave out a picture whose file is the same as one which is already kept."""
    seen: set = set()
    marked: list = []
    path: Path = Path()
    problem: str = ""
    digest: bytes = b""

    for path, problem in zip(pictures, problems):
        if not problem:
            digest = hashlib.sha256(path.read_bytes()).digest()
            problem = "a copy of another picture" if digest in seen else ""
            seen.add(digest)
        marked.append(problem)
    return marked


def check_folder(folder: Path, data: dict) -> dict:
    """Examine a folder and give what its cache has to remember."""
    pictures: list = list_pictures(folder)
    problems: list = mark_copies(pictures, find_problems(pictures, data))
    names: list = [path.relative_to(folder).as_posix() for path in pictures]
    stems: set = {path.stem for path in pictures}

    return {
        "pictures": [name for name, problem in zip(names, problems) if not problem],
        "left_out": {name: problem for name, problem in zip(names, problems) if problem},
        "labels_without_picture": sorted(
            f"labels/{path.name}" for path in (folder / "labels").glob("*.txt")
            if path.stem not in stems),
    }


def sign_folder(folder: Path, data: dict) -> str:
    """Give a text which changes when the files, the classes or the rules change.

    It uses the name, the size and the date of each file, so no file is opened.
    """
    files: list = sorted([*(folder / "images").glob("*"), *(folder / "labels").glob("*")])
    facts: list = [RULES_VERSION, data["class_names"], data["filter"]]
    path: Path = Path()
    state: object = None

    for path in files:
        state = path.stat()
        facts.append([f"{path.parent.name}/{path.name}", state.st_size, state.st_mtime_ns])
    return hashlib.sha256(json.dumps(facts).encode()).hexdigest()


def read_cache(path: Path, mark: str) -> dict | None:
    """Give the content of a cache which is up to date, or None."""
    content: object = None

    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return content if isinstance(content, dict) and content.get("signature") == mark else None


def write_cache(path: Path, content: dict) -> None:
    """Save a cache. A folder which refuses it only costs time at the next start."""
    try:
        path.write_text(json.dumps(content, indent=1), encoding="utf-8")
    except OSError as error:
        logger.warning(f"The cache {path} could not be written: {error}.")


def report_choice(folder: Path, content: dict) -> None:
    """Tell how many pictures are kept, and why the others are left out."""
    reasons: Counter = Counter(content["left_out"].values())
    kept: int = len(content["pictures"])
    details: str = ", ".join(f"{reason} ({count})" for reason, count in reasons.most_common())
    alone: int = len(content["labels_without_picture"])

    logger.info(f"We keep {kept} of the {kept + sum(reasons.values())} pictures of {folder}.")
    if reasons:
        logger.warning(f"Pictures left out: {details}. Their names are in "
                       f"{folder / CACHE_NAME}.")
    if alone:
        logger.warning(f"Label files without any picture, which are not used: {alone}.")


def filter_folder(folder: str, data: dict) -> tuple:
    """Give the readable pictures of a folder, and the ones which are kept.

    The path may start with "~", which means the home folder. A readable picture
    has a label file and can be decoded. The split of the test folder uses them,
    so that a change of the filter never moves a photo to the other side.
    """
    path: Path = Path(folder).expanduser()
    mark: str = sign_folder(path, data)
    content: dict | None = read_cache(path / CACHE_NAME, mark)
    readable: list = []

    logger.info(f"We read the dataset in {path}.")
    if content is None:
        content = {"signature": mark, **check_folder(path, data)}
        write_cache(path / CACHE_NAME, content)
    else:
        logger.info("Its cache is up to date, so the pictures are not checked again.")
    report_choice(path, content)
    if not content["pictures"]:
        raise FileNotFoundError(f"There is no usable picture in {path}.")
    readable = sorted([*content["pictures"], *(name for name, reason in content["left_out"].items()
                                               if reason not in UNREADABLE)])
    return [path / name for name in readable], [path / name for name in content["pictures"]]
