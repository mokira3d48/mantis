"""Keep the history of a training, with one line per epoch.

    one row (a dictionary)  --->  history.csv   for a spreadsheet
                            --->  history.json  for other programs
"""

import csv
import json
from pathlib import Path


def write_history(rows: list, folder: Path) -> None:
    """Write all the rows again in both files.

    A training which is continued may have new columns. They stay empty in the
    older rows.
    """
    text: str = json.dumps(rows, indent=2)
    names: list = list(dict.fromkeys(name for row in rows for name in row))
    writer: csv.DictWriter

    folder.mkdir(parents=True, exist_ok=True)
    (folder / "history.json").write_text(text, encoding="utf-8")
    with open(folder / "history.csv", "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def read_history(folder: Path) -> list:
    """Read the rows of a past training."""
    return json.loads((folder / "history.json").read_text(encoding="utf-8"))
