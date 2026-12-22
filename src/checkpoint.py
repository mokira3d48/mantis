"""Save the progress of a training, so that it can be continued.

    runs/numpr/
    |-- checkpoints/
    |   |-- epoch_098.pt, _099.pt, _100.pt  one file per epoch, old ones are deleted
    |   `-- last.pt                         the newest one, used to continue
    `-- best.pt                             the model with the best mAP

A "run" is a dictionary which holds the model, its smooth copy (EMA), the
optimiser, the scheduler and the history.
"""

from pathlib import Path

import torch
from loguru import logger

STATEFUL = ("model", "ema", "optimizer", "scheduler")


def save_file(state: dict, path: Path) -> None:
    """Write a file in two moves, so that a stop never leaves half a file."""
    temporary: Path = path.with_suffix(".tmp")

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, temporary)
    temporary.replace(path)


def load_file(path: Path) -> dict:
    """Read a saved file. Only plain data is accepted, never hidden code."""
    return torch.load(path, map_location="cpu", weights_only=True)


def run_state(run: dict, config: dict) -> dict:
    """Gather everything that is needed to continue the training."""
    state: dict = {name: run[name].state_dict() for name in STATEFUL}

    state.update({name: run[name] for name in ("epoch", "best", "updates", "history")})
    state["random_state"] = torch.get_rng_state()
    state["config"] = config
    return state


def remove_old_checkpoints(folder: Path, newest: int, keep: int | None) -> None:
    """Delete the numbered checkpoints which are too old. This is the rotation.

    With newest = 7 and keep = 3:

        epoch_001.pt ... epoch_004.pt  |  epoch_005.pt  epoch_006.pt  epoch_007.pt
        <--------- deleted --------->  |  <---------------- kept ---------------->

    "keep" set to None keeps every file. Only files named "epoch_<number>.pt"
    can be deleted, so "last.pt" and your own files stay.
    """
    path: Path = Path()
    number: str = ""

    if keep is None:
        return
    for path in folder.glob("epoch_*.pt"):
        number = path.stem.removeprefix("epoch_")
        if number.isdigit() and int(number) <= newest - keep:
            path.unlink()


def save_checkpoint(run: dict, config: dict, folder: Path) -> None:
    """Save the state at the end of an epoch, then delete the oldest files.

    The new files are written first, so there is never less than before.
    """
    state: dict = run_state(run, config)
    checkpoints: Path = folder / "checkpoints"

    save_file(state, checkpoints / f"epoch_{run['epoch']:03d}.pt")
    save_file(state, checkpoints / "last.pt")
    remove_old_checkpoints(checkpoints, run["epoch"], config["train"].get("keep_checkpoints"))
    logger.info(f"The checkpoint of epoch {run['epoch']} was saved successfully.")


def save_best(run: dict, config: dict, summary: dict, path: Path) -> None:
    """Save the smooth model alone, with its measures."""
    state: dict = {
        "model": run["ema"].state_dict(),
        "config": config,
        "epoch": run["epoch"],
        "metrics": {name: summary[name] for name in
                    ("map50", "map50_95", "precision", "recall", "f1")},
    }

    save_file(state, path)


def validation_pictures(config: dict) -> tuple:
    """Give the settings which decide what the validation pictures are."""
    data: dict = config["data"]

    return data["test_data"], data.get("val_from_test"), data["split_seed"]


def restore(run: dict, path: Path, config: dict) -> None:
    """Put a run back in the state of a saved checkpoint.

    When the validation pictures have changed, the saved best score is
    forgotten, because scores on different pictures cannot be compared.
    """
    state: dict = load_file(path)
    name: str = ""

    for name in STATEFUL:
        run[name].load_state_dict(state[name])
    run.update({name: state[name] for name in ("epoch", "best", "updates", "history")})
    torch.set_rng_state(state["random_state"])
    if validation_pictures(state["config"]) != validation_pictures(config):
        run["best"] = -1.0
        logger.warning(
            "The validation pictures are not those of the saved training, so its best score is "
            "forgotten and the next epoch writes a new best.pt. The curves will mix two kinds of "
            "scores. A new training in another output.folder would be cleaner."
        )
