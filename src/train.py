"""Train the model, with a validation, a checkpoint and curves at every epoch.

    python src/train.py --config configs/numpr.yaml
    python src/train.py --config configs/numpr.yaml --set train.epochs=5

A training which has stopped is continued when "train.checkpoint.resume" is
true in the settings file. When there is no checkpoint, a new one starts.

At the start, some pictures are drawn as the model will receive them, in the
folder "samples" of the output folder.

    for each epoch:
        learn --> validate --> history --> best model? --> checkpoint --> curves
                                                |
                                          yes:  +--> save best.pt and draw the renders
"""

import argparse
import time
from pathlib import Path

import torch
import yaml
from loguru import logger

from architecture import describe_model, real_sample
from checkpoint import (find_checkpoint, restore, save_best, save_checkpoint,
                        set_results_aside)
from config import load_config
from console import log_to_file, use_loguru
from dataset import build_loader, split_test_set
from engine import (make_ema, make_optimizer, make_scheduler, train_one_epoch,
                    validate)
from filtering import filter_folder
from hardware import choose_device, describe_device, device_of
from history import write_history
from model import build_model
from plots import plot_history, render_epoch
from progress import MEASURES, epoch_report
from samples import draw_samples
from transfer import box_samples, load_weights, revive_neurons

# The pictures whose boxes show which neurons of a saved model never fire.
WAKING_PICTURES = 500


def parse_arguments(words: list | None = None) -> argparse.Namespace:
    """Read the options given on the command line."""
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description="Train the detector.")

    parser.add_argument("-c", "--config", default="configs/numpr.yaml", help="The settings file.")
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                        help="Change one setting of the file.")
    return parser.parse_args(words)


def prepare_data(config: dict) -> tuple:
    """Build the training loader and the validation loader.

    Both folders are filtered first. All the pictures of the training folder which
    are kept are learned. The validation uses a share of the test folder, which
    the final test then leaves aside.
    """
    _, training = filter_folder(config["data"]["train_data"], config["data"])
    _, validation = split_test_set(config["data"])

    logger.info(f"We train on {len(training)} pictures of the training folder and validate "
                f"on {len(validation)} pictures of the test folder.")
    return build_loader(training, config, True), build_loader(validation, config, False)


def create_run(config: dict, steps: int) -> dict:
    """Create the model and everything that changes during the training.

    The model is built on the processor and then moved, so it starts with the
    same numbers on every machine.
    """
    device: torch.device = choose_device(config["train"].get("device", "auto"))
    model: torch.nn.Module = build_model(config).to(device)
    optimizer: torch.optim.Optimizer = make_optimizer(model, config["train"]["optimizer"])

    return {
        "model": model, "ema": make_ema(model), "optimizer": optimizer,
        "scheduler": make_scheduler(optimizer, config["train"], steps),
        "epoch": 0, "best": -1.0, "updates": 0, "history": [],
    }


def begin_new(run: dict, config: dict, folder: Path) -> Path | None:
    """Prepare a new training: load its first numbers and move older results aside.

    The result is the folder which received the older results, or None.
    """
    path: str | None = config["train"]["checkpoint"].get("start_from")

    if path:
        load_weights(run, Path(path), config)
    return set_results_aside(folder)


def start_folder(run: dict, config: dict) -> Path:
    """Prepare the output folder, and load its checkpoint if there is one.

    A new training starts whenever there is no checkpoint. With a checkpoint,
    "train.checkpoint.resume" must be true, so that it is never written over.
    """
    folder: Path = Path(config["output"]["folder"])
    found: Path | None = find_checkpoint(folder)
    resume: bool = config["train"]["checkpoint"].get("resume", False)
    aside: Path | None = None

    if found and not resume:
        raise FileExistsError(
            f"The folder {folder} already holds a training. Set train.checkpoint.resume to "
            "true to continue it, or choose another output.folder."
        )
    if found:
        restore(run, found, config)
    else:
        aside = begin_new(run, config, folder)
    if resume and not found:
        logger.warning(f"There is no checkpoint in {folder}, so a new training starts.")
    if aside:
        logger.warning(f"The results of an older training were moved to {aside}.")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return folder


def show_samples(loaders: tuple, config: dict, folder: Path) -> None:
    """Draw some training and validation pictures, as the model will receive them."""
    draw_samples(loaders[0].dataset, config, folder / "samples", "training")
    draw_samples(loaders[1].dataset, config, folder / "samples", "validation")


def make_row(run: dict, losses: tuple, summary: dict, seconds: float) -> dict:
    """Build the line of the history for one epoch."""
    training, validation = losses
    row: dict = {"epoch": run["epoch"], "seconds": round(seconds, 1),
                 "learning_rate": run["optimizer"].param_groups[0]["lr"]}

    row.update({f"train_{name}": value for name, value in training.items()})
    row.update({f"val_{name}": value for name, value in validation.items()})
    row.update({name: summary[name] for name in
                ("map50", "map50_95", "precision", "recall", "f1")})
    return row


def run_epoch(run: dict, loaders: tuple, config: dict) -> tuple:
    """Train for one epoch, then validate the smooth model.

    The result holds the line of the history, the measures, and the pictures
    with their boxes, which are needed to draw this validation.
    """
    start: float = time.time()
    training: dict = train_one_epoch(run, loaders[0], config)
    label: str = f"Epoch {run['epoch']}/{config['train']['epochs']} valid"
    validation, summary, found = validate(run["ema"], loaders[1], config, label)
    row: dict = make_row(run, (training, validation), summary, time.time() - start)
    return row, summary, (loaders[1].dataset.paths, found)


def keep_if_best(run: dict, summary: dict, drawn: tuple, config: dict, folder: Path) -> None:
    """Save "best.pt" and draw the validation when the model beats its best score.

    The validation is drawn only then, so the newest folder of "renders" always
    shows the model which is saved in "best.pt".
    """
    metric: str = config["train"]["checkpoint"]["best_metric"]

    if not summary[metric] > run["best"]:
        logger.info("The best model did not change.")
        return
    run["best"] = summary[metric]
    save_best(run, config, summary, folder / "best.pt")
    render_epoch(*drawn, summary, config, run["epoch"])
    logger.success(f"The {dict(MEASURES)[metric]} is the best so far, so best.pt was saved.")


def finish_epoch(run: dict, results: tuple, config: dict, folder: Path) -> None:
    """Record the epoch and show it: history, best model, checkpoint and curves."""
    row, summary, drawn = results
    report: str = ""

    run["history"].append(row)
    # The best score must be known before it is written in the checkpoint.
    keep_if_best(run, summary, drawn, config, folder)
    save_checkpoint(run, config, folder)
    write_history(run["history"], folder)
    plot_history(run["history"], folder / "plots")
    report = epoch_report(run["history"], config["train"]["epochs"])
    logger.info(f"The results of the epoch follow.\n{report}")


def announce(run: dict, loaders: tuple, config: dict, folder: Path) -> None:
    """Tell what is going to be trained, for how long and where it is written."""
    count: int = sum(value.numel() for value in run["model"].parameters())
    table: str = ""
    keep: int | None = config["train"]["checkpoint"].get("keep")
    rotation: str = ("Every checkpoint is kept." if keep is None else
                     f"Old checkpoints are deleted, and the newest {keep} are kept.")

    logger.info(f"The model computes on {describe_device(device_of(run['model']))}.")
    logger.info(
        f"We train a model of {count} parameters. There are {config['train']['epochs']} epochs "
        f"of {len(loaders[0])} batches, and {run['epoch']} epochs are already done."
    )
    logger.info(
        f"The results go to {folder}. The graphs in {folder / 'plots'} are drawn again "
        f"after every epoch. {rotation}"
    )
    logger.info(f"Each time the model gets better, its results are drawn in {folder / 'renders'}.")
    table = describe_model(run["model"], real_sample(loaders[1].dataset))
    logger.info(f"The layers of the model follow.\n{table}")


def score_start(run: dict, loaders: tuple, config: dict, folder: Path) -> None:
    """Measure the starting model, and keep it as the best one so far.

    So "best.pt" is only replaced by an epoch which does better than the start.
    """
    metric: str = config["train"]["checkpoint"]["best_metric"]
    results: tuple = validate(run["ema"], loaders[1], config, "Start valid")
    summary: dict = results[1]

    run["best"] = summary[metric]
    save_best(run, config, summary, folder / "best.pt")
    render_epoch(loaders[1].dataset.paths, results[2], summary, config, 0)
    logger.info(
        f"Before any learning, the model reaches a mAP@0.5 of {summary['map50']:.3f} and a "
        f"mAP@0.5:0.95 of {summary['map50_95']:.3f}. It is saved in best.pt."
    )


def wake_neurons(run: dict, dataset) -> None:
    """Give new numbers to the neurons of the starting model which never fire."""
    samples: torch.Tensor = box_samples(run["ema"], dataset, WAKING_PICTURES)
    count: int = revive_neurons(run["ema"], samples)

    run["model"].classifier.load_state_dict(run["ema"].classifier.state_dict())
    logger.info(f"We gave new numbers to {count} neurons of the classifier which never fired "
                f"on {len(samples)} boxes. Nothing listens to them at first.")


def open_training(run: dict, loaders: tuple, config: dict, folder: Path) -> None:
    """Show what will be learned, and from which level, before the first epoch."""
    show_samples(loaders, config, folder)
    announce(run, loaders, config, folder)
    if run["epoch"] == 0 and config["train"]["checkpoint"].get("start_from"):
        wake_neurons(run, loaders[0].dataset)
        score_start(run, loaders, config, folder)


def fit(config: dict) -> list:
    """Run the whole training and give its history."""
    loaders: tuple = ()
    run: dict = {}
    folder: Path = Path()
    results: tuple = ()

    torch.set_num_threads(config["train"]["threads"])
    torch.manual_seed(config["train"]["seed"])
    loaders = prepare_data(config)
    run = create_run(config, len(loaders[0]))
    folder = start_folder(run, config)
    open_training(run, loaders, config, folder)
    while run["epoch"] < config["train"]["epochs"]:
        run["epoch"] += 1
        results = run_epoch(run, loaders, config)
        finish_epoch(run, results, config, folder)
    return run["history"]


def main() -> None:
    """Start a training from the command line, and keep its messages in "train.log"."""
    arguments: argparse.Namespace = parse_arguments()
    config: dict = load_config(arguments.config, tuple(arguments.set))
    record: int = log_to_file(Path(config["output"]["folder"]) / "train.log")

    fit(config)
    # After an error the file stays open, so that the error is written in it too.
    logger.remove(record)


if __name__ == "__main__":
    use_loguru()
    main()
