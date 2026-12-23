"""Run the final test of the best model on the test pictures.

    python src/evaluate.py --config configs/numpr.yaml

    test pictures ----------> drawings   --> test/samples/
    best.pt + test pictures --> measures --> test/report.json
                                         --> curves, confusion matrix, examples

The end of a test shows tables of the same form as those of an epoch: "valid" is
the validation of the best model, and "gap" is the test minus it.

Only the test pictures which the validation did not use are read here. They
must never be used to choose settings: they only tell how good the model is.
"""

import argparse
import json
from pathlib import Path

import torch
from loguru import logger
from torch.utils.data import DataLoader

from checkpoint import load_file
from complexity import count_operations
from config import load_config
from console import log_to_file, use_loguru
from dataset import build_loader, split_test_set
from engine import collect
from metrics import confusion_matrix, evaluate
from model import build_model, fuse_model
from plots import draw_example, plot_class_ap, plot_confusion, plot_pr_curve
from progress import final_report
from samples import draw_samples

SUMMARY_NAMES = ("map50", "map50_95", "precision", "recall", "f1")
SPEED_NAMES = ("prepare_ms", "model_ms", "decode_ms", "fps")


def parse_arguments(words: list | None = None) -> argparse.Namespace:
    """Read the options given on the command line."""
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description="Test the detector.")

    parser.add_argument("-c", "--config", default="configs/numpr.yaml", help="The settings file.")
    parser.add_argument("--weights", help="The model to test (best.pt by default).")
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                        help="Change one setting of the file.")
    return parser.parse_args(words)


def load_model(weights: Path, config: dict) -> tuple:
    """Load a saved model and merge its own settings with the current ones.

    The shape of the model and the cleaning of the pictures must be those of
    the training, so they come from the saved file.
    """
    state: dict = load_file(weights)
    saved: dict = state["config"]
    names: list = saved["data"]["class_names"]
    model: torch.nn.Module

    # An older model may name fewer characters, but in the same order.
    if names != config["data"]["class_names"][: len(names)]:
        raise ValueError("The classes of the saved model differ from those of the datasets.")
    config = {**config, "model": saved["model"],
              "data": {**config["data"], "class_names": names,
                       "preprocess": saved["data"]["preprocess"]}}
    # The pictures which chose this model must stay out of its final test.
    if "val_from_test" in saved["data"]:
        config["data"] = {**config["data"], "val_from_test": saved["data"]["val_from_test"],
                          "split_seed": saved["data"]["split_seed"]}
    model = build_model(config)
    model.load_state_dict(state["model"])
    return fuse_model(model), config


def measure(predictions: list, truths: list, config: dict, folder: Path) -> dict:
    """Compute the measures of one test set and draw its graphs."""
    names: list = config["data"]["class_names"]
    threshold: float = config["eval"]["score_threshold"]
    summary: dict = evaluate(predictions, truths, len(names), threshold)
    matrix = confusion_matrix(predictions, truths, len(names), threshold)

    plot_pr_curve(summary["curve"], folder / "pr_curve.png")
    plot_class_ap(names, summary, folder / "class_ap.png")
    plot_confusion(matrix, names, folder / "confusion.png")
    return {
        **{name: summary[name] for name in SUMMARY_NAMES},
        "pictures": len(truths),
        "characters": sum(summary["support"]),
        "class_ap50": {name: round(value, 4) for name, value, count in
                       zip(names, summary["class_ap50"], summary["support"]) if count},
    }


def save_examples(paths: list, predictions: list, config: dict, folder: Path) -> None:
    """Draw the boxes on a few pictures spread over the whole test set."""
    count: int = min(config["eval"]["examples"], len(paths))
    settings: dict = {**config["eval"], **config["data"]["preprocess"]}
    index: int = 0
    chosen: int = 0

    for index in range(count):
        chosen = index * len(paths) // count
        draw_example(paths[chosen], predictions[chosen], settings,
                     config["data"]["class_names"], folder / "examples" / f"{index:03d}.png")


def prepare_test(config: dict, folder: Path) -> DataLoader:
    """Build the loader of the final test, after drawing some of its pictures."""
    paths: list = []
    loader: DataLoader = None

    paths, _ = split_test_set(config["data"])
    loader = build_loader(paths, config, False)
    draw_samples(loader.dataset, config, folder / "samples", "test")
    return loader


def best_validation(folder: Path, weights: Path) -> dict:
    """Give the measures of the validation of the best model, with its epoch.

    The best model is "best.pt" of the output folder, or the tested file when the
    folder has none. A checkpoint holds no measure, so the result is then empty.
    """
    path: Path = folder / "best.pt"
    state: dict = load_file(path if path.is_file() else weights)

    return {"epoch": state["epoch"], **state["metrics"]} if "metrics" in state else {}


def run_test(config: dict, weights: Path) -> dict:
    """Test a saved model on the test pictures and write the report."""
    model, config = load_model(weights, config)
    folder: Path = Path(config["output"]["folder"]) / "test"
    loader: DataLoader = prepare_test(config, folder)
    values, predictions, truths = collect(model, loader, config, "Test")
    report: dict = {"weights": str(weights), **measure(predictions, truths, config, folder)}
    paths: list = loader.dataset.paths
    epoch: int = load_file(weights).get("epoch", 0)
    best: dict = best_validation(folder.parent, weights)

    report["speed"] = {name: round(values[name], 2) for name in SPEED_NAMES}
    report["operations"] = count_operations(config)
    save_examples([str(path) for path in paths], predictions, config, folder)
    (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(f"The results of the final test of the model of epoch {epoch}, on "
                f"{report['pictures']} pictures, follow.\n"
                f"{final_report(report, best)}")
    return report


def main() -> None:
    """Start the final test from the command line, and keep its messages."""
    arguments: argparse.Namespace = parse_arguments()
    config: dict = load_config(arguments.config, tuple(arguments.set))
    default: Path = Path(config["output"]["folder"]) / "best.pt"
    record: int = log_to_file(Path(config["output"]["folder"]) / "test" / "test.log")

    torch.set_num_threads(config["train"]["threads"])
    run_test(config, Path(arguments.weights or default))
    # After an error the file stays open, so that the error is written in it too.
    logger.remove(record)


if __name__ == "__main__":
    use_loguru()
    main()
