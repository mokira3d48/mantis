"""Run the final test of the best model on the test pictures.

    python src/evaluate.py --config configs/numpr.yaml

    best.pt + test_data --> measures --> test/report.json
                                     --> curves, confusion matrix, examples

The test pictures must never be used to choose settings. They only tell how
good the finished model is.
"""

import argparse
import json
from pathlib import Path

import torch
from loguru import logger

from checkpoint import load_file
from complexity import count_operations
from config import load_config
from console import use_loguru
from dataset import build_loader, read_dataset
from engine import collect
from metrics import confusion_matrix, evaluate
from model import build_model, fuse_model
from plots import draw_example, plot_class_ap, plot_confusion, plot_pr_curve

SUMMARY_NAMES = ("map50", "map50_95", "precision", "recall", "f1")


def parse_arguments(words: list | None = None) -> argparse.Namespace:
    """Read the options given on the command line."""
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description="Test the detector.")

    parser.add_argument("--config", default="configs/numpr.yaml", help="The settings file.")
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
    model: torch.nn.Module

    if saved["data"]["class_names"] != config["data"]["class_names"]:
        raise ValueError("The classes of the saved model differ from those of the datasets.")
    config = {**config, "model": saved["model"], "preprocess": saved["preprocess"]}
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
    settings: dict = {**config["eval"], "input_size": config["preprocess"]["input_size"]}
    index: int = 0
    chosen: int = 0

    for index in range(count):
        chosen = index * len(paths) // count
        draw_example(paths[chosen], predictions[chosen], settings,
                     config["data"]["class_names"], folder / "examples" / f"{index:03d}.png")


def run_test(config: dict, weights: Path) -> dict:
    """Test a saved model on the test pictures and write the report."""
    model, config = load_model(weights, config)
    folder: Path = Path(config["output"]["folder"]) / "test"
    paths: list = read_dataset(config["data"]["test_data"])
    _, predictions, truths = collect(model, build_loader(paths, config, False), config, "Test")
    report: dict = {"weights": str(weights), **measure(predictions, truths, config, folder)}

    report["operations"] = count_operations(config)
    save_examples([str(path) for path in paths], predictions, config, folder)
    (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(
        f"On the test pictures, the mAP@0.5 is {report['map50']:.3f}, the mAP@0.5:0.95 is "
        f"{report['map50_95']:.3f}, the precision is {report['precision']:.3f} and the "
        f"recall is {report['recall']:.3f}."
    )
    return report


def main() -> None:
    """Start the final test from the command line."""
    arguments: argparse.Namespace = parse_arguments()
    config: dict = load_config(arguments.config, tuple(arguments.set))
    default: Path = Path(config["output"]["folder"]) / "best.pt"

    torch.set_num_threads(config["train"]["threads"])
    run_test(config, Path(arguments.weights or default))


if __name__ == "__main__":
    use_loguru()
    main()
