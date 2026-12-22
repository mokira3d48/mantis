"""Show how the work moves forward: progress bars and tables of measures.

    during an epoch

    Epoch 3/100 train   45%|####      | 63/139 [00:35<00:42, loss=3.214 heat=1.201 ...]

    at the end of an epoch

    Epoch 3 of 100 took 1 min 21 s. About 2 h 11 min remain.
    errors            total     heat     size   offset    class
      training        ...
    measures            now   change     best
      mAP@0.5         ...
"""

from tqdm import tqdm

# The names of the errors, and the titles of their columns.
LOSSES = (("loss", "total"), ("heat", "heat"), ("size", "size"), ("offset", "offset"),
          ("class", "class"))
# The names of the measures, and the titles of their lines.
MEASURES = (("map50", "mAP@0.5"), ("map50_95", "mAP@0.5:0.95"), ("precision", "precision"),
            ("recall", "recall"), ("f1", "F1"))
BAR_SHAPE = ("{desc:<19} {percentage:3.0f}%|{bar:10}| {n_fmt}/{total_fmt} "
             "[{elapsed}<{remaining}{postfix}]")


def progress_bar(items, label: str, total: int | None = None) -> tqdm:
    """Wrap a loop, so that a bar shows how far it is and how long remains.

    "total" is only needed when the items cannot be counted in advance.
    """
    return tqdm(items, desc=label, total=total, bar_format=BAR_SHAPE, dynamic_ncols=True)


def show_losses(bar: tqdm, losses: dict) -> None:
    """Write the mean errors of the epoch so far at the end of the bar.

    The names are short, so that the line fits in a small window.
    """
    bar.set_postfix_str(
        f"loss={losses['loss']:.3f} heat={losses['heat']:.3f} size={losses['size']:.3f} "
        f"off={losses['offset']:.3f} cls={losses['class']:.3f}", refresh=False)


def format_duration(seconds: float) -> str:
    """Turn a number of seconds into a short text, such as "2 h 05 min"."""
    whole: int = round(seconds)

    if whole < 60:
        return f"{whole} s"
    if whole < 3600:
        return f"{whole // 60} min {whole % 60:02d} s"
    return f"{whole // 3600} h {whole % 3600 // 60:02d} min"


def loss_table(row: dict) -> list:
    """Give the lines of the errors of the training and of the validation."""
    lines: list = [f"{'errors':<16}" + "".join(f"{title:>9}" for _, title in LOSSES)]
    side: str = ""
    title: str = ""

    for side, title in (("train", "training"), ("val", "validation")):
        lines.append(f"  {title:<14}"
                     + "".join(f"{row[f'{side}_{name}']:>9.3f}" for name, _ in LOSSES))
    return lines


def measure_line(history: list, name: str, title: str) -> str:
    """Give one measure, its change since the last epoch and its best value."""
    value: float = history[-1][name]
    change: str = f"{value - history[-2][name]:+.3f}" if len(history) > 1 else "-"
    best: dict = max(history, key=lambda row: row[name])

    return f"  {title:<14}{value:>9.3f}{change:>9}{best[name]:>9.3f}   (epoch {best['epoch']})"


def epoch_report(history: list, epochs: int) -> str:
    """Write the table which is shown at the end of an epoch.

    "history" holds one row for each finished epoch, the newest one last.
    """
    row: dict = history[-1]
    left: int = epochs - row["epoch"]
    end: str = (f"About {format_duration(left * row['seconds'])} remain."
                if left else "This was the last epoch.")
    lines: list = [f"Epoch {row['epoch']} of {epochs} took {format_duration(row['seconds'])}. "
                   f"{end} The learning rate is {row['learning_rate']:.2e}."]

    lines += loss_table(row)
    lines.append(f"{'measures':<16}{'now':>9}{'change':>9}{'best':>9}")
    lines += [measure_line(history, name, title) for name, title in MEASURES]
    return "\n".join(lines)
