"""Choose where the model computes: on the processor or on a graphics card.

    train.device        does PyTorch see a graphics card?
      auto  ---------->  yes: the card              no: the processor
      cpu   ---------->  the processor, always
      cuda  ---------->  yes: the card              no: stop with a message
      rocm  ---------->  the same as "cuda"

PyTorch uses the name "cuda" for a card of Nvidia (with CUDA) and also for a
card of AMD (with ROCm). So the same program serves both, and only the
installed version of PyTorch differs.

    helpers                   main program                    graphics card
    read and clean pictures --> move_batch() ---------------> model and losses
                                drawings and measures <------ boxes found
"""

import numpy as np
import torch

NAMES = ("auto", "cpu", "cuda", "rocm")


def choose_device(name: str = "auto") -> torch.device:
    """Give the device which the setting "train.device" asks for."""
    card: bool = False

    if name not in NAMES:
        raise ValueError(f"The setting train.device must be one of: {', '.join(NAMES)}.")
    card = name != "cpu" and torch.cuda.is_available()
    if name in ("cuda", "rocm") and not card:
        raise RuntimeError(
            f"The setting train.device is '{name}', but PyTorch {torch.__version__} sees no "
            "graphics card. Install a PyTorch which matches the card (see the Makefile), or "
            "write train.device=auto."
        )
    return torch.device("cuda" if card else "cpu")


def describe_device(device: torch.device) -> str:
    """Say in words where the model computes."""
    system: str = "ROCm" if torch.version.hip else "CUDA"

    if device.type != "cuda":
        return "the processor"
    return f"the graphics card {torch.cuda.get_device_name(device)} ({system})"


def device_of(model: torch.nn.Module) -> torch.device:
    """Give the device which holds the numbers of a model."""
    first: torch.Tensor | None = next(model.parameters(), None)

    return torch.device("cpu") if first is None else first.device


def move_batch(batch: dict, device: torch.device) -> dict:
    """Give a batch whose tensors are on the device of the model.

    Only the pictures, the boxes and the classes move. The paths, the frames and
    the times stay on the processor. The batch which comes in does not change.
    """
    return {
        **batch,
        "images": batch["images"].to(device, non_blocking=True),
        "boxes": [boxes.to(device, non_blocking=True) for boxes in batch["boxes"]],
        "labels": [labels.to(device, non_blocking=True) for labels in batch["labels"]],
    }


def as_input(views: np.ndarray, model: torch.nn.Module) -> torch.Tensor:
    """Give the views of one picture as a batch of one, ready for the model."""
    return torch.from_numpy(views)[None].to(device_of(model))
