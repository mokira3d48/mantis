"""Test the cleaning of the pictures and the changes made for training."""

import numpy as np
from PIL import Image

from augment import (change_light, clip_boxes, lose_details, random_matrix,
                     transform_boxes, warp_image)
from preprocess import box_mean, extract_ink, fit_size, gaussian_blur, pad_to_square

SETTINGS = {"threshold": True, "window": 15, "offset": 0.05}
CHANGES = {"scale": [0.4, 1.0], "stretch": [0.8, 1.2], "rotation": 15, "shear": 5, "size": 128}


def test_the_picture_keeps_its_proportions() -> None:
    """The longest side takes the size of the square."""
    assert fit_size(200, 100, 256) == (1.28, 256, 128)


def test_blur_keeps_a_plain_picture() -> None:
    """A picture of one grey is not changed by the blur."""
    grey: np.ndarray = np.full((8, 9), 0.4, dtype=np.float32)

    assert np.allclose(gaussian_blur(grey), grey)


def test_box_mean_equals_the_direct_mean() -> None:
    """The quick method with running sums gives the same means."""
    grey: np.ndarray = np.random.default_rng(0).random((12, 10)).astype(np.float32)
    padded: np.ndarray = np.pad(grey, 2, mode="edge")
    direct: np.ndarray = np.array(
        [[padded[y:y + 5, x:x + 5].mean() for x in range(10)] for y in range(12)]
    )

    assert np.allclose(box_mean(grey, 5), direct, atol=1e-6)


def test_a_stroke_in_a_shadow_is_still_ink() -> None:
    """The local threshold finds the strokes on the light and dark sides."""
    grey: np.ndarray = np.tile(np.linspace(0.9, 0.35, 64, dtype=np.float32), (32, 1))
    ink: np.ndarray = np.empty(0)

    grey[8:24, 10:13] -= 0.3
    grey[8:24, 50:53] -= 0.3
    ink = extract_ink(grey, SETTINGS)
    assert ink[16, 11] == 1 and ink[16, 51] == 1
    assert ink[2, 30] == 0


def test_without_threshold_dark_means_more_ink() -> None:
    """The second form of the cleaning keeps the levels of darkness."""
    grey: np.ndarray = np.full((8, 8), 0.25, dtype=np.float32)

    assert np.allclose(extract_ink(grey, {**SETTINGS, "threshold": False}), 0.75)


def test_padding_fills_with_paper() -> None:
    """The part outside the picture holds no ink."""
    canvas: np.ndarray = pad_to_square(np.ones((2, 4), dtype=np.float32), 6)

    assert canvas.shape == (6, 6) and canvas.sum() == 8


def test_boxes_follow_a_zoom_and_a_move() -> None:
    """Without a turn, the new box is exact."""
    matrix: np.ndarray = np.array([[2.0, 0, 5], [0, 3.0, 7], [0, 0, 1]])
    boxes: np.ndarray = np.array([[1.0, 1.0, 4.0, 5.0]], dtype=np.float32)

    assert np.allclose(transform_boxes(boxes, matrix), [[7, 10, 13, 22]])


def test_boxes_follow_the_drawing() -> None:
    """A dark block is still inside its box after a random movement."""
    image: Image.Image = Image.new("L", (100, 60), 255)
    boxes: np.ndarray = np.array([[30.0, 10.0, 60.0, 50.0]], dtype=np.float32)
    matrix: np.ndarray = random_matrix(np.random.default_rng(4), CHANGES, 100, 60)
    moved: np.ndarray = transform_boxes(boxes, matrix)
    centre: np.ndarray = ((moved[0, :2] + moved[0, 2:]) / 2).astype(int)

    image.paste(0, (30, 10, 60, 50))
    assert warp_image(image, matrix, 128, 255)[centre[1], centre[0]] < 0.1


def test_boxes_mostly_outside_are_removed() -> None:
    """A character which is almost cut off is not asked of the model."""
    boxes: np.ndarray = np.array([[-30, 0, 5, 20], [10, 10, 30, 40]], dtype=np.float32)
    clipped, keep = clip_boxes(boxes, 64)

    assert keep.tolist() == [False, True]
    assert clipped.min() >= 0


def test_light_changes_stay_between_zero_and_one() -> None:
    """The changed picture keeps valid values and its size."""
    settings: dict = {"contrast": 0.4, "brightness": 0.2, "noise": 0.04, "blur_factor": [2, 2],
                      "invert_probability": 1.0, "blur_probability": 1.0}
    rng: np.random.Generator = np.random.default_rng(0)
    grey: np.ndarray = rng.random((32, 32)).astype(np.float32)
    result: np.ndarray = change_light(lose_details(grey, rng, settings), rng, settings)

    assert result.shape == grey.shape and result.dtype == np.float32
    assert result.min() >= 0 and result.max() <= 1
