"""Test the cleaning of the pictures and the changes made for training."""

import numpy as np
import pytest
from PIL import Image

from augment import (change_light, clip_boxes, lose_details, new_photo, random_matrix,
                     transform_boxes, warp_image)
from preprocess import (bilateral_filter, box_mean, clean_grey, close_gaps, edge_strength,
                        equalise_contrast, extract_ink, fit_picture, fit_size, frame_of,
                        gaussian_blur, gaussian_filter, gaussian_weights, load_size,
                        local_contrast, move_boxes, pad_to_square, prepare_picture,
                        unsharp_mask)

SETTINGS = {"threshold": True, "window": 15, "offset": 0.05}
CHANGES = {"scale": [0.4, 1.0], "stretch": [0.8, 1.2], "shear": 5, "size": 128}
CLAHE = {"clip_limit": 2.0, "tiles": 8}
DENOISE = {"diameter": 5, "sigma_colour": 25, "sigma_space": 25, "sigma_blur": 1.1,
           "sharpen": 0.65}


def test_the_picture_keeps_its_proportions() -> None:
    """The longest side takes the size of the square."""
    assert fit_size(200, 100, 256) == (1.28, 256, 128)


def test_blur_keeps_a_plain_picture() -> None:
    """A picture of one grey is not changed by the blur."""
    grey: np.ndarray = np.full((8, 9), 0.4, dtype=np.float32)

    assert np.allclose(gaussian_blur(grey), grey)


def made_up_grey(height: int, width: int) -> np.ndarray:
    """Give a fixed 8-bit picture which is full of edges."""
    return ((np.arange(height * width).reshape(height, width) * 37) % 121 + 60).astype(np.uint8)


@pytest.mark.parametrize("shape, sums, first", [
    ((24, 40), (128223, 127847, 125727), [0, 66, 203, 255, 4, 133]),
    ((30, 41), (165316, 164957, 162898), [0, 87, 214, 255, 52, 138]),
])
def test_the_steps_give_the_values_of_opencv(shape: tuple, sums: tuple, first: list) -> None:
    """These numbers were computed with OpenCV 5.0 and the code of the project owner.

    The first shape is cut in equal tiles by CLAHE, and the second one is not. The
    bilateral filter rounds to the nearest grey, so it may differ by one level.
    """
    clahe: np.ndarray = equalise_contrast(made_up_grey(*shape), CLAHE)
    denoised: np.ndarray = bilateral_filter(clahe, DENOISE)
    sharp: np.ndarray = unsharp_mask(denoised, 1.1, 0.65)

    assert int(clahe.sum()) == sums[0]
    assert int(gaussian_filter(denoised, 1.1).sum()) == pytest.approx(sums[1], abs=clahe.size)
    assert int(sharp.sum()) == pytest.approx(sums[2], abs=clahe.size)
    assert np.abs(sharp[0, :6].astype(int) - first).max() <= 3


def test_the_weights_of_the_blur_are_whole_and_symmetric() -> None:
    """With a sigma of 1.1, there are 9 weights whose sum is 256."""
    weights: np.ndarray = gaussian_weights(1.1)

    assert len(weights) == 9 and weights.sum() == 256
    assert np.array_equal(weights, weights[::-1]) and weights.argmax() == 4


def test_the_bilateral_filter_removes_grain_but_keeps_an_edge() -> None:
    """Each side of an edge is averaged with itself only."""
    grey: np.ndarray = np.full((16, 16), 50, dtype=np.int64)
    clean: np.ndarray = np.empty(0)

    grey[:, 8:] = 200
    grey += np.random.default_rng(0).integers(-8, 9, grey.shape)
    clean = bilateral_filter(grey.astype(np.uint8), DENOISE).astype(int)
    assert clean[:, :8].std() < grey[:, :8].std() / 2
    assert (clean[:, 8] - clean[:, 7]).min() > 130


def test_the_cleaning_keeps_a_plain_picture_without_clahe() -> None:
    """A picture of one grey has no noise and no edge, so it is not changed."""
    grey: np.ndarray = np.full((8, 9), 0.4, dtype=np.float32)

    assert np.allclose(clean_grey(grey, {"denoise": DENOISE}), grey)


def test_clahe_strengthens_a_weak_contrast() -> None:
    """Two close greys are further apart afterwards."""
    grey: np.ndarray = np.full((64, 64), 100, dtype=np.uint8)
    result: np.ndarray = np.empty(0)

    grey[:, ::4] = 110
    result = equalise_contrast(grey, CLAHE)
    assert result.dtype == np.uint8 and result.std() > grey.std()


def test_a_model_saved_without_the_cleaning_keeps_its_filter() -> None:
    """The pictures of an older model are cleaned as during its training."""
    grey: np.ndarray = np.random.default_rng(0).random((12, 10)).astype(np.float32)

    assert np.array_equal(clean_grey(grey, SETTINGS), gaussian_blur(grey))
    assert load_size({"input_size": 128}) == 192


def test_the_upscaled_cleaning_gives_a_binary_picture() -> None:
    """A model saved with "detail" 2 still receives 0 and 1 only."""
    settings: dict = {**SETTINGS, "input_size": 32, "detail": 2, "clahe": CLAHE,
                      "denoise": DENOISE}
    picture: Image.Image = Image.fromarray((writing() * 255).astype(np.uint8)).resize((64, 38))
    views: np.ndarray = prepare_picture(picture, settings)

    assert views.shape == (1, 32, 32) and set(np.unique(views)) == {0.0, 1.0}
    assert load_size(settings) == 64


def test_closing_fills_a_break_in_a_stroke() -> None:
    """A gap of one pixel is filled, and nothing else is added."""
    ink: np.ndarray = np.zeros((9, 11), dtype=np.float32)
    closed: np.ndarray = np.empty(0)

    ink[4, 2:5] = ink[4, 6:9] = 1
    closed = close_gaps(ink, 3)
    assert closed[4, 2:9].all() and closed.sum() == 7 and closed.dtype == np.float32
    assert close_gaps(ink, 1) is ink
    # A side of 2 also fills the gap, and it does not move the ink.
    assert np.array_equal(close_gaps(ink, 2), closed)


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


def test_the_picture_has_margins_all_around() -> None:
    """The picture is in the middle, and the margins hold no ink."""
    canvas: np.ndarray = pad_to_square(np.ones((2, 4), dtype=np.float32), 6)

    assert canvas.shape == (6, 6) and canvas.sum() == 8
    assert canvas[2:4, 1:5].all()


@pytest.mark.parametrize("width", [40, 41, 63, 64])
@pytest.mark.parametrize("detail", [1, 2])
def test_the_frame_tells_where_the_picture_is(width: int, detail: int) -> None:
    """The frame follows the same rule as the margins of the square."""
    settings: dict = {"input_size": 32, "detail": detail}
    ink: np.ndarray = np.ones((20 * detail, width * detail // 2), dtype=np.float32)
    canvas: np.ndarray = pad_to_square(ink, 32 * detail, step=detail)
    left, top = frame_of(ink.shape, settings)[:2].astype(int)

    assert canvas[top * detail, left * detail] == 1 and canvas.sum() == ink.size
    assert canvas[: top * detail].sum() == 0 and canvas[:, : left * detail].sum() == 0


def test_boxes_move_from_one_frame_to_another() -> None:
    """The boxes of the square go back to the pixels of a picture."""
    # A wide picture in the middle of the square, and the same one filling it.
    first: np.ndarray = frame_of((128, 128), {"input_size": 128})
    wide: np.ndarray = frame_of((51, 128), {"input_size": 128})
    box: np.ndarray = np.array([[32.0, wide[1], 64.0, wide[1] + wide[3]]])

    assert wide.tolist() == [0, 38, 128, 51]
    assert np.allclose(move_boxes(box, wide, first), [[32, 0, 64, 128]])
    assert move_boxes(np.empty((0, 4)), wide, first).shape == (0, 4)


def test_boxes_follow_a_zoom_and_a_move() -> None:
    """Without a turn, the new box is exact."""
    matrix: np.ndarray = np.array([[2.0, 0, 5], [0, 3.0, 7], [0, 0, 1]])
    boxes: np.ndarray = np.array([[1.0, 1.0, 4.0, 5.0]], dtype=np.float32)

    assert np.allclose(transform_boxes(boxes, matrix), [[7, 10, 13, 22]])


def test_boxes_follow_the_drawing() -> None:
    """A dark block is still inside its box after a random movement."""
    image: Image.Image = Image.new("L", (100, 60), 255)
    boxes: np.ndarray = np.array([[30.0, 10.0, 60.0, 50.0]], dtype=np.float32)
    matrix, size = random_matrix(np.random.default_rng(4), CHANGES, 100, 60)
    moved: np.ndarray = transform_boxes(boxes, matrix)
    centre: np.ndarray = ((moved[0, :2] + moved[0, 2:]) / 2).astype(int)

    image.paste(0, (30, 10, 60, 50))
    assert max(size) == 128
    assert warp_image(image, matrix, size, 255)[centre[1], centre[0]] < 0.1


# With these values, a new photo makes no random change.
STILL = {"scale": [1, 1], "stretch": [1, 1], "shear": 0, "size": 192,
         "brightness": 0, "contrast": 0, "noise": 0, "invert_probability": 0,
         "blur_probability": 0, "blur_factor": [2, 2]}


@pytest.mark.parametrize("size, widen", [((192, 72), 1.0), ((72, 192), 1.0), ((192, 192), 1.0),
                                         ((192, 186), 1.0), ((192, 192), 2.5), ((192, 186), 2.5)])
def test_a_new_photo_without_changes_is_the_same_picture(size: tuple, widen: float) -> None:
    """With every change at zero, not one grey value and not one box moves."""
    grey: np.ndarray = np.random.default_rng(0).integers(0, 256, size[::-1]).astype(np.uint8)
    boxes: np.ndarray = np.array([[0.1, 0.2, 0.4, 0.9]], dtype=np.float32)
    picture: Image.Image = Image.fromarray(grey)

    photo, moved = new_photo(picture, boxes, np.random.default_rng(1), {**STILL, "widen": widen})
    assert np.array_equal(np.asarray(photo), grey)
    assert np.allclose(moved, boxes, atol=1e-5)


@pytest.mark.parametrize("size", [(192, 192), (192, 186)])
def test_a_nearly_square_picture_stays_nearly_square(size: tuple) -> None:
    """Slanted and zoomed, its new photo keeps its proportions: no margin appears."""
    changes: dict = {**STILL, "scale": [0.75, 1.3], "shear": 8}
    picture: Image.Image = Image.new("L", size, 200)
    boxes: np.ndarray = np.array([[0.4, 0.3, 0.5, 0.7]], dtype=np.float32)
    rng: np.random.Generator = np.random.default_rng(2)

    photos: list = [new_photo(picture, boxes, rng, changes)[0] for _ in range(20)]
    assert {photo.size for photo in photos} == {size}


@pytest.mark.parametrize("widen", [1.0, 2.5])
def test_a_new_photo_is_never_turned(widen: float) -> None:
    """A level line stays level, and a letter never leans more than the shear."""
    settings: dict = {**STILL, "shear": 8, "widen": widen}
    rng: np.random.Generator = np.random.default_rng(3)
    leans: list = []
    across: np.ndarray = np.empty(0)
    down: np.ndarray = np.empty(0)

    for _ in range(20):
        # Where a level side and an upright side go, once the photo is widened.
        across, down = random_matrix(rng, settings, 192, 192)[0][:2, :2].T * [widen, 1.0]
        assert across[1] == 0
        leans.append(abs(np.degrees(np.arctan2(down[0], down[1]))))
    assert 5 < max(leans) <= 8


@pytest.mark.parametrize("size, fitted", [((640, 640), (128, 128)), ((60, 60), (128, 128)),
                                          ((192, 186), (128, 128)), ((200, 100), (128, 64)),
                                          ((100, 200), (64, 128)), ((60, 20), (128, 43))])
def test_only_a_rectangular_picture_gets_margins(size: tuple, fitted: tuple) -> None:
    """A nearly square one is enlarged or reduced to the whole square."""
    picture: Image.Image = Image.new("L", size, 200)

    assert fit_picture(picture, {"input_size": 128}).size == fitted


def test_boxes_are_cut_at_the_edges_of_a_wide_photo() -> None:
    """A box never leaves the picture, even where the square goes further."""
    boxes: np.ndarray = np.array([[10.0, 10.0, 30.0, 60.0]], dtype=np.float32)
    clipped, keep = clip_boxes(boxes, 128, (128, 51))

    assert clipped.tolist() == [[10, 10, 30, 51]] and keep.tolist() == [True]
    assert clipped.dtype == np.float32


def test_boxes_mostly_outside_are_removed() -> None:
    """A character which is almost cut off is not asked of the model."""
    boxes: np.ndarray = np.array([[-30, 0, 5, 20], [10, 10, 30, 40]], dtype=np.float32)
    clipped, keep = clip_boxes(boxes, 64)

    assert keep.tolist() == [False, True]
    assert clipped.min() >= 0


@pytest.mark.parametrize("size", [128, 256])
def test_a_small_character_counts_at_every_size(size: int) -> None:
    """The smallest box which is asked of the model follows the size of the square."""
    share: np.ndarray = np.array([[0.0, 0.0, 4 / 256, 7 / 256], [0.0, 0.0, 2 / 256, 7 / 256]])

    assert clip_boxes(share * size, size)[1].tolist() == [True, False]


def test_light_changes_stay_between_zero_and_one() -> None:
    """The changed picture keeps valid values and its size."""
    settings: dict = {"contrast": 0.4, "brightness": 0.2, "noise": 0.04, "blur_factor": [2, 2],
                      "invert_probability": 1.0, "blur_probability": 1.0}
    rng: np.random.Generator = np.random.default_rng(0)
    grey: np.ndarray = rng.random((20, 48)).astype(np.float32)
    result: np.ndarray = change_light(lose_details(grey, rng, settings), rng, settings)

    assert result.shape == grey.shape and result.dtype == np.float32
    assert result.min() >= 0 and result.max() <= 1


def writing() -> np.ndarray:
    """Draw a grey square with a darker cross, like a stroke of writing."""
    grey: np.ndarray = np.full((32, 32), 0.8, dtype=np.float32)

    grey[8:24, 14:18] = 0.2
    grey[14:18, 8:24] = 0.2
    return grey


def test_the_contrast_view_resists_a_poor_light() -> None:
    """A darker and paler picture keeps nearly the same contrast view."""
    clear: np.ndarray = local_contrast(writing(), 15)
    poor: np.ndarray = local_contrast(writing() * 0.4 + 0.05, 15)

    assert np.abs(clear - poor).max() < 0.1
    assert clear.min() < -0.3 and np.abs(clear).max() <= 1


def test_the_edges_do_not_care_about_the_colour_of_the_writing() -> None:
    """Dark writing on white and white writing on dark have the same edges."""
    dark: np.ndarray = edge_strength(local_contrast(writing(), 15))
    pale: np.ndarray = edge_strength(local_contrast(1 - writing(), 15))

    assert np.allclose(dark, pale, atol=1e-5)
    assert dark.max() > 0.3 and dark.min() == 0


def test_each_view_is_one_layer_with_nothing_outside_the_picture() -> None:
    """The three views have the size of the model, and 0 outside the picture."""
    settings: dict = {**SETTINGS, "input_size": 32, "detail": 2,
                      "channels": ["ink", "contrast", "edges"]}
    picture: Image.Image = Image.fromarray((writing() * 255).astype(np.uint8)).resize((64, 32))
    views: np.ndarray = prepare_picture(picture, settings)

    assert views.shape == (3, 32, 32) and views.dtype == np.float32
    assert not views[:, :8].any() and not views[:, 24:].any()
    assert views[:, 8:24].any(axis=(1, 2)).all()
